"""End-to-end scheduler integration tests against an external Mini-HTCondor subprocess."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tarfile
import time

import numpy as np
import pytest
import requests

from dimuon_distributed.collector import collect_outputs
from dimuon_distributed.manifest import plan_range_manifest, write_manifest
from dimuon_distributed.merger import merge_and_finalize
from dimuon_distributed.runner import run_dimuon
from dimuon_distributed.scheduler import (
    MiniHTCondorClient,
    submit_manifest,
    wait_for_run,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_master(url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{url}/status/workers", timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Mini-HTCondor Master at {url} did not start within {timeout}s")


def _make_tar_bytes(filename: str, content: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(name=filename)
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    buf.seek(0)
    return buf.read()


@pytest.fixture
def master_subprocess(scheduler_repo_dir: Path, tmp_path: Path):
    """Spawn Mini-HTCondor Master in its own separate venv subprocess (no in-process imports)."""
    port = _find_free_port()
    url = f"http://127.0.0.1:{port}"
    spool_dir = tmp_path / "spool"
    env = {
        **os.environ,
        "SPOOL_DIR": str(spool_dir),
        "SELF_MASTER_URL": url,
        "PORT": str(port),
    }
    master_log = (tmp_path / "master.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            "uv",
            "run",
            "--project",
            str(scheduler_repo_dir),
            "--quiet",
            "--no-sync",
            "python",
            "-m",
            "uvicorn",
            "master:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(scheduler_repo_dir),
        env=env,
        stdout=master_log,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_for_master(url)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        master_log.close()


def _execute_mock_worker_job(
    master_url: str,
    worker_id: str,
    job: dict,
    dimuon_cmd: list[str],
    tmp_dir: Path,
    *,
    force_fail: bool = False,
    skip_output_upload: bool = False,
) -> None:
    """Simulate a Mini-HTCondor HTTP worker running real `dimuon shard` on staged input."""
    job_id = job["job_id"]
    requests.put(
        f"{master_url}/jobs/{job_id}",
        json={"status": "RUNNING", "worker_id": worker_id},
        timeout=10.0,
    ).raise_for_status()

    if force_fail:
        requests.put(
            f"{master_url}/jobs/{job_id}",
            json={"status": "FAILED", "worker_id": worker_id, "exit_code": 1, "stderr": "injected"},
            timeout=10.0,
        ).raise_for_status()
        return

    ws = tmp_dir / job_id
    ws.mkdir(parents=True, exist_ok=True)
    if job.get("has_input_sandbox"):
        in_resp = requests.get(f"{master_url}/jobs/{job_id}/input", timeout=30.0)
        in_resp.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(in_resp.content), mode="r:gz") as tar:
            tar.extractall(path=ws, filter="data")

    # Parse args from job["command"] (replaces container /workspace/<file> with local ws/<file>)
    import shlex

    tokens = shlex.split(job["command"])
    assert tokens[0] == "dimuon"
    cli_args = []
    out_filename = None
    orig_exec_input = None
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--input":
            orig_exec_input = tokens[i + 1]
            local_in = ws / Path(orig_exec_input).name
            cli_args.extend(["--input", str(local_in)])
            i += 2
        elif tok == "--output":
            out_filename = tokens[i + 1]
            cli_args.extend(["--output", str(ws / out_filename)])
            i += 2
        else:
            cli_args.append(tok)
            i += 1

    run_dimuon(cli_args, dimuon_cmd=dimuon_cmd, check=True)
    assert out_filename is not None and orig_exec_input is not None
    # Rewrite input_path back to container execution path as it would be inside Docker
    shard_file = ws / out_filename
    data = json.loads(shard_file.read_text(encoding="utf-8"))
    data["input_path"] = orig_exec_input
    shard_file.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")

    if not skip_output_upload:
        out_bytes = _make_tar_bytes(out_filename, shard_file.read_bytes())
        up = requests.post(
            f"{master_url}/jobs/{job_id}/output",
            params={"worker_id": worker_id},
            files={"file": ("output.tar.gz", out_bytes, "application/gzip")},
            timeout=30.0,
        )
        up.raise_for_status()

    requests.put(
        f"{master_url}/jobs/{job_id}",
        json={"status": "COMPLETED", "worker_id": worker_id, "exit_code": 0, "stdout": "ok\n"},
        timeout=10.0,
    ).raise_for_status()


def test_http_submission_retry_missing_sandbox_and_merge(
    master_subprocess: str,
    synthetic_resonance_root: Path,
    dimuon_cmd: list[str],
    tmp_path: Path,
):
    master_url = master_subprocess
    client = MiniHTCondorClient(master_url)

    # Register HTTP worker on Master
    worker_id = "worker-http-sim"
    requests.post(
        f"{master_url}/workers/{worker_id}/heartbeat",
        json={"status": "IDLE", "offered_cpus": 4.0, "offered_ram": 8192},
        timeout=5.0,
    ).raise_for_status()

    manifest = plan_range_manifest(
        run_id="http_retry_run",
        data_access_mode="input_sandbox",
        host_input_path=synthetic_resonance_root,
        total_entries=3000,
        num_shards=3,
        chunk_size=500,
        num_workers=1,
        fit_window=[2.9, 3.3],
    )
    write_manifest(manifest, tmp_path / "manifest.json")
    ledger_path = tmp_path / "run_state.json"
    collected_dir = tmp_path / "collected"

    # Initial submission: 3 shards
    sub1 = submit_manifest(manifest, ledger_path, client)
    assert len(sub1["submitted_job_ids"]) == 3

    # Claim all 3 jobs: shard_000 FAILS, shard_001 completes WITHOUT output sandbox (404), shard_002 SUCCEEDS
    for _ in range(3):
        job = requests.get(f"{master_url}/jobs/next", params={"worker_id": worker_id}).json()
        assert job is not None
        sid = job["custom_attributes"]["shard_id"]
        _execute_mock_worker_job(
            master_url,
            worker_id,
            job,
            dimuon_cmd,
            tmp_path / "worker_ws",
            force_fail=(sid == "shard_000"),
            skip_output_upload=(sid == "shard_001"),
        )

    # First collect: shard_002 validated, shard_000 failed, shard_001 HTTP 404 -> COLLECTION_FAILED
    col1 = collect_outputs(manifest, ledger_path, collected_dir, client)
    assert col1["complete"] is False
    assert col1["collected"] == ["shard_002"]
    assert "shard_000" in col1["errors"]
    assert "shard_001" in col1["errors"]
    assert "404" in col1["errors"]["shard_001"]

    # Automatic retry recovers both FAILED (shard_000) and COLLECTION_FAILED (shard_001)
    # while skipping already-validated shard_002!
    sub2 = submit_manifest(manifest, ledger_path, client, retry_failed=True)
    assert len(sub2["submitted_job_ids"]) == 2
    assert all("shard_002" not in jid for jid in sub2["submitted_job_ids"])

    # Execute the 2 retried jobs successfully
    for _ in range(2):
        job = requests.get(f"{master_url}/jobs/next", params={"worker_id": worker_id}).json()
        assert job is not None
        _execute_mock_worker_job(master_url, worker_id, job, dimuon_cmd, tmp_path / "worker_ws")

    # Second collect: shard_002 stays already_validated (never overwritten), shards 0 & 1 collected
    col2 = collect_outputs(manifest, ledger_path, collected_dir, client)
    assert col2["complete"] is True
    assert col2["already_validated"] == ["shard_002"]
    assert sorted(col2["collected"]) == ["shard_000", "shard_001"]

    # Merge + finalize
    shard_paths = [collected_dir / s["output_filename"] for s in manifest["shards"]]
    merged_res = merge_and_finalize(
        manifest=manifest,
        shard_paths=shard_paths,
        merged_output_path=tmp_path / "merged.json",
        final_plot_path=tmp_path / "final_spectrum.png",
        final_json_path=tmp_path / "final_summary.json",
        fit_plot_path=tmp_path / "final_fit.png",
        dimuon_cmd=dimuon_cmd,
    )
    assert merged_res["baseline"]["initial"] == 3000
    fit = merged_res["final_summary"]["cutflow"]["fit_summary"]
    assert fit["resonance_name"] == "JPsi"
    assert abs(fit["fitted_mass"] - 3.097) < 0.03


def _docker_image_available(image: str) -> bool:
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.returncode == 0
    except Exception:
        return False


@pytest.mark.skipif(
    not _docker_image_available("cms-dimuon:latest"),
    reason="Docker image cms-dimuon:latest not built locally",
)
def test_real_docker_worker_e2e_shared_mount_and_sandbox(
    master_subprocess: str,
    scheduler_repo_dir: Path,
    synthetic_resonance_root: Path,
    dimuon_cmd: list[str],
    tmp_path: Path,
):
    """True end-to-end test: real Mini-HTCondor Master + worker.py + cms-dimuon:latest container."""
    master_url = master_subprocess
    client = MiniHTCondorClient(master_url)

    # Prepare worker shared_cvmfs_data mount with the synthetic ROOT file
    shared_dir = tmp_path / "shared_cvmfs"
    shared_dir.mkdir()
    shutil.copy2(synthetic_resonance_root, shared_dir / synthetic_resonance_root.name)

    worker_cwd = tmp_path / "worker_cwd"
    worker_cwd.mkdir()
    worker_env = {
        **os.environ,
        "MASTER_URL": master_url,
        "SHARED_DATA_DIR": str(shared_dir),
    }
    worker_log_path = tmp_path / "worker.log"
    worker_log = worker_log_path.open("w", encoding="utf-8")
    worker_proc = subprocess.Popen(
        [
            "uv",
            "run",
            "--project",
            str(scheduler_repo_dir),
            "--quiet",
            "--no-sync",
            "python",
            str(scheduler_repo_dir / "worker.py"),
        ],
        cwd=str(worker_cwd),
        env=worker_env,
        stdout=worker_log,
        stderr=subprocess.STDOUT,
    )
    try:
        # Wait for real worker to heartbeat with accurate CVMFS advertisement
        deadline = time.time() + 20.0
        while time.time() < deadline:
            workers = client.list_workers()
            if workers and workers[0]["custom_attributes"].get("has_cvmfs") is True:
                assert (
                    synthetic_resonance_root.stem
                    in workers[0]["custom_attributes"]["cached_datasets"]
                )
                break
            time.sleep(0.5)
        else:
            pytest.fail("Worker did not register with expected CVMFS attributes")

        # 1) Shared-mount CVMFS route (2 shards)
        cvmfs_manifest = plan_range_manifest(
            run_id="docker_cvmfs_e2e",
            data_access_mode="shared_mount",
            execution_input_path=f"/mnt/cvmfs/cms_open_data/{synthetic_resonance_root.name}",
            total_entries=3000,
            num_shards=2,
            chunk_size=500,
            num_workers=1,
            fit_window=[2.9, 3.3],
            docker_image="cms-dimuon:latest",
            required_cpus=1.0,
            required_ram=1024.0,
            estimated_runtime=120,
            requirements=(
                "worker.has_cvmfs == True "
                f"and '{synthetic_resonance_root.stem}' in worker.cached_datasets"
            ),
        )
        cvmfs_ledger = tmp_path / "cvmfs_ledger.json"
        cvmfs_collected = tmp_path / "cvmfs_collected"

        submit_manifest(cvmfs_manifest, cvmfs_ledger, client)
        wait_for_run(cvmfs_manifest, cvmfs_ledger, client, poll_interval=1.0, timeout=120.0)
        cvmfs_col = collect_outputs(cvmfs_manifest, cvmfs_ledger, cvmfs_collected, client)
        assert cvmfs_col["complete"] is True, cvmfs_col

        cvmfs_merged_res = merge_and_finalize(
            manifest=cvmfs_manifest,
            shard_paths=[cvmfs_collected / s["output_filename"] for s in cvmfs_manifest["shards"]],
            merged_output_path=tmp_path / "cvmfs_merged.json",
            final_plot_path=tmp_path / "cvmfs_spec.png",
            final_json_path=tmp_path / "cvmfs_final.json",
            fit_plot_path=tmp_path / "cvmfs_fit.png",
            dimuon_cmd=dimuon_cmd,
        )

        # 2) Input-sandbox route (2 shards)
        sb_manifest = plan_range_manifest(
            run_id="docker_sandbox_e2e",
            data_access_mode="input_sandbox",
            host_input_path=synthetic_resonance_root,
            total_entries=3000,
            num_shards=2,
            chunk_size=500,
            num_workers=1,
            fit_window=[2.9, 3.3],
            docker_image="cms-dimuon:latest",
            required_cpus=1.0,
            required_ram=1024.0,
            estimated_runtime=120,
        )
        sb_ledger = tmp_path / "sb_ledger.json"
        sb_collected = tmp_path / "sb_collected"

        submit_manifest(sb_manifest, sb_ledger, client)
        wait_for_run(sb_manifest, sb_ledger, client, poll_interval=1.0, timeout=120.0)
        sb_col = collect_outputs(sb_manifest, sb_ledger, sb_collected, client)
        assert sb_col["complete"] is True, sb_col

        sb_merged_res = merge_and_finalize(
            manifest=sb_manifest,
            shard_paths=[sb_collected / s["output_filename"] for s in sb_manifest["shards"]],
            merged_output_path=tmp_path / "sb_merged.json",
            final_plot_path=tmp_path / "sb_spec.png",
            final_json_path=tmp_path / "sb_final.json",
            fit_plot_path=tmp_path / "sb_fit.png",
            dimuon_cmd=dimuon_cmd,
        )

        # Both Docker execution routes must produce identical histograms, sumw2, cutflows, and fits!
        m1 = json.loads((tmp_path / "cvmfs_merged.json").read_text(encoding="utf-8"))
        m2 = json.loads((tmp_path / "sb_merged.json").read_text(encoding="utf-8"))
        assert m1["baseline"] == m2["baseline"]
        assert m1["baseline"]["initial"] == 3000
        assert m1["pt_scan"] == m2["pt_scan"]
        for key in m1["histograms"]:
            np.testing.assert_array_equal(
                np.asarray(m1["histograms"][key]["counts"]),
                np.asarray(m2["histograms"][key]["counts"]),
            )
            np.testing.assert_array_equal(
                np.asarray(m1["histograms"][key]["sumw2"]),
                np.asarray(m2["histograms"][key]["sumw2"]),
            )
        assert np.isclose(
            cvmfs_merged_res["final_summary"]["cutflow"]["fit_summary"]["fitted_mass"],
            sb_merged_res["final_summary"]["cutflow"]["fit_summary"]["fitted_mass"],
            rtol=1e-9,
        )
    finally:
        worker_proc.terminate()
        try:
            worker_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker_proc.kill()
            worker_proc.wait(timeout=5)
        worker_log.close()
