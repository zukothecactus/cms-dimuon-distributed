"""Thin HTTP adapter and attempt ledger for Mini-HTCondor job submission and monitoring."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shlex
import tarfile
import time
import uuid
from typing import Any, Sequence

import requests

from dimuon_distributed.manifest import (
    format_threshold_value,
    validate_manifest,
    validate_safe_id,
)

TERMINAL_JOB_STATES = {"COMPLETED", "FAILED", "HELD", "REMOVED"}
RETRYABLE_STATES = {
    "FAILED",
    "HELD",
    "REMOVED",
    "SPOOLING",
    "UPLOAD_FAILED",
    "COLLECTION_FAILED",
}


class SandboxNotFoundError(FileNotFoundError):
    """Raised when GET /jobs/{job_id}/output returns HTTP 404."""


class MiniHTCondorClient:
    """Minimal REST client targeting Mini-HTCondor Master's documented HTTP API."""

    def __init__(self, master_url: str = "http://localhost:8000", timeout: float = 30.0):
        self.master_url = master_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def submit_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self.session.post(f"{self.master_url}/jobs", json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"POST /jobs failed ({resp.status_code}): {resp.text}")
        return resp.json()

    def upload_input_sandbox(self, job_id: str, file_paths: Sequence[str | Path]) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for item in file_paths:
                path = Path(item)
                if not path.is_file():
                    raise FileNotFoundError(f"Input sandbox file does not exist: {path}")
                tar.add(path, arcname=path.name)
        buf.seek(0)
        resp = self.session.post(
            f"{self.master_url}/jobs/{job_id}/input",
            files={"file": ("input.tar.gz", buf, "application/gzip")},
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"POST /jobs/{job_id}/input failed ({resp.status_code}): {resp.text}"
            )

    def get_job(self, job_id: str) -> dict[str, Any]:
        resp = self.session.get(f"{self.master_url}/jobs/{job_id}", timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"GET /jobs/{job_id} failed ({resp.status_code}): {resp.text}")
        return resp.json()

    def list_jobs(self) -> list[dict[str, Any]]:
        resp = self.session.get(f"{self.master_url}/status/jobs", timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"GET /status/jobs failed ({resp.status_code}): {resp.text}")
        return resp.json()

    def list_workers(self) -> list[dict[str, Any]]:
        resp = self.session.get(f"{self.master_url}/status/workers", timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"GET /status/workers failed ({resp.status_code}): {resp.text}")
        return resp.json()

    def job_action(self, job_id: str, action: str, reason: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"action": action}
        if reason is not None:
            body["reason"] = reason
        resp = self.session.post(
            f"{self.master_url}/jobs/{job_id}/action", json=body, timeout=self.timeout
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"POST /jobs/{job_id}/action ({action}) failed ({resp.status_code}): {resp.text}"
            )
        return resp.json()

    def download_output_sandbox(self, job_id: str, dest_path: str | Path) -> Path:
        resp = self.session.get(
            f"{self.master_url}/jobs/{job_id}/output", stream=True, timeout=self.timeout
        )
        if resp.status_code == 404:
            raise SandboxNotFoundError(f"Output sandbox not found for job {job_id} (HTTP 404)")
        if resp.status_code != 200:
            raise RuntimeError(
                f"GET /jobs/{job_id}/output failed ({resp.status_code}): {resp.text}"
            )
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=8192):
                handle.write(chunk)
        return dest


def build_shard_command(
    manifest: dict[str, Any],
    shard: dict[str, Any],
    *,
    dimuon_executable: str = "dimuon",
) -> str:
    """Construct a shell-quoted `dimuon shard ...` command string for Mini-HTCondor."""
    cfg = manifest["analysis_config"]
    thresholds_str = ",".join(format_threshold_value(t) for t in cfg["thresholds"])
    tokens = [
        dimuon_executable,
        "shard",
        "--shard-id",
        shard["shard_id"],
        "--input",
        shard["execution_input_path"],
        "--entry-start",
        str(shard["entry_start"]),
    ]
    if shard["entry_stop"] is not None:
        tokens.extend(["--entry-stop", str(shard["entry_stop"])])
    tokens.extend(
        [
            "--chunk-size",
            str(cfg["chunk_size"]),
            "--num-workers",
            str(cfg["num_workers"]),
            "--thresholds",
            thresholds_str,
            "--output",
            shard["output_filename"],
        ]
    )
    return shlex.join(tokens)


def make_attempt_job_id(run_id: str, shard_id: str, attempt: int) -> str:
    candidate = f"{run_id}-{shard_id}-a{attempt}"
    if len(candidate) <= 64:
        return validate_safe_id(candidate, "job_id")
    # Compact fallback preserving uniqueness and safe characters if run_id + shard_id is long
    suffix = f"-a{attempt}-{uuid.uuid4().hex[:8]}"
    prefix = f"{run_id[:24]}-{shard_id[:24]}"
    return validate_safe_id(f"{prefix}{suffix}", "job_id")


def init_ledger(manifest: dict[str, Any], master_url: str) -> dict[str, Any]:
    validate_manifest(manifest)
    return {
        "schema_version": 1,
        "run_id": manifest["run_id"],
        "master_url": master_url.rstrip("/"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "shards": {
            shard["shard_id"]: {
                "validated_output": None,
                "attempts": [],
            }
            for shard in manifest["shards"]
        },
    }


def load_ledger(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def save_ledger(ledger: dict[str, Any], path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(ledger, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def refresh_ledger(
    manifest: dict[str, Any],
    ledger_path: str | Path,
    client: MiniHTCondorClient,
) -> dict[str, Any]:
    """Refresh live Mini-HTCondor statuses for all latest shard attempts."""
    validate_manifest(manifest)
    ledger = load_ledger(ledger_path)
    if ledger.get("run_id") != manifest["run_id"]:
        raise ValueError(
            f"Ledger run_id {ledger.get('run_id')!r} does not match manifest {manifest['run_id']!r}"
        )

    for shard in manifest["shards"]:
        sid = shard["shard_id"]
        entry = ledger["shards"].setdefault(sid, {"validated_output": None, "attempts": []})
        if not entry["attempts"]:
            continue
        latest = entry["attempts"][-1]
        if latest.get("status") in ("UPLOAD_FAILED", "COLLECTION_FAILED"):
            continue
        try:
            remote = client.get_job(latest["job_id"])
            latest["status"] = remote["status"]
            latest["exit_code"] = remote.get("exit_code")
            latest["hold_reason"] = remote.get("hold_reason")
            latest["has_output_sandbox"] = remote.get("has_output_sandbox", False)
            latest["assigned_worker_id"] = remote.get("assigned_worker_id")
            latest["retry_count"] = remote.get("retry_count", 0)
        except Exception as exc:
            latest["poll_error"] = str(exc)

    save_ledger(ledger, ledger_path)
    return ledger


def submit_manifest(
    manifest: dict[str, Any],
    ledger_path: str | Path,
    client: MiniHTCondorClient,
    *,
    retry_failed: bool = False,
    submitter_id: str = "cms_dimuon_distributed",
    dimuon_executable: str = "dimuon",
) -> dict[str, Any]:
    """Submit initial or retry attempts for manifest shards via Mini-HTCondor HTTP API."""
    validate_manifest(manifest)
    ledger_file = Path(ledger_path)
    if ledger_file.exists():
        ledger = refresh_ledger(manifest, ledger_file, client)
    else:
        ledger = init_ledger(manifest, client.master_url)

    sched = manifest["scheduler_defaults"]
    submitted_job_ids: list[str] = []

    for shard in manifest["shards"]:
        sid = shard["shard_id"]
        entry = ledger["shards"].setdefault(sid, {"validated_output": None, "attempts": []})

        if entry.get("validated_output"):
            continue  # Never re-submit already-validated shards

        attempts = entry["attempts"]
        if attempts:
            if not retry_failed:
                continue
            latest_status = attempts[-1].get("status")
            if latest_status not in RETRYABLE_STATES:
                continue
            if latest_status == "SPOOLING":
                # Clean up stuck SPOOLING attempt before creating a fresh retry attempt
                try:
                    client.job_action(
                        attempts[-1]["job_id"],
                        "remove",
                        reason="Recovering stuck SPOOLING job before retry",
                    )
                    attempts[-1]["status"] = "REMOVED"
                except Exception:
                    pass

        attempt_num = len(attempts) + 1
        job_id = make_attempt_job_id(manifest["run_id"], sid, attempt_num)
        needs_input = shard["data_access_mode"] == "input_sandbox"
        command = build_shard_command(manifest, shard, dimuon_executable=dimuon_executable)

        payload = {
            "job_id": job_id,
            "docker_image": sched["docker_image"],
            "command": command,
            "status": "SPOOLING" if needs_input else "QUEUED",
            "required_cpus": sched["required_cpus"],
            "required_ram": sched["required_ram"],
            "requirements": sched["requirements"],
            "estimated_runtime": sched["estimated_runtime"],
            "has_input_sandbox": needs_input,
            "has_output_sandbox": True,
            "submitter_id": submitter_id,
            "custom_attributes": {
                "run_id": manifest["run_id"],
                "shard_id": sid,
                "attempt": attempt_num,
                "input_identity": shard["input_identity"],
            },
        }

        created = client.submit_job(payload)
        attempt_record: dict[str, Any] = {
            "attempt": attempt_num,
            "job_id": created["job_id"],
            "submitted_at": datetime.now(timezone.utc).isoformat(),
            "status": created["status"],
            "exit_code": None,
            "error": None,
        }
        attempts.append(attempt_record)

        if needs_input:
            try:
                client.upload_input_sandbox(created["job_id"], [shard["host_input_path"]])
                attempt_record["status"] = "QUEUED"
            except Exception as exc:
                attempt_record["status"] = "UPLOAD_FAILED"
                attempt_record["error"] = str(exc)
                # Remove the stuck SPOOLING job so it doesn't linger in Mini-HTCondor
                try:
                    client.job_action(
                        created["job_id"],
                        "remove",
                        reason="Input sandbox upload failed",
                    )
                except Exception:
                    pass
                save_ledger(ledger, ledger_file)
                raise

        submitted_job_ids.append(created["job_id"])
        save_ledger(ledger, ledger_file)

    return {"run_id": manifest["run_id"], "submitted_job_ids": submitted_job_ids, "ledger": ledger}


def wait_for_run(
    manifest: dict[str, Any],
    ledger_path: str | Path,
    client: MiniHTCondorClient,
    *,
    poll_interval: float = 1.0,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Poll Mini-HTCondor until every shard's latest attempt reaches a terminal state."""
    deadline = time.time() + timeout
    while True:
        ledger = refresh_ledger(manifest, ledger_path, client)
        all_done = True
        for shard in manifest["shards"]:
            entry = ledger["shards"][shard["shard_id"]]
            if entry.get("validated_output"):
                continue
            attempts = entry["attempts"]
            if not attempts:
                all_done = False
                break
            status = attempts[-1].get("status")
            if status not in TERMINAL_JOB_STATES and status not in (
                "UPLOAD_FAILED",
                "COLLECTION_FAILED",
            ):
                all_done = False
                break
        if all_done:
            return ledger
        if time.time() >= deadline:
            raise TimeoutError(f"Timed out after {timeout}s waiting for run {manifest['run_id']}")
        time.sleep(poll_interval)
