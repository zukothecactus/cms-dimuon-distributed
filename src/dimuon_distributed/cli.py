"""CLI for cms-dimuon-distributed: plan, submit, status, collect, merge, and run-local."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

from dimuon_distributed.collector import collect_outputs, validate_shard_artifact_against_manifest
from dimuon_distributed.manifest import (
    DATA_ACCESS_MODES,
    format_threshold_value,
    load_manifest,
    plan_range_manifest,
    plan_whole_file_manifest,
    write_manifest,
)
from dimuon_distributed.merger import merge_and_finalize
from dimuon_distributed.runner import run_dimuon
from dimuon_distributed.scheduler import (
    MiniHTCondorClient,
    refresh_ledger,
    submit_manifest,
    wait_for_run,
)


def _parse_thresholds(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--thresholds must be a non-empty comma-separated list")
    return [float(p) for p in parts]


def _parse_fit_window(fit_min: float | None, fit_max: float | None) -> list[float] | None:
    if (fit_min is None) != (fit_max is None):
        raise ValueError("Both --fit-min and --fit-max must be supplied together")
    if fit_min is not None and fit_max is not None:
        return [fit_min, fit_max]
    return None


def _default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")


def run_manifest_locally(
    manifest: dict[str, Any],
    work_dir: str | Path,
    *,
    dimuon_cmd: str | None = None,
    fit_window: list[float] | None = None,
) -> dict[str, Any]:
    """Execute every shard locally via the dimuon CLI, validate, merge, and finalize."""
    root = Path(work_dir)
    shards_dir = root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    cfg = manifest["analysis_config"]
    thresholds_str = ",".join(format_threshold_value(t) for t in cfg["thresholds"])

    shard_paths: list[Path] = []
    for shard in manifest["shards"]:
        out_path = shards_dir / shard["output_filename"]
        input_path = shard["host_input_path"] or shard["execution_input_path"]
        args = [
            "shard",
            "--shard-id",
            shard["shard_id"],
            "--input",
            input_path,
            "--entry-start",
            str(shard["entry_start"]),
        ]
        if shard["entry_stop"] is not None:
            args.extend(["--entry-stop", str(shard["entry_stop"])])
        args.extend(
            [
                "--chunk-size",
                str(cfg["chunk_size"]),
                "--num-workers",
                str(cfg["num_workers"]),
                "--thresholds",
                thresholds_str,
                "--output",
                str(out_path),
            ]
        )
        run_dimuon(args, dimuon_cmd=dimuon_cmd, check=True)
        with out_path.open(encoding="utf-8") as handle:
            artifact = json.load(handle)
        # Validate against manifest (aligning execution_input_path when host path was used)
        local_shard = {**shard, "execution_input_path": input_path}
        validate_shard_artifact_against_manifest(artifact, manifest, local_shard)
        shard_paths.append(out_path)

    # Align manifest execution_input_path if local execution used host_input_path
    local_manifest = {
        **manifest,
        "shards": [
            {**s, "execution_input_path": s["host_input_path"] or s["execution_input_path"]}
            for s in manifest["shards"]
        ],
    }

    return merge_and_finalize(
        manifest=local_manifest,
        shard_paths=shard_paths,
        merged_output_path=root / "merged.json",
        final_plot_path=root / "final_spectrum.png",
        final_json_path=root / "final_summary.json",
        fit_plot_path=root / "final_fit_spectrum.png" if (fit_window or cfg.get("fit_window")) else None,
        fit_window=fit_window,
        dimuon_cmd=dimuon_cmd,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Orchestrate distributed CMS dimuon analysis shards on Mini-HTCondor"
    )
    parser.add_argument(
        "--dimuon-cmd",
        default=None,
        help="Command to invoke cms-dimuon-analysis CLI (or set DIMUON_CMD env var)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Generate a validated shard manifest JSON")
    p_plan.add_argument("--run-id", default=None, help="Unique run identifier")
    p_plan.add_argument("--mode", choices=DATA_ACCESS_MODES, default="input_sandbox")
    p_plan.add_argument(
        "--whole-file",
        action="store_true",
        help="Assign one whole file per shard (pass multiple --host-input or --exec-input values)",
    )
    p_plan.add_argument("--host-input", action="append", default=[], help="Host ROOT file path")
    p_plan.add_argument(
        "--exec-input",
        action="append",
        default=[],
        help="Container/worker ROOT file path (e.g. /mnt/cvmfs/cms_open_data/...)",
    )
    p_plan.add_argument("--entry-start", type=int, default=0)
    p_plan.add_argument("--entry-stop", type=int, default=None)
    p_plan.add_argument("--total-entries", type=int, default=None)
    p_plan.add_argument("--num-shards", type=int, default=None)
    p_plan.add_argument("--entries-per-shard", type=int, default=None)
    p_plan.add_argument("--chunk-size", type=int, default=1000)
    p_plan.add_argument("--num-workers", type=int, default=1)
    p_plan.add_argument("--thresholds", default=None)
    p_plan.add_argument("--fit-min", type=float, default=None)
    p_plan.add_argument("--fit-max", type=float, default=None)
    p_plan.add_argument("--docker-image", default="cms-dimuon:latest")
    p_plan.add_argument("--cpus", type=float, default=1.0)
    p_plan.add_argument("--ram", type=float, default=1024.0)
    p_plan.add_argument("--estimated-runtime", type=int, default=600)
    p_plan.add_argument("--requirements", default=None)
    p_plan.add_argument("--output", required=True, help="Output manifest JSON path")

    # submit
    p_sub = sub.add_parser("submit", help="Submit manifest shards to Mini-HTCondor")
    p_sub.add_argument("--manifest", required=True)
    p_sub.add_argument("--ledger", required=True, help="Path to run_state.json ledger")
    p_sub.add_argument("--master-url", default="http://localhost:8000")
    p_sub.add_argument("--retry-failed", action="store_true")
    p_sub.add_argument("--submitter-id", default="cms_dimuon_distributed")
    p_sub.add_argument("--wait", action="store_true", help="Wait until all jobs finish")
    p_sub.add_argument("--timeout", type=float, default=300.0)

    # status
    p_stat = sub.add_parser("status", help="Refresh and print shard/job status from Master")
    p_stat.add_argument("--manifest", required=True)
    p_stat.add_argument("--ledger", required=True)
    p_stat.add_argument("--master-url", default="http://localhost:8000")

    # collect
    p_col = sub.add_parser("collect", help="Download and validate completed shard outputs")
    p_col.add_argument("--manifest", required=True)
    p_col.add_argument("--ledger", required=True)
    p_col.add_argument("--output-dir", required=True)
    p_col.add_argument("--master-url", default="http://localhost:8000")

    # merge
    p_mrg = sub.add_parser("merge", help="Merge validated shards and run final fit/plots")
    p_mrg.add_argument("--manifest", required=True)
    p_mrg.add_argument("--shards-dir", required=True, help="Directory containing validated shard JSONs")
    p_mrg.add_argument("--merged-json", required=True)
    p_mrg.add_argument("--output-plot", required=True)
    p_mrg.add_argument("--fit-plot", default=None)
    p_mrg.add_argument("--output-json", required=True)
    p_mrg.add_argument("--fit-min", type=float, default=None)
    p_mrg.add_argument("--fit-max", type=float, default=None)

    # run-local
    p_loc = sub.add_parser(
        "run-local", help="Execute manifest shards locally via dimuon CLI, merge, and finalize"
    )
    p_loc.add_argument("--manifest", required=True)
    p_loc.add_argument("--work-dir", required=True)
    p_loc.add_argument("--fit-min", type=float, default=None)
    p_loc.add_argument("--fit-max", type=float, default=None)

    args = parser.parse_args(argv)

    try:
        if args.command == "plan":
            run_id = args.run_id or _default_run_id()
            thresholds = _parse_thresholds(args.thresholds)
            fit_window = _parse_fit_window(args.fit_min, args.fit_max)
            if args.whole_file:
                count = max(len(args.host_input), len(args.exec_input))
                if count == 0:
                    raise ValueError("--whole-file requires at least one --host-input or --exec-input")
                file_specs: list[dict[str, Any]] = []
                for idx in range(count):
                    spec: dict[str, Any] = {}
                    if idx < len(args.host_input):
                        spec["host_input_path"] = args.host_input[idx]
                    if idx < len(args.exec_input):
                        spec["execution_input_path"] = args.exec_input[idx]
                    file_specs.append(spec)
                manifest = plan_whole_file_manifest(
                    run_id=run_id,
                    files=file_specs,
                    data_access_mode=args.mode,
                    chunk_size=args.chunk_size,
                    num_workers=args.num_workers,
                    thresholds=thresholds,
                    fit_window=fit_window,
                    docker_image=args.docker_image,
                    required_cpus=args.cpus,
                    required_ram=args.ram,
                    estimated_runtime=args.estimated_runtime,
                    requirements=args.requirements,
                )
            else:
                if len(args.host_input) > 1 or len(args.exec_input) > 1:
                    raise ValueError("Range mode accepts at most one --host-input and one --exec-input")
                manifest = plan_range_manifest(
                    run_id=run_id,
                    data_access_mode=args.mode,
                    host_input_path=args.host_input[0] if args.host_input else None,
                    execution_input_path=args.exec_input[0] if args.exec_input else None,
                    entry_start=args.entry_start,
                    entry_stop=args.entry_stop,
                    total_entries=args.total_entries,
                    num_shards=args.num_shards,
                    entries_per_shard=args.entries_per_shard,
                    chunk_size=args.chunk_size,
                    num_workers=args.num_workers,
                    thresholds=thresholds,
                    fit_window=fit_window,
                    docker_image=args.docker_image,
                    required_cpus=args.cpus,
                    required_ram=args.ram,
                    estimated_runtime=args.estimated_runtime,
                    requirements=args.requirements,
                    dimuon_cmd=args.dimuon_cmd,
                )
            dest = write_manifest(manifest, args.output)
            print(
                json.dumps(
                    {
                        "status": "planned",
                        "run_id": manifest["run_id"],
                        "manifest": str(dest),
                        "num_shards": len(manifest["shards"]),
                    },
                    indent=2,
                )
            )
        elif args.command == "submit":
            manifest = load_manifest(args.manifest)
            client = MiniHTCondorClient(args.master_url)
            res = submit_manifest(
                manifest,
                args.ledger,
                client,
                retry_failed=args.retry_failed,
                submitter_id=args.submitter_id,
            )
            if args.wait:
                wait_for_run(manifest, args.ledger, client, timeout=args.timeout)
            print(
                json.dumps(
                    {
                        "status": "submitted",
                        "run_id": res["run_id"],
                        "submitted_count": len(res["submitted_job_ids"]),
                        "submitted_job_ids": res["submitted_job_ids"],
                        "ledger": args.ledger,
                    },
                    indent=2,
                )
            )
        elif args.command == "status":
            manifest = load_manifest(args.manifest)
            client = MiniHTCondorClient(args.master_url)
            ledger = refresh_ledger(manifest, args.ledger, client)
            summary = {
                sid: {
                    "validated": bool(info.get("validated_output")),
                    "attempts": len(info.get("attempts") or []),
                    "latest_status": (info["attempts"][-1]["status"] if info["attempts"] else "UNSUBMITTED"),
                    "latest_job_id": (info["attempts"][-1]["job_id"] if info["attempts"] else None),
                }
                for sid, info in ledger["shards"].items()
            }
            print(json.dumps({"run_id": manifest["run_id"], "shards": summary}, indent=2))
        elif args.command == "collect":
            manifest = load_manifest(args.manifest)
            client = MiniHTCondorClient(args.master_url)
            report = collect_outputs(manifest, args.ledger, args.output_dir, client)
            print(json.dumps(report, indent=2))
            return 0 if report["complete"] else 1
        elif args.command == "merge":
            manifest = load_manifest(args.manifest)
            shards_root = Path(args.shards_dir)
            shard_paths = [shards_root / s["output_filename"] for s in manifest["shards"]]
            fit_window = _parse_fit_window(args.fit_min, args.fit_max)
            report = merge_and_finalize(
                manifest=manifest,
                shard_paths=shard_paths,
                merged_output_path=args.merged_json,
                final_plot_path=args.output_plot,
                final_json_path=args.output_json,
                fit_plot_path=args.fit_plot,
                fit_window=fit_window,
                dimuon_cmd=args.dimuon_cmd,
            )
            print(json.dumps(report, indent=2))
        elif args.command == "run-local":
            manifest = load_manifest(args.manifest)
            fit_window = _parse_fit_window(args.fit_min, args.fit_max)
            report = run_manifest_locally(
                manifest,
                args.work_dir,
                dimuon_cmd=args.dimuon_cmd,
                fit_window=fit_window,
            )
            print(json.dumps(report, indent=2))
    except Exception as exc:
        print(
            json.dumps({"status": "error", "error_type": type(exc).__name__, "message": str(exc)}),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
