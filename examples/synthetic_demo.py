"""End-to-end local synthetic multi-shard demo (no CERN network or scheduler required)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dimuon_distributed.cli import run_manifest_locally
from dimuon_distributed.manifest import plan_range_manifest, write_manifest
from dimuon_distributed.runner import run_dimuon


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local multi-shard synthetic dimuon demo")
    parser.add_argument("--work-dir", default="outputs/synthetic_demo")
    parser.add_argument("--num-events", type=int, default=3000)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--dimuon-cmd", default=None)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    root_file = work_dir / "synthetic_resonance.root"

    if not root_file.exists():
        run_dimuon(
            [
                "make-demo",
                "--resonance-sample",
                "--num-events",
                str(args.num_events),
                "--seed",
                "42",
                "--output",
                str(root_file),
            ],
            dimuon_cmd=args.dimuon_cmd,
        )

    manifest = plan_range_manifest(
        run_id="synthetic_local_demo",
        data_access_mode="local",
        host_input_path=root_file,
        total_entries=args.num_events,
        num_shards=args.num_shards,
        chunk_size=250,
        num_workers=1,
        fit_window=[2.9, 3.3],
    )
    manifest_path = write_manifest(manifest, work_dir / "manifest.json")
    result = run_manifest_locally(
        manifest,
        work_dir / "run",
        dimuon_cmd=args.dimuon_cmd,
    )
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "baseline": result["baseline"],
                "pt_scan": result["pt_scan"],
                "fit_summary": result["final_summary"]["cutflow"]["fit_summary"],
                "plots": result["final_summary"]["cutflow"]["plots"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
