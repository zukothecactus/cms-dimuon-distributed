"""Validate completeness, merge shard histograms/cutflows, and delegate finalization."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import uuid
from typing import Any, Sequence

import numpy as np

from dimuon_distributed.collector import (
    EXPECTED_INTERMEDIATE_SCHEMA_VERSION,
    REQUIRED_BASELINE_KEYS,
    validate_shard_artifact_against_manifest,
)
from dimuon_distributed.manifest import (
    format_threshold_key,
    normalize_thresholds,
    validate_manifest,
)
from dimuon_distributed.runner import run_dimuon


def _write_exclusive_json(dest: Path, payload: dict[str, Any], *, compact: bool = True) -> None:
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(payload, separators=(",", ":"), allow_nan=False)
        if compact
        else json.dumps(payload, indent=2, allow_nan=False)
    ) + "\n"
    tmp = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, dest)
            return
        except FileExistsError:
            raise FileExistsError(f"Refusing to overwrite {dest}") from None
        except OSError:
            try:
                with dest.open("x", encoding="utf-8") as handle:
                    handle.write(text)
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError:
                raise FileExistsError(f"Refusing to overwrite {dest}") from None
            except Exception:
                dest.unlink(missing_ok=True)
                raise
    finally:
        tmp.unlink(missing_ok=True)


def merge_shard_artifacts(
    manifest: dict[str, Any],
    shard_paths: Sequence[str | Path],
    merged_output_path: str | Path,
) -> dict[str, Any]:
    """Merge validated shard histograms and cutflows into a dimuon v1 merged artifact."""
    validate_manifest(manifest)
    out_path = Path(merged_output_path)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite {out_path}")

    expected_shards = {shard["shard_id"]: shard for shard in manifest["shards"]}
    cfg = manifest["analysis_config"]
    thresholds = normalize_thresholds(cfg["thresholds"])
    threshold_keys = [format_threshold_key(t) for t in thresholds]

    seen_shards: dict[str, dict[str, Any]] = {}
    shard_provenance: list[dict[str, Any]] = []

    for raw_path in shard_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Shard output file not found: {path}")
        try:
            with path.open(encoding="utf-8") as handle:
                artifact = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in shard output {path}: {exc}") from exc

        if not isinstance(artifact, dict) or "shard_id" not in artifact:
            raise ValueError(f"Shard output {path} missing 'shard_id'")
        sid = artifact["shard_id"]
        if sid not in expected_shards:
            raise ValueError(f"Unexpected shard_id {sid!r} in {path} (not in manifest)")
        if sid in seen_shards:
            raise ValueError(f"Duplicate shard output for shard_id {sid!r}")

        validate_shard_artifact_against_manifest(artifact, manifest, expected_shards[sid])
        seen_shards[sid] = artifact
        shard_provenance.append(
            {
                "shard_id": sid,
                "source_file": str(path),
                "input_path": artifact["input_path"],
                "entry_start": artifact["entry_start"],
                "entry_stop_requested": artifact["entry_stop_requested"],
                "entry_stop_effective": artifact["entry_stop_effective"],
                "tree_entries_total": artifact["tree_entries_total"],
                "events_initial": artifact["baseline"]["initial"],
            }
        )

    missing = sorted(set(expected_shards.keys()) - set(seen_shards.keys()))
    if missing:
        raise ValueError(f"Missing shard outputs required by manifest: {missing}")

    # Deterministic merge order matching manifest shard order
    ordered_ids = [shard["shard_id"] for shard in manifest["shards"]]
    ref_bins = np.asarray(seen_shards[ordered_ids[0]]["mass_bins"], dtype=np.float64)
    nbins = len(ref_bins) - 1

    total_baseline = {k: 0 for k in REQUIRED_BASELINE_KEYS}
    total_pt_scan = {k: 0 for k in threshold_keys}
    total_counts = {k: np.zeros(nbins, dtype=np.float64) for k in threshold_keys}
    total_sumw2 = {k: np.zeros(nbins, dtype=np.float64) for k in threshold_keys}

    for sid in ordered_ids:
        artifact = seen_shards[sid]
        bins = np.asarray(artifact["mass_bins"], dtype=np.float64)
        if not np.array_equal(bins, ref_bins):
            raise ValueError(f"Shard {sid!r} has incompatible mass_bins")

        for k in REQUIRED_BASELINE_KEYS:
            total_baseline[k] += int(artifact["baseline"][k])
        for k in threshold_keys:
            total_pt_scan[k] += int(artifact["pt_scan"][k])
            total_counts[k] += np.asarray(artifact["histograms"][k]["counts"], dtype=np.float64)
            total_sumw2[k] += np.asarray(artifact["histograms"][k]["sumw2"], dtype=np.float64)

    merged_artifact = {
        "schema_version": EXPECTED_INTERMEDIATE_SCHEMA_VERSION,
        "artifact_kind": "merged",
        "thresholds": thresholds,
        "mass_bins": ref_bins.tolist(),
        "baseline": total_baseline,
        "pt_scan": total_pt_scan,
        "histograms": {
            k: {
                "counts": total_counts[k].tolist(),
                "sumw2": total_sumw2[k].tolist(),
            }
            for k in threshold_keys
        },
        "metadata": {
            "run_id": manifest["run_id"],
            "merged_utc": datetime.now(timezone.utc).isoformat(),
            "shard_count": len(ordered_ids),
            "shards": shard_provenance,
        },
    }

    _write_exclusive_json(out_path, merged_artifact, compact=True)
    return merged_artifact


def merge_and_finalize(
    manifest: dict[str, Any],
    shard_paths: Sequence[str | Path],
    merged_output_path: str | Path,
    final_plot_path: str | Path,
    final_json_path: str | Path,
    *,
    fit_plot_path: str | Path | None = None,
    fit_window: Sequence[float] | None = None,
    dimuon_cmd: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Merge shard outputs and invoke `dimuon finalize` once for fitting and plotting."""
    merged = merge_shard_artifacts(manifest, shard_paths, merged_output_path)

    effective_fit = fit_window if fit_window is not None else manifest["analysis_config"].get("fit_window")
    args = [
        "finalize",
        "--input",
        str(merged_output_path),
        "--output-plot",
        str(final_plot_path),
        "--output-json",
        str(final_json_path),
    ]
    if fit_plot_path is not None:
        args.extend(["--fit-plot", str(fit_plot_path)])
    if effective_fit is not None:
        args.extend(["--fit-min", str(effective_fit[0]), "--fit-max", str(effective_fit[1])])

    run_dimuon(args, dimuon_cmd=dimuon_cmd, check=True)
    with Path(final_json_path).open(encoding="utf-8") as handle:
        final_summary = json.load(handle)

    return {
        "merged_path": str(merged_output_path),
        "final_json_path": str(final_json_path),
        "final_plot_path": str(final_plot_path),
        "baseline": merged["baseline"],
        "pt_scan": merged["pt_scan"],
        "final_summary": final_summary,
    }
