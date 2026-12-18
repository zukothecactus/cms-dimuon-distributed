"""Retry-safe collection and strict validation of shard outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tarfile
import tempfile
import uuid
from typing import Any

import numpy as np

from dimuon_distributed.manifest import (
    format_threshold_key,
    normalize_thresholds,
    validate_manifest,
)
from dimuon_distributed.scheduler import (
    MiniHTCondorClient,
    SandboxNotFoundError,
    refresh_ledger,
    save_ledger,
)

EXPECTED_INTERMEDIATE_SCHEMA_VERSION = 1
REQUIRED_BASELINE_KEYS = ("initial", "exactly_two_muons", "opposite_charge")


def validate_shard_artifact_against_manifest(
    artifact: Any,
    manifest: dict[str, Any],
    shard: dict[str, Any],
) -> dict[str, Any]:
    """Strictly verify that a shard JSON output matches the manifest specification."""
    if not isinstance(artifact, dict):
        raise ValueError("Shard artifact must be a JSON object")
    if artifact.get("schema_version") != EXPECTED_INTERMEDIATE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported shard schema_version {artifact.get('schema_version')!r}"
        )
    if artifact.get("artifact_kind") != "shard":
        raise ValueError(f"Expected artifact_kind='shard', got {artifact.get('artifact_kind')!r}")

    expected_sid = shard["shard_id"]
    if artifact.get("shard_id") != expected_sid:
        raise ValueError(
            f"Shard ID mismatch: expected {expected_sid!r}, got {artifact.get('shard_id')!r}"
        )

    expected_exec_input = shard["execution_input_path"]
    if artifact.get("input_path") != expected_exec_input:
        raise ValueError(
            f"Shard {expected_sid}: input_path mismatch: expected {expected_exec_input!r}, "
            f"got {artifact.get('input_path')!r}"
        )

    if artifact.get("entry_start") != shard["entry_start"]:
        raise ValueError(
            f"Shard {expected_sid}: entry_start mismatch: expected {shard['entry_start']!r}, "
            f"got {artifact.get('entry_start')!r}"
        )

    if artifact.get("entry_stop_requested") != shard["entry_stop"]:
        raise ValueError(
            f"Shard {expected_sid}: entry_stop_requested mismatch: "
            f"expected {shard['entry_stop']!r}, got {artifact.get('entry_stop_requested')!r}"
        )

    effective_stop = artifact.get("entry_stop_effective")
    tree_total = artifact.get("tree_entries_total")
    if type(effective_stop) is not int or type(tree_total) is not int or tree_total < 0:
        raise ValueError(f"Shard {expected_sid}: invalid entry_stop_effective or tree_entries_total")
    if effective_stop < shard["entry_start"] or effective_stop > tree_total:
        raise ValueError(f"Shard {expected_sid}: entry_stop_effective out of bounds")
    if shard["entry_stop"] is not None and effective_stop != shard["entry_stop"]:
        raise ValueError(
            f"Shard {expected_sid}: entry_stop_effective ({effective_stop}) "
            f"!= requested entry_stop ({shard['entry_stop']})"
        )

    cfg = manifest["analysis_config"]
    if artifact.get("chunk_size") != cfg["chunk_size"]:
        raise ValueError(
            f"Shard {expected_sid}: chunk_size mismatch: expected {cfg['chunk_size']}, "
            f"got {artifact.get('chunk_size')!r}"
        )

    expected_thresholds = normalize_thresholds(cfg["thresholds"])
    actual_thresholds = normalize_thresholds(artifact.get("thresholds"))
    if actual_thresholds != expected_thresholds:
        raise ValueError(
            f"Shard {expected_sid}: thresholds mismatch: expected {expected_thresholds}, "
            f"got {actual_thresholds}"
        )
    threshold_keys = [format_threshold_key(t) for t in expected_thresholds]

    raw_bins = artifact.get("mass_bins")
    if not isinstance(raw_bins, list) or len(raw_bins) < 2:
        raise ValueError(f"Shard {expected_sid}: invalid mass_bins")
    bins_arr = np.asarray(raw_bins, dtype=np.float64)
    if not np.all(np.isfinite(bins_arr)) or not np.all(np.diff(bins_arr) > 0):
        raise ValueError(f"Shard {expected_sid}: mass_bins must be finite and strictly increasing")
    nbins = len(bins_arr) - 1

    baseline = artifact.get("baseline")
    if not isinstance(baseline, dict):
        raise ValueError(f"Shard {expected_sid}: baseline must be an object")
    for key in REQUIRED_BASELINE_KEYS:
        val = baseline.get(key)
        if type(val) is not int or val < 0:
            raise ValueError(f"Shard {expected_sid}: baseline[{key!r}] must be non-negative int")
    expected_processed = effective_stop - shard["entry_start"]
    if baseline["initial"] != expected_processed:
        raise ValueError(
            f"Shard {expected_sid}: baseline.initial ({baseline['initial']}) != "
            f"expected processed entries ({expected_processed})"
        )
    if baseline["exactly_two_muons"] > baseline["initial"]:
        raise ValueError(f"Shard {expected_sid}: exactly_two_muons exceeds initial")
    if baseline["opposite_charge"] > baseline["exactly_two_muons"]:
        raise ValueError(f"Shard {expected_sid}: opposite_charge exceeds exactly_two_muons")

    pt_scan = artifact.get("pt_scan")
    if not isinstance(pt_scan, dict) or set(pt_scan.keys()) != set(threshold_keys):
        raise ValueError(f"Shard {expected_sid}: pt_scan keys do not match expected thresholds")
    for key in threshold_keys:
        val = pt_scan[key]
        if type(val) is not int or val < 0 or val > baseline["opposite_charge"]:
            raise ValueError(f"Shard {expected_sid}: invalid pt_scan[{key!r}]={val!r}")

    histograms = artifact.get("histograms")
    if not isinstance(histograms, dict) or set(histograms.keys()) != set(threshold_keys):
        raise ValueError(f"Shard {expected_sid}: histograms keys do not match expected thresholds")
    for key in threshold_keys:
        h = histograms[key]
        if not isinstance(h, dict) or "counts" not in h or "sumw2" not in h:
            raise ValueError(f"Shard {expected_sid}: histograms[{key!r}] missing counts/sumw2")
        counts = np.asarray(h["counts"], dtype=np.float64)
        w2 = np.asarray(h["sumw2"], dtype=np.float64)
        if counts.shape != (nbins,) or w2.shape != (nbins,):
            raise ValueError(f"Shard {expected_sid}: histograms[{key!r}] length != {nbins}")
        if not (np.all(np.isfinite(counts)) and np.all(counts >= 0.0)):
            raise ValueError(f"Shard {expected_sid}: histograms[{key!r}].counts invalid")
        if not (np.all(np.isfinite(w2)) and np.all(w2 >= 0.0)):
            raise ValueError(f"Shard {expected_sid}: histograms[{key!r}].sumw2 invalid")

    return artifact


def _write_exclusive_bytes(dest: Path, data: bytes) -> None:
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite validated output {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, dest)
            return
        except FileExistsError:
            raise FileExistsError(f"Refusing to overwrite validated output {dest}") from None
        except OSError:
            try:
                with dest.open("xb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError:
                raise FileExistsError(f"Refusing to overwrite validated output {dest}") from None
            except Exception:
                dest.unlink(missing_ok=True)
                raise
    finally:
        tmp.unlink(missing_ok=True)


def _extract_member_safely(tar_path: Path, expected_filename: str, extract_dir: Path) -> Path:
    with tarfile.open(tar_path, "r:gz") as tar:
        target_member = None
        for member in tar.getmembers():
            norm = Path(member.name)
            if norm.is_absolute() or ".." in norm.parts:
                raise ValueError(f"Unsafe path in output tarball: {member.name!r}")
            if member.isfile() and norm.as_posix().lstrip("./") == expected_filename:
                target_member = member
                break
        if target_member is None:
            raise FileNotFoundError(
                f"Expected shard output {expected_filename!r} not found in {tar_path.name}"
            )
        file_obj = tar.extractfile(target_member)
        if file_obj is None:
            raise ValueError(f"Unable to read {expected_filename!r} from {tar_path.name}")
        out_path = extract_dir / expected_filename
        out_path.write_bytes(file_obj.read())
        return out_path


def collect_outputs(
    manifest: dict[str, Any],
    ledger_path: str | Path,
    output_dir: str | Path,
    client: MiniHTCondorClient,
) -> dict[str, Any]:
    """Download, validate, and exclusively store completed shard outputs for a manifest."""
    validate_manifest(manifest)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    ledger = refresh_ledger(manifest, ledger_path, client)
    collected: list[str] = []
    already_validated: list[str] = []
    pending: list[str] = []
    errors: dict[str, str] = {}

    for shard in manifest["shards"]:
        sid = shard["shard_id"]
        entry = ledger["shards"].get(sid) or {"validated_output": None, "attempts": []}
        existing_valid = entry.get("validated_output")
        if existing_valid and Path(existing_valid).is_file():
            already_validated.append(sid)
            continue

        attempts = entry.get("attempts") or []
        if not attempts:
            pending.append(sid)
            continue

        latest = attempts[-1]
        status = latest.get("status")
        exit_code = latest.get("exit_code")
        if status in ("QUEUED", "ASSIGNED", "RUNNING", "VACATED", "SPOOLING", "FLOCKED"):
            pending.append(sid)
            continue
        if status != "COMPLETED" or exit_code != 0:
            errors[sid] = f"Latest attempt {latest['job_id']} status={status}, exit_code={exit_code}"
            continue

        dest_path = out_root / shard["output_filename"]
        if dest_path.exists():
            errors[sid] = (
                f"Refusing to overwrite existing unrecorded file {dest_path}; "
                f"remove or verify manually"
            )
            continue

        with tempfile.TemporaryDirectory(prefix=f"collect_{sid}_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            tar_path = tmp_path / f"{latest['job_id']}_out.tar.gz"
            try:
                client.download_output_sandbox(latest["job_id"], tar_path)
                extracted = _extract_member_safely(tar_path, shard["output_filename"], tmp_path)
                raw_bytes = extracted.read_bytes()
                artifact = json.loads(raw_bytes.decode("utf-8"))
                validate_shard_artifact_against_manifest(artifact, manifest, shard)
                _write_exclusive_bytes(dest_path, raw_bytes)
                entry["validated_output"] = str(dest_path.resolve())
                collected.append(sid)
            except SandboxNotFoundError as exc:
                latest["status"] = "COLLECTION_FAILED"
                latest["error"] = str(exc)
                errors[sid] = str(exc)
            except Exception as exc:
                latest["status"] = "COLLECTION_FAILED"
                latest["error"] = str(exc)
                errors[sid] = f"Validation/extraction failed for {latest['job_id']}: {exc}"

    save_ledger(ledger, ledger_path)
    return {
        "run_id": manifest["run_id"],
        "collected": collected,
        "already_validated": already_validated,
        "pending": pending,
        "errors": errors,
        "complete": (
            len(collected) + len(already_validated) == len(manifest["shards"])
            and not pending
            and not errors
        ),
    }
