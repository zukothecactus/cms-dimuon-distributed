"""Versioned shard manifest planning and validation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

from dimuon_distributed.runner import inspect_local_entry_count

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0)
DATA_ACCESS_MODES: tuple[str, ...] = ("shared_mount", "input_sandbox", "local")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_safe_id(value: Any, label: str = "identifier") -> str:
    if not isinstance(value, str) or not SAFE_ID_RE.match(value) or ".." in value:
        raise ValueError(
            f"Invalid {label} {value!r}: must match {SAFE_ID_RE.pattern} without '..'"
        )
    return value


def format_threshold_value(threshold: float) -> str:
    value = float(threshold)
    if value.is_integer():
        return str(int(round(value)))
    return f"{value:g}"


def format_threshold_key(threshold: float) -> str:
    return f"pt_min_{format_threshold_value(threshold)}_GeV"


def normalize_thresholds(thresholds: Sequence[float] | None) -> list[float]:
    raw = list(DEFAULT_THRESHOLDS) if thresholds is None else list(thresholds)
    if not raw:
        raise ValueError("thresholds must be non-empty")
    normalized: list[float] = []
    seen_keys: set[str] = set()
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"Threshold must be numeric, got {item!r}")
        value = float(item)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Threshold must be finite and non-negative, got {item!r}")
        key = format_threshold_key(value)
        if key in seen_keys:
            raise ValueError(f"Duplicate threshold {item!r}")
        seen_keys.add(key)
        normalized.append(value)
    normalized.sort()
    return normalized


def _validate_fit_window(fit_window: Sequence[float] | None) -> list[float] | None:
    if fit_window is None:
        return None
    if not isinstance(fit_window, (list, tuple)) or len(fit_window) != 2:
        raise ValueError("fit_window must be a 2-element [fit_min, fit_max] sequence")
    low, high = float(fit_window[0]), float(fit_window[1])
    if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
        raise ValueError(f"Invalid fit_window {fit_window!r}: require finite fit_min < fit_max")
    return [low, high]


def _default_scheduler_config(
    *,
    docker_image: str = "cms-dimuon:latest",
    required_cpus: float = 1.0,
    required_ram: float = 1024.0,
    estimated_runtime: int = 600,
    requirements: str | None = None,
) -> dict[str, Any]:
    default_req = (
        "worker.offered_cpus_available >= job.required_cpus "
        "and worker.offered_ram_available >= job.required_ram"
    )
    return {
        "docker_image": docker_image,
        "required_cpus": float(required_cpus),
        "required_ram": float(required_ram),
        "estimated_runtime": int(estimated_runtime),
        "requirements": requirements if requirements is not None else default_req,
    }


def plan_range_manifest(
    *,
    run_id: str,
    data_access_mode: str,
    host_input_path: str | Path | None = None,
    execution_input_path: str | None = None,
    input_identity: str | None = None,
    entry_start: int = 0,
    entry_stop: int | None = None,
    total_entries: int | None = None,
    num_shards: int | None = None,
    entries_per_shard: int | None = None,
    chunk_size: int = 1000,
    num_workers: int = 1,
    thresholds: Sequence[float] | None = None,
    fit_window: Sequence[float] | None = None,
    docker_image: str = "cms-dimuon:latest",
    required_cpus: float = 1.0,
    required_ram: float = 1024.0,
    estimated_runtime: int = 600,
    requirements: str | None = None,
    dimuon_cmd: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Create a manifest splitting one ROOT input across contiguous entry ranges."""
    validate_safe_id(run_id, "run_id")
    if data_access_mode not in DATA_ACCESS_MODES:
        raise ValueError(f"data_access_mode must be one of {DATA_ACCESS_MODES}")

    host_path_str: str | None = None
    if host_input_path is not None:
        host_path_str = str(Path(host_input_path).resolve())

    if data_access_mode == "input_sandbox":
        if host_path_str is None:
            raise ValueError("input_sandbox mode requires host_input_path")
        exec_path = execution_input_path or f"/workspace/{Path(host_path_str).name}"
    elif data_access_mode == "local":
        if host_path_str is None:
            raise ValueError("local mode requires host_input_path")
        exec_path = execution_input_path or host_path_str
    else:  # shared_mount
        if not execution_input_path:
            raise ValueError("shared_mount mode requires execution_input_path")
        exec_path = execution_input_path

    logical_id = input_identity or Path(exec_path).name

    if type(entry_start) is not int or entry_start < 0:
        raise ValueError(f"entry_start must be a non-negative integer, got {entry_start!r}")

    if entry_stop is not None and total_entries is not None:
        raise ValueError("Specify either entry_stop or total_entries, not both")

    if entry_stop is not None:
        resolved_stop = entry_stop
    elif total_entries is not None:
        if type(total_entries) is not int or total_entries <= 0:
            raise ValueError("total_entries must be a positive integer")
        resolved_stop = entry_start + total_entries
    else:
        if host_path_str is None:
            raise ValueError(
                "Cannot discover entry count without host_input_path; pass --total-entries or --entry-stop"
            )
        discovered_total = inspect_local_entry_count(host_path_str, dimuon_cmd=dimuon_cmd)
        resolved_stop = discovered_total

    if type(resolved_stop) is not int or resolved_stop <= entry_start:
        raise ValueError(
            f"Invalid entry range [{entry_start}, {resolved_stop}): require entry_start < entry_stop"
        )

    span = resolved_stop - entry_start
    if (num_shards is None) == (entries_per_shard is None):
        raise ValueError("Specify exactly one of num_shards or entries_per_shard")

    ranges: list[tuple[int, int]] = []
    if num_shards is not None:
        if type(num_shards) is not int or num_shards <= 0:
            raise ValueError("num_shards must be a positive integer")
        if num_shards > span:
            raise ValueError(
                f"num_shards ({num_shards}) cannot exceed entry range length ({span})"
            )
        base, rem = divmod(span, num_shards)
        cursor = entry_start
        for idx in range(num_shards):
            size = base + (1 if idx < rem else 0)
            ranges.append((cursor, cursor + size))
            cursor += size
    else:
        assert entries_per_shard is not None
        if type(entries_per_shard) is not int or entries_per_shard <= 0:
            raise ValueError("entries_per_shard must be a positive integer")
        cursor = entry_start
        while cursor < resolved_stop:
            nxt = min(cursor + entries_per_shard, resolved_stop)
            ranges.append((cursor, nxt))
            cursor = nxt

    shards = []
    for idx, (s_start, s_stop) in enumerate(ranges):
        shard_id = f"shard_{idx:03d}"
        shards.append(
            {
                "shard_id": shard_id,
                "data_access_mode": data_access_mode,
                "host_input_path": host_path_str,
                "execution_input_path": exec_path,
                "input_identity": logical_id,
                "entry_start": s_start,
                "entry_stop": s_stop,
                "output_filename": f"shard_{shard_id}.json",
            }
        )

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_config": {
            "chunk_size": int(chunk_size),
            "num_workers": int(num_workers),
            "thresholds": normalize_thresholds(thresholds),
            "fit_window": _validate_fit_window(fit_window),
        },
        "scheduler_defaults": _default_scheduler_config(
            docker_image=docker_image,
            required_cpus=required_cpus,
            required_ram=required_ram,
            estimated_runtime=estimated_runtime,
            requirements=requirements,
        ),
        "shards": shards,
    }
    return validate_manifest(manifest)


def plan_whole_file_manifest(
    *,
    run_id: str,
    files: Sequence[dict[str, Any]],
    data_access_mode: str,
    chunk_size: int = 1000,
    num_workers: int = 1,
    thresholds: Sequence[float] | None = None,
    fit_window: Sequence[float] | None = None,
    docker_image: str = "cms-dimuon:latest",
    required_cpus: float = 1.0,
    required_ram: float = 1024.0,
    estimated_runtime: int = 600,
    requirements: str | None = None,
) -> dict[str, Any]:
    """Create a manifest assigning one whole ROOT file per shard without host-side ROOT reads."""
    validate_safe_id(run_id, "run_id")
    if data_access_mode not in DATA_ACCESS_MODES:
        raise ValueError(f"data_access_mode must be one of {DATA_ACCESS_MODES}")
    if not files:
        raise ValueError("files must be non-empty")

    shards = []
    for idx, spec in enumerate(files):
        shard_id = spec.get("shard_id") or f"file_{idx:03d}"
        validate_safe_id(shard_id, "shard_id")
        host_raw = spec.get("host_input_path")
        host_path_str = str(Path(host_raw).resolve()) if host_raw is not None else None
        exec_raw = spec.get("execution_input_path")

        if data_access_mode == "input_sandbox":
            if host_path_str is None:
                raise ValueError(f"Shard {shard_id}: input_sandbox mode requires host_input_path")
            exec_path = exec_raw or f"/workspace/{Path(host_path_str).name}"
        elif data_access_mode == "local":
            if host_path_str is None:
                raise ValueError(f"Shard {shard_id}: local mode requires host_input_path")
            exec_path = exec_raw or host_path_str
        else:
            if not exec_raw:
                raise ValueError(
                    f"Shard {shard_id}: shared_mount mode requires execution_input_path"
                )
            exec_path = exec_raw

        logical_id = spec.get("input_identity") or Path(exec_path).name
        shards.append(
            {
                "shard_id": shard_id,
                "data_access_mode": data_access_mode,
                "host_input_path": host_path_str,
                "execution_input_path": exec_path,
                "input_identity": logical_id,
                "entry_start": 0,
                "entry_stop": None,
                "output_filename": f"shard_{shard_id}.json",
            }
        )

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_config": {
            "chunk_size": int(chunk_size),
            "num_workers": int(num_workers),
            "thresholds": normalize_thresholds(thresholds),
            "fit_window": _validate_fit_window(fit_window),
        },
        "scheduler_defaults": _default_scheduler_config(
            docker_image=docker_image,
            required_cpus=required_cpus,
            required_ram=required_ram,
            estimated_runtime=estimated_runtime,
            requirements=requirements,
        ),
        "shards": shards,
    }
    return validate_manifest(manifest)


def validate_manifest(manifest: Any) -> dict[str, Any]:
    """Validate manifest schema, IDs, config, and reject overlapping ranges on the same input."""
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema_version {manifest.get('schema_version')!r}"
        )
    validate_safe_id(manifest.get("run_id"), "run_id")

    cfg = manifest.get("analysis_config")
    if not isinstance(cfg, dict):
        raise ValueError("manifest.analysis_config must be an object")
    chunk_size = cfg.get("chunk_size")
    num_workers = cfg.get("num_workers")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("analysis_config.chunk_size must be a positive integer")
    if type(num_workers) is not int or num_workers < 1:
        raise ValueError("analysis_config.num_workers must be an integer >= 1")
    normalize_thresholds(cfg.get("thresholds"))
    _validate_fit_window(cfg.get("fit_window"))

    sched = manifest.get("scheduler_defaults")
    if not isinstance(sched, dict):
        raise ValueError("manifest.scheduler_defaults must be an object")
    if not isinstance(sched.get("docker_image"), str) or not sched["docker_image"].strip():
        raise ValueError("scheduler_defaults.docker_image must be a non-empty string")
    if isinstance(sched.get("required_cpus"), bool) or float(sched.get("required_cpus", 0)) <= 0:
        raise ValueError("scheduler_defaults.required_cpus must be > 0")
    if isinstance(sched.get("required_ram"), bool) or float(sched.get("required_ram", 0)) <= 0:
        raise ValueError("scheduler_defaults.required_ram must be > 0")
    if type(sched.get("estimated_runtime")) is not int or sched["estimated_runtime"] <= 0:
        raise ValueError("scheduler_defaults.estimated_runtime must be a positive integer")

    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("manifest.shards must be a non-empty list")

    seen_shard_ids: set[str] = set()
    seen_outputs: set[str] = set()
    ranges_by_input: dict[str, list[tuple[int, int | None, str]]] = {}

    for shard in shards:
        if not isinstance(shard, dict):
            raise ValueError("Each shard entry must be an object")
        sid = validate_safe_id(shard.get("shard_id"), "shard_id")
        if sid in seen_shard_ids:
            raise ValueError(f"Duplicate shard_id in manifest: {sid!r}")
        seen_shard_ids.add(sid)

        out_name = validate_safe_id(shard.get("output_filename"), "output_filename")
        if out_name in seen_outputs:
            raise ValueError(f"Duplicate output_filename in manifest: {out_name!r}")
        seen_outputs.add(out_name)

        mode = shard.get("data_access_mode")
        if mode not in DATA_ACCESS_MODES:
            raise ValueError(f"Shard {sid}: invalid data_access_mode {mode!r}")

        exec_path = shard.get("execution_input_path")
        if not isinstance(exec_path, str) or not exec_path.strip():
            raise ValueError(f"Shard {sid}: execution_input_path must be a non-empty string")

        host_path = shard.get("host_input_path")
        if mode in ("input_sandbox", "local") and (
            not isinstance(host_path, str) or not host_path.strip()
        ):
            raise ValueError(f"Shard {sid}: {mode} mode requires host_input_path")

        start = shard.get("entry_start")
        stop = shard.get("entry_stop")
        if type(start) is not int or start < 0:
            raise ValueError(f"Shard {sid}: entry_start must be a non-negative integer")
        if stop is not None:
            if type(stop) is not int or stop <= start:
                raise ValueError(
                    f"Shard {sid}: entry_stop ({stop!r}) must be an integer > entry_start ({start})"
                )

        # Group by physical input identity so overlapping ranges on the same file are rejected
        input_key = host_path if (mode in ("input_sandbox", "local") and host_path) else exec_path
        ranges_by_input.setdefault(input_key, []).append((start, stop, sid))

    for input_key, intervals in ranges_by_input.items():
        if len(intervals) <= 1:
            continue
        if any(stop is None for _, stop, _ in intervals):
            raise ValueError(
                f"Overlapping shard assignment on input {input_key!r}: "
                f"whole-file shard cannot be combined with other shards on the same input"
            )
        sorted_intervals = sorted(intervals, key=lambda item: (item[0], item[1]))
        for prev, curr in zip(sorted_intervals, sorted_intervals[1:]):
            if curr[0] < prev[1]:
                raise ValueError(
                    f"Overlapping entry ranges on input {input_key!r}: "
                    f"{prev[2]} [{prev[0]}, {prev[1]}) overlaps {curr[2]} [{curr[0]}, {curr[1]})"
                )

    return manifest


def write_manifest(manifest: dict[str, Any], path: str | Path, *, overwrite: bool = False) -> Path:
    validate_manifest(manifest)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with dest.open(mode, encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return dest


def load_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    return validate_manifest(data)
