"""Subprocess wrapper for invoking the standalone cms-dimuon-analysis CLI."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Sequence


def parse_dimuon_cmd(dimuon_cmd: str | Sequence[str] | None = None) -> list[str]:
    """Resolve the dimuon CLI invocation command from arg, env, or default."""
    if dimuon_cmd is None:
        env_cmd = os.getenv("DIMUON_CMD", "").strip()
        if not env_cmd:
            return ["dimuon"]
        raw = env_cmd
    elif isinstance(dimuon_cmd, str):
        raw = dimuon_cmd.strip()
        if not raw:
            raise ValueError("dimuon_cmd must be non-empty")
    else:
        tokens = [str(tok) for tok in dimuon_cmd if str(tok)]
        if not tokens:
            raise ValueError("dimuon_cmd must be non-empty")
        return tokens

    tokens = shlex.split(raw, posix=(os.name != "nt"))
    # Strip surrounding quotes left by non-POSIX shlex.split on Windows
    cleaned = [
        tok[1:-1] if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"') else tok
        for tok in tokens
    ]
    if not cleaned:
        raise ValueError("dimuon_cmd resolved to an empty command")
    return cleaned


def run_dimuon(
    args: Sequence[str],
    dimuon_cmd: str | Sequence[str] | None = None,
    *,
    cwd: str | Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute the configured dimuon CLI with the given subcommand arguments."""
    base_cmd = parse_dimuon_cmd(dimuon_cmd)
    full_cmd = [*base_cmd, *[str(a) for a in args]]
    proc = subprocess.run(
        full_cmd,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"dimuon command failed (exit {proc.returncode}): {full_cmd}\n"
            f"STDOUT: {proc.stdout.strip()}\nSTDERR: {proc.stderr.strip()}"
        )
    return proc


def inspect_local_entry_count(
    input_path: str | Path,
    dimuon_cmd: str | Sequence[str] | None = None,
) -> int:
    """Discover tree_entries_total for a local ROOT file via `dimuon inspect`."""
    proc = run_dimuon(
        ["inspect", "--input", str(input_path), "--entries", "1"],
        dimuon_cmd=dimuon_cmd,
        check=True,
    )
    payload = json.loads(proc.stdout)
    total = payload.get("tree_entries_total")
    if type(total) is not int or total < 0:
        raise ValueError(f"Unexpected inspect output missing integer tree_entries_total: {payload}")
    return total
