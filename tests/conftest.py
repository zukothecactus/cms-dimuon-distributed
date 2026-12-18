import os
from pathlib import Path
import pytest

from dimuon_distributed.runner import run_dimuon

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def analysis_repo_dir() -> Path:
    path = Path(
        os.getenv("CMS_DIMUON_ANALYSIS_DIR", str(WORKSPACE_ROOT / "cms-dimuon-analysis"))
    ).resolve()
    assert (path / "pyproject.toml").is_file(), f"cms-dimuon-analysis not found at {path}"
    return path


@pytest.fixture(scope="session")
def scheduler_repo_dir() -> Path:
    path = Path(
        os.getenv("MINI_HTCONDOR_DIR", str(WORKSPACE_ROOT / "Mini-HTCondor"))
    ).resolve()
    assert (path / "master.py").is_file(), f"Mini-HTCondor not found at {path}"
    return path


@pytest.fixture(scope="session")
def dimuon_cmd(analysis_repo_dir: Path) -> list[str]:
    # Cross-venv subprocess invocation; avoids importing dimuon in-process.
    return [
        "uv",
        "run",
        "--project",
        str(analysis_repo_dir),
        "--quiet",
        "--no-sync",
        "python",
        "-m",
        "dimuon.cli",
    ]


@pytest.fixture(scope="session")
def synthetic_resonance_root(tmp_path_factory: pytest.TempPathFactory, dimuon_cmd: list[str]) -> Path:
    out_dir = tmp_path_factory.mktemp("synthetic_root")
    root_path = out_dir / "synthetic_resonance.root"
    run_dimuon(
        [
            "make-demo",
            "--resonance-sample",
            "--num-events",
            "3000",
            "--seed",
            "42",
            "--output",
            str(root_path),
        ],
        dimuon_cmd=dimuon_cmd,
    )
    return root_path
