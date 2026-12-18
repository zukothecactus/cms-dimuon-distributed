import json
from pathlib import Path
import numpy as np
import pytest

from dimuon_distributed.cli import run_manifest_locally
from dimuon_distributed.manifest import plan_range_manifest
from dimuon_distributed.runner import run_dimuon


def test_single_machine_vs_multi_shard_equivalence_jpsi_and_z(
    synthetic_resonance_root: Path, dimuon_cmd: list[str], tmp_path: Path
):
    # 1. Single-machine reference via standalone `dimuon analyze` (J/Psi fit)
    analyze_json = tmp_path / "ref_analyze_jpsi.json"
    analyze_plot = tmp_path / "ref_analyze_jpsi.png"
    run_dimuon(
        [
            "analyze",
            "--input",
            str(synthetic_resonance_root),
            "--entry-start",
            "0",
            "--entry-stop",
            "3000",
            "--chunk-size",
            "500",
            "--num-workers",
            "1",
            "--fit-min",
            "2.9",
            "--fit-max",
            "3.3",
            "--output-plot",
            str(analyze_plot),
            "--output-json",
            str(analyze_json),
        ],
        dimuon_cmd=dimuon_cmd,
    )
    ref_analyze = json.loads(analyze_json.read_text(encoding="utf-8"))["cutflow"]

    # 2. Single-shard reference (full histograms + sumw2 + J/Psi fit)
    single_manifest = plan_range_manifest(
        run_id="ref_single_shard",
        data_access_mode="local",
        host_input_path=synthetic_resonance_root,
        total_entries=3000,
        num_shards=1,
        chunk_size=500,
        num_workers=1,
        fit_window=[2.9, 3.3],
    )
    single_res = run_manifest_locally(single_manifest, tmp_path / "single", dimuon_cmd=dimuon_cmd)
    single_merged = json.loads((tmp_path / "single" / "merged.json").read_text(encoding="utf-8"))

    # 3. 4-shard distributed split with uneven chunk size
    multi_manifest = plan_range_manifest(
        run_id="multi_4_shards",
        data_access_mode="local",
        host_input_path=synthetic_resonance_root,
        total_entries=3000,
        num_shards=4,
        chunk_size=250,
        num_workers=1,
        fit_window=[2.9, 3.3],
    )
    multi_res = run_manifest_locally(multi_manifest, tmp_path / "multi", dimuon_cmd=dimuon_cmd)
    multi_merged = json.loads((tmp_path / "multi" / "merged.json").read_text(encoding="utf-8"))

    # Cutflows must match exactly across standalone analyze, single-shard, and 4-shard runs
    assert multi_merged["baseline"] == single_merged["baseline"] == ref_analyze["baseline"]
    assert multi_merged["pt_scan"] == single_merged["pt_scan"] == ref_analyze["pt_scan"]

    # Every histogram bin count AND sumw2 (uncertainty^2) must match exactly across all thresholds
    assert multi_merged["mass_bins"] == single_merged["mass_bins"]
    for key in single_merged["histograms"]:
        np.testing.assert_array_equal(
            np.asarray(multi_merged["histograms"][key]["counts"]),
            np.asarray(single_merged["histograms"][key]["counts"]),
        )
        np.testing.assert_array_equal(
            np.asarray(multi_merged["histograms"][key]["sumw2"]),
            np.asarray(single_merged["histograms"][key]["sumw2"]),
        )

    # J/Psi fit parameters must match reference exactly (same combined histogram fed to fit logic)
    ref_fit = ref_analyze["fit_summary"]
    multi_fit = multi_res["final_summary"]["cutflow"]["fit_summary"]
    assert multi_fit["resonance_name"] == "JPsi"
    for field in (
        "fitted_mass",
        "fitted_mass_error",
        "resolution_sigma",
        "signal_yield",
        "background_yield",
        "chi2_ndof",
        "significance",
    ):
        assert np.isclose(multi_fit[field], ref_fit[field], rtol=1e-9, atol=1e-9)

    # Also verify Z boson fit on the exact same merged artifact via `dimuon finalize`
    z_json = tmp_path / "multi_z.json"
    z_plot = tmp_path / "multi_z.png"
    z_fit_plot = tmp_path / "multi_z_zoom.png"
    run_dimuon(
        [
            "finalize",
            "--input",
            str(tmp_path / "multi" / "merged.json"),
            "--output-plot",
            str(z_plot),
            "--fit-plot",
            str(z_fit_plot),
            "--output-json",
            str(z_json),
            "--fit-min",
            "70.0",
            "--fit-max",
            "110.0",
        ],
        dimuon_cmd=dimuon_cmd,
    )
    z_fit = json.loads(z_json.read_text(encoding="utf-8"))["cutflow"]["fit_summary"]
    assert z_fit["resonance_name"] == "Z_Boson"
    assert abs(z_fit["fitted_mass"] - 91.19) < 0.8
    assert z_fit["significance"] > 10.0


def test_cli_shard_rejects_out_of_bounds_range(synthetic_resonance_root: Path, dimuon_cmd: list[str], tmp_path: Path):
    proc = run_dimuon(
        [
            "shard",
            "--shard-id",
            "oob",
            "--input",
            str(synthetic_resonance_root),
            "--entry-start",
            "0",
            "--entry-stop",
            "5000",
            "--output",
            str(tmp_path / "oob.json"),
        ],
        dimuon_cmd=dimuon_cmd,
        check=False,
    )
    assert proc.returncode == 1
    err = json.loads(proc.stderr)
    assert err["error_type"] == "ValueError"
    assert not (tmp_path / "oob.json").exists()
