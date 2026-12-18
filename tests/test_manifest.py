import copy
from pathlib import Path
import pytest

from dimuon_distributed.manifest import (
    load_manifest,
    plan_range_manifest,
    plan_whole_file_manifest,
    validate_manifest,
    write_manifest,
)
from dimuon_distributed.scheduler import build_shard_command


def test_plan_range_shared_mount_without_host_file():
    manifest = plan_range_manifest(
        run_id="cms_cvmfs_run1",
        data_access_mode="shared_mount",
        execution_input_path="/mnt/cvmfs/cms_open_data/Run2012BC_DoubleMuParked_Muons.root",
        total_entries=1000,
        num_shards=3,
        chunk_size=250,
        fit_window=[70.0, 110.0],
    )
    ranges = [(s["entry_start"], s["entry_stop"]) for s in manifest["shards"]]
    assert ranges == [(0, 334), (334, 667), (667, 1000)]
    assert all(s["host_input_path"] is None for s in manifest["shards"])
    assert all(
        s["execution_input_path"] == "/mnt/cvmfs/cms_open_data/Run2012BC_DoubleMuParked_Muons.root"
        for s in manifest["shards"]
    )


def test_plan_range_discovers_entries_via_dimuon_inspect(synthetic_resonance_root, dimuon_cmd):
    manifest = plan_range_manifest(
        run_id="discover_run",
        data_access_mode="input_sandbox",
        host_input_path=synthetic_resonance_root,
        entries_per_shard=1000,
        dimuon_cmd=dimuon_cmd,
    )
    assert len(manifest["shards"]) == 3
    assert manifest["shards"][0]["execution_input_path"] == f"/workspace/{synthetic_resonance_root.name}"
    assert manifest["shards"][-1]["entry_stop"] == 3000


def test_plan_whole_file_manifest_multiple_files(tmp_path):
    manifest = plan_whole_file_manifest(
        run_id="whole_file_run",
        data_access_mode="shared_mount",
        files=[
            {"execution_input_path": "/mnt/cvmfs/cms_open_data/part_a.root", "shard_id": "part_a"},
            {"execution_input_path": "/mnt/cvmfs/cms_open_data/part_b.root", "shard_id": "part_b"},
        ],
    )
    out = write_manifest(manifest, tmp_path / "manifest.json")
    reloaded = load_manifest(out)
    assert [s["shard_id"] for s in reloaded["shards"]] == ["part_a", "part_b"]
    assert all(s["entry_start"] == 0 and s["entry_stop"] is None for s in reloaded["shards"])


def test_manifest_rejects_invalid_ranges_duplicates_overlaps_and_unsafe_ids():
    with pytest.raises(ValueError, match="Invalid run_id"):
        plan_range_manifest(
            run_id="../escape",
            data_access_mode="shared_mount",
            execution_input_path="/mnt/cvmfs/cms_open_data/a.root",
            total_entries=100,
            num_shards=2,
        )

    with pytest.raises(ValueError, match="entry_start"):
        plan_range_manifest(
            run_id="bad_range",
            data_access_mode="shared_mount",
            execution_input_path="/mnt/cvmfs/cms_open_data/a.root",
            entry_start=-5,
            entry_stop=10,
            num_shards=2,
        )

    with pytest.raises(ValueError, match="cannot exceed"):
        plan_range_manifest(
            run_id="too_many",
            data_access_mode="shared_mount",
            execution_input_path="/mnt/cvmfs/cms_open_data/a.root",
            total_entries=3,
            num_shards=5,
        )

    with pytest.raises(ValueError, match="Duplicate threshold"):
        plan_range_manifest(
            run_id="dup_thresh",
            data_access_mode="shared_mount",
            execution_input_path="/mnt/cvmfs/cms_open_data/a.root",
            total_entries=100,
            num_shards=2,
            thresholds=[0, 0.0, 5],
        )

    base = plan_range_manifest(
        run_id="overlap_test",
        data_access_mode="shared_mount",
        execution_input_path="/mnt/cvmfs/cms_open_data/a.root",
        total_entries=100,
        num_shards=2,
    )

    # Overlapping entry ranges on same file must be rejected
    overlapping = copy.deepcopy(base)
    overlapping["shards"][1]["entry_start"] = 40
    with pytest.raises(ValueError, match="Overlapping entry ranges"):
        validate_manifest(overlapping)

    # Duplicate shard_id must be rejected
    dup_id = copy.deepcopy(base)
    dup_id["shards"][1]["shard_id"] = dup_id["shards"][0]["shard_id"]
    with pytest.raises(ValueError, match="Duplicate shard_id"):
        validate_manifest(dup_id)

    # Whole-file shard combined with another shard on same file must be rejected
    mixed_whole = copy.deepcopy(base)
    mixed_whole["shards"][0]["entry_stop"] = None
    with pytest.raises(ValueError, match="Overlapping shard assignment"):
        validate_manifest(mixed_whole)


def test_build_shard_command_shell_quotes_arguments():
    manifest = plan_range_manifest(
        run_id="quote_test",
        data_access_mode="shared_mount",
        execution_input_path="/mnt/cvmfs/cms open data/file;rm -rf.root",
        total_entries=100,
        num_shards=2,
    )
    cmd = build_shard_command(manifest, manifest["shards"][0])
    assert "'/mnt/cvmfs/cms open data/file;rm -rf.root'" in cmd
    assert "--num-workers 1" in cmd
    assert "--output shard_shard_000.json" in cmd
