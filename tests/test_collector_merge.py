import copy
import json
from pathlib import Path
import numpy as np
import pytest

from dimuon_distributed.collector import validate_shard_artifact_against_manifest
from dimuon_distributed.manifest import (
    format_threshold_key,
    plan_range_manifest,
    plan_whole_file_manifest,
)
from dimuon_distributed.merger import merge_shard_artifacts


def _fake_shard_artifact(
    shard_id: str,
    input_path: str,
    entry_start: int,
    entry_stop: int | None,
    counts_pt0: list[float],
    sumw2_pt0: list[float],
    *,
    tree_total: int = 100,
    chunk_size: int = 50,
    thresholds: list[float] | None = None,
) -> dict:
    thresholds = [0.0, 5.0] if thresholds is None else thresholds
    eff_stop = tree_total if entry_stop is None else entry_stop
    processed = eff_stop - entry_start
    bins = np.linspace(2.0, 12.0, len(counts_pt0) + 1).tolist()
    histograms = {}
    pt_scan = {}
    for t in thresholds:
        key = format_threshold_key(t)
        if t == 0.0:
            histograms[key] = {"counts": counts_pt0, "sumw2": sumw2_pt0}
            pt_scan[key] = int(sum(counts_pt0))
        else:
            histograms[key] = {"counts": [0.0] * len(counts_pt0), "sumw2": [0.0] * len(counts_pt0)}
            pt_scan[key] = 0
    return {
        "schema_version": 1,
        "artifact_kind": "shard",
        "shard_id": shard_id,
        "input_path": input_path,
        "entry_start": entry_start,
        "entry_stop_requested": entry_stop,
        "entry_stop_effective": eff_stop,
        "tree_entries_total": tree_total,
        "chunk_size": chunk_size,
        "thresholds": thresholds,
        "mass_bins": bins,
        "baseline": {
            "initial": processed,
            "exactly_two_muons": int(sum(counts_pt0)),
            "opposite_charge": int(sum(counts_pt0)),
        },
        "pt_scan": pt_scan,
        "histograms": histograms,
        "metadata": {},
    }


def test_merge_exact_counts_sumw2_and_cutflows(tmp_path):
    manifest = plan_range_manifest(
        run_id="merge_math",
        data_access_mode="shared_mount",
        execution_input_path="/mnt/cvmfs/cms_open_data/sample.root",
        total_entries=100,
        num_shards=2,
        chunk_size=50,
        thresholds=[0.0, 5.0],
    )
    a0 = _fake_shard_artifact(
        "shard_000", "/mnt/cvmfs/cms_open_data/sample.root", 0, 50, [1.0, 3.0, 0.0], [1.0, 5.0, 0.0]
    )
    a1 = _fake_shard_artifact(
        "shard_001", "/mnt/cvmfs/cms_open_data/sample.root", 50, 100, [2.0, 4.0, 1.0], [4.0, 4.0, 1.0]
    )
    p0 = tmp_path / "shard_shard_000.json"
    p1 = tmp_path / "shard_shard_001.json"
    p0.write_text(json.dumps(a0), encoding="utf-8")
    p1.write_text(json.dumps(a1), encoding="utf-8")

    merged_path = tmp_path / "merged.json"
    merged = merge_shard_artifacts(manifest, [p0, p1], merged_path)
    assert merged["artifact_kind"] == "merged"
    assert merged["baseline"] == {"initial": 100, "exactly_two_muons": 11, "opposite_charge": 11}
    assert merged["pt_scan"]["pt_min_0_GeV"] == 11
    assert merged["histograms"]["pt_min_0_GeV"]["counts"] == [3.0, 7.0, 1.0]
    assert merged["histograms"]["pt_min_0_GeV"]["sumw2"] == [5.0, 9.0, 1.0]

    # Refuses silent overwrite of merged artifact
    with pytest.raises(FileExistsError):
        merge_shard_artifacts(manifest, [p0, p1], merged_path)


def test_merge_rejects_missing_duplicate_unexpected_and_malformed_shards(tmp_path):
    manifest = plan_range_manifest(
        run_id="merge_errors",
        data_access_mode="shared_mount",
        execution_input_path="/mnt/cvmfs/cms_open_data/sample.root",
        total_entries=100,
        num_shards=2,
        chunk_size=50,
        thresholds=[0.0, 5.0],
    )
    a0 = _fake_shard_artifact(
        "shard_000", "/mnt/cvmfs/cms_open_data/sample.root", 0, 50, [1.0, 2.0], [1.0, 2.0]
    )
    a1 = _fake_shard_artifact(
        "shard_001", "/mnt/cvmfs/cms_open_data/sample.root", 50, 100, [3.0, 4.0], [3.0, 4.0]
    )
    p0 = tmp_path / "s0.json"
    p1 = tmp_path / "s1.json"
    p0.write_text(json.dumps(a0), encoding="utf-8")
    p1.write_text(json.dumps(a1), encoding="utf-8")

    # Missing shard
    with pytest.raises(ValueError, match="Missing shard outputs"):
        merge_shard_artifacts(manifest, [p0], tmp_path / "m_missing.json")

    # Duplicate shard
    with pytest.raises(ValueError, match="Duplicate shard output"):
        merge_shard_artifacts(manifest, [p0, p0], tmp_path / "m_dup.json")

    # Unexpected shard_id
    bad_id = copy.deepcopy(a1)
    bad_id["shard_id"] = "shard_999"
    p_bad = tmp_path / "s_bad.json"
    p_bad.write_text(json.dumps(bad_id), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected shard_id"):
        merge_shard_artifacts(manifest, [p0, p_bad], tmp_path / "m_unexp.json")

    # Malformed JSON
    p_corrupt = tmp_path / "corrupt.json"
    p_corrupt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        merge_shard_artifacts(manifest, [p0, p_corrupt], tmp_path / "m_corrupt.json")

    # Input path mismatch against manifest execution_input_path
    wrong_path = copy.deepcopy(a0)
    wrong_path["input_path"] = "/wrong/path.root"
    with pytest.raises(ValueError, match="input_path mismatch"):
        validate_shard_artifact_against_manifest(wrong_path, manifest, manifest["shards"][0])


def test_merge_whole_file_multi_file_artifacts(tmp_path):
    manifest = plan_whole_file_manifest(
        run_id="multi_file_merge",
        data_access_mode="shared_mount",
        files=[
            {"execution_input_path": "/mnt/cvmfs/cms_open_data/file_a.root", "shard_id": "fa"},
            {"execution_input_path": "/mnt/cvmfs/cms_open_data/file_b.root", "shard_id": "fb"},
        ],
        chunk_size=50,
        thresholds=[0.0, 5.0],
    )
    fa = _fake_shard_artifact(
        "fa", "/mnt/cvmfs/cms_open_data/file_a.root", 0, None, [2.0, 1.0], [2.0, 1.0], tree_total=40
    )
    fb = _fake_shard_artifact(
        "fb", "/mnt/cvmfs/cms_open_data/file_b.root", 0, None, [3.0, 5.0], [3.0, 5.0], tree_total=60
    )
    pa = tmp_path / "fa.json"
    pb = tmp_path / "fb.json"
    pa.write_text(json.dumps(fa), encoding="utf-8")
    pb.write_text(json.dumps(fb), encoding="utf-8")

    merged = merge_shard_artifacts(manifest, [pa, pb], tmp_path / "merged_multi.json")
    assert "input_path" not in merged
    assert "entry_start" not in merged
    assert merged["baseline"]["initial"] == 100
    assert merged["histograms"]["pt_min_0_GeV"]["counts"] == [5.0, 6.0]
    assert len(merged["metadata"]["shards"]) == 2
