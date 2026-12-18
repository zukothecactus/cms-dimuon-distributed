# cms-dimuon-distributed

Standalone orchestration project that runs [`cms-dimuon-analysis`](../cms-dimuon-analysis) as independent shards through [`Mini-HTCondor`](../Mini-HTCondor), collects and validates shard outputs, merges intermediate histograms and cutflows, and produces final resonance fits and plots.

---

## 1. Project Responsibilities & Architecture

The three repositories remain strictly independent (no merged codebases, no cross-repo Python imports):

| Project | Responsibility | Interface Used |
|---|---|---|
| **`cms-dimuon-analysis`** | Physics logic: ROOT I/O, event selection, four-vector invariant mass, histogramming (`counts` + `sumw2`), resonance fitting, plotting, and the v1 intermediate artifact schema. | Standalone `dimuon` CLI (`make-demo`, `inspect`, `analyze`, `shard`, `finalize`, `environment`) and `cms-dimuon:latest` Docker image. |
| **`Mini-HTCondor`** | Job scheduling, ClassAd matchmaking, Docker container execution, and sandbox transport. | Master HTTP REST API (`POST /jobs`, `POST /jobs/{id}/input`, `GET /jobs/{id}`, `GET /status/workers`, `GET /jobs/{id}/output`, `POST /jobs/{id}/action`). |
| **`cms-dimuon-distributed`** | Orchestration: manifest planning and validation, thin scheduler submission + retry ledger, output collection/validation, histogram/cutflow merging, integration tests, and end-to-end docs. | `dimuon-dist` CLI (`plan`, `submit`, `status`, `collect`, `merge`, `run-local`). |

```text
  plan (manifest.json)
        │
        ▼
  submit ──HTTP──► Mini-HTCondor Master ──► Worker(s) ──► Docker (cms-dimuon:latest)
  (run_state.json)       │                                     │
                         │                                     ▼
                         │                          dimuon shard --num-workers 1
                         │                           (reads /mnt/cvmfs/... or /workspace/...)
                         ◄── output.tar.gz ◄───────── writes shard_<id>.json
        │
        ▼
  collect (validates status==COMPLETED, exit_code==0, manifest match; write-once)
        │
        ▼
  merge (verifies complete, non-overlapping shards; sums counts, sumw2, cutflows)
        │
        ▼
  dimuon finalize (fits & plots the combined histogram ONCE)
```

**Statistical correctness:** Shards never fit or average resonance parameters. Each shard produces bin `counts`, `sumw2` (sum of squared weights, equal to `counts` for unweighted events), cutflows, and provenance metadata. `merge` sums bin contents and `sumw2` across all manifest shards into a single v1 `"merged"` artifact, then delegates fitting and plotting once to `dimuon finalize`.

---

## 2. Setup & Prerequisites

- **Python 3.12+** (tested with Python 3.12 for `cms-dimuon-analysis` and Python 3.13 for `Mini-HTCondor` / `cms-dimuon-distributed`)
- **[`uv`](https://docs.astral.sh/uv/)** for isolated per-repo virtual environments
- **Docker Engine** (required only when executing containerized shards through `Mini-HTCondor` workers; not needed for local synthetic runs or unit tests)

### Install Dependencies

```bash
# 1. Analysis project (and optional Docker image for Mini-HTCondor workers)
cd ../cms-dimuon-analysis
uv sync --locked
docker build -t cms-dimuon:latest .

# 2. Scheduler project
cd ../Mini-HTCondor
uv sync

# 3. Distributed orchestration project
cd ../cms-dimuon-distributed
uv sync
```

Because each repo keeps its own virtual environment, point `cms-dimuon-distributed` at `cms-dimuon-analysis`'s CLI using `--dimuon-cmd` or the `DIMUON_CMD` environment variable:

```powershell
# PowerShell
$env:DIMUON_CMD = "uv run --project ..\cms-dimuon-analysis --quiet --no-sync python -m dimuon.cli"
```

```bash
# Bash / Linux / macOS
export DIMUON_CMD="uv run --project ../cms-dimuon-analysis --quiet --no-sync python -m dimuon.cli"
```

---

## 3. Quick Local Synthetic-Data Example (No CERN Network or Scheduler)

Generate a deterministic 3,000-event synthetic ROOT dataset with J/Ψ and Z-like resonance peaks and run a 4-shard local pipeline:

```bash
uv run python examples/synthetic_demo.py \
  --work-dir outputs/synthetic_demo \
  --num-events 3000 \
  --num-shards 4
```

Or run step-by-step via the CLI:

```bash
# 1. Generate synthetic resonance ROOT file via cms-dimuon-analysis
uv run --project ../cms-dimuon-analysis python -m dimuon.cli make-demo \
  --resonance-sample --num-events 3000 --seed 42 \
  --output runs/local_demo/synthetic_resonance.root

# 2. Plan a 4-shard manifest
uv run python -m dimuon_distributed.cli plan \
  --run-id local_demo \
  --mode local \
  --host-input runs/local_demo/synthetic_resonance.root \
  --total-entries 3000 \
  --num-shards 4 \
  --chunk-size 250 \
  --num-workers 1 \
  --fit-min 2.9 --fit-max 3.3 \
  --output runs/local_demo/manifest.json

# 3. Execute all shards locally, validate, merge, and finalize
uv run python -m dimuon_distributed.cli run-local \
  --manifest runs/local_demo/manifest.json \
  --work-dir runs/local_demo/out
```

Outputs in `runs/local_demo/out/`:
- `shards/shard_shard_000.json` … `shard_shard_003.json` — compact v1 shard artifacts
- `merged.json` — combined v1 intermediate histogram/cutflow artifact
- `final_summary.json` — combined cutflow and resonance fit result
- `final_spectrum.png` & `final_fit_spectrum.png` — combined plots

---

## 4. Running on Mini-HTCondor (Submit, Monitor, Retry, Collect, Merge)

### Start Mini-HTCondor Master & Worker

Terminal 1 (Master):
```bash
cd ../Mini-HTCondor
uv run python -m uvicorn master:app --host 127.0.0.1 --port 8000
```

Terminal 2 (Worker — optionally set `SHARED_DATA_DIR` to the folder holding ROOT files):
```bash
cd ../Mini-HTCondor
# Default SHARED_DATA_DIR is Mini-HTCondor/shared_cvmfs_data -> mounted RO at /mnt/cvmfs/cms_open_data
uv run python worker.py
```

### Submit & Complete a Synthetic Run (Input-Sandbox Staging)

```bash
cd ../cms-dimuon-distributed

# 1. Plan shards staging a small synthetic ROOT file via Mini-HTCondor's input sandbox
uv run python -m dimuon_distributed.cli plan \
  --run-id synth_condor_01 \
  --mode input_sandbox \
  --host-input runs/local_demo/synthetic_resonance.root \
  --total-entries 3000 \
  --num-shards 4 \
  --chunk-size 500 \
  --num-workers 1 \
  --cpus 1.0 --ram 1024 \
  --docker-image cms-dimuon:latest \
  --fit-min 2.9 --fit-max 3.3 \
  --output runs/synth_condor_01/manifest.json

# 2. Submit shards (and optionally wait for completion)
uv run python -m dimuon_distributed.cli submit \
  --manifest runs/synth_condor_01/manifest.json \
  --ledger runs/synth_condor_01/run_state.json \
  --master-url http://127.0.0.1:8000 \
  --wait

# 3. Inspect shard/attempt status at any time
uv run python -m dimuon_distributed.cli status \
  --manifest runs/synth_condor_01/manifest.json \
  --ledger runs/synth_condor_01/run_state.json \
  --master-url http://127.0.0.1:8000

# 4. Collect and validate outputs (retry-safe; skips already-validated shards)
uv run python -m dimuon_distributed.cli collect \
  --manifest runs/synth_condor_01/manifest.json \
  --ledger runs/synth_condor_01/run_state.json \
  --output-dir runs/synth_condor_01/collected \
  --master-url http://127.0.0.1:8000

# 4b. If any shard failed, had a stuck SPOOLING/UPLOAD_FAILED state, or returned
#     HTTP 404 / corrupt output (COLLECTION_FAILED), resubmit ONLY unvalidated failed shards:
uv run python -m dimuon_distributed.cli submit \
  --manifest runs/synth_condor_01/manifest.json \
  --ledger runs/synth_condor_01/run_state.json \
  --master-url http://127.0.0.1:8000 \
  --retry-failed --wait

# 5. Merge validated shards and run final fit/plots once
uv run python -m dimuon_distributed.cli merge \
  --manifest runs/synth_condor_01/manifest.json \
  --shards-dir runs/synth_condor_01/collected \
  --merged-json runs/synth_condor_01/merged.json \
  --output-plot runs/synth_condor_01/final_spectrum.png \
  --fit-plot runs/synth_condor_01/final_fit.png \
  --output-json runs/synth_condor_01/final_summary.json
```

---

## 5. Real CMS Data & Shared-Storage Configuration

**Do not** stage multi-gigabyte CMS ROOT datasets via `input_sandbox` (which uploads a tarball per job). Use `shared_mount` with `Mini-HTCondor`'s read-only CVMFS bind mount:

1. Place `Run2012BC_DoubleMuParked_Muons.root` in the worker's `SHARED_DATA_DIR` (defaults to `Mini-HTCondor/shared_cvmfs_data/`).
2. `worker.py` checks actual directory/file presence, advertises `has_cvmfs = True` and `cached_datasets = ["Run2012BC_DoubleMuParked_Muons"]`, and mounts the directory read-only at `/mnt/cvmfs/cms_open_data` inside every job container.
3. Plan with `--mode shared_mount`, `--exec-input`, `--total-entries` (no host-side ROOT read needed), and a ClassAd `requirements` expression:

```bash
uv run python -m dimuon_distributed.cli plan \
  --run-id cms_2012_z_100k \
  --mode shared_mount \
  --exec-input /mnt/cvmfs/cms_open_data/Run2012BC_DoubleMuParked_Muons.root \
  --entry-start 0 --entry-stop 100000 \
  --num-shards 4 \
  --chunk-size 5000 \
  --num-workers 1 \
  --cpus 1.0 --ram 1024 \
  --requirements "worker.has_cvmfs == True and 'Run2012BC_DoubleMuParked_Muons' in worker.cached_datasets" \
  --fit-min 70.0 --fit-max 110.0 \
  --output runs/cms_2012_z_100k/manifest.json
```

For multi-file datasets where each file is one shard, pass `--whole-file` with repeated `--exec-input` (or `--host-input`) flags.

### Parallelism Hygiene
Per-shard jobs default to `--num-workers 1` and `--cpus 1.0`. Keeping intra-shard `num_workers = 1` prevents nested `ProcessPoolExecutor` oversubscription when a `Mini-HTCondor` worker executes multiple partitionable slots concurrently.

---

## 6. Manifest Format & Provenance

`manifest.json` (`schema_version: 1`) records:
- `run_id`, `created_utc`
- `analysis_config`: `chunk_size`, `num_workers`, canonical sorted `thresholds`, optional `fit_window`
- `scheduler_defaults`: `docker_image`, `required_cpus`, `required_ram`, `estimated_runtime`, `requirements`
- `shards[]`: `shard_id`, `data_access_mode` (`shared_mount` | `input_sandbox` | `local`), `host_input_path`, `execution_input_path`, `input_identity`, `entry_start`, `entry_stop` (`null` for whole-file), `output_filename`

To reproduce a run, retain:
1. `manifest.json` (exact sharding, input identities, and analysis settings)
2. `run_state.json` (attempt history, scheduler `job_id`s, validated output paths)
3. `merged.json` (includes `metadata.shards` provenance and each shard's recorded `environment` package versions)
4. Git commits of all three repositories and the Docker image digest (`docker image inspect cms-dimuon:latest --format '{{.Id}}'`)

---

## 7. Running Tests

```bash
# cms-dimuon-distributed (unit, manifest, collector/merge, equivalence, HTTP Master + Docker E2E)
cd cms-dimuon-distributed
uv run python -m pytest -v

# Standalone cms-dimuon-analysis tests
cd ../cms-dimuon-analysis
uv run --locked python -m pytest -q

# Standalone Mini-HTCondor tests
cd ../Mini-HTCondor
uv run python -m pytest -q
```

---

## 8. Known Limitations

- **`Mini-HTCondor` is a learning implementation, not a production WLCG cluster.** It runs a FastAPI Master and threaded Docker worker(s) intended for single-machine/local demonstrations rather than multi-site grid workloads, Kerberos/VOMS auth, or real CVMFS/XRootD infrastructure.
- **No multi-machine scaling or speedup claims** are made here; tests verify functional correctness, equivalence, retry safety, and end-to-end Docker execution on a local machine.
- **Data locality assumptions:** `shared_mount` assumes every matched worker exposes the expected ROOT file at `/mnt/cvmfs/cms_open_data/<filename>` via `SHARED_DATA_DIR`. `input_sandbox` copies the input file per job and should only be used for small synthetic/test fixtures.
- **Unweighted events:** `cms-dimuon-analysis` currently fills unweighted histograms (`sumw2 == counts`), though `sumw2` is preserved end-to-end through sharding, merging, and `fit_resonance_window()` so weighted extensions remain compatible.
- **Single-writer ledger & JSON scaling:** `run_state.json` uses atomic `os.replace()` saves but is intended for sequential CLI invocations (no cross-process file lock). Compact shard JSON (~1.5–2.5 MB for 11,800 bins × 5 thresholds) is convenient for small-to-medium shard counts; very large shard counts would benefit from a binary array format.
- **Mutable container tags:** `Mini-HTCondor`'s `worker.py` prefers locally cached Docker images (`images.get()` before `images.pull()`), so rebuild or `docker pull` explicitly (or use versioned tags) when updating `cms-dimuon:latest`.
