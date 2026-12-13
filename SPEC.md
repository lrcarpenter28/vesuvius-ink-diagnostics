# Project Handoff Specification: Vesuvius Challenge (Dec 2026 - Jun 2027)

## 1. Strategic Objective
Establish an autonomous, reproducible, two-tier research workflow for the Vesuvius Challenge (`ScrollPrize/villa`) with **zero Google Cloud Platform (GCP) billing or cloud VMs**. Develop, stream S3 data, and run zero-CU CUDA smoke tests locally on the Windows **RTX 3080 (10 GB)**; execute full upstream `vesuvius` (`Python 3.14` + C++ `volume-cartographer`/`vc-reader`) GPU training headlessly on **Ubuntu Google Colab Pro+** via `tools/colab_api.py`; and persist checkpoints/artifacts to **Hugging Face Hub**.

Target prize progression:
1. **Dec 31, 2026 Monthly Progress Prize** ($20,000 Best of Month + tiered awards) — tight open-source tooling/diagnostic release shipped by Dec 23 for community adoption before cutoff.
2. **Jan 31, 2027 Monthly Progress Prize** — full multi-scroll ML ablation published in Week 1 of January.
3. **Jun 25, 2027 First Letters ($50,000/scroll) & `PHerc. Paris. 4` Title ($50,000)** — private candidate discovery until official announcement.

## 2. Verified Upstream Ground Truth (`ScrollPrize/villa` HEAD `f182f60b`)
- `external/villa/vesuvius/pyproject.toml` pins **`requires-python = ">=3.14,<3.15"`** and builds three monorepo C++ extensions (`volume-cartographer`, `vc_object_store`, `vc_reader`) from source on `--extra models`, requiring 23 Ubuntu apt packages (`qt6-base-dev`, `libceres-dev`, `libsuitesparse-dev`, `libblosc2-dev`, etc., automated in `scripts/colab_bootstrap_villa.sh`).
- Upstream `vesuvius.ink_detection.data.heldout` already supports whole-scroll holdouts (`"split": "validation"`, `assert_heldout_isolated`), while explicitly noting that intra-segment validation masks still permit training and validation crops to overlap image voxels (no spatial embargo buffer).
- Upstream `vesuvius.ink_detection.data.normalization` already provides `robust_mad`, `clip_zscore`, `percentile`, and `robust_percentile_span`, but does **not** yet provide cross-scroll physical reference anchoring (Air + Nylon-12 scroll case peaks).

## 3. Phased Milestones

### Phase 0 (Dec 12-13, 2026): Control Plane, Streaming, RTX 3080 CUDA & Colab API
- Clone `ScrollPrize/villa` into `external/villa/` and verify two-tier Python split (Windows `3.12` + `torch+cu128` control plane; Ubuntu Colab `3.14` bootstrap script).
- Verify local **NVIDIA RTX 3080 (10 GB)** CUDA `fp16` 3D-to-2D smoke pass via `uv run pytest`.
- Verify anonymous Zarr v3 streaming from `s3://vesuvius-challenge-open-data/` via `scripts/smoke_test_s3_zarr.py`.
- Verify `tools/colab_api.py` (wrapping `google-colab-cli`, zero-GCP browser OAuth2, detached job launcher, proxy-token-refresh polling, HF sync, and guaranteed `teardown`).

### Phase 1 (Dec 14-23, 2026): Dec 31 Monthly Progress Prize Deliverable
Select and ship ONE high-utility open-source deliverable to GitHub + Vesuvius Discord by **Dec 23, 2026**, complementing rather than duplicating upstream `heldout.py` and `normalization.py`:
- **Primary Candidate A (Intra-Segment Embargo & Cross-Scroll Radiometric Diagnostic Toolkit):** Deterministic `>= 256 px` spatial-embargo mask generator (plugging the exact crop-overlap gap documented in `heldout.py`) + hard-negative papyrus/kollesis/crack FPR evaluator + `1-2 GB` `mini_w00` fast dev benchmark + cross-scroll CT intensity profiler measuring Air and Nylon-12 case reference peaks across public S3 OME-Zarr volumes.
- **Primary Candidate B (Upstream `ScrollPrize/villa` Fix PR):** Verified Zarr v3 streaming, `vc_reader`, or `ink_detection` bug fix backed by automated `pytest` regression tests and real scroll before/after evidence (respond within 14 days so PR is not auto-closed).

### Phase 2 (Dec 24, 2026 - Jan 10, 2027): Jan 31 Monthly Progress Prize ML Ablation
- Bootstrap `villa/vesuvius` on Colab Pro+ (`scripts/colab_bootstrap_villa.sh`), sync `phercparis4/w00_20231016151002` (~86 GB) only after runs pass local RTX 3080 `mini_w00` smoke gates.
- Run and publish an early-January ablation comparing upstream `robust_mad` against **Air + Nylon-12 physical radiometric normalization** (or depth-offset robustness) evaluated on whole-scroll (`heldout.py`) + intra-segment embargoed + hard-negative papyrus blocks, persisted to Hugging Face Hub and `reports/`.

### Phase 3 (Feb - Jun 25, 2027): Unread Scroll Scouting (First Letters / Title)
- Apply validated cross-scroll inference pipeline (`infer_full3d_tifxyz`) to eligible unread First Letters scroll volumes or `PHerc. Paris. 4` candidate title regions.
- Keep all candidate text discoveries **strictly private** until official Vesuvius Challenge announcement; open-source only after winning.

## 4. Compute & Storage Envelope
- **Local Control Plane:** `c:\projectVesuvius` (Windows 11, Antigravity, Python `3.12` via `uv`, **RTX 3080 10 GB** with `torch+cu128` for zero-CU unit/CUDA smoke tests, S3 streaming, and radiometric tooling).
- **Cloud GPU:** **Google Colab Pro+** (Ubuntu Linux, 600 CU/mo, 24h background runs; G4 RTX PRO 6000 96 GB or A100 80 GB) managed via `tools/colab_api.py` (native `google-colab-cli` + detached runners, zero GCP billing).
- **Artifact & Checkpoint Storage:** **Hugging Face Hub** private repos/buckets via `HF_TOKEN` (`huggingface_hub` + `hf-xet`) — no interactive `drive.mount()`.
- **Experiment Tracking:** Local structured markdown & JSONL logs in `reports/` plus optional Weights & Biases (`wandb`).

## 5. Reference Repositories & Links
- Official monorepo: [ScrollPrize/villa](https://github.com/ScrollPrize/villa)
- Open-data OME-Zarr docs: [ScrollPrize/open-data](https://github.com/ScrollPrize/open-data) (`s3://vesuvius-challenge-open-data/`)
- Ink detection tutorial: [Vesuvius Tutorial 5](https://scrollprize.org/tutorial5)
- Open problems roadmap: [2026 Open Problems](https://scrollprize.org/2026_open_problems)
- Active prizes & monthly submission form: [Vesuvius Prizes](https://scrollprize.org/prizes)
- Data browser & curated datasets: [Data Browser](https://scrollprize.org/data_browser) | [Curated Datasets](https://scrollprize.org/data_datasets)
- Community Discord: [Vesuvius Discord](https://discord.com/invite/V4fJhvtaQn)
- Pretrained 3D reference: [scrollprize/ink_3d_dino_guided](https://huggingface.co/scrollprize/ink_3d_dino_guided)
