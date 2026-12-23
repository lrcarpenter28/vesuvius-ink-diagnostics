---
name: vesuvius-experiment
description: >-
  Execute a full hypothesis-to-Colab experiment cycle for the Vesuvius Challenge,
  including local RTX 3080 smoke gating, embargoed region-level validation,
  detached Colab REST API execution with Hugging Face artifact sync, and Progress
  Prize or upstream PR packaging.
---

# Vesuvius Experiment & Progress Prize Skill

Follow these five steps in order for every modeling, normalization, validation, or tooling experiment.

## Step 1: Hypothesis & Anatomy Check
1. State one falsifiable hypothesis grounded in `SPEC.md` and `external/villa/SCROLL_ANATOMY.md` (e.g., air/Nylon-12 radiometric normalization, depth-window ensembling, or a Zarr v3 loader fix).
2. Confirm the exact dataset URI (S3 OME-Zarr or HF bucket segment) and verify zero spatial overlap plus a `>= 256 px` scale-0 spatial embargo dead-zone around all held-out validation regions.
3. Estimate Colab Pro+ Compute Unit (CU) cost. If estimated cost exceeds **50 CU**, stop and request explicit user approval.

## Step 2: Local RTX 3080 Zero-CU Smoke Gate
1. Validate JSON/YAML configs and run `uv run pytest -v` from `c:\projectVesuvius`.
2. Run a short CUDA dry run (`5-20` steps, `patch_size: [64, 128, 128]`, `batch_size: 1`, `fp16`) on the local **NVIDIA RTX 3080 (10 GB)** against `mini_w00` or synthetic Zarr patches to verify tensor shapes, finite gradients, mask alignment, and evaluation scripts before allocating cloud GPUs.

## Step 3: Autonomous Colab REST API Execution
1. Follow the `colab-runner` skill (`tools/colab_api.py`) to discover available GPU specs (`G4` RTX PRO 6000 96 GB or `A100` 80 GB) and launch the job **detached** with a `--max-minutes` watchdog.
2. Do not poll in a loop: set a non-polling Antigravity `schedule` wakeup timer to check `tools/colab_api.py poll <runtime_id>` (which refreshes the ~60-minute `X-Colab-Runtime-Proxy-Token`).
3. Ensure checkpoints and metrics upload headlessly to the private **Hugging Face Hub** repo (`HF_TOKEN`) and pull summaries into `reports/<experiment-id>/`.
4. Confirm runtime destruction via `tools/colab_api.py teardown <runtime_id>` (verify zero active runtimes with `list`).

## Step 4: Embargoed & Hard-Negative Evaluation
1. Evaluate checkpoints strictly on embargoed held-out blocks AND hard-negative ink-free papyrus/artifact blocks (reporting threshold sweep, Dice/F1, pFM/DRD, blank-papyrus False Positive Rate, and per-region failure breakdown).
2. Generate side-by-side visual crops (rescaled `clip((p - 0.25) / 0.5, 0, 1)`) comparing raw CT surface, baseline prediction, and candidate method.
3. Write `reports/<experiment-id>/SUMMARY.md` with exact reproduction CLI commands, outer + `external/villa` commit SHAs, wall-clock/CU cost, and pass/fail against promotion criteria.

## Step 5: Contribution Packaging
- **Upstream `ScrollPrize/villa` PR:** Branch cleanly inside `external/villa/`, follow `external/villa/CONTRIBUTING.md`, include unit tests and before/after metrics, and monitor responses so the PR is not auto-closed after 14 days of inactivity.
- **Monthly Progress Prize:** Open-source early in the month (MIT code on GitHub), mirror **only** finalized, submitted Progress Prize weights and evaluation JSONs/figures (plus a CC-BY-NC 4.0 abstract `README.md` model card) via server-side `CommitOperationCopy` (`scripts/mirror_progress_prize_hf.py`) into a dedicated per-submission public HF repo while keeping the working HF repo (`bedraggler/vesuvius-p1-ink-ablation`) permanently private, draft a Vesuvius Discord post, and verify submission requirements at [Vesuvius Prizes](https://scrollprize.org/prizes).
- **First Letters / Title Track:** Keep candidate discoveries strictly private until official announcement.
