---
name: colab-runner
description: >-
  Provision, run detached GPU jobs on, monitor across proxy-token refreshes,
  sync Hugging Face Hub artifacts from, and tear down Google Colab Pro+ runtimes
  via tools/colab_api.py without MCP or Google Cloud Platform.
---

# Autonomous Colab REST API Runner Skill

Use `tools/colab_api.py` (wrapping `google-colab-cli` natively on Windows) to run heavy Ubuntu/Python-3.14 `ScrollPrize/villa` GPU workloads on **Google Colab Pro+** with zero MCP timeouts and zero GCP billing.

## Prerequisites (One-Time User Auth)
- **Colab CLI OAuth2 login (browser consent, zero GCP, cached in Windows Credential Manager):**
  `uv run python tools/colab_api.py login`
  *(Important: this runs `colab whoami` / `colab sessions`. Never confuse `colab auth` with CLI login — `colab auth` injects VM-side GCP credentials into a running kernel and requires an interactive TTY.)*
- **Non-interactive credential status check:**
  `uv run python tools/colab_api.py auth-check`
- **Hugging Face Hub login (for headless checkpoint/artifact sync; replaces interactive `drive.mount()`):**
  `uv run hf auth login`

## Standard Detached Job Lifecycle

1. **Check Compute-Unit Balance & Active Runtimes:**
   - `uv run python tools/colab_api.py usage`
   - `uv run python tools/colab_api.py sessions`
   - Prefer `G4` (RTX PRO 6000 96 GB) or `A100` (80 GB) for full training; use CPU (omit `--gpu`) or `T4`/`L4` for cheap bootstrap/plumbing checks.

2. **Launch Detached Job (Survives WebSocket Disconnects & ~60-Minute Token Expiry):**
   - `uv run python tools/colab_api.py launch --session exp01 --gpu A100 --script scripts/my_job.sh --bootstrap-villa --max-minutes 180`
   - `launch` allocates a named runtime (`colab new -s <name>`), uploads the job script (plus `scripts/colab_bootstrap_villa.sh` when `--bootstrap-villa` is passed), and starts a detached background runner (`start_new_session=True`, wrapped in `timeout <max_minutes>m` with an `EXIT` status trap) writing `/content/job_status.json` and `/content/job.log`.
   - Pass `--hf-repo <user/private-repo>` (injecting local `HF_TOKEN` via a `0600` temp env file deleted on exit) so checkpoints push directly to Hugging Face Hub before exit.

3. **Monitor Without Blocking Loops:**
   - Schedule a one-shot wakeup using Antigravity's `schedule` tool (e.g., 15-30 minutes) rather than polling in a shell loop.
   - On wakeup, run:
     `uv run python tools/colab_api.py poll --session exp01 --tail 80`

4. **One-Shot Diagnostic Execution:**
   - For quick remote checks (<2 minutes):
     `uv run python tools/colab_api.py exec --session exp01 --code "import torch; print(torch.cuda.get_device_name(0))"`

5. **Guaranteed Teardown (Protect 600 Pro+ Compute Units):**
   - Immediately once `/content/job_status.json` reports `COMPLETED` or `FAILED` and Hugging Face upload is verified:
     `uv run python tools/colab_api.py teardown --session exp01`
   - Emergency sweep of all active runtimes:
     `uv run python tools/colab_api.py teardown --all`
   - Confirm zero active runtimes with `uv run python tools/colab_api.py sessions`.
