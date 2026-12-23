---
name: colab-runner
description: >-
  Provision, adopt Web-UI runtimes, run detached GPU jobs on, monitor across
  proxy-token refreshes, pass off warm runtimes, sync Hugging Face Hub
  artifacts from, and tear down Google Colab Pro+ runtimes via tools/colab_api.py
  without MCP or Google Cloud Platform.
---

# Autonomous Colab REST API Runner Skill

Use `tools/colab_api.py` (wrapping `google-colab-cli` natively on Windows) to run heavy Ubuntu/Python-3.14 `ScrollPrize/villa` GPU workloads on **Google Colab Pro+/Ultra** with zero MCP timeouts and zero GCP billing.

## Prerequisites (One-Time User Auth)
- **Colab CLI OAuth2 login (browser consent, zero GCP, cached in Windows Credential Manager):**
  `uv run python tools/colab_api.py login`
  *(Important: this runs `colab whoami` / `colab sessions`. Never confuse `colab auth` with CLI login — `colab auth` injects VM-side GCP credentials into a running kernel and requires an interactive TTY.)*
- **Non-interactive credential status check:**
  `uv run python tools/colab_api.py auth-check`
- **Hugging Face Hub login (for headless checkpoint/artifact sync; replaces interactive `drive.mount()`):**
  `uv run hf auth login`

## `/tun/m/assign` `30s` GFE Timeout & Anti-Abuse Protections
- **`google-colab-cli` routes runtime creation through `POST https://colab.research.google.com/tun/m/assign`,** whose Google Frontend (GFE) gateway enforces a rigid ~`30.0s` deadline. Pre-warmed `T4`/CPU VMs attach in `~2.5s`, whereas high-tier accelerators (`H100`, `G4`, `A100`, `L4`) often queue right near `30s` and return a `1,459`-byte HTML `503 Service Unavailable` page.
- **Built-in Retry Reduction (`75%` fewer POSTs):** `tools/colab_api.py` automatically sets `COLAB_CLI_ASSIGN_RETRIES=1`, `COLAB_CLI_RETRY_BACKOFF=5`, and `COLAB_CLI_REQUEST_TIMEOUT=60` in subprocesses (capping each `colab new` to at most `2` POSTs instead of upstream's `4`-POST burst at `0/+10/+20/+40s`).
- **Strict Anti-Spam Rule:** **NEVER** run tight shell retry loops or concurrent overlapping `colab new` processes against `/tun/m/assign` — sustained `503` retry hammering risks triggering Colab anti-automation soft-throttling or ToS/captcha verification gates.
- **Never pass `--high-mem` with `G4` or `H100`** (`G4` offers only one shape and `--high-mem` triggers `503`s; `--high-mem` is omitted automatically for `G4` in `tools/colab_api.py`).

## Web-UI Connect + CLI `adopt` & `--reuse-session` (Zero `/tun/m/assign` Calls)
When high-tier CLI allocation returns `503`s (or after accepting a Web-UI prompt/ToS check):
1. Connect a runtime (`H100`, `G4`, or `A100`) once in the browser at `https://colab.research.google.com/` (*Runtime -> Change runtime type -> Connect*).
2. Verify it appears as an unclaimed server runtime (`[?] <endpoint>`) via:
   `uv run python tools/colab_api.py sessions`
3. Bind and launch directly onto that VM **with zero `POST /tun/m/assign` calls**:
   - Bind only: `uv run python tools/colab_api.py adopt --session exp01` *(optional: `--gpu G4` or `--endpoint <ep>`)*
   - Bind + upload + launch in one command:
     `uv run python tools/colab_api.py launch --session exp01 --adopt --script scripts/my_job.sh --bootstrap-villa --hf-repo <user/private-repo> --pass-hf-token --max-minutes 210`
   - Run a subsequent job on an already-bound `--session`:
     `uv run python tools/colab_api.py launch --session exp01 --reuse-session --script scripts/next_job.sh --max-minutes 180`
   *(Reusing/adopting a VM automatically clears any stale `/content/job_status.json` before starting the new detached process. Moreover, `adopt` queries the VM's `/api/sessions` & `/api/kernels` to bind the Web UI's existing primary `kernel_id`/`session_id` rather than spawning a second kernel — ensuring `poll` heartbeats reset Colab's 90-minute Web-UI browser-kernel idle reaper too.)*

## Standard Detached Job Lifecycle

1. **Check Compute-Unit Balance & Active Runtimes:**
   - `uv run python tools/colab_api.py usage`
   - `uv run python tools/colab_api.py sessions`
   - **Concurrent Session Isolation:** Inspect `sessions` before every action. Never touch, poll, `adopt`, or `teardown` runtimes belonging to other concurrent projects (e.g., `nih-sweep1`, `nih-sweep2`). Only use `--all` when every active runtime belongs to the current project.

2. **Launch Detached Job (Survives WebSocket Disconnects & ~60-Minute Token Expiry):**
   - `uv run python tools/colab_api.py launch --session exp01 --gpu A100 --script scripts/my_job.sh --bootstrap-villa --max-minutes 180`
   - Pass `--hf-repo <user/private-repo>` (injecting local `HF_TOKEN` via a `0600` temp env file deleted on exit) so checkpoints push directly to Hugging Face Hub before exit.

3. **Monitor Without Blocking Loops (Mandatory Kernel Keepalive):**
   - Schedule a one-shot wakeup using Antigravity's `schedule` tool at **`<= 7-10 minute`** intervals (`420-600s`) rather than polling in a shell loop.
   - **Critical Colab Idle-Reaper Rule:** Google Colab's headless idle reaper tracks **Jupyter kernel executions** (`colab_api.py poll` / `colab_api.py exec`) on an ~20-minute timer — detached background bash processes and HTTP `/files` downloads (`colab_api.py download`) do **NOT** reset the idle timer. Always poll via:
     `uv run python tools/colab_api.py poll --session exp01 --tail 80`
     (If a single `poll` call hits a transient websocket `Connection was lost`, retry `poll` once immediately so the kernel heartbeat resets; use `colab_api.py download` only as a supplement, never as a replacement for `poll`.)

4. **One-Shot Diagnostic Execution & Artifact Retrieval:**
   - Quick remote check: `uv run python tools/colab_api.py exec --session exp01 --code "import torch; print(torch.cuda.get_device_name(0))"`
   - Download outputs: `uv run python tools/colab_api.py download --session exp01 --remote /content/results.tar.gz --local scratch/results.tar.gz`

5. **Guaranteed Teardown OR Warm Session `handoff`:**
   - **Default (single-job teardown):** Immediately once `/content/job_status.json` reports `COMPLETED` or `FAILED` and results/HF sync are verified:
     `uv run python tools/colab_api.py teardown --session exp01`
     Confirm zero project sessions remain with `uv run python tools/colab_api.py sessions`.
   - **When the user asks to pass the warm GPU session off to follow-on jobs:** Do **NOT** call `teardown`. Instead:
     1. Download & verify all results first.
     2. Wipe project-specific `/content/...` scratch directories/files via `colab_api.py exec --session exp01` so the next job starts on a clean workspace.
     3. Hand off the warm VM cleanly:
        - Rebind to the next project's session name: `uv run python tools/colab_api.py handoff --session exp01 --to next-job`
        - Or release local claim while keeping the server VM warm (`[?] <endpoint>`) + print its browser URL: `uv run python tools/colab_api.py handoff --session exp01 --unclaim`
        - Or inspect/print the browser attach URL without renaming: `uv run python tools/colab_api.py handoff --session exp01`
