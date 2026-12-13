"""Autonomous Windows-native Google Colab Pro+ controller (zero MCP, zero GCP).

Wraps `google-colab-cli` (`colab.exe` + `colab_cli.auth`) to:
- Check OAuth2 and Hugging Face credentials non-interactively (`auth-check`)
- Run one-time browser OAuth2 login (`login`, via `colab whoami` / `colab sessions`)
- Query compute-unit balance and active runtimes (`usage`, `sessions`)
- Launch detached background GPU jobs with hard `timeout` watchdogs, `EXIT` traps,
  and secure `0600` Hugging Face token injection (`launch`)
- Poll job status & log tails across ~60-minute proxy token refreshes (`poll`)
- Run quick synchronous Python diagnostics (`exec`)
- Explicitly tear down single or all runtimes (`teardown`)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_VILLA_COMMIT = "f182f60bde294c50583515b7a1e97e44386af848"
SUPPORTED_GPUS = ("T4", "L4", "A100", "G4", "H100")
BOOTSTRAP_SCRIPT_REL = Path("scripts") / "colab_bootstrap_villa.sh"


def resolve_colab_executable() -> list[str]:
    """Resolve the `colab` CLI executable inside the active venv or PATH."""
    scripts_dir = Path(sys.executable).parent
    for candidate in ("colab.exe", "colab"):
        exe = scripts_dir / candidate
        if exe.exists():
            return [str(exe)]
    found = shutil.which("colab")
    if found:
        return [found]
    return [sys.executable, "-m", "colab_cli.cli"]


def build_colab_command(
    subcommand_args: list[str],
    *,
    public_api: bool = False,
    auth: str = "oauth2",
    config_path: str | None = None,
) -> list[str]:
    """Construct a `colab` CLI argv with global flags placed before the subcommand."""
    cmd = resolve_colab_executable()
    cmd.extend(["--auth", auth])
    if public_api:
        cmd.append("--public-api")
    if config_path:
        cmd.extend(["--config", config_path])
    cmd.extend(subcommand_args)
    return cmd


def check_credentials_status() -> dict[str, Any]:
    """Non-interactively inspect cached Colab OAuth2 and Hugging Face credentials."""
    colab_source: str | None = None
    colab_has_token = False
    colab_error: str | None = None

    try:
        from colab_cli import auth as colab_auth

        token_raw = colab_auth._get_token_from_keyring()
        if token_raw:
            colab_has_token = True
            colab_source = "os_keyring"
        elif Path(colab_auth.LEGACY_TOKEN_PATH).exists():
            colab_has_token = True
            colab_source = "legacy_token_file"
    except Exception as exc:  # pragma: no cover - defensive fallback
        colab_error = str(exc)

    hf_has_token = False
    hf_source: str | None = None
    if os.environ.get("HF_TOKEN"):
        hf_has_token = True
        hf_source = "env:HF_TOKEN"
    else:
        try:
            from huggingface_hub import get_token

            if get_token():
                hf_has_token = True
                hf_source = "hf_cache"
        except Exception:
            pass

    return {
        "colab_oauth2_authenticated": colab_has_token,
        "colab_token_source": colab_source,
        "colab_check_error": colab_error,
        "hf_authenticated": hf_has_token,
        "hf_token_source": hf_source,
        "next_colab_login_cmd": "uv run python tools/colab_api.py login",
        "next_hf_login_cmd": "uv run hf auth login",
    }


def build_detached_wrapper_script(
    *,
    remote_job_script: str,
    max_minutes: int,
    bootstrap_villa: bool = False,
    villa_commit: str = DEFAULT_VILLA_COMMIT,
    hf_repo: str | None = None,
    wheel_cache_repo: str | None = None,
) -> str:
    """Create the Linux bash runner script executed detached inside `/content`."""
    if max_minutes <= 0:
        raise ValueError("max_minutes must be > 0")

    bootstrap_block = ""
    if bootstrap_villa:
        wheel_flag = (
            f" --wheel-cache-repo {shlex.quote(wheel_cache_repo)}"
            if wheel_cache_repo
            else ""
        )
        bootstrap_block = (
            f"echo '[runner] Bootstrapping ScrollPrize/villa ({villa_commit})...'\n"
            f"bash /content/colab_bootstrap_villa.sh --commit {shlex.quote(villa_commit)}{wheel_flag}\n"
        )

    hf_export = f"export VESUVIUS_HF_REPO={shlex.quote(hf_repo)}\n" if hf_repo else ""

    return f"""#!/usr/bin/env bash
set -uo pipefail

STATUS_FILE="/content/job_status.json"
ENV_FILE="/content/.vesuvius_env"
JOB_SCRIPT={shlex.quote(remote_job_script)}
MAX_MINUTES={int(max_minutes)}
STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
JOB_PID="$$"

write_status() {{
  local state="$1"
  local code="$2"
  local finished="$3"
  local tmp="${{STATUS_FILE}}.tmp"
  cat > "$tmp" <<EOF_JSON
{{
  "state": "${{state}}",
  "exit_code": ${{code}},
  "pid": ${{JOB_PID}},
  "job_script": "${{JOB_SCRIPT}}",
  "max_minutes": ${{MAX_MINUTES}},
  "started_at_utc": "${{STARTED_UTC}}",
  "updated_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "finished_at_utc": ${{finished}}
}}
EOF_JSON
  mv -f "$tmp" "$STATUS_FILE"
}}

cleanup_on_exit() {{
  local rc=$?
  # Always remove temporary secret env file before exiting.
  rm -f "$ENV_FILE"
  local now_json="\\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\\""
  if [[ "$rc" -eq 0 ]]; then
    write_status "COMPLETED" 0 "$now_json"
  elif [[ "$rc" -eq 124 ]]; then
    write_status "TIMED_OUT" 124 "$now_json"
  else
    write_status "FAILED" "$rc" "$now_json"
  fi
}}
trap cleanup_on_exit EXIT

write_status "RUNNING" 0 "null"

if [[ -f "$ENV_FILE" ]]; then
  chmod 600 "$ENV_FILE"
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

{hf_export}{bootstrap_block}echo "[runner] Starting $JOB_SCRIPT with ${{MAX_MINUTES}}m timeout..."
timeout --signal=TERM --kill-after=30s "${{MAX_MINUTES}}m" bash "$JOB_SCRIPT"
"""


def build_detached_launch_python(
    wrapper_script: str,
    *,
    hf_token: str | None = None,
) -> str:
    """Generate the short Python snippet sent to `colab exec` to spawn the detached runner."""
    wrapper_b64 = base64.b64encode(wrapper_script.encode("utf-8")).decode("ascii")
    env_b64 = ""
    if hf_token:
        env_payload = f"HF_TOKEN={shlex.quote(hf_token)}\n"
        env_b64 = base64.b64encode(env_payload.encode("utf-8")).decode("ascii")

    return (
        "import base64, os, pathlib, stat, subprocess\n"
        f"wrapper = base64.b64decode({wrapper_b64!r})\n"
        "runner_path = pathlib.Path('/content/vesuvius_detached_runner.sh')\n"
        "runner_path.write_bytes(wrapper)\n"
        "runner_path.chmod(0o755)\n"
        f"env_b64 = {env_b64!r}\n"
        "if env_b64:\n"
        "    env_path = pathlib.Path('/content/.vesuvius_env')\n"
        "    env_path.write_bytes(base64.b64decode(env_b64))\n"
        "    os.chmod(env_path, stat.S_IRUSR | stat.S_IWUSR)\n"
        "log_file = open('/content/job.log', 'wb')\n"
        "proc = subprocess.Popen(\n"
        "    ['bash', str(runner_path)],\n"
        "    cwd='/content',\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=log_file,\n"
        "    stderr=subprocess.STDOUT,\n"
        "    start_new_session=True,\n"
        "    close_fds=True,\n"
        ")\n"
        "pathlib.Path('/content/job.pid').write_text(str(proc.pid), encoding='utf-8')\n"
        "print(f'LAUNCHED_DETACHED_PID={proc.pid}')\n"
    )


def build_poll_python(tail_lines: int = 60) -> str:
    """Generate the short Python snippet sent to `colab exec` to read status & log tail."""
    return (
        "import json, pathlib\n"
        "status_p = pathlib.Path('/content/job_status.json')\n"
        "log_p = pathlib.Path('/content/job.log')\n"
        "pid_p = pathlib.Path('/content/job.pid')\n"
        "status = json.loads(status_p.read_text(encoding='utf-8')) if status_p.exists() else {'state': 'UNKNOWN'}\n"
        "pid = pid_p.read_text(encoding='utf-8').strip() if pid_p.exists() else None\n"
        "tail = []\n"
        "if log_p.exists():\n"
        f"    tail = log_p.read_text(encoding='utf-8', errors='replace').splitlines()[-{int(tail_lines)}:]\n"
        "print(json.dumps({'status': status, 'pid': pid, 'log_tail': tail}, indent=2))\n"
    )


def _run_subprocess(cmd: list[str], *, input_text: str | None = None) -> int:
    completed = subprocess.run(
        cmd,
        input=input_text,
        text=True if input_text is not None else False,
        check=False,
    )
    return completed.returncode


def cmd_auth_check(args: argparse.Namespace) -> int:
    status = check_credentials_status()
    print(json.dumps(status, indent=2))
    return 0


def cmd_login(args: argparse.Namespace) -> int:
    # Trigger interactive OAuth2 browser consent via read-only `whoami` + `sessions`.
    # Never invoke `colab auth` here (that injects VM-side GCP credentials into a kernel).
    rc = _run_subprocess(build_colab_command(["whoami"], public_api=args.public_api))
    if rc != 0:
        return rc
    return _run_subprocess(build_colab_command(["sessions"], public_api=args.public_api))


def cmd_usage(args: argparse.Namespace) -> int:
    return _run_subprocess(build_colab_command(["usage"], public_api=args.public_api))


def cmd_sessions(args: argparse.Namespace) -> int:
    return _run_subprocess(build_colab_command(["sessions"], public_api=args.public_api))


def cmd_launch(args: argparse.Namespace) -> int:
    script_path = Path(args.script).resolve()
    if not script_path.exists():
        print(f"Error: local script not found: {script_path}", file=sys.stderr)
        return 2

    remote_script = f"/content/{script_path.name}"
    wrapper = build_detached_wrapper_script(
        remote_job_script=remote_script,
        max_minutes=args.max_minutes,
        bootstrap_villa=args.bootstrap_villa,
        villa_commit=args.villa_commit,
        hf_repo=args.hf_repo,
        wheel_cache_repo=args.wheel_cache_repo,
    )

    hf_token = None
    if args.hf_repo or args.wheel_cache_repo or args.pass_hf_token:
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            try:
                from huggingface_hub import get_token

                hf_token = get_token()
            except Exception:
                hf_token = None

    new_args = ["new", "-s", args.session]
    if args.gpu:
        new_args.extend(["--gpu", args.gpu])
    new_cmd = build_colab_command(new_args, public_api=args.public_api)
    upload_cmds = [
        build_colab_command(
            ["upload", "-s", args.session, str(script_path), remote_script],
            public_api=args.public_api,
        )
    ]
    for spec in args.upload or []:
        if ":" not in spec:
            print(f"Error: --upload expects local_path:/remote/path, got {spec!r}", file=sys.stderr)
            return 2
        local_part, remote_part = spec.rsplit(":", 1)
        local_file = Path(local_part).resolve()
        if not local_file.exists():
            print(f"Error: extra upload file not found: {local_file}", file=sys.stderr)
            return 2
        upload_cmds.append(
            build_colab_command(
                ["upload", "-s", args.session, str(local_file), remote_part],
                public_api=args.public_api,
            )
        )
    if args.bootstrap_villa:
        repo_root = Path(__file__).resolve().parent.parent
        bootstrap_local = repo_root / BOOTSTRAP_SCRIPT_REL
        if not bootstrap_local.exists():
            print(f"Error: bootstrap script missing: {bootstrap_local}", file=sys.stderr)
            return 2
        upload_cmds.append(
            build_colab_command(
                [
                    "upload",
                    "-s",
                    args.session,
                    str(bootstrap_local),
                    "/content/colab_bootstrap_villa.sh",
                ],
                public_api=args.public_api,
            )
        )

    exec_cmd = build_colab_command(["exec", "-s", args.session], public_api=args.public_api)
    launch_py = build_detached_launch_python(wrapper, hf_token=hf_token)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "new_cmd": new_cmd,
                    "upload_cmds": upload_cmds,
                    "exec_cmd": exec_cmd,
                    "hf_token_detected": bool(hf_token),
                    "wheel_cache_repo": args.wheel_cache_repo,
                    "remote_script": remote_script,
                },
                indent=2,
            )
        )
        return 0

    for cmd in [new_cmd, *upload_cmds]:
        rc = _run_subprocess(cmd)
        if rc != 0:
            return rc

    return _run_subprocess(exec_cmd, input_text=launch_py)


def cmd_poll(args: argparse.Namespace) -> int:
    exec_cmd = build_colab_command(["exec", "-s", args.session], public_api=args.public_api)
    return _run_subprocess(exec_cmd, input_text=build_poll_python(tail_lines=args.tail))


def cmd_exec(args: argparse.Namespace) -> int:
    exec_cmd = build_colab_command(["exec", "-s", args.session], public_api=args.public_api)
    return _run_subprocess(exec_cmd, input_text=args.code)


def cmd_download(args: argparse.Namespace) -> int:
    local_path = Path(args.local)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    dl_cmd = build_colab_command(
        ["download", "-s", args.session, args.remote, str(local_path)],
        public_api=args.public_api,
    )
    return _run_subprocess(dl_cmd)


def cmd_teardown(args: argparse.Namespace) -> int:
    if args.all:
        stop_args = ["stop", "--all"]
    elif args.session:
        stop_args = ["stop", "-s", args.session]
    else:
        print("Error: specify --session <name> or --all", file=sys.stderr)
        return 2
    return _run_subprocess(build_colab_command(stop_args, public_api=args.public_api))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab_api.py",
        description="Autonomous Windows-native Google Colab Pro+ job controller (zero MCP, zero GCP).",
    )
    parser.add_argument(
        "--public-api",
        action="store_true",
        help="Use the Colab Public API endpoint (colaboratory.googleapis.com).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_auth = sub.add_parser("auth-check", help="Check cached Colab OAuth2 & HF tokens non-interactively.")
    p_auth.set_defaults(func=cmd_auth_check)

    p_login = sub.add_parser("login", help="Run one-time interactive browser OAuth2 login (zero GCP).")
    p_login.set_defaults(func=cmd_login)

    p_usage = sub.add_parser("usage", help="Show Colab Pro+ Compute Unit balance and burn rate.")
    p_usage.set_defaults(func=cmd_usage)

    p_sessions = sub.add_parser("sessions", help="List active server-side Colab sessions.")
    p_sessions.set_defaults(func=cmd_sessions)

    p_launch = sub.add_parser("launch", help="Allocate a runtime and start a detached background job.")
    p_launch.add_argument("--session", "-s", required=True, help="Named Colab session identifier.")
    p_launch.add_argument("--gpu", choices=SUPPORTED_GPUS, default=None, help="Accelerator type (omit for CPU).")
    p_launch.add_argument("--script", required=True, help="Local bash job script to upload and run.")
    p_launch.add_argument("--max-minutes", type=int, default=180, help="Hard remote timeout in minutes.")
    p_launch.add_argument(
        "--bootstrap-villa",
        action="store_true",
        help="Upload and run scripts/colab_bootstrap_villa.sh before the job script.",
    )
    p_launch.add_argument(
        "--villa-commit",
        default=DEFAULT_VILLA_COMMIT,
        help="Pinned ScrollPrize/villa commit SHA for bootstrap.",
    )
    p_launch.add_argument("--hf-repo", default=None, help="Private Hugging Face repo ID for checkpoint sync.")
    p_launch.add_argument(
        "--wheel-cache-repo",
        default=None,
        help="Private HF repo ID hosting pre-compiled Py3.14 C++/CUDA wheels (wheels/py314_cu130_x86_64/).",
    )
    p_launch.add_argument(
        "--pass-hf-token",
        action="store_true",
        help="Inject local HF_TOKEN via a 0600 temp file (deleted on exit).",
    )
    p_launch.add_argument(
        "--upload",
        action="append",
        default=[],
        help="Extra file to upload as local_path:/remote/path (repeatable).",
    )
    p_launch.add_argument("--dry-run", action="store_true", help="Print planned commands without allocating a VM.")
    p_launch.set_defaults(func=cmd_launch)

    p_poll = sub.add_parser("poll", help="Read detached job_status.json and tail /content/job.log.")
    p_poll.add_argument("--session", "-s", required=True, help="Named Colab session identifier.")
    p_poll.add_argument("--tail", type=int, default=60, help="Number of trailing log lines to return.")
    p_poll.set_defaults(func=cmd_poll)

    p_exec = sub.add_parser("exec", help="Execute a quick synchronous Python snippet on a running session.")
    p_exec.add_argument("--session", "-s", required=True, help="Named Colab session identifier.")
    p_exec.add_argument("--code", required=True, help="Python snippet to execute.")
    p_exec.set_defaults(func=cmd_exec)

    p_dl = sub.add_parser("download", help="Download a file from a running Colab session.")
    p_dl.add_argument("--session", "-s", required=True, help="Named Colab session identifier.")
    p_dl.add_argument("--remote", required=True, help="Remote path on the Colab VM.")
    p_dl.add_argument("--local", required=True, help="Local destination file path.")
    p_dl.set_defaults(func=cmd_download)

    p_td = sub.add_parser("teardown", help="Terminate a single session or all active Colab sessions.")
    p_td.add_argument("--session", "-s", default=None, help="Named session to terminate.")
    p_td.add_argument("--all", action="store_true", help="Terminate all active Colab sessions.")
    p_td.set_defaults(func=cmd_teardown)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
