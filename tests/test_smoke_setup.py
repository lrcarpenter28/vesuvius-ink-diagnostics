"""Milestone 0 verification tests: workspace guardrails, RTX 3080 CUDA gate, Colab API, and Zarr v3 S3 streaming."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import yaml
import zarr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.smoke_test_s3_zarr import DEFAULT_S3_ZARR_URI, stream_slice_stats
from tools.colab_api import (
    _discover_existing_jupyter_ids,
    build_colab_command,
    build_colab_subprocess_env,
    build_detached_launch_python,
    build_detached_wrapper_script,
    build_poll_python,
    select_adoptable_assignment,
)


def _parse_frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines and lines[0].strip() == "---", f"{path} must start with YAML frontmatter '---'"
    closing_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            closing_idx = idx
            break
    assert closing_idx is not None, f"{path} missing closing '---' YAML frontmatter delimiter"
    raw_yaml = "\n".join(lines[1:closing_idx])
    assert "## " not in raw_yaml, f"{path} frontmatter contains corrupted markdown heading"
    parsed = yaml.safe_load(raw_yaml)
    assert isinstance(parsed, dict), f"{path} frontmatter did not parse as a YAML mapping"
    return parsed


def test_workspace_structure_and_valid_frontmatter() -> None:
    assert (REPO_ROOT / "AGENTS.md").exists()
    assert (REPO_ROOT / "SPEC.md").exists()
    assert (REPO_ROOT / "scripts" / "colab_bootstrap_villa.sh").exists()
    assert not (REPO_ROOT / ".agents" / "mcp_config.json").exists()

    rule_fm = _parse_frontmatter(REPO_ROOT / ".agents" / "rules" / "vesuvius-compliance.md")
    assert rule_fm["trigger"] == "glob"
    assert "//*." not in rule_fm["globs"]
    assert "external/villa/vesuvius/**/*.py" in rule_fm["globs"]
    assert rule_fm["description"]

    exp_fm = _parse_frontmatter(
        REPO_ROOT / ".agents" / "skills" / "vesuvius-experiment" / "SKILL.md"
    )
    assert exp_fm["name"] == "vesuvius-experiment"
    assert exp_fm["description"]

    colab_fm = _parse_frontmatter(
        REPO_ROOT / ".agents" / "skills" / "colab-runner" / "SKILL.md"
    )
    assert colab_fm["name"] == "colab-runner"
    assert colab_fm["description"]


def test_local_rtx_3080_cuda_fp16_smoke_gate() -> None:
    assert torch.cuda.is_available(), "CUDA must be available on local NVIDIA RTX 3080"
    gpu_name = torch.cuda.get_device_name(0)
    assert "RTX 3080" in gpu_name, f"Expected RTX 3080, got {gpu_name!r}"

    class MiniHybrid3D2D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem3d = nn.Sequential(
                nn.Conv3d(1, 8, kernel_size=3, padding=1),
                nn.GroupNorm(4, 8),
                nn.SiLU(),
            )
            self.head2d = nn.Conv2d(8, 1, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat3d = self.stem3d(x)
            proj2d = feat3d.max(dim=2).values
            return self.head2d(proj2d)

    torch.manual_seed(42)
    model = MiniHybrid3D2D().to("cuda")
    x = torch.randn(1, 1, 16, 64, 64, device="cuda")
    target = torch.full((1, 1, 64, 64), 0.25, device="cuda")
    target[:, :, 16:48, 16:48] = 0.75

    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits = model(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target)

    loss.backward()
    assert torch.isfinite(loss).item()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all().item(), f"Non-finite grad in {name}"


def test_colab_api_cli_and_detached_runner_generation() -> None:
    help_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "colab_api.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "launch" in help_proc.stdout
    assert "teardown" in help_proc.stdout

    auth_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "colab_api.py"), "auth-check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert auth_proc.returncode == 0
    payload = json.loads(auth_proc.stdout)
    assert "colab_oauth2_authenticated" in payload
    assert "hf_authenticated" in payload

    wrapper = build_detached_wrapper_script(
        remote_job_script="/content/train.sh",
        max_minutes=90,
        bootstrap_villa=True,
        hf_repo="user/private-vesuvius",
    )
    assert "MAX_MINUTES=90" in wrapper
    assert 'timeout --signal=TERM --kill-after=30s "${MAX_MINUTES}m"' in wrapper
    assert "trap cleanup_on_exit EXIT" in wrapper
    assert 'rm -f "$ENV_FILE"' in wrapper
    assert "job_status.json" in wrapper
    assert "colab_bootstrap_villa.sh" in wrapper

    launcher_py = build_detached_launch_python(wrapper, hf_token="hf_dummy_token")
    assert "start_new_session=True" in launcher_py
    assert "stat.S_IRUSR | stat.S_IWUSR" in launcher_py
    assert "hf_dummy_token" not in launcher_py  # must be base64-encoded, never plaintext

    poll_py = build_poll_python(tail_lines=40)
    assert "job_status.json" in poll_py
    assert "[-40:]" in poll_py

    cmd = build_colab_command(["stop", "--all"], public_api=True)
    assert "--public-api" in cmd
    assert cmd.index("--public-api") < cmd.index("stop")


def test_colab_api_adopt_handoff_and_antispam_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COLAB_CLI_ASSIGN_RETRIES", raising=False)
    monkeypatch.delenv("COLAB_CLI_RETRY_BACKOFF", raising=False)
    monkeypatch.delenv("COLAB_CLI_REQUEST_TIMEOUT", raising=False)
    env = build_colab_subprocess_env()
    assert env["COLAB_CLI_ASSIGN_RETRIES"] == "1"
    assert env["COLAB_CLI_RETRY_BACKOFF"] == "5"
    assert env["COLAB_CLI_REQUEST_TIMEOUT"] == "60"

    wrapper = build_detached_wrapper_script(remote_job_script="/content/train.sh", max_minutes=60)
    launcher_py = build_detached_launch_python(wrapper)
    assert "pathlib.Path('/content/job_status.json').unlink(missing_ok=True)" in launcher_py

    def _mk(ep: str, acc: str, shp: str = "STANDARD", var: str = "GPU"):
        return SimpleNamespace(
            endpoint=ep,
            accelerator=SimpleNamespace(value=acc),
            machine_shape=SimpleNamespace(name=shp),
            variant=SimpleNamespace(name=var),
        )

    claimed = {"ep-l4": "nih-sweep2", "ep-t4": "nih-sweep1"}
    all_rt = [
        _mk("ep-l4", "L4"),
        _mk("ep-t4", "T4"),
        _mk("ep-a100", "A100", "HIGH_RAM"),
        _mk("ep-g4", "G4"),
        _mk("ep-h100", "H100"),
    ]
    picked = select_adoptable_assignment(all_rt, claimed, session="vesuvius-w8")
    assert picked.endpoint == "ep-h100"
    assert select_adoptable_assignment(all_rt[:4], claimed, session="vesuvius-w8").endpoint == "ep-g4"
    assert select_adoptable_assignment(all_rt, claimed, session="vesuvius-w8", gpu="A100").endpoint == "ep-a100"

    with pytest.raises(ValueError, match="nih-sweep2"):
        select_adoptable_assignment(all_rt, claimed, session="vesuvius-w8", endpoint="ep-l4")

    with pytest.raises(LookupError):
        select_adoptable_assignment(all_rt[:2], claimed, session="vesuvius-w8")

    dry_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "colab_api.py"),
            "launch",
            "--dry-run",
            "--reuse-session",
            "--session",
            "vesuvius-w8",
            "--script",
            str(REPO_ROOT / "scripts" / "colab_run_phase4_wave8.sh"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    assert json.loads(dry_proc.stdout)["new_cmd"] is None

    for sub in ("adopt", "handoff"):
        hp = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "colab_api.py"), sub, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert hp.returncode == 0, f"{sub} --help failed: {hp.stderr}"

    import requests

    def _fake_get(url: str, headers=None, timeout=None):
        if url.endswith("/api/sessions"):
            return SimpleNamespace(
                ok=True,
                json=lambda: [{"id": "sess-ui-1", "kernel": {"id": "kern-ui-1"}}],
            )
        return SimpleNamespace(ok=False, json=lambda: [])

    monkeypatch.setattr(requests, "get", _fake_get)
    assert _discover_existing_jupyter_ids("https://example.colab.dev", "tok") == ("kern-ui-1", "sess-ui-1")


def test_live_anonymous_s3_ome_zarr_v3_streaming() -> None:
    assert zarr.__version__.startswith("3."), f"Expected Zarr v3, got {zarr.__version__}"
    stats = stream_slice_stats(uri=DEFAULT_S3_ZARR_URI, level="auto")
    assert stats["slice_shape"][0] > 0 and stats["slice_shape"][1] > 0
    assert stats["max"] > stats["min"], "Expected non-zero CT dynamic range"
    assert len(stats["available_levels"]) >= 2
