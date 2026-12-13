"""Verification tests for Phase 1B upstream patches, paired ablation configs, and Colab API extensions."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.colab_api import build_parser


def test_upstream_patches_are_lf_clean_and_apply_cleanly() -> None:
    p1 = REPO_ROOT / "patches" / "01_fix_patch_finding_boolean_mask.patch"
    p2 = REPO_ROOT / "patches" / "02_feat_scroll_anchored_normalization.patch"
    assert p1.exists() and p1.stat().st_size > 500
    assert p2.exists() and p2.stat().st_size > 1000

    for patch_path in (p1, p2):
        raw = patch_path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{patch_path.name} must not have UTF-8 BOM"
        assert b"\r\n" not in raw, f"{patch_path.name} must use LF line endings for Linux git apply"

    villa_dir = REPO_ROOT / "external" / "villa"
    if (villa_dir / ".git").exists():
        branch = subprocess.check_output(
            ["git", "-C", str(villa_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
        ).strip()
        assert branch == "fix/ink-patch-finding-boolean-mask"
        chk = subprocess.run(
            ["git", "-C", str(villa_dir), "apply", "--check", str(p2)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert chk.returncode == 0, f"Patch 02 failed apply --check: {chk.stderr}"


def test_p1b_ablation_configs_match_identically_except_normalization() -> None:
    base = json.loads(
        (REPO_ROOT / "configs" / "p1b_baseline_robust_mad.json").read_text(encoding="utf-8")
    )
    ablat = json.loads(
        (REPO_ROOT / "configs" / "p1b_ablation_scroll_anchored.json").read_text(encoding="utf-8")
    )
    assert base["image_normalization"]["mode"] == "robust_mad"
    assert ablat["image_normalization"]["mode"] == "scroll_anchored"

    ignored_keys = {"description", "experiment_id", "out_dir", "image_normalization"}
    base_core = {k: v for k, v in base.items() if k not in ignored_keys}
    ablat_core = {k: v for k, v in ablat.items() if k not in ignored_keys}
    assert base_core == ablat_core
    assert base["seed"] == 42
    assert any(d["split"] == "validation" and d["sampling_scroll"] == "0814" for d in base["datasets"])


def test_colab_api_upload_and_download_cli_arguments() -> None:
    parser = build_parser()
    launch_args = parser.parse_args(
        [
            "launch",
            "--session",
            "test-s",
            "--gpu",
            "T4",
            "--script",
            "scripts/colab_p1_smoke.sh",
            "--upload",
            "a.tar.gz:/content/a.tar.gz",
            "--upload",
            "b.json:/content/b.json",
            "--dry-run",
        ]
    )
    assert launch_args.upload == ["a.tar.gz:/content/a.tar.gz", "b.json:/content/b.json"]

    dl_args = parser.parse_args(
        [
            "download",
            "--session",
            "test-s",
            "--remote",
            "/content/runs/out.json",
            "--local",
            "reports/out.json",
        ]
    )
    assert dl_args.remote == "/content/runs/out.json"
    assert dl_args.local == "reports/out.json"
