"""Automated verification tests for selective Monthly Progress Prize HF mirroring & release packages."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def _load_mirror_module():
    spec = importlib.util.spec_from_file_location(
        "mirror_progress_prize_hf", ROOT / "scripts" / "mirror_progress_prize_hf.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_jan2027_allowlist_and_private_blocklist() -> None:
    mod = _load_mirror_module()

    allowed_samples = [
        "phase2_wave1/stage2a_zero_retrain_eval.json",
        "phase2_wave1/p2_wave1_eval_summary.json",
        "phase2_wave1/p2_run0_control/swa_recal.pth",
        "phase2_wave1/p2_run2_cldice_psf/ckpt_003000.pth",
        "phase2_wave2/stage2c_step1000_diagnostic.json",
        "phase2_wave2/p2_wave2_eval_summary.json",
        "phase2_wave2/p2_wave2_p1c_continuity.png",
        "phase2_wave2/p2_run3_so2_phys3/swa_peak.pth",
        "phase2_wave2/p2_run3_so2_phys3/ckpt_002400.pth",
        "phase2_wave2/p2_run4_so2_ebdual/best_ema_val_loss.pth",
    ]
    for rel in allowed_samples:
        assert mod.is_allowed_jan2027_artifact(rel), f"Expected allowed: {rel}"

    blocked_samples = [
        "phase2_cache/phase2_corpus_and_flat_bench.tar.gz",
        "wheels/py314_cu130_x86_64/vc_reader-0.1.0-cp314-cp314-linux_x86_64.whl",
        "first_letters/pherc0175a_candidate.png",
        "title/phercparis4_title_crop.png",
        "phase3_private_scout/private_pilot_PHerc0358.png",
        "phase1b_ablation/p1b_run0/ckpt_001000.pth",
        "phase1c_wave2/p1c_run0_iso8um_baseline/ckpt_003000.pth",
        "phase2_wave2/p2_run3_so2_phys3/ckpt_000900.pth",
    ]
    for rel in blocked_samples:
        assert not mod.is_allowed_jan2027_artifact(rel), f"Expected blocked: {rel}"


def test_dec2026_allowlist_remains_isolated() -> None:
    mod = _load_mirror_module()

    assert mod.is_allowed_dec2026_artifact("phase1c_wave3/p1c_run4_eb_dual_surfacelock_lse_reg/ckpt_003000.pth")
    assert not mod.is_allowed_dec2026_artifact("phase2_cache/phase2_corpus_and_flat_bench.tar.gz")
    assert not mod.is_allowed_dec2026_artifact("phase2_wave1/p2_run0_control/swa_recal.pth")
    assert not mod.is_allowed_dec2026_artifact("phase2_wave2/p2_run3_so2_phys3/ckpt_002400.pth")


def test_jan2027_model_card_and_release_figures() -> None:
    mod = _load_mirror_module()
    card = mod.build_jan2027_model_card()

    assert "license: cc-by-nc-4.0" in card
    assert "ScrollPrize/villa@f182f60bde294c50583515b7a1e97e44386af848" in card
    for token in ("0.6334", "0.6859", "0.1886", "0.6424", "0.6287"):
        assert token in card, f"Missing verified metric {token} in Jan 2027 model card"
    assert "HF_TOKEN" not in card and not re.search(r"\bhf_[A-Za-z0-9]{20,}\b", card)

    for local_rel, _ in mod.JAN2027_LOCAL_RELEASE_FIGURES:
        p = ROOT / local_rel
        assert p.is_file(), f"Missing release figure: {p}"
        assert p.stat().st_size > 10_000, f"Release figure unexpectedly small: {p}"


def test_jan2027_discord_draft_within_limit() -> None:
    pkg = ROOT / "reports" / "jan2027_progress_prize_release" / "SUBMISSION_PACKAGE.md"
    assert pkg.is_file()
    text = pkg.read_text(encoding="utf-8")
    sec2 = text.split("## 2. Vesuvius Discord Announcement Draft", 1)[1].split("## 3. Official January 2027", 1)[0]
    lines = [
        ln[2:] if ln.startswith("> ") else ("" if ln.strip() == ">" else None)
        for ln in sec2.splitlines()
    ]
    post = "\n".join(x for x in lines if x is not None).strip()
    assert 400 <= len(post) <= 1950, f"Discord draft length {len(post)} outside [400, 1950]"
