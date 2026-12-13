"""Local 0-CU verification tests for Phase 1C Wave 1 engineering upgrades."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile

from vesuvius_lab.embargo import generate_embargoed_split
from vesuvius_lab.radiometry import (
    estimate_scroll_anchors,
    normalize_patch_robust_mad,
    normalize_scroll_anchored,
    papyrus_masked_local_normalize,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_fast_wheel_cache_bootstrap_and_colab_cli_flags():
    sh_path = REPO_ROOT / "scripts" / "colab_bootstrap_villa.sh"
    raw = sh_path.read_bytes()
    assert b"\r\n" not in raw, "colab_bootstrap_villa.sh must use LF line endings"
    text = raw.decode("utf-8")
    assert "--wheel-cache-repo" in text
    assert "--no-sources" in text
    assert "uv sync --extra models --extra tests" in text  # automatic fallback preserved

    cmd = [
        sys.executable,
        str(REPO_ROOT / "tools" / "colab_api.py"),
        "launch",
        "--session",
        "dry-p1c",
        "--gpu",
        "T4",
        "--script",
        "scripts/colab_run_p1b_ablation.sh",
        "--bootstrap-villa",
        "--wheel-cache-repo",
        "bedraggler/vesuvius-p1-ink-ablation",
        "--dry-run",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=str(REPO_ROOT))
    payload = json.loads(res.stdout)
    assert payload["wheel_cache_repo"] == "bedraggler/vesuvius-p1-ink-ablation"
    assert payload["remote_script"] == "/content/colab_run_p1b_ablation.sh"


def test_papyrus_masked_local_removes_shading_and_resists_void_drift():
    rng = np.random.default_rng(42)
    # Construct synthetic scroll volume with air (~20) and papyrus (~120, std ~16).
    vol = np.concatenate(
        [
            rng.normal(20.0, 5.0, size=20_000),
            rng.normal(120.0, 16.0, size=60_000),
        ]
    ).clip(1, 254).astype(np.uint8)
    profile = estimate_scroll_anchors(vol, scroll_id="synth_scroll")

    # 1. Spatial beam-hardening shading test (+30 intensity shift across a ~25 cm sheet).
    pap_clean = rng.normal(120.0, 16.0, size=(17, 64, 64)).clip(75, 240).astype(np.float32)
    pap_shaded = (pap_clean + 30.0).clip(75, 250).astype(np.float32)

    glob_drift = abs(
        float(np.median(normalize_scroll_anchored(pap_shaded, profile)))
        - float(np.median(normalize_scroll_anchored(pap_clean, profile)))
    )
    eb_drift = abs(
        float(np.median(papyrus_masked_local_normalize(pap_shaded, profile, credibility_k=512.0)))
        - float(np.median(papyrus_masked_local_normalize(pap_clean, profile, credibility_k=512.0)))
    )
    assert glob_drift > 1.2, "Global scroll_anchored should retain the +30 shading shift"
    assert eb_drift < 0.08 * glob_drift, (
        f"papyrus_masked_local must remove >92% of shading drift (eb={eb_drift:.4f}, glob={glob_drift:.4f})"
    )

    # 2. Crack/void invariance test (0% -> 85% air void + 100% pure air edge case).
    base_pap = rng.normal(120.0, 16.0, size=10_000).clip(80, 240).astype(np.float32)
    air_vox = rng.normal(18.0, 4.0, size=60_000).clip(1, 35).astype(np.float32)

    ref_eb = float(np.median(papyrus_masked_local_normalize(base_pap, profile)))
    patch_85_void = np.concatenate([base_pap, air_vox[:56_666]])
    eb_85_pap = float(np.median(papyrus_masked_local_normalize(patch_85_void, profile)[: base_pap.size]))
    mad_0 = float(np.median(normalize_patch_robust_mad(base_pap)))
    mad_85 = float(np.median(normalize_patch_robust_mad(patch_85_void)[: base_pap.size]))

    assert abs(mad_85 - mad_0) > 1.5, "Stock robust_mad must exhibit severe void drift at 85% air"
    assert abs(eb_85_pap - ref_eb) < 0.05, (
        f"papyrus_masked_local drift at 85% void too large: {abs(eb_85_pap - ref_eb):.4f}"
    )

    # 3. 100% pure air patch must stay finite and gracefully shrink to global anchors.
    pure_air = np.full((17, 32, 32), 18.0, dtype=np.float32)
    out_air = papyrus_masked_local_normalize(pure_air, profile)
    assert np.all(np.isfinite(out_air))
    assert out_air.dtype == np.float32
    assert float(np.mean(out_air)) < -3.0


def test_isotropic_l0_roi_selection_and_zero_leakage_on_real_w00():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from colab_stage_isotropic_8um import select_dense_l0_roi

    w00_dir = REPO_ROOT / "data" / "ink_masks" / "phercparis4" / "w00_20231016151002"
    sup = np.asarray(tifffile.imread(w00_dir / "supervision.tif"))
    ink = np.asarray(tifffile.imread(w00_dir / "inklabels.tif"))

    ry0, rx0, ry1, rx1 = select_dense_l0_roi(sup, ink, roi_side=4096)
    assert (ry1 - ry0) == 4096 and (rx1 - rx0) == 4096
    assert ry0 % 128 == 0 and rx0 % 128 == 0

    sup_roi = ((sup[ry0:ry1, rx0:rx1] > 0).astype(np.uint8)) * 255
    ink_roi = ((ink[ry0:ry1, rx0:rx1] > 0).astype(np.uint8)) * 255
    split = generate_embargoed_split(
        sup_roi,
        ink_roi,
        patch_yx=(128, 128),
        embargo_px=256,
        target_val_ink_fraction=0.20,
        hardneg_min_side=256,
        overlap=0.5,
        min_labeled_coverage=0.02,
        seed=42,
    )
    audit = split["metrics"]["post_embargo_leakage_audit"]
    assert audit["val_ct_voxel_leak_fraction"] == 0.0
    assert audit["identical_bbox_count"] == 0
    assert split["metrics"]["split_ink_components"] == 0
    assert split["metrics"]["hard_negative"]["found"] is True
    # 4096x4096 + 128 px halo is at most 34x34 = 1,156 chunks; occupied chunks must be <= 1,100.
    assert ((ry1 - ry0) // 128) * ((rx1 - rx0) // 128) == 1024


def test_macroscopic_3d_void_detector_separates_cracks_from_fibrous_papyrus():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from colab_eval_p1c import compute_macroscopic_void_mask

    rng = np.random.default_rng(7)
    # Intact fibrous papyrus (mean 115, std 20) with occasional single-slice dark pores -> 0% macro void.
    intact = rng.normal(115.0, 20.0, size=(17, 256, 256)).clip(10, 240).astype(np.uint8)
    # Sprinkle 15% single-slice lumen pores (not through-thickness cracks).
    pores = rng.random(intact.shape) < 0.15
    intact[pores] = 25
    mask_intact = compute_macroscopic_void_mask(intact, air_threshold_otsu=70.0, patch_xy=64, min_void_frac=0.25)
    assert float(np.mean(mask_intact)) == 0.0

    # Now carve a genuine through-thickness macroscopic crack covering the left half (all 17 Z slices = air 15).
    cracked = intact.copy()
    cracked[:, :, :96] = 15
    mask_cracked = compute_macroscopic_void_mask(cracked, air_threshold_otsu=70.0, patch_xy=64, min_void_frac=0.25)
    frac_flagged = float(np.mean(mask_cracked))
    assert 0.30 <= frac_flagged <= 0.60, f"Expected crack band ~38-45%, got {frac_flagged:.3f}"
    assert bool(mask_cracked[128, 80]) is True
    assert bool(mask_cracked[128, 220]) is False


def test_wave2_evaluator_multichannel_stack_metrics_and_configs():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from colab_eval_p1c import (
        compute_binary_metrics,
        rescale_prob_for_display,
        stack_normalized_patches,
    )

    # 1. Verify multi-channel (2, D, H, W) and 1-channel (D, H, W) patch stacking.
    p_1ch = [np.zeros((17, 128, 128), dtype=np.float32) for _ in range(3)]
    p_2ch = [np.zeros((2, 17, 128, 128), dtype=np.float32) for _ in range(3)]
    assert stack_normalized_patches(p_1ch).shape == (3, 1, 17, 128, 128)
    assert stack_normalized_patches(p_2ch).shape == (3, 2, 17, 128, 128)

    # 2. Verify expanded metrics (ECE, FPR@0.5, FPR@0.25, mean pos/neg probs).
    rng = np.random.default_rng(12)
    y = np.zeros(2000, dtype=np.uint8)
    y[:400] = 1
    p = np.where(y == 1, rng.uniform(0.65, 0.98, size=2000), rng.uniform(0.01, 0.22, size=2000)).astype(np.float32)
    m = compute_binary_metrics(p, y)
    assert m["auprc"] > 0.99
    assert m["fpr_at_0p5"] == 0.0
    assert m["fpr_at_0p25"] == 0.0
    assert 0.0 <= m["ece_15bin"] <= 0.25
    assert m["mean_pos_prob"] > 0.75 and m["mean_neg_prob"] < 0.15

    # 3. Verify selective rescaling: 0.5-smoothed rescales, AMbLS-HN (0.0) stays calibrated.
    raw_p = np.array([[0.25, 0.50, 0.75]], dtype=np.float32)
    np.testing.assert_allclose(rescale_prob_for_display(raw_p, 0.5), [[0.0, 0.5, 1.0]], atol=1e-6)
    np.testing.assert_allclose(rescale_prob_for_display(raw_p, 0.0), [[0.25, 0.5, 0.75]], atol=1e-6)

    # 4. Verify all 4 Wave-2 configs share identical seed/budget/datasets and valid progressive deltas.
    run_names = [
        "p1c_run0_iso8um_baseline",
        "p1c_run1_ambls_hn_loss",
        "p1c_run2_eb_dual_c2",
        "p1c_run3_surfacelock_attn_z",
    ]
    cfgs = [json.loads((REPO_ROOT / "configs" / f"{n}.json").read_text(encoding="utf-8")) for n in run_names]
    for cfg in cfgs:
        assert cfg["seed"] == 42
        assert cfg["patch_size"] == [17, 128, 128]
        assert cfg["batch_size"] == 16
        assert cfg["num_iterations"] == 3000
        assert cfg["datasets"] == cfgs[0]["datasets"]
    assert cfgs[0]["image_normalization"]["mode"] == "robust_mad" and cfgs[0]["in_channels"] == 1
    assert cfgs[1]["image_normalization"]["mode"] == "scroll_anchored" and cfgs[1]["in_channels"] == 1
    assert cfgs[2]["image_normalization"]["mode"] == "eb_dual" and cfgs[2]["in_channels"] == 2
    assert cfgs[3]["model_config"]["stem_pool_mode"] == "surface_lock_attn" and cfgs[3]["in_channels"] == 2

    # 5. Verify Wave-2 runner script and Patch 03 are strictly LF-clean.
    assert b"\r\n" not in (REPO_ROOT / "patches" / "03_feat_coscientist_wave2_stack.patch").read_bytes()
    assert b"\r\n" not in (REPO_ROOT / "scripts" / "colab_run_p1c_wave2.sh").read_bytes()


def test_wave3_configs_patch04_and_best_ckpt_selector(tmp_path):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from colab_eval_p1c import _select_checkpoint

    # 1. Verify _select_checkpoint prefers best_val_loss.pth and falls back to best_val_balanced_accuracy.pth.
    d1 = tmp_path / "run_w3"
    d1.mkdir()
    (d1 / "best_val_loss.pth").write_bytes(b"a")
    (d1 / "best_val_balanced_accuracy.pth").write_bytes(b"b")
    assert _select_checkpoint(d1, "best") == d1 / "best_val_loss.pth"

    d2 = tmp_path / "run_w2"
    d2.mkdir()
    (d2 / "best_val_balanced_accuracy.pth").write_bytes(b"b")
    assert _select_checkpoint(d2, "best") == d2 / "best_val_balanced_accuracy.pth"

    # 2. Verify Patch 04 and Wave-3 runner are strictly LF-clean.
    assert b"\r\n" not in (REPO_ROOT / "patches" / "04_feat_wave3_warmup_lse_regularization.patch").read_bytes()
    assert b"\r\n" not in (REPO_ROOT / "scripts" / "colab_run_p1c_wave3.sh").read_bytes()

    # 3. Verify Run 4 (EB-Dual C=2) and Run 5 (EB-Phys3 C=3) share identical regularized Wave-3 setup.
    r4 = json.loads((REPO_ROOT / "configs" / "p1c_run4_eb_dual_surfacelock_lse_reg.json").read_text(encoding="utf-8"))
    r5 = json.loads((REPO_ROOT / "configs" / "p1c_run5_eb_phys3_surfacelock_lse_reg.json").read_text(encoding="utf-8"))
    r0 = json.loads((REPO_ROOT / "configs" / "p1c_run0_iso8um_baseline.json").read_text(encoding="utf-8"))
    for cfg in (r4, r5):
        assert cfg["datasets"] == r0["datasets"]
        assert cfg["optimizer"] == "adamw"
        assert cfg["ema"]["enabled"] is True
        assert cfg["best_checkpoint_metric"] == "val_loss"
        assert cfg["model_config"]["stem_pool_mode"] == "surface_lock_lse"
        assert cfg["model_config"]["stem_dropout"] == 0.10
        assert cfg["loss"]["terms"][0]["hn_warmup_steps"] == 600
    assert r4["in_channels"] == 2 and r4["image_normalization"]["mode"] == "eb_dual"
    assert r5["in_channels"] == 3 and r5["image_normalization"]["mode"] == "eb_phys3"


def test_progress_prize_hf_mirror_allowlist_and_model_card():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from mirror_progress_prize_hf import build_dec2026_model_card, is_allowed_dec2026_artifact

    # Allowed finalized Wave-2 & Wave-3 Progress Prize artifacts.
    assert is_allowed_dec2026_artifact("phase1c_wave2/p1c_run0_iso8um_baseline/ckpt_003000.pth")
    assert is_allowed_dec2026_artifact("phase1c_wave2/p1c_run3_surfacelock_attn_z/best_val_balanced_accuracy.pth")
    assert is_allowed_dec2026_artifact("phase1c_wave2/p1c_eval_comparison.json")
    assert is_allowed_dec2026_artifact("phase1c_wave3/p1c_run4_eb_dual_surfacelock_lse_reg/best_val_loss.pth")
    assert is_allowed_dec2026_artifact("phase1c_wave3/p1c_run5_eb_phys3_surfacelock_lse_reg/ckpt_003000.pth")
    assert is_allowed_dec2026_artifact("phase1c_wave3/p1c_wave3_full6_eval_comparison.json")
    assert is_allowed_dec2026_artifact("phase1c_wave3/p1c_wave3_full6_visual_comparison.png")

    # Strictly forbidden private/unsubmitted artifacts.
    assert not is_allowed_dec2026_artifact("wheels/py314_cu130_x86_64/volume_cartographer-3.0.3-cp314-cp314-linux_x86_64.whl")
    assert not is_allowed_dec2026_artifact("phase1b_ablation/p1b_ablation_scroll_anchored/ckpt_003000.pth")
    assert not is_allowed_dec2026_artifact("first_letters/scroll_candidate.png")
    assert not is_allowed_dec2026_artifact("title/phercparis4_title_crop.tif")
    assert not is_allowed_dec2026_artifact(".gitattributes")

    card = build_dec2026_model_card()
    assert "license: cc-by-nc-4.0" in card
    assert "ScrollPrize/villa/pull/2996" in card
    assert "lrcarpenter28/vesuvius-ink-diagnostics" in card
    assert "0.3565" in card and "0.7875" in card and "0.5147" in card
