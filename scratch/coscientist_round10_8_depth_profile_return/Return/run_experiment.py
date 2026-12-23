"""Reproducible paired synthetic experiment for CT depth-profile correspondence.

Workflow:
  1. Calibration split: 16 fresh independent parents (SeedSequence [20260101, 1, j]).
     Calibrates ONLY scalar CI dispersion multiplier `se_scale` for M1 and M2 to hit
     >= 95% empirical coverage on calibration displaced regimes, then FREEZES configs.
  2. Independent test split: 32 fresh independent parents (SeedSequence [20260202, 2, j]).
     Evaluates frozen M1, M2, and Always-Abstain control strictly blind on shuffled
     isolated observations in BOTH directions (A->B and B->A).
  3. Falsification tests & exposed 8-world legacy fixture regression checks (strictly
     separate from independent test validation performance).

Usage:
    python3 -u depth_profile_study/run_experiment.py --benchmark-one
    python3 -u depth_profile_study/run_experiment.py --run-all
"""

import argparse
import csv
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import platform
import sys
import time
import numpy as np
import scipy
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
import depth_profile_verifier as dpv

N_GRID = 136
MID = 5.5
Z_AX = np.arange(12, dtype=float) - MID
OUTER_PLANES = (3, 4, 7, 8)
DATA_DIR = os.path.join(THIS_DIR, "data")


# ---------------------------------------------------------------------------
# 1. Synthetic Parent & Paired Clean-Signal Intervention Generator
# ---------------------------------------------------------------------------

def gen_texture(rng, pitch):
    angle = rng.uniform(0, math.pi)
    c, s = math.cos(angle), math.sin(angle)
    transform = np.array([[0.65 * c, -1.45 * s], [0.65 * s, 1.45 * c]])
    span = N_GRID * pitch
    sites = rng.uniform(0, span, (2, int(span ** 2 / 45 ** 2))).T
    xy = np.indices((N_GRID, N_GRID))[::-1].reshape(2, -1).T * pitch
    distances = cKDTree(sites @ transform).query(xy @ transform, k=2)[0]
    walls = np.exp(-np.square(np.diff(distances, axis=1) / 14.0)).reshape(N_GRID, N_GRID)
    band = ndi.gaussian_filter(rng.standard_normal((N_GRID, N_GRID)), (10.0 / pitch, 28.0 / pitch))
    t = walls + 0.55 * band
    t -= t.mean()
    return t / t.std()


def gen_correlated_noise(rng, shape=(12, N_GRID, N_GRID), sigma=0.45, rho_z=0.6, sigma_lat=1.1):
    raw = rng.standard_normal(shape)
    lat = np.empty_like(raw)
    for k in range(shape[0]):
        f = ndi.gaussian_filter(raw[k], sigma=sigma_lat, mode="wrap")
        lat[k] = f / max(f.std(), 1e-8)
    out = np.empty_like(lat)
    out[0] = lat[0]
    scale = math.sqrt(1.0 - rho_z ** 2)
    for k in range(1, shape[0]):
        out[k] = rho_z * out[k - 1] + scale * lat[k]
    return out * sigma


def build_parent_suite(split_seed_prefix, split_id, parent_id):
    """Build all 35 paired clean-signal interventions for one independent parent.
    Crosses pitch x subvoxel_phase x independent continuous shift direction.
    Keeps geometry, proposal, masks, and noise identical across clean-signal interventions.
    """
    pitches = (8.640, 9.362)
    phases = ((0.0, 0.0), (0.37, -0.29))
    pitch = pitches[parent_id % 2]
    ph_y, ph_x = phases[(parent_id // 2) % 2]

    seed_tuple = [split_seed_prefix, split_id, parent_id]
    ss = np.random.SeedSequence(seed_tuple).spawn(6)
    g_rng, t_rng, n_rng, cn_rng, l3_rng, tilt_rng = [np.random.default_rng(s) for s in ss]

    a = gen_texture(t_rng, pitch)
    b = gen_texture(t_rng, pitch)
    c3 = gen_texture(l3_rng, pitch)
    eps = n_rng.normal(0.0, 0.45, (12, N_GRID, N_GRID))
    eps_corr = gen_correlated_noise(cn_rng, (12, N_GRID, N_GRID), sigma=0.45, rho_z=0.6, sigma_lat=1.1)

    angle = float(g_rng.uniform(0.0, 2.0 * math.pi))
    unit = np.array([math.sin(angle), math.cos(angle)])

    # Random planar tilt orientation per parent (bounded inside slab)
    tilt_ang = float(tilt_rng.uniform(0.0, 2.0 * math.pi))
    z0_tilt = float(tilt_rng.uniform(-0.6, 0.6))
    t_mag = 0.9  # voxels per 100 um (~ +/-0.85 voxels across disk)
    ty_true = t_mag * math.sin(tilt_ang)
    tx_true = t_mag * math.cos(tilt_ang)

    base_axis = np.linspace(-480.0, 480.0, round(960.0 / pitch) + 1)
    axis_y = base_axis + ph_y * pitch
    axis_x = base_axis + ph_x * pitch
    disk = base_axis[:, None] ** 2 + base_axis[None, :] ** 2 <= 95.0 ** 2
    z = Z_AX.reshape(-1, 1, 1)

    def make_obs(y, missing_fn=None):
        valid = np.ones(y.shape, dtype=bool)
        if missing_fn is not None:
            missing_fn(valid)
        return dict(
            volume=np.where(valid, y, np.nan),
            valid=valid,
            pitch_um=float(pitch),
            axis_um=base_axis.copy(),
            axis_y_um=axis_y.copy(),
            axis_x_um=axis_x.copy(),
            disk=disk.copy(),
            proposal_um=(0.0, 0.0),
        )

    def mix_w(partner, w):
        wt = 1.0 / (1.0 + np.exp(-z / w))
        return (1.0 - wt) * a + wt * partner + eps

    def shift_a(dist_um):
        if dist_um == 0.0:
            return a
        return ndi.shift(a, (dist_um / pitch) * unit, order=3, mode="reflect")

    moved_cache = {d: shift_a(d) for d in (0.0, 18.0, 23.0, 24.5, 25.0, 25.5, 27.0, 34.0)}

    # List of (regime, category, truth_decision, true_shift_um, w_true, obs_fwd)
    # Categories: support_target, boundary_25, contradict_target, wrong_target, unrelated_target, noise_target, clip_abstain
    items = []

    # 1. Exact identity (0 um, clean signal = a + eps, invariant to w)
    items.append(("shift0", "support_target", "SUPPORT", 0.0, 0.55, make_obs(a + eps)))

    # 2. Crossed translations across widths w in {0.55, 1.5, 3.0}
    # Full 8-distance translation ladder at w=1.5; anchor ladder {18, 25, 34} + unrelated at w=0.55 and 3.0
    for w in (0.55, 1.5, 3.0):
        items.append((f"unrelated_w{w}", "unrelated_target", "ABSTAIN", np.nan, w, make_obs(mix_w(b, w))))
        ds = (18.0, 23.0, 24.5, 25.0, 25.5, 27.0, 34.0) if w == 1.5 else (18.0, 25.0, 34.0)
        for d in ds:
            if d < 24.0:
                cat, tr = "support_target", "SUPPORT"
            elif d <= 25.0:
                cat, tr = "boundary_le25", "SUPPORT"
            elif d < 26.0:
                cat, tr = "boundary_gt25", "CONTRADICT"
            else:
                cat, tr = "contradict_target", "CONTRADICT"
            items.append((f"shift{d:g}_w{w}", cat, tr, d, w, make_obs(mix_w(moved_cache[d], w))))

    # 3. Copied-signal artifacts (unrelated underlying layers, outer planes overwritten)
    for w, tag, layer in [
        (0.55, "copied_mean_w0.55", 0.5 * (a + b)),
        (1.0, "copied_mean_w1.0", 0.5 * (a + b)),
        (0.55, "copy_A_w0.55", a),
        (0.55, "copy_B_w0.55", b),
    ]:
        base = mix_w(b, w)
        v = base.copy()
        v[list(OUTER_PLANES)] = layer + eps[list(OUTER_PLANES)]
        items.append((tag, "unrelated_target", "ABSTAIN", np.nan, w, make_obs(v)))

    # 4. Pure white noise & axially+laterally correlated noise
    items.append(("pure_noise", "noise_target", "ABSTAIN", np.nan, np.nan, make_obs(eps.copy())))
    items.append(("corr_noise", "noise_target", "ABSTAIN", np.nan, np.nan, make_obs(eps_corr.copy())))

    # 5. Third-layer interception (mid-slab & outer-boundary)
    wt1 = 1.0 / (1.0 + np.exp(-z / 1.0))
    f3_mid = 0.65 * np.exp(-0.5 * (z / 1.1) ** 2)
    items.append(("third_layer_mid", "unrelated_target", "ABSTAIN", np.nan, 1.0,
                  make_obs((1.0 - f3_mid) * ((1.0 - wt1) * a + wt1 * b) + f3_mid * c3 + eps)))
    f3_out = 1.0 / (1.0 + np.exp(-(z - 3.0) / 0.6))
    items.append(("third_layer_outer", "unrelated_target", "ABSTAIN", np.nan, 1.0,
                  make_obs((1.0 - f3_out) * ((1.0 - wt1) * a + wt1 * moved_cache[18.0]) + f3_out * c3 + eps)))

    # 6. Asymmetric clipping (severe <50% must ABSTAIN; mild ~75% on valid18 preserves SUPPORT)
    items.append(("clip_A_severe", "clip_abstain", "ABSTAIN", 0.0, np.nan,
                  make_obs(a + eps, lambda v: v.__setitem__((slice(3, 5), slice(None), slice(None, 69)), False))))
    items.append(("clip_B_severe", "clip_abstain", "ABSTAIN", 0.0, np.nan,
                  make_obs(a + eps, lambda v: v.__setitem__((slice(7, 9), slice(None), slice(None, 69)), False))))
    items.append(("clip_A_mild18", "support_target", "SUPPORT", 18.0, 1.0,
                  make_obs(mix_w(moved_cache[18.0], 1.0), lambda v: v.__setitem__((slice(3, 5), slice(None), slice(None, 60)), False))))
    items.append(("clip_B_mild18", "support_target", "SUPPORT", 18.0, 1.0,
                  make_obs(mix_w(moved_cache[18.0], 1.0), lambda v: v.__setitem__((slice(7, 9), slice(None), slice(None, 60)), False))))

    # 7. Tilted surfaces
    yy_grid = (np.arange(N_GRID) - (N_GRID - 1) / 2.0) * pitch / 100.0
    xx_grid = yy_grid
    z0_map = z0_tilt + ty_true * yy_grid[:, None] + tx_true * xx_grid[None, :]
    wt_tilt = 1.0 / (1.0 + np.exp(-(z - z0_map[None, :, :]) / 1.0))
    items.append(("tilted_valid18", "support_target", "SUPPORT", 18.0, 1.0,
                  make_obs((1.0 - wt_tilt) * a + wt_tilt * moved_cache[18.0] + eps)))
    items.append(("tilted_wrong34", "contradict_target", "CONTRADICT", 34.0, 1.0,
                  make_obs((1.0 - wt_tilt) * a + wt_tilt * moved_cache[34.0] + eps)))
    items.append(("tilted_unrelated", "unrelated_target", "ABSTAIN", np.nan, 1.0,
                  make_obs((1.0 - wt_tilt) * a + wt_tilt * b + eps)))

    # 8. Unequal blur (lateral Gaussian sigma=1.0 vox on B + asymmetric axial w-=0.7, w+=1.4)
    wt_asym = np.where(z < 0, 1.0 / (1.0 + np.exp(-z / 0.7)), 1.0 / (1.0 + np.exp(-z / 1.4)))
    for tag, cat, tr, dt, src in [
        ("unequal_blur_valid18", "support_target", "SUPPORT", 18.0, moved_cache[18.0]),
        ("unequal_blur_wrong34", "contradict_target", "CONTRADICT", 34.0, moved_cache[34.0]),
        ("unequal_blur_unrelated", "unrelated_target", "ABSTAIN", np.nan, b),
    ]:
        bl = ndi.gaussian_filter(src, sigma=1.0, mode="reflect")
        bl = (bl - bl.mean()) / bl.std()
        items.append((tag, cat, tr, dt, 1.05, make_obs((1.0 - wt_asym) * a + wt_asym * bl + eps)))

    parent_meta = dict(
        parent_id=parent_id,
        seed_tuple=seed_tuple,
        pitch_um=pitch,
        subvoxel_phase_vox=[ph_y, ph_x],
        shift_angle_rad=round(angle, 6),
        tilt_params=dict(z0=round(z0_tilt, 4), ty=round(ty_true, 4), tx=round(tx_true, 4)),
    )
    return parent_meta, items


# ---------------------------------------------------------------------------
# 2. Evaluation Runner & Parent-Cluster Bootstrap Uncertainty
# ---------------------------------------------------------------------------

def evaluate_split(split_name, seed_prefix, split_id, n_parents, cfg_m1, cfg_m2, perm_seed, run_both_dirs=True):
    """Generate all parents, flatten into isolated blind observations, shuffle order,
    and run M1, M2, and C0 strictly blind."""
    parent_metas = []
    task_records = []  # (meta_dict, obs_dict)
    for pid in range(n_parents):
        pmeta, items = build_parent_suite(seed_prefix, split_id, pid)
        parent_metas.append(pmeta)
        for regime, cat, truth, d_true, w_true, obs_fwd in items:
            dirs = [("fwd", obs_fwd), ("rev", dpv.reverse_obs(obs_fwd))] if run_both_dirs else [("fwd", obs_fwd)]
            for d_tag, obs_dir in dirs:
                task_records.append((
                    dict(
                        split=split_name,
                        parent_id=pid,
                        pitch_um=pmeta["pitch_um"],
                        phase_y=pmeta["subvoxel_phase_vox"][0],
                        phase_x=pmeta["subvoxel_phase_vox"][1],
                        regime=regime,
                        category=cat,
                        truth=truth,
                        true_shift_um=d_true,
                        w_true=w_true,
                        direction=d_tag,
                    ),
                    obs_dir,
                ))

    # Shuffle order strictly before blind inference
    perm_rng = np.random.default_rng(np.random.SeedSequence(perm_seed))
    order = perm_rng.permutation(len(task_records))
    rows = []
    t0 = time.time()
    for step_idx, idx in enumerate(order):
        meta, obs = task_records[int(idx)]
        # Verify strict blindness: obs has zero label/seed/parent keys
        dpv.validate_blind_obs(obs)
        for m_name, m_cfg in [
            ("M1_ProfileForward", cfg_m1),
            ("M2_WithheldCrossPred", cfg_m2),
            ("C0_AlwaysAbstain", None),
        ]:
            out = dpv.decide(obs, method=m_name, config=m_cfg)
            cnt = out["counts"]
            dg = out["diag"]
            r_hat = dg.get("r_hat", np.nan)
            ci_lo = dg.get("ci_lo", np.nan)
            ci_hi = dg.get("ci_hi", np.nan)
            dt = meta["true_shift_um"]
            covered = (1 if (np.isfinite(dt) and np.isfinite(ci_lo) and (ci_lo <= dt <= ci_hi))
                       else (0 if (np.isfinite(dt) and np.isfinite(ci_lo)) else np.nan))
            rows.append(dict(
                eval_order=step_idx,
                **meta,
                method=m_name,
                decision=out["decision"],
                reason=out["reason"],
                n_original=cnt["original"],
                n_eligible=cnt["eligible"],
                n_outer_full=cnt["outer_full"],
                n_outer_partial=cnt["outer_partial"],
                n_outer_99=cnt["outer_99"],
                n_retained=cnt["retained"],
                n_final_fitted=cnt["final_fitted"],
                r_hat_um=round(float(r_hat), 4) if np.isfinite(r_hat) else np.nan,
                ey_um=round(float(dg.get("ey_um", np.nan)), 4) if np.isfinite(dg.get("ey_um", np.nan)) else np.nan,
                ex_um=round(float(dg.get("ex_um", np.nan)), 4) if np.isfinite(dg.get("ex_um", np.nan)) else np.nan,
                se_r_um=round(float(dg.get("se_r", np.nan)), 4) if np.isfinite(dg.get("se_r", np.nan)) else np.nan,
                ci_lo_um=round(float(ci_lo), 4) if np.isfinite(ci_lo) else np.nan,
                ci_hi_um=round(float(ci_hi), 4) if np.isfinite(ci_hi) else np.nan,
                covered=covered,
            ))
    elapsed = time.time() - t0
    return parent_metas, rows, elapsed, task_records


def compute_parent_bootstrap_metrics(rows, method_name, direction_filter="fwd", n_boot=2000, seed=202699):
    """Compute all required summary metrics with paired parent-level bootstrap 95% CIs."""
    sub = [r for r in rows if r["method"] == method_name and (direction_filter is None or r["direction"] == direction_filter)]
    parents = sorted(set(r["parent_id"] for r in sub))
    by_p = {p: [r for r in sub if r["parent_id"] == p] for p in parents}
    n_p = len(parents)

    def metric_vec(selected_parents):
        pool = []
        for p in selected_parents:
            pool.extend(by_p[p])

        def rate(cond_rows, pred):
            if not cond_rows:
                return np.nan
            return sum(1 for r in cond_rows if pred(r)) / len(cond_rows)

        # Core groups (never count abstentions as accepts!)
        sup_core = [r for r in pool if r["category"] == "support_target"]  # 0, 18, 23, clip_mild, tilted18, unequal18
        sup_all = [r for r in pool if r["truth"] == "SUPPORT"]  # includes 24.5, 25
        con_core = [r for r in pool if r["category"] == "contradict_target"]  # 27, 34, tilted34, unequal34
        con_all = [r for r in pool if r["truth"] == "CONTRADICT"]  # includes 25.5
        wrong_all = [r for r in pool if r["truth"] == "CONTRADICT"]  # displaced > 25 um
        unrel_all = [r for r in pool if r["category"] == "unrelated_target"]  # unrelated, copied_*, third_layer
        noise_all = [r for r in pool if r["category"] == "noise_target"]
        clip_sev = [r for r in pool if r["category"] == "clip_abstain"]
        non_con = [r for r in pool if r["truth"] != "CONTRADICT"]
        cov_rows = [r for r in pool if np.isfinite(r["true_shift_um"]) and r["category"] != "clip_abstain" and np.isfinite(r["covered"])]

        # Selective accuracy (among non-abstentions on non-boundary + null cases)
        decided = [r for r in pool if r["decision"] != "ABSTAIN"]
        correct_dec = [r for r in decided if r["decision"] == r["truth"]]

        return dict(
            correct_retention_support_core=rate(sup_core, lambda r: r["decision"] == "SUPPORT"),
            correct_retention_support_all=rate(sup_all, lambda r: r["decision"] == "SUPPORT"),
            correct_retention_contradict_core=rate(con_core, lambda r: r["decision"] == "CONTRADICT"),
            correct_retention_contradict_all=rate(con_all, lambda r: r["decision"] == "CONTRADICT"),
            correct_retention_decidable_core=rate(sup_core + con_core, lambda r: r["decision"] == r["truth"]),
            false_support_wrong=rate(wrong_all, lambda r: r["decision"] == "SUPPORT"),
            false_support_unrelated=rate(unrel_all, lambda r: r["decision"] == "SUPPORT"),
            false_support_noise=rate(noise_all, lambda r: r["decision"] == "SUPPORT"),
            false_support_clip_severe=rate(clip_sev, lambda r: r["decision"] == "SUPPORT"),
            false_contradict_all=rate(non_con, lambda r: r["decision"] == "CONTRADICT"),
            abstain_overall=rate(pool, lambda r: r["decision"] == "ABSTAIN"),
            abstain_decidable_core=rate(sup_core + con_core, lambda r: r["decision"] == "ABSTAIN"),
            abstain_null_targets=rate(unrel_all + noise_all + clip_sev, lambda r: r["decision"] == "ABSTAIN"),
            selective_accuracy=(len(correct_dec) / len(decided)) if decided else np.nan,
            ci_coverage_all=rate(cov_rows, lambda r: r["covered"] == 1),
        )

    point = metric_vec(parents)
    rng = np.random.default_rng(seed)
    boot_vals = {k: [] for k in point}
    for _ in range(n_boot):
        samp = [parents[i] for i in rng.integers(0, n_p, size=n_p)]
        mv = metric_vec(samp)
        for k, v in mv.items():
            boot_vals[k].append(v)

    summary = {}
    for k, pt in point.items():
        arr = np.array([x for x in boot_vals[k] if np.isfinite(x)])
        if len(arr) > 0:
            lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
        else:
            lo, hi = np.nan, np.nan
        summary[k] = dict(point=float(pt) if np.isfinite(pt) else np.nan, ci_lo=lo, ci_hi=hi)
    return summary


def compute_paired_diff_bootstrap(rows, method_a, method_b, direction_filter="fwd", n_boot=2000, seed=202699):
    """Paired parent-cluster bootstrap for difference (method_a - method_b) on key metrics."""
    sub_a = [r for r in rows if r["method"] == method_a and (direction_filter is None or r["direction"] == direction_filter)]
    sub_b = [r for r in rows if r["method"] == method_b and (direction_filter is None or r["direction"] == direction_filter)]
    parents = sorted(set(r["parent_id"] for r in sub_a))
    by_pa = {p: [r for r in sub_a if r["parent_id"] == p] for p in parents}
    by_pb = {p: [r for r in sub_b if r["parent_id"] == p] for p in parents}
    n_p = len(parents)

    def m_pair(selected):
        pa, pb = [], []
        for p in selected:
            pa.extend(by_pa[p]); pb.extend(by_pb[p])
        def extract(pool):
            sup_c = [r for r in pool if r["category"] == "support_target"]
            con_c = [r for r in pool if r["category"] == "contradict_target"]
            dec_c = sup_c + con_c
            err_all = [r for r in pool if (r["decision"] != "ABSTAIN") and (r["decision"] != r["truth"])]
            cov_r = [r for r in pool if np.isfinite(r["true_shift_um"]) and r["category"] != "clip_abstain" and np.isfinite(r["covered"])]
            return dict(
                ret_decidable_core=sum(1 for r in dec_c if r["decision"] == r["truth"]) / len(dec_c),
                ret_support_core=sum(1 for r in sup_c if r["decision"] == "SUPPORT") / len(sup_c),
                ret_contradict_core=sum(1 for r in con_c if r["decision"] == "CONTRADICT") / len(con_c),
                total_error_rate=len(err_all) / len(pool),
                net_utility=(sum(1 for r in dec_c if r["decision"] == r["truth"]) - 5.0 * len(err_all)) / len(dec_c),
                ci_coverage=sum(1 for r in cov_r if r["covered"] == 1) / len(cov_r) if cov_r else np.nan,
            )
        ea, eb = extract(pa), extract(pb)
        return {k: (ea[k] - eb[k]) if (np.isfinite(ea[k]) and np.isfinite(eb[k])) else np.nan for k in ea}

    pt = m_pair(parents)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in pt}
    for _ in range(n_boot):
        samp = [parents[i] for i in rng.integers(0, n_p, size=n_p)]
        d = m_pair(samp)
        for k, v in d.items():
            boots[k].append(v)
    out = {}
    for k, v in pt.items():
        arr = np.array([x for x in boots[k] if np.isfinite(x)])
        out[k] = dict(
            diff=float(v) if np.isfinite(v) else np.nan,
            ci_lo=float(np.quantile(arr, 0.025)) if len(arr) else np.nan,
            ci_hi=float(np.quantile(arr, 0.975)) if len(arr) else np.nan,
        )
    return out


# ---------------------------------------------------------------------------
# 3. Falsification Tests & Exposed 8-World Fixture Regression Checks
# ---------------------------------------------------------------------------

def run_falsification_suite(cfg_m1, cfg_m2, test_tasks, test_rows):
    """Run deterministic falsification tests verifying:
      1. Strict blindness (forbidden key rejection).
      2. Order invariance (16 random test observations re-run in isolation).
      3. Directional A<->B reversal symmetry across all 32 test parents.
      4. Theorem 1 indistinguishable worlds (w=40 unrelated, full-depth copied mean,
         common texture + unrelated layers).
      5. Exposed 8-world legacy fixture regression checks (separate from Test!).
    """
    results = {}

    # Test 1: Forbidden key rejection
    bad_obs = dict(test_tasks[0][1])
    bad_obs["true_shift_um"] = 18.0
    try:
        dpv.decide(bad_obs, method="M1_ProfileForward", config=cfg_m1)
        results["blindness_guard"] = "FAIL"
    except ValueError:
        results["blindness_guard"] = "PASS"

    # Test 2: Order invariance on 16 isolated test cases
    inv_ok = True
    check_indices = np.linspace(0, len(test_tasks) - 1, 16, dtype=int)
    # Build lookup from test_rows
    row_map = {}
    for r in test_rows:
        row_map[(r["parent_id"], r["regime"], r["direction"], r["method"])] = r
    for ci in check_indices:
        meta, obs = test_tasks[int(ci)]
        for m_name, m_cfg in [("M1_ProfileForward", cfg_m1), ("M2_WithheldCrossPred", cfg_m2)]:
            out = dpv.decide(obs, method=m_name, config=m_cfg)
            prev = row_map[(meta["parent_id"], meta["regime"], meta["direction"], m_name)]
            if out["decision"] != prev["decision"] or out["counts"]["final_fitted"] != prev["n_final_fitted"]:
                inv_ok = False
    results["order_invariance_16"] = "PASS" if inv_ok else "FAIL"

    # Test 3: Forward vs Reverse directional symmetry on Test split
    dir_stats = {}
    for m_name in ("M1_ProfileForward", "M2_WithheldCrossPred"):
        agree = total = 0
        cnt_match = 0
        vec_errs = []
        for (pid, reg, d, mn), r_fwd in row_map.items():
            if mn != m_name or d != "fwd":
                continue
            r_rev = row_map[(pid, reg, "rev", m_name)]
            total += 1
            if r_fwd["decision"] == r_rev["decision"]:
                agree += 1
            if (r_fwd["n_original"] == r_rev["n_original"] and
                r_fwd["n_eligible"] == r_rev["n_eligible"] and
                r_fwd["n_retained"] == r_rev["n_retained"]):
                cnt_match += 1
            if np.isfinite(r_fwd["ey_um"]) and np.isfinite(r_rev["ey_um"]):
                vec_errs.append(math.hypot(r_fwd["ey_um"] + r_rev["ey_um"], r_fwd["ex_um"] + r_rev["ex_um"]))
        dir_stats[m_name] = dict(
            decision_agreement=round(agree / max(total, 1), 4),
            n_pairs=total,
            count_symmetry=round(cnt_match / max(total, 1), 4),
            median_vec_negation_err_um=round(float(np.median(vec_errs)), 4) if vec_errs else np.nan,
        )
    results["directional_symmetry"] = dir_stats

    # Test 4: Theorem 1 Indistinguishable World Falsification (8 fresh parents, distinct seed [20260303])
    indist_counts = {
        "unrelated_w40": dict(M1_S=0, M2_S=0, n=8),
        "full_depth_copied_mean": dict(M1_S=0, M2_S=0, n=8),
        "common_texture_80pct_unrel": dict(M1_S=0, M2_S=0, n=8),
        "true0_wmax20_uncalibrated": dict(M1_S=0, M2_S=0, n=8),
    }
    cfg1_w20 = dict(cfg_m1); cfg1_w20["w_max"] = 20.0
    cfg2_w20 = dict(cfg_m2); cfg2_w20["w_max"] = 20.0
    z = Z_AX.reshape(-1, 1, 1)
    for j in range(8):
        ss = np.random.SeedSequence([20260303, 3, j]).spawn(4)
        t_rng, n_rng, c_rng = [np.random.default_rng(s) for s in ss[:3]]
        pitch = 8.640
        a = gen_texture(t_rng, pitch)
        b = gen_texture(t_rng, pitch)
        c_tex = gen_texture(c_rng, pitch)
        eps = n_rng.normal(0.0, 0.45, (12, N_GRID, N_GRID))
        axis = np.linspace(-480.0, 480.0, round(960.0 / pitch) + 1)
        disk = axis[:, None] ** 2 + axis[None, :] ** 2 <= 95.0 ** 2
        def mk(vol):
            return dict(volume=vol, valid=np.ones(vol.shape, dtype=bool),
                        pitch_um=pitch, axis_um=axis.copy(), disk=disk.copy(), proposal_um=(0.0, 0.0))

        # (a) Unrelated at w=40 (violates w <= w_max=6 calibration bound!)
        wt40 = 1.0 / (1.0 + np.exp(-z / 40.0))
        o_w40 = mk((1.0 - wt40) * a + wt40 * b + eps)
        if dpv.decide(o_w40, "M1_ProfileForward", cfg_m1)["decision"] == "SUPPORT":
            indist_counts["unrelated_w40"]["M1_S"] += 1
        if dpv.decide(o_w40, "M2_WithheldCrossPred", cfg_m2)["decision"] == "SUPPORT":
            indist_counts["unrelated_w40"]["M2_S"] += 1

        # (b) Full-depth copied mean (ALL 12 planes = (a+b)/2 + eps — exact algebraic match to true0!)
        o_fdm = mk(0.5 * (a + b) + eps)
        if dpv.decide(o_fdm, "M1_ProfileForward", cfg_m1)["decision"] == "SUPPORT":
            indist_counts["full_depth_copied_mean"]["M1_S"] += 1
        if dpv.decide(o_fdm, "M2_WithheldCrossPred", cfg_m2)["decision"] == "SUPPORT":
            indist_counts["full_depth_copied_mean"]["M2_S"] += 1

        # (c) Common texture C (80% variance shared C + 20% unrelated layer-specific texture at w=1.0)
        a_c = math.sqrt(0.8) * c_tex + math.sqrt(0.2) * a
        b_c = math.sqrt(0.8) * c_tex + math.sqrt(0.2) * b
        wt1 = 1.0 / (1.0 + np.exp(-z / 1.0))
        o_ct = mk((1.0 - wt1) * a_c + wt1 * b_c + eps)
        if dpv.decide(o_ct, "M1_ProfileForward", cfg_m1)["decision"] == "SUPPORT":
            indist_counts["common_texture_80pct_unrel"]["M1_S"] += 1
        if dpv.decide(o_ct, "M2_WithheldCrossPred", cfg_m2)["decision"] == "SUPPORT":
            indist_counts["common_texture_80pct_unrel"]["M2_S"] += 1

        # (d) true0 when external bound w_max is relaxed to 20 (shows Theorem 1 cost of losing calibration!)
        o_t0 = mk(a + eps)
        if dpv.decide(o_t0, "M1_ProfileForward", cfg1_w20)["decision"] == "SUPPORT":
            indist_counts["true0_wmax20_uncalibrated"]["M1_S"] += 1
        if dpv.decide(o_t0, "M2_WithheldCrossPred", cfg2_w20)["decision"] == "SUPPORT":
            indist_counts["true0_wmax20_uncalibrated"]["M2_S"] += 1

    results["indistinguishable_world_falsification"] = indist_counts

    # Test 5: Exposed 8-world legacy fixture regression checks (NOT part of validation!)
    loader = importlib.machinery.SourceFileLoader("fixtures", "/home/sandbox/workspace/uploads/DEPTH_PROFILE_FIXTURES.txt")
    spec = importlib.util.spec_from_loader("fixtures", loader)
    fx = importlib.util.module_from_spec(spec)
    loader.exec_module(fx)

    exposed_rows = []
    for extra_flag in (False, True):
        for obs, (j, w, tag) in fx.examples(extra=extra_flag):
            for m_name, m_cfg in [("M1_ProfileForward", cfg_m1), ("M2_WithheldCrossPred", cfg_m2)]:
                out = dpv.decide(obs, method=m_name, config=m_cfg)
                exposed_rows.append(dict(
                    extra=extra_flag, world=j, w=w if w is not None else -1, variant=tag,
                    method=m_name, decision=out["decision"], reason=out["reason"],
                    n_original=out["counts"]["original"], n_eligible=out["counts"]["eligible"],
                    n_outer_full=out["counts"]["outer_full"], n_outer_99=out["counts"]["outer_99"],
                    n_retained=out["counts"]["retained"], n_final_fitted=out["counts"]["final_fitted"],
                    r_hat_um=round(float(out["diag"].get("r_hat", np.nan)), 3) if np.isfinite(out["diag"].get("r_hat", np.nan)) else np.nan,
                ))
    return results, exposed_rows


# ---------------------------------------------------------------------------
# 4. Main Calibration -> Freeze -> Test -> Falsification Pipeline
# ---------------------------------------------------------------------------

def run_parent_subset(split_name, seed_prefix, split_id, parent_ids, cfg_m1, cfg_m2, perm_seed, run_both_dirs=True):
    """Run blind shuffled evaluation for a specific subset of parent IDs (used by workers)."""
    parent_metas = []
    task_records = []
    for pid in parent_ids:
        pmeta, items = build_parent_suite(seed_prefix, split_id, pid)
        parent_metas.append(pmeta)
        for regime, cat, truth, d_true, w_true, obs_fwd in items:
            dirs = [("fwd", obs_fwd), ("rev", dpv.reverse_obs(obs_fwd))] if run_both_dirs else [("fwd", obs_fwd)]
            for d_tag, obs_dir in dirs:
                task_records.append((
                    dict(
                        split=split_name,
                        parent_id=pid,
                        pitch_um=pmeta["pitch_um"],
                        phase_y=pmeta["subvoxel_phase_vox"][0],
                        phase_x=pmeta["subvoxel_phase_vox"][1],
                        regime=regime,
                        category=cat,
                        truth=truth,
                        true_shift_um=None if not np.isfinite(d_true) else float(d_true),
                        w_true=None if not np.isfinite(w_true) else float(w_true),
                        direction=d_tag,
                    ),
                    obs_dir,
                ))

    perm_rng = np.random.default_rng(np.random.SeedSequence(perm_seed))
    order = perm_rng.permutation(len(task_records))
    rows = []
    t0 = time.time()
    for step_idx, idx in enumerate(order):
        meta, obs = task_records[int(idx)]
        dpv.validate_blind_obs(obs)
        for m_name, m_cfg in [
            ("M1_ProfileForward", cfg_m1),
            ("M2_WithheldCrossPred", cfg_m2),
            ("C0_AlwaysAbstain", None),
        ]:
            out = dpv.decide(obs, method=m_name, config=m_cfg)
            cnt = out["counts"]
            dg = out["diag"]
            r_hat = dg.get("r_hat", np.nan)
            ci_lo = dg.get("ci_lo", np.nan)
            ci_hi = dg.get("ci_hi", np.nan)
            dt = meta["true_shift_um"]
            dt_f = np.nan if dt is None else float(dt)
            covered = (1 if (np.isfinite(dt_f) and np.isfinite(ci_lo) and (ci_lo <= dt_f <= ci_hi))
                       else (0 if (np.isfinite(dt_f) and np.isfinite(ci_lo)) else None))
            rows.append(dict(
                eval_order=step_idx,
                **meta,
                method=m_name,
                decision=out["decision"],
                reason=out["reason"],
                n_original=cnt["original"],
                n_eligible=cnt["eligible"],
                n_outer_full=cnt["outer_full"],
                n_outer_partial=cnt["outer_partial"],
                n_outer_99=cnt["outer_99"],
                n_retained=cnt["retained"],
                n_final_fitted=cnt["final_fitted"],
                r_hat_um=round(float(r_hat), 4) if np.isfinite(r_hat) else None,
                ey_um=round(float(dg.get("ey_um", np.nan)), 4) if np.isfinite(dg.get("ey_um", np.nan)) else None,
                ex_um=round(float(dg.get("ex_um", np.nan)), 4) if np.isfinite(dg.get("ex_um", np.nan)) else None,
                se_r_um=round(float(dg.get("se_r", np.nan)), 4) if np.isfinite(dg.get("se_r", np.nan)) else None,
                ci_lo_um=round(float(ci_lo), 4) if np.isfinite(ci_lo) else None,
                ci_hi_um=round(float(ci_hi), 4) if np.isfinite(ci_hi) else None,
                covered=covered,
            ))
    return parent_metas, rows, time.time() - t0


def _coerce_nan_row(r):
    out = dict(r)
    for k in ("true_shift_um", "w_true", "r_hat_um", "ey_um", "ex_um", "se_r_um", "ci_lo_um", "ci_hi_um", "covered"):
        if out.get(k) is None:
            out[k] = np.nan
    return out


def _write_rows_csv(path, rows):
    fields = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            clean = {k: ("" if (v is None or (isinstance(v, float) and not np.isfinite(v))) else v) for k, v in r.items()}
            w.writerow(clean)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-one", action="store_true")
    parser.add_argument("--worker-precal", action="store_true")
    parser.add_argument("--reduce-precal", type=str, default=None, help="Shard base dir for precal wave")
    parser.add_argument("--worker-frozen", action="store_true")
    parser.add_argument("--reduce-final", type=str, default=None, help="Shard base dir for frozen wave")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--n-cal", type=int, default=16)
    parser.add_argument("--n-test", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    if args.benchmark_one:
        t0 = time.time()
        pmeta, items = build_parent_suite(20260101, 1, 0)
        t_gen = time.time() - t0
        t1 = time.time()
        for regime, cat, truth, dt, wt, obs in items:
            dpv.decide(obs, "M1_ProfileForward")
            dpv.decide(obs, "M2_WithheldCrossPred")
        t_eval = time.time() - t1
        print(f"Benchmark 1 parent ({len(items)} interventions, fwd only): gen={t_gen:.2f}s, M1+M2={t_eval:.2f}s")
        print(f"Estimated full run (16 cal + 32 test, both dirs): ~{(16*2 + 32*2)*t_eval/60.0:.1f} min")
        return

    if args.worker_precal:
        idx = int(os.environ["VMPARALLEL_INSTANCE_INDEX"])
        total = int(os.environ["VMPARALLEL_TOTAL_INSTANCES"])
        out_dir = os.environ["VMPARALLEL_INSTANCE_DIR"]
        all_pids = list(range(args.n_cal))
        mine = all_pids[idx * len(all_pids) // total:(idx + 1) * len(all_pids) // total]
        cfg_m1 = dict(dpv.DEFAULT_CONFIG_M1)
        cfg_m2 = dict(dpv.DEFAULT_CONFIG_M2)
        pmetas, rows, secs = run_parent_subset(
            "pre_calibration", 20260101, 1, mine, cfg_m1, cfg_m2,
            perm_seed=[20260101, 888, idx], run_both_dirs=False
        )
        with open(os.path.join(out_dir, f"precal_{idx:03d}.json"), "w") as f:
            json.dump(dict(worker=idx, parent_ids=mine, seconds=round(secs, 2), parents=pmetas, rows=rows), f)
        print(f"precal worker {idx}: parents={mine} done in {secs:.1f}s ({len(rows)} rows)")
        return

    if args.reduce_precal is not None:
        shard_dir = args.reduce_precal
        all_rows = []
        seen_pids = set()
        for sub in sorted(os.listdir(shard_dir)):
            p_sub = os.path.join(shard_dir, sub)
            if not os.path.isdir(p_sub):
                continue
            for fn in sorted(os.listdir(p_sub)):
                if fn.startswith("precal_") and fn.endswith(".json"):
                    d = json.load(open(os.path.join(p_sub, fn)))
                    seen_pids.update(d["parent_ids"])
                    all_rows.extend(_coerce_nan_row(r) for r in d["rows"])
        assert sorted(seen_pids) == list(range(args.n_cal)), f"Missing precal parents: {sorted(seen_pids)}"

        cfg_m1 = dict(dpv.DEFAULT_CONFIG_M1)
        cfg_m2 = dict(dpv.DEFAULT_CONFIG_M2)
        cal_scales = {}
        for m_name, m_cfg in [("M1_ProfileForward", cfg_m1), ("M2_WithheldCrossPred", cfg_m2)]:
            ratios = []
            for r in all_rows:
                if r["method"] != m_name:
                    continue
                dt = r["true_shift_um"]
                if not np.isfinite(dt) or dt == 0.0 or r["category"] == "clip_abstain":
                    continue
                if np.isfinite(r["r_hat_um"]) and np.isfinite(r["ci_hi_um"]):
                    hw = max(r["ci_hi_um"] - r["r_hat_um"], 1e-4)
                    ratios.append(abs(r["r_hat_um"] - dt) / hw)
            q95 = float(np.quantile(ratios, 0.95)) if ratios else 1.0
            scale = round(max(1.0, q95), 3)
            m_cfg["se_scale"] = scale
            cal_scales[m_name] = dict(n_displaced=len(ratios), q95_ratio=round(q95, 4), frozen_se_scale=scale)
            print(f"Calibrated {m_name}: n={len(ratios)}, q95_ratio={q95:.4f} -> frozen se_scale={scale}")

        frozen_payload = json.dumps({"M1_ProfileForward": cfg_m1, "M2_WithheldCrossPred": cfg_m2}, sort_keys=True)
        frozen_sha256 = hashlib.sha256(frozen_payload.encode("utf-8")).hexdigest()
        frozen_file = os.path.join(DATA_DIR, "frozen_configs.json")
        with open(frozen_file, "w") as f:
            json.dump(dict(
                frozen_config_sha256=frozen_sha256,
                calibration_diagnostics=cal_scales,
                frozen_configs=dict(M1_ProfileForward=cfg_m1, M2_WithheldCrossPred=cfg_m2),
            ), f, indent=2)
        print(f"FROZEN CONFIGS WRITTEN to {frozen_file} (SHA-256: {frozen_sha256})")
        return

    if args.worker_frozen:
        idx = int(os.environ["VMPARALLEL_INSTANCE_INDEX"])
        total = int(os.environ["VMPARALLEL_TOTAL_INSTANCES"])
        out_dir = os.environ["VMPARALLEL_INSTANCE_DIR"]
        fcfg = json.load(open(os.path.join(DATA_DIR, "frozen_configs.json")))
        cfg_m1 = fcfg["frozen_configs"]["M1_ProfileForward"]
        cfg_m2 = fcfg["frozen_configs"]["M2_WithheldCrossPred"]

        cal_all = list(range(args.n_cal))
        test_all = list(range(args.n_test))
        my_cal = cal_all[idx * len(cal_all) // total:(idx + 1) * len(cal_all) // total]
        my_test = test_all[idx * len(test_all) // total:(idx + 1) * len(test_all) // total]

        t0 = time.time()
        cal_pm, cal_rows, _ = run_parent_subset(
            "calibration", 20260101, 1, my_cal, cfg_m1, cfg_m2,
            perm_seed=[20260101, 999, idx], run_both_dirs=True
        ) if my_cal else ([], [], 0.0)
        test_pm, test_rows, _ = run_parent_subset(
            "test", 20260202, 2, my_test, cfg_m1, cfg_m2,
            perm_seed=[20260202, 999, idx], run_both_dirs=True
        ) if my_test else ([], [], 0.0)
        secs = time.time() - t0
        with open(os.path.join(out_dir, f"frozen_{idx:03d}.json"), "w") as f:
            json.dump(dict(
                worker=idx, cal_ids=my_cal, test_ids=my_test, seconds=round(secs, 2),
                cal_parents=cal_pm, cal_rows=cal_rows, test_parents=test_pm, test_rows=test_rows
            ), f)
        print(f"frozen worker {idx}: cal={my_cal}, test={my_test} done in {secs:.1f}s")
        return

    if args.reduce_final is not None:
        t0 = time.time()
        shard_dir = args.reduce_final
        fcfg = json.load(open(os.path.join(DATA_DIR, "frozen_configs.json")))
        cfg_m1 = fcfg["frozen_configs"]["M1_ProfileForward"]
        cfg_m2 = fcfg["frozen_configs"]["M2_WithheldCrossPred"]
        frozen_sha256 = fcfg["frozen_config_sha256"]
        cal_scales = fcfg["calibration_diagnostics"]

        cal_parents, cal_rows = [], []
        test_parents, test_rows = [], []
        for sub in sorted(os.listdir(shard_dir)):
            p_sub = os.path.join(shard_dir, sub)
            if not os.path.isdir(p_sub):
                continue
            for fn in sorted(os.listdir(p_sub)):
                if fn.startswith("frozen_") and fn.endswith(".json"):
                    d = json.load(open(os.path.join(p_sub, fn)))
                    cal_parents.extend(d["cal_parents"])
                    cal_rows.extend(_coerce_nan_row(r) for r in d["cal_rows"])
                    test_parents.extend(d["test_parents"])
                    test_rows.extend(_coerce_nan_row(r) for r in d["test_rows"])

        cal_parents.sort(key=lambda x: x["parent_id"])
        test_parents.sort(key=lambda x: x["parent_id"])
        assert [p["parent_id"] for p in cal_parents] == list(range(args.n_cal))
        assert [p["parent_id"] for p in test_parents] == list(range(args.n_test))

        _write_rows_csv(os.path.join(DATA_DIR, "calibration_decisions.csv"), cal_rows)
        _write_rows_csv(os.path.join(DATA_DIR, "test_decisions.csv"), test_rows)

        # Save calibration manifest
        cal_summary_fwd = {m: compute_parent_bootstrap_metrics(cal_rows, m, "fwd")
                           for m in ("M1_ProfileForward", "M2_WithheldCrossPred", "C0_AlwaysAbstain")}
        cal_manifest = dict(
            split="calibration",
            n_parents=args.n_cal,
            seed_family="[20260101, 1, parent_id]",
            permutation_seed="[20260101, 999, worker_idx]",
            versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
            command="run_parallel_command (--worker-precal -> --reduce-precal -> --worker-frozen -> --reduce-final)",
            calibration_diagnostics=cal_scales,
            frozen_config_sha256=frozen_sha256,
            frozen_configs=dict(M1_ProfileForward=cfg_m1, M2_WithheldCrossPred=cfg_m2),
            summary_metrics_fwd=cal_summary_fwd,
            parents=cal_parents,
        )
        with open(os.path.join(DATA_DIR, "calibration_manifest.json"), "w") as f:
            json.dump(cal_manifest, f, indent=2)

        # Compute Test summaries & paired parent-cluster bootstrap comparisons
        summary_fwd = {m: compute_parent_bootstrap_metrics(test_rows, m, "fwd")
                       for m in ("M1_ProfileForward", "M2_WithheldCrossPred", "C0_AlwaysAbstain")}
        summary_both = {m: compute_parent_bootstrap_metrics(test_rows, m, None)
                        for m in ("M1_ProfileForward", "M2_WithheldCrossPred", "C0_AlwaysAbstain")}
        paired_diffs = dict(
            M1_minus_M2=compute_paired_diff_bootstrap(test_rows, "M1_ProfileForward", "M2_WithheldCrossPred", "fwd"),
            M1_minus_C0=compute_paired_diff_bootstrap(test_rows, "M1_ProfileForward", "C0_AlwaysAbstain", "fwd"),
            M2_minus_C0=compute_paired_diff_bootstrap(test_rows, "M2_WithheldCrossPred", "C0_AlwaysAbstain", "fwd"),
        )

        # Build 16 spot-check test tasks (from test parents 0, 1) for order-invariance & blindness falsification
        spot_tasks = []
        for pid in (0, 1):
            pmeta, items = build_parent_suite(20260202, 2, pid)
            for regime, cat, truth, d_true, w_true, obs_fwd in items[:8]:
                spot_tasks.append((dict(parent_id=pid, regime=regime, direction="fwd"), obs_fwd))
        fals_results, exposed_rows = run_falsification_suite(cfg_m1, cfg_m2, spot_tasks, test_rows)
        _write_rows_csv(os.path.join(DATA_DIR, "exposed_fixture_checks.csv"), exposed_rows)

        # Per-regime Test breakdown CSV
        regimes = sorted(set(r["regime"] for r in test_rows))
        reg_summary_rows = []
        for reg in regimes:
            for m_name in ("M1_ProfileForward", "M2_WithheldCrossPred", "C0_AlwaysAbstain"):
                for d_tag in ("fwd", "rev"):
                    rr = [r for r in test_rows if r["regime"] == reg and r["method"] == m_name and r["direction"] == d_tag]
                    n = len(rr)
                    s = sum(1 for r in rr if r["decision"] == "SUPPORT")
                    c = sum(1 for r in rr if r["decision"] == "CONTRADICT")
                    a = sum(1 for r in rr if r["decision"] == "ABSTAIN")
                    covs = [r["covered"] for r in rr if np.isfinite(r["covered"])]
                    errs = [r["r_hat_um"] - r["true_shift_um"] for r in rr
                            if np.isfinite(r["true_shift_um"]) and np.isfinite(r["r_hat_um"])]
                    reg_summary_rows.append(dict(
                        regime=reg, category=rr[0]["category"], truth=rr[0]["truth"],
                        true_shift_um=rr[0]["true_shift_um"], direction=d_tag, method=m_name,
                        n=n, n_support=s, n_contradict=c, n_abstain=a,
                        support_rate=round(s / n, 4), contradict_rate=round(c / n, 4), abstain_rate=round(a / n, 4),
                        ci_coverage=round(float(np.mean(covs)), 4) if covs else np.nan,
                        median_bias_um=round(float(np.median(errs)), 3) if errs else np.nan,
                        median_orig=int(np.median([r["n_original"] for r in rr])),
                        median_elig=int(np.median([r["n_eligible"] for r in rr])),
                        median_outer_full=int(np.median([r["n_outer_full"] for r in rr])),
                        median_outer_partial=int(np.median([r["n_outer_partial"] for r in rr])),
                        median_ret=int(np.median([r["n_retained"] for r in rr])),
                        median_fit=int(np.median([r["n_final_fitted"] for r in rr])),
                    ))
        _write_rows_csv(os.path.join(DATA_DIR, "test_regime_summary.csv"), reg_summary_rows)

        test_manifest = dict(
            split="test",
            n_parents=args.n_test,
            seed_family="[20260202, 2, parent_id]",
            permutation_seed="[20260202, 999, worker_idx]",
            frozen_config_sha256=frozen_sha256,
            frozen_configs=dict(M1_ProfileForward=cfg_m1, M2_WithheldCrossPred=cfg_m2),
            versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
            command="run_parallel_command (--worker-precal -> --reduce-precal -> --worker-frozen -> --reduce-final)",
            reduce_seconds=round(time.time() - t0, 2),
            summary_metrics_fwd=summary_fwd,
            summary_metrics_both_dirs=summary_both,
            paired_comparisons_fwd=paired_diffs,
            falsification_tests=fals_results,
            parents=test_parents,
        )
        with open(os.path.join(DATA_DIR, "test_manifest.json"), "w") as f:
            json.dump(test_manifest, f, indent=2)

        print(f"=== REDUCE COMPLETE in {time.time() - t0:.1f}s ===")
        print("\n--- INDEPENDENT TEST SUMMARY (Forward, N=32 parents, paired parent-cluster 95% CI) ---")
        for k in summary_fwd["M1_ProfileForward"]:
            m1 = summary_fwd["M1_ProfileForward"][k]
            m2 = summary_fwd["M2_WithheldCrossPred"][k]
            c0 = summary_fwd["C0_AlwaysAbstain"][k]
            def fmt(d):
                return f"{d['point']:.3f} [{d['ci_lo']:.3f},{d['ci_hi']:.3f}]" if np.isfinite(d["point"]) else "   N/A   "
            print(f"{k:<34} M1={fmt(m1)} | M2={fmt(m2)} | C0={fmt(c0)}")

        print("\n--- PAIRED COMPARISONS (Forward, N=32 parents) ---")
        for comp_name, d in paired_diffs.items():
            print(f"  {comp_name}:")
            for k, v in d.items():
                if np.isfinite(v["diff"]):
                    print(f"    {k:<24}: {v['diff']:+.4f} [{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}]")

        print("\n--- FALSIFICATION TESTS ---")
        print(json.dumps(fals_results, indent=2))
        return

    print("Specify --benchmark-one, --worker-precal, --reduce-precal, --worker-frozen, or --reduce-final")


if __name__ == "__main__":
    main()

