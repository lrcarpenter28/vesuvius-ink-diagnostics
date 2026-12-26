"""Note 017, step 2 (Decision 43 of Note 016): what I expect, written before anything is replayed or tabulated.

This script builds no world and draws no random number.  It writes `n17_d43_expectations.json`:

  1. a small in-plane model of the chart geometry of Schedule B at the unequal chart pitch (1.08), computed from the builder's
     constants and the evaluator's own formulas alone, which predicts by how much `_joint_multistation_pair_cov` understates
     the noise variance of the smoothed station fields under white noise, in each of the four combinations of lattice position
     and direction and at each pitch;
  2. my expectations in words, each with the observation that would count against it.

The audit script (`n17_d43_audit.py`) refuses to replay a world while this file's output is missing, and records its digest.

Run:  python -B -W error::RuntimeWarning n17_d43_expectations.py
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
OUT = HERE / "n17_d43_expectations.json"

HALF_UM = 680.0  # builder: HALF_UM_V2
RADIUS_UM = 95.0  # builder: TARGET_RADIUS_UM_V2
SPB = 1.08  # builder: UNEQUAL_SPB_V2
SIGMA_PX = 1.35  # evaluator: m3_profile_smooth_sigma_px
PITCHES = (8.640, 9.362)
VOL_SIDE = {8.640: {"on_centres": 176, "half_way": 177}, 9.362: {"on_centres": 164, "half_way": 163}}  # builder: VOLUME_SIDE_V2
COMBOS = (("on_centres", "A_to_B"), ("on_centres", "B_to_A"), ("half_way", "A_to_B"), ("half_way", "B_to_A"))


def chart_axis(sample_pitch_um: float) -> np.ndarray:
    """`exact_pitch_coords` of the builder: chart coordinates centred on zero, in micrometres."""
    n = int(round(2.0 * HALF_UM / sample_pitch_um)) + 1
    return (np.arange(n, dtype=np.float64) - 0.5 * (n - 1)) * sample_pitch_um


def tent_rows(pos_vx: np.ndarray, n_vox: int) -> np.ndarray:
    """Linear-interpolation weights of positions (in voxel index units) on a line of `n_vox` voxels: one row per position."""
    out = np.zeros((pos_vx.size, n_vox), dtype=np.float64)
    i0 = np.floor(pos_vx + 1e-12).astype(int)
    f = pos_vx - i0
    ok = (i0 >= 0) & (i0 + 1 < n_vox)
    idx = np.nonzero(ok)[0]
    out[idx, i0[idx]] = 1.0 - f[idx]
    out[idx, i0[idx] + 1] = f[idx]
    return out


def model(pitch: float, lattice: str, direction: str) -> dict:
    """One station, in-plane only (the weights along the normal are the same in what the code assumes and in what is true)."""
    n_vox = VOL_SIDE[pitch][lattice]
    centre = 0.5 * (n_vox - 1)
    sp_src = pitch if direction == "A_to_B" else pitch * SPB
    sp_dst = pitch * SPB if direction == "A_to_B" else pitch
    ax_s, ax_d = chart_axis(sp_src), chart_axis(sp_dst)
    # 1-D operators: chart pixel -> voxel line (identical along u and v because every chart is square and centred)
    w_src = tent_rows(ax_s / pitch + centre, n_vox)  # the source chart sampled from the volume
    w_dst_own = tent_rows(ax_d / pitch + centre, n_vox)  # the destination chart sampled from the volume
    r_on_dst = (ax_s - ax_d[0]) / sp_dst  # the source pixel's position in destination pixel units (flat parallel sheets)
    b = tent_rows(r_on_dst, ax_d.size)
    w_dst = b @ w_dst_own  # destination values interpolated at the source pixels: the composite stencil
    uu, vv = np.meshgrid(ax_s, ax_s)
    mask = np.hypot(uu, vv) <= RADIUS_UM
    ys, xs = np.nonzero(mask)
    # smoothing operator of the evaluator: Gaussian truncated at 4 sigma, zero outside the mask, divided by the smoothed mask
    radius = int(4.0 * SIGMA_PX + 0.5)
    g1 = np.exp(-0.5 * (np.arange(-radius, radius + 1) / SIGMA_PX) ** 2)
    g1 /= g1.sum()
    den = ndi.gaussian_filter(mask.astype(np.float64), sigma=SIGMA_PX, mode="constant", cval=0.0)
    imp = np.zeros((15, 15))
    imp[7, 7] = 1.0
    g_imp = ndi.gaussian_filter(imp, sigma=SIGMA_PX)
    kern_e = float(np.mean(ndi.correlate(mask.astype(np.float64), g_imp * g_imp, mode="constant", cval=0.0)[mask] / den[mask] ** 2))

    def per_pixel_white(w: np.ndarray) -> float:
        e = np.sum(w * w, axis=1)
        return float(np.mean(e[ys] * e[xs]))

    def per_pixel_exp(w: np.ndarray, ll: float) -> float:
        """The code's own tap-pair sum with exp(-d_xy / ll) in the plane, at up to 128 evenly spaced pixels of the mask."""
        step = max(1, ys.size // 128)
        tot = []
        for y, x in zip(ys[::step], xs[::step]):
            iy, ix = np.nonzero(w[y])[0], np.nonzero(w[x])[0]
            k = np.outer(w[y, iy], w[x, ix]).ravel()
            py, px = np.repeat(iy, ix.size), np.tile(ix, iy.size)
            d = np.hypot(py[:, None] - py[None, :], px[:, None] - px[None, :])
            tot.append(float(k @ np.exp(-d / ll) @ k))
        return float(np.mean(tot))

    def smoothed_white(w: np.ndarray) -> float:
        """Exact variance factor of the smoothed field for white voxel noise, mean over the mask."""
        tot = 0.0
        for y, x in zip(ys, xs):
            acc = np.zeros((n_vox, n_vox))
            for dy in range(-radius, radius + 1):
                yy = y + dy
                if yy < 0 or yy >= mask.shape[0]:
                    continue
                gx = np.zeros(mask.shape[1])
                lo, hi = max(0, x - radius), min(mask.shape[1], x + radius + 1)
                gx[lo:hi] = g1[lo - x + radius: hi - x + radius] * mask[yy, lo:hi]
                if not gx.any():
                    continue
                acc += g1[dy + radius] * np.outer(w[yy], gx @ w)
            tot += float(np.sum(acc * acc)) / den[y, x] ** 2
        return tot / ys.size

    def lateral_lag1(w: np.ndarray) -> float:
        """Lag-1 correlation along the chart columns of white voxel noise seen through the chart (expected value, wide region)."""
        sel = np.nonzero(np.abs(ax_s if w is w_src else ax_d) <= 300.0)[0]
        ww = w[sel]
        return float(np.sum(ww[:-1] * ww[1:]) / math.sqrt(np.sum(ww[:-1] ** 2) * np.sum(ww[1:] ** 2)))

    r_src, r_dst = lateral_lag1(w_src), lateral_lag1(w_dst_own)
    r1 = 0.5 * (r_src + r_dst)  # the estimator takes the median of the two sides, which for two values is their mean
    lam = float(np.clip(1.0 / (2.0 * math.sqrt(-math.log(r1))), 0.35, 3.0)) if r1 > 0.25 else 0.0
    kern_code = kern_e
    if lam > 0.25:
        kern_code = min(1.0, kern_e * max(1.0, (2.0 * math.pi * lam * lam) / (1.0 + (lam / SIGMA_PX) ** 2)))
    if lam > 0.15:
        f_src, f_dst = per_pixel_exp(w_src, max(lam, 0.15)), per_pixel_exp(w_dst, max(lam, 0.15))
    else:
        f_src, f_dst = per_pixel_white(w_src), per_pixel_white(w_dst)
    t_src, t_dst = smoothed_white(w_src), smoothed_white(w_dst)
    code = (f_src + f_dst) * kern_code
    true = t_src + t_dst
    return {"pitch_um": pitch, "lattice": lattice, "direction": direction, "pixels_in_the_disc": int(ys.size), "kernel_energy_of_the_code": round(kern_e, 6),
            "lateral_lag1_correlation_source_chart": round(r_src, 4), "lateral_lag1_correlation_destination_chart": round(r_dst, 4),
            "lambda_parallel_the_estimator_would_return_vx": round(lam, 4), "kernel_energy_after_the_code_s_correlation_multiplier": round(kern_code, 6),
            "per_pixel_factor_source": round(f_src, 5), "per_pixel_factor_destination": round(f_dst, 5), "variance_factor_the_code_assumes": round(code, 6),
            "true_factor_source": round(t_src, 6), "true_factor_destination": round(t_dst, 6), "true_variance_factor_white_noise": round(true, 6),
            "true_over_code": round(true / code, 4), "true_over_code_if_lambda_were_zero": round(true / ((per_pixel_white(w_src) + per_pixel_white(w_dst)) * kern_e), 4)}


EXPECTATIONS = [
    {"id": "X1", "about": "the committed row tables (64 parents of 1069700|10697005)",
     "expectation": "Weaver's counts of Note 016 section 1.5 reproduce from my tables for the reference layer (`exp1010_psdfb`) on the 33,024 positive-family rows at the unequal chart pitch, in the order on centres A_to_B, on centres B_to_A, half way A_to_B, half way B_to_A: 1,710 / 1,256 / 768 / 1,810 signed; 2,905 / 3,985 / 5,076 / 2,550 with the even-profile reason; 424 / 774 / 905 / 423 with the odd-profile reason; cell 14: 253 / 139 / 79 / 283 signed, of which 253 / 139 / 79 / 280 are false SUPPORTs (the difference of three in the last combination being vetoes).",
     "would_count_against": "any count differing; or the counts belonging to another layer than the reference", "confidence": "high for the counts, medium for the layer"},
    {"id": "X2", "about": "the mechanism under white noise",
     "expectation": "The code's diagonal of Sigma_E and Sigma_O is below the variance the smoothed station fields really have in ALL four combinations, not only in the two that sign less. The size follows the model in this file (`true_over_code`): larger in on centres B_to_A than in on centres A_to_B, and larger in half way A_to_B than in half way B_to_A. I expect the measured ratio (realised noise of the seen world, pushed through the evaluator's own stencils and smoothing, over the code's diagonal with the true voxel variance put in) to lie within 20 % of the model's figure in each combination and pitch.",
     "would_count_against": "a measured ratio outside 20 % of the model in a combination; or a ratio at or below 1.1 in any combination", "confidence": "medium"},
    {"id": "X3", "about": "the lateral correlation switch",
     "expectation": "In white-noise worlds the evaluator's `lambda_parallel_vx` is 0 at the lattice on centres and above 0.25 at the lattice half way, in both directions, because the half-way chart's own interpolation looks like laterally correlated noise to the estimator. That switches on the code's correlation multiplier and tap-pair terms and raises its Sigma at half way by a factor between 1.3 and 2.2, which is why half way B_to_A is not suppressed although it is interpolated more than on centres B_to_A. So the four-way pattern is the product of two things: the missing interpolation term (Weaver's suspect) and this switch.",
     "would_count_against": "lambda_parallel_vx equal to 0 in most white half-way calls, or above 0.25 in most white on-centres calls", "confidence": "medium"},
    {"id": "X4", "about": "what moves and what does not",
     "expectation": "Of the Stage 6 quantities, the ones that move with (lattice, direction) are the diagonals of Sigma_E and Sigma_O as the code computes them; the numerators do not: the mean square of the even residual `e_res` and of the odd residual `res_o` (both free of Sigma when the stations are weighted equally) differ between the four combinations by less than 25 % in cells 2, 3 and 10, whose textures do not change with depth. `gof_even_joint` and `gof_odd_joint` then move as the inverse of the code's Sigma.",
     "would_count_against": "a residual mean square in cells 2, 3, 10 differing by more than 25 % between combinations", "confidence": "medium-low: I have not measured any of this"},
    {"id": "X5", "about": "correlated-noise worlds",
     "expectation": "I have no reliable figure. The code's multiplier uses a length estimated from a chart, in voxels, against a smoothing width in chart pixels, and my arithmetic gives a true variance two to four times the code's even on an uninterpolated chart. I expect the measured ratio to be above 1.5 in all four combinations and the ordering within a lattice to be the same as under white noise.",
     "would_count_against": "a ratio below 1.5 in a combination, or the opposite ordering within a lattice", "confidence": "low"},
    {"id": "X6", "about": "Sigma computed from the smoothed fields (same noise model as the code: white, or the separable exponential with the estimated lengths)",
     "expectation": "(a) White worlds: the noise-only statistic (realised noise alone, same formula as `gof_even_joint`) has a median between 0.85 and 1.15 in every combination, against the model's `true_over_code` under the code's Sigma. (b) All spb = 1.08 worlds of the 16 parents: the share of main calls with `gof_even_joint > 2.5` falls to less than half of its share under the code's Sigma in every combination, and the difference between the highest and the lowest of the four shares falls to less than half. (c) Correlated worlds: the exponential model is not the law the noise was drawn from, so the noise-only median stays off 1 (I expect between 0.6 and 1.8).",
     "would_count_against": "(a) a median outside 0.85 to 1.15; (b) a share not halved, or the spread not halved", "confidence": "(a) high, (b) medium, (c) low"},
    {"id": "X7", "about": "cell 14 under the changed Sigma, 16 parents of Stage 3a, all layers re-run",
     "expectation": "The reference's false SUPPORTs rise in the two suppressed combinations (on centres B_to_A, half way A_to_B) by at least half of their present count each; the ratio of the largest to the smallest of the four counts falls below 2.0 (it is about 3.5 on 64 parents); the total over the four rises by between 20 % and 120 %. The rise is smaller than the fall in profile rejections, because a larger Sigma also lowers `z_odd` (more rows end as common texture only) and widens the admissible width set. The candidate `x13c` signs at most five more false SUPPORTs on cell 14 than it does now on these parents: its guards take most of the added load.",
     "would_count_against": "no rise in a suppressed combination; a total rise outside 20 % to 120 %; `x13c` signing more than five additional false SUPPORTs", "confidence": "low to medium: this is the part that has to be measured"},
    {"id": "X8", "about": "the other spb = 1.08 cells under the changed Sigma (2, 3, 10, 16, 19)",
     "expectation": "The candidate's SUPPORTs of CORRECT proposals rise (cell 2 and the `res0` proposals of cells 16 and 19 that are CORRECT) by between 10 % and 80 %; its false decisions in these cells rise by no more than three in total.",
     "would_count_against": "no rise in yield, or more than three additional false decisions", "confidence": "low"},
    {"id": "X9", "about": "the committed row tables, cells at equal chart pitch (spb = 1.0)",
     "expectation": "If the mechanism is what I think, it does not need unequal pitches: at equal pitch the two charts coincide, the direction does not matter, and the lattice does. The share of positive-family rows of the reference ending with the even-profile reason is higher at the lattice half way than on centres, in both directions, and the two directions differ from one another by less than 15 % of their mean at each lattice.",
     "would_count_against": "no excess at half way, or a direction difference above 15 %", "confidence": "medium"},
]


def main() -> None:
    rows = [model(p, lat, d) for p in PITCHES for lat, d in COMBOS]
    out = {
        "what": "Note 017, step 2: expectations for the zero-entropy audit of Decision 43, written before any world is replayed and before the committed tables are tabulated for it. No world built, no random number drawn. 0.00 CU.",
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "what_i_knew_when_writing": [
            "the text of Note 016, its counts in section 1.5 included",
            "the source of `_joint_multistation_pair_cov`, of Stage 6 of the base evaluator, of the two noise estimators and of the builder",
            "my own Notes 013 and 015; I had not tabulated their row tables by lattice position and direction for the reasons of the reference, and had replayed nothing for this audit",
        ],
        "model": {
            "what": "one station, in the plane of the chart, flat parallel sheets, white voxel noise, the target disc of 95 micrometres on the source chart as the mask, the evaluator's smoothing (sigma 1.35 chart pixels, truncated at 4 sigma, divided by the smoothed mask). `variance_factor_the_code_assumes` is (per-pixel stencil variance of the source sample + that of the destination value interpolated at the source pixel) times the kernel energy, with the code's correlation multiplier and tap-pair terms when the lateral length the estimator would return exceeds its thresholds. `true_variance_factor_white_noise` is the exact variance of the smoothed field. The weights along the normal are left out: they multiply both alike.",
            "rows": rows,
        },
        "expectations": EXPECTATIONS,
        "sample_fixed_here": {
            "parents": [0, 5, 10, 15, 19, 22, 25, 28, 35, 38, 41, 44, 48, 53, 58, 63],
            "why_these": "the 16 parents of Stage 3a: a resolution IV fraction of the 64 fixed in Note 013 before any of their outcomes existed; lattice position, noise model and faint corner are fully crossed in it, twice",
            "families": ["F3_voronoi_cellular", "F4_bandpass_warped", "F6_low_snr_faint"],
            "pitches_um": [8.64, 9.362],
            "cells": [2, 3, 10, 14, 16, 19],
            "observations": 16 * 3 * 2 * 86,
            "two_further_slots_reported_apart": "parent 43, band-pass, cell 14, 9.362 (the slot that failed S1) and parent 4, band-pass, cell 14, 8.640: the two regression slots of Decision 40",
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for r in rows:
        print(f"{r['pitch_um']:6.3f} {r['lattice']:10s} {r['direction']}  r1 src {r['lateral_lag1_correlation_source_chart']:.3f} dst {r['lateral_lag1_correlation_destination_chart']:.3f}  "
              f"lambda {r['lambda_parallel_the_estimator_would_return_vx']:.3f}  code {r['variance_factor_the_code_assumes']:.5f}  true {r['true_variance_factor_white_noise']:.5f}  "
              f"true/code {r['true_over_code']:.3f}  (lambda 0: {r['true_over_code_if_lambda_were_zero']:.3f})")
    print("wrote", OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
