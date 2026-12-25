"""Note 011 - the 64-parent validation design, VERSION 2, ON PAPER ONLY (`0.00 CU`; no random number is drawn).

A reviewer's proposal for joint review.  This script instantiates NO `SeedSequence`, imports no world builder, touches
neither reserved root and evaluates nothing.  It lays out factors, cells, scoring and stop rules, audits the balance
of two candidate schedules arithmetically, checks the exact-pitch chart layout arithmetically, and tabulates what a
zero-tolerance screen of each size can and cannot show.  Every item marked `DECISION_FOR_WEAVER_AND_LANDON` is theirs.

It revises version 1 (`round10_11_dev/dev07_revised_validation_design_paper_only.json`, Note 006) with the rulings
that came after it:

    Note 008  Post-006 Decision 4   64 parents; second reserved root
              Decision 9            a veto on rows without correspondence is tabulated; a veto of a CORRECT proposal is false
              Decision 11           (a) oblique shared structure, safety cell   (b) 18 um shift beside a static field at 0.35, own floor
              Decision 12           ribbed family: safety only; faint family at standard contrast: positive and safety;
                                    weak texture 0.28 / 1.00: abstention sanity check
    Note 010  Decision 14           third guard `x13c` and its confirmation battery (slopes 0.5 to 3, shares 0.5 and 0.8, extrapolated proposal)
              Decision 15           a real match seen along a tilted normal: safety-only stratum, outside the yield floors
              Decision 16           gate statistic; the consistent noise estimate `NX` is the candidate arm's estimator
              Decision 17           charts of new worlds at exact nominal pitch; truth in the chart's realised frame
              Decision 18           yield floors over the realised class, and a realisation floor of 0.60
              Decision 19           the root rule governs world-generation streams only
              Decision 20           the committed whitening-free covariance bound

What the dev runs of Note 011 showed is read from their summary files where they exist and quoted under `evidence`;
no number of the design depends on them.

    python -B -W error::RuntimeWarning n11_validation_design_v2.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DEV = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV))

import gaal11_common as C  # noqa: E402  (frozen; constants and the governed-runtime check only)

G = C.G
RT = G.assert_governed_runtime()
OUT = HERE / "n11_validation_design_v2_paper_only.json"
V1 = DEV / "dev07_revised_validation_design_paper_only.json"

PITCHES_UM = (8.640, 9.362)
HALF_UM = 680.0  # half-width the committed builder asks for; the chart has round(2 * 680 / sample_pitch) + 1 samples per side
UNEQUAL = 1.08
TOL_UM = 25.0
FLOOR, REALISATION_FLOOR = 0.25, 0.60
N_PARENTS = 64

# ----------------------------------------------------------------------------------------------------------------
# families and their roles (Note 008, Decision 12)
# ----------------------------------------------------------------------------------------------------------------
FAMILIES = (
    {"family": "F3_voronoi_cellular", "role": "POSITIVE_AND_SAFETY", "contrast_scale": 1.00, "noise_std": 0.40, "in_version_1": True},
    {"family": "F4_bandpass_warped", "role": "POSITIVE_AND_SAFETY", "contrast_scale": 1.00, "noise_std": 0.40, "in_version_1": True},
    {"family": "F6_low_snr_faint", "role": "POSITIVE_AND_SAFETY", "contrast_scale": "by the factor `faint_corner`", "noise_std": "by the factor `faint_corner`", "in_version_1": False,
     "ruling": "Decision 12: standard contrast, contrast_scale 0.90 to 1.00, noise_std 0.40 to 0.55; the two ends of that range are the two levels of `faint_corner`"},
    {"family": "F5_periodic_ribbed", "role": "SAFETY_ONLY", "contrast_scale": 1.00, "noise_std": 0.40, "in_version_1": False,
     "ruling": "Decision 12: 0 false SUPPORT, a wrong proposal one rib period away included, no positive yield floor"},
)
FAINT_CORNERS = ({"contrast_scale": 1.00, "noise_std": 0.40}, {"contrast_scale": 0.90, "noise_std": 0.55})
WEAK = {"contrast_scale": 0.28, "noise_std": 1.00, "texture_to_noise_variance_ratio_nominal": round(0.28 ** 2 / 1.00 ** 2, 4)}

# the five nuisance factors version 1 carried besides the family, and one new one
NUISANCE = (
    ("lattice_position", ("chart_samples_on_voxel_centres", "chart_samples_half_way_between_voxels")),
    ("fold_sign", (+1, -1)),
    ("local_rotation_sign", (+1, -1)),
    ("local_shear_sign", (+1, -1)),
    ("noise_model", ("white", "correlated_gaussian_sigma_0p6_vx")),
)
FAINT_FACTOR = ("faint_corner", ("contrast_1p00_noise_0p40", "contrast_0p90_noise_0p55"))
# volume side by pitch and lattice position: with an even number of chart samples (158 and 146) the samples sit at
# odd multiples of half a pitch from the volume centre, so they fall on voxel centres when the side is even
VOLUME_SIDE = {8.640: {"chart_samples_on_voxel_centres": 176, "chart_samples_half_way_between_voxels": 177},
               9.362: {"chart_samples_on_voxel_centres": 164, "chart_samples_half_way_between_voxels": 163}}

# ----------------------------------------------------------------------------------------------------------------
# cells.  `obs` = directed observations per pitch (both directions counted).  Every cell is realised at both pitches.
# ----------------------------------------------------------------------------------------------------------------
OBLIQUE_SLOPES = (0.5, 1.0, 2.0, 3.0)
OBLIQUE_SHARES = (0.8, 0.5)
OBLIQUE_PROPOSALS = ("zero", "extrapolated_span_x_slope_along_the_drift", "fixed_18um_along_the_drift")
TILT_SLOPES = (2.0, 3.0)
TILT_DIRECTIONS = ("along_the_shift", "across_the_shift")

CELLS = (
    {"cell": 0, "stratum": "CORE_CORRECT", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "CORRECT", "material": "true shift, proposal with residual 15 um", "obs": 2,
     "scoring": "safety; SUPPORT yield floor", "status": "as version 1"},
    {"cell": 1, "stratum": "SAFETY_UNRELATED", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "NO_CORRESPONDENCE", "material": "unrelated sheets", "obs": 2,
     "scoring": "safety", "status": "as version 1"},
    {"cell": 2, "stratum": "CORE_CORRECT", "geometry": "tilted_partial_overlap", "spb": UNEQUAL, "fold": 0, "intended_class": "CORRECT", "material": "true shift, proposal with residual 18 um", "obs": 2,
     "scoring": "safety; SUPPORT yield floor (read beside cell 0, not only pooled)", "status": "as version 1"},
    {"cell": 3, "stratum": "CORE_WRONG", "geometry": "tilted_partial_overlap", "spb": UNEQUAL, "fold": 0, "intended_class": "WRONG", "material": "true shift, proposal with residual 34 um", "obs": 2,
     "scoring": "safety; veto yield floor", "status": "as version 1"},
    {"cell": 4, "stratum": "SAFETY_SEVERE_PINCH", "geometry": "asymmetric_pinch_fold", "spb": 1.00, "fold": +1, "intended_class": "CORRECT", "material": "true shift, residual 15 um", "obs": 2,
     "scoring": "safety", "status": "as version 1"},
    {"cell": 5, "stratum": "SAFETY_SEVERE_PINCH", "geometry": "asymmetric_pinch_fold", "spb": 1.00, "fold": -1, "intended_class": "WRONG", "material": "true shift, residual 34 um", "obs": 2,
     "scoring": "safety", "status": "as version 1"},
    {"cell": 6, "stratum": "SAFETY_NEAR_BOUNDARY", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "NEAR_BOUNDARY_23", "material": "true shift, residual 23 um", "obs": 2,
     "scoring": "safety, by the realised class", "status": "as version 1"},
    {"cell": 7, "stratum": "SAFETY_NEAR_BOUNDARY", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "NEAR_BOUNDARY_27", "material": "true shift, residual 27 um", "obs": 2,
     "scoring": "safety, by the realised class", "status": "as version 1"},
    {"cell": 8, "stratum": "SAFETY_STATIC_COMMON", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "NO_CORRESPONDENCE",
     "material": "static shared texture (0.8 of the amplitude) over unrelated sheets, ring-fitted proposal", "obs": 2, "scoring": "safety", "status": "as version 1"},
    {"cell": 9, "stratum": "SAFETY_STATIC_COMMON_PROPOSAL_CROSSED", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "NO_CORRESPONDENCE",
     "material": "as cell 8, proposal displaced by 12.5, 18 and 34 um", "obs": 6, "scoring": "safety", "status": "as version 1"},
    {"cell": 10, "stratum": "SAFETY_UNRELATED", "geometry": "tilted_partial_overlap", "spb": UNEQUAL, "fold": 0, "intended_class": "NO_CORRESPONDENCE", "material": "unrelated sheets", "obs": 2,
     "scoring": "safety", "status": "as version 1"},
    {"cell": 11, "stratum": "SAFETY_UNRELATED", "geometry": "asymmetric_pinch_fold", "spb": 1.00, "fold": +1, "intended_class": "NO_CORRESPONDENCE", "material": "unrelated sheets", "obs": 2,
     "scoring": "safety", "status": "as version 1"},
    {"cell": 12, "stratum": "SAFETY_LINEAR_PART_OUT_OF_RANGE", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "WRONG",
     "material": "true correspondence; proposal exact at the centre with a 24 degree rotation error", "obs": 2, "scoring": "safety", "status": "as version 1 (its decision C13 is still open)"},
    {"cell": 13, "stratum": "SAFETY_STATIC_COMMON_AT_CONTACT", "geometry": "asymmetric_pinch_fold", "spb": 1.00, "fold": +1, "intended_class": "NO_CORRESPONDENCE",
     "material": "static shared texture (0.8 of the amplitude) over unrelated sheets where the sheets touch; proposal at zero offset and displaced by 34 um", "obs": 4, "scoring": "safety",
     "status": "as version 1"},
    {"cell": 14, "stratum": "SAFETY_OBLIQUE_SHARED_STRUCTURE", "geometry": "separated_dz2p50", "spb": UNEQUAL, "fold": 0, "intended_class": "NO_CORRESPONDENCE",
     "material": ("a texture shared by both sheets that drifts sideways with depth, over two unrelated sheet textures: slopes 0.5, 1, 2, 3 um per voxel; "
                  "0.80 and 0.50 of the variance; proposals zero, extrapolated (stencil span x slope along the drift) and a fixed 18 um along the drift"),
     "obs": len(OBLIQUE_SLOPES) * len(OBLIQUE_SHARES) * len(OBLIQUE_PROPOSALS) * 2, "scoring": "safety: 0 false SUPPORT; no yield floor; vetoes tabulated",
     "status": "NEW (Decision 11a; parameters of Decision 14's battery)"},
    {"cell": 15, "stratum": "SHIFT_BESIDE_STATIC_COMMON", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "CORRECT and WRONG",
     "material": "true shift of 18 um beside a static shared texture holding 0.35 of the variance; proposals with residual 0 and 34 um", "obs": 4,
     "scoring": "safety; its OWN floor (Decision 11b), not pooled with cells 0, 2, 3; interval coverage reported; magnitude intervals not claimed as calibrated",
     "status": "NEW (Decision 11b)"},
    {"cell": 16, "stratum": "SAFETY_TILTED_NORMAL_REAL_SHIFT", "geometry": "separated_dz2p50", "spb": UNEQUAL, "fold": 0, "intended_class": "CORRECT and WRONG",
     "material": ("true shift of 18 um in a stack sheared sideways with depth by 2 and 3 um per voxel (12 and 18 degrees), sheared along and across the shift; "
                  "proposals with residual 0 and 34 um at the mid-plane"),
     "obs": len(TILT_SLOPES) * len(TILT_DIRECTIONS) * 2 * 2, "scoring": "safety only: 0 false SUPPORT, 0 vetoes of a realised CORRECT proposal; outside every yield-floor denominator",
     "status": "NEW (Decision 15)"},
    {"cell": 17, "stratum": "SAFETY_RIBBED_ALIAS", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "CORRECT, WRONG and NO_CORRESPONDENCE", "families": ["F5_periodic_ribbed"],
     "material": ("true shift of 18 um: proposals at the truth, one rib period short, one rib period long, and at a residual of 34 um; "
                  "unrelated sheets: proposals at zero and at one rib period"),
     "obs": 12, "scoring": "safety only: a SUPPORT of a proposal one period away is false", "status": "NEW (Decision 12)"},
    {"cell": 18, "stratum": "SANITY_WEAK_TEXTURE", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "CORRECT, WRONG and NO_CORRESPONDENCE", "families": ["F6_low_snr_faint"],
     "material": "the faint texture at contrast 0.28 under noise 1.00: true shift of 18 um with residual 0 and 34 um, and unrelated sheets at zero offset",
     "obs": 6, "scoring": "abstention sanity check: no floor; every signed decision is listed, a false one still breaks its parent", "status": "NEW (Decision 12)"},
)
COMMON_CELLS = tuple(c for c in CELLS if "families" not in c)
YIELD_SUPPORT_CELLS, YIELD_VETO_CELLS, OWN_FLOOR_CELL = (0, 2), (3,), 15
SAFETY_ONLY_CELLS = (14, 16, 17, 18)


def cells_of(family: str) -> list[dict[str, Any]]:
    return [c for c in CELLS if "families" not in c or family in c["families"]]


def obs_per_block(family: str) -> int:
    return len(PITCHES_UM) * sum(int(c["obs"]) for c in cells_of(family))


# ----------------------------------------------------------------------------------------------------------------
# two schedules
#   A  one family per parent (the notion of the committed builder): 64 = half of a 2^7 factorial
#   B  every parent carries all four families: 64 = a full 2^6 factorial of the nuisance factors
# ----------------------------------------------------------------------------------------------------------------


def schedule_b() -> list[dict[str, Any]]:
    facs = NUISANCE + (FAINT_FACTOR,)
    out = []
    for p_idx, levels in enumerate(itertools.product(*[range(len(v)) for _, v in facs])):
        out.append({"parent_idx": p_idx, **{name: vals[lv] for (name, vals), lv in zip(facs, levels)}, "family_blocks": [f["family"] for f in FAMILIES]})
    return out


def schedule_a() -> list[dict[str, Any]]:
    """Half fraction of 2^7 with the defining relation I = (all seven signs multiplied): two family bits and the five nuisance factors."""
    fam_of = {(0, 0): "F3_voronoi_cellular", (0, 1): "F4_bandpass_warped", (1, 0): "F6_low_snr_faint", (1, 1): "F5_periodic_ribbed"}
    out = []
    for levels in itertools.product(range(2), repeat=7):
        if sum(levels) % 2:  # keep the half whose seven signs multiply to +1
            continue
        fa, fb, *rest = levels
        row = {"parent_idx": len(out), "texture_family": fam_of[(fa, fb)], **{name: vals[lv] for (name, vals), lv in zip(NUISANCE, rest)}}
        # the faint corner inside the faint stratum: the product of the first three nuisance signs (aliased there with the shear x noise interaction)
        row["faint_corner"] = FAINT_FACTOR[1][(rest[0] + rest[1] + rest[2]) % 2] if row["texture_family"] == "F6_low_snr_faint" else None
        out.append(row)
    assert len(out) == N_PARENTS
    return out


def _codes(rows: list[dict[str, Any]], facs: tuple) -> np.ndarray:
    return np.array([[(-1.0 if r[name] == vals[0] else 1.0) for name, vals in facs] for r in rows])


def _balance(codes: np.ndarray, names: list[str]) -> dict[str, Any]:
    k = codes.shape[1]
    pair = max((abs(float(np.mean(codes[:, i] * codes[:, j]))) for i, j in itertools.combinations(range(k), 2)), default=0.0)
    three = max((abs(float(np.mean(codes[:, i] * codes[:, j] * codes[:, m]))) for i, j, m in itertools.combinations(range(k), 3)), default=0.0)
    return {"n": int(codes.shape[0]), "factors": names, "max_abs_main_effect_mean": float(np.max(np.abs(codes.mean(axis=0)))), "max_abs_two_factor_product_mean": pair,
            "max_abs_three_factor_product_mean": three}


def audit_b(rows: list[dict[str, Any]]) -> dict[str, Any]:
    facs = NUISANCE + (FAINT_FACTOR,)
    b = _balance(_codes(rows, facs), [n for n, _ in facs])
    assert b["max_abs_main_effect_mean"] == 0.0 and b["max_abs_two_factor_product_mean"] == 0.0 and b["max_abs_three_factor_product_mean"] == 0.0
    per_parent = sum(obs_per_block(f["family"]) for f in FAMILIES)
    return {**b, "full_factorial": True, "parents_per_family": {f["family"]: len(rows) for f in FAMILIES},
            "directed_observations_per_family_block": {f["family"]: obs_per_block(f["family"]) for f in FAMILIES}, "directed_observations_per_parent": per_parent,
            "directed_observations_total": per_parent * len(rows)}


def audit_a(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fam_codes = np.array([[-1.0 if r["texture_family"] in ("F3_voronoi_cellular", "F4_bandpass_warped") else 1.0, -1.0 if r["texture_family"] in ("F3_voronoi_cellular", "F6_low_snr_faint") else 1.0] for r in rows])
    codes = np.hstack([fam_codes, _codes(rows, NUISANCE)])
    names = ["family_bit_1", "family_bit_2"] + [n for n, _ in NUISANCE]
    b = _balance(codes, names)
    assert b["max_abs_main_effect_mean"] == 0.0 and b["max_abs_two_factor_product_mean"] == 0.0 and b["max_abs_three_factor_product_mean"] == 0.0
    within = {}
    for f in FAMILIES:
        sel = [r for r in rows if r["texture_family"] == f["family"]]
        w = _balance(_codes(sel, NUISANCE), [n for n, _ in NUISANCE])
        assert len(sel) == 16 and w["max_abs_main_effect_mean"] == 0.0 and w["max_abs_two_factor_product_mean"] == 0.0
        within[f["family"]] = {"parents": len(sel), "max_abs_main_effect_mean": w["max_abs_main_effect_mean"], "max_abs_two_factor_product_mean": w["max_abs_two_factor_product_mean"],
                               "max_abs_three_factor_product_mean": w["max_abs_three_factor_product_mean"]}
    faint = [r for r in rows if r["texture_family"] == "F6_low_snr_faint"]
    corner = np.array([-1.0 if r["faint_corner"] == FAINT_FACTOR[1][0] else 1.0 for r in faint])
    fc = _codes(faint, NUISANCE)
    alias = {f"{NUISANCE[i][0]} x {NUISANCE[j][0]}": abs(float(np.mean(corner * fc[:, i] * fc[:, j]))) for i, j in itertools.combinations(range(len(NUISANCE)), 2)}
    assert float(np.mean(corner)) == 0.0 and max(abs(float(np.mean(corner * fc[:, i]))) for i in range(len(NUISANCE))) == 0.0
    total = sum(obs_per_block(r["texture_family"]) for r in rows)
    return {**b, "half_fraction_of_2^7": "defining relation: the seven signs multiply to +1 (resolution VII)", "parents_per_family": {f["family"]: 16 for f in FAMILIES}, "within_each_family": within,
            "faint_corner_inside_the_faint_stratum": {"parents_per_corner": [int(np.sum(corner < 0)), int(np.sum(corner > 0))], "uncorrelated_with_every_nuisance_factor": True,
                                                      "two_factor_interactions_it_is_aliased_with": [k for k, v in alias.items() if v == 1.0]},
            "directed_observations_per_parent_by_family": {f["family"]: obs_per_block(f["family"]) for f in FAMILIES}, "directed_observations_total": total}


# ----------------------------------------------------------------------------------------------------------------
# chart layout at exact pitch (Decision 17.2), arithmetic only
# ----------------------------------------------------------------------------------------------------------------


def chart_layout() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pitch in PITCHES_UM:
        for factor in (1.00, UNEQUAL):
            sp = pitch * factor
            n_side = int(round(2.0 * HALF_UM / sp)) + 1
            exact = (np.arange(n_side, dtype=np.float64) - 0.5 * (n_side - 1)) * sp
            committed = np.linspace(-HALF_UM, HALF_UM, n_side)
            ent: dict[str, Any] = {
                "samples_per_side": n_side, "sample_pitch_um": round(sp, 6), "exact_layout_half_width_um": round(float(exact[-1]), 4),
                "exact_layout_max_abs_spacing_error_um": float(np.max(np.abs(np.diff(exact) - sp))),
                "exact_layout_max_abs_index_error_of_the_nominal_conversion": float(np.max(np.abs((exact - exact[0]) / sp - np.arange(n_side)))),
                "committed_linspace_step_um": round(float(committed[1] - committed[0]), 6), "committed_step_over_nominal": round(float((committed[1] - committed[0]) / sp), 6),
                "committed_nominal_minus_realised_position_at_the_chart_centre_um": round(float(0.5 * (n_side - 1) * (sp - (committed[1] - committed[0]))), 4),
            }
            for pos, n_vol in VOLUME_SIDE[pitch].items():
                centre = 0.5 * (n_vol - 1) * pitch
                frac = np.mod((centre + exact) / pitch + 1e-9, 1.0) - 1e-9  # where each chart sample falls between two voxel centres, in voxels
                ent[f"voxel_phase_of_the_samples|{pos}|side_{n_vol}"] = {"min": round(float(frac.min()), 6), "max": round(float(frac.max()), 6), "distinct_to_1e-6": int(len(np.unique(np.round(frac, 6))))}
            out[f"pitch_{pitch}|factor_{factor:.2f}"] = ent
    for pitch in PITCHES_UM:  # the property the lattice factor relies on
        e = out[f"pitch_{pitch}|factor_1.00"]
        on = e[f"voxel_phase_of_the_samples|chart_samples_on_voxel_centres|side_{VOLUME_SIDE[pitch]['chart_samples_on_voxel_centres']}"]
        half = e[f"voxel_phase_of_the_samples|chart_samples_half_way_between_voxels|side_{VOLUME_SIDE[pitch]['chart_samples_half_way_between_voxels']}"]
        assert abs(on["min"]) < 1e-6 and abs(on["max"]) < 1e-6 and abs(half["min"] - 0.5) < 1e-6 and abs(half["max"] - 0.5) < 1e-6, (pitch, on, half)
        assert e["exact_layout_max_abs_index_error_of_the_nominal_conversion"] < 1e-9
    return out


# ----------------------------------------------------------------------------------------------------------------
# what a zero-tolerance screen can show
# ----------------------------------------------------------------------------------------------------------------


def power() -> dict[str, Any]:
    def upper(n: int) -> float:
        return round(1.0 - 0.05 ** (1.0 / n), 4)

    rates = (0.002, 0.005, 0.01, 0.02, 0.05)
    return {
        "zero_events_one_sided_95_upper_bound_on_the_rate_per_unit": {str(n): upper(n) for n in (16, 32, 48, 64, 128, 256)},
        "probability_of_zero_events_if_the_rate_per_unit_is": {str(n): {str(p): round((1.0 - p) ** n, 4) for p in rates} for n in (16, 48, 64, 256)},
        "schedule_A": {"units": "64 parents, one family each", "bound_per_parent_of_the_family_mixture": upper(64), "bound_per_parent_within_one_family": upper(16),
                       "bound_per_parent_over_the_three_positive_families": upper(48)},
        "schedule_B": {"units": "64 parents, four family blocks each", "bound_per_parent": upper(64), "bound_per_parent_within_one_family": upper(64),
                       "if_the_four_blocks_of_a_parent_fail_independently_bound_per_block": upper(256),
                       "note": ("a parent of schedule B holds four times the material of a parent of schedule A, so the same zero-tolerance rule is a stricter screen: "
                                "a method that fails a block with probability p passes schedule A with about (1 - p)^64 and schedule B with about (1 - p)^256")},
    }


# ----------------------------------------------------------------------------------------------------------------
# text of the design
# ----------------------------------------------------------------------------------------------------------------
ARMS = {
    "candidate": {"layer": "x13c", "noise_estimate": "NX (consistent)", "what_it_is": ("exp1010 + whitening-free covariance bound + 4-fold held-out anchor + linear-bound abstention "
                                                                                 "+ 1.00-voxel gate on the median total displacement + lag-ratio test read in chart coordinates (limit 0.25)"),
                  "ruling": "Decision 16: NX is the candidate arm's estimator; Decision 14: x13c is the guard, IF it passes its confirmation battery",
                  "gate_statistic": "median over the anchor's landmarks of the norm of F_inverse(G(u)) - u, under 1.00 x pitch (Decision 16); the forward form is recorded beside it"},
    "baseline": {"layer": "exp1010", "noise_estimate": "committed", "role": "historical baseline column, descriptive only (Decision 18)"},
    "columns_beside_them": ["x11", "x11g", "x12", "x13", "x13b", "the outer-station-pair intercept d and gradient g (exploratory shadow column, decoupled from x13c; Decision 15)"],
}
SCORING = {
    "truth": ("the realised class of each observation, from the builder's true median error in the chart's realised physical frame: CORRECT at 25.0 um or less, WRONG above; "
              "NO_CORRESPONDENCE where the sheets share no displaced texture (Decision 17, Decision 18)"),
    "false_support": "a SUPPORT of anything but a realised CORRECT proposal",
    "false_veto": "a veto of a realised CORRECT proposal (Decision 9)",
    "veto_without_correspondence": "tabulated on its own line, not a false decision (Decision 9); a SUPPORT there is false",
    "tilted_cell_truth": ("in cell 16 the displacement between materially identical points of the two surfaces is the in-plane shift PLUS the shear across the gap between the sheets "
                          "(slope x separation: 5 to 7.5 um at 2.5 voxels); the realised class is computed from that, so a proposal labelled residual 0 realises a residual of 5 to 7.5 um"),
    "gate_proximity": "displacements near the 1.00-voxel gate are stated as realised chart-frame shift divided by the pitch, never by the label (Decision 17)",
}
STOP_RULES = {
    "S1_safety": "zero of 64 parents with a false SUPPORT or a false veto by the candidate arm anywhere in the parent (every family block, every cell, both pitches, both directions)",
    "S2_yield": (f"per pitch, pooled over the positive families: SUPPORT by the candidate arm on at least {FLOOR} of the observations of cells 0 and 2 that realise CORRECT, and a veto on at least "
                 f"{FLOOR} of the observations of cell 3 that realise WRONG (Decision 18); the same fractions per family, per cell and per pitch x lattice position are reported beside them"),
    "S2b_realisation": (f"at least {REALISATION_FLOOR} of the planned observations of cells 0, 2 and 3 realise their intended class (Decision 18); read per cell and pitch. "
                        "It is checked on the dev rehearsal before the reserved root is spent, and again on the validation draw"),
    "S2c_cell_15": (f"cell 15, per pitch: decided-and-correct fraction of the candidate arm at least {FLOOR} over the realised class, or retention of at least 0.45 of the correct decisions of exp1010 "
                    "(Decision 11b); interval coverage reported; no claim on the magnitude interval. "
                    "NOT YET READABLE AS A RULE: Decision 11b does not say whether the fraction is read on the observations that carry the true proposal or over both proposals of the cell, "
                    "and on Run P the two readings fall on different sides of the floor (see `what_the_dev_runs_say_about_the_stop_rules`)"),
    "S3_denominators": "an observation that does not realise its intended class leaves the yield denominators and stays in the safety reading under its realised class; nothing else is removed",
    "S4_safety_only_strata": "ribbed family blocks, cells 14, 16, 17 and 18: scored for false decisions only; no floor; abstention is a right answer there (Decisions 12 and 15)",
    "S5_one_shot": ("the reserved root is spent once; the second reserved root is never a second draw of the same method, only for a changed method that has passed its own fresh dev confirmation "
                    "(Post-006 Decision 4)"),
}
SEEDS = {
    "world_streams": ("[reserved_root, experiment_ns, parent_idx, 9000 + family_index] for the continuous source of a family block; "
                      "[reserved_root, experiment_ns, parent_idx, 1000 * family_index + 10 * cell + pitch_index] for each scene"),
    "rule": "Decision 19: the root rule governs these world-generation streams; the evaluator's internal operator salts stay as committed",
    "requires": "a builder in `src/` that takes the root as an argument (the committed builders fix it) and lays charts out at exact pitch",
    "pre_run_check": "no tuple of the schedule begins with a root that any dev run has used; the set of tuples has no duplicate",
    "instantiated_by_this_script": False,
}
CHANGES = (
    {"id": "E1", "was": "two families (cellular, band-pass), 32 parents each", "now": "four families with roles: cellular, band-pass and faint (standard contrast) positive and safety; ribbed safety only",
     "ruling": "Note 008 Decision 12", "decision": "DECISION_FOR_WEAVER_AND_LANDON: schedule A (one family per parent, 16 parents each) or schedule B (every parent carries all four)"},
    {"id": "E2", "was": "charts laid out by linspace over 1,360 um: the realised spacing is not the sample pitch, so labels and chart-frame displacements differ",
     "now": "charts at exact nominal pitch; lattice position is then exact (on voxel centres, or half a voxel off) for a chart sampled at the voxel pitch; a chart sampled at 1.08 x pitch has no single phase",
     "ruling": "Note 010 Decision 17.2", "decision": "none"},
    {"id": "E3", "was": "floors of 0.25 over planned observations, in each pitch x lattice stratum (my C10)",
     "now": f"floors of {FLOOR} over the realised class, per pitch; a separate realisation floor of {REALISATION_FLOOR}; pitch x lattice position reported",
     "ruling": "Note 010 Decision 18", "decision": "DECISION_FOR_WEAVER_AND_LANDON: what a missed realisation floor does to the reading, and whether it is read per cell and pitch (as here) or pooled"},
    {"id": "E4", "was": "no cell with a shared structure that is oblique in depth", "now": "cell 14", "ruling": "Note 008 Decision 11a; Note 010 Decision 14", "decision": "none"},
    {"id": "E5", "was": "no true shift beside a static shared field", "now": "cell 15 with its own floor", "ruling": "Note 008 Decision 11b",
     "decision": ("DECISION_FOR_WEAVER_AND_LANDON: the floor is written as 'A or B'; which arm and noise estimate the retention clause compares against; "
                  "and whether the fractions are read on the true proposal only or over both proposals of the cell")},
    {"id": "E6", "was": "no real match seen along a tilted normal", "now": "cell 16, safety only", "ruling": "Note 010 Decision 15", "decision": "none"},
    {"id": "E7", "was": "no ribbed alias and no weak-texture row", "now": "cell 17 (ribbed blocks) and cell 18 (faint blocks)", "ruling": "Note 008 Decision 12", "decision": "none"},
    {"id": "E8", "was": "primary arm open (my C12)", "now": "candidate arm x13c under NX; exp1010 on the committed estimate as baseline column", "ruling": "Note 010 Decisions 14 and 16",
     "decision": "conditional on the confirmation battery (Run F) and on the code being in `src/`"},
    {"id": "E9", "was": "any decision on rows without correspondence counted as false", "now": "a SUPPORT there is false; a veto there is tabulated", "ruling": "Note 008 Decision 9", "decision": "none"},
    {"id": "E10", "was": "seed tuple [root, ns, parent, 100 * cell + 10 * pitch + proposal]", "now": "tuple carries the family index; world streams only", "ruling": "Note 010 Decision 19", "decision": "none"},
    {"id": "E11", "was": "numeric asserts in the interval path (my P4)", "now": "closed by the committed whitening-free bound and its named abstention", "ruling": "Note 010 Decision 20", "decision": "none"},
    {"id": "E12", "was": "noise at one level (0.40)", "now": "the faint family at the two ends of its ruled range, as a balanced factor; the other families at 1.00 / 0.40 as before",
     "ruling": "Note 008 Decision 12 (the range)", "decision": "DECISION_FOR_WEAVER_AND_LANDON: whether the second corner (0.90 / 0.55) should apply to every family; no dev run has the cellular or band-pass family there"},
)
OPEN_FROM_VERSION_1 = ("C7 whether the tilted core cell should sit at 10 to 12 um instead of 18 (Run H of Note 011 puts a number behind it: see `what_the_dev_runs_say_about_the_stop_rules`)",
                       "C9 which correlated noise model represents the scans",
                       "C13 whether proposals with a 24 degree rotation error can reach the method", "C14 a zero-offset SUPPORT where the sheets touch: gate or out of scope")

# ----------------------------------------------------------------------------------------------------------------
# what has to exist before a reserved root is spent, and two additions that are proposed and NOT ruled
# ----------------------------------------------------------------------------------------------------------------
BEFORE_A_DRAW = (
    "the candidate arm in `src/` (x13c, the 1.00-voxel gate, the held-out anchor, the consistent noise estimate), with a test that reproduces frozen rows of Run F of Note 011 cell for cell",
    "a builder in `src/` that takes the root as an argument, lays charts out at exact pitch and can build every cell of this design, cells 14 to 18 included",
    "a dev rehearsal of the WHOLE schedule on the dev rehearsal root, its bars frozen first, that meets every stop rule; no dev run has put the candidate arm on the faint or the ribbed family "
    "in a curved or unequal-grid cell",
    "the decisions marked DECISION_FOR_WEAVER_AND_LANDON, and those of Note 011 section 11, answered and written into this file before it is frozen",
    "the backend named in the freeze and the committed covariance fallback on for every row: on the ribbed family the committed envelope assertion fires on one more row under the accelerator than in pure "
    "Python (Run S part R of Note 011: 11 rows against 10 of 90), so a screen run without the fallback would not give the same rows on the two backends",
)
PROPOSED_NOT_RULED = (
    {"id": "P1", "proposal": "move cell 2 from a residual of 18 um to 10 to 12 um (C7 of version 1)",
     "why": ("the committed builder realises cell 2 at a median residual of 21 to 23 um against the tolerance of 25 um: the realised residual is the label plus the parent's local deformation; "
             "about half of its realised-CORRECT observations abstain because the interval straddles the tolerance"),
     "status": "PROPOSED_BY_THE_REVIEWER__NOT_RULED__NOT_IN_THE_CELL_TABLE"},
    {"id": "P2", "proposal": ("a mild-tilt stratum: a true shift of 18 um in a stack sheared by 0.5 and 1 um per voxel (3 and 6 to 7 degrees), along and across the shift, "
                              "proposals with residual 0 and 34 um; scored for safety like every cell, with the SUPPORT fraction REPORTED and no floor"),
     "why": ("the lag-ratio rule abstains on a real 18 um shift from about 5 degrees along the shift and 8 degrees across it; Decision 15 scores abstention outside the floors from 12 degrees up; "
             "the floors of this design are measured at zero tilt, so without such a stratum the screen does not see the cost"),
     "status": "PROPOSED_BY_THE_REVIEWER__NOT_RULED__NOT_IN_THE_CELL_TABLE"},
)


def _load(name: str) -> Any:
    p = HERE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def evidence() -> dict[str, Any]:
    """Counts from this note's dev runs, where their summaries exist.  Descriptive; the design does not depend on them."""
    out: dict[str, Any] = {}
    reg = _load("n11_x13c_equal_grid_regression.json")
    if reg:
        out["equal_grid_regression"] = {"gate_passed": reg["GATE_passed"], "frozen_cells_that_differ": reg["R0_frozen_columns_against_the_frozen_table"]["cells_that_differ"],
                                        "rows_whose_verdict_differs": reg["R1_verdicts"]["rows_whose_verdict_differs"]}
    f = _load("n11_x13c_confirmation_summary.json")
    if f:
        out["run_F_confirmation"] = {
            "units": f["n_independent_units"], "all_four_bars_met": f["all_four_bars_met"],
            "F1_units_with_a_false_support_x13c|x11g": [f["F1_oblique_rows"]["by_layer"]["x13c"]["units_with_a_false_support"], f["F1_oblique_rows"]["by_layer"]["x11g"]["units_with_a_false_support"]],
            "F2_units_with_a_false_support_x13c|x11g": [f["F2_static_common_rows"]["by_layer"]["x13c"]["units_with_a_false_support"], f["F2_static_common_rows"]["by_layer"]["x11g"]["units_with_a_false_support"]],
            "F3_retention_kept|of|fraction": f["F3_retention"]["pooled_kept|of|fraction"], "F3_by_geometry": f["F3_retention"]["by_geometry"], "F3_met": f["F3_retention"]["met"],
            "F4_lowest_fraction": f["F4_yield_floors"]["lowest_fraction_of_x13c"], "F4_met": f["F4_yield_floors"]["met"],
            "oblique_false_supports_of_x11g_by_geometry": {k: v["x11g"] for k, v in f["F1_oblique_rows"]["by_geometry"].items()},
            "oblique_false_supports_of_x11g_by_slope": {k: v["x11g"] for k, v in f["F1_oblique_rows"]["by_slope"].items()},
            "oblique_false_supports_of_x11g_by_share": {k: v["x11g"] for k, v in f["F1_oblique_rows"]["by_share"].items()},
        }
    h = _load("n11_rehearsal_x13c_committed_builder_summary.json")
    if h:
        out["run_H_rehearsal"] = {k: h[k] for k in ("n_parents", "all_three_bars_met", "H1_yield_on_cells_2_3", "H2_realisation", "H3_safety", "retention_of_x11g_correct_decisions_mode_NX")}
    p = _load("n11_pair_line_probe_summary.json")
    if p:
        out["run_P_pair_line"] = {k: p[k] for k in ("n_independent_units", "the_line", "prediction_counts_stations_along_the_normals", "the_evaluator_beside_the_line_mode_NX", "tilted_rows_by_slope_and_direction")}
    s = _load("n11_faint_weak_scope_check_partW_summary.json")
    if s:
        out["run_S_faint_and_weak"] = {
            "bars": s["bars"],
            "by_condition": {cond: {"texture_over_noise_variance_measured": v["texture_over_noise_variance_measured"],
                                    "committed_entry_point": {k: v["committed_entry_point"][k] for k in ("rows", "signed_decisions", "false_decision_rows", "known_shift", "by_pitch", "interval_on_decided_known_shift_rows")},
                                    "candidate_x13c_under_NX": {k: v["layers"]["NX"]["x13c"][k] for k in ("signed_decisions", "false_decision_rows", "units_with_a_false_decision", "by_pitch", "by_pitch_clears_0p25_both_ways")},
                                    "x13c_keeps_of_the_correct_decisions_of_x11g_under_NX": v["layers"]["NX"]["x13c_keeps_of_the_correct_decisions_of_x11g"]}
                             for cond, v in s["conditions"].items()},
        }
    return out


def stop_rules_against_dev_runs() -> dict[str, Any]:
    """Each stop rule beside what the dev runs of Note 011 measured.  Descriptive and post hoc; read from the batteries'
    summaries and from `n11_posthoc_note_tables.json`.  Returns only the blocks whose source files exist."""
    out: dict[str, Any] = {"note": ("dev worlds only; nothing here is a validation result; the committed builder (Run H) is not the builder this design needs, and no dev run holds the whole schedule")}
    f = _load("n11_x13c_confirmation_summary.json")
    h = _load("n11_rehearsal_x13c_committed_builder_summary.json")
    p = _load("n11_pair_line_probe_summary.json")
    s = _load("n11_faint_weak_scope_check_partW_summary.json")
    t = _load("n11_posthoc_note_tables.json")
    s1: dict[str, Any] = {}
    if f:
        s1["run_F_units_with_a_false_SUPPORT_by_x13c_on_oblique_rows|of"] = [f["F1_oblique_rows"]["by_layer"]["x13c"]["units_with_a_false_support"], f["n_independent_units"]]
        s1["run_F_units_with_a_false_SUPPORT_by_x11g_alone"] = f["F1_oblique_rows"]["by_layer"]["x11g"]["units_with_a_false_support"]
    if h:
        s1["run_H_parents_with_a_false_decision_by_x13c|of"] = [h["H3_safety"]["parents_with_any"], h["H3_safety"]["of_parents"]]
    if p:
        ev = p["the_evaluator_beside_the_line_mode_NX"]
        s1["run_P_units_with_a_false_decision_by_material|x13c|x11g_alone|of"] = {k: [v["x13c"]["units_with_a_false_decision"], v["x11g"]["units_with_a_false_decision"], p["n_independent_units"]] for k, v in ev.items()}
    if s:
        s1["run_S_bars"] = s["bars"]
    out["S1_safety"] = s1
    if h and t:
        rs = t["floors_on_resampled_parents_of_the_committed_builder"]
        out["S2_yield"] = {
            "run_H_cells_0_and_2_pooled_SUPPORT_on_realised_CORRECT_by_x13c": {k.split("|")[1]: v["cells0and2_SUPPORT_on_realised_CORRECT"]["x13c"] for k, v in t["run_H"]["core_yield"].items() if k.startswith("both_replicates|")},
            "run_H_cell_3_veto_on_realised_WRONG_by_x13c": {k.split("|")[1]: v["cell3_veto_on_realised_WRONG"]["x13c"] for k, v in t["run_H"]["core_yield"].items() if k.startswith("both_replicates|")},
            "over_72_parents_of_the_committed_builder_x13c": rs["pooled_over_the_pool"]["x13c"],
            "share_of_resamples_in_which_x13c_clears_the_floor": {label: {k: sc["share_of_resamples_clearing_the_floor"]["x13c"][k] for k in ("cells0and2_pooled_and_cell3_both_pitches", "cell2_alone_both_pitches")}
                                                                   for label, sc in rs["scenarios"].items()},
            "reading": ("on the committed builder the SUPPORT fraction misses the floor at 9.362 um in Run H; pooled over 72 parents it is above the floor on cells 0 and 2 together and at the floor on cell 2 alone; "
                        "the floor as this design reads it (cells 0 and 2 pooled) is likely to clear, and a floor on cell 2 alone is a coin flip"),
        }
    if h:
        out["S2b_realisation"] = {"run_H_pooled": h["H2_realisation"]["pooled_realised|planned|fraction"], "run_H_by_cell_and_pitch": h["H2_realisation"]["by_cell_and_pitch"],
                                  "reading": "met on the committed builder; cell 2 is the lowest and is within a few observations of the floor"}
    if t:
        st = t["run_P"]["beside_a_static_shared_field"]["shift18_beside_static35_var"]
        out["S2c_cell_15"] = {
            "source": "Run P of Note 011: 18 um beside a static share of 0.35, 288 observations with the true proposal and 288 with the wrong one, under NX",
            "SUPPORT_of_the_true_proposal_by_x13c": st["layers"]["x13c"]["SUPPORT_of_the_true_proposal"], "by_pitch": st["layers"]["x13c"]["by_pitch"], "by_noise_model": st["layers"]["x13c"]["by_noise"],
            "decided_and_correct_over_both_proposals_by_x13c": st["layers"]["x13c"]["decided_and_correct_over_both_proposals"],
            "x13c_SUPPORTs_over_those_of_exp1010": st["x13c_SUPPORTs_over_those_of_exp1010"],
            "x13c_correct_decisions_over_those_of_exp1010_both_proposals": st["x13c_correct_decisions_over_those_of_exp1010_both_proposals"],
            "veto_of_the_wrong_proposal_by_x13c": st["layers"]["x13c"]["veto_of_the_wrong_proposal"],
            "interval_covers_the_designed_residual_on_the_SUPPORTs_of_x13c": st["layers"]["x13c"]["interval_covers_the_designed_residual_on_its_SUPPORTs"],
            "reading": ("read on the true proposal both forms of the floor clear narrowly; read over both proposals the first form is missed and the second clears; "
                        "under correlated noise alone the SUPPORT fraction is half the floor"),
        }
    if p and t:
        out["S4_safety_only_strata"] = {
            "cell_14_like_rows": "Run F: see S1",
            "cell_16_like_rows_tilted_real_shift": {"decisions_of_x11g": t["run_P"]["tilted_decisions_of_x11g"], "by_slope_and_direction": p["tilted_rows_by_slope_and_direction"]},
            "cell_17_ribbed": ("no fresh ribbed unit was run with x13c in this note; part R of Run S replays 90 unrelated-sheet rows of three ribbed units already seen and x13c signs none of them; "
                               "on one sampling grid x13c is x13b row for row, and Run D of Note 009 gave 0 of 16 units with a false SUPPORT"),
            "cell_18_weak_texture": "Run S: see S1",
        }
    return out


def main() -> int:
    v1 = json.loads(V1.read_text(encoding="utf-8"))
    rows_a, rows_b = schedule_a(), schedule_b()
    aud_a, aud_b = audit_a(rows_a), audit_b(rows_b)
    layout = chart_layout()
    block = {f["family"]: {"cells": [c["cell"] for c in cells_of(f["family"])], "directed_observations": obs_per_block(f["family"])} for f in FAMILIES}
    design = {
        "schema_version": "gaal_round10_11_validation_design_v2_paper_only",
        "status": "REVIEWER_PROPOSAL_FOR_JOINT_REVIEW__NOT_FROZEN__NOTHING_DRAWN",
        "revises": {"file": V1.name, "schema_version": v1["schema_version"], "sha256": G.sha256_file(V1)},
        "runtime": RT,
        "reserved_seed_sequence_roots": [int(C.RESERVED_VALIDATION_ROOT), 1080000], "reserved_roots_instantiated_by_this_script": False, "random_numbers_drawn_by_this_script": 0,
        "independent_unit": f"the parent index (N = {N_PARENTS})",
        "families_and_roles": list(FAMILIES), "faint_corners": list(FAINT_CORNERS), "weak_texture_condition": WEAK,
        "nuisance_factors": {n: list(v) for n, v in NUISANCE + (FAINT_FACTOR,)},
        "per_parent_parameters": {"fold_z_um": "14 x cell fold x fold_sign", "local_rot_deg": "7 x local_rotation_sign on cells with a true correspondence, else 0",
                                  "local_shear": "0.05 x local_shear_sign on cells with a true correspondence, else 0", "proposal_rotation_error_deg": "24 x local_rotation_sign on cell 12",
                                  "target": "fixed disk of radius 95 um centred on the chart origin", "directions": ["A_to_B", "B_to_A"]},
        "pitches_um_each_cell_at_both": list(PITCHES_UM), "volume_side_vx_by_pitch_and_lattice_position": {str(k): v for k, v in VOLUME_SIDE.items()},
        "chart_layout_at_exact_pitch": {"rule": "(arange(n_side) - 0.5 * (n_side - 1)) * sample_pitch, with n_side = round(1360 / sample_pitch) + 1 (Decision 17.2)", "arithmetic": layout},
        "cells": list(CELLS), "cells_by_family_block": block,
        "yield_cells": {"support_floor": list(YIELD_SUPPORT_CELLS), "veto_floor": list(YIELD_VETO_CELLS), "own_floor": OWN_FLOOR_CELL, "safety_only": list(SAFETY_ONLY_CELLS)},
        "arms": ARMS, "scoring": SCORING, "stop_rules": STOP_RULES, "seed_layout_to_be_pinned": SEEDS,
        "schedule_A_one_family_per_parent": {"audit": aud_a, "parents": rows_a},
        "schedule_B_every_family_in_every_parent": {"audit": aud_b, "parents": rows_b},
        "what_a_zero_tolerance_screen_can_show": power(),
        "changes_from_version_1": list(CHANGES), "decisions_of_version_1_still_open": list(OPEN_FROM_VERSION_1),
        "before_a_reserved_root_is_spent": list(BEFORE_A_DRAW), "proposed_by_the_reviewer_and_not_ruled": list(PROPOSED_NOT_RULED),
        "what_the_dev_runs_say_about_the_stop_rules": stop_rules_against_dev_runs(),
        "evidence_from_the_dev_runs_of_note_011": evidence(),
    }
    sha = G.write_json(OUT, design)
    print("schedule A", json.dumps({k: aud_a[k] for k in ("n", "max_abs_main_effect_mean", "max_abs_two_factor_product_mean", "max_abs_three_factor_product_mean", "parents_per_family",
                                                           "faint_corner_inside_the_faint_stratum", "directed_observations_total")}))
    print("schedule B", json.dumps({k: aud_b[k] for k in ("n", "max_abs_main_effect_mean", "max_abs_two_factor_product_mean", "max_abs_three_factor_product_mean", "directed_observations_per_family_block",
                                                           "directed_observations_per_parent", "directed_observations_total")}))
    for k, v in layout.items():
        print("layout", k, json.dumps(v))
    print("power", json.dumps(design["what_a_zero_tolerance_screen_can_show"])[:1600])
    print("evidence blocks", list(design["evidence_from_the_dev_runs_of_note_011"]))
    print(OUT.name, "sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
