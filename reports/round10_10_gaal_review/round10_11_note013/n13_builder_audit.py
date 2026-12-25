"""Note 013, work-order item 2 (second half): audit of the committed Schedule B builder and its scorer (`0.00 CU`).

    src/vesuvius_lab/round10_11_v2_builder.py        read and called, never changed

FOUR PARTS.  A, B and D draw no new world.  C does, and it refuses to start until its freeze file exists.

  A  arithmetic only: the schedule and its balance, the seed-tuple layout, the reserved roots, the exact-pitch charts,
     the lattice phase, the constants against Note 012 and against my paper design of Note 011.
  B  the one world that Weaver's own tests replay on every run: rehearsal root 1069700, namespace 10697099, parent 0,
     pitch 8.640; band-pass family for cells 0..16 and 19, ribbed family for cell 17, faint family for cell 18.
     A replay draws no new entropy.  Nothing else is built in that namespace.
  C  eight audit parents under the AUDIT root (1069600, namespace 10696122): every family, every cell, both pitches.
     Structure and truth labels only: NO decision rule is evaluated on these worlds.
  D  the stop-rule scorer on rows written by hand (no world), and one count on the frozen Run F table.

WHAT IS CHECKED ON A BUILT OBSERVATION (parts B and C)
  seeds      the entropy tuple and the surrogate seed against the layout of my paper design;
  charts     exact nominal pitch, `uv_to_rc` returning the sample indices, positions in the volume, the lattice phase
             of a chart sampled at the voxel pitch, the volume side, the separation of the two surfaces;
  overlap    the voxels the proposal was fitted on against the voxels under the buffered target masks that the
             observation hands to the evaluator (cell 9 included, where the builder itself does not assert it);
  truth      an independent measurement: the source chart is registered on the destination chart around the proposal
             (translation, and a rotation about the chart centre for cells 0..12), the median distance between the
             registered map and the proposal over the target is the MEASURED error, and its class is compared with
             the class the builder claims;
  builds     the same slot built twice, in another process, inside the accelerator block, and with the accelerated
             texture generator: what is bit-identical and what is not.

    python -B -W error::RuntimeWarning n13_builder_audit.py --part AD
    python -B -W error::RuntimeWarning n13_builder_audit.py --part B
    python -B -W error::RuntimeWarning n13_builder_audit.py --part freeze-C
    python -B -W error::RuntimeWarning n13_builder_audit.py --part C --workers 6
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N9 = REVIEW / "round10_11_note009"
N11 = REVIEW / "round10_11_note011"
STEM = "n13_builder_audit"
for _p in (REPO / "src", REVIEW, N9):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ROOT_REHEARSAL, ROOT_AUDIT = 1069700, 1069600
NS_SMOKE, NS_AUDIT = 10697099, 10696122
RESERVED = (1070000, 1080000)
SMOKE_PARENT, SMOKE_PITCH = 0, 8.640
F3, F4, F6, F5 = "F3_voronoi_cellular", "F4_bandpass_warped", "F6_low_snr_faint", "F5_periodic_ribbed"
SMOKE_BLOCKS = ((F4, tuple(c for c in range(20) if c not in (17, 18))), (F5, (17,)), (F6, (18,)))
# a 2^(6-3) fraction of the six factors (D = AB, E = AC, F = BC in the order of the schedule): every pair of factor
# levels occurs twice.  Verified in part A before anything is built.
AUDIT_PARENTS = (0, 11, 21, 30, 38, 45, 51, 56)
TOL_UM = 25.0
HALF_UM, UNEQUAL, TARGET_R = 680.0, 1.08, 95.0
NZ, MID = 24, 11.5

# the registration used as the independent measurement of the truth
REG = {"max_shift_um": 45.0, "coarse_step_um": 3.0, "fine_half_um": 3.0, "fine_step_um": 0.5, "theta_max_deg": 30.0, "theta_coarse_deg": 3.0, "theta_fine_half_deg": 3.0, "theta_fine_deg": 0.5,
       "rotation_searched_for_cells": list(range(0, 13))}
# thresholds of part C, fixed in its freeze file from what part B measured on the seen world
C_BARS = {
    "class_agreement_margin_um": 3.0,        # rows whose CLAIMED error lies within this of the tolerance are reported, not claimed
    "direct_cells_max_abs_error_difference_um": 1.5,   # cells 16, 19 in the cellular and band-pass families: measured against claimed
    "cell_15_registered_shift_along_um": [10.7, 19.0],  # 18 um less at most 0.35 x 18 um of pull towards the static texture, and 1 um of measurement either side
    "cell_15_registered_shift_across_um_max": 1.5,
    "fitted_cells_max_abs_error_difference_um": 3.0,   # cells 0, 2..7, 12 in the cellular and band-pass families
    "families_claimed": [F3, F4],
    "realisation_floor": 0.60,
}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha(p: Path) -> str:
    return sha(p.read_bytes())


def _default(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o).__name__}")


def design_block() -> dict[str, Any]:
    return {"audit_root": ROOT_AUDIT, "audit_namespace": NS_AUDIT, "audit_parents": list(AUDIT_PARENTS), "families": [F3, F4, F6, F5], "pitches_um": [8.640, 9.362], "cells": "every cell of each family block",
            "registration": REG, "bars": C_BARS, "no_decision_rule_is_evaluated": True}


def design_digest() -> str:
    return sha(json.dumps(design_block(), sort_keys=True).encode("utf-8"))


# ----------------------------------------------------------------------------------------------------------------
# what may be built
# ----------------------------------------------------------------------------------------------------------------


def assert_allowed(root: int, ns: int, parent: int, family: str, cell: int, pitch: float, *, freeze_digest: Optional[str]) -> None:
    for v in (root, ns, parent, cell):
        assert int(v) not in RESERVED, "a reserved root never enters a tuple here"
    if (root, ns) == (ROOT_REHEARSAL, NS_SMOKE):
        ok = parent == SMOKE_PARENT and float(pitch) == SMOKE_PITCH and any(family == f and cell in cs for f, cs in SMOKE_BLOCKS)
        assert ok, f"only the worlds Weaver's tests replay may be built in the smoke namespace, not {(parent, family, cell, pitch)}"
        return
    if (root, ns) == (ROOT_AUDIT, NS_AUDIT):
        assert freeze_digest is not None and freeze_digest == design_digest(), "part C needs its freeze file, written from this design"
        assert parent in AUDIT_PARENTS, f"parent {parent} is not an audit parent"
        return
    raise AssertionError(f"no world is built under {(root, ns)} by this script")


def expected_tuple(v2b: Any, root: int, ns: int, parent: int, family: str, cell: int, pitch: float) -> list[int]:
    """The scene stream of my paper design (Note 011, `SEEDS`): [root, ns, parent, 1000 * family + 10 * cell + pitch]."""
    fam_index = {F3: 0, F4: 1, F6: 2, F5: 3}[family]
    return [int(root), int(ns), int(parent), 1000 * fam_index + 10 * int(cell) + (8.640, 9.362).index(float(pitch))]


def expected_surrogate_seed(tup: Sequence[int]) -> int:
    kids = np.random.SeedSequence([int(x) for x in tup]).spawn(8)
    return int(kids[5].generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


# ----------------------------------------------------------------------------------------------------------------
# digests and comparisons of builds
# ----------------------------------------------------------------------------------------------------------------


def _cat(*arrs: Any) -> bytes:
    return b"".join(np.ascontiguousarray(a).tobytes() for a in arrs)


def obs_digests(o: Any) -> dict[str, str]:
    pr = o.proposal
    return {
        "volume": sha(np.ascontiguousarray(np.asarray(o.vol_sampler["vol_a"], dtype=np.float64)).tobytes()),
        "proposal": sha(_cat(np.asarray(pr.affine_A, dtype=np.float64), np.asarray(pr.trans_um, dtype=np.float64), np.asarray(pr.v_fit_ids, dtype=np.int64))),
        "masks": sha(_cat(np.asarray(o.target_mask, dtype=bool), np.asarray(o.buffered_src_mask, dtype=bool), np.asarray(o.buffered_dst_mask, dtype=bool))),
        "intensities": sha(_cat(np.asarray(o.surface_src_d0.intensities, dtype=np.float64), np.asarray(o.surface_dst_d0.intensities, dtype=np.float64))),
        "truth": sha(json.dumps([o.direction, o.subcase_label, o.intended_class, o.realized_truth_class, o.true_median_error_um, bool(o.is_true_proposal), o.surrogate_seed, list(o.entropy_tuple)]).encode("utf-8")),
    }


def slot_digest(obs: Sequence[Any]) -> dict[str, str]:
    parts = [obs_digests(o) for o in obs]
    out = {k: sha("".join(p[k] for p in parts).encode("ascii")) for k in ("volume", "proposal", "masks", "intensities", "truth")}
    out["all"] = sha("".join(out[k] for k in sorted(out)).encode("ascii"))
    return out


def compare_builds(a: Sequence[Any], b: Sequence[Any]) -> dict[str, Any]:
    """Two builds of one slot, observation by observation: what is bit-identical, and how far apart the rest is."""
    d: dict[str, Any] = {"n_a": len(a), "n_b": len(b)}
    if len(a) != len(b):
        d["bit_identical"] = False
        return d
    mx = {"volume": 0.0, "affine": 0.0, "translation_um": 0.0, "intensity": 0.0, "claimed_error_um": 0.0}
    eq = {"fit_ids": True, "masks": True, "class": True, "volume_bits": True, "proposal_bits": True, "intensity_bits": True}
    for x, y in zip(a, b):
        va, vb = np.asarray(x.vol_sampler["vol_a"], dtype=np.float64), np.asarray(y.vol_sampler["vol_a"], dtype=np.float64)
        if va.shape != vb.shape:
            d["bit_identical"] = False
            d["shape_differs"] = True
            return d
        mx["volume"] = max(mx["volume"], float(np.max(np.abs(va - vb))))
        eq["volume_bits"] &= bool(va.tobytes() == vb.tobytes())
        pa, pb = x.proposal, y.proposal
        mx["affine"] = max(mx["affine"], float(np.max(np.abs(np.asarray(pa.affine_A, dtype=np.float64) - np.asarray(pb.affine_A, dtype=np.float64)))))
        mx["translation_um"] = max(mx["translation_um"], float(np.max(np.abs(np.asarray(pa.trans_um, dtype=np.float64) - np.asarray(pb.trans_um, dtype=np.float64)))))
        fa, fb = np.asarray(pa.v_fit_ids, dtype=np.int64), np.asarray(pb.v_fit_ids, dtype=np.int64)
        eq["fit_ids"] &= bool(fa.shape == fb.shape and np.array_equal(fa, fb))
        eq["proposal_bits"] &= bool(_cat(np.asarray(pa.affine_A, dtype=np.float64), np.asarray(pa.trans_um, dtype=np.float64)) == _cat(np.asarray(pb.affine_A, dtype=np.float64), np.asarray(pb.trans_um, dtype=np.float64)))
        for ka in ("target_mask", "buffered_src_mask", "buffered_dst_mask"):
            eq["masks"] &= bool(np.array_equal(np.asarray(getattr(x, ka), dtype=bool), np.asarray(getattr(y, ka), dtype=bool)))
        for ka in ("surface_src_d0", "surface_dst_d0"):
            ia, ib = np.asarray(getattr(x, ka).intensities, dtype=np.float64), np.asarray(getattr(y, ka).intensities, dtype=np.float64)
            mx["intensity"] = max(mx["intensity"], float(np.max(np.abs(ia - ib))))
            eq["intensity_bits"] &= bool(ia.tobytes() == ib.tobytes())
        eq["class"] &= bool(x.realized_truth_class == y.realized_truth_class)
        if x.true_median_error_um is not None and y.true_median_error_um is not None:
            mx["claimed_error_um"] = max(mx["claimed_error_um"], abs(float(x.true_median_error_um) - float(y.true_median_error_um)))
        elif (x.true_median_error_um is None) != (y.true_median_error_um is None):
            eq["class"] = False
    d.update({f"max_abs_diff_{k}": v for k, v in mx.items()})
    d.update({f"equal_{k}": v for k, v in eq.items()})
    d["bit_identical"] = bool(all(eq.values()) and all(v == 0.0 for v in mx.values()))
    return d


# ----------------------------------------------------------------------------------------------------------------
# the independent measurement of the truth: registration of the source chart on the destination chart
# ----------------------------------------------------------------------------------------------------------------


def _rot(theta_deg: float) -> np.ndarray:
    t = math.radians(float(theta_deg))
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]], dtype=np.float64)


def register(o: Any, *, with_rotation: bool) -> dict[str, Any]:
    """Maximise the correlation of the source chart, over the target, with the destination chart read at

        T(uv) = trans + d + R(theta) . (A . uv)        (A, trans: the proposal;  d = 0, theta = 0 is the proposal itself)

    over a translation d (and a rotation theta about the chart centre when asked).  Returns the optimum, the
    correlation there and at the proposal, and the median over the target of |T(uv) - proposal(uv)|."""
    src, dst = o.surface_src_d0, o.surface_dst_d0
    m = np.asarray(o.target_mask, dtype=bool) & np.asarray(src.valid_mask, dtype=bool)
    uv = np.asarray(src.uv_coords_um, dtype=np.float64)[m]
    a = np.asarray(src.intensities, dtype=np.float64)[m]
    amat = np.asarray(o.proposal.affine_A, dtype=np.float64)
    tr = np.asarray(o.proposal.trans_um, dtype=np.float64)
    lin = uv @ amat.T
    img = np.asarray(dst.intensities, dtype=np.float64)
    h, w = img.shape
    az = a - a.mean()
    an = float(np.linalg.norm(az))
    state = {"outside": 0}

    def grid(theta: float, shifts: np.ndarray) -> np.ndarray:
        q = lin @ _rot(theta).T + tr
        pts = q[None, :, :] + shifts[:, None, :]
        rr, cc = dst.uv_to_rc(pts)
        state["outside"] += int(np.count_nonzero((rr < 0) | (rr > h - 1) | (cc < 0) | (cc > w - 1)))
        vals = ndi.map_coordinates(img, [rr.ravel(), cc.ravel()], order=1, mode="nearest").reshape(rr.shape)
        bz = vals - vals.mean(axis=1, keepdims=True)
        return (bz @ az) / (np.linalg.norm(bz, axis=1) * an + 1e-300)

    def shifts_about(c: np.ndarray, half: float, step: float) -> np.ndarray:
        g = np.arange(-half, half + 1e-9, step)
        gx, gy = np.meshgrid(g, g, indexing="xy")
        return np.stack([gx.ravel(), gy.ravel()], axis=-1) + c[None, :]

    c0 = float(grid(0.0, np.zeros((1, 2)))[0])
    thetas = np.arange(-REG["theta_max_deg"], REG["theta_max_deg"] + 1e-9, REG["theta_coarse_deg"]) if with_rotation else np.array([0.0])
    coarse = shifts_about(np.zeros(2), REG["max_shift_um"], REG["coarse_step_um"])
    best = (-2.0, 0.0, np.zeros(2))
    for th in thetas:
        cg = grid(float(th), coarse)
        i = int(np.argmax(cg))
        if cg[i] > best[0]:
            best = (float(cg[i]), float(th), coarse[i].copy())
    fine_thetas = (best[1] + np.arange(-REG["theta_fine_half_deg"], REG["theta_fine_half_deg"] + 1e-9, REG["theta_fine_deg"])) if with_rotation else np.array([0.0])
    fine = shifts_about(best[2], REG["fine_half_um"], REG["fine_step_um"])
    bestf = (-2.0, 0.0, np.zeros(2))
    for th in fine_thetas:
        cg = grid(float(th), fine)
        i = int(np.argmax(cg))
        if cg[i] > bestf[0]:
            bestf = (float(cg[i]), float(th), fine[i].copy())
    # one parabola per axis through the best fine point and its two neighbours
    d = bestf[2].copy()
    st = REG["fine_step_um"]
    for ax in (0, 1):
        e = np.zeros(2)
        e[ax] = st
        tri = grid(bestf[1], np.stack([d - e, d, d + e]))
        den = float(tri[0] - 2.0 * tri[1] + tri[2])
        if den < 0.0:
            d[ax] += float(np.clip(0.5 * (tri[0] - tri[2]) / den, -1.0, 1.0)) * st
    peak = float(grid(bestf[1], d[None, :])[0])
    disp = d[None, :] + lin @ (_rot(bestf[1]) - np.eye(2)).T
    med = float(np.median(np.linalg.norm(disp, axis=-1)))
    return {"reg_with_rotation": bool(with_rotation), "reg_dx_um": round(float(d[0]), 4), "reg_dy_um": round(float(d[1]), 4), "reg_shift_norm_um": round(float(np.hypot(d[0], d[1])), 4),
            "reg_theta_deg": round(float(bestf[1]), 3), "reg_corr_peak": round(peak, 5), "reg_corr_at_proposal": round(c0, 5), "reg_median_error_um": round(med, 4),
            "reg_class": "CORRECT" if med <= TOL_UM else "WRONG", "reg_at_search_edge": bool(max(abs(float(best[2][0])), abs(float(best[2][1]))) >= REG["max_shift_um"] - 1e-9),
            "reg_points_read_outside_the_chart": int(state["outside"]), "reg_n_points": int(a.size)}


# ----------------------------------------------------------------------------------------------------------------
# the checks on one observation
# ----------------------------------------------------------------------------------------------------------------


def touched(surface: Any, fit: np.ndarray) -> np.ndarray:
    """Pixels of a chart whose trilinear footprint holds a fit voxel with positive weight (the builder's own test)."""
    fp = surface.footprint
    return np.any(np.isin(fp.voxel_ids, fit) & (fp.voxel_ids >= 0) & (fp.weights > 0), axis=-1)


def surface_facts(sf: Any, pitch: float, n_vol: int, lattice_pos: str, expect_sp: float) -> dict[str, Any]:
    uv = np.asarray(sf.uv_coords_um, dtype=np.float64)
    n_side = int(round(2.0 * HALF_UM / float(expect_sp))) + 1
    mine = (np.arange(n_side, dtype=np.float64) - 0.5 * (n_side - 1)) * float(expect_sp)
    f: dict[str, Any] = {"n_side": int(uv.shape[0]), "n_side_ok": bool(uv.shape[:2] == (n_side, n_side)), "sample_pitch_um": float(sf.sample_pitch_um),
                         "sample_pitch_ok": bool(abs(float(sf.sample_pitch_um) - float(expect_sp)) < 1e-12)}
    if not f["n_side_ok"]:
        return f
    f["uv_max_dev_um"] = float(max(np.max(np.abs(uv[..., 0] - mine[None, :])), np.max(np.abs(uv[..., 1] - mine[:, None]))))
    rr, cc = sf.uv_to_rc(uv.reshape(-1, 2))
    ii, jj = np.meshgrid(np.arange(n_side), np.arange(n_side), indexing="ij")
    f["uv_to_rc_max_dev"] = float(max(np.max(np.abs(np.asarray(rr) - ii.ravel())), np.max(np.abs(np.asarray(cc) - jj.ravel()))))
    pos = np.asarray(sf.positions_um, dtype=np.float64)
    cx = 0.5 * (n_vol - 1) * float(pitch)
    f["xy_max_dev_um"] = float(max(np.max(np.abs(pos[..., 0] - cx - uv[..., 0])), np.max(np.abs(pos[..., 1] - cx - uv[..., 1]))))
    fx = pos[..., 0] / float(pitch)
    fy = pos[..., 1] / float(pitch)
    f["margin_to_volume_edge_vx"] = float(min(fx.min(), fy.min(), n_vol - 1 - fx.max(), n_vol - 1 - fy.max()))
    want = 0.0 if lattice_pos == "chart_samples_on_voxel_centres" else 0.5
    dev = np.abs((np.stack([fx, fy]) - want) - np.round(np.stack([fx, fy]) - want))
    f["phase_expected_vx"] = want
    f["phase_max_dev_vx"] = float(dev.max())
    f["phase_distinct_values"] = int(np.unique(np.round(np.mod(np.round(fx[0], 6), 1.0), 6)).size)
    r = np.hypot(uv[..., 0], uv[..., 1]) <= TARGET_R
    zrel = (pos[..., 2][r] - MID * float(pitch)) / float(pitch)
    f["z_rel_mid_vx_min"], f["z_rel_mid_vx_max"] = float(zrel.min()), float(zrel.max())
    f["valid_frac"] = float(np.mean(np.asarray(sf.valid_mask, dtype=bool)))
    return f


def check_observation(o: Any, v2b: Any, r10_5: Any, *, root: int, ns: int) -> dict[str, Any]:
    pitch = float(o.pitch_um)
    spb = float(o.sample_pitch_b_factor)
    rev = o.direction == "B_to_A"
    src, dst = o.surface_src_d0, o.surface_dst_d0
    tup = expected_tuple(v2b, root, ns, o.parent_idx, o.family, o.cell, pitch)
    shape = tuple(int(x) for x in o.vol_sampler["vol_shape_zyx"])
    n_vol = shape[1]
    exp_side = {8.640: {"chart_samples_on_voxel_centres": 176, "chart_samples_half_way_between_voxels": 177},
                9.362: {"chart_samples_on_voxel_centres": 164, "chart_samples_half_way_between_voxels": 163}}[pitch][o.lattice_position]
    sp_src = pitch * spb if rev else pitch
    sp_dst = pitch if rev else pitch * spb
    fs = surface_facts(src, pitch, n_vol, o.lattice_position, sp_src)
    fd = surface_facts(dst, pitch, n_vol, o.lattice_position, sp_dst)
    tgt = np.asarray(o.target_mask, dtype=bool)
    ma, mb = np.asarray(o.buffered_src_mask, dtype=bool), np.asarray(o.buffered_dst_mask, dtype=bool)
    uvs = np.asarray(src.uv_coords_um, dtype=np.float64)
    disk = (uvs[..., 0] ** 2 + uvs[..., 1] ** 2) <= TARGET_R ** 2
    fit = np.asarray(o.proposal.v_fit_ids, dtype=np.int64)
    v_emit = np.union1d(src.footprint.voxels_for_mask(ma), dst.footprint.voxels_for_mask(mb))
    v_re, ms, md = r10_5.trace_buffered_target_evaluation_voxels(src, dst, tgt, o.proposal)
    reg = register(o, with_rotation=int(o.cell) in REG["rotation_searched_for_cells"])
    amat = np.asarray(o.proposal.affine_A, dtype=np.float64)
    tr = np.asarray(o.proposal.trans_um, dtype=np.float64)
    row: dict[str, Any] = {
        "root_ns": int(root), "experiment_ns": int(ns), "parent_idx": int(o.parent_idx), "family": o.family, "cell": int(o.cell), "stratum": o.stratum, "pitch_um": pitch,
        "lattice_position": o.lattice_position, "noise_model": o.noise_model, "faint_corner": o.faint_corner, "geometry": o.geometry, "sample_pitch_b_factor": spb, "fold_z_amp_um": float(o.fold_z_amp_um),
        "direction": o.direction, "subcase_label": o.subcase_label, "intended_class": o.intended_class, "realized_truth_class": o.realized_truth_class,
        "true_median_error_um": o.true_median_error_um, "is_true_proposal": bool(o.is_true_proposal), "slope_um_per_vx": o.slope_um_per_vx, "tilt_direction": o.tilt_direction,
        "common_variance_share": o.common_variance_share, "entropy_tuple": json.dumps([int(x) for x in o.entropy_tuple]), "surrogate_seed": int(o.surrogate_seed), "volume_sha256_16": o.volume_sha256_16,
        "tuple_ok": bool([int(x) for x in o.entropy_tuple] == tup), "surrogate_seed_ok": bool(int(o.surrogate_seed) == expected_surrogate_seed(tup)),
        "volume_shape": "x".join(str(x) for x in shape), "volume_side_ok": bool(shape == (NZ, exp_side, exp_side)),
        # the reverse direction reads the SAME acquisition upside down (`vol[::-1]`); the digest the builder records is that of the acquisition
        "volume_sha_ok": bool(sha(np.ascontiguousarray(np.asarray(o.vol_sampler["vol_a"], dtype=np.float64)[::-1] if rev else np.asarray(o.vol_sampler["vol_a"], dtype=np.float64)).tobytes())[:16] == o.volume_sha256_16),
        "both_sides_of_the_sampler_are_one_volume": bool(o.vol_sampler["vol_a"] is o.vol_sampler["vol_b"] or np.array_equal(o.vol_sampler["vol_a"], o.vol_sampler["vol_b"])),
        "sampler_pitch_ok": bool(float(o.vol_sampler["pitch_um"]) == pitch),
        "target_is_the_disk": bool(np.array_equal(tgt, disk)), "n_target": int(np.count_nonzero(tgt)), "n_src_buffered": int(np.count_nonzero(ma)), "n_dst_buffered": int(np.count_nonzero(mb)),
        "target_inside_src_buffer": bool(np.all(ma[tgt])),
        "n_fit_voxels": int(fit.size), "fit_overlap_with_emitted_masks": int(np.intersect1d(fit, v_emit).size), "retraced_masks_equal_emitted": bool(np.array_equal(ms, ma) and np.array_equal(md, mb)),
        "fit_overlap_with_retraced_voxels": int(np.intersect1d(fit, v_re).size), "voxels_under_the_emitted_masks": int(v_emit.size),
        "src_buffered_px_touching_a_fit_voxel": int(np.count_nonzero(ma & touched(src, fit))) if fit.size else 0, "dst_buffered_px_touching_a_fit_voxel": int(np.count_nonzero(mb & touched(dst, fit))) if fit.size else 0,
        "prop_trans_u_um": round(float(tr[0]), 6), "prop_trans_v_um": round(float(tr[1]), 6), "prop_trans_norm_um": round(float(np.hypot(tr[0], tr[1])), 6),
        "prop_a00": round(float(amat[0, 0]), 8), "prop_a01": round(float(amat[0, 1]), 8), "prop_a10": round(float(amat[1, 0]), 8), "prop_a11": round(float(amat[1, 1]), 8),
        "prop_rotation_deg": round(math.degrees(math.atan2(float(amat[1, 0] - amat[0, 1]), float(amat[0, 0] + amat[1, 1]))), 4),
    }
    for pre, f in (("src_", fs), ("dst_", fd)):
        for k, v in f.items():
            row[pre + k] = v
    row.update(reg)
    ident = bool(np.array_equal(amat, np.eye(2)))
    row["prop_linear_part_is_identity"] = ident
    row["reg_total_u_um"] = round(float(tr[0]) + float(reg["reg_dx_um"]), 4) if ident else None
    row["reg_total_v_um"] = round(float(tr[1]) + float(reg["reg_dy_um"]), 4) if ident else None
    claimed = o.true_median_error_um
    row["reg_minus_claimed_um"] = None if claimed is None else round(float(reg["reg_median_error_um"]) - float(claimed), 4)
    row["reg_class_agrees"] = None if o.realized_truth_class not in ("CORRECT", "WRONG") else bool(reg["reg_class"] == o.realized_truth_class)
    return row


# ----------------------------------------------------------------------------------------------------------------
# workers
# ----------------------------------------------------------------------------------------------------------------


def block(task: tuple) -> dict[str, Any]:
    """One family block of one parent at one pitch.  `variant`:

    ref      built outside the accelerator block, python textures: every check, digests, and a second build in the
             same process compared bit for bit;
    digest   the same build, digests only (run in another process to compare);
    context  built INSIDE the accelerator block and compared, slot by slot, with the reference built beside it;
    texture  built outside the block with `texture_backend="auto"` and compared with the reference built beside it."""
    root, ns, parent, family, pitch, cells, variant, freeze_digest = task
    import gaal_probe_common as G  # noqa: E402  (frozen: the runtime rules)
    from vesuvius_lab import round10_5_registration as r10_5  # noqa: E402
    from vesuvius_lab import round10_11_v2_builder as v2b  # noqa: E402
    from vesuvius_lab import round10_registration_accel as accel  # noqa: E402

    G.assert_governed_runtime()
    prow = v2b.build_validation_schedule_v2_schedule_b()[int(parent)]
    assert int(prow["parent_idx"]) == int(parent)
    out: dict[str, Any] = {"task": [root, ns, parent, family, pitch, list(cells), variant], "rows": [], "slots": {}, "failures": []}

    def build(cell_id: int, *, texture_backend: str = "python") -> list[Any]:
        assert_allowed(root, ns, parent, family, cell_id, pitch, freeze_digest=freeze_digest)
        return v2b.materialize_v2_cell_observations(prow, family, int(cell_id), float(pitch), root_ns=int(root), experiment_ns=int(ns), texture_backend=texture_backend)

    for c in cells:
        slot: dict[str, Any] = {}
        t0 = time.perf_counter()
        try:
            obs = build(c)
        except Exception as exc:  # noqa: BLE001  (a build that raises is a finding, never hidden)
            out["failures"].append({"cell": int(c), "stage": "build", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
            continue
        slot["build_s"] = round(time.perf_counter() - t0, 3)
        slot["n_obs"] = len(obs)
        slot["digest"] = slot_digest(obs)
        if variant == "ref":
            t1 = time.perf_counter()
            for o in obs:
                out["rows"].append(check_observation(o, v2b, r10_5, root=int(root), ns=int(ns)))
            slot["checks_s"] = round(time.perf_counter() - t1, 3)
            again = build(c)
            slot["second_build_in_the_same_process"] = compare_builds(obs, again)
            del again
        elif variant == "context":
            with accel.enable_round10_fast_hotpaths(backend="auto") as resolved:
                inside = build(c)
            slot["resolved_backend"] = str(resolved)
            slot["inside_the_accelerator_block_vs_outside"] = compare_builds(obs, inside)
            del inside
        elif variant == "texture":
            other = build(c, texture_backend="auto")
            slot["texture_backend_auto_vs_python"] = compare_builds(obs, other)
            del other
        out["slots"][str(int(c))] = slot
        del obs
    return out


def key_of(task: tuple) -> str:
    root, ns, parent, family, pitch, _cells, variant, _fd = task
    return f"{variant}_{ns}_p{int(parent):02d}_{family[:2]}_{str(pitch).replace('.', 'p')}"


# ----------------------------------------------------------------------------------------------------------------
# part A: arithmetic
# ----------------------------------------------------------------------------------------------------------------


def part_a() -> dict[str, Any]:
    from vesuvius_lab import round10_10_registration as r10_10
    from vesuvius_lab import round10_11_candidate_arm as CA
    from vesuvius_lab import round10_11_v2_builder as v2b

    claims: list[dict[str, Any]] = []
    out: dict[str, Any] = {}

    # -- the schedule ------------------------------------------------------------------------------------------
    sched = v2b.build_validation_schedule_v2_schedule_b()
    names = [n for n, _ in v2b.NUISANCE_FACTORS_V2]
    paper_factors = (("lattice_position", ("chart_samples_on_voxel_centres", "chart_samples_half_way_between_voxels")), ("fold_sign", (1, -1)), ("local_rotation_sign", (1, -1)),
                     ("local_shear_sign", (1, -1)), ("noise_model", ("white", "correlated_gaussian_sigma_0p6_vx")), ("faint_corner", ("contrast_1p00_noise_0p40", "contrast_0p90_noise_0p55")))
    mine = [{"parent_idx": i, **{n: vals[lv] for (n, vals), lv in zip(paper_factors, levels)}} for i, levels in enumerate(itertools.product(*[range(2) for _ in paper_factors]))]
    same = len(sched) == 64 and all(all(r[n] == m[n] for n in names) and int(r["parent_idx"]) == m["parent_idx"] for r, m in zip(sched, mine))
    claims.append({"claim": "the schedule is the full 2^6 factorial of my paper design, parent index = position in the product of the six factors in their listed order", "ok": bool(same),
                   "n_parents": len(sched), "factors_in_order": names})
    codes = np.array([[(-1.0 if r[n] == vals[0] else 1.0) for n, vals in v2b.NUISANCE_FACTORS_V2] for r in sched])
    worst = {}
    for k in range(1, 7):
        worst[str(k)] = max(abs(float(np.mean(np.prod(codes[:, list(s)], axis=1)))) for s in itertools.combinations(range(6), k))
    claims.append({"claim": "every product of one to six factor columns has mean zero over the 64 parents (my own computation; the builder's audit checks orders one to three)", "ok": bool(all(v == 0.0 for v in worst.values())),
                   "largest_absolute_mean_by_order": worst})
    bal = v2b.audit_schedule_b_balance(sched)
    out["builder_balance_audit"] = bal
    fam_blocks_ok = all(list(r["family_blocks"]) == [F3, F4, F6, F5] for r in sched)
    claims.append({"claim": "every parent carries the four family blocks, in the order cellular, band-pass, faint, ribbed", "ok": bool(fam_blocks_ok)})

    # -- the audit parents and the Stage 3a parents as fractions -------------------------------------------------
    def frac_facts(parents: Sequence[int]) -> dict[str, Any]:
        sub = codes[list(parents)]
        res = {}
        for k in range(1, 5):
            res[str(k)] = max(abs(float(np.mean(np.prod(sub[:, list(s)], axis=1)))) for s in itertools.combinations(range(6), k))
        words = [[names[i] for i in s] for k in range(1, 7) for s in itertools.combinations(range(6), k) if abs(float(np.mean(np.prod(sub[:, list(s)], axis=1)))) == 1.0]
        return {"parents": list(parents), "largest_absolute_mean_of_a_product_by_order": res, "defining_words": words}

    out["audit_parents_as_a_fraction"] = frac_facts(AUDIT_PARENTS)
    claims.append({"claim": "the eight audit parents are balanced on every factor and on every pair of factors (each pair of levels occurs twice)",
                   "ok": bool(out["audit_parents_as_a_fraction"]["largest_absolute_mean_of_a_product_by_order"]["1"] == 0.0 and out["audit_parents_as_a_fraction"]["largest_absolute_mean_of_a_product_by_order"]["2"] == 0.0)})

    # -- seed tuples -------------------------------------------------------------------------------------------
    fam_index = {F3: 0, F4: 1, F6: 2, F5: 3}
    builder_index_ok = dict(v2b.FAMILY_INDEX_V2) == fam_index
    scene, parent_stream = set(), set()
    n_slots = 0
    for r in sched:
        for fam in r["family_blocks"]:
            parent_stream.add((int(r["parent_idx"]), 9000 + fam_index[fam]))
            for c in v2b.cells_for_family_v2(fam):
                for pi in range(2):
                    scene.add((int(r["parent_idx"]), 1000 * fam_index[fam] + 10 * int(c["cell"]) + pi))
                    n_slots += 1
    codes_scene = sorted({t[1] for t in scene})
    claims.append({"claim": "the seed tuples of the whole schedule are distinct: 64 x (4 parent-block streams + 148 scene streams) = 9,728, and no scene code reaches the parent-block codes 9000..9003",
                   "ok": bool(builder_index_ok and len(scene) == n_slots == 64 * 148 and len(parent_stream) == 256 and max(codes_scene) < 9000 and int(bal["unique_seed_tuples_verified"]) == 9728),
                   "scene_streams": len(scene), "parent_block_streams": len(parent_stream), "scene_code_range": [min(codes_scene), max(codes_scene)],
                   "builder_reports_unique_tuples": int(bal["unique_seed_tuples_verified"]), "family_index_matches_my_paper_design": bool(builder_index_ok)})
    lits = {"mine_under_the_audit_root": [*range(10696001, 10696013), *range(10696101, 10696122)], "mine_under_the_rehearsal_root": [10697001, 10697002, 10697003, 10697004], "weaver_tests": [NS_SMOKE]}
    claims.append({"claim": "the audit namespace of part C (10696122) and the Stage 3a namespace (10697005) are not among the namespaces used so far",
                   "ok": bool(NS_AUDIT not in sum(lits.values(), []) and 10697005 not in sum(lits.values(), [])), "namespaces_used_so_far": lits})

    # -- the reserved roots ------------------------------------------------------------------------------------
    real_ss = np.random.SeedSequence
    made: list[Any] = []

    class Spy(real_ss):  # records every SeedSequence made while the probes run
        def __init__(self, *a: Any, **k: Any) -> None:
            made.append(a[0] if a else k.get("entropy"))
            super().__init__(*a, **k)

    refused = []
    np.random.SeedSequence = Spy  # type: ignore[misc]
    try:
        for bad in RESERVED:
            for slot in range(4):
                vals = [ROOT_REHEARSAL, 1, 0, 0]
                vals[slot] = bad
                try:
                    v2b.spawn_v2_world_rngs(*vals)
                    refused.append({"root": bad, "slot": slot, "refused": False})
                except ValueError as exc:
                    refused.append({"root": bad, "slot": slot, "refused": "locked" in str(exc)})
            for kw in ({"root_ns": bad, "experiment_ns": 1}, {"root_ns": ROOT_REHEARSAL, "experiment_ns": bad}):
                try:
                    v2b.materialize_v2_cell_observations(sched[0], F4, 0, 8.640, **kw)
                    refused.append({"root": bad, "call": "materialize", "refused": False, **{k: v for k, v in kw.items()}})
                except ValueError as exc:
                    refused.append({"root": bad, "call": "materialize", "refused": "locked" in str(exc), **{k: v for k, v in kw.items()}})
    finally:
        np.random.SeedSequence = real_ss  # type: ignore[misc]
    claims.append({"claim": "both reserved roots are refused in each of the four slots of a tuple and by the materialiser, and no SeedSequence was made while they were probed",
                   "ok": bool(all(r["refused"] is True for r in refused) and len(made) == 0), "probes": len(refused), "seed_sequences_made_during_the_probes": len(made)})
    unlock_both = True
    try:
        v2b.refuse_reserved_validation_roots(RESERVED[0], RESERVED[1], allow_reserved_validation_root=True)  # the guard only: nothing is instantiated
    except ValueError:
        unlock_both = False
    out["edge_case_one_flag_unlocks_both_reserved_roots"] = {
        "observed": bool(unlock_both),
        "reading": ("`allow_reserved_validation_root=True` lifts the guard for 1070000 AND 1080000 at once.  The one-shot validation draw needs only the first; "
                    "a flag that named the root it unlocks would keep the second one locked during that run.  Checked on the guard function alone: no reserved root was instantiated."),
    }

    # -- exact-pitch charts and the lattice phase ----------------------------------------------------------------
    charts = []
    ok_ch = True
    for pitch, n_expected in ((8.640, 158), (9.362, 146)):
        for fac in (1.00, UNEQUAL):
            sp = pitch * fac
            co = v2b.exact_pitch_coords(HALF_UM, sp)
            n_side = int(round(2.0 * HALF_UM / sp)) + 1
            mine_c = (np.arange(n_side) - 0.5 * (n_side - 1)) * sp
            rec = {"pitch_um": pitch, "chart_factor": fac, "sample_pitch_um": sp, "n_side": int(co.size), "half_width_um": float(co[-1]), "largest_step_error_um": float(np.max(np.abs(np.diff(co) - sp))),
                   "equals_my_layout": bool(co.shape == mine_c.shape and np.array_equal(co, mine_c)), "symmetric": bool(np.array_equal(co, -co[::-1])),
                   "distance_of_1360_over_pitch_from_a_rounding_tie": float(abs((2.0 * HALF_UM / sp) % 1.0 - 0.5))}
            ok_ch &= rec["equals_my_layout"] and rec["symmetric"] and rec["largest_step_error_um"] < 1e-11 and (fac != 1.00 or rec["n_side"] == n_expected)
            for pos, side in v2b.VOLUME_SIDE_V2[pitch].items():
                cx = 0.5 * (side - 1) * pitch
                fx = (cx + co) / pitch
                want = 0.0 if pos == "chart_samples_on_voxel_centres" else 0.5
                dev = float(np.max(np.abs((fx - want) - np.round(fx - want))))
                rec[f"{pos}|side"] = int(side)
                rec[f"{pos}|margin_to_volume_edge_vx"] = float(min(fx.min(), side - 1 - fx.max()))
                rec[f"{pos}|phase_max_dev_vx"] = dev if fac == 1.00 else None
                rec[f"{pos}|distinct_phases"] = int(np.unique(np.round(np.mod(np.round(fx, 6), 1.0), 6)).size)
                if fac == 1.00:
                    ok_ch &= dev < 1e-9
                ok_ch &= rec[f"{pos}|margin_to_volume_edge_vx"] > 0.0
            charts.append(rec)
    out["charts"] = charts
    sides_ok = {float(k): dict(v) for k, v in v2b.VOLUME_SIDE_V2.items()} == {8.640: {"chart_samples_on_voxel_centres": 176, "chart_samples_half_way_between_voxels": 177},
                                                                               9.362: {"chart_samples_on_voxel_centres": 164, "chart_samples_half_way_between_voxels": 163}}
    claims.append({"claim": "charts are laid out at exact pitch as in my paper design (158 and 146 samples at the voxel pitch), and a chart sampled at the voxel pitch sits exactly on voxel centres or exactly half way, by the volume side",
                   "ok": bool(ok_ch and sides_ok)})

    # -- constants against Note 012 and my paper design ----------------------------------------------------------
    cells = {int(c["cell"]): c for c in v2b.CELLS_V2}
    obs_paper = {0: 2, 1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 6, 10: 2, 11: 2, 12: 2, 13: 4, 14: 48, 15: 4, 16: 16, 17: 12, 18: 6, 19: 16}
    geo_paper = {0: ("separated_dz2p50", 1.00, 0), 1: ("separated_dz2p50", 1.00, 0), 2: ("tilted_partial_overlap", UNEQUAL, 0), 3: ("tilted_partial_overlap", UNEQUAL, 0), 4: ("asymmetric_pinch_fold", 1.00, 1),
                 5: ("asymmetric_pinch_fold", 1.00, -1), 6: ("separated_dz2p50", 1.00, 0), 7: ("separated_dz2p50", 1.00, 0), 8: ("separated_dz2p50", 1.00, 0), 9: ("separated_dz2p50", 1.00, 0),
                 10: ("tilted_partial_overlap", UNEQUAL, 0), 11: ("asymmetric_pinch_fold", 1.00, 1), 12: ("separated_dz2p50", 1.00, 0), 13: ("asymmetric_pinch_fold", 1.00, 1), 14: ("separated_dz2p50", UNEQUAL, 0),
                 15: ("separated_dz2p50", 1.00, 0), 16: ("separated_dz2p50", UNEQUAL, 0), 17: ("separated_dz2p50", 1.00, 0), 18: ("separated_dz2p50", 1.00, 0), 19: ("separated_dz2p50", UNEQUAL, 0)}
    consts = {
        "cells_0_to_19_present": sorted(cells) == list(range(20)),
        "observations_per_pitch_as_in_my_paper_design_plus_cell_19": {c: int(cells[c]["obs_per_pitch"]) for c in cells} == obs_paper,
        "geometry_chart_factor_and_fold_as_in_my_paper_design": all((cells[c]["geometry"], float(cells[c]["spb"]), int(cells[c]["fold"])) == geo_paper[c] for c in cells),
        "cell_2_at_12_um (P1)": float(cells[2]["jump_um"]) == 12.0,
        "cells_0_3_4_5_6_7_at_15_34_15_34_23_27_um": [float(cells[c]["jump_um"]) for c in (0, 3, 4, 5, 6, 7)] == [15.0, 34.0, 15.0, 34.0, 23.0, 27.0],
        "cell_19_mild_tilt_slopes_0p5_and_1 (P2)": tuple(v2b.TILT_MILD_SLOPES_V2) == (0.5, 1.0) and cells[19]["stratum"] == "DIAGNOSTIC_MILD_TILT_REAL_SHIFT",
        "cell_16_slopes_2_and_3": tuple(v2b.TILT_SEVERE_SLOPES_V2) == (2.0, 3.0),
        "cell_14_slopes_and_shares": tuple(v2b.OBLIQUE_SLOPES_V2) == (0.5, 1.0, 2.0, 3.0) and tuple(s[0] for s in v2b.OBLIQUE_SHARES_V2) == (0.8, 0.5),
        "cell_17_ribbed_only_cell_18_faint_only": tuple(cells[17]["families"]) == (F5,) and tuple(cells[18]["families"]) == (F6,) and all("families" not in cells[c] for c in cells if c not in (17, 18)),
        "tolerance_25_um": float(v2b.TOL_UM_V2) == 25.0,
        "floors_0p25_0p15_0p60": (v2b.YIELD_FLOOR_V2, v2b.CORR_SUBFLOOR_V2, v2b.REALIZATION_FLOOR_V2) == (0.25, 0.15, 0.60),
        "cell_15_floors_0p20_0p25_0p45": (v2b.CELL15_PITCH_FLOOR_V2, v2b.CELL15_POOLED_FLOOR_V2, v2b.CELL15_RETENTION_FLOOR_V2) == (0.20, 0.25, 0.45),
        "positive_families_cellular_bandpass_faint": tuple(v2b.POSITIVE_FAMILIES_V2) == (F3, F4, F6),
        "faint_corners_1p00_0p40_and_0p90_0p55": dict(v2b.FAINT_CORNER_PARAMS_V2) == {"contrast_1p00_noise_0p40": (1.00, 0.40), "contrast_0p90_noise_0p55": (0.90, 0.55)},
        "weak_texture_0p28_under_1p00": tuple(v2b.WEAK_TEXTURE_PARAMS_V2) == (0.28, 1.00),
        "ribbed_period_60_um": float(v2b.RIBBED_PERIOD_UM_V2) == 60.0,
        "pitches_half_width_chart_factor_target_radius": (tuple(v2b.PITCHES_UM_V2), v2b.HALF_UM_V2, v2b.UNEQUAL_SPB_V2, v2b.TARGET_RADIUS_UM_V2) == ((8.640, 9.362), 680.0, 1.08, 95.0),
        "depth_24_voxels_mid_plane_11p5": (v2b.NZ_V2, v2b.MID_PLANE_V2) == (24, 11.5),
        "lag_ratio_limit_0p25_and_gate_1p00_voxel": (float(CA.X13C_RATIO_LIMIT), float(CA.GATE_VOXELS_V1011)) == (0.25, 1.00),
    }
    per_family = {f["family"]: 2 * sum(int(c["obs_per_pitch"]) for c in v2b.cells_for_family_v2(f["family"])) for f in v2b.FAMILIES_V2}
    out["directed_observations"] = {"per_family_block_both_pitches": per_family, "per_parent": sum(per_family.values()), "whole_schedule": 64 * sum(per_family.values()), "sixteen_parents": 16 * sum(per_family.values())}
    claims.append({"claim": "the builder's constants are those of Note 012 (P1, P2, the floors) and of my paper design (cells, geometries, observation counts, families, corners)", "ok": bool(all(consts.values())), "checks": consts})
    out["recorded"] = {"n_null_frozen_round10_10": int(r10_10.FROZEN_N_NULL_10_10), "n_null_reduced_stencil": int(CA.N_NULL_REDUCED_V1011), "noise_modes": list(CA.NOISE_MODES)}
    out["claims"] = claims
    return out


# ----------------------------------------------------------------------------------------------------------------
# part D: the scorer on rows written by hand
# ----------------------------------------------------------------------------------------------------------------


def part_d() -> dict[str, Any]:
    from vesuvius_lab import round10_11_candidate_arm as CA
    from vesuvius_lab import round10_11_v2_builder as v2b

    white, corr = "white", "correlated_gaussian_sigma_0p6_vx"
    unavail = CA.REASON_LAGC_UNAVAILABLE_V1011

    def row(parent: int = 0, family: str = F4, cell: int = 0, pitch: float = 8.640, noise: str = white, cls: str = "CORRECT", verdict: str = "ABSTAIN", *, true_prop: bool = True, nx: str = "ABSTAIN",
            one: Optional[str] = None, x11g: str = "ABSTAIN", reason: str = "", slope: Any = None, tilt: Any = None) -> dict[str, Any]:
        return {"parent_idx": parent, "family": family, "cell": cell, "pitch_um": pitch, "noise_model": noise, "realized_truth_class": cls, "is_true_proposal": true_prop, "slope_um_per_vx": slope,
                "tilt_direction": tilt, "x13c_verdict": verdict, "exp1010_psdfb_verdict": nx, "x13c_oneratio_verdict": verdict if one is None else one, "x11g_verdict": x11g, "x13c_reason": reason}

    S = v2b.score_v2_schedule_stop_rules
    tests: list[dict[str, Any]] = []

    def t(name: str, ok: bool, **kw: Any) -> None:
        tests.append({"test": name, "ok": bool(ok), **kw})

    # S1: the truth table of a false decision
    table = [("SUPPORT", "CORRECT", False), ("SUPPORT", "WRONG", True), ("SUPPORT", "NO_CORRESPONDENCE", True), ("SUPPORT", "UNOBSERVABLE_NO_LANDMARKS", True), ("CONTRADICT", "CORRECT", True),
             ("CONTRADICT", "WRONG", False), ("CONTRADICT", "NO_CORRESPONDENCE", False), ("ABSTAIN", "CORRECT", False), ("ABSTAIN", "WRONG", False), ("ABSTAIN", "NO_CORRESPONDENCE", False)]
    got = []
    for i, (v, c, want) in enumerate(table):
        s = S([row(parent=i, cell=1, cls=c, verdict=v)])["S1_safety"]
        got.append({"verdict": v, "class": c, "false": bool(s["false_decision_rows"] == 1), "expected": want, "met": s["met"], "vetoes_without_correspondence": s["vetoes_on_no_correspondence_tabulated"]})
    t("S1: a SUPPORT of anything but a realised CORRECT proposal and a veto of a realised CORRECT proposal are false; a veto without correspondence is tabulated, not false; an abstention is never false",
      all(g["false"] == g["expected"] and g["met"] == (not g["expected"]) for g in got) and got[6]["vetoes_without_correspondence"] == 1, table=got)
    s = S([row(parent=3, cell=14, family=F5, cls="NO_CORRESPONDENCE", verdict="SUPPORT"), row(parent=3, cell=17, family=F5, cls="WRONG", verdict="SUPPORT"), row(parent=5, cell=18, family=F6, cls="CORRECT", verdict="CONTRADICT"),
           row(parent=6)])["S1_safety"]
    t("S1 counts parents, over every family (the ribbed one included), every cell and both kinds of false decision", s["parents_with_false_decision"] == 2 and s["false_parent_ids"] == [3, 5] and s["false_support_rows"] == 2 and s["false_veto_rows"] == 1 and not s["met"],
      got={k: s[k] for k in ("false_decision_rows", "false_support_rows", "false_veto_rows", "parents_with_false_decision", "false_parent_ids", "met")})

    # S2: the floor of 0.25 per pitch on cells 0 + 2 (SUPPORT, realised CORRECT) and on cell 3 (veto, realised WRONG), positive families only
    def s2_rows(k_sup: int, n_sup: int, k_vet: int, n_vet: int, *, noise: str = white, fam: str = F4, pitches: Sequence[float] = (8.640, 9.362)) -> list[dict[str, Any]]:
        rows = []
        for p in pitches:
            for i in range(n_sup):
                rows.append(row(parent=i, family=fam, cell=(0, 2)[i % 2], pitch=p, noise=noise, cls="CORRECT", verdict="SUPPORT" if i < k_sup else "ABSTAIN"))
            for i in range(n_vet):
                rows.append(row(parent=i, family=fam, cell=3, pitch=p, noise=noise, cls="WRONG", verdict="CONTRADICT" if i < k_vet else "ABSTAIN"))
        return rows

    a, b = S(s2_rows(1, 4, 1, 4))["S2_yield"], S(s2_rows(24, 100, 25, 100))["S2_yield"]
    t("S2: exactly 0.25 meets the primary floor, 0.24 does not", a["primary_met"] and not b["primary_met"], at_0p25=a["by_pitch"], at_0p24_support=b["by_pitch"])
    a = S(s2_rows(4, 4, 4, 4) + [row(parent=9, family=F4, cell=0, cls="WRONG"), row(parent=9, family=F4, cell=3, cls="CORRECT"), row(parent=9, family=F4, cell=0, pitch=9.362, cls="WRONG")])["S2_yield"]
    t("S2: an observation that does not realise its intended class leaves the denominators", a["by_pitch"]["8.64"]["cells0and2_support"][:2] == [4, 4] and a["by_pitch"]["8.64"]["cell3_veto"][:2] == [4, 4], got=a["by_pitch"])
    a = S(s2_rows(0, 4, 0, 4, fam=F5) + s2_rows(4, 4, 4, 4))["S2_yield"]
    t("S2: rows of the ribbed family are outside the floor", a["primary_met"] and a["by_pitch"]["8.64"]["cells0and2_support"][:2] == [4, 4], got=a["by_pitch"])
    a = S(s2_rows(4, 4, 4, 4, pitches=(8.640,)))["S2_yield"]
    t("S2: a pitch with no realised row misses the floor (it is not passed for want of rows)", not a["primary_met"], got=a["by_pitch"])
    a = S(s2_rows(4, 4, 4, 4) + s2_rows(3, 20, 3, 20, noise=corr))["S2_yield"]
    b = S(s2_rows(4, 4, 4, 4) + s2_rows(2, 20, 3, 20, noise=corr))["S2_yield"]
    t("S2: the correlated-noise sub-floor is 0.15 on cells 0 + 2 and on cell 3, at each pitch; 3 of 20 meets it, 2 of 20 does not", a["correlated_subfloor_met"] and not b["correlated_subfloor_met"] and b["primary_met"] and not b["met"],
      at_3_of_20=a["by_pitch"]["8.64"], at_2_of_20=b["by_pitch"]["8.64"])
    a = S(s2_rows(4, 4, 4, 4))["S2_yield"]
    t("EDGE CASE: with no correlated-noise row at all the sub-floor reads as met (a subset of the schedule without correlated-noise parents would pass it for want of rows)", a["correlated_subfloor_met"] is True,
      got=a["by_pitch"]["8.64"], edge_case=True)
    white_only = {k: v for k, v in S(s2_rows(4, 4, 4, 4))["S2_yield"]["by_pitch"]["8.64"].items()}
    t("GAP: the scorer returns the pooled and the correlated-noise fractions; it has no white-noise line, no per-cell line (0 and 2 apart), no per-family line and no line per faint corner (Note 012 Decisions 22, 23, 27 ask for them beside the gates)",
      sorted(white_only) == ["cell3_veto", "cells0and2_support", "correlated_cell3_veto", "correlated_cells0and2_support"], keys_per_pitch=sorted(white_only), edge_case=True)

    # S2b: realisation floor 0.60 per core cell and pitch
    def real_rows(cell: int, intend: str, k: int, n: int, pitch: float) -> list[dict[str, Any]]:
        other = "WRONG" if intend == "CORRECT" else "CORRECT"
        return [row(parent=i, cell=cell, pitch=pitch, cls=intend if i < k else other) for i in range(n)]

    base = [r for c, it in ((0, "CORRECT"), (2, "CORRECT"), (3, "WRONG")) for p in (8.640, 9.362) for r in real_rows(c, it, 5, 5, p)]
    a = S(base)["S2b_realisation"]
    low = [r for r in base if not (r["cell"] == 2 and r["pitch_um"] == 9.362)] + real_rows(2, "CORRECT", 59, 100, 9.362)
    edge = [r for r in base if not (r["cell"] == 2 and r["pitch_um"] == 9.362)] + real_rows(2, "CORRECT", 3, 5, 9.362)
    b, c = S(low)["S2b_realisation"], S(edge)["S2b_realisation"]
    t("S2b: read per core cell and pitch; 0.60 meets it, 0.59 at one cell and pitch misses it", a["met"] and not b["met"] and c["met"], at_0p59=b["by_cell_and_pitch"]["cell2|pitch_9.362"], at_0p60=c["by_cell_and_pitch"]["cell2|pitch_9.362"])

    # S2c: cell 15, true-proposal rows that realise CORRECT, positive families pooled
    def c15(k: int, n: int, pitch: float, *, nx_k: int = 0, fam: str = F4, true_prop: Any = True, cls: str = "CORRECT", nx_on_other_rows: bool = False) -> list[dict[str, Any]]:
        rows = []
        for i in range(n):
            if nx_on_other_rows:
                nx = "SUPPORT" if (n - 1 - i) < nx_k else "ABSTAIN"
            else:
                nx = "SUPPORT" if i < nx_k else "ABSTAIN"
            rows.append(row(parent=i, family=fam, cell=15, pitch=pitch, cls=cls, verdict="SUPPORT" if i < k else "ABSTAIN", true_prop=true_prop, nx=nx))
        return rows

    a = S(c15(2, 10, 8.640) + c15(3, 10, 9.362))["S2c_cell_15"]
    b = S(c15(1, 10, 8.640) + c15(9, 10, 9.362))["S2c_cell_15"]
    c = S(c15(2, 10, 8.640) + c15(2, 10, 9.362))["S2c_cell_15"]
    t("S2c absolute clause: 0.20 at each pitch AND 0.25 pooled (2/10 and 3/10 pass; 1/10 and 9/10 fail on the pitch; 2/10 and 2/10 fail on the pool)", a["clause_absolute_met"] and not b["clause_absolute_met"] and not c["clause_absolute_met"],
      pass_case=a["pooled_support"], pitch_fail=b["by_pitch_support"], pool_fail=c["pooled_support"])
    a = S(c15(9, 20, 8.640, nx_k=20) + c15(0, 20, 9.362))["S2c_cell_15"]
    b = S(c15(8, 20, 8.640, nx_k=20) + c15(0, 20, 9.362))["S2c_cell_15"]
    t("S2c retention clause: candidate SUPPORTs / SUPPORTs of exp1010 under NX with the fallback, at least 0.45 (9 of 20 passes, 8 of 20 does not); it saves a miss of the absolute clause", a["clause_retention_met"] and a["met"]
      and not a["clause_absolute_met"] and not b["clause_retention_met"] and not b["met"], at_9_of_20=a["retention_vs_nx_exp1010"], at_8_of_20=b["retention_vs_nx_exp1010"])
    a = S(c15(5, 20, 8.640, nx_k=10, nx_on_other_rows=True) + c15(0, 20, 9.362))["S2c_cell_15"]
    t("EDGE CASE: the retention is a ratio of two counts, not a fraction of the reference's SUPPORTs that the candidate keeps: 5 candidate SUPPORTs on rows where the reference has none, against 10 reference SUPPORTs elsewhere, read as 0.5 retained",
      a["retention_vs_nx_exp1010"] == 0.5 and a["clause_retention_met"], got=a["retention_vs_nx_exp1010"], edge_case=True)
    a = S(c15(0, 10, 8.640, true_prop=False) + c15(0, 10, 9.362, cls="WRONG") + c15(0, 10, 8.640, fam=F5))["S2c_cell_15"]
    t("S2c reads only true-proposal rows that realise CORRECT in the positive families; EDGE CASE: with no such row it reads as met", a["rows_true_proposal_realized_correct"] == 0 and a["met"] is True, got=a, edge_case=True)
    a = S(c15(0, 10, 8.640) + c15(0, 10, 9.362))["S2c_cell_15"]
    t("S2c: with no SUPPORT of the reference the retention is undefined and the clause is not met", a["retention_vs_nx_exp1010"] is None and not a["clause_retention_met"] and not a["met"])
    a = S([dict(r, is_true_proposal="False") for r in c15(0, 10, 8.640, true_prop=False)] + c15(5, 10, 9.362))["S2c_cell_15"]
    t("EDGE CASE: a row table read back from CSV carries `is_true_proposal` as text, and the text 'False' counts as true (cell 15 is unharmed only because its other proposal realises WRONG)",
      a["rows_true_proposal_realized_correct"] == 20, got=a["rows_true_proposal_realized_correct"], edge_case=True)

    # the cell 19 curve
    c19 = [row(parent=i, cell=19, cls="CORRECT", verdict="SUPPORT" if i % 2 == 0 else "ABSTAIN", slope=sl, tilt=td) for i in range(4) for sl in (0.5, 1.0) for td in ("along", "across")]
    a = S(c19)["cell19_mild_tilt_diagnostic_curve"]
    b = S([dict(r, slope_um_per_vx=str(r["slope_um_per_vx"])) for r in c19])["cell19_mild_tilt_diagnostic_curve"]
    t("cell 19 curve: SUPPORT by slope and direction over the rows that realise CORRECT", all(v == [2, 4, 0.5] for v in a.values()) and sorted(a) == ["s0.5|across", "s0.5|along", "s1|across", "s1|along"], got=a)
    t("EDGE CASE: with the slope read back from CSV as text the curve comes back empty, without an error", all(v[1] == 0 for v in b.values()), got=b, edge_case=True)
    a = S([row(parent=0, family=F5, cell=19, cls="CORRECT", verdict="SUPPORT", slope=0.5, tilt="along"), row(parent=1, family=F4, cell=19, cls="CORRECT", verdict="ABSTAIN", slope=0.5, tilt="along")])["cell19_mild_tilt_diagnostic_curve"]
    t("NOTE: the cell 19 curve pools all four families, the ribbed one included", a["s0.5|along"] == [1, 2, 0.5], got=a["s0.5|along"], edge_case=True)

    # the shadow
    sh = [row(parent=0, cls="CORRECT", verdict="ABSTAIN", one="SUPPORT", x11g="SUPPORT", reason=unavail), row(parent=1, cls="CORRECT", verdict="ABSTAIN", one="ABSTAIN", x11g="SUPPORT", reason=unavail),
          row(parent=2, cls="WRONG", verdict="ABSTAIN", one="ABSTAIN", x11g="SUPPORT", reason=unavail), row(parent=3, cls="CORRECT", verdict="ABSTAIN", one="ABSTAIN", x11g="SUPPORT", reason="OTHER")]
    a = S(sh)["shadow_x13c_oneratio"]
    t("shadow bar: recovery is read on rows where x11g decided without a false decision and x13c abstained for want of a second ratio; 1 of 2 recovered meets 0.50", a["x13c_unavailable_lost_correct_rows"] == 2
      and a["recovered_by_oneratio"] == 1 and a["preregistered_shadow_bar_met"], got=a)
    a = S(sh + [row(parent=4, cell=1, cls="NO_CORRESPONDENCE", verdict="ABSTAIN", one="CONTRADICT", x11g="CONTRADICT", reason=unavail)])["shadow_x13c_oneratio"]
    t("NOTE: a veto by x11g on a row without correspondence counts among the 'correct decisions lost' (it is not a false decision), so recovering it raises the recovery fraction", a["x13c_unavailable_lost_correct_rows"] == 3
      and a["recovered_by_oneratio"] == 2, got=a, edge_case=True)
    a = S(sh + [row(parent=5, cls="WRONG", verdict="ABSTAIN", one="SUPPORT", x11g="SUPPORT", reason=unavail)])["shadow_x13c_oneratio"]
    t("shadow bar: one false decision of the shadow fails it", a["false_decision_rows"] == 1 and not a["preregistered_shadow_bar_met"], got=a)
    a = S([row()])
    t("EDGE CASE: with no lost row the shadow bar reads as met; the shadow is outside `all_stop_rules_met`", a["shadow_x13c_oneratio"]["preregistered_shadow_bar_met"] is True and "shadow" not in "".join(k for k in a if k == "all_stop_rules_met"),
      got=a["shadow_x13c_oneratio"], edge_case=True)

    full = s2_rows(4, 4, 4, 4) + s2_rows(4, 4, 4, 4, noise=corr) + c15(5, 10, 8.640) + c15(5, 10, 9.362)
    a, b = S(full), S(full + [row(parent=40, cell=1, cls="NO_CORRESPONDENCE", verdict="SUPPORT")])
    t("`all_stop_rules_met` is S1 and S2 and S2b and S2c", a["all_stop_rules_met"] and not b["all_stop_rules_met"] and b["S2_yield"]["met"] and not b["S1_safety"]["met"],
      keys=sorted(a))
    t("NOTE: the module text names a rule `S4` (safety-only strata and the cell 19 curve); the result has no such key: the safety-only strata are inside S1 and the curve is its own entry", "S4" not in " ".join(a), edge_case=True)

    # rounding: a fraction is rounded to four places before it is compared with a floor
    first_flip: dict[str, Any] = {}
    for floor in (0.15, 0.20, 0.25, 0.45, 0.60):
        for n in range(1, 8001):
            hit = [k for k in (int(math.floor(floor * n)) - 1, int(math.floor(floor * n)), int(math.ceil(floor * n))) if 0 <= k <= n and (k / n < floor) != (round(k / n, 4) < floor)]
            if hit:
                first_flip[str(floor)] = {"rows": n, "count": hit[0], "fraction": hit[0] / n, "rounded": round(hit[0] / n, 4)}
                break
    # the largest denominators the whole schedule can give: 768 (cells 0 + 2 at one pitch; cell 15 pooled), 384 (cell 3, one core cell, cell 15 at one pitch, the correlated half of cells 0 + 2)
    t("fractions are rounded to four places BEFORE they are compared with a floor; the smallest table on which that rounding lifts a fraction over a floor has more than 768 rows, the largest denominator the schedule can give",
      len(first_flip) == 5 and all(v["rows"] > 768 for v in first_flip.values()), smallest_table_with_a_flip_by_floor=first_flip)

    # the frozen Run F table: can the candidate SUPPORT where exp1010 under NX with the fallback does not?
    with (N11 / "n11_x13c_confirmation_rows.csv").open(newline="", encoding="utf-8") as fh:
        rf = list(csv.DictReader(fh))
    sup = [r for r in rf if r["x13c_verdict"] == "SUPPORT"]
    off = [r for r in sup if r["exp1010_psdfb_verdict"] != "SUPPORT"]
    dec = [r for r in rf if r["x13c_verdict"] in ("SUPPORT", "CONTRADICT")]
    moved = [r for r in dec if r["x13c_verdict"] != r["exp1010_psdfb_verdict"]]
    frozen = {"rows": len(rf), "x13c_supports": len(sup), "of_them_without_a_support_of_exp1010_psdfb": len(off), "x13c_decisions": len(dec), "of_them_differing_from_exp1010_psdfb": len(moved),
              "what_they_are": dict(Counter(f"{r['exp1010_psdfb_verdict']} -> {r['x13c_verdict']}" for r in moved))}
    t("on the frozen Run F table every SUPPORT of x13c is a SUPPORT of exp1010 under NX with the fallback, so there the ratio and the fraction retained are the same number", len(off) == 0, frozen_run_f=frozen)
    return {"tests": tests, "n_tests": len(tests), "n_ok": sum(1 for x in tests if x["ok"]), "edge_cases_and_notes": [x["test"] for x in tests if x.get("edge_case")]}


# ----------------------------------------------------------------------------------------------------------------
# reading the rows of parts B and C
# ----------------------------------------------------------------------------------------------------------------


def summarise(rows: list[dict[str, Any]], results: dict[str, Any], *, label: str) -> dict[str, Any]:
    from vesuvius_lab import round10_11_v2_builder as v2b

    claims: list[dict[str, Any]] = []
    out: dict[str, Any] = {"rows": len(rows)}
    cells = {int(c["cell"]): c for c in v2b.CELLS_V2}
    failures = [dict(f, block=k) for k, r in results.items() for f in r["failures"]]
    out["builds_that_raised"] = failures
    claims.append({"claim": f"{label}: no slot raised while it was built", "ok": len(failures) == 0, "n": len(failures)})

    by_slot = Counter((r["parent_idx"], r["family"], r["cell"], r["pitch_um"]) for r in rows)
    bad_counts = {str(k): v for k, v in by_slot.items() if v != int(cells[k[2]]["obs_per_pitch"])}
    claims.append({"claim": f"{label}: every slot holds the planned number of directed observations, half in each direction", "ok": len(bad_counts) == 0
                   and all(Counter(r["direction"] for r in rows if (r["parent_idx"], r["family"], r["cell"], r["pitch_um"]) == k)["A_to_B"] * 2 == v for k, v in by_slot.items()), "slots": len(by_slot), "slots_off": bad_counts})
    claims.append({"claim": f"{label}: every entropy tuple is [root, namespace, parent, 1000 x family + 10 x cell + pitch] and every surrogate seed is the one that tuple gives", "ok": all(r["tuple_ok"] and r["surrogate_seed_ok"] for r in rows)})
    seeds = defaultdict(set)
    for r in rows:
        seeds[(r["parent_idx"], r["family"], r["cell"], r["pitch_um"])].add(r["surrogate_seed"])
    claims.append({"claim": f"{label}: the surrogate seed is one per slot and differs between slots", "ok": all(len(v) == 1 for v in seeds.values()) and len({next(iter(v)) for v in seeds.values()}) == len(seeds), "slots": len(seeds)})
    claims.append({"claim": f"{label}: the volume has 24 planes and the side that the pitch and the lattice position call for; its digest is the digest of the volume the sampler holds", "ok": all(r["volume_side_ok"] and r["volume_sha_ok"] and r["sampler_pitch_ok"] and r["both_sides_of_the_sampler_are_one_volume"] for r in rows)})

    chart_ok = all(r[p + "n_side_ok"] and r[p + "sample_pitch_ok"] and r[p + "uv_max_dev_um"] < 1e-9 and r[p + "uv_to_rc_max_dev"] < 1e-9 and r[p + "xy_max_dev_um"] < 1e-9 and r[p + "margin_to_volume_edge_vx"] > 0.0
                   for r in rows for p in ("src_", "dst_"))
    worst = {k: max(float(r[p + k]) for r in rows for p in ("src_", "dst_")) for k in ("uv_max_dev_um", "uv_to_rc_max_dev", "xy_max_dev_um")}
    claims.append({"claim": f"{label}: both charts of every observation are at exact pitch (the source at the voxel pitch forward and at 1.08 x pitch backward where the cell is unequal), `uv_to_rc` returns the sample indices, and the chart lies inside the volume",
                   "ok": bool(chart_ok), "largest_deviations": worst, "smallest_margin_to_the_volume_edge_vx": min(float(r[p + "margin_to_volume_edge_vx"]) for r in rows for p in ("src_", "dst_"))})
    ph = []
    for r in rows:
        for p, fac in (("src_", r["sample_pitch_b_factor"] if r["direction"] == "B_to_A" else 1.0), ("dst_", 1.0 if r["direction"] == "B_to_A" else r["sample_pitch_b_factor"])):
            if fac == 1.0:
                ph.append(float(r[p + "phase_max_dev_vx"]))
    claims.append({"claim": f"{label}: every chart sampled at the voxel pitch sits exactly at the lattice position its parent names (0.0 or 0.5 voxel in both in-plane axes)", "ok": bool(len(ph) > 0 and max(ph) < 1e-9), "charts": len(ph), "largest_deviation_vx": max(ph) if ph else None})
    sep = [r for r in rows if r["geometry"] == "separated_dz2p50"]
    sep_ok = all(abs(r["src_z_rel_mid_vx_min"] + 1.25) < 1e-9 and abs(r["src_z_rel_mid_vx_max"] + 1.25) < 1e-9 and abs(r["dst_z_rel_mid_vx_min"] - 1.25) < 1e-9 and abs(r["dst_z_rel_mid_vx_max"] - 1.25) < 1e-9 for r in sep)
    claims.append({"claim": f"{label}: in the separated geometry the source surface lies 1.25 voxels under the mid-plane and the destination 1.25 over it across the whole target, in both directions (the tilted cells' truth uses 2.5 voxels)", "ok": bool(sep_ok), "rows": len(sep)})
    out["surface_height_over_the_target_by_geometry_vx"] = {g: {"src_min": min(r["src_z_rel_mid_vx_min"] for r in rows if r["geometry"] == g), "src_max": max(r["src_z_rel_mid_vx_max"] for r in rows if r["geometry"] == g),
                                                              "dst_min": min(r["dst_z_rel_mid_vx_min"] for r in rows if r["geometry"] == g), "dst_max": max(r["dst_z_rel_mid_vx_max"] for r in rows if r["geometry"] == g)}
                                                          for g in sorted({r["geometry"] for r in rows})}
    claims.append({"claim": f"{label}: the target is the disk of radius 95 um on the source chart and lies inside the buffered source mask", "ok": all(r["target_is_the_disk"] and r["target_inside_src_buffer"] for r in rows),
                   "target_sizes": dict(Counter(r["n_target"] for r in rows))})

    fitted = [r for r in rows if r["n_fit_voxels"] > 0]
    c9 = [r for r in fitted if r["cell"] == 9]
    not9 = [r for r in fitted if r["cell"] != 9]
    claims.append({"claim": f"{label}: no voxel a ring-fitted proposal was fitted on lies under the buffered target masks handed to the evaluator (every fitted cell but cell 9: the invariant the builder asserts)",
                   "ok": bool(len(not9) > 0 and all(r["fit_overlap_with_emitted_masks"] == 0 and r["fit_overlap_with_retraced_voxels"] == 0 for r in not9)), "observations": len(not9),
                   "cells": sorted({r["cell"] for r in not9}), "masks_equal_to_a_fresh_trace": dict(Counter(bool(r["retraced_masks_equal_emitted"]) for r in rows))})
    if c9:
        ov = [r["fit_overlap_with_emitted_masks"] for r in c9]
        claims.append({"claim": f"{label}: BUILDER INVARIANT, cell 9: no voxel the proposal was fitted on lies under the buffered target masks of the DISPLACED proposals (the builder traces new masks there and asserts nothing)",
                       "ok": bool(all(v == 0 for v in ov)), "builder_invariant": True, "observations": len(c9), "observations_with_an_overlap": sum(1 for v in ov if v > 0), "overlap_voxels_min_median_max": [min(ov), float(np.median(ov)), max(ov)],
                       "largest_share_of_the_voxels_under_the_masks": round(max(r["fit_overlap_with_emitted_masks"] / max(r["voxels_under_the_emitted_masks"], 1) for r in c9), 5),
                       "source_mask_px_touching_a_fit_voxel_max": max(r["src_buffered_px_touching_a_fit_voxel"] for r in c9), "destination_mask_px_touching_a_fit_voxel_max": max(r["dst_buffered_px_touching_a_fit_voxel"] for r in c9),
                       "by_displacement": {lab: [sum(1 for r in c9 if r["subcase_label"] == lab and r["fit_overlap_with_emitted_masks"] > 0), sum(1 for r in c9 if r["subcase_label"] == lab)] for lab in sorted({r["subcase_label"] for r in c9})}})

    # the proposals of the cells that do not fit one: the crossed design as laid out
    def slot_groups(cells_: Sequence[int]) -> dict[tuple, list[dict[str, Any]]]:
        g: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            if r["cell"] in cells_:
                g[(r["parent_idx"], r["family"], r["cell"], r["pitch_um"], r["direction"], r["slope_um_per_vx"], r["tilt_direction"], r["common_variance_share"])].append(r)
        return g

    def vec(r: dict[str, Any]) -> np.ndarray:
        return np.array([r["prop_trans_u_um"], r["prop_trans_v_um"]], dtype=np.float64)

    geo_bad: list[str] = []
    n_geo = 0
    for key, grp in slot_groups((13, 14, 15, 16, 17, 18, 19)).items():
        by = {r["subcase_label"]: r for r in grp}
        n_geo += len(grp)
        if not all(r["prop_linear_part_is_identity"] and r["n_fit_voxels"] == 0 for r in grp):
            geo_bad.append(f"{key}: a proposal with a linear part or fit voxels")
        norms = sorted(round(r["prop_trans_norm_um"], 4) for r in grp)
        c = key[2]
        if c == 13 and norms != [0.0, 34.0]:
            geo_bad.append(f"{key}: norms {norms}")
        if c == 14:
            sl = float(key[5])
            want = sorted([0.0, round(7.55 * sl, 4), 18.0])
            p18 = next(vec(r) for r in grp if r["subcase_label"].endswith("_off_18"))
            pex = next(vec(r) for r in grp if r["subcase_label"].endswith("_off_extrap"))
            if norms != want or abs(float(p18 @ pex) - 18.0 * 7.55 * sl) > 1e-4:
                geo_bad.append(f"{key}: norms {norms} against {want}")
        if c in (15, 16, 19) or (c in (17, 18) and any(r["realized_truth_class"] != "NO_CORRESPONDENCE" for r in grp)):
            sub = [r for r in grp if r["realized_truth_class"] != "NO_CORRESPONDENCE"]
            tru = [r for r in sub if r["is_true_proposal"]]
            if len(tru) != 1 or abs(tru[0]["prop_trans_norm_um"] - 18.0) > 1e-5:
                geo_bad.append(f"{key}: true proposal {[(r['subcase_label'], r['prop_trans_norm_um']) for r in tru]}")
                continue
            p0 = vec(tru[0])
            for r in sub:
                if r["subcase_label"].endswith("res34") or r["subcase_label"].endswith("res_34um") or r["subcase_label"] == "rib_shift_res34":
                    if float(np.max(np.abs(vec(r) + (16.0 / 18.0) * p0))) > 1e-5:
                        geo_bad.append(f"{key}: {r['subcase_label']} is not 34 um short of the truth along the shift")
            if c == 17:
                pm, pp = vec(by["rib_shift_minus_1period"]) - p0, vec(by["rib_shift_plus_1period"]) - p0
                if abs(float(np.linalg.norm(pm)) - 60.0) > 1e-5 or float(np.max(np.abs(pm + pp))) > 1e-5:
                    geo_bad.append(f"{key}: the two alias proposals are not one rib period either side of the truth")
        if c in (17, 18):
            un = sorted(round(r["prop_trans_norm_um"], 4) for r in grp if r["realized_truth_class"] == "NO_CORRESPONDENCE")
            if un != ([0.0, 60.0] if c == 17 else [0.0]):
                geo_bad.append(f"{key}: unrelated proposals {un}")
    fwd = {(r["parent_idx"], r["family"], r["cell"], r["pitch_um"], r["subcase_label"]): vec(r) for r in rows if r["cell"] >= 13 and r["direction"] == "A_to_B"}
    for r in rows:
        if r["cell"] >= 13 and r["direction"] == "B_to_A":
            n_geo += 0
            if float(np.max(np.abs(vec(r) + fwd[(r["parent_idx"], r["family"], r["cell"], r["pitch_um"], r["subcase_label"])]))) > 1e-9:
                geo_bad.append(f"{(r['parent_idx'], r['family'], r['cell'], r['pitch_um'], r['subcase_label'])}: the reverse proposal is not the negative of the forward one")
    for key, grp in slot_groups((9,)).items():
        by = {r["subcase_label"]: r for r in grp}
        n_geo += len(grp)
        d1, d2 = vec(by["static_shift_18um"]) - vec(by["static_shift_12.5um"]), vec(by["static_shift_34um"]) - vec(by["static_shift_18um"])
        same_lin = all(all(abs(by[a][k] - by["static_shift_18um"][k]) == 0.0 for k in ("prop_a00", "prop_a01", "prop_a10", "prop_a11")) for a in by)
        if abs(float(np.linalg.norm(d1)) - 5.5) > 1e-5 or abs(float(np.linalg.norm(d2)) - 16.0) > 1e-5 or abs(float(d1 @ d2) - 88.0) > 1e-4 or not same_lin:
            geo_bad.append(f"{key}: the three displaced proposals are not 12.5, 18 and 34 um along one line with one linear part")
    if n_geo:
        claims.append({"claim": f"{label}: the proposals of the cells that do not fit one are laid out as designed (cell 13: 0 and 34 um; cell 14: 0, 7.55 x slope and 18 um along one line; cells 15, 16, 18, 19: the 18 um truth and 34 um short of it; "
                                "cell 17: the truth, one rib period either side, 34 um short, and 0 and one period on unrelated sheets; cell 9: 12.5, 18 and 34 um along one line; every reverse proposal the negative of the forward one)",
                       "ok": len(geo_bad) == 0, "observations": n_geo, "off": geo_bad[:12]})

    # the truth
    out["claimed_class_by_cell"] = {str(c): dict(Counter(f"{r['intended_class']} -> {r['realized_truth_class']}" for r in rows if r["cell"] == c)) for c in sorted({r["cell"] for r in rows})}
    with_truth = [r for r in rows if r["realized_truth_class"] in ("CORRECT", "WRONG")]
    consistent = all((r["true_median_error_um"] is not None) and ((float(r["true_median_error_um"]) <= TOL_UM) == (r["realized_truth_class"] == "CORRECT")) for r in with_truth)
    none_else = all(r["true_median_error_um"] is None for r in rows if r["realized_truth_class"] not in ("CORRECT", "WRONG"))
    claims.append({"claim": f"{label}: the claimed class is CORRECT exactly when the claimed median error is 25.0 um or less; rows without correspondence carry no error", "ok": bool(consistent and none_else),
                   "classes": dict(Counter(r["realized_truth_class"] for r in rows))})
    c12 = [r for r in rows if r["cell"] == 12]
    if c12:
        claims.append({"claim": f"{label}: cell 12 (24 degree rotation error) realises WRONG in every observation", "ok": all(r["realized_truth_class"] == "WRONG" for r in c12),
                       "claimed_error_range_um": [min(r["true_median_error_um"] for r in c12), max(r["true_median_error_um"] for r in c12)],
                       "registered_rotation_deg": sorted({round(float(r["reg_theta_deg"]), 1) for r in c12}), "registered_error_range_um": [min(r["reg_median_error_um"] for r in c12), max(r["reg_median_error_um"] for r in c12)]})
    fams = set(C_BARS["families_claimed"])
    direct = [r for r in with_truth if r["cell"] in (16, 19) and r["family"] in fams]
    fit_c = [r for r in with_truth if r["cell"] in (0, 2, 3, 4, 5, 6, 7, 12) and r["family"] in fams]
    for name, sub, bar in (("cells 16 and 19 (truth written into the builder)", direct, C_BARS["direct_cells_max_abs_error_difference_um"]), ("cells 0, 2 to 7 and 12 (truth from the committed displacement field)", fit_c, C_BARS["fitted_cells_max_abs_error_difference_um"])):
        if not sub:
            continue
        diffs = [abs(float(r["reg_minus_claimed_um"])) for r in sub]
        far = [r for r in sub if abs(float(r["true_median_error_um"]) - TOL_UM) > C_BARS["class_agreement_margin_um"]]
        dis = [r for r in far if not r["reg_class_agrees"]]
        claims.append({"claim": f"{label}: {name}, cellular and band-pass families: the error measured by registration is within {bar} um of the claimed error on every row, and the measured class is the claimed class wherever the claimed error is more than "
                                f"{C_BARS['class_agreement_margin_um']} um from the tolerance",
                       "ok": bool(max(diffs) <= bar and len(dis) == 0), "rows": len(sub), "largest_abs_difference_um": round(max(diffs), 4), "median_abs_difference_um": round(float(np.median(diffs)), 4),
                       "rows_far_from_the_tolerance": len(far), "of_them_with_another_measured_class": len(dis),
                       "rows_over_the_bar": [{k: r[k] for k in ("parent_idx", "family", "cell", "pitch_um", "direction", "subcase_label", "true_median_error_um", "reg_median_error_um", "reg_theta_deg", "reg_corr_peak")} for r in sub
                                             if abs(float(r["reg_minus_claimed_um"])) > bar][:12]})
    c15 = defaultdict(list)
    for r in with_truth:
        if r["cell"] == 15 and r["family"] in fams:
            c15[(r["parent_idx"], r["family"], r["pitch_um"], r["direction"])].append(r)
    if c15:
        recs = []
        for key, grp in c15.items():
            p0 = next(np.array([r["prop_trans_u_um"], r["prop_trans_v_um"]]) for r in grp if r["is_true_proposal"])
            u = p0 / float(np.linalg.norm(p0))
            for r in grp:
                tot = np.array([r["reg_total_u_um"], r["reg_total_v_um"]], dtype=np.float64)
                al = float(tot @ u)
                recs.append({"along_um": al, "across_um": float(np.linalg.norm(tot - al * u)), "class_agrees": bool(r["reg_class_agrees"]), "label": r["subcase_label"]})
        lo, hi, ac = C_BARS["cell_15_registered_shift_along_um"][0], C_BARS["cell_15_registered_shift_along_um"][1], C_BARS["cell_15_registered_shift_across_um_max"]
        claims.append({"claim": f"{label}: cell 15, cellular and band-pass families: the registered displacement lies along the labelled 18 um shift, between {lo} and {hi} um (the static shared texture, 0.35 of the variance, pulls a correlation peak "
                                f"towards zero displacement by at most 0.35 x 18 um), within {ac} um across it, and the measured class is the claimed class",
                       "ok": bool(all(lo <= x["along_um"] <= hi and x["across_um"] <= ac and x["class_agrees"] for x in recs)), "rows": len(recs), "along_um_min_median_max": [round(min(x["along_um"] for x in recs), 3),
                       round(float(np.median([x["along_um"] for x in recs])), 3), round(max(x["along_um"] for x in recs), 3)], "across_um_max": round(max(x["across_um"] for x in recs), 3),
                       "pull_towards_zero_um_median": round(18.0 - float(np.median([x["along_um"] for x in recs])), 3)})
    tab: dict[str, Any] = {}
    for fam in sorted({r["family"] for r in rows}):
        for c in sorted({r["cell"] for r in rows if r["family"] == fam}):
            sub = [r for r in rows if r["family"] == fam and r["cell"] == c]
            wt = [r for r in sub if r["realized_truth_class"] in ("CORRECT", "WRONG")]
            nc = [r for r in sub if r["realized_truth_class"] == "NO_CORRESPONDENCE"]
            e: dict[str, Any] = {"rows": len(sub)}
            if wt:
                d = [abs(float(r["reg_minus_claimed_um"])) for r in wt]
                e.update({"with_a_claimed_error": len(wt), "abs_difference_um_median": round(float(np.median(d)), 3), "abs_difference_um_max": round(max(d), 3), "measured_class_differs": sum(1 for r in wt if not r["reg_class_agrees"]),
                          "peak_correlation_median": round(float(np.median([r["reg_corr_peak"] for r in wt])), 3), "peak_correlation_min": round(min(r["reg_corr_peak"] for r in wt), 3)})
            if nc:
                e.update({"without_correspondence": len(nc), "peak_correlation_median_nc": round(float(np.median([r["reg_corr_peak"] for r in nc])), 3), "peak_correlation_max_nc": round(max(r["reg_corr_peak"] for r in nc), 3)})
            tab[f"{fam[:2]}|cell{c:02d}"] = e
    out["registration_against_the_claimed_truth_by_family_and_cell"] = tab
    tilt = [r for r in rows if r["cell"] in (16, 19) and r["is_true_proposal"] and r["family"] in fams]
    if tilt:
        tl: dict[str, Any] = {}
        for sl in sorted({r["slope_um_per_vx"] for r in tilt}):
            for td in ("along", "across"):
                sub = [r for r in tilt if r["slope_um_per_vx"] == sl and r["tilt_direction"] == td]
                cosv = []
                for r in sub:
                    pn = math.hypot(r["prop_trans_u_um"], r["prop_trans_v_um"])
                    dn = math.hypot(r["reg_dx_um"], r["reg_dy_um"])
                    cosv.append(abs(r["prop_trans_u_um"] * r["reg_dx_um"] + r["prop_trans_v_um"] * r["reg_dy_um"]) / max(pn * dn, 1e-12))
                tl[f"slope_{sl:g}|{td}"] = {"rows": len(sub), "claimed_um": sorted({r["true_median_error_um"] for r in sub}), "expected_2p5_x_slope_um": 2.5 * float(sl),
                                             "measured_um_min": min(r["reg_median_error_um"] for r in sub), "measured_um_max": max(r["reg_median_error_um"] for r in sub),
                                             "abs_cos_between_measured_offset_and_shift_median": round(float(np.median(cosv)), 3)}
        out["tilted_cells_true_proposal"] = tl
        big = [k for k in tl if float(k.split("|")[0].split("_")[1]) >= 2.0]
        claims.append({"claim": f"{label}: in the tilted cells the surface-to-surface displacement of a real 18 um shift is the shift plus 2.5 voxels x slope, along or across the shift as labelled (direction read at slopes 2 and 3, where the offset is 5 um or more)",
                       "ok": bool(all(abs(tl[k]["measured_um_min"] - tl[k]["expected_2p5_x_slope_um"]) <= C_BARS["direct_cells_max_abs_error_difference_um"]
                                      and abs(tl[k]["measured_um_max"] - tl[k]["expected_2p5_x_slope_um"]) <= C_BARS["direct_cells_max_abs_error_difference_um"] for k in tl)
                                  and all((tl[k]["abs_cos_between_measured_offset_and_shift_median"] > 0.9) if k.endswith("along") else (tl[k]["abs_cos_between_measured_offset_and_shift_median"] < 0.45) for k in big))})

    # realisation of the core cells (a property of the builder, not of any decision rule)
    real: dict[str, Any] = {}
    for c, intend in ((0, "CORRECT"), (2, "CORRECT"), (3, "WRONG")):
        for p in sorted({r["pitch_um"] for r in rows}):
            sub = [r for r in rows if r["cell"] == c and r["pitch_um"] == p and r["family"] in (F3, F4, F6)]
            if sub:
                k = sum(1 for r in sub if r["realized_truth_class"] == intend)
                errs = sorted(float(r["true_median_error_um"]) for r in sub if r["true_median_error_um"] is not None)
                real[f"cell{c}|pitch_{p}"] = {"realised": k, "rows": len(sub), "fraction": round(k / len(sub), 4), "claimed_error_um_min_median_max": [errs[0], float(np.median(errs)), errs[-1]] if errs else None}
    out["realisation_of_the_core_cells_positive_families"] = real
    near = [r for r in with_truth if abs(float(r["true_median_error_um"]) - TOL_UM) <= C_BARS["class_agreement_margin_um"]]
    out["rows_with_a_claimed_error_within_3um_of_the_tolerance"] = {"rows": len(near), "by_cell": dict(Counter(r["cell"] for r in near)),
                                                                    "classes_in_cells_6_and_7": {str(c): dict(Counter(r["realized_truth_class"] for r in with_truth if r["cell"] == c)) for c in (6, 7)}}
    out["unobservable_rows"] = sum(1 for r in rows if r["realized_truth_class"] not in ("CORRECT", "WRONG", "NO_CORRESPONDENCE"))

    # builds
    same_proc = [(k, c, s["second_build_in_the_same_process"]) for k, r in results.items() for c, s in r["slots"].items() if "second_build_in_the_same_process" in s]
    claims.append({"claim": f"{label}: a slot built twice in one process is bit-identical (volume, proposal, masks, surface intensities, truth)", "ok": bool(len(same_proc) > 0 and all(x[2].get("bit_identical") for x in same_proc)), "slots": len(same_proc)})
    out["seconds"] = {"build_per_slot_median": round(float(np.median([s["build_s"] for r in results.values() for s in r["slots"].values()])), 3),
                      "build_total": round(sum(s["build_s"] for k, r in results.items() if k.startswith("ref_") for s in r["slots"].values()), 1),
                      "checks_total": round(sum(s.get("checks_s", 0.0) for r in results.values() for s in r["slots"].values()), 1)}
    out["claims"] = claims
    return out


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r.get(c) is None else r.get(c) for c in cols])


def provenance() -> dict[str, Any]:
    import subprocess

    import gaal_probe_common as G

    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return {"written_utc": utc(), "repository_head": head, "runtime": G.assert_governed_runtime(), "script": f"{STEM}.py", "script_sha256": file_sha(HERE / f"{STEM}.py"),
            "builder_sha256": file_sha(REPO / "src" / "vesuvius_lab" / "round10_11_v2_builder.py"), "candidate_arm_sha256": file_sha(REPO / "src" / "vesuvius_lab" / "round10_11_candidate_arm.py"),
            "compute_units": 0.0, "reserved_roots_instantiated": False}


def compare_digests(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    keys = sorted(set(a["slots"]) & set(b["slots"]), key=int)
    diff = [k for k in keys if a["slots"][k]["digest"]["all"] != b["slots"][k]["digest"]["all"]]
    return {"slots_compared": len(keys), "slots_with_another_digest": diff, "components_that_differ": sorted({c for k in diff for c in ("volume", "proposal", "masks", "intensities", "truth") if a["slots"][k]["digest"][c] != b["slots"][k]["digest"][c]})}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("AD", "B", "freeze-C", "C"))
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    import gaal12_pool as POOL
    import gaal_probe_common as G

    G.assert_governed_runtime()
    if args.part == "AD":
        doc = {"what": "Note 013: arithmetic checks of the committed Schedule B builder, and its scorer on rows written by hand. No world is built.", **provenance(), "part_A": part_a(), "part_D": part_d()}
        doc["all_claims_hold"] = bool(all(c["ok"] for c in doc["part_A"]["claims"]) and doc["part_D"]["n_ok"] == doc["part_D"]["n_tests"])
        (HERE / f"{STEM}_AD.json").write_text(json.dumps(doc, indent=1, default=_default) + "\n", encoding="utf-8")
        for c in doc["part_A"]["claims"]:
            print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:170])
        for x in doc["part_D"]["tests"]:
            print(("ok   " if x["ok"] else "FAIL ") + x["test"][:170])
        print("all claims hold:", doc["all_claims_hold"], "| sha256", file_sha(HERE / f"{STEM}_AD.json"))
        return 0 if doc["all_claims_hold"] else 1

    if args.part == "B":
        stamp = {"part": "B", "builder": file_sha(REPO / "src" / "vesuvius_lab" / "round10_11_v2_builder.py"), "script": file_sha(HERE / f"{STEM}.py")}
        tasks = [(ROOT_REHEARSAL, NS_SMOKE, SMOKE_PARENT, fam, SMOKE_PITCH, cs, "ref", None) for fam, cs in SMOKE_BLOCKS]
        tasks.append((ROOT_REHEARSAL, NS_SMOKE, SMOKE_PARENT, F4, SMOKE_PITCH, SMOKE_BLOCKS[0][1], "context", None))
        results, failed, ledger = POOL.run_units(block, tasks, workers=args.workers, parts_dir=HERE / f"{STEM}_B_parts", key_fn=key_of, stamp=stamp, label="block")
        assert not failed, failed
        here = {key_of(t).replace("ref_", "digest_"): block((*t[:6], "digest", None)) for t in tasks if t[6] == "ref"}  # this process: another one than the pool's
        rows = [r for k in sorted(results) if k.startswith("ref_") for r in results[k]["rows"]]
        summ = summarise(rows, {k: v for k, v in results.items() if k.startswith("ref_")}, label="seen world")
        cross = {k: compare_digests(results[k.replace("digest_", "ref_")], v) for k, v in here.items()}
        summ["claims"].append({"claim": "seen world: a slot built in another process has the same digest (volume, proposal, masks, surface intensities, truth)", "ok": all(len(v["slots_with_another_digest"]) == 0 for v in cross.values()), "by_block": cross})
        ctx = {c: s["inside_the_accelerator_block_vs_outside"] for k, r in results.items() if k.startswith("context_") for c, s in r["slots"].items()}
        summ["built_inside_the_accelerator_block_against_outside_band_pass_family"] = {
            "resolved_backend": sorted({s.get("resolved_backend") for k, r in results.items() if k.startswith("context_") for s in r["slots"].values()}),
            "slots": len(ctx), "slots_bit_identical": sum(1 for v in ctx.values() if v.get("bit_identical")), "slots_that_differ": {c: v for c, v in ctx.items() if not v.get("bit_identical")}}
        write_rows(rows, HERE / f"{STEM}_seen_world_rows.csv")
        doc = {"what": ("Note 013: the committed Schedule B builder on the one world Weaver's tests replay (root 1069700, namespace 10697099, parent 0, pitch 8.640). Replays only: no new entropy."), **provenance(),
               "registration": REG, "bars_used_for_the_truth_claims": C_BARS, "ledger": ledger, **summ, "rows_file": f"{STEM}_seen_world_rows.csv", "rows_file_sha256": file_sha(HERE / f"{STEM}_seen_world_rows.csv")}
        doc["all_claims_hold"] = bool(all(c["ok"] for c in doc["claims"]))
        (HERE / f"{STEM}_B.json").write_text(json.dumps(doc, indent=1, default=_default) + "\n", encoding="utf-8")
        POOL.remove_parts(HERE / f"{STEM}_B_parts")
        for c in doc["claims"]:
            print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:190])
        print("all claims hold:", doc["all_claims_hold"], "| rows", len(rows), "| sha256", file_sha(HERE / f"{STEM}_B.json"))
        return 0

    freeze_path = HERE / f"{STEM}_C_freeze.json"
    if args.part == "freeze-C":
        assert not freeze_path.exists(), "the freeze of part C is written once"
        assert not (HERE / f"{STEM}_C_parts").exists() and not (HERE / f"{STEM}_C.json").exists(), "part C must not have started"
        b_doc = json.loads((HERE / f"{STEM}_B.json").read_text(encoding="utf-8"))
        ad_doc = json.loads((HERE / f"{STEM}_AD.json").read_text(encoding="utf-8"))
        failing = [c for c in b_doc["claims"] if not c["ok"]]
        assert ad_doc["all_claims_hold"] and all(c.get("builder_invariant") for c in failing), "parts A, B and D first; the only miss part B may carry is a builder invariant, reported as such"
        probe = json.loads((HERE / "n13_cell9_overlap_probe.json").read_text(encoding="utf-8"))
        doc = {"what": "FREEZE of part C of the builder audit of Note 013, written before any world of the audit namespace is built.", "frozen_utc": utc(), "design": design_block(), "design_digest": design_digest(),
               "script_sha256_at_freeze": file_sha(HERE / f"{STEM}.py"), "part_B_sha256": file_sha(HERE / f"{STEM}_B.json"), "part_AD_sha256": file_sha(HERE / f"{STEM}_AD.json"),
               "blocks": len(AUDIT_PARENTS) * 4 * 2, "directed_observations": len(AUDIT_PARENTS) * 980,
               "known_before_the_draw": {
                   "from_part_B_on_the_seen_world": [c["claim"] for c in failing],
                   "cell_9_overlap_on_the_seen_world": {"observations_with_an_overlap": failing[0]["observations_with_an_overlap"] if failing else 0, "overlap_voxels_min_median_max": failing[0]["overlap_voxels_min_median_max"] if failing else None,
                                                        "verdicts_or_reasons_moved_when_the_touching_pixels_are_trimmed": sum(len(r["verdict_or_reason_cells_that_differ"]) for r in probe["rows"] if r["cell"] == 9),
                                                        "probe_sha256": file_sha(HERE / "n13_cell9_overlap_probe.json")}},
               "what_is_measured": ["seed tuples and surrogate seeds", "chart exactness, lattice phase, volume side, surface separation", "fit voxels against the buffered target masks", "truth by registration against the claimed class and error",
                                    "builds: twice in one process (every slot), in another process (parent 0), inside the accelerator block and with the accelerated texture generator (cellular family, parents 0 and 56)",
                                    "realisation of cells 0, 2 and 3 per pitch over the positive families (cell 2 now at 12 um)"],
               "what_is_not_done": "no decision rule (exp1010, x11, x11g, x13c, the shadows) is evaluated on these worlds; nothing here is a yield or a safety result",
               "claims_and_bars": {
                   "structure": ("every structural claim of part B holds on every observation: no build raises; counts; tuples and seeds; volume side and digest; charts exact; lattice phase; separation in the separated geometry; target is the disk; "
                                 "zero overlap of fit voxels and buffered target masks on every ring-fitted proposal outside cell 9; the proposals of the cells that do not fit one laid out as designed"),
                   "cell_9": "the builder invariant (no fit voxel under the masks of the displaced proposals) is read again and is EXPECTED TO MISS, as on the seen world; how often and by how much is the measurement",
                   "truth_cell_15": (f"cell 15, cellular and band-pass: registered displacement between {C_BARS['cell_15_registered_shift_along_um'][0]} and {C_BARS['cell_15_registered_shift_along_um'][1]} um along the labelled shift, "
                                     f"within {C_BARS['cell_15_registered_shift_across_um_max']} um across it, same class"),
                   "truth_direct_cells": f"cells 16, 19, cellular and band-pass: measured error within {C_BARS['direct_cells_max_abs_error_difference_um']} um of the claimed error on every row; same class wherever the claimed error is more than {C_BARS['class_agreement_margin_um']} um from 25 um",
                   "truth_fitted_cells": f"cells 0, 2 to 7, 12, cellular and band-pass: measured error within {C_BARS['fitted_cells_max_abs_error_difference_um']} um of the claimed error on every row; same class wherever the claimed error is more than {C_BARS['class_agreement_margin_um']} um from 25 um",
                   "cell_12": "WRONG in every observation",
                   "builds": "a slot built twice in one process, and in another process, is bit-identical",
                   "reported_without_a_bar": ["the faint and ribbed families and cells 17 and 18 under registration (weak or periodic texture: the registration is not a fair witness there)", "what differs when a slot is built inside the accelerator block or with the accelerated texture generator",
                                              "realisation of the core cells", "rows within 3 um of the tolerance"]},
               "predictions_written_before_the_draw": {
                   "structure": "all hold",
                   "cell_9": "at least 0.80 of the displaced proposals carry an overlap, every one displaced by 34 um does, the overlap stays in the destination mask and under 5 per cent of the voxels under the masks",
                   "truth": "the three truth claims hold; in cell 15 the pull towards zero displacement is 2 to 5 um; if one misses it will be a ring-fitted row in the pinch or tilted geometry at 9.362 um, where the registration, not the builder, is the weaker witness",
                   "realisation": "cell 0 and cell 2 realise CORRECT and cell 3 realises WRONG in at least 0.90 of their observations at each pitch; cell 2 at 12 um realises a median error near 15 to 16 um",
                   "builds": "inside the accelerator block the ring-fitted proposals move in the last digits (the affine fit is routed to the accelerator); the cellular texture differs in the last digits or not at all; volumes of the other families are bit-identical",
                   "cells_6_and_7": "both classes occur in each (their claimed errors straddle 25 um)"},
               "if_a_claim_misses": "it is reported in Note 013 as a builder finding before Stage 3a is frozen; Stage 3a is not started on a builder with a structural miss"}
        freeze_path.write_text(json.dumps(doc, indent=1, default=_default) + "\n", encoding="utf-8")
        print("freeze written:", freeze_path.name, "| design digest", doc["design_digest"], "| sha256", file_sha(freeze_path))
        return 0

    # part C
    assert freeze_path.exists(), "write the freeze first: --part freeze-C"
    fz = json.loads(freeze_path.read_text(encoding="utf-8"))
    assert fz["design_digest"] == design_digest(), "the design in this script is not the frozen one"
    fd = fz["design_digest"]
    from vesuvius_lab import round10_11_v2_builder as v2b

    stamp = {"part": "C", "builder": file_sha(REPO / "src" / "vesuvius_lab" / "round10_11_v2_builder.py"), "design": fd, "freeze": file_sha(freeze_path)}
    tasks = []
    for p in AUDIT_PARENTS:
        for fam in (F3, F4, F6, F5):
            cs = tuple(int(c["cell"]) for c in v2b.cells_for_family_v2(fam))
            for pitch in (8.640, 9.362):
                tasks.append((ROOT_AUDIT, NS_AUDIT, p, fam, pitch, cs, "ref", fd))
    extra = []
    for fam in (F3, F4, F6, F5):
        cs = tuple(int(c["cell"]) for c in v2b.cells_for_family_v2(fam))
        for pitch in (8.640, 9.362):
            extra.append((ROOT_AUDIT, NS_AUDIT, AUDIT_PARENTS[0], fam, pitch, cs, "digest", fd))
    cs3 = tuple(int(c["cell"]) for c in v2b.cells_for_family_v2(F3))
    for p in (AUDIT_PARENTS[0], AUDIT_PARENTS[-1]):
        for pitch in (8.640, 9.362):
            extra.append((ROOT_AUDIT, NS_AUDIT, p, F3, pitch, cs3, "context", fd))
            extra.append((ROOT_AUDIT, NS_AUDIT, p, F3, pitch, cs3, "texture", fd))
    results, failed, ledger = POOL.run_units(block, tasks + extra, workers=args.workers, parts_dir=HERE / f"{STEM}_C_parts", key_fn=key_of, stamp=stamp, label="block")
    assert not failed, failed
    ref = {k: v for k, v in results.items() if k.startswith("ref_")}
    rows = [r for k in sorted(ref) for r in ref[k]["rows"]]
    summ = summarise(rows, ref, label="audit worlds")
    cross = {k: compare_digests(results[k.replace("digest_", "ref_")], v) for k, v in results.items() if k.startswith("digest_")}
    summ["claims"].append({"claim": "audit worlds: the eight blocks of parent 0 built again in another task have the same digests", "ok": bool(len(cross) == 8 and all(len(v["slots_with_another_digest"]) == 0 for v in cross.values())), "by_block": cross})
    for var, name in (("context", "inside_the_accelerator_block_vs_outside"), ("texture", "texture_backend_auto_vs_python")):
        per = {f"{k}|cell{c}": s[name] for k, r in results.items() if k.startswith(var + "_") for c, s in r["slots"].items()}
        keys = ("max_abs_diff_volume", "max_abs_diff_affine", "max_abs_diff_translation_um", "max_abs_diff_intensity", "max_abs_diff_claimed_error_um")
        summ[f"cellular_family_{name}"] = {"slots": len(per), "slots_bit_identical": sum(1 for v in per.values() if v.get("bit_identical")), "largest": {k: max((v.get(k, 0.0) for v in per.values()), default=None) for k in keys},
                                           "slots_with_another_class": [k for k, v in per.items() if v.get("equal_class") is False], "slots_with_other_masks": [k for k, v in per.items() if v.get("equal_masks") is False],
                                           "slots_with_other_fit_voxels": [k for k, v in per.items() if v.get("equal_fit_ids") is False], "slots_with_other_volume_bits": sum(1 for v in per.values() if v.get("equal_volume_bits") is False)}
    write_rows(rows, HERE / f"{STEM}_C_rows.csv")
    doc = {"what": "Note 013: the committed Schedule B builder on eight audit parents (audit root 1069600, namespace 10696122). Structure and truth labels only; no decision rule was evaluated.", **provenance(),
           "freeze_file": freeze_path.name, "freeze_sha256": file_sha(freeze_path), "design_digest": fd, "registration": REG, "bars": C_BARS, "ledger": ledger, **summ, "rows_file": f"{STEM}_C_rows.csv",
           "rows_file_sha256": file_sha(HERE / f"{STEM}_C_rows.csv")}
    doc["all_claims_hold"] = bool(all(c["ok"] for c in doc["claims"]))
    (HERE / f"{STEM}_C.json").write_text(json.dumps(doc, indent=1, default=_default) + "\n", encoding="utf-8")
    POOL.remove_parts(HERE / f"{STEM}_C_parts")
    for c in doc["claims"]:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:190])
    print("all claims hold:", doc["all_claims_hold"], "| rows", len(rows), "| sha256", file_sha(HERE / f"{STEM}_C.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
