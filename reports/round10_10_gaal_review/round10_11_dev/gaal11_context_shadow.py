"""Round 10.11 dev prototype: hardened controls for `evaluate_surrounded_context_pair_v1010` (`0.00 CU`).

WHAT THE FIRST ROUND FOUND IN THE COMMITTED VERIFIER
  1. its per-tile null is evaluated at the best of `(2 max_lag + 1)^2` shifts but compared with surrogates
     scored at that one shift, so the search is not paid for: two thirds or more of UNRELATED tiles pass
     `p_null <= 0.05`;
  2. a static field common to both layers gives a perfect match at zero displacement; with a switched
     centre and such a field the verifier issued false SUPPORTs in up to 16 of 16 parents;
  3. the reported gap uncertainty comes from the verification tiles only, so a smooth same-sheet
     deformation confined to the embargo gap is invisible to it (40 - 60 um read as a jump).

CONTROLS, EACH OF WHICH CAN ONLY TURN A DECISION INTO AN ABSTENTION
  H1  search-aware null.  Each surrogate of the A tile is scored at EVERY shift of the committed grid and
      its maximum is the null statistic.  999 draws, so that gates at `0.01` and `0.002` exist as well as
      `0.05`.  (One switched centre gets a decision whenever its target tile passes the null by chance, so
      a tile-level gate at `0.05` cannot support a stop rule of zero false decisions in 24 parents.)
  H2  zero-displacement guard.  A match whose displacement is within `2.5 px` of zero (the committed radius
      inside which two correlation modes are treated as one) cannot be told from a static common field,
      which is the zero-shift identity route the project has closed.  Any tile matching there makes the
      pair ABSTAIN.  Farther out, a static common field shows up as a second mode at zero and the
      committed ambiguity margin already handles it.  "Zero" means the pairing under which a component
      fixed in the volume lands on the same pixel of both charts; in the committed synthetic controls and
      in the committed real-CT runner (B resampled by normal projection) that is the same pixel index.
  H3  in-gap deformation, two alternatives:
      (a) a strain prior: the uncertainty at the target is widened to
          `hypot(sigma_gap, strain x distance to the nearest verification tile)`.  `strain` is a free
          parameter (`0.25 %`, `0.5 %`, `1 %` are tabulated); choosing it is a statement about how far a
          papyrus sheet may deform over a few millimetres and belongs to Weaver and Landon;
      (b) a measurement: two more checkpoints as close to the target as raw-voxel disjointness allows
          (tile centres `90 px` from the target centre instead of `328 px`), treated exactly like the
          committed verification checkpoints.  This needs no prior, but it abstains whenever the anomaly
          is wider than the space between those checkpoints.

HOW IT IS BUILT
The committed function keeps its tile matcher private, so the matcher is re-implemented here line for line,
its outputs are compared with the committed tile records on every evaluation, and the committed decision
ladder is re-implemented and compared with the committed verdict and reason on every evaluation.  Only then
are the three controls applied to the same tile records.  Nothing in the repository is modified.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

import gaal11_common as C

import vesuvius_lab.round10_10_registration as R10

SPEC_CTX: dict[str, Any] = {
    "spec_id": "gaal_context_shadow_v1",
    "H1_null": "per draw, the maximum over the committed shift grid of the masked ZNCC between a phase-randomised A tile and B",
    "H1_draws": 999,
    "H2_zero_guard_px": 2.5,
    "H3a_strain_grid": (0.0025, 0.005, 0.01),
    "H3b_near_checkpoints": "two extra tiles, raw-disjoint from the target, gated and used exactly like the committed verification tiles",
    "variants": {
        "V0": "committed",
        "V1": "H1 at 0.05",
        "V2": "H1 at 0.01",
        "V2s": "H1 at 0.002",
        "V3": "H1 at 0.01 + H2",
        "V3s": "H1 at 0.002 + H2   (the candidate)",
        "V4a": "V3s + H3a strain 0.25 %",
        "V4b": "V3s + H3a strain 0.5 %",
        "V4c": "V3s + H3a strain 1 %",
        "V5": "V3s + H3b near checkpoints",
    },
    "candidate": "V3s",
}
VARIANTS: dict[str, dict[str, Any]] = {
    "V0": {"null_key": "p_null", "alpha": 0.05, "zero_guard_px": None, "strain": 0.0, "use_near": False},
    "V1": {"null_key": "p_null_search", "alpha": 0.05, "zero_guard_px": None, "strain": 0.0, "use_near": False},
    "V2": {"null_key": "p_null_search", "alpha": 0.01, "zero_guard_px": None, "strain": 0.0, "use_near": False},
    "V2s": {"null_key": "p_null_search", "alpha": 0.002, "zero_guard_px": None, "strain": 0.0, "use_near": False},
    "V3": {"null_key": "p_null_search", "alpha": 0.01, "zero_guard_px": 2.5, "strain": 0.0, "use_near": False},
    "V3s": {"null_key": "p_null_search", "alpha": 0.002, "zero_guard_px": 2.5, "strain": 0.0, "use_near": False},
    "V4a": {"null_key": "p_null_search", "alpha": 0.002, "zero_guard_px": 2.5, "strain": 0.0025, "use_near": False},
    "V4b": {"null_key": "p_null_search", "alpha": 0.002, "zero_guard_px": 2.5, "strain": 0.005, "use_near": False},
    "V4c": {"null_key": "p_null_search", "alpha": 0.002, "zero_guard_px": 2.5, "strain": 0.01, "use_near": False},
    "V5": {"null_key": "p_null_search", "alpha": 0.002, "zero_guard_px": 2.5, "strain": 0.0, "use_near": True},
}
TILE_KEYS = ("prop_L", "prop_R", "verif_L", "verif_R")
NEAR_KEYS = ("near_L", "near_R")
_COMMITTED_TILE_FIELDS = ("valid", "shift_yx_px", "shift_yx_um", "r_peak", "r_second_far", "ambiguous_periodic", "cycle_err_um", "p_null", "center_yx_px")


def _halo(pitch_um: float) -> tuple[int, int]:
    r_dog = int(math.ceil(3.0 * 3.0 * (8.64 / max(pitch_um, 1e-6)) * 2.5))
    max_lag = int(round(48.0 / max(pitch_um, 1e-6)))
    return r_dog, max_lag


def match_tile(la_2d: np.ndarray, lb_2d: np.ndarray, va_2d: np.ndarray, vb_2d: np.ndarray, pitch_um: float, box: Sequence[int], *,
               surrogate_seed: int, dev_ns: int, n_search_null: int = 999) -> dict[str, Any]:
    """The committed `_match_tile`, line for line, plus the search-aware null and the full correlation grid."""
    h, w = la_2d.shape
    r_dog, max_lag = _halo(pitch_um)
    y0, y1, x0, x1 = (int(v) for v in box)
    pad = r_dog + max_lag
    sy0, sy1, sx0, sx1 = max(0, y0 - pad), min(h, y1 + pad), max(0, x0 - pad), min(w, x1 + pad)
    sub_a, sub_va = la_2d[sy0:sy1, sx0:sx1], va_2d[sy0:sy1, sx0:sx1]
    sub_b, sub_vb = lb_2d[sy0:sy1, sx0:sx1], vb_2d[sy0:sy1, sx0:sx1]
    da, ma = R10.compute_mask_normalized_dog_2d(sub_a, sub_va, pitch_um)
    db, mb = R10.compute_mask_normalized_dog_2d(sub_b, sub_vb, pitch_um)
    ly0, ly1, lx0, lx1 = y0 - sy0, y1 - sy0, x0 - sx0, x1 - sx0
    t_m = ma[ly0:ly1, lx0:lx1]
    if int(np.count_nonzero(t_m)) < 256:
        return {"valid": False, "reason": "INSUFFICIENT_TILE_TISSUE"}
    ta = da[ly0:ly1, lx0:lx1]
    ta_v = ta[t_m]
    ta_s = float(np.std(ta_v))
    if ta_s <= 1e-8:
        return {"valid": False, "reason": "ZERO_VARIANCE_TILE"}

    best_r, best_dy, best_dx = -2.0, 0, 0
    grid_r = np.full((2 * max_lag + 1, 2 * max_lag + 1), -2.0, dtype=np.float64)
    shift_pack: list[tuple[np.ndarray, np.ndarray]] = []  # (ok mask, normalised B values on ok) per scored shift
    for dy in range(-max_lag, max_lag + 1):
        by0, by1 = ly0 + dy, ly1 + dy
        if by0 < 0 or by1 > db.shape[0]:
            continue
        for dx in range(-max_lag, max_lag + 1):
            bx0, bx1 = lx0 + dx, lx1 + dx
            if bx0 < 0 or bx1 > db.shape[1]:
                continue
            ok = t_m & mb[by0:by1, bx0:bx1]
            if int(np.count_nonzero(ok)) < 256:
                continue
            bv = db[by0:by1, bx0:bx1][ok]
            bs = float(np.std(bv))
            if bs <= 1e-8:
                continue
            av = ta[ok]
            as_ = float(np.std(av))
            if as_ <= 1e-8:
                continue
            rv = float(np.mean(((av - float(np.mean(av))) / as_) * ((bv - float(np.mean(bv))) / bs)))
            grid_r[dy + max_lag, dx + max_lag] = rv
            shift_pack.append((ok, (bv - float(np.mean(bv))) / bs))
            if rv > best_r:
                best_r, best_dy, best_dx = rv, dy, dx

    gy, gx = np.indices(grid_r.shape)
    far_m = np.hypot(gy - (best_dy + max_lag), gx - (best_dx + max_lag)) > 2.5
    second_r = float(np.max(grid_r[far_m])) if np.any(far_m) else -2.0
    ambiguous_periodic = bool((best_r - second_r) < 0.12)

    rev_best_r, rev_dy, rev_dx = -2.0, 0, 0
    ry0, ry1, rx0, rx1 = ly0 + best_dy, ly1 + best_dy, lx0 + best_dx, lx1 + best_dx
    if 0 <= ry0 and ry1 <= db.shape[0] and 0 <= rx0 and rx1 <= db.shape[1]:
        tb_m = mb[ry0:ry1, rx0:rx1]
        tb = db[ry0:ry1, rx0:rx1]
        for ddy in range(-3, 4):
            for ddx in range(-3, 4):
                ay0, ay1 = ry0 - best_dy + ddy, ry1 - best_dy + ddy
                ax0, ax1 = rx0 - best_dx + ddx, rx1 - best_dx + ddx
                if ay0 < 0 or ay1 > da.shape[0] or ax0 < 0 or ax1 > da.shape[1]:
                    continue
                ok = tb_m & ma[ay0:ay1, ax0:ax1]
                if int(np.count_nonzero(ok)) < 256:
                    continue
                av, bv = da[ay0:ay1, ax0:ax1][ok], tb[ok]
                as_, bs = float(np.std(av)), float(np.std(bv))
                if as_ > 1e-8 and bs > 1e-8:
                    rv = float(np.mean(((av - np.mean(av)) / as_) * ((bv - np.mean(bv)) / bs)))
                    if rv > rev_best_r:
                        rev_best_r, rev_dy, rev_dx = rv, -best_dy + ddy, -best_dx + ddx
    cycle_err_um = float(math.hypot(best_dy + rev_dy, best_dx + rev_dx) * pitch_um)

    # committed null: 39 surrogates scored at the best shift only (the committed function's own stream, replayed)
    seed_c = [int(R10.EXPERIMENT_NAMESPACE_ROOT_10_10), int(R10.EXP_NS_10_10_CONTEXT_SYNTH), int(surrogate_seed), y0, x0]
    assert C.RESERVED_VALIDATION_ROOT not in seed_c
    rng_n = np.random.default_rng(np.random.SeedSequence(seed_c))
    fa = np.fft.rfft2(np.where(t_m, ta - float(np.mean(ta_v)), 0.0))
    by0_b, by1_b, bx0_b, bx1_b = ly0 + best_dy, ly1 + best_dy, lx0 + best_dx, lx1 + best_dx
    null_rs: list[float] = []
    if 0 <= by0_b and by1_b <= db.shape[0] and 0 <= bx0_b and bx1_b <= db.shape[1]:
        ok_b = t_m & mb[by0_b:by1_b, bx0_b:bx1_b]
        bv_b = db[by0_b:by1_b, bx0_b:bx1_b][ok_b]
        bv_bn = (bv_b - float(np.mean(bv_b))) / max(float(np.std(bv_b)), 1e-8)
        for _ in range(39):
            ph = rng_n.uniform(0.0, 2.0 * math.pi, size=fa.shape)
            surr = np.fft.irfft2(np.abs(fa) * np.exp(1j * ph), s=ta.shape)[ok_b]
            ss_ = float(np.std(surr))
            null_rs.append(float(np.mean(((surr - np.mean(surr)) / max(ss_, 1e-8)) * bv_bn)))
    p_null = float((1 + sum(1 for nr in null_rs if nr >= best_r)) / (len(null_rs) + 1)) if null_rs else 1.0

    # H1: search-aware null on a dev stream (the same surrogate construction, scored at every shift of the grid)
    seed_d = [int(C.AUDIT_ROOT), int(dev_ns), int(surrogate_seed), y0, x0, 7]
    assert C.RESERVED_VALIDATION_ROOT not in seed_d
    rng_m = np.random.default_rng(np.random.SeedSequence(seed_d))
    amp = np.abs(fa)
    n_s = int(n_search_null)
    surr_all = np.empty((n_s,) + ta.shape, dtype=np.float64)
    for k in range(n_s):
        ph = rng_m.uniform(0.0, 2.0 * math.pi, size=fa.shape)
        surr_all[k] = np.fft.irfft2(amp * np.exp(1j * ph), s=ta.shape)
    null_max = np.full(n_s, -2.0, dtype=np.float64)
    if shift_pack and all(bool(ok.all()) for ok, _ in shift_pack):
        # every scored shift uses the whole tile: one matrix product for all shifts
        s2 = surr_all.reshape(n_s, -1)
        s2 = s2 - s2.mean(axis=1, keepdims=True)
        s2 /= np.maximum(s2.std(axis=1, keepdims=True), 1e-8)
        bmat = np.stack([bn for _, bn in shift_pack], axis=1)
        null_max = (s2 @ bmat).max(axis=1) / float(s2.shape[1])
    else:
        for ok, bn in shift_pack:
            s2 = surr_all[:, ok]
            s2 = s2 - s2.mean(axis=1, keepdims=True)
            sd = np.maximum(s2.std(axis=1), 1e-8)
            null_max = np.maximum(null_max, (s2 @ bn) / (sd * float(bn.size)))
    p_search = float((1 + int(np.count_nonzero(null_max >= best_r))) / (n_s + 1)) if shift_pack else 1.0

    return {
        "valid": True,
        "shift_yx_px": [float(best_dy), float(best_dx)],
        "shift_yx_um": [round(float(best_dy * pitch_um), 3), round(float(best_dx * pitch_um), 3)],
        "r_peak": round(float(best_r), 4),
        "r_second_far": round(float(second_r), 4),
        "ambiguous_periodic": ambiguous_periodic,
        "cycle_err_um": round(cycle_err_um, 3),
        "p_null": round(p_null, 4),
        "center_yx_px": [0.5 * (y0 + y1), 0.5 * (x0 + x1)],
        # additions
        "p_null_search": round(p_search, 4),
        "null_search_q95": round(float(np.quantile(null_max, 0.95)), 4),
        "null_search_q99": round(float(np.quantile(null_max, 0.99)), 4),
        "null_search_mean": round(float(np.mean(null_max)), 4),
        "null_search_sd": round(float(np.std(null_max)), 4),
        "displacement_px": round(float(math.hypot(best_dy, best_dx)), 4),
        "r_at_zero": round(float(grid_r[max_lag, max_lag]), 4),
        "_grid_r": grid_r,
        "_max_lag": max_lag,
    }


def _r_at(m: Mapping[str, Any], shift_px: Sequence[float]) -> Optional[float]:
    ey, ex = int(round(shift_px[0])), int(round(shift_px[1]))
    ml = int(m["_max_lag"])
    if abs(ey) <= ml and abs(ex) <= ml:
        return round(float(m["_grid_r"][ey + ml, ex + ml]), 4)
    return None


def decide(t: Mapping[str, Mapping[str, Any]], pitch_um: float, target_box: Sequence[int], flank_tiles: Mapping[str, Sequence[int]],
           cfg: Mapping[str, Any] = R10.FROZEN_ROUND10_10_CONFIG, *, null_key: str = "p_null", alpha: float = 0.05,
           zero_guard_px: Optional[float] = None, strain: float = 0.0, use_near: bool = False,
           near_boxes: Optional[Mapping[str, Sequence[int]]] = None) -> dict[str, Any]:
    """The committed decision ladder on precomputed tile records; with the defaults it IS the committed ladder."""
    zmin, cyc = float(cfg["context_min_flank_zncc"]), float(cfg["context_max_cycle_err_um"])
    m_pL, m_pR, m_vL, m_vR, m_tgt = t["prop_L"], t["prop_R"], t["verif_L"], t["verif_R"], t["target"]

    def _zero(m: Mapping[str, Any]) -> bool:
        return bool(zero_guard_px is not None and float(m["displacement_px"]) <= float(zero_guard_px))

    def _sig(m: Mapping[str, Any]) -> bool:
        # the committed null gate always applies; a hardened variant adds the search-aware gate on top of it
        return bool(m["p_null"] <= 0.05 and (null_key == "p_null" or m[null_key] <= alpha))

    def _out(verdict: str, reason: str, **kw: Any) -> dict[str, Any]:
        return {"verdict": verdict, "reason": reason, "local_vs_context_err_um": kw.get("err"), "propagated_gap_uncertainty_um": kw.get("sig"), "uncertainty_used_um": kw.get("sig_eff")}

    prop_ok = (
        m_pL["valid"] and m_pR["valid"]
        and (not m_pL["ambiguous_periodic"]) and (not m_pR["ambiguous_periodic"])
        and m_pL["r_peak"] >= zmin and m_pR["r_peak"] >= zmin
        and m_pL["cycle_err_um"] <= cyc and m_pR["cycle_err_um"] <= cyc
        and _sig(m_pL) and _sig(m_pR)
    )
    if not prop_ok:
        return _out("ABSTAIN", "ABSTAIN_PROPOSAL_FLANKS_FAILED_OR_AMBIGUOUS")
    if _zero(m_pL) or _zero(m_pR):
        return _out("ABSTAIN", "ABSTAIN_ZERO_DISPLACEMENT_NOT_IDENTIFIABLE")

    def _interp(x_q: float) -> tuple[float, float]:
        xL, xR = m_pL["center_yx_px"][1], m_pR["center_yx_px"][1]
        tt = (x_q - xL) / max(xR - xL, 1.0)
        return (float((1.0 - tt) * m_pL["shift_yx_px"][0] + tt * m_pR["shift_yx_px"][0]), float((1.0 - tt) * m_pL["shift_yx_px"][1] + tt * m_pR["shift_yx_px"][1]))

    x_vL = 0.5 * (flank_tiles["verif_L"][2] + flank_tiles["verif_L"][3])
    x_vR = 0.5 * (flank_tiles["verif_R"][2] + flank_tiles["verif_R"][3])
    pred_vL, pred_vR = _interp(x_vL), _interp(x_vR)
    verif_ok = (
        m_vL["valid"] and m_vR["valid"]
        and (not m_vL["ambiguous_periodic"]) and (not m_vR["ambiguous_periodic"])
        and m_vL["r_peak"] >= zmin and m_vR["r_peak"] >= zmin
        and _sig(m_vL) and _sig(m_vR)
    )
    if not verif_ok:
        return _out("ABSTAIN", "ABSTAIN_INDEPENDENT_VERIF_CHECKPOINTS_FAILED")
    if _zero(m_vL) or _zero(m_vR):
        return _out("ABSTAIN", "ABSTAIN_ZERO_DISPLACEMENT_NOT_IDENTIFIABLE")
    err_vL = math.hypot(m_vL["shift_yx_px"][0] - pred_vL[0], m_vL["shift_yx_px"][1] - pred_vL[1]) * pitch_um
    err_vR = math.hypot(m_vR["shift_yx_px"][0] - pred_vR[0], m_vR["shift_yx_px"][1] - pred_vR[1]) * pitch_um
    flank_diff = math.hypot(m_pR["shift_yx_px"][0] - m_pL["shift_yx_px"][0], m_pR["shift_yx_px"][1] - m_pL["shift_yx_px"][1]) * pitch_um
    sigma_gap = round(math.hypot(max(err_vL, err_vR), 0.35 * flank_diff), 3)
    if max(err_vL, err_vR) > float(cfg["context_max_verif_pred_err_um"]) or sigma_gap > 20.0:
        return _out("ABSTAIN", "ABSTAIN_GAP_DEFORMATION_OR_KINK_UNCERTAINTY_EXCEEDED", sig=sigma_gap)
    if use_near:
        # H3b: two checkpoints next to the target, gated and used like the committed verification checkpoints
        assert near_boxes is not None
        m_nL, m_nR = t["near_L"], t["near_R"]
        near_ok = (
            m_nL["valid"] and m_nR["valid"]
            and (not m_nL["ambiguous_periodic"]) and (not m_nR["ambiguous_periodic"])
            and m_nL["r_peak"] >= zmin and m_nR["r_peak"] >= zmin
            and _sig(m_nL) and _sig(m_nR)
        )
        if not near_ok:
            return _out("ABSTAIN", "ABSTAIN_NEAR_CHECKPOINTS_FAILED", sig=sigma_gap)
        if _zero(m_nL) or _zero(m_nR):
            return _out("ABSTAIN", "ABSTAIN_ZERO_DISPLACEMENT_NOT_IDENTIFIABLE", sig=sigma_gap)
        errs = [err_vL, err_vR]
        for m_n, key in ((m_nL, "near_L"), (m_nR, "near_R")):
            pn = _interp(0.5 * (near_boxes[key][2] + near_boxes[key][3]))
            errs.append(math.hypot(m_n["shift_yx_px"][0] - pn[0], m_n["shift_yx_px"][1] - pn[1]) * pitch_um)
        sigma_gap = round(math.hypot(max(errs), 0.35 * flank_diff), 3)
        if max(errs) > float(cfg["context_max_verif_pred_err_um"]) or sigma_gap > 20.0:
            return _out("ABSTAIN", "ABSTAIN_DEFORMATION_OBSERVED_NEXT_TO_TARGET", sig=sigma_gap)
    if not m_tgt["valid"]:
        return _out("ABSTAIN", "ABSTAIN_LOCAL_TARGET_TORN_OR_INSUFFICIENT_TISSUE", sig=sigma_gap)
    x_tgt = 0.5 * (target_box[2] + target_box[3])
    pred_tgt = _interp(x_tgt)
    tgt_err = math.hypot(m_tgt["shift_yx_px"][0] - pred_tgt[0], m_tgt["shift_yx_px"][1] - pred_tgt[1]) * pitch_um
    if m_tgt["ambiguous_periodic"] or m_tgt["r_peak"] < zmin or (not _sig(m_tgt)) or m_tgt["cycle_err_um"] > cyc:
        return _out("ABSTAIN", "ABSTAIN_SWITCHED_OR_UNCORRELATED_LOCAL_CENTER", err=round(float(tgt_err), 3), sig=sigma_gap)
    if _zero(m_tgt):
        return _out("ABSTAIN", "ABSTAIN_ZERO_DISPLACEMENT_NOT_IDENTIFIABLE", err=round(float(tgt_err), 3), sig=sigma_gap)
    d_gap_um = min(abs(x_tgt - x_vL), abs(x_vR - x_tgt)) * pitch_um
    sig_eff = math.hypot(sigma_gap, float(strain) * d_gap_um) if strain > 0.0 else sigma_gap
    r_exp = _r_at(m_tgt, pred_tgt)
    kw = {"err": round(float(tgt_err), 3), "sig": sigma_gap, "sig_eff": round(float(sig_eff), 3)}
    if tgt_err - sig_eff > R10.SYNTH_TRUTH_TOL_UM:
        return _out("CONTRADICT", "CONTRADICT_LOCAL_CENTER_JUMPED_RELATIVE_TO_CONTEXT", **kw)
    if tgt_err + sig_eff <= R10.SYNTH_TRUTH_TOL_UM and (r_exp is not None and r_exp >= 0.25):
        return _out("SUPPORT", "SUPPORTED_CONTEXT_VERIFIED_AND_LOCAL_CENTER_CONSISTENT", **kw)
    return _out("ABSTAIN", "ABSTAIN_LOCAL_CENTER_UNCERTAINTY_STRADDLES_25UM", **kw)


def near_checkpoint_boxes(pitch_um: float, target_box: Sequence[int], shape: Sequence[int]) -> dict[str, tuple[int, int, int, int]]:
    """The two tiles nearest to the target whose DoG + search halo shares no raw pixel with the target's."""
    r_dog, max_lag = _halo(pitch_um)
    pad = r_dog + max_lag
    y0, y1, x0, x1 = (int(v) for v in target_box)
    wdt = x1 - x0
    xl1 = x0 - 2 * pad          # right edge of the left tile: its halo ends where the target's begins
    xr0 = x1 + 2 * pad
    assert xl1 - wdt - pad >= 0 and xr0 + wdt + pad <= int(shape[1])
    return {"near_L": (y0, y1, xl1 - wdt, xl1), "near_R": (y0, y1, xr0, xr0 + wdt)}


def evaluate_with_shadow(la_2d: np.ndarray, lb_2d: np.ndarray, va_2d: np.ndarray, vb_2d: np.ndarray, pitch_um: float, target_box: Sequence[int],
                         flank_tiles: Mapping[str, Sequence[int]], *, surrogate_seed: int, dev_ns: int, n_search_null: int = 999) -> dict[str, Any]:
    """Committed verifier + the hardened variants.  Raises if the re-implementation does not reproduce it."""
    res = R10.evaluate_surrounded_context_pair_v1010(la_2d, lb_2d, va_2d, vb_2d, pitch_um, tuple(target_box), {k: tuple(v) for k, v in flank_tiles.items()}, surrogate_seed=int(surrogate_seed))
    near_boxes = near_checkpoint_boxes(pitch_um, target_box, la_2d.shape)
    kw_m = {"surrogate_seed": int(surrogate_seed), "dev_ns": int(dev_ns), "n_search_null": int(n_search_null)}
    tiles: dict[str, dict[str, Any]] = {name: match_tile(la_2d, lb_2d, va_2d, vb_2d, pitch_um, flank_tiles[name], **kw_m) for name in TILE_KEYS}
    tiles["target"] = match_tile(la_2d, lb_2d, va_2d, vb_2d, pitch_um, target_box, **kw_m)
    for name in NEAR_KEYS:
        tiles[name] = match_tile(la_2d, lb_2d, va_2d, vb_2d, pitch_um, near_boxes[name], **kw_m)
    # raw-pixel disjointness of the near checkpoints from the target (same construction as the committed check)
    r_dog, max_lag = _halo(pitch_um)
    pad = r_dog + max_lag
    t_lo, t_hi = int(target_box[2]) - pad, int(target_box[3]) + pad
    for name in NEAR_KEYS:
        n_lo, n_hi = near_boxes[name][2] - pad, near_boxes[name][3] + pad
        assert n_hi <= t_lo or n_lo >= t_hi, (name, near_boxes[name], target_box)
    # (1) tile records: every tile the committed function returned must be reproduced exactly
    n_checked = 0
    for name, key in (("prop_L", "prop_L"), ("prop_R", "prop_R"), ("verif_L", "verif_L"), ("verif_R", "verif_R"), ("target", "local_target")):
        com = res.get(key)
        if not isinstance(com, dict):
            continue
        mine = tiles[name]
        n_checked += 1
        if not com.get("valid", False):
            assert not mine["valid"] and mine.get("reason") == com.get("reason"), (name, com, mine.get("reason"))
            continue
        for f in _COMMITTED_TILE_FIELDS:
            assert mine[f] == com[f], f"tile {name} field {f}: {mine[f]} vs committed {com[f]}"
    out: dict[str, Any] = {"committed": res, "tiles": tiles, "near_boxes": near_boxes, "variants": {}, "tiles_checked_against_committed": n_checked}
    for vk, kw in VARIANTS.items():
        out["variants"][vk] = decide(tiles, pitch_um, target_box, flank_tiles, near_boxes=near_boxes, **kw)
    # (2) the re-implemented ladder with the committed settings must reproduce the committed verdict and reason
    v0 = out["variants"]["V0"]
    assert (v0["verdict"], v0["reason"]) == (res["context_verified_local_anchor_verdict"], res["reason"]), (v0, res["context_verified_local_anchor_verdict"], res["reason"])
    assert v0["local_vs_context_err_um"] == res.get("local_vs_context_err_um") and v0["propagated_gap_uncertainty_um"] == res.get("propagated_gap_uncertainty_um"), (v0, res.get("local_vs_context_err_um"), res.get("propagated_gap_uncertainty_um"))
    # (3) every variant may only turn a committed decision into an abstention
    for vk, d in out["variants"].items():
        assert d["verdict"] in ("ABSTAIN", v0["verdict"]), (vk, d, v0)
    return out
