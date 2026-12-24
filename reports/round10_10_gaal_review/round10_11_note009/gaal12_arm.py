"""Arm layers for the Note 009 batteries (`0.00 CU`, CPU only, in-process shadows; no repository file is modified).

Note 008 fixed what the candidate arm is.  This module stacks those pieces on the untouched frozen evaluator and
reports the verdict after every layer, so that each battery can be scored for each layer separately:

  layer `exp1010`   the committed `evaluate_exp1010_physical_anchor_shadow`, exactly as committed (reference);
  layer `x11`       + whitening-free covariance bound where the committed envelope raises (see below)
                    + leave-one-quadrant-out held-out anchor (rule `CVQ`) + abstention on the linear bound
                      (both from the frozen prototype `gaal11_shadow_repairs.py`, unchanged);
  layer `x11g`      + the minimum-displacement gate of Note 008 section 2.3: abstain when the fitted total
                      displacement is below `1.00` voxel pitch;
  layer `x12`       + the outer-station span-consistency guard prototyped for Note 009 (only when a guard
                      specification file exists beside this module; see `load_span_spec` and reading 3 below).

A CONTRADICT that survives is an UNCERTIFIED PROPOSAL VETO under Note 008 Decision 9; the reason string is relabelled
(`VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED`) and nothing else about it changes.  No layer can add a decision.

MY READINGS OF NOTE 008 WHERE THE TEXT LEAVES A CHOICE (stated here because the code is where they take effect)

  1. The covariance bound.  Note 008 writes the bound as `B + (A - B)_+`.  I use it ONLY where the committed
     `loewner_psd_upper_envelope` raises its own `AssertionError`, and keep the committed envelope everywhere else.
     Replacing the envelope outright would change every committed interval (neither bound dominates the other), and
     that is a larger change than "the evaluator must not die".  If the whitening-free bound fails the same
     positive-semidefinite check the row abstains with `ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD`.  The reference layer
     `exp1010` always reports what the COMMITTED code does: when the committed envelope raised during a call, the
     call is repeated without the fallback and that outcome (an exception, as a rule) is what `exp1010` shows.

  2. The gate statistic.  Note 008 writes `median ||F(u) - u||` over the fit's landmarks.  The committed anchor
     already computes `median ||F^-1(G(u)) - u||` (`median_phys_total_shift_um`), the displacement of the fitted map
     against the PHYSICAL pairing `G` along the normal, and that is the statistic the figures quoted in Notes 007
     and 008 rest on (false SUPPORTs at `0.40 - 0.62` voxel).  The two agree on flat charts with an identity
     pairing; they differ when the two charts are sampled differently (the `1.08` destination pitch of cells 2 and
     3), where `F(u) - u` contains the chart mismatch and is not a displacement of the papyrus.  The gate uses the
     committed anchor statistic; the forward-map statistic is computed and reported beside it on every row.

  3. The span guard compares the frozen stencil with stencils that use FEWER outer stations.  The number of
     stations the frozen run actually realised is what counts (the frozen loop can stop early); the reduced runs
     ask for one and two stations fewer than that.  What the guard reads is the SPAN RATIO of each reduced run:
     the fraction by which the fitted displacement changes, divided by the fraction by which the span of the
     demixing stencil changes (`span_prediction`).  A real displacement gives a ratio near zero, a structure
     drifting sideways along the normal a ratio near one.  The reduced runs re-fit the transition width, and the
     span depends on it, so each run's own width enters the prediction.  The span is computed from a plain
     logistic at the recorded mean station depths; the evaluator averages the logistic over its sampling stencil,
     so this is an approximation, chosen because it needs nothing but the evaluator's recorded outputs.
     (This reading was added after the design replay had run: the replay wrote the columns the ratio is made of,
     and `n9_arm_ratio_check.py` confirms that this module reproduces them.)

Nothing here draws entropy.  Every evaluation is seeded by the caller.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW_DIR = HERE.parent
DEV_DIR = REVIEW_DIR / "round10_11_dev"
PINNED_DIR = REVIEW_DIR / "pinned_rerun"
if str(DEV_DIR) not in sys.path:
    sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402  (puts the frozen review directory and `src/` on sys.path)

if str(PINNED_DIR) not in sys.path:
    sys.path.append(str(PINNED_DIR))  # at the END: only for modules that exist nowhere else (dev10 world builder)

G = C.G

import gaal11_noise_repair as NR  # noqa: E402
import gaal11_shadow_repairs as X  # noqa: E402
import vesuvius_lab.round10_6_registration as R6  # noqa: E402
import vesuvius_lab.round10_10_registration as R10  # noqa: E402

RESERVED_ROOTS = (1070000, 1080000)  # guard constants only; never instantiated
DEC = ("SUPPORT", "CONTRADICT")
GATE_VOXELS = 1.00
REASON_GATE = "ABSTAIN_TOTAL_DISPLACEMENT_BELOW_ONE_VOXEL_CONTACT_GUARD"
REASON_VETO = "VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED"
REASON_PSD = "ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD"
REASON_SPAN_INCONSISTENT = "ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_DISPLACEMENT"
REASON_SPAN_UNAVAILABLE = "ABSTAIN_OUTER_STATION_SPAN_CHECK_UNAVAILABLE"
SPAN_SPEC_FILE = HERE / "n9_span_guard_spec.json"
N_NULL_REDUCED = 2  # the reduced-stencil runs need the fit only; the operator null is not read from them
DROPS = (1, 2)  # one and two outer stations fewer than the frozen run realised
PF_MIN = 0.05  # below this the two stencils have nearly the same predicted span and no span ratio is formed
SPAN_STATS = ("span_ratio", "along_rel", "span_pred")  # per reduced run; `span_ratio` is what the guard reads

_FROZEN_CFG = R10.FROZEN_ROUND10_10_CONFIG
assert int(_FROZEN_CFG["m3_max_extra_outer_stations"]) == 3, "the frozen stencil asks for three extra outer stations"
_FROZEN_ENVELOPE = R6.loewner_psd_upper_envelope
PSD_STATE: dict[str, Any] = {"committed_raised": 0, "fallback_used": 0, "fallback_failed": 0, "last_message": None}


class EnvelopeNonPSD(Exception):
    """The whitening-free bound failed its own positive-semidefinite check (named abstention, never a crash)."""


def refuse_reserved(*vals: int) -> None:
    """Refuse either reserved validation root in any position of an entropy tuple."""
    for v in vals:
        if int(v) in RESERVED_ROOTS:
            raise ValueError(f"reserved validation root {int(v)} must remain unspent")


# ----------------------------------------------------------------------------------------------------------------
# 1. whitening-free covariance bound, used only where the committed envelope raises
# ----------------------------------------------------------------------------------------------------------------


def whitening_free_bound(A: np.ndarray, B: np.ndarray, eps: float) -> tuple[np.ndarray, dict[str, float], bool]:
    """`M = B_reg + (A_reg - B_reg)_+`, with the committed eigenvalue floor and the committed tolerance."""
    A_sym = 0.5 * (np.asarray(A, dtype=np.float64) + np.asarray(A, dtype=np.float64).T)
    B_sym = 0.5 * (np.asarray(B, dtype=np.float64) + np.asarray(B, dtype=np.float64).T)
    ev_a, vec_a = np.linalg.eigh(A_sym)
    ev_b, vec_b = np.linalg.eigh(B_sym)
    da, db = np.maximum(ev_a, float(eps)), np.maximum(ev_b, float(eps))
    A_reg = (vec_a * da) @ vec_a.T
    B_reg = (vec_b * db) @ vec_b.T
    A_reg, B_reg = 0.5 * (A_reg + A_reg.T), 0.5 * (B_reg + B_reg.T)
    D = 0.5 * ((A_reg - B_reg) + (A_reg - B_reg).T)
    ev_d, vec_d = np.linalg.eigh(D)
    M = B_reg + (vec_d * np.maximum(ev_d, 0.0)) @ vec_d.T
    M = 0.5 * (M + M.T)
    diff_a = 0.5 * ((M - A_reg) + (M - A_reg).T)
    diff_b = 0.5 * ((M - B_reg) + (M - B_reg).T)
    min_a = float(np.min(np.linalg.eigvalsh(diff_a)))
    min_b = float(np.min(np.linalg.eigvalsh(diff_b)))
    scale = max(float(np.max(da)), float(np.max(db)), 1.0)
    tol = -1e-7 * scale
    audit = {
        "min_eig_minus_A": round(min_a, 12), "min_eig_minus_B": round(min_b, 12), "min_quad_minus_A": round(min_a, 12), "min_quad_minus_B": round(min_b, 12),
        "trace_A": round(float(np.trace(A_reg)), 6), "trace_B": round(float(np.trace(B_reg)), 6), "trace_env": round(float(np.trace(M)), 6),
        "whitening_free_fallback": 1.0,
    }
    return M, audit, bool(np.all(np.isfinite(M)) and min_a >= tol and min_b >= tol)


def _envelope_with_fallback(A: np.ndarray, B: np.ndarray, *, eps: float = 1e-12, n_random_probes: int = 32):
    try:
        return _FROZEN_ENVELOPE(A, B, eps=eps, n_random_probes=n_random_probes)
    except AssertionError as exc:
        PSD_STATE["committed_raised"] += 1
        PSD_STATE["last_message"] = str(exc)[:200]
        M, audit, ok = whitening_free_bound(A, B, eps)
        if not ok:
            PSD_STATE["fallback_failed"] += 1
            raise EnvelopeNonPSD(f"whitening-free bound not PSD: {audit}") from exc
        PSD_STATE["fallback_used"] += 1
        return M, audit


def install_psd_fallback() -> None:
    R6.loewner_psd_upper_envelope = _envelope_with_fallback


def remove_psd_fallback() -> None:
    R6.loewner_psd_upper_envelope = _FROZEN_ENVELOPE


# ----------------------------------------------------------------------------------------------------------------
# 2. fitted total displacement, as a vector, from what the tap captured
# ----------------------------------------------------------------------------------------------------------------


def displacement_stats(cap: Mapping[str, Any]) -> dict[str, Any]:
    """Displacement of the fitted total map `F` on the anchor's landmarks, from the arrays the frozen code used.

    `inv`   `F^-1(G(u)) - u`  the committed anchor's statistic, here also as a vector (median per component);
    `fwd`   `F(u) - u`        the statistic as Note 008 writes it;
    `rel`   `F(u) - G(u)`     the forward map against the physical pairing.
    """
    if "anchor_args" not in cap:
        return {"available": False, "why": "anchor stage not reached"}
    (la, lb, ma_a, mb_a, s_src, s_dst, prop, dst_rc_perp, orig_geom, _n_orig, th_full, uv_o, uv_s, _bgv) = cap["anchor_args"]
    th = np.asarray(th_full, dtype=np.float64).ravel()
    uv_orig = np.asarray(uv_o, dtype=np.float64).ravel()
    s_uv = max(float(uv_s), 1e-6)
    M_d = np.array([[th[2], th[3]], [th[4], th[5]]], dtype=np.float64) / s_uv
    t_d = np.array([th[0], th[1]], dtype=np.float64) - M_d @ uv_orig
    A_F = np.asarray(prop.affine_A, dtype=np.float64) + M_d
    t_F = np.asarray(prop.trans_um, dtype=np.float64).ravel() + t_d
    det_F = float(np.linalg.det(A_F))
    if (not np.isfinite(det_F)) or det_F <= float(_FROZEN_CFG["physical_anchor_min_det_F"]):
        return {"available": False, "why": "degenerate total map"}
    ma_b, mb_b = np.asarray(ma_a, dtype=bool), np.asarray(mb_a, dtype=bool)
    rr_p, cc_p, ok_p = dst_rc_perp
    m_base = np.asarray(orig_geom, dtype=bool) & ma_b & np.asarray(ok_p, dtype=bool)
    v_b_perp, ok_uv_g = R10._bilinear_map_array_at_rc_b(s_dst.uv_coords_um, s_dst.valid_mask & mb_b, rr_p, cc_p, ok_p, m_base)
    lb_at_g, ok_lb_g = R10._bilinear_map_array_at_rc_b(lb, mb_b, rr_p, cc_p, ok_p, m_base)
    m_cand = m_base & ok_uv_g & ok_lb_g & np.isfinite(la) & np.isfinite(lb_at_g)
    if not np.any(m_cand):
        return {"available": False, "why": "no anchor landmarks"}
    ay, ax = np.where(m_cand)
    q_a = (v_b_perp[ay, ax] - t_F[None, :]) @ np.linalg.inv(A_F).T
    rr_a, cc_a = s_src.uv_to_rc(q_a)
    _, ok_finv = R10._fast_bilinear_sample_single(np.where(ma_b, la, 0.0), ma_b, rr_a, cc_a)
    if not np.any(ok_finv):
        return {"available": False, "why": "no anchor landmarks after the inverse map"}
    u = np.asarray(s_src.uv_coords_um, dtype=np.float64)[ay[ok_finv], ax[ok_finv]]
    g = v_b_perp[ay[ok_finv], ax[ok_finv]]
    inv = q_a[ok_finv] - u
    fwd = u @ A_F.T + t_F[None, :] - u
    rel = u @ A_F.T + t_F[None, :] - g
    out: dict[str, Any] = {"available": True, "n_landmarks": int(u.shape[0]), "det_F": round(det_F, 6)}
    for name, v in (("inv", inv), ("fwd", fwd), ("rel", rel)):
        out[f"{name}_med_norm_um"] = float(np.median(np.linalg.norm(v, axis=1)))
        mv = np.median(v, axis=0)
        out[f"{name}_med_u_um"], out[f"{name}_med_v_um"] = float(mv[0]), float(mv[1])
    rep = (cap.get("anchor_out") or {}).get("median_phys_total_shift_um")
    if rep is not None:  # the committed anchor reported its statistic: this re-computation must agree with it
        assert abs(float(rep) - out["inv_med_norm_um"]) <= 6e-5, (rep, out["inv_med_norm_um"])
    return out


def fit_forward_stat(cap: Mapping[str, Any], src_uv: np.ndarray) -> Optional[float]:
    """`median ||F(u) - u||` over the FIT's retained landmarks, the statistic exactly as Note 008 section 2.3 writes it."""
    if "inner_out" not in cap or "anchor_args" not in cap:
        return None
    fit = cap["inner_out"]["fit"]
    if not fit.get("valid", False):
        return None
    lm = cap["inner_args"][7]
    prop = cap["inner_args"][6]
    fm = np.asarray(fit["fitted_orig_mask_2d"], dtype=bool)
    if not np.any(fm):
        return None
    uv = np.asarray(src_uv, dtype=np.float64)[fm]
    th = np.asarray(fit["theta_phys"], dtype=np.float64).ravel()
    un = (uv - np.asarray(lm["uv_origin_phys"], dtype=np.float64).ravel()) / max(float(lm["uv_scale_phys"]), 1e-6)
    d = np.stack([th[0] + th[2] * un[:, 0] + th[3] * un[:, 1], th[1] + th[4] * un[:, 0] + th[5] * un[:, 1]], axis=1)
    A_P = np.asarray(prop.affine_A, dtype=np.float64)
    t_P = np.asarray(prop.trans_um, dtype=np.float64).ravel()
    f = uv @ (A_P - np.eye(2)).T + t_P[None, :] + d
    return float(np.median(np.linalg.norm(f, axis=1)))


# ----------------------------------------------------------------------------------------------------------------
# 3. the frozen evaluator, with the tap, at the frozen stencil and at reduced stencils
# ----------------------------------------------------------------------------------------------------------------


def _frozen_eval(vs: Any, sa0: Any, sb0: Any, tgt: np.ndarray, prop: Any, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    assert R10._evaluate_m3_profile_inner_on_demixed is X._tap_inner and R10.check_physical_anchor_total_map_consistency is X._tap_anchor, "install the tap first"
    X.CAPTURE.clear()
    try:
        rec = R10.evaluate_exp1010_physical_anchor_shadow(vs, sa0, sb0, tgt, prop, **kw)
        cap = dict(X.CAPTURE)
    finally:
        X.CAPTURE.clear()
    return rec, cap


def _reduced_eval(k_extra: int, vs: Any, sa0: Any, sb0: Any, tgt: np.ndarray, prop: Any, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """The untouched evaluator with the number of extra outer stations rebound in this process (restored afterwards)."""
    R10.FROZEN_ROUND10_10_CONFIG = {**_FROZEN_CFG, "m3_max_extra_outer_stations": int(k_extra)}
    try:
        return _frozen_eval(vs, sa0, sb0, tgt, prop, **kw)
    finally:
        R10.FROZEN_ROUND10_10_CONFIG = _FROZEN_CFG


def plain_logistic_span(nu: Sequence[float], w: Optional[float]) -> Optional[float]:
    """Span over which a demixing stencil extrapolates, in voxels of TOTAL separation between the two sides.

    Outer stations at half-separations `nu_i` from the interface see a fraction `p_i = 1 / (1 + exp(nu_i / w))` of
    the other sheet.  The frozen evaluator removes it with weights `c = X (X'X)^-1 [1, 0]`, `X = [1, p_i]` (they sum
    to one and cancel `p`).  A structure that drifts sideways by `s` per voxel along the normal is displaced by
    `s * nu_i` at station `i`, so the demixed pair shows it displaced by `s * L` with `L = sum_i c_i * 2 nu_i`.
    """
    nu = [float(x) for x in nu]
    if len(nu) < 2 or w is None or float(w) <= 0.0:
        return None
    pw = np.array([1.0 / (1.0 + math.exp(min(60.0, x / float(w)))) for x in nu], dtype=np.float64)
    X = np.column_stack([np.ones(len(nu), dtype=np.float64), pw])
    XtX = X.T @ X
    if abs(float(np.linalg.det(XtX))) < 1e-14:
        return None
    c = X @ np.linalg.solve(XtX, np.array([1.0, 0.0], dtype=np.float64))
    return float(np.sum(c * 2.0 * np.asarray(nu, dtype=np.float64)))


def span_prediction(nu: Sequence[float], w_frozen: Optional[float], w_reduced: Optional[float], drop: int) -> Optional[float]:
    """`1 - L(k) / L`: the fraction by which a span-proportional displacement changes when `drop` stations are removed.

    The reduced stencil is the first `len(nu) - drop` stations of the frozen one, at the width the reduced run fitted.
    """
    nu = [float(x) for x in nu]
    if len(nu) - int(drop) < 2:
        return None
    l_frozen, l_reduced = plain_logistic_span(nu, w_frozen), plain_logistic_span(nu[: len(nu) - int(drop)], w_reduced)
    return None if (l_frozen is None or l_reduced is None or abs(l_frozen) < 1e-9) else 1.0 - l_reduced / l_frozen


def load_span_spec() -> Optional[dict[str, Any]]:
    """The guard's frozen parameters, or `None` while the guard is still being designed (statistics only)."""
    if not SPAN_SPEC_FILE.exists():
        return None
    spec = json.loads(SPAN_SPEC_FILE.read_text(encoding="utf-8"))
    assert float(spec["pf_min"]) == PF_MIN, "the guard was frozen with another pf_min than this module computes with"
    return spec


def span_guard_decision(st: Mapping[str, Any], spec: Mapping[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """`(keep, reason, detail)` for one decided row.  `st` holds the reduced-stencil statistics of that row.

    The specification lists tests.  Each names a drop (`1` or `2` stations fewer), a statistic and a limit; the row
    is kept only if every test is available and within its limit.  A test is unavailable when its statistic could
    not be formed (the reduced run gave no fit, too few stations would remain, or the two stencils have nearly the
    same predicted span); the row then abstains, or the test is skipped, as the specification says for that test.
    Every test is evaluated; a statistic above its limit is reported in preference to an unavailable one.
    """
    detail: dict[str, Any] = {}
    exceeded, unavailable = False, False
    for t in spec["tests"]:
        key = f"drop{int(t['drop'])}_{t['statistic']}"
        val = st.get(key)
        if val is None:
            detail[key] = "unavailable"
            unavailable = unavailable or str(t.get("unavailable", "abstain")) == "abstain"
            continue
        detail[key] = round(float(val), 4)
        exceeded = exceeded or float(val) > float(t["limit"])
    if exceeded:
        return False, REASON_SPAN_INCONSISTENT, detail
    if unavailable:
        return False, REASON_SPAN_UNAVAILABLE, detail
    return True, "", detail


def _round(x: Any, n: int = 4) -> Any:
    return None if x is None else round(float(x), n)


def run_arm(
    vs: Any, sa0: Any, sb0: Any, tgt: np.ndarray, prop: Any, *, mode: str, surrogate_seed: int,
    src_buffered_mask: Any, dst_buffered_mask: Any, n_null: int, stencil_policy: str = "x11g_decided",
    span_spec: Optional[Mapping[str, Any]] = None, noise_diag: bool = True,
) -> dict[str, Any]:
    """One evaluation, every layer.  `mode` is the noise estimate (`FROZEN`, `N1N2` or `NX`, frozen prototype).

    With `mode = "FROZEN"` and `noise_diag = False` the noise prototype is not loaded into the call at all: the
    frozen evaluator runs exactly as in the flat batteries of Notes 006 and 007 (no estimator diagnostics).

    `stencil_policy` says when the reduced-stencil runs are made: `never`; `x11g_decided` (only when the gated arm
    still decides: what the guard needs); `exp1010_decided` (whenever the frozen evaluator decides, so that the guard
    can also be read against `exp1010` alone); `anchor_stage` (every row that reached the anchor: design work).
    """
    assert stencil_policy in ("never", "x11g_decided", "exp1010_decided", "anchor_stage")
    pitch = float(vs["pitch_um"])
    kw = dict(surrogate_seed=int(surrogate_seed), src_buffered_mask=src_buffered_mask, dst_buffered_mask=dst_buffered_mask)
    X.install_tap()
    install_psd_fallback()
    box: dict[str, Any] = {}

    def _body(vs_w: Any, sa0_: Any, sb0_: Any, tgt_: Any, prop_: Any) -> None:
        psd_before = int(PSD_STATE["committed_raised"])
        fb_before = int(PSD_STATE["fallback_used"])
        ev_exc, psd_abstain = None, False
        try:
            rec, cap = _frozen_eval(vs_w, sa0_, sb0_, tgt_, prop_, n_null=int(n_null), **kw)
        except EnvelopeNonPSD as exc:
            rec, cap, psd_abstain = {"verdict": "ABSTAIN", "reason": REASON_PSD}, {}, True
            ev_exc = f"EnvelopeNonPSD: {str(exc)[:160]}"
        except Exception as exc:  # noqa: BLE001  (counted and reported, never hidden)
            rec, cap = {"verdict": "EXCEPTION", "reason": "EVALUATOR_RAISED_" + type(exc).__name__}, {}
            ev_exc = f"{type(exc).__name__}: {str(exc)[:200]}"
        box["noise_diag"] = dict(NR.DIAG)
        psd_raised = int(PSD_STATE["committed_raised"]) - psd_before
        box["psd_committed_raised_n"] = psd_raised
        box["psd_fallback_used_n"] = int(PSD_STATE["fallback_used"]) - fb_before
        committed = (str(rec["verdict"]), str(rec["reason"]), ev_exc)
        if psd_raised > 0:  # what the COMMITTED code does on this row: repeat the call without the fallback
            remove_psd_fallback()
            try:
                rec_c, _ = _frozen_eval(vs_w, sa0_, sb0_, tgt_, prop_, n_null=int(n_null), **kw)
                committed = (str(rec_c["verdict"]), str(rec_c["reason"]), None)
            except Exception as exc:  # noqa: BLE001
                committed = ("EXCEPTION", "EVALUATOR_RAISED_" + type(exc).__name__, f"{type(exc).__name__}: {str(exc)[:200]}")
            finally:
                install_psd_fallback()
        box.update(rec=rec, cap=cap, ev_exc=ev_exc, psd_abstain=psd_abstain, committed=committed)

        if rec["verdict"] == "EXCEPTION" or psd_abstain:
            sh = {"verdict": "ABSTAIN", "reason": REASON_PSD if psd_abstain else "ABSTAIN_EVALUATOR_EXCEPTION", "decision_removed": False, "anchor_stage_reached": False}
        else:
            sh = X.shadow_from_capture(rec, cap)
            if sh["verdict"] == "ABSTAIN" and rec["verdict"] in DEC and any(e.get("type") == "EnvelopeNonPSD" for e in (sh.get("fold_fit_exceptions") or [])):
                sh["reason"] = REASON_PSD
        box["sh"] = sh
        disp = displacement_stats(cap)
        box["disp"] = disp
        box["fwd_fit"] = fit_forward_stat(cap, sa0_.uv_coords_um)

        d_gate = (rec.get("physical_anchor_audit") or {}).get("median_phys_total_shift_um")
        v11, r11 = str(sh["verdict"]), str(sh["reason"])
        v11g, r11g = v11, r11
        if v11 in DEC:
            assert d_gate is not None, "a signed decision carries the anchor's displacement statistic"
            if float(d_gate) < GATE_VOXELS * pitch:
                v11g, r11g = "ABSTAIN", REASON_GATE
        box.update(d_gate=d_gate, v11=v11, r11=r11, v11g=v11g, r11g=r11g)

        want = {"never": False, "x11g_decided": v11g in DEC, "exp1010_decided": str(rec["verdict"]) in DEC, "anchor_stage": bool(disp.get("available"))}[stencil_policy]
        st: dict[str, Any] = {"computed": bool(want)}
        if want:
            ps3 = rec.get("profile_summary") or {}
            n3 = int(ps3.get("n_outer_stations") or 0)
            nu3 = [float(x) for x in (ps3.get("nu_outer_means_vx") or [])]
            st["n_outer_frozen"] = n3
            for drop in DROPS:
                k_extra = n3 - 1 - drop
                pre = f"drop{drop}_"
                if k_extra < 1 or not disp.get("available"):
                    st[pre + "why_unavailable"] = "fewer than two outer stations would remain" if k_extra < 1 else "no displacement at the frozen stencil"
                    continue
                try:
                    rec_r, cap_r = _reduced_eval(k_extra, vs_w, sa0_, sb0_, tgt_, prop_, n_null=N_NULL_REDUCED, **kw)
                except Exception as exc:  # noqa: BLE001
                    st[pre + "why_unavailable"] = f"reduced run raised {type(exc).__name__}: {str(exc)[:120]}"
                    continue
                ps_r = rec_r.get("profile_summary") or {}
                pa_r = rec_r.get("physical_anchor_audit") or {}
                st[pre + "n_outer"] = ps_r.get("n_outer_stations")
                st[pre + "reason"] = str(rec_r["reason"])
                st[pre + "w_hat"] = ps_r.get("w_hat")
                st[pre + "nu_outer_means_vx"] = ps_r.get("nu_outer_means_vx")
                st[pre + "anchor_consistent"] = pa_r.get("consistent")
                dr = displacement_stats(cap_r)
                if not dr.get("available"):
                    st[pre + "why_unavailable"] = "reduced run produced no fit: " + str(rec_r["reason"])
                    continue
                if int(ps_r.get("n_outer_stations") or 0) != n3 - drop:
                    st[pre + "why_unavailable"] = f"reduced run realised {ps_r.get('n_outer_stations')} outer stations, not {n3 - drop}"
                    continue
                du = disp["inv_med_u_um"] - dr["inv_med_u_um"]
                dv = disp["inv_med_v_um"] - dr["inv_med_v_um"]
                st[pre + "inv_med_norm_um"] = dr["inv_med_norm_um"]
                st[pre + "inv_med_u_um"], st[pre + "inv_med_v_um"] = dr["inv_med_u_um"], dr["inv_med_v_um"]
                st[pre + "vec_diff_um"] = float(np.hypot(du, dv))
                st[pre + "mag_diff_um"] = float(disp["inv_med_norm_um"] - dr["inv_med_norm_um"])
                # component of the change along the frozen displacement (positive: the displacement grows with the span)
                nrm = float(np.hypot(disp["inv_med_u_um"], disp["inv_med_v_um"]))
                st[pre + "along_diff_um"] = float((du * disp["inv_med_u_um"] + dv * disp["inv_med_v_um"]) / nrm) if nrm > 1e-9 else 0.0
                st[pre + "rel_diff"] = float(st[pre + "vec_diff_um"] / nrm) if nrm > 1e-9 else None
                # the span ratio: the change of the fitted displacement over the change the stencil's span predicts
                ar = float(st[pre + "along_diff_um"] / nrm) if nrm > 1e-9 else None
                pf = span_prediction(nu3, ps3.get("w_hat"), ps_r.get("w_hat"), drop) if ar is not None else None
                st[pre + "along_rel"], st[pre + "span_pred"] = ar, pf
                if ar is not None and pf is not None and abs(pf) >= PF_MIN:
                    st[pre + "span_ratio"] = float(ar / pf)
                else:
                    st[pre + "why_unavailable"] = ("no span ratio: the two stencils have nearly the same predicted span" if (ar is not None and pf is not None)
                                                   else "no span ratio: the span of a stencil could not be computed")
        box["st"] = st

    try:
        if mode == "FROZEN" and not noise_diag:
            NR.DIAG.clear()
            _body(vs, sa0, sb0, tgt, prop)
        else:
            NR.evaluate_mode(mode, lambda vs_w, a, b, t, p: _body(vs_w, a, b, t, p), vs, sa0, sb0, tgt, prop)
    finally:
        remove_psd_fallback()

    rec, sh, disp, st = box["rec"], box["sh"], box["disp"], box["st"]
    v11g, r11g = box["v11g"], box["r11g"]
    v12, r12, span_detail, span_applied = v11g, r11g, None, False
    if span_spec is not None and v11g in DEC:
        assert st.get("computed"), "the guard needs the reduced-stencil statistics of every row it judges"
        keep, why, span_detail = span_guard_decision(st, span_spec)
        span_applied = True
        if not keep:
            v12, r12 = "ABSTAIN", why

    def _lab(v: str, r: str) -> str:
        return REASON_VETO if v == "CONTRADICT" else r

    pa = rec.get("physical_anchor_audit") or {}
    ps = rec.get("profile_summary") or {}
    lq = sh.get("loqo") or {}
    pq = lq.get("pooled_heldout_anchor") or {}
    fx = sh.get("fold_fit_exceptions") or []
    nd = box["noise_diag"]
    row: dict[str, Any] = {
        "noise_mode": mode, "pitch_um": pitch,
        "exp1010_verdict": box["committed"][0], "exp1010_reason": box["committed"][1], "evaluator_exception": box["committed"][2],
        "exp1010_psdfb_verdict": str(rec["verdict"]), "exp1010_psdfb_reason": str(rec["reason"]),
        "psd_committed_raised_n": box["psd_committed_raised_n"], "psd_fallback_used_n": box["psd_fallback_used_n"],
        "x11_verdict": box["v11"], "x11_reason": _lab(box["v11"], box["r11"]),
        "x11g_verdict": v11g, "x11g_reason": _lab(v11g, r11g),
        "x12_verdict": v12, "x12_reason": _lab(v12, r12), "span_guard_applied": span_applied,
        "span_detail": None if span_detail is None else json.dumps(span_detail, sort_keys=True),
        "anchor_stage": bool(sh.get("anchor_stage_reached")), "anchor_outcome": pa.get("outcome"), "anchor_consistent": pa.get("consistent"),
        "anchor_unexpl_frac": pa.get("unexpl_frac"), "anchor_odd_corr": pa.get("odd_corr"), "anchor_direct_corr": pa.get("direct_bg_afinv_corr"), "anchor_z_obs_odd": pa.get("z_obs_odd"),
        "d_gate_um": box["d_gate"], "d_gate_vx": None if box["d_gate"] is None else round(float(box["d_gate"]) / pitch, 4),
        "gate_below_one_voxel": None if box["d_gate"] is None else bool(float(box["d_gate"]) < GATE_VOXELS * pitch),
        "d_inv_med_norm_um": _round(disp.get("inv_med_norm_um")), "d_inv_med_u_um": _round(disp.get("inv_med_u_um")), "d_inv_med_v_um": _round(disp.get("inv_med_v_um")),
        "d_fwd_med_norm_um": _round(disp.get("fwd_med_norm_um")), "d_rel_med_norm_um": _round(disp.get("rel_med_norm_um")), "d_fwd_fit_landmarks_um": _round(box["fwd_fit"]),
        "lin_frob": sh.get("lin_frob"), "lin_bound_active": sh.get("linear_bound_active"),
        "cvq_available": sh.get("crossfit_available"), "cvq_pass": sh.get("rule_CVQ_pass"), "cvq_unexpl_frac": pq.get("unexpl_frac"), "cvq_odd_corr": pq.get("odd_corr"),
        "cvq_median_total_shift_um": pq.get("median_phys_total_shift_um"),
        "fold_fit_exceptions_n": len(fx), "fold_fit_exception_first": None if not fx else f"{fx[0]['where']}|{fx[0]['type']}|{fx[0]['message']}"[:200],
        "n_outer_stations": ps.get("n_outer_stations"), "w_hat": ps.get("w_hat"), "w_lo": ps.get("w_lo"), "w_hi": ps.get("w_hi"),
        "nu_outer_means_vx": None if ps.get("nu_outer_means_vx") is None else "|".join(str(x) for x in ps["nu_outer_means_vx"]),
        "bg_var_committed_over_calibrated": _round(nd.get("committed_inflation_factor")), "rho_hat": _round(nd.get("rho_hat")),
        "stencil_stats_computed": bool(st.get("computed")),
    }
    for k in ("error_estimate_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "error_ci_low_um", "error_ci_high_um", "n_original_eligible", "n_final_fitted",
              "n_ray_continuity_kept", "lost_from_original_frac", "n_eff", "p_out_op_null", "corr_at_proposal", "corr_peak", "winning_channel"):
        row[k] = rec.get(k)
    for drop in DROPS:
        pre = f"drop{drop}_"
        for k in ("n_outer", "reason", "w_hat", "anchor_consistent", "why_unavailable"):
            row[pre + k] = st.get(pre + k)
        for k in ("inv_med_norm_um", "inv_med_u_um", "inv_med_v_um", "vec_diff_um", "mag_diff_um", "along_diff_um", "rel_diff"):
            row[pre + k] = _round(st.get(pre + k), 5)
        row[pre + "nu_outer_means_vx"] = None if st.get(pre + "nu_outer_means_vx") is None else "|".join(str(x) for x in st[pre + "nu_outer_means_vx"])
        for k in SPAN_STATS:
            row[pre + k] = _round(st.get(pre + k), 5)
    return row


ARM_COLS = (
    "noise_mode", "pitch_um", "exp1010_verdict", "exp1010_reason", "evaluator_exception", "exp1010_psdfb_verdict", "exp1010_psdfb_reason",
    "psd_committed_raised_n", "psd_fallback_used_n", "x11_verdict", "x11_reason", "x11g_verdict", "x11g_reason", "x12_verdict", "x12_reason",
    "span_guard_applied", "span_detail", "anchor_stage", "anchor_outcome", "anchor_consistent", "anchor_unexpl_frac", "anchor_odd_corr", "anchor_direct_corr",
    "anchor_z_obs_odd", "d_gate_um", "d_gate_vx", "gate_below_one_voxel", "d_inv_med_norm_um", "d_inv_med_u_um", "d_inv_med_v_um", "d_fwd_med_norm_um",
    "d_rel_med_norm_um", "d_fwd_fit_landmarks_um", "lin_frob", "lin_bound_active", "cvq_available", "cvq_pass", "cvq_unexpl_frac", "cvq_odd_corr",
    "cvq_median_total_shift_um", "fold_fit_exceptions_n", "fold_fit_exception_first", "n_outer_stations", "w_hat", "w_lo", "w_hi", "nu_outer_means_vx",
    "bg_var_committed_over_calibrated", "rho_hat", "stencil_stats_computed", "error_estimate_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um",
    "error_ci_low_um", "error_ci_high_um", "n_original_eligible", "n_final_fitted", "n_ray_continuity_kept", "lost_from_original_frac", "n_eff", "p_out_op_null",
    "corr_at_proposal", "corr_peak", "winning_channel",
    *[f"drop{d}_{k}" for d in DROPS for k in ("n_outer", "reason", "w_hat", "anchor_consistent", "why_unavailable", "inv_med_norm_um", "inv_med_u_um", "inv_med_v_um",
                                                "vec_diff_um", "mag_diff_um", "along_diff_um", "rel_diff")],
    *[f"drop{d}_{k}" for d in DROPS for k in ("nu_outer_means_vx", *SPAN_STATS)],  # appended, so that the columns the design replay wrote keep their order
)
LAYERS = (("exp1010", "exp1010_verdict"), ("x11", "x11_verdict"), ("x11g", "x11g_verdict"), ("x12", "x12_verdict"))


def is_false_decision(verdict: str, truth_class: str) -> bool:
    """The committed rule: on a known shift a decision is false when its sign is wrong; elsewhere any decision is."""
    if truth_class in ("CORRECT", "WRONG"):
        return bool((verdict == "SUPPORT" and truth_class != "CORRECT") or (verdict == "CONTRADICT" and truth_class != "WRONG"))
    return bool(verdict in DEC)


def is_false_support(verdict: str, truth_class: str) -> bool:
    """Note 008 Decision 9: the primary safety count. A SUPPORT of anything but a correct proposal."""
    return bool(verdict == "SUPPORT" and truth_class != "CORRECT")


def write_rows_csv(path: Path, rows: list[dict[str, Any]], cols: tuple) -> str:
    import csv

    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(cols), lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    return G.sha256_file(path)


def module_digests(names_dirs: Mapping[str, Path]) -> dict[str, str]:
    return {n: G.sha256_file(Path(d) / n) for n, d in names_dirs.items()}
