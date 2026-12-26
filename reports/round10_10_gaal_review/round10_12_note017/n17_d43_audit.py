"""Note 017, step 2: the zero-entropy audit of Decision 43 (Note 016 section 2 and section 3 item 2).

Only seen worlds are rebuilt here: slots of root 1069700, namespace 10697005, whose rows are committed in Notes 013 and 015.
Every rebuilt observation is compared with its committed row (volume digest and observation digest); a slot that did not match
would be a new world and stops the run.  No new entropy is drawn: the noise volume of a slot is regenerated from the slot's own
seed tuple, exactly as the builder draws it.  0.00 CU, local CPU.

Parts
  tables    counts from the committed row tables (expectations X1 and X9)
  validate  four units replayed with the covariance function instrumented but unchanged: the rows must equal the committed
            rows, my copy of the Stage 6 arithmetic must equal what the evaluator reports, and the covariance of the smoothed
            fields must equal a brute-force computation
  run       the 96 units of the 16 parents of Stage 3a (cells 2, 3, 10, 14, 16, 19) and the two regression slots of Decision 40,
            with `_joint_multistation_pair_cov` replaced by the covariance of the smoothed fields under the code's own noise
            model (`--mode smoothed`, the audit's counterfactual); every layer of the arm is re-run.  `--mode oracle` puts in
            the covariance of the smoothed fields under the law the builder drew the noise from, with the true voxel variance:
            a diagnostic no evaluator could compute, kept apart
  analyse   the tables of the audit and the reading of each expectation

How the function is replaced: `vesuvius_lab.round10_10_registration._joint_multistation_pair_cov` is rebound inside this
process only (nothing under `src/` is touched).  The replacement sees the same arguments as the original.

Run (from this folder, single-threaded BLAS, -B -W error::RuntimeWarning):
  python -B -W error::RuntimeWarning n17_d43_audit.py tables
  python -B -W error::RuntimeWarning n17_d43_audit.py validate --workers 4
  python -B -W error::RuntimeWarning n17_d43_audit.py run --workers 7 [--mode smoothed|oracle]
  python -B -W error::RuntimeWarning n17_d43_audit.py analyse
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = REVIEW.parents[1]
N13 = REVIEW / "round10_11_note013"
N15 = REVIEW / "round10_11_note015"
for p in (str(REPO / "src"), str(REVIEW), str(N13)):
    if p not in sys.path:
        sys.path.insert(0, p)

STEM = "n17_d43"
ROOT, NS = 1069700, 10697005  # the rehearsal root and the namespace that holds all 64 parents of Schedule B: seen worlds
RESERVED = (1070000, 1080000)
PARENTS = (0, 5, 10, 15, 19, 22, 25, 28, 35, 38, 41, 44, 48, 53, 58, 63)
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped", "F6_low_snr_faint")
PITCHES = (8.64, 9.362)
CELLS = (2, 3, 10, 14, 16, 19)
EXTRA_SLOTS = ((43, "F4_bandpass_warped", 9.362, (14,)), (4, "F4_bandpass_warped", 8.64, (14,)))
VALIDATE_UNITS = ((0, "F3_voronoi_cellular", 8.64), (10, "F4_bandpass_warped", 9.362), (41, "F6_low_snr_faint", 8.64), (38, "F3_voronoi_cellular", 9.362))
ARM = {"n_null": 99, "noise_mode": "NX", "stencil_policy": "x11g_decided", "x13c_limit": 0.25, "gate_voxels": 1.00, "include_baseline_exp1010": True, "include_pair_line_shadow": True}
BACKEND, MUST_RESOLVE_TO, TEXTURE_BACKEND = "auto", "rust", "python"
LAT = {"chart_samples_on_voxel_centres": "on_centres", "chart_samples_half_way_between_voxels": "half_way"}
COMBOS = (("on_centres", "A_to_B"), ("on_centres", "B_to_A"), ("half_way", "A_to_B"), ("half_way", "B_to_A"))
LAYERS = ("baseline_exp1010", "exp1010_psdfb", "x11", "x11g", "x13c", "x13c_oneratio")
EVEN_REASON = "ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER"
ODD_REASON = "ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE"
EXPECT = HERE / "n17_d43_expectations.json"
UNITS_DIR = HERE / "_d43_units"

STATE: dict[str, Any] = {"mode": None, "installed": False, "debug": False}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha(p: Path) -> str:
    return sha(Path(p).read_bytes())


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, default=_default) + "\n", encoding="utf-8", newline="\n")


def _default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def is_false(verdict: Any, truth: str) -> bool:
    return (verdict == "SUPPORT" and truth != "CORRECT") or (verdict == "CONTRADICT" and truth == "CORRECT")


# ---------------------------------------------------------------------------------------------------------------------
# the committed rows
# ---------------------------------------------------------------------------------------------------------------------
TABLES = ((N13 / "n13_stage3a_rows.csv", N13 / "n13_stage3a_rows_schema.json"), (N15 / "n15_stage3b_rows_B1.csv", N15 / "n15_stage3b_rows_schema.json"),
          (N15 / "n15_stage3b_rows_B2.csv", N15 / "n15_stage3b_rows_schema.json"), (N15 / "n15_stage3b_rows_B3.csv", N15 / "n15_stage3b_rows_schema.json"))


def read_committed(columns: Optional[Sequence[str]] = None, parents: Optional[Sequence[int]] = None) -> list[dict[str, Any]]:
    conv = {"bool": lambda s: {"True": True, "False": False}[s], "int": int, "float": float, "str": str, "json": json.loads}
    out: list[dict[str, Any]] = []
    want = None if parents is None else {str(int(p)) for p in parents}
    for path, schema_path in TABLES:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))["columns"]
        cols = list(schema) if columns is None else [c for c in columns if c in schema]
        with path.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if want is not None and r["parent_idx"] not in want:
                    continue
                out.append({c: (None if r[c] == "" else conv[schema[c]](r[c])) for c in cols})
    return out


def key_of_row(r: dict[str, Any]) -> tuple:
    return (int(r["parent_idx"]), str(r["family"]), int(r["cell"]), round(float(r["pitch_um"]), 3), int(r["obs_index_in_slot"]))


# ---------------------------------------------------------------------------------------------------------------------
# part: tables
# ---------------------------------------------------------------------------------------------------------------------
def part_tables() -> None:
    cols = ["parent_idx", "family", "cell", "pitch_um", "lattice_position", "noise_model", "direction", "sample_pitch_b_factor", "realized_truth_class", "obs_index_in_slot"]
    for lay in LAYERS:
        cols += [f"{lay}_verdict", f"{lay}_reason"]
    cols += ["rho_hat", "p_out_op_null", "corr_peak", "bg_var_committed_over_calibrated"]
    rows = read_committed(cols)
    pos = [r for r in rows if r["family"] in FAMILIES]
    out: dict[str, Any] = {"what": "Note 017, step 2, part `tables`: counts from the committed row tables of Notes 013 and 015 (64 parents of 1069700|10697005). Nothing rebuilt. 0.00 CU.",
                           "tables": {p.name: file_sha(p) for p, _ in TABLES}, "rows_read": len(rows), "rows_of_the_three_positive_families": len(pos),
                           "order_of_the_four_combinations": [f"{a} {b}" for a, b in COMBOS]}

    def combo(r: dict[str, Any]) -> tuple:
        return (LAT[r["lattice_position"]], r["direction"])

    uneq = [r for r in pos if abs(float(r["sample_pitch_b_factor"]) - 1.08) < 1e-9]
    eq = [r for r in pos if abs(float(r["sample_pitch_b_factor"]) - 1.0) < 1e-9]
    out["positive_family_rows_at_unequal_chart_pitch"] = len(uneq)
    out["positive_family_rows_at_equal_chart_pitch"] = len(eq)
    blk: dict[str, Any] = {}
    for lay in LAYERS:
        d: dict[str, Any] = {"rows": [], "signed": [], "support": [], "veto": [], "false_decisions": [], "even_profile_reason": [], "odd_profile_reason": [],
                             "cell14_rows": [], "cell14_signed": [], "cell14_false_support": [], "cell14_veto": []}
        for cb in COMBOS:
            sub = [r for r in uneq if combo(r) == cb]
            v = [r[f"{lay}_verdict"] for r in sub]
            d["rows"].append(len(sub))
            d["signed"].append(sum(x in ("SUPPORT", "CONTRADICT") for x in v))
            d["support"].append(sum(x == "SUPPORT" for x in v))
            d["veto"].append(sum(x == "CONTRADICT" for x in v))
            d["false_decisions"].append(sum(is_false(r[f"{lay}_verdict"], r["realized_truth_class"]) for r in sub))
            d["even_profile_reason"].append(sum(r[f"{lay}_reason"] == EVEN_REASON for r in sub))
            d["odd_profile_reason"].append(sum(r[f"{lay}_reason"] == ODD_REASON for r in sub))
            c14 = [r for r in sub if int(r["cell"]) == 14]
            d["cell14_rows"].append(len(c14))
            d["cell14_signed"].append(sum(r[f"{lay}_verdict"] in ("SUPPORT", "CONTRADICT") for r in c14))
            d["cell14_false_support"].append(sum(r[f"{lay}_verdict"] == "SUPPORT" for r in c14))
            d["cell14_veto"].append(sum(r[f"{lay}_verdict"] == "CONTRADICT" for r in c14))
        blk[lay] = d
    out["unequal_chart_pitch_by_layer_and_combination"] = blk
    # reasons of the reference, by combination
    reasons: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for r in uneq:
        reasons[str(r["exp1010_psdfb_reason"]) if r["exp1010_psdfb_verdict"] == "ABSTAIN" else "(" + str(r["exp1010_psdfb_verdict"]) + ")"][COMBOS.index(combo(r))] += 1
    out["reference_reasons_at_unequal_chart_pitch"] = dict(sorted(reasons.items(), key=lambda kv: -sum(kv[1])))
    by_noise: dict[str, Any] = {}
    for nm in ("white", "correlated_gaussian_sigma_0p6_vx"):
        by_noise[nm] = {k: [sum(1 for r in uneq if r["noise_model"] == nm and combo(r) == cb and f(r)) for cb in COMBOS]
                        for k, f in (("rows", lambda r: True), ("signed", lambda r: r["exp1010_psdfb_verdict"] in ("SUPPORT", "CONTRADICT")),
                                     ("even_profile_reason", lambda r: r["exp1010_psdfb_reason"] == EVEN_REASON), ("odd_profile_reason", lambda r: r["exp1010_psdfb_reason"] == ODD_REASON))}
    out["reference_at_unequal_chart_pitch_by_noise_model"] = by_noise
    by_cell: dict[str, Any] = {}
    for c in sorted({int(r["cell"]) for r in pos}):
        sub_c = [r for r in pos if int(r["cell"]) == c]
        by_cell[str(c)] = {"chart_pitch_factor": float(sub_c[0]["sample_pitch_b_factor"]),
                           "rows": [sum(1 for r in sub_c if combo(r) == cb) for cb in COMBOS],
                           "signed": [sum(1 for r in sub_c if combo(r) == cb and r["exp1010_psdfb_verdict"] in ("SUPPORT", "CONTRADICT")) for cb in COMBOS],
                           "even_profile_reason": [sum(1 for r in sub_c if combo(r) == cb and r["exp1010_psdfb_reason"] == EVEN_REASON) for cb in COMBOS],
                           "odd_profile_reason": [sum(1 for r in sub_c if combo(r) == cb and r["exp1010_psdfb_reason"] == ODD_REASON) for cb in COMBOS]}
    out["reference_by_cell"] = by_cell
    d_eq = {k: [sum(1 for r in eq if combo(r) == cb and f(r)) for cb in COMBOS]
            for k, f in (("rows", lambda r: True), ("signed", lambda r: r["exp1010_psdfb_verdict"] in ("SUPPORT", "CONTRADICT")),
                         ("even_profile_reason", lambda r: r["exp1010_psdfb_reason"] == EVEN_REASON), ("odd_profile_reason", lambda r: r["exp1010_psdfb_reason"] == ODD_REASON))}
    d_eq_white = {k: [sum(1 for r in eq if r["noise_model"] == "white" and combo(r) == cb and f(r)) for cb in COMBOS]
                  for k, f in (("rows", lambda r: True), ("even_profile_reason", lambda r: r["exp1010_psdfb_reason"] == EVEN_REASON))}
    out["reference_at_equal_chart_pitch"] = d_eq
    out["reference_at_equal_chart_pitch_white_noise_only"] = d_eq_white
    means: dict[str, Any] = {}
    c14 = [r for r in uneq if int(r["cell"]) == 14]
    for k in ("rho_hat", "p_out_op_null", "corr_peak", "bg_var_committed_over_calibrated"):
        means[k] = [None if not (v := [float(r[k]) for r in c14 if combo(r) == cb and r[k] is not None]) else [round(float(np.mean(v)), 4), len(v)] for cb in COMBOS]
    out["cell14_means_of_row_columns_[mean,rows_with_a_value]"] = means
    # expectation X1
    ref = blk["exp1010_psdfb"]
    weaver = {"signed": [1710, 1256, 768, 1810], "even_profile_reason": [2905, 3985, 5076, 2550], "odd_profile_reason": [424, 774, 905, 423], "cell14_signed": [253, 139, 79, 283]}
    x1 = {k: {"weaver": v, "mine": ref[k], "equal": bool(ref[k] == v)} for k, v in weaver.items()}
    x1["cell14_false_support_mine"] = ref["cell14_false_support"]
    x1["cell14_veto_mine"] = ref["cell14_veto"]
    out["X1"] = {"reading": x1, "holds": bool(all(x1[k]["equal"] for k in weaver) and ref["cell14_false_support"] == [253, 139, 79, 280] and ref["cell14_veto"] == [0, 0, 0, 3])}
    sh = [d_eq["even_profile_reason"][i] / d_eq["rows"][i] for i in range(4)]
    out["X9"] = {"share_of_rows_with_the_even_profile_reason": [round(x, 4) for x in sh],
                 "half_way_over_on_centres": [round(sh[2] / sh[0], 3), round(sh[3] / sh[1], 3)],
                 "direction_difference_over_mean": [round(abs(sh[0] - sh[1]) / (0.5 * (sh[0] + sh[1])), 3), round(abs(sh[2] - sh[3]) / (0.5 * (sh[2] + sh[3])), 3)],
                 "holds": bool(sh[2] > sh[0] and sh[3] > sh[1] and abs(sh[0] - sh[1]) / (0.5 * (sh[0] + sh[1])) < 0.15 and abs(sh[2] - sh[3]) / (0.5 * (sh[2] + sh[3])) < 0.15)}
    out["expectations_file_sha256"] = file_sha(EXPECT)
    out["script_sha256"] = file_sha(Path(__file__))
    out["written_utc"] = utc()
    write_json(HERE / f"{STEM}_tables.json", out)
    for k in ("signed", "even_profile_reason", "odd_profile_reason", "cell14_signed", "cell14_false_support", "cell14_veto"):
        print(f"reference {k:24s}", ref[k])
    print("X1 holds:", out["X1"]["holds"], "| X9:", out["X9"])
    for lay in LAYERS:
        print(f"{lay:18s} signed {blk[lay]['signed']}  cell14 false SUPPORT {blk[lay]['cell14_false_support']}  false {blk[lay]['false_decisions']}")
    print("by noise:", json.dumps(by_noise))
    print("equal pitch:", json.dumps(d_eq), json.dumps(d_eq_white))


# ---------------------------------------------------------------------------------------------------------------------
# the covariance of the smoothed station fields
# ---------------------------------------------------------------------------------------------------------------------
def smoothing_matrix(mask: np.ndarray, sigma: float):
    """Rows and columns are the mask's pixels: smoothed[p] = sum_q g(p - q) field[q] / den[p], as the evaluator smooths."""
    from scipy import ndimage as ndi
    from scipy import sparse as sp

    radius = int(4.0 * float(sigma) + 0.5)
    g1 = np.exp(-0.5 * (np.arange(-radius, radius + 1, dtype=np.float64) / float(sigma)) ** 2)
    g1 /= g1.sum()
    den = np.maximum(ndi.gaussian_filter(mask.astype(np.float64), sigma=float(sigma), mode="constant", cval=0.0), 1e-12)
    ys, xs = np.nonzero(mask)
    n = ys.size
    idx = -np.ones(mask.shape, dtype=np.int64)
    idx[ys, xs] = np.arange(n)
    rr, cc, vv = [], [], []
    h, w = mask.shape
    base = np.arange(n)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            j = np.full(n, -1, dtype=np.int64)
            j[ok] = idx[yy[ok], xx[ok]]
            good = j >= 0
            rr.append(base[good])
            cc.append(j[good])
            vv.append(np.full(int(good.sum()), g1[dy + radius] * g1[dx + radius]) / den[ys[good], xs[good]])
    return sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(n, n)), ys, xs


def stencil_matrix(ids: np.ndarray, wts: np.ndarray, ys: np.ndarray, xs: np.ndarray, uniq: np.ndarray):
    from scipy import sparse as sp

    i = np.asarray(ids)[ys, xs]
    w = np.asarray(wts)[ys, xs].astype(np.float64)
    ok = (i >= 0) & (np.abs(w) > 0.0)
    rows = np.repeat(np.arange(ys.size), i.shape[1]).reshape(i.shape)[ok]
    cols = np.searchsorted(uniq, i[ok])
    return sp.csr_matrix((w[ok], (rows, cols)), shape=(ys.size, uniq.size))  # equal (row, column) pairs are summed


def gauss_filter_acf(sigma: float, max_lag: int) -> np.ndarray:
    """Autocorrelation at integer lags of white noise passed through scipy's truncated Gaussian filter (what the builder's correlated noise is)."""
    radius = int(4.0 * float(sigma) + 0.5)
    g = np.exp(-0.5 * (np.arange(-radius, radius + 1, dtype=np.float64) / float(sigma)) ** 2)
    g /= g.sum()
    full = np.correlate(g, g, mode="full")  # lags -2r .. 2r
    mid = full.size // 2
    out = np.zeros(max_lag + 1)
    for d in range(max_lag + 1):
        if mid + d < full.size:
            out[d] = full[mid + d] / full[mid]
    return out


def _spd(mat: np.ndarray) -> np.ndarray:
    ev, ec = np.linalg.eigh(0.5 * (mat + mat.T))
    ev = np.maximum(ev, max(float(np.max(ev)) * 1e-6, 1e-12))
    return (ec * ev[None, :]) @ ec.T


class SmoothedKernels:
    """The voxel-space kernels of the smoothed even and odd station fields, for one call of the covariance function."""

    def __init__(self, ids_a_list, wts_a_list, ids_b_list, wts_b_list, mask, vol_shape, sigma):
        self.n_st = len(ids_a_list)
        self.S, self.ys, self.xs = smoothing_matrix(np.asarray(mask, dtype=bool), float(sigma))
        self.n = self.ys.size
        allid = [np.asarray(a)[self.ys, self.xs].ravel() for a in list(ids_a_list) + list(ids_b_list)]
        uniq = np.unique(np.concatenate(allid))
        self.uniq = uniq[uniq >= 0]
        _, ny, nx = (int(v) for v in vol_shape)
        self.zyx = np.stack([self.uniq // (ny * nx), (self.uniq % (ny * nx)) // nx, self.uniq % nx], axis=1).astype(np.int64)
        self.CE, self.CO = [], []
        for k in range(self.n_st):
            wa = stencil_matrix(ids_a_list[k], wts_a_list[k], self.ys, self.xs, self.uniq)
            wb = stencil_matrix(ids_b_list[k], wts_b_list[k], self.ys, self.xs, self.uniq)
            self.CE.append((self.S @ (0.5 * (wb + wa))).tocsr())
            self.CO.append((self.S @ (0.5 * (wb - wa))).tocsr())

    def white(self, rows: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        """Mean over ALL pixels of the mask (or over `rows`) of c_j . c_k (unit voxel variance)."""
        ce = self.CE if rows is None else [m[rows] for m in self.CE]
        co = self.CO if rows is None else [m[rows] for m in self.CO]
        n = self.n if rows is None else int(np.asarray(rows).size)
        me = np.zeros((self.n_st, self.n_st))
        mo = np.zeros((self.n_st, self.n_st))
        for j in range(self.n_st):
            for k in range(j, self.n_st):
                me[j, k] = me[k, j] = float(ce[j].multiply(ce[k]).sum()) / n
                mo[j, k] = mo[k, j] = float(co[j].multiply(co[k]).sum()) / n
        return me, mo

    def boxed(self, rz_of_lag, rxy_of_offsets, n_landmarks: int = 128, rows: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray, dict]:
        """Mean over evenly spaced landmark pixels of c_j' R c_k with R(v, v') = rz(|dz|) * rxy(dy, dx), unit voxel variance."""
        if rows is None:
            step = max(1, self.n // int(n_landmarks))
            rows = np.arange(0, self.n, step)
        L = rows.size
        subs = [m[rows].tocoo() for m in self.CE + self.CO]
        tot_w = np.zeros(L)
        cy = np.zeros(L)
        cx = np.zeros(L)
        for m in subs:
            a = np.abs(m.data)
            np.add.at(tot_w, m.row, a)
            np.add.at(cy, m.row, a * self.zyx[m.col, 1])
            np.add.at(cx, m.row, a * self.zyx[m.col, 2])
        cy = np.rint(cy / np.maximum(tot_w, 1e-300)).astype(np.int64)
        cx = np.rint(cx / np.maximum(tot_w, 1e-300)).astype(np.int64)
        z0 = min(int(self.zyx[m.col, 0].min()) for m in subs)
        z1 = max(int(self.zyx[m.col, 0].max()) for m in subs)
        hw = max(int(max(np.abs(self.zyx[m.col, 1] - cy[m.row]).max(), np.abs(self.zyx[m.col, 2] - cx[m.row]).max())) for m in subs)
        side = 2 * hw + 1
        nz = z1 - z0 + 1
        dense = np.zeros((len(subs), L, nz, side * side))
        for i, m in enumerate(subs):
            dense[i, m.row, self.zyx[m.col, 0] - z0, (self.zyx[m.col, 1] - cy[m.row] + hw) * side + (self.zyx[m.col, 2] - cx[m.row] + hw)] = m.data
        zz = np.arange(nz)
        rz = np.asarray(rz_of_lag(np.abs(zz[:, None] - zz[None, :])), dtype=np.float64)
        oy, ox = np.divmod(np.arange(side * side), side)
        rxy = np.asarray(rxy_of_offsets(oy[:, None] - oy[None, :], ox[:, None] - ox[None, :]), dtype=np.float64)
        me = np.zeros((self.n_st, self.n_st))
        mo = np.zeros((self.n_st, self.n_st))
        for half, mat in ((0, me), (1, mo)):
            for k in range(self.n_st):
                t = np.einsum("zy,lya->lza", rz, dense[half * self.n_st + k], optimize=True) @ rxy
                for j in range(k + 1):
                    mat[j, k] = mat[k, j] = float(np.sum(dense[half * self.n_st + j] * t)) / L
        return me, mo, {"landmarks": int(L), "box_half_width_vx": int(hw), "box_layers": int(nz)}


def code_model_cov(sk: SmoothedKernels, bg_var: float, lambda_par_vx: float, lambda_perp_vx: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sigma_E, Sigma_O of the smoothed fields under the noise model `_joint_multistation_pair_cov` itself assumes."""
    use_corr = (lambda_perp_vx > 0.15) or (lambda_par_vx > 0.15)
    if not use_corr:
        me, mo = sk.white()
        info = {"model": "white", "landmarks": int(sk.n)}
    else:
        lp, ll = max(float(lambda_perp_vx), 0.15), max(float(lambda_par_vx), 0.15)
        me, mo, info = sk.boxed(lambda dz: np.exp(-dz / lp), lambda dy, dx: np.exp(-np.hypot(dy, dx) / ll))
        info["model"] = f"exponential lp={lp:.4f} ll={ll:.4f}"
    return _spd(me * float(bg_var)), _spd(mo * float(bg_var)), info


def oracle_cov(sk: SmoothedKernels, noise_model: str, true_var: float) -> tuple[np.ndarray, np.ndarray]:
    """Sigma_E, Sigma_O of the smoothed fields under the law the builder drew the noise from, with the true voxel variance."""
    if noise_model == "white":
        me, mo = sk.white()
    else:
        acf = gauss_filter_acf(0.6, 64)
        me, mo, _ = sk.boxed(lambda dz: acf[np.minimum(dz, 64)], lambda dy, dx: acf[np.minimum(np.abs(dy), 64)] * acf[np.minimum(np.abs(dx), 64)])
    return _spd(me * float(true_var)), _spd(mo * float(true_var))


# ---------------------------------------------------------------------------------------------------------------------
# my copy of the Stage 6 arithmetic (lines 747 to 795 of round10_10_registration.py), under any Sigma
# ---------------------------------------------------------------------------------------------------------------------
def stage6_inputs(loc: dict[str, Any], ids_a_list, wts_a_list, ids_b_list, wts_b_list, mask, vol_shape, sig_sm) -> dict[str, Any]:
    from scipy import ndimage as ndi
    from vesuvius_lab import round10_8_registration as r10_8
    from vesuvius_lab import round10_9_registration as r10_9

    n_st = len(ids_a_list)
    den_sm = np.maximum(ndi.gaussian_filter(mask.astype(np.float64), sigma=sig_sm, mode="constant", cval=0.0), 1e-12)

    def smooth(f: np.ndarray) -> np.ndarray:
        return (ndi.gaussian_filter(np.where(mask, f, 0.0), sigma=sig_sm, mode="constant", cval=0.0) / den_sm)[mask]

    es = np.stack([smooth(loc["E_list"][k]) for k in range(n_st)], axis=0)
    os_ = np.stack([smooth(loc["O_list"][k]) for k in range(n_st)], axis=0)
    w_grid = np.asarray(r10_8.PROFILE_W_GRID_10_8, dtype=np.float64)
    g_by_w = []
    for wf in w_grid:
        pa = np.stack([r10_9._stencil_avg_logistic_p(ids_a_list[k], wts_a_list[k], loc["mid0_um"], loc["n_common_0"], vol_shape, loc["pitch"], mask, float(wf), loc["origin_local"]) for k in range(n_st)], axis=0)
        pb = np.stack([r10_9._stencil_avg_logistic_p(ids_b_list[k], wts_b_list[k], loc["mid0_um"], loc["n_common_0"], vol_shape, loc["pitch"], mask, float(wf), loc["origin_local"]) for k in range(n_st)], axis=0)
        g_by_w.append(pb - pa)
    return {"n_st": n_st, "es": es, "os": os_, "w_grid": w_grid, "g_by_w": g_by_w, "cfg": loc["cfg"], "smooth": smooth}


def stage6_under(inp: dict[str, Any], sig_e: np.ndarray, sig_o: np.ndarray) -> dict[str, Any]:
    n_st, es, os_, cfg = inp["n_st"], inp["es"], inp["os"], inp["cfg"]
    z_even = np.array([float(np.var(es[k])) / max(float(sig_e[k, k]), 1e-12) for k in range(n_st)])
    z_odd = np.array([float(np.var(os_[k])) / max(float(sig_o[k, k]), 1e-12) for k in range(n_st)])
    se_inv, so_inv = np.linalg.inv(sig_e), np.linalg.inv(sig_o)
    ones = np.ones(n_st)
    e_mean = (ones @ se_inv @ es) / max(float(ones @ se_inv @ ones), 1e-12)
    e_res = es - e_mean[None, :]
    dof = max(float(n_st - 1), 1.0)
    gof_even = float(np.mean(np.sum(e_res * (se_inv @ e_res), axis=0))) / dof
    chi2 = np.empty(inp["w_grid"].size)
    for wi, g_w in enumerate(inp["g_by_w"]):
        sg = so_inv @ g_w
        d_hat = np.sum(sg * os_, axis=0) / np.maximum(np.sum(g_w * sg, axis=0), 1e-12)
        res_o = os_ - g_w * d_hat[None, :]
        chi2[wi] = float(np.mean(np.sum(res_o * (so_inv @ res_o), axis=0))) / dof
    best = int(np.argmin(chi2))
    gof_odd = float(chi2[best])
    nonmono = bool((z_odd[0] > float(cfg["m3_profile_odd_sig_z_thr"])) and (z_odd[1] < float(cfg["m3_profile_odd_collapse_ratio"]) * z_odd[0]) and (z_even[1] > float(cfg["m3_profile_even_persist_z_thr"])))
    even_nc = bool(gof_even > float(cfg["m3_profile_gof_ratio_max"]))
    odd_mm = bool((n_st >= 3) and (gof_odd > float(cfg["m3_profile_gof_ratio_max"])))
    pure_even = bool(float(np.max(z_odd)) <= float(cfg["m3_profile_odd_sig_z_thr"]))
    if pure_even:
        exit_ = "COMMON_TEXTURE_ONLY"
    elif nonmono:
        exit_ = "ODD_COLLAPSE"
    elif even_nc:
        exit_ = "EVEN_PROFILE"
    elif odd_mm:
        exit_ = "ODD_PROFILE"
    elif n_st - 1 == 1:
        exit_ = "SINGLE_OUTER_STATION"
    else:
        exit_ = "PASS"
    return {"gof_even": gof_even, "gof_odd": gof_odd, "w_hat": float(inp["w_grid"][best]), "z_even": z_even, "z_odd": z_odd, "exit": exit_}


def noise_only_stats(en: np.ndarray, on: np.ndarray, sig_e: np.ndarray, sig_o: np.ndarray) -> tuple[float, float]:
    """The even statistic of Stage 6 and a plain Mahalanobis mean for the odd field, on fields that hold the realised noise only."""
    n_st = en.shape[0]
    se_inv, so_inv = np.linalg.inv(sig_e), np.linalg.inv(sig_o)
    ones = np.ones(n_st)
    e_mean = (ones @ se_inv @ en) / max(float(ones @ se_inv @ ones), 1e-12)
    e_res = en - e_mean[None, :]
    g_e = float(np.mean(np.sum(e_res * (se_inv @ e_res), axis=0))) / max(float(n_st - 1), 1.0)
    g_o = float(np.mean(np.sum(on * (so_inv @ on), axis=0))) / float(n_st)
    return g_e, g_o


def vec(a: Any, n: int = 6) -> str:
    return "|".join(repr(round(float(x), n)) for x in np.asarray(a).ravel())


# ---------------------------------------------------------------------------------------------------------------------
# the two hooks
# ---------------------------------------------------------------------------------------------------------------------
def install_hooks(mode: str, debug: bool = False) -> None:
    from vesuvius_lab import round10_10_registration as r10_10

    if STATE["installed"]:
        assert STATE["mode"] == mode
        return
    assert mode in ("code", "smoothed", "oracle")
    orig_cov = r10_10._joint_multistation_pair_cov
    orig_eval = r10_10.evaluate_exp1010_physical_anchor_shadow
    assert orig_cov.__module__ == "vesuvius_lab.round10_9_registration" and orig_cov.__name__ == "_joint_multistation_pair_cov"
    STATE.update({"mode": mode, "installed": True, "debug": bool(debug), "orig_cov": orig_cov, "orig_eval": orig_eval, "eval_idx": 0, "cur_eval": None, "calls": [], "evals": [], "debug_checks": [], "hook_errors": []})

    def cov_hook(ids_a_list, wts_a_list, ids_b_list, wts_b_list, mask_2d, vol_shape_zyx, bg_var, smooth_sigma_px, lambda_par_vx=0.0, lambda_perp_vx=0.0):
        se_c, so_c = orig_cov(ids_a_list, wts_a_list, ids_b_list, wts_b_list, mask_2d, vol_shape_zyx, bg_var, smooth_sigma_px, lambda_par_vx=lambda_par_vx, lambda_perp_vx=lambda_perp_vx)
        loc = sys._getframe(1).f_locals  # the evaluator's frame: read only
        try:
            return instrumented(se_c, so_c, loc, ids_a_list, wts_a_list, ids_b_list, wts_b_list, mask_2d, vol_shape_zyx, bg_var, smooth_sigma_px, lambda_par_vx, lambda_perp_vx)
        except BaseException:  # the arm turns an exception of the evaluator into a row; a failure of my own code must never become one
            import traceback

            STATE["hook_errors"].append(traceback.format_exc())
            raise

    def instrumented(se_c, so_c, loc, ids_a_list, wts_a_list, ids_b_list, wts_b_list, mask_2d, vol_shape_zyx, bg_var, smooth_sigma_px, lambda_par_vx, lambda_perp_vx):
        t0 = time.perf_counter()
        mask = np.asarray(mask_2d, dtype=bool)
        n_st = len(ids_a_list)
        rec: dict[str, Any] = {"eval_idx": STATE["cur_eval"], "k_extra": int(loc["cfg"]["m3_max_extra_outer_stations"]), "n_null": int(loc["n_null"]), "bg_source": str(loc["nuis"].get("bg_source")),
                               "n_st": n_st, "n_common": int(mask.sum()), "bg_var": float(bg_var), "lambda_par_vx": float(lambda_par_vx), "lambda_perp_vx": float(lambda_perp_vx)}
        is_main = bool(STATE["cur_eval"] == 0)
        mode_now = STATE["mode"]
        world = STATE["world"]
        if mask.sum() == 0:
            raise RuntimeError("the covariance function was called on an empty mask")
        if mode_now != "code" or is_main:
            sk = SmoothedKernels(ids_a_list, wts_a_list, ids_b_list, wts_b_list, mask, vol_shape_zyx, smooth_sigma_px)
        if mode_now == "smoothed" or is_main:
            se_x, so_x, info = code_model_cov(sk, float(bg_var), float(lambda_par_vx), float(lambda_perp_vx))
            rec["smoothed_model"] = info["model"]
            rec["diag_e_code"], rec["diag_o_code"] = vec(np.diag(se_c), 10), vec(np.diag(so_c), 10)
            rec["diag_e_smoothed"], rec["diag_o_smoothed"] = vec(np.diag(se_x), 10), vec(np.diag(so_x), 10)
        if mode_now == "oracle" or is_main:
            se_t, so_t = oracle_cov(sk, world["noise_model"], world["true_var"])
        if is_main:
            se_0, so_0 = orig_cov(ids_a_list, wts_a_list, ids_b_list, wts_b_list, mask_2d, vol_shape_zyx, bg_var, smooth_sigma_px, lambda_par_vx=0.0, lambda_perp_vx=0.0)  # the code's own matrices had it estimated no lateral length
            rec["diag_e_code_lambda0"], rec["diag_o_code_lambda0"] = vec(np.diag(se_0), 10), vec(np.diag(so_0), 10)
            inp = stage6_inputs(loc, ids_a_list, wts_a_list, ids_b_list, wts_b_list, mask, vol_shape_zyx, float(smooth_sigma_px))
            for tag, (se, so) in (("code", (se_c, so_c)), ("smoothed", (se_x, so_x)), ("oracle", (se_t, so_t))):
                s6 = stage6_under(inp, se, so)
                rec.update({f"gof_even_{tag}": s6["gof_even"], f"gof_odd_{tag}": s6["gof_odd"], f"w_hat_{tag}": s6["w_hat"], f"exit_{tag}": s6["exit"],
                            f"z_even_{tag}": vec(s6["z_even"], 5), f"z_odd_{tag}": vec(s6["z_odd"], 5)})
            rec["diag_e_oracle"], rec["diag_o_oracle"] = vec(np.diag(se_t), 10), vec(np.diag(so_t), 10)
            # numerators that do not depend on any Sigma
            es, os_ = inp["es"], inp["os"]
            rec["var_es_by_station"], rec["var_os_by_station"] = vec(np.var(es, axis=1), 10), vec(np.var(os_, axis=1), 10)
            rec["even_residual_mean_square_equal_weights"] = float(np.mean(np.sum((es - es.mean(axis=0, keepdims=True)) ** 2, axis=0)) / max(n_st - 1, 1))
            ols = []
            for g_w in inp["g_by_w"]:
                d = np.sum(g_w * os_, axis=0) / np.maximum(np.sum(g_w * g_w, axis=0), 1e-12)
                ols.append(float(np.mean(np.sum((os_ - g_w * d[None, :]) ** 2, axis=0)) / max(n_st - 1, 1)))
            rec["odd_residual_mean_square_equal_weights"] = float(min(ols))
            # the realised noise of the seen world through the same stencils and the same smoothing
            nf = world["noise_flat"]

            def field(ids, wts):
                i = np.asarray(ids)
                return np.sum(np.where(i >= 0, np.asarray(wts, dtype=np.float64) * nf[np.where(i >= 0, i, 0)], 0.0), axis=-1)

            en = np.stack([inp["smooth"](0.5 * (field(ids_b_list[k], wts_b_list[k]) + field(ids_a_list[k], wts_a_list[k]))) for k in range(n_st)], axis=0)
            on = np.stack([inp["smooth"](0.5 * (field(ids_b_list[k], wts_b_list[k]) - field(ids_a_list[k], wts_a_list[k]))) for k in range(n_st)], axis=0)
            rec["noise_second_moment_e"], rec["noise_second_moment_o"] = vec(np.mean(en * en, axis=1), 10), vec(np.mean(on * on, axis=1), 10)
            for tag, (se, so) in (("code", (se_c, so_c)), ("smoothed", (se_x, so_x)), ("oracle", (se_t, so_t))):
                ge, go = noise_only_stats(en, on, se, so)
                rec[f"noise_only_even_{tag}"], rec[f"noise_only_odd_{tag}"] = ge, go
            rec["true_var"] = float(world["true_var"])
            if STATE["debug"] and not STATE.get("debug_done_this_unit"):
                STATE["debug_done_this_unit"] = True
                STATE["debug_checks"].append(debug_checks(sk, inp, loc, mask, float(smooth_sigma_px), float(lambda_par_vx)))
        rec["seconds_hook"] = round(time.perf_counter() - t0, 4)
        STATE["calls"].append(rec)
        if mode_now == "smoothed":
            return se_x, so_x
        if mode_now == "oracle":
            return se_t, so_t
        return se_c, so_c

    def eval_hook(*args, **kwargs):
        i = STATE["eval_idx"]
        STATE["eval_idx"] = i + 1
        STATE["cur_eval"] = i
        try:
            rec = orig_eval(*args, **kwargs)
        finally:
            STATE["cur_eval"] = None
        ps = rec.get("profile_summary") or {}
        STATE["evals"].append({"eval_idx": i, "n_null": kwargs.get("n_null"), "verdict": rec.get("verdict"), "reason": rec.get("reason"), "gof_even_joint": ps.get("gof_even_joint"), "gof_odd_joint": ps.get("gof_odd_joint"),
                               "w_hat": ps.get("w_hat"), "z_even": ps.get("z_even"), "z_odd": ps.get("z_odd"), "n_stations_total": ps.get("n_stations_total")})
        return rec

    r10_10._joint_multistation_pair_cov = cov_hook
    r10_10.evaluate_exp1010_physical_anchor_shadow = eval_hook


def debug_checks(sk: SmoothedKernels, inp: dict[str, Any], loc: dict[str, Any], mask: np.ndarray, sig_sm: float, lam_par: float) -> dict[str, Any]:
    """Three checks of the machinery on a real call: the smoothing matrix, the boxed quadratic form against brute force, white against boxed."""
    out: dict[str, Any] = {}
    # 1. my smoothing matrix against scipy's filter, on the evaluator's own even field of station 0
    e0 = np.asarray(loc["E_list"][0], dtype=np.float64)
    out["smoothing_matrix_max_abs_difference"] = float(np.max(np.abs(sk.S @ e0[sk.ys, sk.xs] - inp["smooth"](e0))))
    # 2. the boxed route against a dense brute-force quadratic form, on 12 landmarks, exponential model and the Gaussian-filter law
    rows = np.arange(0, sk.n, max(1, sk.n // 12))[:12]
    acf = gauss_filter_acf(0.6, 64)
    zyx = sk.zyx.astype(np.float64)
    worst = 0.0
    for name, rz, rxy, dense_r in (
        ("exponential", lambda dz: np.exp(-dz / 0.6), lambda dy, dx: np.exp(-np.hypot(dy, dx) / 0.9),
         lambda a, b: np.exp(-np.abs(a[:, None, 0] - b[None, :, 0]) / 0.6 - np.hypot(a[:, None, 1] - b[None, :, 1], a[:, None, 2] - b[None, :, 2]) / 0.9)),
        ("gaussian_filter", lambda dz: acf[np.minimum(dz, 64)], lambda dy, dx: acf[np.minimum(np.abs(dy), 64)] * acf[np.minimum(np.abs(dx), 64)],
         lambda a, b: acf[np.minimum(np.abs(a[:, None, 0] - b[None, :, 0]).astype(int), 64)] * acf[np.minimum(np.abs(a[:, None, 1] - b[None, :, 1]).astype(int), 64)] * acf[np.minimum(np.abs(a[:, None, 2] - b[None, :, 2]).astype(int), 64)]),
    ):
        me, mo, _ = sk.boxed(rz, rxy, rows=rows)
        be = np.zeros_like(me)
        bo = np.zeros_like(mo)
        for l in rows:
            ce = [m[l].toarray().ravel() for m in sk.CE]
            co = [m[l].toarray().ravel() for m in sk.CO]
            used = np.nonzero(np.any(np.stack(ce + co) != 0.0, axis=0))[0]
            r = dense_r(zyx[used], zyx[used])
            for j in range(sk.n_st):
                for k in range(sk.n_st):
                    be[j, k] += ce[j][used] @ r @ ce[k][used] / rows.size
                    bo[j, k] += co[j][used] @ r @ co[k][used] / rows.size
        d = max(float(np.max(np.abs(me - be)) / np.max(np.abs(be))), float(np.max(np.abs(mo - bo)) / np.max(np.abs(bo))))  # relative to the largest entry: stations far apart share nothing and give exact zeros
        out[f"boxed_against_brute_force_{name}_max_relative_difference"] = d
        worst = max(worst, d)
    # 3. white: sparse products against the boxed route with the identity, on the same rows (about 96 of them)
    allrows = np.arange(0, sk.n, max(1, sk.n // 96))
    me_w, mo_w = sk.white(allrows)
    me_b, mo_b, info = sk.boxed(lambda dz: (dz == 0).astype(np.float64), lambda dy, dx: ((dy == 0) & (dx == 0)).astype(np.float64), rows=allrows)
    out["white_sparse_against_boxed_identity_max_relative_difference"] = max(float(np.max(np.abs(me_w - me_b)) / np.max(np.abs(me_w))), float(np.max(np.abs(mo_w - mo_b)) / np.max(np.abs(mo_w))))
    out["box"] = info
    out["ok"] = bool(out["smoothing_matrix_max_abs_difference"] < 1e-10 and worst < 1e-9 and out["white_sparse_against_boxed_identity_max_relative_difference"] < 1e-9)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the worker
# ---------------------------------------------------------------------------------------------------------------------
def regenerate_noise(prow: dict[str, Any], family: str, cell: int, pitch: float):
    """The slot's noise volume, drawn again from the slot's own seed tuple exactly as the builder draws it (no new entropy)."""
    from vesuvius_lab import round10_11_v2_builder as v2b

    assert int(cell) != 18
    pitch_idx = v2b.PITCHES_UM_V2.index(float(pitch))
    fam_idx = v2b.FAMILY_INDEX_V2[family]
    n_vol = int(v2b.VOLUME_SIDE_V2[float(pitch)][str(prow["lattice_position"])])
    sc = v2b.spawn_v2_world_rngs(ROOT, NS, int(prow["parent_idx"]), 1000 * fam_idx + 10 * int(cell) + pitch_idx)
    _, noise_std, _ = v2b._family_contrast_noise_period(family, str(prow["faint_corner"]))
    return v2b._generate_noise_volume(sc["noise_1"], (v2b.NZ_V2, n_vol, n_vol), str(prow["noise_model"]), noise_std), float(noise_std)


def unit(task: tuple) -> dict[str, Any]:
    parent, family, pitch, cells, mode, debug = task
    import gaal_probe_common as G
    import n13_stage3a as S
    from vesuvius_lab import round10_11_candidate_arm as CA
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    G.assert_governed_runtime()
    if not EXPECT.exists():
        raise RuntimeError("no world is replayed before the expectations are written")
    if set((int(parent),)) & set(RESERVED):
        raise RuntimeError("reserved value")
    install_hooks(mode, debug)
    STATE["debug_done_this_unit"] = False
    STATE["debug_checks"] = []
    prow = v2b.build_validation_schedule_v2_schedule_b()[int(parent)]
    rows: list[dict[str, Any]] = []
    stage6: list[dict[str, Any]] = []
    other_calls = Counter()
    resolved_all: set[str] = set()
    noise_checks: list[dict[str, Any]] = []
    t_unit = time.perf_counter()
    sec_eval = sec_hook = 0.0
    for cell in cells:
        obs = v2b.materialize_v2_cell_observations(prow, family, int(cell), float(pitch), root_ns=ROOT, experiment_ns=NS, texture_backend=TEXTURE_BACKEND)  # outside the accelerator block
        assert len(obs) == int(v2b.CELL_BY_ID_V2[int(cell)]["obs_per_pitch"])
        noise, noise_std = regenerate_noise(prow, family, int(cell), float(pitch))
        flat = {"A_to_B": np.ascontiguousarray(noise).ravel(), "B_to_A": np.ascontiguousarray(noise[::-1]).ravel()}
        seen_vol: set[int] = set()
        with accel.enable_round10_fast_hotpaths(backend=BACKEND) as resolved:
            resolved_all.add(str(resolved))
            for j, o in enumerate(obs):
                tup = [int(x) for x in o.entropy_tuple]
                assert tup[0] == ROOT and tup[1] == NS and tup[2] == int(parent) and not (set(tup) & set(RESERVED))
                va = o.vol_sampler["vol_a"]
                if id(va) not in seen_vol:  # the regenerated noise must be the noise inside this volume
                    seen_vol.add(id(va))
                    nd = flat[str(o.direction)].reshape(va.shape)
                    gain = (float(np.var(va)) - float(np.var(va - nd))) / float(np.var(nd))
                    noise_checks.append({"cell": int(cell), "direction": str(o.direction), "volume_sha256_16": str(o.volume_sha256_16), "variance_removed_over_noise_variance": round(gain, 4),
                                         "noise_variance": round(float(np.var(nd)), 6), "noise_std_of_the_world": noise_std})
                    assert 0.85 < gain < 1.15, f"the regenerated noise is not the noise of this volume (gain {gain})"
                STATE.update({"eval_idx": 0, "cur_eval": None, "calls": [], "evals": [], "world": {"noise_flat": flat[str(o.direction)], "noise_model": str(o.noise_model), "true_var": float(np.var(noise))}})
                amat = np.asarray(o.proposal.affine_A, dtype=np.float64)
                tr = np.asarray(o.proposal.trans_um, dtype=np.float64)
                row: dict[str, Any] = {
                    "root": ROOT, "namespace": NS, "parent_idx": int(o.parent_idx), "family": str(o.family), "cell": int(o.cell), "stratum": str(o.stratum), "pitch_um": float(o.pitch_um),
                    "lattice_position": str(o.lattice_position), "fold_sign": int(prow["fold_sign"]), "local_rotation_sign": int(prow["local_rotation_sign"]), "local_shear_sign": int(prow["local_shear_sign"]),
                    "noise_model": str(o.noise_model), "faint_corner": str(o.faint_corner), "geometry": str(o.geometry), "sample_pitch_b_factor": float(o.sample_pitch_b_factor), "fold_z_amp_um": float(o.fold_z_amp_um),
                    "direction": str(o.direction), "obs_index_in_slot": int(j), "subcase_label": str(o.subcase_label), "intended_class": str(o.intended_class), "realized_truth_class": str(o.realized_truth_class),
                    "true_median_error_um": None if o.true_median_error_um is None else float(o.true_median_error_um), "is_true_proposal": bool(o.is_true_proposal),
                    "slope_um_per_vx": None if o.slope_um_per_vx is None else float(o.slope_um_per_vx), "tilt_direction": None if o.tilt_direction is None else str(o.tilt_direction),
                    "common_variance_share": None if o.common_variance_share is None else float(o.common_variance_share), "entropy_tuple": tup, "surrogate_seed": int(o.surrogate_seed), "volume_sha256_16": str(o.volume_sha256_16),
                    "obs_digest": S._obs_digest(o), "prop_trans_u_um": float(tr[0]), "prop_trans_v_um": float(tr[1]), "prop_a00": float(amat[0, 0]), "prop_a01": float(amat[0, 1]), "prop_a10": float(amat[1, 0]), "prop_a11": float(amat[1, 1]),
                    "prop_n_fit_voxels": int(np.asarray(o.proposal.v_fit_ids).size), "n_target_px": int(np.count_nonzero(o.target_mask)), "n_src_buffered_px": int(np.count_nonzero(o.buffered_src_mask)),
                    "n_dst_buffered_px": int(np.count_nonzero(o.buffered_dst_mask)), "seconds_build_slot": None,
                }
                t1 = time.perf_counter()
                try:
                    res = CA.evaluate_round10_11_candidate_x13c(o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal, surrogate_seed=int(o.surrogate_seed),
                                                              src_buffered_mask=o.buffered_src_mask, dst_buffered_mask=o.buffered_dst_mask, **ARM)
                    raised = None
                except Exception as exc:  # noqa: BLE001  (recorded and reported; never hidden)
                    res, raised = {}, f"{type(exc).__name__}: {str(exc)[:500]}"
                dt = time.perf_counter() - t1
                sec_eval += dt
                if STATE["hook_errors"]:
                    raise RuntimeError("my covariance hook failed; nothing of this unit is kept\n" + STATE["hook_errors"][0])
                for k in sorted(set(res) & set(row)):
                    a_val = res.pop(k)
                    same = (a_val == row[k]) or (isinstance(a_val, (int, float)) and isinstance(row[k], (int, float)) and abs(float(a_val) - float(row[k])) < 1e-9)
                    if not same:
                        row[f"arm_{k}"] = a_val
                row.update(res)
                row["evaluation_raised"] = raised
                row["seconds_evaluation"] = round(dt, 3)
                row["resolved_backend"] = str(resolved)
                row["covariance_mode"] = mode
                rows.append(row)
                calls, evals = STATE["calls"], STATE["evals"]
                sec_hook += sum(float(c.get("seconds_hook", 0.0)) for c in calls)
                main_call = next((c for c in calls if c["eval_idx"] == 0), None)
                main_eval = next((e for e in evals if e["eval_idx"] == 0), None)
                assert sum(1 for c in calls if c["eval_idx"] == 0) <= 1 and all(c["eval_idx"] is not None for c in calls)
                if main_call is not None:  # the arm's main run: the noise hook of the arm, the frozen stencil, the full null
                    assert "GAAL_NX" in main_call["bg_source"] and main_call["n_null"] == int(ARM["n_null"]) and main_call["k_extra"] == 3, main_call
                for c in calls:
                    if c["eval_idx"] != 0:
                        other_calls[(c["k_extra"], c["n_null"], c["bg_source"])] += 1
                s6: dict[str, Any] = {"parent_idx": int(o.parent_idx), "family": str(o.family), "cell": int(o.cell), "pitch_um": float(o.pitch_um), "obs_index_in_slot": int(j), "direction": str(o.direction),
                                      "lattice_position": str(o.lattice_position), "noise_model": str(o.noise_model), "subcase_label": str(o.subcase_label), "realized_truth_class": str(o.realized_truth_class),
                                      "covariance_mode": mode, "evaluator_calls": len(evals), "covariance_calls": len(calls), "main_call_reached_stage6": bool(main_call is not None),
                                      "main_eval_verdict": None if main_eval is None else main_eval["verdict"], "main_eval_reason": None if main_eval is None else main_eval["reason"],
                                      "reported_gof_even_joint": None if main_eval is None else main_eval["gof_even_joint"], "reported_gof_odd_joint": None if main_eval is None else main_eval["gof_odd_joint"],
                                      "reported_w_hat": None if main_eval is None else main_eval["w_hat"], "reported_n_stations_total": None if main_eval is None else main_eval["n_stations_total"]}
                if main_call is not None:
                    s6.update({k: v for k, v in main_call.items() if k != "eval_idx"})
                stage6.append(s6)
        del obs
    return {"task": [int(parent), family, float(pitch), [int(c) for c in cells], mode], "rows": rows, "stage6": stage6, "other_covariance_calls": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(other_calls.items())},
            "resolved_backend": sorted(resolved_all), "noise_checks": noise_checks, "debug_checks": list(STATE["debug_checks"]), "seconds_evaluation": round(sec_eval, 2), "seconds_in_the_covariance_hook": round(sec_hook, 2),
            "seconds_unit": round(time.perf_counter() - t_unit, 2)}


def unit_key(task: tuple) -> str:
    parent, family, pitch, cells, mode, _ = task
    return f"{mode}_p{int(parent):02d}_{family.split('_')[0]}_{str(pitch).replace('.', 'p')}_c" + "-".join(str(c) for c in cells)


def run_units(tasks: list[tuple], workers: int) -> list[dict[str, Any]]:
    """Resumable: one JSON file per finished unit in the working folder."""
    import multiprocessing as mp

    UNITS_DIR.mkdir(exist_ok=True)
    todo = [t for t in tasks if not (UNITS_DIR / (unit_key(t) + ".json")).exists()]
    print(f"{utc()} units: {len(tasks)} planned, {len(tasks) - len(todo)} already done, {len(todo)} to run on {workers} workers", flush=True)
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=int(workers), maxtasksperchild=4) as pool:
            for n_done, (t, res) in enumerate(pool.imap_unordered(_unit_star, todo), 1):
                tmp = UNITS_DIR / (unit_key(t) + ".json.tmp")
                tmp.write_text(json.dumps(res, default=_default), encoding="utf-8", newline="\n")
                os.replace(tmp, UNITS_DIR / (unit_key(t) + ".json"))
                print(f"{utc()} done {n_done}/{len(todo)} {unit_key(t)} rows {len(res['rows'])} unit {res['seconds_unit']} s (hook {res['seconds_in_the_covariance_hook']} s)", flush=True)
    return [json.loads((UNITS_DIR / (unit_key(t) + ".json")).read_text(encoding="utf-8")) for t in tasks]


def _unit_star(task: tuple) -> tuple:
    return task, unit(task)


# ---------------------------------------------------------------------------------------------------------------------
# part: validate
# ---------------------------------------------------------------------------------------------------------------------
COMPARE_SKIP = {"seconds_build_slot", "seconds_evaluation", "resolved_backend", "covariance_mode", "evaluation_raised"}


def compare_with_committed(rows: list[dict[str, Any]], committed: dict[tuple, dict[str, Any]], full: bool) -> dict[str, Any]:
    """Digests always; every other column too when `full` (the covariance function unchanged)."""
    n = 0
    bad_digest: list[Any] = []
    diff_cols: Counter = Counter()
    examples: list[Any] = []
    for r in rows:
        c = committed.get(key_of_row(r))
        n += 1
        if c is None or c["volume_sha256_16"] != r["volume_sha256_16"] or c["obs_digest"] != r["obs_digest"]:
            bad_digest.append(list(key_of_row(r)))
            continue
        if full:
            for k, v in c.items():
                if k in COMPARE_SKIP:
                    continue
                mine = r.get(k)
                same = (mine == v) or (isinstance(mine, float) and isinstance(v, float) and (mine == v or (math.isnan(mine) and math.isnan(v)))) or (isinstance(mine, (int, float)) and isinstance(v, (int, float)) and not isinstance(mine, bool) and float(mine) == float(v))
                if not same:
                    diff_cols[k] += 1
                    if len(examples) < 12:
                        examples.append([list(key_of_row(r)), k, v, mine])
    return {"rows_compared": n, "rows_whose_digests_differ_or_are_missing": len(bad_digest), "first_such": bad_digest[:5], "columns_compared_in_full": bool(full),
            "columns_with_a_difference": dict(diff_cols), "examples": examples}


def part_validate(workers: int) -> None:
    tasks = [(p, f, pi, CELLS, "code", True) for p, f, pi in VALIDATE_UNITS]
    t0 = time.perf_counter()
    res = run_units(tasks, workers)
    rows = [r for u in res for r in u["rows"]]
    s6 = [s for u in res for s in u["stage6"]]
    committed = {key_of_row(r): r for r in read_committed(None, sorted({t[0] for t in tasks}))}
    cmp_ = compare_with_committed(rows, committed, full=True)
    # my copy of the Stage 6 arithmetic against what the evaluator reported (4 decimals), on every main call that reached Stage 6
    n_rep = n_ok = 0
    worst = 0.0
    for s in s6:
        if s.get("reported_gof_even_joint") is None or s.get("gof_even_code") is None:
            continue
        n_rep += 1
        d = max(abs(round(float(s["gof_even_code"]), 4) - float(s["reported_gof_even_joint"])), abs(round(float(s["gof_odd_code"]), 4) - float(s["reported_gof_odd_joint"])))
        worst = max(worst, d)
        n_ok += int(d <= 1.0001e-4 and float(s["w_hat_code"]) == float(s["reported_w_hat"]))
    dbg = [d for u in res for d in u["debug_checks"]]
    out = {"what": "Note 017, step 2, part `validate`: four seen units replayed with the covariance function instrumented but returning the code's own matrices. 0.00 CU.",
           "units": [[t[0], t[1], t[2], list(t[3])] for t in tasks], "observations": len(rows), "resolved_backend": sorted({b for u in res for b in u["resolved_backend"]}),
           "rows_against_the_committed_rows": cmp_, "evaluations_that_raised": sum(1 for r in rows if r.get("evaluation_raised")),
           "main_calls_that_reached_stage6": sum(1 for s in s6 if s["main_call_reached_stage6"]),
           "my_stage6_copy_against_the_evaluator": {"calls_compared": n_rep, "calls_equal_to_4_decimals_and_same_width": n_ok, "largest_absolute_difference": worst},
           "machinery_checks_on_a_real_call_of_each_unit": dbg, "noise_checks": [c for u in res for c in u["noise_checks"]],
           "seconds_wall": round(time.perf_counter() - t0, 1), "seconds_units": [u["seconds_unit"] for u in res], "seconds_in_the_covariance_hook": [u["seconds_in_the_covariance_hook"] for u in res],
           "expectations_file_sha256": file_sha(EXPECT), "script_sha256": file_sha(Path(__file__)), "written_utc": utc()}
    out["all_hold"] = bool(cmp_["rows_whose_digests_differ_or_are_missing"] == 0 and not cmp_["columns_with_a_difference"] and out["evaluations_that_raised"] == 0 and n_rep > 0 and n_ok == n_rep
                           and len(dbg) == len(tasks) and all(d["ok"] for d in dbg) and out["resolved_backend"] == [MUST_RESOLVE_TO])
    write_json(HERE / f"{STEM}_validate.json", out)
    print(json.dumps({k: out[k] for k in ("observations", "resolved_backend", "evaluations_that_raised", "main_calls_that_reached_stage6", "my_stage6_copy_against_the_evaluator", "seconds_wall", "all_hold")}, indent=1))
    print("rows vs committed:", json.dumps(cmp_)[:1500])
    print("machinery:", json.dumps(dbg)[:1500])


# ---------------------------------------------------------------------------------------------------------------------
# part: run
# ---------------------------------------------------------------------------------------------------------------------
def run_tasks(mode: str) -> list[tuple]:
    t = [(p, f, pi, CELLS, mode, False) for p in PARENTS for f in FAMILIES for pi in PITCHES]
    t += [(p, f, pi, cells, mode, False) for p, f, pi, cells in EXTRA_SLOTS]
    return t


def part_run(workers: int, mode: str) -> None:
    assert mode in ("smoothed", "oracle")
    stem = STEM if mode == "smoothed" else f"{STEM}_{mode}"
    v = json.loads((HERE / f"{STEM}_validate.json").read_text(encoding="utf-8"))
    if not v["all_hold"]:
        raise RuntimeError("the validation did not hold; the run is not started")
    if v["script_sha256"] != file_sha(Path(__file__)):
        raise RuntimeError("the validation was made with another version of this script; validate again first")
    tasks = run_tasks(mode)
    t0 = time.perf_counter()
    res = run_units(tasks, workers)
    rows = [r for u in res for r in u["rows"]]
    s6 = [s for u in res for s in u["stage6"]]
    import n13_stage3a as S

    S.write_table(rows, HERE / f"{stem}_rows.csv", HERE / f"{stem}_rows_schema.json")
    S.write_table(s6, HERE / f"{stem}_stage6.csv", HERE / f"{stem}_stage6_schema.json")
    committed = {key_of_row(r): r for r in read_committed(["parent_idx", "family", "cell", "pitch_um", "obs_index_in_slot", "volume_sha256_16", "obs_digest"], sorted({t[0] for t in tasks}))}
    cmp_ = compare_with_committed(rows, committed, full=False)
    led = {"what": "Note 017, step 2, part `run`: the units of the audit with another covariance put in for `_joint_multistation_pair_cov`. Seen worlds only, no new entropy. 0.00 CU.",
           "covariance_put_in": {"smoothed": "the covariance of the smoothed station fields under the noise model the code itself assumes", "oracle": "the covariance of the smoothed station fields under the law the builder drew the noise from, with the true voxel variance"}[mode],
           "units": len(tasks), "observations": len(rows), "resolved_backend": sorted({b for u in res for b in u["resolved_backend"]}), "digests_against_the_committed_rows": cmp_,
           "evaluations_that_raised": sum(1 for r in rows if r.get("evaluation_raised")), "other_covariance_calls_[k_extra|n_null|bg_source]": dict(sum((Counter(u["other_covariance_calls"]) for u in res), Counter())),
           "noise_checks": {"volumes": sum(len(u["noise_checks"]) for u in res), "smallest_gain": min(c["variance_removed_over_noise_variance"] for u in res for c in u["noise_checks"]),
                            "largest_gain": max(c["variance_removed_over_noise_variance"] for u in res for c in u["noise_checks"])},
           "core_seconds_units": round(sum(u["seconds_unit"] for u in res), 1), "core_seconds_evaluation": round(sum(u["seconds_evaluation"] for u in res), 1),
           "core_seconds_in_the_covariance_hook": round(sum(u["seconds_in_the_covariance_hook"] for u in res), 1), "seconds_wall_of_this_invocation": round(time.perf_counter() - t0, 1), "workers": int(workers),
           "tables": {n: file_sha(HERE / n) for n in (f"{stem}_rows.csv", f"{stem}_rows_schema.json", f"{stem}_stage6.csv", f"{stem}_stage6_schema.json")},
           "validation_sha256": file_sha(HERE / f"{STEM}_validate.json"),
           "expectations_file_sha256": file_sha(EXPECT), "script_sha256": file_sha(Path(__file__)), "written_utc": utc()}
    led["clean"] = bool(cmp_["rows_whose_digests_differ_or_are_missing"] == 0 and led["evaluations_that_raised"] == 0 and led["resolved_backend"] == [MUST_RESOLVE_TO] and len(rows) == 16 * 3 * 2 * 86 + 2 * 48)
    write_json(HERE / f"{stem}_run_ledger.json", led)
    print(json.dumps({k: v for k, v in led.items() if k not in ("tables",)}, indent=1)[:3000])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("tables", "validate", "run", "analyse"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", choices=("smoothed", "oracle"), default="smoothed")
    a = ap.parse_args()
    if a.workers > 7:
        raise SystemExit("at most 7 workers on this machine")
    if a.part == "tables":
        part_tables()
    elif a.part == "validate":
        part_validate(a.workers)
    elif a.part == "run":
        part_run(a.workers, a.mode)
    else:
        import n17_d43_analyse as A

        A.main()


if __name__ == "__main__":
    main()
