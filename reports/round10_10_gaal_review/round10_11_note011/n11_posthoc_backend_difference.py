"""Post hoc diagnosis: why the accelerator and pure Python part ways on one ribbed row, and what would end it.

`0.00 CU`.  NO NEW ENTROPY.  Every row is a replay of the three ribbed units of `dev14` (audit root `1069600`,
namespace `10696112`, worlds 2, 7 and 12, cell id 2) exactly as Part R of Run S replays them: the set-up of
`n11_faint_weak_scope_check._unit_r` and the scene lines of its `eval_world`, up to the call of the committed entry
point `evaluate_exp1010_with_psd_fallback_v1011`.  The arm layers are not run.  Nothing here has a bar; it was written
after Part R, to answer one question: would rebuilding the accelerator remove the difference Part R found?

In each worker process, and nowhere else, a recorder stands where `round10_11_registration` looks up the committed
envelope.  It copies the two matrices of every call, calls the committed envelope unchanged and notes whether its
assertion fired.  No file of `src/` is edited.

STEPS
    rows      the 90 rows in pure Python and under the accelerator with one thread, and world 2 once more under the
              accelerator with eight threads.  Kept: the two matrices of all 660 calls, per backend.
    envelope  pure Python on the recorded matrices, no world built:
                * how many inputs are singular (an eigenvalue below the clip the envelope itself applies);
                * the committed envelope called again on the same two matrices with the six fit parameters
                  relabelled, all 720 orders.  The mathematics is identical; only the order of the floating-point
                  operations changes;
                * 200 copies in which every entry is multiplied by 1, 1 + 2^-52 or 1 - 2^-52 at random, which is
                  one unit in the last place;
                * the committed (whitened) envelope against the committed fallback bound on the same input.
    branch    all 90 rows on both backends, the WHOLE record of the entry point compared leaf by leaf.  Rows with a
              singular input are run three times:  `committed` as committed;  `fallback_on_singular` the committed
              fallback bound whenever the input is singular;  `whitened_on_singular` the committed whitened envelope
              whenever the input is singular, assertion or not.  On a regular input all three are the committed
              envelope, untouched, so rows without a singular input are run once.
    toggle    two rows of world 2; every function the accelerator rebinds is switched on alone, and off alone.

The random signs of the 200 copies come from a fixed diagnostic seed.  They perturb recorded matrices; no world is drawn.

    python -B -W error::RuntimeWarning n11_posthoc_backend_difference.py --step all [--workers 3]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import n11_faint_weak_scope_check as S  # noqa: E402  (frozen; its set-up, scene lines and entry-point call are reused unchanged)

A, G, C, P, G14 = S.A, S.G, S.C, S.P, S.G14
STEM = "n11_posthoc_backend_difference"
PARTS = HERE / f"{STEM}_parts"
WORLDS = S.REPLAY_WORLDS
REGIMES = ("committed", "fallback_on_singular", "whitened_on_singular")
TOGGLE_WORLD, TOGGLE_ROWS = 2, (("off_-23", "A_to_B"), ("off_-23", "B_to_A"))
N_NUDGE, NUDGE_SEED, ULP = 200, 20261224, 2.0 ** -52  # signs of a last-place perturbation of recorded matrices; not a world-generation stream
RELATIVE_THRESHOLD = 1e-9  # the second way of calling an input singular: smallest eigenvalue below this times the largest
LAST_DIGITS = 1e-12  # a relative difference below this is called "in the last digits"
TELEMETRY_LEAF = "psd_envelope_fallback_telemetry"
ABSENT = "<absent from this record>"
FROZEN_TABLES = {"python": "n11_faint_weak_scope_check_partR_py_rows.csv", "accelerated": "n11_faint_weak_scope_check_partR_rows.csv"}
GROUP_OF = {
    "_fast_constrained_affine_fit": "affine_fit", "_weighted_gauss_newton_affine_refit": "weighted_refit", "_vectorized_lag_zncc_grid": "lag_grid",
    "_d2_exact_stencil_var_factor": "stencil_variance", "_evaluate_buffered_zncc_surface_harmonized": "surface_scan", "_precompute_vectorized_shifts": "shift_tables",
    "compute_unified_surface_chart_3d_operator_null_v108": "operator_null",
}
_CALLS: list[dict[str, Any]] = []
_LOG: list[dict[str, Any]] = []


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _bits(m: Any) -> bytes:
    return np.asarray(m, dtype=np.float64).tobytes()


# ----------------------------------------------------------------------------------------------------------------
# the replay: set-up and scenes, as in the frozen Part R
# ----------------------------------------------------------------------------------------------------------------


def _setup(world: int) -> tuple[Any, dict[str, Any]]:
    """The lines of `_unit_r` of the frozen script: the tuple dev14 drew, a replay."""
    G.assert_governed_runtime()
    A.refuse_reserved(S.NS14_SEEN, world)
    assert world in WORLDS, "replayed worlds only"
    _, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True)), "the real verifier is required"
    G14.install(psd="committed_v1011")
    F, _ = S._libs()
    old = F.L.FAMILIES
    F.L.FAMILIES = S.FAMILIES_ROUND10_10 + S.FAMILIES_DEV14  # this worker process only, as in dev14; the frozen file is untouched
    try:
        w = F.fresh_world(S.NS14_SEEN, world, S.FAMILY_RIBBED, "plain", materials=S.MATERIALS)
    finally:
        F.L.FAMILIES = old
    assert list(w["entropy_tuple"]) == [C.AUDIT_ROOT, S.NS14_SEEN, world, 2], f"unexpected entropy tuple {w['entropy_tuple']}"
    return F, w


def _scenes(F: Any, w: dict[str, Any]) -> Iterator[tuple[int, tuple[str, str], tuple, str]]:
    """The scene of every unrelated-sheet row, built with the lines of the frozen `eval_world`, in its order."""
    L, CV = F.L, F.CV
    pitch, sd = w["pitch"], w["surrogate_seed"]
    i = -1
    for cs in w["cases"]:
        if cs["material"] != S.MAT_UNRELATED:
            continue
        vol = cs["vol"]
        vol_sha = hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()[:16]
        for d_lbl in ("A_to_B", "B_to_A"):
            i += 1
            rev = d_lbl == "B_to_A"
            vy_d = vol[::-1].copy() if rev else vol
            p_uv = (-cs["prop_uv_ab"]) if rev else cs["prop_uv_ab"]
            prop_d = CV.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            sa = CV._build_surface_grid("A", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID - 0.5 * L.DZ))
            sb = CV._build_surface_grid("B", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID + 0.5 * L.DZ))
            tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
            _, ma, mb = L.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
            vs = L.make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
            sa0, sb0, _ = L.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
            yield i, (cs["offset_label"], d_lbl), (vs, sa0, sb0, tgt, prop_d, sd, ma, mb), vol_sha


def _scene_digest(scene: tuple) -> str:
    """A digest of what the entry point is given, to see whether the backend touches the scene itself."""
    _vs, sa0, sb0, tgt, prop_d, sd, ma, mb = scene
    h = hashlib.sha256()
    for arr in (sa0.intensities, sb0.intensities, sa0.valid_mask, sb0.valid_mask, tgt, ma, mb, prop_d.trans_um):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(str(int(sd)).encode())
    return h.hexdigest()[:16]


def _rayon_threads() -> int:
    import vesuvius_fast

    return int(dict(vesuvius_fast.build_metadata())["rayon_num_threads"])


def _full_record(scene: tuple) -> dict[str, Any]:
    """The committed entry point, called as the frozen `committed_entry_point` calls it, with the whole record kept."""
    import vesuvius_lab.round10_6_registration as R6
    import vesuvius_lab.round10_10_registration as R10
    import vesuvius_lab.round10_11_registration as R11

    vs, sa0, sb0, tgt, prop, sd, ma, mb = scene
    A.X.remove_tap()
    assert R6.loewner_psd_upper_envelope is A._FROZEN_ENVELOPE, "the committed envelope must be in place before the entry point installs its own"
    assert R10._evaluate_m3_profile_inner_on_demixed is A.X._FROZEN_INNER and R10.check_physical_anchor_total_map_consistency is A.X._FROZEN_ANCHOR, "a tap is still installed"
    rec = R11.evaluate_exp1010_with_psd_fallback_v1011(vs, sa0, sb0, tgt, prop, surrogate_seed=int(sd), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=int(R10.FROZEN_N_NULL_10_10))
    assert R6.loewner_psd_upper_envelope is A._FROZEN_ENVELOPE, "the entry point did not restore the committed envelope"
    return rec


def _flatten(x: Any, path: str, out: dict[str, Any]) -> None:
    if isinstance(x, dict):
        for k in sorted(x, key=str):
            _flatten(x[k], f"{path}.{k}" if path else str(k), out)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            _flatten(v, f"{path}[{i}]", out)
    elif isinstance(x, np.ndarray):
        out[path] = x.tolist()
    elif isinstance(x, np.generic):
        out[path] = x.item()
    elif isinstance(x, (int, float, str, bool)) or x is None:
        out[path] = x
    else:
        out[path] = f"<{type(x).__name__}>"


def _leaves(rec: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    _flatten({k: v for k, v in rec.items() if k != TELEMETRY_LEAF}, "", flat)
    return flat


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _rel(a: Any, b: Any) -> float | None:
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) and not isinstance(b, bool) and a == a and b == b:
        return abs(float(a) - float(b)) / max(abs(float(a)), abs(float(b)), 1e-300)
    return None


def _leaf_diff(x: dict[str, Any], y: dict[str, Any], nx: str, ny: str) -> list[dict[str, Any]]:
    """Leaves whose values differ.  A leaf that only one record has counts as a difference and is shown as ABSENT on the other side."""
    return [{"leaf": k, nx: x.get(k, ABSENT), ny: y.get(k, ABSENT), "relative_difference": _rel(x.get(k, ABSENT), y.get(k, ABSENT))} for k in sorted(set(x) | set(y)) if not _same(x.get(k, ABSENT), y.get(k, ABSENT))]


# ----------------------------------------------------------------------------------------------------------------
# the committed envelope, seen from outside
# ----------------------------------------------------------------------------------------------------------------


def transparent(Am: np.ndarray, Bm: np.ndarray, eps: float = 1e-12, n_random_probes: int = 32) -> dict[str, Any]:
    """The lines of the committed `loewner_psd_upper_envelope` with its three assertions taken out, returning what they test."""
    A_sym = 0.5 * (np.asarray(Am, dtype=np.float64) + np.asarray(Am, dtype=np.float64).T)
    B_sym = 0.5 * (np.asarray(Bm, dtype=np.float64) + np.asarray(Bm, dtype=np.float64).T)
    d = A_sym.shape[0]
    ev_a, vec_a = np.linalg.eigh(A_sym)
    ev_b, vec_b = np.linalg.eigh(B_sym)
    da = np.maximum(ev_a, float(eps))
    db = np.maximum(ev_b, float(eps))
    A_reg = (vec_a * da) @ vec_a.T
    B_reg = (vec_b * db) @ vec_b.T
    A_reg = 0.5 * (A_reg + A_reg.T)
    B_reg = 0.5 * (B_reg + B_reg.T)

    A_half = (vec_a * np.sqrt(da)) @ vec_a.T
    A_inv_half = (vec_a * (1.0 / np.sqrt(da))) @ vec_a.T
    C_w = A_inv_half @ B_reg @ A_inv_half
    C_w = 0.5 * (C_w + C_w.T)
    lam, Q = np.linalg.eigh(C_w)
    lam_max = np.maximum(lam, 1.0)
    M_env = A_half @ ((Q * lam_max) @ Q.T) @ A_half
    M_env = 0.5 * (M_env + M_env.T)

    diff_a = 0.5 * ((M_env - A_reg) + (M_env - A_reg).T)
    diff_b = 0.5 * ((M_env - B_reg) + (M_env - B_reg).T)
    min_eig_a = float(np.min(np.linalg.eigvalsh(diff_a)))
    min_eig_b = float(np.min(np.linalg.eigvalsh(diff_b)))
    scale = max(float(np.max(da)), float(np.max(db)), 1.0)
    tol = -1e-7 * scale

    rng_p = np.random.default_rng(1061978)  # the committed probe constant, as in the committed lines (Note 010 Decision 19 keeps it fixed)
    probes = np.vstack([np.eye(d), vec_a.T, vec_b.T, rng_p.standard_normal((n_random_probes, d))])
    probes /= np.maximum(np.linalg.norm(probes, axis=1, keepdims=True), 1e-12)
    q_a = np.einsum("ni,ij,nj->n", probes, diff_a, probes)
    q_b = np.einsum("ni,ij,nj->n", probes, diff_b, probes)
    min_qa = float(np.min(q_a))
    min_qb = float(np.min(q_b))
    audit = {
        "min_eig_minus_A": round(min_eig_a, 12), "min_eig_minus_B": round(min_eig_b, 12), "min_quad_minus_A": round(min_qa, 12), "min_quad_minus_B": round(min_qb, 12),
        "trace_A": round(float(np.trace(A_reg)), 6), "trace_B": round(float(np.trace(B_reg)), 6), "trace_env": round(float(np.trace(M_env)), 6),
    }
    clipped = [float(x) for x in ev_a if x < float(eps)] + [float(x) for x in ev_b if x < float(eps)]
    return {"M_env": M_env, "audit": audit, "ev_a": ev_a, "ev_b": ev_b, "scale": scale, "min_eig_over_scale": min(min_eig_a, min_eig_b) / scale,
            "clipped_a": int(np.sum(ev_a < float(eps))), "clipped_b": int(np.sum(ev_b < float(eps))), "largest_clipped_abs": max((abs(x) for x in clipped), default=None),
            "ratio_a": float(ev_a[0] / ev_a[-1]), "ratio_b": float(ev_b[0] / ev_b[-1]),
            "fires": not (min_eig_a >= tol and min_eig_b >= tol and min_qa >= tol and min_qb >= tol)}


def _raises(orig: Any, Am: np.ndarray, Bm: np.ndarray, eps: float) -> tuple[bool, Any]:
    try:
        return False, orig(Am, Bm, eps=eps, n_random_probes=32)
    except AssertionError as exc:
        return True, str(exc)[:200]


def _install_recorder() -> Any:
    import vesuvius_lab.round10_11_registration as R11

    orig = R11._STRICT_WHITENED_LOEWNER
    assert orig is A._FROZEN_ENVELOPE, "the committed envelope must be the one wrapped"

    def recorder(Am: np.ndarray, Bm: np.ndarray, *, eps: float = 1e-12, n_random_probes: int = 32):
        rec = {"A": np.array(Am, dtype=np.float64, copy=True), "B": np.array(Bm, dtype=np.float64, copy=True), "eps": float(eps), "raised": False, "message": None}
        _CALLS.append(rec)
        try:
            return orig(Am, Bm, eps=eps, n_random_probes=n_random_probes)
        except AssertionError as exc:
            rec["raised"], rec["message"] = True, str(exc)[:200]
            raise

    R11._STRICT_WHITENED_LOEWNER = recorder
    return orig


def _install_regime(regime: str, orig: Any) -> None:
    import vesuvius_lab.round10_11_registration as R11

    def hook(Am: np.ndarray, Bm: np.ndarray, *, eps: float = 1e-12, n_random_probes: int = 32):
        t = transparent(Am, Bm, eps, n_random_probes)
        if t["clipped_a"] + t["clipped_b"] == 0:
            out = orig(Am, Bm, eps=eps, n_random_probes=n_random_probes)
            assert np.array_equal(out[0], t["M_env"]) and out[1] == t["audit"], "the copy without assertions must equal the committed envelope on regular inputs"
            return out
        _LOG.append({"assertion_would_fire": bool(t["fires"])})
        if regime == "fallback_on_singular":
            raise AssertionError("forced by the diagnosis: singular input")  # the committed fallback takes over, as it does when the committed assertion fires
        if regime == "whitened_on_singular":
            return t["M_env"], t["audit"]
        return orig(Am, Bm, eps=eps, n_random_probes=n_random_probes)

    R11._STRICT_WHITENED_LOEWNER = hook


# ----------------------------------------------------------------------------------------------------------------
# workers
# ----------------------------------------------------------------------------------------------------------------


def _unit_rows(args: tuple) -> dict[str, Any]:
    world, backend, _label = args
    import vesuvius_lab.round10_10_registration as R10

    F, w = _setup(world)
    _install_recorder()
    rows = []
    t0 = time.perf_counter()
    with G14.accelerated(backend) as resolved:
        threads = _rayon_threads() if resolved == "rust" else None
        for i, key, scene, vol_sha in _scenes(F, w):
            _CALLS.clear()
            c11 = S.committed_entry_point(*scene, R10.FROZEN_N_NULL_10_10)
            rows.append({"world": world, "row": i, "material": S.MAT_UNRELATED, "offset_label": key[0], "direction": key[1], "entropy_tuple": "-".join(str(x) for x in w["entropy_tuple"]),
                         "volume_sha256_16": vol_sha, "scene_sha256_16": _scene_digest(scene), **c11,
                         "calls": [{"A": c["A"].tolist(), "B": c["B"].tolist(), "eps": c["eps"], "raised": c["raised"], "message": c["message"]} for c in _CALLS]})
    return {"rows": rows, "resolved_backend": resolved, "rayon_threads": threads, "seconds_rows": round(time.perf_counter() - t0, 1)}


def _unit_branch(args: tuple) -> dict[str, Any]:
    world, backend, singular_rows = args
    import vesuvius_lab.round10_11_registration as R11

    F, w = _setup(world)
    orig = R11._STRICT_WHITENED_LOEWNER
    assert orig is A._FROZEN_ENVELOPE
    rows = []
    with G14.accelerated(backend) as resolved:
        threads = _rayon_threads() if resolved == "rust" else None
        for i, key, scene, _sha in _scenes(F, w):
            singular = i in singular_rows
            recs, logs, tel = {}, {}, {}
            for regime in (REGIMES if singular else REGIMES[:1]):
                _install_regime(regime, orig)
                _LOG.clear()
                try:
                    rec = _full_record(scene)
                finally:
                    R11._STRICT_WHITENED_LOEWNER = orig
                recs[regime], logs[regime] = _leaves(rec), list(_LOG)
                tel[regime] = {k: (rec.get(TELEMETRY_LEAF) or {}).get(k) for k in ("committed_raised", "fallback_used", "fallback_failed")}
            assert (len(logs["committed"]) > 0) == singular, f"row {i}: the singular rows are not the ones the envelope step found"
            rows.append({"world": world, "row": i, "offset_label": key[0], "direction": key[1], "singular": singular, "singular_calls": len(logs["committed"]),
                         "committed_assertion_fires_on": sum(x["assertion_would_fire"] for x in logs["committed"]), "telemetry": tel, "records": recs})
    return {"rows": rows, "resolved_backend": resolved, "rayon_threads": threads}


def _unit_toggle(args: tuple) -> dict[str, Any]:
    world, wanted = args
    import vesuvius_lab.round10_5_registration as r5
    import vesuvius_lab.round10_7_registration as r7
    import vesuvius_lab.round10_8_registration as r8
    import vesuvius_lab.round10_9_registration as r9
    import vesuvius_lab.round10_10_registration as R10
    import vesuvius_lab.round10_registration_accel as ACC

    F, w = _setup(world)
    _install_recorder()
    mods = (r5, r7, r8, r9, R10)
    before = {(m.__name__, n): v for m in mods for n, v in vars(m).items() if callable(v)}
    with ACC.enable_round10_fast_hotpaths(backend="rust") as resolved:
        assert resolved == "rust", "the accelerator is required for this step"
        inside = {k: getattr(sys.modules[k[0]], k[1]) for k in before}
        threads = _rayon_threads()
    rebound = sorted(k for k in before if inside[k] is not before[k])
    assert all(getattr(sys.modules[k[0]], k[1]) is before[k] for k in rebound), "the context manager must restore the committed functions"
    assert rebound and all(k[1] in GROUP_OF for k in rebound), f"a rebound name has no group: {rebound}"
    groups: dict[str, list[tuple[str, str]]] = {}
    for k in rebound:
        groups.setdefault(GROUP_OF[k[1]], []).append(k)
    configs: dict[str, list[str] | None] = {"python": [], "all_accelerated": sorted(groups), "the_accelerator_as_shipped": None}
    configs.update({f"only_{g}": [g] for g in sorted(groups)})
    configs.update({f"all_but_{g}": [x for x in sorted(groups) if x != g] for g in sorted(groups)})

    def rel_diff(x: np.ndarray, y: np.ndarray) -> float:
        return float(np.max(np.abs(x - y)) / max(float(np.max(np.abs(x))), 1e-300))

    def run(scene: tuple) -> dict[str, Any]:
        _CALLS.clear()
        t1 = time.perf_counter()
        rec = _full_record(scene)
        return {"calls": [(c["A"], c["B"], c["raised"]) for c in _CALLS], "leaves": _leaves(rec), "seconds": round(time.perf_counter() - t1, 2)}

    out_rows = []
    for _i, key, scene, _sha in _scenes(F, w):
        if key not in {tuple(x) for x in wanted}:
            continue
        per: dict[str, Any] = {}
        for name, on in configs.items():
            if on is None:  # Weaver's own context manager, to tie the hand-made configurations to the real thing
                with ACC.enable_round10_fast_hotpaths(backend="rust"):
                    per[name] = run(scene)
                continue
            patched = [k for g in on for k in groups[g]]
            for k in patched:
                setattr(sys.modules[k[0]], k[1], inside[k])
            try:
                per[name] = run(scene)
            finally:
                for k in patched:
                    setattr(sys.modules[k[0]], k[1], before[k])
        base, full, shipped = per["python"], per["all_accelerated"], per["the_accelerator_as_shipped"]
        assert len(full["calls"]) == len(shipped["calls"]) and all(x[0].tobytes() == y[0].tobytes() and x[1].tobytes() == y[1].tobytes() and x[2] == y[2] for x, y in zip(full["calls"], shipped["calls"])) \
            and not _leaf_diff(full["leaves"], shipped["leaves"], "a", "b"), "switching every function on by hand must equal the accelerator as shipped"
        table = {}
        for name, r in per.items():
            assert len(r["calls"]) == len(base["calls"])
            ident = lambda other: sum(int(x[0].tobytes() == y[0].tobytes()) + int(x[1].tobytes() == y[1].tobytes()) for x, y in zip(r["calls"], other["calls"]))  # noqa: E731,B023
            diffs = []
            for x, y in zip(r["calls"], base["calls"]):
                diffs.append(max(rel_diff(y[0], x[0]), rel_diff(y[1], x[1])))
                if x[2] != y[2]:
                    break  # after a differing branch the later matrices are no longer comparable
            ld = _leaf_diff(base["leaves"], r["leaves"], "python", "this_configuration")
            table[name] = {"functions_accelerated": "as shipped" if configs[name] is None else configs[name], "matrices": 2 * len(r["calls"]), "matrices_bit_identical_to_python": ident(base),
                           "matrices_bit_identical_to_all_accelerated": ident(full), "largest_relative_difference_from_python_before_any_differing_branch": max(diffs),
                           "calls_on_which_the_committed_assertion_fired": [i for i, x in enumerate(r["calls"]) if x[2]],
                           "leaves_of_the_record": len(r["leaves"]), "leaves_differing_from_python": len(ld), "which_leaves": ld, "seconds": r["seconds"]}
        out_rows.append({"world": world, "offset_label": key[0], "direction": key[1], "configurations": table})
    assert len(out_rows) == len(wanted)
    return {"rows": out_rows, "rayon_threads": threads, "names_the_accelerator_rebinds": [f"{k[0].split('.')[-1]}.{k[1]}" for k in rebound],
            "groups": {g: [f"{k[0].split('.')[-1]}.{k[1]}" for k in v] for g, v in groups.items()}}


# ----------------------------------------------------------------------------------------------------------------
# steps
# ----------------------------------------------------------------------------------------------------------------


def _stamp(step: str) -> dict[str, Any]:
    mods = dict(S.MODULES)
    mods[Path(__file__).name] = HERE
    return {"battery": STEM, "step": step, "namespace": S.NS14_SEEN, "modules": A.module_digests(mods), "nudge": [N_NUDGE, NUDGE_SEED]}


def _head(step: str, rt: dict[str, Any], prov: dict[str, Any], stamp: dict[str, Any]) -> dict[str, Any]:
    return {"script": STEM, "step": step, "what": "post hoc diagnosis on rows already seen; a description, no bar", "is_post_hoc_on_seen_worlds": True, "fresh_entropy_drawn": False,
            "runtime": rt, "world_primitives": prov, "seed_policy": C.seed_policy(S.NS14_SEEN, note="replay of tuples dev14 drew (worlds 2, 7 and 12, cell id 2); nothing new is drawn"),
            "module_sha256": stamp["modules"]}


def _pool(worker: Any, tasks: list[tuple], workers: int, stamp: dict[str, Any], key_fn: Any, rayon: str) -> tuple[dict[str, Any], list, dict[str, Any]]:
    """One pass of the unit pool with the accelerator's thread setting fixed for the worker processes."""
    old = os.environ.get("RAYON_NUM_THREADS")
    os.environ["RAYON_NUM_THREADS"] = rayon
    try:
        return P.run_units(worker, tasks, workers=workers, parts_dir=PARTS, key_fn=key_fn, stamp={**stamp, "rayon": rayon})
    finally:
        if old is None:
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = old


def _span(ledgers: list[dict[str, Any]]) -> dict[str, Any]:
    return {"started_utc": min(x["started_utc"] for x in ledgers), "ended_utc": max(x["ended_utc"] for x in ledgers), "passes": ledgers}


def _write_calls(path: Path, head: dict[str, Any], rows: dict[str, list[dict[str, Any]]]) -> str:
    """Strict JSON with one row per line: the matrices keep every digit and the file stays readable."""
    lines = ["{"]
    for k, v in head.items():
        lines.append(f" {json.dumps(k)}: {json.dumps(G._clean(v), allow_nan=False)},")
    lines.append(' "rows": {')
    names = list(rows)
    for b in names:
        lines.append(f"  {json.dumps(b)}: [")
        body = [json.dumps(G._clean(r), allow_nan=False, separators=(",", ":")) for r in rows[b]]
        lines += ["   " + x + ("," if i < len(body) - 1 else "") for i, x in enumerate(body)]
        lines.append("  ]" + ("," if b != names[-1] else ""))
    lines += [" }", "}"]
    txt = "\n".join(lines) + "\n"
    back = json.loads(txt)
    assert all(_bits(c["A"]) == _bits(d["A"]) and _bits(c["B"]) == _bits(d["B"]) for b in names for r, s in zip(rows[b], back["rows"][b]) for c, d in zip(r["calls"], s["calls"])), "a matrix did not survive the file"
    path.write_bytes(txt.encode("utf-8"))
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def step_rows(rt: dict[str, Any], prov: dict[str, Any], workers: int) -> int:
    stamp = _stamp("rows")
    passes, ledgers, failed_all = {}, [], []
    for label, backend, rayon, worlds, n_w in (("python", "python", "1", WORLDS, workers), ("accelerated", "auto", "1", WORLDS, workers), ("accelerated_eight_threads", "auto", "8", (TOGGLE_WORLD,), 1)):
        res, failed, ledger = _pool(_unit_rows, [(w, backend, label) for w in worlds], n_w, stamp, (lambda t: f"rows_{t[2]}_w{t[0]:02d}"), rayon)
        failed_all += failed
        ledgers.append({"pass": label, **ledger})
        units = [res[k] for k in sorted(res) if k.startswith(f"rows_{label}_w")]
        passes[label] = {"resolved_backend": sorted({u["resolved_backend"] for u in units}), "rayon_threads": sorted({str(u["rayon_threads"]) for u in units}), "seconds_in_worker": [u["seconds_rows"] for u in units],
                         "rows": sorted((r for u in units for r in u["rows"]), key=lambda r: (r["world"], r["row"]))}
    if failed_all:
        print("FAILED", failed_all)
        return 2
    assert passes["python"]["resolved_backend"] == ["python"] and passes["accelerated"]["resolved_backend"] == ["rust"] and passes["accelerated"]["rayon_threads"] == ["1"], {k: (v["resolved_backend"], v["rayon_threads"]) for k, v in passes.items()}
    assert passes["accelerated_eight_threads"]["resolved_backend"] == ["rust"] and passes["accelerated_eight_threads"]["rayon_threads"] == ["8"], passes["accelerated_eight_threads"]["rayon_threads"]
    assert len(passes["python"]["rows"]) == len(passes["accelerated"]["rows"]) == 90 and len(passes["accelerated_eight_threads"]["rows"]) == 30
    # one thread against eight, world 2: every matrix and every field of the row
    one = {r["row"]: r for r in passes["accelerated"]["rows"] if r["world"] == TOGGLE_WORLD}
    eight = {r["row"]: r for r in passes["accelerated_eight_threads"]["rows"]}
    assert set(one) == set(eight) and all(len(one[k]["calls"]) == len(eight[k]["calls"]) for k in one)
    n_mat = sum(2 * len(r["calls"]) for r in one.values())
    same_mat = sum(int(_bits(x["A"]) == _bits(y["A"])) + int(_bits(x["B"]) == _bits(y["B"])) for k in one for x, y in zip(one[k]["calls"], eight[k]["calls"]))
    fields = [f for f in next(iter(one.values())) if f != "calls"]
    cells_diff = sum(int(not _same(one[k][f], eight[k][f])) for k in one for f in fields)
    raised_same = sum(int(x["raised"] == y["raised"] and x["message"] == y["message"]) for k in one for x, y in zip(one[k]["calls"], eight[k]["calls"]))
    threads = {"world": TOGGLE_WORLD, "rows": len(one), "matrices_compared": n_mat, "matrices_bit_identical": same_mat, "calls_compared": n_mat // 2, "calls_with_the_same_outcome_and_message": raised_same,
               "row_fields_compared": len(one) * len(fields), "row_fields_differing": cells_diff,
               "source_reading": "none of the seven functions the accelerator rebinds contains a parallel loop (crates/vesuvius_fast/src/lib.rs); the parallel loops of the crate are in functions this path does not call"}
    head = {**_head("rows", rt, prov, stamp), "ledger": _span(ledgers), "units_failed_to_run": failed_all,
            "what_is_kept": "per row the fields of the frozen `committed_entry_point`, and per call of the committed envelope its two matrices, whether its assertion fired, and the assertion's text",
            "one_thread_against_eight": threads, "passes": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in passes.items()}}
    sha = _write_calls(HERE / f"{STEM}_calls.json", head, {"python": passes["python"]["rows"], "accelerated": passes["accelerated"]["rows"]})
    P.remove_parts(PARTS)
    print("rows:", {k: len(v["rows"]) for k, v in passes.items()}, "| seconds", {k: v["seconds_in_worker"] for k, v in passes.items()})
    print("one thread against eight:", {k: v for k, v in threads.items() if k != "source_reading"})
    print(f"{STEM}_calls.json sha256", sha)
    return 0


def _q(v: list[float]) -> dict[str, Any] | None:
    if not v:
        return None
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "min": float(a.min()), "median": float(np.median(a)), "max": float(a.max())}


def _load(name: str) -> dict[str, Any]:
    p = HERE / name
    assert p.exists(), f"{name} is missing: run the earlier step first"
    return json.loads(p.read_text(encoding="utf-8"))


def step_envelope(rt: dict[str, Any], prov: dict[str, Any]) -> int:
    import vesuvius_lab.round10_6_registration as R6
    import vesuvius_lab.round10_11_registration as R11

    orig = R6.loewner_psd_upper_envelope
    assert R11._STRICT_WHITENED_LOEWNER is orig, "nothing may stand in for the committed envelope in this process"
    started, t0 = _utc(), time.perf_counter()
    calls_doc = _load(f"{STEM}_calls.json")
    rows_py, rows_rs = calls_doc["rows"]["python"], calls_doc["rows"]["accelerated"]
    assert len(rows_py) == len(rows_rs) == 90
    assert {r["entropy_tuple"] for r in rows_py + rows_rs} == {f"{C.AUDIT_ROOT}-{S.NS14_SEEN}-{w}-2" for w in WORLDS}, "a row is not a replay of the three dev14 tuples"

    # the recording reproduces the frozen Part R tables, column by column
    c11_cols = list(S.C11_COLS) + ["volume_sha256_16"]
    frozen_check = {}
    for label, rows in (("python", rows_py), ("accelerated", rows_rs)):
        with (HERE / FROZEN_TABLES[label]).open(encoding="utf-8", newline="") as fh:
            frozen = {(x["world"], x["offset_label"], x["direction"]): x for x in csv.DictReader(fh)}
        assert len(frozen) == 90
        bad = [[r["world"], r["offset_label"], r["direction"], k] for r in rows for k in c11_cols if ("" if r.get(k) is None else str(r.get(k))) != frozen[(str(r["world"]), r["offset_label"], r["direction"])][k]]
        frozen_check[label] = {"frozen_table": FROZEN_TABLES[label], "frozen_table_sha256": G.sha256_file(HERE / FROZEN_TABLES[label]), "rows_compared": len(rows), "cells_compared": len(rows) * len(c11_cols),
                               "cells_differing": len(bad), "first_differences": bad[:10]}
    assert all(v["cells_differing"] == 0 for v in frozen_check.values()), f"the recording does not reproduce the frozen Part R tables: {frozen_check}"

    rel = lambda x, y: float(np.max(np.abs(x - y)) / max(float(np.max(np.abs(x))), 1e-300))  # noqa: E731
    calls: list[dict[str, Any]] = []
    for r, rr in zip(rows_py, rows_rs):
        assert (r["world"], r["row"], r["offset_label"], r["direction"]) == (rr["world"], rr["row"], rr["offset_label"], rr["direction"]) and len(r["calls"]) == len(rr["calls"])
        assert r["scene_sha256_16"] == rr["scene_sha256_16"] and r["volume_sha256_16"] == rr["volume_sha256_16"], "the scene must be the same bits under both backends"
        for ci, (c, cr) in enumerate(zip(r["calls"], rr["calls"])):
            Am, Bm, Ar, Br, eps = np.asarray(c["A"], dtype=np.float64), np.asarray(c["B"], dtype=np.float64), np.asarray(cr["A"], dtype=np.float64), np.asarray(cr["B"], dtype=np.float64), float(c["eps"])
            assert Am.shape == Bm.shape == Ar.shape == Br.shape == (6, 6) and float(cr["eps"]) == eps, "six fit parameters are expected"
            tp, tr = transparent(Am, Bm, eps), transparent(Ar, Br, eps)
            raised_py, out_py = _raises(orig, Am, Bm, eps)
            raised_rs, out_rs = _raises(orig, Ar, Br, eps)
            assert raised_py == bool(c["raised"]) == tp["fires"] and raised_rs == bool(cr["raised"]) == tr["fires"], "the committed envelope must repeat itself on the recorded matrices"
            assert (out_py == c["message"]) if raised_py else (np.array_equal(out_py[0], tp["M_env"]) and out_py[1] == tp["audit"]), "the copy without assertions must match the committed envelope"
            assert (out_rs == cr["message"]) if raised_rs else (np.array_equal(out_rs[0], tr["M_env"]) and out_rs[1] == tr["audit"]), "the copy without assertions must match the committed envelope"
            perm_raise, perm_ratio = 0, []
            for p in itertools.permutations(range(6)):
                ix = np.ix_(p, p)
                Ap, Bp = np.ascontiguousarray(Am[ix]), np.ascontiguousarray(Bm[ix])
                perm_raise += int(_raises(orig, Ap, Bp, eps)[0])
                perm_ratio.append(transparent(Ap, Bp, eps)["min_eig_over_scale"])
            rng = np.random.default_rng([NUDGE_SEED, int(r["world"]), int(r["row"]), ci])
            nudge_raise = sum(int(_raises(orig, Am * (1.0 + ULP * rng.integers(-1, 2, size=Am.shape)), Bm * (1.0 + ULP * rng.integers(-1, 2, size=Bm.shape)), eps)[0]) for _ in range(N_NUDGE))
            M_wf, _audit, ok_wf = R11.whitening_free_psd_upper_bound(Am, Bm, eps=eps, n_random_probes=32)
            M_wf_rs, _audit_rs, ok_wf_rs = R11.whitening_free_psd_upper_bound(Ar, Br, eps=eps, n_random_probes=32)
            calls.append({
                "world": r["world"], "row": r["row"], "offset_label": r["offset_label"], "direction": r["direction"], "call": ci, "eps": eps,
                "clipped_eigenvalues_A": tp["clipped_a"], "clipped_eigenvalues_B": tp["clipped_b"], "singular_input": bool(tp["clipped_a"] + tp["clipped_b"] > 0),
                "singular_input_under_the_accelerator": bool(tr["clipped_a"] + tr["clipped_b"] > 0),
                "singular_by_ratio": bool(min(tp["ratio_a"], tp["ratio_b"]) < RELATIVE_THRESHOLD), "singular_by_ratio_under_the_accelerator": bool(min(tr["ratio_a"], tr["ratio_b"]) < RELATIVE_THRESHOLD),
                "smallest_eigenvalue_A": float(tp["ev_a"][0]), "smallest_eigenvalue_B": float(tp["ev_b"][0]), "largest_eigenvalue_A": float(tp["ev_a"][-1]), "largest_eigenvalue_B": float(tp["ev_b"][-1]),
                "smallest_eigenvalue_A_over_largest": tp["ratio_a"], "smallest_eigenvalue_B_over_largest": tp["ratio_b"],
                "smallest_eigenvalue_A_over_largest_under_the_accelerator": tr["ratio_a"], "smallest_eigenvalue_B_over_largest_under_the_accelerator": tr["ratio_b"],
                "largest_clipped_eigenvalue_abs": tp["largest_clipped_abs"], "largest_clipped_eigenvalue_abs_under_the_accelerator": tr["largest_clipped_abs"],
                "smallest_eigenvalue_of_either_matrix": float(min(tp["ev_a"][0], tp["ev_b"][0])), "smallest_eigenvalue_of_either_matrix_under_the_accelerator": float(min(tr["ev_a"][0], tr["ev_b"][0])),
                "inputs_bit_identical_across_backends": bool(_bits(Am) == _bits(Ar) and _bits(Bm) == _bits(Br)), "A_relative_difference_across_backends": rel(Am, Ar), "B_relative_difference_across_backends": rel(Bm, Br),
                "raised_python": raised_py, "raised_accelerated": raised_rs, "min_eig_over_scale_python": tp["min_eig_over_scale"], "min_eig_over_scale_accelerated": tr["min_eig_over_scale"],
                "relabel_orders": len(perm_ratio), "relabel_raises": perm_raise, "relabel_min_eig_over_scale": _q(perm_ratio), "nudge_copies": N_NUDGE, "nudge_raises": nudge_raise,
                "fallback_bound_ok": bool(ok_wf), "fallback_bound_ok_under_the_accelerator": bool(ok_wf_rs),
                "whitened_against_fallback_relative_difference": rel(tp["M_env"], M_wf), "trace_fallback_over_trace_whitened": float(np.trace(M_wf) / np.trace(tp["M_env"])),
                "whitened_bound_python_against_accelerated": rel(tp["M_env"], tr["M_env"]), "fallback_bound_python_against_accelerated": rel(M_wf, M_wf_rs),
            })
    for c in calls:
        fr = (c["relabel_raises"] + c["nudge_raises"] + int(c["raised_python"]) + int(c["raised_accelerated"])) / (c["relabel_orders"] + c["nudge_copies"] + 2)
        c["class"] = "never_raises" if fr == 0.0 else ("always_raises" if fr == 1.0 else "decided_by_rounding")
        c["class_in_pure_python_alone"] = ("never_raises" if (c["relabel_raises"] + c["nudge_raises"] + int(c["raised_python"])) == 0
                                           else ("always_raises" if (c["relabel_raises"] + c["nudge_raises"] + int(c["raised_python"])) == (c["relabel_orders"] + c["nudge_copies"] + 1) else "decided_by_rounding"))
    sing, reg = [c for c in calls if c["singular_input"]], [c for c in calls if not c["singular_input"]]
    by_row: dict[tuple, list[dict[str, Any]]] = {}
    for c in calls:
        by_row.setdefault((c["world"], c["row"]), []).append(c)
    for c in calls:  # once the two backends have taken different bounds on a row, what they hand the envelope later is no longer comparable
        c["before_any_differing_branch"] = not any(x["raised_python"] != x["raised_accelerated"] and x["call"] < c["call"] for x in by_row[(c["world"], c["row"])])

    def row_class(cs: list[dict[str, Any]], key: str = "class") -> str:
        return "decided_by_rounding" if any(c[key] == "decided_by_rounding" for c in cs) else ("always_raises" if any(c[key] == "always_raises" for c in cs) else "never_raises")

    def block(sub: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "calls": len(sub), "rows": len({(c["world"], c["row"]) for c in sub}),
            "raised_python": sum(c["raised_python"] for c in sub), "raised_accelerated": sum(c["raised_accelerated"] for c in sub), "raised_on_one_backend_only": sum(c["raised_python"] != c["raised_accelerated"] for c in sub),
            "class": dict(sorted(Counter(c["class"] for c in sub).items())), "class_in_pure_python_alone": dict(sorted(Counter(c["class_in_pure_python_alone"] for c in sub).items())),
            "relabel_raises_of_evaluations": [sum(c["relabel_raises"] for c in sub), sum(c["relabel_orders"] for c in sub)],
            "nudge_raises_of_copies": [sum(c["nudge_raises"] for c in sub), sum(c["nudge_copies"] for c in sub)],
            "calls_on_which_some_but_not_all_orders_raise": sum(0 < c["relabel_raises"] < c["relabel_orders"] for c in sub),
            "calls_on_which_some_but_not_all_copies_raise": sum(0 < c["nudge_raises"] < c["nudge_copies"] for c in sub),
            "min_eig_over_scale_python": _q([c["min_eig_over_scale_python"] for c in sub]), "lowest_min_eig_over_scale_over_the_720_orders": _q([c["relabel_min_eig_over_scale"]["min"] for c in sub]),
            "smallest_eigenvalue_A_over_largest": _q([c["smallest_eigenvalue_A_over_largest"] for c in sub]), "smallest_eigenvalue_B_over_largest": _q([c["smallest_eigenvalue_B_over_largest"] for c in sub]),
            "whitened_against_fallback_relative_difference": _q([c["whitened_against_fallback_relative_difference"] for c in sub]),
            "trace_fallback_over_trace_whitened": _q([c["trace_fallback_over_trace_whitened"] for c in sub]),
            "fallback_bound_failed": sum(not (c["fallback_bound_ok"] and c["fallback_bound_ok_under_the_accelerator"]) for c in sub),
            "before_any_differing_branch__inputs_python_against_accelerated": _q([max(c["A_relative_difference_across_backends"], c["B_relative_difference_across_backends"]) for c in sub if c["before_any_differing_branch"]]),
            "before_any_differing_branch__whitened_bound_python_against_accelerated": _q([c["whitened_bound_python_against_accelerated"] for c in sub if c["before_any_differing_branch"]]),
            "before_any_differing_branch__fallback_bound_python_against_accelerated": _q([c["fallback_bound_python_against_accelerated"] for c in sub if c["before_any_differing_branch"]]),
        }

    same_branch = [c for c in calls if c["before_any_differing_branch"]]
    # The committed code calls the envelope twice per fit (`round10_6_registration.py` lines 1217 and 1227): first on the two score matrices with eps 1e-12, then on the two
    # parameter covariances with eps 1e-9.  The first matrix of the first call is the Bartlett matrix after line 1215 has set its negative eigenvalues to zero.
    assert all(c["eps"] == (1e-12 if c["call"] % 2 == 0 else 1e-9) for c in calls), "the calls are expected in pairs: score matrices with eps 1e-12, then covariances with eps 1e-9"
    by_kind = {"score_matrices": [c for c in calls if c["call"] % 2 == 0], "covariances": [c for c in calls if c["call"] % 2 == 1]}

    def margins(sub: list[dict[str, Any]]) -> dict[str, Any]:
        s, g = [c for c in sub if c["singular_input"]], [c for c in sub if not c["singular_input"]]
        eps_k = sub[0]["eps"]
        low = min(min(c["smallest_eigenvalue_of_either_matrix"], c["smallest_eigenvalue_of_either_matrix_under_the_accelerator"]) for c in g)
        return {
            "calls": len(sub), "eps": eps_k, "calls_with_a_singular_input": len(s),
            "absolute__singular_calls_largest_clipped_eigenvalue_abs": max((x for c in s for x in (c["largest_clipped_eigenvalue_abs"], c["largest_clipped_eigenvalue_abs_under_the_accelerator"]) if x is not None), default=None),
            "absolute__regular_calls_smallest_eigenvalue_of_either_matrix": low, "absolute__regular_calls_smallest_eigenvalue_over_eps": low / eps_k,
            "relative__singular_calls_largest_ratio_abs": max((max(abs(min(c["smallest_eigenvalue_A_over_largest"], c["smallest_eigenvalue_B_over_largest"])),
                                                                   abs(min(c["smallest_eigenvalue_A_over_largest_under_the_accelerator"], c["smallest_eigenvalue_B_over_largest_under_the_accelerator"]))) for c in s), default=None),
            "relative__regular_calls_smallest_ratio": min(min(c["smallest_eigenvalue_A_over_largest"], c["smallest_eigenvalue_B_over_largest"], c["smallest_eigenvalue_A_over_largest_under_the_accelerator"],
                                                              c["smallest_eigenvalue_B_over_largest_under_the_accelerator"]) for c in g),
            "regular_calls_smallest_ratio_A": min(min(c["smallest_eigenvalue_A_over_largest"], c["smallest_eigenvalue_A_over_largest_under_the_accelerator"]) for c in g),
            "regular_calls_smallest_ratio_B": min(min(c["smallest_eigenvalue_B_over_largest"], c["smallest_eigenvalue_B_over_largest_under_the_accelerator"]) for c in g),
            "largest_eigenvalue_of_either_matrix": _q([max(c["largest_eigenvalue_A"], c["largest_eigenvalue_B"]) for c in sub]),
            "smallest_eigenvalue_of_either_matrix_on_regular_calls": _q([c["smallest_eigenvalue_of_either_matrix"] for c in g]),
        }

    switch = {
        "absolute": "an eigenvalue of either matrix below the eps of the call, the clip the envelope itself applies", "relative": f"the smallest eigenvalue of either matrix below {RELATIVE_THRESHOLD} times its largest",
        "relative_threshold": RELATIVE_THRESHOLD,
        "calls_singular": {"absolute_python": len(sing), "absolute_accelerated": sum(c["singular_input_under_the_accelerator"] for c in calls),
                           "relative_python": sum(c["singular_by_ratio"] for c in calls), "relative_accelerated": sum(c["singular_by_ratio_under_the_accelerator"] for c in calls)},
        "calls_on_which_all_four_agree": sum(len({c["singular_input"], c["singular_input_under_the_accelerator"], c["singular_by_ratio"], c["singular_by_ratio_under_the_accelerator"]}) == 1 for c in calls),
        "margins_by_kind_of_call": {k: margins(v) for k, v in by_kind.items()},
    }
    stamp = _stamp("envelope")
    out = {
        **_head("envelope", rt, prov, stamp), "ledger": {"started_utc": started, "ended_utc": _utc(), "elapsed_s": round(time.perf_counter() - t0, 1)},
        "input": {"file": f"{STEM}_calls.json", "sha256": G.sha256_file(HERE / f"{STEM}_calls.json")},
        "tolerance_of_the_committed_assertion": "smallest eigenvalue of (envelope minus either matrix) >= -1e-7 * scale",
        "clip": "eigenvalues below eps are raised to eps before the whitening; eps is 1e-12 on the score matrices (even calls) and 1e-9 on the covariances (odd calls)",
        "the_two_kinds_of_call": {
            "score_matrices": "even calls: `loewner_psd_upper_envelope(M_bart_psd, M_iid_eff, eps=1e-12)`, `round10_6_registration.py` line 1217",
            "covariances": "odd calls: `loewner_psd_upper_envelope(cov_sand, cov_gn_floor, eps=1e-9)`, line 1227",
            "source_reading": ("line 1215 sets the negative eigenvalues of the Bartlett score matrix to zero before the call at line 1217, so a Bartlett matrix that is not positive definite reaches the envelope "
                               "as a first matrix with an eigenvalue of zero up to rounding; the recording holds the matrix after that step only, so this is read from the code and not measured"),
            "calls": {k: len(v) for k, v in by_kind.items()}, "calls_with_a_singular_input": {k: sum(c["singular_input"] for c in v) for k, v in by_kind.items()},
        },
        "nudge": {"copies_per_call": N_NUDGE, "size": "each entry times 1, 1 + 2^-52 or 1 - 2^-52", "seed_of_the_signs": [NUDGE_SEED, "world", "row", "call"], "draws_no_world": True},
        "the_recording_reproduces_the_frozen_part_R_tables": frozen_check,
        "rows": len(by_row), "rows_on_which_the_committed_envelope_raised": {"python": sum(any(c["raised_python"] for c in cs) for cs in by_row.values()), "accelerated": sum(any(c["raised_accelerated"] for c in cs) for cs in by_row.values())},
        "calls": len(calls), "calls_per_row": dict(sorted(Counter(len(cs) for cs in by_row.values()).items())),
        "inputs_across_backends": {
            "calls_with_bit_identical_inputs": sum(c["inputs_bit_identical_across_backends"] for c in calls),
            "calls_before_any_differing_branch": len(same_branch),
            "relative_difference_A_before_any_differing_branch": _q([c["A_relative_difference_across_backends"] for c in same_branch]),
            "relative_difference_B_before_any_differing_branch": _q([c["B_relative_difference_across_backends"] for c in same_branch]),
            "calls_after_a_differing_branch": [{"world": c["world"], "row": c["row"], "offset_label": c["offset_label"], "direction": c["direction"], "call": c["call"], "A_relative_difference": c["A_relative_difference_across_backends"],
                                                "B_relative_difference": c["B_relative_difference_across_backends"]} for c in calls if not c["before_any_differing_branch"]],
        },
        "two_ways_of_calling_an_input_singular": switch,
        "calls_with_a_singular_input": block(sing), "calls_with_regular_inputs": block(reg),
        "which_matrix_is_singular": dict(sorted(Counter(f"A:{c['clipped_eigenvalues_A']} B:{c['clipped_eigenvalues_B']}" for c in sing).items())),
        "position_of_the_singular_calls_within_the_row": dict(sorted(Counter(c["call"] for c in sing).items())),
        "rows_by_class": dict(sorted(Counter(row_class(cs) for cs in by_row.values()).items())),
        "rows_by_class_in_pure_python_alone": dict(sorted(Counter(row_class(cs, "class_in_pure_python_alone") for cs in by_row.values()).items())),
        "rows_with_a_singular_input": [{"world": k[0], "row": k[1], "offset_label": cs[0]["offset_label"], "direction": cs[0]["direction"], "class": row_class(cs), "class_in_pure_python_alone": row_class(cs, "class_in_pure_python_alone"),
                                        "raised_python": any(c["raised_python"] for c in cs), "raised_accelerated": any(c["raised_accelerated"] for c in cs),
                                        "singular_calls": [{kk: c[kk] for kk in ("call", "raised_python", "raised_accelerated", "relabel_raises", "relabel_orders", "nudge_raises", "nudge_copies", "min_eig_over_scale_python",
                                                                                 "min_eig_over_scale_accelerated", "relabel_min_eig_over_scale", "whitened_against_fallback_relative_difference",
                                                                                 "smallest_eigenvalue_A", "smallest_eigenvalue_A_over_largest")} for c in cs if c["singular_input"]]}
                                       for k, cs in sorted(by_row.items()) if any(c["singular_input"] for c in cs)],
    }
    assert switch["calls_on_which_all_four_agree"] == len(calls), f"the backends or the two criteria disagree on which inputs are singular: {switch}"
    sha = G.write_json(HERE / f"{STEM}_envelope.json", out)
    print("calls", len(calls), "| raised rows", out["rows_on_which_the_committed_envelope_raised"], "| identical inputs", out["inputs_across_backends"]["calls_with_bit_identical_inputs"])
    print("singular", json.dumps(out["calls_with_a_singular_input"]))
    print("regular", json.dumps(out["calls_with_regular_inputs"]))
    print("switch", json.dumps(switch))
    print("rows by class", out["rows_by_class"], "| in pure Python alone", out["rows_by_class_in_pure_python_alone"], "| seconds", out["ledger"]["elapsed_s"])
    print(f"{STEM}_envelope.json sha256", sha)
    return 0


def step_branch(rt: dict[str, Any], prov: dict[str, Any], workers: int) -> int:
    env = _load(f"{STEM}_envelope.json")
    singular = {w: sorted(r["row"] for r in env["rows_with_a_singular_input"] if r["world"] == w) for w in WORLDS}
    stamp = {**_stamp("branch"), "envelope_sha256": G.sha256_file(HERE / f"{STEM}_envelope.json")}
    res, failed, ledger = _pool(_unit_branch, [(w, b, singular[w]) for b in ("python", "auto") for w in WORLDS], workers, stamp, (lambda t: f"branch_{t[1]}_w{t[0]:02d}"), "1")
    if failed:
        print("FAILED", failed)
        return 2
    by_backend: dict[str, dict[tuple, dict[str, Any]]] = {"python": {}, "accelerated": {}}
    for k in sorted(res):
        u = res[k]
        assert u["resolved_backend"] in ("python", "rust") and (u["resolved_backend"] == "python" or u["rayon_threads"] == 1)
        for r in u["rows"]:
            by_backend["python" if u["resolved_backend"] == "python" else "accelerated"][(r["world"], r["row"])] = r
    assert set(by_backend["python"]) == set(by_backend["accelerated"]) and len(by_backend["python"]) == 90
    last = lambda d: d["relative_difference"] is not None and d["relative_difference"] < LAST_DIGITS  # noqa: E731

    def across_block() -> dict[str, Any]:
        return {"rows": 0, "leaves_compared": 0, "rows_with_a_differing_leaf": 0, "leaves_differing": 0, "of_which_in_the_last_digits_only": 0, "of_which_visible": 0, "verdict_or_reason_differs_on_rows": 0,
                "largest_relative_difference": 0.0, "visible": [], "last_digit_leaves": Counter()}

    def add(ac: dict[str, Any], key: tuple, d: list[dict[str, Any]], n_leaves: int) -> None:
        ac["rows"] += 1
        ac["leaves_compared"] += n_leaves
        ac["rows_with_a_differing_leaf"] += int(bool(d))
        ac["leaves_differing"] += len(d)
        ac["verdict_or_reason_differs_on_rows"] += int(any(x["leaf"] in ("verdict", "reason") for x in d))
        ac["largest_relative_difference"] = max([ac["largest_relative_difference"]] + [x["relative_difference"] for x in d if x["relative_difference"] is not None])
        for x in d:
            if last(x):
                ac["of_which_in_the_last_digits_only"] += 1
                ac["last_digit_leaves"][x["leaf"]] += 1
            else:
                ac["of_which_visible"] += 1
                ac["visible"].append({"world": key[0], "row": key[1], **x})

    regular_across = across_block()
    singular_across = {r: across_block() for r in REGIMES}
    between_bounds = {b: {"rows": 0, "rows_on_which_a_leaf_changes": 0, "leaves_changing": 0, "largest_relative_difference": 0.0, "leaves": Counter(), "verdict_or_reason_changes_on_rows": 0} for b in by_backend}
    rows_out = []
    for key in sorted(by_backend["python"]):
        rp, rr = by_backend["python"][key], by_backend["accelerated"][key]
        assert rp["singular"] == rr["singular"] and (rp["offset_label"], rp["direction"]) == (rr["offset_label"], rr["direction"])
        n_leaves = len(rp["records"]["committed"])
        if not rp["singular"]:
            d = _leaf_diff(rp["records"]["committed"], rr["records"]["committed"], "python", "accelerated")
            add(regular_across, key, d, n_leaves)
            continue
        row = {"world": key[0], "row": key[1], "offset_label": rp["offset_label"], "direction": rp["direction"], "leaves_of_the_record": n_leaves,
               "singular_calls": {"python": rp["singular_calls"], "accelerated": rr["singular_calls"]},
               "committed_assertion_fires_on_singular_calls": {"python": rp["committed_assertion_fires_on"], "accelerated": rr["committed_assertion_fires_on"]},
               "telemetry": {"python": rp["telemetry"], "accelerated": rr["telemetry"]},
               "verdict_and_reason": {b: {r: [by_backend[b][key]["records"][r].get("verdict"), by_backend[b][key]["records"][r].get("reason")] for r in REGIMES} for b in by_backend},
               "interval_um": {b: {r: [by_backend[b][key]["records"][r].get("nonrigid_orig_ci_low_um"), by_backend[b][key]["records"][r].get("nonrigid_orig_ci_high_um")] for r in REGIMES} for b in by_backend}}
        for b in by_backend:
            rec = by_backend[b][key]["records"]
            d = _leaf_diff(rec["fallback_on_singular"], rec["whitened_on_singular"], "fallback_on_singular", "whitened_on_singular")
            row[f"{b}__fallback_against_whitened"] = d
            row[f"{b}__committed_equals"] = [r for r in ("fallback_on_singular", "whitened_on_singular") if not _leaf_diff(rec["committed"], rec[r], "committed", r)]
            bb = between_bounds[b]
            bb["rows"] += 1
            bb["rows_on_which_a_leaf_changes"] += int(bool(d))
            bb["leaves_changing"] += len(d)
            bb["largest_relative_difference"] = max([bb["largest_relative_difference"]] + [x["relative_difference"] for x in d if x["relative_difference"] is not None])
            bb["verdict_or_reason_changes_on_rows"] += int(any(x["leaf"] in ("verdict", "reason") for x in d))
            for x in d:
                bb["leaves"][x["leaf"]] += 1
        for r in REGIMES:
            d = _leaf_diff(rp["records"][r], rr["records"][r], "python", "accelerated")
            row[f"{r}__python_against_accelerated"] = d
            add(singular_across[r], key, d, n_leaves)
        rows_out.append(row)
    for bb in between_bounds.values():
        bb["leaves"] = dict(sorted(bb["leaves"].items()))
    for ac in [regular_across, *singular_across.values()]:
        ac["last_digit_leaves"] = dict(sorted(ac["last_digit_leaves"].items()))
    out = {**_head("branch", rt, prov, stamp), "ledger": ledger, "units_failed_to_run": failed,
           "input": {"file": f"{STEM}_envelope.json", "sha256": stamp["envelope_sha256"]},
           "regimes": {"committed": "as committed: the fallback takes over when the committed assertion fires", "fallback_on_singular": "the committed fallback bound on every call whose input is singular",
                       "whitened_on_singular": "the committed whitened envelope on every such call, assertion or not"},
           "singular_means": "an eigenvalue of either matrix below the clip the envelope itself applies",
           "what_is_compared": f"every leaf of the record the committed entry point returns, except its own counter block `{TELEMETRY_LEAF}`", "last_digits_means": f"a relative difference below {LAST_DIGITS}",
           "rows": len(by_backend["python"]), "rows_with_a_singular_input": len(rows_out),
           "rows_without_a_singular_input__python_against_accelerated": regular_across,
           "rows_with_a_singular_input__python_against_accelerated_under_the_same_rule": singular_across,
           "rows_with_a_singular_input__the_two_bounds_on_the_same_backend": between_bounds, "by_row_with_a_singular_input": rows_out}
    sha = G.write_json(HERE / f"{STEM}_branch.json", out)
    P.remove_parts(PARTS)
    short = lambda ac: {k: v for k, v in ac.items() if k not in ("visible", "last_digit_leaves")}  # noqa: E731
    print("regular rows, python against accelerated:", short(regular_across), "| leaves", regular_across["last_digit_leaves"], "| visible", regular_across["visible"][:4])
    for r in REGIMES:
        print(f"singular rows, {r}:", short(singular_across[r]), "| leaves", singular_across[r]["last_digit_leaves"])
        for v in singular_across[r]["visible"][:24]:
            print("    visible", v)
    print("the two bounds:", {b: {k: v for k, v in bb.items() if k != "leaves"} for b, bb in between_bounds.items()}, "| leaves", between_bounds["python"]["leaves"])
    print(f"{STEM}_branch.json sha256", sha)
    return 0


def step_toggle(rt: dict[str, Any], prov: dict[str, Any]) -> int:
    stamp = _stamp("toggle")
    res, failed, ledger = _pool(_unit_toggle, [(TOGGLE_WORLD, [list(x) for x in TOGGLE_ROWS])], 1, stamp, (lambda t: f"toggle_w{t[0]:02d}"), "1")
    if failed:
        print("FAILED", failed)
        return 2
    u = res[sorted(res)[0]]
    assert u["rayon_threads"] == 1
    groups = sorted(u["groups"])
    summary = {}
    for g in groups:
        only = [r["configurations"][f"only_{g}"] for r in u["rows"]]
        but = [r["configurations"][f"all_but_{g}"] for r in u["rows"]]
        summary[g] = {"names": u["groups"][g],
                      "alone_it_changes_a_matrix_on_rows": sum(c["matrices_bit_identical_to_python"] < c["matrices"] for c in only),
                      "alone_it_reproduces_every_matrix_of_the_full_accelerator_on_rows": sum(c["matrices_bit_identical_to_all_accelerated"] == c["matrices"] for c in only),
                      "without_it_every_matrix_equals_python_on_rows": sum(c["matrices_bit_identical_to_python"] == c["matrices"] for c in but),
                      "alone_leaves_differing_from_python": [c["leaves_differing_from_python"] for c in only], "alone_which_leaves": sorted({x["leaf"] for c in only for x in c["which_leaves"]}),
                      "without_it_leaves_differing_from_python": [c["leaves_differing_from_python"] for c in but], "without_it_which_leaves": sorted({x["leaf"] for c in but for x in c["which_leaves"]})}
    out = {**_head("toggle", rt, prov, stamp), "ledger": ledger, "units_failed_to_run": failed, "rayon_threads": u["rayon_threads"], "rows": [[TOGGLE_WORLD, *x] for x in TOGGLE_ROWS],
           "names_the_accelerator_rebinds": u["names_the_accelerator_rebinds"],
           "switching_every_function_on_by_hand_equals_the_accelerator_as_shipped": True,
           "all_accelerated": [{k: r["configurations"]["all_accelerated"][k] for k in ("matrices", "matrices_bit_identical_to_python", "calls_on_which_the_committed_assertion_fired", "leaves_of_the_record", "leaves_differing_from_python")} for r in u["rows"]],
           "by_function": summary, "by_row": u["rows"]}
    sha = G.write_json(HERE / f"{STEM}_toggle.json", out)
    P.remove_parts(PARTS)
    print("all accelerated:", out["all_accelerated"])
    for g in groups:
        print(f"{g:<18}", {k: v for k, v in summary[g].items() if k != "names"})
    print(f"{STEM}_toggle.json sha256", sha)
    return 0


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=("rows", "envelope", "branch", "toggle", "all"))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    _, prov = G.install_world_primitives()
    A.refuse_reserved(S.NS14_SEEN)
    for step in (("rows", "envelope", "branch", "toggle") if a.step == "all" else (a.step,)):
        rc = {"rows": lambda: step_rows(rt, prov, a.workers), "envelope": lambda: step_envelope(rt, prov), "branch": lambda: step_branch(rt, prov, a.workers), "toggle": lambda: step_toggle(rt, prov)}[step]()
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
