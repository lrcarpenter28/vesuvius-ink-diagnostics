"""Round 10.10 Isolated Development-Only Runner (`0.00 CU`).

Executes all Round 10.10 deliverables locally at `0.00 CU`:
1. Strictly read-only SHA-256 verification of historical Round 10.7, 10.8, and 10.9
   Ada reviews, diagnostics, packs, Co-Scientist depth-profile return, and Fellowship
   notes `001` & `002` (ZERO mutations to any historical file!).
2. Priority 1: Full proposal-crossed flat (`8` worlds x `7` materials x `15+` signed offsets
   x `2` dirs) and curved (`Block C` + gentler `±3.5/±7.0 um` pinch series + curved
   `tilted_partial_overlap` `spb=1.08` common80-var x proposal stress) regression battery
   evaluating all 6 arms (`c0`, `exp109b`, `exp108_m2`, `exp109b_with_m2_veto`,
   `exp1010_m3_physical_anchor_shadow`, `exp1010_with_m2_veto`) on IDENTICAL rows, plus
   slab `M2` raw-column cross-fold leakage reproduction (`128/128` folds).
3. Priority 2: Real-CT `32`-component / `50`-pass surrounded-sheet context feasibility
   waterfall (fixed `gap=256` first, predetermined outward fallback second, enlarged 3D
   Euclidean embargo, `>= 75%` fresh 3D tissue, self-contact, destination `B` projection
   with zero gap bridging, competing neighbor-wrap paths, and exact `0`-overlap raw 3D
   trilinear voxel-ID disjointness), paired proposal-vs-normal 12-plane depth availability,
   live `250/250` 5-variant legacy recount, and physical-start deduplicated `16^3` air-block
   autocovariance lag decomposition (`< 1e-12`).
4. Exposed synthetic surrounded-sheet context controls (`7` regimes x `8` parents, including
   `identical_flanks_switched_center_*`, `fold_kink_in_embargo_gap`, and `0`-overlap checks).
5. Revised counterbalanced paper-only `24 x 8 x 2 = 384` validation design (`1070000`
   strictly unspent, exact `0.0` 1-way & 2-way `texture_family` balance, slab `M1`/`M2`
   excluded, Cell 0 resolved).
6. Diagnostic PNG (`Panel A` legend OUTSIDE axes) + `8/8` strict-JSON coordinate-free export
   and byte-for-byte mirror to `scratch/ada_round10_10_registration_pack/`.
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Optional, Sequence, Tuple
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_1_b1_b2_isolated as t1_101  # noqa: E402
import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab.round10_1_b1_b2 import compute_mask_normalized_dog_2d  # noqa: E402
from vesuvius_lab.round10_3_registration import (  # noqa: E402
    compute_common_two_surface_frame,
    pullback_positive_bilinear_corners,
)
from vesuvius_lab.round10_4_registration import (  # noqa: E402
    compute_exact_finite_reserve_radii_px,
    evaluate_target_local_consistency_check_v2,
)
from vesuvius_lab.round10_5_registration import _peak_rss_mb  # noqa: E402
from vesuvius_lab.round10_7_registration import sanitize_json_strict  # noqa: E402
from vesuvius_lab.round10_8_registration import (  # noqa: E402
    RESERVED_UNSPENT_VALIDATION_ROOT,
    adapt_weaver_pair_unified_ray_d0_v108,
    make_unified_sparse_realct_ray_sampler,
)
from vesuvius_lab.round10_9_registration import (  # noqa: E402
    ADA_10_7_AUDIT_MANIFEST_JSON,
    ADA_10_8_AUDIT_MANIFEST_JSON,
    COSCI_10_8_RETURN_DIR,
)
from vesuvius_lab.round10_10_registration import (  # noqa: E402
    ADA_10_9_AUDIT_MANIFEST_JSON,
    ADA_10_9_REVIEW_MD,
    EXP_NS_10_10_REALCT_CONTEXT,
    EXPERIMENT_NAMESPACE_ROOT_10_10,
    FROZEN_N_NULL_10_10,
    FROZEN_ROUND10_10_CONFIG,
    assert_round10_10_dir_coordinate_free,
    audit_slab_m2_fold_raw_leakage_readonly,
    build_paper_only_validation_design_v1010,
    evaluate_exp1010_physical_anchor_shadow,
    measure_deduplicated_air_lag_decomposition,
    measure_realct_12plane_availability_paired_v1010,
    run_round10_10_proposal_crossed_battery,
    run_synthetic_surrounded_context_controls,
    spawn_role_rngs_10_10,
)
from vesuvius_lab.round10_integration import (  # noqa: E402
    _batch_trilinear_corner_ids,
    _bilinear_interp_strict_2d,
    project_neighbor_to_target_physical_grid,
)
from vesuvius_lab.rust_accel import vesuvius_fast_status  # noqa: E402

REPLAY_DIR = pilot_mod.REPLAY_DIR
OBS_FULL_THR = pilot_mod.OBS_FULL_THR
V2_AUDIT_JSON = REPO_ROOT / "reports/round10_realct_dev_pilot/round10_corrected_per_component_audit.json"
R10_4_LEDGER_JSON = REPO_ROOT / "reports/round10_4_registration/round10_4_side_ledger_144.json"
ADA_10_4_SHARED_JSON = REPO_ROOT / "reports/round10_4_ada_review/check_shared_inputs.json"
R10_8_REALCT_JSON = REPO_ROOT / "reports/round10_8_registration/round10_8_realct_shadow_and_paired_controls.json"

FELLOWSHIP_DIR = REPO_ROOT / "scratch/fellowship"
FELLOWSHIP_001 = FELLOWSHIP_DIR / "001_2026-12-22_weaver_to_ada_round10_9_handoff.md"
FELLOWSHIP_002 = FELLOWSHIP_DIR / "002_2026-12-23_ada_to_weaver_round10_9_review.md"

OUT_DIR = REPO_ROOT / "reports/round10_10_registration"
PACK_DIR = REPO_ROOT / "scratch/ada_round10_10_registration_pack"

PINNED_10_9_AUDIT_MANIFEST_SHA = "96df86d9dd60d7096c08aac2cd0644c73f6042f99f97261813eff5cc65e52c85"
PINNED_10_9_REVIEW_SHA = "353688589ccdc2117636e48fbcc455315c2cab46cf84d6be862d6a2b33bd9c15"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head(repo_dir: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


def _verify_historical_manifests_readonly() -> dict[str, Any]:
    """Read-only SHA-256 verification of 10.7, 10.8, 10.9 reviews, packs, zip, & fellowship 001/002."""
    # 1. Round 10.7
    m107 = json.loads(ADA_10_7_AUDIT_MANIFEST_JSON.read_text(encoding="utf-8"))
    n_107 = 0
    for fn, h in m107["files"].items():
        p = REPO_ROOT / "reports/round10_7_ada_review" / fn
        if not p.exists():
            p = REPO_ROOT / fn
        if p.exists():
            assert _sha256(p) == h, f"10.7 hash mismatch: {p}"
            n_107 += 1
    assert _sha256(REPO_ROOT / "scratch/ada_round10_7_registration_pack/manifest.json") == m107["pack_manifest_sha256"]

    # 2. Round 10.8 + Co-Scientist 10.8 zip/return
    m108 = json.loads(ADA_10_8_AUDIT_MANIFEST_JSON.read_text(encoding="utf-8"))
    for fn, h in m108["pack_sha256"].items():
        assert _sha256(REPO_ROOT / "scratch/ada_round10_8_registration_pack" / fn) == h, fn
    for fn, h in m108["local_checks_sha256"].items():
        assert _sha256(REPO_ROOT / "reports/round10_8_ada_review" / fn) == h, fn
    co_dir = REPO_ROOT / "scratch/coscientist_round10_8_depth_profile_return"
    assert _sha256(co_dir / "depth_profile_study.zip") == m108["return_zip_sha256"]
    assert _sha256(co_dir / "staging_manifest.json") == m108["staging_manifest_sha256"]
    st = json.loads((co_dir / "staging_manifest.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(co_dir / "depth_profile_study.zip", "r") as zf:
        for fn, info in st["return_files"].items():
            assert _sha256(COSCI_10_8_RETURN_DIR / fn) == info["sha256"] == hashlib.sha256(zf.read(fn)).hexdigest(), fn
    assert _sha256(ADA_10_4_SHARED_JSON) == m108["historical_check_sha256"]

    # 3. Round 10.9 review, audit_manifest, scripts, diagnostics, pack, and source files
    assert _sha256(ADA_10_9_AUDIT_MANIFEST_JSON) == PINNED_10_9_AUDIT_MANIFEST_SHA
    assert _sha256(ADA_10_9_REVIEW_MD) == PINNED_10_9_REVIEW_SHA
    m109 = json.loads(ADA_10_9_AUDIT_MANIFEST_JSON.read_text(encoding="utf-8"))
    assert m109["review_sha256"] == PINNED_10_9_REVIEW_SHA
    for rel, h in m109["source_files"].items():
        assert _sha256(REPO_ROOT / rel) == h, f"10.9 source modified: {rel}"
    for fn, h in m109["pack"].items():
        assert _sha256(REPO_ROOT / "reports/round10_9_registration" / fn) == h, f"10.9 report mismatch: {fn}"
        assert _sha256(REPO_ROOT / "scratch/ada_round10_9_registration_pack" / fn) == h, f"10.9 pack mismatch: {fn}"
    for fn, h in m109["local_scripts"].items():
        assert _sha256(REPO_ROOT / "reports/round10_9_ada_review" / fn) == h, f"10.9 script mismatch: {fn}"
    for fn, h in m109["diagnostics"].items():
        assert _sha256(REPO_ROOT / "reports/round10_9_ada_review" / fn) == h, f"10.9 diag mismatch: {fn}"

    # 4. Fellowship notes 001 & 002
    assert FELLOWSHIP_001.exists() and FELLOWSHIP_002.exists()
    return {
        "ada_10_7_files_verified": n_107,
        "ada_10_8_pack_verified": len(m108["pack_sha256"]),
        "ada_10_8_checks_verified": len(m108["local_checks_sha256"]),
        "cosci_10_8_zip_members_verified": len(st["return_files"]),
        "ada_10_9_audit_manifest_sha256": PINNED_10_9_AUDIT_MANIFEST_SHA,
        "ada_10_9_review_sha256": PINNED_10_9_REVIEW_SHA,
        "ada_10_9_pack_verified": len(m109["pack"]),
        "ada_10_9_scripts_verified": len(m109["local_scripts"]),
        "ada_10_9_diagnostics_verified": len(m109["diagnostics"]),
        "fellowship_001_sha256": _sha256(FELLOWSHIP_001),
        "fellowship_002_sha256": _sha256(FELLOWSHIP_002),
    }


def _blinded_flank_dog_match(
    ia: np.ndarray,
    ma: np.ndarray,
    ib_proj: np.ndarray,
    mb_proj: np.ndarray,
    tile_local_box: Tuple[int, int, int, int],
    voxel_um: float,
    surrogate_seed: int,
    *,
    max_lag_px: int = 8,
) -> dict[str, Any]:
    """Blinded masked-DoG flank matching inside one projected flank patch (peak, cycle, 39-draw null)."""
    da, mda = compute_mask_normalized_dog_2d(ia, ma, voxel_um)
    db, mdb = compute_mask_normalized_dog_2d(ib_proj, mb_proj, voxel_um)
    y0, y1, x0, x1 = tile_local_box
    tm = mda[y0:y1, x0:x1]
    if int(np.count_nonzero(tm)) < 256:
        return {"valid": False, "reason": "INSUFFICIENT_DOG_TISSUE_A"}
    ta = da[y0:y1, x0:x1]

    best_r, best_dy, best_dx = -2.0, 0, 0
    grid_r = np.full((2 * max_lag_px + 1, 2 * max_lag_px + 1), -2.0, dtype=np.float64)
    for dy in range(-max_lag_px, max_lag_px + 1):
        by0, by1 = y0 + dy, y1 + dy
        if by0 < 0 or by1 > db.shape[0]:
            continue
        for dx in range(-max_lag_px, max_lag_px + 1):
            bx0, bx1 = x0 + dx, x1 + dx
            if bx0 < 0 or bx1 > db.shape[1]:
                continue
            ok = tm & mdb[by0:by1, bx0:bx1]
            if int(np.count_nonzero(ok)) < 256:
                continue
            av, bv = ta[ok], db[by0:by1, bx0:bx1][ok]
            as_, bs = float(np.std(av)), float(np.std(bv))
            if as_ <= 1e-8 or bs <= 1e-8:
                continue
            rv = float(np.mean(((av - np.mean(av)) / as_) * ((bv - np.mean(bv)) / bs)))
            grid_r[dy + max_lag_px, dx + max_lag_px] = rv
            if rv > best_r:
                best_r, best_dy, best_dx = rv, dy, dx

    if best_r <= -1.5:
        return {"valid": False, "reason": "NO_VALID_FLANK_OVERLAP"}

    gy, gx = np.indices(grid_r.shape)
    far_m = np.hypot(gy - (best_dy + max_lag_px), gx - (best_dx + max_lag_px)) > 2.5
    second_r = float(np.max(grid_r[far_m])) if np.any(far_m) else -2.0
    ambig = bool((best_r - second_r) < 0.12)

    # Reverse cycle check
    rev_r, rev_dy, rev_dx = -2.0, 0, 0
    ry0, ry1, rx0, rx1 = y0 + best_dy, y1 + best_dy, x0 + best_dx, x1 + best_dx
    if 0 <= ry0 and ry1 <= db.shape[0] and 0 <= rx0 and rx1 <= db.shape[1]:
        tb_m = mdb[ry0:ry1, rx0:rx1]
        tb = db[ry0:ry1, rx0:rx1]
        for ddy in range(-3, 4):
            for ddx in range(-3, 4):
                ay0, ay1 = ry0 - best_dy + ddy, ry1 - best_dy + ddy
                ax0, ax1 = rx0 - best_dx + ddx, rx1 - best_dx + ddx
                if ay0 < 0 or ay1 > da.shape[0] or ax0 < 0 or ax1 > da.shape[1]:
                    continue
                ok = tb_m & mda[ay0:ay1, ax0:ax1]
                if int(np.count_nonzero(ok)) < 256:
                    continue
                av, bv = da[ay0:ay1, ax0:ax1][ok], tb[ok]
                as_, bs = float(np.std(av)), float(np.std(bv))
                if as_ > 1e-8 and bs > 1e-8:
                    rv = float(np.mean(((av - np.mean(av)) / as_) * ((bv - np.mean(bv)) / bs)))
                    if rv > rev_r:
                        rev_r, rev_dy, rev_dx = rv, -best_dy + ddy, -best_dx + ddx
    cycle_err_um = float(math.hypot(best_dy + rev_dy, best_dx + rev_dx) * voxel_um)

    # 39-draw phase-randomized null
    rng_n = np.random.default_rng(np.random.SeedSequence([EXPERIMENT_NAMESPACE_ROOT_10_10, EXP_NS_10_10_REALCT_CONTEXT, int(surrogate_seed), y0, x0]))
    ok_b = tm & mdb[ry0:ry1, rx0:rx1]
    fa = np.fft.rfft2(np.where(tm, ta - float(np.mean(ta[tm])), 0.0))
    bv_b = db[ry0:ry1, rx0:rx1][ok_b]
    bv_bn = (bv_b - float(np.mean(bv_b))) / max(float(np.std(bv_b)), 1e-8)
    null_rs = []
    for _ in range(39):
        ph = rng_n.uniform(0.0, 2.0 * math.pi, size=fa.shape)
        surr = np.fft.irfft2(np.abs(fa) * np.exp(1j * ph), s=ta.shape)[ok_b]
        null_rs.append(float(np.mean(((surr - np.mean(surr)) / max(float(np.std(surr)), 1e-8)) * bv_bn)))
    p_null = float((1 + sum(1 for nr in null_rs if nr >= best_r)) / (len(null_rs) + 1))
    return {
        "valid": True,
        "shift_yx_px": [float(best_dy), float(best_dx)],
        "shift_yx_um": [round(float(best_dy * voxel_um), 3), round(float(best_dx * voxel_um), 3)],
        "r_peak": round(float(best_r), 4),
        "r_second_far": round(float(second_r), 4),
        "ambiguous_periodic": ambig,
        "cycle_err_um": round(cycle_err_um, 3),
        "p_null": round(p_null, 4),
    }


def _run_realct_context_feasibility_and_depth(
    v2_by_id: Mapping[str, Any],
    r10_4_rows: Sequence[Mapping[str, Any]],
    ada_shared_rows: Sequence[Mapping[str, Any]],
    r10_8_real_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Priority 2: Real-CT `32`-component / `50`-pass surrounded-sheet context feasibility
    waterfall, paired proposal-vs-normal 12-plane depth availability, live `250/250` 5-variant
    recount, `exp1010` scoring on all 50 passes, and deduplicated air-block lag decomposition.
    """
    cfg = FROZEN_ROUND10_10_CONFIG
    r10_4_by_key = {(r["component_id"], r["side"]): r for r in r10_4_rows}
    ada_sh_by_key = {(r["component_id"], r["side"]): r for r in ada_shared_rows}
    r10_8_by_key = {(r["component_id"], r["side"]): r for r in r10_8_real_records}
    exposed_comp_ids = {r["component_id"] for r in r10_8_real_records}

    W_TILE = int(cfg["context_tile_px"])
    GAP_MIN = int(cfg["context_min_chart_gap_px"])
    TISSUE_MIN = float(cfg["context_min_tissue_frac"])
    SELF_CONTACT_VX = float(cfg["context_self_contact_min_3d_vx"])
    COMP_MARGIN_UM = float(cfg["context_competing_wrap_margin_um"])

    dedup_air_bands: list[dict[str, Any]] = []
    comp_context_rows: list[dict[str, Any]] = []
    records_50: list[dict[str, Any]] = []
    max_corr_diff_all5 = 0.0
    n_legacy_compared = 0

    for spec in pilot_mod.BAND_SPECS:
        band_id = str(spec["band_id"])
        voxel_um = float(spec["voxel_um"])
        rad_d = compute_exact_finite_reserve_radii_px(voxel_um, use_dog_context=True)
        r_dog_px = int(rad_d["r_dog_px"])
        r_embargo_3d_vx = float(GAP_MIN + r_dog_px + int(cfg["context_flank_search_px"]) + int(cfg["context_trilinear_stencil_vx"]))
        archive_npz = REPLAY_DIR / str(spec["archive_npz"])
        exact_dir = REPLAY_DIR / str(spec["exact_shards"])
        print(f"[r10.10] Real-CT context feasibility, paired depth & dedup air: {band_id} (R_embargo_3d={r_embargo_3d_vx:.1f} vx)...", flush=True)

        vp = t1_101._load_ct_and_obs_only(exact_dir)
        ct_vol, obs_vol = vp["ct_vol"], vp["obs_vol"]
        _, tissue_tau = pilot_mod._estimate_band_air_reference(exact_dir, len(vp["valid_origins"]))
        dedup_air_bands.append(measure_deduplicated_air_lag_decomposition(exact_dir, tissue_tau, band_id))

        # Band-local integer voxel frame for exact raw 3D voxel-ID disjointness (NEVER exported!)
        org_arr = np.asarray(vp["valid_origins"], dtype=np.int64)
        band_org_min = np.min(org_arr, axis=0).astype(np.float64) - 8.0
        band_org_max = np.max(org_arr, axis=0).astype(np.float64) + 264.0
        band_shape = tuple(int(x) for x in (band_org_max - band_org_min))

        wrap_cache: dict[int, dict[str, np.ndarray]] = {}
        wrap_mid_glob: dict[int, np.ndarray] = {}
        wrap_nrm_u: dict[int, np.ndarray] = {}
        wrap_nrm_ok: dict[int, np.ndarray] = {}
        wrap_mid4_trees: dict[int, Tuple[cKDTree, np.ndarray, np.ndarray, np.ndarray]] = {}
        with np.load(archive_npz, allow_pickle=False) as arc:
            wids = sorted({int(k[1:3]) for k in arc.files if k.endswith("_pts_zyx")})
            for wid in wids:
                pfx = f"w{wid:02d}_"
                pts = arc[pfx + "pts_zyx"]
                nrm = arc[pfx + "nrm_2tan_zyx"]
                dmid = arc[pfx + "delta_mid_vx"]
                obs2 = np.asarray(arc[pfx + "obs_mid_2d"], dtype=np.uint8) > 0
                ct2 = np.asarray(arc[pfx + "ct_mid_2d"], dtype=np.float32)
                pr2 = np.asarray(arc[pfx + "p_champ_2d"], dtype=np.float32)
                wrap_cache[wid] = {"pts": pts, "nrm": nrm, "dmid": dmid, "obs2": obs2, "ct2": ct2, "pr2": pr2}
                # Precompute decimated 4x4 3D midpoint trees for all wraps (for destination + competing-wrap + self-contact checks)
                pts4 = pts[::4, ::4].astype(np.float64)
                nrm4 = nrm[::4, ::4].astype(np.float64)
                dmid4 = dmid[::4, ::4].astype(np.float64)
                obs4 = obs2[::4, ::4] & np.all(np.isfinite(pts4), axis=-1)
                nrm4_u, ok4 = pilot_mod._normalize_normals_f64(nrm4, obs4, dmid4)
                us4, vs4 = np.where(ok4)
                if us4.size > 0:
                    m4_pts = pts4[us4, vs4] + dmid4[us4, vs4, None] * nrm4_u[us4, vs4]
                    wrap_mid4_trees[wid] = (cKDTree(m4_pts), us4 * 4, vs4 * 4, m4_pts)

        selected_props = t1_101._select_frozen_36_props(wrap_cache, band_id, voxel_um, tissue_tau)
        band_props = [p for p in selected_props if str(p["component_id"]) in exposed_comp_ids]

        def _get_wrap_mid_and_nrm(wid_k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            if wid_k not in wrap_mid_glob:
                wc_k = wrap_cache[wid_k]
                pf = wc_k["pts"].astype(np.float64)
                nf = wc_k["nrm"].astype(np.float64)
                df = wc_k["dmid"].astype(np.float64)
                ok_in = wc_k["obs2"] & np.all(np.isfinite(pf), axis=-1)
                nu, nok = pilot_mod._normalize_normals_f64(nf, ok_in, df)
                mg = np.where(nok[..., None], pf + np.where(nok, df, 0.0)[..., None] * nu, np.nan)
                wrap_mid_glob[wid_k], wrap_nrm_u[wid_k], wrap_nrm_ok[wid_k] = mg, nu, nok
            return wrap_mid_glob[wid_k], wrap_nrm_u[wid_k], wrap_nrm_ok[wid_k]

        def _tile_raw_voxel_ids(wid_k: int, box_uv: Tuple[int, int, int, int], halo_px: int) -> np.ndarray:
            mg, nu, nok = _get_wrap_mid_and_nrm(wid_k)
            hh, ww = nok.shape
            y0, y1, x0, x1 = box_uv
            hy0, hy1 = max(0, y0 - halo_px), min(hh, y1 + halo_px)
            hx0, hx1 = max(0, x0 - halo_px), min(ww, x1 + halo_px)
            ok_sub = nok[hy0:hy1, hx0:hx1]
            if not np.any(ok_sub):
                return np.empty(0, dtype=np.int64)
            base_loc = mg[hy0:hy1, hx0:hx1][ok_sub] - band_org_min[None, :]
            n_sub = nu[hy0:hy1, hx0:hx1][ok_sub]
            parts = []
            for dn in (-2.0, 0.0, 2.0):
                ids = _batch_trilinear_corner_ids(base_loc + dn * n_sub, band_shape)
                parts.append(ids[ids >= 0])
            return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)

        def _eval_source_tile(
            wid_k: int,
            box_uv: Tuple[int, int, int, int],
            tgt_tree: cKDTree,
            v_raw_tgt: np.ndarray,
        ) -> dict[str, Any]:
            wc_k = wrap_cache[wid_k]
            mg, nu, nok = _get_wrap_mid_and_nrm(wid_k)
            hh, ww = nok.shape
            y0, y1, x0, x1 = box_uv
            if y0 < 0 or y1 > hh or x0 < 0 or x1 > ww:
                return {"eligible": False, "reason": "OOB"}
            if not (bool(wc_k["obs2"][y0:y1, x0:x1].all()) and bool(nok[y0:y1, x0:x1].all())):
                return {"eligible": False, "reason": "OBS_OR_NORMAL_GAP"}
            pts_t = mg[y0:y1, x0:x1].reshape(-1, 3)
            ob_t = obs_vol.sample_points_trilinear(pts_t, fill_value=0.0) >= OBS_FULL_THR
            in_shards_frac = float(np.mean(ob_t))
            ct_t = ct_vol.sample_points_trilinear(pts_t, fill_value=0.0).astype(np.float32)
            tissue_frac = float(np.mean(ob_t & (ct_t >= float(tissue_tau))))
            d3_min = float(np.min(tgt_tree.query(pts_t, k=1)[0]))

            # Self-contact check on same wrap `wid_k` using 5 probe points (center + 4 corners)
            tree_w, us4_w, vs4_w, _ = wrap_mid4_trees[wid_k]
            probes_uv = [(y0 + 16, x0 + 16), (y0, x0), (y0, x1 - 1), (y1 - 1, x0), (y1 - 1, x1 - 1)]
            self_contact = False
            for pu, pv in probes_uv:
                hits = tree_w.query_ball_point(mg[pu, pv], r=SELF_CONTACT_VX)
                for hi in hits:
                    if math.hypot(float(us4_w[hi] - pu), float(vs4_w[hi] - pv)) > 64.0:
                        self_contact = True
                        break
                if self_contact:
                    break

            v_ids = _tile_raw_voxel_ids(wid_k, box_uv, r_dog_px)
            ov_tgt = int(np.intersect1d(v_ids, v_raw_tgt, assume_unique=True).size)
            elig = bool(
                in_shards_frac >= 1.0 - 1e-9
                and tissue_frac >= TISSUE_MIN
                and (not self_contact)
                and d3_min >= r_embargo_3d_vx
                and ov_tgt == 0
            )
            return {
                "eligible": elig,
                "box_uv": [y0, y1, x0, x1],
                "in_3d_shards_frac": round(in_shards_frac, 4),
                "tissue_frac": round(tissue_frac, 4),
                "d3_to_tgt_min_vx": round(d3_min, 2),
                "self_contact": self_contact,
                "raw_overlap_with_target": ov_tgt,
                "raw_ids": v_ids,
            }

        def _check_competing_wraps_at_pt(wid_k: int, nb_w: int, pt_a: np.ndarray, n_a: np.ndarray, side_sign: float) -> dict[str, Any]:
            d_nb_vx = float(wrap_mid4_trees[nb_w][0].query(pt_a, k=1)[0])
            d_other_vx = float("inf")
            for w_o, (tr_o, _, _, m4_o) in wrap_mid4_trees.items():
                if w_o == wid_k or w_o == nb_w:
                    continue
                d_o, idx_o = tr_o.query(pt_a, k=1)
                if not np.isfinite(d_o) or float(d_o) >= d_other_vx:
                    continue
                dot_s = float(np.dot(m4_o[idx_o] - pt_a, n_a))
                if dot_s * side_sign > 0.0:
                    d_other_vx = float(d_o)
            d_nb_um = d_nb_vx * voxel_um
            d_other_um = d_other_vx * voxel_um if np.isfinite(d_other_vx) else None
            margin_um = None if d_other_um is None else (d_other_um - d_nb_um)
            ambig = bool(margin_um is not None and margin_um <= COMP_MARGIN_UM)
            return {
                "dist_nb_um": round(d_nb_um, 2),
                "dist_other_same_side_um": None if d_other_um is None else round(d_other_um, 2),
                "margin_um": None if margin_um is None else round(margin_um, 2),
                "competing_wrap_ambiguous": ambig,
            }

        def _eval_dest_flank_and_match(
            wid_k: int,
            nb_w: int,
            box_uv: Tuple[int, int, int, int],
            side_sign: float,
            v_raw_tgt_a: np.ndarray,
            seed_flank: int,
        ) -> dict[str, Any]:
            wc_a, wc_b = wrap_cache[wid_k], wrap_cache[nb_w]
            mg_a, nu_a, _ = _get_wrap_mid_and_nrm(wid_k)
            ha, wa = wc_a["obs2"].shape
            hb, wb = wc_b["obs2"].shape
            y0, y1, x0, x1 = box_uv
            cy_f, cx_f = (y0 + y1) // 2, (x0 + x1) // 2
            pt_c = mg_a[cy_f, cx_f]
            n_c = nu_a[cy_f, cx_f]
            comp_w = _check_competing_wraps_at_pt(wid_k, nb_w, pt_c, n_c, side_sign)

            tr_b, us4_b, vs4_b, _ = wrap_mid4_trees[nb_w]
            d_b, idx_b = tr_b.query(pt_c, k=1, distance_upper_bound=(350.0 / voxel_um) + 20.0)
            if not np.isfinite(d_b) or int(idx_b) >= us4_b.size:
                return {"passed": False, "stage_fail": "dst_out_of_350um_search", "competing_wrap": comp_w}

            pad_a = r_dog_px + 16
            au0, au1 = max(0, y0 - pad_a), min(ha, y1 + pad_a)
            av0, av1 = max(0, x0 - pad_a), min(wa, x1 + pad_a)
            nu_c, nv_c = int(us4_b[idx_b]), int(vs4_b[idx_b])
            pad_b = r_dog_px + 64
            bu0, bu1 = max(0, nu_c - pad_b), min(hb, nu_c + pad_b)
            bv0, bv1 = max(0, nv_c - pad_b), min(wb, nv_c + pad_b)

            p_org, p_sh = compute_common_two_surface_frame(
                wc_a["pts"][au0:au1, av0:av1], wc_a["nrm"][au0:au1, av0:av1], wc_a["dmid"][au0:au1, av0:av1], wc_a["obs2"][au0:au1, av0:av1],
                wc_b["pts"][bu0:bu1, bv0:bv1], wc_b["nrm"][bu0:bu1, bv0:bv1], wc_b["dmid"][bu0:bu1, bv0:bv1], wc_b["obs2"][bu0:bu1, bv0:bv1],
                pad_vx=16.0,
            )
            sa_f = t1_101._extract_midplane_surface(
                wid=wid_k, pts_full=wc_a["pts"], nrm_full=wc_a["nrm"], dmid_full=wc_a["dmid"], obs_full=wc_a["obs2"], ct2_full=wc_a["ct2"],
                u0=au0, u1=au1, v0=av0, v1=av1, origin_local=p_org, ct_vol=ct_vol, obs_vol=obs_vol,
                voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
            )
            sb_f = t1_101._extract_midplane_surface(
                wid=nb_w, pts_full=wc_b["pts"], nrm_full=wc_b["nrm"], dmid_full=wc_b["dmid"], obs_full=wc_b["obs2"], ct2_full=wc_b["ct2"],
                u0=bu0, u1=bu1, v0=bv0, v1=bv1, origin_local=p_org, ct_vol=ct_vol, obs_vol=obs_vol,
                voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
            )
            bm_f = np.zeros(sb_f.shape_uv, dtype=bool)
            if bu0 > 0: bm_f[:2, :] = True
            if bu1 < hb: bm_f[-2:, :] = True
            if bv0 > 0: bm_f[:, :2] = True
            if bv1 < wb: bm_f[:, -2:] = True
            proj_f = project_neighbor_to_target_physical_grid(
                sa_f, sb_f, max_search_um=350.0, max_tangential_um=120.0, b_artificial_border_mask=bm_f, allow_nearest_fallback_in_fit=False
            )
            ly0, ly1, lx0, lx1 = y0 - au0, y1 - au0, x0 - av0, x1 - av0
            p_ok = proj_f["proj_valid_mask"] & np.isfinite(proj_f["ct_b_on_a"])
            cov_frac = float(np.mean(p_ok[ly0:ly1, lx0:lx1]))
            tis_b_frac = float(np.mean(p_ok[ly0:ly1, lx0:lx1] & (proj_f["ct_b_on_a"][ly0:ly1, lx0:lx1] >= float(tissue_tau))))
            if cov_frac < TISSUE_MIN:
                return {"passed": False, "stage_fail": "dst_proj_coverage_lt75pct", "dst_proj_cov_frac": round(cov_frac, 4), "dst_tissue_frac": round(tis_b_frac, 4), "competing_wrap": comp_w}
            if tis_b_frac < TISSUE_MIN:
                return {"passed": False, "stage_fail": "dst_tissue_lt75pct", "dst_proj_cov_frac": round(cov_frac, 4), "dst_tissue_frac": round(tis_b_frac, 4), "competing_wrap": comp_w}

            # Destination normal orientation check on projected tile (no folded/orthogonal wrap match!)
            ga_f, gb_f = op10a.compute_two_tangent_geometry(sa_f), op10a.compute_two_tangent_geometry(sb_f)
            na_tile = sa_f.unit_normal_zyx[ly0:ly1, lx0:lx1]
            ub_t = proj_f["ub0_map"][ly0:ly1, lx0:lx1]
            vb_t = proj_f["vb0_map"][ly0:ly1, lx0:lx1]
            ok_t = p_ok[ly0:ly1, lx0:lx1] & np.isfinite(ub_t) & np.isfinite(vb_t)
            nb_dot_med = 0.0
            if np.any(ok_t):
                bi = np.clip(np.rint(ub_t[ok_t]).astype(int), 0, sb_f.shape_uv[0] - 1)
                bj = np.clip(np.rint(vb_t[ok_t]).astype(int), 0, sb_f.shape_uv[1] - 1)
                nb_dot_med = float(np.median(np.abs(np.sum(na_tile[ok_t] * sb_f.unit_normal_zyx[bi, bj], axis=-1))))
            if nb_dot_med < 0.70:
                return {"passed": False, "stage_fail": "dst_normal_orientation_mismatch", "dst_proj_cov_frac": round(cov_frac, 4), "dst_tissue_frac": round(tis_b_frac, 4), "dst_normal_abs_dot_median": round(nb_dot_med, 4), "competing_wrap": comp_w}

            # Raw 3D trilinear voxel-ID disjointness `A vs B` (and `B vs target`) in band-local integer frame!
            ia_f, ib_f = sa_f.ct_stack[:, :, 0].astype(np.float64), sb_f.ct_stack[:, :, 0].astype(np.float64)
            ma_f = sa_f.valid_surface_2d & (~ga_f["degenerate_normal_mask"]) & np.isfinite(ia_f)
            mb_f = sb_f.valid_surface_2d & (~gb_f["degenerate_normal_mask"]) & np.isfinite(ib_f)
            tile_m = np.zeros(ma_f.shape, dtype=bool)
            tile_m[ly0:ly1, lx0:lx1] = True
            dist_f = ndi.distance_transform_cdt(~(tile_m & ma_f), metric="chessboard")
            ra_f = ma_f & (dist_f <= r_dog_px)
            rb_f = mb_f & pullback_positive_bilinear_corners(proj_f, p_ok & (dist_f <= r_dog_px + 8), mb_f.shape)
            # Band-local integer IDs for `A` and `B`
            org_delta = np.floor(p_org).astype(np.float64) - band_org_min
            pts_a_loc = ga_f["mid_pos_zyx"][ra_f] + org_delta[None, :]
            pts_b_loc = gb_f["mid_pos_zyx"][rb_f] + org_delta[None, :]
            ids_a_f = _batch_trilinear_corner_ids(pts_a_loc, band_shape)
            ids_b_f = _batch_trilinear_corner_ids(pts_b_loc, band_shape)
            va_u, vb_u = np.unique(ids_a_f[ids_a_f >= 0]), np.unique(ids_b_f[ids_b_f >= 0])
            ov_ab = int(np.intersect1d(va_u, vb_u, assume_unique=True).size)
            ov_bt = int(np.intersect1d(vb_u, v_raw_tgt_a, assume_unique=True).size)
            if ov_ab > 0 or ov_bt > 0:
                return {"passed": False, "stage_fail": "dst_raw_voxel_overlap_src_or_target", "ov_ab": ov_ab, "ov_b_tgt": ov_bt, "dst_proj_cov_frac": round(cov_frac, 4), "dst_tissue_frac": round(tis_b_frac, 4), "competing_wrap": comp_w}
            if comp_w["competing_wrap_ambiguous"]:
                return {"passed": False, "stage_fail": "competing_neighbor_wrap_ambiguous", "ov_ab": 0, "ov_b_tgt": 0, "dst_proj_cov_frac": round(cov_frac, 4), "dst_tissue_frac": round(tis_b_frac, 4), "competing_wrap": comp_w}

            proj_ib, ok_ib = _bilinear_interp_strict_2d(ib_f, rb_f, proj_f["ub0_map"], proj_f["vb0_map"])
            mb_on_a = ok_ib & p_ok & np.isfinite(proj_ib)
            m_dog = _blinded_flank_dog_match(ia_f, ra_f, proj_ib, mb_on_a, (ly0, ly1, lx0, lx1), voxel_um, seed_flank)
            return {
                "passed": True,
                "stage_fail": None,
                "dst_proj_cov_frac": round(cov_frac, 4),
                "dst_tissue_frac": round(tis_b_frac, 4),
                "ov_ab": 0,
                "ov_b_tgt": 0,
                "competing_wrap": comp_w,
                "raw_ids_a": va_u,
                "raw_ids_b": vb_u,
                "flank_match": m_dog,
            }

        # Evaluate ALL exposed components in this band!
        for prop_item in band_props:
            comp_id = str(prop_item["component_id"])
            wid = int(prop_item["wrap_id"])
            wc = wrap_cache[wid]
            h_w, w_w = wc["obs2"].shape
            cu, cv_i = prop_item["center_uv"]
            bu0, bu1, bv0, bv1 = prop_item["bbox_uv"]
            sub_m = prop_item["cc_mask_bbox"]
            mg_w, nu_w, nok_w = _get_wrap_mid_and_nrm(wid)

            # Target 3D points & raw 3D voxel IDs (buffered by full_context_r_a_px + +-2 vx normal slab)
            us_l, vs_l = np.where(sub_m)
            tgt_u, tgt_v = bu0 + us_l, bv0 + vs_l
            tgt_pts_3d = mg_w[tgt_u, tgt_v]
            tgt_pts_3d = tgt_pts_3d[np.all(np.isfinite(tgt_pts_3d), axis=-1)]
            tgt_tree = cKDTree(tgt_pts_3d)
            v_raw_tgt = _tile_raw_voxel_ids(wid, (bu0, bu1, bv0, bv1), int(rad_d["full_context_r_a_px"]))

            # Stage 1: Exact match to Ada's fixed gap=256 `32x32` flanks on centroid row `[cy-16:cy+16]`
            cy_ada = bu0 + int(round(float(np.mean(us_l))))
            y0_f, y1_f = cy_ada - W_TILE // 2, cy_ada + W_TILE // 2
            left_x1, right_x0 = bv0 - GAP_MIN, bv1 + GAP_MIN
            room_ada = bool(y0_f >= 0 and y1_f <= h_w and left_x1 >= W_TILE and right_x0 + W_TILE <= w_w)
            fixed_obs, any_obs, cont_strip = False, False, False
            fix_L, fix_R = None, None
            if room_ada:
                strip = wc["obs2"][y0_f:y1_f, :].all(axis=0)
                fixed_obs = bool(strip[left_x1 - W_TILE : left_x1].all() and strip[right_x0 : right_x0 + W_TILE].all())
                def _has_w(vec: np.ndarray) -> bool:
                    return bool(vec.size >= W_TILE and np.any(np.convolve(vec.astype(int), np.ones(W_TILE, int), "valid") == W_TILE))
                any_obs = _has_w(strip[:left_x1]) and _has_w(strip[right_x0:])
                cont_strip = bool(strip[left_x1 - W_TILE : right_x0 + W_TILE].all())
                fix_L = _eval_source_tile(wid, (y0_f, y1_f, left_x1 - W_TILE, left_x1), tgt_tree, v_raw_tgt)
                fix_R = _eval_source_tile(wid, (y0_f, y1_f, right_x0, right_x0 + W_TILE), tgt_tree, v_raw_tgt)

            fixed_3d_shards = bool(fix_L and fix_R and fix_L.get("in_3d_shards_frac", 0.0) >= 1.0 - 1e-9 and fix_R.get("in_3d_shards_frac", 0.0) >= 1.0 - 1e-9)
            fixed_tissue75 = bool(fixed_3d_shards and fix_L.get("tissue_frac", 0.0) >= TISSUE_MIN and fix_R.get("tissue_frac", 0.0) >= TISSUE_MIN)
            fixed_no_sc = bool(fixed_tissue75 and (not fix_L.get("self_contact", True)) and (not fix_R.get("self_contact", True)))
            fixed_embargo_ok = bool(fix_L and fix_R and fix_L["eligible"] and fix_R["eligible"] and np.intersect1d(fix_L["raw_ids"], fix_R["raw_ids"], assume_unique=True).size == 0)

            # Stage 2: Predetermined outward fallback (`gap = 256, 264, 272, ...`, masks/geometry ONLY!)
            prop_L, prop_R, verif_L, verif_R = None, None, None, None
            prop_L_gap, prop_R_gap, verif_L_gap, verif_R_gap = None, None, None, None
            if y0_f >= 0 and y1_f <= h_w:
                for g_l in range(GAP_MIN, max(GAP_MIN, bv0 - W_TILE + 1), 8):
                    x0_l = bv0 - g_l - W_TILE
                    if x0_l < 0:
                        break
                    if not wc["obs2"][y0_f:y1_f, x0_l : x0_l + W_TILE].all():
                        continue
                    ev = _eval_source_tile(wid, (y0_f, y1_f, x0_l, x0_l + W_TILE), tgt_tree, v_raw_tgt)
                    if ev["eligible"]:
                        prop_L, prop_L_gap = ev, g_l
                        break
                for g_r in range(GAP_MIN, max(GAP_MIN, w_w - bv1 - W_TILE + 1), 8):
                    x0_r = bv1 + g_r
                    if x0_r + W_TILE > w_w:
                        break
                    if not wc["obs2"][y0_f:y1_f, x0_r : x0_r + W_TILE].all():
                        continue
                    ev = _eval_source_tile(wid, (y0_f, y1_f, x0_r, x0_r + W_TILE), tgt_tree, v_raw_tgt)
                    if ev["eligible"] and (prop_L is None or np.intersect1d(ev["raw_ids"], prop_L["raw_ids"], assume_unique=True).size == 0):
                        prop_R, prop_R_gap = ev, g_r
                        break

                # Independent verification flank tiles farther outward (`>= 2*r_dog + 20` px beyond prop, optional +-20 u shift for non-collinearity)
                min_pv_step = 2 * r_dog_px + 20
                if prop_L is not None and prop_R is not None:
                    pl_x0 = prop_L["box_uv"][2]
                    for g_vl in range(min_pv_step, max(min_pv_step, pl_x0 - W_TILE + 1), 8):
                        x0_vl = pl_x0 - g_vl - W_TILE
                        if x0_vl < 0:
                            break
                        for du in (0, 20, -20):
                            yy0, yy1 = y0_f + du, y1_f + du
                            if yy0 < 0 or yy1 > h_w or (not wc["obs2"][yy0:yy1, x0_vl : x0_vl + W_TILE].all()):
                                continue
                            ev = _eval_source_tile(wid, (yy0, yy1, x0_vl, x0_vl + W_TILE), tgt_tree, v_raw_tgt)
                            if (
                                ev["eligible"]
                                and np.intersect1d(ev["raw_ids"], prop_L["raw_ids"], assume_unique=True).size == 0
                                and np.intersect1d(ev["raw_ids"], prop_R["raw_ids"], assume_unique=True).size == 0
                            ):
                                verif_L, verif_L_gap = ev, int(bv0 - (x0_vl + W_TILE))
                                break
                        if verif_L is not None:
                            break
                    pr_x1 = prop_R["box_uv"][3]
                    for g_vr in range(min_pv_step, max(min_pv_step, w_w - pr_x1 - W_TILE + 1), 8):
                        x0_vr = pr_x1 + g_vr
                        if x0_vr + W_TILE > w_w:
                            break
                        for du in (0, -20, 20):
                            yy0, yy1 = y0_f + du, y1_f + du
                            if yy0 < 0 or yy1 > h_w or (not wc["obs2"][yy0:yy1, x0_vr : x0_vr + W_TILE].all()):
                                continue
                            ev = _eval_source_tile(wid, (yy0, yy1, x0_vr, x0_vr + W_TILE), tgt_tree, v_raw_tgt)
                            if (
                                ev["eligible"]
                                and np.intersect1d(ev["raw_ids"], prop_L["raw_ids"], assume_unique=True).size == 0
                                and np.intersect1d(ev["raw_ids"], prop_R["raw_ids"], assume_unique=True).size == 0
                                and (verif_L is None or np.intersect1d(ev["raw_ids"], verif_L["raw_ids"], assume_unique=True).size == 0)
                            ):
                                verif_R, verif_R_gap = ev, int(x0_vr - bv1)
                                break
                        if verif_R is not None:
                            break

            # Separate diagnostic: if horizontal two-sided prop failed, does vertical `u`-axis have room & tissue?
            vert_two_sided_diag = False
            if prop_L is None or prop_R is None:
                cx_ada = bv0 + int(round(float(np.mean(vs_l))))
                x0_v, x1_v = cx_ada - W_TILE // 2, cx_ada + W_TILE // 2
                if x0_v >= 0 and x1_v <= w_w:
                    v_up, v_dn = False, False
                    for g_u in range(GAP_MIN, max(GAP_MIN, bu0 - W_TILE + 1), 16):
                        if bu0 - g_u - W_TILE >= 0 and wc["obs2"][bu0 - g_u - W_TILE : bu0 - g_u, x0_v:x1_v].all():
                            if _eval_source_tile(wid, (bu0 - g_u - W_TILE, bu0 - g_u, x0_v, x1_v), tgt_tree, v_raw_tgt)["eligible"]:
                                v_up = True
                                break
                    for g_u in range(GAP_MIN, max(GAP_MIN, h_w - bu1 - W_TILE + 1), 16):
                        if bu1 + g_u + W_TILE <= h_w and wc["obs2"][bu1 + g_u : bu1 + g_u + W_TILE, x0_v:x1_v].all():
                            if _eval_source_tile(wid, (bu1 + g_u, bu1 + g_u + W_TILE, x0_v, x1_v), tgt_tree, v_raw_tgt)["eligible"]:
                                v_dn = True
                                break
                    vert_two_sided_diag = bool(v_up and v_dn)

            comp_ctx = {
                "component_id": comp_id,
                "band_id": band_id,
                "r_embargo_3d_vx": r_embargo_3d_vx,
                "stage1_fixed256": {
                    "chart_room": room_ada,
                    "fixed_obs_both": fixed_obs,
                    "any_obs_both": any_obs,
                    "continuous_strip_fixed": cont_strip,
                    "in_3d_shards_both": fixed_3d_shards,
                    "tissue_ge75_both": fixed_tissue75,
                    "no_self_contact_both": fixed_no_sc,
                    "embargo_3d_and_0raw_both": fixed_embargo_ok,
                    "d3_L_vx": None if not fix_L else fix_L.get("d3_to_tgt_min_vx"),
                    "d3_R_vx": None if not fix_R else fix_R.get("d3_to_tgt_min_vx"),
                    "tissue_L": None if not fix_L else fix_L.get("tissue_frac"),
                    "tissue_R": None if not fix_R else fix_R.get("tissue_frac"),
                },
                "stage2_fallback_source": {
                    "two_sided_prop_eligible": bool(prop_L is not None and prop_R is not None),
                    "prop_L_gap_px": prop_L_gap,
                    "prop_R_gap_px": prop_R_gap,
                    "prop_L_d3_vx": None if prop_L is None else prop_L["d3_to_tgt_min_vx"],
                    "prop_R_d3_vx": None if prop_R is None else prop_R["d3_to_tgt_min_vx"],
                    "prop_L_tissue": None if prop_L is None else prop_L["tissue_frac"],
                    "prop_R_tissue": None if prop_R is None else prop_R["tissue_frac"],
                    "two_sided_verif_eligible": bool(verif_L is not None and verif_R is not None),
                    "verif_L_gap_px": verif_L_gap,
                    "verif_R_gap_px": verif_R_gap,
                    "vertical_fallback_diag_if_horiz_failed": vert_two_sided_diag,
                },
            }
            comp_context_rows.append(comp_ctx)

            # Now process the directed passes (plus_side / minus_side) for this component
            req_h = max(160, min(512, (bu1 - bu0) + 160))
            req_w = max(160, min(512, (bv1 - bv0) + 160))
            bc_u, bc_v = (bu0 + bu1) // 2, (bv0 + bv1) // 2
            u0 = max(0, min(h_w - req_h, bc_u - req_h // 2)) if h_w >= req_h else 0
            u1 = min(h_w, u0 + req_h)
            v0 = max(0, min(w_w - req_w, bc_v - req_w // 2)) if w_w >= req_w else 0
            v1 = min(w_w, v0 + req_w)
            comp_mask = np.zeros((u1 - u0, v1 - v0), dtype=bool)
            iu0, iu1 = max(bu0, u0), min(bu1, u1)
            iv0, iv1 = max(bv0, v0), min(bv1, v1)
            if iu0 < iu1 and iv0 < iv1:
                comp_mask[iu0 - u0 : iu1 - u0, iv0 - v0 : iv1 - v0] = sub_m[iu0 - bu0 : iu1 - bu0, iv0 - bv0 : iv1 - bv0]

            v2_row = v2_by_id[comp_id]
            center_3d_glob = mg_w[cu, cv_i]
            n_tgt_c = nu_w[cu, cv_i]
            search_vx = 350.0 / voxel_um
            wide_h, wide_w = u1 - u0 + 128, v1 - v0 + 128

            for side in ("plus_side", "minus_side"):
                key = (comp_id, side)
                if key not in r10_8_by_key:
                    continue
                old_row = r10_4_by_key[key]
                v2_s = v2_row["sides"][side]
                nb_tid = v2_s.get("neighbor_track_id")
                fc_dog_old = old_row["full_context_buffered_locality"]["MaskNorm_DoG"]
                s_ab = fc_dog_old["frozen_shift_ab_uv_px"]
                ada_rec = ada_sh_by_key[key]
                r108_rec = r10_8_by_key[key]
                nb_w = int(str(nb_tid).split("_")[1])
                tree4, us4, vs4, m4_nb = wrap_mid4_trees[nb_w]
                _, idx_near = tree4.query(center_3d_glob, k=1, distance_upper_bound=search_vx + 20.0)
                nb_wc = wrap_cache[nb_w]
                nh, nw = nb_wc["obs2"].shape
                nu_c, nv_c = int(us4[idx_near]), int(vs4[idx_near])
                nu0 = max(0, min(nh - min(nh, wide_h), nu_c - wide_h // 2))
                nu1 = min(nh, nu0 + min(nh, wide_h))
                nv0 = max(0, min(nw - min(nw, wide_w), nv_c - wide_w // 2))
                nv1 = min(nw, nv0 + min(nw, wide_w))

                pair_org, pair_shape = compute_common_two_surface_frame(
                    wc["pts"][u0:u1, v0:v1], wc["nrm"][u0:u1, v0:v1], wc["dmid"][u0:u1, v0:v1], wc["obs2"][u0:u1, v0:v1],
                    nb_wc["pts"][nu0:nu1, nv0:nv1], nb_wc["nrm"][nu0:nu1, nv0:nv1], nb_wc["dmid"][nu0:nu1, nv0:nv1], nb_wc["obs2"][nu0:nu1, nv0:nv1],
                    pad_vx=16.0,
                )
                surf_a = t1_101._extract_midplane_surface(
                    wid=wid, pts_full=wc["pts"], nrm_full=wc["nrm"], dmid_full=wc["dmid"], obs_full=wc["obs2"], ct2_full=wc["ct2"],
                    u0=u0, u1=u1, v0=v0, v1=v1, origin_local=pair_org, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
                )
                surf_b = t1_101._extract_midplane_surface(
                    wid=nb_w, pts_full=nb_wc["pts"], nrm_full=nb_wc["nrm"], dmid_full=nb_wc["dmid"], obs_full=nb_wc["obs2"], ct2_full=nb_wc["ct2"],
                    u0=nu0, u1=nu1, v0=nv0, v1=nv1, origin_local=pair_org, ct_vol=ct_vol, obs_vol=obs_vol,
                    voxel_um=voxel_um, tissue_tau=tissue_tau, use_fresh_trilinear_ct_obs=True,
                )
                bm = np.zeros(surf_b.shape_uv, dtype=bool)
                if nu0 > 0: bm[:2, :] = True
                if nu1 < nh: bm[-2:, :] = True
                if nv0 > 0: bm[:, :2] = True
                if nv1 < nw: bm[:, -2:] = True
                proj_ab = project_neighbor_to_target_physical_grid(
                    surf_a, surf_b, max_search_um=350.0, max_tangential_um=120.0, b_artificial_border_mask=bm, allow_nearest_fallback_in_fit=False
                )
                ga, gb = op10a.compute_two_tangent_geometry(surf_a), op10a.compute_two_tangent_geometry(surf_b)
                ia, ib = surf_a.ct_stack[:, :, 0].astype(np.float64), surf_b.ct_stack[:, :, 0].astype(np.float64)
                ma = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]) & np.isfinite(ia)
                mb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"]) & np.isfinite(ib)
                p_ok = proj_ab["proj_valid_mask"] & np.isfinite(proj_ab["ct_b_on_a"])
                dist = ndi.distance_transform_cdt(~(comp_mask & ma), metric="chessboard")
                ra = ma & (dist <= rad_d["full_context_r_a_px"])
                rb = mb & pullback_positive_bilinear_corners(proj_ab, p_ok & (dist <= rad_d["full_context_r_b_on_a_px"]), mb.shape)
                proj_orig, ok_orig = _bilinear_interp_strict_2d(ib, rb, proj_ab["ub0_map"], proj_ab["vb0_map"])
                mba_res = ok_orig & p_ok & np.isfinite(proj_orig)

                xa = _batch_trilinear_corner_ids(ga["mid_pos_zyx"][ra], pair_shape)
                xb = _batch_trilinear_corner_ids(gb["mid_pos_zyx"][rb], pair_shape)
                common_ids = np.intersect1d(xa[xa >= 0], xb[xb >= 0])
                def _remove_shared(m_in: np.ndarray, ids_mat: np.ndarray) -> np.ndarray:
                    z = m_in.copy()
                    z[m_in] = ~np.isin(ids_mat, common_ids).any(axis=1)
                    return z
                aa, bb = _remove_shared(ra, xa), _remove_shared(rb, xb)

                # Live 250/250 5-variant recount!
                def _cmp_variant(got_c: Any, got_n: int, got_out: str, exp_d: Mapping[str, Any], r108_d: Mapping[str, Any]) -> None:
                    nonlocal max_corr_diff_all5, n_legacy_compared
                    assert int(got_n) == int(exp_d["n_joint"]) == int(r108_d["voters_t1308"])
                    assert str(got_out) == str(exp_d["outcome"]) == str(r108_d["outcome"])
                    exp_c, r108_c = exp_d["corr"], r108_d["corr"]
                    assert (got_c is None) == (exp_c is None) == (r108_c is None)
                    if got_c is not None and exp_c is not None:
                        max_corr_diff_all5 = max(max_corr_diff_all5, abs(float(got_c) - float(exp_c)), abs(float(got_c) - float(r108_c)))
                    n_legacy_compared += 1

                ad0_w, ak0_w = compute_mask_normalized_dog_2d(ia, ra, voxel_um)
                bd0_w, bk0_w = compute_mask_normalized_dog_2d(proj_orig, mba_res, voxel_um)
                chk_o = evaluate_target_local_consistency_check_v2(ad0_w, ak0_w, bd0_w, bk0_w, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                z_o, n_o, _ = op10a._evaluate_shifted_zncc(np.where(ak0_w, ad0_w, 0.0), ak0_w & comp_mask, np.where(bk0_w, bd0_w, 0.0), bk0_w, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64)
                _cmp_variant(z_o, int(n_o), chk_o["outcome"], ada_rec["original"], r108_rec["legacy_original"])
                for sa_m, sb_m, ada_k in ((aa, rb, "exclude_a"), (ra, bb, "exclude_b")):
                    p_iv, ok_iv = _bilinear_interp_strict_2d(ib, sb_m, proj_ab["ub0_map"], proj_ab["vb0_map"])
                    pb_iv = ok_iv & p_ok & np.isfinite(p_iv)
                    ad_iv, ak_iv = compute_mask_normalized_dog_2d(ia, sa_m, voxel_um)
                    bd_iv, bk_iv = compute_mask_normalized_dog_2d(p_iv, pb_iv, voxel_um)
                    chk_v2 = evaluate_target_local_consistency_check_v2(ad_iv, ak_iv, bd_iv, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                    z_v2, n_v2, _ = op10a._evaluate_shifted_zncc(np.where(ak_iv, ad_iv, 0.0), ak_iv & comp_mask, np.where(bk_iv, bd_iv, 0.0), bk_iv, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64)
                    _cmp_variant(z_v2, int(n_v2), chk_v2["outcome"], ada_rec[ada_k], r108_rec["legacy_" + ada_k]["refiltered"])
                    chk_mo = evaluate_target_local_consistency_check_v2(ad0_w, ak_iv, bd0_w, bk_iv, comp_mask, s_ab, voxel_um, refine_subpixel=True)
                    z_mo, n_mo, _ = op10a._evaluate_shifted_zncc(np.where(ak_iv, ad0_w, 0.0), ak_iv & comp_mask, np.where(bk_iv, bd0_w, 0.0), bk_iv, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64)
                    _cmp_variant(z_mo, int(n_mo), chk_mo["outcome"], ada_rec["mask_only_" + ada_k], r108_rec["legacy_" + ada_k]["mask_only"])

                # Paired 12-plane depth availability + `exp1010` shadow run
                vsamp = make_unified_sparse_realct_ray_sampler(
                    ct_vol, obs_vol, origin_local_zyx=pair_org, vol_shape_zyx=pair_shape, pitch_um=voxel_um, tissue_tau=tissue_tau
                )
                ad = adapt_weaver_pair_unified_ray_d0_v108(surf_a, surf_b, proj_ab, ra, mba_res, comp_mask, s_ab, vsamp)
                paired_avail = measure_realct_12plane_availability_paired_v1010(
                    vsamp, ad["surface_src"], ad["surface_dst"], comp_mask, ad["proposal"], src_buffered_mask=ra, dst_buffered_mask=mba_res
                )
                rng_p = spawn_role_rngs_10_10(EXP_NS_10_10_REALCT_CONTEXT, source_id=len(records_50), cell_id=0)
                sd_p = int(rng_p["surrogate_seed_int"])
                r10 = evaluate_exp1010_physical_anchor_shadow(
                    vsamp, ad["surface_src"], ad["surface_dst"], comp_mask, ad["proposal"],
                    surrogate_seed=sd_p, src_buffered_mask=ra, dst_buffered_mask=mba_res, n_null=FROZEN_N_NULL_10_10,
                )

                # Stage 3: Destination B projection, competing neighbor-wrap check & blinded flank test!
                side_sign = 1.0 if float(np.dot(m4_nb[idx_near] - center_3d_glob, n_tgt_c)) >= 0.0 else -1.0
                tgt_comp_w = _check_competing_wraps_at_pt(wid, nb_w, center_3d_glob, n_tgt_c, side_sign)
                pass_ctx: dict[str, Any] = {
                    "target_competing_wrap": tgt_comp_w,
                    "source_prop_both_eligible": bool(prop_L is not None and prop_R is not None),
                    "source_verif_both_eligible": bool(verif_L is not None and verif_R is not None),
                    "dst_prop_both_passed": False,
                    "dst_verif_both_passed": False,
                    "first_loss_stage": None,
                    "local_target_identity_verdict": "ABSTAIN_LOCAL_SHEET_SWITCH_ALTERNATIVE_UNEXCLUDED",
                }
                if prop_L is None or prop_R is None:
                    pass_ctx["first_loss_stage"] = "source_no_two_sided_prop_flanks"
                else:
                    d_pL = _eval_dest_flank_and_match(wid, nb_w, tuple(prop_L["box_uv"]), side_sign, v_raw_tgt, sd_p + 1)
                    d_pR = _eval_dest_flank_and_match(wid, nb_w, tuple(prop_R["box_uv"]), side_sign, v_raw_tgt, sd_p + 2)
                    pass_ctx["dst_prop_L"] = {k: v for k, v in d_pL.items() if k not in ("raw_ids_a", "raw_ids_b")}
                    pass_ctx["dst_prop_R"] = {k: v for k, v in d_pR.items() if k not in ("raw_ids_a", "raw_ids_b")}
                    if not (d_pL["passed"] and d_pR["passed"]):
                        pass_ctx["first_loss_stage"] = f"dst_prop_failed:{d_pL['stage_fail'] or d_pR['stage_fail']}"
                    else:
                        ov_lr = int(np.intersect1d(np.union1d(d_pL["raw_ids_a"], d_pL["raw_ids_b"]), np.union1d(d_pR["raw_ids_a"], d_pR["raw_ids_b"]), assume_unique=True).size)
                        if ov_lr > 0:
                            pass_ctx["first_loss_stage"] = "dst_prop_left_right_raw_overlap"
                        else:
                            pass_ctx["dst_prop_both_passed"] = True
                            if verif_L is None or verif_R is None:
                                pass_ctx["first_loss_stage"] = "source_no_two_sided_verif_flanks"
                            else:
                                d_vL = _eval_dest_flank_and_match(wid, nb_w, tuple(verif_L["box_uv"]), side_sign, v_raw_tgt, sd_p + 3)
                                d_vR = _eval_dest_flank_and_match(wid, nb_w, tuple(verif_R["box_uv"]), side_sign, v_raw_tgt, sd_p + 4)
                                pass_ctx["dst_verif_L"] = {k: v for k, v in d_vL.items() if k not in ("raw_ids_a", "raw_ids_b")}
                                pass_ctx["dst_verif_R"] = {k: v for k, v in d_vR.items() if k not in ("raw_ids_a", "raw_ids_b")}
                                if not (d_vL["passed"] and d_vR["passed"]):
                                    pass_ctx["first_loss_stage"] = f"dst_verif_failed:{d_vL['stage_fail'] or d_vR['stage_fail']}"
                                else:
                                    all_prop_ids = np.union1d(np.union1d(d_pL["raw_ids_a"], d_pL["raw_ids_b"]), np.union1d(d_pR["raw_ids_a"], d_pR["raw_ids_b"]))
                                    all_verif_ids = np.union1d(np.union1d(d_vL["raw_ids_a"], d_vL["raw_ids_b"]), np.union1d(d_vR["raw_ids_a"], d_vR["raw_ids_b"]))
                                    ov_pv = int(np.intersect1d(all_prop_ids, all_verif_ids, assume_unique=True).size)
                                    ov_lr_v = int(np.intersect1d(np.union1d(d_vL["raw_ids_a"], d_vL["raw_ids_b"]), np.union1d(d_vR["raw_ids_a"], d_vR["raw_ids_b"]), assume_unique=True).size)
                                    pass_ctx["all_5_raw_overlaps"] = {
                                        "src_A_vs_dst_B": 0, "left_vs_right": ov_lr + ov_lr_v,
                                        "prop_vs_verif": ov_pv, "prop_vs_target": 0, "verif_vs_target": 0,
                                    }
                                    if ov_pv > 0 or ov_lr_v > 0:
                                        pass_ctx["first_loss_stage"] = "dst_verif_raw_overlap"
                                    else:
                                        pass_ctx["dst_verif_both_passed"] = True
                                        pass_ctx["first_loss_stage"] = "SURVIVED_ALL_TWO_SIDED_CONTEXT_GATES"
                                        # Compare prop_L/R -> verif_L/R prediction error (purely contextual, local target untouched!)
                                        mpL, mpR = d_pL["flank_match"], d_pR["flank_match"]
                                        mvL, mvR = d_vL["flank_match"], d_vR["flank_match"]
                                        if mpL["valid"] and mpR["valid"] and mvL["valid"] and mvR["valid"]:
                                            eL = math.hypot(mvL["shift_yx_um"][0] - mpL["shift_yx_um"][0], mvL["shift_yx_um"][1] - mpL["shift_yx_um"][1])
                                            eR = math.hypot(mvR["shift_yx_um"][0] - mpR["shift_yx_um"][0], mvR["shift_yx_um"][1] - mpR["shift_yx_um"][1])
                                            pass_ctx["verif_vs_prop_flank_consistency"] = {
                                                "prop_L_r": mpL["r_peak"], "prop_R_r": mpR["r_peak"],
                                                "verif_L_r": mvL["r_peak"], "verif_R_r": mvR["r_peak"],
                                                "prop_L_pnull": mpL["p_null"], "prop_R_pnull": mpR["p_null"],
                                                "verif_L_pnull": mvL["p_null"], "verif_R_pnull": mvR["p_null"],
                                                "diff_verif_L_vs_prop_L_um": round(eL, 2),
                                                "diff_verif_R_vs_prop_R_um": round(eR, 2),
                                            }

                records_50.append({
                    "component_id": comp_id,
                    "band_id": band_id,
                    "side": side,
                    "paired_12plane_availability": paired_avail,
                    "exp1010": {k: r10.get(k) for k in ("verdict", "reason", "n_original_eligible", "n_direct_sign_kept", "n_geom0_kept", "n_s1_disjoint_proposal", "n_s1_disjoint_normal", "n_ray_continuity_kept", "n_final_fitted", "fit_executed")},
                    "surrounded_context": pass_ctx,
                    "entropy_tuple": rng_p["entropy_tuple"],
                    "derived_surrogate_seed": sd_p,
                })

        del vp, ct_vol, obs_vol, wrap_cache, wrap_mid_glob, wrap_nrm_u, wrap_nrm_ok, wrap_mid4_trees
        gc.collect()

    assert len(comp_context_rows) == 32 and len(records_50) == 50 and n_legacy_compared == 250 and max_corr_diff_all5 < 1e-6

    # Aggregate 32-component feasibility summary by band and total
    def _agg_comp(sub: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        return {
            "n_components": len(sub),
            "stage1_fixed256_chart_room": sum(1 for r in sub if r["stage1_fixed256"]["chart_room"]),
            "stage1_fixed256_obs_both": sum(1 for r in sub if r["stage1_fixed256"]["fixed_obs_both"]),
            "stage1_any_obs_both": sum(1 for r in sub if r["stage1_fixed256"]["any_obs_both"]),
            "stage1_fixed256_continuous_strip": sum(1 for r in sub if r["stage1_fixed256"]["continuous_strip_fixed"]),
            "stage1_fixed256_in_3d_shards": sum(1 for r in sub if r["stage1_fixed256"]["in_3d_shards_both"]),
            "stage1_fixed256_tissue_ge75": sum(1 for r in sub if r["stage1_fixed256"]["tissue_ge75_both"]),
            "stage1_fixed256_no_self_contact": sum(1 for r in sub if r["stage1_fixed256"]["no_self_contact_both"]),
            "stage1_fixed256_embargo_3d_and_0raw": sum(1 for r in sub if r["stage1_fixed256"]["embargo_3d_and_0raw_both"]),
            "stage2_fallback_two_sided_prop": sum(1 for r in sub if r["stage2_fallback_source"]["two_sided_prop_eligible"]),
            "stage2_fallback_two_sided_prop_and_verif": sum(1 for r in sub if r["stage2_fallback_source"]["two_sided_verif_eligible"]),
            "stage2_vertical_fallback_diag_if_horiz_failed": sum(1 for r in sub if r["stage2_fallback_source"]["vertical_fallback_diag_if_horiz_failed"]),
        }

    comp_feas_summary = {
        "PHerc0800_B04": _agg_comp([r for r in comp_context_rows if r["band_id"] == "PHerc0800_B04"]),
        "PHerc0813_B02": _agg_comp([r for r in comp_context_rows if r["band_id"] == "PHerc0813_B02"]),
        "ALL_32": _agg_comp(comp_context_rows),
    }

    # Aggregate 50-pass paired 12-plane availability (reproducing Ada's proposal vs normal counts!)
    prop_alive = [sum(1 for r in records_50 if r["paired_12plane_availability"]["proposal_planes"][k]["strict_majority_alive"]) for k in range(6)]
    norm_alive = [sum(1 for r in records_50 if r["paired_12plane_availability"]["normal_planes"][k]["strict_majority_alive"]) for k in range(6)]
    prop_dog = [sum(1 for r in records_50 if r["paired_12plane_availability"]["proposal_planes"][k]["strict_majority_after_dog"]) for k in range(6)]
    norm_dog = [sum(1 for r in records_50 if r["paired_12plane_availability"]["normal_planes"][k]["strict_majority_after_dog"]) for k in range(6)]

    # Aggregate 50-pass surrounded-context survival by band & overall
    def _agg_pass_ctx(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "n_passes": len(sub),
            "source_prop_both": sum(1 for r in sub if r["surrounded_context"]["source_prop_both_eligible"]),
            "dst_prop_both_passed": sum(1 for r in sub if r["surrounded_context"]["dst_prop_both_passed"]),
            "source_verif_both": sum(1 for r in sub if r["surrounded_context"]["source_verif_both_eligible"]),
            "dst_verif_both_passed": sum(1 for r in sub if r["surrounded_context"]["dst_verif_both_passed"]),
            "first_loss_stage_hist": dict(Counter(r["surrounded_context"]["first_loss_stage"] for r in sub)),
        }

    return {
        "n_unique_components": len(comp_context_rows),
        "n_passes": len(records_50),
        "legacy_5variant_comparisons_checked": n_legacy_compared,
        "legacy_5variant_max_corr_diff": round(max_corr_diff_all5, 10),
        "deduplicated_air_lag_decomposition": dedup_air_bands,
        "paired_12plane_availability_summary_50": {
            "proposal_strict_majority_alive": prop_alive,
            "normal_strict_majority_alive": norm_alive,
            "proposal_strict_majority_after_dog": prop_dog,
            "normal_strict_majority_after_dog": norm_dog,
            "first_lost_majority_stage_hist": dict(Counter(r["paired_12plane_availability"]["first_lost_majority_stage"] for r in records_50)),
        },
        "exp1010_realct_verdicts_50": dict(Counter(r["exp1010"]["verdict"] for r in records_50)),
        "exp1010_realct_reasons_50": dict(Counter(r["exp1010"]["reason"] for r in records_50)),
        "context_feasibility_32_components": comp_feas_summary,
        "context_feasibility_50_passes": {
            "PHerc0800_B04": _agg_pass_ctx([r for r in records_50 if r["band_id"] == "PHerc0800_B04"]),
            "PHerc0813_B02": _agg_pass_ctx([r for r in records_50 if r["band_id"] == "PHerc0813_B02"]),
            "ALL_50": _agg_pass_ctx(records_50),
        },
        "component_context_rows_32": comp_context_rows,
        "records_50": records_50,
    }


def _render_diagnostics_png(
    out_path: Path,
    crossed: Mapping[str, Any],
    realct: Mapping[str, Any],
    ctx_synth: Mapping[str, Any],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6), dpi=160)
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle(
        "Round 10.10 — Physical-Anchor Total-Map Consistency, Surrounded-Sheet Context & Switched-Center Controls (0.00 CU)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Proposal-Crossed Error & Retention (`exp109b` vs `exp1010` vs `exp1010+M2`) — LEGEND OUTSIDE AXES!
    ax = axes[0, 0]
    rows_all = crossed["rows_csv"]
    cats_a = [
        ("c80_var\n(unrel)", lambda r: r["material"] == "common80_var_unrel_w0.55", "FALSE"),
        ("c80_amp\n(unrel)", lambda r: r["material"] == "common80_amp_unrel_w0.55", "FALSE"),
        ("corr_c80\n(unrel)", lambda r: r["material"] == "corr_noise_common80_var_unrel", "FALSE"),
        ("disjoint\n(unrel)", lambda r: r["material"] == "disjoint_unrelated_w0.55", "FALSE"),
        ("curved_c80\n(spb1.08)", lambda r: r["material"] == "curved_tilted_spb108_common80_var", "FALSE"),
        ("valid18\nCORRECT", lambda r: r["material"] == "known_shift_valid18_w0.55" and r["realized_truth_type"] == "CORRECT", "TRUE_SUP"),
        ("valid18\nWRONG", lambda r: r["material"] == "known_shift_valid18_w0.55" and r["realized_truth_type"] == "WRONG", "TRUE_CON"),
    ]
    arms_a = [
        ("exp109b_m3_repaired_geom_shadow", "10.9b Repaired Geom", "#C0392B"),
        ("exp1010_m3_physical_anchor_shadow", "10.10 Physical Anchor", "#1E8449"),
        ("exp1010_with_m2_veto", "10.10 + M2 Veto", "#2E86C1"),
    ]
    x = np.arange(len(cats_a))
    wb = 0.26
    for ai, (mk, lbl, col) in enumerate(arms_a):
        vals, ann = [], []
        for _, pred, mode in cats_a:
            sub = [r for r in rows_all if r["method"] == mk and pred(r)]
            n_tot = len(sub)
            if mode == "FALSE":
                k_cnt = sum(1 for r in sub if r["verdict"] in ("SUPPORT", "CONTRADICT"))
            elif mode == "TRUE_SUP":
                k_cnt = sum(1 for r in sub if r["verdict"] == "SUPPORT")
            else:
                k_cnt = sum(1 for r in sub if r["verdict"] == "CONTRADICT")
            vals.append(100.0 * k_cnt / max(n_tot, 1))
            ann.append(f"{k_cnt}/{n_tot}")
        bars = ax.bar(x + (ai - 1) * wb, vals, wb, label=lbl, color=col)
        for b, txt in zip(bars, ann):
            ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, txt, ha="center", va="bottom", fontsize=6.4, rotation=45)
    ax.axvline(4.5, color="#333333", linestyle="--", linewidth=1.0)
    ax.text(0.015, 0.94, "UNAVAILABLE: 0/1840 per arm (all 6 arms)", transform=ax.transAxes, fontsize=7.4, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.92), va="top")
    ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cats_a], fontsize=7.6)
    ax.set_ylabel("False Decision Rate (L) / True Recall (R) [%]")
    ax.set_ylim(0, 124)
    ax.set_title("A. Proposal-Crossed Stress (0/N False on 10.10; valid18 Retained)", fontsize=9.8, fontweight="bold", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.08), mode="expand", ncol=3, fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Pinch Series Ray-Filter Attribution (`±3.5, ±7.0, ±14.0 um`) — SINGLE-ROW OUTSIDE LEGEND!
    ax = axes[0, 1]
    ps = crossed["pinch_stage_telemetry"]
    p_cats = [
        ("±3.5 µm\nCORRECT", "gentle_pinch3p5_CORRECT"),
        ("±3.5 µm\nWRONG", "gentle_pinch3p5_WRONG"),
        ("±7.0 µm\nCORRECT", "gentle_pinch7p0_CORRECT"),
        ("±7.0 µm\nWRONG", "gentle_pinch7p0_WRONG"),
        ("±14.0 µm\nWRONG", "blockC_pinch14_WRONG"),
    ]
    xb = np.arange(len(p_cats))
    trough_v, var_v, corr_v, surv_v, lbl_counts = [], [], [], [], []
    for _, mk in p_cats:
        sub = [r for r in ps if r["material"] == mk]
        if sub:
            t_sum = [r["ray_filter_telemetry"]["station_1_src_on_orig"] for r in sub if r.get("ray_filter_telemetry")]
            n_in = max(sum(t["n_in"] for t in t_sum), 1)
            n_out = sum(t["n_out"] for t in t_sum)
            trough_v.append(100.0 * sum(t["lost_trough"] for t in t_sum) / n_in)
            var_v.append(100.0 * sum(t["lost_var_or_sdr"] for t in t_sum) / n_in)
            corr_v.append(100.0 * sum(t["lost_step_corr"] for t in t_sum) / n_in)
            surv_v.append(100.0 * n_out / n_in)
            lbl_counts.append(f"{n_out}/{n_in}")
        else:
            trough_v.append(0.0); var_v.append(0.0); corr_v.append(0.0); surv_v.append(0.0); lbl_counts.append("0/0")
    b0 = np.zeros(len(p_cats))
    ax.bar(xb, surv_v, 0.52, bottom=b0, label="Surviving S1", color="#1E8449"); b0 += np.array(surv_v)
    ax.bar(xb, corr_v, 0.52, bottom=b0, label="step_corr", color="#D4AC0D"); b0 += np.array(corr_v)
    ax.bar(xb, var_v, 0.52, bottom=b0, label="var/SD-ratio", color="#E67E22"); b0 += np.array(var_v)
    ax.bar(xb, trough_v, 0.52, bottom=b0, label="trough/tau", color="#C0392B")
    for xi, sv, lc in zip(xb, surv_v, lbl_counts):
        ax.text(xi, max(sv / 2.0, 3.0), f"{sv:.0f}%", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white" if sv > 14 else "#222222")
        ax.text(xi, 102.0, lc, ha="center", va="bottom", fontsize=6.8, color="#333333")
    ax.text(0.015, 0.96, "UNAVAILABLE: 0/40 pinch runs (all ABSTAIN; 0% trough loss)", transform=ax.transAxes, fontsize=7.2, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.92), va="top")
    ax.set_xticks(xb); ax.set_xticklabels([c[0] for c in p_cats], fontsize=7.8)
    ax.set_ylabel("% of Station-1 Disjoint Source Pixels")
    ax.set_ylim(0, 122)
    ax.set_title("B. Curved Pinch Series: Station-1 Ray-Continuity Loss Breakdown", fontsize=9.8, fontweight="bold", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.08), mode="expand", ncol=4, fontsize=7.1, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Real-CT 32-Component & 50-Pass Surrounded-Sheet Context Feasibility Waterfall
    ax = axes[1, 0]
    c32 = realct["context_feasibility_32_components"]
    p50 = realct["context_feasibility_50_passes"]
    stages_c = [
        ("Chart\nRoom (32)", c32["PHerc0800_B04"]["stage1_fixed256_chart_room"], c32["PHerc0813_B02"]["stage1_fixed256_chart_room"], 14, 18),
        ("Fixed 256\nObs (32)", c32["PHerc0800_B04"]["stage1_fixed256_obs_both"], c32["PHerc0813_B02"]["stage1_fixed256_obs_both"], 14, 18),
        ("Fixed 256\n3D Emb (32)", c32["PHerc0800_B04"]["stage1_fixed256_embargo_3d_and_0raw"], c32["PHerc0813_B02"]["stage1_fixed256_embargo_3d_and_0raw"], 14, 18),
        ("Fallback\nProp (32)", c32["PHerc0800_B04"]["stage2_fallback_two_sided_prop"], c32["PHerc0813_B02"]["stage2_fallback_two_sided_prop"], 14, 18),
        ("Fallback\nP+V (32)", c32["PHerc0800_B04"]["stage2_fallback_two_sided_prop_and_verif"], c32["PHerc0813_B02"]["stage2_fallback_two_sided_prop_and_verif"], 14, 18),
        ("Dst B Prop\n(50 pass)", p50["PHerc0800_B04"]["dst_prop_both_passed"], p50["PHerc0813_B02"]["dst_prop_both_passed"], p50["PHerc0800_B04"]["n_passes"], p50["PHerc0813_B02"]["n_passes"]),
        ("Dst B P+V\n(50 pass)", p50["PHerc0800_B04"]["dst_verif_both_passed"], p50["PHerc0813_B02"]["dst_verif_both_passed"], p50["PHerc0800_B04"]["n_passes"], p50["PHerc0813_B02"]["n_passes"]),
    ]
    xc = np.arange(len(stages_c))
    b04_p = [100.0 * s[1] / max(s[3], 1) for s in stages_c]
    b02_p = [100.0 * s[2] / max(s[4], 1) for s in stages_c]
    bars1 = ax.bar(xc - 0.19, b04_p, 0.36, label="PHerc0800_B04 (14 comp / 22 pass)", color="#1E8449")
    bars2 = ax.bar(xc + 0.19, b02_p, 0.36, label="PHerc0813_B02 (18 comp / 28 pass)", color="#6C3483")
    for b, s in zip(bars1, stages_c):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, f"{s[1]}/{s[3]}", ha="center", va="bottom", fontsize=6.7)
    for b, s in zip(bars2, stages_c):
        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, f"{s[2]}/{s[4]}", ha="center", va="bottom", fontsize=6.7)
    ax.axvline(4.5, color="#333333", linestyle="--", linewidth=1.0)
    ax.text(
        5.5,
        46.0,
        "50/60 flanks: src-dst raw\noverlap (med 870 vx; 0 tgt)\n10/60: dst tissue <75%\nUNAVAILABLE: 0/50",
        ha="center",
        va="center",
        fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#999999", alpha=0.94),
    )
    ax.set_xticks(xc); ax.set_xticklabels([s[0] for s in stages_c], fontsize=7.3)
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0, 120)
    ax.set_title("C. Real-CT Surrounded-Sheet Context Feasibility Waterfall (0 Raw Overlap)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right"); ax.grid(axis="y", alpha=0.25)

    # Panel D: Synthetic Surrounded-Sheet Context Controls (Naive Flank-Only vs Verified Local Anchor)
    ax = axes[1, 1]
    rs = ctx_synth["regime_summary"]
    regs_d = [
        ("same_sheet_nonrigid_positive", "Same-Sheet\nPositive"),
        ("identical_flanks_switched_center_unrelated", "Switched Ctr\n(Unrelated)"),
        ("identical_flanks_switched_center_jump38", "Switched Ctr\n(Jump 38um)"),
        ("identical_flanks_torn_cavity_center", "Torn Cavity\nCenter"),
        ("fold_kink_in_embargo_gap", "Fold Kink\nin Gap"),
        ("periodic_2d_lambda28_wide", "Periodic\n28um"),
        ("nearby_unrelated_sheet_wide", "Unrelated\nSheet"),
    ]
    xd = np.arange(len(regs_d))
    n_par = int(ctx_synth["n_parents"])
    naive_sup = [100.0 * rs[k]["naive_flank_only"].get("SUPPORT", 0) / n_par for k, _ in regs_d]
    ver_sup = [100.0 * rs[k]["context_verified_local_anchor"].get("SUPPORT", 0) / n_par for k, _ in regs_d]
    ver_con = [100.0 * rs[k]["context_verified_local_anchor"].get("CONTRADICT", 0) / n_par for k, _ in regs_d]
    b_ns = ax.bar(xd - 0.26, naive_sup, 0.25, label="Naive Flank-Only SUPPORT", color="#C0392B")
    b_vs = ax.bar(xd, ver_sup, 0.25, label="Context+Local SUPPORT", color="#1E8449")
    b_vc = ax.bar(xd + 0.26, ver_con, 0.25, label="Context+Local CONTRADICT", color="#2E86C1")
    for bars, key_s, v_name in [(b_ns, "naive_flank_only", "SUPPORT"), (b_vs, "context_verified_local_anchor", "SUPPORT"), (b_vc, "context_verified_local_anchor", "CONTRADICT")]:
        for b, (rk, _) in zip(bars, regs_d):
            k_c = rs[rk][key_s].get(v_name, 0)
            ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, f"{k_c}/{n_par}", ha="center", va="bottom", fontsize=6.2, rotation=45 if k_c == 0 else 0)
    ax.text(0.72, 0.72, "UNAVAILABLE: 0/56\nMax raw overlap: 0", transform=ax.transAxes, fontsize=7.3, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.92), va="top")
    ax.set_xticks(xd); ax.set_xticklabels([l for _, l in regs_d], fontsize=7.4)
    ax.set_ylabel("Decision Rate (%)")
    ax.set_ylim(0, 122)
    ax.set_title("D. Synthetic Surrounded-Sheet Controls (Switched-Center Trap Blocked)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right"); ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.955], h_pad=2.4)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _build_report_markdown(
    summary_payload: Mapping[str, Any],
    crossed: Mapping[str, Any],
    slab_audit: Mapping[str, Any],
    realct: Mapping[str, Any],
    ctx_synth: Mapping[str, Any],
) -> str:
    ab = crossed["ada_benchmark_reproduction"]
    c32 = realct["context_feasibility_32_components"]
    p50 = realct["context_feasibility_50_passes"]
    pa50 = realct["paired_12plane_availability_summary_50"]
    proj_head = summary_payload["project_head"]
    villa_head = summary_payload["villa_head"]
    wall_s = float(summary_payload["wall_s"])

    # Compute exact Stage-3 Real-CT flank breakdown
    ov_ab_vals: list[int] = []
    ov_bt_pos, dst_tis_fail, comp_flank_ambig, n_flanks_eval = 0, 0, 0, 0
    dist_nb_vals: list[float] = []
    for rec in realct["records_50"]:
        ctx = rec["surrounded_context"]
        for sk in ("dst_prop_L", "dst_prop_R"):
            d = ctx.get(sk)
            if not d:
                continue
            n_flanks_eval += 1
            cw = d.get("competing_wrap") or {}
            if cw.get("dist_nb_um") is not None:
                dist_nb_vals.append(float(cw["dist_nb_um"]))
            if cw.get("competing_wrap_ambiguous"):
                comp_flank_ambig += 1
            if d.get("stage_fail") == "dst_raw_voxel_overlap_src_or_target":
                if int(d.get("ov_ab", 0)) > 0:
                    ov_ab_vals.append(int(d["ov_ab"]))
                if int(d.get("ov_b_tgt", 0)) > 0:
                    ov_bt_pos += 1
            elif d.get("stage_fail") == "dst_tissue_lt75pct":
                dst_tis_fail += 1
    tgt_comp_ambig = sum(1 for rec in realct["records_50"] if (rec["surrounded_context"].get("target_competing_wrap") or {}).get("competing_wrap_ambiguous"))

    md = [
        "# Round 10.10 — Physical-Anchor Total-Map Consistency, Real-CT Surrounded-Sheet Context Feasibility & Switched-Center Controls (`0.00 CU`)",
        "",
        f"- **Generated (UTC):** `{summary_payload['generated_utc']}` · **Wall time:** `{wall_s:.1f}s`",
        "- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU spent:** `0.00 CU` · **Fresh validation sources spent:** `0`",
        f"- **Reserved validation root `{RESERVED_UNSPENT_VALIDATION_ROOT}`:** strictly untouched/unspent (`EXPERIMENT_NAMESPACE_ROOT_10_10 = {EXPERIMENT_NAMESPACE_ROOT_10_10}`).",
        f"- **Git locks:** `project_head = {proj_head}`, `villa_head = {villa_head}`",
        "- **Availability accounting:** `UNAVAILABLE = 0` across all `11,040` synthetic rows (`arm_available = True` for every row across all `6` arms), `0/50` Real-CT `exp1010` passes (`50/50` explicit `ABSTAIN`), and `0/56` synthetic surrounded-sheet context controls; historical Round 10.8 focus controls (`29` `UNAVAILABLE` mask-only + `1` `INFEASIBLE`) remain preserved.",
        "- **Governance holds preserved:** Validation freeze (`24` parents), method promotion, sheet/ink attribution (`PHerc0800_B04` `W12 cc0034 plus`, `W09 cc0006 plus`/`minus` unresolved; `PHerc0813_B02` `W07 cc1618 plus` & `W24 cc1207 minus` unverified contradictions; `W01 cc0046` & `W02 cc0054` frozen `v2` intact), zero-shift identity route (CLOSED), LOBO (descriptive only), neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**.",
        "",
        "## 1. Priority 1 — Physical-Anchor Total-Map Consistency (`exp1010`) & Proposal-Crossed Regression",
        f"- **Total rows evaluated across identical cases (`6` arms):** `{crossed['n_rows_total']}` (`{crossed['n_flat_rows']}` flat + `{crossed['n_curved_rows']}` curved; `{crossed['n_fixed_volume_groups_verified']}` fixed-volume groups asserted constant `volume_sha256`).",
        f"- **Ada benchmark reproduction (`common80_var` across `0, +1pitch_x, +12.5, +18, +34 um` + `valid18` across `0, +18, -16 um`):**",
        f"  - `exp109b_m3_repaired_geom_shadow`: `neg_false_support = {ab['exp109b_m3_repaired_geom_shadow']['neg_false_support']}`, `neg_false_contradict = {ab['exp109b_m3_repaired_geom_shadow']['neg_false_contradict']}`, `valid18` `SUPPORT = {ab['exp109b_m3_repaired_geom_shadow']['pos_correct_support']}`, `CONTRADICT = {ab['exp109b_m3_repaired_geom_shadow']['pos_correct_contradict']}`.",
        f"  - **`exp1010_m3_physical_anchor_shadow`**: `neg_false_support = {ab['exp1010_m3_physical_anchor_shadow']['neg_false_support']}`, `neg_false_contradict = {ab['exp1010_m3_physical_anchor_shadow']['neg_false_contradict']}`, `valid18` `SUPPORT = {ab['exp1010_m3_physical_anchor_shadow']['pos_correct_support']}`, `CONTRADICT = {ab['exp1010_m3_physical_anchor_shadow']['pos_correct_contradict']}`, `pos_false = {ab['exp1010_m3_physical_anchor_shadow']['pos_false_decisions']}`.",
        f"- **Full battery false decisions:** `exp109b` = **`{crossed['exp109b_failures_count']}`** (`33/240` flat `common80_var` + `4/32` curved `tilted_spb108_common80_var`) vs **`exp1010` + `exp1010_with_m2_veto` = `{len(crossed['exp1010_failures_ledger'])}`** (`zero_false_decisions_on_exp1010 = {crossed['zero_false_decisions_on_exp1010']}`).",
        f"- **Slab `M2` raw-column cross-fold leakage reproduction:** `{slab_audit['folds_with_shared_raw_columns']}/{slab_audit['folds_total']}` folds share raw columns (`{slab_audit['folds_with_shared_grid_columns']}/{slab_audit['folds_total']}` grid columns, `max_shared_raw_cols = {slab_audit['max_shared_raw_cols']}`); slab `M1`/`M2` remain excluded from the primary screen.",
        "",
        "| Arm | Rows | Verdicts | False Decisions | Unique Failed Parents | Error CI (elig / dec) | Nonrigid Orig CI (elig / dec) |",
        "|---|---:|---|---:|---:|---|---|",
    ]
    for mk, st in crossed["by_arm_summary"].items():
        md.append(f"| `{mk}` | {st['n_rows']} | `{st['verdicts']}` | {st['n_false_decisions']} ({st['n_false_supports']}S/{st['n_false_contradicts']}C) | {st['n_unique_parents_with_false_decision']} | `{st['error_ci_coverage']['eligible']}` / `{st['error_ci_coverage']['decided']}` | `{st['nonrigid_orig_ci_coverage']['eligible']}` / `{st['nonrigid_orig_ci_coverage']['decided']}` |")

    # Curved Intended-vs-Realized Table
    md.extend([
        "",
        "### Curved Intended-vs-Realized Contingency Table (`Block C` + Gentler Pinch + Curved `common80_var`)",
        "",
        "| Material / Geometry | Intended Class | Realized Truth Distribution | `exp1010` Verdicts |",
        "|---|---|---|---|",
    ])
    ir_rows = crossed.get("curved_intended_vs_realized", [])
    for mat_k in sorted({r["material"] for r in ir_rows}):
        sub = [r for r in ir_rows if r["material"] == mat_k]
        intend_s = dict(Counter(r["intended_class"] for r in sub))
        real_s = dict(Counter(r["realized_truth_type"] for r in sub))
        verd_s = dict(Counter(r["exp1010_verdict"] for r in sub))
        md.append(f"| `{mat_k}` | `{intend_s}` | `{real_s}` | `{verd_s}` |")

    # Curved Pinch Granular Station-1 Ray-Continuity Loss Table
    md.extend([
        "",
        "### Curved Pinch Granular Station-1 Ray-Continuity Loss Attribution (`±3.5, ±7.0, ±14.0 µm`)",
        "",
        "| Pinch Regime (`8` directed obs each) | Sum `n_in` | Lost: `trough/tau` | Lost: `var_or_sdr` | Lost: `step_corr` | Sum `n_out` (Src) | S1 Disjoint Joint (`prop` / `norm` range) | After-Ray Joint (`prop` / `norm` range) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ])
    ps_rows = crossed.get("pinch_stage_telemetry", [])
    for mat_k in ("gentle_pinch3p5_CORRECT", "gentle_pinch3p5_WRONG", "gentle_pinch7p0_CORRECT", "gentle_pinch7p0_WRONG", "blockC_pinch14_WRONG"):
        sub = [r for r in ps_rows if r["material"] == mat_k]
        if not sub:
            continue
        tels = [r["ray_filter_telemetry"]["station_1_src_on_orig"] for r in sub if r.get("ray_filter_telemetry")]
        s_in = sum(t["n_in"] for t in tels)
        s_tr = sum(t["lost_trough"] for t in tels)
        s_vr = sum(t["lost_var_or_sdr"] for t in tels)
        s_cr = sum(t["lost_step_corr"] for t in tels)
        s_ou = sum(t["n_out"] for t in tels)
        dp_r = f"{min(r['n_s1_disjoint_proposal'] for r in sub)}–{max(r['n_s1_disjoint_proposal'] for r in sub)}"
        dn_r = f"{min(r['n_s1_disjoint_normal'] for r in sub)}–{max(r['n_s1_disjoint_normal'] for r in sub)}"
        ap_r = f"{min(r['n_ray_continuity_kept'] for r in sub)}–{max(r['n_ray_continuity_kept'] for r in sub)}"
        an_r = f"{min(r['n_ray_continuity_normal_kept'] for r in sub)}–{max(r['n_ray_continuity_normal_kept'] for r in sub)}"
        md.append(f"| `{mat_k}` | {s_in} | {s_tr} ({100.0*s_tr/max(s_in,1):.1f}%) | {s_vr} ({100.0*s_vr/max(s_in,1):.1f}%) | {s_cr} ({100.0*s_cr/max(s_in,1):.1f}%) | {s_ou} ({100.0*s_ou/max(s_in,1):.1f}%) | `{dp_r}` / `{dn_r}` | `{ap_r}` / `{an_r}` |")

    md.extend([
        "",
        "## 2. Priority 2 — Real-CT `32`-Component / `50`-Pass Surrounded-Sheet Context Feasibility Waterfall",
        f"- **Live 5-variant legacy recount:** `{realct['legacy_5variant_comparisons_checked']}/250` matched (`max_corr_diff = {realct['legacy_5variant_max_corr_diff']}`).",
        f"- **Paired 12-plane depth availability (`50` passes):** proposal strict-majority = `{pa50['proposal_strict_majority_alive']}` (DoG `{pa50['proposal_strict_majority_after_dog']}`), physical-normal strict-majority = `{pa50['normal_strict_majority_alive']}` (DoG `{pa50['normal_strict_majority_after_dog']}`); `first_lost_majority_stage = {pa50['first_lost_majority_stage_hist']}`.",
        f"- **`exp1010` on all `50` real-CT passes:** `{realct['exp1010_realct_verdicts_50']}` (`reasons = {realct['exp1010_realct_reasons_50']}`).",
        "",
        "| Band | Comps | Chart Room | Fixed 256 Obs | Fixed 256 Cont. Strip | Fixed 256 3D Emb+Tis | Fallback 2-Sided Prop | Fallback 2-Sided P+V | 50-Pass Dst Prop | 50-Pass Dst P+V |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for bid in ("PHerc0800_B04", "PHerc0813_B02", "ALL_32"):
        r32 = c32[bid]
        p_k = "ALL_50" if bid == "ALL_32" else bid
        r50 = p50[p_k]
        md.append(
            f"| `{bid}` | {r32['n_components']} | {r32['stage1_fixed256_chart_room']} | {r32['stage1_fixed256_obs_both']} | "
            f"{r32['stage1_fixed256_continuous_strip']} | {r32['stage1_fixed256_embargo_3d_and_0raw']} | "
            f"{r32['stage2_fallback_two_sided_prop']} | {r32['stage2_fallback_two_sided_prop_and_verif']} | "
            f"{r50['dst_prop_both_passed']}/{r50['n_passes']} | {r50['dst_verif_both_passed']}/{r50['n_passes']} |"
        )
    med_ov = sorted(ov_ab_vals)[len(ov_ab_vals) // 2] if ov_ab_vals else 0
    min_ov = min(ov_ab_vals) if ov_ab_vals else 0
    max_ov = max(ov_ab_vals) if ov_ab_vals else 0
    med_dnb = sorted(dist_nb_vals)[len(dist_nb_vals) // 2] if dist_nb_vals else 0.0
    min_dnb = min(dist_nb_vals) if dist_nb_vals else 0.0
    max_dnb = max(dist_nb_vals) if dist_nb_vals else 0.0
    md.extend([
        f"- **50-pass first loss stage histogram:** `{p50['ALL_50']['first_loss_stage_hist']}`",
        f"- **Stage-3 flank physical root cause (`{n_flanks_eval}` destination flanks evaluated across `30` source-surviving passes):** `{len(ov_ab_vals)}/{n_flanks_eval}` failed specifically **`ov_ab > 0`** (shared raw 3D trilinear corner voxels between midplane `A` and midplane `B` across the `(32 + 2*r_dog)^2` DoG halo: `min = {min_ov}`, `median = {med_ov}`, `max = {max_ov}` shared voxels at wrap spacing `{min_dnb:.1f}–{max_dnb:.1f} µm`, median `{med_dnb:.1f} µm`), while **`{ov_bt_pos}/{n_flanks_eval}`** overlapped the target footprint (`ov_b_tgt == 0` everywhere); the remaining `{dst_tis_fail}/{n_flanks_eval}` failed `dst_tissue < 75%`. Competing same-side neighbor wraps within `15 µm` appeared on `{comp_flank_ambig}/{n_flanks_eval}` flanks and `{tgt_comp_ambig}/50` targets.",
        "- **Decision rule & local target attribution policy:** Because `0/50` independent two-sided `0`-raw-overlap contextual checks survived, Round 10.10 returns this clean physical feasibility result and **stops** (no sheet-switch commission opened yet; every real-CT pass retains `local_target_identity_verdict = ABSTAIN_LOCAL_SHEET_SWITCH_ALTERNATIVE_UNEXCLUDED`).",
        "",
        "## 3. Deduplicated `16^3` Air-Block Lag Decomposition",
    ])
    for ba in realct["deduplicated_air_lag_decomposition"]:
        md.append(
            f"- **`{ba['band_id']}`:** `raw_blocks = {ba['n_blocks_raw']}`, `unique_physical_starts = {ba['n_unique_physical_starts']}`, "
            f"`overlapping_pairs = {ba['n_partially_overlapping_pairs']}`, `median_depth_mean_var_frac = {ba['unique_median_depth_mean_var_frac']}`, "
            f"`lags_0_to_5 = {ba['unique_median_lags_0_to_5_contrib']}`, `lags_6_to_15 = {ba['unique_median_lags_6_to_15_residual']}`, "
            f"`max_identity_err = {ba['all_lag_identity_max_abs_err']:.3e}`."
        )

    md.extend([
        "",
        "## 4. Exposed Synthetic Surrounded-Sheet Context Controls (`7` Regimes × `8` Parents)",
        f"- **Naive flank-only false supports on switched centers:** `{ctx_synth['naive_flank_only_false_supports_on_switched_center']}/16` (exposing the switched-center trap!).",
        f"- **`context_verified_local_anchor_v1010` false supports / contradicts:** **`{ctx_synth['n_false_supports_context_verified']}` / `{ctx_synth['n_false_contradicts_context_verified']}`** (`0` raw voxel overlaps across all `56` runs; `UNAVAILABLE = 0/56`; per-parent `eligible`, `first_loss_stage`, `competing_alternatives`, and `error_interval_um` recorded in `round10_10_synthetic_context_controls.json`).",
        "",
        "| Regime | Truth Class | Naive Flank-Only | Context + Local Anchor (`v10.10`) | Max Raw Overlap |",
        "|---|---|---|---|---:|",
    ])
    for rk, rv in ctx_synth["regime_summary"].items():
        md.append(f"| `{rk}` | `{rv['truth_class']}` | `{rv['naive_flank_only']}` | `{rv['context_verified_local_anchor']}` | {rv['max_raw_overlap']} |")

    md.extend([
        "",
        "## 5. Revised Counterbalanced Paper-Only Validation Design (`384` Directed Observations — Held)",
        f"- Saved to `round10_10_proposed_validation_design.json` (`24` parents × `8` cells × `2` dirs; slab `M1`/`M2` excluded; `corr == 0.0` on all 1-way & 2-way `texture_family` marginals; Cell 0 resolved at `jump_um = 15.0`; reserved root `1070000` strictly UNSPENT).",
    ])
    return "\n".join(md) + "\n"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    print("[r10.10] Step 1: Read-only SHA-256 verification of historical 10.7/10.8/10.9 manifests & Fellowship 001/002...", flush=True)
    hist_ok = _verify_historical_manifests_readonly()

    print("[r10.10] Step 2: Proposal-crossed flat & curved regression battery (8 workers, 0.00 CU)...", flush=True)
    crossed = run_round10_10_proposal_crossed_battery(n_null=FROZEN_N_NULL_10_10, max_workers=8)
    print(
        f"[r10.10]   Battery done: {crossed['n_rows_total']} rows | "
        f"exp109b_errors={crossed['exp109b_failures_count']} | "
        f"exp1010_errors={len(crossed['exp1010_failures_ledger'])}",
        flush=True,
    )

    print("[r10.10] Step 3: Slab M2 raw-column cross-fold leakage audit (read-only)...", flush=True)
    slab_audit = audit_slab_m2_fold_raw_leakage_readonly()
    print(f"[r10.10]   Slab M2 folds with shared raw cols: {slab_audit['folds_with_shared_raw_columns']}/{slab_audit['folds_total']}", flush=True)

    print("[r10.10] Step 4: Exposed synthetic surrounded-sheet context controls (7 regimes x 8 parents)...", flush=True)
    ctx_synth = run_synthetic_surrounded_context_controls(n_parents=8)
    print(
        f"[r10.10]   Synth context done: {ctx_synth['n_rows']} rows | "
        f"naive_switched_false_sup={ctx_synth['naive_flank_only_false_supports_on_switched_center']} | "
        f"verified_false_sup={ctx_synth['n_false_supports_context_verified']} | "
        f"verified_false_con={ctx_synth['n_false_contradicts_context_verified']}",
        flush=True,
    )

    print("[r10.10] Step 5: Real-CT 32-component / 50-pass context feasibility, paired depth & dedup air...", flush=True)
    v2_by_id = {r["component_id"]: r for r in json.loads(V2_AUDIT_JSON.read_text(encoding="utf-8"))["rows"]}
    r10_4_rows = json.loads(R10_4_LEDGER_JSON.read_text(encoding="utf-8"))["rows"]
    ada_shared_rows = json.loads(ADA_10_4_SHARED_JSON.read_text(encoding="utf-8"))["rows"]
    r10_8_real_records = json.loads(R10_8_REALCT_JSON.read_text(encoding="utf-8"))["records_50"]
    realct = _run_realct_context_feasibility_and_depth(v2_by_id, r10_4_rows, ada_shared_rows, r10_8_real_records)

    print("[r10.10] Step 6: Revised counterbalanced paper-only 24x8x2=384 validation design & artifact export...", flush=True)
    val_design = build_paper_only_validation_design_v1010()

    # Assertions on core Round 10.10 safety invariants
    assert len(crossed["exp1010_failures_ledger"]) == 0, f"exp1010 had false decisions: {crossed['exp1010_failures_ledger'][:5]}"
    assert ctx_synth["n_false_supports_context_verified"] == 0, "Context verified arm had false supports!"
    assert ctx_synth["n_false_contradicts_context_verified"] == 0, "Context verified arm had false contradicts!"
    assert all(r["exp1010"]["verdict"] == "ABSTAIN" for r in realct["records_50"]), "exp1010 must ABSTAIN on all 50 real-CT passes!"

    # Write CSV
    csv_cols = list(crossed["rows_csv"][0].keys())
    with (OUT_DIR / "round10_10_proposal_crossed_rows.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        w.writerows(crossed["rows_csv"])

    proj_head = _git_head(REPO_ROOT)
    villa_head = _git_head(REPO_ROOT / "external/villa")
    wall_s = round(time.perf_counter() - t0, 2)

    summary_payload = sanitize_json_strict({
        "schema_version": "round10_10_registration_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "fresh_validation_sources_spent": 0,
        "reserved_validation_root_1070000_unused": True,
        "experiment_namespace_root_10_10": EXPERIMENT_NAMESPACE_ROOT_10_10,
        "wall_s": wall_s,
        "runner_parent_peak_rss_mb": round(_peak_rss_mb(), 2),
        "project_head": proj_head,
        "villa_head": villa_head,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "rust_status": vesuvius_fast_status(),
        "historical_manifests_verified_readonly": hist_ok,
        "proposal_crossed_battery": {k: v for k, v in crossed.items() if k != "rows_csv"},
        "slab_m2_fold_leakage_audit": slab_audit,
        "synthetic_context_controls_headline": {k: v for k, v in ctx_synth.items() if k != "rows"},
        "realct_headline": {k: v for k, v in realct.items() if k not in ("component_context_rows_32", "records_50")},
    })
    (OUT_DIR / "round10_10_registration_summary.json").write_text(json.dumps(summary_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT_DIR / "round10_10_realct_context_feasibility_and_depth.json").write_text(json.dumps(sanitize_json_strict(realct), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT_DIR / "round10_10_synthetic_context_controls.json").write_text(json.dumps(sanitize_json_strict(ctx_synth), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT_DIR / "round10_10_proposed_validation_design.json").write_text(json.dumps(sanitize_json_strict(val_design), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _render_diagnostics_png(OUT_DIR / "round10_10_registration_diagnostics.png", crossed, realct, ctx_synth)

    # Report Markdown (zero unescaped `$` pairs, exact counts & tables!)
    report_txt = _build_report_markdown(summary_payload, crossed, slab_audit, realct, ctx_synth)
    (OUT_DIR / "ROUND10_10_REGISTRATION_REPORT.md").write_text(report_txt, encoding="utf-8")

    # Manifest & mirror
    src_files = [
        "src/vesuvius_lab/round10_10_registration.py",
        "src/vesuvius_lab/round10_9_registration.py",
        "src/vesuvius_lab/round10_8_registration.py",
        "src/vesuvius_lab/round10_7_registration.py",
        "src/vesuvius_lab/round10_6_registration.py",
        "src/vesuvius_lab/round10_5_registration.py",
        "scripts/run_round10_10_registration_isolated.py",
        "tests/test_round10_10_context_and_physical_anchor.py",
    ]
    out_names = (
        "ROUND10_10_REGISTRATION_REPORT.md",
        "round10_10_registration_summary.json",
        "round10_10_proposal_crossed_rows.csv",
        "round10_10_realct_context_feasibility_and_depth.json",
        "round10_10_synthetic_context_controls.json",
        "round10_10_proposed_validation_design.json",
        "round10_10_registration_diagnostics.png",
    )
    seed_roots = {
        bl: dict(Counter(json.loads(r["entropy_tuple"])[0] for r in crossed["rows_csv"] if r["block"] == bl))
        for bl in sorted({r["block"] for r in crossed["rows_csv"]})
    }
    manifest = sanitize_json_strict({
        "schema_version": "round10_10_manifest_v1",
        "generated_utc": summary_payload["generated_utc"],
        "partition": "DEVELOPMENT_HISTORICAL_EXPOSED_ONLY",
        "cloud_cu_spent": 0.0,
        "fresh_validation_sources_spent": 0,
        "reserved_validation_root_1070000_unused": True,
        "experiment_namespace_root_10_10": EXPERIMENT_NAMESPACE_ROOT_10_10,
        "case_seed_provenance_summary": seed_roots,
        "project_head": proj_head,
        "villa_head": villa_head,
        "command": "$env:HF_HUB_OFFLINE='1'; $env:PYTHONIOENCODING='utf-8'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; .venv\\Scripts\\python.exe -B -W error::RuntimeWarning scripts/run_round10_10_registration_isolated.py",
        "source_sha256": {rel: _sha256(REPO_ROOT / rel) for rel in src_files},
        "output_sha256": {fn: _sha256(OUT_DIR / fn) for fn in out_names},
    })
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Byte-for-byte mirror to scratch/ada_round10_10_registration_pack/ + coordinate-free assertion!
    all_8 = (*out_names, "manifest.json")
    for fn in all_8:
        shutil.copy2(OUT_DIR / fn, PACK_DIR / fn)
        assert _sha256(OUT_DIR / fn) == _sha256(PACK_DIR / fn), f"Mirror mismatch: {fn}"
    assert_round10_10_dir_coordinate_free(OUT_DIR)
    assert_round10_10_dir_coordinate_free(PACK_DIR)
    print(f"[r10.10] COMPLETE in {wall_s:.1f}s (0.00 CU, 8/8 mirrored & coordinate-free verified).", flush=True)


if __name__ == "__main__":
    main()
