"""Round 10.12 Gate 0 — Deterministic V2 & Real-CT Flank/Target Feasibility Runner (`0.00 CU`).

Executes Ada's Note 021 §5.1 feasibility pass with ZERO synthetic texture draws and ZERO
reserved-root access:
1. Deterministic 40-layout V2 capacity audit (reproducing Ada's Note 021 `22/24` two-window
   failures and `24/24` `118–214` single-window survival, plus strict `0`-raw-voxel-ID-overlap
   external-flank + target + proposal-fit audit comparing legacy IIR padded vs bounded compact
   Keys `4x4` across `all5`, `outward4`, and `far3` station sets).
2. Historical `32`-component / `50`-pass Real-CT flank forensic inventory on `PHerc0800_B04`
   (`8.640 um`) and `PHerc0813_B02` (`9.362 um`), comparing:
   - `M0`: Historical blanket midplane rule (reproducing Round `10.10`'s `0/50`),
   - `M1`: Midplane (`d=0`) with per-pixel cross-sheet shared-input exclusion,
   - `M2`: Outward locally-cleared support (`d in {0.75, 1.75, 2.75, 3.75}`, `>= 2` cleared
     stations per side, `c_vx - 1.0 vx`), per-pixel `0`-raw-ID exclusion across sides & windows,
   - `M3`: Far-outward locally-cleared support (`d in {1.75, 2.75, 3.75}`, `>= 2` stations).
3. Distinct, spatially embargoed (`>= 256 px` from historical 32 components and each other)
   independent public wrap-pair geometry-only sites across both bands (`>= 24` sites per band
   where wrap overlap permits), evaluated purely from wrap geometry/availability (zero ink/score
   reads!).

All outputs are strictly coordinate-free (verified by `assert_round10_10_dir_coordinate_free`).
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_round10_1_b1_b2_isolated as t1_101  # noqa: E402
import run_round10_local_realct_dev_pilot as pilot_mod  # noqa: E402
from vesuvius_lab import round10_11_candidate_arm as arm  # noqa: E402
from vesuvius_lab import round10_12_support as sup  # noqa: E402
from vesuvius_lab.round10_4_registration import compute_exact_finite_reserve_radii_px  # noqa: E402
from vesuvius_lab.round10_10_registration import (  # noqa: E402
    assert_round10_10_dir_coordinate_free,
)
from vesuvius_lab.round10_integration import _batch_trilinear_corner_ids  # noqa: E402

REPLAY_DIR = pilot_mod.REPLAY_DIR
OBS_FULL_THR = pilot_mod.OBS_FULL_THR
OUT_DIR = REPO_ROOT / "reports/round10_12_gate0_feasibility"
HIST_R10_10_JSON = REPO_ROOT / "reports/round10_10_registration/round10_10_realct_context_feasibility_and_depth.json"
R10_8_REALCT_JSON = REPO_ROOT / "reports/round10_8_registration/round10_8_realct_shadow_and_paired_controls.json"

MIN_PIXELS: int = int(arm.X13C_MIN_PIXELS)  # 100
TARGET_HALF_PX: int = 11  # ~22x22 px (~380-480 px disk radius ~10-11 px -> ~95 um at 8.64-9.36 um/vx)
FLANK_TILE_PX: int = 32  # 32x32 = 1024 px raw flank candidate (matching Round 10.10)
SEARCH_HALO_PX: int = 8  # compact Keys 4x4 + 6 vx search halo
GAP_MIN_PX: int = 24  # minimum chart gap between target and external flank for disjoint raw IDs
TISSUE_MIN: float = 0.75


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _LazyBoxObservedVolume:
    """Zero-RAM exact equivalent of `build_observed_support_volume(valid_origins, side=256)`."""

    def __init__(self, valid_origins: Sequence[Tuple[int, int, int]], side: int = 256) -> None:
        self.origins = np.asarray(valid_origins, dtype=np.int64)
        self.side = int(side)
        self.origins_hi = self.origins + self.side

    def _corner_covered(self, coords: np.ndarray) -> np.ndarray:
        n = int(coords.shape[0])
        out = np.zeros(n, dtype=bool)
        if n == 0 or self.origins.shape[0] == 0:
            return out
        chunk = 4096
        lo = self.origins
        hi = self.origins_hi
        for s0 in range(0, n, chunk):
            c = coords[s0 : s0 + chunk, None, :]
            hit = np.all((c >= lo[None, :, :]) & (c < hi[None, :, :]), axis=2)
            out[s0 : s0 + chunk] = np.any(hit, axis=1)
        return out

    def sample_points_trilinear(self, pts_zyx: np.ndarray, *, fill_value: float = 0.0) -> np.ndarray:
        pts = np.asarray(pts_zyx, dtype=np.float64)
        out_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 3)
        n = int(flat.shape[0])
        if n == 0 or self.origins.shape[0] == 0:
            return np.full(out_shape, float(fill_value), dtype=np.float32)
        i0 = np.floor(flat).astype(np.int64)
        f = flat - i0.astype(np.float64)
        wz_pair = (1.0 - f[:, 0], f[:, 0])
        wy_pair = (1.0 - f[:, 1], f[:, 1])
        wx_pair = (1.0 - f[:, 2], f[:, 2])
        fv = float(fill_value)
        acc = np.zeros(n, dtype=np.float64)
        c = np.empty((n, 3), dtype=np.int64)
        for dz in (0, 1):
            c[:, 0] = i0[:, 0] + dz
            wz = wz_pair[dz]
            for dy in (0, 1):
                c[:, 1] = i0[:, 1] + dy
                wzy = wz * wy_pair[dy]
                for dx in (0, 1):
                    c[:, 2] = i0[:, 2] + dx
                    w = wzy * wx_pair[dx]
                    cov = self._corner_covered(c)
                    acc += w * np.where(cov, 1.0, fv)
        return acc.reshape(out_shape).astype(np.float32)


class _LazyShardCTVolume:
    """Bounded-LRU exact last-writer-wins equivalent of `SparseRibbonVolume` over raw `uint8` shards."""

    def __init__(
        self,
        shard_dir: Path,
        valid_origins: Sequence[Tuple[int, int, int]],
        side: int = 256,
        max_cached: int = 8,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.origins = np.asarray(valid_origins, dtype=np.int64)
        self.side = int(side)
        self.origins_hi = self.origins + self.side
        self.max_cached = max(1, int(max_cached))
        self._lru: OrderedDict[int, np.ndarray] = OrderedDict()

    def _get_shard(self, idx_v: int) -> np.ndarray:
        arr = self._lru.get(idx_v)
        if arr is not None:
            self._lru.move_to_end(idx_v)
            return arr
        with np.load(self.shard_dir / f"v_{idx_v:03d}_geom.npz") as gz:
            arr = np.asarray(gz["raw_u8"], dtype=np.uint8)
        self._lru[idx_v] = arr
        while len(self._lru) > self.max_cached:
            self._lru.popitem(last=False)
        return arr

    def _sample_int_coords(self, coords: np.ndarray, fill_value: float) -> np.ndarray:
        n = int(coords.shape[0])
        vals = np.full(n, float(fill_value), dtype=np.float64)
        if n == 0 or self.origins.shape[0] == 0:
            return vals
        owner = np.full(n, -1, dtype=np.int32)
        lo = self.origins
        hi = self.origins_hi
        chunk = 4096
        for s0 in range(0, n, chunk):
            c = coords[s0 : s0 + chunk, None, :]
            hit = np.all((c >= lo[None, :, :]) & (c < hi[None, :, :]), axis=2)
            # Last-writer-wins: highest shard index covering voxel `c`.
            has = np.any(hit, axis=1)
            if np.any(has):
                idx_max = hit.shape[1] - 1 - np.argmax(hit[has, ::-1], axis=1)
                ow_sub = owner[s0 : s0 + chunk]
                ow_sub[has] = idx_max.astype(np.int32)
        valid = np.flatnonzero(owner >= 0)
        if valid.size == 0:
            return vals
        ow_v = owner[valid]
        for idx_v in np.unique(ow_v):
            sel = valid[ow_v == idx_v]
            oz, oy, ox = int(lo[idx_v, 0]), int(lo[idx_v, 1]), int(lo[idx_v, 2])
            shard = self._get_shard(int(idx_v))
            vals[sel] = shard[coords[sel, 0] - oz, coords[sel, 1] - oy, coords[sel, 2] - ox].astype(np.float64)
        return vals

    def sample_points_trilinear(self, pts_zyx: np.ndarray, *, fill_value: float = 0.0) -> np.ndarray:
        pts = np.asarray(pts_zyx, dtype=np.float64)
        out_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 3)
        n = int(flat.shape[0])
        if n == 0 or self.origins.shape[0] == 0:
            return np.full(out_shape, float(fill_value), dtype=np.float32)
        i0 = np.floor(flat).astype(np.int64)
        f = flat - i0.astype(np.float64)
        wz_pair = (1.0 - f[:, 0], f[:, 0])
        wy_pair = (1.0 - f[:, 1], f[:, 1])
        wx_pair = (1.0 - f[:, 2], f[:, 2])
        fv = float(fill_value)
        acc = np.zeros(n, dtype=np.float64)
        c = np.empty((n, 3), dtype=np.int64)
        for dz in (0, 1):
            c[:, 0] = i0[:, 0] + dz
            wz = wz_pair[dz]
            for dy in (0, 1):
                c[:, 1] = i0[:, 1] + dy
                wzy = wz * wy_pair[dy]
                for dx in (0, 1):
                    c[:, 2] = i0[:, 2] + dx
                    w = wzy * wx_pair[dx]
                    acc += w * self._sample_int_coords(c, fv)
        return acc.reshape(out_shape).astype(np.float32)


def _load_band_context(spec: Mapping[str, Any]) -> dict[str, Any]:
    band_id = str(spec["band_id"])
    voxel_um = float(spec["voxel_um"])
    exact_dir = REPLAY_DIR / str(spec["exact_shards"])
    archive_npz = REPLAY_DIR / str(spec["archive_npz"])
    p1 = json.loads((exact_dir / "_pass1_complete.json").read_text(encoding="utf-8"))
    valid_origins = [tuple(int(v) for v in o) for o in p1["valid_origins"]]
    obs_vol = _LazyBoxObservedVolume(valid_origins, side=256)
    ct_vol = _LazyShardCTVolume(exact_dir, valid_origins, side=256, max_cached=8)
    _, tissue_tau = pilot_mod._estimate_band_air_reference(exact_dir, len(valid_origins))
    org_arr = np.asarray(valid_origins, dtype=np.int64)
    band_org_min = np.min(org_arr, axis=0).astype(np.float64) - 8.0
    band_org_max = np.max(org_arr, axis=0).astype(np.float64) + 264.0
    band_shape = tuple(int(x) for x in (band_org_max - band_org_min))

    # Pass 1: read ONLY `obs_mid_2d` & `p_champ_2d` for frozen 36 proposal selection (~350 MB peak).
    sel_cache: dict[int, dict[str, np.ndarray]] = {}
    with np.load(archive_npz, allow_pickle=False) as arc:
        wids = sorted({int(k[1:3]) for k in arc.files if k.endswith("_pts_zyx")})
        for wid in wids:
            pfx = f"w{wid:02d}_"
            obs2 = np.asarray(arc[pfx + "obs_mid_2d"], dtype=np.uint8) > 0
            pr2 = np.asarray(arc[pfx + "p_champ_2d"], dtype=np.float32)
            sel_cache[wid] = {"obs2": obs2, "pr2": pr2}
    selected_props = t1_101._select_frozen_36_props(sel_cache, band_id, voxel_um, float(tissue_tau))
    prop_by_id = {
        str(p["component_id"]): {
            "wrap_id": int(p["wrap_id"]),
            "center_uv": (int(p["center_uv"][0]), int(p["center_uv"][1])),
        }
        for p in selected_props
    }
    del sel_cache, selected_props
    gc.collect()

    # Pass 2: build decimated `[::4, ::4]` KD-trees & lightweight grid arrays (no full-res retention).
    wrap_mid4_trees: dict[int, Tuple[cKDTree, np.ndarray, np.ndarray, np.ndarray]] = {}
    wrap_dec4: dict[int, dict[str, Any]] = {}
    with np.load(archive_npz, allow_pickle=False) as arc:
        for wid in wids:
            pfx = f"w{wid:02d}_"
            pts = arc[pfx + "pts_zyx"]
            nrm = arc[pfx + "nrm_2tan_zyx"]
            dmid = arc[pfx + "delta_mid_vx"]
            obs2 = np.asarray(arc[pfx + "obs_mid_2d"], dtype=np.uint8) > 0
            full_shape = (int(obs2.shape[0]), int(obs2.shape[1]))
            pts4 = pts[::4, ::4].astype(np.float64)
            nrm4 = nrm[::4, ::4].astype(np.float64)
            dmid4 = dmid[::4, ::4].astype(np.float64)
            obs4 = obs2[::4, ::4] & np.all(np.isfinite(pts4), axis=-1)
            nrm4_u, ok4 = pilot_mod._normalize_normals_f64(nrm4, obs4, dmid4)
            m4_grid = np.where(ok4[..., None], pts4 + np.where(ok4, dmid4, 0.0)[..., None] * nrm4_u, np.nan)
            wrap_dec4[wid] = {
                "full_shape": full_shape,
                "m4_grid": m4_grid.astype(np.float32),
                "nu4_grid": nrm4_u.astype(np.float32),
                "ok4_grid": ok4,
            }
            us4, vs4 = np.where(ok4)
            if us4.size > 0:
                m4_pts = m4_grid[us4, vs4]
                wrap_mid4_trees[wid] = (cKDTree(m4_pts), us4 * 4, vs4 * 4, m4_pts)
    gc.collect()

    # Pass 3: bounded LRU cache (`maxsize=3`) of full-res `(mg, nu, nok)` wraps (~<= 450 MB RAM).
    mid_lru: OrderedDict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()

    def get_mid_nrm(wid_k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        wk = int(wid_k)
        cached = mid_lru.get(wk)
        if cached is not None:
            mid_lru.move_to_end(wk)
            return cached
        pfx = f"w{wk:02d}_"
        with np.load(archive_npz, allow_pickle=False) as arc:
            pf = np.asarray(arc[pfx + "pts_zyx"], dtype=np.float64)
            nf = np.asarray(arc[pfx + "nrm_2tan_zyx"], dtype=np.float64)
            df = np.asarray(arc[pfx + "delta_mid_vx"], dtype=np.float64)
            obs2 = np.asarray(arc[pfx + "obs_mid_2d"], dtype=np.uint8) > 0
        ok_in = obs2 & np.all(np.isfinite(pf), axis=-1)
        nu, nok = pilot_mod._normalize_normals_f64(nf, ok_in, df)
        mg = np.where(nok[..., None], pf + np.where(nok, df, 0.0)[..., None] * nu, np.nan)
        del pf, nf, df, obs2, ok_in
        mid_lru[wk] = (mg, nu, nok)
        while len(mid_lru) > 3:
            mid_lru.popitem(last=False)
            gc.collect()
        return mid_lru[wk]

    return {
        "band_id": band_id,
        "voxel_um": voxel_um,
        "ct_vol": ct_vol,
        "obs_vol": obs_vol,
        "tissue_tau": float(tissue_tau),
        "band_org_min": band_org_min,
        "band_shape": band_shape,
        "prop_by_id": prop_by_id,
        "wrap_mid4_trees": wrap_mid4_trees,
        "wrap_dec4": wrap_dec4,
        "get_mid_nrm": get_mid_nrm,
    }


def _eval_patch_policy_on_realct_pair(
    bctx: Mapping[str, Any],
    wid_a: int,
    wid_b: int,
    side_sign: float,
    cy: int,
    cx: int,
    offsets_vx: Sequence[float],
    *,
    require_clearance: bool,
    min_stations: int,
    flank_gap_px: int = GAP_MIN_PX,
    flank_size_px: int = FLANK_TILE_PX,
    target_rad_px: int = TARGET_HALF_PX,
) -> dict[str, Any]:
    """Evaluate geometry-only strict `0`-raw-ID-overlap support for target + external flanks on Real CT."""
    mg_a, nu_a, nok_a = bctx["get_mid_nrm"](wid_a)
    mg_b, nu_b, nok_b = bctx["get_mid_nrm"](wid_b)
    ha, wa = nok_a.shape
    obs_vol = bctx["obs_vol"]
    ct_vol = bctx["ct_vol"]
    tau = float(bctx["tissue_tau"])
    org_min = bctx["band_org_min"]
    b_shape = bctx["band_shape"]
    trees = bctx["wrap_mid4_trees"]
    tr_b, us4_b, vs4_b, m4_b = trees[wid_b]
    voxel_um = float(bctx["voxel_um"])
    max_search_vx = 350.0 / voxel_um

    def _raw_ids_for_points(pts_g: np.ndarray, nrm_u: np.ndarray, sgn: float, offs: Sequence[float]) -> np.ndarray:
        """Per-point trilinear voxel IDs across `offs` -> shape `(N_pts, len(offs), 8)`."""
        n_p = pts_g.shape[0]
        if n_p == 0 or not offs:
            return np.empty((n_p, len(offs), 8), dtype=np.int64)
        out = []
        base = pts_g - org_min[None, :]
        for d in offs:
            ids = _batch_trilinear_corner_ids(base + (float(sgn) * float(d)) * nrm_u, b_shape)
            out.append(ids)
        return np.stack(out, axis=1)

    def _eval_one_window(y0: int, y1: int, x0: int, x1: int, *, is_disk: bool = False) -> dict[str, Any]:
        if y0 < 0 or y1 > ha or x0 < 0 or x1 > wa:
            return {"ok": False, "reason": "OOB", "surv_px": 0, "raw_ids_u": np.empty(0, dtype=np.int64), "clearance_med_vx": None}
        ok_win = nok_a[y0:y1, x0:x1].copy()
        if is_disk:
            yy, xx = np.indices((y1 - y0, x1 - x0), dtype=np.float64)
            ok_win &= np.hypot(yy - 0.5 * (y1 - y0 - 1), xx - 0.5 * (x1 - x0 - 1)) <= float(target_rad_px)
        ys_l, xs_l = np.nonzero(ok_win)
        if ys_l.size < MIN_PIXELS:
            return {"ok": False, "reason": "A_OBS_LT_MIN_PX", "surv_px": 0, "raw_ids_u": np.empty(0, dtype=np.int64), "clearance_med_vx": None}
        pts_a = mg_a[y0 + ys_l, x0 + xs_l]
        nrm_a = nu_a[y0 + ys_l, x0 + xs_l]

        # Check A shard coverage & tissue fraction at midplane
        ob_a = obs_vol.sample_points_trilinear(pts_a, fill_value=0.0) >= OBS_FULL_THR
        ct_a = ct_vol.sample_points_trilinear(pts_a, fill_value=0.0).astype(np.float32)
        a_tis = ob_a & (ct_a >= tau)
        if float(np.mean(ob_a)) < 0.90 or float(np.mean(a_tis)) < TISSUE_MIN:
            return {"ok": False, "reason": "A_TISSUE_OR_SHARD_LT75", "surv_px": 0, "raw_ids_u": np.empty(0, dtype=np.int64), "clearance_med_vx": None}

        # Project each A point to nearest point on neighbor wrap B (`side_sign` direction!)
        d_b, idx_b = tr_b.query(pts_a, k=1, distance_upper_bound=max_search_vx + 8.0)
        b_hit = np.isfinite(d_b) & (idx_b < m4_b.shape[0])
        if float(np.mean(b_hit)) < TISSUE_MIN:
            return {"ok": False, "reason": "B_OUT_OF_SEARCH", "surv_px": 0, "raw_ids_u": np.empty(0, dtype=np.int64), "clearance_med_vx": None}
        b_pts = m4_b[np.where(b_hit, idx_b, 0)]
        bu = us4_b[np.where(b_hit, idx_b, 0)]
        bv = vs4_b[np.where(b_hit, idx_b, 0)]
        b_nrm = nu_b[bu, bv]
        # Verify neighbor lies on the requested `side_sign` side and has consistent normal orientation
        same_side = np.sum((b_pts - pts_a) * nrm_a, axis=-1) * float(side_sign) > 0.0
        nrm_ok = np.abs(np.sum(nrm_a * b_nrm, axis=-1)) >= 0.70
        ob_b = obs_vol.sample_points_trilinear(b_pts, fill_value=0.0) >= OBS_FULL_THR
        ct_b = ct_vol.sample_points_trilinear(b_pts, fill_value=0.0).astype(np.float32)
        b_tis = b_hit & same_side & nrm_ok & ob_b & (ct_b >= tau)
        if float(np.mean(b_tis)) < TISSUE_MIN:
            return {"ok": False, "reason": "B_TISSUE_OR_SIDE_LT75", "surv_px": 0, "raw_ids_u": np.empty(0, dtype=np.int64), "clearance_med_vx": None}

        # Local neighbor clearance in voxels (distance to wrap B + any other wrap on either side).
        # `side_sign` points from sheet A TOWARD neighbor B, so stepping OUTWARD away from the
        # `(A, B)` pair uses `-side_sign` on A and `(+side_sign if n_a . n_b >= 0 else -side_sign)` on B.
        out_sgn_a = -float(side_sign)
        pair_sep_vx = np.where(b_hit, d_b, 0.0)
        cap_a = sup.compute_local_neighbor_wrap_clearance_vx(
            pts_a, nrm_a, out_sgn_a, wid_a, trees, max_probe_vx=3.75, margin_vx=1.0
        )
        b_out_sign = np.where(np.sum(nrm_a * b_nrm, axis=-1) >= 0.0, float(side_sign), -float(side_sign))
        cap_b_pos = sup.compute_local_neighbor_wrap_clearance_vx(
            b_pts, b_nrm * b_out_sign[:, None], +1.0, wid_b, trees, max_probe_vx=3.75, margin_vx=1.0
        )
        cap_both = np.minimum(cap_a, cap_b_pos)
        clr_med_vx = float(np.median(pair_sep_vx[b_tis]))

        # Select active stations clearing local neighbor wrap (if `require_clearance`).
        if require_clearance:
            n_avail = np.array([int(np.sum(np.asarray(offsets_vx) <= c + 1e-9)) for c in cap_both], dtype=np.int64)
            px_clr_ok = n_avail >= int(min_stations)
            cand_px = a_tis & b_tis & px_clr_ok
        else:
            cand_px = a_tis & b_tis
        if int(np.count_nonzero(cand_px)) < MIN_PIXELS:
            return {
                "ok": False,
                "reason": "CLEARANCE_LT_MIN_PX" if require_clearance else "VALID_LT_MIN_PX",
                "surv_px": int(np.count_nonzero(cand_px)),
                "raw_ids_u": np.empty(0, dtype=np.int64),
                "clearance_med_vx": round(clr_med_vx, 3),
                "cap_med_vx": round(float(np.median(cap_both[b_tis])), 3),
            }

        # Exact raw trilinear voxel-ID exclusion between A and B across ALL offsets in `offsets_vx`
        # (and padded by local search halo on B via 4-px decimated grid neighbor neighborhood).
        ids_a = _raw_ids_for_points(pts_a[cand_px], nrm_a[cand_px], out_sgn_a, offsets_vx)
        # Include B's neighbor support points within search halo around matched B indices
        bu_c, bv_c = bu[cand_px], bv[cand_px]
        hb_s, wb_s = nok_b.shape
        bu_lo, bu_hi = max(0, int(bu_c.min()) - SEARCH_HALO_PX), min(hb_s, int(bu_c.max()) + SEARCH_HALO_PX + 1)
        bv_lo, bv_hi = max(0, int(bv_c.min()) - SEARCH_HALO_PX), min(wb_s, int(bv_c.max()) + SEARCH_HALO_PX + 1)
        ok_b_box = nok_b[bu_lo:bu_hi, bv_lo:bv_hi]
        pts_b_box = mg_b[bu_lo:bu_hi, bv_lo:bv_hi][ok_b_box]
        nrm_b_box = nu_b[bu_lo:bu_hi, bv_lo:bv_hi][ok_b_box]
        # Consistent B outward sign using median orientation of matched pairs
        med_out_sgn_b = (
            float(side_sign)
            if float(np.median(np.sum(nrm_a[cand_px] * b_nrm[cand_px], axis=-1))) >= 0.0
            else -float(side_sign)
        )
        ids_b_box = _raw_ids_for_points(pts_b_box, nrm_b_box, med_out_sgn_b, offsets_vx)
        b_u = np.unique(ids_b_box[ids_b_box >= 0])
        bad_a = np.isin(ids_a, b_u).any(axis=(1, 2))
        surv_n = int(np.sum(~bad_a))
        a_clean_u = np.unique(ids_a[~bad_a][ids_a[~bad_a] >= 0]) if surv_n > 0 else np.empty(0, dtype=np.int64)
        if surv_n < MIN_PIXELS:
            return {
                "ok": False,
                "reason": "SHARED_VOXEL_EXCLUSION_LT_MIN_PX",
                "surv_px": surv_n,
                "raw_ids_u": np.empty(0, dtype=np.int64),
                "clearance_med_vx": round(clr_med_vx, 3),
                "cap_med_vx": round(float(np.median(cap_both[b_tis])), 3),
            }
        # Union of surviving A and B raw IDs for disjointness check against other windows
        union_u = np.union1d(a_clean_u, b_u)
        return {
            "ok": True,
            "reason": None,
            "surv_px": surv_n,
            "raw_ids_u": union_u,
            "a_clean_u": a_clean_u,
            "b_u": b_u,
            "clearance_med_vx": round(clr_med_vx, 3),
            "cap_med_vx": round(float(np.median(cap_both[b_tis])), 3),
        }

    # Evaluate target window centered at `(cy, cx)`
    tgt = _eval_one_window(cy - target_rad_px, cy + target_rad_px + 1, cx - target_rad_px, cx + target_rad_px + 1, is_disk=True)
    if not tgt["ok"]:
        return {
            "ok_1flank": False,
            "ok_2flank": False,
            "first_loss": f"target:{tgt['reason']}",
            "target_surv_px": tgt["surv_px"],
            "n_valid_flanks": 0,
            "clearance_med_vx": tgt["clearance_med_vx"],
        }

    # Try Left and Right external flanks at increasing gap steps (`24`, `48`, `96`, `160`, `256` px)
    # picking the closest non-overlapping valid flank per side (strictly disjoint from `tgt["raw_ids_u"]`).
    flank_ok_sides = 0
    flank_surv_list: list[int] = []
    flank_fail_reasons: list[str] = []
    tgt_ids = tgt["raw_ids_u"]
    half_f = flank_size_px // 2
    for dir_x in (-1, +1):
        found = False
        last_r = "OOB"
        for gap_px in (flank_gap_px, 48, 96, 160, 256):
            if dir_x < 0:
                x1 = cx - target_rad_px - gap_px
                x0 = x1 - flank_size_px
            else:
                x0 = cx + target_rad_px + gap_px
                x1 = x0 + flank_size_px
            fl = _eval_one_window(cy - half_f, cy + half_f, x0, x1, is_disk=False)
            if not fl["ok"]:
                last_r = str(fl["reason"])
                continue
            ov_ft = int(np.intersect1d(fl["raw_ids_u"], tgt_ids, assume_unique=True).size)
            if ov_ft == 0:
                found = True
                flank_ok_sides += 1
                flank_surv_list.append(int(fl["surv_px"]))
                break
            last_r = "FLANK_TARGET_RAW_OVERLAP"
        if not found:
            flank_fail_reasons.append(last_r)

    return {
        "ok_1flank": bool(flank_ok_sides >= 1),
        "ok_2flank": bool(flank_ok_sides >= 2),
        "first_loss": None if flank_ok_sides >= 1 else f"flank:{flank_fail_reasons[0] if flank_fail_reasons else 'NONE'}",
        "target_surv_px": int(tgt["surv_px"]),
        "n_valid_flanks": flank_ok_sides,
        "flank_surv_px": flank_surv_list,
        "clearance_med_vx": tgt["clearance_med_vx"],
    }


def _select_independent_embargoed_public_sites(
    bctx: Mapping[str, Any],
    hist_centers_by_wrap: Mapping[int, list[Tuple[int, int]]],
    *,
    target_sites: int = 24,
    embargo_px: int = 256,
) -> list[dict[str, Any]]:
    """Deterministically sample >=24 spatially embargoed public wrap-pair sites (geometry-only!)."""
    trees = bctx["wrap_mid4_trees"]
    wids = sorted(trees.keys())
    voxel_um = float(bctx["voxel_um"])
    max_search_vx = 350.0 / voxel_um
    chosen: list[dict[str, Any]] = []
    chosen_by_wrap: dict[int, list[Tuple[int, int]]] = {w: list(hist_centers_by_wrap.get(w, [])) for w in wids}

    for wid_a in wids:
        if len(chosen) >= target_sites:
            break
        d4 = bctx["wrap_dec4"][wid_a]
        ha, wa = d4["full_shape"]
        m4_grid = d4["m4_grid"]
        nu4_grid = d4["nu4_grid"]
        ok4_grid = d4["ok4_grid"]
        # Deterministic grid stride of 128 px with 64 px edge margin (all multiples of 4!).
        for cy in range(64, ha - 64, 128):
            if len(chosen) >= target_sites:
                break
            for cx in range(64, wa - 64, 128):
                if len(chosen) >= target_sites:
                    break
                cy4, cx4 = cy // 4, cx // 4
                if not bool(ok4_grid[cy4, cx4]):
                    continue
                # Enforce >= 256 px spatial embargo from historical components and previously chosen sites
                too_close = False
                for hy, hx in chosen_by_wrap[wid_a]:
                    if math.hypot(float(cy - hy), float(cx - hx)) < float(embargo_px):
                        too_close = True
                        break
                if too_close:
                    continue
                # Find nearest other wrap along either normal side (`+1` or `-1`)
                pt_a = np.asarray(m4_grid[cy4, cx4], dtype=np.float64)
                n_a = np.asarray(nu4_grid[cy4, cx4], dtype=np.float64)
                best_nb, best_d, best_sgn = None, float("inf"), 1.0
                for wid_b in wids:
                    if wid_b == wid_a:
                        continue
                    tr_b, _, _, m4_b = trees[wid_b]
                    d_b, idx_b = tr_b.query(pt_a, k=1, distance_upper_bound=max_search_vx)
                    if np.isfinite(d_b) and float(d_b) < best_d and float(d_b) >= 1.5:
                        dot = float(np.dot(m4_b[idx_b] - pt_a, n_a))
                        if abs(dot) > 0.5:
                            best_nb, best_d, best_sgn = wid_b, float(d_b), (1.0 if dot > 0.0 else -1.0)
                if best_nb is None:
                    continue
                chosen.append({
                    "site_idx": len(chosen),
                    "wid_a": int(wid_a),
                    "wid_b": int(best_nb),
                    "side_sign": float(best_sgn),
                    "cy": int(cy),
                    "cx": int(cx),
                    "mid_sep_vx": round(best_d, 3),
                    "mid_sep_um": round(best_d * voxel_um, 2),
                })
                chosen_by_wrap[wid_a].append((cy, cx))
    return chosen


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "v2", "band0", "band1", "merge"), default="all")
    args = parser.parse_args()
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "v2"):
        print("[gate0] 1/3 Running deterministic 40-layout V2 capacity audit...", flush=True)
        v2_cap = sup.audit_v2_external_flank_and_target_capacity()
        (tmp_dir / "v2.json").write_text(json.dumps(v2_cap, allow_nan=False) + "\n", encoding="utf-8")
        print("[gate0] V2 summary:", json.dumps(v2_cap["summary"]), flush=True)
        if args.stage == "v2":
            return

    def _run_band(band_idx: int) -> dict[str, Any]:
        spec = pilot_mod.BAND_SPECS[band_idx]
        band_id = str(spec["band_id"])
        policies = (
            ("M1_midplane_per_px", (0.0,), False, 1),
            ("M2_outward_cleared_ge2", (0.75, 1.75, 2.75, 3.75), True, 2),
            ("M3_far_outward_cleared_ge2", (1.75, 2.75, 3.75), True, 2),
        )
        r108_data = json.loads(R10_8_REALCT_JSON.read_text(encoding="utf-8"))
        r108_records = r108_data.get("records_50", r108_data.get("records", []))
        hist_policy_agg: dict[str, dict[str, Any]] = {
            name: {"n": 0, "ok_1flank": 0, "ok_2flank": 0, "first_loss": Counter(), "clearances_vx": []}
            for name, *_ in policies
        }
        indep_policy_agg: dict[str, dict[str, Any]] = {
            name: {"n": 0, "ok_1flank": 0, "ok_2flank": 0, "first_loss": Counter(), "clearances_vx": []}
            for name, *_ in policies
        }
        bctx = _load_band_context(spec)
        prop_by_id = bctx["prop_by_id"]
        band_r108 = [r for r in r108_records if str(r.get("band_id", "")) == band_id]
        hist_centers: dict[int, list[Tuple[int, int]]] = {}
        clr_um_list: list[float] = []
        hist_resolved = 0
        hist_sign_flips = 0
        max_search_vx = 350.0 / float(bctx["voxel_um"])

        for rec in band_r108:
            cid = str(rec["component_id"])
            side = str(rec["side"])
            if cid not in prop_by_id:
                continue
            p_item = prop_by_id[cid]
            wid_a = int(p_item["wrap_id"])
            cy, cx = int(p_item["center_uv"][0]), int(p_item["center_uv"][1])
            hist_centers.setdefault(wid_a, []).append((cy, cx))
            nb_tid = rec.get("neighbor_track_id")
            if nb_tid is not None:
                wid_b = int(str(nb_tid).split("_")[1])
            else:
                nb_key = "minus_neighbor_wrap_id" if side == "minus_side" else "plus_neighbor_wrap_id"
                wid_b = rec.get(nb_key)
                if wid_b is None:
                    nb_info = rec.get("neighbor_wrap_id", rec.get("best_neighbor_wrap_id"))
                    wid_b = int(nb_info) if nb_info is not None else None
            if wid_b is None or int(wid_b) not in bctx["wrap_mid4_trees"]:
                for p_name, *_ in policies:
                    hist_policy_agg[p_name]["n"] += 1
                    hist_policy_agg[p_name]["first_loss"]["NO_NEIGHBOR_WRAP"] += 1
                continue
            hist_resolved += 1
            sgn = -1.0 if side == "minus_side" else 1.0
            mg_a, nu_a, nok_a = bctx["get_mid_nrm"](wid_a)
            if 0 <= cy < nok_a.shape[0] and 0 <= cx < nok_a.shape[1] and bool(nok_a[cy, cx]):
                tr_b, _, _, m4_b = bctx["wrap_mid4_trees"][int(wid_b)]
                d_b, idx_b = tr_b.query(mg_a[cy, cx], k=1, distance_upper_bound=max_search_vx + 20.0)
                if np.isfinite(d_b) and idx_b < m4_b.shape[0]:
                    if float(np.dot(m4_b[idx_b] - mg_a[cy, cx], sgn * nu_a[cy, cx])) < 0.0:
                        sgn = -sgn
                        hist_sign_flips += 1
            for p_name, offs, req_clr, min_st in policies:
                ev = _eval_patch_policy_on_realct_pair(
                    bctx, wid_a, int(wid_b), sgn, cy, cx, offs,
                    require_clearance=req_clr, min_stations=min_st,
                )
                agg = hist_policy_agg[p_name]
                agg["n"] += 1
                agg["ok_1flank"] += int(ev["ok_1flank"])
                agg["ok_2flank"] += int(ev["ok_2flank"])
                if ev["first_loss"] is not None:
                    agg["first_loss"][ev["first_loss"]] += 1
                if ev["clearance_med_vx"] is not None:
                    agg["clearances_vx"].append(float(ev["clearance_med_vx"]))
                    if p_name == "M1_midplane_per_px":
                        clr_um_list.append(float(ev["clearance_med_vx"]) * float(bctx["voxel_um"]))

        indep_sites = _select_independent_embargoed_public_sites(bctx, hist_centers, target_sites=24, embargo_px=256)
        print(f"  {band_id}: hist_passes={len(band_r108)} resolved={hist_resolved} sign_flips={hist_sign_flips} indep_sites={len(indep_sites)}", flush=True)
        for st in indep_sites:
            for p_name, offs, req_clr, min_st in policies:
                ev = _eval_patch_policy_on_realct_pair(
                    bctx, st["wid_a"], st["wid_b"], st["side_sign"], st["cy"], st["cx"], offs,
                    require_clearance=req_clr, min_stations=min_st,
                )
                agg = indep_policy_agg[p_name]
                agg["n"] += 1
                agg["ok_1flank"] += int(ev["ok_1flank"])
                agg["ok_2flank"] += int(ev["ok_2flank"])
                if ev["first_loss"] is not None:
                    agg["first_loss"][ev["first_loss"]] += 1
                if ev["clearance_med_vx"] is not None:
                    agg["clearances_vx"].append(float(ev["clearance_med_vx"]))

        def _ser_agg(a: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "n": int(a["n"]),
                "ok_1flank": int(a["ok_1flank"]),
                "ok_2flank": int(a["ok_2flank"]),
                "first_loss": dict(a["first_loss"]),
                "clearances_vx": list(a["clearances_vx"]),
            }

        return {
            "band_id": band_id,
            "hist_resolved": hist_resolved,
            "hist_sign_flips": hist_sign_flips,
            "indep_count": len(indep_sites),
            "hist_policy_agg": {k: _ser_agg(v) for k, v in hist_policy_agg.items()},
            "indep_policy_agg": {k: _ser_agg(v) for k, v in indep_policy_agg.items()},
            "clearances_um": clr_um_list,
        }

    if args.stage in ("band0", "band1"):
        bi = 0 if args.stage == "band0" else 1
        print(f"[gate0] Running isolated subprocess for band {bi}...", flush=True)
        part = _run_band(bi)
        (tmp_dir / f"band{bi}.json").write_text(json.dumps(part, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[gate0] Saved band{bi}.json ({part['band_id']})", flush=True)
        return

    if args.stage == "all":
        b0 = _run_band(0)
        (tmp_dir / "band0.json").write_text(json.dumps(b0, allow_nan=False) + "\n", encoding="utf-8")
        gc.collect()
        b1 = _run_band(1)
        (tmp_dir / "band1.json").write_text(json.dumps(b1, allow_nan=False) + "\n", encoding="utf-8")

    # Merge stage
    v2_cap = json.loads((tmp_dir / "v2.json").read_text(encoding="utf-8"))
    parts = [
        json.loads((tmp_dir / "band0.json").read_text(encoding="utf-8")),
        json.loads((tmp_dir / "band1.json").read_text(encoding="utf-8")),
    ]
    hist_1010 = json.loads(HIST_R10_10_JSON.read_text(encoding="utf-8"))
    m0_hist = hist_1010["context_feasibility_50_passes"]["ALL_50"]
    assert m0_hist["n_passes"] == 50 and m0_hist["dst_prop_both_passed"] == 0

    policies = ("M1_midplane_per_px", "M2_outward_cleared_ge2", "M3_far_outward_cleared_ge2")
    hist_policy_agg: dict[str, dict[str, Any]] = {
        name: {"n": 0, "ok_1flank": 0, "ok_2flank": 0, "first_loss": Counter(), "clearances_vx": []}
        for name in policies
    }
    indep_policy_agg: dict[str, dict[str, Any]] = {
        name: {"n": 0, "ok_1flank": 0, "ok_2flank": 0, "first_loss": Counter(), "clearances_vx": []}
        for name in policies
    }
    indep_site_counts: dict[str, int] = {}
    band_clearances_um: dict[str, list[float]] = {}
    hist_resolved_counts: dict[str, int] = {}
    hist_sign_flips_counts: dict[str, int] = {}
    for pt in parts:
        bid = str(pt["band_id"])
        indep_site_counts[bid] = int(pt["indep_count"])
        band_clearances_um[bid] = list(pt["clearances_um"])
        hist_resolved_counts[bid] = int(pt.get("hist_resolved", 0))
        hist_sign_flips_counts[bid] = int(pt.get("hist_sign_flips", 0))
        for pn in policies:
            for dst_d, src_d in ((hist_policy_agg[pn], pt["hist_policy_agg"][pn]), (indep_policy_agg[pn], pt["indep_policy_agg"][pn])):
                dst_d["n"] += int(src_d["n"])
                dst_d["ok_1flank"] += int(src_d["ok_1flank"])
                dst_d["ok_2flank"] += int(src_d["ok_2flank"])
                dst_d["first_loss"].update(src_d["first_loss"])
                dst_d["clearances_vx"].extend(src_d["clearances_vx"])
    # Clean temporary _parts folder once merged
    for pf in tmp_dir.iterdir():
        pf.unlink()
    tmp_dir.rmdir()

    def _fin_agg(d: Mapping[str, Any]) -> dict[str, Any]:
        n = int(d["n"])
        clrs = d["clearances_vx"]
        return {
            "n_evaluated": n,
            "ok_1flank": int(d["ok_1flank"]),
            "ok_1flank_frac": round(float(d["ok_1flank"]) / max(n, 1), 4),
            "ok_2flank": int(d["ok_2flank"]),
            "ok_2flank_frac": round(float(d["ok_2flank"]) / max(n, 1), 4),
            "median_clearance_vx": round(float(np.median(clrs)), 3) if clrs else None,
            "first_loss_hist": dict(sorted(d["first_loss"].items())),
        }

    results = {
        "scope": "Gate 0 geometry-only feasibility (0.00 CU, zero synthetic draws, zero validation roots, strictly coordinate-free).",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "v2_deterministic_40_layouts": v2_cap["summary"],
        "realct_m0_historical_reproduction": m0_hist,
        "realct_historical_resolved_counts": hist_resolved_counts,
        "realct_historical_sign_flips": hist_sign_flips_counts,
        "realct_historical_passes_policies": {k: _fin_agg(v) for k, v in hist_policy_agg.items()},
        "realct_independent_embargoed_sites_count": indep_site_counts,
        "realct_independent_embargoed_policies": {k: _fin_agg(v) for k, v in indep_policy_agg.items()},
        "realct_band_median_clearance_um": {
            bid: (round(float(np.median(vs)), 2) if vs else None) for bid, vs in band_clearances_um.items()
        },
    }

    res_path = OUT_DIR / "gate0_feasibility_results.json"
    res_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Build concise Markdown summary (zero bare `$`!)
    ada = v2_cap["summary"]["ada_note021_reproduction"]
    ext = v2_cap["summary"]["external_flank_zero_raw_overlap"]
    md = [
        "# Round `10.12` Gate 0 — External-Flank & Bounded-Footprint Feasibility Summary (`0.00 CU`)",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Elapsed:** `{results['elapsed_sec']} s` · **Synthetic volume draws:** `0` · **Colab CU:** `0.00`",
        "- **Reserved roots:** `1069600|10696124`, `1069700|10697006`, `1070000`, `1080000` strictly **UNTOUCHED**.",
        "",
        "## 1. Deterministic V2 Layout Audit (`40` Layouts = `24` Non-Parallel + `16` Parallel)",
        "",
        f"- **Exact Ada Note `021` reproduction:** `{ada['two_window_nonparallel_fail']}/{ada['two_window_nonparallel_total']}` non-parallel two-window failures (`{ada['two_window_9p362_nonparallel_pass']}/12` pass at `9.362 um`); single-window `d=0` padded survival `{ada['single_window_d0_nonparallel_min']}–{ada['single_window_d0_nonparallel_max']}` px (`{ada['single_window_d0_nonparallel_ok']}/24 >= 100`).",
        "",
        "| Policy (`0` Raw Overlap: Flank / Target / Proposal / A∩B) | All `40` (`>=1` flank) | All `40` (`2` flanks) | Non-Par `24` (`>=1` flank) | Non-Par `24` (`2` flanks) | Non-Par Target px | Non-Par Flank px |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pk, pv in ext.items():
        md.append(
            f"| `{pk}` | `{pv['all40_1flank_ok']}/40` | `{pv['all40_2flank_ok']}/40` | "
            f"`{pv['nonpar24_1flank_ok']}/24` | `{pv['nonpar24_2flank_ok']}/24` | "
            f"`{pv['nonpar24_tgt_surv_range'][0]}–{pv['nonpar24_tgt_surv_range'][1]}` | "
            f"`{pv['nonpar24_flank_surv_range'][0]}–{pv['nonpar24_flank_surv_range'][1]}` |"
        )
    md += [
        "",
        "## 2. Real-CT Geometry-Only Flank & Target Policies (`PHerc0800_B04` + `PHerc0813_B02`)",
        "",
        f"- **Historical `M0` blanket midplane rule (Round `10.10`):** `{m0_hist['dst_prop_both_passed']}/{m0_hist['n_passes']}` (`{m0_hist['source_prop_both']}` source two-sided -> `26` `ov_ab > 0`, `4` `dst_tissue < 75%`, `20` `no_two_sided_prop_flanks`).",
        f"- **Independent embargoed public sites (`>= 256 px` separation):** `{indep_site_counts}`",
        "",
        "### Historical Passes",
        "| Policy | Evaluated | `>= 1` Flank + Target | `2` Flanks + Target | Median Clearance (vx) | Top Failure Reasons |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for pn, pv in results["realct_historical_passes_policies"].items():
        top_r = ", ".join(f"{k}:{v}" for k, v in list(pv["first_loss_hist"].items())[:3]) or "none"
        md.append(f"| `{pn}` | `{pv['n_evaluated']}` | `{pv['ok_1flank']}` (`{pv['ok_1flank_frac']}`) | `{pv['ok_2flank']}` (`{pv['ok_2flank_frac']}`) | `{pv['median_clearance_vx']}` | `{top_r}` |")
    md += [
        "",
        "### Independent Spatially-Embargoed Public Sites",
        "| Policy | Evaluated | `>= 1` Flank + Target | `2` Flanks + Target | Median Clearance (vx) | Top Failure Reasons |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for pn, pv in results["realct_independent_embargoed_policies"].items():
        top_r = ", ".join(f"{k}:{v}" for k, v in list(pv["first_loss_hist"].items())[:3]) or "none"
        md.append(f"| `{pn}` | `{pv['n_evaluated']}` | `{pv['ok_1flank']}` (`{pv['ok_1flank_frac']}`) | `{pv['ok_2flank']}` (`{pv['ok_2flank_frac']}`) | `{pv['median_clearance_vx']}` | `{top_r}` |")

    md_path = OUT_DIR / "GATE0_FEASIBILITY_SUMMARY.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cost_cu": 0.0,
        "synthetic_draws": 0,
        "files_sha256": {
            "GATE0_FEASIBILITY_SUMMARY.md": _sha256(md_path),
            "gate0_feasibility_results.json": _sha256(res_path),
        },
    }
    (OUT_DIR / "gate0_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    assert_round10_10_dir_coordinate_free(OUT_DIR)
    print(f"[gate0] DONE in {results['elapsed_sec']}s. Coordinate-free check PASSED.", flush=True)


if __name__ == "__main__":
    main()
