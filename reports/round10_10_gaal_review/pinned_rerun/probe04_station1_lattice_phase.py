"""Probe 04 - is the curved "pinch" Station-1 `lost_var_or_sdr` drop a pinch effect or a lattice-phase effect?

OBSERVATION FROM COMMITTED ROWS (no simulation): in the curved battery every `exp1010` row at pitch
`9.362` exits `ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS` (48/48, including the non-pinch, non-folded
`blockC_separated_UNREL` cell, 8/8) and no row at pitch `8.640` does (0/16).  Geometry and pitch are
perfectly confounded there: every pinch cell is at `9.362`, every decided cell at `8.640`.

HYPOTHESIS: what differs is where the chart samples fall on the voxel lattice.  The curved builder uses
`Nx = ceil(1520 / pitch)` voxels and a chart of `round(1360 / pitch) + 1` samples centred on the volume:
  pitch 8.640 -> Nx = 176, chart samples ON voxel centres            (decides)
  pitch 9.362 -> Nx = 163, chart samples HALF-WAY between voxels     (48/48 landmark loss)
The flat battery (`N = 136`, half-extent `480`) is on-lattice at BOTH pitches and shows no such loss.
At half-voxel phase, bilinear interpolation makes neighbouring chart samples share voxels, so white voxel
noise acquires a lateral lag-1 correlation of `0.5`.  `_estimate_defensible_3d_nuisances_v108`
(`round10_8_registration.py`, the `r_lat1 > 0.25` branch) reads that as intrinsic noise correlation and
divides the already stencil-calibrated `bg_var` by `1 - (4/3) r + (1/3) r^4 = 0.354`, i.e. inflates it
`2.8x`, while the noise actually present in the samples has FALLEN `4x`.  The Station-1 filter then drops
every window whose local variance is below `1.35 * bg_var`.

TEST: a flat, unfolded, unpinched two-layer world with the curved scene's own parameters (24 planes,
transition width `0.25` vx, separation `2.50` vx or the pinch bulk `2.40` vx, noise `0.40`, half-extent
`680 um`), evaluated with the untouched `exp1010` evaluator while ONLY the volume side parity is toggled
at each pitch.  Each case is evaluated twice:
  FROZEN          the committed pipeline, unmodified;
  COUNTERFACTUAL  identical, except the lateral-correlation inflation step is skipped.  This is an
                  in-process wrapper for DIAGNOSIS ONLY: no repository file is modified and it is not
                  offered as the repair.

Audit root `1069600`, namespace `10696006`; `1070000` is never instantiated.
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import numpy as np
from scipy import ndimage as ndi

import gaal_probe_common as G

RT = G.assert_governed_runtime()
CV, PROV = G.install_world_primitives()

import vesuvius_lab.round10_8_registration as R8  # noqa: E402
import vesuvius_lab.round10_10_registration as R10  # noqa: E402
from vesuvius_lab.round10_5_registration import trace_buffered_target_evaluation_voxels  # noqa: E402
from vesuvius_lab.round10_8_registration import make_unified_dense_ray_sampler, reobserve_surfaces_with_unified_ray_d0  # noqa: E402

NZ, Z_MID_VX, TRANS_W_VX, NOISE_STD, HALF_UM = 24, 11.5, 0.25, 0.40, 680.0
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped")
# (pitch, volume side): the curved builder's own side for that pitch, and the same side + 1 (opposite parity)
CONDITIONS = ((8.640, 176), (8.640, 177), (9.362, 163), (9.362, 164))
CASES = ((2.50, 0.0), (2.50, 34.0), (2.40, 0.0))  # (separation vx, designed residual um)
TRUE_SHIFT_UM = 18.0
_FROZEN_NUIS = R10._estimate_defensible_3d_nuisances_v108
_LAST_DIAG: dict[str, Any] = {}


def chart_lattice_distance(pitch: float, n_vol: int, half_um: float, radius_um: float = 95.0) -> float:
    """Median distance (in voxels, 0 = on a voxel centre, 0.5 = half-way) of chart samples in the target disk."""
    n_side = int(round(2.0 * half_um / pitch)) + 1
    u = np.linspace(-half_um, half_um, n_side)
    x_vx = 0.5 * (n_vol - 1) + u[np.abs(u) <= radius_um] / pitch
    return float(np.median(np.abs(x_vx - np.round(x_vx))))


def _stencil_calibrated_bg_without_lateral_inflation(vol_sampler, surface_src, surface_dst, fmask_src, fmask_dst, *, n_hat_out_src_xyz=None, n_hat_out_dst_xyz=None):
    """Replays `_estimate_defensible_3d_nuisances_v108` and returns its result with the `r_lat1` inflation undone."""
    res = _FROZEN_NUIS(vol_sampler, surface_src, surface_dst, fmask_src, fmask_dst, n_hat_out_src_xyz=n_hat_out_src_xyz, n_hat_out_dst_xyz=n_hat_out_dst_xyz)
    diag = _lateral_inflation_diagnostic(vol_sampler, surface_src, surface_dst, fmask_src, fmask_dst, n_hat_out_src_xyz, n_hat_out_dst_xyz)
    if (not res.get("valid", False)) or res.get("bg_source") != "outward_slab_normal_d2_stencil_calibrated" or diag["bg_var_stencil_calibrated"] is None:
        return res
    bv = float(diag["bg_var_stencil_calibrated"])
    return {**res, "bg_source": "outward_slab_normal_d2_stencil_calibrated_GAAL_COUNTERFACTUAL_NO_LATERAL_INFLATION", "bg_var": bv, "bg_std": float(math.sqrt(max(bv, 1e-12)))}


def _frozen_passthrough_with_diagnostic(vol_sampler, surface_src, surface_dst, fmask_src, fmask_dst, *, n_hat_out_src_xyz=None, n_hat_out_dst_xyz=None):
    """Returns the committed estimator's result UNCHANGED; only records the intermediates alongside."""
    res = _FROZEN_NUIS(vol_sampler, surface_src, surface_dst, fmask_src, fmask_dst, n_hat_out_src_xyz=n_hat_out_src_xyz, n_hat_out_dst_xyz=n_hat_out_dst_xyz)
    _lateral_inflation_diagnostic(vol_sampler, surface_src, surface_dst, fmask_src, fmask_dst, n_hat_out_src_xyz, n_hat_out_dst_xyz)
    return res


def _lateral_inflation_diagnostic(vol_sampler, surface_src, surface_dst, fmask_src, fmask_dst, n_src, n_dst) -> dict[str, Any]:
    """Same arithmetic as lines 1797-1842 of `round10_8_registration.py`, reporting each intermediate."""
    pitch = float(vol_sampler["pitch_um"])
    sample_fn = vol_sampler["sample_fn"]
    ms = np.asarray(fmask_src, dtype=bool) & surface_src.valid_mask & np.isfinite(surface_src.intensities)
    md = np.asarray(fmask_dst, dtype=bool) & surface_dst.valid_mask & np.isfinite(surface_dst.intensities)
    cal_vars, corrs = [], []
    for lbl, surf, mask, n_xyz in (("A", surface_src, ms, n_src), ("B", surface_dst, md, n_dst)):
        if n_xyz is None:
            continue
        n_u = np.asarray(n_xyz, dtype=np.float64)
        ok_n = mask & (np.linalg.norm(n_u, axis=-1) > 0.5)
        if int(np.count_nonzero(ok_n)) < 64:
            continue
        v0, o0, i0, w0 = sample_fn(lbl, surf.positions_um + (0.5 * pitch) * n_u, ok_n)
        v1, o1, i1, w1 = sample_fn(lbl, surf.positions_um + (1.5 * pitch) * n_u, ok_n)
        v2, o2, i2, w2 = sample_fn(lbl, surf.positions_um + (2.5 * pitch) * n_u, ok_n)
        ok3 = o0 & o1 & o2
        if int(np.count_nonzero(ok3)) < 64:
            continue
        d2 = (v0 - 2.0 * v1 + v2) / math.sqrt(6.0)
        v_raw = float(np.var(d2[ok3]))
        fac = R8._d2_exact_stencil_var_factor(i0, w0, i1, w1, i2, w2, ok3)
        if math.isfinite(v_raw) and fac > 1e-6:
            cal_vars.append(v_raw / fac)
        m_l1 = ok3[:, :-1] & ok3[:, 1:]
        if int(np.count_nonzero(m_l1)) >= 32 and v_raw > 1e-12:
            a0 = d2[:, :-1][m_l1] - float(np.mean(d2[:, :-1][m_l1]))
            a1 = d2[:, 1:][m_l1] - float(np.mean(d2[:, 1:][m_l1]))
            dn = math.sqrt(float(np.dot(a0, a0) * np.dot(a1, a1)))
            if dn > 1e-12:
                corrs.append(float(np.clip(np.dot(a0, a1) / dn, -0.5, 0.98)))
    if not cal_vars:
        return {"bg_var_stencil_calibrated": None, "r_lat1": None, "atten": None}
    bv = float(np.median(cal_vars))
    r1 = float(np.clip(np.median(corrs), 0.0, 0.95)) if corrs else None
    atten = None
    if r1 is not None and r1 > 0.25:
        atten = max(1.0 - (4.0 / 3.0) * r1 + (1.0 / 3.0) * (r1 ** 4), 0.08)
    out = {"bg_var_stencil_calibrated": bv, "r_lat1": r1, "atten": atten}
    _LAST_DIAG.clear()
    _LAST_DIAG.update(out)
    return out


def _evaluate(mode: str, vs, sa0, sb0, tgt, prop, sd, ma, mb) -> dict[str, Any]:
    R10._estimate_defensible_3d_nuisances_v108 = _frozen_passthrough_with_diagnostic if mode == "FROZEN" else _stencil_calibrated_bg_without_lateral_inflation
    try:
        return R10.evaluate_exp1010_physical_anchor_shadow(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=R10.FROZEN_N_NULL_10_10)
    finally:
        R10._estimate_defensible_3d_nuisances_v108 = _FROZEN_NUIS


def run_case(world: int, family: str, pitch: float, n_vol: int, sep_vx: float, residual_um: float) -> list[dict[str, Any]]:
    # identical entropy for the two parities of one (world, family, pitch): only the lattice phase changes
    rng = G.spawn_gaal_rngs(G.NS_PINCH, source_id=world, cell_id=FAMILIES.index(family) * 10 + (0 if pitch < 9.0 else 1))
    n_gen = 180  # one field, cropped centrally, so both parities see the same texture realisation
    a_full = CV._generate_2d_texture_field(rng["texture"], family, n_gen, n_gen, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)), contrast_scale=0.90)
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)])
    dv_uv = np.array([dv[1], dv[0]])
    b_full = ndi.shift(a_full, (TRUE_SHIFT_UM / pitch) * dv, order=3, mode="reflect")
    o = (n_gen - n_vol) // 2
    a, b = a_full[o:o + n_vol, o:o + n_vol], b_full[o:o + n_vol, o:o + n_vol]
    e = rng["noise_1"].normal(0.0, NOISE_STD, size=(NZ, n_gen, n_gen))[:, o:o + n_vol, o:o + n_vol]
    az = (1.0 / (1.0 + np.exp(-np.clip((np.arange(NZ) - Z_MID_VX) / TRANS_W_VX, -40.0, 40.0))))[:, None, None]
    vol = (1.0 - az) * a + az * b + e
    z_a, z_b = pitch * (Z_MID_VX - 0.5 * sep_vx), pitch * (Z_MID_VX + 0.5 * sep_vx)
    sa = CV._build_surface_grid("A", vol, pitch, pitch, HALF_UM, z_a)
    sb = CV._build_surface_grid("B", vol, pitch, pitch, HALF_UM, z_b)
    tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
    p_uv = (TRUE_SHIFT_UM - residual_um) * dv_uv
    prop = CV.ProposalFit("A_to_B", np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)
    vs = make_unified_dense_ray_sampler(vol, vol, pitch_um=pitch)
    sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
    s_noise = CV._build_surface_grid("N", e, pitch, pitch, HALF_UM, z_a)
    nz_t = s_noise.intensities
    m_pair = tgt[:, :-1] & tgt[:, 1:]
    lag1 = float(np.corrcoef(nz_t[:, :-1][m_pair], nz_t[:, 1:][m_pair])[0, 1])
    base = {
        "world": world, "family": family, "pitch_um": pitch, "volume_side_vx": n_vol,
        "chart_lattice_distance_vx": round(chart_lattice_distance(pitch, n_vol, HALF_UM), 4),
        "lattice_phase": "ON_LATTICE" if chart_lattice_distance(pitch, n_vol, HALF_UM) < 0.25 else "HALF_VOXEL",
        "separation_vx": sep_vx, "designed_residual_um": residual_um,
        "voxel_noise_variance": round(NOISE_STD ** 2, 5),
        "noise_variance_actually_in_surface_samples": round(float(np.var(nz_t[tgt])), 5),
        "noise_lateral_lag1_corr_in_surface_samples": round(lag1, 4),
        "entropy_tuple": rng["entropy_tuple"],
    }
    out = []
    for mode in ("FROZEN", "COUNTERFACTUAL_NO_LATERAL_INFLATION"):
        _LAST_DIAG.clear()
        rec = _evaluate(mode, vs, sa0, sb0, tgt, prop, int(rng["surrogate_seed_int"]), ma, mb)
        tel = rec.get("ray_filter_telemetry") or {}
        ts, td = tel.get("station_1_src_on_orig") or {}, tel.get("station_1_dst_all") or {}
        nuis = rec.get("nuisance_audit") or {}
        out.append({
            **base, "mode": mode,
            "pipeline_r_lat1": None if _LAST_DIAG.get("r_lat1") is None else round(_LAST_DIAG["r_lat1"], 4),
            "pipeline_atten": None if _LAST_DIAG.get("atten") is None else round(_LAST_DIAG["atten"], 4),
            "pipeline_bg_var_before_lateral_step": None if _LAST_DIAG.get("bg_var_stencil_calibrated") is None else round(_LAST_DIAG["bg_var_stencil_calibrated"], 5),
            "pipeline_bg_var_used": nuis.get("bg_var"),
            "verdict": rec["verdict"], "reason": rec["reason"],
            "n_original_eligible": rec.get("n_original_eligible"), "n_ray_continuity_kept": rec.get("n_ray_continuity_kept"), "n_final_fitted": rec.get("n_final_fitted"),
            "s1_src_n_in": ts.get("n_in"), "s1_src_lost_trough": ts.get("lost_trough"), "s1_src_lost_var_or_sdr": ts.get("lost_var_or_sdr"), "s1_src_lost_step_corr": ts.get("lost_step_corr"),
            "s1_dst_n_in": td.get("n_in"), "s1_dst_lost_var_or_sdr": td.get("lost_var_or_sdr"), "s1_dst_lost_step_corr": td.get("lost_step_corr"),
            "error_estimate_um": rec.get("error_estimate_um"),
            "false_decision": bool((rec["verdict"] == "SUPPORT" and residual_um > 25.0) or (rec["verdict"] == "CONTRADICT" and residual_um < 25.0)),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--out", type=str, default="probe04_station1_lattice_phase.json")
    a = ap.parse_args()
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    for w in range(a.worlds):
        for fam in FAMILIES:
            for pitch, n_vol in CONDITIONS:
                for sep, res in CASES:
                    rows.extend(run_case(w, fam, pitch, n_vol, sep, res))
        print(f"[{sw.s():7.1f}s] world {w + 1}/{a.worlds}", flush=True)

    def _agg(sel) -> dict[str, Any]:
        sub = [r for r in rows if sel(r)]
        n_in = sum(r["s1_src_n_in"] or 0 for r in sub)
        lost = sum(r["s1_src_lost_var_or_sdr"] or 0 for r in sub)
        d_in = sum(r["s1_dst_n_in"] or 0 for r in sub)
        d_lost = sum(r["s1_dst_lost_var_or_sdr"] or 0 for r in sub)

        def _m(key: str) -> float | None:
            v = [r[key] for r in sub if r.get(key) is not None]
            return round(float(np.mean(v)), 5) if v else None

        return {
            "n_cases": len(sub),
            "s1_src_lost_var_or_sdr_frac": round(lost / n_in, 4) if n_in else None,
            "s1_dst_lost_var_or_sdr_frac": round(d_lost / d_in, 4) if d_in else None,
            "excessive_landmark_loss_exits": sum(1 for r in sub if r["reason"] == "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS"),
            "signed_decisions": sum(1 for r in sub if r["verdict"] != "ABSTAIN"),
            "false_decisions": sum(1 for r in sub if r["false_decision"]),
            "mean_noise_variance_actually_in_samples": _m("noise_variance_actually_in_surface_samples"),
            "mean_noise_lateral_lag1_corr_in_samples": _m("noise_lateral_lag1_corr_in_surface_samples"),
            "mean_pipeline_r_lat1": _m("pipeline_r_lat1"),
            "mean_pipeline_atten": _m("pipeline_atten"),
            "mean_pipeline_bg_var_before_lateral_step": _m("pipeline_bg_var_before_lateral_step"),
            "mean_pipeline_bg_var_used": _m("pipeline_bg_var_used"),
        }

    table = []
    for mode in ("FROZEN", "COUNTERFACTUAL_NO_LATERAL_INFLATION"):
        for pitch, n_vol in CONDITIONS:
            table.append({"mode": mode, "pitch_um": pitch, "volume_side_vx": n_vol,
                          "lattice_phase": "ON_LATTICE" if chart_lattice_distance(pitch, n_vol, HALF_UM) < 0.25 else "HALF_VOXEL",
                          **_agg(lambda r, m=mode, p=pitch, n=n_vol: r["mode"] == m and r["pitch_um"] == p and r["volume_side_vx"] == n)})
    committed_configs = [
        {"battery": "flat (committed, decides at both pitches)", "pitch_um": p, "volume_side_vx": 136, "half_extent_um": 480.0, "chart_lattice_distance_vx": round(chart_lattice_distance(p, 136, 480.0), 4)}
        for p in (8.640, 9.362)
    ] + [
        {"battery": "curved (committed)", "pitch_um": p, "volume_side_vx": int(math.ceil(1520.0 / p)), "half_extent_um": 680.0, "chart_lattice_distance_vx": round(chart_lattice_distance(p, int(math.ceil(1520.0 / p)), 680.0), 4)}
        for p in (8.640, 9.362)
    ]
    out = {
        "probe": "probe04_station1_lattice_phase",
        "runtime": RT,
        "world_primitives": PROV,
        "seed_policy": {"root": G.GAAL_AUDIT_ROOT, "namespace": G.NS_PINCH, "reserved_root_1070000_spent": False},
        "committed_chart_lattice_phase": committed_configs,
        "predicted_inflation_at_half_voxel_phase": {"r_lat1": 0.5, "atten": round(1.0 - (4.0 / 3.0) * 0.5 + (1.0 / 3.0) * 0.5 ** 4, 4), "bg_var_multiplier": round(1.0 / (1.0 - (4.0 / 3.0) * 0.5 + (1.0 / 3.0) * 0.5 ** 4), 3)},
        "counterfactual_note": "COUNTERFACTUAL rows skip only the r_lat1 inflation step via an in-process wrapper; repository code is unmodified; diagnostic, not a proposed repair",
        "n_rows": len(rows),
        "elapsed_s": sw.s(),
        "by_mode_pitch_side": table,
        "by_mode_and_phase": {f"{m}|{ph}": _agg(lambda r, m=m, ph=ph: r["mode"] == m and r["lattice_phase"] == ph) for m in ("FROZEN", "COUNTERFACTUAL_NO_LATERAL_INFLATION") for ph in ("ON_LATTICE", "HALF_VOXEL")},
        "by_mode_and_pitch": {f"{m}|{p}": _agg(lambda r, m=m, p=p: r["mode"] == m and r["pitch_um"] == p) for m in ("FROZEN",) for p in (8.640, 9.362)},
        "rows": rows,
    }
    sha = G.write_json(G.HERE / a.out, out)
    for c in committed_configs:
        print(c)
    for t in table:
        print({k: t[k] for k in ("mode", "pitch_um", "volume_side_vx", "lattice_phase", "n_cases", "s1_src_lost_var_or_sdr_frac", "s1_dst_lost_var_or_sdr_frac", "excessive_landmark_loss_exits", "signed_decisions", "false_decisions", "mean_noise_variance_actually_in_samples", "mean_pipeline_r_lat1", "mean_pipeline_atten", "mean_pipeline_bg_var_before_lateral_step", "mean_pipeline_bg_var_used")})
    for k, v in out["by_mode_and_phase"].items():
        print(k, {kk: v[kk] for kk in ("n_cases", "s1_src_lost_var_or_sdr_frac", "excessive_landmark_loss_exits", "signed_decisions", "false_decisions", "mean_pipeline_bg_var_used")})
    print("sha256", sha)


if __name__ == "__main__":
    main()
