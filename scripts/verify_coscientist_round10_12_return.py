"""Read-only 0.00 CU intake audit & depth-envelope mismatch stress test for Co-Scientist Round 10.12.

Verifies:
1. Bit-for-bit SHA-256 integrity of `Return/` against `return_manifest.json` (before & after, 0 __pycache__).
2. Full 7/7 Co-Scientist `test_round10_12.py` unit test pass (invoked with `-B`).
3. Depth-envelope prior-mismatch stress test (`E1` nominal 3.2/5.0 vs `E2` v2_builder slab 1e6/1e6
   vs `E3a` sharp matched 1.5/1.5 vs `E3b` sharper oblique 3.2/2.0) across unmodified `M4-StackGLRT`,
   matched-flat `M4-FlatShadow`, and `M3-SpectralPhaseIdent` (`g_min = 0.50` and `0.65`).

Strictly uses dev/audit namespace `(1069600, 10696200)` — never touches `1070000`, `1080000`,
`10697005`, `10697006`, or Gaal's `10696123`/`10696124`.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
COSCI_DIR = (
    REPO_ROOT
    / "scratch"
    / "coscientist_round10_12_oblique_identifiability_launch"
    / "Round_10_12_Oblique_Identifiability_Co_Scientist"
)
RETURN_DIR = COSCI_DIR / "Return"
MANIFEST_PATH = COSCI_DIR / "return_manifest.json"
OUT_DIR = REPO_ROOT / "reports" / "round10_12_coscientist_audit"

AUDIT_ROOT_NS = 1069600
AUDIT_EXP_NS = 10696200


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_return_manifest() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        fp = RETURN_DIR / entry["relpath"]
        assert fp.is_file(), f"Missing Return file: {fp}"
        assert fp.stat().st_size == entry["bytes"], f"Size mismatch: {fp}"
        assert _sha256_file(fp) == entry["sha256"], f"SHA-256 mismatch: {fp}"
    pycaches = list(RETURN_DIR.rglob("__pycache__"))
    pycs = list(RETURN_DIR.rglob("*.pyc"))
    assert len(pycaches) == 0 and len(pycs) == 0, f"Bytecode leaked into Return/: {pycaches} {pycs}"
    return {
        "file_count_verified": len(manifest["files"]),
        "total_bytes": manifest["total_bytes"],
        "manifest_sha256": _sha256_file(MANIFEST_PATH),
        "pycache_count": 0,
    }


def _generate_scene_custom_envelope(
    sg: Any,
    pb: Any,
    spec: Any,
    sig_z_t: float,
    sig_z_c: float,
) -> Any:
    """Exact mirror of `synthetic_gen.generate_scene` with parameterized `(sig_z_t, sig_z_c)`."""
    stations = np.asarray(sg.STATIONS_VX, dtype=np.float64)
    ss = np.random.SeedSequence(spec.seed)
    rng_tex, rng_noise = [np.random.default_rng(c) for c in ss.spawn(2)]

    hw = spec.patch_hw
    n_st = len(stations)
    phi = 0.0 if spec.lattice_phase == "on_centres" else 0.5
    pitch = spec.pitch_um

    margin_xy = 12.0
    margin_z = 8.0
    max_xy = int(math.ceil(hw * spec.scale_b + 2 * margin_xy + 16))
    nz = int(math.ceil(2 * margin_z + 2 * sg.HARD_MAX_STATION_VX + spec.sheet_sep_z_vx + 8))
    vol_shape = (nz, max_xy, max_xy)

    hb = int(math.ceil((hw + 12) / spec.scale_b)) + 4
    wb = hb
    z_mid = margin_z + sg.HARD_MAX_STATION_VX + 1.0
    z_a_base = z_mid + phi
    z_b_base = z_mid + phi + spec.sheet_sep_z_vx

    ha = hw + 8
    wa = hw + 8
    ya_idx, xa_idx = np.meshgrid(np.arange(ha, dtype=np.float64), np.arange(wa, dtype=np.float64), indexing="ij")
    ya_phys = (margin_xy - 4.0) + phi + ya_idx
    xa_phys = (margin_xy - 4.0) + phi + xa_idx
    na_chart = np.zeros((ha, wa, 3), dtype=np.float64)
    na_chart[..., 0] = 1.0
    chart_a_xyz = np.stack([np.full_like(ya_phys, z_a_base), ya_phys, xa_phys], axis=-1)

    yb_idx, xb_idx = np.meshgrid(np.arange(hb, dtype=np.float64), np.arange(wb, dtype=np.float64), indexing="ij")
    yb_origin = (margin_xy - 4.0) + 0.19
    xb_origin = (margin_xy - 4.0) + 0.31
    yb_phys = yb_origin + spec.scale_b * yb_idx
    xb_phys = xb_origin + spec.scale_b * xb_idx
    nb_chart = np.zeros((hb, wb, 3), dtype=np.float64)
    nb_chart[..., 0] = 1.0
    chart_b_xyz = np.stack([np.full_like(yb_phys, z_b_base), yb_phys, xb_phys], axis=-1)

    prop_dy_um, prop_dx_um = 0.0, float(spec.true_shift_um)
    prop_dy_vx, prop_dx_vx = prop_dy_um / pitch, prop_dx_um / pitch
    is_h1 = spec.scenario.startswith("H1_")

    gy, gx = np.meshgrid(np.arange(hw, dtype=np.float64), np.arange(hw, dtype=np.float64), indexing="ij")
    if spec.direction == "A_to_B":
        ua, va = gy + 4.0, gx + 4.0
        pos_a0 = sg._bilinear_chart_eval(chart_a_xyz, ua, va)
        nrm_a0 = sg._bilinear_chart_eval(na_chart, ua, va)
        target_y = pos_a0[..., 1] + prop_dy_vx
        target_x = pos_a0[..., 2] + prop_dx_vx
        ub = (target_y - yb_origin) / spec.scale_b
        vb = (target_x - xb_origin) / spec.scale_b
        pos_b0 = sg._bilinear_chart_eval(chart_b_xyz, ub, vb)
        nrm_b0 = sg._bilinear_chart_eval(nb_chart, ub, vb)
    else:
        ub = np.clip(gy + 3.0, 0.0, hb - 2.0)
        vb = np.clip(gx + 3.0, 0.0, wb - 2.0)
        pos_b0 = sg._bilinear_chart_eval(chart_b_xyz, ub, vb)
        nrm_b0 = sg._bilinear_chart_eval(nb_chart, ub, vb)
        target_y = pos_b0[..., 1] - prop_dy_vx
        target_x = pos_b0[..., 2] - prop_dx_vx
        ua = target_y - ((margin_xy - 4.0) + phi)
        va = target_x - ((margin_xy - 4.0) + phi)
        pos_a0 = sg._bilinear_chart_eval(chart_a_xyz, ua, va)
        nrm_a0 = sg._bilinear_chart_eval(na_chart, ua, va)

    coords_a = np.empty((n_st, hw, hw, 3), dtype=np.float64)
    coords_b = np.empty((n_st, hw, hw, 3), dtype=np.float64)
    for idx, d in enumerate(stations):
        coords_a[idx] = pos_a0 - d * nrm_a0
        coords_b[idx] = pos_b0 + d * nrm_b0

    ids_a, wts_a = pb.build_trilinear_stencils(coords_a, vol_shape)
    ids_b, wts_b = pb.build_trilinear_stencils(coords_b, vol_shape)

    g_vx = spec.slope_um_per_vx / pitch
    gy_slope, gx_slope = (0.0, g_vx) if spec.orientation == "along" else (g_vx, 0.0)

    tex_A = sg._make_2d_texture_field(max_xy, max_xy, pitch, rng_tex)
    tex_B = sg._make_2d_texture_field(max_xy, max_xy, pitch, rng_tex)
    tex_C = sg._make_2d_texture_field(max_xy, max_xy, pitch, rng_tex)

    fy_2d = np.fft.fftfreq(max_xy)[:, None]
    fx_2d = np.fft.rfftfreq(max_xy)[None, :]
    tex_A_hat = np.fft.rfft2(tex_A)
    tex_C_hat = np.fft.rfft2(tex_C)

    def _shift_2d(hat: np.ndarray, dy: float, dx: float) -> np.ndarray:
        return np.fft.irfft2(hat * np.exp(-2j * math.pi * (fy_2d * dy + fx_2d * dx)), s=(max_xy, max_xy))

    tex_A_shifted = _shift_2d(tex_A_hat, prop_dy_vx, prop_dx_vx)
    zz_1d = np.arange(nz, dtype=np.float64)
    vol_sig = np.zeros(vol_shape, dtype=np.float64)
    z_split = 0.5 * (z_a_base + z_b_base)

    for iz in range(nz):
        z_rel_a = max(z_a_base - zz_1d[iz], 0.0)
        z_rel_b = max(zz_1d[iz] - z_b_base, 0.0)
        w_b = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (zz_1d[iz] - z_split) / 0.12))))
        w_a = 1.0 - w_b

        att_ta = 1.0 if sig_z_t > 1e4 else math.exp(-0.5 * (z_rel_a / sig_z_t) ** 2)
        att_tb = 1.0 if sig_z_t > 1e4 else math.exp(-0.5 * (z_rel_b / sig_z_t) ** 2)
        att_ca = 1.0 if sig_z_c > 1e4 else math.exp(-0.5 * (z_rel_a / sig_z_c) ** 2)
        att_cb = 1.0 if sig_z_c > 1e4 else math.exp(-0.5 * (z_rel_b / sig_z_c) ** 2)

        dz_a_sc = float(zz_1d[iz] - z_a_base)
        dz_b_sc = float(zz_1d[iz] - z_b_base)

        if spec.scenario == "H0_oblique":
            s = spec.share
            c_a = att_ca * _shift_2d(tex_C_hat, dz_a_sc * gy_slope, dz_a_sc * gx_slope)
            c_b = att_cb * _shift_2d(tex_C_hat, prop_dy_vx + dz_b_sc * gy_slope, prop_dx_vx + dz_b_sc * gx_slope)
            vol_sig[iz] = w_a * (math.sqrt(1.0 - s) * att_ta * tex_A + math.sqrt(s) * c_a) + (
                w_b * (math.sqrt(1.0 - s) * att_tb * tex_B + math.sqrt(s) * c_b)
            )
        elif spec.scenario == "H1_pure":
            vol_sig[iz] = w_a * (att_ta * tex_A) + w_b * (att_tb * tex_A_shifted)
        elif spec.scenario == "H1_static_common":
            s = spec.share
            vol_sig[iz] = w_a * (math.sqrt(1.0 - s) * att_ta * tex_A + math.sqrt(s) * att_ca * tex_C) + (
                w_b * (math.sqrt(1.0 - s) * att_tb * tex_A_shifted + math.sqrt(s) * att_cb * tex_C)
            )
        else:
            raise ValueError(f"Unsupported scenario: {spec.scenario}")

    nm = pb.NoiseModel(kind=spec.noise_kind, bg_var=spec.bg_var, sigma_corr=spec.sigma_corr)
    vol_noise, _ = pb.generate_correlated_noise_3d(vol_shape, nm, rng_noise)
    vol_total = vol_sig + vol_noise
    a_raw = pb.sample_volume_stencils(vol_total, ids_a, wts_a)
    b_raw = pb.sample_volume_stencils(vol_total, ids_b, wts_b)

    yn = (gy - 0.5 * (hw - 1)) / (0.5 * hw)
    xn = (gx - 0.5 * (hw - 1)) / (0.5 * hw)
    mask_2d = np.ones((hw, hw), dtype=bool)
    mask_2d[:2, :] = False
    mask_2d[-2:, :] = False
    mask_2d[:, :2] = False
    mask_2d[:, -2:] = False
    mask_2d[(yn ** 2 + xn ** 2) > 1.75] = False

    a_dog = sg.mask_norm_dog(a_raw, mask_2d, pitch_um=pitch, s1_um=12.0, s2_um=75.0)
    b_dog = sg.mask_norm_dog(b_raw, mask_2d, pitch_um=pitch, s1_um=12.0, s2_um=75.0)
    a_sm = pb.apply_mask_norm_gaussian(a_raw, mask_2d, sigma=1.35)
    b_sm = pb.apply_mask_norm_gaussian(b_raw, mask_2d, sigma=1.35)

    return sg.GeneratedScene(
        spec=spec,
        stations_vx=stations,
        a_raw=a_raw,
        b_raw=b_raw,
        a_dog=a_dog,
        b_dog=b_dog,
        a_sm=a_sm,
        b_sm=b_sm,
        mask_2d=mask_2d,
        ids_a=ids_a,
        wts_a=wts_a,
        ids_b=ids_b,
        wts_b=wts_b,
        vol_shape=vol_shape,
        noise_model=nm,
        is_h1=is_h1,
        proposal_shift_um=(prop_dy_um, prop_dx_um),
        true_shift_um=(prop_dy_um, prop_dx_um) if is_h1 else None,
        landmark_roundtrip_err_um=0.0,
        proposal_median_err_um=0.0 if is_h1 else None,
        proposal_is_correct=is_h1,
    )


def _eval_m4_flat_shadow(pa: Any, scene: Any, base: dict[str, float], cov_exact: Any, alpha_null: float = 0.002) -> Any:
    """Envelope-matched `M4-FlatShadow` (`alpha_t = alpha_c = ones(5)/sqrt(5)`).

    Eliminates prior mismatch between `a_T` and `a_C`; along the nodal line `w . g == 0`,
    `v_w == u_Aw + u_Bw` so the Fisher Schur complement automatically zeroes unidentifiable bins.
    """
    if cov_exact.abstain_psd:
        return pa.MethodDecision("M4-FlatShadow", "ABSTAIN", "PSD_ILL_CONDITIONED", -10.0, {})
    if base["z0"] < 3.09:
        return pa.MethodDecision("M4-FlatShadow", "ABSTAIN", "WEAK_BASELINE_SNR", base["z0"] - 3.09, {"z0": base["z0"]})

    st = scene.stations_vx
    pitch = scene.spec.pitch_um
    A_hat, B_hat, WY, WX, bmask = pa._compute_fft_stacks(scene, use_dog=True)
    Y_b = np.concatenate([A_hat[:, bmask], B_hat[:, bmask]], axis=0)
    wy_b, wx_b = WY[bmask], WX[bmask]
    wr_b = np.hypot(wy_b, wx_b)
    H_img, W_img = scene.mask_2d.shape
    win_taper = pa._hann_masked_window(scene.mask_2d)
    kappa_win = float(H_img * W_img * np.sum(win_taper ** 4))

    G_n = np.block([[cov_exact.c_aa, cov_exact.c_ab], [cov_exact.c_ab.T, cov_exact.c_bb]])
    G_n = 0.5 * (G_n + G_n.T)
    eigs_n, vecs_n = np.linalg.eigh(G_n)
    inv_sqrt_eigs = 1.0 / np.sqrt(np.maximum(eigs_n, 1e-6 * float(eigs_n[-1])))
    Gn_inv_sqrt = (vecs_n * inv_sqrt_eigs) @ vecs_n.T

    bin_scale = pa._dog_noise_bin_scale(scene, WY, WX, bmask)
    Y_w = (Gn_inv_sqrt @ Y_b) / np.sqrt(np.maximum(bin_scale, 1e-18))[None, :]

    alpha_flat = np.ones(len(st), dtype=np.float64) / math.sqrt(len(st))
    u_Aw = Gn_inv_sqrt @ np.concatenate([alpha_flat, np.zeros(len(st))])
    u_Bw = Gn_inv_sqrt @ np.concatenate([np.zeros(len(st)), alpha_flat])
    gAA = float(np.real(np.vdot(u_Aw, u_Aw)))
    gBB = float(np.real(np.vdot(u_Bw, u_Bw)))
    gAB = float(np.real(np.vdot(u_Aw, u_Bw)))
    y_A = np.conj(u_Aw) @ Y_w
    y_B = np.conj(u_Bw) @ Y_w

    n_bands = 4
    edges = np.quantile(wr_b, np.linspace(0.0, 1.0, n_bands + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    band_idx = [np.where((wr_b >= edges[b]) & (wr_b < edges[b + 1]))[0] for b in range(n_bands)]
    e_mat = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    eye3 = np.eye(3, dtype=np.complex128)[None, :, :]

    d_col = st[:, None]
    slopes_vx = pa._build_slope_grid_vx(pitch)
    n_g = len(slopes_vx)
    screen_scores = np.empty(n_g, dtype=np.float64)
    for ig, (gy, gx) in enumerate(slopes_vx):
        phi = wy_b * gy + wx_b * gx
        ea = alpha_flat[:, None] * np.exp(1j * (d_col * phi[None, :]))
        v_w = Gn_inv_sqrt @ np.concatenate([ea, np.conj(ea)], axis=0)
        gcc = np.maximum(np.real(np.sum(np.conj(v_w) * v_w, axis=0)), 1e-9)
        yc = np.sum(np.conj(v_w) * Y_w, axis=0)
        screen_scores[ig] = float(np.sum((np.abs(yc) ** 2) / gcc))

    top_cand = set(np.argsort(screen_scores)[-12:].tolist())
    top_cand.update([0, 3, 6, 9])
    cand_indices = sorted(top_cand)
    ll0_cand = np.empty(len(cand_indices), dtype=np.float64)
    z4_cand = np.empty(len(cand_indices), dtype=np.float64)

    for ci, ig in enumerate(cand_indices):
        gy, gx = slopes_vx[ig]
        phi = wy_b * gy + wx_b * gx
        ea = alpha_flat[:, None] * np.exp(1j * (d_col * phi[None, :]))
        v_w = Gn_inv_sqrt @ np.concatenate([ea, np.conj(ea)], axis=0)
        gCC = np.real(np.sum(np.conj(v_w) * v_w, axis=0))
        gAC = np.sum(np.conj(u_Aw)[:, None] * v_w, axis=0)
        gBC = np.sum(np.conj(u_Bw)[:, None] * v_w, axis=0)
        y_C = np.sum(np.conj(v_w) * Y_w, axis=0)

        ll0_g, score_tot, info_tot = 0.0, 0.0, 0.0
        for sub in band_idx:
            m = len(sub)
            if m < 6:
                continue
            gac_s, gbc_s, gcc_s = gAC[sub], gBC[sub], gCC[sub]
            ya_s, yb_s, yc_s = y_A[sub], y_B[sub], y_C[sub]
            G3 = np.empty((m, 3, 3), dtype=np.complex128)
            G3[:, 0, 0], G3[:, 1, 1], G3[:, 2, 2] = gAA, gBB, gcc_s
            G3[:, 0, 1] = G3[:, 1, 0] = gAB
            G3[:, 0, 2], G3[:, 2, 0] = gac_s, np.conj(gac_s)
            G3[:, 1, 2], G3[:, 2, 1] = gbc_s, np.conj(gbc_s)

            m_gac2 = float(np.mean(np.abs(gac_s) ** 2))
            m_gbc2 = float(np.mean(np.abs(gbc_s) ** 2))
            M_mom = np.array([[gAA ** 2, gAB ** 2, m_gac2], [gAB ** 2, gBB ** 2, m_gbc2], [m_gac2, m_gbc2, float(np.mean(gcc_s ** 2))]])
            rhs = np.array([float(np.mean(np.abs(ya_s) ** 2)) - gAA, float(np.mean(np.abs(yb_s) ** 2)) - gBB, float(np.mean(np.abs(yc_s) ** 2)) - float(np.mean(gcc_s))])
            s_hat = np.maximum(np.linalg.lstsq(M_mom + np.eye(3) * 1e-6, rhs, rcond=None)[0], 0.05)
            y3 = np.stack([ya_s, yb_s, yc_s], axis=-1)

            for _ in range(5):
                K_f = eye3 + G3 * s_hat[None, None, :]
                K_inv, _ = pa._inv_3x3_batch(K_f)
                q_f = np.einsum("mij,mj->mi", K_inv, y3)
                diag_w = np.einsum("mij,mji->mi", K_inv, G3)
                grad_k = np.real(np.mean(np.abs(q_f) ** 2, axis=0) - np.mean(diag_w, axis=0))
                info_k = np.maximum(np.real(np.mean(np.abs(diag_w) ** 2, axis=0)), 1e-6)
                s_hat = np.maximum(s_hat + 0.7 * grad_k / info_k, 1e-4)

            K_f = eye3 + G3 * s_hat[None, None, :]
            K_inv, det_k = pa._inv_3x3_batch(K_f)
            q_f = np.einsum("mij,mj->mi", K_inv, y3)
            W_f = K_inv @ G3
            ld_k = np.log(np.maximum(np.real(det_k), 1e-18))
            quad_gain = np.real(np.sum(np.conj(y3) * (s_hat[None, :] * q_f), axis=1))
            ll0_g += float(np.sum(quad_gain - ld_k))

            q_T = q_f[:, 0] + q_f[:, 1]
            w_TT = np.real(W_f[:, 0, 0] + W_f[:, 1, 1] + 2.0 * W_f[:, 0, 1])
            sc_T = float(np.sum(np.abs(q_T) ** 2 - w_TT))
            M4_f = np.einsum("ai,mij,bj->mab", e_mat, W_f, e_mat)
            FIM = np.real(np.sum(np.abs(M4_f) ** 2, axis=0))
            I_eff = max(float(FIM[0, 0] - FIM[0, 1:] @ np.linalg.solve(FIM[1:, 1:] + np.eye(3) * 1e-9, FIM[0, 1:])), 1e-9)
            score_tot += sc_T
            info_tot += I_eff

        ll0_cand[ci] = ll0_g
        z4_cand[ci] = score_tot / math.sqrt(max(kappa_win * info_tot, 1e-18))

    top3 = np.argsort(ll0_cand)[-3:]
    z_prof = float(np.min(z4_cand[top3]))
    z_crit = float(stats.norm.ppf(1.0 - alpha_null))
    if z_prof > z_crit:
        return pa.MethodDecision("M4-FlatShadow", "SUPPORT", "GLRT_FLAT_CERTIFIED", z_prof - z_crit, {"z_glrt_rao": z_prof})
    return pa.MethodDecision("M4-FlatShadow", "ABSTAIN", "GLRT_FLAT_EXPLAINED", z_prof - z_crit, {"z_glrt_rao": z_prof})


def _worker_run_cell(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    sys.dont_write_bytecode = True
    scripts_dir = str(RETURN_DIR / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    import problem_a_methods as pa
    import problem_b_cov as pb
    import synthetic_gen as sg

    regime_name = task["regime_name"]
    sig_z_t = float(task["sig_z_t"])
    sig_z_c = float(task["sig_z_c"])
    cell_name = task["cell_name"]
    scenario = task["scenario"]
    share = float(task["share"])
    slope = float(task["slope"])
    orient = task["orientation"]
    n_draws = int(task["n_draws"])
    cell_idx = int(task["cell_idx"])

    cov_cache: dict[tuple[str, str], Any] = {}
    combos = [("on_centres", "A_to_B"), ("on_centres", "B_to_A"), ("half_way", "A_to_B"), ("half_way", "B_to_A")]
    counts = {"M4_unmod": 0, "M4_flat": 0, "M3_g050": 0, "M3_g065": 0}
    times_ms = {"M4_unmod": [], "M4_flat": [], "M3_g050": []}

    for d_idx in range(n_draws):
        lp, dr = combos[d_idx % 4]
        ss = np.random.SeedSequence([AUDIT_ROOT_NS, AUDIT_EXP_NS, cell_idx, d_idx])
        seed_int = int(ss.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)
        spec = sg.SceneSpec(
            scenario=scenario,
            pitch_um=9.362,
            patch_hw=64,
            curved=False,
            scale_b=1.08,
            lattice_phase=lp,
            direction=dr,
            noise_kind="gaussian",
            sigma_corr=0.6,
            bg_var=0.40,
            true_shift_um=15.0,
            share=share,
            slope_um_per_vx=slope,
            orientation=orient,
            seed=seed_int,
        )
        scene = _generate_scene_custom_envelope(sg, pb, spec, sig_z_t=sig_z_t, sig_z_c=sig_z_c)
        if (lp, dr) not in cov_cache:
            cov_cache[(lp, dr)] = pb.exact_smoothed_stencil_cov(
                scene.ids_a, scene.wts_a, scene.ids_b, scene.wts_b,
                scene.vol_shape, scene.mask_2d, scene.noise_model,
            )
        cov_ex = cov_cache[(lp, dr)]
        base = pa._base_correspondence_metrics(scene)

        t0 = time.perf_counter()
        dec_m4 = pa.method_m4_stack_glrt(scene, base, cov_ex)
        times_ms["M4_unmod"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        dec_m4f = _eval_m4_flat_shadow(pa, scene, base, cov_ex)
        times_ms["M4_flat"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        dec_m3_50 = pa.method_m3_spectral_phase_ident(scene, base, cov_ex, g_min_um=0.50)
        times_ms["M3_g050"].append((time.perf_counter() - t0) * 1000.0)

        dec_m3_65 = pa.method_m3_spectral_phase_ident(scene, base, cov_ex, g_min_um=0.65)

        counts["M4_unmod"] += int(dec_m4.decision == "SUPPORT")
        counts["M4_flat"] += int(dec_m4f.decision == "SUPPORT")
        counts["M3_g050"] += int(dec_m3_50.decision == "SUPPORT")
        counts["M3_g065"] += int(dec_m3_65.decision == "SUPPORT")

    return {
        "regime_name": regime_name,
        "sig_z_t": sig_z_t,
        "sig_z_c": sig_z_c,
        "cell_name": cell_name,
        "scenario": scenario,
        "is_h1": scenario.startswith("H1_"),
        "share": share,
        "slope": slope,
        "orientation": orient,
        "n_draws": n_draws,
        "support_counts": counts,
        "support_rates": {k: round(v / n_draws, 4) for k, v in counts.items()},
        "median_ms": {k: round(float(np.median(v)), 2) for k, v in times_ms.items()},
    }


def main() -> int:
    t0 = time.perf_counter()
    before_manifest = verify_return_manifest()

    # Run Co-Scientist's own 7/7 unit test suite cleanly with -B
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", str(RETURN_DIR / "scripts" / "test_round10_12.py")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        print("UNIT TESTS FAILED:", proc.stdout, proc.stderr, file=sys.stderr)
        return 1
    unit_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]

    regimes = [
        ("E1_nominal_3p2_5p0", 3.2, 5.0),
        ("E2_v2builder_slab_inf_inf", 1e6, 1e6),
        ("E3a_realct_sharp_1p5_1p5", 1.5, 1.5),
        ("E3b_sharper_oblique_3p2_2p0", 3.2, 2.0),
    ]
    cells = [
        ("H0_s50_g0p5_along", "H0_oblique", 0.50, 0.5, "along"),
        ("H0_s50_g1p0_along", "H0_oblique", 0.50, 1.0, "along"),
        ("H0_s80_g0p5_along", "H0_oblique", 0.80, 0.5, "along"),
        ("H0_s50_g1p0_across", "H0_oblique", 0.50, 1.0, "across"),
        ("H1_pure_15um", "H1_pure", 0.00, 0.0, "along"),
        ("H1_static_s35_15um", "H1_static_common", 0.35, 0.0, "along"),
    ]
    n_draws = 60
    tasks = []
    c_idx = 0
    for r_name, st, sc in regimes:
        for cn, scen, sh, slp, ori in cells:
            tasks.append({
                "regime_name": r_name,
                "sig_z_t": st,
                "sig_z_c": sc,
                "cell_name": cn,
                "scenario": scen,
                "share": sh,
                "slope": slp,
                "orientation": ori,
                "n_draws": n_draws,
                "cell_idx": c_idx,
            })
            c_idx += 1

    rows: list[dict[str, Any]] = []
    with cf.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_worker_run_cell, tasks):
            rows.append(res)
            print(
                f"[audit] {res['regime_name']:28s} | {res['cell_name']:20s} | "
                f"M4={res['support_counts']['M4_unmod']:2d}/{n_draws} "
                f"M4flat={res['support_counts']['M4_flat']:2d}/{n_draws} "
                f"M3_50={res['support_counts']['M3_g050']:2d}/{n_draws} "
                f"M3_65={res['support_counts']['M3_g065']:2d}/{n_draws}",
                flush=True,
            )

    after_manifest = verify_return_manifest()
    assert before_manifest == after_manifest

    # Aggregate by regime
    regime_summary: dict[str, Any] = {}
    for r_name, st, sc in regimes:
        r_rows = [r for r in rows if r["regime_name"] == r_name]
        h0_rows = [r for r in r_rows if not r["is_h1"]]
        h1_pure = next(r for r in r_rows if r["cell_name"] == "H1_pure_15um")
        h1_stat = next(r for r in r_rows if r["cell_name"] == "H1_static_s35_15um")
        n_h0 = sum(r["n_draws"] for r in h0_rows)
        h0_sum = {m: sum(r["support_counts"][m] for r in h0_rows) for m in ("M4_unmod", "M4_flat", "M3_g050", "M3_g065")}
        regime_summary[r_name] = {
            "sig_z_t": st,
            "sig_z_c": sc,
            "n_h0_draws": n_h0,
            "h0_false_support_counts": h0_sum,
            "h0_false_support_rates": {k: round(v / n_h0, 4) for k, v in h0_sum.items()},
            "h1_pure_support_rates": h1_pure["support_rates"],
            "h1_static_s35_support_rates": h1_stat["support_rates"],
        }

    wall_s = round(time.perf_counter() - t0, 2)
    payload = {
        "audit": "coscientist_round10_12_intake_and_envelope_mismatch",
        "compute_cu": 0.0,
        "entropy_root_ns": AUDIT_ROOT_NS,
        "entropy_exp_ns": AUDIT_EXP_NS,
        "reserved_roots_untouched": [1070000, 1080000],
        "wall_s": wall_s,
        "return_manifest_verified": after_manifest,
        "unit_tests_passed": len([ln for ln in unit_lines if "[PASS]" in ln]),
        "unit_test_output": unit_lines,
        "n_draws_per_cell": n_draws,
        "regime_summary": regime_summary,
        "cells": rows,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "coscientist_10_12_intake_audit.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Write concise coordinate-free Markdown summary
    md_lines = [
        "# Co-Scientist Round 10.12 Intake Audit & Depth-Envelope Mismatch Spot-Check (`0.00 CU`)",
        "",
        f"- **Compute:** `0.00 CU` local CPU (`{wall_s:.1f} s`, `6` workers, `OMP_NUM_THREADS=1`, `-B` bytecode disabled)",
        f"- **Entropy Namespace:** `(1069600, 10696200)` — strictly disjoint from `1070000`, `1080000`, `10697005`, `10697006`, and Gaal's `10696123`/`10696124`.",
        f"- **`Return/` Integrity:** `{after_manifest['file_count_verified']}/{after_manifest['file_count_verified']}` files byte-identical before & after (`{after_manifest['total_bytes']:,}` B, manifest SHA-256 `{after_manifest['manifest_sha256']}`, `0` `__pycache__`).",
        f"- **Co-Scientist Unit Tests (`test_round10_12.py`):** **`{payload['unit_tests_passed']}/7` passed**.",
        "",
        "## Depth-Envelope Prior-Mismatch Stress Test (`9.362 um/vx`, Correlated `sigma = 0.6 vx`, `n = 60`/cell, `240` `H0` + `120` `H1` per regime)",
        "",
        "| Regime (`sig_z_t`, `sig_z_c`) | `H0` False `SUPPORT` (`M4` / `M4_flat` / `M3_0.50` / `M3_0.65`, out of `240`) | `H1` Pure Yield (`M4` / `M4_flat` / `M3_0.50` / `M3_0.65`) | `H1` Static `s=0.35` Yield (`M4` / `M4_flat` / `M3_0.50` / `M3_0.65`) |",
        "|---|---|---|---|",
    ]
    for r_name, st, sc in regimes:
        rs = regime_summary[r_name]
        h0c = rs["h0_false_support_counts"]
        hp = rs["h1_pure_support_rates"]
        hs = rs["h1_static_s35_support_rates"]
        md_lines.append(
            f"| `{r_name}` | `{h0c['M4_unmod']}` / `{h0c['M4_flat']}` / `{h0c['M3_g050']}` / `{h0c['M3_g065']}` "
            f"| `{hp['M4_unmod']:.3f}` / `{hp['M4_flat']:.3f}` / `{hp['M3_g050']:.3f}` / `{hp['M3_g065']:.3f}` "
            f"| `{hs['M4_unmod']:.3f}` / `{hs['M4_flat']:.3f}` / `{hs['M3_g050']:.3f}` / `{hs['M3_g065']:.3f}` |"
        )
    md_lines.append("")
    md_lines.append("## Per-Cell Breakdown (`support_counts` out of `60`)")
    md_lines.append("")
    md_lines.append("| Regime | Cell | `M4_unmod` | `M4_flat` | `M3_0.50` | `M3_0.65` | `M4` med ms | `M3` med ms |")
    md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        c = r["support_counts"]
        ms = r["median_ms"]
        md_lines.append(
            f"| `{r['regime_name']}` | `{r['cell_name']}` | {c['M4_unmod']} | {c['M4_flat']} | {c['M3_g050']} | {c['M3_g065']} | {ms['M4_unmod']:.1f} | {ms['M3_g050']:.1f} |"
        )
    out_md = OUT_DIR / "COSCIENTIST_10_12_INTAKE_AUDIT.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[audit] COMPLETE in {wall_s:.2f}s -> {out_json} & {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
