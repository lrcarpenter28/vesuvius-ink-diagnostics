"""Depth-profile texture correspondence verifier (CPU NumPy/SciPy).

Implements:
  - Fixed original landmark freezing, missingness preservation, full vs. partial
    interpolation support accounting, and complete shift/smoothing footprint tracking.
  - Method 1 (M1_ProfileForward): Noise-aware full-profile forward model profiling
    over admissible tilted logistic mixing (w, z0, ty, tx) and unequal lateral blur.
  - Method 2 (M2_WithheldCrossPred): Model-free reflection-symmetric disjoint-depth
    (P1={0,2,4,7,9,11} vs P2={1,3,5,6,8,10}) + lateral-fold cross-prediction against
    a shared-signal competitor using the exact antisymmetric phase identity.
  - Control 0 (C0_AlwaysAbstain): Always-abstain baseline.

Strict blind inference API:
    decide(obs, method="M1_ProfileForward", config=None)
accepts ONLY the isolated observation dict `obs` containing:
    volume, valid, pitch_um, axis_um (and optional axis_y_um, axis_x_um), disk, proposal_um.
"""

import math
import numpy as np
from scipy import ndimage as ndi, linalg, optimize, stats

MID = 5.5
Z_AX = np.arange(12, dtype=float) - MID
P1_IDX = np.array([0, 2, 4, 7, 9, 11], dtype=int)
P2_IDX = np.array([1, 3, 5, 6, 8, 10], dtype=int)
ALLOWED_OBS_KEYS = frozenset({
    "volume", "valid", "pitch_um", "axis_um", "axis_y_um", "axis_x_um", "disk", "proposal_um"
})

# Default pre-calibration configs (frozen values updated strictly from calibration split)
DEFAULT_CONFIG_M1 = dict(
    max_shift_um=44.0,
    w_min=0.20,
    w_max=6.0,
    sig_eig_factor=1.35,
    gof_z_max=4.0,
    prof_lr_thresh=5.99,
    rho_min=0.55,
    max_unexpl_frac=0.28,
    se_scale=1.0,
)

DEFAULT_CONFIG_M2 = dict(
    max_shift_um=44.0,
    w_max=6.0,
    sig_eig_factor=1.35,
    min_r2_excess=0.12,
    max_delta_r2_nonmono=0.04,
    z_odd_id_max=2.5,
    max_id_r2_gain=0.02,
    min_oos_gain=0.06,
    min_oos_r=0.25,
    se_scale=1.0,
)


# ---------------------------------------------------------------------------
# 1. Strict Observation Validation, Landmark Freezing & Footprint Extraction
# ---------------------------------------------------------------------------

def validate_blind_obs(obs):
    extra_keys = set(obs.keys()) - ALLOWED_OBS_KEYS
    if extra_keys:
        raise ValueError(f"Blindness violation: forbidden keys in observation: {sorted(extra_keys)}")


def get_axes_um(obs):
    ay = obs.get("axis_y_um", obs["axis_um"])
    ax = obs.get("axis_x_um", obs["axis_um"])
    return np.asarray(ay, dtype=float), np.asarray(ax, dtype=float)


def reverse_obs(obs):
    """Reverse direction (B -> A) on the exact same acquisition."""
    validate_blind_obs(obs)
    py, px = obs.get("proposal_um", (0.0, 0.0))
    ay, ax = get_axes_um(obs)
    out = dict(
        volume=obs["volume"][::-1].copy(),
        valid=obs["valid"][::-1].copy(),
        pitch_um=float(obs["pitch_um"]),
        axis_um=np.asarray(obs["axis_um"], dtype=float).copy(),
        disk=np.asarray(obs["disk"], dtype=bool).copy(),
        proposal_um=(-float(py), -float(px)),
    )
    if "axis_y_um" in obs:
        out["axis_y_um"] = ay.copy()
    if "axis_x_um" in obs:
        out["axis_x_um"] = ax.copy()
    return out


def sample_plane_coords(obs, z_offset, shift_um=(0.0, 0.0)):
    """Sample single plane on frozen original disk landmark order.
    Distinguishes full (weight >= 1-1e-10) from partial (0 < weight < 1-1e-10) support.
    """
    ay, ax = get_axes_um(obs)
    disk = obs["disk"]
    p = float(obs["pitch_um"])
    iy, ix = np.nonzero(disk)
    n_y, n_x = obs["volume"].shape[1], obs["volume"].shape[2]
    lat_y = ((n_y - 1) * p / 2.0 + ay + shift_um[0]) / p
    lat_x = ((n_x - 1) * p / 2.0 + ax + shift_um[1]) / p
    coords = [np.full(len(iy), MID + z_offset), lat_y[iy], lat_x[ix]]
    valid_f = obs["valid"].astype(float)
    w = ndi.map_coordinates(valid_f, coords, order=1, mode="constant", cval=0.0)
    vol_clean = np.where(obs["valid"], obs["volume"], 0.0)
    vals = ndi.map_coordinates(vol_clean, coords, order=1, mode="constant", cval=0.0)
    full = w >= (1.0 - 1e-10)
    partial = (w > 1e-10) & (~full)
    return np.where(full, vals, np.nan), w, full, partial


def extract_disk_cube(obs, max_shift_um=44.0):
    """Extract full 12-plane physical disk cube with frozen landmark IDs and
    strict full-vs-partial support accounting."""
    validate_blind_obs(obs)
    ay, ax = get_axes_um(obs)
    disk = np.asarray(obs["disk"], dtype=bool)
    p = float(obs["pitch_um"])
    py, px = obs.get("proposal_um", (0.0, 0.0))
    iy, ix = np.nonzero(disk)
    n_orig = int(len(iy))
    n_y, n_x = obs["volume"].shape[1], obs["volume"].shape[2]

    # Eligibility on central planes (z = +/- 0.425) in frozen original landmark order
    _, w_cm, full_cm, part_cm = sample_plane_coords(obs, -0.425, (0.0, 0.0))
    _, w_cp, full_cp, part_cp = sample_plane_coords(obs, +0.425, (py, px))
    n_elig = int((full_cm & full_cp).sum())
    n_elig_partial = int(((part_cm | part_cp) & (w_cm > 1e-10) & (w_cp > 1e-10)).sum())

    # Outer plane full vs partial vs legacy-99% support counts
    _, w_om, full_om, part_om = sample_plane_coords(obs, -1.75, (0.0, 0.0))
    _, w_op, full_op, part_op = sample_plane_coords(obs, +1.75, (py, px))
    n_outer_full = int((full_om & full_op).sum())
    n_outer_partial = int(((part_om | part_op) & (w_om > 1e-10) & (w_op > 1e-10)).sum())
    n_outer_99 = int((np.minimum(w_om, w_op) >= 0.99).sum())

    dy_step = float(ay[1] - ay[0]) if len(ay) > 1 else p
    dx_step = float(ax[1] - ax[0]) if len(ax) > 1 else p
    pad_y = int(math.ceil((max_shift_um + abs(py)) / dy_step)) + 4
    pad_x = int(math.ceil((max_shift_um + abs(px)) / dx_step)) + 4

    y0 = max(0, int(iy.min()) - pad_y)
    y1 = min(len(ay), int(iy.max()) + pad_y + 1)
    x0 = max(0, int(ix.min()) - pad_x)
    x1 = min(len(ax), int(ix.max()) + pad_x + 1)

    sub_ay = ay[y0:y1]
    sub_ax = ax[x0:x1]
    sub_disk = disk[y0:y1, x0:x1].copy()
    H, W = sub_disk.shape

    lat_y = ((n_y - 1) * p / 2.0 + sub_ay) / p
    lat_x = ((n_x - 1) * p / 2.0 + sub_ax) / p
    YY, XX = np.meshgrid(lat_y, lat_x, indexing="ij")
    vol_clean = np.where(obs["valid"], obs["volume"], 0.0)
    valid_f = obs["valid"].astype(float)

    cube = np.empty((12, H, W), dtype=float)
    w_cube = np.empty((12, H, W), dtype=float)
    for k in range(12):
        coords_k = [np.full(H * W, float(k)), YY.ravel(), XX.ravel()]
        wk = ndi.map_coordinates(valid_f, coords_k, order=1, mode="constant", cval=0.0).reshape(H, W)
        vk = ndi.map_coordinates(vol_clean, coords_k, order=1, mode="constant", cval=0.0).reshape(H, W)
        w_cube[k] = wk
        cube[k] = np.where(wk >= 1.0 - 1e-10, vk, np.nan)

    full_12 = np.all(w_cube >= 1.0 - 1e-10, axis=0)
    partial_12 = (~full_12) & np.any(w_cube > 1e-10, axis=0)
    retained_mask = sub_disk & full_12
    n_retained = int(retained_mask.sum())
    n_retained_partial = int((sub_disk & partial_12).sum())

    return dict(
        cube=cube,
        full_12=full_12,
        sub_disk=sub_disk,
        retained_mask=retained_mask,
        sub_ay=sub_ay,
        sub_ax=sub_ax,
        dy_um=dy_step,
        dx_um=dx_step,
        pitch_um=p,
        proposal_um=(float(py), float(px)),
        counts=dict(
            original=n_orig,
            eligible=n_elig,
            eligible_partial=n_elig_partial,
            outer_full=n_outer_full,
            outer_partial=n_outer_partial,
            outer_99=n_outer_99,
            retained=n_retained,
            retained_partial=n_retained_partial,
            final_fitted=n_retained,
        ),
    )


# ---------------------------------------------------------------------------
# 2. Noise Covariance, Spatial Blocks & Fast Prefiltered Strict Cubic Shifts
# ---------------------------------------------------------------------------

def estimate_noise_model(Y, mask_2d):
    """Estimate stationary AR(1) axial noise covariance Sigma_z from the 9-D
    subspace orthogonal to top-3 axial singular vectors, plus effective spatial
    degrees of freedom P_eff from the 2D residual autocorrelation."""
    P = Y.shape[1]
    Yc = Y - Y.mean(axis=1, keepdims=True)
    Cy = (Yc @ Yc.T) / max(P - 1, 1)
    eigvals, eigvecs = linalg.eigh(Cy)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    U_res = eigvecs[:, 3:]  # (12, 9) orthogonal to top-3 modes
    C_res = U_res.T @ Cy @ U_res

    ar_idx = np.arange(12)
    dist = np.abs(ar_idx[:, None] - ar_idx[None, :])

    def neg_ll(rho):
        R = rho ** dist
        S = U_res.T @ R @ U_res
        S = 0.5 * (S + S.T) + 1e-10 * np.eye(9)
        try:
            L = linalg.cholesky(S, lower=True)
        except linalg.LinAlgError:
            return 1e12
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        tr_val = np.trace(linalg.cho_solve((L, True), C_res))
        sigma2_hat = max(tr_val / 9.0, 1e-12)
        return logdet + 9.0 * math.log(sigma2_hat)

    res = optimize.minimize_scalar(neg_ll, bounds=(0.0, 0.88), method="bounded")
    rho_z = float(res.x)
    R_hat = rho_z ** dist
    S_hat = U_res.T @ R_hat @ U_res
    sigma2_hat = float(max(np.trace(linalg.solve(S_hat + 1e-10 * np.eye(9), C_res)) / 9.0, 1e-10))
    Sz = sigma2_hat * R_hat
    Sz_inv = linalg.inv(Sz)

    L_sz = linalg.cholesky(Sz, lower=True)
    L_inv = linalg.inv(L_sz)
    Cy_w = L_inv @ Cy @ L_inv.T
    w_eigs = np.sort(linalg.eigvalsh(Cy_w))[::-1]

    S_res_L = linalg.cholesky(sigma2_hat * S_hat + 1e-10 * np.eye(9), lower=True)
    R_white = linalg.solve_triangular(S_res_L, U_res.T @ Yc, lower=True)
    H, W = mask_2d.shape
    grid = np.zeros((9, H, W), dtype=float)
    grid[:, mask_2d] = R_white
    sum_r2 = 1.0
    var_r = float(np.mean(R_white ** 2))
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            if dy == 0 and dx == 0:
                continue
            y_s1 = slice(max(0, dy), H + min(0, dy))
            y_s2 = slice(max(0, -dy), H + min(0, -dy))
            x_s1 = slice(max(0, dx), W + min(0, dx))
            x_s2 = slice(max(0, -dx), W + min(0, -dx))
            both = mask_2d[y_s1, x_s1] & mask_2d[y_s2, x_s2]
            cnt = int(both.sum())
            if cnt < 20:
                continue
            cov_lag = float(np.mean(grid[:, y_s1, x_s1][:, both] * grid[:, y_s2, x_s2][:, both]))
            r_lag = cov_lag / max(var_r, 1e-12)
            sum_r2 += max(0.0, r_lag * r_lag - 1.0 / (9.0 * cnt))
    P_eff = float(max(5.0, min(P, P / sum_r2)))
    r_lat_1 = 0.0
    both_x = mask_2d[:, 1:] & mask_2d[:, :-1]
    if both_x.sum() >= 20:
        r_lat_1 = float(np.mean(grid[:, :, 1:][:, both_x] * grid[:, :, :-1][:, both_x]) / max(var_r, 1e-12))
    r_lat_1 = max(0.0, min(0.95, r_lat_1))

    return dict(sigma2=sigma2_hat, rho_z=rho_z, Sz=Sz, Sz_inv=Sz_inv,
                w_eigs=w_eigs, P=P, P_eff=P_eff, sum_r2=sum_r2, r_lat_1=r_lat_1)


def make_spatial_blocks(mask_2d):
    iy, ix = np.nonzero(mask_2d)
    yc, xc = iy.mean(), ix.mean()
    dy, dx = iy - yc, ix - xc
    r = np.hypot(dy, dx)
    ang = np.arctan2(dy, dx)
    if len(iy) < 60:
        n_ang = max(4, len(iy) // 10)
        b_id = np.clip(np.floor((ang + np.pi) / (2 * np.pi) * n_ang).astype(int), 0, n_ang - 1)
    else:
        r_med = np.quantile(r, 1.0 / 3.0)
        inner = r <= r_med
        b_id = np.empty(len(iy), dtype=int)
        b_id[inner] = np.clip(np.floor((ang[inner] + np.pi) / (2 * np.pi) * 4).astype(int), 0, 3)
        b_id[~inner] = 4 + np.clip(np.floor((ang[~inner] + np.pi) / (2 * np.pi) * 8).astype(int), 0, 7)
    uniq, inv = np.unique(b_id, return_inverse=True)
    return inv, len(uniq)


class PrefilteredField:
    """Precomputed cubic spline + strict 4x4 support mask for fast repeated shifts."""
    def __init__(self, img, valid_mask):
        self.img = img
        self.valid_mask = valid_mask
        self.H, self.W = img.shape
        fill_val = float(np.nanmean(img[valid_mask])) if valid_mask.any() else 0.0
        clean = np.where(valid_mask, img, fill_val)
        self.spline = ndi.spline_filter(clean, order=3, mode="nearest")
        self.eroded_f = ndi.binary_erosion(
            valid_mask, structure=np.ones((3, 3), dtype=bool), border_value=0
        ).astype(float)

    def shift_at_coords(self, iy, ix, dy_pix, dx_pix):
        """Evaluate img(y - dy_pix, x - dx_pix) at specific integer pixel indices (iy, ix)
        with strict full cubic footprint verification."""
        cy = iy.astype(float) - dy_pix
        cx = ix.astype(float) - dx_pix
        is_int = (abs(dy_pix - round(dy_pix)) < 1e-9) and (abs(dx_pix - round(dx_pix)) < 1e-9)
        if is_int:
            sy = iy - int(round(dy_pix))
            sx = ix - int(round(dx_pix))
            in_b = (sy >= 0) & (sy < self.H) & (sx >= 0) & (sx < self.W)
            sy_c = np.clip(sy, 0, self.H - 1)
            sx_c = np.clip(sx, 0, self.W - 1)
            full = in_b & self.valid_mask[sy_c, sx_c]
            vals = np.where(full, self.img[sy_c, sx_c], np.nan)
            return vals, full
        wf = ndi.map_coordinates(self.eroded_f, [cy, cx], order=1, mode="constant", cval=0.0)
        full = wf >= (1.0 - 1e-10)
        vals = ndi.map_coordinates(self.spline, [cy, cx], order=3, mode="nearest", prefilter=False)
        return np.where(full, vals, np.nan), full


def blur_2d_strict(arr, mask, sig):
    if abs(sig) < 1e-4:
        return arr, mask, 1.0
    r = int(math.ceil(2.0 * abs(sig)))
    m_out = ndi.binary_erosion(mask, structure=np.ones((2 * r + 1, 2 * r + 1), dtype=bool), border_value=0)
    fill_val = float(np.nanmean(arr[mask])) if mask.any() else 0.0
    out = ndi.gaussian_filter(np.where(mask, arr, fill_val), sigma=abs(sig), mode="nearest")
    k_rad = int(math.ceil(3.0 * abs(sig)))
    kx = np.exp(-0.5 * (np.arange(-k_rad, k_rad + 1) / abs(sig)) ** 2)
    kx /= kx.sum()
    v_scale = float(np.sum(kx ** 2) ** 2)
    return np.where(m_out, out, np.nan), m_out, v_scale


# ---------------------------------------------------------------------------
# 3. Method 1: Noise-Aware Forward Model Profiling (M1_ProfileForward)
# ---------------------------------------------------------------------------

def gls_unmix_tilted(cube, mask_2d, sub_ay, sub_ax, Sz_inv, w, z0, ty, tx, return_maps=True):
    H, W = mask_2d.shape
    Y_coord = (sub_ay[:, None] - sub_ay.mean()) / 100.0
    X_coord = (sub_ax[None, :] - sub_ax.mean()) / 100.0
    iy, ix = np.nonzero(mask_2d)
    Y_mat = cube[:, iy, ix]
    zs = z0 + ty * Y_coord[iy, 0] + tx * X_coord[0, ix]
    G = np.tanh((Z_AX[:, None] - zs[None, :]) / (2.0 * w))

    one = np.ones(12)
    S1 = Sz_inv @ one
    s11 = float(one @ S1)
    SG = Sz_inv @ G
    s12 = S1 @ G
    s22 = np.sum(G * SG, axis=0)
    det = np.maximum(s11 * s22 - s12 * s12, 1e-12)

    r1 = S1 @ Y_mat
    r2 = np.sum(SG * Y_mat, axis=0)
    M_hat = (s22 * r1 - s12 * r2) / det
    D_hat = (-s12 * r1 + s11 * r2) / det

    SY = Sz_inv @ Y_mat
    y_quad = np.sum(Y_mat * SY, axis=0)
    fit_quad = M_hat * r1 + D_hat * r2
    rss_white = float(np.sum(np.maximum(y_quad - fit_quad, 0.0)))

    if not return_maps:
        return rss_white

    vMM = float(np.mean(s22 / det))
    vDD = float(np.mean(s11 / det))
    vMD = float(np.mean(-s12 / det))
    Omega = np.array([[vMM + vDD - 2 * vMD, vMM - vDD],
                      [vMM - vDD, vMM + vDD + 2 * vMD]], dtype=float)
    M_map = np.full((H, W), np.nan)
    D_map = np.full((H, W), np.nan)
    M_map[iy, ix] = M_hat
    D_map[iy, ix] = D_hat
    return M_map, D_map, rss_white, Omega, (vMM, vDD, vMD)


def run_method1_profile_forward(obs, cfg=None):
    cfg = DEFAULT_CONFIG_M1 if cfg is None else cfg
    ext = extract_disk_cube(obs, max_shift_um=cfg["max_shift_um"])
    counts = ext["counts"]
    n_elig, n_ret = counts["eligible"], counts["retained"]

    def make_out(decision, reason, diag=None):
        return dict(decision=decision, reason=reason, counts=counts, diag=diag or {})

    # Order-statistic coverage gate on fixed original eligible landmarks
    if n_elig == 0 or (n_ret / max(n_elig, 1)) <= 0.50 or n_ret < 40:
        return make_out("ABSTAIN", "insufficient_landmark_coverage",
                        dict(coverage=n_ret / max(n_elig, 1)))

    cube = ext["cube"]
    full_12 = ext["full_12"]
    ret_mask = ext["retained_mask"]
    sub_ay, sub_ax = ext["sub_ay"], ext["sub_ax"]
    dy_um, dx_um = ext["dy_um"], ext["dx_um"]
    py_um, px_um = ext["proposal_um"]
    ry_ret, rx_ret = np.nonzero(ret_mask)

    Y_disk = cube[:, ret_mask]
    nm = estimate_noise_model(Y_disk, ret_mask)
    Sz_inv = nm["Sz_inv"]
    P, P_eff = nm["P"], nm["P_eff"]
    dof_scale = P_eff / P
    r1 = nm["r_lat_1"]

    lam1, lam2, lam3 = nm["w_eigs"][0], nm["w_eigs"][1], nm["w_eigs"][2]
    mp_edge = (1.0 + math.sqrt(12.0 / max(P_eff, 5.0))) ** 2
    if lam1 < max(cfg["sig_eig_factor"] * mp_edge, 2.2):
        return make_out("ABSTAIN", "no_coherent_signal_noise_only",
                        dict(lam1=lam1, lam2=lam2, lam3=lam3, mp_edge=mp_edge, rho_z=nm["rho_z"], P_eff=P_eff))

    # First check centered odd-mode signal (at w=1.0, z0=0, tilt=0) BEFORE fitting free z0/tilt
    # so zero-odd-signal identity cases (true0) do not overfit z0 onto pure noise!
    _, D_c0, rss_c0, _, (_, vDD_c0, _) = gls_unmix_tilted(
        cube, ret_mask, sub_ay, sub_ax, Sz_inv, 1.0, 0.0, 0.0, 0.0
    )
    odd_F_c0 = float(np.var(D_c0[ret_mask])) / max(vDD_c0, 1e-12)
    odd_z_c0 = (odd_F_c0 - 1.0) / math.sqrt(2.0 / max(P_eff, 5.0))

    # Fit tilted 2-layer logistic model on ret_mask
    w_grid = np.array([0.25, 0.5, 0.9, 1.5, 2.5, 4.5])
    z0_grid = np.array([-1.5, 0.0, 1.5])
    best_rss, best_init = np.inf, (1.0, 0.0)
    for wc in w_grid:
        for zc in z0_grid:
            rc = gls_unmix_tilted(cube, ret_mask, sub_ay, sub_ax, Sz_inv, wc, zc, 0.0, 0.0, return_maps=False)
            if rc < best_rss:
                best_rss, best_init = rc, (wc, zc)

    def obj_theta(u):
        return gls_unmix_tilted(cube, ret_mask, sub_ay, sub_ax, Sz_inv,
                                math.exp(u[0]), u[1], u[2], u[3], return_maps=False)

    bounds = [(math.log(cfg["w_min"]), math.log(cfg["w_max"])), (-2.8, 2.8), (-2.5, 2.5), (-2.5, 2.5)]
    res_th = optimize.minimize(
        obj_theta, x0=[math.log(best_init[0]), best_init[1], 0.0, 0.0],
        method="L-BFGS-B", bounds=bounds, options={"maxiter": 35, "ftol": 1e-5}
    )
    w_hat = math.exp(float(res_th.x[0]))
    z0_hat, ty_hat, tx_hat = float(res_th.x[1]), float(res_th.x[2]), float(res_th.x[3])
    rss_best = float(res_th.fun)

    # 2-layer logistic goodness-of-fit gate (catches copied_mean, copy_A, copy_B, third_layer!)
    gof_ratio = rss_best / (10.0 * P)
    gof_se = math.sqrt(2.0 / max(10.0 * P_eff, 10.0))
    gof_z = (gof_ratio - 1.0) / gof_se
    if gof_z > cfg["gof_z_max"]:
        return make_out("ABSTAIN", "two_layer_model_violation",
                        dict(gof_ratio=gof_ratio, gof_z=gof_z, w_hat=w_hat, z0_hat=z0_hat, lam3=lam3))

    # Check whether odd signal is actually present (fixing z0=0, tilt=0 if pure identity!)
    is_zero_odd = (odd_z_c0 < 2.2) and (dof_scale * (rss_c0 - rss_best) < 6.0)
    if is_zero_odd:
        z0_hat, ty_hat, tx_hat = 0.0, 0.0, 0.0
        w_hat = 1.0
        ws_eval = [1.0, cfg["w_max"]]  # evaluate identity AND conservative external w_max bound!
    else:
        if abs(z0_hat) > 2.6:
            return make_out("ABSTAIN", "interface_near_slab_boundary", dict(z0_hat=z0_hat, w_hat=w_hat))
        w_cand_grid = np.geomspace(cfg["w_min"], cfg["w_max"], 11)
        ws_in = []
        for wc in w_cand_grid:
            rss_wc = gls_unmix_tilted(cube, ret_mask, sub_ay, sub_ax, Sz_inv, wc, z0_hat, ty_hat, tx_hat, return_maps=False)
            if dof_scale * (rss_wc - rss_best) <= cfg["prof_lr_thresh"]:
                ws_in.append(float(wc))
        if not ws_in:
            ws_in = [w_hat]
        ws_eval = sorted(set([ws_in[0], w_hat, ws_in[-1]]))

    H, W = full_12.shape
    max_ly = int(math.ceil(cfg["max_shift_um"] / dy_um))
    max_lx = int(math.ceil(cfg["max_shift_um"] / dx_um))
    y_min, y_max = int(ry_ret.min()), int(ry_ret.max()) + 1
    x_min, x_max = int(rx_ret.min()), int(rx_ret.max()) + 1
    m_sub = ret_mask[y_min:y_max, x_min:x_max]

    def eval_at_w(w_val):
        M_f, D_f, _, Om, _ = gls_unmix_tilted(
            cube, full_12, sub_ay, sub_ax, Sz_inv, w_val, z0_hat, ty_hat, tx_hat
        )
        A_f = M_f - D_f
        B_f = M_f + D_f
        wAA, wAB, wBB = Om[0, 0], Om[0, 1], Om[1, 1]

        # Fast integer-lag coarse search
        A0 = np.where(full_12, A_f, 0.0)
        B0 = np.where(full_12, B_f, 0.0)
        B_sub = B0[y_min:y_max, x_min:x_max][m_sub]

        best_rho = -np.inf
        best_lag = (0, 0)
        for ly in range(-max_ly, max_ly + 1):
            if y_min - ly < 0 or y_max - ly > H:
                continue
            for lx in range(-max_lx, max_lx + 1):
                if (ly * dy_um) ** 2 + (lx * dx_um) ** 2 > (cfg["max_shift_um"] + 4.0) ** 2:
                    continue
                if x_min - lx < 0 or x_max - lx > W:
                    continue
                mA = full_12[y_min - ly:y_max - ly, x_min - lx:x_max - lx][m_sub]
                if mA.sum() < 0.75 * P:
                    continue
                Av = A0[y_min - ly:y_max - ly, x_min - lx:x_max - lx][m_sub][mA]
                Bv = B_sub[mA]
                Ac = Av - Av.mean(); Bc = Bv - Bv.mean()
                rn = (r1 ** math.hypot(ly, lx)) if (ly != 0 or lx != 0) else 1.0
                cov_s = float(np.mean(Ac * Bc)) - wAB * rn
                vAs = max(float(np.mean(Ac ** 2)) - wAA, 1e-4)
                vBs = max(float(np.mean(Bc ** 2)) - wBB, 1e-4)
                rho = cov_s / math.sqrt(vAs * vBs)
                if rho > best_rho:
                    best_rho, best_lag = rho, (ly, lx)

        # Select relative lateral blur sig_b symmetrically in {-1.1, -0.7, 0.0, +0.7, +1.1}
        def prep_blur(sb):
            if sb > 1e-4:
                Au, mAu, vAsc = blur_2d_strict(A_f, full_12, sb)
                Bu, mBu, vBsc = B_f, full_12, 1.0
            elif sb < -1e-4:
                Au, mAu, vAsc = A_f, full_12, 1.0
                Bu, mBu, vBsc = blur_2d_strict(B_f, full_12, -sb)
            else:
                Au, mAu, vAsc = A_f, full_12, 1.0
                Bu, mBu, vBsc = B_f, full_12, 1.0
            return PrefilteredField(Au, mAu), vAsc, Bu, mBu, vBsc

        def eval_Q_pref(pfA, vAsc, Bu, mBu, vBsc, sb, dyp, dxp):
            av_all, msh_all = pfA.shift_at_coords(ry_ret, rx_ret, dyp, dxp)
            keep = msh_all & mBu[ry_ret, rx_ret]
            cnt = int(keep.sum())
            if cnt < 0.5 * n_elig or cnt < 30:
                return 1e6, -1.0, 1.0, cnt, 1.0, None
            av = av_all[keep]
            bv = Bu[ry_ret[keep], rx_ret[keep]]
            ac = av - av.mean(); bc = bv - bv.mean()
            var_nA = wAA * vAsc; var_nB = wBB * vBsc
            d_vox = math.hypot(dyp, dxp)
            r_cross = (r1 ** d_vox) if d_vox > 1e-6 else 1.0
            if abs(sb) > 1e-4:
                r_cross *= math.exp(-0.25 * (d_vox ** 2) / (abs(sb) ** 2 + 0.5)) * math.sqrt(min(vAsc, vBsc))
            cov_nAB = wAB * r_cross
            vAs = max(float(np.mean(ac ** 2)) - var_nA, 1e-4)
            vBs = max(float(np.mean(bc ** 2)) - var_nB, 1e-4)
            rho = (float(np.mean(ac * bc)) - cov_nAB) / math.sqrt(vAs * vBs)
            kappa = float(np.clip(math.sqrt(vBs / vAs), 0.5, 2.0))
            resid = bc - kappa * ac
            v_noise = max(var_nB + (kappa ** 2) * var_nA - 2.0 * kappa * cov_nAB, 1e-8)
            Q = float(np.mean(resid ** 2)) / v_noise
            unexpl = max(0.0, float(np.mean(resid ** 2)) - v_noise) / max(vBs + (kappa ** 2) * vAs, 1e-4)
            return Q, rho, kappa, cnt, unexpl, keep

        best_sb, best_sc, best_prep = 0.0, np.inf, None
        for sb in (0.0, 0.7, -0.7, 1.1, -1.1):
            pack = prep_blur(sb)
            Qv, _, _, _, _, _ = eval_Q_pref(*pack, sb, float(best_lag[0]), float(best_lag[1]))
            sc = Qv + (0.08 if abs(sb) > 0 else 0.0)
            if sc < best_sc:
                best_sc, best_sb, best_prep = sc, sb, pack

        pfA, vAsc, Bu, mBu, vBsc = best_prep
        res_d = optimize.minimize(
            lambda v: eval_Q_pref(pfA, vAsc, Bu, mBu, vBsc, best_sb, float(v[0]), float(v[1]))[0],
            x0=[float(best_lag[0]), float(best_lag[1])],
            method="Nelder-Mead",
            options={"xatol": 0.015, "fatol": 1e-4, "maxiter": 60},
        )
        dy_p, dx_p = float(res_d.x[0]), float(res_d.x[1])
        Q_opt, rho_opt, kappa_opt, n_fit, unexpl, keep_opt = eval_Q_pref(
            pfA, vAsc, Bu, mBu, vBsc, best_sb, dy_p, dx_p
        )
        if keep_opt is None:
            return None

        # Fast spatial block-clustered sandwich covariance using prefiltered spline
        eps_fd = 0.20
        a0_v, m0 = pfA.shift_at_coords(ry_ret, rx_ret, dy_p, dx_p)
        apy_v, mpy = pfA.shift_at_coords(ry_ret, rx_ret, dy_p + eps_fd, dx_p)
        amy_v, mmy = pfA.shift_at_coords(ry_ret, rx_ret, dy_p - eps_fd, dx_p)
        apx_v, mpx = pfA.shift_at_coords(ry_ret, rx_ret, dy_p, dx_p + eps_fd)
        amx_v, mmx = pfA.shift_at_coords(ry_ret, rx_ret, dy_p, dx_p - eps_fd)
        kf = m0 & mpy & mmy & mpx & mmx & mBu[ry_ret, rx_ret]
        n_fd = int(kf.sum())
        if n_fd < 30:
            return None

        a0 = a0_v[kf] - a0_v[kf].mean()
        b0 = Bu[ry_ret[kf], rx_ret[kf]]
        b0 = b0 - b0.mean()
        r0 = b0 - kappa_opt * a0
        J = np.column_stack([
            -kappa_opt * (apy_v[kf] - amy_v[kf]) / (2 * eps_fd),
            -kappa_opt * (apx_v[kf] - amx_v[kf]) / (2 * eps_fd),
        ])
        m_fd_2d = np.zeros_like(ret_mask)
        m_fd_2d[ry_ret[kf], rx_ret[kf]] = True
        b_ids, G = make_spatial_blocks(m_fd_2d)
        H_mat = (J.T @ J) / n_fd
        meat = np.zeros((2, 2))
        for b in range(G):
            mb = b_ids == b
            gb = (J[mb].T @ r0[mb]) / n_fd
            meat += np.outer(gb, gb)
        try:
            H_inv = linalg.inv(H_mat + 1e-6 * np.eye(2))
            cov_pix = (G / max(G - 1, 1)) * (H_inv @ meat @ H_inv)
        except linalg.LinAlgError:
            cov_pix = np.eye(2) * 100.0

        ey_um = dy_p * dy_um - py_um
        ex_um = dx_p * dx_um - px_um
        sc_m = np.diag([dy_um, dx_um])
        cov_um = (cfg["se_scale"] ** 2) * (sc_m @ cov_pix @ sc_m)

        r_hat = math.hypot(ey_um, ex_um)
        t_crit = float(stats.t.ppf(0.975, df=max(G - 1, 2)))
        f_crit = math.sqrt(2.0 * float(stats.f.ppf(0.95, 2, max(G - 2, 2))))
        eig_c = np.maximum(linalg.eigvalsh(0.5 * (cov_um + cov_um.T)), 1e-6)
        max_axis = f_crit * math.sqrt(float(eig_c.max()))
        if r_hat > 1e-6:
            u_vec = np.array([ey_um / r_hat, ex_um / r_hat])
            se_r = math.sqrt(max(float(u_vec @ cov_um @ u_vec), 1e-6))
            ci_lo = max(0.0, r_hat - t_crit * se_r)
            ci_hi = r_hat + t_crit * se_r
            d_m2 = float(np.array([ey_um, ex_um]) @ linalg.inv(cov_um + 1e-6 * np.eye(2)) @ np.array([ey_um, ex_um]))
            if d_m2 <= f_crit ** 2:
                ci_lo = 0.0
                ci_hi = max(ci_hi, r_hat + max_axis)
        else:
            se_r = math.sqrt(float(eig_c.max()))
            ci_lo, ci_hi = 0.0, max_axis

        Q_z = (Q_opt - 1.0) / math.sqrt(2.0 / max(P_eff, 5.0))
        return dict(w=w_val, r_hat=r_hat, ey_um=ey_um, ex_um=ex_um, se_r=se_r,
                    ci_lo=ci_lo, ci_hi=ci_hi, rho_opt=rho_opt, Q_opt=Q_opt,
                    Q_z=Q_z, unexpl_frac=unexpl, sig_b=best_sb, n_fit=n_fit, G=G)

    evals = [e for e in (eval_at_w(wc) for wc in ws_eval) if e is not None]
    if not evals:
        return make_out("ABSTAIN", "insufficient_shift_footprint")

    ev_best = min(evals, key=lambda e: abs(e["w"] - w_hat))
    counts["final_fitted"] = ev_best["n_fit"]
    if (ev_best["n_fit"] / max(n_elig, 1)) <= 0.50:
        return make_out("ABSTAIN", "insufficient_final_footprint_coverage")

    min_rho = min(e["rho_opt"] for e in evals)
    ci_lo_prof = min(e["ci_lo"] for e in evals)
    ci_hi_prof = max(e["ci_hi"] for e in evals)

    diag = dict(
        w_hat=w_hat, z0_hat=z0_hat, ty_hat=ty_hat, tx_hat=tx_hat,
        w_conf_lo=ws_eval[0], w_conf_hi=ws_eval[-1],
        gof_ratio=gof_ratio, gof_z=gof_z, odd_z_c0=odd_z_c0, is_zero_odd=is_zero_odd,
        r_hat=ev_best["r_hat"], ey_um=ev_best["ey_um"], ex_um=ev_best["ex_um"],
        se_r=ev_best["se_r"], ci_lo=ci_lo_prof, ci_hi=ci_hi_prof,
        rho_opt=ev_best["rho_opt"], min_rho=min_rho,
        Q_opt=ev_best["Q_opt"], Q_z=ev_best["Q_z"], unexpl_frac=ev_best["unexpl_frac"],
        sig_b=ev_best["sig_b"], rho_z=nm["rho_z"], P_eff=P_eff,
    )

    if min_rho < cfg["rho_min"] or ev_best["unexpl_frac"] > cfg["max_unexpl_frac"]:
        return make_out("ABSTAIN", "no_correspondence_or_shared_signal_only", diag)
    if ci_hi_prof <= 25.0:
        return make_out("SUPPORT", "correspondence_within_25um", diag)
    if ci_lo_prof > 25.0:
        return make_out("CONTRADICT", "displaced_correspondence_gt_25um", diag)
    return make_out("ABSTAIN", "interval_straddles_25um", diag)


# ---------------------------------------------------------------------------
# 4. Method 2: Withheld-Depth & Lateral-Fold Disjoint Cross-Prediction
# ---------------------------------------------------------------------------

def pava_inc(v):
    blocks = [[float(val), 1] for val in v]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            tw = blocks[i][1] + blocks[i + 1][1]
            avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / tw
            blocks[i] = [avg, tw]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out = []
    for val, c in blocks:
        out.extend([val] * c)
    return np.array(out, dtype=float)


def run_method2_withheld_crosspred(obs, cfg=None):
    cfg = DEFAULT_CONFIG_M2 if cfg is None else cfg
    ext = extract_disk_cube(obs, max_shift_um=cfg["max_shift_um"])
    counts = ext["counts"]
    n_elig, n_ret = counts["eligible"], counts["retained"]

    def make_out(decision, reason, diag=None):
        return dict(decision=decision, reason=reason, counts=counts, diag=diag or {})

    if n_elig == 0 or (n_ret / max(n_elig, 1)) <= 0.50 or n_ret < 40:
        return make_out("ABSTAIN", "insufficient_landmark_coverage",
                        dict(coverage=n_ret / max(n_elig, 1)))

    cube = ext["cube"]
    full_12 = ext["full_12"]
    ret_mask = ext["retained_mask"]
    dy_um, dx_um = ext["dy_um"], ext["dx_um"]
    py_um, px_um = ext["proposal_um"]
    H, W = full_12.shape

    ry_ret, rx_ret = np.nonzero(ret_mask)
    P = len(ry_ret)
    yc, xc = ry_ret.mean(), rx_ret.mean()
    quad = ((ry_ret >= yc).astype(int) * 2 + (rx_ret >= xc).astype(int))

    Y_disk = cube[:, ret_mask]
    nm = estimate_noise_model(Y_disk, ret_mask)
    Sz = nm["Sz"]
    P_eff = nm["P_eff"]
    r1 = nm["r_lat_1"]

    w_m1 = np.zeros(12); w_m1[P1_IDX] = 1.0 / 6.0
    w_m2 = np.zeros(12); w_m2[P2_IDX] = 1.0 / 6.0
    var_m1_n = float(w_m1 @ Sz @ w_m1)
    var_m2_n = float(w_m2 @ Sz @ w_m2)
    cov_p2_m1_n = Sz[P2_IDX, :] @ w_m1
    r2_noise_const = float(np.mean((cov_p2_m1_n ** 2) / (np.diag(Sz)[P2_IDX] * var_m1_n)))

    z_p1 = Z_AX[P1_IDX]; z_p2 = Z_AX[P2_IDX]
    u_odd1 = z_p1 / np.linalg.norm(z_p1)
    u_odd2 = z_p2 / np.linalg.norm(z_p2)
    w_d1 = np.zeros(12); w_d1[P1_IDX] = u_odd1
    w_d2 = np.zeros(12); w_d2[P2_IDX] = u_odd2
    var_d1_n = float(w_d1 @ Sz @ w_d1)
    var_d2_n = float(w_d2 @ Sz @ w_d2)
    cov_d1d2_n = float(w_d1 @ Sz @ w_d2)

    # 4-fold lateral CV across reflection-symmetric disjoint depth sets P1 <-> P2
    sse_null = sse_const = sse_mono = sse_free = 0.0
    for q in range(4):
        te = quad == q; tr = ~te
        if te.sum() < 5 or tr.sum() < 15:
            continue
        for src_idx, dst_idx, u_odd in [(P1_IDX, P2_IDX, u_odd1), (P2_IDX, P1_IDX, u_odd2)]:
            X_tr = Y_disk[src_idx][:, tr]; Y_tr = Y_disk[dst_idx][:, tr]
            X_te = Y_disk[src_idx][:, te]; Y_te = Y_disk[dst_idx][:, te]
            mx = X_tr.mean(axis=1, keepdims=True); my = Y_tr.mean(axis=1, keepdims=True)
            X_tr_c = X_tr - mx; Y_tr_c = Y_tr - my
            X_te_c = X_te - mx; Y_te_c = Y_te - my
            sse_null += float(np.sum(Y_te_c ** 2))

            m_tr = X_tr_c.mean(axis=0); m_te = X_te_c.mean(axis=0)
            beta_c = (Y_tr_c @ m_tr) / max(float(m_tr @ m_tr), 1e-12)
            sse_const += float(np.sum((Y_te_c - beta_c[:, None] * m_te[None, :]) ** 2))

            d_tr = u_odd @ X_tr_c; d_te = u_odd @ X_te_c
            B_2 = linalg.lstsq(np.vstack([m_tr, d_tr]).T, Y_tr_c.T)[0]
            b_inc = pava_inc(B_2[1, :])
            b_dec = -pava_inc(-B_2[1, :])
            e_inc = np.sum((Y_tr_c - (B_2[0, :, None] * m_tr[None, :] + b_inc[:, None] * d_tr[None, :])) ** 2)
            e_dec = np.sum((Y_tr_c - (B_2[0, :, None] * m_tr[None, :] + b_dec[:, None] * d_tr[None, :])) ** 2)
            b_mo = b_inc if e_inc <= e_dec else b_dec
            sse_mono += float(np.sum((Y_te_c - (B_2[0, :, None] * m_te[None, :] + b_mo[:, None] * d_te[None, :])) ** 2))

            B_f = linalg.lstsq(X_tr_c.T, Y_tr_c.T)[0]
            sse_free += float(np.sum((Y_te_c - B_f.T @ X_te_c) ** 2))

    r2_const = 1.0 - sse_const / max(sse_null, 1e-12)
    r2_mono = 1.0 - sse_mono / max(sse_null, 1e-12)
    r2_free = 1.0 - sse_free / max(sse_null, 1e-12)
    delta_r2_nonmono = r2_free - r2_mono

    mp_edge = (1.0 + math.sqrt(12.0 / max(P_eff, 5.0))) ** 2
    if (r2_mono - r2_noise_const) < cfg["min_r2_excess"] or nm["w_eigs"][0] < max(cfg["sig_eig_factor"] * mp_edge, 2.2):
        return make_out("ABSTAIN", "no_coherent_signal_noise_only",
                        dict(r2_mono=r2_mono, r2_noise_const=r2_noise_const, lam1=nm["w_eigs"][0], rho_z=nm["rho_z"]))

    if delta_r2_nonmono > cfg["max_delta_r2_nonmono"]:
        return make_out("ABSTAIN", "nonmonotone_or_third_layer_violation",
                        dict(r2_const=r2_const, r2_mono=r2_mono, r2_free=r2_free, delta_r2_nonmono=delta_r2_nonmono))

    D1_all = np.tensordot(u_odd1, cube[P1_IDX], axes=(0, 0))
    D2_all = np.tensordot(u_odd2, cube[P2_IDX], axes=(0, 0))
    M1_all = np.mean(cube[P1_IDX], axis=0)
    M2_all = np.mean(cube[P2_IDX], axis=0)

    d1v = D1_all[ret_mask]; d1v = d1v - d1v.mean()
    d2v = D2_all[ret_mask]; d2v = d2v - d2v.mean()
    cov_d1d2_sig = float(np.mean(d1v * d2v)) - cov_d1d2_n
    se_cov_d = math.sqrt((var_d1_n * var_d2_n + cov_d1d2_n ** 2) / max(P_eff, 5.0))
    z_odd_cross = cov_d1d2_sig / max(se_cov_d, 1e-12)
    delta_r2_any = r2_free - r2_const

    # Branch B: Zero-odd-signal Identity Confirmation
    r_zero_err = math.hypot(py_um, px_um)
    if z_odd_cross <= cfg["z_odd_id_max"] and delta_r2_any <= cfg["max_id_r2_gain"]:
        cov_m1m2_n = float(w_m1 @ Sz @ w_m2)
        m1v = M1_all[ret_mask]; m1v = m1v - m1v.mean()
        m2v = M2_all[ret_mask]; m2v = m2v - m2v.mean()
        var_m1_s = max(float(np.mean(m1v ** 2)) - var_m1_n, 1e-6)
        var_m2_s = max(float(np.mean(m2v ** 2)) - var_m2_n, 1e-6)
        rho_m1m2 = (float(np.mean(m1v * m2v)) - cov_m1m2_n) / math.sqrt(var_m1_s * var_m2_s)
        g_wmax = np.tanh(Z_AX / (2.0 * cfg["w_max"]))
        c_d1_min = float(w_d1 @ g_wmax); c_d2_min = float(w_d2 @ g_wmax)
        var_D_ub = max(0.0, cov_d1d2_sig + 2.0 * se_cov_d) / max(c_d1_min * c_d2_min, 1e-6)
        rho_id_lb = (var_m1_s - var_D_ub) / max(var_m1_s + var_D_ub, 1e-6)
        gy, gx = np.gradient(np.where(full_12, 0.5 * (M1_all + M2_all), 0.0), dy_um, dx_um)
        grad_rms = math.sqrt(max(float(np.mean(gy[ret_mask] ** 2 + gx[ret_mask] ** 2)) - 2 * var_m1_n / (dy_um ** 2), 1e-6))
        delta_ub = math.sqrt(max(0.0, 8.0 * var_D_ub) / max(grad_rms ** 2, 1e-8))
        ci_lo_id = max(0.0, r_zero_err - delta_ub)
        ci_hi_id = r_zero_err + delta_ub
        diag = dict(branch="identity", r2_const=r2_const, r2_mono=r2_mono, r2_free=r2_free,
                    delta_r2_nonmono=delta_r2_nonmono, z_odd_cross=z_odd_cross,
                    rho_m1m2=rho_m1m2, rho_id_lb=rho_id_lb, r_hat=r_zero_err,
                    ey_um=-py_um, ex_um=-px_um, se_r=delta_ub / 2.0,
                    ci_lo=ci_lo_id, ci_hi=ci_hi_id, P_eff=P_eff, rho_z=nm["rho_z"])
        if rho_m1m2 >= 0.5 and rho_id_lb >= 0.4 and ci_hi_id <= 25.0:
            return make_out("SUPPORT", "withheld_depth_identity_confirmed", diag)
        if rho_m1m2 >= 0.5 and rho_id_lb >= 0.4 and ci_lo_id > 25.0:
            return make_out("CONTRADICT", "identity_contradicts_shifted_proposal", diag)
        return make_out("ABSTAIN", "identity_weak_or_uncertain", diag)

    # Branch A: Pre-filter M1, M2, D1, D2 ONCE for ultra-fast exact cubic shifts!
    pfM1 = PrefilteredField(M1_all, full_12)
    pfM2 = PrefilteredField(M2_all, full_12)
    pfD1 = PrefilteredField(D1_all, full_12)
    pfD2 = PrefilteredField(D2_all, full_12)

    def antisym_eiv_coords(iy_e, ix_e, dyp, dxp, return_arrays=False):
        hy, hx = 0.5 * dyp, 0.5 * dxp
        m1m_v, k1 = pfM1.shift_at_coords(iy_e, ix_e, hy, hx)
        m1p_v, k2 = pfM1.shift_at_coords(iy_e, ix_e, -hy, -hx)
        keep = k1 & k2
        cnt = int(keep.sum())
        if cnt < 30:
            return (-1.0, cnt, None) if return_arrays else (-1.0, cnt)
        d2m_v, _ = pfD2.shift_at_coords(iy_e[keep], ix_e[keep], hy, hx)
        d2p_v, _ = pfD2.shift_at_coords(iy_e[keep], ix_e[keep], -hy, -hx)
        m2m_v, _ = pfM2.shift_at_coords(iy_e[keep], ix_e[keep], hy, hx)
        m2p_v, _ = pfM2.shift_at_coords(iy_e[keep], ix_e[keep], -hy, -hx)
        d1m_v, _ = pfD1.shift_at_coords(iy_e[keep], ix_e[keep], hy, hx)
        d1p_v, _ = pfD1.shift_at_coords(iy_e[keep], ix_e[keep], -hy, -hx)

        dM1 = 0.5 * (m1m_v[keep] - m1p_v[keep]); dM1 -= dM1.mean()
        S2 = 0.5 * (d2m_v + d2p_v); S2 -= S2.mean()
        dM2 = 0.5 * (m2m_v - m2p_v); dM2 -= dM2.mean()
        S1 = 0.5 * (d1m_v + d1p_v); S1 -= S1.mean()

        d_vox = math.hypot(dyp, dxp)
        rn = (r1 ** d_vox) if d_vox > 1e-6 else 1.0
        vn_dM1 = 0.5 * var_m1_n * max(1.0 - rn, 0.0)
        vn_S2 = 0.5 * var_d2_n * (1.0 + rn)
        vn_dM2 = 0.5 * var_m2_n * max(1.0 - rn, 0.0)
        vn_S1 = 0.5 * var_d1_n * (1.0 + rn)

        vs_dM1 = max(float(np.mean(dM1 ** 2)) - vn_dM1, 1e-5)
        vs_S2 = max(float(np.mean(S2 ** 2)) - vn_S2, 1e-5)
        vs_dM2 = max(float(np.mean(dM2 ** 2)) - vn_dM2, 1e-5)
        vs_S1 = max(float(np.mean(S1 ** 2)) - vn_S1, 1e-5)

        r12 = float(np.mean(dM1 * S2)) / math.sqrt(vs_dM1 * vs_S2)
        r21 = float(np.mean(dM2 * S1)) / math.sqrt(vs_dM2 * vs_S1)
        r_eiv = 0.5 * (r12 + r21)
        if return_arrays:
            return r_eiv, cnt, (dM1, S2, dM2, S1, keep, vn_dM1, vn_S2, vn_dM2, vn_S1)
        return r_eiv, cnt

    # Fast integer-slice coarse search
    max_hy = int(math.ceil(0.5 * cfg["max_shift_um"] / dy_um))
    max_hx = int(math.ceil(0.5 * cfg["max_shift_um"] / dx_um))
    y_min, y_max = int(ry_ret.min()), int(ry_ret.max()) + 1
    x_min, x_max = int(rx_ret.min()), int(rx_ret.max()) + 1
    m_sub = ret_mask[y_min:y_max, x_min:x_max]
    M1z = np.where(full_12, M1_all, 0.0); M2z = np.where(full_12, M2_all, 0.0)
    D1z = np.where(full_12, D1_all, 0.0); D2z = np.where(full_12, D2_all, 0.0)

    def fast_coarse(eval_sub):
        br, bl = -1.0, (2.0, 0.0)
        for hy in range(-max_hy, max_hy + 1):
            if y_min - abs(hy) < 0 or y_max + abs(hy) > H:
                continue
            for hx in range(-max_hx, max_hx + 1):
                if hy == 0 and hx == 0:
                    continue
                if (2 * hy * dy_um) ** 2 + (2 * hx * dx_um) ** 2 > (cfg["max_shift_um"] + 6.0) ** 2:
                    continue
                if x_min - abs(hx) < 0 or x_max + abs(hx) > W:
                    continue
                mm = (full_12[y_min - hy:y_max - hy, x_min - hx:x_max - hx] &
                      full_12[y_min + hy:y_max + hy, x_min + hx:x_max + hx] & eval_sub)
                if mm.sum() < 30:
                    continue
                dM1 = 0.5 * (M1z[y_min - hy:y_max - hy, x_min - hx:x_max - hx][mm] -
                             M1z[y_min + hy:y_max + hy, x_min + hx:x_max + hx][mm])
                S2 = 0.5 * (D2z[y_min - hy:y_max - hy, x_min - hx:x_max - hx][mm] +
                            D2z[y_min + hy:y_max + hy, x_min + hx:x_max + hx][mm])
                dM2 = 0.5 * (M2z[y_min - hy:y_max - hy, x_min - hx:x_max - hx][mm] -
                             M2z[y_min + hy:y_max + hy, x_min + hx:x_max + hx][mm])
                S1 = 0.5 * (D1z[y_min - hy:y_max - hy, x_min - hx:x_max - hx][mm] +
                            D1z[y_min + hy:y_max + hy, x_min + hx:x_max + hx][mm])
                dM1 -= dM1.mean(); S2 -= S2.mean(); dM2 -= dM2.mean(); S1 -= S1.mean()
                rn = r1 ** (2.0 * math.hypot(hy, hx))
                r12 = float(np.mean(dM1 * S2)) / math.sqrt(
                    max(float(np.mean(dM1 ** 2)) - 0.5 * var_m1_n * (1 - rn), 1e-5) *
                    max(float(np.mean(S2 ** 2)) - 0.5 * var_d2_n * (1 + rn), 1e-5))
                r21 = float(np.mean(dM2 * S1)) / math.sqrt(
                    max(float(np.mean(dM2 ** 2)) - 0.5 * var_m2_n * (1 - rn), 1e-5) *
                    max(float(np.mean(S1 ** 2)) - 0.5 * var_d1_n * (1 + rn), 1e-5))
                rv = 0.5 * (r12 + r21)
                if rv > br:
                    br, bl = rv, (float(2 * hy), float(2 * hx))
        return br, bl

    _, best_lag = fast_coarse(m_sub)
    res_m2 = optimize.minimize(
        lambda v: -antisym_eiv_coords(ry_ret, rx_ret, float(v[0]), float(v[1]))[0],
        x0=[best_lag[0], best_lag[1]],
        method="Nelder-Mead",
        options={"xatol": 0.02, "fatol": 1e-4, "maxiter": 65},
    )
    dy_hat, dx_hat = float(res_m2.x[0]), float(res_m2.x[1])
    r_opt, n_fit, arrs = antisym_eiv_coords(ry_ret, rx_ret, dy_hat, dx_hat, return_arrays=True)
    counts["final_fitted"] = n_fit
    if n_fit / max(n_elig, 1) <= 0.50 or arrs is None:
        return make_out("ABSTAIN", "insufficient_final_footprint_coverage")

    dM1_a, S2_a, dM2_a, S1_a, keep_opt, vn_dM1, vn_S2, vn_dM2, vn_S1 = arrs
    ry_b, rx_b = ry_ret[keep_opt], rx_ret[keep_opt]
    quad_b = ((ry_b >= yc).astype(int) * 2 + (rx_b >= xc).astype(int))

    # 4-fold lateral CV out-of-sample test against shared-signal competitor
    oos_sse_shared = oos_sse_shift = 0.0
    oos_corrs = []
    fold_deltas = []
    for q in range(4):
        te_m = quad_b == q
        tr_m = ~te_m
        if te_m.sum() < 15 or tr_m.sum() < 30:
            continue
        q_sub = np.zeros_like(m_sub)
        q_sub[ry_b[tr_m] - y_min, rx_b[tr_m] - x_min] = True
        _, bl_q = fast_coarse(q_sub)
        rq = optimize.minimize(
            lambda v: -antisym_eiv_coords(ry_b[tr_m], rx_b[tr_m], float(v[0]), float(v[1]))[0],
            x0=[bl_q[0], bl_q[1]],
            method="Nelder-Mead",
            options={"xatol": 0.04, "fatol": 2e-4, "maxiter": 45},
        )
        dy_q, dx_q = float(rq.x[0]), float(rq.x[1])
        fold_deltas.append((dy_q * dy_um - py_um, dx_q * dx_um - px_um))
        _, _, tr_a = antisym_eiv_coords(ry_b[tr_m], rx_b[tr_m], dy_q, dx_q, return_arrays=True)
        r_te, _, te_a = antisym_eiv_coords(ry_b[te_m], rx_b[te_m], dy_q, dx_q, return_arrays=True)
        if tr_a is None or te_a is None:
            continue
        oos_corrs.append(r_te)
        ry_tr_u, rx_tr_u = ry_b[tr_m][tr_a[4]], rx_b[tr_m][tr_a[4]]
        ry_te_u, rx_te_u = ry_b[te_m][te_a[4]], rx_b[te_m][te_a[4]]
        m1_tr0 = M1_all[ry_tr_u, rx_tr_u]; m1_tr0 -= m1_tr0.mean()
        m1_te0 = M1_all[ry_te_u, rx_te_u]; m1_te0 -= m1_te0.mean()
        m2_tr0 = M2_all[ry_tr_u, rx_tr_u]; m2_tr0 -= m2_tr0.mean()
        m2_te0 = M2_all[ry_te_u, rx_te_u]; m2_te0 -= m2_te0.mean()
        for mt0, dmt, st, mte0, dmte, ste in [
            (m1_tr0, tr_a[0], tr_a[1], m1_te0, te_a[0], te_a[1]),
            (m2_tr0, tr_a[2], tr_a[3], m2_te0, te_a[2], te_a[3]),
        ]:
            b0 = float(mt0 @ st) / max(float(mt0 @ mt0), 1e-12)
            oos_sse_shared += float(np.sum((ste - b0 * mte0) ** 2))
            coef = linalg.lstsq(np.column_stack([mt0, dmt]), st)[0]
            if coef[1] < 0:
                coef = np.array([b0, 0.0])
            oos_sse_shift += float(np.sum((ste - np.column_stack([mte0, dmte]) @ coef) ** 2))

    oos_gain = 1.0 - oos_sse_shift / max(oos_sse_shared, 1e-12)
    mean_oos_r = float(np.mean(oos_corrs)) if oos_corrs else -1.0

    # 3x3 Scale-aware spatial block-clustered sandwich covariance for (dy, dx, b)
    b1 = math.sqrt(max(float(np.mean(S2_a ** 2)) - vn_S2, 1e-5) / max(float(np.mean(dM1_a ** 2)) - vn_dM1, 1e-5))
    b2 = math.sqrt(max(float(np.mean(S1_a ** 2)) - vn_S1, 1e-5) / max(float(np.mean(dM2_a ** 2)) - vn_dM2, 1e-5))
    b_avg = 0.5 * (b1 + b2)

    eps_fd = 0.25
    # Common valid FD subset on (ry_b, rx_b)
    _, _, apy = antisym_eiv_coords(ry_b, rx_b, dy_hat + eps_fd, dx_hat, return_arrays=True)
    _, _, amy = antisym_eiv_coords(ry_b, rx_b, dy_hat - eps_fd, dx_hat, return_arrays=True)
    _, _, apx = antisym_eiv_coords(ry_b, rx_b, dy_hat, dx_hat + eps_fd, return_arrays=True)
    _, _, amx = antisym_eiv_coords(ry_b, rx_b, dy_hat, dx_hat - eps_fd, return_arrays=True)
    if any(a is None for a in (apy, amy, apx, amx)):
        return make_out("ABSTAIN", "fd_footprint_unavailable")
    k_fd = apy[4] & amy[4] & apx[4] & amx[4]
    n_fd = int(k_fd.sum())
    if n_fd < 30:
        return make_out("ABSTAIN", "fd_footprint_too_small")
    ry_f, rx_f = ry_b[k_fd], rx_b[k_fd]
    _, _, a0 = antisym_eiv_coords(ry_f, rx_f, dy_hat, dx_hat, return_arrays=True)
    _, _, apy = antisym_eiv_coords(ry_f, rx_f, dy_hat + eps_fd, dx_hat, return_arrays=True)
    _, _, amy = antisym_eiv_coords(ry_f, rx_f, dy_hat - eps_fd, dx_hat, return_arrays=True)
    _, _, apx = antisym_eiv_coords(ry_f, rx_f, dy_hat, dx_hat + eps_fd, return_arrays=True)
    _, _, amx = antisym_eiv_coords(ry_f, rx_f, dy_hat, dx_hat - eps_fd, return_arrays=True)

    r1_0, r2_0 = a0[1] - b_avg * a0[0], a0[3] - b_avg * a0[2]
    r1_py, r2_py = apy[1] - b_avg * apy[0], apy[3] - b_avg * apy[2]
    r1_my, r2_my = amy[1] - b_avg * amy[0], amy[3] - b_avg * amy[2]
    r1_px, r2_px = apx[1] - b_avg * apx[0], apx[3] - b_avg * apx[2]
    r1_mx, r2_mx = amx[1] - b_avg * amx[0], amx[3] - b_avg * amx[2]

    J1 = np.column_stack([(r1_py - r1_my) / (2 * eps_fd), (r1_px - r1_mx) / (2 * eps_fd), -a0[0]])
    J2 = np.column_stack([(r2_py - r2_my) / (2 * eps_fd), (r2_px - r2_mx) / (2 * eps_fd), -a0[2]])

    m_fd_2d = np.zeros_like(ret_mask)
    m_fd_2d[ry_f, rx_f] = True
    b_ids, G = make_spatial_blocks(m_fd_2d)
    H3 = (J1.T @ J1 + J2.T @ J2) / (2.0 * n_fd)
    meat3 = np.zeros((3, 3))
    for b in range(G):
        mb = b_ids == b
        gb = (J1[mb].T @ r1_0[mb] + J2[mb].T @ r2_0[mb]) / (2.0 * n_fd)
        meat3 += np.outer(gb, gb)
    try:
        H3_inv = linalg.inv(H3 + 1e-6 * np.eye(3))
        cov_pix = ((G / max(G - 1, 1)) * (H3_inv @ meat3 @ H3_inv))[:2, :2]
    except linalg.LinAlgError:
        cov_pix = np.eye(2) * 100.0

    ey_um = dy_hat * dy_um - py_um
    ex_um = dx_hat * dx_um - px_um
    sc_m = np.diag([dy_um, dx_um])
    cov_um = sc_m @ cov_pix @ sc_m

    if len(fold_deltas) == 4:
        fd_arr = np.array(fold_deltas)
        jk_diff = fd_arr - fd_arr.mean(axis=0)
        jk_cov = (3.0 / 4.0) * (jk_diff.T @ jk_diff)
    else:
        jk_cov = np.zeros((2, 2))

    r_hat = math.hypot(ey_um, ex_um)
    t_crit = float(stats.t.ppf(0.975, df=max(G - 1, 2)))
    if r_hat > 1e-6:
        u_vec = np.array([ey_um / r_hat, ex_um / r_hat])
        se_sand = math.sqrt(max(float(u_vec @ cov_um @ u_vec), 1e-6))
        se_jk = math.sqrt(max(float(u_vec @ jk_cov @ u_vec), 1e-6))
        se_r = cfg["se_scale"] * max(se_sand, se_jk)
        ci_lo = max(0.0, r_hat - t_crit * se_r)
        ci_hi = r_hat + t_crit * se_r
    else:
        se_r = cfg["se_scale"] * math.sqrt(max(float(np.trace(cov_um)), 1e-6))
        ci_lo, ci_hi = 0.0, t_crit * se_r

    diag = dict(
        branch="displaced_antisym",
        r2_const=r2_const, r2_mono=r2_mono, r2_free=r2_free,
        delta_r2_nonmono=delta_r2_nonmono, z_odd_cross=z_odd_cross,
        r_opt=r_opt, mean_oos_r=mean_oos_r, oos_gain=oos_gain,
        r_hat=r_hat, ey_um=ey_um, ex_um=ex_um, se_r=se_r,
        ci_lo=ci_lo, ci_hi=ci_hi, P_eff=P_eff, rho_z=nm["rho_z"],
    )

    if oos_gain < cfg["min_oos_gain"] or mean_oos_r < cfg["min_oos_r"]:
        return make_out("ABSTAIN", "failed_oos_vs_shared_signal", diag)
    if ci_hi <= 25.0:
        return make_out("SUPPORT", "oos_displaced_within_25um", diag)
    if ci_lo > 25.0:
        return make_out("CONTRADICT", "oos_displaced_gt_25um", diag)
    return make_out("ABSTAIN", "interval_straddles_25um", diag)


# ---------------------------------------------------------------------------
# 5. Unified Blind Decision Entrypoint
# ---------------------------------------------------------------------------

def decide(obs, method="M1_ProfileForward", config=None):
    """Strictly blind single-observation decision entrypoint."""
    validate_blind_obs(obs)
    if method == "C0_AlwaysAbstain":
        ext = extract_disk_cube(obs, max_shift_um=44.0)
        return dict(decision="ABSTAIN", reason="always_abstain_control",
                    counts=ext["counts"], diag={})
    if method == "M1_ProfileForward":
        return run_method1_profile_forward(obs, config)
    if method == "M2_WithheldCrossPred":
        return run_method2_withheld_crosspred(obs, config)
    raise ValueError(f"Unknown method: {method}")
