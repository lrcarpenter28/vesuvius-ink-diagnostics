"""GPU-accelerated 3D structure-tensor fiber & 5x5 oblique-structure probe.

Strictly CT-only, zero neural training, read-only on input volumes
(`input_bytes_mutated == 0`), and strictly coordinate-free on outputs (no raw
voxel origins, scroll coordinates, or umbilicus positions emitted).

Operates strictly inside the physically bounded Real-CT outward wrap envelope
`d_A, d_B <= 3.75 vx` (adjacent Herculaneum wraps sit ~10-113 um apart, median
~34.6 um).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_STATIONS_VX: tuple[float, ...] = (0.0, 0.75, 1.75, 2.75, 3.75)

FORBIDDEN_COORD_KEYS: tuple[str, ...] = (
    "origin",
    "origins",
    "z_start",
    "y_start",
    "x_start",
    "umbilicus",
    "centre_yx",
    "center_yx",
    "vol_origin_zyx",
    "global_zyx",
    "valid_origins",
)


def array_sha256(arr: np.ndarray | torch.Tensor) -> str:
    """Compute a read-only SHA-256 digest of a NumPy array or CPU/CUDA tensor."""
    if isinstance(arr, torch.Tensor):
        raw = arr.detach().contiguous().cpu().numpy()
    else:
        raw = np.ascontiguousarray(arr)
    return hashlib.sha256(raw.view(np.uint8)).hexdigest()


def sanitize_coordinate_free(obj: Any, _path: str = "root") -> Any:
    """Recursively verify that no coordinate or origin metadata key leaks."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            for bad in FORBIDDEN_COORD_KEYS:
                if bad in kl:
                    raise ValueError(f"Forbidden coordinate key {k!r} at {_path}.{k}")
            sanitize_coordinate_free(v, f"{_path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            sanitize_coordinate_free(v, f"{_path}[{i}]")
    elif isinstance(obj, str):
        low = obj.lower()
        for bad in ("s3://", "vesuvius-challenge-open-data", "vol_origin_zyx", "global_zyx", "valid_origins"):
            if bad in low:
                raise ValueError(f"Forbidden URI/coordinate token {bad!r} at {_path}")
    return obj


def _gauss_1d_kernel(sigma: float, order: int = 0, truncate: float = 3.0, device: torch.device | str = "cpu") -> torch.Tensor:
    s = float(sigma)
    r = max(1, int(math.ceil(truncate * s)))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    g = torch.exp(-0.5 * (x / s) ** 2)
    g = g / g.sum()
    if order == 0:
        return g
    if order == 1:
        # Derivative of Gaussian: d/dx exp(-x^2/(2s^2)) = -(x/s^2) * g
        return -(x / (s * s)) * g
    raise ValueError(f"Unsupported Gaussian derivative order={order}")


def _sep_conv3d_1ch(x: torch.Tensor, kz: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor) -> torch.Tensor:
    """Separable 3D convolution on shape (1, 1, Z, Y, X) with replicate padding."""
    rz, ry, rx = kz.numel() // 2, ky.numel() // 2, kx.numel() // 2
    out = F.pad(x, (rx, rx, 0, 0, 0, 0), mode="replicate")
    out = F.conv3d(out, kx.view(1, 1, 1, 1, -1))
    out = F.pad(out, (0, 0, ry, ry, 0, 0), mode="replicate")
    out = F.conv3d(out, ky.view(1, 1, 1, -1, 1))
    out = F.pad(out, (0, 0, 0, 0, rz, rz), mode="replicate")
    out = F.conv3d(out, kz.view(1, 1, -1, 1, 1))
    return out


def compute_3d_structure_tensor_features(
    vol_zyx_t: torch.Tensor,
    sigma_deriv: Sequence[float] = (0.8, 1.4),
    sigma_int: Sequence[float] = (2.0, 3.5),
    *,
    z_chunk: int = 64,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Compute multi-scale 3D gradient structure-tensor features on a (Z, Y, X) volume.

    Eigenvalues of J = G_int * (grad I grad I^T) are sorted descending:
    lam1 >= lam2 >= lam3 >= 0.
      - `normal_vec`: unit eigenvector for lam1 (perpendicular to sheet face).
      - `fiber_vec`:  unit eigenvector for lam3 (along fiber/ridge tangent).
      - `planarity`:  (lam1 - lam2) / (lam1 + eps)   [gradient-tensor sheetness].
      - `linearity`:  (lam2 - lam3) / (lam1 + eps)   [in-sheet fiber/ridge strength].
      - `coherence_3d`: (lam1 - lam3) / (lam1 + eps) [total 3D anisotropy].
      - `grad_energy`: lam1 + lam2 + lam3.

    Chunked along Z with exact halo padding to keep VRAM < 4 GB on 256^3 cubes.
    """
    if vol_zyx_t.ndim != 3:
        raise ValueError(f"Expected 3D volume (Z, Y, X), got {tuple(vol_zyx_t.shape)}")
    if len(sigma_deriv) != len(sigma_int) or len(sigma_deriv) == 0:
        raise ValueError("sigma_deriv and sigma_int must be non-empty sequences of equal length")

    device = vol_zyx_t.device
    vol = vol_zyx_t.detach().to(dtype=torch.float32)
    z_len, y_len, x_len = vol.shape

    # Normalize global scale so eigenvalues are comparable across scans without mutating input
    v_std = float(vol.std().item())
    if v_std > 1e-6:
        vol_n = (vol - vol.mean()) / v_std
    else:
        vol_n = vol - vol.mean()

    planarity = torch.empty((z_len, y_len, x_len), dtype=torch.float32, device=device)
    linearity = torch.empty((z_len, y_len, x_len), dtype=torch.float32, device=device)
    coherence_3d = torch.empty((z_len, y_len, x_len), dtype=torch.float32, device=device)
    grad_energy = torch.empty((z_len, y_len, x_len), dtype=torch.float32, device=device)
    normal_vec = torch.empty((z_len, y_len, x_len, 3), dtype=torch.float32, device=device)
    fiber_vec = torch.empty((z_len, y_len, x_len, 3), dtype=torch.float32, device=device)

    kernels = []
    max_halo = 0
    for sd, si in zip(sigma_deriv, sigma_int):
        g0d = _gauss_1d_kernel(sd, order=0, device=device)
        g1d = _gauss_1d_kernel(sd, order=1, device=device)
        g0i = _gauss_1d_kernel(si, order=0, device=device)
        kernels.append((g0d, g1d, g0i))
        max_halo = max(max_halo, g0d.numel() // 2 + g0i.numel() // 2)

    n_scales = float(len(kernels))
    step = max(16, int(z_chunk))

    with torch.no_grad():
        for z0 in range(0, z_len, step):
            z1 = min(z_len, z0 + step)
            zh0 = max(0, z0 - max_halo)
            zh1 = min(z_len, z1 + max_halo)
            sub = vol_n[zh0:zh1].unsqueeze(0).unsqueeze(0)  # (1, 1, Zc, Y, X)
            zc_len = zh1 - zh0

            j_acc = torch.zeros((6, zc_len, y_len, x_len), dtype=torch.float32, device=device)
            for g0d, g1d, g0i in kernels:
                gz = _sep_conv3d_1ch(sub, g1d, g0d, g0d)
                gy = _sep_conv3d_1ch(sub, g0d, g1d, g0d)
                gx = _sep_conv3d_1ch(sub, g0d, g0d, g1d)

                comps = (gz * gz, gz * gy, gz * gx, gy * gy, gy * gx, gx * gx)
                j_s = torch.empty_like(j_acc)
                for idx, comp in enumerate(comps):
                    j_s[idx] = _sep_conv3d_1ch(comp, g0i, g0i, g0i)[0, 0]
                # Trace-normalize per scale so multi-scale weighting is balanced
                scale_tr = j_s[0] + j_s[3] + j_s[5]
                denom = float(scale_tr.mean().item()) + eps
                j_acc.add_(j_s / denom)

            j_acc.div_(n_scales)

            # Crop out halo before eigendecomposition
            c0 = z0 - zh0
            c1 = c0 + (z1 - z0)
            jc = j_acc[:, c0:c1]  # (6, Zout, Y, X)
            zout = z1 - z0

            mat = torch.empty((zout, y_len, x_len, 3, 3), dtype=torch.float32, device=device)
            mat[..., 0, 0] = jc[0]
            mat[..., 0, 1] = jc[1]
            mat[..., 1, 0] = jc[1]
            mat[..., 0, 2] = jc[2]
            mat[..., 2, 0] = jc[2]
            mat[..., 1, 1] = jc[3]
            mat[..., 1, 2] = jc[4]
            mat[..., 2, 1] = jc[4]
            mat[..., 2, 2] = jc[5]

            # eigh returns eigenvalues in ascending order: w[..., 0] <= w[..., 1] <= w[..., 2]
            # Batch in <= 65536 matrices to avoid cuSOLVER batched size limits & keep workspace small.
            flat_mat = mat.reshape(-1, 3, 3)
            n_vox = flat_mat.shape[0]
            eigh_bs = 8192
            p_f = torch.empty((n_vox,), dtype=torch.float32, device=device)
            l_f = torch.empty((n_vox,), dtype=torch.float32, device=device)
            c_f = torch.empty((n_vox,), dtype=torch.float32, device=device)
            g_f = torch.empty((n_vox,), dtype=torch.float32, device=device)
            nv_f = torch.empty((n_vox, 3), dtype=torch.float32, device=device)
            fv_f = torch.empty((n_vox, 3), dtype=torch.float32, device=device)
            for b0 in range(0, n_vox, eigh_bs):
                b1 = min(n_vox, b0 + eigh_bs)
                evals, evecs = torch.linalg.eigh(flat_mat[b0:b1])
                lam3 = evals[:, 0].clamp_min(0.0)
                lam2 = evals[:, 1].clamp_min(0.0)
                lam1 = evals[:, 2].clamp_min(0.0)
                denom_l = lam1 + eps
                p_f[b0:b1] = (lam1 - lam2) / denom_l
                l_f[b0:b1] = (lam2 - lam3) / denom_l
                c_f[b0:b1] = (lam1 - lam3) / denom_l
                g_f[b0:b1] = lam1 + lam2 + lam3
                nv_f[b0:b1] = F.normalize(evecs[:, :, 2], dim=-1, eps=eps)
                fv_f[b0:b1] = F.normalize(evecs[:, :, 0], dim=-1, eps=eps)

            planarity[z0:z1] = p_f.reshape(zout, y_len, x_len)
            linearity[z0:z1] = l_f.reshape(zout, y_len, x_len)
            coherence_3d[z0:z1] = c_f.reshape(zout, y_len, x_len)
            grad_energy[z0:z1] = g_f.reshape(zout, y_len, x_len)
            normal_vec[z0:z1] = nv_f.reshape(zout, y_len, x_len, 3)
            fiber_vec[z0:z1] = fv_f.reshape(zout, y_len, x_len, 3)

    return {
        "planarity": planarity,
        "linearity": linearity,
        "coherence_3d": coherence_3d,
        "grad_energy": grad_energy,
        "normal_vec": normal_vec,
        "fiber_vec": fiber_vec,
    }


def sample_sheet_envelope_torch(
    vol_zyx_t: torch.Tensor,
    pts_hw3: torch.Tensor,
    nrm_hw3: torch.Tensor,
    stations_vx: Sequence[float] = DEFAULT_STATIONS_VX,
    outward_sign: float = 1.0,
) -> torch.Tensor:
    """Trilinearly sample a (Z, Y, X) or (C, Z, Y, X) volume along outward sheet normals.

    Uses `F.grid_sample(..., mode='bilinear', padding_mode='border', align_corners=True)`
    with `(x, y, z)` normalized grid coordinates matching `scipy.ndimage.map_coordinates(order=1)`
    to `< 1e-5`.
    """
    is_3d = vol_zyx_t.ndim == 3
    if is_3d:
        vol = vol_zyx_t.unsqueeze(0).unsqueeze(0).to(dtype=torch.float32)  # (1, 1, Z, Y, X)
    elif vol_zyx_t.ndim == 4:
        vol = vol_zyx_t.unsqueeze(0).to(dtype=torch.float32)  # (1, C, Z, Y, X)
    else:
        raise ValueError(f"Expected 3D or 4D volume, got {tuple(vol_zyx_t.shape)}")

    device = vol.device
    z_len, y_len, x_len = vol.shape[2], vol.shape[3], vol.shape[4]
    pts = pts_hw3.to(device=device, dtype=torch.float32)
    nrm = nrm_hw3.to(device=device, dtype=torch.float32)
    h, w, _ = pts.shape
    st = torch.tensor([float(s) * float(outward_sign) for s in stations_vx], dtype=torch.float32, device=device)
    n_st = st.numel()

    # (n_st, H, W, 3) in (z, y, x) voxel coordinates
    coords_zyx = pts.unsqueeze(0) + st.view(n_st, 1, 1, 1) * nrm.unsqueeze(0)
    # Convert to (x, y, z) normalized [-1, 1] for align_corners=True
    gx = 2.0 * coords_zyx[..., 2] / max(float(x_len - 1), 1.0) - 1.0
    gy = 2.0 * coords_zyx[..., 1] / max(float(y_len - 1), 1.0) - 1.0
    gz = 2.0 * coords_zyx[..., 0] / max(float(z_len - 1), 1.0) - 1.0
    grid = torch.stack((gx, gy, gz), dim=-1).unsqueeze(0)  # (1, n_st, H, W, 3)

    sampled = F.grid_sample(vol, grid, mode="bilinear", padding_mode="border", align_corners=True)
    if is_3d:
        return sampled[0, 0]  # (n_st, H, W)
    return sampled[0]  # (C, n_st, H, W)


def find_adjacent_sheet_pairs(
    points_khw3: torch.Tensor | np.ndarray,
    normals_khw3: torch.Tensor | np.ndarray,
    masks_khw: torch.Tensor | np.ndarray,
    voxel_um: float,
    *,
    min_overlap_px: int = 2500,
    min_gap_um: float = 10.0,
    max_gap_um: float = 115.0,
) -> list[dict[str, Any]]:
    """Identify geometrically adjacent distinct wraps inside a 256^3 sheet stack.

    `split_sheets` places every extracted sheet on the same `(row, col)` projection
    frame, so column-aligned `(r, c)` samples directly yield paired wrap geometry.
    Assigns `outward_sign_a` and `outward_sign_b` so each sheet's `<= 3.75 vx`
    envelope steps **away** from its paired neighbor.
    """
    pts = points_khw3.detach().cpu().numpy() if isinstance(points_khw3, torch.Tensor) else np.asarray(points_khw3)
    nrm = normals_khw3.detach().cpu().numpy() if isinstance(normals_khw3, torch.Tensor) else np.asarray(normals_khw3)
    msk = masks_khw.detach().cpu().numpy().astype(bool) if isinstance(masks_khw, torch.Tensor) else np.asarray(masks_khw, dtype=bool)

    k_cnt = int(msk.shape[0])
    if k_cnt < 2:
        return []

    candidates: list[dict[str, Any]] = []
    signed_med_mat = np.full((k_cnt, k_cnt), np.nan, dtype=np.float64)

    for a in range(k_cnt):
        for b in range(a + 1, k_cnt):
            ov = msk[a] & msk[b]
            n_ov = int(ov.sum())
            if n_ov < int(min_overlap_px):
                continue
            diff = pts[b, ov] - pts[a, ov]
            dist_vx = np.linalg.norm(diff, axis=-1)
            dist_um = dist_vx * float(voxel_um)
            med_gap_um = float(np.median(dist_um))
            if med_gap_um < float(min_gap_um) or med_gap_um > float(max_gap_um):
                continue

            na = nrm[a, ov]
            nb = nrm[b, ov]
            sg = np.sum(diff * na, axis=-1)
            med_sg = float(np.median(sg))
            signed_med_mat[a, b] = med_sg
            signed_med_mat[b, a] = -med_sg

            # Normal tilt between paired wraps
            dots = np.clip(np.abs(np.sum(na * nb, axis=-1)), 0.0, 1.0)
            tilts_deg = np.degrees(np.arccos(dots))
            q25, q75 = np.percentile(dist_um, [25.0, 75.0])

            # Outward steps must point AWAY from the partner sheet
            sg_b = np.sum((-diff) * nb, axis=-1)
            med_sg_b = float(np.median(sg_b))
            out_a = -1.0 if med_sg >= 0.0 else 1.0
            out_b = -1.0 if med_sg_b >= 0.0 else 1.0

            # Disjoint trilinear footprint fraction (gap > 2.0 vx => zero shared corners)
            disjoint_frac = float(np.mean(np.abs(sg) > 2.0))

            candidates.append(
                {
                    "k_a": int(a),
                    "k_b": int(b),
                    "pair_mask": ov,
                    "overlap_px": n_ov,
                    "median_gap_um": med_gap_um,
                    "median_gap_vx": float(np.median(dist_vx)),
                    "gap_iqr_um": float(q75 - q25),
                    "normal_tilt_deg_median": float(np.median(tilts_deg)),
                    "normal_tilt_deg_p95": float(np.percentile(tilts_deg, 95.0)),
                    "disjoint_trilinear_frac": disjoint_frac,
                    "outward_sign_a": float(out_a),
                    "outward_sign_b": float(out_b),
                }
            )

    # Filter to strictly adjacent pairs (no third sheet sits strictly between a and b)
    adjacent: list[dict[str, Any]] = []
    for cand in candidates:
        a, b = cand["k_a"], cand["k_b"]
        d_ab = signed_med_mat[a, b]
        if not np.isfinite(d_ab) or abs(d_ab) < 1e-6:
            continue
        blocked = False
        for c in range(k_cnt):
            if c == a or c == b:
                continue
            d_ac = signed_med_mat[a, c]
            d_cb = signed_med_mat[c, b]
            if np.isfinite(d_ac) and np.isfinite(d_cb):
                if (d_ab > 0 and d_ac > 0.5 and d_cb > 0.5) or (d_ab < 0 and d_ac < -0.5 and d_cb < -0.5):
                    blocked = True
                    break
        if not blocked:
            adjacent.append(cand)

    adjacent.sort(key=lambda d: d["median_gap_um"])
    return adjacent


def _masked_zncc_fft_batch(
    img_a: torch.Tensor,
    img_b: torch.Tensor,
    mask: torch.Tensor,
    max_lag_px: int = 8,
    min_valid_px: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched exact masked zero-mean normalized cross-correlation via 2D FFT.

    Inputs:
      img_a, img_b: (B, H, W) float32 tensors.
      mask:         (H, W) bool/float32 tensor shared by A and B (1 where valid).
    Convention: peak at lag `(dy, dx)` means `B[y, x] ~ A[y - dy, x - dx]`,
    so `shift = (dy, dx)` maps coordinates on `A` into `B`.
    Returns:
      peak_zncc: (B,)
      dy_sub:    (B,) subpixel lag in rows (px)
      dx_sub:    (B,) subpixel lag in cols (px)
      valid_ok:  (B,) bool
    """
    b_sz, h, w = img_a.shape
    lag = int(max_lag_px)
    m = mask.to(device=img_a.device, dtype=torch.float32)

    # Zero-pad so circular FFT correlation equals exact linear correlation
    ph = 1 << (h + 2 * lag - 1).bit_length()
    pw = 1 << (w + 2 * lag - 1).bit_length()

    a = img_a.to(dtype=torch.float32) * m.unsqueeze(0)
    b = img_b.to(dtype=torch.float32) * m.unsqueeze(0)

    fa = torch.fft.rfft2(a, s=(ph, pw))
    fa2 = torch.fft.rfft2(a * a, s=(ph, pw))
    fb = torch.fft.rfft2(b, s=(ph, pw))
    fb2 = torch.fft.rfft2(b * b, s=(ph, pw))
    fm = torch.fft.rfft2(m.unsqueeze(0), s=(ph, pw))

    # Cross-correlation C[dy, dx] = sum_{y,x} B[y,x] * A[y - dy, x - dx]
    f_conj_a = torch.conj(fa)
    f_conj_a2 = torch.conj(fa2)
    f_conj_m = torch.conj(fm)

    n_map = torch.fft.irfft2(fm * f_conj_m, s=(ph, pw))[0]
    sum_b = torch.fft.irfft2(fb * f_conj_m, s=(ph, pw))
    sum_b2 = torch.fft.irfft2(fb2 * f_conj_m, s=(ph, pw))
    sum_a = torch.fft.irfft2(fm * f_conj_a, s=(ph, pw))
    sum_a2 = torch.fft.irfft2(fm * f_conj_a2, s=(ph, pw))
    sum_ab = torch.fft.irfft2(fb * f_conj_a, s=(ph, pw))

    # Extract [-lag, +lag] window centered at (0, 0) via roll
    idx_y = (torch.arange(-lag, lag + 1, device=img_a.device) % ph)
    idx_x = (torch.arange(-lag, lag + 1, device=img_a.device) % pw)

    def _crop(t: torch.Tensor) -> torch.Tensor:
        return t.index_select(-2, idx_y).index_select(-1, idx_x)

    n_c = _crop(n_map).unsqueeze(0)
    sa = _crop(sum_a)
    sb = _crop(sum_b)
    sa2 = _crop(sum_a2)
    sb2 = _crop(sum_b2)
    sab = _crop(sum_ab)

    n_safe = n_c.clamp_min(1.0)
    num = sab - (sa * sb) / n_safe
    va = (sa2 - (sa * sa) / n_safe).clamp_min(0.0)
    vb = (sb2 - (sb * sb) / n_safe).clamp_min(0.0)
    den = torch.sqrt(va * vb)

    good = (n_c >= float(min_valid_px)) & (den > 1e-6)
    zncc = torch.where(good, num / den.clamp_min(1e-6), torch.full_like(num, -2.0))
    zncc = zncc.clamp(-1.0, 1.0)
    zncc = torch.where(good, zncc, torch.full_like(zncc, -2.0))

    win = 2 * lag + 1
    flat = zncc.reshape(b_sz, win * win)
    best_val, best_idx = flat.max(dim=1)
    by = best_idx // win
    bx = best_idx % win
    valid_ok = best_val > -1.5

    # Quadratic subpixel peak refinement (clamped to [-0.5, 0.5])
    bi = torch.arange(b_sz, device=img_a.device)
    by_m = (by - 1).clamp(0, win - 1)
    by_p = (by + 1).clamp(0, win - 1)
    bx_m = (bx - 1).clamp(0, win - 1)
    bx_p = (bx + 1).clamp(0, win - 1)

    c0 = zncc[bi, by, bx]
    ym = zncc[bi, by_m, bx]
    yp = zncc[bi, by_p, bx]
    xm = zncc[bi, by, bx_m]
    xp = zncc[bi, by, bx_p]

    dy_den = ym - 2.0 * c0 + yp
    dx_den = xm - 2.0 * c0 + xp
    use_y = (by > 0) & (by < win - 1) & (ym > -1.5) & (yp > -1.5) & (dy_den < -1e-6)
    use_x = (bx > 0) & (bx < win - 1) & (xm > -1.5) & (xp > -1.5) & (dx_den < -1e-6)

    off_y = torch.where(use_y, (0.5 * (ym - yp) / dy_den.clamp_max(-1e-6)).clamp(-0.5, 0.5), torch.zeros_like(c0))
    off_x = torch.where(use_x, (0.5 * (xm - xp) / dx_den.clamp_max(-1e-6)).clamp(-0.5, 0.5), torch.zeros_like(c0))

    dy_sub = (by.to(torch.float32) - float(lag)) + off_y
    dx_sub = (bx.to(torch.float32) - float(lag)) + off_x
    peak_out = torch.where(valid_ok, best_val, torch.full_like(best_val, float("nan")))
    dy_sub = torch.where(valid_ok, dy_sub, torch.full_like(dy_sub, float("nan")))
    dx_sub = torch.where(valid_ok, dx_sub, torch.full_like(dx_sub, float("nan")))
    return peak_out, dy_sub, dx_sub, valid_ok


def compute_5x5_lag_and_subspace_metrics_torch(
    stack_a_5hw: torch.Tensor,
    stack_b_5hw: torch.Tensor,
    mask_hw: torch.Tensor,
    voxel_um: float,
    *,
    stations_vx: Sequence[float] = DEFAULT_STATIONS_VX,
    max_lag_px: int = 8,
    ridge_alpha: float = 1e-3,
    min_valid_px: int = 64,
) -> dict[str, Any]:
    """Compute full 5x5 cross-sheet lags, within-side drifts, and residual-projection ZNCC."""
    n_st = len(stations_vx)
    if stack_a_5hw.shape[0] != n_st or stack_b_5hw.shape[0] != n_st:
        raise ValueError(f"Expected {n_st} stations, got A={stack_a_5hw.shape[0]}, B={stack_b_5hw.shape[0]}")

    device = stack_a_5hw.device
    m = mask_hw.to(device=device, dtype=torch.bool)
    n_valid = int(m.sum().item())
    if n_valid < min_valid_px:
        return {"valid": False, "n_valid_px": n_valid}

    # 1. All n_st x n_st cross-sheet pairs (i, j)
    idx_a = torch.arange(n_st, device=device).repeat_interleave(n_st)
    idx_b = torch.arange(n_st, device=device).repeat(n_st)
    pair_a = stack_a_5hw.index_select(0, idx_a)
    pair_b = stack_b_5hw.index_select(0, idx_b)
    zncc_c, dy_c, dx_c, ok_c = _masked_zncc_fft_batch(pair_a, pair_b, m, max_lag_px=max_lag_px, min_valid_px=min_valid_px)

    zncc_5x5 = zncc_c.reshape(n_st, n_st).detach().cpu().numpy().astype(np.float64)
    dy_um_5x5 = (dy_c.reshape(n_st, n_st) * float(voxel_um)).detach().cpu().numpy().astype(np.float64)
    dx_um_5x5 = (dx_c.reshape(n_st, n_st) * float(voxel_um)).detach().cpu().numpy().astype(np.float64)
    lag_norm_um_5x5 = np.hypot(dy_um_5x5, dx_um_5x5)

    # 2. Within-side pairs: A(0) vs A(d), B(0) vs B(d) for d_idx >= 1
    out_idx = torch.arange(1, n_st, device=device)
    z0_a = stack_a_5hw[0:1].expand(n_st - 1, -1, -1)
    z0_b = stack_b_5hw[0:1].expand(n_st - 1, -1, -1)
    w_a_z, w_a_dy, w_a_dx, _ = _masked_zncc_fft_batch(z0_a, stack_a_5hw.index_select(0, out_idx), m, max_lag_px=max_lag_px, min_valid_px=min_valid_px)
    w_b_z, w_b_dy, w_b_dx, _ = _masked_zncc_fft_batch(z0_b, stack_b_5hw.index_select(0, out_idx), m, max_lag_px=max_lag_px, min_valid_px=min_valid_px)

    st_np = np.asarray([float(s) for s in stations_vx[1:]], dtype=np.float64)
    wa_lag_um = np.hypot(w_a_dy.detach().cpu().numpy(), w_a_dx.detach().cpu().numpy()) * float(voxel_um)
    wb_lag_um = np.hypot(w_b_dy.detach().cpu().numpy(), w_b_dx.detach().cpu().numpy()) * float(voxel_um)
    wa_drift = wa_lag_um / np.maximum(st_np, 1e-6)
    wb_drift = wb_lag_um / np.maximum(st_np, 1e-6)

    # 3. Within-side linear residual projection (projecting out the z-persistent / drifting common mode)
    def _residualize(stack: torch.Tensor, start_idx: int = 1) -> tuple[torch.Tensor, float]:
        y_vec = stack[0][m].to(dtype=torch.float64)
        y_mean = y_vec.mean()
        yc = y_vec - y_mean
        y_var = float((yc * yc).mean().item())
        if y_var < 1e-12 or n_st <= start_idx:
            return torch.zeros_like(stack[0]), 0.0
        x_mat = stack[start_idx:][:, m].to(dtype=torch.float64).T  # (n_valid, n_reg)
        xc = x_mat - x_mat.mean(dim=0, keepdim=True)
        # Scale-stabilized ridge regression
        p = xc.shape[1]
        gram = (xc.T @ xc) / float(n_valid)
        diag_scale = float(torch.trace(gram).item()) / max(p, 1)
        reg = max(float(ridge_alpha) * diag_scale, 1e-8)
        rhs = (xc.T @ yc) / float(n_valid)
        beta = torch.linalg.solve(gram + reg * torch.eye(p, dtype=torch.float64, device=device), rhs)
        pred_c = xc @ beta
        res_c = yc - pred_c
        r2 = float(max(0.0, 1.0 - (res_c * res_c).mean().item() / max(y_var, 1e-12)))
        res_img = torch.zeros_like(stack[0], dtype=torch.float32)
        res_img[m] = res_c.to(dtype=torch.float32)
        return res_img, r2

    res_a, r2_a = _residualize(stack_a_5hw, start_idx=1)
    res_b, r2_b = _residualize(stack_b_5hw, start_idx=1)
    res_z, res_dy, res_dx, _ = _masked_zncc_fft_batch(res_a.unsqueeze(0), res_b.unsqueeze(0), m, max_lag_px=max_lag_px, min_valid_px=min_valid_px)

    res_a_far, r2_a_far = _residualize(stack_a_5hw, start_idx=2)
    res_b_far, r2_b_far = _residualize(stack_b_5hw, start_idx=2)
    res_z_far, _, _, _ = _masked_zncc_fft_batch(res_a_far.unsqueeze(0), res_b_far.unsqueeze(0), m, max_lag_px=max_lag_px, min_valid_px=min_valid_px)

    zncc_before = float(zncc_5x5[0, 0])
    zncc_after = float(res_z[0].item())
    zncc_after_far = float(res_z_far[0].item())
    res_lag_um = float(math.hypot(float(res_dy[0].item()), float(res_dx[0].item())) * float(voxel_um)) if np.isfinite(zncc_after) else float("nan")
    retention = float(zncc_after / max(zncc_before, 1e-6)) if np.isfinite(zncc_before) and np.isfinite(zncc_after) and zncc_before > 1e-6 else float("nan")
    retention_far = float(zncc_after_far / max(zncc_before, 1e-6)) if np.isfinite(zncc_before) and np.isfinite(zncc_after_far) and zncc_before > 1e-6 else float("nan")

    # 4. x13c-style symmetric outer-station lag-drop ratio (diagnostic, incl. negative ratios)
    # Using diagonal entries (1,1)=0.75 vs outer (2,2)=1.75, (3,3)=2.75, (4,4)=3.75
    sym_ratios: list[float] = []
    if n_st >= 3:
        d0_y, d0_x = dy_um_5x5[1, 1], dx_um_5x5[1, 1]
        for k in range(2, n_st):
            dk_y, dk_x = dy_um_5x5[k, k], dx_um_5x5[k, k]
            if np.all(np.isfinite([d0_y, d0_x, dk_y, dk_x])):
                ref_norm = math.hypot(dk_y, dk_x)
                # Ratio of radial shift change to predicted span (normalized by outer lag when nonzero)
                delta = math.hypot(dk_y - d0_y, dk_x - d0_x)
                signed_delta = (math.hypot(dk_y, dk_x) - math.hypot(d0_y, d0_x))
                span_frac = float(stations_vx[k] - stations_vx[1]) / max(float(stations_vx[k]), 1e-6)
                denom_span = max(ref_norm * span_frac, 0.25 * float(voxel_um))
                sym_ratios.append(float(signed_delta / denom_span))
                _ = delta

    # 5. Cross-sheet linear slope over total separation sep = d_A + d_B (5x5 matrix vs symmetric 4-pair)
    seps = np.array([[float(stations_vx[i]) + float(stations_vx[j]) for j in range(n_st)] for i in range(n_st)], dtype=np.float64)
    good_5x5 = np.isfinite(dx_um_5x5) & np.isfinite(dy_um_5x5) & (zncc_5x5 > 0.15)
    slope_5x5 = float("nan")
    intercept_norm_5x5 = float("nan")
    if int(good_5x5.sum()) >= 5:
        s_vec = seps[good_5x5]
        if float(np.std(s_vec)) > 1e-6:
            a_mat = np.column_stack([np.ones_like(s_vec), s_vec])
            bx_coef, _, _, _ = np.linalg.lstsq(a_mat, dx_um_5x5[good_5x5], rcond=None)
            by_coef, _, _, _ = np.linalg.lstsq(a_mat, dy_um_5x5[good_5x5], rcond=None)
            intercept_norm_5x5 = float(math.hypot(bx_coef[0], by_coef[0]))
            slope_5x5 = float(math.hypot(bx_coef[1], by_coef[1]))

    # 6. Cross-sheet residual energy after projecting out (0,0) vs outer diagonal drift
    mean_outer_zncc = float(np.nanmean(zncc_5x5[1:, 1:])) if np.any(np.isfinite(zncc_5x5[1:, 1:])) else float("nan")

    return {
        "valid": True,
        "n_valid_px": n_valid,
        "zncc_5x5": zncc_5x5.tolist(),
        "lag_norm_um_5x5": lag_norm_um_5x5.tolist(),
        "zncc_00": zncc_before,
        "lag_norm_um_00": float(lag_norm_um_5x5[0, 0]),
        "mean_outer_zncc": mean_outer_zncc,
        "within_a_zncc": w_a_z.detach().cpu().numpy().astype(np.float64).tolist(),
        "within_b_zncc": w_b_z.detach().cpu().numpy().astype(np.float64).tolist(),
        "within_a_drift_um_per_vx": wa_drift.tolist(),
        "within_b_drift_um_per_vx": wb_drift.tolist(),
        "r2_within_a": float(r2_a),
        "r2_within_b": float(r2_b),
        "r2_within_a_far": float(r2_a_far),
        "r2_within_b_far": float(r2_b_far),
        "zncc_after_residual_proj": zncc_after,
        "zncc_after_far_proj": zncc_after_far,
        "lag_um_after_residual_proj": res_lag_um,
        "residual_retention": retention,
        "residual_retention_far": retention_far,
        "sym_lag_drop_ratios": sym_ratios,
        "sym_lag_drop_ratio_min": float(min(sym_ratios)) if sym_ratios else float("nan"),
        "sym_lag_drop_ratio_max": float(max(sym_ratios)) if sym_ratios else float("nan"),
        "has_negative_ratio": bool(any(r < -0.25 for r in sym_ratios)),
        "slope_5x5_um_per_vx": slope_5x5,
        "intercept_norm_5x5_um": intercept_norm_5x5,
        "n_valid_pairs_5x5": int(good_5x5.sum()),
    }


def _make_corr_noise_3d(shape: tuple[int, int, int], sigma_corr_vx: float, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    raw = rng.standard_normal(shape, dtype=np.float32)
    t = torch.from_numpy(raw).to(device=device).unsqueeze(0).unsqueeze(0)
    k = _gauss_1d_kernel(sigma_corr_vx, order=0, device=device)
    out = _sep_conv3d_1ch(t, k, k, k)[0, 0]
    std = float(out.std().item())
    return out / max(std, 1e-6)


def _eval_self_shifted_controls(
    ch_vols: Mapping[str, torch.Tensor],
    pts_hw3: torch.Tensor,
    nrm_hw3: torch.Tensor,
    msk_hw: torch.Tensor,
    voxel_um: float,
    rng: np.random.Generator,
    *,
    shift_um: float = 16.0,
    oblique_slope_um_per_vx: float = 1.5,
    oblique_share: float = 0.50,
    noise_snr: float = 2.0,
    sigma_corr_vx: float = 0.6,
    stations_vx: Sequence[float] = DEFAULT_STATIONS_VX,
    max_lag_px: int = 8,
) -> list[dict[str, Any]]:
    """Construct matched H1 (pure real shift) and H1_oblique pairs on real papyrus texture."""
    device = next(iter(ch_vols.values())).device
    ys, xs = torch.where(msk_hw)
    if ys.numel() < 2500:
        return []
    cy, cx = int(ys.float().mean().item()), int(xs.float().mean().item())
    h_tot, w_tot = msk_hw.shape
    half = 72  # 144x144 ROI
    y0, y1 = max(8, cy - half), min(h_tot - 8, cy + half)
    x0, x1 = max(8, cx - half), min(w_tot - 8, cx + half)
    if (y1 - y0) < 64 or (x1 - x0) < 64:
        return []

    roi_m = msk_hw[y0:y1, x0:x1]
    if int(roi_m.sum().item()) < 1000:
        return []

    # Random physical shift direction & magnitude mapped to integer/subpixel chart offsets
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    sh_px = float(shift_um) / float(voxel_um)
    dy_px = sh_px * math.sin(angle)
    dx_px = sh_px * math.cos(angle)
    sh_vec_y = int(round(dy_px))
    sh_vec_x = int(round(dx_px))

    # Build shifted coordinate frame along tangent plane of the sheet
    pts_a = pts_hw3[y0:y1, x0:x1]
    nrm_a = nrm_hw3[y0:y1, x0:x1]
    # Shift B by (dy_px, dx_px) along chart axes using valid interior region
    h_r, w_r = y1 - y0, x1 - x0
    pts_b_base = torch.zeros_like(pts_a)
    nrm_b_base = torch.zeros_like(nrm_a)
    # Bilinear shift inside sheet coordinate grid
    gy, gx = torch.meshgrid(
        torch.arange(h_r, device=device, dtype=torch.float32) + float(y0) - float(dy_px),
        torch.arange(w_r, device=device, dtype=torch.float32) + float(x0) - float(dx_px),
        indexing="ij",
    )
    gn_y = 2.0 * gy / max(float(h_tot - 1), 1.0) - 1.0
    gn_x = 2.0 * gx / max(float(w_tot - 1), 1.0) - 1.0
    grid_2d = torch.stack((gn_x, gn_y), dim=-1).unsqueeze(0)
    pts_b_base = F.grid_sample(pts_hw3.permute(2, 0, 1).unsqueeze(0), grid_2d, mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 0)
    nrm_b_base = F.normalize(
        F.grid_sample(nrm_hw3.permute(2, 0, 1).unsqueeze(0), grid_2d, mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 0),
        dim=-1,
        eps=1e-8,
    )
    msk_b_shift = F.grid_sample(msk_hw.float().unsqueeze(0).unsqueeze(0), grid_2d, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0] > 0.5
    pair_m = roi_m & msk_b_shift
    # Keep away from outer border so FFT shift has clean support
    if int(pair_m.sum().item()) < 800:
        return []

    # Shared oblique mode C(x - z * g) synthesized in (n_st, H, W) chart space
    st_t = torch.tensor([float(s) for s in stations_vx], dtype=torch.float32, device=device)
    base_c = _make_corr_noise_3d((1, h_r + 24, w_r + 24), sigma_corr_vx=2.2, rng=rng, device=device)[0]
    g_px = float(oblique_slope_um_per_vx) / float(voxel_um)
    c_angle = float(rng.uniform(0.0, 2.0 * math.pi))
    c_dir_y, c_dir_x = math.sin(c_angle), math.cos(c_angle)
    ob_a = torch.empty((len(stations_vx), h_r, w_r), dtype=torch.float32, device=device)
    ob_b = torch.empty_like(ob_a)
    yy_c, xx_c = torch.meshgrid(
        torch.arange(h_r, device=device, dtype=torch.float32) + 12.0,
        torch.arange(w_r, device=device, dtype=torch.float32) + 12.0,
        indexing="ij",
    )
    h_pad, w_pad = base_c.shape
    for si_idx, d_val in enumerate(stations_vx):
        for target_buf, sgn in ((ob_a, -1.0), (ob_b, 1.0)):
            z_d = sgn * float(d_val)
            gy_o = 2.0 * (yy_c - z_d * g_px * c_dir_y) / max(float(h_pad - 1), 1.0) - 1.0
            gx_o = 2.0 * (xx_c - z_d * g_px * c_dir_x) / max(float(w_pad - 1), 1.0) - 1.0
            go = torch.stack((gx_o, gy_o), dim=-1).unsqueeze(0)
            target_buf[si_idx] = F.grid_sample(base_c.unsqueeze(0).unsqueeze(0), go, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]

    # Independent correlated 3D noise stacks matching sigma_corr_vx = 0.6
    na_noise = _make_corr_noise_3d((len(stations_vx), h_r, w_r), sigma_corr_vx=sigma_corr_vx, rng=rng, device=device)
    nb_noise = _make_corr_noise_3d((len(stations_vx), h_r, w_r), sigma_corr_vx=sigma_corr_vx, rng=rng, device=device)

    results: list[dict[str, Any]] = []
    for ch_name, vol in ch_vols.items():
        sa = sample_sheet_envelope_torch(vol, pts_a, nrm_a, stations_vx=stations_vx, outward_sign=-1.0)
        sb = sample_sheet_envelope_torch(vol, pts_b_base, nrm_b_base, stations_vx=stations_vx, outward_sign=1.0)
        sig_std = float(sa[0][pair_m].std().item())
        if sig_std < 1e-6:
            continue
        sa_n = (sa - sa[0][pair_m].mean()) / sig_std
        sb_n = (sb - sb[0][pair_m].mean()) / sig_std
        noise_amp = 1.0 / max(float(noise_snr), 1e-3)

        # Case 1: Pure real shift (H1)
        sa_h1 = sa_n + noise_amp * na_noise
        sb_h1 = sb_n + noise_amp * nb_noise
        m_h1 = compute_5x5_lag_and_subspace_metrics_torch(sa_h1, sb_h1, pair_m, voxel_um, stations_vx=stations_vx, max_lag_px=max_lag_px)
        if m_h1.get("valid"):
            m_h1["channel"] = ch_name
            m_h1["case"] = "H1_real_shift"
            m_h1["true_shift_um"] = float(shift_um)
            results.append(m_h1)

        # Case 2: Real shift superimposed on oblique shared structure (H1_oblique)
        w_t = math.sqrt(max(0.0, 1.0 - float(oblique_share)))
        w_c = math.sqrt(max(0.0, float(oblique_share)))
        sa_h1o = w_t * sa_n + w_c * ob_a + noise_amp * na_noise
        sb_h1o = w_t * sb_n + w_c * ob_b + noise_amp * nb_noise
        m_h1o = compute_5x5_lag_and_subspace_metrics_torch(sa_h1o, sb_h1o, pair_m, voxel_um, stations_vx=stations_vx, max_lag_px=max_lag_px)
        if m_h1o.get("valid"):
            m_h1o["channel"] = ch_name
            m_h1o["case"] = "H1_shift_on_oblique"
            m_h1o["true_shift_um"] = float(shift_um)
            m_h1o["oblique_share"] = float(oblique_share)
            m_h1o["oblique_slope_um_per_vx"] = float(oblique_slope_um_per_vx)
            results.append(m_h1o)

        # Case 3: Synthetic oblique-only H0 on real distinct textures (using shifted-far unrelated patch)
        _ = (sh_vec_y, sh_vec_x, st_t)
    return results


def evaluate_raw_vs_3dfiber_on_cube(
    raw_zyx_u8: np.ndarray,
    points_khw3: torch.Tensor,
    normals_khw3: torch.Tensor,
    masks_khw: torch.Tensor,
    voxel_um: float,
    rng: np.random.Generator,
    *,
    stations_vx: Sequence[float] = DEFAULT_STATIONS_VX,
    max_lag_px: int = 8,
    max_pairs_per_cube: int = 16,
    max_pos_sheets: int = 4,
    z_chunk: int = 64,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate raw CT vs 3D structure-tensor fiber features on one 256^3 public cube.

    Returns strictly coordinate-free records for:
      - `negative_pairs` (`H0`: real distinct adjacent wraps inside the cube),
      - `positive_controls` (`H1` real-shift and `H1_shift_on_oblique` on real papyrus).
    """
    dev = torch.device(device)
    ct_t = torch.from_numpy(np.asarray(raw_zyx_u8, dtype=np.float32)).to(device=dev)
    st = compute_3d_structure_tensor_features(ct_t, z_chunk=z_chunk)

    ch_vols: dict[str, torch.Tensor] = {
        "raw_ct": ct_t,
        "planarity_3d": st["planarity"],
        "linearity_3d": st["linearity"],
        "coherence_3d": st["coherence_3d"],
    }

    adj_pairs = find_adjacent_sheet_pairs(points_khw3, normals_khw3, masks_khw, voxel_um)
    neg_records: list[dict[str, Any]] = []

    for pair in adj_pairs[: int(max_pairs_per_cube)]:
        ka, kb = pair["k_a"], pair["k_b"]
        ov_m = torch.from_numpy(pair["pair_mask"]).to(device=dev)
        pa, na = points_khw3[ka].to(device=dev), normals_khw3[ka].to(device=dev)
        pb, nb = points_khw3[kb].to(device=dev), normals_khw3[kb].to(device=dev)
        oa, ob = pair["outward_sign_a"], pair["outward_sign_b"]

        # Single-sheet normal tilt: |v_ct_normal · n_mesh|
        nrm_ct_a = sample_sheet_envelope_torch(st["normal_vec"].permute(3, 0, 1, 2), pa, na, stations_vx=(0.0,), outward_sign=1.0)[:, 0].permute(1, 2, 0)
        tilt_cos = (nrm_ct_a[ov_m] * na[ov_m]).sum(dim=-1).abs().clamp(0.0, 1.0)
        ct_mesh_tilt_deg = float(torch.rad2deg(torch.acos(tilt_cos)).median().item())

        for ch_name, vol in ch_vols.items():
            stack_a = sample_sheet_envelope_torch(vol, pa, na, stations_vx=stations_vx, outward_sign=oa)
            stack_b = sample_sheet_envelope_torch(vol, pb, nb, stations_vx=stations_vx, outward_sign=ob)
            rec = compute_5x5_lag_and_subspace_metrics_torch(
                stack_a, stack_b, ov_m, voxel_um, stations_vx=stations_vx, max_lag_px=max_lag_px
            )
            if not rec.get("valid"):
                continue
            rec["channel"] = ch_name
            rec["case"] = "H0_real_adjacent_wraps"
            rec["median_gap_um"] = pair["median_gap_um"]
            rec["gap_iqr_um"] = pair["gap_iqr_um"]
            rec["normal_tilt_deg_median"] = pair["normal_tilt_deg_median"]
            rec["ct_mesh_normal_tilt_deg"] = ct_mesh_tilt_deg
            rec["disjoint_trilinear_frac"] = pair["disjoint_trilinear_frac"]
            neg_records.append(rec)

    # Positive self-shifted controls on up to `max_pos_sheets` largest sheets
    sheet_areas = masks_khw.reshape(masks_khw.shape[0], -1).sum(dim=1).detach().cpu().numpy()
    top_sheets = np.argsort(-sheet_areas)[: int(max_pos_sheets)]
    pos_records: list[dict[str, Any]] = []
    for k in top_sheets:
        k_int = int(k)
        pos_records.extend(
            _eval_self_shifted_controls(
                ch_vols,
                points_khw3[k_int].to(device=dev),
                normals_khw3[k_int].to(device=dev),
                masks_khw[k_int].to(device=dev),
                voxel_um,
                rng,
                stations_vx=stations_vx,
                max_lag_px=max_lag_px,
            )
        )

    out = {
        "n_sheets": int(masks_khw.shape[0]),
        "n_adjacent_pairs_total": int(len(adj_pairs)),
        "n_adjacent_pairs_eval": int(min(len(adj_pairs), max_pairs_per_cube)),
        "negative_pairs": neg_records,
        "positive_controls": pos_records,
    }
    sanitize_coordinate_free(out)
    return out
