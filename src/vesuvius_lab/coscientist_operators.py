# Vendored verbatim from Google Labs Co-Scientist (Science Workbench)
# Project: https://labs.google.com/science/workbench/projects/d2fb30cf-542c-4a9b-87b7-5895fd3efbf9
# Thread: 0b5558e7-dbab-4d04-b3e9-ab66bf4795ea
# Source artifact: detrending_operators.py

"""
Physics-Grounded Radiometric Detrending, Scale/Depth-Invariant Z-Pooling,
and Calibrated Hard-Negative Suppression for Herculaneum Micro-CT Ink Detection.

Drop-in PyTorch / NumPy modules designed for `vesuvius_unet` in `ScrollPrize/villa`
operating on `uint8` surface subvolumes `I[z, y, x]` of shape `(D, H, W)` (or `(B, D, H, W)`).
All per-patch spatial operators are strictly O(N) with uint8 [0, 255] clipping/saturation guards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Scroll-Level Radiometric Anchor & Otsu Air-Floor Calibration (Offline Once)
# =============================================================================

@dataclass(frozen=True)
class ScrollAnchorStats:
    """Whole-segment / scroll-level robust radiometric anchors."""
    tau_otsu: float          # Coarse Otsu air-vs-papyrus floor in uint8 [0, 255]
    mu_global: float         # Global robust papyrus median (excluding air & saturation)
    sigma_global: float      # Global robust papyrus scale (1.4826 * MAD, floored)
    voxel_size_um: float     # Native isotropic voxel pitch in micrometers
    sat_hi: float = 254.0    # Upper uint8 saturation guard (excludes 254-255 mineral/clipped)
    sat_lo: float = 1.0      # Lower uint8 floor guard (excludes clipped 0)


def compute_scroll_anchors(
    sample_voxels_u8: np.ndarray,
    voxel_size_um: float,
    sat_hi: float = 254.0,
    sat_lo: float = 1.0,
    sigma_floor: float = 2.0,
) -> ScrollAnchorStats:
    """
    Compute scroll-level Otsu air threshold and robust papyrus (median, MAD)
    from a representative stratified sample of uint8 scroll voxels.
    """
    x = np.asarray(sample_voxels_u8, dtype=np.uint8).ravel()
    hist = np.bincount(x, minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return ScrollAnchorStats(64.0, 128.0, 16.0, voxel_size_um, sat_hi, sat_lo)

    p = hist / total
    bins = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    cum_mean = np.cumsum(p * bins)
    m_tot = cum_mean[-1]
    m0 = cum_mean / np.maximum(w0, 1e-12)
    m1 = (m_tot - cum_mean) / np.maximum(w1, 1e-12)
    between_var = w0 * w1 * (m0 - m1) ** 2
    tau_otsu = float(np.argmax(between_var))

    # Guard against clipped black (<= max(tau_otsu, sat_lo)) and saturated white (>= sat_hi)
    valid = x[(x > max(tau_otsu, sat_lo)) & (x < sat_hi)].astype(np.float32)
    if valid.size < 64:
        mu_g, sig_g = 128.0, 16.0
    else:
        mu_g = float(np.median(valid))
        mad_g = float(np.median(np.abs(valid - mu_g)))
        sig_g = max(1.4826 * mad_g, sigma_floor)

    return ScrollAnchorStats(
        tau_otsu=tau_otsu,
        mu_global=mu_g,
        sigma_global=sig_g,
        voxel_size_um=voxel_size_um,
        sat_hi=sat_hi,
        sat_lo=sat_lo,
    )


# =============================================================================
# 2. Deliverable 1: O(N) Radiometric Detrending & Physics Feature Operators
# =============================================================================

def _make_gaussian_1d(sigma: float, order: int = 0, truncate: float = 3.0,
                      device=None, dtype=torch.float32) -> torch.Tensor:
    """Create 1D Gaussian (or 1st/2nd derivative) kernel for separable PyTorch conv."""
    if sigma <= 1e-4:
        return torch.tensor([1.0], device=device, dtype=dtype)
    radius = max(1, int(math.ceil(truncate * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    g = g / g.sum()
    if order == 0:
        return g
    elif order == 1:
        k = -(x / (sigma ** 2)) * g
        return k
    elif order == 2:
        k = ((x ** 2 - sigma ** 2) / (sigma ** 4)) * g
        k = k - k.mean()  # exact zero-DC guarantee
        return k
    raise ValueError(f"Unsupported derivative order: {order}")


def _separable_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable O(N) 2D Gaussian blur on tensor [B, C, H, W] with replicate border."""
    if sigma <= 1e-4:
        return x
    k1d = _make_gaussian_1d(sigma, order=0, device=x.device, dtype=x.dtype)
    r = k1d.numel() // 2
    C = x.shape[1]
    kx = k1d.view(1, 1, 1, -1).expand(C, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1).expand(C, 1, -1, 1)
    x = F.pad(x, (r, r, 0, 0), mode="replicate")
    x = F.conv2d(x, kx, groups=C)
    x = F.pad(x, (0, 0, r, r), mode="replicate")
    x = F.conv2d(x, ky, groups=C)
    return x


class PhysicsRadiometricNormalizer(nn.Module):
    """
    GPU-accelerated O(N) PyTorch radiometric detrending & feature operator.

    Supports:
      - mode="eb_dual"  (C=2): [X_global, X_vm_eb_nc]  (RECOMMENDED primary ablation)
      - mode="eb_phys3" (C=3): [X_global, X_vm_eb_nc, X_paganin_dz2]
      - mode="vm_eb_nc" (C=1): [X_vm_eb_nc]
      - mode="vm_eb_plane" (C=1): [X_vm_eb_plane] (3-DOF masked Ridge linear shading plane)
      - mode="eb_pmln"  (C=1): [X_eb_pmln] (eroded papyrus-masked EB scalar shrinkage)

    Input:  I_u8 of shape [B, D, H, W] (uint8 or float32 in [0, 255])
    Output: X    of shape [B, C, D, H, W] (float32, clipped to [-clip_val, +clip_val])
    """

    def __init__(
        self,
        mode: Literal["eb_dual", "eb_phys3", "vm_eb_nc", "vm_eb_plane", "eb_pmln"] = "eb_dual",
        sigma_bg_px: float = 32.0,     # ~253 um at 7.91 um canonical spacing
        alpha_mu: float = 0.05,        # EB prior weight for local mean (dimensionless)
        alpha_sig: float = 0.20,       # EB prior weight for local variance (stronger shrinkage)
        erode_radius: int = 1,         # Morphological erosion radius (px) for crack-edge guard
        floor_margin_sig: float = 0.5, # Partial-volume safety margin above tau_otsu
        winsor_sig: float = 3.5,       # Outlier/mineral-speck Winsorization bound in sigma_g
        scale_bounds: Tuple[float, float] = (0.45, 2.0),
        clip_val: float = 4.0,
        dz2_sigma_z: float = 1.1,
        dz2_sigma_xy: float = 0.7,
    ):
        super().__init__()
        self.mode = mode
        self.sigma_bg_px = float(sigma_bg_px)
        self.alpha_mu = float(alpha_mu)
        self.alpha_sig = float(alpha_sig)
        self.erode_radius = int(erode_radius)
        self.floor_margin_sig = float(floor_margin_sig)
        self.winsor_sig = float(winsor_sig)
        self.scale_lo, self.scale_hi = scale_bounds
        self.clip_val = float(clip_val)
        self.dz2_sigma_z = float(dz2_sigma_z)
        self.dz2_sigma_xy = float(dz2_sigma_xy)

    @property
    def out_channels(self) -> int:
        if self.mode == "eb_dual":
            return 2
        if self.mode == "eb_phys3":
            return 3
        return 1

    def _papyrus_stat_mask(
        self, x: torch.Tensor, tau_otsu: torch.Tensor, sig_g: torch.Tensor, sat_hi: float = 254.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute eroded binary papyrus statistics mask [B, D, H, W] and smooth output gate.
        tau_otsu, sig_g: broadcastable [B, 1, 1, 1].
        """
        tau_safe = tau_otsu + self.floor_margin_sig * sig_g
        m_raw = (x > tau_safe) & (x < sat_hi)  # [B, D, H, W]
        if self.erode_radius > 0:
            m_2d = (m_raw.float().mean(dim=1, keepdim=True) > 0.7).float()  # [B, 1, H, W]
            k = 2 * self.erode_radius + 1
            # Binary erosion via negative max-pool: erode(m) = 1 - max_pool(1 - m)
            m_eroded = 1.0 - F.max_pool2d(1.0 - m_2d, kernel_size=k, stride=1, padding=self.erode_radius)
            m_stat = m_raw.float() * m_eroded  # broadcasts over D
        else:
            m_stat = m_raw.float()

        # Soft papyrus gate anchored at tau_otsu (zero inside air voids, ~1 inside papyrus)
        temp = torch.clamp(0.25 * sig_g, min=1.0)
        w_gate = torch.sigmoid((x - tau_otsu) / temp)
        return m_stat, w_gate

    def _compute_vm_eb_nc(
        self, x: torch.Tensor, m_stat: torch.Tensor, w_gate: torch.Tensor,
        mu_g: torch.Tensor, sig_g: torch.Tensor
    ) -> torch.Tensor:
        """Void-Masked Empirical-Bayes Normalized Convolution (exact O(N))."""
        w_2d = m_stat.mean(dim=1, keepdim=True)             # [B, 1, H, W]
        wi_2d = (x * m_stat).mean(dim=1, keepdim=True)      # [B, 1, H, W]
        gw = _separable_blur_2d(w_2d, self.sigma_bg_px)
        gwi = _separable_blur_2d(wi_2d, self.sigma_bg_px)
        mu_g_2d = mu_g[:, 0:1, :, :]                        # [B, 1, 1, 1]
        sig_g_2d = sig_g[:, 0:1, :, :]

        mu_loc = (gwi + self.alpha_mu * mu_g_2d) / (gw + self.alpha_mu)  # [B, 1, H, W]
        res = x - mu_loc                                                 # [B, D, H, W]
        w_bound = self.winsor_sig * sig_g
        res_w = torch.clamp(res, -w_bound, w_bound)
        wres2_2d = ((res_w ** 2) * m_stat).mean(dim=1, keepdim=True)
        gwres2 = _separable_blur_2d(wres2_2d, self.sigma_bg_px)
        var_loc = (gwres2 + self.alpha_sig * (sig_g_2d ** 2)) / (gw + self.alpha_sig)
        sig_loc = torch.sqrt(torch.clamp(var_loc, min=1e-6))
        sig_loc = torch.clamp(sig_loc, self.scale_lo * sig_g_2d, self.scale_hi * sig_g_2d)

        x_det = w_gate * torch.clamp(res / sig_loc, -self.clip_val, self.clip_val)
        return x_det

    def _compute_vm_eb_plane(
        self, x: torch.Tensor, m_stat: torch.Tensor, w_gate: torch.Tensor,
        mu_g: torch.Tensor, sig_g: torch.Tensor, lam_0: float = 0.05, lam_slope: float = 0.15
    ) -> torch.Tensor:
        """Void-Masked Empirical-Bayes 3-DOF Linear Shading Plane (exact closed-form 3x3 solve)."""
        B, D, H, W = x.shape
        HW = float(H * W)
        w_2d = m_stat.mean(dim=1)  # [B, H, W]
        res_w = ((x - mu_g) * m_stat).mean(dim=1)  # [B, H, W]

        yn = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype).view(1, H, 1)
        xn = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype).view(1, 1, W)

        s1 = w_2d.sum(dim=(1, 2))
        sx = (w_2d * xn).sum(dim=(1, 2))
        sy = (w_2d * yn).sum(dim=(1, 2))
        sxx = (w_2d * xn * xn).sum(dim=(1, 2))
        syy = (w_2d * yn * yn).sum(dim=(1, 2))
        sxy = (w_2d * xn * yn).sum(dim=(1, 2))

        A = torch.zeros((B, 3, 3), device=x.device, dtype=torch.float64)
        A[:, 0, 0] = s1 + lam_0 * HW
        A[:, 0, 1] = sx
        A[:, 0, 2] = sy
        A[:, 1, 0] = sx
        A[:, 1, 1] = sxx + lam_slope * HW
        A[:, 1, 2] = sxy
        A[:, 2, 0] = sy
        A[:, 2, 1] = sxy
        A[:, 2, 2] = syy + lam_slope * HW

        b = torch.stack([
            res_w.sum(dim=(1, 2)),
            (res_w * xn).sum(dim=(1, 2)),
            (res_w * yn).sum(dim=(1, 2)),
        ], dim=-1).to(torch.float64)  # [B, 3]

        theta = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1).to(x.dtype)  # [B, 3]
        bg_2d = mu_g[:, 0] + theta[:, 0:1, None] + theta[:, 1:2, None] * xn + theta[:, 2:3, None] * yn
        res = x - bg_2d.unsqueeze(1)

        # EB local variance on Winsorized detrended papyrus
        res_w_clip = torch.clamp(res, -self.winsor_sig * sig_g, self.winsor_sig * sig_g)
        n_pap = m_stat.sum(dim=(1, 2, 3), keepdim=True)
        N = float(D * H * W)
        var_loc = (res_w_clip ** 2 * m_stat).sum(dim=(1, 2, 3), keepdim=True) / torch.clamp(n_pap, min=1.0)
        var_loc = torch.clamp(var_loc, (self.scale_lo * sig_g) ** 2, (self.scale_hi * sig_g) ** 2)
        w_sig = n_pap / (n_pap + self.alpha_sig * N)
        sig_eb = torch.sqrt(w_sig * var_loc + (1.0 - w_sig) * (sig_g ** 2))
        return w_gate * torch.clamp(res / sig_eb, -self.clip_val, self.clip_val)

    def _compute_eb_pmln(
        self, x: torch.Tensor, m_stat: torch.Tensor,
        mu_g: torch.Tensor, sig_g: torch.Tensor
    ) -> torch.Tensor:
        """Empirical-Bayes Papyrus-Masked Local Scalar Normalization (mean/var O(N) GPU)."""
        B, D, H, W = x.shape
        N = float(D * H * W)
        n_pap = m_stat.sum(dim=(1, 2, 3), keepdim=True)
        mu_loc = (x * m_stat).sum(dim=(1, 2, 3), keepdim=True) / torch.clamp(n_pap, min=1.0)
        w_mu = n_pap / (n_pap + self.alpha_mu * N)
        mu_eb = w_mu * mu_loc + (1.0 - w_mu) * mu_g

        res = torch.clamp(x - mu_eb, -self.winsor_sig * sig_g, self.winsor_sig * sig_g)
        var_loc = ((res ** 2) * m_stat).sum(dim=(1, 2, 3), keepdim=True) / torch.clamp(n_pap, min=1.0)
        var_loc = torch.clamp(var_loc, (self.scale_lo * sig_g) ** 2, (self.scale_hi * sig_g) ** 2)
        w_sig = n_pap / (n_pap + self.alpha_sig * N)
        sig_eb = torch.sqrt(w_sig * var_loc + (1.0 - w_sig) * (sig_g ** 2))
        return torch.clamp((x - mu_eb) / sig_eb, -self.clip_val, self.clip_val)

    def _compute_paganin_dz2(self, x_det: torch.Tensor, w_gate: torch.Tensor) -> torch.Tensor:
        """Scale-normalized negative normal curvature (-d2/dz2) for Paganin phase fringes."""
        B, D, H, W = x_det.shape
        # Mild lateral smoothing to suppress shot noise
        x_s = _separable_blur_2d(x_det, self.dz2_sigma_xy)  # [B, D, H, W]
        # 1D Gaussian 2nd derivative along Z
        kz = -_make_gaussian_1d(self.dz2_sigma_z, order=2, device=x_det.device, dtype=x_det.dtype)
        rz = kz.numel() // 2
        # Treat (B*H*W, 1, D) for fast conv1d along Z
        xt = x_s.permute(0, 2, 3, 1).reshape(B * H * W, 1, D)
        xt = F.pad(xt, (rz, rz), mode="replicate")
        dz2 = F.conv1d(xt, kz.view(1, 1, -1))
        dz2 = dz2.view(B, H, W, D).permute(0, 3, 1, 2)
        # Scale by sigma_z^2 * 2.5 for O(1) variance matching C0/C1
        dz2 = dz2 * (self.dz2_sigma_z ** 2 * 2.5)
        return torch.clamp(w_gate * dz2, -self.clip_val, self.clip_val)

    def forward(
        self,
        I_u8: torch.Tensor,
        tau_otsu: torch.Tensor | float,
        mu_global: torch.Tensor | float,
        sigma_global: torch.Tensor | float,
        sat_hi: float = 254.0,
    ) -> torch.Tensor:
        """
        I_u8: [B, D, H, W] uint8 or float tensor in [0, 255].
        tau_otsu, mu_global, sigma_global: float or [B] tensor.
        Returns: [B, C, D, H, W] float32 normalized tensor.
        """
        if I_u8.ndim == 3:
            I_u8 = I_u8.unsqueeze(0)
        x = I_u8.to(dtype=torch.float32)
        B = x.shape[0]

        def _as_b111(val) -> torch.Tensor:
            if isinstance(val, torch.Tensor):
                t = val.to(device=x.device, dtype=torch.float32)
                return t.view(B, 1, 1, 1) if t.numel() == B else t.view(1, 1, 1, 1).expand(B, 1, 1, 1)
            return torch.full((B, 1, 1, 1), float(val), device=x.device, dtype=torch.float32)

        tau = _as_b111(tau_otsu)
        mu_g = _as_b111(mu_global)
        sig_g = torch.clamp(_as_b111(sigma_global), min=1.0)

        m_stat, w_gate = self._papyrus_stat_mask(x, tau, sig_g, sat_hi=sat_hi)

        if self.mode == "eb_pmln":
            return self._compute_eb_pmln(x, m_stat, mu_g, sig_g).unsqueeze(1)
        if self.mode == "vm_eb_plane":
            return self._compute_vm_eb_plane(x, m_stat, w_gate, mu_g, sig_g).unsqueeze(1)

        x_det = self._compute_vm_eb_nc(x, m_stat, w_gate, mu_g, sig_g)
        if self.mode == "vm_eb_nc":
            return x_det.unsqueeze(1)

        x_glob = torch.clamp((x - mu_g) / sig_g, -self.clip_val, self.clip_val)
        if self.mode == "eb_dual":
            return torch.stack([x_glob, x_det], dim=1)

        if self.mode == "eb_phys3":
            x_dz2 = self._compute_paganin_dz2(x_det, w_gate)
            return torch.stack([x_glob, x_det, x_dz2], dim=1)

        raise ValueError(f"Unknown mode: {self.mode}")


# =============================================================================
# 3. Deliverable 2: Physical-Scale Resampling + SurfaceLock-Attn-Z Pooler
# =============================================================================

@dataclass(frozen=True)
class PyramidSamplingPlan:
    """Exact pyramid level and anti-aliasing spec for physical-micrometer matching."""
    pyramid_level: int
    level_voxel_um: float
    target_voxel_um: float
    residual_ratio: float
    sigma_aa_px: float
    step_in_level_vox: float


def plan_physical_sampling(
    native_voxel_um: float,
    target_voxel_um: float = 7.91,
    max_pyramid_level: int = 3,
) -> PyramidSamplingPlan:
    """
    Compute optimal multi-resolution pyramid level and Gaussian anti-aliasing kernel width
    to sample any scroll (e.g. 2.00 um, 3.24 um, 7.91 um) onto canonical isotropic physical spacing.
    """
    if target_voxel_um >= native_voxel_um:
        lvl = min(max_pyramid_level, int(math.floor(math.log2(target_voxel_um / native_voxel_um))))
    else:
        lvl = 0
    lvl_um = native_voxel_um * (2 ** lvl)
    ratio = target_voxel_um / lvl_um
    sigma_aa = 0.5 * math.sqrt(max(0.0, ratio ** 2 - 1.0))
    return PyramidSamplingPlan(
        pyramid_level=lvl,
        level_voxel_um=lvl_um,
        target_voxel_um=target_voxel_um,
        residual_ratio=ratio,
        sigma_aa_px=sigma_aa,
        step_in_level_vox=ratio,
    )


class SurfaceLockAttnZPool(nn.Module):
    """
    Drop-in replacement for `z_projection_mode = "max"` in `vesuvius_unet`.

    Combines:
      1. Translation-equivariant 3x1x1 depth-context residual (preserves relief/dipole polarity)
      2. Shared-depth gated attention across all channels (prevents cross-channel noise cherry-picking)
      3. Lateral 5x5 smoothing of attention logits before softmax_z (enforces smooth physical surface
         tracking across +/-3..4 vox mesh drift while destroying single-pixel blank-papyrus noise bias)
      4. Centered Gaussian depth prior (rejects adjacent wrapped papyrus sheets at |z - z0| > 5)
      5. Learnable null-void sink logit (drains attention cleanly to 0 on air cracks/voids)

    Input:  F of shape [B, C, D, H, W]
    Output: F_2d of shape [B, C, H, W] (and optional expected depth map z_hat [B, 1, H, W])
    """

    def __init__(
        self,
        channels: int,
        hidden_ratio: int = 4,
        prior_sigma_vox: float = 4.5,
        lateral_smooth_k: int = 5,
        use_null_sink: bool = True,
        return_depth_map: bool = False,
    ):
        super().__init__()
        h_dim = max(16, channels // hidden_ratio)
        self.prior_sigma_vox = float(prior_sigma_vox)
        self.lateral_smooth_k = int(lateral_smooth_k)
        self.use_null_sink = bool(use_null_sink)
        self.return_depth_map = bool(return_depth_map)

        # Depth-local residual encoding normal gradient/dipole sign before pooling
        self.depth_ctx = nn.Conv3d(
            channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=channels, bias=False
        )
        # Initialize depth_ctx to near-zero so initial behavior starts cleanly from F
        nn.init.zeros_(self.depth_ctx.weight)

        # Gated MIL-style shared-depth attention scorer (Ilse et al.) with 3x1x1 depth context
        self.attn_v = nn.Conv3d(channels, h_dim, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.attn_u = nn.Conv3d(channels, h_dim, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.attn_w = nn.Conv3d(h_dim, 1, kernel_size=1, bias=True)

        # Learnable log-temperature (initialized to 1.0) & null-void sink logit (initialized to -2.0)
        self.log_temp = nn.Parameter(torch.zeros(1))
        if self.use_null_sink:
            self.null_logit = nn.Parameter(torch.tensor(-2.0))
        else:
            self.register_parameter("null_logit", None)

    def forward(self, feat_3d: torch.Tensor):
        B, C, D, H, W = feat_3d.shape
        # 1. Translation-equivariant depth-context enrichment
        h = feat_3d + self.depth_ctx(feat_3d)  # [B, C, D, H, W]

        # 2. Shared-depth gated attention logits [B, 1, D, H, W] -> [B, D, H, W]
        gate = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))
        logits = self.attn_w(gate).squeeze(1) * torch.exp(self.log_temp).clamp(0.25, 4.0)

        # 3. Lateral smoothing of attention logits to prevent per-pixel noise cherry-picking
        if self.lateral_smooth_k > 1:
            pad = self.lateral_smooth_k // 2
            logits = F.avg_pool2d(
                logits, kernel_size=self.lateral_smooth_k, stride=1, padding=pad, count_include_pad=False
            )

        # 4. Centered Gaussian depth prior (rejects adjacent wrapped layers)
        z_coords = torch.arange(D, device=feat_3d.device, dtype=feat_3d.dtype)
        z_center = 0.5 * (D - 1)
        prior = -0.5 * ((z_coords - z_center) / self.prior_sigma_vox) ** 2  # [D]
        logits = logits + prior.view(1, D, 1, 1)

        # 5. Softmax over depth with optional null-void sink
        if self.use_null_sink:
            null_pad = self.null_logit.view(1, 1, 1, 1).expand(B, 1, H, W)
            logits_aug = torch.cat([logits, null_pad], dim=1)  # [B, D+1, H, W]
            weights_aug = F.softmax(logits_aug, dim=1)
            weights = weights_aug[:, :D, :, :]                 # sum_z <= 1; -> 0 on voids!
        else:
            weights = F.softmax(logits, dim=1)                 # [B, D, H, W]

        pooled = torch.sum(h * weights.unsqueeze(1), dim=2)    # [B, C, H, W]
        if self.return_depth_map:
            denom = torch.clamp(weights.sum(dim=1, keepdim=True), min=1e-6)
            z_hat = torch.sum(weights * z_coords.view(1, D, 1, 1), dim=1, keepdim=True) / denom
            return pooled, z_hat
        return pooled


class LogSumExpZPool(nn.Module):
    """Lightweight 1-parameter-per-channel LogSumExp (SmoothMax) baseline replacement for max_z."""

    def __init__(self, channels: int, init_tau: float = 1.5):
        super().__init__()
        self.log_tau = nn.Parameter(torch.full((1, channels, 1, 1, 1), math.log(init_tau)))

    def forward(self, feat_3d: torch.Tensor) -> torch.Tensor:
        D = feat_3d.shape[2]
        tau = torch.exp(self.log_tau).clamp(0.1, 10.0)
        scaled = tau * feat_3d
        # Subtract log(D) so LSE(const) = const (zero constant offset bias)
        lse = (torch.logsumexp(scaled, dim=2) - math.log(D)) / tau.squeeze(2)
        return lse


# =============================================================================
# 4. Deliverable 3: Asymmetric Margin-Based Label Smoothing + Hard-Negative Loss
# =============================================================================

class AMbLSHardNegLoss(nn.Module):
    """
    Calibrated Asymmetric Margin-Based Label Smoothing + Hard-Negative Margin Barrier.

    Replaces ScrollPrize/villa's default 0.5 symmetric label smoothing (0.25/0.75 targets,
    which collapses negative logit margin to -1.099 and actively pushes confident blank papyrus
    upward toward p=0.25).

    Loss:
      L = BCE(z, y_asym)
          + lam_hn  * mean( w_hn * (1 - y) * max(0, z + m_neg)^2 )
          + lam_cap * mean( max(0, |z| - m_cap) )

    Features:
      - Asymmetric smoothing: y_pos = 1 - eps_pos (default 0.95 for blurry stroke boundaries),
        y_neg = eps_neg (default 0.0 for verified ink-free papyrus).
      - Optional stroke-boundary halo exclusion (`boundary_ignore_mask`) so unannotated ink edges
        are not penalized by the hard-negative hinge.
      - Safe on 100%-blank patches (zero Dice division instability).
    """

    def __init__(
        self,
        eps_pos: float = 0.05,
        eps_neg: float = 0.0,
        m_neg: float = 2.0,       # Forces negatives below z = -2.0 (p < 0.119)
        lam_hn: float = 0.5,      # Hard-negative quadratic hinge weight
        hn_boost: float = 2.0,    # Extra weight on verified hard-negative blank-papyrus pixels
        m_cap: float = 5.0,       # MbLS logit upper cap (prevents logit explosion, preserves ECE)
        lam_cap: float = 0.05,
        pos_weight: Optional[float] = None,
    ):
        super().__init__()
        self.eps_pos = float(eps_pos)
        self.eps_neg = float(eps_neg)
        self.m_neg = float(m_neg)
        self.lam_hn = float(lam_hn)
        self.hn_boost = float(hn_boost)
        self.m_cap = float(m_cap)
        self.lam_cap = float(lam_cap)
        self.pos_weight = pos_weight

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        hard_neg_mask: Optional[torch.Tensor] = None,
        boundary_halo_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        y = targets.to(dtype=logits.dtype)
        y_asym = y * (1.0 - self.eps_pos) + (1.0 - y) * self.eps_neg

        pw = None if self.pos_weight is None else torch.tensor(
            self.pos_weight, device=logits.device, dtype=logits.dtype
        )
        bce = F.binary_cross_entropy_with_logits(logits, y_asym, pos_weight=pw, reduction="none")

        # Hard-negative hinge strictly on negative pixels (excluding optional stroke boundary halo)
        neg = 1.0 - y
        if boundary_halo_mask is not None:
            neg = neg * (1.0 - boundary_halo_mask.to(dtype=logits.dtype))
        w_hn = neg
        if hard_neg_mask is not None:
            w_hn = w_hn * (1.0 + (self.hn_boost - 1.0) * hard_neg_mask.to(dtype=logits.dtype))
        hn_pen = w_hn * (F.relu(logits + self.m_neg) ** 2)

        # MbLS inequality cap on |z| <= m_cap (zero penalty inside [-m_cap, +m_cap])
        cap_pen = F.relu(torch.abs(logits) - self.m_cap)

        total = bce + self.lam_hn * hn_pen + self.lam_cap * cap_pen
        if valid_mask is not None:
            vm = valid_mask.to(dtype=logits.dtype)
            return (total * vm).sum() / torch.clamp(vm.sum(), min=1.0)
        return total.mean()


# =============================================================================
# 5. Built-In Self-Test & Throughput Verification
# =============================================================================

if __name__ == "__main__":
    import time

    torch.manual_seed(0)
    B, D, H, W = 4, 24, 128, 128
    # Standard synthetic patch + extreme edge cases (all-0 void, all-255 saturated, 99% void)
    x_norm = torch.randint(100, 180, (B, D, H, W), dtype=torch.uint8)
    x_norm[1] = 0
    x_norm[2] = 255
    x_norm[3] = 10
    x_norm[3, :, :12, :12] = 140  # <1% papyrus

    for mode in ["eb_pmln", "vm_eb_plane", "vm_eb_nc", "eb_dual", "eb_phys3"]:
        op = PhysicsRadiometricNormalizer(mode=mode)
        t0 = time.perf_counter()
        out = op(x_norm, tau_otsu=75.0, mu_global=140.0, sigma_global=18.0)
        dt = (time.perf_counter() - t0) * 1000.0 / B
        assert out.shape == (B, op.out_channels, D, H, W), f"Bad shape {out.shape}"
        assert torch.isfinite(out).all(), f"NaN/Inf detected in mode={mode}"
        assert out.abs().max().item() <= 4.0001, f"Clip violated in mode={mode}"
        print(f"[PASS] PhysicsRadiometricNormalizer({mode:<11}): shape={tuple(out.shape)}, {dt:.2f} ms/patch (CPU)")

    # Test SurfaceLockAttnZPool & gradient flow
    feat = torch.randn(B, 32, D, H, W, requires_grad=True)
    pool = SurfaceLockAttnZPool(channels=32, return_depth_map=True)
    t0 = time.perf_counter()
    pooled, z_hat = pool(feat)
    dt_p = (time.perf_counter() - t0) * 1000.0 / B
    assert pooled.shape == (B, 32, H, W) and z_hat.shape == (B, 1, H, W)
    # Test AMbLSHardNegLoss on mixed + 100%-blank patch
    head = nn.Conv2d(32, 1, 1)
    logits = head(pooled)
    targets = torch.zeros(B, 1, H, W)
    targets[0, :, 40:80, 40:80] = 1.0  # batch 1..3 are 100% blank!
    hn_mask = torch.zeros_like(targets)
    hn_mask[1:] = 1.0
    crit = AMbLSHardNegLoss()
    loss = crit(logits, targets, hard_neg_mask=hn_mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(feat.grad).all()
    n_params = sum(p.numel() for p in pool.parameters())
    print(f"[PASS] SurfaceLockAttnZPool: params={n_params}, {dt_p:.2f} ms/patch (CPU), grad_norm={feat.grad.norm():.3f}")
    print(f"[PASS] AMbLSHardNegLoss (mixed + 100%-blank batches): loss={loss.item():.4f}")
