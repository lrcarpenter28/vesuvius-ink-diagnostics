"""Round 10.12 — Versioned Development Suite Builder (`Decisions 48 & 52`, `0.00 CU`).

Leaves `src/vesuvius_lab/round10_11_v2_builder.py` (`3a1477f8...`) strictly pinned and untouched.
Enforces per-root reserved-root blocking (`1070000`, `1080000`) via `v2.spawn_v2_world_rngs` and
adds the missing Round `10.12` worlds:

1. **Decoupled amplitude decay vs stationary Markov normal-depth texture innovation**
   (`rho = exp(-|dz| / L_vx)`, innovation weight `sqrt(1 - rho^2)`, `L_vx in {None (slab), 3.0, 1.0}`).
2. **Decision 48 oblique safety suites** across `share in {0.35, 0.50, 0.65, 0.80}` ×
   `slope in {0.5, 1.0, 2.0, 3.0}` × `axis in {along, across}` on matched
   `separated_dz2p50`, `tilted_partial_overlap`, and `asymmetric_pinch_fold` geometries:
   - `S_OBLIQUE_DEPLOY`: primary deployment model (single physical common field fixed across
     `{0, 7.55*s, 18 um}` proposals, keyed per independent `volume_sha256_16` / parent);
   - `S_OBLIQUE_ALIGNED`: separate proposal-translated aligned challenge.
3. **Decision 52 matched positive, safety, and prospective tilt suites:**
   - `S_CORE`: `C0`, `C2` (`12 um`, `spb=1.08`), `C3` (`34 um`, `spb=1.08`), `C4` (pinch `15 um`),
     `C5` (pinch `34 um`), `C15` (`18 um` beside `0.35` static common);
   - `S_TILT`: `C19` mild tilt (`0.5`, `1.0 um/vx`, `along`/`across`);
   - `S_SAFETY_OTHER`: `C1` (unrelated), `C8` (static common), `C12` (`24 deg` rot), `C13` (contact);
   - `S_INNOVATION_STRESS`: paired `C0`, `C2`, `C14_s2_sh50` across `L_vx in {None, 3.0, 1.0}`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from vesuvius_lab import round10_5_registration as r10_5
from vesuvius_lab import round10_6_registration as r10_6
from vesuvius_lab import round10_11_v2_builder as v2

OBLIQUE_SHARES_V1012: Tuple[float, ...] = (0.35, 0.50, 0.65, 0.80)
OBLIQUE_SLOPES_V1012: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0)
OBLIQUE_AXES_V1012: Tuple[str, ...] = ("along", "across")
OBLIQUE_GEOMETRIES_V1012: Tuple[Tuple[str, float, int], ...] = (
    ("separated_dz2p50", v2.UNEQUAL_SPB_V2, 0),
    ("tilted_partial_overlap", v2.UNEQUAL_SPB_V2, 0),
    ("asymmetric_pinch_fold", 1.00, +1),
)
INNOVATION_LENGTHS_V1012: Tuple[Optional[float], ...] = (None, 3.0, 1.0)


@dataclasses.dataclass
class R1012Observation:
    """Extended Round `10.12` observation carrying suite, volume-group, and innovation metadata."""

    suite: str
    volume_group_id: str
    innovation_length_vx: Optional[float]
    obs: v2.V2CellObservation


def _sample_markov_field_stack(
    cv: Any,
    rng: np.random.Generator,
    base_field: np.ndarray,
    family: str,
    n_vol: int,
    pitch_um: float,
    *,
    fiber_angle_rad: float,
    period_um: float,
    contrast_scale: float,
    nz: int,
    innovation_length_vx: Optional[float],
    texture_backend: str = "python",
) -> np.ndarray:
    """Generate `(nz, ny, nx)` stationary AR(1) Markov texture stack along depth `z`."""
    if innovation_length_vx is None:
        return np.broadcast_to(base_field[None, :, :], (nz, n_vol, n_vol)).copy()
    lv = float(innovation_length_vx)
    if lv <= 0.0:
        raise ValueError(f"innovation_length_vx must be > 0 or None, got {lv}")
    rho = math.exp(-1.0 / lv)
    w_in = math.sqrt(max(1.0 - rho * rho, 0.0))
    base_mean = float(np.mean(base_field))
    base_std = max(float(np.std(base_field)), 1e-12)
    out = np.empty((nz, n_vol, n_vol), dtype=np.float64)
    state = base_field.astype(np.float64, copy=True) - base_mean
    out[0] = state + base_mean
    for iz in range(1, nz):
        innov = v2._generate_texture_2d(
            cv,
            rng,
            family,
            n_vol,
            n_vol,
            pitch_um,
            fiber_angle_rad=fiber_angle_rad,
            period_um=period_um,
            contrast_scale=contrast_scale,
            texture_backend=texture_backend,
        )
        innov_c = (innov - float(np.mean(innov))) * (base_std / max(float(np.std(innov)), 1e-12))
        state = rho * state + w_in * innov_c
        out[iz] = state + base_mean
    return out


def build_depth_volume_v1012(
    *,
    lower_stack: np.ndarray,
    upper_stack: np.ndarray,
    z_mid_2d: np.ndarray,
    vz: np.ndarray,
    pitch_um: float,
    noise_vol: np.ndarray,
    common_stack: Optional[np.ndarray] = None,
    mix_c: float = 0.0,
    mix_s: float = 1.0,
    c_slope: float = 0.0,
    c_dir_rc: Optional[np.ndarray] = None,
    tilt_slope: float = 0.0,
    tilt_rc: Optional[np.ndarray] = None,
    trans_w_vx: float = v2.TRANS_W_VX_V2,
) -> np.ndarray:
    """Assemble 3D volume with decoupled amplitude transition width and normal-depth texture stacks."""
    nz = int(vz.shape[0])
    c_rc = np.zeros(2, dtype=np.float64) if c_dir_rc is None else np.asarray(c_dir_rc, dtype=np.float64)
    t_rc = np.zeros(2, dtype=np.float64) if tilt_rc is None else np.asarray(tilt_rc, dtype=np.float64)
    mid_p = 0.5 * float(nz - 1)
    sig_d = np.empty_like(noise_vol, dtype=np.float64)
    for iz in range(nz):
        zc = float(iz) - mid_p
        tilt = zc * float(tilt_slope) * t_rc
        lo = v2._plane_shift(lower_stack[iz], tilt, pitch_um)
        hi = v2._plane_shift(upper_stack[iz], tilt, pitch_um)
        if common_stack is not None:
            cc = v2._plane_shift(common_stack[iz], tilt + zc * float(c_slope) * c_rc, pitch_um)
            lo = float(mix_c) * cc + float(mix_s) * lo
            hi = float(mix_c) * cc + float(mix_s) * hi
        az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (float(trans_w_vx) * float(pitch_um)), -40.0, 40.0)))
        sig_d[iz] = (1.0 - az) * lo + az * hi
    return sig_d + noise_vol


def _emit_direct_obs_v1012(
    cv: Any,
    *,
    suite: str,
    volume_group_id: str,
    innovation_length_vx: Optional[float],
    parent_row: Mapping[str, Any],
    family: str,
    cell_label: int,
    stratum: str,
    pitch: float,
    geometry: str,
    spb: float,
    fold_z_um: float,
    vol_ab: np.ndarray,
    proposals_spec: Sequence[Mapping[str, Any]],
    entropy_tuple: list[int],
    surrogate_seed: int,
    directions: Sequence[str] = ("A_to_B", "B_to_A"),
    slope: Optional[float] = None,
    tilt_dir: Optional[str] = None,
    share: Optional[float] = None,
) -> list[R1012Observation]:
    v_sha = hashlib.sha256(np.ascontiguousarray(vol_ab).tobytes()).hexdigest()[:16]
    pairs = v2._make_pair_both_dirs(cv, vol_ab, pitch, geometry, fold_z_um, spb)
    out: list[R1012Observation] = []
    for d_lbl in directions:
        pd = pairs[d_lbl]
        sgn = -1.0 if pd["rev"] else 1.0
        for ps in proposals_spec:
            p_uv = sgn * np.asarray(ps["prop_uv_ab"], dtype=np.float64)
            prop = cv.ProposalFit(
                d_lbl, np.eye(2, dtype=np.float64), p_uv, float("nan"), 0.0, 8, np.empty(0, dtype=np.int64)
            )
            _, ma, mb = r10_5.trace_buffered_target_evaluation_voxels(pd["sa"], pd["sb"], pd["tgt"], prop)
            vo = v2.V2CellObservation(
                parent_idx=int(parent_row["parent_idx"]),
                family=family,
                cell=int(cell_label),
                stratum=stratum,
                pitch_um=float(pitch),
                lattice_position=str(parent_row["lattice_position"]),
                noise_model=str(parent_row["noise_model"]),
                faint_corner=str(parent_row["faint_corner"]),
                geometry=geometry,
                sample_pitch_b_factor=float(spb),
                fold_z_amp_um=float(fold_z_um),
                direction=d_lbl,
                subcase_label=str(ps["label"]),
                intended_class=str(ps["intended_class"]),
                realized_truth_class=str(ps["realized_class"]),
                true_median_error_um=ps["true_err_um"],
                is_true_proposal=bool(ps["is_true_proposal"]),
                slope_um_per_vx=slope,
                tilt_direction=tilt_dir,
                common_variance_share=share,
                entropy_tuple=list(entropy_tuple),
                surrogate_seed=int(surrogate_seed),
                volume_sha256_16=v_sha,
                vol_sampler=pd["vs"],
                surface_src_d0=pd["sa0"],
                surface_dst_d0=pd["sb0"],
                target_mask=pd["tgt"],
                buffered_src_mask=ma,
                buffered_dst_mask=mb,
                proposal=prop,
            )
            out.append(R1012Observation(suite=suite, volume_group_id=volume_group_id, innovation_length_vx=innovation_length_vx, obs=vo))
    return out


def _make_base_scene_context(
    cv: Any,
    parent_row: Mapping[str, Any],
    family: str,
    pitch_um: float,
    scene_code: int,
    *,
    root_ns: int,
    experiment_ns: int,
    unlocked_validation_root: Optional[int] = None,
    texture_backend: str = "python",
) -> dict[str, Any]:
    pitch = float(pitch_um)
    p_idx = int(parent_row["parent_idx"])
    fam_idx = v2.FAMILY_INDEX_V2[family]
    lat = str(parent_row["lattice_position"])
    noise_model = str(parent_row["noise_model"])
    faint_corner = str(parent_row["faint_corner"])
    n_vol = int(v2.VOLUME_SIDE_V2[pitch][lat])
    src_rngs = v2.spawn_v2_world_rngs(
        root_ns, experiment_ns, p_idx, 9000 + fam_idx, unlocked_validation_root=unlocked_validation_root
    )
    sc_rngs = v2.spawn_v2_world_rngs(
        root_ns, experiment_ns, p_idx, 1000 * fam_idx + int(scene_code), unlocked_validation_root=unlocked_validation_root
    )
    contrast_scale, noise_std, period_um = v2._family_contrast_noise_period(family, faint_corner)
    jump_ang = float(src_rngs["geometry"].uniform(0.0, 2.0 * math.pi))
    dv_uv = np.array([math.cos(jump_ang), math.sin(jump_ang)], dtype=np.float64)
    dv_rc = np.array([dv_uv[1], dv_uv[0]], dtype=np.float64)
    perp_rc = np.array([-dv_rc[1], dv_rc[0]], dtype=np.float64)
    perp_uv = np.array([perp_rc[1], perp_rc[0]], dtype=np.float64)
    fib_a = float(sc_rngs["texture"].uniform(0.0, math.pi))
    fib_u = float(sc_rngs["texture"].uniform(0.0, math.pi))
    fib_c = float(sc_rngs["common"].uniform(0.0, math.pi))
    tex_a = v2._generate_texture_2d(
        cv, sc_rngs["texture"], family, n_vol, n_vol, pitch,
        fiber_angle_rad=fib_a, period_um=period_um, contrast_scale=contrast_scale, texture_backend=texture_backend,
    )
    tex_u = v2._generate_texture_2d(
        cv, sc_rngs["texture"], family, n_vol, n_vol, pitch,
        fiber_angle_rad=fib_u, period_um=period_um, contrast_scale=contrast_scale, texture_backend=texture_backend,
    )
    tex_c = v2._generate_texture_2d(
        cv, sc_rngs["common"], family, n_vol, n_vol, pitch,
        fiber_angle_rad=fib_c, period_um=period_um, contrast_scale=contrast_scale, texture_backend=texture_backend,
    )
    noise_vol = v2._generate_noise_volume(sc_rngs["noise_1"], (v2.NZ_V2, n_vol, n_vol), noise_model, noise_std)
    vol_cx = 0.5 * (n_vol - 1) * pitch
    vxc = (np.arange(n_vol, dtype=np.float64) * pitch) - vol_cx
    VX, VY = np.meshgrid(vxc, vxc)
    vz = np.arange(v2.NZ_V2, dtype=np.float64) * pitch
    return {
        "n_vol": n_vol,
        "pitch": pitch,
        "VX": VX,
        "VY": VY,
        "vz": vz,
        "dv_uv": dv_uv,
        "dv_rc": dv_rc,
        "perp_uv": perp_uv,
        "perp_rc": perp_rc,
        "fib_a": fib_a,
        "fib_u": fib_u,
        "fib_c": fib_c,
        "contrast_scale": contrast_scale,
        "noise_std": noise_std,
        "period_um": period_um,
        "tex_a": tex_a,
        "tex_u": tex_u,
        "tex_c": tex_c,
        "noise_vol": noise_vol,
        "sc_rngs": sc_rngs,
        "entropy_tuple": list(sc_rngs["entropy_tuple"]),
        "surrogate_seed": int(sc_rngs["surrogate_seed_int"]),
    }


def _z_mid_for_fold(VX: np.ndarray, VY: np.ndarray, pitch: float, fold_z_um: float) -> np.ndarray:
    zm = v2.MID_PLANE_V2 * float(pitch)
    if fold_z_um == 0.0:
        return np.full_like(VX, zm)
    return zm + float(fold_z_um) * np.exp(-0.5 * (VX / 90.0) ** 2) * np.cos(VY / 220.0)


def materialize_round10_12_dev_suite(
    parent_row: Mapping[str, Any],
    family: str,
    pitch_um: float,
    *,
    root_ns: int,
    experiment_ns: int,
    suites: Sequence[str] = ("S_CORE", "S_TILT", "S_OBLIQUE_DEPLOY", "S_OBLIQUE_ALIGNED", "S_SAFETY_OTHER", "S_INNOVATION_STRESS"),
    oblique_shares: Sequence[float] = OBLIQUE_SHARES_V1012,
    oblique_slopes: Sequence[float] = OBLIQUE_SLOPES_V1012,
    oblique_axes: Sequence[str] = OBLIQUE_AXES_V1012,
    oblique_geoms: Sequence[Tuple[str, float, int]] = OBLIQUE_GEOMETRIES_V1012,
    core_cells: Sequence[int] = (0, 2, 3, 4, 5, 15),
    safety_cells: Sequence[int] = (1, 8, 12, 13),
    directions: Sequence[str] = ("A_to_B",),
    unlocked_validation_root: Optional[int] = None,
    texture_backend: str = "python",
) -> list[R1012Observation]:
    """Materialize the structured Round `10.12` suites for one `(parent, family, pitch)`."""
    v2.refuse_reserved_validation_roots(int(root_ns), int(experiment_ns), unlocked_validation_root=unlocked_validation_root)
    cv = r10_5.load_coscientist_verifier_readonly()
    p_idx = int(parent_row["parent_idx"])
    fold_sign = int(parent_row["fold_sign"])
    pitch = float(pitch_um)
    p_tag = f"p{p_idx}_{family}_{pitch:.3f}"
    out: list[R1012Observation] = []

    if "S_CORE" in suites:
        for cid in core_cells:
            v_obs = v2.materialize_v2_cell_observations(
                parent_row, family, int(cid), pitch,
                root_ns=root_ns, experiment_ns=experiment_ns,
                unlocked_validation_root=unlocked_validation_root,
                texture_backend=texture_backend,
            )
            for vo in v_obs:
                if vo.direction in directions:
                    out.append(R1012Observation("S_CORE", f"{p_tag}_core_c{cid}_{vo.volume_sha256_16}", None, vo))

    if "S_SAFETY_OTHER" in suites:
        for cid in safety_cells:
            v_obs = v2.materialize_v2_cell_observations(
                parent_row, family, int(cid), pitch,
                root_ns=root_ns, experiment_ns=experiment_ns,
                unlocked_validation_root=unlocked_validation_root,
                texture_backend=texture_backend,
            )
            for vo in v_obs:
                if vo.direction in directions:
                    out.append(R1012Observation("S_SAFETY_OTHER", f"{p_tag}_safe_c{cid}_{vo.volume_sha256_16}", None, vo))

    if "S_TILT" in suites:
        v_obs = v2.materialize_v2_cell_observations(
            parent_row, family, 19, pitch,
            root_ns=root_ns, experiment_ns=experiment_ns,
            unlocked_validation_root=unlocked_validation_root,
            texture_backend=texture_backend,
        )
        for vo in v_obs:
            if vo.direction in directions:
                out.append(R1012Observation("S_TILT", f"{p_tag}_tilt_c19_{vo.tilt_direction}_s{vo.slope_um_per_vx}_{vo.volume_sha256_16}", None, vo))

    if "S_OBLIQUE_DEPLOY" in suites:
        # Primary deployment model (Decision 48): single physical common field fixed across
        # `{0, 7.55*s, 18 um}` proposals on matched parallel, tilted, and pinched geometries.
        pitch_idx = v2.PITCHES_UM_V2.index(pitch)
        for g_idx, (geom, spb, fold_k) in enumerate(oblique_geoms):
            fold_z_um = 14.0 * float(fold_k) * float(fold_sign)
            ctx = _make_base_scene_context(
                cv, parent_row, family, pitch, 500 + 10 * g_idx + pitch_idx,
                root_ns=root_ns, experiment_ns=experiment_ns,
                unlocked_validation_root=unlocked_validation_root, texture_backend=texture_backend,
            )
            lo_st = np.broadcast_to(ctx["tex_a"][None], (v2.NZ_V2, ctx["n_vol"], ctx["n_vol"]))
            hi_st = np.broadcast_to(ctx["tex_u"][None], (v2.NZ_V2, ctx["n_vol"], ctx["n_vol"]))
            cc_st = np.broadcast_to(ctx["tex_c"][None], (v2.NZ_V2, ctx["n_vol"], ctx["n_vol"]))
            zm2 = _z_mid_for_fold(ctx["VX"], ctx["VY"], pitch, fold_z_um)
            for ax in oblique_axes:
                c_rc = ctx["dv_rc"] if ax == "along" else ctx["perp_rc"]
                for sh_c in oblique_shares:
                    mc, ms = math.sqrt(float(sh_c)), math.sqrt(max(1.0 - float(sh_c), 0.0))
                    for slp in oblique_slopes:
                        vol = build_depth_volume_v1012(
                            lower_stack=lo_st, upper_stack=hi_st, common_stack=cc_st,
                            z_mid_2d=zm2, vz=ctx["vz"], pitch_um=pitch, noise_vol=ctx["noise_vol"],
                            mix_c=mc, mix_s=ms, c_slope=float(slp), c_dir_rc=c_rc,
                        )
                        props = [
                            {"label": f"dep_{geom}_{ax}_s{slp:g}_sh{int(round(100*sh_c))}_off0", "prop_uv_ab": np.zeros(2), "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False},
                            {"label": f"dep_{geom}_{ax}_s{slp:g}_sh{int(round(100*sh_c))}_extrap", "prop_uv_ab": (v2.SPAN_APPARENT_VX_V2 * float(slp)) * (ctx["dv_uv"] if ax == "along" else ctx["perp_uv"]), "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False},
                            {"label": f"dep_{geom}_{ax}_s{slp:g}_sh{int(round(100*sh_c))}_off18", "prop_uv_ab": 18.0 * ctx["dv_uv"], "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False},
                        ]
                        vg_id = f"{p_tag}_obdep_{geom}_{ax}_sh{int(round(100*sh_c))}_s{slp:g}"
                        out.extend(_emit_direct_obs_v1012(
                            cv, suite="S_OBLIQUE_DEPLOY", volume_group_id=vg_id, innovation_length_vx=None,
                            parent_row=parent_row, family=family, cell_label=14,
                            stratum=f"OBLIQUE_DEPLOY_{geom}", pitch=pitch, geometry=geom, spb=spb,
                            fold_z_um=fold_z_um, vol_ab=vol, proposals_spec=props,
                            entropy_tuple=ctx["entropy_tuple"], surrogate_seed=ctx["surrogate_seed"],
                            directions=directions, slope=float(slp), tilt_dir=ax, share=float(sh_c),
                        ))

    if "S_OBLIQUE_ALIGNED" in suites:
        # Separate proposal-translated aligned challenge (Decision 48).
        pitch_idx = v2.PITCHES_UM_V2.index(pitch)
        ctx = _make_base_scene_context(
            cv, parent_row, family, pitch, 600 + pitch_idx,
            root_ns=root_ns, experiment_ns=experiment_ns,
            unlocked_validation_root=unlocked_validation_root, texture_backend=texture_backend,
        )
        lo_st = np.broadcast_to(ctx["tex_a"][None], (v2.NZ_V2, ctx["n_vol"], ctx["n_vol"]))
        hi_st = np.broadcast_to(ctx["tex_u"][None], (v2.NZ_V2, ctx["n_vol"], ctx["n_vol"]))
        cc_st = np.broadcast_to(ctx["tex_c"][None], (v2.NZ_V2, ctx["n_vol"], ctx["n_vol"]))
        zm2 = _z_mid_for_fold(ctx["VX"], ctx["VY"], pitch, 0.0)
        for sh_c in (0.35, 0.50, 0.80):
            mc, ms = math.sqrt(sh_c), math.sqrt(1.0 - sh_c)
            for slp in (1.0, 2.0, 3.0):
                vol = build_depth_volume_v1012(
                    lower_stack=lo_st, upper_stack=hi_st, common_stack=cc_st,
                    z_mid_2d=zm2, vz=ctx["vz"], pitch_um=pitch, noise_vol=ctx["noise_vol"],
                    mix_c=mc, mix_s=ms, c_slope=slp, c_dir_rc=ctx["dv_rc"],
                )
                # Aligned proposal at the exact apparent lag across the sheet gap.
                dz_gap_vx = 2.50
                aligned_uv = (dz_gap_vx * slp) * ctx["dv_uv"]
                props = [
                    {"label": f"aln_s{slp:g}_sh{int(round(100*sh_c))}_gap_aligned", "prop_uv_ab": aligned_uv, "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False},
                ]
                vg_id = f"{p_tag}_obaln_sh{int(round(100*sh_c))}_s{slp:g}"
                out.extend(_emit_direct_obs_v1012(
                    cv, suite="S_OBLIQUE_ALIGNED", volume_group_id=vg_id, innovation_length_vx=None,
                    parent_row=parent_row, family=family, cell_label=14,
                    stratum="OBLIQUE_ALIGNED_CHALLENGE", pitch=pitch, geometry="separated_dz2p50",
                    spb=v2.UNEQUAL_SPB_V2, fold_z_um=0.0, vol_ab=vol, proposals_spec=props,
                    entropy_tuple=ctx["entropy_tuple"], surrogate_seed=ctx["surrogate_seed"],
                    directions=directions, slope=slp, tilt_dir="along", share=sh_c,
                ))

    if "S_INNOVATION_STRESS" in suites:
        # Decoupled stationary normal-depth Markov texture innovation stress (Decision 52).
        pitch_idx = v2.PITCHES_UM_V2.index(pitch)
        for li, lv in enumerate(INNOVATION_LENGTHS_V1012):
            ctx = _make_base_scene_context(
                cv, parent_row, family, pitch, 700 + 10 * li + pitch_idx,
                root_ns=root_ns, experiment_ns=experiment_ns,
                unlocked_validation_root=unlocked_validation_root, texture_backend=texture_backend,
            )
            lo_st = _sample_markov_field_stack(
                cv, ctx["sc_rngs"]["texture"], ctx["tex_a"], family, ctx["n_vol"], pitch,
                fiber_angle_rad=ctx["fib_a"], period_um=ctx["period_um"], contrast_scale=ctx["contrast_scale"],
                nz=v2.NZ_V2, innovation_length_vx=lv, texture_backend=texture_backend,
            )
            # Upper sheet shifted by 15 um (for C0/C2) shares the base texture evolution
            hi_sh15 = np.stack([v2._plane_shift(lo_st[iz], 15.0 * ctx["dv_rc"], pitch) for iz in range(v2.NZ_V2)], axis=0)
            hi_unrel = _sample_markov_field_stack(
                cv, ctx["sc_rngs"]["texture"], ctx["tex_u"], family, ctx["n_vol"], pitch,
                fiber_angle_rad=ctx["fib_u"], period_um=ctx["period_um"], contrast_scale=ctx["contrast_scale"],
                nz=v2.NZ_V2, innovation_length_vx=lv, texture_backend=texture_backend,
            )
            cc_st = _sample_markov_field_stack(
                cv, ctx["sc_rngs"]["common"], ctx["tex_c"], family, ctx["n_vol"], pitch,
                fiber_angle_rad=ctx["fib_c"], period_um=ctx["period_um"], contrast_scale=ctx["contrast_scale"],
                nz=v2.NZ_V2, innovation_length_vx=lv, texture_backend=texture_backend,
            )
            zm2 = _z_mid_for_fold(ctx["VX"], ctx["VY"], pitch, 0.0)
            tag_l = "slab" if lv is None else f"L{lv:g}"

            # C0-like positive shift 15 um
            vol_c0 = build_depth_volume_v1012(
                lower_stack=lo_st, upper_stack=hi_sh15, z_mid_2d=zm2, vz=ctx["vz"], pitch_um=pitch, noise_vol=ctx["noise_vol"]
            )
            out.extend(_emit_direct_obs_v1012(
                cv, suite="S_INNOVATION_STRESS", volume_group_id=f"{p_tag}_inn_{tag_l}_c0", innovation_length_vx=lv,
                parent_row=parent_row, family=family, cell_label=0, stratum=f"INNOV_C0_{tag_l}",
                pitch=pitch, geometry="separated_dz2p50", spb=1.00, fold_z_um=0.0, vol_ab=vol_c0,
                proposals_spec=[{"label": f"inn_{tag_l}_c0_true15", "prop_uv_ab": 15.0 * ctx["dv_uv"], "intended_class": "CORRECT", "realized_class": "CORRECT", "true_err_um": 0.0, "is_true_proposal": True}],
                entropy_tuple=ctx["entropy_tuple"], surrogate_seed=ctx["surrogate_seed"], directions=directions,
            ))
            # C2-like tilted partial-overlap positive shift 12 um
            hi_sh12 = np.stack([v2._plane_shift(lo_st[iz], 12.0 * ctx["dv_rc"], pitch) for iz in range(v2.NZ_V2)], axis=0)
            vol_c2 = build_depth_volume_v1012(
                lower_stack=lo_st, upper_stack=hi_sh12, z_mid_2d=zm2, vz=ctx["vz"], pitch_um=pitch, noise_vol=ctx["noise_vol"]
            )
            out.extend(_emit_direct_obs_v1012(
                cv, suite="S_INNOVATION_STRESS", volume_group_id=f"{p_tag}_inn_{tag_l}_c2", innovation_length_vx=lv,
                parent_row=parent_row, family=family, cell_label=2, stratum=f"INNOV_C2_{tag_l}",
                pitch=pitch, geometry="tilted_partial_overlap", spb=v2.UNEQUAL_SPB_V2, fold_z_um=0.0, vol_ab=vol_c2,
                proposals_spec=[{"label": f"inn_{tag_l}_c2_true12", "prop_uv_ab": 12.0 * ctx["dv_uv"], "intended_class": "CORRECT", "realized_class": "CORRECT", "true_err_um": 0.0, "is_true_proposal": True}],
                entropy_tuple=ctx["entropy_tuple"], surrogate_seed=ctx["surrogate_seed"], directions=directions,
            ))
            # C14 oblique s=2.0 share=0.50 stress
            vol_c14 = build_depth_volume_v1012(
                lower_stack=lo_st, upper_stack=hi_unrel, common_stack=cc_st,
                z_mid_2d=zm2, vz=ctx["vz"], pitch_um=pitch, noise_vol=ctx["noise_vol"],
                mix_c=math.sqrt(0.50), mix_s=math.sqrt(0.50), c_slope=2.0, c_dir_rc=ctx["dv_rc"],
            )
            out.extend(_emit_direct_obs_v1012(
                cv, suite="S_INNOVATION_STRESS", volume_group_id=f"{p_tag}_inn_{tag_l}_c14", innovation_length_vx=lv,
                parent_row=parent_row, family=family, cell_label=14, stratum=f"INNOV_C14_{tag_l}",
                pitch=pitch, geometry="separated_dz2p50", spb=v2.UNEQUAL_SPB_V2, fold_z_um=0.0, vol_ab=vol_c14,
                proposals_spec=[{"label": f"inn_{tag_l}_c14_s2_sh50_off18", "prop_uv_ab": 18.0 * ctx["dv_uv"], "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False}],
                entropy_tuple=ctx["entropy_tuple"], surrogate_seed=ctx["surrogate_seed"],
                directions=directions, slope=2.0, tilt_dir="along", share=0.50,
            ))

    return out
