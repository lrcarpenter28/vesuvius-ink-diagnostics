"""POST HOC, descriptive, not pre-registered.  Why did one oblique row pass the frozen span guard in Run C?

Run C missed its bar C1 in one unit of 48: world 20, family F3, material `oblique_common50_var_s3`, direction
`A_to_B`.  The fitted displacement of that row barely changes when outer stations are dropped, which is what the
guard reads as a real sheet displacement.  This script looks at the WORLD ITSELF, without the evaluator:

  * it re-derives the world of that unit from its recorded entropy tuple with the frozen builder's own draw order
    (the namespace `10696115` is already drawn; this is a second look at a world already seen, no new draw);
  * it checks that the rebuilt volume is the one the battery evaluated (same SHA-256 prefix as the row records);
  * for each outer-station pair it correlates the plane on the A side with the plane on the B side over a grid of
    lateral lags, inside the target disk, for the whole volume and for its two parts separately: the oblique
    structure shared by both sheets, and the two unrelated sheet textures.

Simplifications, all mine: station planes are read by linear interpolation in depth (the evaluator has its own ray
sampler), the correlation is a plain normalised correlation of the raw planes over the target disk (the evaluator
correlates filtered channels and fits a map), and the lag grid has a 2 um step.  The output describes the world; it
says nothing about what the evaluator would do on other worlds.

Usage:  python -B -W error::RuntimeWarning n9_posthoc_world20_station_correlation.py [--world 20 --family F3_voronoi_cellular --share 0.5 --slope 3]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402

C, G = A.C, A.G
NS = 10696115
ROWS = HERE / "n9_span_guard_confirmation_rows.csv"
NU_VX = (1.75, 2.75, 3.75, 4.75)  # recorded outer-station offsets of the frozen stencil on flat worlds
TARGET_RADIUS_UM = 95.0
LAG_MAX_UM, LAG_STEP_UM = 44.0, 2.0


def rebuild(world: int, family: str) -> dict[str, Any]:
    """The frozen builder's draws, in its order (`n9_span_guard_confirmation.oblique_world_n9`), keeping the parts."""
    import gaal11_flat_lib as F

    L = F.L
    A.refuse_reserved(NS, world, world)
    pitch = L.PITCHES[world % 2]
    rng = C.spawn_dev_rngs(NS, source_id=world, cell_id=L.FAMILIES.index(family))
    a = L._texture(rng["texture"], family, pitch)
    b = L._texture(rng["texture"], family, pitch)
    c_tex = L._texture(rng["texture"], family, pitch)
    e = rng["noise_1"].normal(0.0, 0.45, size=(L.NZ, L.N_XY, L.N_XY))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)  # (row, col)
    return {"L": L, "pitch": float(pitch), "a": a, "b": b, "c_tex": c_tex, "e": e, "dv_rc": dv, "dv_uv": np.array([dv[1], dv[0]]), "entropy_tuple": list(rng["entropy_tuple"])}


def volumes(w: dict[str, Any], share: float, slope: float) -> dict[str, np.ndarray]:
    L, pitch, dv = w["L"], w["pitch"], w["dv_rc"]
    rest = {0.8: 0.2, 0.5: 0.5}[share]  # the complement written out, as in the frozen builder
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(L.NZ) - L.MID) / 0.55)))[:, None, None]
    mix_ab = (1.0 - p_z) * w["a"] + p_z * w["b"]
    zc = np.arange(L.NZ, dtype=np.float64) - L.MID
    c_sh = np.stack([ndi.shift(w["c_tex"], (zc[k] * slope / pitch) * dv, order=3, mode="reflect") for k in range(L.NZ)], axis=0)
    common, unrelated = math.sqrt(share) * c_sh, math.sqrt(rest) * mix_ab
    return {"whole": common + unrelated + w["e"], "oblique_common_part": common, "unrelated_sheets_part": unrelated}


def plane(vol: np.ndarray, z: float) -> np.ndarray:
    k = int(math.floor(z))
    t = z - k
    return (1.0 - t) * vol[k] + t * vol[min(k + 1, vol.shape[0] - 1)]


def corr_surface(pa: np.ndarray, pb: np.ndarray, mask: np.ndarray, pitch: float) -> dict[str, Any]:
    """Normalised correlation of A(x) with B(x + lag) over the target disk, lag = (u, v) in um on a regular grid."""
    lags = np.arange(-LAG_MAX_UM, LAG_MAX_UM + 1e-9, LAG_STEP_UM)
    av = pa[mask] - pa[mask].mean()
    an = float(np.sqrt((av * av).sum()))
    out = np.zeros((lags.size, lags.size))
    for i, lv in enumerate(lags):  # v = row axis
        for j, lu in enumerate(lags):  # u = column axis
            bs = ndi.shift(pb, (-lv / pitch, -lu / pitch), order=3, mode="reflect")  # bs(x) = B(x + lag)
            bv = bs[mask] - bs[mask].mean()
            out[i, j] = float((av * bv).sum() / (an * math.sqrt(float((bv * bv).sum()))))
    return {"lags_um": lags, "corr": out}


def peaks(cs: dict[str, Any], n: int = 3) -> list[dict[str, float]]:
    lags, c = cs["lags_um"], cs["corr"]
    mx = (c == ndi.maximum_filter(c, size=5, mode="nearest"))
    idx = sorted(((float(c[i, j]), i, j) for i, j in zip(*np.nonzero(mx))), reverse=True)[:n]
    return [{"corr": round(v, 4), "lag_u_um": float(lags[j]), "lag_v_um": float(lags[i])} for v, i, j in idx]


def at(cs: dict[str, Any], u: float, v: float) -> float:
    lags = cs["lags_um"]
    return round(float(cs["corr"][int(np.argmin(np.abs(lags - v))), int(np.argmin(np.abs(lags - u)))]), 4)


def main() -> int:
    G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=20)
    ap.add_argument("--family", default="F3_voronoi_cellular")
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--slope", type=float, default=3.0)
    args = ap.parse_args()
    material = f"oblique_common{int(round(100 * args.share))}_var_s{args.slope:g}"
    w = rebuild(args.world, args.family)
    L, pitch, dv_uv = w["L"], w["pitch"], w["dv_uv"]
    vols = volumes(w, args.share, args.slope)
    sha16 = hashlib.sha256(np.ascontiguousarray(vols["whole"]).tobytes()).hexdigest()[:16]
    with open(ROWS, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if int(r["world"]) == args.world and r["family"] == args.family and r["material"] == material]
    recorded = sorted({r["volume_sha256_16"] for r in rows})
    assert recorded == [sha16], ("the rebuilt volume is not the one the battery evaluated", recorded, sha16)

    n = L.N_XY
    c_off = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    mask = np.hypot((yy - c_off) * pitch, (xx - c_off) * pitch) <= TARGET_RADIUS_UM

    fitted: dict[str, Any] = {}
    for r in rows:  # forward displacement A -> B in the frame of the un-reversed volume
        if r["d_inv_med_u_um"] in ("", "None"):
            continue
        sgn = -1.0 if r["direction"] == "A_to_B" else 1.0  # the recorded statistic is the inverse map; `B_to_A` runs on the reversed volume
        key = r["direction"]
        cur = {"four_stations": [round(sgn * float(r["d_inv_med_u_um"]), 2), round(sgn * float(r["d_inv_med_v_um"]), 2)], "fitted_width_vx": r["w_hat"]}
        for d in A.DROPS:
            if r.get(f"drop{d}_inv_med_u_um") not in ("", "None", None):
                cur[f"{4 - d}_stations"] = [round(sgn * float(r[f"drop{d}_inv_med_u_um"]), 2), round(sgn * float(r[f"drop{d}_inv_med_v_um"]), 2)]
                cur[f"fitted_width_vx_{4 - d}_stations"] = r[f"drop{d}_w_hat"]
        if key not in fitted or len(cur) > len(fitted[key]):
            fitted[key] = {"proposal": r["offset_label"], **cur}

    doc: dict[str, Any] = {
        "what": "post hoc look at one world already drawn and evaluated in Run C; descriptive, not pre-registered, no bar",
        "world": args.world, "family": args.family, "material": material, "pitch_um": pitch, "entropy_tuple": w["entropy_tuple"],
        "rebuilt_volume_sha256_16": sha16, "matches_the_volume_the_battery_evaluated": True,
        "drift_direction_uv": [round(float(x), 4) for x in dv_uv], "slope_um_per_vx": args.slope,
        "target_disk_radius_um": TARGET_RADIUS_UM, "target_disk_voxels": int(mask.sum()), "lag_grid_um": {"max": LAG_MAX_UM, "step": LAG_STEP_UM},
        "fitted_forward_displacement_A_to_B_frame_um": fitted,
        "station_pairs": [],
    }
    for nu in NU_VX:
        za, zb = L.MID - nu, L.MID + nu
        ob = args.slope * 2.0 * nu * dv_uv  # where the oblique structure alone puts the match of this pair
        entry: dict[str, Any] = {"nu_vx": nu, "separation_vx": 2.0 * nu, "oblique_structure_alone_predicts_lag_uv_um": [round(float(ob[0]), 2), round(float(ob[1]), 2)]}
        for name, vol in vols.items():
            cs = corr_surface(plane(vol, za), plane(vol, zb), mask, pitch)
            entry[name] = {"top_local_maxima": peaks(cs), "corr_at_the_oblique_prediction": at(cs, float(ob[0]), float(ob[1])),
                           "corr_at_the_fitted_displacement_A_to_B_run": None if "A_to_B" not in fitted else at(cs, *fitted["A_to_B"]["four_stations"])}
        doc["station_pairs"].append(entry)
    # the two unrelated sheet textures themselves, with no depth profile and no noise
    cs = corr_surface(w["a"], w["b"], mask, pitch)
    doc["unrelated_textures_a_against_b"] = {"top_local_maxima": peaks(cs, 5), "corr_at_the_fitted_displacement_A_to_B_run": None if "A_to_B" not in fitted else at(cs, *fitted["A_to_B"]["four_stations"]),
                                            "corr_quantiles_over_the_lag_grid": [round(float(np.quantile(cs["corr"], q)), 4) for q in (0.0, 0.05, 0.5, 0.95, 1.0)]}
    cs = corr_surface(w["c_tex"], w["c_tex"], mask, pitch)
    doc["shared_texture_against_itself"] = {"top_local_maxima": peaks(cs, 5), "corr_quantiles_over_the_lag_grid": [round(float(np.quantile(cs["corr"], q)), 4) for q in (0.0, 0.05, 0.5, 0.95, 1.0)]}
    out = HERE / f"n9_posthoc_world{args.world}_{args.family[:2]}_station_correlation.json"
    sha = G.write_json(out, doc)
    import json

    print(json.dumps(doc, indent=1))
    print(out.name, "sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
