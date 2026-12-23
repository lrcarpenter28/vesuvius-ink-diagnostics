"""Round 10.11 dev prototype, follow-up controls for the surrounded-context verifier (`0.00 CU`).

WHY A FOLLOW-UP
The pre-registered run of `dev04_context_controls.py` (namespace `10696104`) showed that the candidate of
`gaal11_context_shadow.py` (`V3s`: search-aware null at `0.002` + zero-displacement guard) removes every
static-common false SUPPORT but still issues false CONTRADICTs on switched centres (6 rows in 6 of 48
parents; `4 / 288` independent switched centres).  The surrogate null turned out to be anti-conservative
for the cellular family even when the search is paid for (`13 %` of unrelated tiles pass at `0.05`,
`2.4 %` at `0.002`), so the residual error is a property of how ONE `32 x 32` tile is tested, not of the
ladder.  `V5` (two near checkpoints) made no false decision in that run, but it was not the designated
candidate, and the switched zone of that run contains the near checkpoints, so `V5` was never exposed to a
switched patch NARROWER than the space between them.

This module leaves `gaal11_context_shadow.py` untouched (its digest is in `dev04_design_freeze.json`) and
adds, on top of its tile records:

  E1  boundary-peak abstention.  A correlation maximum that sits on the edge of the search grid is
      censored: the true maximum may lie outside.  Any used tile whose peak has `|dy|` or `|dx|` equal to
      the maximum lag makes the pair ABSTAIN.
  E2  a decoy null that needs no surrogate.  The A tile (filtered exactly as the committed matcher filters
      it) is matched, over the same shift grid, against B tiles taken elsewhere on the same strip (at
      least `32 px` away in the Chebyshev sense, so that no decoy alignment can coincide with the true
      one).  Those maxima are an empirical sample of "this tile against unrelated material of the same
      texture", with its real higher-order structure.  Rank gate, no tuned threshold: the observed peak
      must exceed EVERY decoy maximum (`p <= 1 / (K + 1)`, `K` about 85).  The z-score of the observed
      peak against the decoy maxima is recorded but NOT used in any gate.

Both can only turn a decision into an abstention.  Variants (all built on the frozen `V3s` / `V5`):

  `V6` = `V5` + E1          `V7` = `V5` + E2          `V8` = `V5` + E1 + E2          `V9` = `V3s` + E1 + E2
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

import gaal11_context_shadow as S1

import vesuvius_lab.round10_10_registration as R10

SPEC_CTX2: dict[str, Any] = {
    "spec_id": "gaal_context_shadow_v2_followup",
    "builds_on": S1.SPEC_CTX["spec_id"],
    "E1": "abstain when any used tile's correlation peak lies on the edge of the search grid",
    "E2": "decoy rank gate: the observed peak must exceed every decoy maximum (B tiles >= 32 px away, same shift grid)",
    "E2_decoy_lattice": "rows y0 in {32, 64, 96}, x0 = pad + 32 k; decoys closer than 32 px (Chebyshev) to the tile are dropped",
    "variants": {"V6": "V5 + E1", "V7": "V5 + E2", "V8": "V5 + E1 + E2", "V9": "V3s + E1 + E2"},
    "candidate_of_the_followup_run": "V5 (unchanged from gaal_context_shadow_v1)",
}
VARIANTS2: dict[str, dict[str, Any]] = {
    "V6": {"base": "V5", "boundary": True, "decoy": False},
    "V7": {"base": "V5", "boundary": False, "decoy": True},
    "V8": {"base": "V5", "boundary": True, "decoy": True},
    "V9": {"base": "V3s", "boundary": True, "decoy": True},
}
DECOY_MIN_OFFSET_PX = 32


def boundary_peak(m: Mapping[str, Any]) -> bool:
    ml = int(m["_max_lag"])
    return bool(abs(int(round(m["shift_yx_px"][0]))) >= ml or abs(int(round(m["shift_yx_px"][1]))) >= ml)


def decoy_boxes(shape: Sequence[int], pitch_um: float, box: Sequence[int]) -> list[tuple[int, int, int, int]]:
    """Decoy tile positions on the strip: same size as `box`, a fixed lattice, none within 32 px of `box`."""
    h, w = int(shape[0]), int(shape[1])
    r_dog, max_lag = S1._halo(pitch_um)
    pad = r_dog + max_lag
    y0, y1, x0, x1 = (int(v) for v in box)
    th, tw = y1 - y0, x1 - x0
    out: list[tuple[int, int, int, int]] = []
    ys = [v for v in (32, 64, 96) if v - pad >= 0 and v + th + pad <= h]
    xd = pad
    while xd + tw + pad <= w:
        for yq in ys:
            if max(abs(yq - y0), abs(xd - x0)) >= DECOY_MIN_OFFSET_PX:
                out.append((yq, yq + th, xd, xd + tw))
        xd += 32
    return out


def decoy_null(la_2d: np.ndarray, lb_2d: np.ndarray, va_2d: np.ndarray, vb_2d: np.ndarray, pitch_um: float, box: Sequence[int],
               m: Mapping[str, Any], db_full: np.ndarray, mb_full: np.ndarray) -> dict[str, Any]:
    """Maxima over the committed shift grid of the masked ZNCC between the A tile and B decoy tiles.

    `db_full`, `mb_full`: the committed masked DoG of the whole B strip (computed once per pair).  Decoys
    whose search window is not fully valid are skipped.  Unavailable (fail closed) when the A tile itself is
    not fully valid or fewer than 20 decoys remain.
    """
    if not m.get("valid", False):
        return {"available": False, "why": "tile invalid"}
    h, w = la_2d.shape
    r_dog, max_lag = S1._halo(pitch_um)
    y0, y1, x0, x1 = (int(v) for v in box)
    pad = r_dog + max_lag
    sy0, sy1, sx0, sx1 = max(0, y0 - pad), min(h, y1 + pad), max(0, x0 - pad), min(w, x1 + pad)
    da, ma = R10.compute_mask_normalized_dog_2d(la_2d[sy0:sy1, sx0:sx1], va_2d[sy0:sy1, sx0:sx1], pitch_um)
    ly0, ly1, lx0, lx1 = y0 - sy0, y1 - sy0, x0 - sx0, x1 - sx0
    t_m = ma[ly0:ly1, lx0:lx1]
    if not bool(t_m.all()):
        return {"available": False, "why": "A tile not fully valid"}
    ta = da[ly0:ly1, lx0:lx1].ravel()
    ta = (ta - float(ta.mean())) / max(float(ta.std()), 1e-8)
    th, tw = y1 - y0, x1 - x0
    maxima: list[float] = []
    for (q0, q1, p0, p1) in decoy_boxes((h, w), pitch_um, box):
        reg = db_full[q0 - max_lag:q1 + max_lag, p0 - max_lag:p1 + max_lag]
        if reg.shape != (th + 2 * max_lag, tw + 2 * max_lag) or not bool(mb_full[q0 - max_lag:q1 + max_lag, p0 - max_lag:p1 + max_lag].all()):
            continue
        win = np.lib.stride_tricks.sliding_window_view(reg, (th, tw)).reshape(-1, th * tw)
        wn = win - win.mean(axis=1, keepdims=True)
        sd = wn.std(axis=1)
        ok = sd > 1e-8
        if not bool(ok.any()):
            continue
        r = (wn[ok] @ ta) / (sd[ok] * float(ta.size))
        maxima.append(float(r.max()))
    if len(maxima) < 20:
        return {"available": False, "why": f"only {len(maxima)} decoys"}
    arr = np.asarray(maxima, dtype=np.float64)
    r_obs = float(m["r_peak"])
    n_ge = int(np.count_nonzero(arr >= r_obs))
    return {
        "available": True, "n_decoys": int(arr.size), "decoy_max": round(float(arr.max()), 4), "decoy_mean": round(float(arr.mean()), 4),
        "decoy_sd": round(float(arr.std()), 4), "n_decoys_at_or_above_observed": n_ge, "p_decoy": round((1 + n_ge) / (arr.size + 1), 5),
        "z_decoy": round((r_obs - float(arr.mean())) / max(float(arr.std()), 1e-8), 3), "rank_pass": bool(n_ge == 0),
    }


def evaluate_followup(la_2d: np.ndarray, lb_2d: np.ndarray, va_2d: np.ndarray, vb_2d: np.ndarray, pitch_um: float, target_box: Sequence[int],
                      flank_tiles: Mapping[str, Sequence[int]], *, surrogate_seed: int, dev_ns: int) -> dict[str, Any]:
    """Frozen shadow (v1, incl. its parity assertions against the committed verifier) + E1 / E2 variants."""
    out = S1.evaluate_with_shadow(la_2d, lb_2d, va_2d, vb_2d, pitch_um, target_box, flank_tiles, surrogate_seed=surrogate_seed, dev_ns=dev_ns)
    db_full, mb_full = R10.compute_mask_normalized_dog_2d(lb_2d, vb_2d, pitch_um)
    boxes = {**{k: tuple(v) for k, v in flank_tiles.items()}, "target": tuple(target_box), **out["near_boxes"]}
    for name, m in out["tiles"].items():
        m["boundary_peak"] = bool(m.get("valid", False) and boundary_peak(m))
        m["decoy"] = decoy_null(la_2d, lb_2d, va_2d, vb_2d, pitch_um, boxes[name], m, db_full, mb_full)
    for vk, cfg in VARIANTS2.items():
        base = dict(out["variants"][cfg["base"]])
        if base["verdict"] != "ABSTAIN":
            used = S1.TILE_KEYS + ("target",) + (S1.NEAR_KEYS if S1.VARIANTS[cfg["base"]]["use_near"] else ())
            if cfg["boundary"] and any(out["tiles"][k]["boundary_peak"] for k in used):
                base = {**base, "verdict": "ABSTAIN", "reason": "ABSTAIN_PEAK_ON_SEARCH_BOUNDARY"}
            elif cfg["decoy"] and any(not (out["tiles"][k]["decoy"].get("available") and out["tiles"][k]["decoy"].get("rank_pass")) for k in used):
                base = {**base, "verdict": "ABSTAIN", "reason": "ABSTAIN_NOT_DISTINCT_FROM_DECOY_MATCHES"}
        out["variants"][vk] = base
        assert base["verdict"] in ("ABSTAIN", out["variants"][cfg["base"]]["verdict"])
    return out
