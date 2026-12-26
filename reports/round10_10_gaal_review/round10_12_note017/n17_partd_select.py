"""Note 017, step 3: the cut-points of Part D and its primary operating points, from the first half of the parents only.

Builds nothing, draws nothing.  0.00 CU.  This file is fixed by digest in the design freeze, with the module that derives the
statistics: how the cuts are read and how the primary operating points are chosen cannot be shaped by the rows.  It reads the
tables of the first half (H1), writes `n17_partd_selected.json`, and refuses if a table of the second half exists.

Two families of operating points, each with its own cut population among the oblique-alone rows (K1) of the first half:
  all_shares            every K1 row (shares 0.35, 0.50, 0.65, 0.80)
  shares_0p50_to_0p80   the K1 rows at shares of 0.50 and more; what such a rule lets pass at a share of 0.35 is reported beside it
A fixed cut (one that existed before this study) belongs to both families.

Run (from this folder):  python -B -W error::RuntimeWarning n17_partd_select.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
for p in (str(REVIEW / "round10_11_note013"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import n17_partd_derive as D  # noqa: E402

STEM = "n17_partd"
FREEZE = HERE / f"{STEM}_freeze.json"
SELECTED = HERE / f"{STEM}_selected.json"
ROOT, NS = 1069600, 10696123
K0, K1, K2, K3, K4, K5, K6 = "K0_unrelated", "K1_oblique_alone", "K2_shift_alone", "K3_shift_beside_static_common", "K4_shift_on_oblique", "K5_tilted_shift", "K6_static_common_alone"
SAFETY_SHARE_H1 = 0.005  # the primary operating point of a family lets at most this share of the family's K1 volumes of H1 pass (15 of 3,072; 11 of 2,304)
MIN_YIELD_FOR_THE_FIRST_RULE = 0.25
FAMILIES = (("all_shares", lambda r: True), ("shares_0p50_to_0p80", lambda r: r["share"] >= 0.5 - 1e-9))


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")


def prepare(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The derived statistics of every row, and what names its volume."""
    for r in rows:
        r["_d"] = D.derive(r)
        r["_vol"] = (r["parent_idx"], r["family"], r["pitch_um"], r["scene"])
        r["_odir"] = r["oblique_or_tilt_direction"]
        r["_slope"] = abs(float(r["slope_um_per_vx"]))
    return rows


def load(half: str) -> list[dict[str, Any]]:
    import n13_stage3a as S

    rows: list[dict[str, Any]] = []
    for lat in ("centres", "halfway"):
        rows += S.read_table(HERE / f"{STEM}_rows_{half}_{lat}.csv", HERE / f"{STEM}_rows_{half}_{lat}_schema.json")
    for r in rows:
        assert r["half"] == half and r["root"] == ROOT and r["namespace"] == NS
    return prepare(rows)


# ---------------------------------------------------------------------------------------------------------------------
# operating points
# ---------------------------------------------------------------------------------------------------------------------
def operating_points(h1: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every candidate at its fixed cut (where one exists) and at every level, for both families, from rows of the first half.

    One condition: its cut at level q lets at most a share 1 - q of the cut population (K1 rows where the statistic is available) pass.
    Two conditions, one of them on an anchored statistic: that one is cut where a share ANCHOR_SHARE of the real-shift rows of
    ANCHOR_KINDS pass it; the other is cut where at most a share 1 - q of the whole cut population pass both."""
    k1 = [r for r in h1 if r["kind"] == D.CUT_POPULATION_KIND]
    anchor_rows = [r for r in h1 if r["kind"] in D.ANCHOR_KINDS]
    ops: list[dict[str, Any]] = []
    for name, conds in D.CANDIDATES:
        if name in D.FIXED_CUTS:
            ops.append({"candidate": name, "level": "fixed", "cut_population": "none", "cuts": [float(c) for c in D.FIXED_CUTS[name]]})
        anchored = [i for i, (stat, _) in enumerate(conds) if len(conds) > 1 and stat in D.ANCHORED_STATISTICS]
        rest = [i for i in range(len(conds)) if i not in anchored]
        assert not anchored or len(rest) == 1, name
        for pop, f in FAMILIES:
            sub = [r for r in k1 if f(r)]
            for q in D.QUANTILE_CUTS:
                cuts: list[Optional[float]] = [None] * len(conds)
                for i in anchored:
                    cuts[i] = D.anchor_cut([r["_d"].get(conds[i][0]) for r in anchor_rows], conds[i][1], D.ANCHOR_SHARE)
                if anchored:
                    if any(cuts[i] is None for i in anchored):
                        continue
                    keep = [r for r in sub if all(D.passes(r["_d"].get(conds[i][0]), conds[i][1], cuts[i]) for i in anchored)]
                    stat, side = conds[rest[0]]
                    cuts[rest[0]] = D.level_cut([r["_d"].get(stat) for r in keep], side, q, n_population=len(sub))
                else:
                    for i in rest:
                        cuts[i] = D.level_cut([r["_d"].get(conds[i][0]) for r in sub], conds[i][1], q)
                if any(c is None for c in cuts):
                    continue
                ops.append({"candidate": name, "level": q, "cut_population": pop, "cuts": [float(c) for c in cuts]})
    return ops


def in_family(op: dict[str, Any], family: str) -> bool:
    return op["cut_population"] in ("none", family)


def op_name(op: dict[str, Any]) -> str:
    return f"{op['candidate']}@{op['level']}" + ("|cut on shares 0.50 to 0.80" if op["cut_population"] == "shares_0p50_to_0p80" else "")


def passed(op: dict[str, Any], r: dict[str, Any]) -> bool:
    return D.passes_all(r["_d"], dict(D.CANDIDATES)[op["candidate"]], op["cuts"])


def count(rows: Sequence[dict[str, Any]], flags: Sequence[bool]) -> dict[str, Any]:
    """Pass counts by scene-direction and by volume (a volume passes when either direction passes), with the one-sided 95 % upper bound on the volume rate."""
    vol: dict[tuple, bool] = {}
    k = 0
    for r, f in zip(rows, flags):
        k += int(bool(f))
        vol[r["_vol"]] = vol.get(r["_vol"], False) or bool(f)
    kv, nv = sum(vol.values()), len(vol)
    return {"k_sd": k, "n_sd": len(rows), "share_sd": D.frac(k, len(rows)), "k_vol": kv, "n_vol": nv, "share_vol": D.frac(kv, nv), "upper95_vol": None if nv == 0 else round(D.one_sided_upper_95(kv, nv), 5)}


def is_plain(r: dict[str, Any]) -> bool:
    return r["kind"] in (K2, K3)


def is_on_oblique50(r: dict[str, Any]) -> bool:
    return r["kind"] == K4 and abs(r["share"] - 0.5) < 1e-9 and r["_odir"] in ("along", "across")


def is_mild_tilt(r: dict[str, Any]) -> bool:
    return r["kind"] == K5 and r["_slope"] in (0.5, 1.0)


def summary_of(op: dict[str, Any], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    fl = [passed(op, r) for r in rows]

    def sub(f: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        idx = [i for i, r in enumerate(rows) if f(r)]
        return count([rows[i] for i in idx], [fl[i] for i in idx])

    out = {"K1_" + fam: sub(lambda r, f=f: r["kind"] == K1 and f(r)) for fam, f in FAMILIES}
    out["K1_share_0p35"] = sub(lambda r: r["kind"] == K1 and abs(r["share"] - 0.35) < 1e-9)
    out.update({"plain_K2_K3": sub(is_plain), "on_oblique_K4_share_0p50": sub(is_on_oblique50), "mild_tilt_K5_slopes_0p5_1": sub(is_mild_tilt)})
    return out


def yields_of(s: dict[str, Any]) -> tuple[float, float, float]:
    """(plain, on oblique structure, mild tilt): shares of passing scene-directions, from the counts."""
    def y(c: dict[str, Any]) -> float:
        return c["k_sd"] / c["n_sd"] if c["n_sd"] else 0.0

    return (y(s["plain_K2_K3"]), y(s["on_oblique_K4_share_0p50"]), y(s["mild_tilt_K5_slopes_0p5_1"]))


def safety_bound(n_volumes: int) -> int:
    return int(math.floor(SAFETY_SHARE_H1 * int(n_volumes) + 1e-9))


def select_from(h1: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Every operating point measured on the first half, and for each family its primary one by the rule of the freeze."""
    order = [n for n, _ in D.CANDIDATES]
    table = []
    for op in operating_points(h1):
        s = summary_of(op, h1)
        yp, yo, yt = yields_of(s)
        table.append({**op, "name": op_name(op), "H1": s, "yield_plain": yp, "yield_on_oblique": yo, "yield_tilt": yt})

    def rank(t: dict[str, Any], key: Callable[[dict[str, Any]], float]) -> tuple:
        lvl = 2.0 if t["level"] == "fixed" else float(t["level"])  # ties: the higher level first (a fixed cut counts as the highest), then the lower candidate number
        return (key(t), lvl, -order.index(t["candidate"]))

    primaries: dict[str, Any] = {}
    for fam, _ in FAMILIES:
        pool = [t for t in table if in_family(t, fam)]
        bound = safety_bound(pool[0]["H1"]["K1_" + fam]["n_vol"]) if pool else 0
        safe = [t for t in pool if t["H1"]["K1_" + fam]["k_vol"] <= bound]
        rule_used, primary = None, None
        three = [t for t in safe if min(t["yield_plain"], t["yield_on_oblique"], t["yield_tilt"]) >= MIN_YIELD_FOR_THE_FIRST_RULE]
        if three:
            primary = max(three, key=lambda t: rank(t, lambda u: min(u["yield_plain"], u["yield_on_oblique"], u["yield_tilt"])))
            rule_used = "largest min(yield_plain, yield_on_oblique, yield_tilt) within the safety bound"
        elif safe:
            primary = max(safe, key=lambda t: rank(t, lambda u: min(u["yield_plain"], u["yield_tilt"])))
            rule_used = "no operating point within the safety bound has all three yields at 0.25 or more: largest min(yield_plain, yield_tilt) within the safety bound"
        primaries[fam] = {"safety_bound_K1_volumes": bound, "operating_points_in_the_family": len(pool), "within_the_safety_bound": len(safe), "rule_used": rule_used,
                          "primary": None if primary is None else primary["name"], "primary_cuts": None if primary is None else primary["cuts"]}
    return table, primaries


def main() -> None:
    if any((HERE / f"{STEM}_rows_H2_{lat}.csv").exists() for lat in ("centres", "halfway")):
        raise SystemExit("a table of the second half exists: the cut-points must be written before it is gathered")
    if SELECTED.exists():
        raise SystemExit("the selection exists; it is written once")
    fz = json.loads(FREEZE.read_text(encoding="utf-8"))
    if fz["derive_sha256"] != sha(HERE / "n17_partd_derive.py") or fz["digests"]["select_script_sha256"] != sha(Path(__file__)):
        raise SystemExit("the derive module or this script differs from what the freeze names")
    led = json.loads((HERE / f"{STEM}_run_ledger_H1.json").read_text(encoding="utf-8"))
    if not led["clean"] or led["freeze_sha256"] != sha(FREEZE):
        raise SystemExit("the run ledger of the first half is not clean, or it names another freeze")
    for name, ent in led["tables"].items():
        if sha(HERE / name) != ent["sha256"]:
            raise SystemExit(f"{name} differs from the table the ledger names")
    h1 = load("H1")
    k1 = [r for r in h1 if r["kind"] == K1]
    assert len(h1) == 16512 and len(k1) == 6144 and len({r["_vol"] for r in k1}) == 3072
    table, primaries = select_from(h1)
    order = [n for n, _ in D.CANDIDATES]
    out = {"what": "Note 017, step 3: the cut-points of Part D, read from rows of the first half of the parents (H1) of 1069600|10696123, every operating point measured on H1, and the primary operating point of each "
                   "family by the rule of the freeze. Written before any row of the second half was gathered. 0.00 CU.",
           "freeze_sha256": sha(FREEZE), "derive_sha256": sha(HERE / "n17_partd_derive.py"), "select_script_sha256": sha(Path(__file__)), "run_ledger_H1_sha256": sha(HERE / f"{STEM}_run_ledger_H1.json"),
           "tables_H1": led["tables"], "rows_H1": len(h1), "K1_rows_H1": len(k1), "K1_volumes_H1": 3072,
           "second_half_tables_present_when_written": False, "second_half_units_on_disk_when_written": len(list((HERE / "_partd_units").glob("H2_*.json"))),
           "primaries": primaries, "operating_points": table, "written_utc": utc()}
    write_json(SELECTED, out)
    print("operating points", len(table), "| primaries", json.dumps(primaries))
    for t in sorted(table, key=lambda u: (order.index(u["candidate"]), u["cut_population"], 2.0 if u["level"] == "fixed" else float(u["level"]))):
        s = t["H1"]
        print(f"  {t['name']:86s} cuts {[float(f'{c:.5g}') for c in t['cuts']]} K1 vol {s['K1_all_shares']['k_vol']:5d}/3072, shares 0.50+ {s['K1_shares_0p50_to_0p80']['k_vol']:4d}/2304 | plain {t['yield_plain']:.3f} on-oblique {t['yield_on_oblique']:.3f} tilt {t['yield_tilt']:.3f}")


if __name__ == "__main__":
    main()
