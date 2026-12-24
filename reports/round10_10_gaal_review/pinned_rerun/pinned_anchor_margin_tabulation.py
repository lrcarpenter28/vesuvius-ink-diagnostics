"""Where do the in-sample anchor statistics of `exp1010` sit on correct and on false decisions? (`0.00 CU`)

Descriptive, written AFTER the pinned first-round rows and the oblique-structure confirmation were seen. It reads
row files only (first-round batteries S, T, R, the amplification battery and the mixture battery M, on the stand-in
and on the pinned verifier, plus the two fresh-world confirmations), evaluates nothing and draws nothing.

For every signed decision of `exp1010` it takes the three statistics the frozen anchor thresholds act on
(unexplained fraction, odd-part correlation, direct correlation) and tabulates them for correct and for false
decisions, by battery and, for the mixture battery, by the share of static common field. It then shows what a
tighter threshold on the unexplained fraction alone would have kept and removed. No threshold is proposed here:
the thresholds below are a grid chosen to show the trade, and any choice among them would be made on rows already
seen, so it would need its own fresh confirmation.

    python -B -W error::RuntimeWarning pinned_anchor_margin_tabulation.py
"""

from __future__ import annotations

import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent
sys.path.insert(0, str(FIRST / "round10_11_dev"))

import gaal11_common as C  # noqa: E402

G = C.G
DEC = ("SUPPORT", "CONTRADICT")
M3 = "exp1010_m3_physical_anchor_shadow"
GRID = (0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15)
FIRST_ROUND = (("S", "probe01_blockS_rows.csv"), ("T", "probe01_blockT_rows.csv"), ("R", "probe01_blockR_rows.csv"),
               ("P06", "probe06_static_common_amplification_rows.csv"), ("M", "probe03_blockM_rows.csv"))
CONFIRM = (("dev10", "dev10_oblique_structure_pinned_rows.csv"), ("dev11", "dev11_unrelated_sheets_pinned_rows.csv"))


def _read(p: Path) -> list[dict[str, str]] | None:
    if not p.exists():
        return None
    csv.field_size_limit(2**31 - 1)
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(x: str) -> float | None:
    return None if x in ("", "None") else float(x)


def _q(v: list[float]) -> Any:
    v = sorted(v)
    if not v:
        return None
    k = lambda p: v[min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))]  # noqa: E731
    return {"n": len(v), "min": round(v[0], 4), "q10": round(k(0.10), 4), "median": round(st.median(v), 4), "q90": round(k(0.90), 4), "max": round(v[-1], 4)}


def _decisions(label: str, battery: str, rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """One record per signed decision of `exp1010`: battery, unit, stratum, correct or false, the three statistics."""
    out = []
    for r in rows:
        if "method" in r:
            if r["method"] != M3 or r["verdict"] not in DEC:
                continue
            false = r["false_decision_by_committed_rule"] == "True"
        else:
            if r["exp1010_verdict"] not in DEC:
                continue
            false = r["exp1010_false_decision"] == "True"
        u, o, d = _f(r["anchor_unexpl_frac"]), _f(r["anchor_odd_corr"]), _f(r["anchor_direct_corr"])
        if u is None:
            continue
        if battery == "M":
            stratum = f"static common {float(r['common_var_frac']):g}"
        elif r["material"].startswith("known_shift") or r["truth_class"] in ("CORRECT", "WRONG"):
            stratum = "true shift, no common field" if "common" not in r["material"] else r["material"]
        else:
            stratum = r["material"]
        out.append({"label": label, "battery": battery, "unit": (battery, r["world"], r["family"]), "stratum": stratum, "false": false, "unexpl": u, "odd": o, "direct": d})
    return out


def _table(dec: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [x for x in dec if not x["false"]]
    bad = [x for x in dec if x["false"]]
    by_b: dict[str, Any] = {}
    for b in sorted({x["battery"] for x in dec}):
        o, f = [x for x in ok if x["battery"] == b], [x for x in bad if x["battery"] == b]
        cell: dict[str, Any] = {"correct_decisions": len(o), "false_decisions": len(f), "units_with_a_false_decision": len({x["unit"] for x in f})}
        if o:
            cell["correct"] = {"unexplained": _q([x["unexpl"] for x in o]), "odd_corr": _q([x["odd"] for x in o if x["odd"] is not None]), "direct_corr": _q([x["direct"] for x in o if x["direct"] is not None])}
        if f:
            cell["false"] = {"unexplained": _q([x["unexpl"] for x in f]), "odd_corr": _q([x["odd"] for x in f if x["odd"] is not None]), "direct_corr": _q([x["direct"] for x in f if x["direct"] is not None])}
        if b == "M":
            cell["correct_by_static_common_share"] = {s: _q([x["unexpl"] for x in o if x["stratum"] == s]) for s in sorted({x["stratum"] for x in o})}
        by_b[b] = cell
    grid = []
    n_ok_by: dict[str, int] = defaultdict(int)
    for x in ok:
        n_ok_by[x["battery"] if x["battery"] != "M" else "M"] += 1
    for t in GRID:
        kept_ok = [x for x in ok if x["unexpl"] <= t]
        left_bad = [x for x in bad if x["unexpl"] <= t]
        row: dict[str, Any] = {"unexplained_at_most": t, "correct_decisions_kept": len(kept_ok), "of": len(ok), "share_kept": None if not ok else round(len(kept_ok) / len(ok), 4),
                               "false_decisions_left": len(left_bad), "of_false": len(bad), "units_with_a_false_decision_left": len({x["unit"] for x in left_bad})}
        row["share_of_correct_kept_by_battery"] = {b: round(sum(1 for x in kept_ok if x["battery"] == b) / n, 4) for b, n in sorted(n_ok_by.items()) if n}
        m_strata = sorted({x["stratum"] for x in ok if x["battery"] == "M"})
        if m_strata:
            row["share_of_correct_kept_in_M_by_static_common_share"] = {s: round(sum(1 for x in kept_ok if x["battery"] == "M" and x["stratum"] == s) / max(1, sum(1 for x in ok if x["battery"] == "M" and x["stratum"] == s)), 4) for s in m_strata}
        row["false_left_by_battery"] = {b: sum(1 for x in left_bad if x["battery"] == b) for b in sorted({x["battery"] for x in bad})}
        grid.append(row)
    return {"decisions": len(dec), "correct": len(ok), "false": len(bad), "by_battery": by_b, "tighter_unexplained_threshold_alone": grid}


def main() -> int:
    rt = G.assert_governed_runtime()
    body: dict[str, Any] = {"script": "pinned_anchor_margin_tabulation", "runtime": rt,
                            "status": "descriptive; written after the rows were seen; proposes no threshold; rows within a unit are correlated",
                            "frozen_thresholds": {"unexplained_at_most": 0.55, "odd_corr_at_least": 0.55, "direct_corr_at_least": 0.30}, "inputs": {}}
    for label, d in (("standin", FIRST), ("pinned", HERE)):
        dec: list[dict[str, Any]] = []
        for b, name in FIRST_ROUND:
            rows = _read(d / name)
            body["inputs"][f"{label}|{b}"] = None if rows is None else {"file": name, "sha256": G.sha256_file(d / name), "rows": len(rows)}
            if rows is not None:
                dec += _decisions(label, b, rows)
        if label == "pinned":
            for b, name in CONFIRM:
                rows = _read(d / name)
                body["inputs"][f"{label}|{b}"] = None if rows is None else {"file": name, "sha256": G.sha256_file(d / name), "rows": len(rows)}
                if rows is not None:
                    dec += _decisions(label, b, rows)
        body[label] = _table(dec)
    sha = G.write_json(HERE / "pinned_anchor_margin_tabulation.json", body)
    for label in ("standin", "pinned"):
        t = body[label]
        print(label, "decisions", t["decisions"], "correct", t["correct"], "false", t["false"])
        for b, c in t["by_battery"].items():
            print("   ", b, "correct", c["correct_decisions"], "false", c["false_decisions"], "units", c["units_with_a_false_decision"],
                  "| correct unexplained", None if "correct" not in c else [c["correct"]["unexplained"][k] for k in ("median", "q90", "max")],
                  "| false unexplained", None if "false" not in c else [c["false"]["unexplained"][k] for k in ("min", "median", "max")])
        for g in t["tighter_unexplained_threshold_alone"]:
            print("    <=", g["unexplained_at_most"], "correct kept", g["correct_decisions_kept"], g["share_kept"], "| false left", g["false_decisions_left"], "units", g["units_with_a_false_decision_left"], "|", g["share_of_correct_kept_by_battery"])
    print("pinned_anchor_margin_tabulation.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
