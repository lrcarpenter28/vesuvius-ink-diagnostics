"""Post hoc tabulations over the row tables of Note 011: where each kind of row stops on its way through the layers.

`0.00 CU`, reads CSV files only, draws nothing, runs no evaluator.  DESCRIPTIVE: written after the designs were frozen
and with no pass condition; nothing here is a bar.  It answers one question the battery summaries answer only in
part: of the rows of a kind, how many does each layer sign, and which layer, with which reason, removes the rest.

The chain is  exp1010 -> x11 -> x11g -> x13c  (each layer can only turn a decision of the one before into an
abstention); `x13b` branches from `x11g` and is shown beside `x13c`.

    python -B n11_posthoc_tabulations.py [--selftest]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
DEC = ("SUPPORT", "CONTRADICT")
CHAIN = ("exp1010", "x11", "x11g", "x13c")
BESIDE = ("x13b",)
TOP = 6


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def read(name: str) -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _false(v: str, tt: str) -> bool:
    """Note 008 Decision 9: a SUPPORT of anything but a CORRECT proposal, or a veto of a CORRECT one."""
    return (v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt == "CORRECT")


def funnel(rows: list[dict[str, str]], truth_col: str, unit_fn: Callable[[dict[str, str]], str]) -> dict[str, Any]:
    out: dict[str, Any] = {"rows": len(rows), "units": len({unit_fn(r) for r in rows}), "layers": {}, "removed_between": {}}
    for name in CHAIN + BESIDE:
        v = [r for r in rows if r[f"{name}_verdict"] in DEC]
        fs = [r for r in v if _false(r[f"{name}_verdict"], r[truth_col])]
        out["layers"][name] = {
            "signed": len(v), "SUPPORT": sum(1 for r in v if r[f"{name}_verdict"] == "SUPPORT"), "CONTRADICT": sum(1 for r in v if r[f"{name}_verdict"] == "CONTRADICT"),
            "false_decision_rows": len(fs), "units_with_a_false_decision": len({unit_fn(r) for r in fs}),
            "false_SUPPORT_rows": sum(1 for r in fs if r[f"{name}_verdict"] == "SUPPORT"), "units_with_a_false_SUPPORT": len({unit_fn(r) for r in fs if r[f"{name}_verdict"] == "SUPPORT"}),
        }
    for a, b in list(zip(CHAIN[:-1], CHAIN[1:])) + [("x11g", "x13b")]:
        gone = [r for r in rows if r[f"{a}_verdict"] in DEC and r[f"{b}_verdict"] != r[f"{a}_verdict"]]
        out["removed_between"][f"{a}->{b}"] = {
            "rows": len(gone), "of_which_false_decisions_of_the_earlier_layer": sum(1 for r in gone if _false(r[f"{a}_verdict"], r[truth_col])),
            "of_which_correct_decisions_of_the_earlier_layer": sum(1 for r in gone if r[truth_col] in ("CORRECT", "WRONG") and not _false(r[f"{a}_verdict"], r[truth_col])),
            "reasons_top": dict(Counter(r[f"{b}_reason"] for r in gone).most_common(TOP)),
        }
    out["exp1010_reasons_top"] = dict(Counter(r["exp1010_reason"] for r in rows).most_common(TOP))
    return out


def grouped(rows: list[dict[str, str]], keys: tuple[str, ...], truth_col: str, unit_fn: Callable[[dict[str, str]], str]) -> dict[str, Any]:
    g: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        g["|".join(str(r[k]) for k in keys)].append(r)
    return {k: funnel(v, truth_col, unit_fn) for k, v in sorted(g.items())}


def compact(f: dict[str, Any]) -> str:
    """One line: signed rows per layer, and false-SUPPORT units per layer."""
    L = f["layers"]
    return ("rows %5d units %2d | signed " % (f["rows"], f["units"])) + " ".join(f"{n} {L[n]['signed']}" for n in CHAIN + BESIDE) + " | units with a false SUPPORT " + " ".join(
        f"{n} {L[n]['units_with_a_false_SUPPORT']}" for n in CHAIN + BESIDE)


def run_f(name: str) -> dict[str, Any]:
    rows = read(name)
    unit = lambda r: f"{r['world']}|{r['family']}"  # noqa: E731
    out: dict[str, Any] = {"rows_csv": name, "rows_csv_sha256": sha256_file(HERE / name), "n_rows": len(rows), "independent_unit": "world x family"}
    for cls in ("OBLIQUE_COMMON", "STATIC_COMMON", "TRUE_SHIFT"):
        sub = [r for r in rows if r["material_class"] == cls]
        blk: dict[str, Any] = {"all": funnel(sub, "truth_class", unit)}
        for keys in (("geometry",), ("noise_model",), ("geometry", "noise_model"), ("pitch_um",), ("family",)):
            blk["by_" + "_and_".join(keys)] = grouped(sub, keys, "truth_class", unit)
        if cls == "OBLIQUE_COMMON":
            blk["by_material_slope_and_share"] = grouped(sub, ("material",), "truth_class", unit)
            blk["by_proposal"] = grouped(sub, ("proposal_label",), "truth_class", unit)
        if cls == "TRUE_SHIFT":
            blk["by_truth_class"] = grouped(sub, ("truth_class",), "truth_class", unit)
            blk["by_true_shift_and_proposal"] = grouped(sub, ("true_shift_um", "proposal_label"), "truth_class", unit)
            blk["by_geometry_and_truth_class"] = grouped(sub, ("geometry", "truth_class"), "truth_class", unit)
        out[cls] = blk
    return out


def run_p(name: str) -> dict[str, Any]:
    rows = read(name)
    unit = lambda r: f"{r['world']}|{r['family']}"  # noqa: E731
    out: dict[str, Any] = {"rows_csv": name, "rows_csv_sha256": sha256_file(HERE / name), "n_rows": len(rows), "independent_unit": "world x family"}
    for cls in sorted({r["material_class"] for r in rows}):
        sub = [r for r in rows if r["material_class"] == cls]
        out[cls] = {"all": funnel(sub, "truth_class", unit), "by_material": grouped(sub, ("material",), "truth_class", unit), "by_geometry": grouped(sub, ("geometry",), "truth_class", unit),
                    "by_noise_model": grouped(sub, ("noise_model",), "truth_class", unit), "by_truth_class": grouped(sub, ("truth_class",), "truth_class", unit)}
    return out


def run_s(name: str) -> dict[str, Any]:
    rows = read(name)
    unit = lambda r: str(r["world"])  # noqa: E731
    out: dict[str, Any] = {"rows_csv": name, "rows_csv_sha256": sha256_file(HERE / name), "n_rows": len(rows), "independent_unit": "world"}
    for mode in sorted({r["noise_mode"] for r in rows}):
        for cond in sorted({r["condition"] for r in rows}):
            sub = [r for r in rows if r["noise_mode"] == mode and r["condition"] == cond and r["truth_class"] != "EXACT_BOUNDARY_25UM"]
            out[f"{mode}|{cond}"] = {"all": funnel(sub, "truth_class", unit), "by_truth_class": grouped(sub, ("truth_class",), "truth_class", unit),
                                     "by_truth_class_and_pitch": grouped(sub, ("truth_class", "pitch_um"), "truth_class", unit)}
    return out


def run_h(name: str) -> dict[str, Any]:
    rows = read(name)
    unit = lambda r: f"{r['namespace']}|{r['parent']}"  # noqa: E731
    out: dict[str, Any] = {"rows_csv": name, "rows_csv_sha256": sha256_file(HERE / name), "n_rows": len(rows), "independent_unit": "parent"}
    for mode in sorted({r["noise_mode"] for r in rows}):
        sub = [r for r in rows if r["noise_mode"] == mode]
        out[mode] = {"all": funnel(sub, "realized_truth_type", unit), "by_cell": grouped(sub, ("cell",), "realized_truth_type", unit),
                     "by_realised_class": grouped(sub, ("realized_truth_type",), "realized_truth_type", unit),
                     "by_cell_and_pitch": grouped(sub, ("cell", "pitch_um"), "realized_truth_type", unit)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="read the self-test tables (not results)")
    a = ap.parse_args()
    s = "_selftest" if a.selftest else ""
    tables = {
        "run_F": (run_f, f"n11_x13c_confirmation{s}_rows.csv"),
        "run_P": (run_p, f"n11_pair_line_probe{s}_rows.csv"),
        "run_S_part_W": (run_s, f"n11_faint_weak_scope_check_partW{s}_rows.csv"),
        "run_H": (run_h, f"n11_rehearsal_x13c_committed_builder{s}_rows.csv"),
    }
    out: dict[str, Any] = {
        "what": "post hoc tabulations of the row tables of Note 011: where rows stop on the way through the layers; descriptive, no bar",
        "is_selftest_not_results": bool(a.selftest), "chain": list(CHAIN), "beside": list(BESIDE),
        "false_decision": "a SUPPORT of anything but a CORRECT proposal, or a veto of a CORRECT one (Note 008 Decision 9)", "missing_tables": [],
    }
    for key, (fn, name) in tables.items():
        if not (HERE / name).exists():
            out["missing_tables"].append(name)
            continue
        out[key] = fn(name)
        print("==", key, name)
        for k, v in out[key].items():
            if isinstance(v, dict) and "all" in v:
                print(f"  {k:<28s}", compact(v["all"]))
    dst = HERE / f"n11_posthoc_tabulations{s}.json"
    dst.write_text(json.dumps(out, indent=1, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    print(dst.name, "sha256", sha256_file(dst), "missing", out["missing_tables"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
