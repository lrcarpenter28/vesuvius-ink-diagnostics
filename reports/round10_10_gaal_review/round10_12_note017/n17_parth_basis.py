"""Note 017, for the Part H proposal: where the layers signed oblique shared structure in the committed rows of Stage 3, and what a row cost.

Reads the COMMITTED row tables of Notes 013 and 015 (all 64 parents of 1069700|10697005, seen worlds).  Counts cell 14 by
volume, split by share and slope and by share and family, and takes the seconds each evaluation took from the tables' own
column.  Builds no world, draws nothing, evaluates nothing.

POST HOC, descriptive, seen worlds: written after the first half of Part D had been seen, while its second half was running.
No bar, and no cut-point of any guard is taken from it.  It is used for two things in the proposal: which scenes hold the
volumes a guard is tested on, and what a full evaluation of a row costs on this machine.

    python -B -W error::RuntimeWarning n17_parth_basis.py
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
OUT = HERE / "n17_parth_basis.json"
TABLES = [REVIEW / "round10_11_note013" / "n13_stage3a_rows.csv"] + [REVIEW / "round10_11_note015" / f"n15_stage3b_rows_B{i}.csv" for i in (1, 2, 3)]
LAYERS = ("exp1010_psdfb", "x11g", "x13c")
CELL = 14


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    rows: list[dict[str, str]] = []
    for p in TABLES:
        with p.open(newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    root_ns = sorted({(int(r["root"]), int(r["namespace"])) for r in rows})
    parents = sorted({int(r["parent_idx"]) for r in rows})
    vol: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        if int(r["cell"]) == CELL:
            vol[(int(r["parent_idx"]), r["family"], r["pitch_um"], r["volume_sha256_16"])].append(r)

    def split(key: Callable[[dict[str, str]], str]) -> dict[str, Any]:
        out: dict[str, dict[str, int]] = defaultdict(lambda: {"volumes": 0, **{lay: 0 for lay in LAYERS}, "x11g_signs_and_x13c_does_not": 0})
        for rs in vol.values():
            e = out[key(rs[0])]
            e["volumes"] += 1
            signed = {lay: any(r[f"{lay}_verdict"] == "SUPPORT" for r in rs) for lay in LAYERS}
            for lay in LAYERS:
                e[lay] += int(signed[lay])
            e["x11g_signs_and_x13c_does_not"] += int(signed["x11g"] and not signed["x13c"])
        return {k: v for k, v in sorted(out.items())}

    share = lambda r: f"{float(r['common_variance_share']):.2f}"  # noqa: E731
    by_cell_seconds: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        by_cell_seconds[int(r["cell"])].append(float(r["seconds_evaluation"]))
    all_seconds = [x for v in by_cell_seconds.values() for x in v]
    build_seconds, seen = 0.0, set()
    for r in rows:
        if int(r["cell"]) == CELL:
            k = (r["parent_idx"], r["family"], r["pitch_um"])
            if k not in seen:
                seen.add(k)
                build_seconds += float(r["seconds_build_slot"])
    c14 = by_cell_seconds[CELL]
    out = {"what": "Note 017, for the Part H proposal: cell 14 (oblique shared structure, no correspondence) of the committed rows of Stage 3 (Notes 013 and 015; 1069700|10697005, all 64 parents; seen worlds) by volume, split by share and "
                   "slope and by share and family, and the seconds an evaluation took. A tabulation: no world is built and nothing is drawn. POST HOC, descriptive, seen worlds: no bar, and no cut-point of any guard is taken from it. 0.00 CU.",
           "when": "written after the first half of Part D had been seen, while its second half was running",
           "tables_read": {p.name: sha_file(p) for p in TABLES}, "rows": len(rows), "pairs_in_the_rows": [list(p) for p in root_ns], "parents_in_the_rows": len(parents),
           "cell_14": {"rows": sum(len(v) for v in vol.values()), "volumes": len(vol), "rows_per_volume": sorted({len(v) for v in vol.values()}),
                       "volumes_with_a_SUPPORT_[by share and slope in um per voxel]": split(lambda r: f"{share(r)}|{float(r['slope_um_per_vx']):g}"),
                       "volumes_with_a_SUPPORT_[by share and family]": split(lambda r: f"{share(r)}|{r['family']}"),
                       "volumes_with_a_SUPPORT_[by share]": split(share)},
           "seconds_of_an_evaluation_[every layer, 99 surrogates; seven workers on eight logical processors]": {
               "cell_14": {"rows": len(c14), "mean": round(statistics.mean(c14), 3), "median": round(statistics.median(c14), 3), "sum_core_hours": round(sum(c14) / 3600.0, 2)},
               "all_cells": {"rows": len(all_seconds), "mean": round(statistics.mean(all_seconds), 3), "median": round(statistics.median(all_seconds), 3), "sum_core_hours": round(sum(all_seconds) / 3600.0, 2)},
               "by_cell_[mean, rows]": {str(c): [round(statistics.mean(v), 3), len(v)] for c, v in sorted(by_cell_seconds.items())}},
           "seconds_of_building_cell_14": {"slots": len(seen), "sum": round(build_seconds, 1), "a_volume": round(build_seconds / len(vol), 3)},
           "script_sha256": sha_file(Path(__file__)), "written_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("what", "tables_read")}, indent=1))


if __name__ == "__main__":
    main()
