"""Note 017, for the Part H proposal: how much oblique shared structure a rehearsal holds, and how often each layer signed it.

Reads the COMMITTED row tables of Notes 013 and 015 (all 64 parents of 1069700|10697005, seen worlds) and counts cell 14 by
VOLUME.  Builds no world, draws nothing, evaluates nothing.  POST HOC and descriptive: written while Part D was running, after
its design freeze and before any table of Part D was gathered.  It has no bar, and no cut-point of any guard is taken from it:
it is used for one thing, the size a study must have to say something about a rehearsal of this schedule.

The arithmetic at the end is plain: if a false SUPPORT falls on a volume independently with probability r, a set of V such
volumes holds none with probability (1 - r)^V; and n volumes with no false SUPPORT bound r from above, one-sided at 95 %, by
1 - 0.05^(1/n).

    python -B -W error::RuntimeWarning n17_seen_cell14.py
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
OUT = HERE / "n17_seen_cell14.json"
TABLES = [REVIEW / "round10_11_note013" / "n13_stage3a_rows.csv"] + [REVIEW / "round10_11_note015" / f"n15_stage3b_rows_B{i}.csv" for i in (1, 2, 3)]
LAYERS = ("baseline_exp1010", "exp1010_psdfb", "x11", "x11g", "x13c", "x13c_oneratio")
CELL = 14
PARENT_SETS = (64, 24)  # 64: a rehearsal, or any draw of the whole of Schedule B; 24: a smaller set of the same schedule, for scale
CHANCES = (0.9, 0.5)


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def share_key(x: str) -> str:
    return f"{float(x):.2f}"


def rate_for_chance(chance: float, volumes: int) -> float:
    """The rate per volume at which a set of `volumes` holds no false SUPPORT with probability `chance`."""
    return 1.0 - chance ** (1.0 / volumes)


def volumes_to_bound(rate: float, confidence: float = 0.95) -> int:
    """The smallest number of volumes with no false SUPPORT whose one-sided bound at `confidence` is at or below `rate`."""
    return int(math.ceil(math.log(1.0 - confidence) / math.log(1.0 - rate)))


def bound_from_zero(n: int, confidence: float = 0.95) -> float:
    return 1.0 - (1.0 - confidence) ** (1.0 / n)


def main() -> None:
    rows: list[dict[str, str]] = []
    for p in TABLES:
        with p.open(newline="", encoding="utf-8") as f:
            rows.extend(r for r in csv.DictReader(f) if int(r["cell"]) == CELL)
    pairs = sorted({(int(r["root"]), int(r["namespace"])) for r in rows})
    parents = sorted({int(r["parent_idx"]) for r in rows})
    truth = Counter(r["realized_truth_class"] for r in rows)
    vol_rows: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        vol_rows[(int(r["parent_idx"]), r["family"], round(float(r["pitch_um"]), 3), r["volume_sha256_16"])].append(r)
    shares = sorted({share_key(r["common_variance_share"]) for r in rows})
    vol_share = {k: share_key(v[0]["common_variance_share"]) for k, v in vol_rows.items()}
    assert all(len({share_key(r["common_variance_share"]) for r in v}) == 1 for v in vol_rows.values())
    per_parent = Counter((k[0], vol_share[k]) for k in vol_rows)
    by_share: dict[str, Any] = {}
    for sh in shares:
        vols = [k for k in vol_rows if vol_share[k] == sh]
        d: dict[str, Any] = {"volumes": len(vols), "rows": sum(len(vol_rows[k]) for k in vols), "rows_per_volume": sorted({len(vol_rows[k]) for k in vols}),
                             "directions_per_volume": sorted({len({r["direction"] for r in vol_rows[k]}) for k in vols}),
                             "volumes_per_parent": sorted({per_parent[(p, sh)] for p in parents})}
        signed = {lay: {k for k in vols if any(r[f"{lay}_verdict"] == "SUPPORT" for r in vol_rows[k])} for lay in LAYERS}
        for lay in LAYERS:
            d[lay] = {"volumes_with_a_false_SUPPORT": len(signed[lay]), "rows_with_a_false_SUPPORT": sum(1 for k in vols for r in vol_rows[k] if r[f"{lay}_verdict"] == "SUPPORT"),
                      "parents_with_a_false_SUPPORT": len({k[0] for k in signed[lay]}),
                      "of_them_volumes_the_reference_signs_too": len(signed[lay] & signed["exp1010_psdfb"])}
        d["of_the_volumes_the_reference_signs_those_x13c_signs"] = [len(signed["x13c"] & signed["exp1010_psdfb"]), len(signed["exp1010_psdfb"])]
        d["of_the_volumes_x11g_signs_those_x13c_signs"] = [len(signed["x13c"] & signed["x11g"]), len(signed["x11g"])]
        prop = Counter()
        prop_ref = Counter()
        for k in vols:
            for r in vol_rows[k]:
                tail = r["subcase_label"].split("_", 2)[2]
                prop[tail] += 1
                prop_ref[tail] += int(r["exp1010_psdfb_verdict"] == "SUPPORT")
        d["reference_false_SUPPORT_rows_by_proposal_[rows signed, rows]"] = {t: [prop_ref[t], prop[t]] for t in sorted(prop)}
        by_share[sh] = d
    lowest = shares[0]
    per_parent_low = by_share[lowest]["volumes_per_parent"]
    assert len(per_parent_low) == 1
    sizes = {f"{n} parents of Schedule B": n * per_parent_low[0] for n in PARENT_SETS}
    arithmetic: dict[str, Any] = {}
    for name, v in sizes.items():
        a: dict[str, Any] = {"volumes_at_the_lower_share": v}
        for c in CHANCES:
            r = rate_for_chance(c, v)
            a[f"chance_{c:g}_of_no_false_volume"] = {"rate_per_volume_at_most": float(f"{r:.4g}"), "volumes_without_a_false_SUPPORT_that_bound_the_rate_there_at_95": volumes_to_bound(r)}
        arithmetic[name] = a
    x13c_low = by_share[lowest]["x13c"]["volumes_with_a_false_SUPPORT"]
    n_low = by_share[lowest]["volumes"]
    seen_rate = x13c_low / n_low
    out = {"what": "Note 017, for the Part H proposal: cell 14 (oblique shared structure, no correspondence) of the committed rows of Stage 3 (Notes 013 and 015; 1069700|10697005, all 64 parents; seen worlds), counted by volume. "
                   "A tabulation: no world is built and nothing is drawn. POST HOC and descriptive: no bar, and no cut-point of any guard is taken from it. 0.00 CU.",
           "tables_read": {p.name: sha_file(p) for p in TABLES}, "rows_of_cell_14": len(rows), "pairs_in_the_rows": [list(p) for p in pairs], "parents_in_the_rows": len(parents),
           "truth_class_of_the_rows": dict(truth), "volumes": len(vol_rows), "shares": shares, "by_share": by_share,
           "x13c_at_the_lower_share": {"share": lowest, "volumes_with_a_false_SUPPORT": x13c_low, "volumes": n_low, "rate_per_volume": float(f"{seen_rate:.4g}"),
                                       "chance_of_no_false_volume_at_that_rate_[by set]": {name: round((1.0 - seen_rate) ** v, 3) for name, v in sizes.items()},
                                       "warning": "two volumes in one parent of seen worlds: the rate is known to a factor of several, and the two are not independent draws"},
           "what_a_rehearsal_asks_for_[if false SUPPORTs fall on volumes independently, and only at the lower share]": arithmetic,
           "bound_from_no_false_SUPPORT_in_n_volumes_[one-sided 95 %]": {str(n): float(f"{bound_from_zero(n):.4g}") for n in (768, 1536, 2048, 2304, 3072, 4096, 6144, 12288, 24576, 49152)},
           "script_sha256": sha_file(Path(__file__)), "written_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("rows_of_cell_14", "pairs_in_the_rows", "parents_in_the_rows", "truth_class_of_the_rows", "volumes", "shares", "x13c_at_the_lower_share",
                                          "what_a_rehearsal_asks_for_[if false SUPPORTs fall on volumes independently, and only at the lower share]",
                                          "bound_from_no_false_SUPPORT_in_n_volumes_[one-sided 95 %]")}, indent=1))
    for sh, d in by_share.items():
        print(sh, {k: v for k, v in d.items() if k not in LAYERS})
        for lay in LAYERS:
            print("   ", lay, d[lay])


if __name__ == "__main__":
    main()
