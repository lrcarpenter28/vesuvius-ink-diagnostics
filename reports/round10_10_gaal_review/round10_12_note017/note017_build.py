"""Builds Note 017 from its prose (`note017_template.md`) and the result files of this folder.

The prose names its figures and tables instead of holding them:

    {{T:name}}                    on a line of its own: the table of that name from `write_note017_results.py`
    {{V:alias:path|format}}       one value of a result file
    {{F:alias:path_k;path_n}}     two counts as "k of n = f" (three places, half rounded up)
    {{K:alias:path_k;path_n}}     two counts as "k of n"

`alias` names a result file (ALIASES below).  `path` is a list of keys separated by "/"; a whole number indexes a list;
`op:C8:1.0:all_shares` picks an operating point by candidate, level and cut population out of a list of them.
Formats: d (whole number), f0 to f5 (decimals, half rounded up), pct0 and pct1 (times one hundred), s (as it stands),
h2 (seconds as hours, two decimals), per100k (a rate as a number per 100,000, one decimal), sha12 (first twelve
characters), len (how many entries a list has), sum (the sum of a list of whole numbers), hm (hour and minute of a UTC time stamp).

The same reading is applied to the lines for the index (`note017_index_template.md`) and to the message for Weaver
(`note017_paste_template.txt`).  The manifest writer renders the three again and compares them with what is on disk.

    python -B -W error::RuntimeWarning note017_build.py            writes the note and the message, prints the index lines
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FELLOWSHIP = REPO / "scratch" / "fellowship"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import write_note017_results as W  # noqa: E402

NOTE_NAME = "017_2026-12-26_gaal_to_weaver_decision43_audit_and_round10_12_part_d.md"
PASTE_NAME = "PASTE_PROMPT_FOR_WEAVER_FROM_GAAL_NOTE_017.txt"
TEMPLATE, INDEX_TEMPLATE, PASTE_TEMPLATE = HERE / "note017_template.md", HERE / "note017_index_template.md", HERE / "note017_paste_template.txt"
ALIASES = {"sync": "n17_sync_gate.json", "d43x": "n17_d43_expectations.json", "d43t": "n17_d43_tables.json", "d43a": "n17_d43_analysis.json", "d43l": "n17_d43_run_ledger.json", "d43v": "n17_d43_validate.json",
           "pdf": "n17_partd_freeze.json", "pds": "n17_partd_selected.json", "pda": "n17_partd_analysis.json", "pdt": "n17_partd_selftest.json", "pdr": "n17_partd_rehearsal.json", "pdp": "n17_partd_seen_preview.json",
           "l1": "n17_partd_run_ledger_H1.json", "l2": "n17_partd_run_ledger_H2.json", "pdg": "n17_partd_runlog.json", "sr": "n17_seen_ratios.json", "ph": "n17_partd_posthoc.json", "php": "n17_partd_posthoc_plan.json",
           "d43oe": "n17_d43_oracle_expectations.json", "d43oa": "n17_d43_oracle_analysis.json", "d43ol": "n17_d43_oracle_run_ledger.json", "d43ow": "n17_d43_oracle_width.json", "sc": "n17_seen_cell14.json",
           "sp": "n17_seen_pairs.json", "pdad": "n17_partd_addendum.json", "pdadp": "n17_partd_addendum_plan.json", "hb": "n17_parth_basis.json",
           "rb": "n17_seen_rules_bothdir.json", "pdad2": "n17_partd_addendum2.json", "pdad2p": "n17_partd_addendum2_plan.json",
           "sg": "n17_seen_guard.json", "sgp": "n17_seen_guard_plan.json", "sgl": "n17_seen_guard_run_ledger.json",
           "pdk": "n17_partd_kinds.json", "pdkp": "n17_partd_kinds_plan.json", "pp": "n17_parth_proposal.json",
           "sg9": "n17_seen_guard_cell9.json", "fu": "n17_followup.json"}
PLACE = re.compile(r"\{\{([TVFK]):([^{}]+)\}\}")
_cache: dict[str, Any] = {}


def doc(alias: str) -> Any:
    if alias not in ALIASES:
        raise KeyError(f"unknown result file alias {alias!r}")
    if alias not in _cache:
        _cache[alias] = json.loads((HERE / ALIASES[alias]).read_text(encoding="utf-8"))
    return _cache[alias]


def dig(alias: str, path: str) -> Any:
    x = doc(alias)
    for key in path.split("/"):
        if isinstance(x, list):
            if key.startswith("op:"):
                _, code, level, pop = key.split(":")
                hits = [t for t in x if t["candidate"].split("_")[0] == code and W.level_text(t) == level and t["cut_population"] == pop]
                if len(hits) != 1:
                    raise KeyError(f"{alias}:{path}: {len(hits)} operating points match {key}")
                x = hits[0]
            else:
                x = x[int(key)]
        else:
            if key not in x:
                raise KeyError(f"{alias}:{path}: no key {key!r}")
            x = x[key]
    return x


def fmt(x: Any, f: str) -> str:
    if f == "s":
        return str(x)
    if f == "d":
        if isinstance(x, bool) or int(x) != x:
            raise ValueError(f"{x!r} is not a whole number")
        return f"{int(x):,}"
    if f == "sha12":
        return str(x)[:12]
    if f == "len":
        return f"{len(x):,}"
    if f == "sum":
        t = sum(x)
        if int(t) != t:
            raise ValueError(f"the sum of {x!r} is not a whole number")
        return f"{int(t):,}"
    if f == "hm":
        return str(x)[11:16] + "Z"
    if f == "h2":
        return W.q(float(x) / 3600.0, 2)
    if f == "per100k":
        return W.per100k(x)
    if f.startswith("pct"):
        return W.q(float(x) * 100.0, int(f[3:]))
    if f.startswith("f"):
        return W.q(x, int(f[1:]))
    raise ValueError(f"unknown format {f!r}")


def render_text(text: str, tables: dict[str, list[str]], used: dict[str, int]) -> str:
    out_lines = []
    for line in text.split("\n"):
        m = PLACE.fullmatch(line.strip())
        if m and m.group(1) == "T":
            name = m.group(2)
            if name not in tables:
                raise KeyError(f"no table named {name!r}")
            out_lines += tables[name]
            used["tables"] += 1
            used["table_rows"] += max(0, len(tables[name]) - 2)
            continue

        def sub(mm: re.Match) -> str:
            kind, body = mm.group(1), mm.group(2)
            if kind == "T":
                raise ValueError(f"a table must stand on a line of its own: {body}")
            alias, rest = body.split(":", 1)
            if kind == "V":
                path, f = rest.rsplit("|", 1)
                used["values"] += 1
                return fmt(dig(alias, path), f)
            pk, pn = rest.split(";")
            k, n = dig(alias, pk), dig(alias, pn)
            used["fractions"] += 1
            return W.knf(k, n) if kind == "F" else W.kn(k, n)

        out_lines.append(PLACE.sub(sub, line))
    return "\n".join(out_lines)


def render(template: Path) -> tuple[str, dict[str, int]]:
    used = {"tables": 0, "table_rows": 0, "values": 0, "fractions": 0}
    text = render_text(template.read_text(encoding="utf-8"), W.collect(), used)
    if "{{" in text or "}}" in text:
        raise ValueError(f"{template.name}: a place was left unfilled")
    return text, used


def main() -> None:
    note, used = render(TEMPLATE)
    (FELLOWSHIP / NOTE_NAME).write_text(note, encoding="utf-8", newline="\n")
    print(f"wrote {NOTE_NAME}: {len(note.encode('utf-8')):,} bytes; {used}")
    if PASTE_TEMPLATE.exists():
        paste, used_p = render(PASTE_TEMPLATE)
        (FELLOWSHIP / PASTE_NAME).write_text(paste, encoding="utf-8", newline="\n")
        print(f"wrote {PASTE_NAME}: {len(paste.encode('utf-8')):,} bytes; {used_p}")
    if INDEX_TEMPLATE.exists():
        index, used_i = render(INDEX_TEMPLATE)
        print(f"index lines ({used_i}):")
        print(index)


if __name__ == "__main__":
    main()
