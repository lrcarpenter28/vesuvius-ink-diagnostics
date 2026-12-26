"""Note 017, step 3: reads the Part D run's own log (`n17_partd_run.log`) and writes what the note quotes from it.

The log is written by the run itself: one line when an invocation starts (how many units are planned, done and to run, and the time
the design freeze was written), one line per finished unit, and a last line with the exit code.  Nothing here builds a world or reads a row.

    python -B -W error::RuntimeWarning n17_partd_runlog.py
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "n17_partd_run.log"
OUT = HERE / "n17_partd_runlog.json"
STAMP = "%Y-%m-%dT%H:%M:%SZ"
HEAD = re.compile(r"^(\S+Z) units: (\d+) planned, (\d+) done, (\d+) to run on (\d+) workers; freeze written (\S+Z)$")
DONE = re.compile(r"^(\S+Z) done (\d+)/(\d+) (\S+) rows (\d+) unit ([0-9.]+) s \(build ([0-9.]+), lags ([0-9.]+), arm ([0-9.]+)\)$")
EXIT = re.compile(r"^exit (-?\d+) (\d\d:\d\d:\d\dZ)$")


def t(s: str) -> _dt.datetime:
    return _dt.datetime.strptime(s, STAMP).replace(tzinfo=_dt.timezone.utc)


def main() -> None:
    lines = [ln.rstrip("\n") for ln in LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
    heads = [m for m in (HEAD.match(ln) for ln in lines) if m]
    done = [m for m in (DONE.match(ln) for ln in lines) if m]
    exits = [m for m in (EXIT.match(ln) for ln in lines) if m]
    other = [ln for ln in lines if not (HEAD.match(ln) or DONE.match(ln) or EXIT.match(ln))]
    first = heads[0]
    started, freeze_written = first.group(1), first.group(6)
    last_done = done[-1].group(1)
    secs = [float(m.group(6)) for m in done]
    by_half = {h: [float(m.group(6)) for m in done if m.group(4).startswith(h + "_")] for h in ("H1", "H2")}
    last_of_half = {h: max(m.group(1) for m in done if m.group(4).startswith(h + "_")) for h in ("H1", "H2") if by_half[h]}
    first_h2 = min((m.group(1) for m in done if m.group(4).startswith("H2_")), default=None)
    out = {"what": "Note 017, step 3: what the Part D run's own log says. 0.00 CU.",
           "log": LOG.name, "log_sha256": hashlib.sha256(LOG.read_bytes()).hexdigest(), "lines": len(lines),
           "first_line": lines[0], "invocations": len(heads), "started_utc": started, "freeze_written_utc_as_the_first_line_names_it": freeze_written,
           "freeze_written_before_the_start": freeze_written < started, "units_planned": int(first.group(2)), "units_done_when_the_first_invocation_started": int(first.group(3)),
           "workers": sorted({int(m.group(5)) for m in heads}), "units_logged_as_done": len(done), "distinct_units_logged_as_done": len({m.group(4) for m in done}),
           "rows_per_unit": sorted({int(m.group(5)) for m in done}), "first_unit_done_utc": done[0].group(1), "last_unit_done_utc": last_done,
           "last_unit_of_each_half_done_utc": last_of_half, "first_unit_of_H2_done_utc": first_h2,
           "seconds_from_start_to_the_last_unit": (t(last_done) - t(started)).total_seconds(),
           "unit_seconds_[least,median,most]": [min(secs), statistics.median(secs), max(secs)], "unit_seconds_sum": round(sum(secs), 1),
           "unit_seconds_sum_by_half": {h: round(sum(v), 1) for h, v in by_half.items()},
           "scene_directions_logged": sum(int(m.group(5)) for m in done), "seconds_per_scene_direction": round(sum(secs) / max(1, sum(int(m.group(5)) for m in done)), 3),
           "seconds_sum_[build,station lags and stacks,arm]": [round(sum(float(m.group(g)) for m in done), 1) for g in (7, 8, 9)],
           "exit_lines_[code,time]": [[int(m.group(1)), m.group(2)] for m in exits], "exit_codes_all_zero": bool(exits) and all(int(m.group(1)) == 0 for m in exits),
           "lines_of_another_form": other[:20], "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "written_utc": _dt.datetime.now(_dt.timezone.utc).strftime(STAMP)}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("invocations", "started_utc", "last_unit_done_utc", "units_logged_as_done", "seconds_from_start_to_the_last_unit", "unit_seconds_[least,median,most]", "exit_lines_[code,time]",
                                          "lines_of_another_form")}, indent=1))


if __name__ == "__main__":
    main()
