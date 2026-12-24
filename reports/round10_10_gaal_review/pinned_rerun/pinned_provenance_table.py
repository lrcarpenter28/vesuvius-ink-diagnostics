"""Provenance table for the five batteries that drew a new namespace during the pinned rerun (`0.00 CU`).

Descriptive.  It draws no entropy and imports no project code.  For `dev10`, `dev11`, `dev13`, `dev14` and `dev15` it
reads the design-freeze file, the summary and the rows file and reports

  * the digest and the time of the freeze, and whether the freeze was written before the run started (the run's
    start is taken from the first line of its console log where that line carries a time, and otherwise from
    the modification time of the rows file minus the elapsed time the summary reports);
  * whether the script and every library module named in the freeze still hash to the digest recorded in it;
  * whether the rows file hashes to the digest recorded in the summary;
  * the (root, namespace) pair, the source ids and the number of units.

It also checks that the five freezes record the same digest for every library module they share, so that the
five batteries ran on the same shadow code.

Output: `pinned_provenance_table.json`.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
DEV = HERE.parent / "round10_11_dev"
FIRST = HERE.parent

BATTERIES = (
    # key, freeze, script, summary, rows, console log
    ("dev10", "dev10_design_freeze.json", "dev10_oblique_structure_confirmation.py", "dev10_oblique_structure_pinned_summary.json",
     "dev10_oblique_structure_pinned_rows.csv", "dev10_oblique_structure_stdout.log"),
    ("dev11", "dev11_design_freeze.json", "dev11_unrelated_sheets_confirmation.py", "dev11_unrelated_sheets_pinned_summary.json",
     "dev11_unrelated_sheets_pinned_rows.csv", "dev11_unrelated_sheets_stdout.log"),
    ("dev13", "dev13_design_freeze.json", "dev13_mixture_confirmation.py", "dev13_mixture_pinned_summary.json",
     "dev13_mixture_pinned_rows.csv", "dev13_mixture_stdout.log"),
    ("dev14", "dev14_design_freeze.json", "dev14_other_families_probe.py", "dev14_other_families_pinned_summary.json",
     "dev14_other_families_pinned_rows.csv", "dev14_other_families_stdout.log"),
    ("dev15", "dev15_design_freeze.json", "dev15_weak_texture_probe.py", "dev15_weak_texture_pinned_summary.json",
     "dev15_weak_texture_pinned_rows.csv", "dev15_weak_texture_stdout.log"),
)
SELFTESTS = (
    ("dev10", "dev10_selftest_oblique_structure_pinned_summary.json"),
    ("dev11", "dev11_selftest_unrelated_sheets_pinned_summary.json"),
    ("dev13", "dev13_selftest_mixture_pinned_summary.json"),
    ("dev14", "dev14_selftest_other_families_pinned_summary.json"),
    ("dev15", "dev15_selftest_weak_texture_pinned_summary.json"),
)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def find(name: str, own_script: str) -> Optional[Path]:
    """Resolve a frozen file where the batteries import it from.

    The battery's own script sits here.  The `gaal11_*` modules sit in the dev directory and the first-round
    libraries in the first-round directory (`FROZEN_DIR` of `gaal11_common.py`).  This directory also holds a
    copy of `gaal_probe_common.py` that differs in one line (its repository-root depth); the first-round scripts
    copied here use it, and the batteries of this table do not.
    """
    order = (HERE,) if name == own_script else (DEV, FIRST, HERE)
    for d in order:
        if (d / name).exists():
            return d / name
    return None


def parse_utc(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def fmt(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    out: dict[str, Any] = {
        "what": "provenance of the five batteries that drew a new namespace during the pinned rerun; descriptive, no entropy drawn",
        "batteries": {},
    }
    module_digests: dict[str, dict[str, str]] = {}
    for key, fz, script, summ, rows, log in BATTERIES:
        rec: dict[str, Any] = {}
        fp = HERE / fz
        if not fp.exists():
            out["batteries"][key] = {"status": "no freeze file"}
            continue
        f = json.loads(fp.read_text(encoding="utf-8"))
        t_freeze = parse_utc(f["utc"])
        rec["freeze_file"] = fz
        rec["freeze_sha256"] = sha(fp)
        rec["freeze_utc"] = f["utc"]
        rec["seed_policy_in_freeze"] = f.get("seed_policy")
        mods = {}
        for name, recorded in f["sha256"].items():
            p = find(name, script)
            cur = sha(p) if p else None
            mods[name] = {"recorded_in_freeze": recorded, "now": cur, "unchanged": bool(cur == recorded), "read_from": (p.parent.name if p else None)}
            if name != script:
                module_digests.setdefault(name, {})[key] = recorded
        rec["frozen_files"] = mods
        rec["all_frozen_files_unchanged"] = all(m["unchanged"] for m in mods.values())
        sp = HERE / summ
        rp = HERE / rows
        lp = HERE / log
        if sp.exists() and rp.exists():
            s = json.loads(sp.read_text(encoding="utf-8"))
            rec["status"] = "finished"
            rec["summary_sha256"] = sha(sp)
            rec["rows_sha256"] = sha(rp)
            rec["rows_sha256_matches_summary"] = bool(s.get("rows_csv_sha256") == rec["rows_sha256"])
            rec["seed_policy_in_summary"] = s.get("seed_policy")
            rec["n_rows"] = s.get("n_rows")
            rec["n_units"] = s.get("n_units_world_x_family", s.get("n_units"))
            rec["units_failed_to_run"] = s.get("units_failed_to_run")
            rec["elapsed_s"] = s.get("elapsed_s")
            rec["freeze_recorded_in_summary"] = s.get("design_freeze")
            t_rows = datetime.fromtimestamp(rp.stat().st_mtime, tz=timezone.utc)
            rec["rows_file_written_utc"] = fmt(t_rows)
            start_from_rows = t_rows - timedelta(seconds=float(s.get("elapsed_s") or 0.0))
            rec["run_start_from_rows_time_minus_elapsed_utc"] = fmt(start_from_rows)
            start = start_from_rows
            rec["run_start_source"] = "rows file time minus elapsed"
        else:
            rec["status"] = "not finished when this table was written"
            start = None
        if lp.exists():
            first = lp.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
            m = re.match(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)", first[0]) if first else None
            if m:
                rec["run_start_from_console_log_utc"] = m.group(1)
                start = parse_utc(m.group(1))
                rec["run_start_source"] = "first line of the console log"
        if start is not None:
            rec["freeze_written_before_run_started"] = bool(t_freeze < start)
            rec["seconds_between_freeze_and_run_start"] = round((start - t_freeze).total_seconds(), 1)
        out["batteries"][key] = rec

    out["shared_library_modules_have_one_digest_across_the_freezes"] = {
        name: {"digests": sorted(set(d.values())), "in_freezes": sorted(d), "one_digest": len(set(d.values())) == 1}
        for name, d in sorted(module_digests.items())
    }
    out["selftests_on_the_selftest_namespace"] = {}
    for key, name in SELFTESTS:
        p = HERE / name
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8"))
            out["selftests_on_the_selftest_namespace"][key] = {"file": name, "sha256": sha(p), "seed_policy": s.get("seed_policy"), "n_rows": s.get("n_rows")}
    done = [k for k, r in out["batteries"].items() if r.get("status") == "finished"]
    out["checks"] = {
        "finished": done,
        "every_finished_battery_froze_before_it_ran": all(out["batteries"][k].get("freeze_written_before_run_started") for k in done),
        "every_frozen_file_unchanged": all(r.get("all_frozen_files_unchanged") for r in out["batteries"].values() if "frozen_files" in r),
        "every_rows_file_matches_its_summary": all(out["batteries"][k].get("rows_sha256_matches_summary") for k in done),
        "shared_modules_one_digest": all(v["one_digest"] for v in out["shared_library_modules_have_one_digest_across_the_freezes"].values()),
    }
    op = HERE / "pinned_provenance_table.json"
    op.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for k, r in out["batteries"].items():
        print(k, r.get("status"), "| freeze", r.get("freeze_utc"), "| start", r.get("run_start_from_console_log_utc") or r.get("run_start_from_rows_time_minus_elapsed_utc"),
              "| before:", r.get("freeze_written_before_run_started"), "| unchanged:", r.get("all_frozen_files_unchanged"), "| rows match:", r.get("rows_sha256_matches_summary"))
    print("checks", json.dumps(out["checks"]))
    print("shared modules one digest:", {k: v["one_digest"] for k, v in out["shared_library_modules_have_one_digest_across_the_freezes"].items()})
    print(op.name, "sha256", sha(op))


if __name__ == "__main__":
    main()
