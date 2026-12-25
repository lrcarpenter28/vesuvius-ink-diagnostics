"""Note 015: how busy the machine is just before Stage 3b is launched (`0.00 CU`; reads one system counter, builds nothing).

The machine is shared, so the time estimate of the freeze carries the load as an assumption.  This writes the share of
the logical processors that was busy over a short sample, taken while no job of this session was running.  It does not
record which programs were busy.

    python -B n15_load_sample.py
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cmd = ["powershell", "-NoProfile", "-Command",
           "(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 2 -MaxSamples 8).CounterSamples | ForEach-Object { [math]::Round($_.CookedValue, 1) }"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()
    vals = [float(x.replace(",", ".")) for x in out]
    n = int(os.cpu_count() or 0)
    mean = sum(vals) / len(vals)
    doc = {"what": "Note 015: the share of the machine's logical processors that was busy just before Stage 3b was launched, while no job of this session was running. Which programs were busy is not recorded.",
           "sampled_utc": started, "logical_processors": n, "percent_busy_samples_two_seconds_apart": vals, "mean_percent_busy": round(mean, 1), "logical_processors_busy_on_average": round(n * mean / 100.0, 2)}
    (HERE / "n15_load_sample.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
