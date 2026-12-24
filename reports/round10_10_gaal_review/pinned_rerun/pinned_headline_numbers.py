"""The headline numbers of the dev batteries, recomputed for the PINNED-verifier rerun (`0.00 CU`).

`round10_11_dev/dev08_headline_numbers.py` (frozen) computes every number quoted in Fellowship Note 006 from the
`_standin` row files.  This script calls the SAME functions, unchanged, on the `_pinned` row files and on the
pinned reruns of the first-round batteries in this directory, so that the two sets of numbers are produced by
one piece of code and differ only in their inputs.  It reads files and counts; it draws no random number and
evaluates nothing.  A section whose inputs do not exist yet is recorded as `null`.

    python -B -W error::RuntimeWarning pinned_headline_numbers.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402
import dev08_headline_numbers as H  # noqa: E402  (frozen; its `__main__` block does not run on import)

G = C.G


def main() -> int:
    rt = G.assert_governed_runtime()
    assert H.LABEL == "standin" and H.F == C.FROZEN_DIR and H.D == C.DEV_DIR
    H.LABEL = "pinned"  # the dev runners label their outputs by the world primitives in use
    H.F = HERE  # first-round batteries: the pinned reruns live in this directory, not in the frozen first-round snapshot
    body = {
        "script": "pinned_headline_numbers (the frozen dev08 functions applied to the pinned outputs)", "runtime": rt, "primitives_label": H.LABEL,
        "frozen_functions_from": "round10_11_dev/dev08_headline_numbers.py", "frozen_functions_sha256": G.sha256_file(DEV_DIR / "dev08_headline_numbers.py"),
        "first_round_rows_read_from": "pinned_rerun/", "dev_rows_read_from": "round10_11_dev/*_pinned_*",
        "anchor": H.anchor(), "noise_estimator": H.noise(), "context_verifier": H.context(), "validation_design": H.design(),
        "repaired_arm_on_committed_noise_estimate": H.repaired_arm_on_committed_estimate(),
        "interval_assertion_exposure": H.interval_assertion_exposure(),
    }
    sha = G.write_json(HERE / "pinned_headline_numbers.json", body)
    missing = [f"{sec}.{k}" for sec in ("anchor", "noise_estimator", "context_verifier", "validation_design") for k, v in body[sec].items() if v is None]
    print("sections still missing:", missing)
    print("pinned_headline_numbers.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
