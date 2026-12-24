"""Do the geometry names of the committed paper design reach the committed scene builder? (`0.00 CU`; no entropy.)

Note 006, section 8, item 4, said that cells 6 and 7 of the committed validation design name a geometry the
builder does not implement.  That was read from the code while the verifier file was absent.  This script
checks it directly on this checkout: it reads the geometry names from the committed design JSON and passes each
to the committed `_compute_overlap_dz_profile` on a small fixed grid.  That function is pure geometry.  It
draws nothing, and it does not touch the verifier.

Output: `pinned_geometry_name_check.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal_probe_common as G  # noqa: E402


def main() -> None:
    rt = G.assert_governed_runtime()
    import vesuvius_lab.round10_6_registration as R6

    design = json.loads((G.REPO_ROOT / "reports/round10_10_registration/round10_10_proposed_validation_design.json").read_text(encoding="utf-8"))
    cells: dict[str, set[int]] = {}

    def walk(o: object) -> None:
        if isinstance(o, dict):
            if "geometry" in o and "cell" in o:
                cells.setdefault(str(o["geometry"]), set()).add(int(o["cell"]))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(design)
    U, V = np.meshgrid(np.linspace(-95.0, 95.0, 5), np.linspace(-95.0, 95.0, 5))
    res = {}
    for g in sorted(cells):
        try:
            z = R6._compute_overlap_dz_profile(U, V, g, 95.0)
            res[g] = {"cells": sorted(cells[g]), "builder_accepts_the_name": True, "dz_voxels_min_max": [round(float(z.min()), 4), round(float(z.max()), 4)]}
        except ValueError as exc:
            res[g] = {"cells": sorted(cells[g]), "builder_accepts_the_name": False, "raised": f"ValueError: {exc}"}
    out = {"script": "pinned_geometry_name_check", "runtime": rt, "entropy_drawn": False,
           "function": "vesuvius_lab.round10_6_registration._compute_overlap_dz_profile", "geometry_names_in_the_committed_design": res,
           "names_the_builder_rejects": sorted(g for g, v in res.items() if not v["builder_accepts_the_name"])}
    op = HERE / "pinned_geometry_name_check.json"
    G.write_json(op, out)
    for g, v in res.items():
        print(g, v)
    print(op.name, "sha256", G.sha256_file(op))


if __name__ == "__main__":
    main()
