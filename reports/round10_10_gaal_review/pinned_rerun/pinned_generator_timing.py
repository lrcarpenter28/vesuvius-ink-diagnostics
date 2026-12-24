"""How long the pinned verifier's texture generator takes per field (`0.00 CU`; draws no new entropy; scores nothing).

Why this exists: the 22-step rerun took 8.1 h against the 4.9 h of the same steps on the stand-in, and almost all
of the difference is in the four steps that draw the cellular family on the context verifier's canvas.  This
script times one field per family and canvas so that the explanation in section 1 of `PINNED_RERUN_RESULTS.md`
rests on a recorded figure.

Entropy: it re-draws the first texture field of parent 0 of `dev04c` (audit root `1069600`, namespace `10696107`,
cell id = family index), exactly as that battery draws it, and for the flat canvas it draws the first field from a
fresh generator of the same tuple.  No tuple is new, no field is kept, and no verdict is computed.
Times are wall seconds on this machine at the moment of the run; they are not reproducible to the digit.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))
sys.path.insert(0, str(HERE))

import gaal_probe_common as G  # noqa: E402  (the copy in this directory)
import gaal11_common as C  # noqa: E402  (frozen; imported, not edited)

RT = G.assert_governed_runtime()
CV, PROV = G.install_world_primitives()
NS_DEV04C = 10696107  # the namespace `dev04c` already drew; nothing new is drawn here
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped")
CANVASES = {"context_strip_160x1024": (160, 1024), "flat_battery_136x136": (136, 136)}
PITCH = 8.640


def main() -> None:
    out: dict[str, Any] = {"script": "pinned_generator_timing", "runtime": RT, "world_primitives": PROV,
                           "entropy": "tuple (1069600, 10696107, 0, family index), already drawn by dev04c; no new tuple",
                           "note": "one field per family and canvas, wall seconds, single process, machine otherwise idle", "fields": []}
    for fam_idx, family in enumerate(FAMILIES):
        for name, (h, w) in CANVASES.items():
            rng = C.spawn_dev_rngs(NS_DEV04C, source_id=0, cell_id=fam_idx)["texture"]
            t0 = time.perf_counter()
            f = CV._generate_2d_texture_field(rng, family, h, w, PITCH, fiber_angle_rad=float(rng.uniform(0, math.pi)))
            dt = time.perf_counter() - t0
            assert f.shape == (h, w) and bool(np.isfinite(f).all())
            out["fields"].append({"family": family, "canvas": name, "height": h, "width": w, "wall_s": round(dt, 3)})
            print(f"{family:22s} {name:24s} {dt:8.3f} s")
    by = {(e["family"], e["canvas"]): e["wall_s"] for e in out["fields"]}
    out["cellular_over_bandpass_on_the_context_strip"] = round(by[("F3_voronoi_cellular", "context_strip_160x1024")] / max(by[("F4_bandpass_warped", "context_strip_160x1024")], 1e-9), 1)
    dst = HERE / "pinned_generator_timing.json"
    G.write_json(dst, out)
    print("ratio on the context strip:", out["cellular_over_bandpass_on_the_context_strip"])
    print(dst.name, "sha256", G.sha256_file(dst))


if __name__ == "__main__":
    main()
