"""Replays the 90 ribbed rows of Part R of Note 011 under the accelerator and dumps, bit for bit, every leaf
of the record the committed entry point returns and every matrix handed to the committed envelope.

Run it once per build of the binary and compare the two dumps with `rebuild_check.py`.  The binary used is
whichever `vesuvius_fast` the interpreter finds first: the one installed in the project environment, or
another build whose folder is put ahead of it on PYTHONPATH.  The dump records the digest of the binary
that was loaded.

It reuses the frozen replay of the Note 011 diagnosis read-only.  The worlds are `1069600|10696112`,
worlds 2, 7 and 12, which `dev14` drew: nothing is drawn that was not drawn before.  It writes one file.

    python -B -W error::RuntimeWarning rebuilt_rows.py <label> [<out json>]
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTE011 = HERE.parent / "round10_11_note011"
WORLDS = (2, 7, 12)


def unit(world: int) -> dict:
    sys.path.insert(0, str(NOTE011))
    import n11_posthoc_backend_difference as D  # noqa: E402  (frozen; only its replay helpers are used)
    import vesuvius_fast  # noqa: E402

    assert tuple(D.WORLDS) == WORLDS
    pyd = Path(vesuvius_fast.__file__).resolve().parent / "vesuvius_fast.pyd"
    F, w = D._setup(world)
    D._install_recorder()
    rows = []
    t0 = time.perf_counter()
    with D.G14.accelerated("auto") as resolved:
        assert resolved == "rust", resolved
        threads = D._rayon_threads()
        for i, key, scene, vol_sha in D._scenes(F, w):
            D._CALLS.clear()
            rec = D._full_record(scene)
            tel = {k: (rec.get(D.TELEMETRY_LEAF) or {}).get(k) for k in ("committed_raised", "fallback_used", "fallback_failed")}
            calls = [{"A": hashlib.sha256(D._bits(c["A"])).hexdigest(), "B": hashlib.sha256(D._bits(c["B"])).hexdigest(), "eps": c["eps"], "raised": c["raised"]} for c in D._CALLS]
            rows.append({"world": world, "row": i, "offset_label": key[0], "direction": key[1], "entropy_tuple": "-".join(str(x) for x in w["entropy_tuple"]),
                         "volume_sha256_16": vol_sha, "scene_sha256_16": D._scene_digest(scene), "leaves": D._leaves(rec), "telemetry": tel, "calls": calls})
    return {"world": world, "rows": rows, "rayon_threads": threads, "seconds": round(time.perf_counter() - t0, 1),
            "binary_in_site_packages": "site-packages" in pyd.parts, "binary_sha256": hashlib.sha256(pyd.read_bytes()).hexdigest(), "binary_bytes": pyd.stat().st_size}


def main() -> int:
    label = sys.argv[1]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / f"rows_{label}.json"
    with mp.get_context("spawn").Pool(len(WORLDS)) as pool:
        res = pool.map(unit, WORLDS)
    doc = {"label": label, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "units": res}
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(label, "| rows", sum(len(u["rows"]) for u in res), "| calls", sum(len(r["calls"]) for u in res for r in u["rows"]),
          "| binary", sorted({(u["binary_sha256"][:16], u["binary_bytes"], u["binary_in_site_packages"]) for u in res}), "| threads", sorted({u["rayon_threads"] for u in res}),
          "| seconds", [u["seconds"] for u in res])
    return 0


if __name__ == "__main__":
    sys.exit(main())
