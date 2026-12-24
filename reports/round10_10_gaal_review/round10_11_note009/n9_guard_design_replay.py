"""Design data for the outer-station span-consistency guard: a REPLAY of worlds that have already been seen (`0.00 CU`).

Nothing is confirmed here and no fresh entropy is drawn.  The script re-runs three batteries of Notes 006 and 007 on
their own worlds (same entropy tuples) through `gaal12_arm.run_arm`, which adds, on every row where the frozen
evaluator makes a signed decision, two more runs of the untouched evaluator with one and two outer stations fewer.
The fitted total displacement of the three runs is what the guard will compare.  The rows written here are the
material from which the guard's statistic and limits are chosen; the choice is then frozen in
`n9_span_guard_spec.json` and confirmed on a namespace nobody has drawn.

  part A  oblique common structure and its known-shift control: the worlds of `dev10` (audit root, namespace
          `10696109`, 32 units), slopes 1, 2, 3 and 4 um per voxel, committed noise estimate;
  part B  the first-round shift sweep, Block T (namespace `10696004`, 16 units): true shifts 6 to 24 um, no common
          field, committed noise estimate;
  part C  the contact battery `dev03b` (namespace `10696108`, 32 units): chart half a voxel off the lattice,
          separated and pinch-fold geometry, white and correlated noise, known 18 um shift and a static common
          field over unrelated sheets, CONSISTENT noise estimate (`NX`).

Faithfulness: at the frozen stencil every row must reproduce the verdict, the reason and the estimate of the
battery it replays.  The comparison is made for every row and reported; a mismatch makes the exit code non-zero.

    python -B -W error::RuntimeWarning n9_guard_design_replay.py --part A --workers 6
    python -B -W error::RuntimeWarning n9_guard_design_replay.py --smoke            (code-path check, one unit per part)
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import gaal12_worlds as W  # noqa: E402

C, G = A.C, A.G
NS_DEV10, NS_BLOCK_T, NS_DEV03B = 10696109, 10696004, 10696108  # all three were drawn by earlier batteries; nothing new is drawn here
SLOPES_A = (1.0, 2.0, 3.0, 4.0)
PART_SIZE = {"A": 16, "B": 8, "C": 16}  # worlds; two families each
REF = {
    "A": A.PINNED_DIR / "dev10_oblique_structure_pinned_rows.csv",
    "B": A.PINNED_DIR / "probe01_blockT_rows.csv",
    "C": A.DEV_DIR / "dev03b_package_confirmation_pinned_rows.csv",
}
C_CELLS = tuple(
    {"phase": "HALF_VOXEL", "geom": g, "fold": fz, "noise": nz, "shift_um": t, "residuals_or_offsets": (0.0, 34.0), "modes": ("NX",)}
    for g, fz in (("separated_dz2p50", 0.0), ("asymmetric_pinch_fold", 14.0)) for nz in ("white", "correlated_sigma0p6vx") for t in (18.0, None)
)


def _unit(args: tuple) -> list[dict[str, Any]]:
    part, world, family = args
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    assert not bool(F.PROV.get("is_standin", True)), "the real verifier is required"
    n_null = F.L.FROZEN_N_NULL_10_10
    if part == "A":
        import dev10_oblique_structure_confirmation as D10  # frozen; imported for its world builder only

        w = D10.oblique_world(NS_DEV10, world, family, source_id=world)
        keep = {f"oblique_common80_var_s{s:g}" for s in SLOPES_A} | {"known_shift_valid18_w0.55"}
        return W.eval_flat_world(w, n_null, stencil_policy="exp1010_decided", materials=keep, battery="A_dev10_oblique")
    if part == "B":
        w = F.first_round_world("T", world, family)
        return W.eval_flat_world(w, n_null, stencil_policy="exp1010_decided", battery="B_blockT_shift_sweep")
    import gaal11_lattice_lib as LL

    f = LL.unit_fields(F.CV, NS_DEV03B, world, family)
    return W.eval_lattice_cells(F.CV, f, C_CELLS, n_null, stencil_policy="exp1010_decided", battery="C_dev03b_contact_NX")


def _f(x: Any) -> Any:
    return None if x in (None, "", "None") else float(x)


def faithfulness(part: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    csv.field_size_limit(2**31 - 1)
    with REF[part].open(newline="", encoding="utf-8") as fh:
        ref_rows = list(csv.DictReader(fh))
    if part == "A":
        ref = {(int(r["world"]), r["family"], r["material"], r["offset_label"], r["direction"]): (r["exp1010_verdict"], r["exp1010_reason"], _f(r["error_estimate_um"]), r["x11_verdict"]) for r in ref_rows}
        key = lambda r: (r["world"], r["family"], r["material"], r["offset_label"], r["direction"])  # noqa: E731
    elif part == "B":
        ref = {(int(r["world"]), r["family"], r["material"], r["offset_label"], r["direction"]): (r["verdict"], r["reason"], _f(r["error_estimate_um"]), None) for r in ref_rows if r["method"] == "exp1010_m3_physical_anchor_shadow"}
        key = lambda r: (r["world"], r["family"], r["material"], r["offset_label"], r["direction"])  # noqa: E731
    else:
        mat = {"known_shift18": "known_shift_18um", "common80_amp_unrelated": "static_common80_unrelated"}
        ref = {(int(r["world"]), r["family"], r["geometry"], r["noise_model"], mat[r["material"]], r["direction"], r["proposal_label"]): (r["verdict"], r["reason"], _f(r["error_estimate_um"]), r["x11_verdict"])
               for r in ref_rows if r["mode"] == "NX" and r["lattice_phase"] == "HALF_VOXEL"}
        key = lambda r: (r["world"], r["family"], r["geometry"], r["noise_model"], r["material"], r["direction"], r["proposal_label"])  # noqa: E731
    joined, mism = 0, []
    for r in rows:
        q = ref.get(key(r))
        if q is None:
            mism.append({"key": [str(x) for x in key(r)], "what": "no reference row"})
            continue
        joined += 1
        e = _f(r["error_estimate_um"])
        same_e = (q[2] is None and e is None) or (q[2] is not None and e is not None and abs(q[2] - e) <= 6e-5)
        if q[0] != r["exp1010_verdict"] or q[1] != r["exp1010_reason"] or not same_e or (q[3] is not None and q[3] != r["x11_verdict"]):
            mism.append({"key": [str(x) for x in key(r)], "reference": list(q), "here": [r["exp1010_verdict"], r["exp1010_reason"], e, r["x11_verdict"]]})
    return {"reference_file": REF[part].name, "rows_joined": joined, "rows_here": len(rows), "mismatches": len(mism), "first_mismatches": mism[:5]}


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("A", "B", "C"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="one unit of each part; writes n9_guard_design_smoke_* files; not a result")
    a = ap.parse_args()
    import gaal11_flat_lib as F

    parts = ("A", "B", "C") if a.smoke else (a.part,)
    assert parts[0] is not None, "--part or --smoke"
    status = 0
    for part in parts:
        fams = F.L.FAMILIES
        tasks = [(part, 1, fams[1])] if a.smoke else [(part, w, fam) for w in range(PART_SIZE[part]) for fam in fams]
        stem = f"n9_guard_design_{'smoke' if a.smoke else 'replay'}_part{part}"
        sw = G.Stopwatch()
        rows: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=min(a.workers, len(tasks))) as ex:
            futs = {ex.submit(_unit, t): t for t in tasks}
            for i, fu in enumerate(as_completed(futs), 1):
                try:
                    rows.extend(fu.result())
                    print(f"[{sw.s():8.1f}s] part {part} unit {i}/{len(tasks)} done {futs[fu][1:]}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    failed.append({"unit": [str(x) for x in futs[fu][1:]], "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                    print(f"[{sw.s():8.1f}s] part {part} unit {i}/{len(tasks)} FAILED {futs[fu][1:]} {type(exc).__name__}: {str(exc)[:300]}", flush=True)
        cols = (W.LATTICE_COLS if part == "C" else W.FLAT_COLS) + A.ARM_COLS
        rows.sort(key=lambda r: tuple(str(r.get(k)) for k in cols[:14]))
        csv_path = HERE / f"{stem}_rows.csv"
        csv_sha = A.write_rows_csv(csv_path, rows, cols)
        fa = faithfulness(part, rows)
        dec = [r for r in rows if r["exp1010_psdfb_verdict"] in A.DEC]
        summary = {
            "script": "n9_guard_design_replay", "part": part, "smoke": bool(a.smoke), "runtime": rt, "world_primitives": F.PROV,
            "status": "design data on worlds already seen; no fresh entropy; nothing here is a confirmation",
            "seed_policy": {"root": C.AUDIT_ROOT, "namespace": {"A": NS_DEV10, "B": NS_BLOCK_T, "C": NS_DEV03B}[part], "replay_of_existing_worlds": True, "reserved_validation_roots_spent": False},
            "module_sha256": A.module_digests({"gaal12_arm.py": HERE, "gaal12_worlds.py": HERE, "n9_guard_design_replay.py": HERE}),
            "n_rows": len(rows), "units": len(tasks), "units_failed_to_run": failed, "elapsed_s": sw.s(), "rows_csv": csv_path.name, "rows_csv_sha256": csv_sha,
            "frozen_stencil_reproduces_the_replayed_battery": fa,
            "rows_decided_by_exp1010": len(dec),
            "of_which_reduced_stencil_available": {f"drop{d}": sum(1 for r in dec if r[f"drop{d}_vec_diff_um"] is not None) for d in A.DROPS},
            "why_unavailable": {f"drop{d}": sorted({str(r[f"drop{d}_why_unavailable"]) for r in dec if r[f"drop{d}_why_unavailable"]}) for d in A.DROPS},
            "psd_fallback_rows": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0),
            "evaluator_exception_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"),
            "layers": W.layer_counts(rows, lambda r: (r["world"], r["family"])),
        }
        sha = G.write_json(HERE / f"{stem}_summary.json", summary)
        for k in ("part", "n_rows", "units", "elapsed_s", "frozen_stencil_reproduces_the_replayed_battery", "rows_decided_by_exp1010", "of_which_reduced_stencil_available", "why_unavailable",
                  "psd_fallback_rows", "evaluator_exception_rows", "units_failed_to_run"):
            print(k, summary[k])
        print(f"{stem}_summary.json sha256", sha)
        if failed or fa["mismatches"]:
            status = 3
    return status


if __name__ == "__main__":
    sys.exit(main())
