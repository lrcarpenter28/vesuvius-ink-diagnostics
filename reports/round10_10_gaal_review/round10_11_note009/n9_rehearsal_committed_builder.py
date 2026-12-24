"""Run B - rehearsal of the committed 24-parent x 8-cell paper design THROUGH THE COMMITTED SCENE BUILDER
(`0.00 CU`, dev root `1069700`, namespace `10697002`; Note 008 section 2.4 and Decision 13).

WHAT IS BUILT
The schedule is read from the committed `build_paper_only_validation_design_v1010()`; nothing is re-derived.
Every scene comes out of the committed builder, called the way the committed `_curved_parent_worker_1010` calls
it: one `materialize_continuous_parent_source` per parent, `_resample_continuous_parent_to_pitch` to the cell's
pitch, then `materialize_immutable_3d_scene` with the ring-fitted proposal (`force_zero_proposal = False`), the
parent's background translation, rotation and warp, the cell's jump, local rotation `7 deg x deform_sign`, local
shear `0.05 x deform_sign`, `fold_z_amp_um` = the cell's `fold_z_um`, voxel noise `0.40`, and
`sample_pitch_b_factor` passed straight in (so the tilted cells 2 and 3 get the `1.08` destination sampling that
`realize_scene_from_continuous_parent` would drop).  Cells 6 and 7 are built as `separated_dz2p50` with jumps of
`23` and `27 um` (Note 008 section 2.4, item 1).  The reverse direction is the committed
`_reverse_scene_same_acquisition`: same noisy volume, proposal fitted independently.

SEEDS
`spawn_role_rngs` of `round10_6_registration` defaults to root `1060000` and the builders do not forward a root.
In this process only, the module global is rebound to a wrapper that forces the root (`1069700`), refuses the two
reserved roots, and records every entropy tuple.  Separately every `numpy.random.SeedSequence` constructed while
a parent is built and evaluated is recorded.  Two statements are then checked and written to the summary:
world tuples (all that the builders draw) begin with the dev root; and no tuple, the evaluator's internal
operator streams included, contains `1060000`, `1070000` or `1080000` in any position.  (The evaluator's own
streams are keyed by committed operator constants such as `1068100` and the scene's surrogate seed, exactly as
in every earlier battery; they cannot begin with the dev root without an edit of `src/`.)

ARMS
Noise estimate: the committed one (`FROZEN`) and the consistent one (`NX`, frozen prototype).  Under each:
`exp1010` as committed; `x11` = cross-validated anchor + linear-bound abstention + the PSD fallback with its named
abstention; `x11g` = `x11` + the `1.00`-voxel total-displacement gate; `x12` = `x11g` + the frozen span guard.

SCORING (written before the namespace is drawn; realised truth only, never the intended class)
Truth is `truth["truth_type"]` of the observation the committed builder returns for that direction.
  R1   the design's stop rule: parents with any false signed decision under the committed rule;
  R1'  the same under Note 008 Decision 9: a parent fails with a SUPPORT of anything but a realised CORRECT
       proposal, or with a veto of a realised CORRECT proposal; vetoes without correspondence are tabulated;
  R2   retention floors of the design, planned observations in the denominator: SUPPORTs on realised CORRECT in
       the CORRECT core (cells 0 and 2) at least `0.25`; vetoes on realised WRONG in the WRONG core (cell 3) at
       least `0.25`;
  R3   R2 split by pitch;
  T    the intended -> realised contingency table per cell and direction; cells 6 and 7 are safety-only.
No threshold is chosen from these rows.  This is a rehearsal on a development root: nothing is validated.

    python -B -W error::RuntimeWarning n9_rehearsal_committed_builder.py --write-freeze
    python -B -W error::RuntimeWarning n9_rehearsal_committed_builder.py --selftest       (audit root, self-test namespace)
    python -B -W error::RuntimeWarning n9_rehearsal_committed_builder.py --parents 24 --workers 6
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import gaal12_pool as P  # noqa: E402

C, G = A.C, A.G
NS_REHEARSAL_COMMITTED = 10697002
ROOT_REHEARSAL = int(C.DEV_REHEARSAL_ROOT)
SELFTEST_PARENT_BASE = 900
FORBIDDEN_ANYWHERE = (1060000, 1070000, 1080000)
MODES = ("FROZEN", "NX")
GEOM_MAP = {"separated_dz2p50_indep_ring_boundary": "separated_dz2p50"}
FREEZE = HERE / "n9_rehearsal_design_freeze.json"
STEM = "n9_rehearsal_committed_builder"
MODULES = {"gaal12_arm.py": HERE, "gaal12_pool.py": HERE, "n9_rehearsal_committed_builder.py": HERE}
META_COLS = (
    "parent", "texture_family", "cell", "stratum", "design_geometry", "built_geometry", "sample_pitch_b_factor", "fold_z_um", "deform_sign",
    "intended_class", "jump_um", "direction", "realized_truth_type", "true_median_error_um", "true_p95_error_um", "n_truth_observable", "lost_truth_frac",
    "proposal_trans_u_um", "proposal_trans_v_um", "proposal_affine", "proposal_norm_um", "ring_zncc_a_to_b", "ring_shift_um_a_to_b", "volume_side_vx",
    "chart_lattice_distance_vx", "volume_sha256_16", "scene_entropy_tuple", "surrogate_seed",
)


def _lattice_distance(pitch: float, n_vol: int, half_um: float = 680.0) -> float:
    n_side = int(round(2.0 * half_um / pitch)) + 1
    u = np.linspace(-half_um, half_um, n_side)
    x_vx = 0.5 * (n_vol - 1) + u[np.abs(u) <= 95.0] / pitch
    return float(np.median(np.abs(x_vx - np.round(x_vx))))


def run_parent(args: tuple) -> dict[str, Any]:
    selftest, p_idx = args
    G.assert_governed_runtime()
    import vesuvius_lab.round10_6_registration as R6
    import vesuvius_lab.round10_8_registration as R8
    import vesuvius_lab.round10_10_registration as R10

    cv, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True)), "the committed builder needs the real verifier"
    root, ns = (int(C.AUDIT_ROOT), int(C.NS11_SELFTEST)) if selftest else (ROOT_REHEARSAL, NS_REHEARSAL_COMMITTED)
    src_idx = (SELFTEST_PARENT_BASE + p_idx) if selftest else p_idx
    A.refuse_reserved(root, ns, src_idx)

    world_tuples: list[tuple] = []
    all_ss: list[tuple] = []
    orig_spawn, orig_ss = R6.spawn_role_rngs, np.random.SeedSequence

    def _spawn_bound(experiment_ns: int, source_id: int, cell_id: int = 0, *, root_ns: Any = None) -> dict[str, Any]:
        assert root_ns in (None, root), f"a caller asked for root {root_ns}"
        A.refuse_reserved(experiment_ns, source_id, cell_id)
        out = orig_spawn(experiment_ns, source_id, cell_id, root_ns=root)
        assert int(out["entropy_tuple"][0]) == root
        world_tuples.append(tuple(int(x) for x in out["entropy_tuple"]))
        return out

    def _ss_recorder(entropy: Any = None, **kw: Any) -> Any:
        ent = tuple(int(x) for x in np.atleast_1d(np.asarray(entropy, dtype=object)).tolist()) if entropy is not None else ("OS_ENTROPY",)
        all_ss.append(ent)
        return orig_ss(entropy, **kw)

    R6.spawn_role_rngs = _spawn_bound
    np.random.SeedSequence = _ss_recorder  # type: ignore[misc,assignment]
    try:
        sched = R10.build_paper_only_validation_design_v1010()["parent_cell_schedule_24x8"][p_idx]
        family, n_null, spec = sched["texture_family"], R10.FROZEN_N_NULL_10_10, A.load_span_spec()
        parent = R6.materialize_continuous_parent_source(experiment_ns=ns, source_idx=src_idx, texture_family=family)
        resampled: dict[float, Any] = {}
        rows: list[dict[str, Any]] = []
        for cell in sched["cells"]:
            pitch = float(cell["pitch_um"])
            og = GEOM_MAP.get(cell["geometry"], cell["geometry"])
            is_u = cell["intended_class"] == "NO_CORRESPONDENCE"
            jump = 0.0 if is_u else float(cell["jump_um"])
            dsg = float(cell["deform_sign"])
            if pitch not in resampled:
                resampled[pitch] = R6._resample_continuous_parent_to_pitch(parent, pitch)
            ta_g, tu_g = resampled[pitch]
            sc = R6.materialize_immutable_3d_scene(
                scene_id=f"{parent.parent_source_id}_c{int(cell['cell']):02d}_{og}_{cell['intended_class']}",
                experiment_ns=ns, source_id=src_idx, cell_id=int(cell["cell"]),
                parent_source_id=parent.parent_source_id, regime=f"cparent_{og}", intended_variant=str(cell["intended_class"]),
                texture_family=parent.texture_family, overlap_geom=og, pitch_um=pitch, direction="A_to_B",
                target_shape="disk", target_radius_um=95.0, jump_um=jump, is_unrelated=is_u, is_pure_noise=False,
                noise_std=float(sched["noise_std"]), bg_rot_rad=parent.bg_rot_rad, bg_warp_amp_um=parent.bg_warp_amp_um,
                local_rot_rad=math.radians(7.0 * dsg), local_shear=0.05 * dsg,
                sample_pitch_b_factor=float(cell["sample_pitch_b_factor"]), fold_z_amp_um=float(cell["fold_z_um"]),
                fold_lat_amp_um=0.0, gap_frac=0.0, force_zero_proposal=False, pre_sampled_textures=(ta_g, tu_g),
                fixed_bg_params={"bg_trans": parent.bg_trans, "jump_dir": parent.jump_dir, "shape_ang": parent.shape_ang},
            )
            vol_c = sc.sig_vol + sc.noise_vol_1
            v_sha = hashlib.sha256(np.ascontiguousarray(vol_c).tobytes()).hexdigest()[:16]
            obs_ab = R6.observe_immutable_scene(sc, "common_noise_volume")
            obs_ba = R8._reverse_scene_same_acquisition(sc, vol_c, pitch)
            vs_c = R8.make_unified_dense_ray_sampler(vol_c, vol_c, pitch_um=pitch)
            n_vol = int(vol_c.shape[1])
            for d_lbl, obs in (("A_to_B", obs_ab), ("B_to_A", obs_ba)):
                prop, tgt, tr = obs["proposal"], obs["target_mask"], obs["truth"]
                sa0, sb0, _ = R8.reobserve_surfaces_with_unified_ray_d0(vs_c, obs["surface_src"], obs["surface_dst"])
                t_uv = np.asarray(prop.trans_um, dtype=np.float64)
                meta = {
                    "parent": p_idx, "texture_family": family, "cell": int(cell["cell"]), "stratum": cell["stratum"], "design_geometry": cell["geometry"], "built_geometry": og,
                    "sample_pitch_b_factor": float(cell["sample_pitch_b_factor"]), "fold_z_um": float(cell["fold_z_um"]), "deform_sign": dsg,
                    "intended_class": cell["intended_class"], "jump_um": None if is_u else jump, "direction": d_lbl,
                    "realized_truth_type": tr["truth_type"], "true_median_error_um": tr["true_median_error_um"], "true_p95_error_um": tr["true_p95_error_um"],
                    "n_truth_observable": tr["n_truth_observable"], "lost_truth_frac": tr["lost_truth_frac"],
                    "proposal_trans_u_um": round(float(t_uv[0]), 4), "proposal_trans_v_um": round(float(t_uv[1]), 4),
                    "proposal_affine": "|".join(f"{float(x):.6f}" for x in np.asarray(prop.affine_A, dtype=np.float64).ravel()),
                    "proposal_norm_um": round(float(np.linalg.norm(t_uv)), 4),
                    "ring_zncc_a_to_b": sc.reserved_ring_zncc, "ring_shift_um_a_to_b": sc.reserved_ring_shift_um, "volume_side_vx": n_vol,
                    "chart_lattice_distance_vx": round(_lattice_distance(pitch, n_vol), 5), "volume_sha256_16": v_sha,
                    "scene_entropy_tuple": "-".join(str(int(x)) for x in sc.entropy_tuple), "surrogate_seed": int(sc.surrogate_seed),
                }
                for mode in MODES:
                    arm = A.run_arm(vs_c, sa0, sb0, tgt, prop, mode=mode, surrogate_seed=int(sc.surrogate_seed), src_buffered_mask=obs["buffered_src_mask"],
                                    dst_buffered_mask=obs["buffered_dst_mask"], n_null=n_null, stencil_policy="x11g_decided", span_spec=spec)
                    rows.append({**meta, **arm})
    finally:
        R6.spawn_role_rngs = orig_spawn
        np.random.SeedSequence = orig_ss  # type: ignore[misc]
    lead = Counter(str(t[0]) for t in all_ss)
    bad_any = [t for t in all_ss if any(x in FORBIDDEN_ANYWHERE for x in t if isinstance(x, int))]
    assert all(t[0] == root for t in world_tuples), "a world tuple does not begin with the dev root"
    assert not bad_any, f"forbidden root inside a SeedSequence: {bad_any[:3]}"
    return {"parent": p_idx, "rows": rows, "world_tuples": sorted(set(world_tuples)), "seed_sequences_constructed": len(all_ss), "leading_elements": dict(lead),
            "parent_entropy_tuple": [int(x) for x in parent.entropy_tuple]}


def _false_new(v: str, tt: str) -> bool:
    """Note 008 Decision 9: SUPPORT of anything but a realised CORRECT proposal, or a veto of a realised CORRECT one."""
    return bool((v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt == "CORRECT"))


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    parents = sorted({r["parent"] for r in rows})
    out: dict[str, Any] = {"n_rows": len(rows), "n_parents": len(parents), "directed_observations": len({(r["parent"], r["cell"], r["direction"]) for r in rows})}
    one = [r for r in rows if r["noise_mode"] == MODES[0]]
    out["T_intended_to_realised"] = {
        f"cell{c}|{d}": dict(Counter(f"{r['intended_class']} -> {r['realized_truth_type']}" for r in one if r["cell"] == c and r["direction"] == d))
        for c in range(8) for d in ("A_to_B", "B_to_A")
    }
    out["true_median_error_um_by_cell"] = {
        f"cell{c}|{d}": (lambda v: None if not v else [round(min(v), 3), round(float(np.median(v)), 3), round(max(v), 3)])(
            [float(r["true_median_error_um"]) for r in one if r["cell"] == c and r["direction"] == d and r["true_median_error_um"] is not None])
        for c in range(8) for d in ("A_to_B", "B_to_A")
    }
    read: dict[str, Any] = {}
    for mode in MODES:
        sub = [r for r in rows if r["noise_mode"] == mode]
        for name, col in A.LAYERS:
            rcol = col.replace("_verdict", "_reason")
            tt = lambda r: str(r["realized_truth_type"])  # noqa: E731
            f_old = [r for r in sub if A.is_false_decision(str(r[col]), tt(r))]
            f_new = [r for r in sub if _false_new(str(r[col]), tt(r))]
            f_sup = [r for r in sub if A.is_false_support(str(r[col]), tt(r))]
            f_veto = [r for r in sub if r[col] == "CONTRADICT" and tt(r) == "CORRECT"]
            cc = [r for r in sub if r["cell"] in (0, 2)]
            wc = [r for r in sub if r["cell"] == 3]

            def _ret(sel: list[dict[str, Any]], want: str, truth: str) -> dict[str, Any]:
                k = sum(1 for r in sel if r[col] == want and tt(r) == truth)
                return {"planned_observations": len(sel), f"{want}_on_realised_{truth}": k, "fraction": None if not sel else round(k / len(sel), 4),
                        "meets_0p25_floor": None if not sel else bool(k / len(sel) >= 0.25), "realised_" + truth: sum(1 for r in sel if tt(r) == truth)}

            read[f"{mode}|{name}"] = {
                "signed_decisions": sum(1 for r in sub if r[col] in A.DEC), "SUPPORT": sum(1 for r in sub if r[col] == "SUPPORT"), "CONTRADICT": sum(1 for r in sub if r[col] == "CONTRADICT"),
                "R1_committed_rule": {"false_decision_rows": len(f_old), "parents_with_any": len({r["parent"] for r in f_old}), "zero_of_24_met": bool(not f_old)},
                "R1_prime_note008_decision9": {
                    "false_rows": len(f_new), "parents_with_any": len({r["parent"] for r in f_new}), "zero_met": bool(not f_new),
                    "false_support_rows": len(f_sup), "parents_with_a_false_support": len({r["parent"] for r in f_sup}),
                    "false_veto_of_realised_correct_rows": len(f_veto), "parents_with_a_false_veto": len({r["parent"] for r in f_veto}),
                    "vetoes_without_correspondence_rows_tabulated": sum(1 for r in sub if r[col] == "CONTRADICT" and tt(r) not in ("CORRECT", "WRONG")),
                },
                "R2_correct_core_cells_0_2": _ret(cc, "SUPPORT", "CORRECT"), "R2_wrong_core_cell_3": _ret(wc, "CONTRADICT", "WRONG"),
                "R3_by_pitch": {str(p): {"correct_core": _ret([r for r in cc if r["pitch_um"] == p], "SUPPORT", "CORRECT"), "wrong_core": _ret([r for r in wc if r["pitch_um"] == p], "CONTRADICT", "WRONG"),
                                         "signed_decisions_all_cells": sum(1 for r in sub if r["pitch_um"] == p and r[col] in A.DEC), "rows": sum(1 for r in sub if r["pitch_um"] == p)}
                                for p in (8.640, 9.362)},
                "by_cell": {f"cell{c}": {"rows": sum(1 for r in sub if r["cell"] == c), "verdicts": dict(Counter(str(r[col]) for r in sub if r["cell"] == c)),
                                         "top_reasons": [f"{k} x{v}" for k, v in Counter(str(r[rcol]) for r in sub if r["cell"] == c).most_common(3)]} for c in range(8)},
                "false_rows_listed": [{k: r[k] for k in ("parent", "cell", "pitch_um", "direction", "intended_class", "realized_truth_type", "true_median_error_um", col, rcol, "d_gate_um", "d_gate_vx")} for r in f_old][:60],
            }
    out["read_out"] = read
    out["exceptions"] = {"evaluator_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0),
                         "psd_fallback_rows": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0)}
    return out


def write_freeze() -> None:
    assert not FREEZE.exists(), "the design is already frozen"
    assert not (HERE / f"{STEM}_rows.csv").exists() and not (HERE / f"{STEM}_parts").exists(), "the rehearsal has already started"
    doc = {
        "what": "design freeze of Run B: the committed 24 x 8 paper design through the committed continuous-parent scene builder, dev root only",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed_policy": {"root": ROOT_REHEARSAL, "namespace": NS_REHEARSAL_COMMITTED, "world_tuples": "[root, namespace, parent, 999] for the parent and [root, namespace, parent, cell] for each scene",
                        "never_instantiated": list(A.RESERVED_ROOTS), "forbidden_in_any_position": list(FORBIDDEN_ANYWHERE), "namespace_drawn_before_this_freeze": False},
        "schedule_source": "vesuvius_lab.round10_10_registration.build_paper_only_validation_design_v1010()['parent_cell_schedule_24x8']",
        "builder_calls": "as in the committed _curved_parent_worker_1010: materialize_continuous_parent_source, _resample_continuous_parent_to_pitch, materialize_immutable_3d_scene (sample_pitch_b_factor passed in), observe_immutable_scene, _reverse_scene_same_acquisition",
        "my_readings_stated": {
            "local_deformation": "local_rot_rad = radians(7.0 x the cell's deform_sign), local_shear = 0.05 x deform_sign (zero on the unrelated cell 1), read from the schedule",
            "cells_6_7": "built as separated_dz2p50 with jump 23 and 27 um, per Note 008 section 2.4",
            "directions": "A_to_B from the scene; B_to_A from _reverse_scene_same_acquisition on the same noisy volume, as the committed worker does",
            "gate_statistic": "median over the anchor's landmarks of the norm of F_inverse(G(u)) - u, the committed anchor's own 'median_phys_total_shift_um'; Note 008's forward-map formula is reported beside it",
        },
        "modes": list(MODES), "layers": [n for n, _ in A.LAYERS], "stencil_policy": "x11g_decided",
        "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE) if A.SPAN_SPEC_FILE.exists() else None,
        "scoring": {"truth": "realised truth_type of the observation; never the intended class",
                    "R1": "parents with any false signed decision, committed rule", "R1_prime": "Note 008 Decision 9: false SUPPORT, or veto of a realised CORRECT proposal; vetoes without correspondence tabulated",
                    "R2": "SUPPORT on realised CORRECT over planned observations of cells 0 and 2 at least 0.25; veto on realised WRONG over planned observations of cell 3 at least 0.25",
                    "R3": "R2 by pitch", "T": "intended -> realised contingency per cell and direction", "cells_6_7": "safety-only, no yield floor"},
        "no_bar_of_mine": "this is a rehearsal; the read-out is the design's own rules and nothing is tuned on these rows",
        "predictions_written_before_the_draw": [
            "the 9.362 um charts sit half a voxel off the lattice in this builder, so with the committed noise estimate they give almost no decision; with the consistent estimate they do",
            "the ring-fitted proposal leaves the intended class of cells 6 and 7 (23 and 27 um, either side of the 25 um tolerance) split between realised CORRECT and WRONG",
        ],
        "module_sha256": A.module_digests({**MODULES, "gaal11_shadow_repairs.py": A.DEV_DIR, "gaal11_noise_repair.py": A.DEV_DIR, "gaal11_common.py": A.DEV_DIR}),
        "seen_before_freeze": "the simplified rehearsal dev06 (namespace 10697001, its own textures and direct proposals) and one self-test parent on the audit root; no scene of namespace 10697002",
    }
    print("freeze sha256", G.write_json(FREEZE, doc))


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--selftest", action="store_true", help="one parent (schedule index 1) on the audit root's self-test namespace; not a result")
    ap.add_argument("--write-freeze", action="store_true")
    a = ap.parse_args()
    if a.write_freeze:
        write_freeze()
        return 0
    if not a.selftest:
        assert FREEZE.exists(), "freeze the design first"
        assert A.SPAN_SPEC_FILE.exists(), "the span guard must be frozen first"
        fr = json_load(FREEZE)
        assert fr["span_guard_spec_sha256"] == G.sha256_file(A.SPAN_SPEC_FILE), "the guard changed after the freeze"
        assert all(fr["module_sha256"][k] == v for k, v in A.module_digests(MODULES).items()), "a module changed after the freeze"
        assert a.parents == 24, "the frozen design has 24 parents"
    _, prov = G.install_world_primitives()
    tasks = [(True, 1)] if a.selftest else [(False, p) for p in range(a.parents)]
    stem = f"{STEM}_selftest" if a.selftest else STEM
    stamp = {"battery": stem, "namespace": int(C.NS11_SELFTEST) if a.selftest else NS_REHEARSAL_COMMITTED, "modules": A.module_digests(MODULES),
             "spec": G.sha256_file(A.SPAN_SPEC_FILE) if A.SPAN_SPEC_FILE.exists() else None}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(run_parent, tasks, workers=a.workers, parts_dir=parts, key_fn=lambda t: f"p{t[1]:02d}", stamp=stamp, label="parent")
    rows: list[dict[str, Any]] = []
    tuples: list[list[int]] = []
    lead: Counter = Counter()
    n_ss = 0
    for k in sorted(res):
        rows.extend(res[k]["rows"])
        tuples.extend([list(x) for x in res[k]["world_tuples"]])
        lead.update(res[k]["leading_elements"])
        n_ss += int(res[k]["seed_sequences_constructed"])
    cols = META_COLS + A.ARM_COLS
    rows.sort(key=lambda r: (r["parent"], r["cell"], r["direction"], MODES.index(r["noise_mode"])))
    csv_sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, cols)
    root = int(C.AUDIT_ROOT) if a.selftest else ROOT_REHEARSAL
    summary = {
        "script": STEM, "is_selftest_not_the_frozen_run": bool(a.selftest), "runtime": rt, "world_primitives": prov,
        "design_freeze_sha256": None if a.selftest else G.sha256_file(FREEZE),
        "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE) if A.SPAN_SPEC_FILE.exists() else None,
        "seed_audit": {
            "root": root, "namespace": int(C.NS11_SELFTEST) if a.selftest else NS_REHEARSAL_COMMITTED,
            "world_tuples_n": len(tuples), "world_tuples_all_begin_with_root": bool(all(t[0] == root for t in tuples)), "world_tuples": sorted(tuples),
            "seed_sequences_constructed_in_all_workers": n_ss, "leading_element_counts": dict(sorted(lead.items())),
            "forbidden_values_found_in_any_position": 0, "forbidden_values": list(FORBIDDEN_ANYWHERE),
            "note": "leading elements other than the root are the evaluator's committed operator constants (keyed with the scene's surrogate seed)",
        },
        "module_sha256": stamp["modules"],
        "parents": len(tasks), "parents_failed_to_run": failed, "ledger": ledger, "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha,
        **(summarise(rows) if rows else {}),
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", summary)
    print("n_rows", len(rows), "parents", len(tasks), "ledger", ledger, "failed", failed)
    print("seed audit", {k: v for k, v in summary["seed_audit"].items() if k != "world_tuples"})
    if rows:
        for k, v in summary["T_intended_to_realised"].items():
            print("  T", k, v)
        for k, v in summary["read_out"].items():
            print(k, {kk: v[kk] for kk in ("signed_decisions", "SUPPORT", "CONTRADICT", "R1_committed_rule", "R1_prime_note008_decision9", "R2_correct_core_cells_0_2", "R2_wrong_core_cell_3")})
        print("exceptions", summary["exceptions"])
    print(f"{stem}_summary.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    return 2 if failed else 0


def json_load(path: Path) -> Any:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.exit(main())
