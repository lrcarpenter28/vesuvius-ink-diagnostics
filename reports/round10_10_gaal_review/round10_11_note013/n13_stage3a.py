"""Note 013, Stage 3a (`0.00 CU`, local CPU): a balanced 16-parent quarter fraction of Schedule B on the rehearsal root.

WHAT IS DRAWN.  Rehearsal root 1069700, namespace 10697005 (used by nothing before this script), 16 of the 64 parents
of Schedule B, every family block, every cell 0..19, both pitches: 15,680 directed observations.  Both reserved roots
are refused in every position.  No world of that namespace is built before `--part freeze` has written the design, the
bars and the predictions to a file; the worker refuses the namespace when the file is absent or its digest differs.

THE FRACTION.  The six nuisance factors of Schedule B are, in the builder's order, lattice position (A), fold sign (B),
local rotation sign (C), local shear sign (D), noise model (E) and faint corner (F).  Stage 3a takes the 16 parents on
which  A+B+C+E  and  A+B+D+F  are both even (levels counted 0/1): the quarter fraction with defining relation
I = ABCE = ABDF = CDEF, resolution IV (resolution V does not exist for six factors in 16 runs).  Every factor is at
each level in 8 parents, every pair of factors at each pair of levels in 4, every three factors form a full 2^3 twice,
and lattice position, noise model and faint corner together with any one of the three sign factors form a full 2^4.

THE ARM.  `evaluate_round10_11_candidate_x13c` as committed, with `n_null = 99`, `noise_mode = "NX"`,
`stencil_policy = "x11g_decided"`, the baseline column on the `FROZEN` noise estimate and the decoupled station-pair
line both switched on.  Every observation is BUILT outside the accelerator block with `texture_backend = "python"` and
EVALUATED inside `enable_round10_fast_hotpaths(backend = "auto")`, which must resolve to `rust` (asserted per unit).
The committed input-conditioned PSD routing (`v1011`) is part of that entry point and is never switched off.

    python -B -W error::RuntimeWarning n13_stage3a.py --part design
    python -B -W error::RuntimeWarning n13_stage3a.py --part selftest --workers 7   # replay of a seen world only
    python -B -W error::RuntimeWarning n13_stage3a.py --part freeze
    python -B -W error::RuntimeWarning n13_stage3a.py --part run --workers 7        # resumable, unit by unit
    python -B -W error::RuntimeWarning n13_stage3a.py --part analyse
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STEM = "n13_stage3a"
ROOT = 1069700                 # the rehearsal root
NS_STAGE3A = 10697005          # this stage; Stage 3b would draw the other 48 parents under the same namespace
NS_SEEN = 10697099             # the world Weaver's tests replay on every run: used by the self-test only
RESERVED = (1070000, 1080000)
F3, F4, F6, F5 = "F3_voronoi_cellular", "F4_bandpass_warped", "F6_low_snr_faint", "F5_periodic_ribbed"
FAMILIES = (F3, F4, F6, F5)
POSITIVE = (F3, F4, F6)
PITCHES = (8.640, 9.362)
CORR = "correlated_gaussian_sigma_0p6_vx"
WHITE = "white"
FACTORS = ("lattice_position", "fold_sign", "local_rotation_sign", "local_shear_sign", "noise_model", "faint_corner")
LETTERS = dict(zip(FACTORS, "ABCDEF"))
GENERATOR_WORDS = (("lattice_position", "fold_sign", "local_rotation_sign", "noise_model"), ("lattice_position", "fold_sign", "local_shear_sign", "faint_corner"))
PARENTS_BY_HAND = (0, 5, 10, 15, 19, 22, 25, 28, 35, 38, 41, 44, 48, 53, 58, 63)
ARM = {"n_null": 99, "noise_mode": "NX", "stencil_policy": "x11g_decided", "x13c_limit": 0.25, "gate_voxels": 1.00, "include_baseline_exp1010": True, "include_pair_line_shadow": True}
BACKEND = "auto"
MUST_RESOLVE_TO = "rust"
TEXTURE_BACKEND = "python"
SEEN_BLOCKS = {F4: tuple(c for c in range(20) if c not in (17, 18)), F5: (17,), F6: (18,)}
FLOORS = {"yield": 0.25, "correlated_subfloor": 0.15, "realisation": 0.60, "cell15_per_pitch": 0.20, "cell15_pooled": 0.25, "cell15_retention": 0.45, "shadow_recovery": 0.50}
BOOTSTRAP = {"resamples": 10000, "seed": 20261225, "unit": "parent, with replacement, all four family blocks and both pitches of a parent kept together"}
LAYERS = ("baseline_exp1010_verdict", "exp1010_psdfb_verdict", "x11_verdict", "x11g_verdict", "x13c_verdict", "x13c_oneratio_verdict")
DECIDED = ("SUPPORT", "CONTRADICT")


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha(p: Path) -> str:
    return sha(p.read_bytes())


def _default(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o).__name__}")


# ---------------------------------------------------------------------------------------------------------------------
# the fraction
# ---------------------------------------------------------------------------------------------------------------------
def bit(parent: int, factor: str) -> int:
    """Level (0 or 1) of a factor in a parent: the parent index is the position in `itertools.product` of the six factors."""
    return (int(parent) >> (5 - FACTORS.index(factor))) & 1


def fraction_parents() -> tuple[int, ...]:
    return tuple(p for p in range(64) if all(sum(bit(p, f) for f in w) % 2 == 0 for w in GENERATOR_WORDS))


def defining_words() -> list[str]:
    """The words of the defining relation: the generators and their product."""
    a, b = (frozenset(w) for w in GENERATOR_WORDS)
    return ["".join(sorted(LETTERS[f] for f in w)) for w in (a, b, a ^ b)]


def alias_sets() -> list[list[str]]:
    """Two-factor interactions that the fraction cannot tell apart (sets of size one are clear of other pairs)."""
    words = [frozenset(w) for w in defining_words()]
    seen: set[frozenset] = set()
    out: list[list[str]] = []
    for pair in itertools.combinations("ABCDEF", 2):
        fs = frozenset(pair)
        if fs in seen:
            continue
        grp = {fs} | {fs ^ w for w in words if len(fs ^ w) == 2}
        seen |= grp
        out.append(sorted("".join(sorted(g)) for g in grp))
    return out


def design_checks() -> dict[str, Any]:
    """Arithmetic only: no world is built and no random number is drawn."""
    from vesuvius_lab import round10_11_v2_builder as v2b

    sched = v2b.build_validation_schedule_v2_schedule_b()
    levels = {name: tuple(lv) for name, lv in v2b.NUISANCE_FACTORS_V2}
    par = fraction_parents()
    claims: list[dict[str, Any]] = []
    claims.append({"claim": "the builder's schedule has 64 parents, its six factors are in the order this script assumes, and the level of every factor in every parent is the bit of the parent index this script reads",
                   "ok": bool(len(sched) == 64 and tuple(n for n, _ in v2b.NUISANCE_FACTORS_V2) == FACTORS and all(int(r["parent_idx"]) == i and all(r[f] == levels[f][bit(i, f)] for f in FACTORS) for i, r in enumerate(sched)))})
    claims.append({"claim": "the fraction has 16 parents and is the list written by hand before the script was run", "ok": bool(par == PARENTS_BY_HAND), "parents": list(par)})
    one = {f: Counter(bit(p, f) for p in par) for f in FACTORS}
    two = {f"{a}|{b}": Counter((bit(p, a), bit(p, b)) for p in par) for a, b in itertools.combinations(FACTORS, 2)}
    three = {f"{a}|{b}|{c}": Counter((bit(p, a), bit(p, b), bit(p, c)) for p in par) for a, b, c in itertools.combinations(FACTORS, 3)}
    claims.append({"claim": "every factor is at each level in 8 parents; every pair of factors is at each of its four level pairs in 4 parents; every three factors are at each of their eight level triples in 2 parents",
                   "ok": bool(all(sorted(c.values()) == [8, 8] for c in one.values()) and all(sorted(c.values()) == [4] * 4 for c in two.values()) and all(sorted(c.values()) == [2] * 8 for c in three.values()))})
    full4 = {x: len({(bit(p, "lattice_position"), bit(p, "noise_model"), bit(p, "faint_corner"), bit(p, x)) for p in par}) for x in ("fold_sign", "local_rotation_sign", "local_shear_sign")}
    claims.append({"claim": "lattice position, noise model and faint corner with any one of the three sign factors form a full 2^4 (16 distinct level combinations in 16 parents)", "ok": bool(all(v == 16 for v in full4.values())), "distinct": full4})
    words = defining_words()
    claims.append({"claim": "the defining relation is I = ABCE = ABDF = CDEF: three words of length four, none shorter, so the fraction has resolution IV and no main effect is aliased with a two-factor interaction",
                   "ok": bool(sorted(words) == ["ABCE", "ABDF", "CDEF"]), "words": words})
    prod_zero = {w: sum(int(np.prod([1 - 2 * bit(p, f) for f in FACTORS if LETTERS[f] in w])) for p in par) for w in words}
    claims.append({"claim": "on the 16 parents the product of the four factor columns of every defining word is +1 in every parent (the fraction is the principal one, holding parent 0)", "ok": bool(all(v == 16 for v in prod_zero.values())), "sums": prod_zero})
    cosets = Counter((sum(bit(p, f) for f in GENERATOR_WORDS[0]) % 2, sum(bit(p, f) for f in GENERATOR_WORDS[1]) % 2) for p in range(64))
    claims.append({"claim": "the other 48 parents are the three other cosets of the same relation, 16 parents each (what Stage 3b would draw)", "ok": bool(sorted(cosets.values()) == [16] * 4)})
    fam_cells = {fam: [int(c["cell"]) for c in v2b.cells_for_family_v2(fam)] for fam in FAMILIES}
    per_block = {fam: sum(int(c["obs_per_pitch"]) for c in v2b.cells_for_family_v2(fam)) for fam in FAMILIES}
    claims.append({"claim": "one parent holds 980 directed observations over four family blocks and two pitches; 16 parents hold 15,680; every cell 0..19 is in at least one family block",
                   "ok": bool(2 * sum(per_block.values()) == 980 and sorted(set().union(*fam_cells.values())) == list(range(20))), "observations_per_family_block_and_pitch": per_block})
    # seed tuples of the stage: distinct, under the rehearsal root and this namespace, no reserved value anywhere
    tuples = set()
    for p in par:
        for fam in FAMILIES:
            fi = int(v2b.FAMILY_INDEX_V2[fam])
            tuples.add((ROOT, NS_STAGE3A, p, 9000 + fi))
            for c in fam_cells[fam]:
                for pi in range(2):
                    tuples.add((ROOT, NS_STAGE3A, p, 1000 * fi + 10 * c + pi))
    claims.append({"claim": "the stage's entropy tuples are distinct (16 x (4 + 148) = 2,432), all under root 1069700 and namespace 10697005, and no reserved value is in any position",
                   "ok": bool(len(tuples) == 16 * (4 + 148) and all(t[0] == ROOT and t[1] == NS_STAGE3A and not (set(t) & set(RESERVED)) for t in tuples)), "tuples": len(tuples)})
    return {"parents": list(par), "factor_levels": {f: list(levels[f]) for f in FACTORS}, "parent_levels": {str(p): {f: sched[p][f] for f in FACTORS} for p in par}, "defining_words": words, "alias_sets_of_two_factor_interactions": alias_sets(),
            "cells_by_family_block": fam_cells, "observations_per_family_block_and_pitch": per_block, "claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims))}


def design_block() -> dict[str, Any]:
    """What may not change between the freeze and the run.  Its digest is what the worker compares."""
    return {"root": ROOT, "namespace": NS_STAGE3A, "parents": list(fraction_parents()), "generator_words": [list(w) for w in GENERATOR_WORDS], "families": list(FAMILIES), "pitches_um": list(PITCHES),
            "cells": "every cell of `cells_for_family_v2(family)`, every observation the builder returns", "arm_entry_point": "vesuvius_lab.round10_11_candidate_arm.evaluate_round10_11_candidate_x13c", "arm_arguments": ARM,
            "backend": BACKEND, "backend_must_resolve_to": MUST_RESOLVE_TO, "psd_routing": "the committed input-conditioned v1011 routing inside the entry point, never switched off",
            "worlds_are_built": f"outside the accelerator block, texture_backend={TEXTURE_BACKEND!r}", "observations_are_evaluated": "inside `enable_round10_fast_hotpaths(backend='auto')`, one observation at a time",
            "unit_of_work": "one (parent, family, pitch) block: 128 units", "floors": FLOORS, "bootstrap": BOOTSTRAP,
            "scorer": "vesuvius_lab.round10_11_v2_builder.score_v2_schedule_stop_rules on typed rows, default columns",
            "if_a_slot_fails_to_build": "recorded with the exception text; its planned observations count as not realised in this script's own realisation table; the stage is then not clean",
            "if_an_evaluation_raises": "recorded with the exception text, the row carries no verdict; the stage is then not clean"}


def design_digest() -> str:
    return sha(json.dumps(design_block(), sort_keys=True).encode("utf-8"))


def module_digests() -> dict[str, str]:
    import importlib.util

    src = REPO / "src" / "vesuvius_lab"
    out = {n: file_sha(src / n) for n in ("round10_11_v2_builder.py", "round10_11_candidate_arm.py", "round10_registration_accel.py", "round10_10_registration.py", "round10_8_registration.py", "round10_6_registration.py",
                                          "round10_5_registration.py")}
    spec = importlib.util.find_spec("vesuvius_fast")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            for f in sorted(Path(loc).glob("*.pyd")):
                out["accelerator_binary:" + f.name] = file_sha(f)
    return out


def freeze_path() -> Path:
    return HERE / f"{STEM}_design_freeze.json"


def assert_allowed(root: int, ns: int, parent: int, family: str, pitch: float, cells: Optional[Sequence[int]], obs_slice: Optional[Sequence[int]], freeze_digest: Optional[str]) -> None:
    """The only worlds this script may build: the seen smoke world (replay), and the frozen stage."""
    if set((int(root), int(ns), int(parent))) & set(RESERVED):
        raise RuntimeError("a reserved validation root is never instantiated on dev")
    if (int(root), int(ns)) == (ROOT, NS_SEEN):
        if not (int(parent) == 0 and abs(float(pitch) - 8.640) < 1e-9 and family in SEEN_BLOCKS and cells is not None and set(int(c) for c in cells) <= set(SEEN_BLOCKS[family])):
            raise RuntimeError("under the tests' namespace only the slots the tests replay may be built")
        return
    if (int(root), int(ns)) == (ROOT, NS_STAGE3A):
        fp = freeze_path()
        if not fp.exists():
            raise RuntimeError("no world of the stage is built before the design freeze is written")
        dig = json.loads(fp.read_text(encoding="utf-8"))["design_digest"]
        if not (dig == design_digest() == freeze_digest):
            raise RuntimeError("the design differs from the frozen design")
        if int(parent) not in fraction_parents() or family not in FAMILIES or not any(abs(float(pitch) - p) < 1e-9 for p in PITCHES) or cells is not None or obs_slice is not None:
            raise RuntimeError("not a unit of the frozen stage")
        return
    raise RuntimeError(f"root {root} and namespace {ns} are not ones this script may build")


# ---------------------------------------------------------------------------------------------------------------------
# the worker
# ---------------------------------------------------------------------------------------------------------------------
def _obs_digest(o: Any) -> str:
    h = hashlib.sha256()
    h.update(str(o.volume_sha256_16).encode("ascii"))
    for a in (o.proposal.affine_A, o.proposal.trans_um, o.proposal.v_fit_ids):
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    for a in (o.target_mask, o.buffered_src_mask, o.buffered_dst_mask):
        h.update(np.packbits(np.asarray(a, dtype=bool)).tobytes())
    for sf in (o.surface_src_d0, o.surface_dst_d0):
        h.update(np.ascontiguousarray(np.asarray(sf.intensities, dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]


def unit(task: tuple) -> dict[str, Any]:
    """Build and evaluate one block.  `task = (root, ns, parent, family, pitch, cells or None, obs_slice or None, freeze_digest)`."""
    root, ns, parent, family, pitch, cells, obs_slice, freeze_digest = task
    import gaal_probe_common as G
    from vesuvius_lab import round10_11_candidate_arm as CA
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    G.assert_governed_runtime()
    assert_allowed(root, ns, parent, family, pitch, cells, obs_slice, freeze_digest)
    prow = v2b.build_validation_schedule_v2_schedule_b()[int(parent)]
    assert int(prow["parent_idx"]) == int(parent)
    cell_ids = [int(c["cell"]) for c in v2b.cells_for_family_v2(family)] if cells is None else [int(c) for c in cells]
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    resolved_all: set[str] = set()
    shared_keys: set[str] = set()
    t_unit = time.perf_counter()
    sec_build = sec_eval = 0.0
    for cell in cell_ids:
        planned = int(v2b.CELL_BY_ID_V2[cell]["obs_per_pitch"])
        t0 = time.perf_counter()
        try:
            obs = v2b.materialize_v2_cell_observations(prow, family, cell, float(pitch), root_ns=int(root), experiment_ns=int(ns), texture_backend=TEXTURE_BACKEND)  # outside the accelerator block
        except Exception as exc:  # noqa: BLE001  (recorded and reported; never hidden)
            failures.append({"stage": "build", "parent_idx": int(parent), "family": family, "cell": cell, "pitch_um": float(pitch), "planned_observations": planned, "error": f"{type(exc).__name__}: {str(exc)[:500]}"})
            continue
        t_build = time.perf_counter() - t0
        sec_build += t_build
        if len(obs) != planned:
            failures.append({"stage": "count", "parent_idx": int(parent), "family": family, "cell": cell, "pitch_um": float(pitch), "planned_observations": planned, "error": f"the builder returned {len(obs)} observations"})
        sel = list(range(len(obs))) if obs_slice is None else list(range(*slice(*obs_slice).indices(len(obs))))
        with accel.enable_round10_fast_hotpaths(backend=BACKEND) as resolved:
            resolved_all.add(str(resolved))
            for j in sel:
                o = obs[j]
                tup = [int(x) for x in o.entropy_tuple]
                assert tup[0] == int(root) and tup[1] == int(ns) and tup[2] == int(parent) and not (set(tup) & set(RESERVED))
                amat = np.asarray(o.proposal.affine_A, dtype=np.float64)
                tr = np.asarray(o.proposal.trans_um, dtype=np.float64)
                row: dict[str, Any] = {
                    "root": int(root), "namespace": int(ns), "parent_idx": int(o.parent_idx), "family": str(o.family), "cell": int(o.cell), "stratum": str(o.stratum), "pitch_um": float(o.pitch_um),
                    "lattice_position": str(o.lattice_position), "fold_sign": int(prow["fold_sign"]), "local_rotation_sign": int(prow["local_rotation_sign"]), "local_shear_sign": int(prow["local_shear_sign"]),
                    "noise_model": str(o.noise_model), "faint_corner": str(o.faint_corner), "geometry": str(o.geometry), "sample_pitch_b_factor": float(o.sample_pitch_b_factor), "fold_z_amp_um": float(o.fold_z_amp_um),
                    "direction": str(o.direction), "obs_index_in_slot": int(j), "subcase_label": str(o.subcase_label), "intended_class": str(o.intended_class), "realized_truth_class": str(o.realized_truth_class),
                    "true_median_error_um": None if o.true_median_error_um is None else float(o.true_median_error_um), "is_true_proposal": bool(o.is_true_proposal),
                    "slope_um_per_vx": None if o.slope_um_per_vx is None else float(o.slope_um_per_vx), "tilt_direction": None if o.tilt_direction is None else str(o.tilt_direction),
                    "common_variance_share": None if o.common_variance_share is None else float(o.common_variance_share), "entropy_tuple": tup, "surrogate_seed": int(o.surrogate_seed), "volume_sha256_16": str(o.volume_sha256_16),
                    "obs_digest": _obs_digest(o), "prop_trans_u_um": float(tr[0]), "prop_trans_v_um": float(tr[1]), "prop_a00": float(amat[0, 0]), "prop_a01": float(amat[0, 1]), "prop_a10": float(amat[1, 0]), "prop_a11": float(amat[1, 1]),
                    "prop_n_fit_voxels": int(np.asarray(o.proposal.v_fit_ids).size), "n_target_px": int(np.count_nonzero(o.target_mask)), "n_src_buffered_px": int(np.count_nonzero(o.buffered_src_mask)),
                    "n_dst_buffered_px": int(np.count_nonzero(o.buffered_dst_mask)), "seconds_build_slot": round(t_build, 3),
                }
                t1 = time.perf_counter()
                try:
                    res = CA.evaluate_round10_11_candidate_x13c(o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal, surrogate_seed=int(o.surrogate_seed),
                                                              src_buffered_mask=o.buffered_src_mask, dst_buffered_mask=o.buffered_dst_mask, **ARM)
                    raised = None
                except Exception as exc:  # noqa: BLE001  (recorded and reported; never hidden)
                    res, raised = {}, f"{type(exc).__name__}: {str(exc)[:500]}"
                dt = time.perf_counter() - t1
                sec_eval += dt
                # a key the arm returns and this script also writes (the pitch): the script's value stays, the arm's is kept beside it when it differs
                for k in sorted(set(res) & set(row)):
                    a_val = res.pop(k)
                    same = (a_val == row[k]) or (isinstance(a_val, (int, float)) and isinstance(row[k], (int, float)) and abs(float(a_val) - float(row[k])) < 1e-9)
                    shared_keys.add(k)
                    if not same:
                        row[f"arm_{k}"] = a_val
                row.update(res)
                row["evaluation_raised"] = raised
                row["seconds_evaluation"] = round(dt, 3)
                row["resolved_backend"] = str(resolved)
                rows.append(row)
        del obs
    return {"rows": rows, "failures": failures, "resolved_backend": sorted(resolved_all), "keys_the_arm_also_returns": sorted(shared_keys), "seconds_build": round(sec_build, 2), "seconds_evaluation": round(sec_eval, 2), "seconds_unit": round(time.perf_counter() - t_unit, 2)}


def key_of(task: tuple) -> str:
    root, ns, parent, family, pitch, cells, obs_slice, _ = task
    k = f"{ns}_p{int(parent):02d}_{family.split('_')[0]}_{str(pitch).replace('.', 'p')}"
    if cells is not None:
        k += "_c" + "-".join(str(c) for c in cells)
    if obs_slice is not None:
        k += "_o" + "-".join(str(x) for x in obs_slice)
    return k


# ---------------------------------------------------------------------------------------------------------------------
# the row table: written once, read back with its types
# ---------------------------------------------------------------------------------------------------------------------
def _tag(values: Sequence[Any]) -> str:
    kinds = {type(v) for v in values if v is not None}
    if not kinds:
        return "str"
    if kinds <= {bool}:
        return "bool"
    if kinds <= {int}:
        return "int"
    if kinds <= {int, float}:
        return "float"
    if kinds <= {str} and all(v != "" for v in values if v is not None):
        return "str"
    return "json"


def write_table(rows: list[dict[str, Any]], path: Path, schema_path: Path) -> dict[str, str]:
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    schema = {c: _tag([r.get(c) for r in rows]) for c in cols}
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            out = []
            for c in cols:
                v = r.get(c)
                if v is None:
                    out.append("")
                elif schema[c] == "json":
                    out.append(json.dumps(v, sort_keys=True, default=_default))
                elif schema[c] == "float":
                    out.append(repr(float(v)))
                else:
                    out.append(v)
            w.writerow(out)
    schema_path.write_text(json.dumps({"what": "the type of every column of the row table; an empty field is None", "columns": schema}, indent=1) + "\n", encoding="utf-8")
    back = read_table(path, schema_path)
    assert len(back) == len(rows)
    for a, b in zip(rows, back):
        for c in cols:
            x, y = a.get(c), b[c]
            if schema[c] == "json" and x is not None:
                x = json.loads(json.dumps(x, sort_keys=True, default=_default))
            same = (x == y) or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
            assert same, f"the table does not read back as written: column {c}: {x!r} against {y!r}"
    return schema


def read_table(path: Path, schema_path: Path) -> list[dict[str, Any]]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))["columns"]
    conv = {"bool": lambda s: {"True": True, "False": False}[s], "int": int, "float": float, "str": str, "json": json.loads}
    out = []
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.append({c: (None if r[c] == "" else conv[schema[c]](r[c])) for c in schema})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the reading
# ---------------------------------------------------------------------------------------------------------------------
def is_false(verdict: Any, truth: str) -> bool:
    """A SUPPORT of anything but a CORRECT proposal, or a veto of a CORRECT one (Decision 9; a veto without correspondence is tabulated, not false)."""
    return (verdict == "SUPPORT" and truth != "CORRECT") or (verdict == "CONTRADICT" and truth == "CORRECT")


def fr(k: int, n: int) -> list[Any]:
    return [int(k), int(n), None if n == 0 else round(k / n, 4)]


def at_least(k: int, n: int, floor: float) -> bool:
    """k / n >= floor without rounding the fraction first (the floors are multiples of 0.05)."""
    return bool(n > 0 and 20 * k >= round(20 * floor) * n)


def near(a: Any, b: float) -> bool:
    return a is not None and abs(float(a) - b) < 1e-6


def s2_counts(rows: Sequence[dict[str, Any]], col: str, pitch: float, *, noise: Optional[str] = None, families: Sequence[str] = POSITIVE, cells_support: Sequence[int] = (0, 2)) -> dict[str, list[Any]]:
    sub = [r for r in rows if r["family"] in families and near(r["pitch_um"], pitch) and (noise is None or r["noise_model"] == noise)]
    c02 = [r for r in sub if r["cell"] in cells_support and r["realized_truth_class"] == "CORRECT"]
    c3 = [r for r in sub if r["cell"] == 3 and r["realized_truth_class"] == "WRONG"]
    return {"support": fr(sum(1 for r in c02 if r[col] == "SUPPORT"), len(c02)), "veto": fr(sum(1 for r in c3 if r[col] == "CONTRADICT"), len(c3))}


def own_stop_rules(rows: Sequence[dict[str, Any]], col: str = "x13c_verdict") -> dict[str, Any]:
    """The stop rules of Note 012 computed again, without the scorer and without rounding before a comparison."""
    false_rows = [r for r in rows if is_false(r[col], r["realized_truth_class"])]
    s1 = {"false_decision_rows": len(false_rows), "parents_with_a_false_decision": sorted({r["parent_idx"] for r in false_rows}), "met": len(false_rows) == 0}
    s2: dict[str, Any] = {}
    prim = sub = True
    for p in PITCHES:
        a, c = s2_counts(rows, col, p), s2_counts(rows, col, p, noise=CORR)
        s2[str(p)] = {"cells0and2_support": a["support"], "cell3_veto": a["veto"], "correlated_cells0and2_support": c["support"], "correlated_cell3_veto": c["veto"]}
        prim = prim and at_least(a["support"][0], a["support"][1], FLOORS["yield"]) and at_least(a["veto"][0], a["veto"][1], FLOORS["yield"])
        for x in (c["support"], c["veto"]):
            if x[1] > 0 and not at_least(x[0], x[1], FLOORS["correlated_subfloor"]):
                sub = False
    s2b: dict[str, Any] = {}
    s2b_met = True
    for cell, want in ((0, "CORRECT"), (2, "CORRECT"), (3, "WRONG")):
        for p in PITCHES:
            g = [r for r in rows if r["family"] in POSITIVE and r["cell"] == cell and near(r["pitch_um"], p)]
            k = sum(1 for r in g if r["realized_truth_class"] == want)
            s2b[f"cell{cell}|pitch_{p}"] = fr(k, len(g))
            if g and not at_least(k, len(g), FLOORS["realisation"]):
                s2b_met = False
    c15 = [r for r in rows if r["family"] in POSITIVE and r["cell"] == 15 and r["is_true_proposal"] is True and r["realized_truth_class"] == "CORRECT"]
    by_p = {}
    pitch_ok = True
    for p in PITCHES:
        g = [r for r in c15 if near(r["pitch_um"], p)]
        k = sum(1 for r in g if r[col] == "SUPPORT")
        by_p[str(p)] = fr(k, len(g))
        if g and not at_least(k, len(g), FLOORS["cell15_per_pitch"]):
            pitch_ok = False
    k_pool = sum(1 for r in c15 if r[col] == "SUPPORT")
    k_ref = sum(1 for r in c15 if r["exp1010_psdfb_verdict"] == "SUPPORT")
    k_both = sum(1 for r in c15 if r[col] == "SUPPORT" and r["exp1010_psdfb_verdict"] == "SUPPORT")
    clause_abs = bool(pitch_ok and at_least(k_pool, len(c15), FLOORS["cell15_pooled"]))
    clause_ret = bool(k_ref > 0 and 20 * k_pool >= round(20 * FLOORS["cell15_retention"]) * k_ref)
    s2c = {"rows": len(c15), "by_pitch_support": by_p, "pooled_support": fr(k_pool, len(c15)), "reference_supports": k_ref, "retention_as_a_ratio_of_counts": None if k_ref == 0 else round(k_pool / k_ref, 4),
           "retention_row_matched": fr(k_both, k_ref), "clause_absolute_met": clause_abs, "clause_retention_met": clause_ret, "met": bool((not c15) or clause_abs or clause_ret)}
    return {"S1": s1, "S2": {"by_pitch": s2, "primary_met": bool(prim), "correlated_subfloor_met": bool(sub), "met": bool(prim and sub)}, "S2b": {"by_cell_and_pitch": s2b, "met": bool(s2b_met)}, "S2c": s2c,
            "all_met": bool(s1["met"] and prim and sub and s2b_met and s2c["met"])}


def agrees_with_scorer(own: dict[str, Any], sc: dict[str, Any]) -> dict[str, Any]:
    diffs: list[str] = []
    if own["S1"]["false_decision_rows"] != sc["S1_safety"]["false_decision_rows"] or own["S1"]["parents_with_a_false_decision"] != sc["S1_safety"]["false_parent_ids"] or own["S1"]["met"] != sc["S1_safety"]["met"]:
        diffs.append("S1")
    for p in PITCHES:
        if own["S2"]["by_pitch"][str(p)] != sc["S2_yield"]["by_pitch"][str(p)]:
            diffs.append(f"S2 counts at {p}")
    for k in ("primary_met", "correlated_subfloor_met", "met"):
        if own["S2"][k] != sc["S2_yield"][k]:
            diffs.append(f"S2 {k}")
    if own["S2b"]["by_cell_and_pitch"] != sc["S2b_realisation"]["by_cell_and_pitch"] or own["S2b"]["met"] != sc["S2b_realisation"]["met"]:
        diffs.append("S2b")
    c = sc["S2c_cell_15"]
    if (own["S2c"]["rows"], own["S2c"]["by_pitch_support"], own["S2c"]["pooled_support"], own["S2c"]["reference_supports"], own["S2c"]["clause_absolute_met"], own["S2c"]["clause_retention_met"], own["S2c"]["met"]) != \
            (c["rows_true_proposal_realized_correct"], c["by_pitch_support"], c["pooled_support"], c["reference_nx_exp1010_supports"], c["clause_absolute_met"], c["clause_retention_met"], c["met"]):
        diffs.append("S2c")
    if own["all_met"] != sc["all_stop_rules_met"]:
        diffs.append("all")
    return {"ok": not diffs, "differences": diffs}


def bootstrap(rows: Sequence[dict[str, Any]], col: str = "x13c_verdict") -> dict[str, Any]:
    """How firmly 16 parents hold each yield figure: parents resampled with replacement (a description, not a bar)."""
    parents = sorted({r["parent_idx"] for r in rows})
    idx = {p: i for i, p in enumerate(parents)}
    names: list[str] = []
    num: list[np.ndarray] = []
    den: list[np.ndarray] = []

    def add(name: str, sel: Sequence[dict[str, Any]], hit: Any) -> None:
        n_, d_ = np.zeros(len(parents)), np.zeros(len(parents))
        for r in sel:
            d_[idx[r["parent_idx"]]] += 1
            if hit(r):
                n_[idx[r["parent_idx"]]] += 1
        names.append(name)
        num.append(n_)
        den.append(d_)

    pos = [r for r in rows if r["family"] in POSITIVE]
    for p in PITCHES:
        pp = [r for r in pos if near(r["pitch_um"], p)]
        c02 = [r for r in pp if r["cell"] in (0, 2) and r["realized_truth_class"] == "CORRECT"]
        c3 = [r for r in pp if r["cell"] == 3 and r["realized_truth_class"] == "WRONG"]
        add(f"support|{p}", c02, lambda r: r[col] == "SUPPORT")
        add(f"veto|{p}", c3, lambda r: r[col] == "CONTRADICT")
        add(f"corr_support|{p}", [r for r in c02 if r["noise_model"] == CORR], lambda r: r[col] == "SUPPORT")
        add(f"corr_veto|{p}", [r for r in c3 if r["noise_model"] == CORR], lambda r: r[col] == "CONTRADICT")
        c15 = [r for r in pp if r["cell"] == 15 and r["is_true_proposal"] is True and r["realized_truth_class"] == "CORRECT"]
        add(f"cell15_support|{p}", c15, lambda r: r[col] == "SUPPORT")
    c15a = [r for r in pos if r["cell"] == 15 and r["is_true_proposal"] is True and r["realized_truth_class"] == "CORRECT"]
    add("cell15_support|pooled", c15a, lambda r: r[col] == "SUPPORT")
    add("cell15_reference|pooled", c15a, lambda r: r["exp1010_psdfb_verdict"] == "SUPPORT")
    N, D = np.stack(num), np.stack(den)
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    draw = rng.integers(0, len(parents), size=(BOOTSTRAP["resamples"], len(parents)))
    w = np.zeros((BOOTSTRAP["resamples"], len(parents)))
    np.add.at(w, (np.repeat(np.arange(BOOTSTRAP["resamples"]), len(parents)), draw.ravel()), 1.0)
    num_b, den_b = w @ N.T, w @ D.T
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(den_b > 0, num_b / np.where(den_b > 0, den_b, 1.0), np.nan)
    col_of = {n: i for i, n in enumerate(names)}
    out: dict[str, Any] = {"resamples": BOOTSTRAP["resamples"], "parents": len(parents), "interval_95_by_figure": {}}
    for n in names:
        if n == "cell15_reference|pooled":
            continue
        v = f[:, col_of[n]]
        ok = np.isfinite(v)
        out["interval_95_by_figure"][n] = None if not ok.any() else [round(float(np.percentile(v[ok], 2.5)), 4), round(float(np.percentile(v[ok], 97.5)), 4)]

    def clears(name: str, floor: float, empty_passes: bool) -> np.ndarray:
        v = f[:, col_of[name]]
        return np.where(np.isfinite(v), v >= floor - 1e-12, empty_passes)

    prim = np.ones(BOOTSTRAP["resamples"], dtype=bool)
    subf = np.ones(BOOTSTRAP["resamples"], dtype=bool)
    c15p = np.ones(BOOTSTRAP["resamples"], dtype=bool)
    for p in PITCHES:
        prim &= clears(f"support|{p}", FLOORS["yield"], False) & clears(f"veto|{p}", FLOORS["yield"], False)
        subf &= clears(f"corr_support|{p}", FLOORS["correlated_subfloor"], True) & clears(f"corr_veto|{p}", FLOORS["correlated_subfloor"], True)
        c15p &= clears(f"cell15_support|{p}", FLOORS["cell15_per_pitch"], True)
    clause_abs = c15p & clears("cell15_support|pooled", FLOORS["cell15_pooled"], False)
    ref = num_b[:, col_of["cell15_reference|pooled"]]
    k15 = num_b[:, col_of["cell15_support|pooled"]]
    clause_ret = (ref > 0) & (k15 >= FLOORS["cell15_retention"] * ref - 1e-12)
    out["share_of_resamples_in_which"] = {"the_primary_yield_floor_clears_at_both_pitches": round(float(prim.mean()), 4), "the_correlated_subfloor_clears_at_both_pitches": round(float(subf.mean()), 4),
                                          "S2_is_met": round(float((prim & subf).mean()), 4), "the_cell_15_absolute_clause_is_met": round(float(clause_abs.mean()), 4), "the_cell_15_retention_clause_is_met": round(float(clause_ret.mean()), 4),
                                          "S2c_is_met": round(float((clause_abs | clause_ret).mean()), 4)}
    for p in PITCHES:
        out["share_of_resamples_in_which"][f"support_clears_0.25_at_{p}"] = round(float(clears(f"support|{p}", FLOORS["yield"], False).mean()), 4)
        out["share_of_resamples_in_which"][f"veto_clears_0.25_at_{p}"] = round(float(clears(f"veto|{p}", FLOORS["yield"], False).mean()), 4)
        out["share_of_resamples_in_which"][f"correlated_support_clears_0.15_at_{p}"] = round(float(clears(f"corr_support|{p}", FLOORS["correlated_subfloor"], True).mean()), 4)
        out["share_of_resamples_in_which"][f"correlated_veto_clears_0.15_at_{p}"] = round(float(clears(f"corr_veto|{p}", FLOORS["correlated_subfloor"], True).mean()), 4)
    return out


def quantiles(v: Sequence[float]) -> Optional[list[float]]:
    a = np.asarray([x for x in v if x is not None], dtype=np.float64)
    return None if a.size == 0 else [round(float(q), 3) for q in np.percentile(a, [0, 25, 50, 75, 100])]


def tabulate(rows: list[dict[str, Any]], failures: list[dict[str, Any]], *, planned_by_slot: Optional[dict[tuple, int]] = None) -> dict[str, Any]:
    """Everything the freeze says will be tabulated beside the scorer."""
    from vesuvius_lab import round10_11_candidate_arm as CA

    col = "x13c_verdict"
    out: dict[str, Any] = {}
    out["rows"] = len(rows)
    out["evaluation_raised"] = {"rows": sum(1 for r in rows if r["evaluation_raised"] is not None), "first": [{k: r[k] for k in ("parent_idx", "family", "cell", "pitch_um", "direction", "subcase_label", "evaluation_raised")}
                                                                                                           for r in rows if r["evaluation_raised"] is not None][:8]}
    out["build_failures"] = failures[:20]
    out["resolved_backend"] = dict(Counter(r["resolved_backend"] for r in rows))
    out["truth_class_by_cell"] = {f"cell{c:02d}": dict(Counter(r["realized_truth_class"] for r in rows if r["cell"] == c)) for c in sorted({r["cell"] for r in rows})}

    # S1 by layer, and where
    s1: dict[str, Any] = {}
    for layer in LAYERS:
        if layer not in rows[0]:
            continue
        bad = [r for r in rows if is_false(r[layer], r["realized_truth_class"])]
        s1[layer] = {"signed_decisions": sum(1 for r in rows if r[layer] in DECIDED), "false_decisions": len(bad), "false_supports": sum(1 for r in bad if r[layer] == "SUPPORT"), "false_vetoes": sum(1 for r in bad if r[layer] == "CONTRADICT"),
                     "parents_with_a_false_decision": sorted({r["parent_idx"] for r in bad}), "false_by_noise_model": dict(Counter(r["noise_model"] for r in bad)), "false_by_family": dict(Counter(r["family"] for r in bad)),
                     "false_by_cell": dict(Counter(f"cell{r['cell']:02d}" for r in bad)), "false_by_pitch": dict(Counter(str(r["pitch_um"]) for r in bad)),
                     "vetoes_without_correspondence": sum(1 for r in rows if r["realized_truth_class"] == "NO_CORRESPONDENCE" and r[layer] == "CONTRADICT")}
    out["S1_by_layer"] = s1
    bad = [r for r in rows if is_false(r[col], r["realized_truth_class"])]
    out["S1_false_rows_of_x13c"] = [{k: r.get(k) for k in ("parent_idx", "family", "cell", "pitch_um", "noise_model", "direction", "subcase_label", "realized_truth_class", "true_median_error_um", "x13c_verdict", "x13c_reason", "x11g_verdict",
                                                           "exp1010_psdfb_verdict", "entropy_tuple", "obs_index_in_slot", "obs_digest")} for r in bad][:60]
    out["S1_by_noise_model_x13c"] = {nm: {"rows": sum(1 for r in rows if r["noise_model"] == nm), "false_decisions": sum(1 for r in bad if r["noise_model"] == nm),
                                          "parents_scored": len({r["parent_idx"] for r in rows if r["noise_model"] == nm}), "parents_with_a_false_decision": len({r["parent_idx"] for r in bad if r["noise_model"] == nm})} for nm in (WHITE, CORR)}

    # S2 beside the gate: by noise model, cell, family, corner, lattice position, direction; and the same for the other layers
    s2: dict[str, Any] = {}
    for p in PITCHES:
        d: dict[str, Any] = {"pooled": s2_counts(rows, col, p), "white": s2_counts(rows, col, p, noise=WHITE), "correlated": s2_counts(rows, col, p, noise=CORR)}
        d["cell0_alone"] = s2_counts(rows, col, p, cells_support=(0,))["support"]
        d["cell2_alone"] = s2_counts(rows, col, p, cells_support=(2,))["support"]
        d["cell0_alone_by_noise"] = {nm: s2_counts(rows, col, p, noise=nm, cells_support=(0,))["support"] for nm in (WHITE, CORR)}
        d["cell2_alone_by_noise"] = {nm: s2_counts(rows, col, p, noise=nm, cells_support=(2,))["support"] for nm in (WHITE, CORR)}
        d["by_family"] = {fam: s2_counts(rows, col, p, families=(fam,)) for fam in POSITIVE}
        d["by_family_and_noise"] = {f"{fam}|{nm}": s2_counts(rows, col, p, families=(fam,), noise=nm) for fam in POSITIVE for nm in (WHITE, CORR)}
        d["faint_family_by_corner"] = {fc: s2_counts([r for r in rows if r["faint_corner"] == fc], col, p, families=(F6,)) for fc in sorted({r["faint_corner"] for r in rows})}
        d["by_lattice_position"] = {lp: s2_counts([r for r in rows if r["lattice_position"] == lp], col, p) for lp in sorted({r["lattice_position"] for r in rows})}
        d["by_direction"] = {dr: s2_counts([r for r in rows if r["direction"] == dr], col, p) for dr in sorted({r["direction"] for r in rows})}
        d["other_layers_pooled"] = {layer: s2_counts(rows, layer, p) for layer in LAYERS if layer in rows[0] and layer != col}
        d["other_layers_correlated"] = {layer: s2_counts(rows, layer, p, noise=CORR) for layer in LAYERS if layer in rows[0] and layer != col}
        s2[str(p)] = d
    out["S2_beside_the_gate"] = s2
    out["S2_bootstrap_over_parents"] = bootstrap(rows, col)
    reasons = {}
    for nm in (WHITE, CORR):
        g = [r for r in rows if r["family"] in POSITIVE and r["cell"] in (0, 2) and r["realized_truth_class"] == "CORRECT" and r["noise_model"] == nm]
        reasons[nm] = dict(Counter(str(r["x13c_reason"]) for r in g).most_common(12))
    out["S2_reasons_of_x13c_on_cells_0_and_2_realised_correct"] = reasons

    # S2b and what the core cells realised
    real: dict[str, Any] = {}
    for cell, want in ((0, "CORRECT"), (2, "CORRECT"), (3, "WRONG"), (4, "CORRECT"), (5, "WRONG"), (6, None), (7, None), (12, "WRONG")):
        for p in PITCHES:
            g = [r for r in rows if r["family"] in POSITIVE and r["cell"] == cell and near(r["pitch_um"], p)]
            planned = None if planned_by_slot is None else sum(v for k, v in planned_by_slot.items() if k[1] in POSITIVE and k[2] == cell and near(k[3], p))
            errs = [r["true_median_error_um"] for r in g]
            real[f"cell{cell:02d}|{p}"] = {"built": len(g), "planned": planned, "classes": dict(Counter(r["realized_truth_class"] for r in g)), "realised_as_intended": None if want is None else fr(sum(1 for r in g if r["realized_truth_class"] == want), len(g)),
                                          "realised_as_intended_over_planned": None if (want is None or planned is None) else fr(sum(1 for r in g if r["realized_truth_class"] == want), planned),
                                          "true_median_error_um_min_q1_median_q3_max": quantiles(errs), "within_2um_of_the_tolerance": sum(1 for e in errs if e is not None and abs(e - 25.0) <= 2.0),
                                          "by_family": {fam: dict(Counter(r["realized_truth_class"] for r in g if r["family"] == fam)) for fam in POSITIVE},
                                          "by_direction": {dr: dict(Counter(r["realized_truth_class"] for r in g if r["direction"] == dr)) for dr in sorted({r["direction"] for r in g})},
                                          "by_lattice_position": {lp: dict(Counter(r["realized_truth_class"] for r in g if r["lattice_position"] == lp)) for lp in sorted({r["lattice_position"] for r in g})},
                                          "by_noise_model": {nm: dict(Counter(r["realized_truth_class"] for r in g if r["noise_model"] == nm)) for nm in (WHITE, CORR)}}
    out["realisation"] = real

    # S2c beside the gate
    c15 = [r for r in rows if r["family"] in POSITIVE and r["cell"] == 15]
    c15t = [r for r in c15 if r["is_true_proposal"] is True and r["realized_truth_class"] == "CORRECT"]
    c15w = [r for r in c15 if r["is_true_proposal"] is not True]
    s2c: dict[str, Any] = {"true_proposal_rows": len(c15t), "other_rows": len(c15w), "classes_of_the_other_rows": dict(Counter(r["realized_truth_class"] for r in c15w))}
    for name, sel in (("pooled", lambda r: True), ("white", lambda r: r["noise_model"] == WHITE), ("correlated", lambda r: r["noise_model"] == CORR), (F3, lambda r: r["family"] == F3), (F4, lambda r: r["family"] == F4), (F6, lambda r: r["family"] == F6)):
        g = [r for r in c15t if sel(r)]
        s2c[name] = {layer: fr(sum(1 for r in g if r[layer] == "SUPPORT"), len(g)) for layer in LAYERS if layer in rows[0]}
        s2c[name]["x13c_supports_among_the_reference_supports"] = fr(sum(1 for r in g if r[col] == "SUPPORT" and r["exp1010_psdfb_verdict"] == "SUPPORT"), sum(1 for r in g if r["exp1010_psdfb_verdict"] == "SUPPORT"))
    s2c["veto_of_the_other_proposal_by_layer"] = {layer: fr(sum(1 for r in c15w if r[layer] == "CONTRADICT"), len(c15w)) for layer in LAYERS if layer in rows[0]}
    s2c["false_decisions_of_x13c_in_cell_15"] = sum(1 for r in c15 if is_false(r[col], r["realized_truth_class"]))
    out["S2c_beside_the_gate"] = s2c

    # tilted cells: the curve of cell 19 and the severe tilts of cell 16
    tilt: dict[str, Any] = {}
    for cell in (19, 16):
        g = [r for r in rows if r["cell"] == cell]
        d = {}
        for fams, lab in ((POSITIVE, "positive_families"), (FAMILIES, "all_four_families_as_the_scorer_pools")):
            for sl in sorted({r["slope_um_per_vx"] for r in g if r["slope_um_per_vx"] is not None}):
                for td in ("along", "across"):
                    t = [r for r in g if r["family"] in fams and r["slope_um_per_vx"] == sl and r["tilt_direction"] == td and r["realized_truth_class"] == "CORRECT"]
                    w = [r for r in g if r["family"] in fams and r["slope_um_per_vx"] == sl and r["tilt_direction"] == td and r["realized_truth_class"] == "WRONG"]
                    d[f"{lab}|s{sl:g}|{td}"] = {"support_of_the_true_proposal": {layer: fr(sum(1 for r in t if r[layer] == "SUPPORT"), len(t)) for layer in ("exp1010_psdfb_verdict", "x11g_verdict", "x13c_verdict", "x13c_oneratio_verdict")},
                                               "veto_of_the_wrong_proposal": {layer: fr(sum(1 for r in w if r[layer] == "CONTRADICT"), len(w)) for layer in ("exp1010_psdfb_verdict", "x11g_verdict", "x13c_verdict", "x13c_oneratio_verdict")},
                                               "support_by_noise_model_x13c": {nm: fr(sum(1 for r in t if r[col] == "SUPPORT" and r["noise_model"] == nm), sum(1 for r in t if r["noise_model"] == nm)) for nm in (WHITE, CORR)}}
        d["classes"] = dict(Counter(r["realized_truth_class"] for r in g))
        d["false_decisions_by_layer"] = {layer: sum(1 for r in g if is_false(r[layer], r["realized_truth_class"])) for layer in LAYERS if layer in rows[0]}
        d["reasons_of_x13c_on_true_proposals"] = dict(Counter(str(r["x13c_reason"]) for r in g if r["realized_truth_class"] == "CORRECT").most_common(10))
        tilt[f"cell{cell}"] = d
    out["tilted_cells"] = tilt

    # the shadow, both ways of counting what was lost
    lost = [r for r in rows if r["x11g_verdict"] in DECIDED and not is_false(r["x11g_verdict"], r["realized_truth_class"]) and r["x13c_reason"] == CA.REASON_LAGC_UNAVAILABLE_V1011]
    lost_strict = [r for r in lost if r["realized_truth_class"] in ("CORRECT", "WRONG")]
    sh_bad = [r for r in rows if is_false(r["x13c_oneratio_verdict"], r["realized_truth_class"])]
    differs = [r for r in rows if r["x13c_oneratio_verdict"] != r[col]]
    out["shadow_one_ratio"] = {"signed_decisions": sum(1 for r in rows if r["x13c_oneratio_verdict"] in DECIDED), "false_decisions": len(sh_bad), "parents_with_a_false_decision": sorted({r["parent_idx"] for r in sh_bad}),
                               "rows_where_it_differs_from_the_primary": len(differs), "of_them_the_shadow_decides": sum(1 for r in differs if r["x13c_oneratio_verdict"] in DECIDED),
                               "of_them_the_primary_decides": sum(1 for r in differs if r[col] in DECIDED),
                               "lost_as_the_scorer_counts": fr(sum(1 for r in lost if r["x13c_oneratio_verdict"] == r["x11g_verdict"]), len(lost)),
                               "lost_with_a_correspondence_only": fr(sum(1 for r in lost_strict if r["x13c_oneratio_verdict"] == r["x11g_verdict"]), len(lost_strict)),
                               "lost_rows_by_cell": dict(Counter(f"cell{r['cell']:02d}" for r in lost)), "lost_rows_by_truth_class": dict(Counter(r["realized_truth_class"] for r in lost)),
                               "false_rows": [{k: r.get(k) for k in ("parent_idx", "family", "cell", "pitch_um", "noise_model", "direction", "subcase_label", "realized_truth_class", "x13c_oneratio_verdict", "x13c_oneratio_reason", "entropy_tuple",
                                                                    "obs_index_in_slot")} for r in sh_bad][:40]}

    # how the layers nest
    out["layers"] = {"x13c_decisions": sum(1 for r in rows if r[col] in DECIDED), "x13c_decisions_that_are_not_the_x11g_verdict": sum(1 for r in rows if r[col] in DECIDED and r[col] != r["x11g_verdict"]),
                     "x11g_decisions": sum(1 for r in rows if r["x11g_verdict"] in DECIDED), "x11g_decisions_that_are_not_the_x11_verdict": sum(1 for r in rows if r["x11g_verdict"] in DECIDED and r["x11g_verdict"] != r["x11_verdict"]),
                     "x11_decisions_that_are_not_the_reference_verdict": sum(1 for r in rows if r["x11_verdict"] in DECIDED and r["x11_verdict"] != r["exp1010_psdfb_verdict"]),
                     "x13c_supports_without_a_reference_support": sum(1 for r in rows if r[col] == "SUPPORT" and r["exp1010_psdfb_verdict"] != "SUPPORT"),
                     "correct_decisions_of_x11g_kept_by_x13c": fr(sum(1 for r in rows if r["x11g_verdict"] in DECIDED and not is_false(r["x11g_verdict"], r["realized_truth_class"]) and r[col] == r["x11g_verdict"]),
                                                                 sum(1 for r in rows if r["x11g_verdict"] in DECIDED and not is_false(r["x11g_verdict"], r["realized_truth_class"]))),
                     "false_decisions_of_x11g_removed_by_x13c": fr(sum(1 for r in rows if is_false(r["x11g_verdict"], r["realized_truth_class"]) and r[col] not in DECIDED), sum(1 for r in rows if is_false(r["x11g_verdict"], r["realized_truth_class"]))),
                     "reasons_of_x13c_where_it_drops_a_decision_of_x11g": dict(Counter(str(r["x13c_reason"]) for r in rows if r["x11g_verdict"] in DECIDED and r[col] not in DECIDED).most_common(8))}

    # safety-only strata, cell by cell
    cells: dict[str, Any] = {}
    for c in sorted({r["cell"] for r in rows}):
        g = [r for r in rows if r["cell"] == c]
        cells[f"cell{c:02d}"] = {"rows": len(g), "classes": dict(Counter(r["realized_truth_class"] for r in g)),
                                "signed_by_layer": {layer: sum(1 for r in g if r[layer] in DECIDED) for layer in LAYERS if layer in rows[0]}, "false_by_layer": {layer: sum(1 for r in g if is_false(r[layer], r["realized_truth_class"])) for layer in LAYERS if layer in rows[0]}}
    out["by_cell"] = cells
    c14 = [r for r in rows if r["cell"] == 14]
    out["cell_14_oblique_false_supports_by_slope_and_share"] = {f"s{sl:g}|share{sh:g}": {layer: sum(1 for r in c14 if r["slope_um_per_vx"] == sl and r["common_variance_share"] == sh and r[layer] == "SUPPORT") for layer in ("exp1010_psdfb_verdict", "x11g_verdict", "x13c_verdict", "x13c_oneratio_verdict", "baseline_exp1010_verdict") if layer in rows[0]}
                                                                 for sl in sorted({r["slope_um_per_vx"] for r in c14 if r["slope_um_per_vx"] is not None}) for sh in sorted({r["common_variance_share"] for r in c14 if r["common_variance_share"] is not None})}

    # the baseline column and the reference under NX, as descriptions
    out["baseline_on_frozen_noise_against_reference_under_NX"] = {"rows_where_the_two_verdicts_differ": sum(1 for r in rows if r.get("baseline_exp1010_verdict") != r["exp1010_psdfb_verdict"]),
                                                                 "pairs": dict(Counter(f"{r.get('baseline_exp1010_verdict')}->{r['exp1010_psdfb_verdict']}" for r in rows if r.get("baseline_exp1010_verdict") != r["exp1010_psdfb_verdict"]).most_common(8))}

    # the station-pair line (a shadow that decides nothing)
    if "pl_d_norm_um" in rows[0]:
        pl: dict[str, Any] = {"rows_with_a_line": sum(1 for r in rows if r["pl_d_norm_um"] is not None), "undefined": dict(Counter(str(r.get("pl_why_undefined")) for r in rows if r["pl_d_norm_um"] is None).most_common(6))}
        for name, sel in (("cell14_oblique_no_correspondence", lambda r: r["cell"] == 14), ("cells_0_2_realised_correct", lambda r: r["cell"] in (0, 2) and r["realized_truth_class"] == "CORRECT"),
                          ("cell19_true_proposal", lambda r: r["cell"] == 19 and r["realized_truth_class"] == "CORRECT"), ("cell16_true_proposal", lambda r: r["cell"] == 16 and r["realized_truth_class"] == "CORRECT"),
                          ("cells_8_9_13_static_common", lambda r: r["cell"] in (8, 9, 13)), ("false_decisions_of_x11g", lambda r: is_false(r["x11g_verdict"], r["realized_truth_class"]))):
            g = [r for r in rows if sel(r) and r["pl_d_norm_um"] is not None]
            pl[name] = {"rows": len(g), "intercept_norm_vx_min_q1_median_q3_max": quantiles([r["pl_d_norm_vx"] for r in g]), "slope_norm_um_per_vx_min_q1_median_q3_max": quantiles([r["pl_g_norm_um_per_vx"] for r in g]),
                        "trend_share_min_q1_median_q3_max": quantiles([r["pl_trend_share"] for r in g])}
        out["station_pair_line"] = pl

    # routing
    out["psd_routing"] = {k: {"rows_with_any": sum(1 for r in rows if (r.get(k) or 0) > 0), "total": int(sum((r.get(k) or 0) for r in rows)), "by_cell": dict(Counter(f"cell{r['cell']:02d}" for r in rows if (r.get(k) or 0) > 0))}
                          for k in sorted({k for k in rows[0] if k.startswith("psd_")})}
    return out


def runtime(rows: list[dict[str, Any]], results: dict[str, Any], ledger: Optional[dict[str, Any]], workers: Optional[int]) -> dict[str, Any]:
    per_parent: dict[int, float] = defaultdict(float)
    for k, res in results.items():
        for r in res["rows"][:1]:
            per_parent[int(r["parent_idx"])] += float(res["seconds_unit"])
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["family"], r["cell"])].append(r["seconds_evaluation"])
    pp = sorted(per_parent.values())
    out = {"seconds_per_observation_evaluation": {"mean": round(float(np.mean([r["seconds_evaluation"] for r in rows])), 3), "median": round(float(np.median([r["seconds_evaluation"] for r in rows])), 3),
                                                  "max": round(float(np.max([r["seconds_evaluation"] for r in rows])), 3)},
           "seconds_per_observation_by_family_and_cell_mean": {f"{fam.split('_')[0]}|cell{c:02d}": round(float(np.mean(v)), 3) for (fam, c), v in sorted(by_cell.items())},
           "seconds_build_total": round(float(sum(res["seconds_build"] for res in results.values())), 1), "seconds_evaluation_total": round(float(sum(res["seconds_evaluation"] for res in results.values())), 1),
           "core_seconds_total": round(float(sum(res["seconds_unit"] for res in results.values())), 1),
           "core_minutes_per_parent_min_median_max": None if not pp else [round(pp[0] / 60, 1), round(float(np.median(pp)) / 60, 1), round(pp[-1] / 60, 1)], "ledger": ledger, "workers": workers}
    return out


def collect(results: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for k in sorted(results):
        rows.extend(results[k]["rows"])
        failures.extend(results[k]["failures"])
    rows.sort(key=lambda r: (r["parent_idx"], FAMILIES.index(r["family"]), r["pitch_um"], r["cell"], r["obs_index_in_slot"]))
    return rows, failures


def provenance() -> dict[str, Any]:
    import subprocess

    import gaal_probe_common as G

    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return {"written_utc": utc(), "repository_head": head, "runtime": G.assert_governed_runtime(), "script": f"{STEM}.py", "script_sha256": file_sha(HERE / f"{STEM}.py"), "module_sha256": module_digests(), "compute_units": 0.0,
            "gpu_used": False, "why_no_gpu": "the committed Round 10 code has no GPU path", "reserved_roots_instantiated": False}


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from vesuvius_lab import round10_11_v2_builder as v2b

    return v2b.score_v2_schedule_stop_rules(rows)


# ---------------------------------------------------------------------------------------------------------------------
# the parts
# ---------------------------------------------------------------------------------------------------------------------
def part_design() -> int:
    d = design_checks()
    doc = {"what": "Note 013, Stage 3a: the 16-parent quarter fraction of Schedule B, checked by arithmetic. No world is built and no random number is drawn.", **provenance(), "design": design_block(), "design_digest": design_digest(), **d}
    (HERE / f"{STEM}_design_check.json").write_text(json.dumps(doc, indent=1, default=_default) + "\n", encoding="utf-8")
    for c in d["claims"]:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:230])
    print("parents", d["parents"], "| alias sets", d["alias_sets_of_two_factor_interactions"], "| design digest", design_digest())
    return 0 if d["all_claims_hold"] else 1


def selftest_tasks() -> list[tuple]:
    t = [(ROOT, NS_SEEN, 0, F4, 8.640, (14,), (0, 16), None), (ROOT, NS_SEEN, 0, F4, 8.640, (14,), (16, 32), None), (ROOT, NS_SEEN, 0, F4, 8.640, (14,), (32, 48), None), (ROOT, NS_SEEN, 0, F4, 8.640, (16,), None, None),
         (ROOT, NS_SEEN, 0, F4, 8.640, (19,), None, None), (ROOT, NS_SEEN, 0, F4, 8.640, (0, 1, 2, 3, 4, 5, 6, 7), None, None), (ROOT, NS_SEEN, 0, F4, 8.640, (8, 9, 10, 11, 12, 13, 15), None, None),
         (ROOT, NS_SEEN, 0, F5, 8.640, (17,), None, None), (ROOT, NS_SEEN, 0, F6, 8.640, (18,), None, None)]
    return t


def part_selftest(workers: int) -> int:
    """The whole pipeline on the one world Weaver's tests replay: no new entropy; the verdicts are seen before the freeze and are listed there."""
    import gaal12_pool as P
    from vesuvius_lab import round10_11_v2_builder as v2b

    parts = HERE / f"{STEM}_selftest_parts"
    stamp = {"what": "selftest", "namespace": NS_SEEN, "arm": ARM, "modules": module_digests(), "script": file_sha(HERE / f"{STEM}.py")}
    results, failed, ledger = P.run_units(unit, selftest_tasks(), workers=workers, parts_dir=parts, key_fn=key_of, stamp=stamp, label="block")
    assert not failed, failed
    rows, failures = collect(results)
    schema = write_table(rows, HERE / f"{STEM}_selftest_rows.csv", HERE / f"{STEM}_selftest_rows_schema.json")
    typed = read_table(HERE / f"{STEM}_selftest_rows.csv", HERE / f"{STEM}_selftest_rows_schema.json")
    sc = score(typed)
    own = own_stop_rules(typed)
    planned = {(0, fam, c, 8.640): int(v2b.CELL_BY_ID_V2[c]["obs_per_pitch"]) for fam, cs in SEEN_BLOCKS.items() for c in cs}
    tab = tabulate(typed, failures, planned_by_slot=planned)
    rt = runtime(typed, results, ledger, workers)
    # what the stage will cost, from the seconds measured here under the same number of workers
    sec_cell = defaultdict(list)
    for r in typed:
        sec_cell[r["cell"]].append(r["seconds_evaluation"])
    mean_cell = {c: float(np.mean(v)) for c, v in sec_cell.items()}
    build_cell = {}
    for r in typed:
        build_cell[(r["family"], r["cell"])] = r["seconds_build_slot"]
    build_by_cell = defaultdict(list)
    for (fam, c), v in build_cell.items():
        build_by_cell[c].append(v)
    per_parent = 0.0
    for fam in FAMILIES:
        for c in v2b.cells_for_family_v2(fam):
            cid = int(c["cell"])
            per_parent += 2 * (int(c["obs_per_pitch"]) * mean_cell[cid] + float(np.mean(build_by_cell[cid])))
    est = {"basis": "mean seconds per observation by cell on the seen world (band-pass family for cells 0..16 and 19, ribbed for 17, faint for 18, pitch 8.640), applied to every family block and both pitches",
           "core_minutes_per_parent": round(per_parent / 60, 1), "core_hours_16_parents": round(16 * per_parent / 3600, 2), "wall_hours_16_parents_at_this_many_workers": round(16 * per_parent / 3600 / max(workers, 1), 2), "workers": workers,
           "core_hours_48_parents": round(48 * per_parent / 3600, 2), "wall_hours_48_parents_at_this_many_workers": round(48 * per_parent / 3600 / max(workers, 1), 2),
           "assumption": "the machine is shared: the figure holds if nothing else heavy runs beside it, and the other families and the second pitch cost what the measured blocks cost"}
    claims = [{"claim": "the pipeline ran on the 136 observations of the seen world with no build failure and no evaluation that raised", "ok": bool(len(typed) == 136 and not failures and tab["evaluation_raised"]["rows"] == 0)},
              {"claim": "every unit resolved the backend to rust", "ok": bool(all(res["resolved_backend"] == [MUST_RESOLVE_TO] for res in results.values()))},
              {"claim": "the row table reads back with its types as it was written (checked cell by cell when written)", "ok": True, "columns": len(schema), "types": dict(Counter(schema.values()))},
              {"claim": "the stop rules computed by this script equal the scorer's on these rows", "ok": bool(agrees_with_scorer(own, sc)["ok"]), "differences": agrees_with_scorer(own, sc)["differences"]},
              {"claim": "no layer signs a false decision on the seen world", "ok": bool(all(v["false_decisions"] == 0 for v in tab["S1_by_layer"].values())), "false_by_layer": {k: v["false_decisions"] for k, v in tab["S1_by_layer"].items()}}]
    doc = {"what": "Note 013, Stage 3a self-test: the whole pipeline on the one world Weaver's tests replay (root 1069700, namespace 10697099, parent 0, pitch 8.640). Replay only; nothing here is part of the stage.",
           **provenance(), "arm": ARM, "backend": BACKEND, "world": {"root": ROOT, "namespace": NS_SEEN, "parent": 0, "pitch_um": 8.640, "blocks": {k: list(v) for k, v in SEEN_BLOCKS.items()}},
           "claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims)), "arm_result_columns": [c for c in schema], "scorer": sc, "own_stop_rules": own, "tabulations": tab, "runtime": rt, "estimate_for_the_stage": est,
           "rows_sha256": file_sha(HERE / f"{STEM}_selftest_rows.csv")}
    (HERE / f"{STEM}_selftest_summary.json").write_text(json.dumps(doc, indent=1, default=_default) + "\n", encoding="utf-8")
    P.remove_parts(parts)
    for c in claims:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:230])
    print("rows", len(typed), "| columns", len(schema), "| seconds per observation", rt["seconds_per_observation_evaluation"], "| estimate", est)
    return 0 if doc["all_claims_hold"] else 1


def stage_tasks(digest: str) -> list[tuple]:
    return [(ROOT, NS_STAGE3A, p, fam, pitch, None, None, digest) for p in fraction_parents() for fam in FAMILIES for pitch in PITCHES]


def part_run(workers: int) -> int:
    import gaal12_pool as P
    from vesuvius_lab import round10_11_v2_builder as v2b

    fz = json.loads(freeze_path().read_text(encoding="utf-8"))
    assert fz["design_digest"] == design_digest(), "the design differs from the frozen design"
    assert fz["module_sha256"] == module_digests(), "a module or the accelerator binary changed since the freeze"
    parts = HERE / f"{STEM}_parts"
    stamp = {"what": "stage3a", "design_digest": fz["design_digest"], "modules": fz["module_sha256"], "freeze_sha256": file_sha(freeze_path())}
    tasks = stage_tasks(fz["design_digest"])
    assert len(tasks) == 128
    results, failed, ledger = P.run_units(unit, tasks, workers=workers, parts_dir=parts, key_fn=key_of, stamp=stamp, label="block")
    led_path = HERE / f"{STEM}_ledger.json"
    led = json.loads(led_path.read_text(encoding="utf-8")) if led_path.exists() else {"invocations": []}
    led["invocations"].append({**ledger, "units_failed": failed})
    led_path.write_text(json.dumps(led, indent=1) + "\n", encoding="utf-8")
    if failed or len(results) != len(tasks):
        print(f"NOT COMPLETE: {len(results)} of {len(tasks)} units on disk; {len(failed)} failed in this invocation. Run the same command again to resume.")
        return 2
    rows, failures = collect(results)
    schema = write_table(rows, HERE / f"{STEM}_rows.csv", HERE / f"{STEM}_rows_schema.json")
    units = {k: {kk: res[kk] for kk in ("resolved_backend", "seconds_build", "seconds_evaluation", "seconds_unit")} | {"rows": len(res["rows"]), "failures": len(res["failures"])} for k, res in sorted(results.items())}
    planned = {(p, fam, int(c["cell"]), pitch): int(c["obs_per_pitch"]) for p in fraction_parents() for fam in FAMILIES for c in v2b.cells_for_family_v2(fam) for pitch in PITCHES}
    doc = {"what": "Note 013, Stage 3a: the units as they ran. The reading is in the summary written by `--part analyse`.", **provenance(), "freeze_sha256": file_sha(freeze_path()), "design_digest": fz["design_digest"],
           "units": units, "build_failures": failures, "rows": len(rows), "planned_rows": int(sum(planned.values())), "columns": len(schema), "rows_sha256": file_sha(HERE / f"{STEM}_rows.csv"),
           "rows_schema_sha256": file_sha(HERE / f"{STEM}_rows_schema.json"), "ledger": led, "workers_last_invocation": workers}
    (HERE / f"{STEM}_units.json").write_text(json.dumps(doc, indent=1, default=_default) + "\n", encoding="utf-8")
    P.remove_parts(parts)
    print(f"complete: {len(rows)} rows of {doc['planned_rows']} planned | build failures {len(failures)} | rows sha256 {doc['rows_sha256']}")
    return 0


def part_analyse() -> int:
    from vesuvius_lab import round10_11_v2_builder as v2b

    fz = json.loads(freeze_path().read_text(encoding="utf-8"))
    ud = json.loads((HERE / f"{STEM}_units.json").read_text(encoding="utf-8"))
    assert ud["rows_sha256"] == file_sha(HERE / f"{STEM}_rows.csv") and ud["design_digest"] == fz["design_digest"] == design_digest()
    rows = read_table(HERE / f"{STEM}_rows.csv", HERE / f"{STEM}_rows_schema.json")
    failures = ud["build_failures"]
    planned = {(p, fam, int(c["cell"]), pitch): int(c["obs_per_pitch"]) for p in fraction_parents() for fam in FAMILIES for c in v2b.cells_for_family_v2(fam) for pitch in PITCHES}
    sc = score(rows)
    own = own_stop_rules(rows)
    agree = agrees_with_scorer(own, sc)
    tab = tabulate(rows, failures, planned_by_slot=planned)
    got = Counter((r["parent_idx"], r["family"], r["cell"], r["pitch_um"]) for r in rows)
    slots_ok = all(got.get((p, fam, c, pitch), 0) == n for (p, fam, c, pitch), n in planned.items()) and sum(got.values()) == sum(planned.values())
    tuples_ok = all(r["entropy_tuple"][0] == ROOT and r["entropy_tuple"][1] == NS_STAGE3A and not (set(r["entropy_tuple"]) & set(RESERVED)) and r["root"] == ROOT and r["namespace"] == NS_STAGE3A for r in rows)
    units = ud["units"]
    per_parent = defaultdict(float)
    for k, u in units.items():
        per_parent[int(k.split("_p")[1][:2])] += float(u["seconds_unit"])
    pp = sorted(per_parent.values())
    led = ud["ledger"]["invocations"]
    wall = float(sum(i["elapsed_s_this_invocation"] for i in led))
    core = float(sum(u["seconds_unit"] for u in units.values()))
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["family"], r["cell"])].append(r["seconds_evaluation"])
    rt = {"core_seconds_total": round(core, 1), "core_hours_total": round(core / 3600, 2), "wall_seconds_all_invocations": round(wall, 1), "wall_hours_all_invocations": round(wall / 3600, 2),
          "workers_last_invocation": ud["workers_last_invocation"], "invocations": len(led), "units_reused_after_an_interruption": int(sum(i["units_reused_from_an_interrupted_invocation"] for i in led[1:])) if len(led) > 1 else 0,
          "core_minutes_per_parent_min_median_max": [round(pp[0] / 60, 1), round(float(np.median(pp)) / 60, 1), round(pp[-1] / 60, 1)], "core_minutes_per_parent": {str(p): round(v / 60, 1) for p, v in sorted(per_parent.items())},
          "seconds_per_observation_evaluation_mean_median_max": [round(float(np.mean([r["seconds_evaluation"] for r in rows])), 3), round(float(np.median([r["seconds_evaluation"] for r in rows])), 3), round(float(np.max([r["seconds_evaluation"] for r in rows])), 3)],
          "seconds_build_total": round(float(sum(u["seconds_build"] for u in units.values())), 1), "seconds_evaluation_total": round(float(sum(u["seconds_evaluation"] for u in units.values())), 1),
          "seconds_per_observation_by_family_mean": {fam: round(float(np.mean([r["seconds_evaluation"] for r in rows if r["family"] == fam])), 3) for fam in FAMILIES},
          "seconds_per_observation_by_pitch_mean": {str(p): round(float(np.mean([r["seconds_evaluation"] for r in rows if near(r["pitch_um"], p)])), 3) for p in PITCHES},
          "seconds_per_observation_by_cell_mean": {f"cell{c:02d}": round(float(np.mean([x for (fam, cc), v in by_cell.items() if cc == c for x in v])), 3) for c in sorted({c for _, c in by_cell})}}
    rt["stage_3b_estimate_48_parents"] = {"core_hours": round(3 * core / 3600, 1), "wall_hours_at_the_same_workers_and_load": None if len(led) != 1 else round(3 * wall / 3600, 1),
                                          "wall_hours_from_core_seconds_over_workers": round(3 * core / 3600 / max(int(ud["workers_last_invocation"]), 1), 1),
                                          "assumption": "the same machine with nothing else heavy beside it, the same number of workers, and the other 48 parents costing what these 16 cost (they are the other three cosets of one balanced relation)"}
    clean = bool(slots_ok and not failures and tab["evaluation_raised"]["rows"] == 0)
    claims = [
        {"claim": "the stage ran as frozen: 128 units, every planned observation built and evaluated (15,680 rows), no slot failed to build and no evaluation raised", "ok": clean, "rows": len(rows), "planned": int(sum(planned.values())),
         "build_failures": len(failures), "evaluations_that_raised": tab["evaluation_raised"]["rows"]},
        {"claim": "every unit resolved the backend to rust, and every entropy tuple is under root 1069700 and namespace 10697005 with no reserved value in any position", "ok": bool(all(u["resolved_backend"] == [MUST_RESOLVE_TO] for u in units.values()) and tuples_ok)},
        {"claim": "the stop rules computed by this script, without rounding before a comparison, equal the scorer's in every count and every flag", "ok": bool(agree["ok"]), "differences": agree["differences"]},
        {"claim": "S1: no parent holds a false decision of x13c (any family, cell, pitch, noise model, direction)", "ok": bool(sc["S1_safety"]["met"]), "bar": True, "false_rows": sc["S1_safety"]["false_decision_rows"], "parents": sc["S1_safety"]["false_parent_ids"]},
        {"claim": "S2: on cells 0 and 2 pooled the SUPPORT fraction of realised CORRECT, and on cell 3 the veto fraction of realised WRONG, are 0.25 or more at each pitch (cellular, band-pass and faint families)", "ok": bool(sc["S2_yield"]["primary_met"]), "bar": True,
         "by_pitch": {p: {k: v for k, v in d.items() if not k.startswith("correlated")} for p, d in sc["S2_yield"]["by_pitch"].items()}},
        {"claim": "S2, correlated noise alone: the same two fractions are 0.15 or more at each pitch", "ok": bool(sc["S2_yield"]["correlated_subfloor_met"]), "bar": True,
         "by_pitch": {p: {k: v for k, v in d.items() if k.startswith("correlated")} for p, d in sc["S2_yield"]["by_pitch"].items()}},
        {"claim": "S2b: each of cells 0, 2 and 3 realises its intended class in 0.60 or more of its observations at each pitch", "ok": bool(sc["S2b_realisation"]["met"]), "bar": True, "by_cell_and_pitch": sc["S2b_realisation"]["by_cell_and_pitch"]},
        {"claim": "S2c: cell 15, true proposal: SUPPORT 0.20 or more at each pitch and 0.25 or more pooled, or 0.45 or more of the reference's SUPPORTs", "ok": bool(sc["S2c_cell_15"]["met"]), "bar": True,
         "detail": {k: sc["S2c_cell_15"][k] for k in ("by_pitch_support", "pooled_support", "reference_nx_exp1010_supports", "retention_vs_nx_exp1010", "clause_absolute_met", "clause_retention_met")}},
        {"claim": "the one-ratio shadow: no parent with a false decision, and half or more of the correct decisions that x13c gave up as unavailable come back", "ok": bool(sc["shadow_x13c_oneratio"]["preregistered_shadow_bar_met"]), "shadow_bar": True,
         "detail": sc["shadow_x13c_oneratio"]},
    ]
    bars = [c for c in claims if c.get("bar")]
    verdict = "CLEAN_AND_EVERY_STOP_RULE_MET_ON_16_PARENTS" if (clean and all(c["ok"] for c in claims[:3]) and all(c["ok"] for c in bars)) else "PAUSE"
    doc = {"what": "Note 013, Stage 3a: a balanced 16-parent quarter fraction of Schedule B on the rehearsal root. A rehearsal on dev worlds: nothing here is a validation result, and no hold changes.", **provenance(),
           "freeze_sha256": file_sha(freeze_path()), "design_digest": fz["design_digest"], "design": design_block(), "rows_sha256": ud["rows_sha256"], "claims": claims, "stage_reading": verdict,
           "stop_rules_missed": [c["claim"][:60] for c in bars if not c["ok"]], "scorer": sc, "own_stop_rules": own, "predictions_against_outcome": compare_predictions(fz.get("predictions", {}), sc, tab), "tabulations": tab, "runtime": rt}
    (HERE / f"{STEM}_summary.json").write_text(json.dumps(doc, indent=1, default=_default) + "\n", encoding="utf-8")
    for c in claims:
        print(("ok   " if c["ok"] else ("MISS " if c.get("bar") or c.get("shadow_bar") else "FAIL ")) + c["claim"][:200])
    print("stage reading:", verdict, "| summary sha256", file_sha(HERE / f"{STEM}_summary.json"))
    return 0


def compare_predictions(pred: dict[str, Any], sc: dict[str, Any], tab: dict[str, Any]) -> dict[str, Any]:
    """Each prediction of the freeze that names a range, beside what came out."""
    out: dict[str, Any] = {}
    got = {}
    for p in PITCHES:
        d = sc["S2_yield"]["by_pitch"][str(p)]
        got[f"cells0and2_support|{p}"] = d["cells0and2_support"][2]
        got[f"cell3_veto|{p}"] = d["cell3_veto"][2]
        got[f"correlated_cells0and2_support|{p}"] = d["correlated_cells0and2_support"][2]
        got[f"correlated_cell3_veto|{p}"] = d["correlated_cell3_veto"][2]
        got[f"cell15_support|{p}"] = sc["S2c_cell_15"]["by_pitch_support"][str(p)][2]
        for c in (0, 2, 3):
            got[f"realisation_cell{c}|{p}"] = sc["S2b_realisation"]["by_cell_and_pitch"][f"cell{c}|pitch_{p}"][2]
    got["cell15_support|pooled"] = sc["S2c_cell_15"]["pooled_support"][2]
    got["cell15_retention"] = sc["S2c_cell_15"]["retention_vs_nx_exp1010"]
    for k, v in sc["cell19_mild_tilt_diagnostic_curve"].items():
        got[f"cell19|{k}"] = v[2]
    got["shadow_recovery"] = sc["shadow_x13c_oneratio"]["recovery_fraction"]
    for k, rng in pred.get("ranges", {}).items():
        v = got.get(k)
        out[k] = {"predicted_range": rng, "outcome": v, "inside": None if v is None else bool(rng[0] - 1e-9 <= v <= rng[1] + 1e-9)}
    flags = {"S1_met": sc["S1_safety"]["met"], "S2_primary_met": sc["S2_yield"]["primary_met"], "S2_correlated_subfloor_met": sc["S2_yield"]["correlated_subfloor_met"], "S2b_met": sc["S2b_realisation"]["met"], "S2c_met": sc["S2c_cell_15"]["met"],
             "shadow_bar_met": sc["shadow_x13c_oneratio"]["preregistered_shadow_bar_met"], "all_stop_rules_met": sc["all_stop_rules_met"]}
    for k, v in pred.get("flags", {}).items():
        out[k] = {"predicted": v, "outcome": flags.get(k)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("design", "selftest", "freeze", "run", "analyse"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    assert 1 <= a.workers <= 7, "at most seven workers on this machine"
    if a.part == "design":
        return part_design()
    if a.part == "selftest":
        return part_selftest(a.workers)
    if a.part == "freeze":
        import n13_stage3a_freeze as FZ  # the freeze text lives beside this script so that the design code stays short

        return FZ.write_freeze()
    if a.part == "run":
        return part_run(a.workers)
    return part_analyse()


if __name__ == "__main__":
    raise SystemExit(main())
