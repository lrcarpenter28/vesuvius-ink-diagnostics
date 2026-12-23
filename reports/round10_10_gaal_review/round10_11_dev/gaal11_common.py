"""Shared harness for Gaal's Round 10.11 DEVELOPMENT prototypes (`0.00 CU`, CPU only).

Everything in this directory is development work on disjoint dev roots, green-lit in Weaver's reply to
Fellowship Note 005.  Nothing here is a validation run and nothing here touches a frozen file:

  * the first-round review snapshot one directory up (`reports/round10_10_gaal_review/*`, 46 files whose
    digests are quoted in the first-round note) is imported read-only and never rewritten;
  * the repository's `src/vesuvius_lab/round10_*` modules are imported read-only; every repair is an
    in-process shadow (a wrapper that receives exactly what the frozen evaluator computed);
  * new random draws use NEW second-slot namespaces under the audit root `1069600` (`10696101` and up, none
    of which the first round used) and the dev-rehearsal root `1069700`; the reserved validation root
    `1070000` is refused in ANY position of ANY entropy tuple;
  * outputs carry a `standin` / `pinned` label so results obtained with the labelled stand-in world
    primitives and with the untouched Co-Scientist verifier can sit side by side.

Run every script here exactly like the first-round probes:

    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        python -B -W error::RuntimeWarning reports/round10_10_gaal_review/round10_11_dev/<script>.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

DEV_DIR = Path(__file__).resolve().parent
FROZEN_DIR = DEV_DIR.parent
for _p in (str(FROZEN_DIR), str(DEV_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gaal_probe_common as G  # noqa: E402  (first-round harness, read-only; puts `src/` on sys.path)

AUDIT_ROOT = int(G.GAAL_AUDIT_ROOT)  # 1069600
DEV_REHEARSAL_ROOT = 1069700
RESERVED_VALIDATION_ROOT = int(G.RESERVED_VALIDATION_ROOT)  # 1070000 - guard constant only, never instantiated
ALLOWED_DEV_ROOTS = (AUDIT_ROOT, DEV_REHEARSAL_ROOT)

# Round 10.11 dev namespaces (second entropy slot).  The first round used 10696001-10696011 only.
NS11_ANCHOR_CONFIRM = 10696101  # fresh worlds for the cross-validated anchor (confirmation, design frozen first)
NS11_ROTATION_CAP = 10696102  # strong rotations / shears for the linear-bound flag
NS11_LATTICE_CROSS = 10696103  # pitch x lattice position x fold x noise model
NS11_CONTEXT = 10696104  # hardened context-verifier controls
NS11_SELFTEST = 10696105  # unit self-tests of the prototypes
NS11_REHEARSAL = 10697001  # eight-cell dev rehearsal (used with root 1069700 only)

ROLES = ("texture", "geometry", "noise_1", "noise_2", "common", "surrogate", "bootstrap", "misc")


def spawn_dev_rngs(ns: int, source_id: int, cell_id: int = 0, *, root: int = AUDIT_ROOT) -> dict[str, Any]:
    """Role RNGs for dev work.  Same role layout as the first round; the reserved root is refused everywhere."""
    vals = (int(root), int(ns), int(source_id), int(cell_id))
    if RESERVED_VALIDATION_ROOT in vals:
        raise ValueError("reserved validation root 1070000 must remain unspent")
    if int(root) not in ALLOWED_DEV_ROOTS:
        raise ValueError(f"dev root {root} is not one of the green-lit dev roots {ALLOWED_DEV_ROOTS}")
    ss = np.random.SeedSequence(list(vals))
    kids = ss.spawn(len(ROLES))
    out: dict[str, Any] = {r: np.random.default_rng(kids[i]) for i, r in enumerate(ROLES)}
    out["entropy_tuple"] = list(vals)
    out["surrogate_seed_int"] = int(kids[5].generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)
    return out


def primitives_label(prov: dict[str, Any]) -> str:
    """`standin` when the labelled stand-in textures are in use, `pinned` for the untouched verifier."""
    return "standin" if bool(prov.get("is_standin", True)) else "pinned"


def out_path(stem: str, prov: dict[str, Any], suffix: str) -> Path:
    return DEV_DIR / f"{stem}_{primitives_label(prov)}{suffix}"


def seed_policy(ns: int, *, root: int = AUDIT_ROOT, note: str = "") -> dict[str, Any]:
    return {
        "root": int(root),
        "namespace": int(ns),
        "reserved_root_1070000_spent": False,
        "first_round_namespaces_reused": False,
        "note": note,
    }
