"""Parallel worker for single-CT correspondence verification benchmark.

Each worker reads a manifest of FrozenSourceSpec descriptors, materializes the
paired (case x noise_mode x mix_mode) instances with SHA-256 geometry/mask/proposal
hash checks, runs M1_Exclusion, M2_CondNull, M3_IndepContrast, and M4_AlwaysAbstain
using the specified CalibrationConfig, and writes compact JSON results strictly to
$VMPARALLEL_INSTANCE_DIR/results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ct_verification_core import (
    build_frozen_source,
    materialize_instance,
    trace_footprint_and_rank,
)
from ct_verifiers import (
    CalibrationConfig,
    verify_m1_exclusion,
    verify_m2_cond_null,
    verify_m3_indep_contrast,
    verify_m4_always_abstain,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    idx = int(os.environ.get("VMPARALLEL_INSTANCE_INDEX", "0"))
    total = int(os.environ.get("VMPARALLEL_TOTAL_INSTANCES", "1"))
    out_dir = os.environ.get("VMPARALLEL_INSTANCE_DIR", ".")

    with open(args.manifest, "r") as f:
        manifest = json.load(f)
    with open(args.config, "r") as f:
        cfg_dict = json.load(f)
    cfg = CalibrationConfig(**cfg_dict)

    sources = manifest["sources"]
    cases = manifest["cases"]
    noise_modes = manifest["noise_modes"]
    mix_modes = manifest["mix_modes"]

    # Partition work evenly by source so each frozen source stays together on one worker
    my_sources = sources[idx * len(sources) // total : (idx + 1) * len(sources) // total]

    methods = [
        ("M1_Exclusion", verify_m1_exclusion),
        ("M2_CondNull", verify_m2_cond_null),
        ("M3_IndepContrast", verify_m3_indep_contrast),
        ("M4_AlwaysAbstain", verify_m4_always_abstain),
    ]

    t_start = time.perf_counter()
    records = []
    source_footprints = []

    for s_info in my_sources:
        spec = build_frozen_source(
            source_id=s_info["source_id"],
            split=s_info["split"],
            family=s_info["family"],
            regime=s_info["regime"],
            pitch_um=s_info["pitch_um"],
            phase=s_info["phase"],
            rot_sign=s_info["rot_sign"],
            shear_sign=s_info["shear_sign"],
            seed=s_info["seed"],
            grid_hw=tuple(s_info["grid_hw"]),
        )
        fp = trace_footprint_and_rank(
            spec.W_a, spec.W_b, spec.mask_a, spec.mask_b, spec.pitch_um
        )
        fp["source_id"] = spec.source_id
        fp["regime"] = spec.regime
        fp["pitch_um"] = spec.pitch_um
        fp["phase"] = spec.phase
        fp["geom_hash"] = spec.geom_hash
        fp["err_true_um"] = spec.err_true_um
        fp["err_wrong_um"] = spec.err_wrong_um
        fp["rot_sign"] = spec.rot_sign
        fp["shear_sign"] = spec.shear_sign
        fp["has_usable_unique_support"] = spec.has_usable_unique_support
        source_footprints.append(fp)

        for ci, case in enumerate(cases):
            for ni, nm in enumerate(noise_modes):
                for mi, mm in enumerate(mix_modes):
                    obs, meta = materialize_instance(spec, case, nm, mm)
                    # Verify bit-identical geometry/mask/proposal hash
                    assert obs.geom_hash == spec.geom_hash == meta.geom_hash
                    inst_seed = s_info["seed"] * 100 + ci * 16 + ni * 4 + mi
                    for m_idx, (m_name, m_fn) in enumerate(methods):
                        out = m_fn(
                            obs, cfg, seed=inst_seed + m_idx * 1000003,
                            volume_b_override=meta.volume_b_ctrl,
                        )
                        rec = asdict(out)
                        # Sanitize non-finite floats for strict JSON
                        for k, v in list(rec.items()):
                            if isinstance(v, float) and not np.isfinite(v):
                                rec[k] = None
                        rec.update({
                            "source_id": spec.source_id,
                            "split": spec.split,
                            "family": spec.family,
                            "regime": spec.regime,
                            "case": case,
                            "noise_mode": nm,
                            "mix_mode": mm,
                            "pitch_um": spec.pitch_um,
                            "phase": spec.phase,
                            "rot_sign": spec.rot_sign,
                            "shear_sign": spec.shear_sign,
                            "true_err_um": meta.true_err_um,
                            "has_usable_unique_support": spec.has_usable_unique_support,
                            "geom_hash": obs.geom_hash,
                            "raw_white_corr_zero_lag": fp["raw_white_corr_zero_lag"],
                            "dog_white_corr_zero_lag": fp["dog_white_corr_zero_lag"],
                            "n_vox_raw_shared": fp["n_vox_raw_shared"],
                            "n_vox_dog_shared": fp["n_vox_dog_shared"],
                            "operator_eff_rank": fp["operator_eff_rank"],
                        })
                        records.append(rec)

    elapsed = time.perf_counter() - t_start
    out_path = os.path.join(out_dir, "results.json")
    with open(out_path, "w") as f:
        json.dump({
            "worker": idx,
            "n_sources": len(my_sources),
            "n_records": len(records),
            "elapsed_s": elapsed,
            "footprints": source_footprints,
            "records": records,
        }, f)
    print(f"worker {idx}: {len(my_sources)} sources, {len(records)} records in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
