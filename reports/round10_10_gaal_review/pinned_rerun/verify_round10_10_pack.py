"""Independent recount of the committed Round 10.10 pack (read-only; `0.00 CU`; no verifier needed).

Recomputes every headline number of `reports/round10_10_registration/` from the committed bytes and
writes `gaal_pack_verification.json`.  Nothing under `reports/round10_*`, `scratch/ada_round10_*_pack/`,
any `Return/` directory, or Fellowship notes 001-004 is modified.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import gaal_probe_common as G

RT = G.assert_governed_runtime()
ROOT = G.REPO_ROOT
PACK = ROOT / "reports/round10_10_registration"
MIRROR = ROOT / "scratch/ada_round10_10_registration_pack"
EXPECTED_HEAD = "893d2b46fe5d8c77e6f446e578fc2d6d38ec8b01"
EXPECTED_MANIFEST_SHA = "8873171d57fd74b1f9405e552cb1c5b8bc427401191eed5d83183917818c6c00"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    out: dict[str, Any] = {"probe": "verify_round10_10_pack", "runtime": RT}

    # ---- 1. checkout identity -------------------------------------------------------------
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip()
    out["checkout"] = {"head": head, "head_matches_expected": head == EXPECTED_HEAD, "tracked_files_modified": bool(dirty)}

    # ---- 2. digests -----------------------------------------------------------------------
    man = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    msha = _sha(PACK / "manifest.json")
    outs = {k: {"expected": v, "actual": _sha(PACK / k), "mirror_identical": (MIRROR / k).exists() and (MIRROR / k).read_bytes() == (PACK / k).read_bytes()} for k, v in man["output_sha256"].items()}
    srcs = {}
    for k, v in man["source_sha256"].items():
        cand = [p for p in (ROOT / k, ROOT / "src/vesuvius_lab" / k, ROOT / "scripts" / k, ROOT / "tests" / k) if p.exists()]
        srcs[k] = {"expected": v, "actual": _sha(cand[0]) if cand else None}
    out["digests"] = {
        "manifest_sha256": msha,
        "manifest_matches_expected": msha == EXPECTED_MANIFEST_SHA,
        "manifest_mirror_identical": (MIRROR / "manifest.json").read_bytes() == (PACK / "manifest.json").read_bytes(),
        "outputs_all_match": all(o["expected"] == o["actual"] for o in outs.values()),
        "outputs_all_mirrored_byte_identical": all(o["mirror_identical"] for o in outs.values()),
        "sources_all_match": all(s["expected"] == s["actual"] for s in srcs.values()),
        "n_outputs": len(outs),
        "n_sources": len(srcs),
        "manifest_project_head": man.get("project_head"),
        "manifest_partition": man.get("partition"),
        "manifest_reserved_root_unused_flag": man.get("reserved_validation_root_1070000_unused"),
        "case_seed_provenance_summary": man.get("case_seed_provenance_summary"),
    }
    # Is the Co-Scientist verifier (a hard dependency of every battery row) pinned by each round's manifest?
    pin = {}
    for rnd in ("round10_5", "round10_6", "round10_7", "round10_8", "round10_9", "round10_10"):
        mp = ROOT / f"reports/{rnd}_registration/manifest.json"
        if mp.exists():
            mj = json.loads(mp.read_text(encoding="utf-8"))
            pin[rnd] = (mj.get("coscientist_10_3_return_sha256") or {}).get("ct_alignment_verifier.py")
    vpath = ROOT / "scratch/coscientist_round10_3_local_registration_launch/Round_10_3_Local_Registration_Co_Scientist/Return/ct_alignment_verifier.py"
    out["verifier_dependency"] = {
        "present_in_this_checkout": vpath.exists(),
        "pinned_sha256_by_round_manifest": pin,
        "rounds_without_a_verifier_pin": [k for k, v in pin.items() if v is None],
        "note": "Return/ carries a .gitignore of '*'; every flat/curved battery row depends on this module.",
    }

    # ---- 3. proposal-crossed CSV ----------------------------------------------------------
    with (PACK / "round10_10_proposal_crossed_rows.csv").open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_arm = Counter(r["method"] for r in rows)

    def _bad(r: dict[str, str]) -> bool:
        v, tt = r["verdict"], r["realized_truth_type"]
        return (v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt != "WRONG")

    false_by_arm: dict[str, dict[str, Any]] = {}
    for arm in by_arm:
        sub = [r for r in rows if r["method"] == arm]
        bad = [r for r in sub if _bad(r)]
        false_by_arm[arm] = {
            "rows": len(sub),
            "verdicts": dict(Counter(r["verdict"] for r in sub)),
            "false_decisions": len(bad),
            "false_supports": sum(1 for r in bad if r["verdict"] == "SUPPORT"),
            "false_contradicts": sum(1 for r in bad if r["verdict"] == "CONTRADICT"),
            "parents_with_false_decision": len({r["parent_source_id"] for r in bad}),
        }
    e10 = [r for r in rows if r["method"] == "exp1010_m3_physical_anchor_shadow"]
    v18 = [r for r in e10 if r["material"] == "known_shift_valid18_w0.55"]
    dose = defaultdict(lambda: Counter())
    for r in v18:
        dose[float(r["true_median_error_um"])][r["verdict"]] += 1
    curved = [r for r in e10 if r["block"] != "F1010_flat_proposal_crossed"]
    groups = defaultdict(set)
    for r in rows:
        groups[(r["parent_source_id"], r["material"], r["block"])].add(r["volume_sha256"])
    out["proposal_crossed_csv"] = {
        "n_rows": len(rows),
        "rows_by_arm": dict(by_arm),
        "n_unique_case_ids": len({r["case_id"] for r in rows}),
        "n_parents_flat": len({r["parent_source_id"] for r in rows if r["block"] == "F1010_flat_proposal_crossed"}),
        "n_parents_curved": len({r["parent_source_id"] for r in rows if r["block"] != "F1010_flat_proposal_crossed"}),
        "rows_by_block": dict(Counter(r["block"] for r in rows)),
        "volume_groups_with_single_sha": sum(1 for v in groups.values() if len(v) == 1),
        "volume_groups_total": len(groups),
        "arms": false_by_arm,
        "exp1010_valid18_by_truth_x_verdict": dict(Counter(f"{r['realized_truth_type']}->{r['verdict']}" for r in v18)),
        "exp1010_valid18_dose_response": [{"true_error_um": k, **dict(v)} for k, v in sorted(dose.items())],
        "exp1010_curved_rows": len(curved),
        "exp1010_curved_verdicts": dict(Counter(r["verdict"] for r in curved)),
        "exp1010_curved_by_block_verdict": dict(Counter(f"{r['block']}|{r['verdict']}" for r in curved)),
        "exp1010_curved_signed_decisions": [
            {"case_id": r["case_id"], "verdict": r["verdict"], "truth": r["realized_truth_type"], "true_error_um": r["true_median_error_um"], "estimate_um": r["error_estimate_um"]}
            for r in curved if r["verdict"] != "ABSTAIN"
        ],
        "exp1010_curved_abstain_reasons": dict(Counter(r["reason"] for r in curved if r["verdict"] == "ABSTAIN")),
        "entropy_roots_seen": dict(Counter(json.loads(r["entropy_tuple"])[0] for r in rows)),
    }

    # ---- 4. Real-CT context / depth JSON --------------------------------------------------
    rc = json.loads((PACK / "round10_10_realct_context_feasibility_and_depth.json").read_text(encoding="utf-8"))
    recs = rc["records_50"]
    flanks = []
    for r in recs:
        sc = r["surrounded_context"]
        for side in ("dst_prop_L", "dst_prop_R", "dst_verif_L", "dst_verif_R"):
            fl = sc.get(side)
            if isinstance(fl, dict):
                flanks.append({"side": side, **fl})
    prop_fl = [f for f in flanks if f["side"].startswith("dst_prop")]
    ov = sorted(f["ov_ab"] for f in prop_fl if f.get("stage_fail") == "dst_raw_voxel_overlap_src_or_target")
    sp = sorted(f["competing_wrap"]["dist_nb_um"] for f in prop_fl if isinstance(f.get("competing_wrap"), dict) and f.get("stage_fail") == "dst_raw_voxel_overlap_src_or_target")

    def _median(v: list[float]) -> float | None:
        if not v:
            return None
        n = len(v)
        return float(v[n // 2]) if n % 2 else float(0.5 * (v[n // 2 - 1] + v[n // 2]))

    out["realct_context_json"] = {
        "n_unique_components": rc["n_unique_components"],
        "n_passes": rc["n_passes"],
        "components_by_band": dict(Counter(r["band_id"] for r in rc["component_context_rows_32"])),
        "passes_by_band": dict(Counter(r["band_id"] for r in recs)),
        "passes_by_side": dict(Counter(r["side"] for r in recs)),
        "legacy_comparisons_checked": rc["legacy_5variant_comparisons_checked"],
        "legacy_max_corr_diff": rc["legacy_5variant_max_corr_diff"],
        "exp1010_verdicts": dict(Counter(r["exp1010"]["verdict"] for r in recs)),
        "exp1010_reasons": dict(Counter(r["exp1010"]["reason"] for r in recs)),
        "exp1010_fit_executed_count": sum(1 for r in recs if r["exp1010"].get("fit_executed")),
        "first_loss_stage_hist": dict(Counter(r["surrounded_context"]["first_loss_stage"] for r in recs)),
        "n_destination_proposal_flanks_evaluated": len(prop_fl),
        "destination_flank_stage_fail_hist": dict(Counter(str(f.get("stage_fail")) for f in prop_fl)),
        "destination_flanks_passed": sum(1 for f in prop_fl if f.get("passed")),
        "destination_flanks_carrying_a_flank_match_result": sum(1 for f in flanks if "flank_match" in f),
        "destination_verification_flanks_evaluated": sum(1 for f in flanks if f["side"].startswith("dst_verif")),
        "ov_ab_on_overlap_failed_flanks": {"n": len(ov), "min": ov[0] if ov else None, "max": ov[-1] if ov else None, "true_median": _median([float(x) for x in ov]), "upper_middle_element_as_reported": (ov[len(ov) // 2] if ov else None)},
        "ov_b_tgt_positive_count": sum(1 for f in prop_fl if (f.get("ov_b_tgt") or 0) > 0),
        "neighbour_spacing_um_on_overlap_failed_flanks": {"n": len(sp), "min": sp[0] if sp else None, "max": sp[-1] if sp else None, "true_median": _median(sp)},
        "competing_wrap_ambiguous_flanks": sum(1 for f in prop_fl if isinstance(f.get("competing_wrap"), dict) and f["competing_wrap"].get("competing_wrap_ambiguous")),
        "competing_wrap_ambiguous_targets": sum(1 for r in recs if r["surrounded_context"]["target_competing_wrap"].get("competing_wrap_ambiguous")),
        "target_neighbour_spacing_um_quantiles_min_med_max": (lambda v: [v[0], _median(v), v[-1]])(sorted(r["surrounded_context"]["target_competing_wrap"]["dist_nb_um"] for r in recs)),
        "stage_table_all_32": rc["context_feasibility_32_components"]["ALL_32"],
        "reproducibility_note": "Counts recomputed from the committed JSON only; the Real-CT run itself cannot be replayed here (local CT shard cache absent).",
    }

    # ---- 5. synthetic context controls ----------------------------------------------------
    sx = json.loads((PACK / "round10_10_synthetic_context_controls.json").read_text(encoding="utf-8"))
    srows = sx["rows"]
    out["synthetic_context_json"] = {
        "n_rows": len(srows),
        "n_parents": len({r["parent_source_id"] for r in srows}),
        "n_regimes": len({r["regime"] for r in srows}),
        "false_supports_recomputed": sum(1 for r in srows if r["context_verified_local_anchor_verdict"] == "SUPPORT" and r["truth_class"] != "CORRECT"),
        "false_contradicts_recomputed": sum(1 for r in srows if r["context_verified_local_anchor_verdict"] == "CONTRADICT" and r["truth_class"] != "WRONG_JUMPED_CENTER"),
        "naive_flank_only_false_supports_on_switched_center": sum(1 for r in srows if r["naive_flank_only_verdict"] == "SUPPORT" and r["regime"].startswith("identical_flanks_switched_center")),
        "verdicts_by_regime": {rg: dict(Counter(r["context_verified_local_anchor_verdict"] for r in srows if r["regime"] == rg)) for rg in sorted({r["regime"] for r in srows})},
        "max_raw_overlap": max(max(r["raw_overlap_counts"].values()) for r in srows),
        "entropy_roots_seen": dict(Counter(r["entropy_tuple"][0] for r in srows)),
        "regimes_containing_a_static_common_field": [rg for rg in sorted({r["regime"] for r in srows}) if "common" in rg],
    }

    # ---- 6. paper-only design: rebuild and compare ----------------------------------------
    design_path = PACK / "round10_10_proposed_validation_design.json"
    committed_design = json.loads(design_path.read_text(encoding="utf-8"))
    try:
        from vesuvius_lab.round10_7_registration import sanitize_json_strict
        from vesuvius_lab.round10_10_registration import build_paper_only_validation_design_v1010

        rebuilt = sanitize_json_strict(build_paper_only_validation_design_v1010())
        rebuilt_txt = json.dumps(rebuilt, indent=2, allow_nan=False) + "\n"
        out["design_json"] = {
            "rebuilt_equals_committed_object": rebuilt == committed_design,
            "rebuilt_bytes_sha256": hashlib.sha256(rebuilt_txt.encode("utf-8")).hexdigest(),
            "committed_sha256": _sha(design_path),
            "status": committed_design.get("status"),
            "reserved_root_spent_flag": committed_design.get("reserved_root_spent_in_10_10"),
        }
    except Exception as exc:  # pragma: no cover
        out["design_json"] = {"rebuild_error": f"{type(exc).__name__}: {exc}", "committed_sha256": _sha(design_path)}

    # ---- 7. hold / governance flags as committed ------------------------------------------
    summ = json.loads((PACK / "round10_10_registration_summary.json").read_text(encoding="utf-8"))
    out["summary_json_top_level_keys"] = sorted(summ.keys())
    sha = G.write_json(G.HERE / "gaal_pack_verification.json", out)
    for k in ("checkout", "digests", "verifier_dependency"):
        print(k, json.dumps(out[k], indent=1)[:1400])
    print("arms", json.dumps(out["proposal_crossed_csv"]["arms"], indent=1))
    print("realct", json.dumps({k: v for k, v in out["realct_context_json"].items() if k != "stage_table_all_32"}, indent=1))
    print("synthetic", json.dumps(out["synthetic_context_json"], indent=1))
    print("design", out["design_json"])
    print("sha256", sha)


if __name__ == "__main__":
    main()
