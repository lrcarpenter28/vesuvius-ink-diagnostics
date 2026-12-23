"""Writes `audit_manifest.json` for Gaal's Round 10.10 review directory (Note 004 section 4, item 4).

Records, for every file in this directory: SHA-256, size and role; plus the runtime, the seed policy, the
world-primitive provenance, the exact commands, the repository state (HEAD and whether any tracked file
differs from it), the test-suite outcome and the coordinate-free check.  Nothing outside this directory
is written.
"""

from __future__ import annotations

import datetime as _dt
import inspect
import json
import subprocess
from pathlib import Path

import gaal_probe_common as G

RT = G.assert_governed_runtime()
CV, PROV = G.install_world_primitives()

from vesuvius_lab.round10_10_registration import assert_round10_10_dir_coordinate_free  # noqa: E402

EXPECTED_HEAD = "893d2b46fe5d8c77e6f446e578fc2d6d38ec8b01"
PREFIX = "OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B -W error::RuntimeWarning "
# The five tokens the repository helper forbids, assembled from fragments so that no file in this directory -
# this one included - contains any of them literally.  `main` checks the list against the helper's source.
FORBIDDEN = ("s3" + "://", "vesuvius-challenge" + "-open-data", "vol_origin" + "_zyx", "global" + "_zyx", "valid" + "_origins")
# The one tracked file the brief asks this review to change (Note 004 section 5, item 3).
ALLOWED_TRACKED_CHANGES = {"scratch/fellowship/FELLOWSHIP_INDEX.md"}

PROBES = [
    {"id": "pack_verification", "script": "verify_round10_10_pack.py", "command": PREFIX + "verify_round10_10_pack.py", "outputs": ["gaal_pack_verification.json"], "inputs": "committed pack only", "new_random_draws": False},
    {"id": "committed_rows_audit", "script": "gaal_committed_rows_audit.py", "command": PREFIX + "gaal_committed_rows_audit.py", "outputs": ["gaal_committed_rows_audit.json"], "inputs": "committed CSV + summary JSON only", "new_random_draws": False},
    {"id": "grid_scale_bias", "script": "gaal_grid_scale_bias.py", "command": PREFIX + "gaal_grid_scale_bias.py", "outputs": ["gaal_grid_scale_bias.json"], "inputs": "committed CSV; re-derives the committed development geometry angles (already-spent entropy, read-only)", "new_random_draws": False},
    {"id": "design_audit", "script": "gaal_design_audit.py", "command": PREFIX + "gaal_design_audit.py", "outputs": ["gaal_design_audit.json"], "inputs": "committed design JSON + CSV; the 24-parent screen is NOT executed", "new_random_draws": False},
    {"id": "probe00_standin_parity", "script": "probe00_standin_parity_vs_committed.py", "command": PREFIX + "probe00_standin_parity_vs_committed.py", "outputs": ["probe00_standin_parity_vs_committed.json"], "inputs": "replays the two texture-free committed materials from already-spent development entropy", "new_random_draws": False},
    {"id": "probe01_block_S", "script": "probe01_flat_battery.py", "command": PREFIX + "probe01_flat_battery.py --block S --worlds 6 --arms exp1010 m2veto --workers 6", "outputs": ["probe01_blockS_rows.csv", "probe01_blockS_summary.json"], "namespace": 10696002, "new_random_draws": True},
    {"id": "probe01_block_T", "script": "probe01_flat_battery.py", "command": PREFIX + "probe01_flat_battery.py --block T --worlds 8 --arms exp1010 --workers 6", "outputs": ["probe01_blockT_rows.csv", "probe01_blockT_summary.json"], "namespace": 10696004, "new_random_draws": True},
    {"id": "probe01_block_R", "script": "probe01_flat_battery.py", "command": PREFIX + "probe01_flat_battery.py --block R --worlds 8 --arms exp1010 --workers 6", "outputs": ["probe01_blockR_rows.csv", "probe01_blockR_summary.json"], "namespace": 10696001, "source_ids": "0-7", "new_random_draws": True},
    {"id": "probe02_context_verifier", "script": "probe02_context_verifier.py", "command": PREFIX + "probe02_context_verifier.py --parents 16 --family F3_voronoi_cellular --out probe02_context_verifier_F3.json   (and the same with F4_bandpass_warped / _F4.json)", "outputs": ["probe02_context_verifier_F3.json", "probe02_context_verifier_F4.json"], "namespace": 10696005, "new_random_draws": True},
    {"id": "probe03_block_M", "script": "probe03_mixture_battery.py", "command": PREFIX + "probe03_mixture_battery.py --worlds 6 --workers 6", "outputs": ["probe03_blockM_rows.csv", "probe03_blockM_summary.json"], "namespace": 10696008, "new_random_draws": True},
    {"id": "probe04_lattice_phase", "script": "probe04_station1_lattice_phase.py", "command": PREFIX + "probe04_station1_lattice_phase.py --worlds 4", "outputs": ["probe04_station1_lattice_phase.json"], "namespace": 10696006, "new_random_draws": True},
    {"id": "probe05_affine_proposals", "script": "probe05_affine_proposals.py", "command": PREFIX + "probe05_affine_proposals.py --worlds 8 --workers 6", "outputs": ["probe05_affine_proposals.json"], "namespace": 10696010, "new_random_draws": True},
    {"id": "probe06_amplification", "script": "probe06_static_common_amplification.py", "command": PREFIX + "probe06_static_common_amplification.py --world-start 8 --world-stop 24 --workers 6", "outputs": ["probe06_static_common_amplification_rows.csv", "probe06_static_common_amplification_summary.json"], "namespace": 10696001, "source_ids": "8-23", "new_random_draws": True},
    {"id": "probe07_anchor_dissection", "script": "probe07_anchor_dissection.py", "command": PREFIX + "probe07_anchor_dissection.py", "outputs": ["probe07_anchor_dissection.json"], "namespace": 10696001, "source_ids": "4 (replay of the Block R volume)", "new_random_draws": False},
    {"id": "probe08_pinch_fold_vs_lattice_phase", "script": "probe08_pinch_fold_vs_lattice_phase.py", "command": PREFIX + "probe08_pinch_fold_vs_lattice_phase.py --worlds 8 --workers 6", "outputs": ["probe08_pinch_fold_vs_lattice_phase.json"], "namespace": 10696011, "new_random_draws": True},
    {"id": "probe09_m2_veto_on_false_supports", "script": "probe09_m2_veto_on_false_supports.py", "command": PREFIX + "probe09_m2_veto_on_false_supports.py", "outputs": ["probe09_m2_veto_on_false_supports.json"], "namespace": 10696001, "source_ids": "4 and 20 (replay of the block R and probe06 volumes behind the three false SUPPORTs, both directions, with the M2-veto arm)", "new_random_draws": False},
    {"id": "pooled_fresh_world_tabulation", "script": "gaal_pooled_fresh_world_tabulation.py", "command": PREFIX + "gaal_pooled_fresh_world_tabulation.py", "outputs": ["gaal_pooled_fresh_world_tabulation.json"], "inputs": "this directory's block R / S / T and probe06 row CSVs, plus the committed proposal-crossed CSV (read-only) for the retention and gate-routing comparisons", "new_random_draws": False},
    {"id": "review_figures", "script": "gaal_review_figures.py", "command": PREFIX + "gaal_review_figures.py", "outputs": ["gaal_review_figures.json"], "inputs": "committed Real-CT context JSON and proposal-crossed CSV (read-only, aggregates only), plus this directory's block R / probe06 row CSVs and probe02 JSONs", "new_random_draws": False},
]
ROLES = {
    "gaal_probe_common.py": "shared harness: governed-runtime assertion, audit-root RNG spawner with a hard block on the reserved root, strict JSON writer",
    "gaal_standin_world_primitives.py": "labelled stand-in for the gitignored Co-Scientist verifier's world primitives (injected in-process only)",
    "gaal_flat_battery_lib.py": "flat-world builders following the committed flat worker recipe (blocks R / S / T)",
    "write_audit_manifest.py": "this manifest writer",
    "GAAL_ROUND10_10_REVIEW.md": "the full written review that Fellowship Note 005 summarises",
}


def _git(*args: str) -> str:
    # rstrip only: `git status --porcelain` lines start with a two-character status that may be a space.
    return subprocess.run(["git", "-C", str(G.REPO_ROOT), *args], capture_output=True, text=True, check=True).stdout.rstrip()


def main() -> None:
    here = G.HERE
    assert_round10_10_dir_coordinate_free(here)  # the repository's own check (.md / .json / .csv / .txt)
    helper_src = inspect.getsource(assert_round10_10_dir_coordinate_free)
    assert all(repr(t)[1:-1] in helper_src for t in FORBIDDEN), "token list out of step with the repository helper"
    # Stricter than the helper: every file of every type in this directory, the Python sources included.
    any_hits = {}
    for p in sorted(here.iterdir()):
        if p.is_file() and p.name != "audit_manifest.json":
            txt = p.read_text(encoding="utf-8", errors="replace")
            hit = [i for i, t in enumerate(FORBIDDEN) if t in txt]
            if hit:
                any_hits[p.name] = hit
    assert not any_hits, f"forbidden token(s) present: {any_hits}"
    fellowship = G.REPO_ROOT / "scratch" / "fellowship"
    note_hits = {p.name: [i for i, t in enumerate(FORBIDDEN) if t in p.read_text(encoding="utf-8")] for p in sorted(fellowship.glob("005_*.md"))}
    assert not any(note_hits.values()), f"forbidden token(s) in Note 005: {note_hits}"

    head = _git("rev-parse", "HEAD")
    tracked_dirty = _git("status", "--porcelain", "--untracked-files=no")
    tracked_changed = sorted(ln[3:].strip() for ln in tracked_dirty.splitlines() if ln.strip())
    assert set(tracked_changed) <= ALLOWED_TRACKED_CHANGES, f"unexpected tracked change(s): {tracked_changed}"
    untracked = [ln[3:] for ln in _git("status", "--porcelain", "--untracked-files=all").splitlines() if ln.startswith("??")]

    outputs_expected = sorted({o for p in PROBES for o in p["outputs"]})
    files = {}
    for p in sorted(here.iterdir()):
        if not p.is_file() or p.name == "audit_manifest.json":
            continue
        role = ROLES.get(p.name)
        if role is None:
            owner = [q["id"] for q in PROBES if p.name == q["script"] or p.name in q["outputs"]]
            role = ("probe script" if p.suffix == ".py" else "probe output") + (f" ({', '.join(owner)})" if owner else "")
        files[p.name] = {"sha256": G.sha256_file(p), "bytes": p.stat().st_size, "role": role}
    missing = [o for o in outputs_expected if o not in files]

    manifest = {
        "schema_version": "gaal_round10_10_review_audit_manifest_v1",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "author": "Gaal (independent reviewer, Fellowship Note 005)",
        "reviewed_pack": {"path": "reports/round10_10_registration/", "manifest_sha256": "8873171d57fd74b1f9405e552cb1c5b8bc427401191eed5d83183917818c6c00"},
        "cloud_cu_spent": 0.0,
        "gpu_used": False,
        "fresh_validation_sources_spent": 0,
        "validation_screen_executed": False,
        "reserved_validation_root_1070000_unused": True,
        "reserved_root_enforcement": "gaal_probe_common.spawn_gaal_rngs raises if 1070000 appears in any position of an entropy tuple; no script in this directory passes it to SeedSequence",
        "seed_policy": {
            "audit_root": G.GAAL_AUDIT_ROOT,
            "namespaces_used": {
                "10696001": "block R (source ids 0-7), probe06 (source ids 8-23), probe07 (replay of block R source id 4), probe09 (replay of source ids 4 and 20)",
                "10696002": "block S",
                "10696004": "block T",
                "10696005": "probe02",
                "10696006": "probe04",
                "10696008": "probe03 (constant defined in the probe)",
                "10696010": "probe05 (constant defined in the probe)",
                "10696011": "probe08 (constant defined in the probe)",
            },
            "namespaces_defined_but_not_referenced_by_any_script_here": [10696003, 10696007, 10696009],
            "smoke_runs_note": "each probe was smoke-run on its first one or two source ids before the full run, from the same namespace; smoke outputs were written outside the repository and are not evidence",
            "already_spent_development_entropy_replayed_read_only": "[1060000, 10601, j, 0] in probe00 and gaal_grid_scale_bias (parity / geometry replay of committed worlds; no new draw)",
        },
        "repository": {
            "head": head,
            "head_matches_expected": head == EXPECTED_HEAD,
            "tracked_files_modified": tracked_changed,
            "tracked_files_modified_note": "the Fellowship index is the only tracked file this review changes, by additions only, as Note 004 section 5 item 3 asks; every historical report, pack, Return/ directory and Notes 001-004 are byte-identical to HEAD",
            "untracked_paths_created_by_this_review": sorted(u for u in untracked if u.startswith(("reports/round10_10_gaal_review/", "scratch/fellowship/005_"))),
            "commits_or_pushes_made": False,
        },
        "runtime": RT,
        "world_primitives": PROV,
        "villa_reference": {
            "villa_head_consulted": "431ad96f5dd924a397c47aa257e92afa0ccd26b3",
            "file": "SCROLL_ANATOMY.md",
            "how": "read from the public upstream ScrollPrize/villa at the pinned commit, because external/villa/ is not part of this checkout; no upstream code was run and nothing was copied into the repository",
            "used_for": "section 6 of GAAL_ROUND10_10_REVIEW.md (Fork 1), as AGENTS.md requires before any surface hypothesis",
        },
        "standin_scope_note": (
            "The Co-Scientist verifier (`ct_alignment_verifier.py`, pinned 7d708765...d8f9 in the 10.5-10.8 manifests) lives in a gitignored "
            "Return/ directory and is absent from the GitHub checkout. The stand-in reproduces 2,880 / 2,880 committed rows exactly on the two "
            "texture-free materials (probe00). Its textures are NEW families, so textured results are fresh evidence on a different generator, "
            "not replays of committed rows; every script uses the untouched verifier automatically when it is present with the pinned digest."
        ),
        "in_process_wrappers_disclosed": {
            "probe03 / probe06": "replace or filter `gaal_flat_battery_lib.build_world` inside worker processes",
            "probe04": "wraps `_estimate_defensible_3d_nuisances_v108` to record intermediates (FROZEN rows return the committed result unchanged) and, for COUNTERFACTUAL rows only, skips the lateral-correlation inflation",
            "probe07": "wraps `check_physical_anchor_total_map_consistency` to capture its arguments and re-calls the committed function with a modified `theta_phys`",
            "probe08": "reuses probe04's two estimator wrappers (FROZEN pass-through everywhere; COUNTERFACTUAL at half-voxel phase only)",
            "repository_files_modified": False,
        },
        "test_suite": {
            "command": PREFIX + "-m pytest -v -p no:cacheprovider tests/test_round10_10_context_and_physical_anchor.py",
            "outcome": "5 failed, 4 passed",
            "passed": ["test_reserved_validation_root_1070000_hard_blocked", "test_ray_filt_with_telemetry_exact_loss_accounting", "test_paper_only_validation_design_v1010_exact_balance_and_unspent_root", "test_coordinate_free_assertion_blocks_forbidden_tokens"],
            "failed": {
                "test_exp1010_blocks_common80_var_nonzero_proposals_and_preserves_valid18": "FileNotFoundError: untouched Co-Scientist verifier missing (gitignored Return/)",
                "test_physical_anchor_exact_affine_inverse_and_degenerate_weak_unchecked_exits": "FileNotFoundError: untouched Co-Scientist verifier missing (gitignored Return/)",
                "test_synthetic_switched_center_controls_zero_overlap_and_trap_blocked": "FileNotFoundError: untouched Co-Scientist verifier missing (gitignored Return/)",
                "test_deduplicated_air_lag_decomposition_exact_identity_and_counts": "ModuleNotFoundError: No module named 'torch' (raised at import of scripts/local_replay_wave10_targets.py, before the data-absent skip)",
                "test_historical_10_9_manifests_and_review_untouched": "FileNotFoundError: reports/round10_9_ada_review/audit_manifest.json (gitignored folder)",
            },
        },
        "coordinate_free_check": {
            "repository_helper": "assert_round10_10_dir_coordinate_free(reports/round10_10_gaal_review) passed before and after this manifest was written",
            "token_list": "the five tokens in that helper's source (not repeated here, so that this file stays clean under the same check)",
            "stricter_all_file_types_scan_of_this_directory": "passed: no file of any type contains any of the five tokens",
            "fellowship_note_005_scan": {k: "clean" for k in note_hits} or "note not yet written when this manifest was generated",
        },
        "probes": PROBES,
        "expected_outputs_missing": missing,
        "files": files,
    }
    sha = G.write_json(here / "audit_manifest.json", manifest)
    assert_round10_10_dir_coordinate_free(here)  # again, now that the manifest itself is in the directory
    print(json.dumps({k: manifest[k] for k in ("generated_utc", "repository", "expected_outputs_missing")}, indent=1))
    print(len(files), "files recorded | audit_manifest.json sha256", sha)


if __name__ == "__main__":
    main()
