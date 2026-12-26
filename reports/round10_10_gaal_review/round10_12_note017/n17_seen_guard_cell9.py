"""Note 017, the regression check of section 6.7: why two replayed slots differ from the digests the stage recorded.

The replay of `n17_seen_guard.py` rebuilt 2,242 seen slots of 1069700|10697005 with the builder of Note 016 and found two in
which every observation differs from what Stage 3 recorded.  Both are slots of cell 9.  This script rebuilds the two again,
says for each observation which of the compared fields differ, and reads the two flags the hardening patch of Note 016 added
(Decisions 30 and 31: the displaced proposals of cell 9 are trimmed against the fit voxels).  It draws nothing new: the two
slots are seen worlds, rebuilt from the stage's own seed sequences.  0.00 CU.

    python -B -W error::RuntimeWarning n17_seen_guard_cell9.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
for p in (HERE, REVIEW, REVIEW / "round10_11_note013", REVIEW / "round10_11_note015"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import n17_seen_guard as SG  # noqa: E402
import n17_seen_rules_bothdir as RB  # noqa: E402

OUT = HERE / "n17_seen_guard_cell9.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    import gaal_probe_common as G
    import n13_stage3a as S3
    import n17_partd as P
    from vesuvius_lab import round10_11_v2_builder as v2b

    G.assert_governed_runtime()
    rows = [r for path, schema in RB.TABLES for r in RB.read_table(path, schema)]
    tasks = SG.tasks_from(rows)
    ledger = json.loads((HERE / "n17_seen_guard_run_ledger.json").read_text(encoding="utf-8"))
    differing = [tuple(t) for t in ledger["slots_with_a_differing_observation"]]
    slots = []
    for task in tasks:
        parent, family, pitch, cell, need, expected = task
        if (int(parent), str(family), float(pitch), int(cell)) not in {(int(a), str(b), float(c), int(d)) for a, b, c, d in differing}:
            continue
        prow = v2b.build_validation_schedule_v2_schedule_b()[int(parent)]
        obs = v2b.materialize_v2_cell_observations(prow, family, int(cell), float(pitch), root_ns=SG.SEEN_ROOT, experiment_ns=SG.SEEN_NS, texture_backend=P.TEXTURE_BACKEND)
        per_obs = []
        for j, (o, e) in enumerate(zip(obs, expected)):
            per_obs.append({"observation": j,
                            "index_equal": bool(int(e[0]) == j), "direction_equal": bool(str(o.direction) == e[1]), "volume_digest_equal": bool(str(o.volume_sha256_16) == e[2]),
                            "observation_digest_equal": bool(S3._obs_digest(o) == e[3]), "subcase_label_equal": bool(str(o.subcase_label) == e[4]),
                            "mask_trimmed_for_fit_overlap": bool(getattr(o, "mask_trimmed_for_fit_overlap")), "n_fit_overlap_pixels_trimmed": int(getattr(o, "n_fit_overlap_pixels_trimmed"))})
        decided = sorted({(lay, r[f"{lay}_verdict"]) for r in rows for lay in SG.LAYERS
                          if (int(r["parent_idx"]), str(r["family"]), float(r["pitch_um"]), int(r["cell"])) == (int(parent), str(family), float(pitch), int(cell)) and r[f"{lay}_verdict"] in SG.DECISIONS})
        slots.append({"slot_[parent, family, pitch, cell]": [int(parent), str(family), float(pitch), int(cell)], "observations": len(obs), "observations_the_stage_recorded": len(expected),
                      "by_observation": per_obs,
                      "fields_that_differ_anywhere": sorted({k[:-6] for q in per_obs for k in q if k.endswith("_equal") and not q[k]}),
                      "observations_flagged_as_trimmed": sum(1 for q in per_obs if q["mask_trimmed_for_fit_overlap"]),
                      "committed_decisions_in_the_slot_[layer, verdict]": [list(x) for x in decided]})
    all_cell9 = all(int(s["slot_[parent, family, pitch, cell]"][3]) == 9 for s in slots)
    only_obs_digest = all(s["fields_that_differ_anywhere"] == ["observation_digest"] for s in slots)
    all_trimmed = all(s["observations_flagged_as_trimmed"] == s["observations"] for s in slots)
    layers_deciding = sorted({x[0] for s in slots for x in s["committed_decisions_in_the_slot_[layer, verdict]"]})
    doc = {"what": "Note 017, section 6.7: the two replayed slots whose observations differ from the digests Stage 3 recorded, field by field. Seen worlds of 1069700|10697005 rebuilt from the stage's seed sequences; "
                   "nothing new is drawn. 0.00 CU.",
           "slots_the_replay_found_differing": len(differing), "slots_looked_at": len(slots), "every_one_is_a_slot_of_cell_9": bool(all_cell9),
           "the_only_field_that_differs_is_the_observation_digest": bool(only_obs_digest), "every_observation_of_them_carries_the_trim_flag_of_note_016": bool(all_trimmed),
           "layers_with_a_committed_decision_in_these_slots": layers_deciding,
           "reading": "The builder of Note 016 trims the displaced proposals of cell 9 against the fit voxels (Decisions 30 and 31); Stage 3 ran before that patch. The volumes are the same, digest for digest; "
                      "the masks of the observations are not, so the observation digest differs.",
           "slots": slots,
           "builder_sha256": sha(Path(v2b.__file__)), "builder_is_the_one_of_note_016": bool(sha(Path(v2b.__file__)) == RB.BUILDER_SHA256_OF_NOTE_016),
           "run_ledger_sha256": sha(HERE / "n17_seen_guard_run_ledger.json"), "script_sha256": sha(Path(__file__)),
           "written_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "slots"}, indent=1))
    for s in slots:
        print(s["slot_[parent, family, pitch, cell]"], s["fields_that_differ_anywhere"], s["observations_flagged_as_trimmed"], s["committed_decisions_in_the_slot_[layer, verdict]"],
              [q["n_fit_overlap_pixels_trimmed"] for q in s["by_observation"]])


if __name__ == "__main__":
    main()
