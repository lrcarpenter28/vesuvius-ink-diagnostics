"""Audit the official public `ink_9um` training corpus & Phase-3 checkpoint stack for 3D Ink Prize compliance.

Parses the authoritative 29-segment table from `hf://buckets/scrollprize/datasets/ink_9um/README.md`
(with deterministic offline fallback), links physical segments across multi-energy `native9` (113 keV,
9.362 um) and `aligned21` (78 keV, 2.4 -> 9.60 um) reconstructions, quarantines held-out zero-shot
scrolls (`PHerc0814`, `PHerc0841`, `PHerc1447`, `PHerc0009B`), verifies zero overlap with the 13
reserved Grand Prize scrolls' top-1/3 Z holdout, and audits both allowed and blocked checkpoints via
`vesuvius_lab.prize_3d_compliance`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Sequence

import requests

from vesuvius_lab.prize_3d_compliance import (
    audit_checkpoint_and_manifest_provenance,
    audit_training_region,
    normalize_scroll_id,
)

INK_9UM_README_URL = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/README.md"

DEFAULT_ZERO_SHOT_SCROLLS: tuple[str, ...] = (
    "PHerc0841",
    "PHerc1447",
    "PHerc0814",
    "PHerc0009B",
)

PHASE3_ALLOWED_CHECKPOINTS: tuple[str, ...] = (
    "AlexSychovUN/atlas-mini-h-allowed",
    "scrollprize/g256_compassrope_qknorm_step_781000",
    "incrop-3d-ink/reader-v3.pth",
    "p2_run3_final2400.pth",
    "p2_run4_final2400.pth",
)

PHASE3_BLOCKED_NEGATIVE_CHECKPOINTS: tuple[str, ...] = (
    "Qualzz20/atlas-mini-h",
    "scrollprize/dinovol_v3_9p6um.pt",
    "jeff-sub8/best.pth",
    "whole_gp_pseudo_v1.pth",
)

# Authoritative 29-segment catalog from `hf://buckets/scrollprize/datasets/ink_9um/README.md`
# (24 aligned-scrollprizeorg-21slices + 5 native9-scrollprizeorg-21slices).
OFFICIAL_INK_9UM_CATALOG: tuple[dict[str, Any], ...] = (
    # aligned-scrollprizeorg-21slices (24 segments)
    {
        "source_group": "aligned21",
        "segment_id": "pherc0139-w016",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc0139-w017",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20250108000005-w030_2025010818/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc0139-w028",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20260115000000-w044_2026011522/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc0139-w029",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20260126000000-w045_2026012619/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc0139-w035",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20260317000000-w035_2026031718/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc0139-w039",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20260302000000-w039_2026030210/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc0139-w040",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20250831000000-w040_2025083102/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc0139-w041",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20260108000000-w041_2026010816/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc0139-w043",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20260112000000-w043_2026011217/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc0814-46527",
        "scroll_label": "PHerc. 0814",
        "s3_surface_volume": "PHerc0814/segments/20260226000000-46527_2um_try2/surface-volumes/2.399um-0.22m-78keV-volume-20260309142202.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc1667-w013",
        "scroll_label": "Scroll 1667",
        "s3_surface_volume": "PHerc1667/segments/20240304141531-w013_20240304141531_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc1667-w018",
        "scroll_label": "Scroll 1667",
        "s3_surface_volume": "PHerc1667/segments/20240304144031-w018_20240304144031_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc1667-w023",
        "scroll_label": "Scroll 1667",
        "s3_surface_volume": "PHerc1667/segments/20240304161941-w023_20240304161941_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc1667-w028",
        "scroll_label": "Scroll 1667",
        "s3_surface_volume": "PHerc1667/segments/20251208130119-w028_20251208130119156_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc1667-w029",
        "scroll_label": "Scroll 1667",
        "s3_surface_volume": "PHerc1667/segments/20251212185248-w029_20251212185248662_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "pherc1667-w031",
        "scroll_label": "Scroll 1667",
        "s3_surface_volume": "PHerc1667/segments/20251223230000-w031_2025122323_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.596,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "phercparis4-w00",
        "scroll_label": "PHerc. Paris 4",
        "s3_surface_volume": "PHercParis4/segments/20231016151002/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.600,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "phercparis4-w01",
        "scroll_label": "PHerc. Paris 4",
        "s3_surface_volume": "PHercParis4/segments/20230702185753/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.600,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "phercparis4-w02",
        "scroll_label": "PHerc. Paris 4",
        "s3_surface_volume": "PHercParis4/segments/20231031143852/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.600,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "phercparis4-w03",
        "scroll_label": "PHerc. Paris 4",
        "s3_surface_volume": "PHercParis4/segments/20231106155351/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.600,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "phercparis4-w05",
        "scroll_label": "PHerc. Paris 4",
        "s3_surface_volume": "PHercParis4/segments/20231012184424/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.600,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "phercparis4-w06",
        "scroll_label": "PHerc. Paris 4",
        "s3_surface_volume": "PHercParis4/segments/20231210121321/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.600,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "phercparis4-w07",
        "scroll_label": "PHerc. Paris 4",
        "s3_surface_volume": "PHercParis4/segments/20231007101619/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.600,
        "is_pooled_highres": True,
    },
    {
        "source_group": "aligned21",
        "segment_id": "phercparis4-w09",
        "scroll_label": "PHerc. Paris 4",
        "s3_surface_volume": "PHercParis4/segments/20230929220926/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
        "energy_kev": 78,
        "effective_voxel_um": 9.600,
        "is_pooled_highres": True,
    },
    # native9-scrollprizeorg-21slices (5 segments, PHerc. 0139 native 9.362 um 113 keV)
    {
        "source_group": "native9",
        "segment_id": "w035",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20260317000000-w035_2026031718/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "energy_kev": 113,
        "effective_voxel_um": 9.362,
        "is_pooled_highres": False,
    },
    {
        "source_group": "native9",
        "segment_id": "w039",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20260302000000-w039_2026030210/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "energy_kev": 113,
        "effective_voxel_um": 9.362,
        "is_pooled_highres": False,
    },
    {
        "source_group": "native9",
        "segment_id": "w040",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20250831000000-w040_2025083102/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "energy_kev": 113,
        "effective_voxel_um": 9.362,
        "is_pooled_highres": False,
    },
    {
        "source_group": "native9",
        "segment_id": "w041",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20260108000000-w041_2026010816/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "energy_kev": 113,
        "effective_voxel_um": 9.362,
        "is_pooled_highres": False,
    },
    {
        "source_group": "native9",
        "segment_id": "w044",
        "scroll_label": "PHerc. 0139",
        "s3_surface_volume": "PHerc0139/segments/20260115000000-w044_2026011522/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
        "energy_kev": 113,
        "effective_voxel_um": 9.362,
        "is_pooled_highres": False,
    },
)


def parse_ink_9um_readme(markdown_text: str) -> list[dict[str, Any]]:
    """Parse segment table rows from the official `ink_9um/README.md`."""
    rows: list[dict[str, Any]] = []
    current_group = "aligned21"
    row_re = re.compile(
        r"^\|\s*([^|\s]+)\s*\|\s*([^|]+?)\s*\|\s*\[[^\]]+\]\([^#]+#([^)]+?)/?\)\s*\|$"
    )
    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if "Native 9.362" in line:
            current_group = "native9"
            continue
        if "Aligned public 2.399" in line:
            current_group = "aligned21"
            continue
        m = row_re.match(line)
        if not m:
            continue
        seg_id, scroll_label, s3_path = m.group(1).strip(), m.group(2).strip(), m.group(3).strip().rstrip("/")
        if seg_id.lower() == "segment":
            continue
        is_native9 = current_group == "native9" or "9.362um" in s3_path
        rows.append(
            {
                "source_group": "native9" if is_native9 else "aligned21",
                "segment_id": seg_id,
                "scroll_label": scroll_label,
                "s3_surface_volume": s3_path,
                "energy_kev": 113 if is_native9 else 78,
                "effective_voxel_um": 9.362 if is_native9 else (9.600 if "2.4um" in s3_path else 9.596),
                "is_pooled_highres": not is_native9,
            }
        )
    return rows


def _extract_scroll_and_physical_id(entry: dict[str, Any]) -> tuple[str, str, str]:
    s3_rel = str(entry["s3_surface_volume"]).strip("/")
    parts = s3_rel.split("/")
    scroll_dir = parts[0]
    scroll_key = normalize_scroll_id(scroll_dir)
    if "/segments/" in f"/{s3_rel}":
        seg_dir = s3_rel.split("/segments/", 1)[1].split("/", 1)[0]
    else:
        seg_dir = str(entry["segment_id"])
    physical_segment_id = f"{scroll_key}:{seg_dir}"
    return scroll_dir, scroll_key, physical_segment_id


def build_phase3_training_catalog(
    *,
    fetch_remote: bool = True,
    zero_shot_scrolls: Sequence[str] = DEFAULT_ZERO_SHOT_SCROLLS,
    allowed_checkpoints: Sequence[str] = PHASE3_ALLOWED_CHECKPOINTS,
    negative_checkpoints: Sequence[str] = PHASE3_BLOCKED_NEGATIVE_CHECKPOINTS,
) -> dict[str, Any]:
    """Audit all `ink_9um` segments and Phase-3 checkpoints against `prize_3d_compliance`."""
    raw_entries: list[dict[str, Any]] = [dict(e) for e in OFFICIAL_INK_9UM_CATALOG]
    remote_status: dict[str, Any] = {"fetched": False, "matched_builtin": None, "remote_count": None}

    if fetch_remote:
        try:
            resp = requests.get(INK_9UM_README_URL, timeout=20)
            resp.raise_for_status()
            parsed = parse_ink_9um_readme(resp.text)
            if parsed:
                builtin_keys = {(e["source_group"], e["segment_id"], e["s3_surface_volume"]) for e in raw_entries}
                remote_keys = {(e["source_group"], e["segment_id"], e["s3_surface_volume"]) for e in parsed}
                remote_status = {
                    "fetched": True,
                    "url": INK_9UM_README_URL,
                    "remote_count": len(parsed),
                    "matched_builtin": builtin_keys == remote_keys,
                }
                raw_entries = parsed
        except Exception as exc:
            remote_status = {"fetched": False, "error": f"{type(exc).__name__}: {exc}", "fallback_used": True}

    zero_shot_keys = {normalize_scroll_id(s) for s in zero_shot_scrolls}

    enriched: list[dict[str, Any]] = []
    upper_z_findings: list[dict[str, Any]] = []
    for entry in raw_entries:
        scroll_dir, scroll_key, physical_id = _extract_scroll_and_physical_id(entry)
        finding = audit_training_region(
            scroll_dir,
            0,
            100000,
            label=f"{entry['source_group']}/{entry['segment_id']}",
        )
        if not finding.compliant or finding.code != "NON_RESERVED_SCROLL":
            raise AssertionError(
                f"Segment {entry['segment_id']} ({scroll_dir}) failed reserved-scroll check: {finding.to_dict()}"
            )
        upper_z_findings.append(finding.to_dict())
        enriched.append(
            {
                **entry,
                "scroll_dir": scroll_dir,
                "scroll_key": scroll_key,
                "physical_segment_id": physical_id,
                "reserved_scroll_check": finding.code,
                "is_zero_shot_quarantined": scroll_key in zero_shot_keys,
            }
        )

    quarantined_heldout_segments: list[dict[str, Any]] = []
    train_candidates: list[dict[str, Any]] = []
    for item in enriched:
        if item["is_zero_shot_quarantined"]:
            quarantined_heldout_segments.append({**item, "assigned_split": "validation"})
        else:
            train_candidates.append({**item, "assigned_split": "train"})

    # Deduplicate physical segments across multi-energy reconstructions, preferring native9 (113 keV, 9.362 um).
    by_physical: dict[str, list[dict[str, Any]]] = {}
    for item in train_candidates:
        by_physical.setdefault(item["physical_segment_id"], []).append(item)

    deduped_primary_train_segments: list[dict[str, Any]] = []
    paired_multi_energy_train_twins: list[dict[str, Any]] = []

    for phys_id in sorted(by_physical):
        group = by_physical[phys_id]
        group_sorted = sorted(
            group,
            key=lambda e: (0 if e["source_group"] == "native9" else 1, e["segment_id"]),
        )
        primary = dict(group_sorted[0])
        if len(group_sorted) > 1:
            primary["paired_twin_segments"] = [
                f"{g['source_group']}/{g['segment_id']}" for g in group_sorted[1:]
            ]
        deduped_primary_train_segments.append(primary)

        for twin in group_sorted[1:]:
            twin_rec = dict(twin)
            twin_rec["primary_native_twin"] = f"{primary['source_group']}/{primary['segment_id']}"
            paired_multi_energy_train_twins.append(twin_rec)

    # Assemble synthetic dataset manifests (split by scroll + source_group) for provenance auditing.
    manifest_datasets: list[dict[str, Any]] = []
    grouped_train: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in deduped_primary_train_segments:
        grouped_train.setdefault((item["scroll_dir"], item["source_group"]), []).append(item)
    for (scroll_dir, src_grp), items in sorted(grouped_train.items()):
        manifest_datasets.append(
            {
                "split": "train",
                "scroll": scroll_dir,
                "sampling_scroll": scroll_dir,
                "source_group": src_grp,
                "segments": [i["segment_id"] for i in items],
                "sampling_physical_segment_keys": {i["segment_id"]: i["physical_segment_id"] for i in items},
            }
        )
    for item in quarantined_heldout_segments:
        manifest_datasets.append(
            {
                "split": "validation",
                "scroll": item["scroll_dir"],
                "sampling_scroll": item["scroll_dir"],
                "source_group": item["source_group"],
                "segments": [item["segment_id"]],
                "sampling_physical_segment_keys": {item["segment_id"]: item["physical_segment_id"]},
            }
        )

    allowed_findings = audit_checkpoint_and_manifest_provenance(
        allowed_checkpoints,
        manifest_datasets,
        claim_zero_shot_scrolls=zero_shot_scrolls,
    )
    allowed_violations = [f.to_dict() for f in allowed_findings if not f.compliant]

    negative_findings = audit_checkpoint_and_manifest_provenance(
        negative_checkpoints,
        [],
        claim_zero_shot_scrolls=zero_shot_scrolls,
    )
    negative_rejected = [f.to_dict() for f in negative_findings if not f.compliant]
    if len(negative_rejected) != len(negative_checkpoints):
        raise AssertionError(
            f"Negative checkpoint self-test expected {len(negative_checkpoints)} rejections, got {len(negative_rejected)}"
        )

    scroll_counts: dict[str, int] = {}
    for item in deduped_primary_train_segments:
        key_label = f"{item['scroll_dir']}:{item['source_group']}"
        scroll_counts[key_label] = scroll_counts.get(key_label, 0) + 1

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "remote_check": remote_status,
        "summary": {
            "total_catalog_segments": len(enriched),
            "deduped_primary_train_count": len(deduped_primary_train_segments),
            "paired_multi_energy_twin_count": len(paired_multi_energy_train_twins),
            "quarantined_heldout_count": len(quarantined_heldout_segments),
            "train_breakdown_by_scroll_and_source": scroll_counts,
            "allowed_provenance_violations": len(allowed_violations),
            "negative_blocked_self_test_passed": len(negative_rejected) == len(negative_checkpoints),
            "all_compliant": (len(allowed_violations) == 0 and len(negative_rejected) == len(negative_checkpoints)),
        },
        "zero_shot_quarantined_scrolls": list(zero_shot_scrolls),
        "deduped_primary_train_segments": deduped_primary_train_segments,
        "paired_multi_energy_train_twins": paired_multi_energy_train_twins,
        "quarantined_heldout_segments": quarantined_heldout_segments,
        "allowed_checkpoint_and_manifest_findings": [f.to_dict() for f in allowed_findings],
        "negative_checkpoint_blocklist_findings": [f.to_dict() for f in negative_findings],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit public ink_9um segments and Phase-3 checkpoints against 3D Ink Prize compliance rules."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live HF README fetch and audit the embedded official 29-segment table.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/phase3_3d_scout/phase3_training_catalog.json"),
        help="Output JSON path (default: data/phase3_3d_scout/phase3_training_catalog.json).",
    )
    args = parser.parse_args(argv)

    report = build_phase3_training_catalog(fetch_remote=not args.offline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    print(
        f"[audit] total={s['total_catalog_segments']} "
        f"deduped_train={s['deduped_primary_train_count']} "
        f"paired_twins={s['paired_multi_energy_twin_count']} "
        f"quarantined_heldout={s['quarantined_heldout_count']} "
        f"violations={s['allowed_provenance_violations']} "
        f"negative_self_test={s['negative_blocked_self_test_passed']} "
        f"remote={report['remote_check']}",
        flush=True,
    )
    print(f"[audit] Breakdown: {s['train_breakdown_by_scroll_and_source']}", flush=True)
    print(f"[audit] Wrote catalog: {args.out}", flush=True)
    if not s["all_compliant"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
