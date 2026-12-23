"""Stage the full audited 23-segment prize-legal Phase-3 Wave-2 training corpus & benchmarks on Colab.

Builds a strictly zero-leakage 23-segment `ink_9um` training manifest combining:
  - 3 embargoed Phase-1C continuity segments from `/content/ink-dataset-iso8um` + `/content/eval_masks_iso8um`
    (`phercparis4/w00_20231016151002`, `0139/w016_2025010815`, `0139/w029_202601261946`) whose
    `sup_train` masks strictly exclude `val | hardneg` plus a 256-px spatial moat,
  - 8 cached Phase-2 segments from `/content/ink-dataset-p2`
    (`native9/{w035,w040,w041,w044}`, `aligned21/{phercparis4-w01,w05,pherc1667-w023,w029}`), and
  - 12 remaining unique prize-legal `ink_9um` segments staged into `/content/ink-dataset-p3-extra12`
    (`native9/w039`; `aligned21/{pherc0139-w017,w043,pherc1667-w013,w018,w028,w031,phercparis4-w02,w03,w06,w07,w09}`)
    and cached as `phase3_cache/phase3_extra12_ink9um.tar.gz` in the private HF repository.

Enforces `audit_checkpoint_and_manifest_provenance` (0 violations, 0 overlap with held-out
`0841`/`1447`/`0814`/`0009B`, 0 reserved top-1/3 Z Grand Prize scroll voxels).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (
    Path("/content/p3/src"),
    Path("/content/p3/scripts"),
    _SCRIPT_DIR.parent / "src",
    _SCRIPT_DIR,
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from vesuvius_lab.prize_3d_compliance import (
    audit_checkpoint_and_manifest_provenance,
    normalize_scroll_id,
)

P1C_DATA_ROOT = Path(os.environ.get("P1C_DATA_ROOT", "/content/ink-dataset-iso8um"))
P1C_EVAL_MASKS_DIR = Path(os.environ.get("P1C_EVAL_MASKS_DIR", "/content/eval_masks_iso8um"))
P2_DATA_ROOT = Path(os.environ.get("P2_DATA_ROOT", "/content/ink-dataset-p2"))
P3_EXTRA_ROOT = Path(os.environ.get("P3_EXTRA_ROOT", "/content/ink-dataset-p3-extra12"))
MAX_SUP_TILES_ALIGNED = int(os.environ.get("P3_MAX_SUP_TILES", "64"))

QUARANTINED_SCROLL_KEYS: frozenset[str] = frozenset({"pherc0841", "pherc1447", "pherc0814", "pherc0009b"})

P1C_EMBARGOED_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "p1c/phercparis4/w00_20231016151002",
        "catalog_segment_id": "phercparis4-w00",
        "scroll_dir": "phercparis4",
        "scroll_key": "phercparis4",
        "seg_name": "w00_20231016151002",
        "npz_name": "phercparis4__w00_20231016151002.npz",
        "voxel_um": 7.91,
        "is_pooled_highres": False,
        "energy_kev": 54,
    },
    {
        "id": "p1c/0139/w016_2025010815",
        "catalog_segment_id": "pherc0139-w016",
        "scroll_dir": "0139",
        "scroll_key": "pherc0139",
        "seg_name": "w016_2025010815",
        "npz_name": "0139__w016_2025010815.npz",
        "voxel_um": 9.60,
        "is_pooled_highres": True,
        "energy_kev": 78,
    },
    {
        "id": "p1c/0139/w029_202601261946",
        "catalog_segment_id": "pherc0139-w029",
        "scroll_dir": "0139",
        "scroll_key": "pherc0139",
        "seg_name": "w029_202601261946",
        "npz_name": "0139__w029_202601261946.npz",
        "voxel_um": 9.60,
        "is_pooled_highres": True,
        "energy_kev": 78,
    },
)

P2_NATIVE9_SPECS: tuple[tuple[str, str], ...] = (
    ("w035", "pherc0139"),
    ("w040", "pherc0139"),
    ("w041", "pherc0139"),
    ("w044", "pherc0139"),
)

P2_ALIGNED21_SPECS: tuple[tuple[str, str], ...] = (
    ("phercparis4-w01", "phercparis4"),
    ("phercparis4-w05", "phercparis4"),
    ("pherc1667-w023", "pherc1667"),
    ("pherc1667-w029", "pherc1667"),
)

EXTRA12_NATIVE9_SEGMENTS: dict[str, str] = {
    "w039": "PHerc0139/segments/20260302000000-w039_2026030210/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr",
}

EXTRA12_ALIGNED21_SEGMENTS: dict[str, str] = {
    "pherc0139-w017": "PHerc0139/segments/20250108000005-w030_2025010818/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
    "pherc0139-w043": "PHerc0139/segments/20260112000000-w043_2026011217/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr",
    "pherc1667-w013": "PHerc1667/segments/20240304141531-w013_20240304141531_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
    "pherc1667-w018": "PHerc1667/segments/20240304144031-w018_20240304144031_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
    "pherc1667-w028": "PHerc1667/segments/20251208130119-w028_20251208130119156_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
    "pherc1667-w031": "PHerc1667/segments/20251223230000-w031_2025122323_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
    "phercparis4-w02": "PHercParis4/segments/20231031143852/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
    "phercparis4-w03": "PHercParis4/segments/20231106155351/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
    "phercparis4-w06": "PHercParis4/segments/20231210121321/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
    "phercparis4-w07": "PHercParis4/segments/20231007101619/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
    "phercparis4-w09": "PHercParis4/segments/20230929220926/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr",
}

ALLOWED_WAVE2_CHECKPOINTS: tuple[str, ...] = (
    "AlexSychovUN/atlas-mini-h-allowed",
    "scrollprize/g256_compassrope_qknorm_step_781000",
    "incrop-3d-ink/reader-v3.pth",
    "p2_run3_final2400.pth",
    "p2_run4_final2400.pth",
)


def _scroll_key_from_segment_name(seg_name: str) -> str:
    low = seg_name.lower()
    if low.startswith("phercparis4"):
        return "phercparis4"
    if low.startswith("pherc1667"):
        return "pherc1667"
    if low.startswith("pherc0139") or low.startswith("w0"):
        return "pherc0139"
    return normalize_scroll_id(seg_name.split("-")[0])


def build_wave2_manifest_entries(
    *,
    p1c_data_root: Path = P1C_DATA_ROOT,
    p1c_eval_masks_dir: Path = P1C_EVAL_MASKS_DIR,
    p2_data_root: Path = P2_DATA_ROOT,
    p3_extra_root: Path = P3_EXTRA_ROOT,
    require_exists: bool = True,
) -> list[dict[str, Any]]:
    """Assemble and provenance-audit the exact 23-segment Phase-3 Wave-2 training manifest."""
    entries: list[dict[str, Any]] = []

    # 1. 3 embargoed P1C segments (strictly use sup_train excluding val|hardneg + 256px moat).
    for spec in P1C_EMBARGOED_SPECS:
        seg_dir = p1c_data_root / spec["scroll_dir"] / spec["seg_name"]
        zarr_path = seg_dir / f"{spec['seg_name']}.zarr"
        eval_npz = p1c_eval_masks_dir / spec["npz_name"]
        if require_exists:
            if not zarr_path.exists():
                raise FileNotFoundError(f"Missing P1C embargoed zarr: {zarr_path}")
            if not eval_npz.is_file():
                raise FileNotFoundError(f"Missing P1C embargo mask npz: {eval_npz}")
        entries.append(
            {
                "id": spec["id"],
                "catalog_segment_id": spec["catalog_segment_id"],
                "source_kind": "p1c_embargoed",
                "scroll": spec["scroll_key"],
                "scroll_key": spec["scroll_key"],
                "zarr_path": str(zarr_path),
                "eval_npz_path": str(eval_npz),
                "sup_zarr_path": None,
                "ink_zarr_path": None,
                "mid_z": None,
                "voxel_um": float(spec["voxel_um"]),
                "energy_kev": int(spec["energy_kev"]),
                "is_pooled_highres": bool(spec["is_pooled_highres"]),
                "split": "train",
            }
        )

    # 2. 8 cached Phase-2 segments.
    for seg_name, skey in P2_NATIVE9_SPECS:
        seg_dir = p2_data_root / "native9" / seg_name
        surf_zarr = seg_dir / "surface-volume.zarr"
        sup_zarr = seg_dir / f"{seg_name}_supervision_mask.zarr"
        ink_zarr = seg_dir / f"{seg_name}_inklabels.zarr"
        if require_exists and not (surf_zarr.exists() and sup_zarr.exists() and ink_zarr.exists()):
            raise FileNotFoundError(f"Missing P2 native9 segment under {seg_dir}")
        entries.append(
            {
                "id": f"p2/native9/{seg_name}",
                "catalog_segment_id": seg_name,
                "source_kind": "native9",
                "scroll": skey,
                "scroll_key": skey,
                "zarr_path": str(surf_zarr),
                "eval_npz_path": None,
                "sup_zarr_path": str(sup_zarr),
                "ink_zarr_path": str(ink_zarr),
                "mid_z": 14,
                "voxel_um": 9.362,
                "energy_kev": 113,
                "is_pooled_highres": False,
                "split": "train",
            }
        )

    for seg_name, skey in P2_ALIGNED21_SPECS:
        seg_dir = p2_data_root / "aligned21" / seg_name
        surf_zarr = seg_dir / "surface-volume.zarr"
        sup_zarr = seg_dir / f"{seg_name}_supervision_mask.zarr"
        ink_zarr = seg_dir / f"{seg_name}_inklabels.zarr"
        if require_exists and not (surf_zarr.exists() and sup_zarr.exists() and ink_zarr.exists()):
            raise FileNotFoundError(f"Missing P2 aligned21 segment under {seg_dir}")
        entries.append(
            {
                "id": f"p2/aligned21/{seg_name}",
                "catalog_segment_id": seg_name,
                "source_kind": "aligned21",
                "scroll": skey,
                "scroll_key": skey,
                "zarr_path": str(surf_zarr),
                "eval_npz_path": None,
                "sup_zarr_path": str(sup_zarr),
                "ink_zarr_path": str(ink_zarr),
                "mid_z": 10,
                "voxel_um": 9.60 if skey == "phercparis4" else 9.596,
                "energy_kev": 78,
                "is_pooled_highres": True,
                "split": "train",
            }
        )

    # 3. 12 newly staged unique ink_9um segments.
    for seg_name in sorted(EXTRA12_NATIVE9_SEGMENTS):
        skey = _scroll_key_from_segment_name(seg_name)
        seg_dir = p3_extra_root / "native9" / seg_name
        surf_zarr = seg_dir / "surface-volume.zarr"
        sup_zarr = seg_dir / f"{seg_name}_supervision_mask.zarr"
        ink_zarr = seg_dir / f"{seg_name}_inklabels.zarr"
        if require_exists and not (surf_zarr.exists() and sup_zarr.exists() and ink_zarr.exists()):
            raise FileNotFoundError(f"Missing extra12 native9 segment under {seg_dir}")
        entries.append(
            {
                "id": f"extra12/native9/{seg_name}",
                "catalog_segment_id": seg_name,
                "source_kind": "native9",
                "scroll": skey,
                "scroll_key": skey,
                "zarr_path": str(surf_zarr),
                "eval_npz_path": None,
                "sup_zarr_path": str(sup_zarr),
                "ink_zarr_path": str(ink_zarr),
                "mid_z": 14,
                "voxel_um": 9.362,
                "energy_kev": 113,
                "is_pooled_highres": False,
                "split": "train",
            }
        )

    for seg_name in sorted(EXTRA12_ALIGNED21_SEGMENTS):
        skey = _scroll_key_from_segment_name(seg_name)
        seg_dir = p3_extra_root / "aligned21" / seg_name
        surf_zarr = seg_dir / "surface-volume.zarr"
        sup_zarr = seg_dir / f"{seg_name}_supervision_mask.zarr"
        ink_zarr = seg_dir / f"{seg_name}_inklabels.zarr"
        if require_exists and not (surf_zarr.exists() and sup_zarr.exists() and ink_zarr.exists()):
            raise FileNotFoundError(f"Missing extra12 aligned21 segment under {seg_dir}")
        entries.append(
            {
                "id": f"extra12/aligned21/{seg_name}",
                "catalog_segment_id": seg_name,
                "source_kind": "aligned21",
                "scroll": skey,
                "scroll_key": skey,
                "zarr_path": str(surf_zarr),
                "eval_npz_path": None,
                "sup_zarr_path": str(sup_zarr),
                "ink_zarr_path": str(ink_zarr),
                "mid_z": 10,
                "voxel_um": 9.60 if skey == "phercparis4" else 9.596,
                "energy_kev": 78,
                "is_pooled_highres": True,
                "split": "train",
            }
        )

    # Hard anti-leakage & deduplication invariants.
    cat_ids = [e["catalog_segment_id"] for e in entries]
    if len(entries) != 23 or len(set(cat_ids)) != 23:
        raise RuntimeError(f"Expected 23 unique training segments, got {len(entries)} ({len(set(cat_ids))} unique)")
    for e in entries:
        if e["scroll_key"] in QUARANTINED_SCROLL_KEYS:
            raise RuntimeError(f"Leakage violation: quarantined scroll {e['scroll_key']} entered training manifest!")

    findings = audit_checkpoint_and_manifest_provenance(
        ALLOWED_WAVE2_CHECKPOINTS,
        [{"scroll": e["scroll"], "split": e["split"], "label": e["id"]} for e in entries],
    )
    violations = [f for f in findings if not f.compliant]
    if violations:
        msgs = "; ".join(f"{v.code}: {v.message}" for v in violations)
        raise RuntimeError(f"Provenance compliance audit failed ({len(violations)} violations): {msgs}")

    return entries


def _extra12_ready() -> bool:
    for seg_name in EXTRA12_NATIVE9_SEGMENTS:
        if not (P3_EXTRA_ROOT / "native9" / seg_name / "surface-volume.zarr" / "3").exists():
            return False
    for seg_name in EXTRA12_ALIGNED21_SEGMENTS:
        if not (P3_EXTRA_ROOT / "aligned21" / seg_name / "surface-volume.zarr" / "3").exists():
            return False
    return True


def _try_restore_extra12_hf_cache() -> bool:
    if _extra12_ready():
        return True
    repo_id = os.environ.get("VESUVIUS_HF_REPO")
    token = os.environ.get("HF_TOKEN")
    if not repo_id:
        return False
    try:
        from huggingface_hub import hf_hub_download

        tar_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="model",
            filename="phase3_cache/phase3_extra12_ink9um.tar.gz",
            token=token,
        )
        print(f"[p3-stage] Restoring cached extra-12 ink_9um corpus from {repo_id}...", flush=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(path=str(P3_EXTRA_ROOT.parent))
        return _extra12_ready()
    except Exception as exc:
        print(f"[p3-stage] No existing HF phase3_extra12 cache ({exc}); staging 12 segments fresh.", flush=True)
        return False


def _upload_extra12_hf_cache() -> None:
    repo_id = os.environ.get("VESUVIUS_HF_REPO")
    token = os.environ.get("HF_TOKEN")
    if not repo_id or not token:
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if not info.private:
        raise RuntimeError(f"Refusing to upload private training cache to non-private repo {repo_id}")

    cache_tar = Path("/content/phase3_extra12_ink9um.tar.gz")
    print("[p3-stage] Packing extra-12 ink_9um corpus for private HF cache...", flush=True)
    with tarfile.open(cache_tar, "w:gz", compresslevel=3) as tf:
        tf.add(P3_EXTRA_ROOT, arcname=P3_EXTRA_ROOT.name)
    size_gb = cache_tar.stat().st_size / (1024**3)
    print(f"[p3-stage] Packed {cache_tar.name}: {size_gb:.2f} GB; uploading to private {repo_id}...", flush=True)
    api.upload_file(
        path_or_fileobj=str(cache_tar),
        path_in_repo="phase3_cache/phase3_extra12_ink9um.tar.gz",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Cache remaining 12 prize-legal ink_9um training segments (Phase 3 Wave 2)",
    )
    cache_tar.unlink(missing_ok=True)
    print(f"[p3-stage] Uploaded phase3_cache/phase3_extra12_ink9um.tar.gz -> private {repo_id}.", flush=True)


def main(argv: list[str] | None = None) -> int:
    import colab_stage_phase2 as p2_stage

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=Path("/content/runs_p3_w2/phase3_wave2_train_manifest.json"),
    )
    parser.add_argument("--skip-incrop", action="store_true")
    parser.add_argument("--no-upload-cache", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    # 1. Restore cached P1C + P2 segments + flat 0841/1447 + incrop-3d-ink Track-A benchmarks.
    p2_argv = ["--skip-incrop"] if args.skip_incrop else []
    old_argv = sys.argv
    try:
        sys.argv = ["colab_stage_phase2.py", *p2_argv]
        p2_stage.main()
    finally:
        sys.argv = old_argv

    if not P1C_EVAL_MASKS_DIR.exists():
        import colab_stage_isotropic_8um as p1c_stage

        print("[p3-stage] P1C embargo masks absent after phase2_cache restore; staging P1C iso8um segments...", flush=True)
        p1c_stage.main()

    # 2. Restore or stage the remaining 12 unique audited ink_9um segments.
    restored_extra = _try_restore_extra12_hf_cache()
    extra_manifest: dict[str, Any] = {"restored_from_hf_cache": restored_extra}
    if not restored_extra:
        sess = p2_stage._session()
        extra_manifest["native9"] = p2_stage._stage_ink9um_group(
            sess,
            kind="native9",
            hf_label_root="ink_9um/labels/native9-scrollprizeorg-21slices",
            segments=EXTRA12_NATIVE9_SEGMENTS,
            out_group_dir=P3_EXTRA_ROOT / "native9",
            max_tiles=None,
        )
        extra_manifest["aligned21"] = p2_stage._stage_ink9um_group(
            sess,
            kind="aligned21",
            hf_label_root="ink_9um/labels/aligned-scrollprizeorg-21slices",
            segments=EXTRA12_ALIGNED21_SEGMENTS,
            out_group_dir=P3_EXTRA_ROOT / "aligned21",
            max_tiles=MAX_SUP_TILES_ALIGNED,
        )
        if not args.no_upload_cache:
            _upload_extra12_hf_cache()

    # 3. Build and provenance-audit the unified 23-segment manifest.
    entries = build_wave2_manifest_entries(require_exists=True)
    by_scroll: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for e in entries:
        by_scroll[e["scroll_key"]] = by_scroll.get(e["scroll_key"], 0) + 1
        by_source[e["source_kind"]] = by_source.get(e["source_kind"], 0) + 1

    payload = {
        "n_segments": len(entries),
        "by_scroll": by_scroll,
        "by_source": by_source,
        "provenance_violations": 0,
        "extra12_staging": extra_manifest,
        "total_elapsed_s": round(time.time() - t0, 1),
        "segments": entries,
    }
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[p3-stage] Audited 23-segment Wave-2 manifest ready in {payload['total_elapsed_s']}s: "
        f"by_scroll={by_scroll}, by_source={by_source} -> {args.out_manifest}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
