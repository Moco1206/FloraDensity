"""Subset-first downloader for FloraDensity (TPC-268 samples + LOCA weights).

Downloads:
1. `tpc268_annotations.json` (~64.8 MB) from Hugging Face (`jinyu-xu/TPC-268`).
2. ~90-100 real sample images streamed sequentially from `TPC-268.tar` (capped at
   `--max-per-category` per species/organ and `--max-scan` tar entries so diverse
   species and organ types are captured WITHOUT downloading the full 5.48 GB archive).
3. Pre-trained LOCA weights (`loca_few_shot.pt`) via `gdown` from Google Drive.

Usage:
    python scripts/download_subset.py
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import requests

# Allow running directly via `python scripts/download_subset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.dataset import parse_species_organ_from_filename, polygon_to_bbox  # noqa: E402

HF_ANNOTATIONS_URL = (
    "https://huggingface.co/datasets/jinyu-xu/TPC-268/resolve/main/annotations/tpc268_annotations.json"
)
HF_TAR_URL = "https://huggingface.co/datasets/jinyu-xu/TPC-268/resolve/main/TPC-268.tar"
LOCA_GDRIVE_FILE_ID = "1rTG7AjGmasfOYFm-ZzSbVQH9daYgOoIS"
LOCA_GDRIVE_URL = f"https://drive.google.com/file/d/{LOCA_GDRIVE_FILE_ID}/view?usp=sharing"

SUBSET_IMAGES_DIR = config.DATA_DIR / "subset"
PRESETS_METADATA_PATH = config.DATA_DIR / "preset_examples.json"


def download_annotations(dest_path: Path, force: bool = False) -> Path:
    """Download `tpc268_annotations.json` from Hugging Face."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 1_000_000 and not force:
        print(f"[Annotations] Already exists ({dest_path.stat().st_size / 1e6:.2f} MB): {dest_path}")
        return dest_path

    print(f"[Annotations] Downloading {HF_ANNOTATIONS_URL} ...")
    with requests.get(HF_ANNOTATIONS_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with dest_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    print(f"[Annotations] Saved ({dest_path.stat().st_size / 1e6:.2f} MB): {dest_path}")
    return dest_path


def _infer_category(filename: str, ann_entry: dict | None) -> tuple[str, str, str]:
    """Return `(category_key, species, organ)` for a TPC-268 image."""
    inferred_species, inferred_organ = parse_species_organ_from_filename(filename)
    species = str((ann_entry or {}).get("species") or inferred_species).strip()
    organ = str((ann_entry or {}).get("organ") or inferred_organ).strip()
    return f"{species}__{organ}", species, organ


def _select_diverse_presets(presets_by_category: dict[str, dict], count: int = 3) -> list[dict]:
    """Pick `count` preset examples maximizing distinct organ types, then distinct species."""
    selected: list[dict] = []
    used_organs: set[str] = set()
    used_cats: set[str] = set()

    # Pass 1: one representative per distinct organ
    for cat_key, entry in presets_by_category.items():
        if entry["organ"] not in used_organs:
            selected.append(entry)
            used_organs.add(entry["organ"])
            used_cats.add(cat_key)
            if len(selected) >= count:
                return selected

    # Pass 2: fill any remaining slots from distinct categories
    for cat_key, entry in presets_by_category.items():
        if cat_key not in used_cats:
            selected.append(entry)
            used_cats.add(cat_key)
            if len(selected) >= count:
                return selected

    return selected


def stream_tpc268_subset(
    annotations_path: Path,
    subset_dir: Path,
    manifest_path: Path,
    presets_path: Path,
    target_total: int = 100,
    max_per_category: int = 6,
    min_categories: int = 10,
    max_scan: int = 600,
) -> list[str]:
    """Stream `TPC-268.tar` over HTTP and extract a diverse multi-organ subset."""
    subset_dir.mkdir(parents=True, exist_ok=True)
    for stale in subset_dir.glob("*"):
        if stale.is_file() and stale.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            stale.unlink()

    print("[Subset] Loading annotation index in memory (summary only)...")
    with annotations_path.open("r", encoding="utf-8") as fh:
        annotations: dict[str, dict] = json.load(fh)
    print(f"[Subset] Indexed {len(annotations)} annotation entries.")

    category_counts: dict[str, int] = defaultdict(int)
    organ_counts: dict[str, int] = defaultdict(int)
    extracted_files: list[str] = []
    presets_by_category: dict[str, dict] = {}
    scanned_members = 0

    print(
        f"[Subset] Streaming TPC-268.tar (target={target_total} images, "
        f"max={max_per_category}/species, min_categories={min_categories}, max_scan={max_scan})..."
    )

    with requests.get(HF_TAR_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = True
        with tarfile.open(fileobj=resp.raw, mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue

                basename = Path(member.name).name
                ext = Path(basename).suffix.lower()
                if ext not in {".jpg", ".jpeg", ".png"}:
                    continue

                scanned_members += 1
                if scanned_members > max_scan:
                    print(f"[Subset] Reached safety scan cap ({max_scan} tar entries); stopping stream.")
                    break

                ann_entry = annotations.get(basename)
                if ann_entry is None:
                    continue

                cat_key, species, organ = _infer_category(basename, ann_entry)
                if category_counts[cat_key] >= max_per_category:
                    continue

                extracted_stream = tar.extractfile(member)
                if extracted_stream is None:
                    continue

                out_file = subset_dir / basename
                with out_file.open("wb") as fh:
                    fh.write(extracted_stream.read())

                category_counts[cat_key] += 1
                organ_counts[organ] += 1
                extracted_files.append(basename)

                if cat_key not in presets_by_category:
                    raw_boxes = ann_entry.get("box_examples_coordinates", [])[:3]
                    bboxes = [polygon_to_bbox(poly) for poly in raw_boxes]
                    presets_by_category[cat_key] = {
                        "image_id": basename,
                        "path": str(out_file.relative_to(PROJECT_ROOT).as_posix()),
                        "species": species,
                        "organ": organ,
                        "gt_count": len(ann_entry.get("points", [])),
                        "exemplar_bboxes": bboxes,
                    }

                if len(extracted_files) >= target_total and len(category_counts) >= min_categories:
                    break

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(extracted_files, fh, indent=2)

    presets_list = _select_diverse_presets(presets_by_category, count=3)
    with presets_path.open("w", encoding="utf-8") as fh:
        json.dump(presets_list, fh, indent=2)

    print(
        f"[Subset] Extracted {len(extracted_files)} images across {len(category_counts)} species "
        f"and {len(organ_counts)} organs (scanned {scanned_members} tar entries before stopping stream)."
    )
    print(f"[Subset] Organ breakdown: {dict(sorted(organ_counts.items()))}")
    for cat, count in sorted(category_counts.items()):
        print(f"  - {cat}: {count} images")
    print(
        "[Subset] Selected 3 diverse UI presets: "
        + ", ".join(f"{p['species']} ({p['organ']})" for p in presets_list)
    )
    print(f"[Subset] Manifest saved to: {manifest_path}")
    print(f"[Subset] Preset metadata saved to: {presets_path}")
    return extracted_files


def download_loca_weights(dest_path: Path, force: bool = False) -> bool:
    """Download pre-trained `loca_few_shot.pt` from Google Drive via `gdown`."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 10_000_000 and not force:
        print(f"[Weights] Already exists ({dest_path.stat().st_size / 1e6:.2f} MB): {dest_path}")
        return True

    try:
        import gdown
    except ImportError:
        print("[Weights] ERROR: `gdown` is not installed. Run `pip install -q gdown`.")
        return False

    print(f"[Weights] Downloading loca_few_shot.pt via gdown -> {dest_path} ...")
    try:
        output = gdown.download(id=LOCA_GDRIVE_FILE_ID, output=str(dest_path), quiet=False)
        if output and dest_path.exists() and dest_path.stat().st_size > 10_000_000:
            print(f"[Weights] Success ({dest_path.stat().st_size / 1e6:.2f} MB): {dest_path}")
            return True
        print(
            "[Weights] WARNING: Download did not produce a valid checkpoint file "
            "(likely Google Drive rate limit). Please download manually from:\n"
            f"  {LOCA_GDRIVE_URL}\n"
            f"and save to: {dest_path}"
        )
        return False
    except Exception as exc:
        print(
            f"[Weights] WARNING: gdown failed ({exc}). Please download manually from:\n"
            f"  {LOCA_GDRIVE_URL}\n"
            f"and save to: {dest_path}"
        )
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download diverse TPC-268 subset and LOCA weights.")
    parser.add_argument("--target-total", type=int, default=100, help="Total subset images to extract (~90-100).")
    parser.add_argument("--max-per-category", type=int, default=6, help="Max images per species/organ (<=10).")
    parser.add_argument("--min-categories", type=int, default=10, help="Minimum distinct species categories.")
    parser.add_argument("--max-scan", type=int, default=600, help="Safety cap on scanned tar entries.")
    parser.add_argument("--skip-weights", action="store_true", help="Skip downloading LOCA weights.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    ann_path = download_annotations(config.DEFAULT_ANNOTATIONS_PATH, force=args.force)
    stream_tpc268_subset(
        annotations_path=ann_path,
        subset_dir=SUBSET_IMAGES_DIR,
        manifest_path=config.DEFAULT_MANIFEST_PATH,
        presets_path=PRESETS_METADATA_PATH,
        target_total=args.target_total,
        max_per_category=args.max_per_category,
        min_categories=args.min_categories,
        max_scan=args.max_scan,
    )
    if not args.skip_weights:
        download_loca_weights(config.DEFAULT_LOCA_WEIGHTS_PATH, force=args.force)


if __name__ == "__main__":
    main()
