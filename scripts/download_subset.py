"""Subset-first downloader for FloraDensity (TPC-268 samples + LOCA weights).

Downloads:
1. `tpc268_annotations.json` (~64.8 MB) from Hugging Face (`jinyu-xu/TPC-268`).
2. 24-30 real sample images streamed directly from `TPC-268.tar` (capped at
   `--max-per-category` per species/organ so at least 3 distinct categories are
   represented) WITHOUT downloading the full 5.48 GB archive.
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
from src.dataset import polygon_to_bbox  # noqa: E402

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
    if ann_entry:
        species = str(ann_entry.get("species", "")).strip()
        organ = str(ann_entry.get("organ", "")).strip()
        if species or organ:
            species_out = species or "unknown"
            organ_out = organ or "unknown"
            return f"{species_out}__{organ_out}", species_out, organ_out

    # Fallback: parse `Genus_species_organ_index.jpg`
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) >= 4:
        species_out = f"{parts[0]} {parts[1]}"
        organ_out = parts[2]
        return f"{species_out}__{organ_out}", species_out, organ_out
    return stem, "unknown", "unknown"


def stream_tpc268_subset(
    annotations_path: Path,
    subset_dir: Path,
    manifest_path: Path,
    presets_path: Path,
    target_total: int = 27,
    max_per_category: int = 9,
    min_categories: int = 3,
) -> list[str]:
    """Stream `TPC-268.tar` over HTTP and extract a balanced mini-subset."""
    subset_dir.mkdir(parents=True, exist_ok=True)

    print("[Subset] Loading annotation index in memory (summary only)...")
    with annotations_path.open("r", encoding="utf-8") as fh:
        annotations: dict[str, dict] = json.load(fh)
    print(f"[Subset] Indexed {len(annotations)} annotation entries.")

    category_counts: dict[str, int] = defaultdict(int)
    extracted_files: list[str] = []
    presets_by_category: dict[str, dict] = {}
    scanned_members = 0

    print(
        f"[Subset] Streaming TPC-268.tar (target={target_total} images, "
        f"max={max_per_category}/category, min_categories={min_categories})..."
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
                extracted_files.append(basename)

                # Record the first image per category as a preset candidate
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

    presets_list = list(presets_by_category.values())[:3]
    with presets_path.open("w", encoding="utf-8") as fh:
        json.dump(presets_list, fh, indent=2)

    print(
        f"[Subset] Extracted {len(extracted_files)} images across {len(category_counts)} categories "
        f"(scanned {scanned_members} tar entries before stopping stream)."
    )
    for cat, count in sorted(category_counts.items()):
        print(f"  - {cat}: {count} images")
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
    parser = argparse.ArgumentParser(description="Download TPC-268 mini-subset and LOCA weights.")
    parser.add_argument("--target-total", type=int, default=27, help="Total subset images to extract (24-30).")
    parser.add_argument("--max-per-category", type=int, default=9, help="Max images per species/organ category.")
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
    )
    if not args.skip_weights:
        download_loca_weights(config.DEFAULT_LOCA_WEIGHTS_PATH, force=args.force)


if __name__ == "__main__":
    main()
