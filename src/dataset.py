"""TPC-268 dataset adapter and coordinate-synchronized resize utilities.

Implements the data schema, 4-point polygon to `[x_min, y_min, x_max, y_max]`
conversion, and proportional bounding-box scaling defined in
`docs/specs/01-tpc268-data-and-schema.md`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class TPC268Sample:
    """Structured metadata and ground truth for a single TPC-268 image."""

    image_id: str
    species: str
    organ: str
    points: list[list[float]]
    exemplar_bboxes: list[list[float]]

    @property
    def gt_count(self) -> int:
        """Ground-truth object count derived from the number of point annotations."""
        return len(self.points)


def polygon_to_bbox(polygon: Sequence[Sequence[float]]) -> list[float]:
    """Convert a 4-point polygon `[[x1, y1], ..., [x4, y4]]` to `[x_min, y_min, x_max, y_max]`.

    Args:
        polygon: Sequence of `(x, y)` corner coordinates (at least 2 points).

    Returns:
        Axis-aligned bounding box `[x_min, y_min, x_max, y_max]` as floats.

    Raises:
        ValueError: If `polygon` has fewer than 2 valid 2D points.
    """
    if len(polygon) < 2:
        raise ValueError(f"Polygon must contain at least 2 points, got {len(polygon)}.")

    xs: list[float] = []
    ys: list[float] = []
    for pt in polygon:
        if len(pt) != 2:
            raise ValueError(f"Each polygon vertex must have 2 coordinates (x, y), got {pt!r}.")
        xs.append(float(pt[0]))
        ys.append(float(pt[1]))

    return [min(xs), min(ys), max(xs), max(ys)]


def scale_bboxes(
    bboxes: Sequence[Sequence[float]],
    orig_size: tuple[int, int],
    new_size: tuple[int, int],
) -> list[list[float]]:
    """Scale `[x1, y1, x2, y2]` bounding boxes proportionally after an image resize.

    Follows Spec 01:
        s_x = W_new / W_orig,  s_y = H_new / H_orig
        [x1', y1', x2', y2'] = [x1 * s_x, y1 * s_y, x2 * s_x, y2 * s_y]

    Args:
        bboxes: Sequence of `[x1, y1, x2, y2]` bounding boxes in original pixel coordinates.
        orig_size: Original image `(width, height)`.
        new_size: Target resized image `(width, height)`.

    Returns:
        List of scaled `[x1', y1', x2', y2']` bounding boxes.

    Raises:
        ValueError: If image dimensions are non-positive or any box does not have 4 values.
    """
    orig_w, orig_h = orig_size
    new_w, new_h = new_size
    if orig_w <= 0 or orig_h <= 0 or new_w <= 0 or new_h <= 0:
        raise ValueError(
            f"Image dimensions must be positive. Got orig_size={orig_size}, new_size={new_size}."
        )

    scale_x = new_w / float(orig_w)
    scale_y = new_h / float(orig_h)

    scaled: list[list[float]] = []
    for box in bboxes:
        if len(box) != 4:
            raise ValueError(f"Each bounding box must have 4 values [x1, y1, x2, y2], got {box!r}.")
        x1, y1, x2, y2 = (float(v) for v in box)
        scaled.append([x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y])
    return scaled


def resize_image_and_bboxes(
    image: np.ndarray,
    bboxes: Sequence[Sequence[float]],
    target_size: tuple[int, int],
) -> tuple[np.ndarray, list[list[float]]]:
    """Resize an image and proportionally scale its exemplar bounding boxes together.

    Args:
        image: Input image array of shape `(H, W, C)` or `(H, W)`.
        bboxes: Sequence of `[x1, y1, x2, y2]` bounding boxes in original pixel space.
        target_size: Target `(width, height)` for the resized image.

    Returns:
        Tuple `(resized_image, scaled_bboxes)` with coordinates synchronized to `target_size`.
    """
    if image.ndim < 2:
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")

    orig_h, orig_w = image.shape[:2]
    target_w, target_h = target_size
    interpolation = cv2.INTER_AREA if (target_w < orig_w or target_h < orig_h) else cv2.INTER_LINEAR
    resized = cv2.resize(image, (target_w, target_h), interpolation=interpolation)
    scaled = scale_bboxes(bboxes, orig_size=(orig_w, orig_h), new_size=(target_w, target_h))
    return resized, scaled


def load_subset_manifest(manifest_path: str | Path) -> list[str]:
    """Load an ordered list of image filenames from `data/subset_manifest.json`.

    Supports either a plain JSON list (`["img1.jpg", ...]`) or a dict with an
    `"images"` key (`{"images": ["img1.jpg", ...]}`).
    """
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if isinstance(payload, list):
        return [str(item) for item in payload]
    if isinstance(payload, dict) and isinstance(payload.get("images"), list):
        return [str(item) for item in payload["images"]]
    raise ValueError(
        f"Unsupported manifest format in {path}. Expected a JSON list or a dict with key 'images'."
    )


def parse_species_organ_from_filename(filename: str) -> tuple[str, str]:
    """Infer `(species, organ)` from TPC-268 filename convention `<Genus>_<species>_<organ>_<id>.jpg`.

    Returns `("unknown", "unknown")` if the filename does not follow the convention.
    """
    stem = Path(filename).stem
    parts = [p for p in stem.split("_") if p]
    if len(parts) >= 4 and parts[-1].isdigit():
        organ = parts[-2].lower()
        species = " ".join(parts[:-2])
        return species, organ
    if len(parts) == 3 and parts[-1].isdigit():
        return parts[0], parts[1].lower()
    return "unknown", "unknown"


class TPC268Dataset:
    """Subset-first adapter for TPC-268 annotations and images."""

    def __init__(
        self,
        annotations_path: str | Path,
        images_dir: str | Path | None = None,
        manifest_path: str | Path | None = None,
        image_ids: Sequence[str] | None = None,
        max_exemplars: int = 3,
    ) -> None:
        """Initialize the TPC-268 dataset adapter.

        Args:
            annotations_path: Path to `tpc268_annotations.json`.
            images_dir: Optional directory containing the subset image files.
            manifest_path: Optional path to `subset_manifest.json`.
            image_ids: Optional explicit list of image filenames to include.
            max_exemplars: Maximum number of exemplar boxes to retain per image (default 3).
        """
        self.annotations_path = Path(annotations_path)
        self.images_dir = Path(images_dir) if images_dir is not None else None
        self.max_exemplars = max_exemplars

        with self.annotations_path.open("r", encoding="utf-8") as fh:
            raw_annotations: dict[str, dict[str, Any]] = json.load(fh)

        if image_ids is not None:
            selected_ids = list(image_ids)
        elif manifest_path is not None:
            selected_ids = load_subset_manifest(manifest_path)
        else:
            selected_ids = list(raw_annotations.keys())

        self.samples: list[TPC268Sample] = []
        for img_id in selected_ids:
            if img_id not in raw_annotations:
                raise KeyError(f"Image '{img_id}' listed in subset was not found in {self.annotations_path}.")
            entry = raw_annotations[img_id]
            raw_boxes = entry.get("box_examples_coordinates", [])[: self.max_exemplars]
            bboxes = [polygon_to_bbox(poly) for poly in raw_boxes]
            points = [[float(p[0]), float(p[1])] for p in entry.get("points", [])]

            inferred_species, inferred_organ = parse_species_organ_from_filename(img_id)
            species = str(entry.get("species") or inferred_species)
            organ = str(entry.get("organ") or inferred_organ)

            self.samples.append(
                TPC268Sample(
                    image_id=img_id,
                    species=species,
                    organ=organ,
                    points=points,
                    exemplar_bboxes=bboxes,
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> TPC268Sample:
        return self.samples[index]

    def load_image_rgb(self, sample: TPC268Sample) -> np.ndarray:
        """Load the image for `sample` as an RGB `uint8` NumPy array `(H, W, 3)`."""
        if self.images_dir is None:
            raise ValueError("`images_dir` must be configured to load image pixels.")
        img_path = self.images_dir / sample.image_id
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image file: {img_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
