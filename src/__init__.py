"""FloraDensity core computer vision package."""

from src.dataset import (
    TPC268Dataset,
    TPC268Sample,
    load_subset_manifest,
    polygon_to_bbox,
    resize_image_and_bboxes,
    scale_bboxes,
)
from src.metrics import (
    aggregate_metrics_by_organ,
    compute_counting_metrics,
    evaluate_benchmark_dataframe,
)

__all__ = [
    "TPC268Dataset",
    "TPC268Sample",
    "load_subset_manifest",
    "polygon_to_bbox",
    "scale_bboxes",
    "resize_image_and_bboxes",
    "compute_counting_metrics",
    "aggregate_metrics_by_organ",
    "evaluate_benchmark_dataframe",
]
