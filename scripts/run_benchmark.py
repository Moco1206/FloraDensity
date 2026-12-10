"""Automated 3-shot benchmark evaluator & top-5 error analysis exporter.

Implements the pipeline defined in `docs/specs/03-benchmark-and-error-analysis.md`
and the 8-column output schema in `docs/specs/01-tpc268-data-and-schema.md`:
1. Deterministic initialization (`SEED = 42`).
2. Subset-first evaluation on `data/subset_manifest.json` + `data/tpc268_annotations.json`.
3. Per-image 3-shot LOCA inference with CUDA synchronization and latency logging.
4. Global & per-organ aggregation of MAE, RMSE, and R^2 (`src/metrics.py`).
5. Export of `outputs/benchmark_results.csv`, `outputs/benchmark_summary.json`,
   and top-5 worst failure case visualizations to `outputs/error_analysis/`.

Usage:
    python scripts/run_benchmark.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.dataset import TPC268Dataset, TPC268Sample  # noqa: E402
from src.metrics import evaluate_benchmark_dataframe  # noqa: E402
from src.model_wrapper import DensityCounterModel, InferenceResult  # noqa: E402
from src.visualizer import draw_exemplar_boxes, render_density_overlay  # noqa: E402

CSV_COLUMNS = [
    "image_id",
    "species",
    "organ",
    "gt_count",
    "pred_count",
    "abs_error",
    "sq_error",
    "inference_ms",
]


def _export_failure_case_figure(
    rank: int,
    sample: TPC268Sample,
    image_rgb: np.ndarray,
    result: InferenceResult,
    abs_error: float,
    output_dir: Path,
) -> Path:
    """Save a publication-ready side-by-side visualization for a worst failure case."""
    output_dir.mkdir(parents=True, exist_ok=True)
    orig_with_boxes = draw_exemplar_boxes(image_rgb, result.used_bboxes)
    overlay_img = render_density_overlay(
        image_rgb=image_rgb,
        density_map=result.density_map,
        alpha=0.5,
        colormap="TURBO",
        exemplar_bboxes=result.used_bboxes,
        include_colorbar=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=150)
    axes[0].imshow(orig_with_boxes)
    axes[0].set_title(f"Input + {len(result.used_bboxes)} Exemplar Boxes", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(overlay_img)
    axes[1].set_title("LOCA Density Map Overlay (TURBO, alpha=0.5)", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    fig.suptitle(
        f"Failure Case Rank #{rank} | {sample.species} ({sample.organ}) | "
        f"GT: {sample.gt_count} | Pred: {result.pred_count:.2f} | Abs Error: {abs_error:.2f}",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    stem = Path(sample.image_id).stem
    out_path = output_dir / f"rank{rank}_{stem}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_benchmark(
    annotations_path: Path,
    images_dir: Path,
    manifest_path: Path,
    output_csv: Path,
    summary_json: Path,
    error_dir: Path,
    weights_path: Path,
    use_mock: bool = False,
    top_k_errors: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    """Execute 3-shot evaluation over the subset manifest and export CSV + error figures."""
    config.set_seed(config.SEED)

    dataset = TPC268Dataset(
        annotations_path=annotations_path,
        images_dir=images_dir,
        manifest_path=manifest_path,
        max_exemplars=3,
    )
    if len(dataset) == 0:
        raise ValueError(f"Subset dataset is empty (manifest: {manifest_path}).")

    model = DensityCounterModel(
        use_mock=use_mock,
        weights_path=weights_path,
        debug=False,
    )

    # Single CUDA warm-up pass on the first image so latency measurements reflect steady-state GPU runtime
    if not use_mock and model.device.startswith("cuda") and torch.cuda.is_available():
        warm_sample = dataset[0]
        warm_rgb = dataset.load_image_rgb(warm_sample)
        _ = model.predict(warm_rgb, warm_sample.exemplar_bboxes)

    records: list[dict[str, Any]] = []
    cached_outputs: dict[str, tuple[TPC268Sample, np.ndarray, InferenceResult]] = {}

    print(
        f"[Benchmark] Running 3-shot evaluation on {len(dataset)} images "
        f"| mode={'MOCK' if use_mock else 'LOCA'} | device={model.device.upper()} | seed={config.SEED}"
    )

    for idx, sample in enumerate(dataset.samples, start=1):
        img_rgb = dataset.load_image_rgb(sample)
        result = model.predict(img_rgb, sample.exemplar_bboxes)

        gt_count = int(sample.gt_count)
        pred_count = float(result.pred_count)
        abs_error = abs(gt_count - pred_count)
        sq_error = (gt_count - pred_count) ** 2
        inference_ms = result.inference_seconds * 1000.0

        records.append(
            {
                "image_id": sample.image_id,
                "species": sample.species,
                "organ": sample.organ,
                "gt_count": gt_count,
                "pred_count": round(pred_count, 4),
                "abs_error": round(abs_error, 4),
                "sq_error": round(sq_error, 4),
                "inference_ms": round(inference_ms, 2),
            }
        )
        cached_outputs[sample.image_id] = (sample, img_rgb, result)
        print(
            f"  [{idx:02d}/{len(dataset):02d}] {sample.image_id:<42s} | "
            f"GT={gt_count:3d} | Pred={pred_count:6.2f} | AbsErr={abs_error:6.2f} | {inference_ms:5.1f}ms"
        )

    df = pd.DataFrame(records, columns=CSV_COLUMNS)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    global_metrics, per_organ_df = evaluate_benchmark_dataframe(df)

    # Export Top-K worst failure cases (descending abs_error)
    error_dir.mkdir(parents=True, exist_ok=True)
    for stale_png in error_dir.glob("rank*.png"):
        stale_png.unlink()

    worst_df = df.sort_values(by="abs_error", ascending=False).head(top_k_errors)
    failure_cases: list[dict[str, Any]] = []
    for rank, (_, row) in enumerate(worst_df.iterrows(), start=1):
        img_id = str(row["image_id"])
        sample, img_rgb, result = cached_outputs[img_id]
        fig_path = _export_failure_case_figure(
            rank=rank,
            sample=sample,
            image_rgb=img_rgb,
            result=result,
            abs_error=float(row["abs_error"]),
            output_dir=error_dir,
        )
        failure_cases.append(
            {
                "rank": rank,
                "image_id": img_id,
                "species": str(row["species"]),
                "organ": str(row["organ"]),
                "gt_count": int(row["gt_count"]),
                "pred_count": float(row["pred_count"]),
                "abs_error": float(row["abs_error"]),
                "artifact_path": str(fig_path.relative_to(PROJECT_ROOT).as_posix()),
            }
        )

    summary_payload: dict[str, Any] = {
        "model": "MOCK" if use_mock else "LOCA (ResNet-50, FSC-147 pre-trained)",
        "device": model.device.upper(),
        "seed": config.SEED,
        "num_images": int(len(df)),
        "mean_inference_ms": round(float(df["inference_ms"].mean()), 2),
        "global": {
            "n_samples": int(global_metrics["n_samples"]),
            "mae": round(float(global_metrics["mae"]), 4),
            "rmse": round(float(global_metrics["rmse"]), 4),
            "r2": round(float(global_metrics["r2"]), 4),
        },
        "per_organ": [
            {
                "organ": str(r["organ"]),
                "n_samples": int(r["n_samples"]),
                "mae": round(float(r["mae"]), 4),
                "rmse": round(float(r["rmse"]), 4),
                "r2": round(float(r["r2"]), 4),
            }
            for _, r in per_organ_df.iterrows()
        ],
        "worst_failure_cases": failure_cases,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with summary_json.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    print("\n=== Global Metrics ===")
    print(
        f"N={global_metrics['n_samples']} | MAE={global_metrics['mae']:.4f} | "
        f"RMSE={global_metrics['rmse']:.4f} | R2={global_metrics['r2']:.4f} | "
        f"Mean Latency={df['inference_ms'].mean():.2f}ms"
    )
    print("\n=== Per-Organ Metrics ===")
    print(per_organ_df.to_string(index=False))
    print(f"\n[Saved] CSV: {output_csv}")
    print(f"[Saved] Summary JSON: {summary_json}")
    print(f"[Saved] Top-{len(failure_cases)} failure cases in: {error_dir}")

    return df, summary_payload, per_organ_df, failure_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-shot LOCA benchmark on TPC-268 subset.")
    parser.add_argument("--annotations", type=Path, default=config.DEFAULT_ANNOTATIONS_PATH)
    parser.add_argument("--images-dir", type=Path, default=config.DEFAULT_IMAGES_DIR)
    parser.add_argument("--manifest", type=Path, default=config.DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-csv", type=Path, default=config.DEFAULT_BENCHMARK_CSV_PATH)
    parser.add_argument("--summary-json", type=Path, default=config.DEFAULT_BENCHMARK_SUMMARY_PATH)
    parser.add_argument("--error-dir", type=Path, default=config.ERROR_ANALYSIS_DIR)
    parser.add_argument("--weights", type=Path, default=config.DEFAULT_LOCA_WEIGHTS_PATH)
    parser.add_argument("--mock", action="store_true", help="Run in deterministic Mock Mode instead of LOCA.")
    parser.add_argument("--top-k-errors", type=int, default=5, help="Number of worst failure cases to export.")
    args = parser.parse_args()

    run_benchmark(
        annotations_path=args.annotations,
        images_dir=args.images_dir,
        manifest_path=args.manifest,
        output_csv=args.output_csv,
        summary_json=args.summary_json,
        error_dir=args.error_dir,
        weights_path=args.weights,
        use_mock=args.mock,
        top_k_errors=args.top_k_errors,
    )


if __name__ == "__main__":
    main()
