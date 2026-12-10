"""FloraDensity — Interactive Few-Shot Plant & Organ Counter (Gradio Web UI).

Implements the 2-column scientific dashboard defined in `docs/DESIGN_SYSTEM.md`
and the 6-step counting workflow in `docs/specs/02-interactive-plant-counter.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import pandas as pd

import config
from src.metrics import evaluate_benchmark_dataframe
from src.model_wrapper import DensityCounterModel
from src.visualizer import draw_exemplar_boxes, render_density_overlay

PRESETS_METADATA_PATH = config.DATA_DIR / "preset_examples.json"

CUSTOM_CSS = """
.fd-header {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 14px 18px;
    border-radius: 12px;
    background: linear-gradient(135deg, #f0fdf4 0%, #ffffff 70%);
    border: 1px solid #bbf7d0;
    margin-bottom: 10px;
}
.fd-title-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}
.fd-title {
    font-size: 1.65rem;
    font-weight: 800;
    color: #0f172a;
    margin: 0;
}
.fd-badge {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    background: #16A34A;
    color: #ffffff;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}
.fd-subtitle {
    color: #334155;
    font-size: 0.94rem;
    margin: 0;
}
#btn-count {
    background: #16A34A !important;
    border-color: #15803d !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 1.02rem !important;
}
#btn-count:hover {
    background: #15803d !important;
}
.fd-kpi-card {
    padding: 18px 20px;
    border-radius: 12px;
    border: 1px solid #cbd5e1;
    background: #ffffff;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
}
.fd-kpi-label {
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #475569;
}
.fd-kpi-value {
    font-size: 3.1rem;
    font-weight: 800;
    line-height: 1.05;
    color: #16A34A;
    margin: 4px 0;
}
.fd-kpi-raw {
    font-size: 0.92rem;
    color: #334155;
    margin-bottom: 10px;
}
.fd-kpi-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 0.82rem;
    color: #475569;
}
.fd-pill {
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    padding: 3px 9px;
    border-radius: 999px;
    font-weight: 600;
}
"""


def _load_preset_examples() -> list[dict[str, Any]]:
    """Load up to 3 real TPC-268 preset examples prepared by `scripts/download_subset.py`."""
    if not PRESETS_METADATA_PATH.exists():
        return []
    try:
        with PRESETS_METADATA_PATH.open("r", encoding="utf-8") as fh:
            entries = json.load(fh)
        valid: list[dict[str, Any]] = []
        for entry in entries:
            img_path = config.PROJECT_ROOT / entry["path"]
            if img_path.exists():
                valid.append({**entry, "abs_path": str(img_path)})
        return valid[:3]
    except Exception:
        return []


def _load_benchmark_table() -> pd.DataFrame:
    """Load real benchmark metrics from `outputs/benchmark_summary.json` or `outputs/benchmark_results.csv`."""
    summary_path = config.DEFAULT_BENCHMARK_SUMMARY_PATH
    if summary_path.exists():
        try:
            with summary_path.open("r", encoding="utf-8") as fh:
                summary = json.load(fh)
            rows = [{"organ": "ALL (Global)", **summary["global"]}]
            rows.extend(summary.get("per_organ", []))
            out = pd.DataFrame(rows, columns=["organ", "n_samples", "mae", "rmse", "r2"])
            for col in ("mae", "rmse", "r2"):
                out[col] = pd.to_numeric(out[col], errors="coerce").round(4)
            return out
        except Exception:
            pass

    csv_path = config.DEFAULT_BENCHMARK_CSV_PATH
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            global_m, per_organ_df = evaluate_benchmark_dataframe(df)
            global_row = pd.DataFrame([{"organ": "ALL (Global)", **global_m}])
            out = pd.concat([global_row, per_organ_df], ignore_index=True)
            for col in ("mae", "rmse", "r2"):
                out[col] = out[col].round(4)
            return out
        except Exception:
            pass

    return pd.DataFrame(
        [
            {
                "organ": "Belum dijalankan — jalankan `python scripts/run_benchmark.py`",
                "n_samples": 0,
                "mae": "-",
                "rmse": "-",
                "r2": "-",
            }
        ]
    )


def _render_kpi_html(
    pred_count: float | None = None,
    inference_seconds: float | None = None,
    device: str | None = None,
    mode: str | None = None,
    status_note: str | None = None,
) -> str:
    """Build the high-contrast KPI Card HTML for the right column."""
    active_device = (device or config.get_device()).upper()
    active_mode = (mode or ("mock" if config.USE_MOCK_MODEL else "loca")).upper()

    if pred_count is None:
        note = status_note or "Pilih Preset Example atau unggah foto, tandai 1–3 kotak exemplar, lalu klik Hitung Objek."
        return f"""
        <div class="fd-kpi-card">
            <div class="fd-kpi-label">Estimasi Jumlah Objek</div>
            <div class="fd-kpi-value">—</div>
            <div class="fd-kpi-raw">{note}</div>
            <div class="fd-kpi-meta">
                <span class="fd-pill">Perangkat: {active_device}</span>
                <span class="fd-pill">Mode: {active_mode}</span>
            </div>
        </div>
        """

    rounded = int(round(pred_count))
    inf_text = f"{inference_seconds:.3f} detik" if inference_seconds is not None else "—"
    return f"""
    <div class="fd-kpi-card">
        <div class="fd-kpi-label">Estimasi Jumlah Objek</div>
        <div class="fd-kpi-value">{rounded}</div>
        <div class="fd-kpi-raw">Nilai integral density map mentah: <strong>{pred_count:.2f}</strong></div>
        <div class="fd-kpi-meta">
            <span class="fd-pill">Waktu Inferensi: {inf_text}</span>
            <span class="fd-pill">Perangkat: {active_device}</span>
            <span class="fd-pill">Mode: {active_mode}</span>
        </div>
    </div>
    """


def _format_boxes_status(boxes: list[list[float]], pending_pt: tuple[float, float] | None) -> str:
    """Format a concise status string for the interactive exemplar box state."""
    if pending_pt is not None:
        return (
            f"Kotak aktif: **{len(boxes)}/3** | Titik sudut pertama dipilih di "
            f"`({int(pending_pt[0])}, {int(pending_pt[1])})` — klik sudut berlawanan untuk menyelesaikan kotak."
        )
    if not boxes:
        return "Kotak aktif: **0/3** — Klik 2 titik (sudut kiri-atas lalu kanan-bawah) pada gambar untuk membuat kotak exemplar."
    return f"Kotak aktif: **{len(boxes)}/3** — Siap dihitung, atau tambah kotak hingga maksimal 3."


def _read_rgb(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Tidak dapat membaca gambar: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def build_demo() -> gr.Blocks:
    """Construct and return the FloraDensity Gradio Blocks application."""
    presets = _load_preset_examples()
    benchmark_df = _load_benchmark_table()

    with gr.Blocks(title="FloraDensity — Few-Shot Plant Counter") as demo:
        # Internal UI state
        raw_image_state = gr.State(value=None)
        boxes_state = gr.State(value=[])
        pending_point_state = gr.State(value=None)

        # Header
        gr.HTML(
            """
            <div class="fd-header">
                <div class="fd-title-row">
                    <h1 class="fd-title">🌿 FloraDensity</h1>
                    <span class="fd-badge">CVPR 2026 Oral — TPC-268</span>
                </div>
                <p class="fd-subtitle">
                    Unggah foto tanaman atau pilih Preset Example TPC-268 &rarr; tandai 1–3 kotak contoh (<em>exemplar</em>) pada organ target &rarr; klik <strong>Hitung Objek</strong>.
                </p>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            # -----------------------------------------------------------------
            # Left Column: Input & Controls
            # -----------------------------------------------------------------
            with gr.Column(scale=5):
                canvas_image = gr.Image(
                    label="Kanvas Input & Anotasi Exemplar (Klik 2 sudut per kotak)",
                    type="numpy",
                    interactive=True,
                    height=400,
                )
                box_status_md = gr.Markdown(_format_boxes_status([], None))

                with gr.Row():
                    btn_undo_box = gr.Button("Undo Kotak", size="sm")
                    btn_clear_boxes = gr.Button("Hapus Semua Kotak", size="sm")

                if presets:
                    gr.Markdown("#### Preset Examples (Sampel Nyata TPC-268)")
                    with gr.Row():
                        preset_buttons: list[tuple[gr.Button, dict[str, Any]]] = []
                        for idx, preset in enumerate(presets, start=1):
                            btn_label = f"Sampel {idx}: {preset['species']} ({preset['organ']})"
                            btn = gr.Button(btn_label, size="sm")
                            preset_buttons.append((btn, preset))
                else:
                    preset_buttons = []
                    gr.Markdown(
                        "_Preset Examples belum tersedia. Jalankan `python scripts/download_subset.py` untuk mengunduh sampel TPC-268._"
                    )

                with gr.Row():
                    opacity_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.5,
                        step=0.05,
                        label="Opacity Heatmap",
                    )
                    colormap_dropdown = gr.Dropdown(
                        choices=["TURBO", "JET"],
                        value="TURBO",
                        label="Colormap",
                    )

                use_mock_toggle = gr.Checkbox(
                    value=config.USE_MOCK_MODEL,
                    label="Mode Demo / Mock Model (Default nonaktif — menggunakan model LOCA asli)",
                )

                btn_count = gr.Button("Hitung Objek", elem_id="btn-count", variant="primary", size="lg")

            # -----------------------------------------------------------------
            # Right Column: Output & Analytics
            # -----------------------------------------------------------------
            with gr.Column(scale=6):
                kpi_html = gr.HTML(_render_kpi_html())

                with gr.Row():
                    original_out = gr.Image(label="Gambar Asli + Kotak Exemplar", type="numpy", interactive=False)
                    overlay_out = gr.Image(label="Density Map Overlay + Colorbar", type="numpy", interactive=False)

                with gr.Accordion("Ringkasan Benchmark Subset TPC-268 (MAE, RMSE, R²)", open=False):
                    gr.Dataframe(value=benchmark_df, interactive=False)
                    gr.Markdown(
                        "_Referensi: **TPC-268** — Xu et al., CVPR 2026 Oral (`arXiv:2603.21229`, Dataset: **CC BY-NC-SA 4.0**) "
                        "& **LOCA** — Đukić et al., ICCV 2023 (Code: **MIT License**)._"
                    )

        # ---------------------------------------------------------------------
        # Event Handlers
        # ---------------------------------------------------------------------
        def on_upload_image(img: np.ndarray | None):
            if img is None:
                return None, [], None, _format_boxes_status([], None)
            return img, [], None, _format_boxes_status([], None)

        def on_canvas_select(
            raw_img: np.ndarray | None,
            boxes: list[list[float]],
            pending_pt: tuple[float, float] | None,
            evt: gr.SelectData,
        ):
            if raw_img is None:
                gr.Warning("Silakan unggah foto atau pilih Preset Example terlebih dahulu.")
                return raw_img, boxes, pending_pt, _format_boxes_status(boxes, pending_pt)

            x, y = float(evt.index[0]), float(evt.index[1])
            updated_boxes = list(boxes)

            if pending_pt is None:
                if len(updated_boxes) >= 3:
                    gr.Info("Maksimal 3 kotak exemplar (protokol 3-shot). Hapus atau undo kotak untuk mengganti.")
                    annotated = draw_exemplar_boxes(raw_img, updated_boxes)
                    return annotated, updated_boxes, None, _format_boxes_status(updated_boxes, None)
                new_pending = (x, y)
                annotated = draw_exemplar_boxes(raw_img, updated_boxes, pending_point=new_pending)
                return annotated, updated_boxes, new_pending, _format_boxes_status(updated_boxes, new_pending)

            x1, y1 = pending_pt
            if abs(x - x1) < 3.0 or abs(y - y1) < 3.0:
                gr.Warning("Kotak terlalu kecil atau luas nol. Klik dua titik sudut yang berjarak.")
                annotated = draw_exemplar_boxes(raw_img, updated_boxes)
                return annotated, updated_boxes, None, _format_boxes_status(updated_boxes, None)

            updated_boxes.append([min(x1, x), min(y1, y), max(x1, x), max(y1, y)])
            annotated = draw_exemplar_boxes(raw_img, updated_boxes)
            return annotated, updated_boxes, None, _format_boxes_status(updated_boxes, None)

        def on_undo_box(raw_img: np.ndarray | None, boxes: list[list[float]], pending_pt: tuple[float, float] | None):
            if raw_img is None:
                return None, [], None, _format_boxes_status([], None)
            if pending_pt is not None:
                annotated = draw_exemplar_boxes(raw_img, boxes)
                return annotated, boxes, None, _format_boxes_status(boxes, None)
            updated = list(boxes[:-1]) if boxes else []
            annotated = draw_exemplar_boxes(raw_img, updated)
            return annotated, updated, None, _format_boxes_status(updated, None)

        def on_clear_boxes(raw_img: np.ndarray | None):
            if raw_img is None:
                return None, [], None, _format_boxes_status([], None)
            return raw_img, [], None, _format_boxes_status([], None)

        def make_preset_loader(preset_info: dict[str, Any]):
            def _load_preset():
                img_rgb = _read_rgb(preset_info["abs_path"])
                preset_boxes = [list(map(float, b)) for b in preset_info.get("exemplar_bboxes", [])[:3]]
                annotated = draw_exemplar_boxes(img_rgb, preset_boxes)
                status = (
                    f"**Preset:** _{preset_info['species']}_ (`{preset_info['organ']}`, "
                    f"GT={preset_info.get('gt_count', '?')}) | "
                    + _format_boxes_status(preset_boxes, None)
                )
                return annotated, img_rgb, preset_boxes, None, status

            return _load_preset

        def on_run_count(
            raw_img: np.ndarray | None,
            boxes: list[list[float]],
            alpha: float,
            cmap: str,
            use_mock: bool,
        ):
            if raw_img is None:
                gr.Warning("Belum ada gambar. Unggah foto tanaman atau klik salah satu Preset Examples.")
                return (
                    _render_kpi_html(status_note="Peringatan: Unggah foto atau pilih Preset Example terlebih dahulu."),
                    None,
                    None,
                )

            if not boxes:
                gr.Warning("Kotak exemplar masih kosong. Klik 2 sudut pada kanvas untuk menandai 1–3 objek contoh.")
                return (
                    _render_kpi_html(status_note="Peringatan: Gambar minimal 1 kotak exemplar sebelum menghitung."),
                    draw_exemplar_boxes(raw_img, []),
                    None,
                )

            try:
                model = DensityCounterModel(use_mock=use_mock)
                result = model.predict(raw_img, boxes)
            except (ValueError, FileNotFoundError, NotImplementedError) as exc:
                gr.Warning(str(exc))
                return _render_kpi_html(status_note=f"Peringatan: {exc}"), draw_exemplar_boxes(raw_img, boxes), None
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    msg = "Memori GPU tidak mencukupi (OOM). Coba gunakan CPU atau fallback model SAFECount."
                    gr.Warning(msg)
                    return _render_kpi_html(status_note=msg), draw_exemplar_boxes(raw_img, boxes), None
                raise

            for warn in result.warnings:
                gr.Info(warn)

            orig_with_boxes = draw_exemplar_boxes(raw_img, result.used_bboxes)
            overlay_img = render_density_overlay(
                image_rgb=raw_img,
                density_map=result.density_map,
                alpha=alpha,
                colormap=cmap,
                exemplar_bboxes=result.used_bboxes,
                include_colorbar=True,
            )
            kpi = _render_kpi_html(
                pred_count=result.pred_count,
                inference_seconds=result.inference_seconds,
                device=result.device,
                mode=result.mode,
            )
            return kpi, orig_with_boxes, overlay_img

        # Wire events
        canvas_image.upload(
            fn=on_upload_image,
            inputs=[canvas_image],
            outputs=[raw_image_state, boxes_state, pending_point_state, box_status_md],
        )
        canvas_image.select(
            fn=on_canvas_select,
            inputs=[raw_image_state, boxes_state, pending_point_state],
            outputs=[canvas_image, boxes_state, pending_point_state, box_status_md],
        )
        btn_undo_box.click(
            fn=on_undo_box,
            inputs=[raw_image_state, boxes_state, pending_point_state],
            outputs=[canvas_image, boxes_state, pending_point_state, box_status_md],
        )
        btn_clear_boxes.click(
            fn=on_clear_boxes,
            inputs=[raw_image_state],
            outputs=[canvas_image, boxes_state, pending_point_state, box_status_md],
        )
        for btn, preset_info in preset_buttons:
            btn.click(
                fn=make_preset_loader(preset_info),
                inputs=[],
                outputs=[canvas_image, raw_image_state, boxes_state, pending_point_state, box_status_md],
            )
        btn_count.click(
            fn=on_run_count,
            inputs=[raw_image_state, boxes_state, opacity_slider, colormap_dropdown, use_mock_toggle],
            outputs=[kpi_html, original_out, overlay_out],
        )

    return demo


if __name__ == "__main__":
    config.set_seed()
    app = build_demo()
    app.launch(css=CUSTOM_CSS)
