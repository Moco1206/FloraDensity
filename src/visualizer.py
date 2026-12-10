"""Density map heatmap overlay, colorbar, and exemplar box visualization utilities.

Implements the visualization contract from `docs/specs/02-interactive-plant-counter.md`
and `docs/DESIGN_SYSTEM.md`:
- Safe normalization to [0, 255] (`uint8`), guarding against max(D) == 0.
- High-contrast OpenCV `TURBO` / `JET` colormaps.
- Alpha blending `I_overlay = (1 - alpha) * I + alpha * H`.
- Embedded density colorbar strip and crisp exemplar bounding boxes.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

COLORMAP_LOOKUP: dict[str, int] = {
    "TURBO": cv2.COLORMAP_TURBO,
    "JET": cv2.COLORMAP_JET,
}

# Botanical Green (#16A34A) in RGB
EXEMPLAR_BOX_COLOR_RGB: tuple[int, int, int] = (22, 163, 74)
EXEMPLAR_LABEL_BG_RGB: tuple[int, int, int] = (20, 83, 45)


def draw_exemplar_boxes(
    image_rgb: np.ndarray,
    exemplar_bboxes: Sequence[Sequence[float]],
    pending_point: tuple[float, float] | None = None,
) -> np.ndarray:
    """Draw numbered exemplar bounding boxes (and optional pending corner point) on an RGB image."""
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 220)))
    font_scale = max(0.5, min(h, w) / 900.0)

    for idx, box in enumerate(exemplar_bboxes, start=1):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        # Outer dark stroke for contrast on bright petals/leaves
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (15, 23, 42), thickness + 2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), EXEMPLAR_BOX_COLOR_RGB, thickness)

        label = f"#{idx}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        label_y1 = max(0, y1 - th - 8)
        label_y2 = label_y1 + th + 8
        cv2.rectangle(canvas, (x1, label_y1), (min(w - 1, x1 + tw + 10), label_y2), EXEMPLAR_LABEL_BG_RGB, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 5, label_y2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if pending_point is not None:
        px, py = int(round(pending_point[0])), int(round(pending_point[1]))
        radius = max(5, thickness * 2)
        cv2.circle(canvas, (px, py), radius + 2, (15, 23, 42), -1)
        cv2.circle(canvas, (px, py), radius, (250, 204, 21), -1)  # Amber marker for first corner

    return canvas


def _build_colorbar_strip(
    height: int,
    cmap_code: int,
    max_density: float,
    strip_width: int = 72,
) -> np.ndarray:
    """Create a vertical RGB colorbar panel matching the overlay image height."""
    panel = np.full((height, strip_width, 3), 248, dtype=np.uint8)
    pad_top = max(24, int(height * 0.06))
    pad_bottom = max(24, int(height * 0.06))
    bar_h = max(32, height - pad_top - pad_bottom)
    bar_w = 18
    bar_x1 = 12
    bar_x2 = bar_x1 + bar_w

    gradient = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
    gradient_2d = np.repeat(gradient, bar_w, axis=1)
    bar_bgr = cv2.applyColorMap(gradient_2d, cmap_code)
    bar_rgb = cv2.cvtColor(bar_bgr, cv2.COLOR_BGR2RGB)

    panel[pad_top : pad_top + bar_h, bar_x1:bar_x2] = bar_rgb
    cv2.rectangle(panel, (bar_x1, pad_top), (bar_x2, pad_top + bar_h), (71, 85, 105), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    text_color = (30, 41, 59)
    cv2.putText(panel, "High", (bar_x2 + 5, pad_top + 10), font, 0.36, text_color, 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"{max_density:.3f}",
        (6, max(14, pad_top - 6)),
        font,
        0.34,
        text_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(panel, "Low", (bar_x2 + 5, pad_top + bar_h), font, 0.36, text_color, 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        "0.000",
        (6, min(height - 6, pad_top + bar_h + 15)),
        font,
        0.34,
        text_color,
        1,
        cv2.LINE_AA,
    )
    return panel


def render_density_overlay(
    image_rgb: np.ndarray,
    density_map: np.ndarray,
    alpha: float = 0.5,
    colormap: str = "TURBO",
    exemplar_bboxes: Sequence[Sequence[float]] | None = None,
    include_colorbar: bool = True,
) -> np.ndarray:
    """Render an alpha-blended density heatmap overlay with optional colorbar and boxes.

    Note: The predicted object count MUST be computed from `density_map.sum()` BEFORE
    calling this function, because resizing `density_map` for visualization changes its sum.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {image_rgb.shape}.")

    img_h, img_w = image_rgb.shape[:2]
    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    cmap_code = COLORMAP_LOOKUP.get(colormap.upper(), cv2.COLORMAP_TURBO)

    # 1. Align density map spatial dimensions with display image
    density_resized = cv2.resize(
        np.maximum(density_map.astype(np.float32), 0.0),
        (img_w, img_h),
        interpolation=cv2.INTER_CUBIC,
    )
    density_resized = np.maximum(density_resized, 0.0)

    # 2. Safe normalization to [0, 255] uint8
    max_val = float(density_resized.max())
    if max_val > 1e-8:
        norm_u8 = np.clip((density_resized / max_val) * 255.0, 0, 255).astype(np.uint8)
    else:
        norm_u8 = np.zeros((img_h, img_w), dtype=np.uint8)

    # 3. Apply high-contrast OpenCV colormap (BGR -> RGB)
    heatmap_bgr = cv2.applyColorMap(norm_u8, cmap_code)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # 4. Alpha blending: I_overlay = (1 - alpha) * I + alpha * H
    blended = (
        (1.0 - alpha_clamped) * image_rgb.astype(np.float32)
        + alpha_clamped * heatmap_rgb.astype(np.float32)
    )
    overlay = np.clip(blended, 0, 255).astype(np.uint8)

    # 5. Optional exemplar boxes
    if exemplar_bboxes:
        overlay = draw_exemplar_boxes(overlay, exemplar_bboxes)

    # 6. Optional density colorbar
    if include_colorbar:
        colorbar = _build_colorbar_strip(height=img_h, cmap_code=cmap_code, max_density=max_val)
        overlay = np.concatenate([overlay, colorbar], axis=1)

    return overlay
