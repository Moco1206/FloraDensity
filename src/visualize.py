"""Compatibility alias re-exporting `src.visualizer`."""

from src.visualizer import (
    COLORMAP_LOOKUP,
    draw_exemplar_boxes,
    render_density_overlay,
)

__all__ = [
    "COLORMAP_LOOKUP",
    "draw_exemplar_boxes",
    "render_density_overlay",
]
