"""Model wrapper and tensor preprocessing contracts for FloraDensity.

Implements:
- Explicit OpenCV/NumPy <-> PyTorch tensor contracts & ImageNet normalization
  (`docs/specs/04-model-contracts-and-validation.md`).
- Pre-trained LOCA inference (`USE_MOCK_MODEL = False`) strictly under
  `model.eval()` and `torch.no_grad()` with `strict=True` weight verification.
- Deterministic `USE_MOCK_MODEL = True` synthetic Gaussian density generator
  for quick dry-runs without loading weights.
- Input bounding-box validation and edge-case handling.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

import config
from src.dataset import resize_image_and_bboxes
from src.loca_arch import LOCA, build_loca_few_shot

# Process-level cache so Gradio UI does not reload 148 MB weights on every click
_LOCA_MODEL_CACHE: dict[tuple[str, str], LOCA] = {}


@dataclass(frozen=True)
class InferenceResult:
    """Structured output returned by `DensityCounterModel.predict`."""

    density_map: np.ndarray  # shape (H', W'), float32, >= 0
    pred_count: float  # exact integral sum(density_map)
    inference_seconds: float
    device: str
    mode: str  # "loca" or "mock"
    used_bboxes: list[list[float]]  # cleaned boxes in original image coordinates
    warnings: list[str]


def validate_and_clean_bboxes(
    bboxes: Sequence[Sequence[float]],
    image_size: tuple[int, int] | None = None,
    max_boxes: int = 3,
) -> tuple[list[list[float]], list[str]]:
    """Validate, normalize, and clamp exemplar bounding boxes.

    Handles Spec 04 edge cases:
    - Sorts reversed coordinates (`x1 > x2` or `y1 > y2`).
    - Discards degenerate zero-area boxes (`width <= 0` or `height <= 0`).
    - Caps at `max_boxes` (3-shot protocol) with an informational warning.
    """
    warnings: list[str] = []
    cleaned: list[list[float]] = []

    for idx, raw_box in enumerate(bboxes):
        if len(raw_box) != 4:
            warnings.append(f"Kotak #{idx + 1} diabaikan karena format tidak valid.")
            continue
        x1, y1, x2, y2 = (float(v) for v in raw_box)
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)

        if image_size is not None:
            img_w, img_h = image_size
            x_min = max(0.0, min(x_min, float(img_w)))
            x_max = max(0.0, min(x_max, float(img_w)))
            y_min = max(0.0, min(y_min, float(img_h)))
            y_max = max(0.0, min(y_max, float(img_h)))

        if (x_max - x_min) < 2.0 or (y_max - y_min) < 2.0:
            warnings.append(f"Kotak #{idx + 1} terlalu kecil atau luas nol sehingga diabaikan.")
            continue

        cleaned.append([x_min, y_min, x_max, y_max])

    if len(cleaned) > max_boxes:
        warnings.append(
            f"Terdeteksi {len(cleaned)} kotak exemplar; sistem menggunakan {max_boxes} kotak pertama (protokol 3-shot)."
        )
        cleaned = cleaned[:max_boxes]

    return cleaned, warnings


def preprocess_image_and_boxes(
    image_rgb: np.ndarray,
    bboxes: Sequence[Sequence[float]],
    target_size: tuple[int, int] = config.INPUT_IMAGE_SIZE,
    device: str = config.DEVICE,
    debug: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[list[float]]]:
    """Convert RGB uint8 image `(H, W, 3)` and bboxes to normalized PyTorch tensors.

    Returns:
        - `image_tensor`: `torch.Tensor` of shape `(1, 3, H_t, W_t)`, float32, ImageNet-normalized.
        - `boxes_tensor`: `torch.Tensor` of shape `(1, K, 4)`, float32, scaled to `target_size`.
        - `scaled_bboxes`: Scaled `[x_min, y_min, x_max, y_max]` list in `target_size` coordinates.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {image_rgb.shape}.")

    resized_rgb, scaled_bboxes = resize_image_and_bboxes(image_rgb, bboxes, target_size=target_size)

    img_float = resized_rgb.astype(np.float32) / 255.0
    mean = np.asarray(config.IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(config.IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    img_norm = (img_float - mean) / std

    # (H, W, 3) -> (1, 3, H, W)
    img_chw = np.transpose(img_norm, (2, 0, 1))
    image_tensor = torch.from_numpy(img_chw).unsqueeze(0).to(device=device, dtype=torch.float32)
    boxes_tensor = torch.tensor([scaled_bboxes], dtype=torch.float32, device=device)

    if debug:
        print(f"[Tensor Debug] input RGB={image_rgb.shape} -> image_tensor={tuple(image_tensor.shape)}")
        print(f"[Tensor Debug] boxes_tensor={tuple(boxes_tensor.shape)}")

    return image_tensor, boxes_tensor, scaled_bboxes


def load_pretrained_loca(
    weights_path: str | Path = config.DEFAULT_LOCA_WEIGHTS_PATH,
    device: str | None = None,
    strict: bool = True,
) -> LOCA:
    """Load pre-trained FSC-147 LOCA weights in strict inference mode (`eval()`)."""
    path = Path(weights_path).resolve()
    target_device = device or config.get_device()
    cache_key = (str(path), target_device)

    if cache_key in _LOCA_MODEL_CACHE:
        return _LOCA_MODEL_CACHE[cache_key]

    if not path.exists():
        raise FileNotFoundError(
            f"File bobot pre-trained tidak ditemukan di '{path}'. "
            "Jalankan `python scripts/download_subset.py` atau aktifkan Mode Demo (Mock Model)."
        )

    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        raw_state = checkpoint["model"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        raw_state = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        raw_state = checkpoint
    else:
        raise RuntimeError(f"Format checkpoint tidak dikenali di '{path}': {type(checkpoint).__name__}")

    # Strip optional DataParallel / DistributedDataParallel `module.` prefix
    cleaned_state = {
        (k[7:] if k.startswith("module.") else k): v for k, v in raw_state.items()
    }

    model = build_loca_few_shot()
    model.load_state_dict(cleaned_state, strict=strict)
    model.to(target_device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    _LOCA_MODEL_CACHE[cache_key] = model
    return model


def _generate_mock_density_map(
    image_rgb: np.ndarray,
    scaled_bboxes: Sequence[Sequence[float]],
    target_size: tuple[int, int] = config.INPUT_IMAGE_SIZE,
    reduction: int = 8,
    seed: int = config.SEED,
) -> np.ndarray:
    """Generate a deterministic synthetic Gaussian density map `(H', W')` for Mock Mode."""
    target_w, target_h = target_size
    out_w = max(1, target_w // reduction)
    out_h = max(1, target_h // reduction)

    sig_str = f"{seed}:{image_rgb.shape}:{np.round(scaled_bboxes, 1).tolist()}"
    digest = int(hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(digest)

    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    density = np.zeros((out_h, out_w), dtype=np.float32)

    def _add_gaussian(cx: float, cy: float, sigma: float, mass: float = 1.0) -> None:
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))
        total = float(g.sum())
        if total > 0.0:
            density[:] += (g / total) * mass

    radii: list[float] = []
    for box in scaled_bboxes:
        x1, y1, x2, y2 = box
        cx = ((x1 + x2) * 0.5) / reduction
        cy = ((y1 + y2) * 0.5) / reduction
        radius = max(1.2, 0.25 * max(x2 - x1, y2 - y1) / reduction)
        radii.append(radius)
        _add_gaussian(cx, cy, sigma=min(radius, 4.0), mass=1.0)

    avg_sigma = float(np.clip(np.mean(radii) if radii else 2.0, 1.4, 3.5))
    n_extra = int(rng.integers(12, 32))
    margin_x = max(2.0, out_w * 0.08)
    margin_y = max(2.0, out_h * 0.08)
    for _ in range(n_extra):
        cx = float(rng.uniform(margin_x, out_w - margin_x))
        cy = float(rng.uniform(margin_y, out_h - margin_y))
        mass = float(rng.uniform(0.85, 1.15))
        _add_gaussian(cx, cy, sigma=avg_sigma, mass=mass)

    return np.maximum(density, 0.0).astype(np.float32)


class DensityCounterModel:
    """Unified few-shot plant counting wrapper supporting pre-trained LOCA and Mock Mode."""

    def __init__(
        self,
        use_mock: bool = config.USE_MOCK_MODEL,
        weights_path: str | Path = config.DEFAULT_LOCA_WEIGHTS_PATH,
        device: str | None = None,
        debug: bool = False,
    ) -> None:
        self.use_mock = use_mock
        self.weights_path = Path(weights_path)
        self.device = device or config.get_device()
        self.debug = debug
        self._model: LOCA | None = None

        if not self.use_mock:
            # Eagerly load and strictly validate weights; never silently fall back to mock
            self._model = load_pretrained_loca(
                weights_path=self.weights_path,
                device=self.device,
                strict=True,
            )

    def predict(
        self,
        image_rgb: np.ndarray,
        exemplar_bboxes: Sequence[Sequence[float]],
    ) -> InferenceResult:
        """Run few-shot density estimation on an RGB image and 1-3 exemplar boxes.

        Raises:
            ValueError: If no valid exemplar boxes remain after validation.
            FileNotFoundError: If `use_mock=False` and checkpoint file is missing.
        """
        img_h, img_w = image_rgb.shape[:2]
        cleaned_boxes, warnings = validate_and_clean_bboxes(
            exemplar_bboxes,
            image_size=(img_w, img_h),
            max_boxes=3,
        )
        if not cleaned_boxes:
            raise ValueError(
                "Tidak ada kotak exemplar yang valid. Silakan gambar 1 hingga 3 kotak contoh pada objek target."
            )

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        start_t = time.perf_counter()

        image_tensor, boxes_tensor, scaled_bboxes = preprocess_image_and_boxes(
            image_rgb=image_rgb,
            bboxes=cleaned_boxes,
            target_size=config.INPUT_IMAGE_SIZE,
            device=self.device,
            debug=self.debug,
        )

        if self.use_mock:
            density_map = _generate_mock_density_map(
                image_rgb=image_rgb,
                scaled_bboxes=scaled_bboxes,
                target_size=config.INPUT_IMAGE_SIZE,
            )
            mode = "mock"
        else:
            if self._model is None:
                self._model = load_pretrained_loca(
                    weights_path=self.weights_path,
                    device=self.device,
                    strict=True,
                )
            self._model.eval()
            with torch.no_grad():
                pred_tensor, _ = self._model(image_tensor, boxes_tensor)
                if self.debug:
                    print(
                        f"[Tensor Debug] LOCA raw output={tuple(pred_tensor.shape)}, "
                        f"min={pred_tensor.min().item():.6f}, max={pred_tensor.max().item():.6f}, "
                        f"raw_sum={pred_tensor.sum().item():.4f}"
                    )
                # Enforce Spec 04 non-negative density map contract (>= 0)
                density_map = (
                    pred_tensor.clamp(min=0.0).squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)
                )
            mode = "loca"

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - start_t

        # SSOT Integral (Spec 02): compute total count BEFORE any visualization resize
        pred_count = float(np.sum(density_map))

        if self.debug:
            print(
                f"[Tensor Debug] final density_map={density_map.shape}, dtype={density_map.dtype}, "
                f"pred_count={pred_count:.4f}, mode={mode}, time={elapsed_s * 1000:.2f}ms"
            )

        return InferenceResult(
            density_map=density_map,
            pred_count=pred_count,
            inference_seconds=elapsed_s,
            device=self.device.upper(),
            mode=mode,
            used_bboxes=cleaned_boxes,
            warnings=warnings,
        )
