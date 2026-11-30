"""High-accuracy ONNX background removal engine with lossless metadata preservation.

Features:
- Runs SOTA BiRefNet (General, Portrait, Lite) and IS-Net directly via ONNX Runtime
  without heavy/fragile PyInstaller dependencies (no numba/llvmlite/pymatting).
- Orientation-safe pipeline: transposes image upright for AI inference and inverse-transposes
  the resulting cutout back so the output PNG keeps the original EXIF Orientation intact.
- Pure-NumPy foreground color decontamination (de-fringing) to eliminate background color
  spill around fine hair and semi-transparent edges.
- Alpha cleanup and optional subtle edge feathering.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from src.metadata_handler import (
    ImageMetadata,
    apply_exif_orientation,
    extract_metadata,
    inverse_exif_orientation,
    save_png_preserving_metadata,
)
from src.model_manager import (
    DEFAULT_MODEL_KEY,
    ModelSpec,
    download_model,
    get_model_spec,
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class RemovalOptions:
    """User-configurable processing options."""

    model_key: str = DEFAULT_MODEL_KEY
    decontaminate_colors: bool = True
    decontaminate_strength: float = 0.85  # 0.0 .. 1.0
    clean_alpha_low: float = 0.02  # Snap alpha < 2% to 0 (pure transparent)
    clean_alpha_high: float = 0.98  # Snap alpha > 98% to 1 (pure opaque)
    feather_radius: float = 0.0  # Optional soft edge blur in pixels (0.0 .. 3.0)
    compress_level: int = 6  # PNG lossless compression level (0..9)
    preserve_timestamps: bool = True  # Preserve source file mtime/atime


@dataclass
class RemovalResult:
    """Result returned after processing an image file."""

    source_path: Path
    output_path: Path
    metadata: ImageMetadata
    width: int
    height: int
    provider_used: str


def _box_blur_1d(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """Fast O(N) 1D box blur using cumulative sums on float32 arrays (H, W) or (H, W, C)."""
    if radius <= 0:
        return arr
    pad_widths = [(0, 0)] * arr.ndim
    pad_widths[axis] = (radius, radius)
    padded = np.pad(arr, pad_widths, mode="edge")

    # Prepend a zero slice along `axis` so cumsum difference yields exact sliding window sum
    zero_shape = list(padded.shape)
    zero_shape[axis] = 1
    zeros = np.zeros(zero_shape, dtype=np.float32)
    csum = np.cumsum(np.concatenate([zeros, padded], axis=axis), axis=axis, dtype=np.float64)

    window = 2 * radius + 1
    sl_hi = [slice(None)] * arr.ndim
    sl_lo = [slice(None)] * arr.ndim
    sl_hi[axis] = slice(window, None)
    sl_lo[axis] = slice(0, -window)

    return ((csum[tuple(sl_hi)] - csum[tuple(sl_lo)]) / float(window)).astype(np.float32)


def _box_blur_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable 2D box blur."""
    if radius <= 0:
        return arr
    return _box_blur_1d(_box_blur_1d(arr, radius, axis=0), radius, axis=1)


def decontaminate_foreground(
    rgb_uint8: np.ndarray,
    alpha_float: np.ndarray,
    strength: float = 0.85,
) -> np.ndarray:
    """Remove background color spill (halo/fringe) on semi-transparent edge pixels.

    Uses multi-scale normalized foreground color propagation in pure NumPy:
    - Confident foreground pixels (alpha >= 0.95) are NEVER altered (100% original RGB).
    - Semi-transparent edge pixels (0 < alpha < 0.95) receive clean foreground RGB
      propagated outward from nearby solid foreground regions, eliminating colored halos
      around hair, fur, and soft edges.
    - Fully transparent pixels (alpha == 0) are zeroed out for optimal PNG compression.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return rgb_uint8.copy()

    rgb = rgb_uint8.astype(np.float32)
    alpha = np.clip(alpha_float.astype(np.float32), 0.0, 1.0)

    # Identify confident foreground pixels as clean color sources
    fg_conf = np.clip((alpha - 0.85) / 0.10, 0.0, 1.0)
    if float(fg_conf.max()) < 0.05:
        return rgb_uint8.copy()

    # Scale propagation radii proportionally to image size so high-res photos get clean hair edges
    max_dim = max(rgb.shape[0], rgb.shape[1])
    base_r = max(2, min(16, int(round(max_dim / 350.0))))
    radii = [base_r, max(2, base_r * 2), max(4, base_r * 4)]

    est_color = rgb * fg_conf[..., None]
    est_weight = fg_conf.copy()

    for r in radii:
        blur_rgb = _box_blur_2d(est_color, r)
        blur_w = _box_blur_2d(est_weight, r)

        valid = blur_w > 1e-4
        propagated = np.where(valid[..., None], blur_rgb / np.maximum(blur_w[..., None], 1e-4), 0.0)
        new_weight = np.where(valid, np.maximum(fg_conf, np.minimum(1.0, blur_w * 2.0)), 0.0)

        # Keep confident pixels anchored to exact original RGB and keep est_color premultiplied by weight
        merged_color = fg_conf[..., None] * rgb + (1.0 - fg_conf[..., None]) * propagated
        est_color = merged_color * new_weight[..., None]
        est_weight = new_weight

    valid_final = est_weight > 1e-4
    est_rgb = np.where(valid_final[..., None], est_color / np.maximum(est_weight[..., None], 1e-4), rgb)

    # Full foreground recovery on semi-transparent fringe (alpha <= 0.85),
    # smoothly fading to 0 change at alpha >= 0.95 so solid foreground stays 100% untouched
    edge_factor = np.clip((0.95 - alpha) / 0.10, 0.0, 1.0) * strength
    out_rgb = rgb * (1.0 - edge_factor[..., None]) + est_rgb * edge_factor[..., None]

    # Zero fully transparent pixels for clean PNG compression
    out_rgb = np.where((alpha > 0.0)[..., None], out_rgb, 0.0)
    return np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)


def clean_alpha_mask(
    alpha_float: np.ndarray,
    low_cut: float = 0.02,
    high_cut: float = 0.98,
    feather_radius: float = 0.0,
) -> np.ndarray:
    """Clean faint background noise and optionally apply subtle edge feathering."""
    a = np.clip(alpha_float.astype(np.float32), 0.0, 1.0)
    low = float(np.clip(low_cut, 0.0, 0.45))
    high = float(np.clip(high_cut, 0.55, 1.0))

    if high > low:
        a = np.clip((a - low) / (high - low), 0.0, 1.0)

    if feather_radius > 0.05:
        mask_img = Image.fromarray(np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8), mode="L")
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=float(feather_radius)))
        a = np.asarray(mask_img, dtype=np.float32) / 255.0

    return a


def preprocess_image(rgb_image: Image.Image, spec: ModelSpec) -> np.ndarray:
    """Resize and normalize RGB PIL image to [1, 3, H, W] float32 ONNX input tensor."""
    if rgb_image.mode != "RGB":
        rgb_image = rgb_image.convert("RGB")

    resized = rgb_image.resize(spec.input_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    mean = np.array(spec.mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(spec.std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std

    # HWC -> CHW -> NCHW
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0).astype(np.float32)


def postprocess_output(
    raw_output: np.ndarray,
    target_size: Tuple[int, int],
    postprocess_mode: str = "auto_sigmoid",
) -> np.ndarray:
    """Convert raw ONNX model output tensor into a [H, W] float32 alpha mask in [0.0, 1.0]."""
    pred = np.asarray(raw_output, dtype=np.float32)

    # Reduce batch / channel dimensions cleanly to 2D [H, W]
    while pred.ndim > 2:
        pred = pred[0]

    if postprocess_mode == "minmax":
        mi = float(np.min(pred))
        ma = float(np.max(pred))
        if ma - mi > 1e-6:
            pred = (pred - mi) / (ma - mi)
        else:
            pred = np.zeros_like(pred, dtype=np.float32)
    else:
        # auto_sigmoid: apply numerically stable sigmoid ONLY if output looks like raw logits
        min_val = float(np.min(pred))
        max_val = float(np.max(pred))
        if min_val < -1e-3 or max_val > 1.0 + 1e-3:
            pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -50.0, 50.0)))
        else:
            pred = np.clip(pred, 0.0, 1.0)

    # Resize alpha mask back to exact target image dimensions using smooth float image resizing
    mask_pil = Image.fromarray(pred.astype(np.float32), mode="F")
    mask_resized = mask_pil.resize(target_size, Image.Resampling.BILINEAR)
    return np.clip(np.asarray(mask_resized, dtype=np.float32), 0.0, 1.0)


def compose_rgba(
    rgb_image: Image.Image,
    alpha_float: np.ndarray,
    options: RemovalOptions,
) -> Image.Image:
    """Combine RGB image and float32 alpha mask into a clean RGBA transparent image."""
    if rgb_image.mode != "RGB":
        rgb_image = rgb_image.convert("RGB")

    rgb_arr = np.asarray(rgb_image, dtype=np.uint8)
    alpha_clean = clean_alpha_mask(
        alpha_float,
        low_cut=options.clean_alpha_low,
        high_cut=options.clean_alpha_high,
        feather_radius=options.feather_radius,
    )

    if options.decontaminate_colors:
        final_rgb = decontaminate_foreground(
            rgb_arr,
            alpha_clean,
            strength=options.decontaminate_strength,
        )
    else:
        final_rgb = np.where((alpha_clean > 0.0)[..., None], rgb_arr, 0).astype(np.uint8)

    alpha_uint8 = np.clip(np.rint(alpha_clean * 255.0), 0, 255).astype(np.uint8)
    rgba_arr = np.dstack([final_rgb, alpha_uint8])
    return Image.fromarray(rgba_arr, mode="RGBA")


class BackgroundRemoverEngine:
    """Thread-safe ONNX Runtime background remover with session caching."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded_model_key: Optional[str] = None
        self._session = None
        self._provider_used: str = "CPU"

    @property
    def active_provider(self) -> str:
        return self._provider_used

    def _select_providers(self, ort) -> list[str]:
        available = set(ort.get_available_providers())
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        if "DmlExecutionProvider" in available:
            providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    def ensure_session(
        self,
        model_key: str,
        download_progress: Optional[Callable[[int, int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Download (if needed) and load the ONNX Runtime session for `model_key`."""
        with self._lock:
            if self._session is not None and self._loaded_model_key == model_key:
                return

        model_path = download_model(
            model_key,
            progress_callback=download_progress,
            cancel_event=cancel_event,
        )

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Proses dibatalkan oleh pengguna.")

        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_count = os.cpu_count() or 4
        sess_options.intra_op_num_threads = max(1, min(cpu_count, 8))
        sess_options.inter_op_num_threads = 1

        providers = self._select_providers(ort)
        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=providers,
        )
        active = session.get_providers()
        provider_label = active[0] if active else "CPUExecutionProvider"

        with self._lock:
            self._session = session
            self._loaded_model_key = model_key
            self._provider_used = provider_label

    def predict_alpha(self, upright_rgb: Image.Image, model_key: str) -> np.ndarray:
        """Run ONNX inference on an upright RGB image and return [H, W] float32 alpha mask."""
        spec = get_model_spec(model_key)
        tensor = preprocess_image(upright_rgb, spec)

        with self._lock:
            if self._session is None or self._loaded_model_key != model_key:
                raise RuntimeError("Sesi model belum dimuat. Panggil ensure_session() terlebih dahulu.")
            input_name = self._session.get_inputs()[0].name
            outputs = self._session.run(None, {input_name: tensor})

        # Last output tensor is the finest segmentation head for multi-head models (and only head for single-output)
        raw_out = outputs[-1]
        return postprocess_output(raw_out, upright_rgb.size, spec.postprocess)

    def remove_background_image(
        self,
        source_image: Image.Image,
        metadata: Optional[ImageMetadata] = None,
        options: Optional[RemovalOptions] = None,
        download_progress: Optional[Callable[[int, int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Image.Image:
        """Remove background from an in-memory PIL image while respecting EXIF orientation."""
        opts = options or RemovalOptions()
        orientation = metadata.orientation if metadata else 1

        self.ensure_session(
            opts.model_key,
            download_progress=download_progress,
            cancel_event=cancel_event,
        )

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Proses dibatalkan oleh pengguna.")

        orig_rgb = source_image.convert("RGB")
        upright_rgb = apply_exif_orientation(orig_rgb, orientation)

        alpha_upright = self.predict_alpha(upright_rgb, opts.model_key)
        rgba_upright = compose_rgba(upright_rgb, alpha_upright, opts)

        # Map pixels back to original stored pixel grid so unmodified EXIF Orientation stays 100% consistent
        if orientation != 1:
            return inverse_exif_orientation(rgba_upright, orientation)
        return rgba_upright

    def process_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        options: Optional[RemovalOptions] = None,
        download_progress: Optional[Callable[[int, int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> RemovalResult:
        """Remove background from an image file and save as transparent PNG with untouched metadata."""
        opts = options or RemovalOptions()
        src_path = Path(input_path)
        dst_path = Path(output_path)

        # Guarantee .png extension for transparent output
        if dst_path.suffix.lower() != ".png":
            dst_path = dst_path.with_suffix(".png")

        # 1. Extract 100% untouched metadata before touching pixels
        metadata = extract_metadata(src_path)

        # 2. Load image & run orientation-safe AI background removal
        with Image.open(src_path) as img:
            img.load()
            rgba_out = self.remove_background_image(
                img,
                metadata=metadata,
                options=opts,
                download_progress=download_progress,
                cancel_event=cancel_event,
            )

        # 3. Save transparent PNG preserving exact EXIF, XMP, ICC, DPI, IPTC, Comment & timestamps
        save_png_preserving_metadata(
            rgba_out,
            dst_path,
            metadata,
            compress_level=opts.compress_level,
            preserve_timestamps=opts.preserve_timestamps,
        )

        return RemovalResult(
            source_path=src_path,
            output_path=dst_path,
            metadata=metadata,
            width=rgba_out.width,
            height=rgba_out.height,
            provider_used=self.active_provider,
        )
