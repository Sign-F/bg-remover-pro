"""Automated tests for ONNX preprocessing, postprocessing, color decontamination, and pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.bg_remover import (
    BackgroundRemoverEngine,
    RemovalOptions,
    clean_alpha_mask,
    compose_rgba,
    decontaminate_foreground,
    postprocess_output,
    preprocess_image,
)
from src.metadata_handler import verify_exif_preserved
from src.model_manager import get_model_spec
from tests.test_metadata import _create_rich_test_jpeg


def test_preprocess_shapes_and_normalization() -> None:
    img = Image.new("RGB", (640, 480), color=(255, 0, 128))
    spec_biref = get_model_spec("birefnet-general")
    tensor = preprocess_image(img, spec_biref)

    assert tensor.shape == (1, 3, 1024, 1024)
    assert tensor.dtype == np.float32
    # Check red channel: (1.0 - 0.485) / 0.229
    assert np.isclose(tensor[0, 0, 0, 0], (1.0 - 0.485) / 0.229, atol=1e-4)
    # Check green channel: (0.0 - 0.456) / 0.224
    assert np.isclose(tensor[0, 1, 0, 0], (0.0 - 0.456) / 0.224, atol=1e-4)

    spec_isnet = get_model_spec("isnet-general-use")
    t_is = preprocess_image(img, spec_isnet)
    assert t_is.shape == (1, 3, 1024, 1024)
    assert np.isclose(t_is[0, 0, 0, 0], 0.5, atol=1e-4)
    assert np.isclose(t_is[0, 1, 0, 0], -0.5, atol=1e-4)


def test_postprocess_auto_sigmoid_handles_both_logits_and_probabilities() -> None:
    # Case 1: Raw logits in [-12, +12]
    logits = np.full((1, 1, 16, 16), -12.0, dtype=np.float32)
    logits[:, :, 4:12, 4:12] = 12.0
    mask_from_logits = postprocess_output(logits, (64, 48), postprocess_mode="auto_sigmoid")
    assert mask_from_logits.shape == (48, 64)
    assert mask_from_logits[0, 0] < 0.001
    assert mask_from_logits[24, 32] > 0.999

    # Case 2: Already sigmoided probabilities in [0, 1] — must NOT double-sigmoid!
    probs = np.zeros((1, 1, 16, 16), dtype=np.float32)
    probs[:, :, 4:12, 4:12] = 1.0
    mask_from_probs = postprocess_output(probs, (64, 48), postprocess_mode="auto_sigmoid")
    assert mask_from_probs[0, 0] == 0.0
    assert mask_from_probs[24, 32] == 1.0

    # Case 3: IS-Net minmax mode
    raw_is = np.full((1, 1, 16, 16), 2.0, dtype=np.float32)
    raw_is[:, :, 4:12, 4:12] = 7.0
    mask_minmax = postprocess_output(raw_is, (32, 32), postprocess_mode="minmax")
    assert mask_minmax[0, 0] == 0.0
    assert mask_minmax[16, 16] == 1.0


def test_decontaminate_foreground_removes_green_halo_while_keeping_solid_fg_intact() -> None:
    h, w = 64, 64
    # Foreground is pure red (220, 30, 30); background is bright green (0, 255, 0)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.float32)

    # Solid foreground interior
    rgb[20:44, 20:44] = [220, 30, 30]
    alpha[20:44, 20:44] = 1.0

    # Semi-transparent edge band contaminated with green spill (50% red + 50% green)
    rgb[18:20, 20:44] = [110, 142, 15]
    alpha[18:20, 20:44] = 0.5

    cleaned = decontaminate_foreground(rgb, alpha, strength=0.9)

    # Solid foreground must stay 100% untouched
    np.testing.assert_array_equal(cleaned[25:38, 25:38], rgb[25:38, 25:38])

    # Semi-transparent halo edge must shift strongly toward clean red & lose green spill
    edge_pixel = cleaned[19, 32]
    assert edge_pixel[0] > 180  # Red recovered
    assert edge_pixel[1] < 70  # Green spill strongly reduced

    # Fully transparent background pixels zeroed
    assert np.all(cleaned[0, 0] == 0)


def test_clean_alpha_and_compose_rgba() -> None:
    img = Image.new("RGB", (32, 32), color=(100, 150, 200))
    alpha = np.full((32, 32), 0.01, dtype=np.float32)  # Faint noise < 0.02
    alpha[8:24, 8:24] = 0.99  # Near-opaque > 0.98

    cleaned = clean_alpha_mask(alpha, low_cut=0.02, high_cut=0.98)
    assert cleaned[0, 0] == 0.0
    assert cleaned[16, 16] == 1.0

    rgba = compose_rgba(img, alpha, RemovalOptions(decontaminate_colors=True))
    assert rgba.mode == "RGBA"
    arr = np.asarray(rgba)
    assert arr[0, 0, 3] == 0
    assert arr[16, 16, 3] == 255


def test_end_to_end_process_file_with_orientation_and_metadata(tmp_path: Path) -> None:
    """Full pipeline test (mocking ONNX weights): rotated JPG -> transparent PNG + untouched EXIF."""
    src_jpg = tmp_path / "portrait_rotated.jpg"
    dst_png = tmp_path / "portrait_rotated_nobg.png"
    _create_rich_test_jpeg(src_jpg, orientation=6)

    engine = BackgroundRemoverEngine()

    def fake_predict(upright_rgb: Image.Image, _model_key: str) -> np.ndarray:
        # Since source is 40x24 with Orientation=6, upright size must be 24x40!
        assert upright_rgb.size == (24, 40)
        mask = np.zeros((upright_rgb.height, upright_rgb.width), dtype=np.float32)
        mask[8:32, 4:20] = 1.0
        return mask

    with (
        patch.object(engine, "ensure_session", return_value=None),
        patch.object(engine, "predict_alpha", side_effect=fake_predict),
    ):
        res = engine.process_file(src_jpg, dst_png, options=RemovalOptions())

    assert res.output_path == dst_png
    assert dst_png.is_file()
    # Output pixel grid matches original 40x24 JPG so unmodified EXIF Orientation=6 stays consistent
    assert (res.width, res.height) == (40, 24)

    with Image.open(dst_png) as out:
        assert out.format == "PNG"
        assert out.mode == "RGBA"
        out_arr = np.asarray(out)
        assert out_arr[0, 0, 3] == 0
        assert out_arr[12, 20, 3] == 255
        assert out.getexif().get(274) == 6

    ok, msg = verify_exif_preserved(src_jpg, dst_png)
    assert ok, msg
