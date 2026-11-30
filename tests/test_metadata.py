"""Automated tests verifying lossless JPG -> Transparent PNG metadata preservation."""

from __future__ import annotations

import io
import os
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.metadata_handler import (
    apply_exif_orientation,
    extract_metadata,
    inspect_metadata_summary,
    inverse_exif_orientation,
    save_png_preserving_metadata,
    verify_exif_preserved,
)


def _inject_jpeg_segments(jpeg_bytes: bytes, extra_segments: list[tuple[int, bytes]]) -> bytes:
    """Insert custom JPEG APP/COM segments immediately after SOI (0xFFD8)."""
    assert jpeg_bytes[:2] == b"\xff\xd8"
    out = bytearray(jpeg_bytes[:2])
    for marker_byte, payload in extra_segments:
        out.append(0xFF)
        out.append(marker_byte)
        out.extend(struct.pack(">H", len(payload) + 2))
        out.extend(payload)
    out.extend(jpeg_bytes[2:])
    return bytes(out)


def _create_rich_test_jpeg(path: Path, orientation: int = 6) -> tuple[bytes, bytes, bytes]:
    """Create a synthetic JPG containing EXIF (with sub-IFD), XMP, ICC, DPI, IPTC/8BIM, and Comment."""
    # Non-square asymmetric image (40x24) so orientation flips/rotations are obvious
    arr = np.zeros((24, 40, 3), dtype=np.uint8)
    arr[:12, :20] = [220, 40, 40]  # Top-left red quadrant
    arr[12:, 20:] = [40, 120, 220]  # Bottom-right blue quadrant
    img = Image.fromarray(arr, mode="RGB")

    exif = Image.Exif()
    exif[271] = "Sony"  # Make
    exif[272] = "ILCE-7M4"  # Model
    exif[274] = orientation  # Orientation
    exif[305] = "Original Camera Firmware 2.0"  # Software
    exif[306] = "2026:05:14 10:22:33"  # DateTime
    exif[315] = "Farhan Photographer"  # Artist
    exif[33432] = "Copyright 2026 Farhan"  # Copyright
    # Sub-IFD Exif (0x8769)
    exif.get_ifd(0x8769)[36867] = "2026:05:14 10:22:33"  # DateTimeOriginal
    exif_bytes = exif.tobytes()

    # Fake but structurally valid non-empty ICC profile payload
    icc_bytes = b"\x00\x00\x00\x80" + b"TEST_ICC_PROFILE_DATA_" * 5

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95, exif=exif_bytes, icc_profile=icc_bytes, dpi=(300, 300))

    xmp_xml = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        b'<rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/">'
        b"<dc:title>Produk Uji Transparan</dc:title>"
        b"</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    app1_xmp = b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml
    app13_8bim = b"Photoshop 3.0\x008BIM\x04\x04\x00\x00\x00\x00\x00\x04TEST"
    comment_bytes = b"Original JPEG Studio Comment"

    full_jpeg = _inject_jpeg_segments(
        buf.getvalue(),
        [
            (0xE1, app1_xmp),
            (0xED, app13_8bim),
            (0xFE, comment_bytes),
        ],
    )
    path.write_bytes(full_jpeg)

    # Set a specific historical modification timestamp
    past_ns = 1_700_000_000_000_000_000
    os.utime(path, ns=(past_ns, past_ns))
    return xmp_xml, icc_bytes, app13_8bim[len(b"Photoshop 3.0\x00") :]


def test_jpg_to_transparent_png_preserves_all_metadata(tmp_path: Path) -> None:
    src_jpg = tmp_path / "sample_camera.jpg"
    dst_png = tmp_path / "sample_camera_nobg.png"
    xmp_xml, icc_bytes, expected_8bim = _create_rich_test_jpeg(src_jpg, orientation=6)

    meta = extract_metadata(src_jpg)
    assert meta.exif is not None
    assert meta.orientation == 6
    assert meta.xmp == xmp_xml
    assert meta.icc_profile == icc_bytes
    assert meta.comment == "Original JPEG Studio Comment"
    assert meta.photoshop_8bim == expected_8bim
    assert meta.dpi is not None and abs(meta.dpi[0] - 300.0) < 1.0

    # Create RGBA output with transparent background and opaque center
    rgba_arr = np.zeros((24, 40, 4), dtype=np.uint8)
    rgba_arr[6:18, 10:30] = [200, 100, 50, 255]  # Opaque foreground
    rgba_img = Image.fromarray(rgba_arr, mode="RGBA")

    save_png_preserving_metadata(rgba_img, dst_png, meta, preserve_timestamps=True)

    # 1. Verify transparent PNG format & alpha values
    with Image.open(dst_png) as out:
        assert out.format == "PNG"
        assert out.mode == "RGBA"
        assert out.size == (40, 24)
        out_arr = np.asarray(out)
        assert out_arr[0, 0, 3] == 0  # Transparent background
        assert out_arr[12, 20, 3] == 255  # Opaque foreground

        # 2. Verify EXIF tags verbatim
        out_exif = out.getexif()
        assert out_exif.get(271) == "Sony"
        assert out_exif.get(272) == "ILCE-7M4"
        assert out_exif.get(274) == 6
        assert out_exif.get(305) == "Original Camera Firmware 2.0"
        assert out_exif.get(315) == "Farhan Photographer"
        assert out_exif.get(33432) == "Copyright 2026 Farhan"
        assert out_exif.get_ifd(0x8769).get(36867) == "2026:05:14 10:22:33"

        # 3. Verify XMP, ICC, Comment, DPI, and 8BIM/IPTC chunks
        assert out.text.get("XML:com.adobe.xmp") == xmp_xml.decode("utf-8")
        assert out.info.get("icc_profile") == icc_bytes
        assert out.text.get("Comment") == "Original JPEG Studio Comment"
        assert "Raw profile type 8bim" in out.text
        assert expected_8bim.hex() in out.text["Raw profile type 8bim"]
        out_dpi = out.info.get("dpi")
        assert out_dpi is not None
        assert abs(out_dpi[0] - 300.0) < 1.5
        assert abs(out_dpi[1] - 300.0) < 1.5

    # 4. Verify 100% byte-identical EXIF TIFF block
    ok, msg = verify_exif_preserved(src_jpg, dst_png)
    assert ok, msg

    # 5. Verify filesystem modification timestamp preserved
    src_stat = os.stat(src_jpg)
    dst_stat = os.stat(dst_png)
    assert abs(src_stat.st_mtime - dst_stat.st_mtime) < 1.0

    # 6. Verify human-readable summary works cleanly
    summary = inspect_metadata_summary(dst_png)
    assert "Sony" in summary.get("Kamera (Make)", "")
    assert "ILCE-7M4" in summary.get("Model", "")


@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
def test_exif_orientation_round_trip_all_8_cases(orientation: int) -> None:
    """Applying orientation then its inverse must recover the exact pixel grid for all 8 EXIF values."""
    rng = np.random.default_rng(seed=orientation + 42)
    arr = rng.integers(0, 256, size=(27, 41, 4), dtype=np.uint8)
    orig = Image.fromarray(arr, mode="RGBA")

    upright = apply_exif_orientation(orig, orientation)
    restored = inverse_exif_orientation(upright, orientation)

    assert restored.size == orig.size
    np.testing.assert_array_equal(np.asarray(restored), arr)
