"""Lossless image metadata extraction and preservation for JPG -> Transparent PNG conversion.

Preserves unmodified metadata blocks when converting JPEG (or other formats) to RGBA PNG:
- EXIF (raw eXIf chunk: camera info, timestamps, GPS, copyright, MakerNote, Orientation, etc.)
- XMP (standard Adobe XML:com.adobe.xmp iTXt chunk)
- ICC Color Profile (iCCP chunk)
- Physical Resolution / DPI (pHYs chunk)
- JPEG Comments (Comment tEXt chunk)
- Photoshop / IPTC APP13 profile (Raw profile type 8bim tEXt chunk readable by ExifTool/Photoshop)
- Optional filesystem timestamps (atime / mtime)

Also provides exact EXIF Orientation forward/inverse transposition so AI inference always
operates on upright pixels while the output PNG keeps the original pixel grid aligned with
the unmodified EXIF Orientation tag.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

from PIL import Image, PngImagePlugin

# Standard EXIF Orientation tag ID (0x0112)
EXIF_ORIENTATION_TAG = 274

# Mapping from EXIF orientation value (1..8) -> Pillow transpose operation to make image upright
_ORIENTATION_TO_UPRIGHT: Dict[int, Optional[Image.Transpose]] = {
    1: None,
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}

# Exact mathematical inverse of _ORIENTATION_TO_UPRIGHT to map upright mask back to raw pixel grid
_UPRIGHT_TO_ORIGINAL: Dict[int, Optional[Image.Transpose]] = {
    1: None,
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}

_JPEG_EXIF_PREFIX = b"Exif\x00\x00"
_JPEG_XMP_PREFIX = b"http://ns.adobe.com/xap/1.0/\x00"
_JPEG_PHOTOSHOP_PREFIX = b"Photoshop 3.0\x00"


@dataclass
class ImageMetadata:
    """Container holding unmodified raw metadata extracted from a source image."""

    exif: Optional[bytes] = None
    xmp: Optional[bytes] = None
    icc_profile: Optional[bytes] = None
    dpi: Optional[Tuple[float, float]] = None
    comment: Optional[str] = None
    photoshop_8bim: Optional[bytes] = None
    png_text: Dict[str, str] = field(default_factory=dict)
    orientation: int = 1
    source_format: Optional[str] = None
    stat_times_ns: Optional[Tuple[int, int]] = None  # (atime_ns, mtime_ns)

    def has_any(self) -> bool:
        return any(
            [
                self.exif,
                self.xmp,
                self.icc_profile,
                self.dpi,
                self.comment,
                self.photoshop_8bim,
                self.png_text,
            ]
        )


def _extract_jpeg_segments(raw_bytes: bytes) -> Dict[str, bytes]:
    """Parse raw JPEG markers to extract APP1 (EXIF, XMP), APP13 (Photoshop/IPTC), and COM.

    Parsing directly from the JPEG byte stream guarantees no metadata segment is silently
    dropped or re-encoded before writing into the destination PNG.
    """
    segments: Dict[str, bytes] = {}
    if len(raw_bytes) < 4 or raw_bytes[0:2] != b"\xff\xd8":
        return segments

    pos = 2
    length = len(raw_bytes)

    while pos < length - 1:
        # Skip any 0xFF padding bytes
        if raw_bytes[pos] != 0xFF:
            break
        while pos < length and raw_bytes[pos] == 0xFF:
            pos += 1
        if pos >= length:
            break

        marker = raw_bytes[pos]
        pos += 1

        # Start of Scan (0xDA) or End of Image (0xD9): metadata markers are finished
        if marker in (0xDA, 0xD9):
            break

        # Standalone markers without length field (RST0..RST7, TEM)
        if marker == 0x01 or (0xD0 <= marker <= 0xD7):
            continue

        if pos + 2 > length:
            break

        seg_len = int.from_bytes(raw_bytes[pos : pos + 2], "big")
        if seg_len < 2 or pos + seg_len > length:
            break

        payload = raw_bytes[pos + 2 : pos + seg_len]
        pos += seg_len

        if marker == 0xE1:  # APP1 (EXIF or XMP)
            if payload.startswith(_JPEG_EXIF_PREFIX) and "exif" not in segments:
                segments["exif"] = payload
            elif payload.startswith(_JPEG_XMP_PREFIX) and "xmp" not in segments:
                segments["xmp"] = payload[len(_JPEG_XMP_PREFIX) :]
        elif marker == 0xED:  # APP13 (Photoshop / IPTC 8BIM)
            if payload.startswith(_JPEG_PHOTOSHOP_PREFIX):
                irb = payload[len(_JPEG_PHOTOSHOP_PREFIX) :]
                if "photoshop_8bim" in segments:
                    segments["photoshop_8bim"] += irb
                else:
                    segments["photoshop_8bim"] = irb
        elif marker == 0xFE:  # COM (Comment)
            if "comment" not in segments:
                segments["comment"] = payload

    return segments


def _format_raw_profile(profile_type: str, data: bytes) -> str:
    """Format binary profile (e.g. 8bim/iptc) in ImageMagick/ExifTool PNG text convention."""
    hex_str = data.hex()
    lines = [hex_str[i : i + 72] for i in range(0, len(hex_str), 72)]
    body = "\n".join(lines)
    return f"\n{profile_type}\n{len(data):8d}\n{body}\n"


def _normalize_dpi(dpi_value) -> Optional[Tuple[float, float]]:
    if not dpi_value or not isinstance(dpi_value, (tuple, list)) or len(dpi_value) != 2:
        return None
    try:
        x, y = float(dpi_value[0]), float(dpi_value[1])
        if x > 0 and y > 0:
            return (x, y)
    except (TypeError, ValueError):
        return None
    return None


def extract_metadata(image_path: str | Path) -> ImageMetadata:
    """Extract all raw metadata from an image file without altering any bytes."""
    path = Path(image_path)
    meta = ImageMetadata()

    try:
        st = os.stat(path)
        meta.stat_times_ns = (st.st_atime_ns, st.st_mtime_ns)
    except OSError:
        meta.stat_times_ns = None

    raw_jpeg_segments: Dict[str, bytes] = {}
    try:
        with open(path, "rb") as fh:
            head = fh.read(2)
            if head == b"\xff\xd8":
                fh.seek(0)
                raw_jpeg_segments = _extract_jpeg_segments(fh.read())
    except OSError:
        pass

    with Image.open(path) as img:
        meta.source_format = img.format
        info = img.info or {}

        # 1. Raw EXIF bytes (prefer direct JPEG APP1 bytes for 100% untouched fidelity)
        raw_exif = raw_jpeg_segments.get("exif") or info.get("exif")
        if isinstance(raw_exif, (bytes, bytearray)) and len(raw_exif) > 0:
            meta.exif = bytes(raw_exif)

        # 2. EXIF Orientation tag (read-only)
        try:
            exif_obj = img.getexif()
            orient = int(exif_obj.get(EXIF_ORIENTATION_TAG, 1))
            meta.orientation = orient if orient in _ORIENTATION_TO_UPRIGHT else 1
        except Exception:
            meta.orientation = 1

        # 3. Raw XMP bytes
        raw_xmp = raw_jpeg_segments.get("xmp") or info.get("xmp")
        if raw_xmp is None and hasattr(img, "text") and isinstance(img.text, dict):
            xmp_text = img.text.get("XML:com.adobe.xmp")
            if xmp_text:
                raw_xmp = xmp_text.encode("utf-8")
        if isinstance(raw_xmp, str):
            raw_xmp = raw_xmp.encode("utf-8")
        if isinstance(raw_xmp, (bytes, bytearray)) and len(raw_xmp) > 0:
            meta.xmp = bytes(raw_xmp)

        # 4. ICC Color Profile
        icc = info.get("icc_profile")
        if isinstance(icc, (bytes, bytearray)) and len(icc) > 0:
            meta.icc_profile = bytes(icc)

        # 5. DPI / Physical pixel density
        meta.dpi = _normalize_dpi(info.get("dpi"))

        # 6. JPEG Comment
        raw_comment = raw_jpeg_segments.get("comment") or info.get("comment")
        if isinstance(raw_comment, (bytes, bytearray)):
            try:
                meta.comment = raw_comment.decode("utf-8")
            except UnicodeDecodeError:
                meta.comment = raw_comment.decode("latin-1", errors="replace")
        elif isinstance(raw_comment, str) and raw_comment:
            meta.comment = raw_comment

        # 7. Photoshop / IPTC APP13
        if "photoshop_8bim" in raw_jpeg_segments:
            meta.photoshop_8bim = raw_jpeg_segments["photoshop_8bim"]

        # 8. Existing PNG text chunks (when input is already PNG)
        if hasattr(img, "text") and isinstance(img.text, dict):
            for k, v in img.text.items():
                if k != "XML:com.adobe.xmp" and isinstance(v, str):
                    meta.png_text[k] = v

    return meta


def apply_exif_orientation(img: Image.Image, orientation: int) -> Image.Image:
    """Return a copy rotated/flipped upright according to EXIF Orientation (1..8)."""
    op = _ORIENTATION_TO_UPRIGHT.get(orientation)
    if op is None:
        return img.copy()
    return img.transpose(op)


def inverse_exif_orientation(img: Image.Image, orientation: int) -> Image.Image:
    """Invert apply_exif_orientation so pixels align back to the original stored grid."""
    op = _UPRIGHT_TO_ORIGINAL.get(orientation)
    if op is None:
        return img.copy()
    return img.transpose(op)


def save_png_preserving_metadata(
    rgba_image: Image.Image,
    output_path: str | Path,
    metadata: ImageMetadata,
    *,
    compress_level: int = 6,
    preserve_timestamps: bool = True,
) -> Path:
    """Save an RGBA image as transparent PNG while embedding all original metadata untouched."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if rgba_image.mode != "RGBA":
        rgba_image = rgba_image.convert("RGBA")

    pnginfo = PngImagePlugin.PngInfo()

    # Preserve existing PNG text chunks (if source was PNG)
    for key, value in metadata.png_text.items():
        if key == "Comment" and metadata.comment:
            continue
        try:
            key.encode("latin-1")
            value.encode("latin-1")
            pnginfo.add_text(key, value)
        except UnicodeEncodeError:
            pnginfo.add_itxt(key, value)

    # Preserve XMP in standard Adobe PNG iTXt chunk
    if metadata.xmp:
        xmp_str = metadata.xmp.decode("utf-8", errors="replace")
        pnginfo.add_itxt("XML:com.adobe.xmp", xmp_str)

    # Preserve JPEG Comment
    if metadata.comment:
        try:
            metadata.comment.encode("latin-1")
            pnginfo.add_text("Comment", metadata.comment)
        except UnicodeEncodeError:
            pnginfo.add_itxt("Comment", metadata.comment)

    # Preserve Photoshop/IPTC APP13 block in ImageMagick/ExifTool-compatible PNG chunk
    if metadata.photoshop_8bim and "Raw profile type 8bim" not in metadata.png_text:
        pnginfo.add_text(
            "Raw profile type 8bim",
            _format_raw_profile("8bim", metadata.photoshop_8bim),
        )

    save_kwargs = {
        "format": "PNG",
        "compress_level": max(0, min(9, int(compress_level))),
        "pnginfo": pnginfo,
    }

    if metadata.exif:
        save_kwargs["exif"] = metadata.exif

    if metadata.icc_profile:
        save_kwargs["icc_profile"] = metadata.icc_profile

    if metadata.dpi:
        save_kwargs["dpi"] = metadata.dpi

    rgba_image.save(out_path, **save_kwargs)

    # Optionally restore original file access & modification timestamps
    if preserve_timestamps and metadata.stat_times_ns:
        try:
            os.utime(out_path, ns=metadata.stat_times_ns)
        except OSError:
            pass

    return out_path


def inspect_metadata_summary(image_path: str | Path) -> Dict[str, str]:
    """Return human-readable metadata summary for UI display and verification."""
    path = Path(image_path)
    meta = extract_metadata(path)
    summary: Dict[str, str] = {}

    with Image.open(path) as img:
        summary["Format"] = f"{img.format or 'Unknown'} ({img.mode}, {img.width}x{img.height})"
        exif_obj = img.getexif()
        exif_count = len(exif_obj)

        # Also count sub-IFD Exif tags (DateTimeOriginal, ExposureTime, ISO, etc.)
        exif_sub = {}
        try:
            exif_sub = exif_obj.get_ifd(0x8769) or {}
        except Exception:
            pass

        gps_sub = {}
        try:
            gps_sub = exif_obj.get_ifd(0x8825) or {}
        except Exception:
            pass

        if meta.exif:
            total_tags = exif_count + len(exif_sub)
            summary["EXIF"] = f"Ada ({len(meta.exif):,} byte, {total_tags} tag)"
            for tag_id, label in (
                (271, "Kamera (Make)"),
                (272, "Model"),
                (306, "Tanggal (DateTime)"),
                (315, "Artist"),
                (33432, "Copyright"),
                (274, "Orientation"),
            ):
                val = exif_obj.get(tag_id)
                if val is not None:
                    summary[label] = str(val).strip()
            dt_orig = exif_sub.get(36867)
            if dt_orig:
                summary["DateTimeOriginal"] = str(dt_orig).strip()
            if gps_sub:
                summary["GPS"] = f"Ada ({len(gps_sub)} tag GPS)"
        else:
            summary["EXIF"] = "Tidak ada"

    summary["XMP"] = f"Ada ({len(meta.xmp):,} byte)" if meta.xmp else "Tidak ada"
    summary["ICC Profile"] = (
        f"Ada ({len(meta.icc_profile):,} byte)" if meta.icc_profile else "Tidak ada"
    )
    summary["DPI"] = f"{meta.dpi[0]:.1f} x {meta.dpi[1]:.1f}" if meta.dpi else "Default"
    summary["IPTC / 8BIM"] = (
        f"Ada ({len(meta.photoshop_8bim):,} byte)" if meta.photoshop_8bim else "Tidak ada"
    )
    if meta.comment:
        preview = meta.comment[:80] + ("..." if len(meta.comment) > 80 else "")
        summary["Comment"] = preview

    return summary


def verify_exif_preserved(source_path: str | Path, output_png_path: str | Path) -> Tuple[bool, str]:
    """Verify that EXIF bytes from source image are preserved identically in output PNG."""
    src_meta = extract_metadata(source_path)
    dst_meta = extract_metadata(output_png_path)

    if not src_meta.exif:
        return True, "File sumber tidak memiliki EXIF."

    if not dst_meta.exif:
        return False, "EXIF hilang di file PNG hasil!"

    # Strip optional JPEG 'Exif\x00\x00' header before binary comparison
    src_tiff = (
        src_meta.exif[len(_JPEG_EXIF_PREFIX) :]
        if src_meta.exif.startswith(_JPEG_EXIF_PREFIX)
        else src_meta.exif
    )
    dst_tiff = (
        dst_meta.exif[len(_JPEG_EXIF_PREFIX) :]
        if dst_meta.exif.startswith(_JPEG_EXIF_PREFIX)
        else dst_meta.exif
    )

    if src_tiff == dst_tiff:
        return True, f"EXIF identik 100% ({len(src_tiff):,} byte TIFF utuh)."

    return (
        False,
        f"EXIF berbeda: sumber {len(src_tiff)} byte vs hasil {len(dst_tiff)} byte.",
    )
