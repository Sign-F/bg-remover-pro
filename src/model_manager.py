"""AI model registry and safe streaming downloader for ONNX background removal models."""

from __future__ import annotations

import os
import shutil
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a supported ONNX background-removal model."""

    key: str
    display_name: str
    description: str
    filename: str
    url: str
    size_mb: int
    input_size: Tuple[int, int]
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    postprocess: str  # "auto_sigmoid" or "minmax"
    output_index: int = 0  # Primary high-res mask output tensor index in ONNX graph


MODELS: Dict[str, ModelSpec] = {
    "bria-rmbg-2.0": ModelSpec(
        key="bria-rmbg-2.0",
        display_name="BRIA RMBG 2.0 (Rekomendasi — Paling Presisi)",
        description="Model SOTA terbaru & default rembg: tepi tajam dan paling tahan memakan area gelap (~977 MB).",
        filename="bria-rmbg-2.0.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/bria-rmbg-2.0.onnx",
        size_mb=977,
        input_size=(1024, 1024),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        postprocess="minmax",
        output_index=0,
    ),
    "birefnet-general": ModelSpec(
        key="birefnet-general",
        display_name="BiRefNet General (Objek Umum & Detail Halus)",
        description="Model akurat untuk objek umum, produk, rambut & detail rumit (~973 MB).",
        filename="BiRefNet-general-epoch_244.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx",
        size_mb=973,
        input_size=(1024, 1024),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        postprocess="auto_sigmoid",
        output_index=0,
    ),
    "birefnet-dynamic": ModelSpec(
        key="birefnet-dynamic",
        display_name="BiRefNet Dynamic (Multi-Skala & Rasio Bebas)",
        description="Varian BiRefNet yang dilatih multi-resolusi untuk foto portrait/landscape non-persegi (~927 MB).",
        filename="BiRefNet_dynamic-1024x1024.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet_dynamic-1024x1024.onnx",
        size_mb=927,
        input_size=(1024, 1024),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        postprocess="auto_sigmoid",
        output_index=0,
    ),
    "birefnet-portrait": ModelSpec(
        key="birefnet-portrait",
        display_name="BiRefNet Portrait (Khusus Foto Orang)",
        description="Dioptimalkan khusus untuk foto manusia, pas foto, & helai rambut halus (~973 MB).",
        filename="BiRefNet-portrait-epoch_150.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-portrait-epoch_150.onnx",
        size_mb=973,
        input_size=(1024, 1024),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        postprocess="auto_sigmoid",
        output_index=0,
    ),
    "birefnet-general-lite": ModelSpec(
        key="birefnet-general-lite",
        display_name="BiRefNet Lite (Cepat & Sangat Akurat)",
        description="Versi ringan BiRefNet — lebih cepat di CPU dengan kualitas tetap tajam (~224 MB).",
        filename="BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        size_mb=224,
        input_size=(1024, 1024),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        postprocess="auto_sigmoid",
        output_index=0,
    ),
    "isnet-general-use": ModelSpec(
        key="isnet-general-use",
        display_name="IS-Net General (Ringan & Cepat)",
        description="Model ringan dan cepat untuk batch besar atau PC dengan RAM terbatas (~178 MB).",
        filename="isnet-general-use.onnx",
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        size_mb=178,
        input_size=(1024, 1024),
        mean=(0.5, 0.5, 0.5),
        std=(1.0, 1.0, 1.0),
        postprocess="minmax",
        output_index=0,
    ),
}

DEFAULT_MODEL_KEY = "bria-rmbg-2.0"


def get_app_base_dir() -> Path:
    """Return directory of the running executable (PyInstaller) or project root."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_models_dir() -> Path:
    """Return writable directory for caching downloaded ONNX models."""
    env_dir = os.environ.get("BGREMOVER_MODELS_DIR")
    if env_dir:
        path = Path(env_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    # Portable mode: if a 'models' folder exists beside the .exe, use it
    portable_dir = get_app_base_dir() / "models"
    if portable_dir.is_dir():
        return portable_dir

    if sys.platform == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        path = Path(local_appdata) / "BGRemoverPro" / "models"
    elif sys.platform == "darwin":
        path = Path.home() / "Library" / "Caches" / "BGRemoverPro" / "models"
    else:
        path = Path.home() / ".cache" / "bg-remover-pro" / "models"

    path.mkdir(parents=True, exist_ok=True)
    return path


def get_model_spec(model_key: str) -> ModelSpec:
    if model_key not in MODELS:
        raise ValueError(f"Model tidak dikenal: {model_key}. Pilihan: {list(MODELS.keys())}")
    return MODELS[model_key]


def list_models() -> List[ModelSpec]:
    return list(MODELS.values())


def get_model_path(model_key: str) -> Path:
    """Return the local filesystem path where a model is stored (or will be stored)."""
    spec = get_model_spec(model_key)

    # Check portable directory first
    portable_candidate = get_app_base_dir() / "models" / spec.filename
    if portable_candidate.is_file() and portable_candidate.stat().st_size > 1_000_000:
        return portable_candidate

    # Check legacy rembg caches (~/.u2net and ~/.rembg/models) so existing users don't re-download!
    rembg_candidates = [
        Path.home() / ".u2net" / spec.filename,
        Path.home() / ".u2net" / f"{spec.key}.onnx",
        Path.home() / ".rembg" / "models" / spec.key / spec.filename,
        Path.home() / ".rembg" / "models" / spec.key / f"{spec.key}.onnx",
    ]
    for candidate in rembg_candidates:
        if candidate.is_file() and candidate.stat().st_size > 1_000_000:
            return candidate

    return get_models_dir() / spec.filename


def is_model_downloaded(model_key: str) -> bool:
    path = get_model_path(model_key)
    return path.is_file() and path.stat().st_size > 1_000_000


def import_local_model(model_key: str, source_onnx_path: str | Path) -> Path:
    """Copy a manually downloaded .onnx model into the app's cache folder."""
    spec = get_model_spec(model_key)
    src = Path(source_onnx_path)
    if not src.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {src}")
    dest = get_models_dir() / spec.filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest


def download_model(
    model_key: str,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    """Download an ONNX model atomically with progress reporting and cancellation."""
    spec = get_model_spec(model_key)
    existing = get_model_path(model_key)
    if existing.is_file() and existing.stat().st_size > 1_000_000:
        if progress_callback:
            size = existing.stat().st_size
            progress_callback(size, size)
        return existing

    dest = get_models_dir() / spec.filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")

    req = urllib.request.Request(
        spec.url,
        headers={
            "User-Agent": "BGRemoverPro/1.0 (+https://github.com)",
            "Accept": "application/octet-stream",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            total_header = response.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else spec.size_mb * 1024 * 1024
            downloaded = 0
            chunk_size = 512 * 1024  # 512 KB chunks

            with open(part_path, "wb") as out_fh:
                while True:
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Download model dibatalkan oleh pengguna.")
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback:
                        progress_callback(downloaded, total_bytes)

        if part_path.stat().st_size < 1_000_000:
            raise IOError("File model yang diunduh terlalu kecil atau rusak.")

        os.replace(part_path, dest)
        return dest

    except Exception:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise
