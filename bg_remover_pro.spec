# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building single-file Windows BGRemoverPro.exe."""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

ROOT = Path(SPECPATH)
ICON_PATH = ROOT / "assets" / "app.ico"

datas = []
datas += collect_data_files("customtkinter")
datas += collect_data_files("onnxruntime")
if ICON_PATH.is_file():
    datas.append((str(ICON_PATH), "assets"))

binaries = []
binaries += collect_dynamic_libs("onnxruntime")

hiddenimports = [
    "PIL._tkinter_finder",
    "PIL.PngImagePlugin",
    "PIL.JpegImagePlugin",
    "PIL.WebPImagePlugin",
    "PIL.TiffImagePlugin",
    "PIL.BmpImagePlugin",
    "customtkinter",
]
hiddenimports += collect_submodules("onnxruntime")

a = Analysis(
    ["main.py"],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "matplotlib",
        "scipy",
        "pandas",
        "pytest",
        "IPython",
        "jupyter",
        "torch",
        "tensorflow",
        "numba",
        "llvmlite",
    ],
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="BGRemoverPro",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # Keep UPX off to avoid false-positive antivirus warnings on Windows
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # Windowed GUI app (no black terminal window)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)
