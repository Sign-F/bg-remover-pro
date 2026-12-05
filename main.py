"""Entry point for BG Remover Pro (GUI by default, optional --cli mode)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src import __app_name__, __version__
from src.bg_remover import SUPPORTED_EXTENSIONS, BackgroundRemoverEngine, RemovalOptions
from src.metadata_handler import verify_exif_preserved
from src.model_manager import DEFAULT_MODEL_KEY, MODELS


def run_cli(args: argparse.Namespace) -> int:
    engine = BackgroundRemoverEngine()
    options = RemovalOptions(
        model_key=args.model,
        refine_edges=not args.no_refine_edges,
        mask_offset_px=args.mask_offset,
        decontaminate_colors=not args.no_decontaminate,
        feather_radius=args.feather,
        preserve_timestamps=not args.no_preserve_timestamps,
    )

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] File/folder tidak ditemukan: {input_path}", file=sys.stderr)
        return 1

    files = (
        sorted(p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
        if input_path.is_dir()
        else [input_path]
    )

    if not files:
        print("[ERROR] Tidak ada file gambar yang didukung ditemukan.", file=sys.stderr)
        return 1

    def on_dl(done: int, total: int) -> None:
        pct = min(100.0, (done / max(1, total)) * 100.0)
        print(f"\rMengunduh model {args.model}: {pct:5.1f}%", end="", flush=True)
        if done >= total:
            print()

    for idx, src in enumerate(files, start=1):
        if args.output:
            out_arg = Path(args.output)
            if input_path.is_dir() or out_arg.is_dir():
                dst = out_arg / f"{src.stem}{args.suffix}.png"
            else:
                dst = out_arg
        else:
            dst = src.parent / "hasil_nobg" / f"{src.stem}{args.suffix}.png"

        print(f"[{idx}/{len(files)}] Memproses {src.name} -> {dst} ...")
        res = engine.process_file(src, dst, options=options, download_progress=on_dl)
        ok, msg = verify_exif_preserved(src, res.output_path)
        print(f"  Selesai ({res.width}x{res.height}, {res.provider_used}) | Metadata: {msg}")
        if not ok:
            return 2

    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="BGRemoverPro",
        description=f"{__app_name__} v{__version__} — AI Background Remover (PNG Transparan + Metadata Utuh)",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Jalankan dalam mode command-line tanpa GUI",
    )
    parser.add_argument("input", nargs="?", help="Path file gambar atau folder (untuk mode --cli)")
    parser.add_argument("-o", "--output", help="Path file/folder output PNG")
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL_KEY,
        choices=list(MODELS.keys()),
        help=f"Model AI yang digunakan (default: {DEFAULT_MODEL_KEY})",
    )
    parser.add_argument("--suffix", default="_nobg", help="Akhiran nama file output (default: _nobg)")
    parser.add_argument(
        "--mask-offset",
        type=float,
        default=0.0,
        help="Geser pinggir mask dalam piksel: positif (+0.5..+5) memperluas, negatif (-5..-0.5) mengikis",
    )
    parser.add_argument("--feather", type=float, default=0.0, help="Radius feather pinggir (px)")
    parser.add_argument("--no-refine-edges", action="store_true", help="Matikan penyelarasan tepi Guided Filter")
    parser.add_argument("--no-decontaminate", action="store_true", help="Matikan hapus halo pinggir")
    parser.add_argument(
        "--no-preserve-timestamps",
        action="store_true",
        help="Jangan salin waktu modifikasi file asli",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    if not raw_argv:
        from src.gui import launch_gui

        launch_gui()
        return 0

    args = parse_args(raw_argv)
    if args.cli or args.input:
        if not args.input:
            print("[ERROR] Sertakan path gambar/folder untuk mode --cli.", file=sys.stderr)
            return 1
        return run_cli(args)

    from src.gui import launch_gui

    launch_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
