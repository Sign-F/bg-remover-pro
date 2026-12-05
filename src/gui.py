"""Modern Windows desktop GUI for BG Remover Pro using CustomTkinter."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Dict, List, Optional

import customtkinter as ctk
from PIL import Image, ImageDraw

from src import __app_name__, __version__
from src.bg_remover import (
    SUPPORTED_EXTENSIONS,
    BackgroundRemoverEngine,
    RemovalOptions,
)
from src.metadata_handler import (
    apply_exif_orientation,
    extract_metadata,
    inspect_metadata_summary,
    verify_exif_preserved,
)
from src.model_manager import (
    DEFAULT_MODEL_KEY,
    MODELS,
    import_local_model,
    is_model_downloaded,
    list_models,
)
from src.win_dnd import enable_windows_file_drop


@dataclass
class QueueItem:
    source_path: Path
    output_path: Optional[Path] = None
    status: str = "Menunggu"  # Menunggu | Memproses | Selesai | Gagal | Dibatalkan
    error_message: str = ""
    exif_status: str = ""


def _create_checkerboard(width: int, height: int, tile: int = 12) -> Image.Image:
    """Create a light/dark checkerboard image to visualize PNG transparency cleanly."""
    img = Image.new("RGBA", (width, height), (210, 214, 220, 255))
    draw = ImageDraw.Draw(img)
    dark = (165, 171, 180, 255)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            if ((x // tile) + (y // tile)) % 2 == 1:
                draw.rectangle([x, y, x + tile - 1, y + tile - 1], fill=dark)
    return img


def _make_preview_image(
    path: Path,
    max_size: tuple[int, int] = (340, 340),
    checkerboard: bool = False,
) -> ctk.CTkImage:
    """Load an image visually upright (respecting EXIF orientation) as a CTkImage preview."""
    meta = extract_metadata(path)
    with Image.open(path) as img:
        img.load()
        display = apply_exif_orientation(img.convert("RGBA"), meta.orientation)

    display.thumbnail(max_size, Image.Resampling.LANCZOS)
    w, h = max(1, display.width), max(1, display.height)

    if checkerboard:
        bg = _create_checkerboard(w, h, tile=10)
        composed = Image.alpha_composite(bg, display).convert("RGB")
    else:
        composed = display.convert("RGB")

    return ctk.CTkImage(light_image=composed, dark_image=composed, size=(w, h))


def _open_folder_in_explorer(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(folder))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])
    else:
        subprocess.Popen(["xdg-open", str(folder)])


class BGRemoverApp(ctk.CTk):
    """Main desktop application window."""

    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title(f"{__app_name__} v{__version__} — AI Background Remover (PNG + Metadata Utuh)")
        self.geometry("1180x760")
        self.minsize(980, 640)

        self._set_window_icon()

        self.engine = BackgroundRemoverEngine()
        self.queue: List[QueueItem] = []
        self.selected_index: Optional[int] = None
        self.custom_output_dir: Optional[Path] = None
        self.last_output_dir: Optional[Path] = None

        self._worker_thread: Optional[threading.Thread] = None
        self._cancel_event = threading.Event()
        self._is_running = False

        # Map display names <-> model keys
        self._display_to_key: Dict[str, str] = {
            spec.display_name: spec.key for spec in list_models()
        }
        self._key_to_display: Dict[str, str] = {
            spec.key: spec.display_name for spec in list_models()
        }

        # Keep references to CTkImages so Tkinter never garbage-collects active previews
        self._preview_before_img: Optional[ctk.CTkImage] = None
        self._preview_after_img: Optional[ctk.CTkImage] = None
        self._queue_row_widgets: List[ctk.CTkFrame] = []

        self._build_ui()
        self._refresh_model_status()

        # Enable native Windows drag & drop after window initializes
        self.after(200, lambda: enable_windows_file_drop(self, self._on_files_dropped))

    def _set_window_icon(self) -> None:
        try:
            base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
            ico_path = base / "assets" / "app.ico"
            if ico_path.is_file() and sys.platform == "win32":
                self.iconbitmap(str(ico_path))
        except Exception:
            pass

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=0, minsize=310)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ==================== LEFT SIDEBAR ====================
        sidebar = ctk.CTkScrollableFrame(self, width=300, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            sidebar,
            text=__app_name__,
            font=ctk.CTkFont(size=22, weight="bold"),
        ).grid(row=0, column=0, padx=18, pady=(18, 2), sticky="w")

        ctk.CTkLabel(
            sidebar,
            text="AI Cutout Presisi • PNG Transparan • Metadata Utuh",
            font=ctk.CTkFont(size=12),
            text_color=("gray40", "gray70"),
            wraplength=260,
            justify="left",
        ).grid(row=1, column=0, padx=18, pady=(0, 14), sticky="w")

        # --- Model AI Section ---
        model_card = ctk.CTkFrame(sidebar)
        model_card.grid(row=2, column=0, padx=14, pady=(0, 12), sticky="ew")
        model_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            model_card,
            text="1. Model AI Background Removal",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        self.model_var = ctk.StringVar(value=self._key_to_display[DEFAULT_MODEL_KEY])
        self.model_menu = ctk.CTkOptionMenu(
            model_card,
            values=list(self._display_to_key.keys()),
            variable=self.model_var,
            command=self._on_model_changed,
        )
        self.model_menu.grid(row=1, column=0, padx=12, pady=(0, 6), sticky="ew")

        self.model_desc_label = ctk.CTkLabel(
            model_card,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=("gray35", "gray75"),
            wraplength=245,
            justify="left",
        )
        self.model_desc_label.grid(row=2, column=0, padx=12, pady=(0, 6), sticky="w")

        self.model_status_label = ctk.CTkLabel(
            model_card,
            text="",
            font=ctk.CTkFont(size=11, weight="bold"),
            justify="left",
        )
        self.model_status_label.grid(row=3, column=0, padx=12, pady=(0, 6), sticky="w")

        self.import_model_btn = ctk.CTkButton(
            model_card,
            text="Import File Model (.onnx) Manual",
            height=28,
            fg_color="transparent",
            border_width=1,
            text_color=("gray15", "gray85"),
            command=self._import_manual_model,
        )
        self.import_model_btn.grid(row=4, column=0, padx=12, pady=(0, 10), sticky="ew")

        # --- Quality & Precision Section ---
        opt_card = ctk.CTkFrame(sidebar)
        opt_card.grid(row=3, column=0, padx=14, pady=(0, 12), sticky="ew")
        opt_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            opt_card,
            text="2. Presisi Potongan & Metadata",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, padx=12, pady=(10, 8), sticky="w")

        self.refine_edges_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            opt_card,
            text="Pertajam Tepi (Guided Filter)",
            variable=self.refine_edges_var,
            font=ctk.CTkFont(size=12),
        ).grid(row=1, column=0, padx=12, pady=(0, 8), sticky="w")

        self.decontam_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            opt_card,
            text="Hapus Halo Pinggir (De-fringe)",
            variable=self.decontam_var,
            font=ctk.CTkFont(size=12),
        ).grid(row=2, column=0, padx=12, pady=(0, 8), sticky="w")

        self.preserve_time_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            opt_card,
            text="Pertahankan Tanggal File Asli",
            variable=self.preserve_time_var,
            font=ctk.CTkFont(size=12),
        ).grid(row=3, column=0, padx=12, pady=(0, 10), sticky="w")

        self.mask_offset_label = ctk.CTkLabel(
            opt_card,
            text="Geser Pinggir Mask: 0.0 px (Normal)",
            font=ctk.CTkFont(size=12),
        )
        self.mask_offset_label.grid(row=4, column=0, padx=12, pady=(0, 2), sticky="w")

        self.mask_offset_var = ctk.DoubleVar(value=0.0)
        ctk.CTkSlider(
            opt_card,
            from_=-3.0,
            to=3.0,
            number_of_steps=12,
            variable=self.mask_offset_var,
            command=self._on_mask_offset_changed,
        ).grid(row=5, column=0, padx=12, pady=(0, 8), sticky="ew")

        self.feather_label = ctk.CTkLabel(
            opt_card,
            text="Haluskan Pinggir (Feather): 0.0 px",
            font=ctk.CTkFont(size=12),
        )
        self.feather_label.grid(row=6, column=0, padx=12, pady=(0, 2), sticky="w")

        self.feather_var = ctk.DoubleVar(value=0.0)
        ctk.CTkSlider(
            opt_card,
            from_=0.0,
            to=3.0,
            number_of_steps=30,
            variable=self.feather_var,
            command=self._on_feather_changed,
        ).grid(row=7, column=0, padx=12, pady=(0, 10), sticky="ew")

        meta_badge = ctk.CTkFrame(opt_card, fg_color=("#dff5e6", "#163825"))
        meta_badge.grid(row=8, column=0, padx=12, pady=(0, 10), sticky="ew")
        ctk.CTkLabel(
            meta_badge,
            text="✓ Metadata JPG (EXIF, XMP, ICC,\n   DPI, IPTC) disalin utuh ke PNG\n   transparan tanpa diubah.",
            font=ctk.CTkFont(size=11),
            text_color=("#155724", "#7ee2a8"),
            justify="left",
        ).pack(padx=10, pady=8, anchor="w")

        # --- Output Settings Section ---
        out_card = ctk.CTkFrame(sidebar)
        out_card.grid(row=4, column=0, padx=14, pady=(0, 14), sticky="ew")
        out_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            out_card,
            text="3. Pengaturan Output PNG",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        ctk.CTkLabel(
            out_card,
            text="Akhiran nama file (kosong = nama sama):",
            font=ctk.CTkFont(size=11),
            text_color=("gray35", "gray75"),
        ).grid(row=1, column=0, padx=12, pady=(0, 2), sticky="w")

        self.suffix_var = ctk.StringVar(value="_nobg")
        ctk.CTkEntry(
            out_card,
            textvariable=self.suffix_var,
            placeholder_text="_nobg",
        ).grid(row=2, column=0, padx=12, pady=(0, 8), sticky="ew")

        self.out_dir_label = ctk.CTkLabel(
            out_card,
            text="Folder output: <folder sumber>/hasil_nobg",
            font=ctk.CTkFont(size=11),
            text_color=("gray35", "gray75"),
            wraplength=245,
            justify="left",
        )
        self.out_dir_label.grid(row=3, column=0, padx=12, pady=(0, 6), sticky="w")

        dir_btn_row = ctk.CTkFrame(out_card, fg_color="transparent")
        dir_btn_row.grid(row=4, column=0, padx=12, pady=(0, 10), sticky="ew")
        dir_btn_row.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            dir_btn_row,
            text="Pilih Folder",
            height=28,
            command=self._choose_output_dir,
        ).grid(row=0, column=0, padx=(0, 4), sticky="ew")

        ctk.CTkButton(
            dir_btn_row,
            text="Default",
            height=28,
            fg_color="gray35",
            hover_color="gray45",
            command=self._reset_output_dir,
        ).grid(row=0, column=1, padx=(4, 0), sticky="ew")

        # ==================== RIGHT MAIN AREA ====================
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=14, pady=14)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)

        # --- Top Toolbar ---
        toolbar = ctk.CTkFrame(main)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        toolbar.grid_columnconfigure(4, weight=1)

        self.add_files_btn = ctk.CTkButton(
            toolbar,
            text="+ Pilih Gambar",
            width=125,
            command=self._pick_files,
        )
        self.add_files_btn.grid(row=0, column=0, padx=(10, 6), pady=10)

        self.add_folder_btn = ctk.CTkButton(
            toolbar,
            text="+ Pilih Folder",
            width=120,
            fg_color="#3b4252",
            hover_color="#4c566a",
            command=self._pick_folder,
        )
        self.add_folder_btn.grid(row=0, column=1, padx=6, pady=10)

        self.clear_btn = ctk.CTkButton(
            toolbar,
            text="Bersihkan",
            width=95,
            fg_color="transparent",
            border_width=1,
            text_color=("gray15", "gray85"),
            command=self._clear_queue,
        )
        self.clear_btn.grid(row=0, column=2, padx=6, pady=10)

        self.open_out_btn = ctk.CTkButton(
            toolbar,
            text="Buka Hasil",
            width=100,
            fg_color="#2e7d32",
            hover_color="#256628",
            state="disabled",
            command=self._open_last_output,
        )
        self.open_out_btn.grid(row=0, column=3, padx=6, pady=10)

        self.run_btn = ctk.CTkButton(
            toolbar,
            text="Hapus Background",
            width=165,
            height=34,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#1f6aa5",
            hover_color="#144d7a",
            command=self._start_or_cancel,
        )
        self.run_btn.grid(row=0, column=5, padx=(6, 10), pady=10, sticky="e")

        # --- Content Split: Queue (left) + Preview/Metadata Tabs (right) ---
        content = ctk.CTkFrame(main, fg_color="transparent")
        content.grid(row=1, column=0, sticky="nsew")
        content.grid_columnconfigure(0, weight=2, minsize=250)
        content.grid_columnconfigure(1, weight=5)
        content.grid_rowconfigure(0, weight=1)

        # Queue panel
        queue_panel = ctk.CTkFrame(content)
        queue_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        queue_panel.grid_columnconfigure(0, weight=1)
        queue_panel.grid_rowconfigure(1, weight=1)

        self.queue_header_label = ctk.CTkLabel(
            queue_panel,
            text="Antrean Gambar (0) — Drag & Drop didukung",
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.queue_header_label.grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        self.queue_scroll = ctk.CTkScrollableFrame(queue_panel)
        self.queue_scroll.grid(row=1, column=0, padx=8, pady=(0, 8), sticky="nsew")
        self.queue_scroll.grid_columnconfigure(0, weight=1)

        self.empty_hint_label = ctk.CTkLabel(
            self.queue_scroll,
            text="Belum ada gambar.\n\nKlik '+ Pilih Gambar' atau\nseret (drag & drop) file JPG/PNG\nke jendela ini.",
            text_color=("gray45", "gray60"),
            justify="center",
        )
        self.empty_hint_label.grid(row=0, column=0, padx=16, pady=60)

        # Right Tabview: Preview & Metadata Verification
        self.tabview = ctk.CTkTabview(content)
        self.tabview.grid(row=0, column=1, sticky="nsew")

        tab_preview = self.tabview.add("Preview Sebelum & Sesudah")
        tab_meta = self.tabview.add("Verifikasi Metadata")

        tab_preview.grid_columnconfigure((0, 1), weight=1)
        tab_preview.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            tab_preview,
            text="Asli (Sumber)",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=0, column=0, pady=(4, 4))

        ctk.CTkLabel(
            tab_preview,
            text="Hasil (PNG Transparan)",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=0, column=1, pady=(4, 4))

        before_box = ctk.CTkFrame(tab_preview)
        before_box.grid(row=1, column=0, sticky="nsew", padx=(4, 5), pady=4)
        before_box.grid_columnconfigure(0, weight=1)
        before_box.grid_rowconfigure(0, weight=1)

        self.before_preview_label = ctk.CTkLabel(
            before_box,
            text="Pilih gambar untuk\nmelihat preview",
            text_color=("gray45", "gray60"),
        )
        self.before_preview_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        after_box = ctk.CTkFrame(tab_preview)
        after_box.grid(row=1, column=1, sticky="nsew", padx=(5, 4), pady=4)
        after_box.grid_columnconfigure(0, weight=1)
        after_box.grid_rowconfigure(0, weight=1)

        self.after_preview_label = ctk.CTkLabel(
            after_box,
            text="Hasil PNG transparan\nakan muncul di sini",
            text_color=("gray45", "gray60"),
        )
        self.after_preview_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        # Metadata tab
        tab_meta.grid_columnconfigure(0, weight=1)
        tab_meta.grid_rowconfigure(1, weight=1)

        self.meta_verify_banner = ctk.CTkLabel(
            tab_meta,
            text="Pilih gambar di antrean untuk melihat detail metadata (EXIF, XMP, ICC, DPI, IPTC).",
            font=ctk.CTkFont(size=12, weight="bold"),
            justify="left",
            anchor="w",
        )
        self.meta_verify_banner.grid(row=0, column=0, padx=8, pady=(6, 6), sticky="ew")

        self.meta_textbox = ctk.CTkTextbox(
            tab_meta,
            font=ctk.CTkFont(family="Consolas" if sys.platform == "win32" else "Menlo", size=12),
            wrap="word",
        )
        self.meta_textbox.grid(row=1, column=0, padx=8, pady=(0, 8), sticky="nsew")
        self.meta_textbox.configure(state="disabled")

        # --- Bottom Status & Progress Bar ---
        footer = ctk.CTkFrame(main)
        footer.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        footer.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(
            footer,
            text="Siap. Tambahkan gambar JPG/PNG untuk memulai.",
            font=ctk.CTkFont(size=12),
            anchor="w",
        )
        self.status_label.grid(row=0, column=0, padx=12, pady=(8, 4), sticky="ew")

        self.progress_bar = ctk.CTkProgressBar(footer)
        self.progress_bar.grid(row=1, column=0, padx=12, pady=(0, 10), sticky="ew")
        self.progress_bar.set(0.0)

    # ==================== EVENT HANDLERS ====================

    def _current_model_key(self) -> str:
        return self._display_to_key.get(self.model_var.get(), DEFAULT_MODEL_KEY)

    def _on_model_changed(self, _choice: str) -> None:
        self._refresh_model_status()

    def _refresh_model_status(self) -> None:
        key = self._current_model_key()
        spec = MODELS[key]
        self.model_desc_label.configure(text=spec.description)
        if is_model_downloaded(key):
            self.model_status_label.configure(
                text="✓ Model sudah tersimpan lokal (siap offline)",
                text_color=("#1b7f3a", "#66e095"),
            )
        else:
            self.model_status_label.configure(
                text=f"↓ Akan diunduh otomatis saat mulai (~{spec.size_mb} MB)",
                text_color=("#b26a00", "#f6c177"),
            )

    def _on_mask_offset_changed(self, val: float) -> None:
        v = round(float(val) * 2.0) / 2.0
        if v > 0.05:
            tag = "Perluas"
        elif v < -0.05:
            tag = "Kikis"
        else:
            tag = "Normal"
        self.mask_offset_label.configure(text=f"Geser Pinggir Mask: {v:+.1f} px ({tag})")

    def _on_feather_changed(self, val: float) -> None:
        self.feather_label.configure(text=f"Haluskan Pinggir (Feather): {val:.1f} px")

    def _import_manual_model(self) -> None:
        key = self._current_model_key()
        spec = MODELS[key]
        chosen = filedialog.askopenfilename(
            title=f"Pilih file {spec.filename}",
            filetypes=[("ONNX Model", "*.onnx"), ("Semua File", "*.*")],
        )
        if not chosen:
            return
        try:
            import_local_model(key, chosen)
            self._refresh_model_status()
            messagebox.showinfo(
                "Model Diimpor",
                f"Model {spec.display_name} berhasil disalin dan siap digunakan secara offline.",
            )
        except Exception as exc:
            messagebox.showerror("Gagal Import Model", str(exc))

    def _choose_output_dir(self) -> None:
        folder = filedialog.askdirectory(title="Pilih Folder Output PNG")
        if folder:
            self.custom_output_dir = Path(folder)
            self.out_dir_label.configure(text=f"Folder output: {self.custom_output_dir}")

    def _reset_output_dir(self) -> None:
        self.custom_output_dir = None
        self.out_dir_label.configure(text="Folder output: <folder sumber>/hasil_nobg")

    def _pick_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Pilih Gambar (JPG, JPEG, PNG, WEBP, BMP, TIFF)",
            filetypes=[
                ("Gambar", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff"),
                ("JPEG / JPG", "*.jpg *.jpeg"),
                ("Semua File", "*.*"),
            ],
        )
        if paths:
            self._add_paths([Path(p) for p in paths])

    def _pick_folder(self) -> None:
        folder = filedialog.askdirectory(title="Pilih Folder Berisi Gambar")
        if folder:
            self._add_paths([Path(folder)])

    def _on_files_dropped(self, raw_paths: List[str]) -> None:
        if self._is_running:
            return
        self._add_paths([Path(p) for p in raw_paths])

    def _add_paths(self, paths: List[Path]) -> None:
        existing = {item.source_path.resolve() for item in self.queue}
        added = 0
        for p in paths:
            candidates = (
                sorted(p.iterdir()) if p.is_dir() else [p]
            )
            for c in candidates:
                if c.is_file() and c.suffix.lower() in SUPPORTED_EXTENSIONS:
                    resolved = c.resolve()
                    if resolved not in existing:
                        self.queue.append(QueueItem(source_path=resolved))
                        existing.add(resolved)
                        added += 1

        if added > 0:
            self._rebuild_queue_list()
            if self.selected_index is None:
                self._select_item(0)
            self.status_label.configure(text=f"{added} gambar ditambahkan (total {len(self.queue)} gambar).")

    def _clear_queue(self) -> None:
        if self._is_running:
            return
        self.queue.clear()
        self.selected_index = None
        self._rebuild_queue_list()
        self.before_preview_label.configure(image=None, text="Pilih gambar untuk\nmelihat preview")
        self.after_preview_label.configure(image=None, text="Hasil PNG transparan\nakan muncul di sini")
        self._set_meta_text("Pilih gambar di antrean untuk melihat metadata.", None)
        self.status_label.configure(text="Antrean dibersihkan.")
        self.progress_bar.set(0.0)

    def _rebuild_queue_list(self) -> None:
        for w in self._queue_row_widgets:
            w.destroy()
        self._queue_row_widgets.clear()

        self.queue_header_label.configure(
            text=f"Antrean Gambar ({len(self.queue)}) — Drag & Drop didukung"
        )

        if not self.queue:
            self.empty_hint_label.grid(row=0, column=0, padx=16, pady=60)
            return

        self.empty_hint_label.grid_forget()

        status_colors = {
            "Menunggu": ("gray45", "gray65"),
            "Memproses": ("#0b5ed7", "#6ea8fe"),
            "Selesai": ("#157347", "#75b798"),
            "Gagal": ("#b02a37", "#ea868f"),
            "Dibatalkan": ("#997404", "#ffda6a"),
        }

        for idx, item in enumerate(self.queue):
            is_sel = idx == self.selected_index
            row = ctk.CTkFrame(
                self.queue_scroll,
                fg_color=("#cfe2ff", "#1d3557") if is_sel else ("gray88", "gray20"),
                corner_radius=6,
            )
            row.grid(row=idx, column=0, padx=4, pady=3, sticky="ew")
            row.grid_columnconfigure(0, weight=1)

            name_lbl = ctk.CTkLabel(
                row,
                text=item.source_path.name,
                font=ctk.CTkFont(size=12, weight="bold" if is_sel else "normal"),
                anchor="w",
            )
            name_lbl.grid(row=0, column=0, padx=(8, 4), pady=(6, 0), sticky="ew")

            stat_lbl = ctk.CTkLabel(
                row,
                text=item.status,
                font=ctk.CTkFont(size=11),
                text_color=status_colors.get(item.status, ("gray40", "gray70")),
                anchor="w",
            )
            stat_lbl.grid(row=1, column=0, padx=(8, 4), pady=(0, 6), sticky="ew")

            for widget in (row, name_lbl, stat_lbl):
                widget.bind("<Button-1>", lambda _e, i=idx: self._select_item(i))

            self._queue_row_widgets.append(row)

    def _select_item(self, idx: int) -> None:
        if idx < 0 or idx >= len(self.queue):
            return
        self.selected_index = idx
        self._rebuild_queue_list()
        item = self.queue[idx]

        # Update Before preview
        try:
            self._preview_before_img = _make_preview_image(item.source_path, checkerboard=False)
            self.before_preview_label.configure(image=self._preview_before_img, text="")
        except Exception as exc:
            self.before_preview_label.configure(image=None, text=f"Gagal preview:\n{exc}")

        # Update After preview
        if item.output_path and item.output_path.is_file():
            try:
                self._preview_after_img = _make_preview_image(item.output_path, checkerboard=True)
                self.after_preview_label.configure(image=self._preview_after_img, text="")
            except Exception as exc:
                self.after_preview_label.configure(image=None, text=f"Gagal preview hasil:\n{exc}")
        else:
            msg = f"Gagal:\n{item.error_message}" if item.status == "Gagal" else "Belum diproses"
            self.after_preview_label.configure(image=None, text=msg)

        # Update Metadata verification tab
        self._update_metadata_panel(item)

    def _set_meta_text(self, text: str, banner_color: Optional[tuple[str, str]]) -> None:
        self.meta_textbox.configure(state="normal")
        self.meta_textbox.delete("1.0", tk.END)
        self.meta_textbox.insert("1.0", text)
        self.meta_textbox.configure(state="disabled")
        if banner_color:
            self.meta_verify_banner.configure(text_color=banner_color)

    def _update_metadata_panel(self, item: QueueItem) -> None:
        lines: List[str] = []
        try:
            src_summary = inspect_metadata_summary(item.source_path)
            lines.append(f"=== FILE SUMBER: {item.source_path.name} ===")
            for k, v in src_summary.items():
                lines.append(f"  {k:<18}: {v}")
        except Exception as exc:
            lines.append(f"Gagal membaca metadata sumber: {exc}")

        if item.output_path and item.output_path.is_file():
            lines.append("")
            try:
                dst_summary = inspect_metadata_summary(item.output_path)
                lines.append(f"=== FILE HASIL: {item.output_path.name} ===")
                for k, v in dst_summary.items():
                    lines.append(f"  {k:<18}: {v}")

                ok, verify_msg = verify_exif_preserved(item.source_path, item.output_path)
                banner = f"✓ {verify_msg}" if ok else f"⚠ {verify_msg}"
                self.meta_verify_banner.configure(text=banner)
                self._set_meta_text(
                    "\n".join(lines),
                    ("#157347", "#75b798") if ok else ("#b02a37", "#ea868f"),
                )
                return
            except Exception as exc:
                lines.append(f"Gagal membaca metadata hasil: {exc}")

        self.meta_verify_banner.configure(
            text="Proses gambar untuk memverifikasi keutuhan metadata pada file PNG hasil."
        )
        self._set_meta_text("\n".join(lines), ("gray30", "gray80"))

    # ==================== PROCESSING WORKER ====================

    def _resolve_output_path(self, source_path: Path) -> Path:
        suffix = self.suffix_var.get().strip()
        out_dir = self.custom_output_dir or (source_path.parent / "hasil_nobg")
        out_name = f"{source_path.stem}{suffix}.png"
        return out_dir / out_name

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for widget in (
            self.add_files_btn,
            self.add_folder_btn,
            self.clear_btn,
            self.model_menu,
            self.import_model_btn,
        ):
            widget.configure(state=state)

    def _start_or_cancel(self) -> None:
        if self._is_running:
            self._cancel_event.set()
            self.status_label.configure(text="Membatalkan proses...")
            self.run_btn.configure(state="disabled")
            return

        if not self.queue:
            messagebox.showwarning("Belum Ada Gambar", "Tambahkan minimal 1 gambar terlebih dahulu.")
            return

        self._cancel_event.clear()
        self._is_running = True
        self._set_controls_enabled(False)
        self.run_btn.configure(
            text="Batal",
            fg_color="#b02a37",
            hover_color="#8a1f2a",
        )
        self.progress_bar.set(0.0)

        options = RemovalOptions(
            model_key=self._current_model_key(),
            refine_edges=bool(self.refine_edges_var.get()),
            mask_offset_px=float(self.mask_offset_var.get()),
            decontaminate_colors=bool(self.decontam_var.get()),
            feather_radius=float(self.feather_var.get()),
            preserve_timestamps=bool(self.preserve_time_var.get()),
        )

        self._worker_thread = threading.Thread(
            target=self._run_batch_worker,
            args=(options,),
            daemon=True,
        )
        self._worker_thread.start()

    def _run_batch_worker(self, options: RemovalOptions) -> None:
        total = len(self.queue)
        succeeded = 0
        failed = 0

        def on_download_progress(done_bytes: int, total_bytes: int) -> None:
            pct = min(1.0, done_bytes / max(1, total_bytes))
            mb_done = done_bytes / (1024 * 1024)
            mb_tot = total_bytes / (1024 * 1024)
            self.after(
                0,
                lambda: (
                    self.progress_bar.set(pct),
                    self.status_label.configure(
                        text=f"Mengunduh model AI ({MODELS[options.model_key].display_name}): "
                        f"{mb_done:.1f} / {mb_tot:.1f} MB ({pct * 100:.0f}%)"
                    ),
                ),
            )

        try:
            self.after(
                0,
                lambda: self.status_label.configure(
                    text="Menyiapkan model AI (download otomatis jika belum ada)..."
                ),
            )
            self.engine.ensure_session(
                options.model_key,
                download_progress=on_download_progress,
                cancel_event=self._cancel_event,
            )
            self.after(0, self._refresh_model_status)

            for idx, item in enumerate(self.queue):
                if self._cancel_event.is_set():
                    item.status = "Dibatalkan"
                    continue

                item.status = "Memproses"
                item.error_message = ""
                self.after(
                    0,
                    lambda i=idx, name=item.source_path.name: (
                        self._rebuild_queue_list(),
                        self.status_label.configure(
                            text=f"Memproses ({i + 1}/{total}): {name} [{self.engine.active_provider}]..."
                        ),
                    ),
                )

                out_path = self._resolve_output_path(item.source_path)
                try:
                    result = self.engine.process_file(
                        item.source_path,
                        out_path,
                        options=options,
                        cancel_event=self._cancel_event,
                    )
                    item.output_path = result.output_path
                    item.status = "Selesai"
                    self.last_output_dir = result.output_path.parent
                    succeeded += 1
                except InterruptedError:
                    item.status = "Dibatalkan"
                    break
                except Exception as exc:
                    item.status = "Gagal"
                    item.error_message = str(exc)
                    failed += 1

                progress = (idx + 1) / max(1, total)
                self.after(
                    0,
                    lambda p=progress, i=idx: (
                        self.progress_bar.set(p),
                        self._rebuild_queue_list(),
                        self._select_item(i) if self.selected_index == i else None,
                    ),
                )

        except InterruptedError:
            self.after(
                0,
                lambda: self.status_label.configure(text="Proses dibatalkan oleh pengguna."),
            )
        except Exception as exc:
            err_msg = str(exc)
            self.after(
                0,
                lambda m=err_msg: (
                    self.status_label.configure(text=f"Error: {m}"),
                    messagebox.showerror("Gagal Memuat Model / Memproses", m),
                ),
            )
        finally:
            self.after(0, lambda: self._on_worker_finished(succeeded, failed, total))

    def _on_worker_finished(self, succeeded: int, failed: int, total: int) -> None:
        self._is_running = False
        self._set_controls_enabled(True)
        self.run_btn.configure(
            state="normal",
            text="Hapus Background",
            fg_color="#1f6aa5",
            hover_color="#144d7a",
        )
        if self.last_output_dir and self.last_output_dir.is_dir():
            self.open_out_btn.configure(state="normal")

        self._rebuild_queue_list()
        if self.selected_index is not None:
            self._select_item(self.selected_index)

        if self._cancel_event.is_set():
            self.status_label.configure(
                text=f"Dibatalkan. Selesai: {succeeded}/{total} gambar."
            )
        elif failed == 0 and succeeded > 0:
            self.status_label.configure(
                text=f"✓ Selesai! {succeeded} gambar berhasil disimpan sebagai PNG transparan (metadata utuh)."
            )
        elif succeeded > 0:
            self.status_label.configure(
                text=f"Selesai sebagian: {succeeded} berhasil, {failed} gagal dari {total} gambar."
            )

    def _open_last_output(self) -> None:
        if self.last_output_dir:
            _open_folder_in_explorer(self.last_output_dir)


def launch_gui() -> None:
    app = BGRemoverApp()
    app.mainloop()
