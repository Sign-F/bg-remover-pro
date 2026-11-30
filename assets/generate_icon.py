"""Generate a crisp multi-resolution Windows .ico icon for BG Remover Pro."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw


def generate_app_icon(output_ico: str | Path) -> Path:
    out_path = Path(output_ico)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark-blue background badge
    pad = 12
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=48,
        fill=(20, 42, 76, 255),
        outline=(56, 152, 236, 255),
        width=6,
    )

    # Right-half checkerboard representing transparent PNG output
    tile = 16
    for y in range(44, size - 44, tile):
        for x in range(size // 2, size - 44, tile):
            color = (225, 232, 240, 255) if ((x // tile) + (y // tile)) % 2 == 0 else (165, 178, 194, 255)
            draw.rectangle([x, y, min(x + tile - 1, size - 45), min(y + tile - 1, size - 45)], fill=color)

    # Left-half solid studio blue gradient card
    draw.rectangle([44, 44, size // 2, size - 44], fill=(41, 121, 219, 255))

    # Crisp subject silhouette centered across the split line
    draw.ellipse([96, 62, 160, 126], fill=(255, 255, 255, 255))
    draw.rounded_rectangle([74, 134, 182, 212], radius=34, fill=(255, 255, 255, 255))

    # Center glowing divider line
    draw.line([(size // 2, 34), (size // 2, size - 34)], fill=(110, 231, 183, 255), width=5)

    img.save(
        out_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return out_path


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "app.ico"
    generate_app_icon(target)
    print(f"Generated icon: {target}")
