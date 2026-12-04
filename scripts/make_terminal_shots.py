"""Render captured command output as terminal-style screenshots.

Used by the report build so evidence screenshots are reproducible instead of
hand-cropped. Reads ``docs/screenshots/raw/<name>.txt`` and writes
``docs/screenshots/<name>.png``.

Run:  python scripts/make_terminal_shots.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "docs" / "screenshots" / "raw"
OUT = ROOT / "docs" / "screenshots"

TITLE = "AutoScale-RL  -  PowerShell"
BG = (13, 17, 23)
BAR = (30, 36, 46)
FG = (226, 232, 240)
GREEN = (74, 222, 128)
RED = (248, 113, 113)
DIM = (148, 163, 184)

FONT_CANDIDATES = [
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/CascadiaMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def render(name: str, title: str = TITLE) -> Path | None:
    source = RAW / f"{name}.txt"
    if not source.exists():
        print(f"skip {name}: {source} missing")
        return None
    text = source.read_text(encoding="utf-8", errors="replace").replace("\t", "    ")

    font = _font(17)
    line_height = 24
    char_width = font.getlength("M")
    max_cols = 108
    wrapped = []
    for line in text.splitlines():
        if len(line) <= max_cols:
            wrapped.append(line)
        else:
            while len(line) > max_cols:
                wrapped.append(line[:max_cols])
                line = line[max_cols:]
            wrapped.append(line)

    max_lines = 30
    if len(wrapped) > max_lines:
        wrapped = wrapped[: max_lines - 1] + ["... (truncated)"]

    width = int(char_width * max_cols) + 56
    height = 52 + line_height * max(8, len(wrapped)) + 28
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)

    draw.rectangle([0, 0, width, 40], fill=BAR)
    for i, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse([18 + i * 24, 13, 34 + i * 24, 29], fill=color)
    draw.text((width // 2 - 80, 11), title, font=_font(15), fill=DIM)

    y = 58
    for line in wrapped:
        color = FG
        if line.startswith("$") or line.startswith("PS "):
            color = GREEN
        elif "FAILED" in line or "ERROR" in line or "Traceback" in line:
            color = RED
        draw.text((28, y), line, font=font, fill=color)
        y += line_height

    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"{name}.png"
    image.save(target)
    print(f"wrote {target}")
    return target


def main() -> None:
    for name in ("tests", "containers", "live_render", "logs", "api_smoke", "ci_local", "git"):
        render(name)


if __name__ == "__main__":
    main()
