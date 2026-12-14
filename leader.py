"""A static, low-luminance warning leader on its own frame clock."""

from pathlib import Path
import os
from PIL import Image, ImageDraw, ImageFont
from score import FPS

# 320 video frames = 250 AAC packets = 256,000 stereo sample frames.
LEADER = 320
OFFSET = LEADER / FPS
ROOT = Path(__file__).resolve().parent


def font(file, px):
    for base in (ROOT / "fonts", Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"):
        if (base / file).is_file():
            return ImageFont.truetype(str(base / file), round(px))
    raise FileNotFoundError(file)


def card(width=3840):
    k = width / 1920
    bg, ink, red, gold = "#080910", "#e6dfd0", "#db2e26", "#afa99e"
    slate = Image.new("RGB", (width, width * 9 // 16), bg)
    pen = ImageDraw.Draw(slate)

    def xy(*p):
        return tuple(round(v * k) for v in p)

    def mark(x, y, r, fill, stroke=None, w=1):
        pen.ellipse(xy(x - r, y - r, x + r, y + r), fill=fill, outline=stroke, width=round(w * k))

    def line(x, y, u, v, c, w=1):
        pen.line(xy(x, y, u, v), fill=c, width=max(1, round(w * k)))

    def type_at(x, y, string, face, px, c, tracking=0):
        f = font(face, px * k)
        for ch in string:
            pen.text(xy(x, y), ch, c, font=f, anchor="ls")
            x += f.getlength(ch) / k + tracking
        if x > 1800:
            raise ValueError("warning extends out of the type area")

    # The first contact in the film, held still until the warning fades.
    mark(459, 507, 100, None, "#362c2a", 1)
    mark(459, 507, 76, None, ink, 7)
    line(245, 638, 618, 540, red, 6)
    mark(479, 577, 12, bg, bg, 1)
    mark(479, 577, 10, red)
    line(459, 464, 459, 516, ink, 12)
    mark(459, 539, 7, ink)
    x = 718
    type_at(x + 3, 382, "PHOTOSENSITIVITY WARNING", "consolab.ttf", 27, red, 3)
    type_at(x - 1, 472, "光敏性癫痫警告", "msyhbd.ttc", 67, ink, 4)
    type_at(x, 562, "本片含连续闪光、快速明暗变化及高对比图案。", "msyh.ttc", 35, ink)
    type_at(x, 632, "Contains flashing lights, rapid changes in brightness", "arial.ttf", 30, gold)
    type_at(x, 675, "and high-contrast patterns.", "arial.ttf", 30, gold)
    return slate


if __name__ == "__main__":
    path = ROOT / "work" / "edits"
    path.mkdir(parents=True, exist_ok=True)
    card().save(path / "warning.png")
    card().resize((1024, 576), Image.Resampling.LANCZOS).save(path / "card.png")
