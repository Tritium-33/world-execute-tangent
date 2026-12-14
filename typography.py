"""Moveable type. Every word lives on a plane in the same depth buffer as the set."""

import os
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from stage import *

FACES = {
    "math": ("arial.ttf", 520, 0.017),
    "bold": ("bahnschrift.ttf", 700, 0.025),
    "thin": ("bahnschrift.ttf", 410, 0.147),
    "narrow": ("impact.ttf", 900, 0.026),
    "tech": ("consolab.ttf", 620, 0.040),
    "book": ("GOTHICB.TTF", 700, -0.023),
    "mark": ("arialbd.ttf", 800, 0.00),
}


def fontpath(name):
    base = os.environ.get("WINDIR", "C:/Windows")
    for folder in [root / "fonts", Path(base) / "Fonts"]:
        f = folder / name
        if f.is_file():
            return f
    raise FileNotFoundError(name)


@lru_cache(None)
def face(key, sz):
    name, weight, _ = FACES[key]
    font = ImageFont.truetype(str(fontpath(name)), sz)
    if name == "bahnschrift.ttf":
        font.set_variation_by_axes([weight, 96 if weight < 500 else 91])
    return font


@lru_cache(512)
def ink(text, key):
    sz = 192 if len(text) < 19 else 142
    ft = face(key, sz)
    buf = Image.new("L", (sz * (len(text) + 2), round(sz * 1.9)), 0)
    draw = ImageDraw.Draw(buf)
    dx = sz * 0.24
    for char in text:
        draw.text((dx, sz * 1.27), char, 255, font=ft, anchor="ls")
        dx += ft.getlength(char) + sz * FACES[key][2]
    l, t, r, b = buf.getbbox() or (0, 0, 1, 1)
    return buf.crop((l - 3, t - 3, r + 3, b + 3))


def length(text, h, font="bold"):
    img = ink(text, font)
    return h * img.width / img.height


def label(
    q,
    text,
    c,
    h,
    color=W,
    rot=I,
    font="bold",
    width=None,
    light=0.92,
    alpha=1.0,
    reveal=1.0,
    start=0.0,
    align=0,
):
    if any(0x3400 <= ord(c) <= 0x9FFF for c in text):
        raise ValueError("This print master has no CJK text layer")
    if not text or alpha < 0.0004 or reveal < 0.0002 or h < 0.0002:
        return
    w = length(text, h, font) if width is None else width
    m = q.M @ (rz(rot) if np.isscalar(rot) else rot)
    u = m[:, 0] * w
    v = m[:, 1] * h
    center = q.p + q.M @ V(c) - align * 0.5 * u
    q.letters.append(((text, font), center, u, v, color, light, alpha, reveal, start))


def around(
    q,
    text,
    center,
    radius,
    h,
    theta,
    span=None,
    inkcolor=W,
    rot=I,
    font="bold",
    alpha=1.0,
    light=0.9,
    reveal=1.0,
    flip=False,
):
    # Theta denotes the position of the centre character on the rim.
    n = len(text)
    if span is None:
        span = n * h * 0.86 / radius
    sg = -1 if flip else 1
    for i, char in enumerate(text):
        if char == " ":
            continue
        a = theta + sg * span * (0.5 - (i + 0.5) / n)
        g = V(center) + rot @ V([radius * cos(a), radius * sin(a), 0])
        label(
            q,
            char,
            g,
            h,
            inkcolor,
            rot @ rz(a - sg * pi / 2),
            font,
            light=light,
            alpha=alpha * s(0, 0.62, reveal * n - i),
        )
