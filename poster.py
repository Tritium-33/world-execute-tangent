"""WE-11. Run python poster.py to rebuild the three eclipse covers.

Only NumPy, Pillow and the recorded gesture.npz are needed. Both alphabets
use geometric outlines; no installed font, graphics context or film frame
is required. Run python poster.py --proof to compare the two design studies.
"""

import argparse
from math import cos, pi, sin, radians
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
with np.load(ROOT / "gesture.npz", allow_pickle=False) as capture:
    ATTENTION = capture["weights"][0, 0, 0]
    STATE = capture["hidden"][0, 0, 17]
if ATTENTION.shape != (20, 20) or STATE.shape != (24,):
    raise ValueError("Expected the film's 20-position attention map and 24-channel gesture")
PAPER = (248, 232, 210)
TYPE = (210, 199, 176)
RED = (249, 24, 12)
BLACK = (5, 4, 10)
WHITE = (255, 255, 255)


def vec(x, y):
    return np.array([x, y], float)


def radial(a):
    return vec(cos(a), sin(a))


def fade(rgb, k):
    return tuple(int(c * k) for c in rgb)


def signature():
    """A geometric lowercase wordmark drawn on a 100-unit baseline."""
    mask = Image.new("L", (5500, 500))
    d = ImageDraw.Draw(mask)
    x = 2

    def box(a, b, c, e):
        return ((x + a) * 4, b * 4, (x + c) * 4, e * 4)

    def rect(*coords):
        d.rectangle(box(*coords), 255)

    def cut(*points):
        d.polygon([((x + a) * 4, b * 4) for a, b in points], 255)

    for letter in "world.execute(me);":
        if letter in "oedc":
            oval = box(0, 28, 72, 100)
            if letter in "od":
                d.ellipse(oval, outline=255, width=64)
            else:
                d.arc(oval, 45 if letter == "e" else 39, 360 if letter == "e" else 321, 255, 64)
                if letter == "e":
                    rect(7, 57, 72, 70)
            if letter == "d":
                rect(56, 5, 72, 98)
            x += 79
        elif letter == "l":
            rect(0, 5, 16, 99)
            x += 25
        elif letter == "w":
            cut(
                (0, 30),
                (17, 30),
                (30, 70),
                (45, 30),
                (56, 30),
                (71, 70),
                (84, 30),
                (101, 30),
                (77, 99),
                (65, 99),
                (50, 60),
                (36, 99),
                (24, 99),
            )
            x += 105
        elif letter == "r":
            rect(0, 30, 16, 99)
            d.arc(box(0, 28, 60, 88), 180, 288, 255, 65)
            x += 44
        elif letter == "x":
            cut((0, 30), (20, 30), (67, 99), (47, 99))
            cut((47, 30), (67, 30), (20, 99), (0, 99))
            x += 70
        elif letter == "u":
            rect(0, 30, 16, 69)
            rect(46, 30, 62, 69)
            d.arc(box(0, 38, 62, 100), 0, 180, 255, 64)
            x += 69
        elif letter == "m":
            for a in (0, 38):
                d.arc(box(a, 28, a + 54, 82), 180, 360, 255, 64)
                rect(a + 38, 55, a + 54, 99)
            rect(0, 30, 16, 99)
            x += 99
        elif letter == "t":
            rect(11, 5, 27, 99)
            rect(0, 30, 38, 44)
            x += 42
        elif letter in "()":
            if letter == "(":
                d.arc(box(0, -21, 113, 146), 132, 228, 255, 58)
            else:
                d.arc(box(-81, -21, 32, 146), 312, 48, 255, 58)
            x += 38
        elif letter in ".;":
            d.ellipse(box(0, 81, 18, 99), 255)
            if letter == ";":
                d.ellipse(box(0, 41, 18, 59), 255)
                cut((0, 92), (18, 92), (6, 115), (-2, 115))
            x += 27
    return mask.crop(mask.getbbox())


def cast(g, p, h, slope):
    """Use the film's original metal title outlines from cover.title in 2D."""
    u, v = radial(slope) * h, radial(slope - pi / 2) * h

    def cut(*pts):
        g.fill([p + x * u + y * v for x, y in pts], TYPE)

    def rect(x, y, w, height):
        cut((x, y), (x + w, y), (x + w, y + height), (x, y + height))

    # 相
    rect(0.147, 0, 0.121, 1)
    rect(0.005, 0.665, 0.411, 0.126)
    cut((0.151, 0.687), (-0.018, 0.309), (0.046, 0.215), (0.207, 0.493))
    cut((0.238, 0.535), (0.361, 0.336), (0.423, 0.425), (0.259, 0.65))
    rect(0.462, 0.019, 0.116, 0.934)
    rect(0.849, 0.018, 0.119, 0.934)
    for y in (0.08, 0.332, 0.579, 0.838):
        rect(0.512, y, 0.399, 0.114 if y == 0.838 else 0.103)
    # 切
    cut((1.031, 0.509), (1.444, 0.603), (1.444, 0.723), (1.031, 0.629))
    rect(1.133, 0.227, 0.127, 0.745)
    cut((1.133, 0.231), (1.202, 0.168), (1.444, 0.276), (1.444, 0.406), (1.133, 0.277))
    rect(1.428, 0.801, 0.596, 0.13)
    cut((1.633, 0.821), (1.566, 0.413), (1.689, 0.355), (1.767, 0.821))
    cut((1.566, 0.413), (1.305, 0.084), (1.411, 0.004), (1.689, 0.355))
    cut((1.891, 0.84), (1.85, 0.126), (1.977, 0.092), (2.024, 0.84))
    cut((1.639, 0.154), (1.688, 0.024), (1.908, 0.024), (1.977, 0.092), (1.976, 0.154))
    w = round(2.041 * h * g.s)
    words = signature().resize((w, round(h * 0.218 * g.s)), Image.Resampling.LANCZOS)
    words = words.rotate(-slope * 180 / pi, expand=True, resample=Image.Resampling.BICUBIC)
    center = (p + 1.02 * u - 0.224 * v) * g.s
    xy = tuple(np.rint(center - np.array(words.size) / 2).astype(int))
    g.img.paste(TYPE, (*xy, xy[0] + words.width, xy[1] + words.height), words)


class Press:
    def __init__(self, width, aspect):
        self.w = 1080 * aspect
        self.s = width / self.w
        self.img = Image.new("RGB", (width, round(1080 * self.s)), BLACK)
        self.draw = ImageDraw.Draw(self.img)

    def xy(self, points):
        return [tuple(p) for p in np.rint(np.asarray(points) * self.s).astype(int)]

    def fill(self, points, rgb):
        self.draw.polygon(self.xy(points), rgb)

    def line(self, points, rgb, width=1.5):
        self.draw.line(self.xy(points), rgb, max(1, round(width * self.s)), joint="curve")

    def circle(self, p, r, rgb, width=None):
        box = self.xy([p - r, p + r])
        if width is None:
            self.draw.ellipse(box, fill=rgb)
        else:
            self.draw.ellipse(box, outline=rgb, width=max(1, round(width * self.s)))

    def linearc(self, p, r, a, b, rgb, width=1.5):
        self.draw.arc(
            self.xy([p - r, p + r]), a * 180 / pi, b * 180 / pi, rgb, max(1, round(width * self.s))
        )

    def contact(self, p, r):
        n = round((r + 136) * self.s)
        halo = Image.new("L", (2 * n, 2 * n))
        d = ImageDraw.Draw(halo)
        radius = round(0.884 * r * self.s)
        d.ellipse(
            (n - radius, n - radius, n + radius, n + radius),
            outline=230,
            width=round(0.193 * r * self.s),
        )
        halo = halo.filter(ImageFilter.GaussianBlur(0.22 * r * self.s))
        x, y = np.rint(p * self.s).astype(int)
        crop = (x - n, y - n, x + n, y + n)
        self.img.paste(ImageChops.add(self.img.crop(crop), halo.convert("RGB")), crop)
        self.circle(p, r, WHITE, 0.189 * r)
        self.circle(p, r * 1.037, WHITE, r * 0.019)

    def tangent(self, c, r, angle, breadth=38):
        u, v = radial(angle), radial(angle + pi / 2)
        foot = c + r * v

        def rule(a, b, d, w, col):
            self.fill(
                [foot + u * x + v * y for x, y in ((a, d), (b, d), (b, d + w), (a, d + w))], col
            )

        rule(-2600, 1300, 0, breadth, RED)
        rule(-2600, 1300, -2, 3, PAPER)
        rule(-2600, 1300, breadth, 4, (141, 2, 5))
        for j in range(-76, 45):
            t = j * 22
            rule(t, t + 2.5, 1, 13 if j % 5 == 0 else 6, (71, 1, 0))
        for j, value in enumerate(STATE):
            x = -self.w * 0.55 + j * 12
            h = (0.15 + 0.48 * abs(np.tanh(value))) * breadth
            rule(x, x + 7, breadth * 0.585 - h / 2, h, PAPER if value > 0 else BLACK)
        origin = foot + v * (breadth * 0.65)
        self.circle(origin, breadth * 0.86, PAPER)
        self.circle(origin, breadth * 0.794, (131, 12, 8))
        self.circle(origin, breadth * 0.731, (255, 36, 24))
        self.circle(origin - breadth * vec(0.187, 0.232), breadth * 0.112, WHITE)

    def finish(self, width):
        # Two small diffusions keep sharp type on a dark field at thumbnail scale.
        low = self.img.resize((768, round(768 * 1080 / self.w)), Image.Resampling.LANCZOS)
        for amount, radius in ((0.23, 6), (0.17, 26)):
            blur = low.filter(ImageFilter.GaussianBlur(radius)).point(lambda x: int(amount * x))
            self.img = ImageChops.add(
                self.img, blur.resize(self.img.size, Image.Resampling.BILINEAR)
            )
        return self.img.resize((width, round(1080 * width / self.w)), Image.Resampling.LANCZOS)


def eclipse(g):
    """A projection of a corona in which attention controls the radial extension."""
    a = radians(-15)
    k = g.w / 1920
    portrait = k < 0.9
    h = (332 if portrait else 340) * k
    z = vec((0.722 if portrait else 0.719) * g.w, 516)
    r = 450 * k**0.89
    u, v = radial(a), radial(a + pi / 2)
    p = z - 0.088 * r * u + 0.012 * r * v
    g.circle(z, 1.109 * r, (104, 32, 25), 1.8)
    g.circle(z, 1.013 * r, (224, 53, 27), 2.1)
    g.circle(z, r, (225, 17, 6))
    # The profiled cut-out stays below the rays, preserving a single red mass.
    g.circle(z - 0.201 * r * u + 0.124 * r * v, 0.775 * r, BLACK)
    g.circle(z - 0.201 * r * u + 0.124 * r * v, 0.757 * r, (114, 15, 11), 1.9)
    acts = np.sqrt(ATTENTION[np.tril_indices(len(ATTENTION))])
    for j, val in enumerate(acts):
        b = a + 2 * pi * j / len(acts) - 0.154
        d = radial(b)
        end = z + r * (1.071 + 0.237 * val) * d
        g.line([z + r * 1.032 * d, end], fade(PAPER, 0.42 + 0.56 * val), 1.8)
        if val > 0.55:
            g.circle(end, 2.75, PAPER)
    # Converging and parallel lines share one vanishing point in the ring.
    fan = a - 0.197
    for j in range(16):
        d = radial(fan - 0.044 * j)
        start = p + d * (0.168 * r)
        g.line([start, p + d * (1.19 * r)], fade(PAPER, 0.36 + 0.024 * j), 1.5)
    g.linearc(p, r * 0.586, a + 0.09, a + pi * 1.38, (247, 41, 19), 3.1)
    g.linearc(p, r * 0.601, a + 0.38, a + pi * 0.77, PAPER, 1.65)
    for j in range(12):
        b = a + pi + 0.18 * j
        g.line([p + 0.593 * r * radial(b), p + 0.64 * r * radial(b)], PAPER, 1.85)
    R = 0.304 * r
    g.contact(p, R)
    g.fill([p + 0.029 * r * u, p + radial(fan) * r * 1.05, p + radial(fan - 0.439) * r * 1.06], RED)
    g.line([p + 0.029 * r * u, p + radial(fan) * r * 1.30], PAPER, 2.4)
    g.tangent(p, R * 1.037, a, 51 * k)
    cast(g, vec(0.083 * g.w, 706 if portrait else 744), h, a)


def prism(g):
    """A square helix recedes to the same point where the supporting ray touches."""
    a = radians(-13.8)
    k = g.w / 1920
    p = vec(0.701 * g.w, 513)
    R = 115 * k**0.67
    u, v = radial(a), radial(a + pi / 2)
    data = STATE
    for i in range(-8, 25):
        s = 148 * 1.091**i * k**0.71
        step = (i - 2) * 0.058
        c = p + 0.127 * s * u - 0.104 * s * v
        rot = a + step
        fade_in = np.clip(0.24 + 0.066 * i, 0.082, 0.97)
        if i > 13:
            fade_in *= max(0.14, 1 - 0.103 * (i - 13))
        for j in range(4):
            d, n = radial(rot + j * pi / 2), radial(rot + (j + 1) * pi / 2)
            A, B = c + s * (n - d), c + s * (n + d)
            face = (0.035 + (0.022 if i % 5 == 0 else 0)) * s
            block = [A, B, B + face * (n + d), A + face * (n - d)]
            g.fill(block, fade(RED, fade_in * (0.65 + 0.11 * j)))
            g.line([A, B], fade((255, 47, 24), fade_in), max(1, face * 0.19))
            g.line([A + face * (n - d), B + face * (n + d)], fade((235, 9, 12), fade_in), 1.8)
            if i % 5 == 0:
                for ix, x in enumerate(data):
                    q = A + (ix + 0.44) * (B - A) / 24
                    g.line(
                        [q, q + n * face * abs(np.tanh(x))],
                        fade(PAPER if x > 0 else BLACK, fade_in),
                        max(1.5, s * 0.008),
                    )
    g.circle(p, R * 1.542, PAPER, 1.7)
    g.circle(p, R * 1.248, (254, 43, 24), 4.0)
    g.circle(p, R * 1.12, BLACK)
    g.contact(p, R)
    g.fill(
        [p - 0.09 * R * v, p - 2.06 * R * v + 0.13 * R * u, p - 2.22 * R * v + 0.80 * R * u], RED
    )
    g.line([p - 0.09 * R * v, p - 2.06 * R * v + 0.13 * R * u], PAPER, 2.1)
    g.fill(
        [p - 0.09 * R * v, p - 2.11 * R * v - 0.19 * R * u, p - 2.06 * R * v + 0.13 * R * u],
        (124, 4, 8),
    )
    wx = 0.084 * g.w
    base = 732 if k > 0.9 else 661
    h = 343 * k
    pt = vec(wx, base)
    g.fill(
        [
            pt + x * u + y * v
            for x, y in [
                (-0.65 * h, -1.11 * h),
                (2.12 * h, -1.11 * h),
                (2.12 * h, 0.399 * h),
                (-0.65 * h, 0.399 * h),
            ]
        ],
        BLACK,
    )
    g.tangent(p, R * 1.034, a, 41 * k)
    cast(g, pt, h, a)


def sample(variant, width, aspect=16 / 9):
    g = Press(max(1920, 2 * width if width < 2500 else round(width * 1.25)), aspect)
    {"eclipse": eclipse, "prism": prism}[variant](g)
    return g.finish(width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", choices=("eclipse", "prism"), default="eclipse")
    parser.add_argument("--proof", action="store_true")
    args = parser.parse_args()
    if not args.proof:
        master = sample(args.select, 3840)
        master.save(ROOT / "WE-11-cover.png")
        master.resize((1920, 1080), Image.Resampling.LANCZOS).save(
            ROOT / "WE-11-cover.jpg", quality=97, subsampling=0
        )
        sample(args.select, 2880, 4 / 3).save(
            ROOT / "WE-11-cover-4x3.jpg", quality=97, subsampling=0
        )
        return
    WORK.mkdir(exist_ok=True)
    sheet = Image.new("RGB", (1536, 432), (40, 38, 40))
    for i, variant in enumerate(["eclipse", "prism"]):
        proof = sample(variant, 1280)
        proof.save(WORK / ("poster-" + variant + ".jpg"), quality=96, subsampling=0)
        sheet.paste(proof.resize((768, 432), Image.Resampling.LANCZOS), (768 * i, 0))
    sheet.save(WORK / "poster-proof.jpg", quality=97, subsampling=0)
    small = Image.new("RGB", (976, 438), (33, 33, 37))
    for i, variant in enumerate(["eclipse", "prism"]):
        small.paste(
            sheet.crop((768 * i, 0, 768 * i + 768, 432)).resize(
                (320, 180), Image.Resampling.LANCZOS
            ),
            (328 * i, 0),
        )
        small.paste(sample(variant, 320, 4 / 3), (328 * i, 194))
    for row, (suffix, h) in enumerate([("", 180), ("-4x3", 240)]):
        file = ROOT / ("WE-09-cover" + suffix + ".jpg")
        if file.is_file():
            with Image.open(file) as original:
                small.paste(original.resize((320, h), Image.Resampling.LANCZOS), (656, 194 * row))
    small.save(WORK / "poster-thumbnails.jpg", quality=97, subsampling=0)


if __name__ == "__main__":
    main()
