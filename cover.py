"""The one-sheet is a separate exposure of the film set. No external images."""

import argparse
from orrery import *
from kepler import aperture
from PIL import Image
from pathlib import Path


def title(g, tone):
    """Two cut-metal characters on an eleven-unit grid."""

    def rect(x, y, w, h):
        g.box([x + w / 2, y + h / 2, 0], [w, h, 0.016], tone, 0.823, kind=5)

    def cut(*pts):
        poly(g, [[x, y, 0.011] for x, y in pts], tone, 0.61)

    # 相
    rect(0.147, 0, 0.121, 1.0)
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


def poster(camera, style, compact=False):
    # A single rising axis joins the lock-up to the exposed heart of the set.
    v = Frame(329.2)
    dist = 27.0
    v.cam(z=dist, fov=degrees(2 * np.arctan(4.5 / dist)))
    v.uniforms.update(night=0.873, alarm=0.042, drive=0.0)
    cx = 2.67 if compact else 3.39
    slope = (0.241, 0.236, 0.266, 0.238)[style]
    g = local(v, vec(cx, 0.135, 0), rz(slope))
    r = 2.91 if compact else 3.472
    # The city, the wrong labels and the decoded attention in the same orbit.
    azimuth(g, r, 0.062, 10.33)
    coronet(g, r, 0.517)
    lightwell(g, r, 0.561)
    ribbon(g, r * 0.844, 0.26, 5.86, r * 0.006, r * 0.02, V(CREAM), 0.83, count=330)
    ribbon(g, r * 0.806, 0.41, 5.76, r * 0.034, r * 0.128, CRIMSON, 0.76, count=250, z=-0.26)
    if style == 2:
        for side in (-1, 1):
            m = rx(0.28 * side) @ ry(0.77 * side)
            ribbon(g, r * 0.743, 0.0, T, 0.05, 0.13, VERMILION, 0.817, m=m, count=260)
            ribbon(g, r * 0.777, 0.0, T, 0.012, 0.02, BONE, 0.7, m=m, count=260)
    else:
        i = [3, 3, 0, 4][style]
        d = HULLS[i]
        f = local(
            g, origin, rz(-slope * (0.16 if style == 0 else 1)) @ POSES[i] * (r * 0.94 / d.radius)
        )
        facets(f, i, 1.0, 1.07, 0.57, Z * dist, 12.0)
        g.add(f)
    for j in [1]:
        sub = local(g, vec(0, 0, -1 - j * 0.46), rz(0.39 - 0.3 * j) @ ry(0.07) * (0.89 - 0.12 * j))
        facets(sub, j, 1.0, 0.134, 0.11, Z * dist, 12.0)
        g.add(sub)
    # Two parallel slices show the apparatus still open.
    where = vec(-0.094, 0.041, 1.171)
    scale = 0.902 if compact else 1.037
    white(g, where, 0.69 * scale, em=1.16)
    beam = where + Y * (-0.69 * 1.20 * scale - 0.174)
    rail(g, beam - X * 14.96, beam + X * 10.81, 0.294, VERMILION, 0.843, True, True, 0.166)
    # The five punches on the machine's rail are the gesture, not a serial number.
    start = -7.05 if compact else -9.17
    for i, t in enumerate(STROKE):
        x = start + i * 0.381
        c = beam + X * x + Z * 0.103
        glyph(g, c, int(t), 0.257, V([0.012, 0.0004, 0.001]), 0.86)
    ix = np.arange(24)
    value = HIDDEN[0, 0, 17]
    x = start + 2.06 + ix * 0.084
    p = beam + grid(x, np.zeros(len(ix)), 0.108)
    hi = 0.042 + 0.144 * abs(np.tanh(value))
    wires(
        g,
        p - hi[:, None] * Y / 2,
        p + hi[:, None] * Y / 2,
        0.047,
        0.015,
        np.where((value < 0)[:, None], V([0.025, 0.001, 0.001]), BONE),
        0.628,
        5,
    )
    red(g, beam + Z * 0.11 - X * 0.176, 0.203 * scale, 1.32)
    gap = local(g, where, rz((-0.205, -0.28, 0.157, 0.05)[style]) * (0.931 * scale))
    aperture(gap, [3.0, 3.0, 3.0, 4.0][style], [3, 3, 3, 4][style], 0.0, dist / 1.31)
    g.add(gap)
    v.add(g)
    u = plane(v, 8.18)
    font_size = 2.014 if compact else 2.614
    col = -5.24 if compact else -6.878
    rise = slope
    base = -0.58 if compact else -0.969
    ink = local(u, vec(col, base, 0), rz(rise) * font_size)
    title(ink, V([0.725, 0.65, 0.545]))
    u.add(ink)
    h = 0.412 if compact else 0.536
    loc = vec(col, base, 0) + rz(rise) @ vec(0.001, -0.639 if not compact else -0.547, 0.027)
    label(
        u,
        "world.execute(me);",
        loc,
        h,
        BONE,
        rot=rise,
        align=-1,
        font="book",
        width=font_size * 2.072,
        light=0.56,
    )
    v.add(u)
    return v.complete(camera)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--proof", action="store_true")
    args = cli.parse_args()
    work = root / "work" / "edits"
    work.mkdir(exist_ok=True, parents=True)
    if args.proof:
        film = Renderer(1440, 4)
        grid = Image.new("RGB", (1444, 814), "#333238")
        for i in range(4):
            p = poster(film, i)
            grid.paste(
                p.resize((720, 405), Image.Resampling.LANCZOS), ((i % 2) * 724, (i // 2) * 409)
            )
        grid.save(work / "covers.jpg", quality=97, subsampling=0)
        return
    film = Renderer(3840, 4)
    p = poster(film, 0)
    p.save(root / "WE-09-cover.png")
    p.resize((1920, 1080), Image.Resampling.LANCZOS).save(
        root / "WE-09-cover.jpg", quality=97, subsampling=0
    )
    p = poster(film, 0, True)
    p.crop((480, 0, 3360, 2160)).save(root / "WE-09-cover-4x3.jpg", quality=97, subsampling=0)


if __name__ == "__main__":
    main()
