"""Printworks at the far end of the context window. Static geometry, seen in deep perspective."""

from syntax import *
from construct import planetary

# The open throat is for the lens. No material ever reaches the registration point.
OBSIDIAN = (0.008, 0.010, 0.019)
IRON = (0.044, 0.042, 0.054)
OXIDE = (0.172, 0.007, 0.003)
PEWTER = (0.254, 0.233, 0.217)


def stacks(q):
    # Four irregular cliffs cut from a tensor. Each book contains an entire column of activations.
    # The long edges run through the frame, so the structure has no visible foundation.
    rng = np.random.default_rng(1918)
    for side, ang, radius, span in [
        (1, 0.08, 8.75, 9.34),
        (-1, 3.24, 9.38, 8.48),
        (1, pi / 2 + 0.08, 6.69, 4.3),
        (-1, -pi / 2 + 0.08, 7.22, 4.14),
    ]:
        g = local(q, origin, ang)
        mark = 2.82 * side
        for k in (-1, 0, 1):
            x = radius + k * k * 2.72
            y = mark + 0.657 * span * k
            z = -83.0 + 3.16 * k
            w = span * (0.609 if k else 0.84)
            g.box([x + 4.0, y, z], [3.57, w, 358.0], OBSIDIAN, 0.007, kind=8)
            g.box([x + 2.33, y - w * 0.49, z], [2.46, 0.11, 356.0], OXIDE, 0.09, kind=9)
            for dx, dy, w1, col, lit in (
                (0.57, -0.46, 0.36, OXIDE, 0.028),
                (0.489, -0.501, 0.077, IRON, 0.24),
                (0.91, 0.384, 0.085, OXIDE, 0.18),
            ):
                g.box([x + dx, y + dy * w, z], [w1, w1, 332.0], col, lit, kind=9)
            z0 = np.arange(-250.0, 82.0, 1.44 if k else 1.085) + side * 1.27 + k * 6.72
            i = np.arange(len(z0))
            seed = MAP[6, 1, (k + 2) % 3, (i + k) % 20, (i // 11) % 20] ** 0.474
            dx = 0.593 + seed * 2.23 + 0.516 * rng.random(len(i))
            pick = (i + 8 * k) % 41 < 3
            dx += 0.97 * pick
            col = np.where(pick[:, None], OXIDE, np.where((i % 8 == 0)[:, None], IRON, OBSIDIAN))
            loc = grid(x + 2.74 - 0.5 * dx, y + 0.137 * np.sin(i), z0)
            draw_pins(g, loc, dx, w * 0.876, 0.897 if k else 0.427, col, 0.034 + seed * 0.174, 8)
            sel = i % 6 == 0
            seg = grid(x + 2.722 - dx, y - 0.037 * w, z0)
            draw_pins(g, seg, 0.141, 0.71 * w, 0.319, IRON, 0.018, 8)
            draw_pins(
                g, seg[sel] - X * 0.116 + Y * 0.13 * w, 0.098, 0.18 * w, 0.146, OXIDE, 0.127, 9
            )
            sel = (i + k) % 35 == 7
            draw_pins(g, seg[sel] - X * 0.163 + Y * 0.192 * w, 0.037, 0.112 * w, 0.054, W, 0.41, 9)
            clips = (i + 3 * k) % 14 == 0
            draw_pins(
                g, grid(x + 0.826, y - w * 0.34, z0[clips]), 2.54, 0.614, 1.12, BLOOD, 0.078, 8
            )
            draw_pins(
                g, grid(x - 0.45, y - w * 0.34, z0[clips]), 0.083, 0.574, 1.07, PEWTER, 0.161, 9
            )
            if k:
                continue
            offset = 0.354 * w
            # Lit banks, separated by long rests. Seen edge on these become hairlines.
            for j in range(2):
                a = grid(x + 0.103 + j * 0.21, y - offset + 0.41 * j, z0)
                c = np.where((i % 19 < 3)[:, None], V(OXIDE), V(IRON) * 0.41)
                draw_pins(g, a, 0.153, 0.45, 0.846, c, 0.065, 9)
                sel = (i + 3 * j + side * 3) % 37 <= 4
                draw_pins(g, a[sel] - 0.102 * X, 0.046, 0.056, 0.942, W if j else R, 0.84, 9)
        q.add(g)


def pylons(q):
    # The two lengths are never equal. The layers in depth form an off-centre wedge.
    for i in range(-7, 25):
        z = 61.0 - (i + 7) * 9.53
        h = 6.46 + 0.477 * sin(0.87 * i)
        w = 9.06 + 1.41 * sin(i * 0.64 + 0.38)
        g = local(q, vec(0, 0, z), 0.08 + 0.046 * sin(i * 0.34))
        main = bool(i % 3 == 0)
        for sign in [-1, 1]:
            r = sign * w
            top = sign * h
            a = vec(r, -top * 1.72, 0.0)
            b = vec(r, top, 0.0)
            c = vec(-r * 0.593, top, 0.0)
            f = IRON if sign > 0 else OXIDE
            g.bar(a, b, 0.7 if main else 0.282, 0.97 if main else 0.49, f, 0.03, 8)
            g.bar(b, c, 0.454 if main else 0.144, 0.983 if main else 0.49, OXIDE, 0.064, 9)
            g.bar(b + Y * 0.52 * sign, c + Y * sign * 0.52, 0.046, 0.27, IRON, 0.063, 8)
            g.bar(a - X * 0.49 * sign, b - X * 0.49 * sign, 0.069, 0.149, OXIDE, 0.15, 9)
            if main:
                g.bar(
                    b - X * 0.313 * sign,
                    b - Y * top * 0.8 - X * 0.313 * sign,
                    0.09,
                    0.098,
                    W,
                    0.69 if i % 2 else 0.26,
                    9,
                )
                g.bar(b, c * 0.27 + Y * top * 0.73, 0.036, 1.1, PEWTER, 0.189, 9)
                g.bar(b + Z * 0.81, b + Z * 7.93 - X * sign * 1.09, 0.201, 0.243, IRON, 0.21, 8)
            else:
                g.bar(
                    b - Y * top * 0.21, b - Y * top * 0.7 + Z * 8.86, 0.238, 0.139, OXIDE, 0.063, 9
                )
        q.add(g)


def folios(q):
    # The weights that formed an image in the early act now *are* the support of the world.
    # Suspended attention sheets interleave on left and right, with an unprinted triangular half.
    for i in range(-5, 18):
        for side in (-1, 1):
            z = -1.2 - 9.076 * i + side * 2.48
            u = (
                rz(0.151 + side * 0.2 + 0.126 * sin(i))
                @ ry(-side * 0.648)
                @ (rz(pi) if side < 0 else I)
            )
            g = local(q, vec(8.51 * side, 1.03 * side, z), u)
            n = 20
            a, b = np.tril_indices(n)
            att = MAP[min(6, max(0, i + 3)), (side + i) % 2, (i + side) % 3, a, b] ** 0.431
            k = 0.308
            p = grid((b - 9.5) * k, (9.5 - a) * k, -0.54 * att)
            rgb = lerp(V([0.034, 0.009, 0.012]), V([0.849, 0.022, 0.004]), att[:, None] ** 1.3)
            rgb = lerp(rgb, V(CREAM) * 0.71, sw(0.67, 0.922, att)[:, None])
            draw_pins(g, p, 0.25, 0.259, 0.075 + att, rgb, 0.25 + 0.67 * att, 9)
            g.box([-3.23, 0.02, -0.24], [0.196, 6.31, 0.74], BLOOD, 0.23, kind=9)
            g.box([-3.36, 0.19, 0.07], [0.02, 7.93, 0.072], W, 0.35, kind=9)
            g.box([0.42, -3.28, -0.14], [7.74, 0.121, 0.246], RED, 0.37, kind=9)
            glint = np.flatnonzero(att > 0.66)
            g.beads(p[glint] + Z * (0.073 + 0.51 * att[glint, None]), W, 0.061, 0.171)
            q.add(g)


def winding(q):
    # Archive from the current switch. The helix opens here around the same z-axis.
    g = local(q, vec(-0.86, 1.31, -1.79), rx(0.271) @ ry(-0.319) @ rz(-0.48))
    planetary(
        g,
        scale=0.895,
        radius=21.38,
        phase=-0.65,
        horizon=-0.61,
        turns=3.418,
        count=262,
        bright=0.86,
    )
    for ar in g.instances:
        ar[:, 16] += 6.0
        k = np.clip((-ar[:, 2] - 8.1) / 15.0, 0.0, 1.0)
        ar[:, 12:15] *= (1.0 - 0.846 * k)[:, None]
        ar[:, 15] *= 1.0 - 0.804 * k
    q.add(g)


def cast(name):
    q = Scene()
    if name == "vault":
        stacks(q)
        pylons(q)
    elif name == "leaves":
        folios(q)
    elif name == "winding":
        winding(q)
    else:
        raise KeyError(name)
    return q
