"""A common parameter drives angular position, sampled phase, projection, slope and landing."""

from syntax import *

AMP = 1.92
OMEGA = 0.739
ANCHOR = -2.254
PEEL = 14.66
CATCH = 18.94
BREAK = 24.19


def phi(b):
    return (b - 11.5) * pi / 2 - 0.6 + 0.88 * sin(b * 1.26) * (1.0 - s(9.91, 13.43, b))


def dial(b):
    a = s(8.2, 12.96, b)
    depart = s(12.54, 16.11, b)
    sink = s(17.66, 20.14, b)
    h = 1.0 - s(11.87, 14.38, b)
    m = rz(0.56 * h * sin(1.01 * b)) @ ry(-0.61 * h * sin(1.21 * b)) @ rx(lerp(-1.22, 0.261, a) * h)
    c = (
        lerp(
            vec(0.31 - 0.97 * cos(1.28 * (b - 8)), 0.25 * sin(0.93 * b) * h, -0.27 * h),
            vec(-5.18, 0, 0),
            depart,
        )
        - X * 4.56 * sink
    )
    r = lerp(2.87 + 0.14 * sin(b * 1.42), AMP, depart)
    return c, m, r


def rimpoint(b, angle, r=1.0, z=0.0):
    c, m, r0 = dial(b)
    return c + m @ pol(r * r0, angle, z)


def phase(b):
    f = phi(b) + ANCHOR * OMEGA
    return lerp(f, pi * 5, s(22.38, BREAK, b))


def wave(b, x):
    return dial(b)[2] * np.sin(phase(b) - OMEGA * x)


def gradient(b, x):
    return -dial(b)[2] * OMEGA * np.cos(phase(b) - OMEGA * x)


def contact(b):
    return lerp(ANCHOR, 0.16 + 1.87 * sin(1.58 * (b - 18.37)), s(16.99, 19.23, b)) * (
        1.0 - s(22.34, BREAK, b)
    )


def cut(b):
    x = contact(b)
    f = s(17.66, 19.04, b)
    h = 1.66 * (1 - f) * s(17.48, 17.998, b)
    z = s(22.34, BREAK, b)
    l = wave(b, x - h)
    u = wave(b, x + h)
    slope = (u - l) / (2 * h) if h > 1.0e-7 else gradient(b, x)
    angle = atan2(slope, 1.0)
    return vec(x, (u + l) * 0.5, 0), angle, h


def measure(q, span, thick, alpha=1.0, ticks_on=1.0, notch=True):
    if span <= 0.0004:
        return
    q.box([0, 0, 0], [2 * span, thick, 0.174], RED, 0.61)
    q.box([0, thick * 0.5, 0.09], [2 * span, 0.019, 0.022], W, 0.716)
    q.box([0, -thick * 0.5, -0.031], [2 * span, 0.036, 0.141], SHADE, 0.09)
    q.box([0, -thick * 0.473, 0.09], [2 * span, 0.012, 0.014], O, 0.41)
    if span < 0.34:
        return
    for j in (-1, 1):
        q.box([j * (span + 0.08), 0, 0.038], [0.069, thick, 0.12], W, 0.58)
    if notch and span > 1.0:
        scar(q, vec(span - 0.39, 0, 0.107), thick)
    if ticks_on < 0.01:
        return
    n = int((span - 0.67) / 0.146)
    if n > 1:
        ix = np.arange(-n, n + 1)
        hh = thick * np.where(ix % 4 == 0, 0.411, 0.234) * ticks_on
        p = grid(ix * 0.146, 0.495 * thick, 0.107)
        wires(q, p - hh[:, None] * Y, p, 0.018, 0.022, BLACK, 0.04)


def draw_ribbon(g, b):
    lift = s(PEEL, 15.81, b)
    detach = s(17.69, 20.38, b)
    dim = s(22.38, BREAK - 0.05, b)
    eye, _, amp = dial(b)
    pen = rimpoint(b, phi(b))
    plot = vec(ANCHOR, wave(b, ANCHOR), 0.0)
    travel = s(PEEL, 17.96, b)
    end = ANCHOR + 9.28 * travel + 5.19 * detach
    start = ANCHOR - 10.16 * detach
    k = lift * (1 - dim)
    if k > 0.001:
        x = np.linspace(start, end, 347)
        # Every red thread shares its phase with a different slice of the rotating plane.
        t = np.linspace(-1, 1, 23)[:, None]
        d = (0.25 + 0.18 * sin(b * 1.71)) * (0.48 + 0.52 * detach)
        ph = phase(b) - x[None, :] * OMEGA
        extrusion = np.sin(ph + t * d) * amp + (0.32 + 0.28 * cos(b * 1.223)) * t
        xx = x + 0.579 * t * s(16.0, 20.38, b)
        cage = grid(xx, extrusion, -0.04 - 0.98 * abs(t))
        hue = lerp(V(RED), V(CREAM), sw(-0.06, 0.99, t)[..., None])
        hue = np.broadcast_to(hue, cage.shape)
        g.beads(cage.reshape(-1, 3), hue.reshape(-1, 3), 0.034, 0.57 * k)
        # A sharp ivory generator. Thin red parallels let the viewer read depth in motion.
        for j in [0, 4, 8, 14, 18, 22]:
            tone = RED if j < 11 else W
            chain(
                g,
                cage[j],
                (0.018 if j in [0, 22] else 0.0068) * k,
                0.009,
                tone,
                0.673 if j in (0, 22) else 0.19,
            )
        wires(g, cage[0, ::4], cage[-1, ::4], 0.0098 * k, 0.012, R, 0.34)
        c = grid(x, wave(b, x), 0.017)
        chain(g, c, 0.039 * k, 0.022, WHITE, 1.23)
        chain(g, c - 0.059 * Y, 0.011 * k, 0.012, RED, 0.678)
        g.bar([start, 0.0, -0.14], [end, 0.0, -0.14], 0.013 * k, 0.014, STEEL, 0.54)
        for j in range(-6, 32):
            x0 = (phase(b) - j * pi / 2) / OMEGA
            if not start + 0.04 < x0 < end - 0.04:
                continue
            y = wave(b, x0)
            a = min(1.0, (end - x0) / 0.81, (x0 - start) / 0.81) * k
            g.bar([x0, 0.0, -0.091], [x0, y, -0.091], 0.011 * a, 0.013, STEEL, 0.32)
            g.bar([x0, -0.092, -0.02], [x0, 0.092, -0.02], 0.016 * a, 0.016, CREAM, 0.38)
            knot(g, vec(x0, y, 0.04), P, 0.102, a * 1.1)
            height = 1 if j % 4 == 1 else -1
            label(
                g,
                ["0", "π/2", "π", "3π/2"][j % 4],
                vec(x0, y + 0.334 * height, 0.067),
                0.176,
                CREAM,
                font="mark",
                alpha=a,
            )
    if b < 18.73:
        pen[2] = 0.103
        a = lift * (1 - s(17.08, 18.69, b))
        if a > 0.001:
            g.bar(pen, plot, 0.022 * a, 0.01, W, 0.71)
            g.beads(np.linspace(pen, plot, 9), W, 0.064, 1.537 * a)
    # Tangent from a closing secant.
    pivot, ang, h = cut(b)
    ride = s(17.84, 19.28, b)
    vanish = s(22.34, BREAK, b)
    if b > 17.68:
        if h > 0.003:
            for j in (-1.0, 1.0):
                xv = pivot[0] + h * j
                knot(g, vec(xv, wave(b, xv), 0.32), W, 0.174, 1.84 * (1 - ride))
        length = (4.36 + 10.33 * vanish) * s(17.68, 19.01, b)
        m = rz(ang)
        d = local(g, pivot + Z * 0.104, m)
        measure(d, length, 0.275 + 0.333 * vanish, ticks_on=1.0 - vanish)
        if length > 1.53:
            amt = win(b, 18.49, 23.18, 0.31, 0.55)
            label(
                d,
                "dy/dx",
                vec(-min(length - 0.77, 3.53), 0.42, 0.173),
                0.251,
                W,
                font="mark",
                alpha=amt,
            )
            label(
                d,
                "%+.2f" % gradient(b, pivot[0]),
                vec(min(length - 0.75, 3.01), 0.40, 0.17),
                0.218,
                W,
                font="tech",
                alpha=amt,
            )
        g.add(d)
    anchor = lerp(pen, vec(ANCHOR, wave(b, ANCHOR), 0.20), lift)
    pp = lerp(anchor, pivot + Z * 0.258, s(16.67, 16.99, b))
    tip = vec(end, wave(b, end), 0.289)
    settled = s(17.12, 19.18, b)
    xx = lerp(end, pivot[0] + 0.82, settled)
    tip = lerp(pen, vec(xx, wave(b, xx), 0.262), lift)
    dist = lerp(0.72 + 0.57 * (1.0 - s(19.2, 22.4, b)) + 0.173 * sin(b * 2.37), 2.18, vanish)
    bump = 0.244 * abs(sin(pi * (b - 18.84))) * win(b, 18.7, 22.37, 0.31, 1.24)
    seat = pivot + rz(ang) @ vec(dist, (0.496 + bump) * (1 - vanish), 0.332)
    grip = lerp(tip, seat, s(17.88, 18.91, b))
    if b < 15.82:
        grip = lerp(rimpoint(b, phi(PEEL), 1.0, 0.232), grip, lift)
    white(g, grip, 0.226 + 0.063 * ride)
    red(g, pp, 0.171 + 0.057 * ride)
    return pp, grip
