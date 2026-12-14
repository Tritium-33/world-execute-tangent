"""White leads. The lower trace is the argmax of the model at each observed prefix."""

from syntax import *

RULER = (
    (0.0, 0.0),
    (1.61, 0.0),
    (3.528, 0.94),
    (4.629, 1.79),
    (6.96, 2.4),
    (8.29, 3.2),
    (9.56, 4.0),
    (12.0, 4.0),
)


def phase(u):
    return glide(u, RULER)[0]


def locus(t, expected):
    scale = V([1.071, 0.702, 1.0])
    choice = FORESEEN if expected else ROUTE
    shift = vec(-0.64, -1.577 if expected else 1.389, 0.13)
    return stroke(t, choice) * scale + shift


def print_curve(g, t, expected, opacity, spot=True):
    if t < 0.003 or opacity < 0.007:
        return
    p = locus(np.linspace(0, t, 182), expected)
    tone = V(R if expected else W) * opacity
    chain(g, p - Z * 0.141, (0.101 if expected else 0.036) * opacity, 0.067, tone, 0.621)
    g.beads(p[::3], tone, 0.045, 0.61)
    for j in range(1, 6):
        u = JOINTS[j]
        if t < u:
            break
        if not expected and j == 3:
            continue
        c = locus(u, expected)
        g.box(c - Z * 0.01, [0.107, 0.107, 0.078], tone, 0.89, kind=5)
    return p[-1]


def duet(q, u, c, c2):
    # Lay the two copies onto the same register. One phrase is stretched around the pause.
    v = s(0.0, 1.731, u)
    align = s(9.38, 11.75, u)
    a = win(u, 1.29, 10.86, 0.75, 1.34)
    angle = 0.181 * v * (1.0 - align)
    g = local(q, origin, angle)
    t = phase(u)
    twin = phase(u - 0.296 + 0.439 * s(3.01, 4.888, u))
    live = lerp(c, locus(t, False), v)
    trial = lerp(c2, locus(twin, True), v)
    win0 = win(u, 4.37, 7.48, 0.51, 0.76)
    if a > 0.006:
        print_curve(g, t, False, a)
        print_curve(g, twin, True, a)
        # The two strips acknowledge the same prefix. At the stop only one continues.
        for k, tr in enumerate((STROKE, GUESSES)):
            k0 = 0.041 if k else 0.0
            y = 1.384 - 2.97 * k
            z = 0.17
            lamp = W if not k else RED
            label(
                g,
                "PREDICT" if k else "TRACE",
                vec(-5.51, y + 0.417, z),
                0.296,
                lamp,
                font="bold",
                width=1.756,
                alpha=a,
            )
            g.box([-5.408, y - 0.105, 0.094], [1.934 * a, 0.032, 0.037], V(lamp) * 0.57, 0.49)
            for j in range(5):
                m = 0.341 * s(1.61 + j * 0.38 - k0, 2.14 + j * 0.38 - k0, u) * a
                x = -6.224 + 0.371 * j
                kf = s(JOINTS[j] - 0.046, JOINTS[j] + 0.36, twin if k else t)
                glyph(g, vec(x, y - 0.371, z), tr[j], m, V(lamp) * (0.37 + 0.63 * kf))
        # A rule drops from the stationary cursor. Its length is the forecast error.
        if win0 > 0.003:
            y0 = locus(1.79, True)
            w = locus(1.79, False)
            p = lerp(w, y0, win0)
            pos = np.linspace(w, p, 25)
            wires(g, pos[:-1:2], pos[1::2], 0.025, 0.019, STEEL, 0.67)
            g.bar(y0 - 0.34 * Y, trial - 0.34 * Y, 0.03 * win0, 0.022, W, 0.59)
            g.box(y0 - 0.352 * Y, [0.026, 0.33 * win0, 0.034], W, 0.68)
            g.box(trial - 0.352 * Y, [0.026, 0.311 * win0, 0.034], W, 0.68)
            # The pause and the additional arrow are part of the track.
            glyph(g, w + 0.27 * Z, 3, 0.451 * win0, W)
            glyph(g, lerp(y0, trial, 0.55) + Z * 0.22 + 0.376 * Y, 2, 0.581 * win0, R)
            rim(g, y0, 0.241, 0.023 * win0, RED, 0.44)
            label(
                g,
                "%.1f%%" % (FORECAST[0, 16, 2] * 100),
                0.5 * (y0 + trial) - Y * 0.697,
                0.288,
                R,
                font="tech",
                alpha=win(u, 5.18, 7.17, 0.417, 0.51),
            )
            ticks(
                g,
                w,
                0.534,
                0.044,
                CREAM,
                win0 * 0.66,
                low=0.01,
                high=0.01 + 5.884 * win0,
                count=24,
                major=6,
                w=0.013,
            )
    if u > 9.77:
        from calculus import projection

        projection(q, min(-1.0e-6, u - 12.0))
    q.mouse_at(
        g.M @ live,
        win(u, 0.54, 9.87, 0.923, 0.69),
        0.87,
        off=(19.0, 15.0),
        click=bang(u, 4.84, 0.232),
    )
    live = lerp(live, vec(0, 0, 1.0), align)
    trial = lerp(trial, vec(-0.84, 0.18, 0.7), align)
    white(g, live, 0.35 + 0.061 * win0 + 0.084 * (1.0 - v) + 2.228 * s(10.14, 12.04, u))
    red(g, trial, 0.221 + 0.103 * align)
    q.add(g)
    q.uniforms.update(night=0.19 * v, alarm=0.026 + 0.11 * bang(u, 6.82, 0.488))
