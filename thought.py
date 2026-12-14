"""How the cursor is tokenised. The last gesture is stopped on purpose."""

from syntax import *


def rail_pos(i):
    return vec((i - 2) * 1.235, -1.575, 0.10)


def gesture(q, u):
    v = s(0.5, 6.21, u)
    q.cam(
        -1.68 * (1 - v),
        1.83 * (1 - v),
        12.78 - 0.42 * v,
        -0.24 * (1 - v),
        0.0,
        0.0,
        -2.6 * (1 - v),
        40.0,
    )
    g = local(q, origin, rz(0.22))
    ts = 4.0 * s(-0.4, 6.2, u)
    # The ring is swept diagonally. The operator's pause leaves two vertical cuts on the next key.
    off = vec(-0.32, 0.43, 0.37)
    end = stroke(ts) + off
    p = stroke(np.linspace(0.0, ts, 133)) + off
    if ts > 0.008:
        chain(g, p, 0.039, 0.038, W, 0.83)
        g.beads(p[::2], CREAM, 0.057, 0.45)
    for j, a in enumerate(STROKE):
        start = JOINTS[j]
        stop = JOINTS[j + 1]
        if ts < start:
            break
        z = s(start - 0.13, stop - 0.053, ts)
        peg = ROUTE[j] + off
        y = rail_pos(j)
        first = peg.copy()
        if j == 2:
            first[0] -= 0.18
        if j == 3:
            first[0] += 0.18
        w = s(stop - 0.39, stop + 0.02, ts) + s(5.9, 6.49, u)
        w = min(1.0, w)
        m = lerp(first, y, w) + vec(0, 0, 0.23 * sin(pi * w))
        if z > 0.001:
            g.bar(first - Z * 0.074, m - Z * 0.08, 0.008, 0.012, STEEL, 0.42)
            key(
                g,
                m,
                a,
                0.902 * z * (0.34 + 0.66 * w),
                R if a != 3 else W,
                BLACK,
                rx((1.0 - w) * 0.91),
            )
            knot(g, peg, W, 0.157, 0.95)
            row(g, j + 15, y + vec(-0.496, -0.763, -0.29), X * 0.043, Y * 0.128, w * 0.91, CR)
    if ts > 1.55:
        f = s(1.55, 2.04, ts) * (1 - s(2.4, 2.84, ts))
        rim(g, end, 0.337 + 0.62 * f, 0.039 * f, R, 0.41, n=72)
    t = s(0.0, 4.12, u)
    rail(g, [-11, -1.59, -0.38], [-10.9 + 20.53 * t, -1.59, -0.38], 0.12, CR, 0.47, False)
    k = vec(-7.58 + 3.39 * s(0.2, 2.33, u), -1.56, 0.11)
    red(g, k, 0.22)
    label(g, "TOKEN", k + vec(-0.03, 0.62, 0.01), 0.266, W, font="bold", alpha=s(1.48, 2.81, u))
    if u > 5.4:
        knots = np.stack([rail_pos(i) for i in range(5)])
        a = sw(np.arange(5) * 0.181 + 5.5, np.arange(5) * 0.181 + 6.97, u)
        g.beads(lerp(knots - Z * 0.41, knots - Z * 0.41 + Y * 0.86, a[:, None]), W, 0.124, 0.82)
    white(g, end, 0.39)
    q.mouse_at(g.M @ end, 1.0, 1.06, click=bang(ts, 2.27, 0.24))
    q.add(g)


def terminal(q, u):
    # Common orientation of the neural lattice and its folded attention plane.
    t = s(0, 7.88, u)
    q.cam(2.73 * t, -0.86 * t, 12.36 + 1.27 * t, 0.0, 0.0, -0.61 * t, 0.0, 40.0)
    close = s(6.63, 8.0, u)
    return local(q, origin, rz(0.22 - 0.05 * close) @ ry((-0.014 - 0.08 * t) * (1.0 - close)))


def network(q, u):
    g = terminal(q, u)
    spread = s(-0.08, 2.97, u)
    p = s(2.14, 7.12, u)
    k = vec(-4.19, -1.56, 0.11)
    yp = stroke(4.0) + vec(-0.32, 0.43, 0.37)
    close = s(6.63, 8.0, u)
    left = lerp(vec(-6.14, 0.03, 0.2), vec(-4.91, 0.54, 0.136), close)
    right = lerp(vec(5.73, 0, 0.21), vec(5.31, -0.03, 0.15), close)
    point = lerp(yp, left, s(0, 2.18, u)) + vec(0, 0.89 * sin(pi * s(0, 2.18, u)), 0.0)
    sel = lerp(k, right, s(0.52, 3.17, u)) - vec(0, 1.09 * sin(pi * s(0.52, 3.17, u)), 0)
    white(g, point, 0.396)
    red(g, sel, 0.264)
    q.mouse_at(g.M @ point, 1 - s(0.14, 2.28, u), 1.0)
    if u < 1.41:
        chain(
            g,
            stroke(np.linspace(0, 4, 124)) + vec(-0.32, 0.43, 0.37),
            0.037 * (1 - s(0.01, 1.4, u)),
            0.016,
            W,
            0.63,
        )
        label(
            g, "TOKEN", k + vec(-0.03, 0.62, 0.01), 0.266, W, font="bold", alpha=1 - s(0, 0.67, u)
        )
    first = vec(-2.99, 2.66, 0.235)

    def positions(n, i):
        z = np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1)
        p0 = grid(
            -3.96 + 1.91 * (i - 1),
            0.266 * (n - 1) * z,
            -0.86 * sin(pi * (i - 1) / 4.0) + 0.19 * z - 0.099,
        )
        f = sw(6.53 + 0.103 * i + 0.045 * z, 7.93 + 0.039 * z, u)
        return lerp(p0, first, f[:, None])

    incoming = V([lerp(rail_pos(i), k0, spread) for i, k0 in enumerate(positions(5, 1))])
    for i, pt in enumerate(incoming):
        key(
            g,
            pt,
            STROKE[i],
            (0.902 - 0.411 * spread) * (1.0 - close),
            W if i == 2 else R,
            BLACK,
            rz(-0.22 * spread),
        )
    k0 = 1 - s(-0.015, 1.36, u)
    if k0 > 0.004:
        rail(g, [-11, -1.59, -0.31], [9.68, -1.59, -0.31], 0.12 * k0, CR, 0.47, False)
    # One visible burst through the six columns. Width and value are paired.
    prev = V([point])
    for i, n in enumerate([5, 8, 10, 8, 5, 1]):
        pts = incoming if i == 0 else V([right]) if i == 5 else positions(n, i + 1)
        alpha = s(0.04 + i * 0.358, 1.67 + i * 0.37, u)
        if alpha < 0.002:
            break
        lamp = bang(u, 1.98 + 0.84 * i, 0.61)
        if 0 < i < 5 and close < 0.977:
            for j, pos in enumerate(pts):
                y = HIDDEN[0, i, 15 + j % 5, j]
                outer = 0.158 * alpha * (1.0 + 0.18 * lamp) * (1.0 - 0.88 * close)
                rim(g, pos, outer, 0.02, R if (i + j) % 3 else W, 0.67, n=31, depth=0.04)
                circle(
                    g,
                    pos - Z * 0.02,
                    outer * 0.86,
                    R if y > 0.0 else DUSK,
                    0.056 + lamp * 0.89,
                    n=24,
                )
            g.beads(pts + 0.03 * Z, CREAM, 0.289 * alpha, (0.23 + 1.41 * lamp) * (1.0 - close))
        a, b = np.indices((len(prev), len(pts)))
        a = a.flatten()
        b = b.flatten()
        keep = (abs(a / max(1, len(prev) - 1) - b / max(1, len(pts) - 1)) < 0.65) | (i in (0, 5))
        a = a[keep]
        b = b[keep]
        x0 = prev[a] - 0.21 * Z
        x1 = pts[b] - 0.21 * Z
        v = sw(1.31 + i * 0.84 + 0.018 * b, 2.18 + i * 0.84 + 0.018 * b, u)
        tint = np.where(((a + 3 * b) % 5 == 0)[:, None], V(CREAM) * 0.44, V(COLD) * 0.34)
        if close < 0.994:
            wires(
                g, x0, lerp(x0, x1, alpha), 0.014 * (1.0 - close), 0.014 * (1.0 - close), tint, 0.24
            )
        front = (v > 0) & (v < 1.0)
        if np.any(front):
            lens = lerp(x0, x1, v[:, None])
            wires(
                g,
                lerp(x0, x1, np.maximum(v - 0.47, 0)[:, None])[front],
                lens[front],
                0.032,
                0.02,
                R,
                0.91,
            )
            g.beads(lens[front], CREAM, 0.132, 1.05)
        for k in range(2):
            j = (u * 0.354 - 0.31 * i + 0.547 * k) % 1.0
            idx = (42 * k + 1) % len(x0)
            cp = lerp(x0[idx], x1[idx], j)
            if alpha > 0.9:
                knot(g, cp, P, 0.093, 0.74 * (1.0 - close))
        prev = pts
    if close > 0.002:
        g.bar(point - Z * 0.19, first, 0.013 * close, 0.015, STEEL, 0.29)
        g.bar(first, right - Z * 0.34, 0.069 * close, 0.023, R, 1.02)
        knot(g, first, W, 0.256, 1.477 * close)
    vp = s(1.24, 3.0, u) * (1.0 - s(6.45, 7.65, u))
    if vp > 0.002:
        # Cast directly onto the upper edge of the model.
        label(
            g, "TRANSFORMER", [-2.51, 2.896, 0.043], 0.579, W, font="narrow", width=5.05, reveal=vp
        )
        g.bar([-5.07, 2.464, 0], [-5.07 + 6.914 * vp, 2.464, 0], 0.045, 0.068, RED, 0.54)
        for j0 in range(3):
            g.box([-5.0 + 0.226 * j0, 3.40, 0.03], [0.131, 0.096 * vp, 0.046], R, 0.39)
    if u > 4.17:
        t = win(u, 4.17, 7.89, 0.7, 0.69)
        g.box([2.78, -2.62, 0.31], [5.96 * t, 0.071, 0.083], R, 0.55)
        for j0 in range(5):
            c = vec(1.58 + 0.75 * j0, -2.23, 0.56)
            a = s(4.21 + 0.411 * j0, 4.79 + 0.42 * j0, u) * t
            glyph(g, c, GUESSES[j0], 0.45 * a, R if j0 == 2 else P)
            if j0 == 2:
                g.bar(
                    c + vec(0.0, -0.281, 0.0),
                    c + vec(0.0, -0.84, 0.0),
                    0.011 * t,
                    0.011 * t,
                    R,
                    0.54,
                )
                glyph(g, c + vec(0.0, -1.02, 0.0), 3, 0.397 * a, CREAM)
        label(g, "NEXT", [0.46, -2.23, 0.54], 0.245, R, font="bold", alpha=t)
    q.add(g)
    q.uniforms["alarm"] = 0.034 + 0.041 * bang(u, 6.34, 0.33)


def attention(q, t, release=None):
    # Full triangular attention. Every cell is from a specific causal row.
    a = s(-0.22, 2.0, t)
    b = s(4.11, 8.0, t)
    q.cam(
        2.73 - 4.18 * a + 2.5 * b,
        -0.86 + 2.21 * a - 1.47 * b,
        13.64 - 0.99 * a - 0.85 * b,
        0.0,
        0.0,
        -0.61 + 0.31 * a,
        7.0 * a - 2.8 * b,
        40.0,
    )
    hinge = float(release or 0.0)
    g = local(q, -0.6 * hinge * Z, rz(0.17 - 0.04 * b) @ np.diag((1.0, 1.0 - hinge, 1.0)))
    pt = vec(-4.91, 0.54, 0.136)
    c = vec(-0.33, 0.0, 0.0)
    right = vec(5.31, -0.03, 0.15)
    if release is None:
        white(g, pt, 0.412)
        red(g, right, 0.269)
    y = s(-0.21, 6.73, t)
    for j0 in range(3):
        u = s(j0 * 0.43, 1.66 + 0.38 * j0, t)
        if u < 0.001:
            continue
        w = local(
            g,
            c + vec((j0 - 2) * 2.11 * (1.0 - 0.63 * b), -0.15 * (j0 - 2), 1.17 * (j0 - 2)),
            ry(0.38 - 0.32 * a + 0.33 * (j0 - 2) * (1 - b)),
        )
        matrix(w, origin, 5.6, u, 1 if j0 == 2 else 0.20, j0, scan=y)
        g.add(w)
    if a > 0.01:
        i = min(19, int(20 * y))
        r = 2.66 - i * 0.28
        xx = -0.33 - 2.66
        ps = grid(xx + np.arange(i + 1) * 0.28, r, 0.235)
        z = MAP[0, 1, 2, i, : i + 1] ** 0.66
        wires(g, np.broadcast_to(pt - 0.19 * Z, ps.shape), ps, 0.013, 0.015, STEEL, 0.29)
        g.beads(ps, CREAM, 0.18 * a, z * 3.32)
        dots = lerp(ps, right - Z * 0.34, ((0.17 * np.arange(i + 1) + t * 0.853) % 1.0)[:, None])
        wires(
            g,
            ps,
            np.broadcast_to(right - Z * 0.34, ps.shape),
            0.013 + 0.057 * z,
            0.021,
            RED,
            0.33 + z * 0.79,
        )
        g.beads(dots, W, 0.092, 1.04 * a)
        # A matrix is the actual printing forme. It will reappear as the city.
        label(
            g,
            "SELF-ATTENTION",
            [2.977, 1.741, 0.04],
            0.49,
            W,
            font="narrow",
            width=4.31,
            reveal=s(1.03, 2.79, t),
        )
        g.bar([0.754, 1.374, 0.013], [0.76 + 4.33 * a, 1.374, 0.013], 0.033, 0.025, RED, 0.63)
        label(g, "Q", [xx - 0.41, r, 0.19], 0.246, W, font="book", alpha=a)
        label(g, "K", [-2.86, 3.18, 0.12], 0.293, W, font="book", alpha=a)
        label(g, "V", [4.826, -0.577, 0.18], 0.37, RED, font="book", alpha=a)
        for j in range(3):
            sc = win(t, 0.46 + j * 0.49, 7.96, 0.84, 0.25)
            if sc > 0.001:
                row(g, i, vec(3.09, -2.763 + j * 0.31, 0.03), X * 0.114, Y * 0.143, sc, RED)
    # The printer's line grows right through the disjoint matrix.
    if t > 5.84 and release is None:
        w = s(5.84, 7.92, t)
        rail(g, [-13, 0, 0.35], [-12.99 + 26 * w, 0, 0.35], 0.31 * w, marks=False)
    q.add(g)
    q.uniforms["alarm"] = 0.058 + 0.067 * b
