"""Feedback. Six attempts to leave. The clock goes on after the cursor is gone."""

from syntax import *
from portico import verdict


def oscillograph(q, b):
    f = s(3.97, 7.39, b)
    wait = s(1.54, 2.13, b) * (1.0 - s(3.78, 5.06, b))
    pair = []
    bend = s(5.61, 8.0, b)
    pose = V(
        [
            1.63 * cos(b * 0.53),
            1.52 * (1.0 - f),
            11.88 - 1.06 * sin(b * 0.38),
            0.0,
            0.34,
            0.0,
            -4.0 + 11 * f,
            40.0,
        ]
    )
    q.cam(*lerp(pose, V([1.68, 0.0, 12.82, 0.0, 0.0, 0.0, -5.0, 40.0]), bend))
    m = rz(0.153 + 0.087 * bend)
    g = local(q, lerp(vec(-0.21, -0.33, 0.0), vec(-0.87, 0.0, 0.0), bend), m)
    z = np.linspace(-10.5, 10.5, 350)
    angle = lerp(1.47, T + 0.27 - 1.2, (z + 10.5) / 21.0)
    slat = radial(angle)
    for j in (0, 1):
        c = W if not j else R
        amp = (1.6 - 0.39 * j * (1 - f)) * (1 + 0.08 * knock(b, 2.0))
        phase = (2.23 * (1 - f) if j else 0.0) + (b if j else lerp(b, 2.31, wait)) * 2.21
        y = amp * np.sin(0.96 * z + phase)
        track = np.stack([z, y + 0.32 * (1 - j) * (1 - f), y * 0.0 - j * 0.26], 1)
        base = track.copy()
        track = lerp(track, slat * (2.58 if j else 2.42) + Z * (0.12 if not j else 0.0), bend)
        chain(
            g,
            track,
            lerp(0.059 if not j else 0.206, 0.022 if not j else 0.217, bend),
            0.106,
            c,
            0.67,
        )
        if j == 1:
            for k in range(1, 6):
                f1 = base.copy()
                f1[:, 2] -= 0.53 * k
                f1[:, 1] = amp * np.sin(0.96 * z + phase - 0.15 * k) + 0.16 * k
                f1 = lerp(
                    f1,
                    radial(angle + np.linspace(0.022 * k, -0.022 * k, len(z))) * (2.58 + 0.136 * k)
                    - 0.27 * k * Z,
                    bend,
                )
                chain(g, f1, 0.018 + 0.019 * bend, 0.021, RED, 0.36)
            wires(g, track[::5], f1[::5], 0.013, 0.018, V(R) * (1.0 - bend), 0.46)
        x = -3.57 + 7.12 * s(-0.01, 7.83, b) + j * (1.0 - f) * 0.889
        if j == 0:
            x = lerp(x, -1.919, wait)
            x += 0.24 * bang(b, 5.293, 0.49)
        point = vec(
            x, 0.32 * (1 - j) * (1 - f) + amp * sin(0.96 * x + phase), 0.24 if not j else -0.04
        )
        # Let the prediction carry on to the lower tip. The held position slips
        # through the last opening on the top lip before the gate starts to close.
        p1 = pol(2.59, T + 0.27 - 1.2, 0.26) if j else pol(3.34, 1.09, 0.29)
        if bend > 0.0:
            mid = vec(4.06, -2.16 if j else 2.79, 0.38)
            point = lerp(lerp(point, mid, bend), lerp(mid, p1, bend), bend)
        pair.append(point)
        if j == 0:
            white(g, point, 0.42)
        else:
            red(g, point, 0.276)
    # A recognisable pause on the input track; its prediction insists on going right.
    tension = win(b, 2.284, 6.78, 1.378, 1.19)
    if tension > 0.001:
        u0, u1 = pair
        glyph(g, u0 + 0.083 * Z, 3, 0.405 * wait, WHITE, 0.961)
        if wait > 0.01:
            glyph(g, u1 + 0.37 * Y + 0.116 * Z, 2, 0.542 * wait, RED, 0.774)
        g.bar(u0, u1, 0.022 + 0.029 * tension, 0.031, V(R) * tension, 0.78, 5)
        p = lerp(u1, u0, ((b - 0.05) * 0.992) % 1)
        g.beads(p[None], W, 0.134, tension * 0.894)
        pt = g.p + g.M @ u0
        q.mouse_at(pt, tension * 0.918, 0.873, off=(33.0, 15.0))
    q.add(g)
    q.uniforms["alarm"] = 0.071 * f


def wholeness(q, b):
    a = s(0.76, 6.95, b)
    release = s(6.39, 8.0, b)
    q.cam(
        *lerp(
            V([1.68 * (1.0 - a), 0.0, 12.82 - 0.85 * a, 0.0, 0.0, 0.0, -5.0 + 5 * a, 40.0]),
            V([-1.16, 0.31, 12.943, 0.0, -0.067, -0.27, 0.0, 40.0]),
            release,
        )
    )
    m = rz(0.24 - 0.10 * a + 0.033 * release)
    g = local(q, vec(-0.87 + 0.87 * s(4.16, 7.99, b), 0, 0), m)
    gap = 1.20 * (1 - s(3.67, 6.70, b))
    centre = 0.27
    low = centre + gap
    high = T + centre - gap
    for j in range(8):
        r = 2.58 + j * 0.136
        theta = np.linspace(
            low + j * 0.022 * (1.0 - release), high - j * 0.022 * (1.0 - release), 249
        )
        v = radial(theta)
        p0 = v * r - Z * 0.27 * j
        boundary = v / np.maximum(np.abs(v[:, :1]), np.abs(v[:, 1:2]))
        end = boundary * V([7.676, 3.623, 0.0]) - 0.986 * Z
        frame = s(6.291 + 0.081 * j, 7.78 + 0.028 * j, b)
        p0 = lerp(p0, end, frame)
        w = lerp(0.217 if j == 0 else 0.037, 0.048 if j == 0 else 0.00053, frame)
        chain(g, p0, w, lerp(0.205, 0.118, frame), R if j % 3 != 2 else S, 0.49 - j * 0.041)
    rim(g, vec(0.0, 0.0, 0.12), 2.42, 0.022 * (1.0 - release), W, 0.71, low, high)
    ticks(
        g, vec(0, 0, 0.12), 2.84, 0.126 * (1.0 - release), CREAM, 0.59, low=low, high=high, count=92
    )
    for a1 in [low, high]:
        g.bar(pol(2.34, a1, 0.16), pol(3.28, a1, 0.16), 0.125 * (1.0 - release), 0.113, RED, 0.47)
    p = lerp(pol(2.59, high, 0.26), vec(-1.781, -0.33, 0.315), release) + Z * 0.56 * sin(
        pi * release
    )
    red(g, p, 0.236)
    a2 = 1.09 - 1.47 * s(0.0, 5.16, b)
    pos = pol(3.34 - 3.34 * s(1.67, 6.84, b), a2, 0.29)
    pos = lerp(pos, vec(0.0, 0.046, 0.458), release)
    white(g, pos, 0.451 - 0.07 * release)
    if b > 6.08:
        v = s(6.08, 7.96, b)
        y = -0.545 + 0.235 * release
        g.bar([-12.0 * v, y, 0], [11.0 * v, y, 0], 0.104 + 0.089 * release, 0.061, RED, 0.57)

    q.add(g)
    q.uniforms["alarm"] = 0.040 + 0.09 * bang(b, 6.74, 0.27)


def corridor(q, b):
    from choice import feedback

    feedback(q, b)


def resonance(q, b):
    if b < 8:
        oscillograph(q, b)
    elif b < 16:
        wholeness(q, b - 8)
    else:
        corridor(q, b - 16)


def prune(q, u):
    # Each possible continuation has a position in the model's output layer.
    # Low scoring branches are composed of shorter and shorter printing slugs.
    p = s(1.31, 6.80, u)
    q.cam(-3.56 + 4.17 * p, 0.71, 12.44, -0.08, 0.0, 0.0, 2.83 + 8.71 * p, 41.0)
    g = local(q, vec(-0.24, -0.26, 0.0), rz(0.077))
    x0 = vec(-3.91, 0.0, 0.0)
    stop = vec(3.97, 0, 0.01)

    def flight(j, t):
        height = (j * 0.97 + 0.26 * np.sin(j * 3.243)) * np.sin(t * pi * 0.98)
        z = (j * 0.73) * np.sin(t * pi * 2.0) - 0.053 * j * j
        return np.stack((x0[0] + (stop[0] - x0[0]) * t, height, z), axis=-1)

    # Edges progressively lose both opacity and physical connections.
    for j in (3, -3, 2, -2, 1, -1, 0):
        cut = (
            sw(
                2.12 + (0.4 if j > 0 else 0.8) + (3 - abs(j)) * 1.17,
                4.21 + (0.4 if j > 0 else 0.8) + (3 - abs(j)) * 1.17,
                u,
            )
            if j
            else 0.0
        )
        x = np.linspace(0.01, 0.99, 55)
        if not j:
            rail(g, x0, stop, 0.192, rule=True)
            continue
        start = flight(j, x - 0.0066)
        end = flight(j, x + 0.0066)
        side = 1 if j > 0 else -1
        fall = sw(0.0, 0.35, cut - 0.62 * (1.0 - x))
        drift = np.stack(
            (np.sin(27 * x + j), side * (0.95 + 0.8 * np.cos(23 * x)), np.cos(11 * x + 4.7 * j)), 1
        )
        scatter = drift * (3.73 * fall**2)[:, None]
        keep = fall < 0.967
        if not keep.any():
            continue
        wires(
            g,
            (start + scatter)[keep],
            (end + scatter)[keep],
            (0.135 * (1 - fall))[keep],
            0.108,
            RED if abs(j) == 1 else (S if j % 2 else CREAM),
            (0.54 - 0.43 * fall)[keep],
        )
        g.beads((end + scatter)[keep], W, 0.072, (1.42 * fall * (1 - fall))[keep])
    red(g, x0 + Z * 0.17, 0.222)
    # An image is reconstructed at the far end of the branching computation.
    load = s(0.12, 2.59, u)
    theta = np.linspace(-pi * 0.5, -pi * 0.5 + load * T, 98)
    pts = radial(theta) * 0.44 + stop + Z * 0.23
    g.beads(pts, W, 0.092, 0.77)
    if load > 0.71:
        white(g, stop + Z * 0.23, 0.44 * load, em=load)
    play = vec(-3.76 + 7.63 * ((u * 0.44) % 1), 0, 0.12)
    knot(g, play, W, 0.22, 1.39)
    q.add(g)


def want(q, u):
    # Hard exclusion is an action by the system. It is visibly separate from the last weight update.
    from choice import vocabulary

    p = s(0.0, 3.16, u)
    cut = s(2.527, 4.23, u)
    end = s(5.7, 8.0, u)
    q.cam(
        0.61 - 0.81 * p + 1.29 * end,
        0.72 * p - 0.53 * end,
        12.44 + 0.79 * p - 2.612 * end,
        -0.08 + 0.36 * end,
        0.0,
        0.0,
        11.54 - 2.02 * p,
        41.0,
    )
    g = local(q, vec(-0.24, -0.26, 0.0), rz(0.077))
    src = vec(-3.91, 0.0, 0.0)
    dst = vec(3.97, 0.0, 0.01)
    # Keep the pair from the preceding stem. The gap is a deliberate, irreversible intervention.
    h = vec(1.18, -0.0, 0.0)
    L = lerp(src, vec(-3.99, -0.07, 0.17), p)
    R1 = lerp(dst, vec(4.15, -0.0, 0.17), p)
    a = win(u, 0.14, 6.581, 1.07, 1.033)
    align = s(0.18, 1.96, u)
    v = ODDS[-1] if cut < 0.653 else V([1.0, 0.0])
    y = 1.49 * s(0.0, 1.916, u)
    ink = 1.0 - s(5.15, 7.56, u)
    rail(
        g,
        [-3.91 - 5.63 * align, 0.0, 0],
        [3.97 + 6.7 * align, 0.0, 0],
        0.163 + 0.112 * align,
        RED,
        0.58,
        False,
    )
    vocabulary(g, L - Y * y, True, a, v[0], 0.64 * cut * ink)
    vocabulary(g, R1 + Y * y, False, a, v[1])
    # The attention mask descends over just one key. There is still a physical opening above the ring.
    if a > 0.03:
        p1 = R1 + Y * y
        m = local(g, p1 + Z * 0.266, rz(0.29))
        if cut > 0.002:
            m.box([-0.21 * (1.0 - cut), 0, 0], [4.3 * cut, 0.132, 0.083], RED, 0.71)
            m.box([1.616 * cut, -0.093, 0.046], [0.42 * cut, 0.039, 0.064], W, 0.58)
        g.add(m)
        label(
            g,
            "MASK",
            p1 + vec(-1.164, 0.827, 0.127),
            0.313,
            RED,
            font="bold",
            alpha=a * s(1.33, 2.763, u),
        )
        if p > 0.02:
            label(
                g,
                "−∞",
                p1 + vec(0.113, 0.86, 0.127),
                0.423,
                W,
                font="mark",
                alpha=a * float(cut >= 0.653),
            )
        for k, pt in enumerate((L - Y * y, R1 + Y * y)):
            start = pt - (1 if k else -1) * X * 1.68
            joint = vec(1.17 if k else -1.26, 0.0, 0.042)
            g.bar(start, joint, 0.073 * a, 0.06, R if not k else V(W) * (1.0 - cut), 0.52)
            if not k:
                g.bar(joint, vec(0, 0, 0.042), 0.092 * a, 0.069, RED, 0.55)
    ring = lerp(dst + Z * 0.23, vec(0.71, 0.53, 0.24), s(0.09, 2.0, u))
    ball = lerp(src + Z * 0.17, vec(-2.54, 0.069, 0.27), p)
    ball = lerp(ball, vec(0.53, -0.004, 0.26), s(3.47, 7.43, u))
    white(g, ring, 0.434)
    red(g, ball, 0.229)
    if cut > 0.03:
        # Copies grow along z. Each is cut from the same tilted crease.
        for j in range(11):
            f = s(4.26 + j * 0.107, 6.17 + j * 0.147, u)
            if f < 0.005:
                continue
            tmp = local(g, vec(0.52, 0.231, -1.0 - j * 0.422), rz(-0.092 * j * f))
            r = 2.36 + 0.229 * j
            w = lerp(3.36, 0.82, f) + 0.161 * j
            for side in (1.0, -1.0):
                tmp.box(
                    [side * r * (1.0 - f), side * w, 0.0],
                    [r * 2.0 * f, 0.046 if j else 0.163, 0.071],
                    RED if j % 3 != 2 else STEEL,
                    0.54 - 0.023 * j,
                )
            g.add(tmp)
    q.add(g)
    q.uniforms.update(alarm=0.126 * bang(u, 3.68, 0.47))


def trial(q, b):
    if b < 8:
        prune(q, b)
    elif b < 16:
        want(q, b - 8)
    else:
        verdict(q, b - 16)
