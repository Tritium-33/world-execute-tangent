"""A family of surfaces shared by the fruit, the pupil and the oscillator."""

from syntax import *
from dynamics import level
from gnomon import witness
from meridian import day, pendulum


def body(u, a, is_berry):
    c = np.cos(u)
    r = np.maximum(0.0, np.sin(u))
    if is_berry:
        d = 2.421 * r**0.87 * (1.0 + 0.093 * c) * (1.0 + 0.063 * np.cos(6 * a) * r)
        x = d * np.cos(a)
        z = d * np.sin(a)
        y = 2.07 * c - 0.39 * np.exp(-13 * r**2) * c + 0.053 * r * np.cos(6 * a)
    else:
        d = 1.368 * r**0.79 * (1.0 - 0.46 * c)
        x = d * np.cos(a) + 0.42 * c * c + 0.17 * c
        z = d * np.sin(a)
        y = 2.93 * c
    return np.stack(np.broadcast_arrays(x, y, z), -1)


@lru_cache(2)
def emitter():
    i, j = np.indices((72, 96))
    u = pi * (i + 0.5) / 72
    a = T * j / 96
    bank = HIDDEN[0, 4, i % 20, j % 24]
    dots = grid((j - 47.5) * 0.101, (i - 35.5) * 0.055, -0.128 * bank)
    filaments = body(u, a, False)
    return dots, filaments, bank


def development(q, u):
    # Each coordinate of the held vector displaces one line in the wire model.
    # The fruit is analytical geometry. It is lit and unfolded by the learned representation.
    if u > 3.63 or u <= -1.0:
        return
    d = win(u, -1.0, 3.63, 0.674, 1.62)
    if d < 0.001:
        return
    u0 = max(0.0, u)
    east = 1.80 * X - 0.22 * Z + 0.12 * Y
    rot = (
        rz(-0.64 + 0.12 * sin(0.66 * u0))
        @ rx(0.24 - 0.55 * s(2.67, 6.35, u0))
        @ ry(1.06 * sin(0.34 * u0))
    )
    dots, fruit, h = emitter()
    k = sw(
        -0.22 + np.clip(0.33 + 0.172 * h, 0.0, 0.72) + 0.0056 * np.arange(72)[:, None],
        1.811 + 0.004 * np.arange(96)[None, :],
        u,
    )
    src = dots @ (rz(0.236) @ rx(1.05 - 0.31 * d)).T
    src += vec(-0.38, -1.29, 0.0)
    target = (fruit @ rot.T) + east
    pts = lerp(src, target, k[..., None])
    pts[:, :, 1] += np.tanh(h) * np.sin(pi * k) * 0.846
    sh = 0.387 + 0.74 * np.abs(h)
    q.beads(
        pts.reshape(-1, 3),
        np.where((h > 0.43)[..., None], V(CREAM), V(R)).reshape(-1, 3),
        0.059,
        (sh * d).ravel(),
    )
    if u > 0.0:
        tone = win(u, 0.01, 2.687, 0.343, 0.822)
        idx = int(70 * s(0.0, 2.131, u))
        wire = lerp(src[idx], target[idx], s(0.01, 1.9, u))
        chain(q, wire, 0.023 * tone, 0.022, W, 0.712)


def specimen(q, u, is_berry):
    t = u - 8.0 if is_berry else u
    mix = s(6.39, 9.36, u)
    sign = 1.0 - 2.0 * mix
    gleam = lerp(s(2.67, 6.35, u), s(10.67, 14.35, u), mix)
    center = vec(1.80 * sign, 0.12 + 0.54 * sin(pi * mix), -0.22 - 0.82 * sin(pi * mix))
    q.cam(
        -0.67 * sign,
        0.35 * sin(0.76 * u),
        13.86 - 1.14 * gleam,
        -0.36 * sign,
        0.17,
        0.0,
        4.3 * sin(u * 0.47),
        41.0,
    )
    m = (
        rz(-0.64 + 1.03 * mix + 0.12 * sin(0.66 * u))
        @ rx(0.24 - 0.55 * gleam)
        @ ry(1.06 * sin(0.34 * u) + mix * 2.92)
    )
    form = s(14.45, 16.0, u)
    development(q, u)
    if form > 0.001:
        q.cam(
            *lerp(
                V([0.67, 0.35 * sin(0.76 * u), 12.72, 0.36, 0.17, 0.0, 4.3 * sin(0.47 * u), 41.0]),
                V([0.86, -0.36, 12.45, 0.0, -0.06, 0.0, 0.0, 41.0]),
                form,
            )
        )
        center = lerp(center, vec(-1.7, 0.01, -0.58), form)
    grow = s(0.43, 2.141, u)
    g = local(q, center, m)
    ts = np.linspace(0.0001, pi - 0.0001, 69)
    ell = np.linspace(0, T, 97)
    x = lerp(body(ts[:, None], ell[None, :], False), body(ts[:, None], ell[None, :], True), mix)
    if form > 0.0001:
        # The bright solid flattens toward its own equator. The wire latitude becomes a whisker.
        radial0 = grid(2.41 * np.cos(ell), 2.41 * np.sin(ell), 0.046)
        target = (radial0 @ rz(-0.1).T) @ m
        x = lerp(x, target[None, :, :], form)
    # Aluminium meridians and a milled shadow body.
    ink = lerp(
        V([0.027, 0.018, 0.026]),
        V([0.28, 0.016, 0.026]),
        (0.25 + 0.18 * np.cos(ell * 4))[None, :, None],
    )
    pulp = lerp(V(CR), V(RED), (0.46 + 0.37 * np.cos(ell * 6))[None, :, None])
    pigment = lerp(ink, pulp, mix)
    emission = lerp(0.36, 0.13 + 0.24 * np.sin(ts[:, None]) + 0.14 * gleam, mix)
    if u < 2.307:
        # Grow the solid behind the leading latitude. The mesh, dots and rim share a topology.
        scale = sw(ts * 0.462 + 0.018, ts * 0.462 + 0.69, u)[:, None]
        x = x * scale[..., None]
    if grow > 0.001 and form < 0.976:
        skin(g, x * 0.991, pigment * (1.0 - form), emission, True)
    for j in range(0, 96, 4):
        c = RED if j % 8 == 0 else lerp(V(RED), V(SHADE), mix)
        chain(g, x[:, j], (0.023 if j % 12 else 0.041) * (1.0 - form), 0.036, c, 0.61 - 0.44 * mix)
    for j in range(4, 67, 4):
        chain(g, x[j], 0.008 * (1.0 - form), 0.014, CREAM if j % 12 == 0 else R, 0.24)
    if grow > 0.03:
        g.beads((x[::2, ::2] * 1.012).reshape(-1, 3), CREAM, 0.047, 0.52 * grow * (1.0 - form))
    # The same revolved mesh is sectioned differently in the second phrase.
    grow *= 1.0 - form
    stem = lerp(vec(0.59, 2.90, 0), vec(0, 1.80, 0), mix)
    for j in range(7):
        a = T * j / 7.0
        size = 0.72 + 0.61 * mix
        c = np.array([cos(a), 0.0, sin(a)])
        v = np.array([-sin(a), 0.0, cos(a)])
        t1 = stem + c * size - Y * (0.76 - 0.66 * mix)
        leaf = (stem + t1) * 0.5 + Y * 0.18
        if u < 0.5 or grow < 0.037:
            continue
        t1 = lerp(stem, t1, grow)
        leaf = lerp(stem, leaf, grow)
        poly(
            g,
            [stem, leaf - v * 0.243 * grow, t1, leaf + v * 0.23 * grow],
            BLACK if is_berry else RED,
            0.36,
        )
        g.bar(leaf, t1, 0.022, 0.029, CREAM, 0.12)
    g.bar(
        stem,
        stem + vec(-0.33, 0.74, -0.12) * grow,
        0.177 * grow,
        0.112,
        BLACK if is_berry else CR,
        0.38,
    )
    g.bar(
        stem + Z * 0.051, stem + vec(-0.33, 0.74, 0.0) * grow, 0.029 * grow, 0.024 * grow, W, 0.46
    )
    q.add(g)
    # The brass cut is also a path for transferring light to the ring.
    line = local(q, vec(0.16, -0.47, 2.73), rz(0.236))
    start = vec(0.59 * sign, 0.03, 0.04)
    where = vec(-3.38 + 6.67 * mix, 0.36 - 0.81 * sin(mix * pi), 0.25)
    p = lerp(start, where, s(3.86, 6.86, u) * (1 - s(6.86, 8.92, u)) + s(11.86, 14.86, u))
    line.box(
        [-0.36, 0.011, 0], [9.97 * win(u, -0.20, 15.97, 0.41, 1.37), 0.044, 0.027], BLACK, 0.22
    )
    a, b = sorted([start[0], where[0]])
    rail(
        line,
        vec(a, 0, 0.01),
        vec(lerp(b, a, form), 0, 0.01),
        0.162 * (1.0 - form),
        RED,
        0.44,
        False,
    )
    q.add(line)
    if form > 0.0:
        ring = lerp(line.p + line.M @ where, center + rz(-0.10) @ vec(-0.95, 0.11, 0.19), form)
        dot = lerp(line.p + line.M @ p, center + rz(-0.10) @ vec(0.95, 0.11, 0.19), form)
        ring += vec(0.0, 1.38 * sin(pi * form), 1.53 * sin(pi * form))
        dot += vec(0.0, -0.84 * sin(pi * form), 1.34 * sin(pi * form))
        white(q, ring, 0.331 + 0.045 * form)
        red(q, dot, 0.167 + 0.077 * form)
        rim(q, center + Z * 0.069, 2.41, 0.079 * form, RED, 0.34)
    else:
        white(q, line.p + line.M @ where, 0.331)
        red(q, line.p + line.M @ p, 0.167)
    q.uniforms["alarm"] = 0.036 + 0.073 * bang(t, 5.06, 0.86)


def purr(q, u):
    # The mesh becomes a circular diaphragm. The six whiskers are short pressure waves.
    v = s(1.73, 4.02, u)
    up = s(-0.05, 1.341, u)
    flop = s(6.08, 8.0, u)
    hold = up * (1.0 - flop)
    q.cam(
        *lerp(
            V([0.86 - 1.83 * v, -0.36, 12.45 - 1.15 * v, 0.0, -0.06, 0.0, 0.0, 41.0]),
            V([0.0, 0.0, 13.62, 0.0, 0.0, 0.0, 0.0, 40.0]),
            flop,
        )
    )
    c = lerp(vec(-1.7, 0.01, -0.58), vec(-1.87, 0.21, 0.0), flop)
    m = rz(lerp(-0.10 + 0.065 * sin(0.9 * u), 0.273, flop))
    g = local(q, c, m)
    r = 2.41 + 0.19 * flop
    amp = level(u + 176.0)
    circle(
        g,
        -Z * (0.36 + 0.15 * flop),
        r - 0.02 * (1 - flop),
        lerp(V(BLACK), V(R), flop),
        0.013 + 0.457 * flop,
    )
    # The old equator forks into suspended, differently inclined sections.
    # A fragment of the contour is sufficient to suggest the animal.
    if hold > 0.0001:
        for k in range(7):
            d = k / 6.0
            tilt = ry((-0.38 + 0.43 * v) * d * hold) @ rx(-0.246 * hold * d)
            core = vec(0.273 * hold * d, -0.05 * d, -0.27 - 0.111 * k)
            a0 = 0.397 + 1.986 * hold + 0.136 * d
            a1 = T - 0.032 - 0.204 * d
            color = V(RED if k != 4 else W) * (0.65 - 0.49 * d)
            rim(
                g,
                core,
                r + 0.238 * hold * d,
                0.019 + 0.064 * (k == 0),
                color,
                0.535 * hold,
                a0,
                a1,
                tilt,
                depth=0.095,
            )
        # The foreground is in the same sheet-metal language as the mobile.
        # A triangular cut has an exposed black reverse and a lit folded ridge.
        for j in range(2):
            sign = 2 * j - 1
            rise = win(u, 0.01 + 0.122 * j, 7.86, 0.978 + 0.36 * j, 1.295)
            if rise < 0.004:
                continue
            hinge = vec(sign * 1.182, 1.28, -0.16)
            tip = vec(sign * (2.14 + 0.425 * j), 2.874 + j * 0.31 + 0.16 * amp, 0.57 * j - 0.219)
            p = lerp(hinge, tip, rise)
            a = lerp(hinge, vec(0.208 * sign, 1.763, -0.12), rise)
            b0 = lerp(hinge, vec(2.29 * sign, -0.51, 0.15), rise)
            foot = lerp(hinge, vec(sign * 1.62, 0.674, 0.264), rise)
            slit = lerp(hinge, vec(sign * 1.35, 1.416, 0.377), rise)
            # Solid black triangular void bordered by a single bright red blade.
            poly(g, [a, p, b0], V([0.018, 0.006, 0.014]), 0.044)
            poly(g, [a, p, slit], R if j else BLOOD, 0.28)
            poly(g, [p, b0, foot], V(CR if not j else RED) * 0.96, 0.138)
            poly(g, [p, slit, foot], COAL, 0.04)
            g.bar(p + Z * 0.011, b0 + Z * 0.011, 0.034 * rise, 0.054, W if not j else RED, 0.728)
            g.bar(a + Z * 0.016, p + Z * 0.016, 0.036 * rise, 0.126, RED, 0.517)
            # The two directions in the folded stock are picked up by the signal strands.
            k = np.arange(1, 18)
            off = (k / 18.0)[:, None]
            st = lerp(p, a, off) + Z * 0.033
            end = lerp(p, slit, off) + Z * 0.043
            wires(g, st, end, 0.014, 0.013, V(CREAM) * rise * (0.622 if j == 0 else 0.264), 0.61)
            # Cheek and brow are two cut arcs of the circle being printed.
            center = vec(sign * 0.966, 0.077, 0.069)
            theta = np.linspace(0.0, 1.0, 74)
            x = sign * (0.098 + 1.899 * theta)
            y = 0.029 + 0.259 * theta
            for side in (-1.0, 1.0):
                h = np.sin(theta * pi) * (0.61 if side > 0 else -0.54)
                c = grid(x, y + h, 0.075 + theta * 0.012)
                c = lerp(np.broadcast_to(center, c.shape), c, rise)
                chain(
                    g,
                    c,
                    0.017 if side < 0 else 0.047,
                    0.041,
                    V(W if j == 0 and side > 0 else RED) * rise,
                    0.58,
                )
            # A thin plate behind the lower orbit gives it weight in depth.
            t0 = pi * 0.182 if j == 1 else pi * 0.814
            t1 = pi * 1.416 if j == 0 else pi * 1.878
            rim(g, center - Z * 0.169, 0.87, 0.018, V(CREAM) * rise * 0.418, 0.522, t0, t1)
        poly(
            g,
            [[-0.181, -0.518, 0.209], [0.177, -0.518, 0.21], [0.007, -0.71, 0.182]],
            V(RED) * hold,
            0.412,
        )
        g.bar([0.0, -0.704, 0.186], [0.0, -1.128, 0.149], 0.017, 0.019, V(CREAM) * hold, 0.482)
    rim(g, -Z * 0.008, r, 0.047 * (1.0 - flop), RED, 0.39, 0.14 + hold * 2.391, T + 0.14)
    rim(g, -Z * 0.34, r + 0.164, 0.022 * flop, CREAM, 0.56)

    # The change in lead is first felt in a very small movement of the two eyes.
    def gaze(t):
        return (
            0.176 * bang(t, 2.36, 0.36) - 0.143 * bang(t, 4.18, 0.367) + 0.129 * bang(t, 5.65, 0.31)
        )

    w = lerp(vec(-0.95 + gaze(u), 0.11, 0.19), vec(2.7, -2.10, 0.31), flop) - Y * 0.88 * sin(
        pi * flop
    )
    dot = lerp(
        vec(0.95 + gaze(u - 0.41 + 0.691 * s(2.78, 4.71, u)), 0.11, 0.19), vec(0.0, 0.0, 0.26), flop
    )
    white(g, w, 0.376 - 0.032 * flop)
    red(g, dot, 0.244 - 0.027 * flop)
    from spectrum import banks

    tt = np.linspace(0.0, 1.0, 108)
    for side in [-1.0, 1.0]:
        # The taps come from three measured bands; the second side anticipates the last one.
        wait = 0.0 if side < 0 else (0.371 - 0.6 * s(2.641, 4.71, u))
        active = banks(176.0 + u - wait, -tt * 1.28)
        for j in range(3):
            x = side * (0.46 + (3.761 + (side + 1) * 0.84) * tt)
            hit = (
                bang(u - wait - 0.41, 2.36, 0.35)
                + bang(u - wait, 4.28, 0.41)
                + bang(u - wait, 5.73, 0.39)
            )
            y = -0.69 + (j - 1) * (0.224 + 0.74 * tt) + 0.34 * tt
            wiggle = np.sin(T * (tt * 2.053 - 1.07 * u + wait) + 0.39 * j) * tt**0.571
            z = 0.21 + 0.57 * tt + 0.18 * j
            power = active[2 + 9 * j : 8 + 9 * j].mean(0)
            y += wiggle * v * (0.084 + 0.097 * hit + 0.671 * power)
            line = grid(x, y, z)
            l0 = radial(0.72 * pi * side + 0.19 * j + side * tt * 0.973) * 2.41
            l1 = grid(lerp(-0.22, 3.36 if side == 1 else -9.4, tt), -2.56, 0.112)
            line = lerp(lerp(l0, line, up), l1, flop)
            chain(g, line, 0.023 * up, 0.028, W if j == 1 else R, 0.698)
            points = line[::4]
            g.beads(points, W, 0.031 + power[::4] * 0.172, hold * power[::4] * 2.182)
            if j == 1 and hold > 0.01:
                cut = np.arange(1, 107, 3)
                top = line[cut] + Y * (power[cut] * 0.52 * hold)[:, None]
                wires(g, line[cut], top, 0.01, 0.012, V(RED) * hold, 0.63)
    if flop > 0.001:
        rail(g, [-0.18 - 9.22 * flop, -2.56, 0.1], [3.36 * flop, -2.56, 0.12], 0.202 * flop)
    q.add(g)
    q.uniforms["alarm"] = 0.049 + 0.016 * hold * sin(6 * u) + 0.027 * amp * hold


def fruit(q, b):
    if b < 16:
        specimen(q, b, b >= 8)
    elif b < 24:
        purr(q, b - 16)
    else:
        witness(q, b - 24)


def scales(q, u, role=False):
    a = s(1.334 if role else 2.602, 3.631 if role else 4.063, u)
    b = s(4.321 if role else 5.489, 6.092 if role else 6.89, u)
    y = 0.27 - 0.61 * a + 0.71 * b
    q.cam(
        -1.17 + 2.36 * b,
        0.42,
        13.0 - 0.83 * s(0, 7.4, u),
        0.0,
        -0.24,
        0.0,
        3.0 - 6.0 * a + 3.0 * b,
        40.0,
    )
    o = vec(0.0, -0.31, 0.0)
    m = rz(y)
    # A hinge pivots between opposed letter punches.
    g = local(q, o, m)
    rail(g, [-5.79, 0, 0], [5.79, 0, 0], 0.31, rule=True)
    punch = win(u, 0.006, 7.976, 0.576, 0.559)
    for j, ch in enumerate("SM" if role else "FM"):
        if punch < 0.002:
            break
        side = 2 * j - 1
        w = 1 - a + b if j else a - b
        k = side * 4.14
        pos = vec(k, 0, 0.32)
        # Each stamped foil folds up out of the rail. At the other end of
        # the shot the same lip is free to carry the shadow or the bob.
        flap = side * (1.0 - punch) * 1.37
        t = local(g, pos, rz(-y * 0.57) @ ry(flap) * punch)
        rim(t, vec(0, 0, -0.116), 1.141, 0.073, SHADE, 0.21, depth=0.193)
        rim(t, vec(0, 0, 0.015), 1.125, 0.015, V(CREAM) * (0.246 + 0.534 * w), 0.548)
        rim(
            t,
            vec(0, 0, -0.22),
            1.289,
            0.019,
            V(R) * (0.27 + 0.41 * w),
            0.487,
            3.19 - 0.87 * side,
            5.13 - 0.87 * side,
        )
        t.bar([0, -0.86, -0.11], [0, -2.27, -0.15], 0.017, 0.03, W, 0.32)
        rim(t, vec(0, 0, -0.1), 1.40, 0.017, W, 0.47, 0.39 + side * 0.87, 4.27 + side * 0.87)
        circle(t, origin, 1.148, lerp(V(CHAR), V(RED), w), 0.26)
        label(t, ch, vec(0, 0, 0.06), 1.44, CREAM if not j else W, font="bold", light=0.71)
        g.add(t)

    # Repeat the same reach twice. On the second pass the projected response leaves early.
    def grip(t):
        return -2.721 * s(0.477, 3.387, t) + 5.442 * s(3.822, 6.214, t)

    def location(x, k):
        return vec(x, 0.679 + 0.081 * k, 0.417)

    if not role:
        x = grip(u)
        x0 = grip(u - 0.731)
        pickup = location(x, 0.0)
        driver = vec(x0, 0.028, 0.286)
        q.mouse_at(
            o + m @ pickup,
            win(u, 0.12, 7.884, 0.3),
            1.06,
            click=bang(u, 3.405, 0.157) + bang(u, 6.247, 0.13),
        )
    else:
        x0 = grip(u + 0.498)
        # The borrowed arrow tries to go back once. It stays with its owner.
        wanted = grip(u - 0.571) - 1.571 * bang(u, 5.328, 0.49)
        x = lerp(wanted, x0, s(5.27, 6.789, u))
        pickup = location(x, 0.0)
        driver = vec(x0, 0.028, 0.286)
        # Quantize just the THIRD motion before connecting it to the red output.
        ink = win(u, 3.096, 6.76, 0.718, 0.518)
        if ink > 0.014:
            glyph(g, pickup + 0.037 * Z, 3, 0.346 * ink, W, 0.863 * ink)
            glyph(
                g, driver + vec(0.051, -0.629, 0.05), int(GUESSES[2]), 0.453 * ink, R, 0.807 * ink
            )
            near = vec(wanted, 0.754, 0.393)
            g.bar(near, pickup, 0.017, 0.018, V(CREAM) * ink, 0.612, 5)
            rim(g, near, 0.047, 0.024, WHITE, 0.66)
        q.mouse_at(
            o + m @ location(wanted, 0.0),
            win(u, 0.05, 7.79, 0.21, 0.57),
            0.886,
            off=(16.0, 19.0),
            click=bang(u, 4.86, 0.18),
        )
    g.bar(driver, pickup, 0.071 if role else 0.021, 0.049, RED if role else CREAM, 0.673)
    u0 = np.linspace(0.0, 1.0, 48)
    if abs(pickup[0] - driver[0]) > 0.01:
        rows = grid(lerp(driver[0], pickup[0], u0), lerp(driver[1], pickup[1], u0), 0.426)
        i = round(s(0.0, 1.0, (u * 1.8) % 1.0) * 47)
        if not role:
            i = 47 - i
        g.beads(rows[[i]], R if role else W, 0.135, 0.918)
    g.bar([driver[0], -0.196, 0.14], [driver[0], -0.454, 0.14], 0.061, 0.086, RED, 0.697)
    white(g, pickup, 0.397)
    red(g, driver, 0.246)
    q.add(g)
    # The bright designation changes to the precise sung letter.
    if u > 2.41:
        q.uniforms["alarm"] = 0.041 + 0.067 * bang(u, 3.01, 0.48) + 0.096 * bang(u, 5.28, 0.43)


def reversal(q, b):
    if b < 8:
        scales(q, b)
    elif b < 16:
        day(q, b - 8)
    elif b < 24:
        scales(q, b - 16, True)
    else:
        pendulum(q, b - 24)
