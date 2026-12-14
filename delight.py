"""The first chorus is an act of generosity. It already contains the lock."""

from studio import *


def fan(q, u):
    v = s(0.1, 3.92, u)
    pull = s(3.76, 7.98, u)
    q.cam(
        -4.4 + 6.36 * v,
        -0.3 + 1.4 * pull,
        11.4 + 2.8 * v - 1.66 * pull,
        -0.48 - 0.49 * v,
        0.06,
        0.38,
        -6.0 + 18.0 * pull,
        41.0,
    )
    m = rz(0.337 - 0.15 * v)
    g = local(q, vec(-2.96, -0.87, 0), m)
    spread = 0.24 + 0.42 * spring(min(1.0, u * 0.84)) + 0.58 * spring(sat((u - 1.89) * 0.86))
    phi = 0.246 * sin(2.3 * u) - 0.24 * s(3.92, 7.16, u)
    # A many-to-one set of possible continuations from the same pivot.
    for j in range(25):
        t = (j - 12) / 12
        a = phi + spread * t + 0.092 * sin(2.73 * u + t * 3.0)
        r0 = 1.22 + 0.42 * t
        end = 4.75 + 0.26 * j + 0.27 * sin(1.9 * u + 0.72 * j)
        slant = -0.49 * t
        d = local(g, vec(0, 0, -0.62 + slant), rz(a) @ ry(0.11 + 0.19 * t))
        focus = exp(-abs(t - (0.77 - 0.13 * u)) * 3.0)
        progress = s(-0.94 + 0.062 * j, 0.21 + 0.07 * j, u)
        wide = j % 4 == 0
        size = (0.326 if wide else 0.073) * progress
        if size < 0.006:
            continue
        col = R if wide else (W if j % 5 == 0 else (0.49, 0.031, 0.017))
        d.box([(end + r0) / 2, 0, 0], [end - r0, size, 0.148], col, 0.17 + 0.44 * focus)
        if wide:
            d.box([(end + r0) * 0.5, -size * 0.5, 0.084], [end - r0, 0.018, 0.03], W, 0.53)
            scar(d, [end - 0.36, 0, 0.091], size)
            d.box([end + 0.13, 0, 0.02], [0.058, size, 0.15], W, 0.64)
        k = (u * 0.38 + 0.52 * t) % 1.0
        if k > 0.015:
            led = r0 + (end - r0) * k
            d.box([led, 0, 0.112], [0.267, 0.025, 0.012], W, 0.49 + focus * 0.97)
            knot(d, vec(led, 0, 0.14), W, 0.093, 1.54)
        g.add(d)
    a = phi + spread * (0.77 - 0.13 * u)
    L = 4.21 + 0.76 * sin(u * 1.55)
    rail(g, [0, 0, 0.23], pol(L + 1.29, a, 0.23), 0.328, rule=True)
    r = pol(L, a, 0.60)
    white(g, r, 0.47 + bang(u, 1.93, 0.14) * 0.074)
    red(g, vec(0, 0, 0.54), 0.281)
    for j in range(3):
        p = u - 2 * j
        if not 0 < p < 4.6:
            continue
        t = 1.0 - (1.0 - p / 4.6) ** 3
        rim(g, [0, 0, 0.28], 0.37 + 2.01 * t, 0.099 - 0.095 * t, RED if j < 2 else W, 0.57)
    q.add(g)
    q.uniforms["alarm"] = 0.066 + 0.085 * knock(u, 2.0)


def select_one(q, u):
    from choice import choose

    choose(q, u)


def aperture_height(part):
    """Half height of a central slit with area part * pi, on a unit disc."""
    if part <= 0.0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(25):
        y = 0.5 * (lo + hi)
        if 2.0 * (np.arcsin(y) + y * sqrt(1 - y * y)) < pi * part:
            lo = y
        else:
            hi = y
    return 0.5 * (lo + hi)


def register(g, center, radius, yaw, gap, version, depth, light):
    """One moving die, seen from both sides of the six false examples.

    The open area measures the conditional LEAVE probability during the
    hold. The linear key and the rim read the same 48 hidden units.
    """
    from syntax import BLOOD, MAP, NEURONS

    if radius < 0.008:
        return
    dial = local(g, center, ry(yaw) * radius)
    d = depth / radius
    h = aperture_height(gap)
    spin = local(dial, origin, rz(0.324))
    for sign in (1, -1):
        q = local(spin, origin, rz(pi if sign < 0 else 0.0))
        a = np.arcsin(h)
        line = radial(np.linspace(a, pi - a, 109))
        front = line + 0.5 * d * Z
        back = line - 0.5 * d * Z
        tone = RED if sign > 0 else (0.012, 0.009, 0.015)
        poly(q, front, tone, 0.43)
        poly(q, back[::-1], tone, 0.21)
        poly(q, (front[0], front[-1], back[-1], back[0]), SHADE, 0.36)
        # A hairline travelling along each actual cutting edge.
        bright = W if sign > 0 else RED
        shift = 0.007 * (Z + Y)
        edge = lerp(V(CR), V(bright), s(0.0001, 0.005, gap))
        q.bar(front[0] + shift, front[-1] + shift, 0.012, 0.01, edge, 0.76)
        rim(q, (0.5 * d + 0.009) * Z, 0.974, 0.012, bright, 0.63, a + 0.023, pi - a - 0.023)
        if sign < 0 and light > 0.002:
            # Three ranks of twenty positions in the lower leaf. The same
            # query becomes the crown of the eclipse and then the portico.
            row = MAP[version, 1, :, -1].astype(float)
            j, k = np.indices(row.shape)
            x = 0.069 * (9.5 - k)
            y = 0.453 + 0.092 * j
            grid = np.stack([x, y, 0 * y + 0.5 * d + 0.005], axis=2)
            track = grid.reshape(-1, 3)
            teeth = 0.035 * Y * light
            power = row.ravel() ** 0.431
            ink = lerp(V(BLOOD), V(RED), np.clip(power[:, None] * 2, 0, 1))
            ink = lerp(ink, V(CREAM), sw(0.421, 0.78, power[:, None]))
            wires(
                q,
                track - teeth,
                track + teeth,
                0.054 * light,
                0.006,
                ink * (0.16 + 1.07 * power[:, None]),
                0.92,
                5,
            )
            # Each head takes its strongest key to the cutting edge.
            key = row.argmax(axis=-1)
            heads = np.arange(len(key))
            begin = grid[heads, key] + 0.007 * Z
            last = vec(-0.165, h + 0.009, 0.5 * d + 0.012)
            end = last[None] + 0.076 * (heads - 1)[:, None] * X
            value = row[heads, key] ** 0.42
            wires(q, begin, end, 0.009 * light, 0.004, V(CREAM), value * 0.88)
            wires(q, end, end + Y * 0.029, 0.041 * light, 0.006, W, 0.812)
        spin.add(q)
    dial.add(spin)
    rim(dial, origin, 1.026, 0.065, CR, 0.51, depth=d + 0.018, n=172)
    rim(dial, (0.5 * d + 0.014) * Z, 1.042, 0.011, W, 0.65)
    rim(dial, -0.5 * d * Z, 1.042, 0.033, RED, 0.64)
    if light > 0.001:
        act = NEURONS[version, 1, -1]
        phase = (np.arange(48) + 0.5) * T / 48 - pi / 2
        radial_dir = radial(phase)
        foot = radial_dir * 1.063 + 0.3 * d * Z
        lengths = (0.054 + 0.142 * np.sqrt(np.abs(act))) * light
        tone = np.where((act > 0)[:, None], W, RED)
        wires(dial, foot, foot + lengths[:, None] * radial_dir, 0.021, 0.04, tone, 0.67)
    g.add(dial)


def first_pass(q, g, u, h0):
    from syntax import ODDS, NEURONS

    # A row of forty-eight indentations is fed under the roller. The same
    # order of activations runs counterclockwise from its point of tangency.
    shift = s(3.24, 5.02, u)
    strike = s(6.23, 7.83, u)
    j = np.arange(48)
    act = NEURONS[0, 1, -1]
    on = sw(0.03, 0.179, shift - 0.811 * j / 47) * sw(0.0, 0.697, 1 - strike)
    if np.any(on > 0.004):
        x = 2.31 + (j - 47) * 0.204
        y = np.full_like(x, -0.447)
        start = np.stack([x, y, y * 0 + 0.125], axis=1)
        delta = (0.157 + 0.249 * np.sqrt(np.abs(act))) * on
        ends = start + Y * (np.sign(act) * delta)[:, None]
        keep = on > 0.004
        wires(g, start[keep], ends[keep], 0.115, 0.045, BLACK, 0.04)
        wires(g, ends[keep], ends[keep] + 0.031 * Y, 0.115, 0.044, W, 0.67)

    # The cylinder opens, admits the ring, then turns edge-on to supply
    # the room's first jamb. Compute its edge-on pose from the actual lens.
    rise = ramp(3.63, 5.15, u)
    if rise < 0.001:
        return
    leave = float(ODDS[0, 1])
    gap = leave * s(4.04, 5.16, u) * (1.0 - s(6.17, 6.93, u))
    r = 1.738 * rise
    pose = vec(2.41, -0.43 + 0.5 * h0 + 1.051 * r, 0.57)
    center = lerp(pose, vec(4.78, 1.646, -0.14), strike)
    eye = g.M.T @ (q.camera[0] - g.p) - center
    yaw = lerp(0.998 - 0.343 * rise, atan2(eye[2], -eye[0]), strike)
    # Clear the travelling ring in depth before the rail folds upright.
    # The rim retreats along the sightline while it is turning.
    center -= unit(eye) * 2.73 * s(6.23, 7.04, u)
    register(g, center, r, yaw, gap, 0, 0.221 * rise, 1.0 - strike)


def print_run(q, u):
    # A rising blade folds the answers into a single structural street.
    f = s(2.86, 6.17, u)
    a = s(0.04, 2.4, u)
    q.cam(
        *glide(
            u,
            [
                (0.0, -0.24, 0.09, 12.33, -0.14, 0.09, -0.27, 2.58, 40.0),
                (1.39, 3.72, 2.6, 13.3, 0.0, 0.15, 0.0, 4.3, 42.0),
                (3.41, 0.0, 0.0, 12.50, 0.0, 0.15, 0.0, 9.0, 42.0),
                (7.14, 0.0, 0.0, 11.28, 0.0, 0.15, 0.0, -9.0, 42.0),
            ],
        )
    )
    if 2.0 < u < 8.0:
        eye, aim, roll, fov = q.camera
        lift = 0.817 * win(u, 3.2, 7.96, 1.946, 1.437) * Y
        q.camera = (eye + lift, aim + lift, roll, fov)
    m = rz(0.217)
    g = local(q, vec(-0.19, 0.02, 0.0), m)
    for j in range(1, 17):
        r0 = j / 16.0
        side = 1 if j % 2 else -1
        y = side * (0.73 + floor(j / 2) * 0.64)
        x = 6.32 + 2.0 * sin(j * 17) + 2.0 * cos(j * 11)
        h = 0.30 + 0.30 * sin(2.6 * r0)
        v = (1 - s(2.62 + j * 0.12, 4.52 + j * 0.12, u)) * s(0.046 * j, 0.67 + 0.066 * j, u)
        if v < 0.001:
            continue
        pos = vec((x - 2.0) * side, y * 0.92, v * (-0.41 * j))
        g.box(
            pos, [x * 1.79, h * v, 0.33], RED if j % 4 == 1 else (S if j % 4 == 2 else SHADE), 0.23
        )
        g.box(pos + [0, h * v * 0.5, 0.18], [x * 1.79, 0.016 * v, 0.024], W, 0.57)
        for i in range(3):
            g.box(
                pos + [x * (0.19 + 0.03 * i), 0.02, 0.175],
                [0.064, h * 0.62 * v, 0.019],
                W if i % 2 else BLACK,
                0.19,
                rz(-0.43),
            )
    wide = s(0.0, 1.38, u)
    h0 = lerp(0.94, 0.54, wide) + 0.73 * f
    rail(
        g,
        [lerp(-1.761, -14.0, wide), -0.43, 0.0],
        [lerp(1.489, 10.0, wide), -0.43, 0.0],
        h0,
        rule=0.81 < wide and not f,
        marks=wide > 0.9,
    )
    if u < 1.079:
        label(
            g,
            "STAY",
            [-0.136 - 4.48 * wide, -0.411, 0.105],
            0.67 - 0.33 * wide,
            BLACK,
            font="narrow",
            width=2.50 - wide,
            light=0.062,
            alpha=1 - s(0.24, 0.971, u),
        )
    # A few consecutive type bars carry the casting of the same approved answer.
    for j in range(3):
        v = win(u, 0.54 + 0.19 * j, 4.538 + 0.196 * j, 0.361, 1.211)
        if v > 0.01:
            c = vec(-1.51 + j * 0.97, -1.27 - 0.581 * j, -0.66 - 0.54 * j)
            d = vec(-0.54 + u * 1.43 - j * 0.57, 0.0, 0.0)
            g.box(c + d, [1.89 * v, 0.457, 0.123], R, 0.46)
            label(g, "STAY", c + d + Z * 0.076, 0.304, BLACK, font="narrow", width=1.12, alpha=v)
    p = vec(-4.81 + 8.21 * s(0, 5.46, u), -0.41, 0.61)
    ring = vec(
        -0.26 + 4.36 * s(-0.62, 5.11, u), 0.33 + 0.39 * f + 0.23 * sin(2.26 * u) * (1 - f), 0.57
    )
    if u > 2.0:
        ring = lerp(
            ring,
            glide(
                u,
                (
                    (2.0, 1.57, 0.114, 0.57),
                    (3.62, 0.297, 0.625, 0.57),
                    (4.68, 0.715, 1.345, 0.57),
                    (5.47, 2.41, 2.011, 0.57),
                    (6.28, 4.19, 1.87, 0.57),
                    (7.34, 4.10, 0.72, 0.57),
                ),
            ),
            s(2.0, 3.492, u),
        )
        p[0] = lerp(p[0], 2.41, win(u, 3.373, 7.37, 1.014, 1.009))
        first_pass(q, g, u, h0)
    red(g, p, 0.197 + 0.059 * f)
    white(g, ring, 0.432)
    if u > 7.43:
        v = ramp(7.43, 7.99, u)
        rail(
            g, [4.78, -0.464, -0.14], [4.78, -0.464 + 4.22 * v, -0.14], 0.266 * v, RED, 0.62, False
        )
    q.add(g)
    q.uniforms["alarm"] = 0.047 + 0.127 * bang(u, 6.06, 0.308)


def room(q, u):
    # Unfold the upright into the first edge of a room. No replacement of the contact point.
    chart = glide(
        u,
        [
            (0.0, 0.0, 0.0, 11.28, 0.0, 0.15, 0.0, -9.0, 42.0),
            (2.4, -4.82, 2.42, 10.06, -0.58, -0.37, -0.48, -7.0, 43.0),
            (4.25, -2.31, 1.71, 12.8, -0.73, -0.37, -0.75, 6.0, 45.0),
            (6.08, 0.81, 0.4, 14.41, -0.58, -0.37, -0.48, 9.0, 43.0),
            (8.0, -0.67, 0.0, 13.86, -0.36, 0.17, 0.0, 0.0, 41.0),
        ],
    )
    q.cam(*chart)
    open1 = s(-0.03, 2.96, u)
    turn = s(2.48, 6.37, u)
    out = s(5.83, 8.0, u)
    size = 1.0 - out
    center = lerp(vec(-0.19, 0.02, 0.0), vec(-0.71, 0.24, 0.0), open1)
    m = rz(0.217 - 0.076 * open1) @ ry(0.27 * open1 + 0.641 * turn)
    g = local(q, center, m)
    w = 3.32
    # The first upright folds out of the end stop.
    left = lerp(vec(-14, -0.43, 0), vec(-w, -2.0, 1.85), open1)
    right = lerp(vec(10.0, -0.43, 0), vec(w, -2.0, 1.85), open1)
    rail(g, left, right, lerp(1.27, 0.24, open1) * size, RED, 0.57)
    foot = lerp(vec(4.78, -0.464, -0.14), right, open1)
    end = lerp(vec(4.78, 3.756, -0.14), vec(w, 0.23, 1.85), open1)
    rail(g, foot, end, (0.266 - 0.119 * open1) * size, RED, 0.62, False)
    # Unspool each subsequent edge only after the beam reaches the appropriate corner.
    for j, sign in enumerate([1.0, -1.0]):
        z = 1.85 * sign
        for i in (-1.0, 1.0):
            v = s(0.199 + j * 0.67, 1.71 + j * 0.76, u)
            p = vec(i * w, -2.0, z)
            high = vec(i * w, 2.0 if i < 0 else 0.23, z)
            if j != 0 or i < 0:
                rail(g, p, lerp(p, high, v), 0.184 * size, R, 0.39, False)
            if j == 1:
                for k in (-1, 1):
                    a = vec(w * i, 2.0 * k, 1.85)
                    g.bar(a, a - 3.7 * Z * v, 0.07 * size, 0.08 * size, W, 0.49)
        high = vec(-w, 2.0, z)
        v = s(0.97 + j * 0.535, 2.868 + j * 0.68, u)
        rail(g, high, high + X * 2 * w * v, 0.164 * size, RED if j else CR, 0.38, False)
        if j:
            rail(g, high - 4.0 * Y, high - 4.0 * Y + X * 2 * w * v, 0.257 * size, CR, 0.28)
    # Only one facet remains absent. A suspension wire becomes a new generator.
    a = lerp(vec(4.10, 0.72, 0.57), vec(-0.21, 1.11, 0.27), open1) + turn * vec(3.77, -0.24, -0.44)
    pin = lerp(vec(3.40, -0.41, 0.61), vec(-0.26, -1.07, 0.034), open1)
    pin = lerp(pin, a + vec(0, -0.74, -0.24), turn)
    v = s(1.43, 3.42, u)
    tail = vec(-4.3, -1.79, 0.0)
    tip = a + vec(0.8, -0.47, -0.26)
    rail(g, tail, lerp(tail, tip, v), 0.237 * size, rule=True)
    lattice(g, vec(0.0, -1.88, 0.0), rx(pi * 0.5), 6.33, 3.6, 40, 24, 0.68 * v * size, W, 0.041)
    q.add(g)
    # When the room turns edge on its floor has become a latent grid.
    line = local(q, vec(0.16, -0.47, 2.73), 0.236)
    tap = vec(-3.38, 0.36, 0.25)
    first = vec(0.59, 0.03, 0.04)
    r0 = lerp(g.p + g.M @ a, line.p + line.M @ tap, out) + Y * 0.73 * sin(pi * out)
    r1 = lerp(g.p + g.M @ pin, line.p + line.M @ first, out)
    if out > 0.004:
        rail(line, [-3.38 * out, 0, 0.01], [0.59, 0, 0.01], 0.162 * out, RED, 0.44, False)
        from organ import development

        development(q, out - 1.0)
    white(q, r0, 0.432 - 0.101 * out)
    red(q, r1, 0.256 - 0.043 * open1 - 0.046 * out)
    q.add(line)
    q.uniforms["alarm"] = 0.035 + 0.042 * v * (1.0 - out)


def offer(q, b):
    if b < 8:
        fan(q, b)
    elif b < 16:
        select_one(q, b - 8)
    elif b < 24:
        print_run(q, b - 16)
    else:
        room(q, b - 24)
