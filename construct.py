"""An AC trace becoming a straight line and an expanding logarithmic city of memory."""

from syntax import *


def planetary(
    q,
    scale=1.0,
    phase=-0.64,
    radius=26.0,
    horizon=-1.92,
    turns=5.64,
    count=336,
    bright=1.0,
    main=True,
):
    # Every two turns divide the radius by e. See light.glsl for the perspective lock.
    dt = T / count
    rng = np.random.default_rng(1974)
    i = np.arange(round(turns * count))
    t = i * dt
    r = scale * radius * np.exp(-t / (2.0 * T))
    # Fractional cassette IDs preserve the *unwrapped* spiral coordinate.
    # Integer IDs are reserved for the two straight memory banks.
    code = 0.01 * (t + 0.125)
    t = t + phase
    u = radial(t)
    v = radial(t + pi * 0.5)
    normal = np.broadcast_to(Z, u.shape)
    depth = horizon - 1.01 * (t - phase) * scale
    bend = 0.184 * np.sin(t * 1.71 + 0.16)
    frame = np.stack(
        [
            v,
            -u * np.cos(bend)[:, None] + np.sin(bend)[:, None] * Z,
            normal * np.cos(bend)[:, None] + np.sin(bend)[:, None] * u,
        ],
        -1,
    )

    # The dark side of the blade is almost radial, the bright side axial.
    def panel(lane, width, rise, height, col, glow=0.2, polish=False, thick=1.0, take=None):
        f = frame
        height, advance, h, l, k = np.broadcast_arrays(height, lane, width, rise, thick, i)[:5]
        loc = (
            u * (r * (1.0 + advance))[:, None]
            + grid(0, 0, depth)
            + frame[:, :, 2] * (l * r)[:, None]
        )
        dims = grid(r * dt * k, h * r, r * height)
        c = np.broadcast_to(col, loc.shape) * bright
        light = np.broadcast_to(glow, i.shape)
        if take is None:
            bars(q, loc, dims, f, c, light, (7 if polish else 6) + code)
        else:
            bars(
                q,
                loc[take],
                dims[take],
                f[take],
                c[take],
                light[take],
                (7 if polish else 6) + code[take],
            )

    panel(0.0, 0.223, -0.093, 0.083, COAL, 0.058, False, 1.05)
    panel(-0.106, 0.014, 0.003, 0.146, R, 0.29, True, 1.02)
    panel(-0.119, 0.003, 0.059, 0.018, GOLD, 0.57, True, 1.13)
    panel(0.126, 0.011, -0.036, 0.041, W, 0.33, True, 1.061, i % 5 != 1)
    panel(0.123, 0.021, -0.101, 0.111, SHADE, 0.061, False, 1.065)
    panel(0.0, 0.018, 0.034, 0.066, R, 0.46, True, 1.021)
    panel(0.017, 0.003, 0.074, 0.008, W, 0.91, True, 1.066)
    if main:
        panel(0.175, 0.003, 0.008, 0.016, CREAM, 0.29, True, 1.11)
        panel(0.189, 0.012, 0.011, 0.008, CR, 0.38, True, 0.14, i % 2 == 0)
        panel(
            -0.123,
            np.where(i % 12, 0.031, 0.087),
            0.023,
            0.009,
            CREAM,
            0.66,
            True,
            0.127,
            i % 3 == 1,
        )
    gear = MAP[0, 1, 0]
    palette = V(
        [
            (0.082, 0.076, 0.095),
            (0.19, 0.027, 0.027),
            (0.31, 0.018, 0.01),
            RED,
            (0.27, 0.29, 0.34),
            (0.63, 0.51, 0.38),
            (0.018, 0.023, 0.039),
        ]
    )
    for j in range(4 if main else 2):
        slot = (-0.075, -0.034, 0.042, 0.087)[j]
        p = rng.random(len(i))
        htr = gear[(i // 16 + j) % 20, (i + j * 4) % 20] ** 0.58
        h = 0.028 + 0.079 * p**2 + 0.053 * htr + 0.058 * (i % 35 < 3)
        wl = np.where(i % 9 == 2, 0.16, 0.55 + 0.38 * rng.random(len(i)))
        z = palette[rng.choice(7, len(i), p=[0.23, 0.115, 0.175, 0.12, 0.105, 0.045, 0.21])]
        z[i % 41 < 5] = V(SHADE)
        panel(slot, 0.035, 0.5 * h - 0.03, h, z, 0.06 + 0.46 * htr, False, wl)
        panel(
            slot,
            0.031,
            h - 0.027,
            0.004,
            RED if j % 2 else CREAM,
            0.58,
            True,
            0.74,
            (i % 7 == 2) | (htr > 0.35),
        )
        if main:
            panel(slot - 0.008, 0.003, h - 0.026, 0.007, CREAM, 0.37, True, 0.64, p > 0.46)
            panel(slot, 0.036, 0.021, 0.132, RED, 0.24, False, 0.93, (i % 53 == 0))
    # Selected pages sit proud along a single sector. The eye reads large groups at a distance.
    panel(0.016, 0.078, 0.012, 0.195, RED, 0.33, True, 3.9, (i % 43 == 12))
    panel(-0.029, 0.026, 0.035, 0.143, W, 0.37, True, 0.31, (i % 43 == 13))
    panel(-0.006, 0.206, -0.019, 0.116, COAL, 0.16, False, 1.13, (i % 43 == 14))
    panel(-0.062, 0.043, 0.078, 0.041, CREAM, 0.73, True, 1.34, (i % 43 == 16))
    if main:
        panel(0.05, 0.151, 0.041, 0.089, CR, 0.18, True, 0.264, (i % 24 < 8) & (i % 2 == 1))
        outer = 1.317 * r
        pos = grid(0, 0, depth) + u * outer[:, None]
        wires(
            q,
            pos[:-1],
            pos[1:],
            r[:-1] * 0.00182,
            r[:-1] * 0.0021,
            V(CREAM) * 0.66,
            0.67,
            7 + code[:-1],
        )
        tips = pos[::27] + 0.154 * r[::27, None] * np.sin(t[::27, None] * 16.0) * Z
        a = pos[::27] - u[::27] * r[::27, None] * 0.212
        wires(q, a, tips, r[::27] * 0.0018, r[::27] * 0.00191, S, 0.59, 7 + code[::27])


def coil():
    q = Scene()
    planetary(q)
    # A cantilever, carried by two banks of twenty-word memory. A long strip is pulled out of the spiral.
    for k in [-1.0, 1.0]:
        x = np.arange(-174, 175) * 0.159
        n = len(x)
        j = np.arange(n)
        for i in range(5):
            a = MAP[0, 1, i % 3, (j // 15) % 20, (j + 2 * i) % 20]
            d = 0.042 + 0.11 * np.sin(x * 1.237) ** 4 + 0.66 * a**0.39
            y = -5.2 + k * (0.43 + i * 0.388)
            z = 2.36 - 0.24 * abs(2 - i)
            p = grid(x, y, z + d * 0.5)
            col = np.where(
                (j % 53 < 6)[:, None], V(RED), np.where((j % 13 < 3)[:, None], V(STEEL), V(CHAR))
            )
            draw_pins(q, p, 0.126, 0.34, d, col, 0.07 + a * 0.38, 6)
            draw_pins(
                q,
                grid(x, y - 0.061, z + d + 0.009),
                0.093,
                0.056,
                0.017,
                CREAM if i == 1 else R,
                0.36 + a * 0.55,
                7,
            )
        for i in range(7):
            z = 2.92 - 0.168 * i
            y = -5.2 + k * (0.27 + 0.28 * i)
            q.box([0, y, z], [58.85, 0.076, 0.13], RED if i in (0, 6) else CR, 0.66, kind=7)
            q.box(
                [0, y + 0.054, z + 0.071], [59.63, 0.014, 0.060], W if i == 1 else R, 0.93, kind=7
            )
        for i in range(13):
            x0 = (i - 6) * 4.09
            q.box([x0, -5.2 + 1.26 * k, 1.26], [0.68, 1.843, 1.36], R, 0.24, kind=6)
            q.box([x0, -5.2 + 2.67 * k, 1.6], [0.212, 1.37, 0.26], STEEL, 0.32, kind=6)
            q.box([x0, -5.2 + 3.83 * k, 1.6], [0.119, 1.37, 0.26], R, 0.32, kind=7)
            for j0 in range(3):
                q.box(
                    [x0 + 0.16 * (j0 - 1), -5.2 + 2.18 * k, 2.13],
                    [0.037, 0.54, 0.028],
                    W,
                    0.58,
                    kind=7,
                )
    return q


# The centre of the switch is kept in the same corner of the moving deck.
RISE = (
    [0.0, 0.0, -5.2, 15.464, 0.0, -5.2, 3.1, 10.66, 40.0],
    [2.68, 0.0, -5.2, 15.464, 0.0, -5.2, 3.1, 10.66, 40.0],
    [4.0, -2.26, -6.11, 13.91, 0.13, -5.21, 3.12, 14.72, 42.0],
    [5.73, -8.67, -6.57, 6.74, 5.24, -5.23, 3.27, 53.6, 57.0],
    [7.33, 5.83, -7.85, 5.37, 19.75, -5.44, 3.28, 82.0, 63.0],
    [8.2, 11.76, -9.12, 7.67, 18.32, -5.24, 3.17, 92.0, 58.0],
    [9.31, 17.87, -11.58, 17.25, 6.37, -3.36, 1.15, 74.0, 54.0],
    [10.55, 21.0, -15.1, 33.0, -0.46, -1.18, -2.17, 42.0, 47.0],
    [12.33, 9.84, -6.48, 52.4, -3.18, -2.1, -5.46, 22.5, 42.0],
    [13.57, -3.0, -1.29, 63.4, -3.71, -1.29, -6.34, 15.7, 40.0],
    [14.72, -5.29, -0.44, 74.0, -4.36, -0.44, -6.8, 14.4, 41.0],
    [16.0, 0.0, 0.0, 81.0, -3.70, 0.0, -8.0, 13.4, 41.0],
)


def current(q, t):
    q.t = t
    if t < 16.0:
        q.cam(*glide(t, RISE))
    else:
        lift = s(16, 18.37, t)
        z = 81.0 + 1077.0 * lift**1.772
        dx = -(z + 8.0) / VIEW * 4.75 * lift
        q.cam(dx, 0, z, dx - 3.70 * (1.0 - lift), 0.0, -8.0, 13.4, 41.0 - lift)
    k = s(3.87, 5.41, t)
    direct = s(3.66, 5.02, t)
    a = 1.0 - direct
    scale = 1.0 - s(13.22, 16.64, t)
    q.uniforms.update(
        city=k * (1 - s(18.13, 18.783, t)),
        alarm=0.011 + 0.049 * bang(t, 5.1, 0.84),
        night=0.70 * (1.0 - k),
    )
    if k > 0.00001 and t < 18.783:
        q.layers.append("coil")
    # One turn of the machine writes an e. The last stroke is the same live switch.
    lock = s(12.15, 13.98, t)
    span_x = lerp(1.0, 0.674, lock)
    w = local(q, vec(0, -5.2 + 6.23 * lock, 3.1), I)
    if t < 6.72:
        from memory import busbar

        busbar(w, t)
    phase = t * 2.24
    sep = 3.87 * s(0.21, 2.18, t)
    amp = 1.27 * s(0.0, 1.73, t) * a
    p = 10.7 + 2.2 * s(0.0, 1.61, t)
    lead = -sep + 8.67 * s(3.62, 8.52, t) + 7.32 * s(8.11, 12.44, t)
    end = sep + 10.61 * s(4.38, 8.52, t) + 2.53 * s(8.11, 12.44, t)

    def height(x):
        return amp * np.sin(x * 1.49 - phase)

    lead = lerp(lead, -18.27, s(13.51, 14.51, t))
    end = lerp(end, 18.61, lock) + 0.21 * sin(3 * t) * lock
    pin = vec(lead, height(lead), 0.27)
    ball = vec(end, height(end), 0.316)
    if t < 5.54:
        span = np.linspace(-p, p, 381)
        g = win(t, -0.309, 5.54, 0.81, 0.71)
        for j in range(-6, 7):
            z = span * 1.49 - phase + j * 0.056
            ys = amp * np.sin(z) + 0.036 * j * (1.0 + 0.77 * np.cos(z)) * a * s(0.0, 0.94, t)
            line = grid(span, ys, -0.076 * abs(j))
            chain(
                w,
                line,
                (0.056 if j == 0 else 0.013) * g,
                0.011,
                W if j >= 0 else R,
                0.67 if j == 0 else 0.383,
            )
            if j % 2 == 0:
                w.beads(line[::3], CREAM if not j else R, 0.079, g * 0.61)
        # The operator chooses the current. Text belongs to the physical switch.
        sw1 = local(w, vec(-3.04, 2.19, 0.069))
        alpha = win(t, 0.46, 5.21, 0.7, 0.72)
        if alpha > 0.001:
            sw1.bar([-2.1, -0.337, 0], [1.47, -0.337, 0], 0.042, 0.032, R, 0.74)
            sw1.box([lerp(-1.21, 0.67, direct), 0.04, 0], [1.697 * alpha, 0.781, 0.044], R, 0.58)
            for j0, ch in enumerate(("AC", "DC")):
                label(
                    sw1,
                    ch,
                    vec(-1.21 + 1.88 * j0, 0.04, 0.081),
                    0.437,
                    lerp(V(CHAR), V(W), abs(direct - j0)),
                    font="bold",
                    alpha=alpha,
                )
            w.add(sw1)
        pt = lerp(
            ball, sw1.p - w.p + vec(-1.18 + 1.92 * s(2.27, 3.91, t), 0.04, 0.112), s(-0.26, 1.34, t)
        )
        q.mouse_at(
            w.p + pt, win(t, -0.26, 4.81, 0.53, 0.44), 0.95, off=(13, 6), click=bang(t, 3.8, 0.259)
        )
    if k > 0.002:
        reach = 30.0 * span_x
        rail(w, [-reach, 0, 0.0], [reach, 0.0, 0.0], 0.46 * k, R, 0.56, True)
        for j in range(8):
            direction = 1 if j % 2 else -1
            yy = direction * (0.33 + 0.393 * (j // 2))
            x = -27.0 + (t * 18.43 + j * 6.38) % 54.0
            l = 3.31 if j % 3 else 6.11
            x, l = x * span_x, l * span_x
            w.box([x, yy, 0.082], [l, 0.033, 0.022], W, 1.47 * k)
            knot(w, vec(x + 0.5 * l, yy, 0.131), W, 0.156, 2.21 * k)
    scale = 1.0 - s(14.86, 17.96, t)
    red(w, pin, 0.367 - 0.14 * k)
    white(
        w,
        ball,
        (0.534 - 0.157 * k + 0.44 * s(8.36, 12.73, t)) * scale,
        ry(-0.79 * win(t, 4.04, 9.2, 0.74, 1.21)),
    )
    # Small numerals are cast into the unoccupied annulus between the races.
    if 13.44 < t < 17.15:
        reveal = s(13.45, 14.84, t)
        for j, digit in enumerate("2.71828182845904523536"):
            a = 2.954 - 0.0412 * j - 0.032 * (t - 14.81)
            alpha = s(j, j + 1.2, reveal * 22.4) * (1 - s(16.12, 17.15, t))
            if digit == ".":
                q.box(pol(27.134, a, -5.77), [0.249 * alpha, 0.249 * alpha, 0.09], W, 0.51, rz(a))
            else:
                label(
                    q,
                    digit,
                    pol(27.586, a, -5.77),
                    1.132,
                    CREAM,
                    a - pi / 2,
                    "tech",
                    width=0.686,
                    alpha=alpha,
                    light=0.53,
                )
    if t > 16.0:
        if t < 16.51:
            q.add(w)
        return
    q.add(w)
    if 4.0 < t < 13.52:
        v = s(4.0, 7.82, t) * (1 - s(11.97, 13.52, t))
        tx = np.linspace(0.0, T * 5.03, 1441)
        r = 26.0 * 1.38 * np.exp(-tx / (2.0 * T))
        pts = radial(tx - 0.64) * r[:, None] + grid(0, 0, -1.92 - tx * 1.01)
        power = 0.22 + 1.16 * (0.5 + 0.5 * np.cos((tx + 0.21 * t) * 13.0)) ** 6
        q.beads(pts, P, r * 0.0057, power * v)
        # A pulse is passed down the bus and recirculated in successive turns.
        ix = np.linspace(0, 1, 541)
        x = 11.4 + t * 1.21 + 24.32 * ix
        for side in (-1, 1):
            al = (t - 4.1) * 5.07 + ix * 2.66 + side * 0.126
            rr = 26.21 * 1.18 * np.exp(-np.maximum(0, al) / (2.0 * T))
            p0 = radial(al - 0.64) * rr[:, None] + grid(0, 0, -1.0 - al)
            q.beads(p0, W if side > 0 else RED, 0.016 * rr * ix, power[:541] * v)
