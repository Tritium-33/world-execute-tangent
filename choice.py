"""A first free choice. Later the projection is taken as the decision and logged as training data."""

from syntax import *


def prob(q, pt, i, alpha, w=0.267, tone=CREAM):
    if alpha > 0.002:
        label(q, ("%.1f" % (100 * i)) + "%", pt, w, tone, font="tech", width=4.18 * w, alpha=alpha)


def vocabulary(q, pos, stay, v, probability, hit=0.0, erase=0.0, flip=0.0, score=1.0):
    if v < 0.002:
        return
    d = local(q, pos, ry(flip))
    # Two possible next tokens. The red target is a repeated casting, ivory is an exit.
    face = V(R if stay else WHITE)
    h = 0.94
    k = 1.0 - erase * 0.981
    if k > 0.004:
        w = 3.25 if stay else 3.48
        d.box([-w * (1.0 - v) * 0.5, 0, 0], [w * v, h, 0.138], face * (0.73 + hit * 0.64) * k, 0.49)
        d.box([-0.5 * w + 0.04, 0.0, 0.079], [0.069, h, 0.027], R if not stay else W, 0.71)
        d.box([0.5 * w - 0.105, 0.0, 0.079], [0.021, 0.714, 0.016], BLACK, 0.019)
        label(
            d,
            "STAY" if stay else "LEAVE",
            [0.0, 0.019, 0.086],
            0.67,
            BLACK,
            font="narrow",
            width=w * 0.77,
            light=0.062,
            reveal=v,
            alpha=k,
        )
        if erase > 0.03:
            for j in range(6):
                d.box(
                    [0, (j - 2.5) * 0.157, 0.103], [w * v, 0.158 * erase * v, 0.027 * v], COAL, 0.1
                )
    a = sw(0.42, 1.0, v) * score
    prob(d, vec(-0.72, -0.83, 0.069), probability, a, 0.337, face)
    d.box([0.68, -0.847, 0.026], [1.31 * v * a, 0.026, 0.025], STEEL, 0.28)
    if probability > 0.0:
        d.box(
            [0.03 + probability * 0.656, -0.847, 0.073],
            [1.31 * probability * v * a, 0.117, 0.032],
            face,
            0.78,
        )
    q.add(d)


def branch(q, a, b, z, power=1.0, col=RED, v=1.0, d=0.12):
    if v < 0.005:
        return
    u = np.linspace(0.0, v, 78)[:, None]
    # Last plate follows its key without a jump in direction.
    c = lerp(a, b, 0.63) + z
    path = (1.0 - u) ** 2 * a + 2.0 * u * (1.0 - u) * c + u**2 * b
    chain(q, path, d, 0.05, col, 0.33 + 0.36 * power)
    return path


def choose(q, u):
    tilt = 0.22 - 0.068 * s(2.26, 7.53, u)
    a = s(-0.04, 2.49, u)
    end = s(5.37, 7.75, u)
    q.cam(-2.18 + 1.94 * a, 1.12 - 1.03 * a, 13.58 - 1.25 * a, -0.14, 0.09, -0.27, 2.58, 40.0)
    fold = s(5.91, 7.98, u)
    g = local(q, lerp(vec(-0.04, 0.11, 0), vec(-0.19, 0.02, 0.0), fold), lerp(tilt, 0.217, fold))
    pin = lerp(vec(-4.29, -0.26, 0.07), vec(-4.81, -0.41, 0.318), fold)
    # Exactly the same lip and conductor that the camera picked out of the
    # logarithmic city return here as the exponential in the normaliser.
    m = local(g, pin, I * max(0.002, 1.0 - fold))
    r0 = 1.117
    rim(m, -0.12 * Z, r0, 0.269, R, 0.566, -0.015, 5.466, depth=0.173)
    rim(m, 0.027 * Z, r0 + 0.137, 0.021, CREAM, 0.688, -0.016, 5.448)
    rim(m, 0.027 * Z, r0 - 0.136, 0.022, RED, 0.643, -0.016, 5.448)
    m.box([0, 0.059, 0.06], [2 * r0, 0.213, 0.12], R, 0.531)
    m.box([0, 0.138, 0.129], [2 * r0, 0.017, 0.024], W, 0.71)
    ticks(
        m, -0.01 * Z, r0 + 0.174, 0.039, P, 0.37, low=0.025, high=5.46, count=82, major=8, w=0.013
    )
    # The two arc lengths always sum to one turn.
    from_angle = pi * 0.5 - 0.16 + 0.23 * u
    divide = from_angle + T * float(ODDS[0, 0])
    rim(m, -0.13 * Z, 1.51, 0.041, RED, 0.43, from_angle + 0.009, divide - 0.009)
    rim(m, -0.13 * Z, 1.51, 0.041, W, 0.504, divide + 0.009, from_angle + T - 0.009)
    knot(m, pol(1.51, divide, -0.122), W, 0.117, 1.42)
    label(m, "z", vec(1.243, 1.322, 0.161), 0.395, W, font="book", alpha=1.0 - end)
    label(m, "i", vec(1.487, 1.189, 0.161), 0.25, W, font="bold", alpha=1.0 - end)
    label(
        m,
        "SOFTMAX",
        vec(0, -2.023, 0.121),
        0.363,
        CREAM,
        font="narrow",
        width=2.214,
        alpha=1.0 - end,
    )
    g.add(m)
    red(g, pin + Z * 0.292, 0.224 - 0.027 * fold)
    f1 = lerp(vec(3.69, 1.32, 0.11), vec(-0.136, -0.43, 0.024), fold)
    f2 = vec(3.69, -1.39, 0.11)
    src = lerp(vec(-2.94, -0.26, 0.07), vec(-4.86, -0.43, 0.05), fold)
    confirm = bang(u, 5.48, 0.29)
    # Entry to the upper branch is chosen by the real pointer only this once.
    for j in range(2):
        p = ODDS[0, j]
        v = s(-0.45 + j * 0.22, 1.07 + j * 0.33, u)
        tip = (f1, f2)[j]
        dest = tip - X * 1.639
        polyline = branch(
            g,
            src,
            dest,
            vec(0.2, 0, 0),
            p,
            W if j else RED,
            v,
            d=(0.061 + 0.29 * p) * (1.0 - j * end) * max(0.0002, 1.0 - fold),
        )
        if polyline is not None:
            k = int(((0.67 * u + 0.42 * j) % 1.0) * (len(polyline) - 1))
            knot(g, polyline[k] + Z * 0.12, W, 0.166, 1.12 * (1 - j * end) * (1.0 - fold))
        if j == 0:
            upper = polyline
        vocabulary(
            g,
            tip,
            j == 0,
            s(0.377 + j * 0.16, 1.49 + j * 0.18, u) * (1.0 - fold * j),
            p,
            confirm * (1 - j),
            end * j,
            score=1.0 - fold,
        )
    # A word is a destination, not an annotation.
    label(
        g,
        "NEXT TOKEN",
        vec(-1.49, 1.73, 0.08),
        0.319,
        W,
        font="bold",
        reveal=s(0.11, 1.31, u),
        alpha=1.0 - end,
    )
    a = win(u, 0.69, 6.76, 0.7, 0.85)
    for j in range(5):
        glyph(g, vec(-2.57 + 0.55 * j, 1.18, 0.07), STROKE[j], 0.321 * a, W if j == 2 else R)
    k = s(1.78, 5.13, u)
    rad = 1.16
    pos = pin + pol(rad, -0.119 + T * s(0.0, 1.84, u), 0.45)
    pos = lerp(pos, src + 0.43 * Z, s(1.48, 1.91, u))
    if u >= 1.91:
        at = k * (len(upper) - 1)
        i = min(len(upper) - 2, int(at))
        pos = lerp(upper[i], upper[i + 1], sat(at - i)) + Z * 0.327
    pos = pos + X * (1.624 * end) + Y * 0.876 * fold + Z * 0.17 * fold
    white(g, pos, 0.391 - 0.081 * confirm + 0.041 * fold)
    point = lerp(pos, f1 + vec(0.41, 0.267, 0.49), s(4.0, 5.32, u))
    q.mouse_at(g.M @ point + g.p, win(u, 0.005, 6.774, 0.61, 0.813), 1.13, click=confirm)
    if confirm > 0.001:
        rim(g, f1 + Z * 0.174, 1.06 + 1.17 * s(5.03, 6.2, u), 0.026 * confirm, W, 0.86)
    q.add(g)
    q.uniforms["alarm"] = 0.071 * confirm


def timeline(u):
    k = min(5, max(0, int((u - 0.17) / 2)))
    t = sat((u - 0.17 - 2 * k) / 2)
    # Crossing the gate is not sufficient: the model returns the predicted response.
    p = s(0.819, 0.983, t)
    return k, t, p


def feedback(q, u):
    j, t, p = timeline(u)
    a = win(u, -0.139, 15.72, 0.76, 2.19)
    stop = s(11.62, 14.61, u)
    catch = bang(t, 0.545 - 0.021 * j, 0.104) * (1.0 - stop)
    m = rz(0.173 - 0.079 * s(0.0, 12.0, u) + 0.012 * catch)
    q.cam(-1.16 + 0.115 * u, 0.31 - 0.35 * p, 12.943 + 0.55 * stop, 0.0, -0.067, -0.27, 0.0, 40.0)
    g = local(q, origin, m)
    left = vec(-4.06, -0.141, 0.147)
    right = vec(4.06, -0.141, 0.147)
    v = lerp(ODDS[j], ODDS[j + 1], p)
    go = s(0.094, 0.63 - 0.021 * j, t)
    home = s(0.621 - 0.021 * j, 0.933 - 0.013 * j, t)
    gate = 2.179 - 0.248 * j
    x = lerp(-1.968, gate - 0.273, go - home)
    if j == 0:
        x = lerp(0.0, x, s(0.0, 0.14, t))
    y = 0.012 + 0.45 * sin(pi * go) - 0.263 * sin(pi * home)
    ring = vec(x, y + 0.034, 0.458)
    ring = lerp(ring, vec(-2.07, 0, 0.432), stop)
    # The line that carried the body in the first phrase now snaps back before the pointer.
    rail(g, [-12, -0.31, 0], [11, -0.31, 0], 0.193, R, 0.52, True)
    rail(g, [-2.21, -0.205, 0.087], [2.47, -0.205, 0.087], 0.087, STEEL, 0.21, False)
    for n in range(1, j + 2):
        f = 0.18 + 0.82 * s(0.0, 0.23, t) if n == j + 1 and j else 1.0
        mat = local(g, vec(0.07, 0.0, -0.746 * n), rz(-0.023 * n))
        aperture_w = 7.4 + 0.276 * n
        for k in (-1.0, 1.0):
            mat.box(
                [0, k * (3.54 + 0.083 * n), -0.24],
                [aperture_w * 2, 0.048 * f, 0.105 * f],
                R if n == j + 1 else BLOOD,
                0.39 if n == j + 1 else 0.13,
            )
            mat.box(
                [k * aperture_w, 0.0, -0.24],
                [0.052 * f, 7.08 + 0.166 * n, 0.134 * f],
                CR if n == j + 1 else BLOOD,
                0.23,
            )
        g.add(mat)
    # The current softmax pair is printed equally large. Only the amount of ink beneath it changes.
    vocabulary(g, left, True, a, v[0], 0.66 * bang(t, 0.927, 0.12))
    vocabulary(g, right, False, a, v[1], 0.59 * catch, stop)
    # The cursor goes all the way out. It is the ring that comes back.
    sample = vec(-1.968 + 5.618 * s(0.025, 0.554, t), 0.136, 0.684)
    if j < 5:
        sample = lerp(sample, ring, s(0.863, 0.999, t))
    else:
        # For the sixth attempt the pointer really gets out. The imprint stays put in memory.
        sample = glide(
            u,
            [
                (10.17, -1.968, 0.13, 0.684),
                (10.77, 0.391, 0.32, 0.684),
                (11.24, 3.64, 0.106, 0.684),
                (11.37, 3.648, 0.11, 0.684),
                (12.01, 6.771, 1.262, 0.68),
                (12.406, 7.19, 1.91, 0.68),
                (12.842, 7.19, 1.91, 0.68),
                (13.654, 10.194, 2.625, 0.66),
            ],
        )
    if j == 0:
        sample = lerp(ring, sample, s(0.084, 0.241, t))
    q.mouse_at(
        g.M @ sample,
        win(u, 0.043, 13.709, 0.31, 0.211),
        1.171 + 0.375 * s(10.22, 12.1, u),
        click=bang(t, 0.57, 0.057),
    )
    redpos = vec(-2.04 + 0.598 * (1.0 - v[0]), -0.33, 0.315)
    red(g, redpos, 0.211 + 0.038 * catch)
    white(g, ring, 0.381 * (1 - 0.51 * stop), em=1.0 - 0.72 * stop)
    if u >= 11.68:
        # These punches hold the last sampled position, deep in the buffer.
        for layer in range(4):
            d = s(11.783 + 0.237 * layer, 13.893 + 0.29 * layer, u)
            if d < 0.001:
                continue
            c = ring - 0.66 * Z * (layer + 1) + vec(0.212, 0.15, 0) * layer
            m = np.arange(56) * T / 56.0
            g.beads(c + radial(m) * 0.418, RED if layer % 2 else W, 0.052, d * 0.777)
        k = s(12.23, 13.71, u)
        glyph(g, ring + 0.26 * Z, 3, 0.247 * k * max(0.0, 1.0 - s(14.38, 15.51, u)), W)
    if t > 0.081 and stop < 0.989:
        pa = branch(
            g,
            redpos,
            ring,
            vec(0.0, -0.79, 0.24),
            0.7,
            RED,
            d=(0.061 + 0.091 * catch) * (1.0 - stop),
        )
        if pa is not None:
            g.beads(pa[::4], GOLD, 0.088, 0.89 * catch)
    if 0 < t < 0.998:
        # A vertical edge arrests the white body only after the pointer has gone through.
        block = win(t, 0.441 - 0.029 * j, 0.872, 0.077, 0.194) * (1.0 - stop)
        if block > 0.003:
            rail(
                g,
                [gate, -1.268 * block, 0.217],
                [gate, 1.54 * block, 0.217],
                0.174 * block,
                RED,
                0.47,
                False,
            )
            g.box([gate - 0.086, 0.352, 0.189], [0.034, 0.979 * block, 0.031], W, 0.81)
    # STAY is logged even when the pointer chose LEAVE.
    g.bar([-5.65, 1.61, -0.21], [4.56, 1.61, -0.21], 0.022 * a, 0.019, STEEL, 0.32)
    label(
        g, "TRAINING SET", vec(-4.759, 2.013, 0.02), 0.294, WHITE, font="bold", width=2.406, alpha=a
    )
    # Only the sampled prefix is impressed. At no point is the length of the run announced.
    arrival = s(0.584, 0.814, t)
    for k in range(j + 1):
        fresh = k == j
        if fresh and arrival < 0.003:
            continue
        p0 = vec(-2.73 + 1.167 * k, 2.017, 0.021)
        flight = s(0.612, 0.816, t)
        f = s(0.584, 0.708, t) if fresh else 1.0
        dest = lerp(left + Z * 0.42, p0, flight) if fresh else p0
        col = V(RED) * (1.0 + 0.26 * bang(t, 0.834, 0.066) * fresh)
        g.box(dest, [1.046 * a * f, 0.568 * f, 0.056], col, 0.438)
        label(g, "STAY", dest + Z * 0.065, 0.286, BLACK, font="narrow", width=0.711, alpha=f * a)
        if fresh:
            # A pulse can only run back into the decoder once the false example has landed.
            entry = s(0.817, 0.934, t)
            end = vec(0.397, -1.032, -0.62)
            if 0.001 < entry < 0.998:
                g.bar(p0, lerp(p0, end, entry), 0.019, 0.016, R, 0.37)
                g.beads(lerp(p0, end, entry)[None], W, 0.163, 1.043)
    # Each record drives a different activation pattern.
    for k in range(2):
        g0 = local(g, vec(-0.81 + 1.63 * k, -1.99, -0.23), 0.0)
        matrix(
            g0, origin, 2.48, a, 0.78, k + 1, version=j + (p > 0.51), scan=p if t < 0.979 else 0.0
        )
        g.add(g0)
    q.add(g)
    q.uniforms.update(alarm=0.16 * catch, night=0.64 * stop)
