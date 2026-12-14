"""Click. Protection with one side left open. A model learns to follow the hand."""

from studio import *


from syntax import stroke


def signature(t):
    return stroke(t) * [0.486, 0.618, 1.0] + vec(-1.50, -0.26, 0.15)


def guard(q, u):
    light = s(0.44, 1.94, u)
    center = vec(-2.83, -0.55, 0.24)
    theta = 0.271 * s(0.25, 4.0, u)
    m = rz(theta)
    r0 = 0.63 + 0.16 * (1 - s(1, 3, u))
    hit = bang(u, 0.73, 0.23)
    a = s(5.65, 7.92, u)
    opening = s(5.61, 7.99, u)
    end = rz(0.22) @ (stroke(4 * s(-0.4, 6.2, 0)) + vec(-0.32, 0.43, 0.37))
    ring = lerp(center, end, a) + vec(1.63, 1.91, 0.26) * sin(pi * a)
    pan = s(5.21, 7.99, u)
    q.cam(
        *lerp(
            V(
                [
                    0.0,
                    0.0,
                    11.3 + 1.31 * s(2.24, 6.84, u),
                    -0.28 * s(1, 3.0, u),
                    0.0,
                    0.0,
                    0.0,
                    40.0,
                ]
            ),
            V([-1.68, 1.83, 12.78, -0.24, 0.0, 0.0, -2.6, 40.0]),
            pan,
        )
    )
    receiver = rz(0.22) @ vec(-7.58, -1.56, 0.11)
    gpos = lerp(center, receiver, opening)
    g = local(q, gpos, m * max(0.0001, 1.0 - s(5.71, 8.0, u)))
    g.box([-6.32, 0, -0.15], [10.99, 0.027, 0.021], W, 0.66)
    g.box([5.91, 0, -0.15], [10.13, 0.02, 0.018], S, 0.31)
    if not a:
        white(g, origin, r0 * (1 - 0.174 * hit), em=0.86)
    elif a > 0.08:
        rim(g, [0, 0, -0.04], 0.69, 0.017, CR, 0.38)
    # The grip separates from a sleeve once the live pin has arrived.
    if u > 0.61:
        ff = s(0.61, 2.70, u)
        rail(
            g,
            [-9, 0, -0.36],
            [-9 + 8.24 * ff, 0, -0.36],
            0.265,
            em=0.58,
            marks=ff > 0.65,
            rule=True,
        )
        red(q, g.p + g.M @ vec(-9 + 8.24 * ff, 0.0, -0.079), (0.187 + 0.033 * opening) * light)
        z = s(2.42, 4.51, u)
        if z > 0.001:
            rail(g, [0.79, 0, -0.46], [0.79 + 14 * z, 0, -0.46], 0.142, em=0.47, marks=False)
            knot(g, [0.79 + 14 * z, 0.04, -0.19], W, 0.33, 2.0)
    if u < 4.7:
        # A switch at the end of the line. Nothing verbal competes with the first click.
        p = s(1.86, 3.25, u) * (1.0 - s(3.77, 4.7, u))
        if p > 0.002:
            for n in range(12):
                h = (0.18 + 0.11 * (n % 3 == 1)) * (p**0.5)
                g.box(
                    [1.28 + 0.32 * n, 0.241, -0.059],
                    [0.179, h, 0.079],
                    W if n == round(11 * p) else R,
                    0.53,
                )
    if u > 2.68:
        progress = s(2.68, 5.57, u)
        end = 0.64 + T * 0.807 * progress
        rim(g, [0, 0, -0.15], 1.03, 0.102, RED, 0.78, 0.64, end)
        rim(g, [0, 0, -0.19], 1.15, 0.017, W, 0.48, 0.64, end - 0.19)
        ticks(
            g,
            vec(0.0, 0.0, -0.14),
            1.24,
            0.073,
            W,
            0.37 * progress,
            low=0.64,
            high=end,
            count=54,
            major=6,
        )
        if u > 4.66:
            end = 0.56 + T * 0.77 * s(4.77, 6.38, u)
            rim(g, vec(0, 0, -0.21), 2.30, 0.013, S, 0.57, 0.56, end)
            knot(g, pol(2.3, end, -0.19), R, 0.16, 1.74)
    q.add(g)
    if a > 0.0:
        white(q, ring, 0.63 - 0.24 * a)
    q.mouse_at(
        ring,
        s(-0.4, 0.29, u),
        1.0,
        lerp(vec(293, 123, 0), vec(-4, -9, 0), s(-0.35, 0.70, u))[:2],
        hit,
    )
    if 0.69 < u < 2.4:
        t = s(0.69, 2.4, u)
        rim(q, center, 1 + 1.64 * t, 0.035 * (1 - t), W, 0.59)
    q.uniforms["alarm"] = 0.022 * hit + 0.015 * a


def seed(q, b):
    from thought import gesture

    gesture(q, b - 8)


def learning(q, u):
    from thought import network

    network(q, u)


def portal(q, u):
    from thought import attention

    attention(q, u)


def spark(q, b):
    if b < 8:
        guard(q, b)
    elif b < 16:
        seed(q, b)
    elif b < 24:
        learning(q, b - 16)
    else:
        portal(q, b - 24)


def mobile(q, v, angle=0.24, center=origin, n=12, open_side=True, redmode=False):
    # A set of concentric cut-outs, hinged on a common vertical suspension wire.
    for j in range(n):
        u = j / (n - 1)
        z = angle - 0.045 * j + 0.06 * sin(u * T + v)
        angle0 = (0.044 + 0.363 * v) * u * pi
        ma = rz(z) @ ry(angle0) @ rx(0.19 * sin(u * 3.0 + v))
        g = local(q, center, ma)
        d = 2.18 + 0.43 * j
        tone = (
            (RED if j % 4 != 1 else CR) if redmode else [RED, CR, STEEL, RED, W, RED, SHADE][j % 7]
        )
        h = 0.118 + (0.067 if j in (0, 4, n - 1) else 0)
        for k in range(4):
            mk = rz(k * pi * 0.5)
            w = d * 2.0 - h
            if open_side and k == 1:
                w *= 0.35
            xx = -d + (w + h) * 0.5
            g.box(mk @ vec(xx, -d, 0), (w + h, h, 0.28), tone, 0.27 if j else 0.57, mk)
            g.box(
                mk @ vec(xx, -d + h * 0.44, 0.146),
                (w + h, 0.013, 0.018),
                W if j % 4 == 0 else R,
                0.62,
                mk,
            )
            if k == 0:
                scar(g, vec(d - 0.44, -d, 0.15), h, 0.0, 0.0)
                g.box([0, -d + 0.05, -0.24], [0.15, 0.32, 0.36], W, 0.44)
        for sign in [-1.0, 1.0]:
            g.bar([0, d * sign, 0.0], [0, (d + 0.48) * sign, 0.0], 0.05, 0.073, CREAM, 0.45)
        q.add(g)
    m = rz(z)
    for sign in [-1, 1]:
        q.bar(
            center + m @ vec(0, sign * 2.18, -0.15),
            center + m @ vec(0, sign * 17, -0.15),
            0.021,
            0.022,
            W,
            0.26,
        )


def masthead(q, b):
    """Twenty columns in depth. Only the register point can read the forme."""
    from thought import attention
    from syntax import MAP, draw_pins, grid

    close = s(0.0, 1.27, b)
    if close < 0.9998:
        attention(q, 8.0, close)
    # Inherit the lens, both contacts and the bearing of the previous printing line.
    arrive = s(0.24, 2.81, b)
    exit = s(5.29, 8.0, b)
    fan = s(5.83, 7.74, b)
    sweep = sin(pi * arrive)
    cam0 = vec(1.05, -0.12, 11.8)
    eye = lerp(lerp(cam0, Z * VIEW, arrive), vec(-3.74, -3.07, 16.51), exit)
    eye += vec(-4.8, -1.19, 0.55) * sweep
    aim = lerp(-0.3 * Z, origin, arrive) + exit * vec(0.07, -0.42, 0.1)
    q.cam(*eye, *aim, 4.2 * (1.0 - arrive) + 13 * exit, 40.0 + 9.0 * exit)
    angle = 0.13 + 0.151 * arrive + 0.015 * s(2.7, 5.42, b) - 0.035 * exit
    m = rz(angle)
    g = local(q, origin, m)
    line = s(0.16, 1.91, b)
    if fan < 0.999:
        rail(
            g,
            [-13.0, -0.914 * line, 0.35 - 1.1 * line],
            [13.0, -0.914 * line, 0.35 - 1.1 * line],
            (0.31 - 0.24 * line) * (1.0 - fan),
            RED,
            0.57,
            False,
        )
    # All 20 leaves are the last attention row, folded with their own depths.
    count = 20
    span = 12.34
    step = span / count
    ink = MAP[0, 1, 2, 19]
    stack = np.sqrt(ink / ink.max())
    for j in range(count):
        u = (j + 0.5) / count
        wet = s(0.6 + 0.55 * u, 2.23 + 0.53 * u, b)
        if wet < 0.001:
            continue
        side = 1 if j % 2 else -1
        lift = s(5.23 + u * 0.43, 7.24 + 0.51 * u, b)
        if lift > 0.995:
            continue
        x = (u - 0.5) * span
        h = stack[j]
        z = (4.33 * h - 1.63 + 1.06 * sin(5.7 * u)) * wet
        k = 1.0 - z / VIEW
        loc = vec(x * k, 0, z)
        rot = ry((1.0 - wet) * 1.54 * side) @ rx((1.0 - wet) * 0.78)
        rot = rz(0.09 * exit) @ ry(lift * (1.43 + 0.5 * (u - 0.5))) @ rot
        loc = lerp(loc, vec(0.79 * (u - 0.5), 0.53, -0.83 - x * 0.88), lift)
        p = local(g, loc, rot * k)
        rise = (0.75 + 0.25 * wet) * (1.0 - lift**2)
        ink_y = rise * (0.28 + 0.72 * wet)
        # The mark occupies the exposed paper between two massive red cantilevers.
        for sign in (-1, 1):
            index = j if sign > 0 else 19 - j
            flag = 2 <= index <= (7 if sign > 0 else 4)
            if flag:
                level = 0.8 + 4.98 * (1.0 - (index - 2) * 0.117) + 0.343 * h
                color = RED if index != 2 else CR
                em = 0.12 + 0.34 * h
            else:
                level = (0.135 + 1.7 * h**1.5) if index < 16 else 0.086
                color = STEEL if index in (1, 10, 11) else (SHADE if j % 4 else CHAR)
                em = 0.148
            thick = 0.26 + 1.0 * h
            face = level * rise * wet
            start = 0.89 * ink_y
            p.box(
                [0, sign * (start + 0.5 * face), -0.175 - 0.5 * thick],
                [step * (0.991 if flag else 0.94), face, thick],
                color,
                em,
            )
            p.box(
                [0, sign * (start + face), -0.158],
                [step * 0.961, 0.021 * rise, 0.061],
                W if index % 3 else RED,
                0.42,
            )
            if flag and index % 2 == 0:
                p.box([-0.279, sign * (start + 0.5 * face), -0.15], [0.017, face, 0.045], R, 0.65)
            # A narrow edge carries the very same causal coefficients that
            # were just seen in the lower triangle before the downbeat.
            if index < 13 and sign > 0:
                a = MAP[0, 1, 2, j:, j] ** 0.58
                y = 0.045 + 0.084 * np.arange(len(a))
                draw_pins(
                    p,
                    grid(0.215, sign * (start + y * rise), -0.142),
                    0.07 + 0.09 * a,
                    0.047 * rise,
                    0.03,
                    W if j % 3 else RED,
                    0.052 + 1.11 * a,
                )
        p.box([0, -0.762 * ink_y, -0.075], [step * 0.998, 0.068 * rise, 0.097], W, 0.575)
        p.box([0, 0.761 * ink_y, -0.075], [step * 0.998, 0.022 * rise, 0.091], STEEL, 0.231)
        if j in (0, 19):
            p.box([side * step * 0.91, 0, -0.085], [0.177, 1.626 * ink_y, 0.19], RED, 0.419)
        # Clip one shared type impression into the corresponding UV interval.
        # No screen-space title. All cuts must coincide through perspective.
        label(
            p,
            "world.execute(me);",
            [-x, 0.025, 0.0],
            1.185 * ink_y,
            W,
            font="book",
            width=span,
            light=0.89,
            alpha=wet * (1.0 - lift),
            start=j / count,
            reveal=(j + 1) / count,
        )
        g.add(p)
    # The strips turn edge-on around a common suspension. Leave the moving
    # sculpture and both contacts at the exact opening of the following shot.
    glint = s(6.07, 8.0, b)
    if glint > 0.001:
        body = local(q, -Z * (1.0 - glint) * 1.4, np.diag((glint, 1.0, glint)))
        mobile(body, 0.97, 0.26, vec(0, 0, -1), 9, True)
        q.add(body)
    tgt = vec(0, 0, 0.42) + pol(1.49, 0.34) + signature(0) * 0.14
    tgt2 = (
        vec(0, 0, 0.42)
        + pol(1.49, 0.34 - 0.63 * 0.134)
        + signature(-0.63 / 4.4) * 0.14
        - vec(0.42, 0.49, 0.24)
    )
    carry = s(0.125, 2.46, b)
    cx = -4.91 + 9.47 * s(1.27, 6.77, b)
    a = lerp(vec(-4.91, 0.54, 0.136), vec(cx, -1.22, 2.42), carry)
    r = lerp(vec(5.31, -0.03, 0.15), vec(5.35, -1.17, 2.43), carry)
    settle = s(5.69, 8.0, b)
    white(q, lerp(m @ a, tgt, settle), 0.412 - 0.18 * carry + 0.198 * settle)
    red(q, lerp(m @ r, tgt2, settle), 0.269 - 0.093 * carry + 0.064 * settle)
    if settle > 0.001:
        rail(
            q,
            lerp(tgt2 - Z * 0.24, vec(-10, -3.79, -0.1), settle),
            tgt2 - Z * 0.24,
            0.17,
            marks=True,
            em=0.48,
        )
    q.add(g)
    q.uniforms["alarm"] = lerp(0.125, 0.039, close) + 0.034 * knock(b, 2.0)


def overture(q, b):
    t = b / 24.0
    pos = glide(
        b,
        [
            [0, -3.74, -3.07, 16.51, 0.07, -0.42, 0.1, 13.0, 49.0],
            [2.724, -11.37, -0.41, 11.41, 0.3, 0.13, 0.0, -3.0, 49.0],
            [4.731, -11.69, 4.34, 6.38, 0.38, 0.41, 0.0, 5.0, 47.0],
            [7.06, -4.46, 5.0, 10.0, 0.32, 0.42, 0.7, 23.0, 54.0],
            [9.61, -0.32, 0.72, 10.48, 0.01, 0.54, 0.0, 9.0, 47.0],
            [12, 0.0, 0.0, VIEW, 0.0, 0.0, 0.0, 0.0, 40.0],
        ],
    )
    q.cam(*pos)
    # The first window fans open. Its successive cuts become a suspended sculpture.
    outward = s(10.63, 14.79, b)
    body = local(q, origin, I * (1.0 + 5.72 * outward**2))
    if outward < 0.996:
        mobile(
            body,
            (1.0 - s(7.1, 13.4, b)) * (0.97 - 0.32 * s(0, 9, b)),
            0.26 + 0.35 * sin(0.32 * b),
            vec(0, 0, -1),
            9,
            True,
        )
    q.add(body)
    for i in range(3):
        off = vec((i - 1) * 7.87, (i - 1) * 2.08, -7.0 - i * 1.1)
        ang = 0.31
        v = s(1.0 + i * 0.51, 3.0 + i * 1.7, b) * (1 - s(7.6, 11.6, b))
        if v > 0.05:
            m = rz(ang)
            back = local(q, off, m)
            back.box([0, 0, 0], [0.39 * v, 31, 1.32], CR if i != 0 else STEEL, 0.23)
            back.box([0.212, 0, 0.62], [0.027 * v, 31, 0.058], W, 0.38)
            q.add(back)

    # The first long, short, pause and reversal. Red first arrives late.
    def course(x):
        a = 0.34 + 0.134 * x
        w = 1.0 - s(12.0, 22.8, x)
        return vec(0, 0, 0.42) + pol((1.49 - 0.56 * t) * w, a) + signature(x / 4.4) * 0.14 * w

    c = course(b)
    c2 = course(b - 0.63) - vec(0.42, 0.49, 0.24) * (1.0 - t)
    if b >= 12.0:
        from duet import duet

        duet(q, b - 12.0, c, c2)
        return
    white(q, c, 0.43)
    red(q, c2, 0.24 * (1 - s(21.39, 23.54, b)))
    if b < 12:
        rail(
            q,
            lerp(vec(-10, -3.79, -0.1), c2 - Z * 0.24, s(9.33, 12.0, b)),
            c2 - Z * 0.24,
            0.17,
            marks=True,
            em=0.48,
        )
    q.uniforms["alarm"] = 0.039 + 0.033 * knock(b, 2.0)


def fanfare(q, b):
    if b < 8:
        masthead(q, b)
    else:
        overture(q, b - 8)
