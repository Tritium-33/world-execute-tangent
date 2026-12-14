"""The Transformer paper is the zero mark on a mechanical, counterclockwise dial."""

from syntax import *


# Public dates of selected papers. Each inscription lives on its own beam.
# At the 2017 stop the beam faces are reprinted with the title of the paper.
PUBLICATIONS = (
    (0.0, "2022"),
    (1.22, "2021"),
    (1.74, "2019"),
    (2.24, "2018"),
    (2.77, "2017"),
    (5.69, "2015"),
    (6.21, "1995"),
    (6.94, "1986"),
)


def unwind(q, m, u, radius):
    """Lay a common tangent from the receding e onto the counter's outer rim."""
    pull = win(u, 0.61, 2.68, 0.441, 0.724)
    if pull < 0.001:
        return
    # Intersect the two camera rays with the clock plane. The world-space
    # spool is hundreds of metres behind this face during the retreat.
    vp = proj(*q.camera)[[0, 1, 3]]
    face = vp @ np.vstack((np.column_stack((m.M[:, :2], m.p)), (0, 0, 1)))
    sample = vp @ V([[0, 0, -3.2, 1], [0, -28.0, -3.2, 1]]).T
    points = np.linalg.solve(face, sample)
    centers = (points[:2] / points[2]).T
    b = vec(*centers[0])
    rb = np.linalg.norm(centers[1] - centers[0])
    u0 = unit(b)
    axis = min(1.0, max(-1.0, (radius - rb) / np.linalg.norm(b)))
    n = axis * u0 + np.cross(u0, Z) * sqrt(1.0 - axis * axis)
    lo = atan2(n[1], n[0])
    p = n * radius
    z = b + rb * n
    # The belt has a red selvedge and small perforations. It straightens
    # into the ruled rail as the last turn slips away.
    rim(m, b, rb, 0.038 * pull, CR, 0.536, lo, lo + 2.83 * pull)
    rim(m, origin, radius, 0.039 * pull, RED, 0.5, lo - 1.453 * pull, lo)
    m.bar(p, z, 0.041 * pull, 0.021, RED, 0.59)
    m.bar(p + n * 0.145, z + n * 0.145, 0.018 * pull, 0.012, CREAM, 0.51)
    d = np.linalg.norm(p - z)
    i = np.arange(-4, 86)
    t = (i * 0.111 - (u * 3.78 % 0.444)) / max(0.01, d)
    ix = (t > 0) & (t < 1)
    pts = p + t[ix, None] * (z - p) + n * 0.052
    wires(
        m,
        pts,
        pts + (0.034 + 0.045 * (i[ix] % 4 == 0))[:, None] * n,
        0.024 * pull,
        0.014,
        CREAM,
        0.32,
    )


def escapement(q, g, u, origin_hold):
    # Short pause in the hand's motion while the year becomes the whole face.
    open_ = win(u, 0.22, 7.85, 0.84, 0.62)
    if open_ < 0.043:
        return
    old = s(5.61, 5.77, u)
    sweep = 1.79 * s(0.12, 3.28, u) + 0.09 * s(3.28, 5.23, u) + 1.16 * s(5.23, 7.93, u)
    phase = T * sweep - 0.79
    r = open_ * (1.89 - 0.40 * origin_hold)
    x = -4.36 - 0.94 * origin_hold - 0.46 * (1.0 - open_)
    y = 0.78 - 0.28 * origin_hold
    m = local(g, vec(x, y, -0.21), ry(-0.25 * (1 - open_)))
    unwind(q, m, u, r * 1.463)

    # Four rims are independently geared. Only the outer print is divided
    # into sixty minutes; the fine inner ring carries the teeth of the dial.
    for index, (d, rate, cut, stroke, tone) in enumerate(
        (
            (1.07, -0.41, 0.68, 0.023, CREAM),
            (1.18, 0.91, 0.31, 0.063, RED),
            (1.28, 0.126, 0.41, 0.016, STEEL),
            (1.79, 0.3, 0.31, 0.018, CR),
        )
    ):
        a = rate * phase + index * 2.33
        rim(m, -Z * (index + 1) * 0.08, r * d, stroke * open_, tone, 0.6, a, a + cut * T)
    ticks(
        m,
        -0.09 * Z,
        1.09 * r,
        0.039 * r,
        CREAM,
        0.42,
        rz(phase * 0.17),
        count=60,
        major=5,
        w=0.019 * open_,
    )
    ticks(
        m,
        -0.32 * Z,
        1.278 * r,
        0.017 * r,
        CR,
        0.27,
        rz(phase * 0.41),
        count=175,
        major=7,
        w=0.023 * open_,
    )
    # Paired reduction gears with a cream index at every third tooth.
    a = np.arange(72)
    t = a * (T / 72) + phase * 0.26
    duty = np.where(a % 18 < 13, 0.076, 0.009)
    pt = radial(t) * (1.355 * r) - 0.21 * Z
    wires(
        m,
        pt,
        pt + radial(t) * (r * duty)[:, None],
        0.027 * open_,
        0.057,
        np.where((a[:, None] % 3 == 0), V(CREAM), V(CR)),
        0.31,
    )
    rim(m, origin, r, 0.107 * open_, RED, 0.35)
    rim(m, 0.07 * Z, r * 0.963, 0.015 * open_, W, 0.63)
    circle(m, origin, r * 0.967, BLACK, 0.11)
    plate_tone = lerp(V(CR), V(CREAM), old)
    circle(m, 0.05 * Z, r * 0.928, lerp(plate_tone, V(COAL), origin_hold), 0.19)
    # Extend the hand beyond the clock, with only the tip above the face.
    a = pol(r * 1.07, phase, 0.14)
    b = pol(r * 1.95, phase, -0.8 * open_)
    m.bar(a, b, 0.039 * open_, 0.036, W, 0.69)
    poly(
        m,
        [
            pol(r * 0.90, phase, 0.125),
            pol(1.21 * r, phase + 0.077, 0.16),
            pol(1.21 * r, phase - 0.077, 0.16),
        ],
        W,
        0.47,
    )
    rim(m, b, r * 0.061, 0.021 * open_, W, 0.57, n=28)
    small = s(0.03, 0.93, origin_hold)
    flip = 1 - bang(u, 5.687, 0.094)
    label(
        m,
        "BC" if old > 0.5 else "AD",
        vec(0, (0.157 + small * 0.461) * r, 0.19),
        r * (0.879 - small * 0.671),
        lerp(V(BLACK), V(CREAM), s(0.53, 0.96, small)),
        font="narrow",
        alpha=s(0.16, 0.63, open_) * flip,
    )
    year = next(value for at, value in reversed(PUBLICATIONS) if u + 1e-9 >= at)
    h = r * (0.269 + 0.416 * origin_hold)
    label(
        m,
        year,
        vec(0, -0.514 * r * (1 - origin_hold), 0.22),
        h,
        lerp(V(WHITE), V(CR), s(0.0, 0.38, old)),
        font="narrow",
        alpha=s(0.117, 0.718, open_),
    )
    if origin_hold > 0.001:
        for sign in (-1, 1):
            m.box(
                [0.0, sign * 0.433 * r, 0.143],
                [r * s(0.77, 1.0, origin_hold) * 1.24, 0.027, 0.016],
                R,
                0.64,
            )
    g.add(m)


def cascade(g, u, close):
    # The three heads in each layer descend as offset printing formes.
    # The height and lamp on every pin use the captured attention tensor.
    pulse = win(u, 0.85, 5.99, 0.86, 0.56)
    if pulse < 0.001:
        return
    i, j = np.tril_indices(20)
    for k in range(5, -1, -1):
        v = pulse * (1 - close if k else 1.0)
        if v < 0.003:
            continue
        theta = 0.614 + 0.074 * k - 0.128 * u
        fold = 1 - close
        rot = ry(fold * (0.54 - 0.116 * k + 0.1 * u)) @ rx(-fold * theta)
        loc = lerp(
            vec(2.27 + 1.62 * k, 0.99 - 0.58 * k, -4.08 - 1.07 * k),
            vec(5.49, 0.226, -0.31 - 0.59 * k),
            close,
        )
        loc[2] -= 5.67 * (1 - pulse) + 1.4 * bang(u, 2.42, 0.29)
        loc[0] += 11.72 * (1 - s(0.83, 1.786, u))
        step = lerp(0.256 + 0.033 * k, 0.17, close) * s(0.52, 1.1, u)
        deck = local(g, loc, rot)
        h = MAP[0, 1 - k // 3, k % 3][i, j] ** 0.41
        scan = np.exp(-0.71 * (i - 19 * (1 - s(2.97, 5.67, u))) ** 2)
        height = (0.095 + 1.43 * h + 0.26 * scan) * (1 - 0.914 * close)
        col = lerp(V(CR), V(RED), h[:, None])
        col = lerp(col, V(W), sw(0.365, 0.875, h)[:, None])
        col *= (v * (0.149 + 1.04 * h + 0.648 * scan * close))[:, None] * (0.267 + 0.733 * close)
        pts = grid((j - 9.5) * step, (9.5 - i) * step, height * 0.5)
        draw_pins(deck, pts, step * 0.861, step * 0.861, height, col, 0.663)
        if fold > 0.001:
            draw_pins(
                deck,
                pts + 0.5 * height[:, None] * Z,
                step * 0.739,
                step * 0.146 * fold,
                0.014,
                col,
                1.06,
            )
        side = 10.38 * step
        for sign in (-1, 1):
            p = vec(-side, side * sign, -0.052)
            deck.bar(p, p + Y * sign * 0.132, 0.03 * v, 0.02, CREAM, 0.43)
            deck.bar(p, p + X * (side * 2.0 if sign < 0 else 0.31), 0.024 * v, 0.02, W, 0.5)
        deck.bar([-side, -side, 0], [-side, side, 0], 0.021 * v, 0.02, CREAM, 0.43)
        if not k and close > 0.02:
            # The blank half carries the name of the architecture along
            # the diagonal. The data below it are from this film's decoder.
            lattice(
                deck, Z * -0.14, I, step * 19, step * 19, 20, 20, 0.4 * close * pulse, CREAM, 0.018
            )
            chain(
                deck,
                [[side - 0.32, side, 0], [side, side, 0], [side, side - 0.32, 0]],
                0.018 * v,
                0.02,
                W,
            )
            lit = win(u, 2.95, 5.77, 0.43, 0.32)
            if lit > 0.001:
                label(
                    deck,
                    "TRANSFORMER",
                    vec(0.443, 0.443, 0.188),
                    0.274,
                    CREAM,
                    rot=-pi / 4,
                    font="bold",
                    width=2.87,
                    alpha=lit,
                )
                deck.bar([-0.909, 1.409, 0.09], [1.409, -0.909, 0.09], 0.022 * lit, 0.02, R, 0.72)
        g.add(deck)


def modern(g, u):
    # Side by side for 2018. These are dates, not a chain of ancestry.
    for j, (name, x, y, w, start, end) in enumerate(
        (
            ("FlashAttention", 0.67, 1.954, 4.74, 0.44, 1.41),
            ("RoPE", -0.27, 0.873, 1.94, 0.85, 1.93),
            ("T5", 2.111, 0.873, 1.13, 1.26, 2.45),
            ("BERT", 0.31, -0.197, 1.81, 1.69, 2.91),
            ("GPT", 2.68, -0.197, 1.48, 1.73, 2.92),
        )
    ):
        show = win(u, start, 2.66 + j * 0.032, 0.46, 0.402)
        if show < 0.001:
            continue
        on = (0.64, 1.22, 1.74, 2.24, 2.24)[j]
        active = win(u, on - 0.14, end - 0.057, 0.25, 0.25)
        ty = 1 - show
        m = local(
            g,
            vec(x + 0.81 * ty, y + ty * 0.31, 0.72 - ty * 1.23),
            (ry(-0.166 - 0.27 * ty) @ rx(-1.52 * ty)) * s(0, 0.31, show),
        )
        steel = lerp(V(CHAR), V(R), active)
        depth = 1.81 * show**3
        m.box([0, 0, -0.5 * depth], [w + 0.36, 0.792, depth], steel * show, 0.328)
        m.box([0, 0.397, -depth * 0.19], [w + 0.427, 0.022, depth * 0.4], V(W) * show, 0.36)
        m.box([0, -0.454, -depth * 0.5], [w + 0.36, 0.074, depth], V(RED) * show, 0.49)
        t = np.arange(21)
        a = grid(w * 0.5 + 0.185, 0.33, -depth * (0.063 + t * 0.043))
        wires(
            m, a, a - (0.11 + 0.20 * (t % 5 == 0))[:, None] * Y, 0.024, 0.016, V(CREAM) * show, 0.42
        )
        label(
            m,
            name,
            vec(0, 0, 0.012),
            0.518,
            W,
            font="bold",
            width=w,
            light=0.25 + active * 0.78,
            alpha=show,
        )
        g.add(m)


def proof(g, u):
    if u < 2.535 or u > 5.88:
        return
    # Engage the two folds a few frames apart, let them ease past one
    # another while the typeset block stays intact for more than one second.
    for j, (name, h, y, w) in enumerate(
        (("ATTENTION", 1.449, 1.142, 6.21), ("IS ALL YOU NEED", 0.853, -0.303, 6.116))
    ):
        amount = win(u, 2.535 + 0.054 * j, 5.88 - 0.065 * j, 0.469, 0.353)
        if amount < 0.002:
            continue
        sign = 1 if not j else -1
        cx = -0.039 + (u - 4.17) * (0.116 if not j else -0.078)
        base = vec(cx + 2.71 * (1 - amount), y + 0.12, 0.402 - 1.51 * (1 - amount))
        m = local(g, base, rx(sign * (1 - amount) * 1.62) * s(0, 0.186, amount))
        if not j:
            m.box([0.0, -0.069, -0.147], [6.64, 1.77, 0.186], SHADE, 0.14)
            m.box([0, 0, -0.048], [6.63, 1.739, 0.094], V(RED) * amount, 0.75, kind=5)
            m.box([0, 1.021, 0], [6.63, 0.032 * amount, 0.014], W, 0.27)
        else:
            m.box([0.0, 0.0, -0.075], [6.54, 1.053, 0.12], BLACK, 0.14)
            m.box([0, -0.606, 0], [6.5, 0.024 * amount, 0.016], RED, 0.55)
            m.box([-2.92, -0.666, 0], [0.66, 0.081 * amount, 0.014], W, 0.51)
        label(
            m,
            name,
            vec(0, 0, 0.016),
            h,
            BLACK if not j else W,
            font="narrow",
            width=w,
            light=0.965,
            alpha=amount,
        )
        g.add(m)


def networks(g, u):
    power = win(u, 5.62, 6.41, 0.237, 0.29)
    if power < 0.001:
        return
    # The shortcut from 2015 has the same section as the bypass in the
    # following shot. Let the weight matrix above it unfold into its units.
    m = local(g, vec(1.71, 0.26, -3.17 * (1 - power) - 0.13), ry(-0.282 + 0.33 * (u - 5.7)))
    last = None
    for j, n in enumerate((4, 7, 9, 7, 4)):
        y = np.linspace(-1.38, 1.38, n)
        pts = grid((j - 2) * 1.637, y * power, 0.08)
        if last is not None:
            a = np.repeat(last, n, axis=0)
            b = np.tile(pts, (len(last), 1))
            visibility = power * (0.34 + 0.604 * np.cos(np.arange(len(a)) * 7.113 + j) ** 4)
            wires(
                m,
                a,
                b,
                0.024 * visibility,
                0.014,
                V(R if j % 2 else CREAM) * visibility[:, None],
                0.44,
            )
        for pt in pts:
            rim(m, pt + 0.11 * Z, 0.128 * power, 0.063 * power, W, 0.42, n=20)
        last = pts
    t = np.linspace(0, pi, 91)
    chain(
        m,
        grid(-3.27 * np.cos(t), 1.38 + 0.894 * np.sin(t), -0.392 * np.sin(t)),
        0.098 * power,
        0.06,
        RED,
        0.62,
    )
    plate(m, vec(0, 2.284, 0.071), 0, "ResNet", h=0.441 * power, pad=0.76, base=R, ink=W)
    g.add(m)


def separator(g, u):
    power = win(u, 5.88, 7.73, 0.54, 0.73)
    if power < 0.001:
        return
    # A separating plane with two parallel margin lines. The four marked
    # points sit exactly on the margins, with all other points outside.
    m = local(
        g, vec(-0.016, 0.69, -0.275 - 1.122 * (1 - power)), rz(0.456) @ ry(0.33 * cos(u * 1.6))
    )
    y = np.linspace(-1.78, 1.78, 15)
    z = np.linspace(-1.94, 0.366, 10)
    p = grid(0, y * power, 0.342)
    a = grid(0, -1.78 * power, z)
    wires(m, p, p - Z * 2.282, 0.016 * power, 0.012, CR, 0.48)
    wires(m, a, a + Y * 3.56 * power, 0.025 * power, 0.023, R, 0.44)
    m.box([0, 0, 0.354], [0.083 * power, 3.79 * power, 0.069], R, 0.72)
    rng = np.random.default_rng(1995)
    for sign, c in ((-1, CREAM), (1, RED)):
        x = 0.382 * sign
        pp = grid(x, y * power, 0.342)
        wires(m, pp, pp - Y * 0.125 * power, 0.026 * power, 0.02, c, 0.57)
        d = rng.random((27, 3))
        xs = x + sign * (0.143 + 1.15 * d[:, 0])
        ys = (d[:, 1] - 0.5) * (3.41 - d[:, 0] * 1.09)
        cloud = grid(xs, ys * power, 0.32 - 1.16 * d[:, 2])
        draw_pins(m, cloud, 0.103 * power, 0.103 * power, 0.095, c, 0.65)
        for yy in (-0.853, 0.82):
            pt = vec(x, (yy + 0.31 * sign) * power, 0.37)
            rim(m, pt, 0.117 * power, 0.035 * power, c, 0.78, n=20)
            knot(m, pt, c, 0.156 * power, 0.96)
    plate(
        m,
        vec(0, 1.944 * power, 0.41),
        0,
        "SVM",
        h=0.487 * power,
        pad=0.76,
        base=lerp(V(R), V(SHADE), s(6.77, 7.17, u)),
        ink=W,
    )
    g.add(m)


def tree(g, u):
    power = win(u, 6.13, 7.94, 0.64, 0.52)
    if power < 0.001:
        return
    m = local(g, vec(4.193, 0.398, -0.238 - 4.0 * (1 - power)), ry((7.31 - u) * 0.64))
    # Branches open towards the corners. A single path remains incandescent.
    parent = grid(np.zeros(1), 1.422, 0)
    hot = 0
    for level in range(1, 4):
        n = 2**level
        reach = win(u, 6.15 + level * 0.104, 7.95 - level * 0.039, 0.41, 0.33)
        y = 1.422 - 0.903 * level
        child = grid((np.arange(n) + 0.5 - n * 0.5) * (4.81 / n), y, 0.097 * level)
        a = np.repeat(parent, 2, axis=0)
        tip = lerp(a, child, reach)
        hot = hot * 2 + (level % 2)
        active = np.arange(n) == hot
        shade = np.where(active[:, None], V(RED), V(W)) * power
        # The rear rails are tied to the actual forks; they close with them.
        for j in range(1, 5):
            rear = -Z * (j * 0.28)
            wires(m, a + rear, tip + rear, reach * 0.024, 0.018, shade * 0.21, 0.24)
        wires(m, tip, tip - Z * 1.25, reach * 0.019, 0.021, shade * 0.56, 0.28)
        wires(m, a, tip, reach * (0.065 + 0.071 * active), 0.044, shade, 0.546)
        widths = reach * (0.187 + 0.161 * active)
        draw_pins(m, tip + Z * 0.053, widths, widths, 0.067, shade, 0.66)
        rim(m, tip[hot] + Z * 0.094, 0.117 * reach, 0.025 * reach, CREAM, 0.42, n=24)
        parent = tip
    rim(m, vec(0, 1.422, 0.06), 0.157 * power, 0.068 * power, W, 0.66)
    m.bar([0, 1.422, 0], [0, 2.092, 0], 0.043 * power, 0.034, R, 0.58)
    plate(
        m,
        vec(0, 2.096, 0.08),
        0,
        "DECISION TREE",
        h=0.353 * power,
        w=3.51 * power,
        pad=0.85,
        base=lerp(V(SHADE), V(RED), s(6.6, 7.01, u)),
        ink=CREAM,
    )
    g.add(m)


def tangent(g, u, target, basis):
    appear = s(1.56, 2.386, u)
    if appear < 0.001:
        return
    x = 4.75 - 9.5 * (0.49 * s(2.278, 4.245, u) + 0.51 * s(4.245, 7.74, u))
    y = -2.022 * s(1.77, 2.79, u)
    z = 0.71
    catch = s(7.37, 8.0, u)
    pin = local(g, vec(x, y, z))
    pin.p = lerp(pin.p, target, catch)
    pin.M = lerp(pin.M, basis, catch)
    lift = (1 - catch) * (0.561 + 0.072 * bang(u, 4.17, 0.62))
    reach = win(u, 1.68, 7.971, 1.51, 0.73)
    if reach > 0.001:
        x0 = lerp(x, -7.1, reach)
        x1 = lerp(x, 8.91, reach)
        deck = local(g, vec(0, y, z - 0.25))
        deck.box([(x0 + x1) * 0.5, 0, 0], [x1 - x0, 0.046 * reach, 0.053], STEEL, 0.58)
        deck.box([(x + x1) * 0.5, 0.014, 0.052], [x1 - x, 0.165 * reach, 0.052], RED, 0.66)
        deck.bar([x0, 0.097, 0.08], [x1, 0.097, 0.08], 0.018 * reach, 0.016, W, 0.78)
        ix = np.arange(-68, 86)
        points = grid(ix * 0.103, -0.169, -0.031)
        cut = (points[:, 0] > x0) & (points[:, 0] < x1)
        h = 0.08 + 0.081 * (ix % 5 == 0) + 0.116 * (ix % 10 == 0)
        wires(
            deck,
            points[cut],
            points[cut] - h[cut, None] * Y,
            0.018 * reach,
            0.013,
            np.where((ix[cut, None] * 0.103 < x), V(STEEL), V(CREAM)),
            0.49,
        )
        g.add(deck)
    white(pin, Y * lift, 0.331 * appear)
    red(pin, origin, (0.197 - 0.041 * catch) * appear)
    g.add(pin)


def rewind(q, u, target, basis):
    zero = win(u, 2.445, 5.97, 0.65, 0.63)
    tilt, yaw = glide(
        u,
        [
            (0, 0.234, -0.15),
            (1.72, 0.21, 0.11),
            (2.76, 0.189, -0.114),
            (3.85, 0.247, -0.042),
            (5.37, 0.302, 0.046),
            (6.33, 0.187, -0.107),
            (7.16, 0.148, 0.091),
            (7.96, 0.227, 0),
        ],
    )
    q.uniforms["alarm"] = (
        0.012 * s(7.99, 7.38, u) + 0.071 * bang(u, 3.098, 0.21) + 0.082 * bang(u, 5.684, 0.181)
    )
    g = local(plane(q, 7.59), origin, rz(tilt) @ ry(yaw))
    cascade(g, u, s(1.83, 3.21, u))
    modern(g, u)
    escapement(q, g, u, zero)
    proof(g, u)
    networks(g, u)
    separator(g, u)
    tree(g, u)
    tangent(g, u, target, basis)
    q.add(g)
