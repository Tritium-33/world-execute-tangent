"""The shape of exp returns for the final decision. Its opening is now shut."""

from memory import *
from kepler import cast, ROR, CLARET, PALE


def seal(q):
    x = local(q, vec(0.0, -0.19, 6.01), I * 0.683)
    bridge = local(q, vec(0.0, -0.271, -5.37), I)
    radius = 8.27
    zero = 0.0
    up = T - 0.773
    v = 0.95
    e = V([1.516, 0.052, 0.004])
    rim(x, 0.071 * Z, radius - 0.351, 0.495, e, 0.61, low=zero, high=up, depth=0.307)
    rim(x, 0.367 * Z, radius - 0.621, 0.076, W, 1.27, low=zero, high=up, depth=0.231)
    rim(x, origin, radius, 0.396, ROR, 0.63, zero, up, depth=0.421)
    # A real triangular stamp seals the gap in the e. Cold seam, dark side.
    a, b = pol(radius + 0.31, up, 0.57), pol(radius + 0.31, T, 0.57)
    tip = pol(radius * 0.489, 0.5 * (up + T), 0.576)
    cast(
        x,
        [
            tip * 0.874 - 0.061 * Z,
            a + 0.19 * pol(1.0, up - 0.5 * pi) - 0.061 * Z,
            b + 0.19 * Y - 0.061 * Z,
        ],
        0.343,
        V([0.004, 0.001, 0.003]),
        0.04,
    )
    cast(x, [tip, a, b], 0.65, V([0.785, 0.012, 0.003]), 0.461)
    x.bar(a, tip, 0.182, 0.311, W, 0.974)
    x.bar(tip, b, 0.118, 0.237, ROR, 0.731)
    for i in range(3):
        x.bar(
            lerp(tip, b, 0.876 - 0.061 * i),
            lerp(tip, a, 0.876 - 0.061 * i),
            0.039,
            0.242,
            ROR,
            0.49,
        )
    x.bar(a, b, 0.087, 0.231, PALE, 0.583)
    rim(x, 0.215 * Z, radius - 0.167, 0.044, CREAM, 0.67, zero, up)
    ticks(
        x,
        origin,
        radius + 0.288,
        0.246,
        RED,
        0.508,
        count=180,
        major=6,
        low=zero,
        high=up,
        w=0.046,
    )
    rim(x, origin, radius + 0.822, 0.038, PALE, 0.38, zero, up)
    for j in range(3):
        theta = np.arange(180)
        p = theta * (up - zero) / 180.0 + zero
        i = (theta // 9) % 20
        w = np.sqrt(MAP[6, 1, j, 19, i])
        rr = radius - 0.533 - 0.34 * j
        x1 = radial(p)
        y1 = radial(p + pi / 2)
        z1 = np.broadcast_to(Z, y1.shape)
        mat = np.stack([y1, -x1, z1], 2)
        col = lerp(CLARET, ROR, (0.34 + 0.63 * w)[:, None])
        col[(theta + 11 * j) % 19 < 2] = PALE
        bars(
            x,
            x1 * rr + Z * 0.117 * j,
            grid(rr * 0.026, 0.29, 0.14 + 0.51 * w),
            mat,
            col,
            0.443 * v,
        )
    w = radius - 0.07
    bridge.box([0.0, 0.24, 0.283], [2 * w, 0.357, 0.62], ROR, 0.559)
    bridge.box([0.0, 0.4, 0.597], [2 * w, 0.039, 0.08], W, 0.67)
    # Terminals from the eclipse stand up like monumental type.
    i = np.arange(60)
    a = zero + (up - zero) * (i + 0.5) / 60.0
    positions = radial(a)
    acc = MAP[6, 1, i % 3, 19, i // 3] ** 0.31
    h = 0.072 + 2.66 * acc + 0.31 * (i % 3 == 0)
    u = positions * (radius + 0.862 + 0.5 * h)[:, None]
    axes = np.stack([radial(a + pi / 2), -positions, np.broadcast_to(Z, u.shape)], 2)
    bars(x, u, grid(0.387, h, 0.671), axes, lerp(CLARET, ROR, acc[:, None]), 0.53)
    bars(
        x,
        u + positions * h[:, None] * 0.52,
        grid(0.392, 0.087, 0.711),
        axes,
        lerp(ROR, PALE, sw(0.11, 0.43, acc[:, None])),
        0.61,
    )
    for j in (1, 2, 3):
        rim(x, -Z * j * 0.884, radius + 1.01 * j, 0.149, CLARET, 0.442, low=0.015, high=up)
    # The engraved rail from the first exposure becomes a monumental red stamp.
    for j in range(6):
        y = (j - 2.5) * 0.148 + 0.134
        bridge.box([0.0, y, 0.286], [radius * 1.986, 0.138, 0.622], RED, 0.477 + 0.144 * (j % 2))
    sweep = np.linspace(0.072, up - 0.157, 240)
    r1 = radial(sweep)
    r2 = radial(sweep + pi / 2)
    axes = np.stack([r2, -r1, np.broadcast_to(Z, r1.shape)], 2)
    i = np.arange(len(sweep))
    a = MAP[6, 1, i % 3, 19, i % 20] ** 0.25
    h = 0.136 + 1.39 * a
    bars(
        x,
        r1 * (radius + 0.82 + 0.5 * h[:, None]),
        grid(0.116, h, 0.393 + a),
        axes,
        lerp(CLARET, PALE, a[:, None]),
        0.586,
    )
    # The engraved numerals stay in a non-reflective channel.
    rim(
        x,
        0.772 * Z,
        radius + 1.096,
        0.623,
        V([0.007, 0.001, 0.002]),
        0.062,
        2.002,
        2.974,
        depth=0.167,
        n=91,
    )
    for j, digit in enumerate("2.71828182845904523536"):
        a = 2.916 - j * 0.0412
        if digit == ".":
            x.box(pol(radius + 0.99, a, 0.918), [0.1, 0.1, 0.21], W, 0.71, rz(a))
        else:
            label(
                x,
                digit,
                pol(radius + 1.14, a, 0.911),
                0.342,
                W,
                a - pi / 2,
                "tech",
                width=0.21,
                light=0.693,
            )
    q.add(x)
    q.add(bridge)
