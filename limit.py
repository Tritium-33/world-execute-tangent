"""Each exposure halves the separation. Re-use the same camera axis in the last act."""

from motion import *


def aperture(g, rx0, ry0, idx, op, weight=1.0, marked=True):
    if op < 0.003:
        return
    r = rx0
    h = ry0
    heavy = idx % 4 == 0
    sign = 1 if idx % 2 else -1
    face = V(CREAM if idx % 3 == 1 else RED)
    alt = V(RED if idx % 3 == 1 else W)
    thick = (0.035 if heavy else 0.0092) * r * weight
    for k in [-1, 1]:
        col = face if k == 1 else alt * 0.57
        g.box([0, k * h, 0], [2 * r, thick, 0.042 * r], col * op, 0.68)
        g.box(
            [0, k * (h - thick * 0.85), 0.017 * r], [2 * r, 0.0038 * r, 0.012 * r], alt * op, 0.54
        )
        g.box([r * k, 0, 0], [0.008 * r, h * 2, 0.028 * r], col * op, 0.53)
    w = 0.052 if idx % 3 else 0.081
    g.box(
        [sign * r * (1.0 - w * 0.5), 0, 0.008 * r],
        [r * w * weight, h * 2, r * 0.044],
        face * op,
        0.54,
    )
    if marked:
        n = np.arange(21)
        y = (n - 10) * h * 0.089
        edge = grid(sign * r * (0.96 - w), y, r * 0.047)
        end = edge - X * sign * r * (0.016 + 0.037 * (n % 4 == 2))[:, None]
        wires(g, edge, end, r * 0.0043, r * 0.004, W, 0.59 * op)
        g.box(
            [-sign * r * 0.984, h * 0.654, 0.053 * r],
            [0.046 * r, 0.36 * h, 0.016 * r],
            R,
            0.614 * op,
        )
        g.box(
            [-sign * r * 0.984, h * 0.574, 0.069 * r],
            [0.039 * r, 0.115 * h, 0.018 * r],
            W,
            0.84 * op,
        )


def advance(t):
    return 1.06 * s(0.0, 1.44, t) + 4.7 * s(0.3, 3.76, t) + 9.17 * s(2.79, 6.92, t)


def split(t):
    a = s(0.0, 1.54, t)
    d = lerp(2.18, 3.32, a)
    return d * 2.0 ** (-max(0, t - 3.88) * 2.47)


def converge(q, t):
    q.cam()
    entry = s(0.053, 1.37, t)
    hush = s(5.02, 7.28, t)
    ink = entry * (1.0 - hush)
    axis = lerp(atan2(AMP * OMEGA, 1), 0.186, s(0.11, 3.81, t)) - 0.29 * sin(t * 2.43) * ink
    shift = vec(2.47 * sin(t * 1.62 - 0.11) * ink, -1.07 * cos(t * 2.09) * ink, 0)
    rotation = rz(axis)
    g = local(q, shift, rotation)
    speed = advance(t)
    openness = s(0.03, 2.16, t)
    if ink > 0.001:
        for j in reversed(range(51)):
            f = j - speed
            r = 5.61 * 2.0 ** (-f / 3.0)
            if r > 24.1 or r < 0.062:
                continue
            vis = ink * s(0.062, 0.64, r) * (1.0 - s(14.0, 22.0, r))
            if vis < 0.002:
                continue
            # The frames occupy separate planes, with the nearer side advancing across the lens.
            z = -2.17 + f * (-0.215) - max(0.0, f) ** 1.5 * 0.218
            scale = (VIEW - z) / VIEW
            lean = 0.077 * sin(0.84 * t + f * 0.15) * ink
            turn = (f * (0.014 + 0.082 * sin(0.97 * t)) + 0.37 * sin(1.55 * t)) * ink
            pos = (shift * scale) + Z * z
            a = local(q, pos, rotation @ rz(turn) @ ry(lean) @ rx(-0.061 * ink))
            height = r * (0.104 + 0.644 * openness)
            aperture(
                a,
                r * scale,
                height * scale,
                j,
                vis * (0.74 if j % 4 == 0 else 0.37) * (0.66 if j % 3 == 1 else 1.0),
                marked=r > 1.26,
            )
            if r > 1.61 and j % 3 == 0:
                label(
                    a,
                    "2",
                    vec(-0.821 * r * scale, height * 0.814 * scale, 0.05 * scale),
                    0.077 * r * scale,
                    CREAM,
                    font="mark",
                    alpha=vis,
                )
                label(
                    a,
                    "−" + str(j // 3 + 1),
                    vec(-0.734 * r * scale, height * 0.87 * scale, 0.05 * scale),
                    0.042 * r * scale,
                    CREAM,
                    font="mark",
                    alpha=vis,
                )
            q.add(a)
        for i in range(4):
            ray = local(g, origin, rz(i * pi / 2))
            ray.bar([0, 0, -0.13], [15.3, 0, -0.13], 0.011 * ink, 0.011, W, 0.56)
            d = 10.0 * np.exp(-0.35 * ((np.arange(19) - speed) % 19))
            ray.beads(grid(d, 0, 0.052), CREAM, 0.08 + 0.009 * d, 0.91 * ink)
            g.add(ray)
    l = lerp(14.69, 9.17, s(0.025, 1.63, t))
    thick = lerp(0.608, 0.053, s(0.025, 1.65, t)) * (1 - s(5.9, 7.61, t))
    measure(g, l, thick, ticks_on=0.0, notch=False)
    d = split(t)
    if ink > 0.001:
        for k in [-1, 1]:
            b = d * k
            g.box([b, 0, 0.0], [0.016 * ink, 6.89 * ink, 0.016], W, 0.61)
            g.box([b, 0, 0.015], [0.089 * ink, 2.02 * ink, 0.022], CREAM, 0.16)
        v = win(t, 3.52, 6.67, 0.43, 0.77)
        if v > 0.0:
            for k in [0, 1]:
                rim(
                    g,
                    origin,
                    d + 0.66,
                    0.017 * v,
                    CREAM if k else R,
                    0.67,
                    pi * k - 1.35,
                    pi * k + 1.35,
                )
            label(g, "ε", vec(0, d + 1.0, 0.035), 0.364, W, font="mark", alpha=v)
    from memory import window

    window(g, t)
    merge = s(4.79, 6.88, t)
    p1 = vec(d, 0, 0.332)
    p2 = vec(-d * entry, 0, 0.258)
    white(g, p1, 0.289 + 0.245 * merge)
    red(g, p2, 0.228 + 0.143 * merge, outer=True)
    if t > 5.83:
        scale = s(5.86, 7.81, t)
        rim(g, origin, 0.57 + 1.17 * scale, 0.023 * sin(pi * scale), W, 0.394, n=123)
        knot(g, vec(0.012, 0, 0.724), W, 0.37, 2.1 * sin(pi * scale))
        if t < 7.74:
            q.mouse_at(
                shift + rotation @ p1,
                win(t, 5.87, 7.74, 0.49, 0.41),
                0.8,
                off=(23.0, -42.0),
                click=bang(t, 6.79),
            )
    q.add(g)
    q.uniforms.update(alarm=0.021 + 0.12 * ink, night=0.24 + 0.49 * merge)
