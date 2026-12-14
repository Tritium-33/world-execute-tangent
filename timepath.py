"""One datum moves backwards to the root of the tree and enters the identity path."""

from syntax import *
from chronos import rewind

START = vec(0.0, -0.45, 0.0)
BLOCK = rz(0.222) @ ry(-0.183)
PITCH = 3.67


def history(q, u):
    if u >= 8:
        return residual(q, u - 8)
    if u < 2.80:
        from construct import current

        current(q, 16 + u)
    else:
        q.cam()
        q.t = 16 + u
    if u < 0.1:
        return
    # Draw the rising bypass in the distance just before the hand-off.
    # Join both centres and the local frame of the ring in world space.
    if u > 7.37:
        residual(q, u - 8.0)
    target = START + BLOCK @ vec(-1.5 * PITCH, 0.0, 0.28)
    rewind(q, u, target, BLOCK)


def residual(q, u):
    p = s(1.91, 7.84, u)
    q.cam(-1.86 + 3.0 * p, 1.0 + 1.6 * p, 13.0 - 1.77 * p, 0.0, 0.21, -0.83, 0.0, 42.0)
    g = local(q, START, BLOCK)
    width = PITCH
    # A residual path is the identity plus a nonlinear branch, summed at each post.
    for j in range(3):
        left = vec((j - 1.5) * width, 0.0, 0.06)
        right = left + X * width
        dir = 1.0 if j != 1 else -1.0
        v = s(-0.63 + j * 0.43, 0.86 + j * 0.43, u)
        if v < 0.001:
            continue
        g.bar(left, lerp(left, right, v), 0.072, 0.063, W, 0.49)
        t = np.linspace(0, 1.0, 96)
        shape = (
            np.stack((width * t, dir * (1 - np.cos(T * t)) * 0.92, -0.79 * np.sin(t * pi)), 1)
            + left
        )
        chain(g, shape[: max(2, int(v * 96))], 0.122, 0.091, RED, 0.57)
        gloss = win(u, 0.56 + 0.51 * j, 7.94, 0.77, 0.71)
        if gloss > 0.002:
            crest = left + vec(0.5 * width, dir * 2.31, 0.094)
            label(
                g,
                ("ATTENTION", "FFN", "ATTENTION")[j],
                crest,
                0.367,
                CREAM,
                font="narrow",
                width=(1.86 if j != 1 else 0.946),
                alpha=gloss,
            )
            rail(
                g,
                crest + vec(-0.923, -0.264, 0),
                crest + vec(-0.923 + 1.846 * gloss, -0.264, 0),
                0.026 * gloss,
                R,
                0.49,
                False,
            )
        for k in range(4):
            chain(
                g,
                shape[: max(2, int(v * 96))] - vec(0.0, 0.0, (k + 1) * 0.32),
                0.02,
                0.025,
                RED if k < 2 else STEEL,
                0.39,
            )
        for k in range(8, 94, 8):
            if k > v * 96:
                break
            g.bar(shape[k] - Z * 1.32, shape[k], 0.016, 0.015, W, 0.38)
        post = s(0.001, 0.114, v)
        rim(g, right, 0.22 * post, 0.03 * post, W, 0.47)
        for a in [X, Y]:
            g.bar(right - 0.11 * post * a, right + 0.11 * post * a, 0.021 * post, 0.024, RED, 0.82)
    if u < 0.0:
        q.add(g)
        return
    cp = 3 * s(0.26, 7.52, u)
    k = min(2, int(cp))
    alpha = cp - k
    pos = vec(width * (cp - 1.5), 0.0, 0.28)
    other = pos + vec(
        0, (1 if k != 1 else -1) * (1 - cos(T * alpha)) * 0.92, -0.79 * sin(pi * alpha)
    )
    white(g, pos, 0.331)
    red(g, other, 0.156)
    if cp > 0:
        g.bar([-5.50, 0, 0.135], pos - Z * 0.143, 0.025, 0.031, W, 1.47)
    # Successive residual blocks recede along the physical connection.
    tag = win(u, 0.18, 7.92, 0.69, 0.68)
    label(g, "x + F(x)", vec(-3.54, -1.86, 0.05), 0.469, CREAM, font="mark", alpha=tag)
    for j in range(1, 17):
        vis = s(2.65 + j * 0.129, 4.51 + j * 0.156, u)
        if vis < 0.002:
            continue
        depth = vis * j * 0.84
        t = np.linspace(0.0, 1.0, 154)
        y = 0.93 * (1.0 - np.cos(t * T * 3)) * np.where((t > 0.333) & (t < 0.667), -1, 1)
        r1 = grid(width * (3 * t - 1.5), y, -depth)
        chain(g, r1, 0.039 * vis, 0.03, R if j % 4 else CREAM, 0.45 / (1.0 + 0.37 * j))
        g.beads(r1[::4], R if j % 4 else CREAM, 0.076, 0.88 * vis)
        if j % 4 == 0:
            wires(g, r1[::5], r1[::5] + Z * (0.84 * vis), 0.013, 0.012, CR, 0.29)
    q.add(g)
    q.uniforms["alarm"] = 0.047 * p + 0.097 * bang(cp, 2, 0.116)
