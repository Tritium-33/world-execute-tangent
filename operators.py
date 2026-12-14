"""Twelve computational engravings on the two sides of the tangent.

These live in the camera frustum, with a common baseline set by the physical
rail. The sky in the middle belongs to the inscribed solids. Each observation
is complete at the first exposure. The light alone travels through the data.
"""

from syntax import *
from experiment import DATA as D

PAPER = V([1.0, 0.833, 0.64])
INK = V([1.13, 0.025, 0.005])
SLOTS = np.arange(8)
KEYS = np.arange(20)
TOKENS = np.arange(5)


def stamp(g, x, y, word, col, size=0.179, anchor=-1, angle=0.0):
    label(g, word, vec(x, y, 0.168), size, col, rot=angle, font="tech", light=0.73, align=anchor)


def rule(g, a, b, col, size=0.014):
    g.bar(vec(*a), vec(*b), size, 0.018, col, 0.7, 5)


def mark(g, point, token, size, col):
    if 1 <= token <= 5:
        glyph(g, point, token, size, col, 0.67)
    else:
        label(
            g,
            ("^", "S", "L")[{0: 0, 6: 1, 7: 2}[token]],
            point,
            size * 0.79,
            col,
            font="tech",
            light=0.8,
        )


def notes(g, symbols, x, y, size, col, loud=-1):
    for j, (k, xj) in enumerate(zip(symbols, x)):
        mark(g, vec(xj, y, 0.125), k, size, col if j != loud else PAPER * 0.62)


def high(t):
    return np.exp(-np.square(t))


def loss(l, r, u, red, iv):
    # Each of the 390 steps remains a separate sample, also in the print.
    a = D["loss"]
    x = np.linspace(-1.62, 1.62, len(a))
    y = -1.11 + 2.21 * a / a.max()
    line = grid(x, y, 0.04)
    j = np.arange(0, len(x), 3)
    wires(
        l,
        grid(x[j], -1.11, 0),
        line[j],
        0.016,
        0.019,
        red * (0.43 + 0.44 * high(x[j, None] - 3.1 * (u - 0.5))),
        0.54,
    )
    chain(l, line, 0.021, 0.019, iv * 0.76, 0.79)
    rule(l, (-1.64, -1.11), (1.64, -1.11), red, 0.024)
    stamp(l, -1.61, 1.46, "PRETRAIN", iv, 0.231)
    stamp(l, 1.59, 0.77, "CE %.3f" % a[-1], iv * 0.9, 0.173, 1)
    # Five prompts and their actual next-symbol distributions, classes down.
    p = D["next"][14:19].T
    i, j = np.indices(p.shape)
    pos = grid((j - 2) * 0.562, 0.882 - i * 0.278, 0.07 * p)
    draw_pins(
        r, pos, 0.46, 0.203, 0.052 + 0.115 * p, red * (0.052 + 0.89 * np.sqrt(p[:, :, None])), 0.71
    )
    j = np.arange(5)
    i = p.argmax(0)
    draw_pins(r, pos[i, j] + Z * 0.148, 0.427 * p[i, j], 0.035, 0.026, iv, 0.84)
    notes(r, D["ids"][15:], (j - 2) * 0.562, 1.31, 0.255, iv)
    rule(r, (-1.43, 1.09), (1.43, 1.09), iv * 0.58)
    stamp(r, -1.39, -1.48, "p(x[t+1])", red, 0.212)


def imitation(l, r, u, red, iv):
    # Demonstrations use the same order and glyphs as the prologue.
    xs = (TOKENS - 2) * 0.58
    for i, row in enumerate(D["demo"]):
        y = 1.22 - 0.316 * i
        notes(
            l,
            row,
            xs,
            y,
            0.214 if i else 0.277,
            iv if not i else red * (0.41 + 0.21 * high(8 * u - i)),
        )
    rule(l, (-1.47, 1.048), (1.47, 1.048), iv * 0.46)
    stamp(l, -1.36, -1.48, "SFT", iv, 0.234)
    # Pale bars are the original target probabilities. Red is after SFT.
    p = D["sft"][:, 0]
    y = -1.23 + 2.17 * p
    rule(r, (-1.48, -1.23), (1.48, -1.23), red, 0.018)
    for j, (c, w) in enumerate(((iv, 0.053), (red, 0.21))):
        x = xs + (j - 0.5) * 0.325
        draw_pins(
            r, grid(x, (y[j] - 1.23) * 0.5, 0), w, y[j] + 1.23, 0.077, c * (0.58 + 0.21 * j), 0.65
        )
        draw_pins(r, grid(x, y[j], 0.083), w + 0.07, 0.038, 0.041, c, 0.77)
    notes(r, D["demo"][0], xs, -1.51, 0.203, iv, 2)
    stamp(r, -1.45, 1.37, "%.3f → %.3f" % tuple(p[:, 2]), iv, 0.164)
    rule(r, (0.16, y[1, 2] + 0.05), (0.16, 1.17), iv * 0.58)


def journey(a):
    return np.vstack([origin, np.cumsum(MOTION[a], axis=0)])


def preference(l, r, u, red, iv):
    # Common scale for the two endpoints and the two signed scores.
    pair = D["pair"]
    val = D["reward"]
    for i, v in enumerate(val):
        g = (l, r)[i]
        c = (red, iv)[i]
        o = (iv, red)[i]
        p = journey(pair[i]) * 0.25 + vec(-1.4, 0.23, 0.033)
        chain(g, p, 0.064, 0.056, c, 0.71)
        draw_pins(g, p, 0.097, 0.097, 0.07, o * 0.74, 0.76)
        rim(g, p[-1] + Z * 0.07, 0.17, 0.032, c, 0.84, n=48)
        rule(g, (-1.4, 0.23), (-1.4, -0.976), o * 0.4)
        rule(g, (-1.41, -0.976), (1.46, -0.976), c * 0.58)
        rule(g, (0, -1.112), (0, -0.83), iv, 0.031)
        rule(g, (0, -0.976, 0.06), (0.313 * v, -0.976, 0.06), c, 0.129)
        notes(g, pair[i], (TOKENS - 2) * 0.506, 1.39, 0.235, c)
        stamp(g, -1.4, -1.38, "REWARD  %+.3f" % v, o, 0.176)


def reinforce(l, r, u, red, iv):
    # Two different quantities with a shared zero. Both signs are measured.
    y = 1.114 - 0.315 * SLOTS
    for g, values, name in (
        (l, D["adv"], "ADVANTAGE"),
        (r, np.diff(D["rl"], axis=0)[0], "d log p"),
    ):
        x = 1.395 * values / max(abs(values))
        c = np.where((values > 0)[:, None], red, iv * 0.81)
        rule(g, (0, -1.353), (0, 1.326), iv * 0.68)
        draw_pins(g, grid(x * 0.5, y, 0.03), abs(x), 0.107, 0.061, c, 0.64)
        draw_pins(g, grid(x, y, 0.09), 0.033, 0.204, 0.037, c, 0.78)
        j = values.argmax()
        stamp(g, -1.49, 1.563, name, iv, 0.188)
        stamp(g, 1.48, -1.50, "%+.3f" % values[j], red, 0.169, 1)
        for k in SLOTS:
            # A tiny outline is kept on the side away from the bar.
            p = journey(D["group"][k]) * 0.078
            p[:, 0] -= p[:, 0].min() + np.ptp(p[:, 0]) / 2.0
            p[:, 1] -= (p[:, 1].max() + p[:, 1].min()) / 2
            p += vec(-np.sign(x[k]) * 1.028, y[k], 0.05)
            chain(g, p, 0.013, 0.018, c[k] * 0.58, 0.64, 5)


def embedding(l, r, u, red, iv):
    # Reading order follows the sloping baseline. The repeated pause retrieves
    # precisely the same vector in every row before positional encoding.
    n = 17
    ids = D["ids"]
    for i, k in enumerate(ids):
        x = (i % 5 - 2) * 0.581
        y = 0.66 - (i // 5) * 0.534
        mark(
            l, vec(x, y, 0.086), k, 0.316, (iv if k == ids[n] else red) * (0.95 if i == n else 0.58)
        )
    rule(l, (-1.50, -1.25), (1.44, -1.25), red * 0.74)
    rule(l, (-0.19, -1.25), (0.19, -1.25), iv, 0.073)
    stamp(l, -1.44, 1.42, "TOKENS", iv, 0.195)
    v = D["embed"]
    a, b = np.indices(v.shape)
    mag = abs(v) / np.max(abs(v))
    h = 0.061 + 0.173 * np.sqrt(mag)
    pos = grid((b - 11.5) * 0.129, (9.5 - a) * 0.129, h * 0.5)
    ink = (
        np.where((v > 0)[..., None], iv, red)
        * (0.054 + 0.716 * np.sqrt(mag) + 0.377 * (a == n))[..., None]
    )
    ink[a != n] *= 0.734
    draw_pins(r, pos, 0.111, 0.113, h, ink, 0.59)
    rule(r, (-1.69, -0.965), (-1.54, -0.965), iv, 0.045)
    stamp(r, 1.54, -1.56, "E[ids] %dx%d" % v.shape, iv, 0.182, 1)


def rotate(l, r, u, red, iv):
    # Position 19 is held for the full exposure. Faint lines point to the
    # input vectors, the red arms are the very same vectors after rotation.
    t = 19
    for i, f in enumerate(D["freq"]):
        center = vec((i % 2 - 0.5) * 1.509, (0.5 - i // 2) * 1.526)
        a, b = D["raw_q"][t, i], D["rope"][t, i]
        raw = np.arctan2(*a[::-1])
        angle = f * t
        scale = 0.553 / max(0.002, np.linalg.norm(a))
        rim(l, center, 0.58, 0.009, iv * 0.34, 0.57, n=68)
        l.bar(center, center + vec(*a) * scale, 0.017, 0.019, iv * 0.69, 0.69, 5)
        l.bar(center, center + vec(*b) * scale, 0.052, 0.029, red, 0.74)
        phi = np.linspace(0, angle, round(17 * angle) + 20)
        curve = center + radial(raw + phi) * (0.185 + 0.401 * phi[:, None] / angle)
        chain(l, curve, 0.021, 0.015, red * 0.68, 0.75, 5)
        draw_pins(l, curve[-1:] + 0.04 * Z, 0.079, 0.079, 0.03, iv, 0.83)
    stamp(l, -1.36, 1.626, "RoPE", iv, 0.228)
    # Twenty positions of four complex queries. Draw the real part against
    # position, with the imaginary part in depth. There are no generated sines.
    for j, values in enumerate(D["rope"].transpose(1, 0, 2)):
        x = (KEYS - 9.5) * 0.153
        y = (1.5 - j) * 0.692
        p = grid(x, y + values[:, 0] * 0.091, values[:, 1] * 0.086)
        rule(r, (-1.51, y, -0.226), (1.49, y, -0.226), iv * 0.24, 0.009)
        chain(r, p, 0.028, 0.019, red * 0.89, 0.7)
        draw_pins(
            r,
            p + 0.034 * Z,
            0.053,
            0.061,
            0.04,
            iv * (0.46 + 0.51 * high((KEYS[:, None] - 19 * u) / 3.1)),
            0.62,
        )
    stamp(r, 1.49, -1.56, "Q[19]   4 x 2", iv, 0.17, 1)


def attention(l, r, u, red, iv):
    h = 1
    a = D["attention"][h]
    i, j = np.tril_indices(20)
    w = a[i, j]
    p = grid((j - 9.5) * 0.1465, (9.5 - i) * 0.1465, 0.077 * np.sqrt(w))
    hits = (i == 19) & (j == 17)
    c = lerp(red, iv, sw(0.49, 0.82, w)[:, None]) * (0.069 + 0.789 * w**0.57)[:, None]
    c[hits] = iv * 1.22
    draw_pins(l, p, 0.133, 0.133, 0.047 + 0.134 * w, c, 0.75)
    rule(l, (-1.5, 1.466), (1.483, -1.51), red * 0.58)
    stamp(l, 1.41, 1.185, "CAUSAL", iv, 0.196, 1)
    stamp(l, 1.41, 0.83, "softmax", red, 0.174, 1)
    # The two sights meet at the position of the pause, K17.
    w = a[19]
    y = 1.39 - 0.145 * KEYS
    p = grid(-1.117 - 0.313 * (1 - y**2 / 2), y, 0.036)
    src = vec(1.12, -0.205, 0.1)
    wires(
        r,
        p,
        np.broadcast_to(src, p.shape),
        0.008 + 0.066 * w,
        0.016,
        np.where((KEYS == 17)[:, None], iv, red) * (0.25 + 0.74 * w[:, None] ** 0.31),
        0.69,
        5,
    )
    draw_pins(r, p, 0.073 + 0.11 * w**0.3, 0.091, 0.057, red * 0.92, 0.72)
    glyph(r, p[17] + 0.17 * Z, int(D["ids"][17]), 0.156, iv, 0.83)
    rim(r, src, 0.105, 0.047, iv, 0.81, n=36)
    stamp(r, 1.48, 1.14, "Q19 > K17", iv, 0.183, 1)
    stamp(r, 1.48, 0.713, "%.2f%%" % (100 * w[17]), red, 0.213, 1)


def experts(l, r, u, red, iv):
    # The gated pair alone runs its two FFNs. x is the router mass before
    # selection on the left and the signed hidden activation on the right.
    ix = D["dispatched"][19]
    weights = D["moe"][19]
    gates = D["router"][19]
    open_ = weights > 0
    p = grid(0.548 + 0.315 * np.cos((SLOTS - 3.5) * 0.47), (SLOTS - 3.5) * 0.387, 0)
    c = np.where(open_[:, None], iv, red * 0.48)
    src = vec(-1.27, 0.16, 0)
    wires(
        l,
        np.broadcast_to(src, p.shape),
        p,
        0.013 + 0.101 * weights,
        0.041,
        np.where(open_[:, None], red, iv * 0.18),
        0.71,
    )
    draw_pins(l, p, 0.088, 0.175, 0.09, c, 0.64)
    wires(l, p + 0.085 * X, p + X * (0.085 + gates[:, None] * 1.38), 0.079, 0.053, c, 0.73)
    rim(l, src, 0.105, 0.035, iv, 0.71, n=36)
    stamp(l, -1.39, 1.43, "MoE", iv, 0.222)
    stamp(l, -1.39, -1.38, "TOP 2 / 8", red, 0.177)
    dst = vec(1.146, 0, 0)
    for k, h in enumerate(D["active"][19]):
        y = (0.5 - k) * 1.46
        x = (np.arange(len(h)) - 5.5) * 0.153 - 0.53
        pts = grid(x, y, 0)
        wire = vec(0.449, y, 0)
        w = weights[ix[k]]
        wires(
            r,
            pts,
            pts + Y * h[:, None] * 0.396,
            0.084,
            0.062,
            np.where((h > 0)[:, None], red, iv * 0.79),
            0.71,
        )
        rule(r, (-1.44, y), (0.45, y), iv * 0.68)
        r.bar(wire, dst, 0.127 * w, 0.058, red, 0.71)
        stamp(r, -1.42, 1.47 if not k else -1.44, "E%d   %.2f%%" % (ix[k] + 1, w * 100), iv, 0.171)
    z = D["mixed"][19]
    # Five output logits are engraved as a signed comb at the junction.
    z = z / max(abs(z))
    wires(
        r,
        grid(1.146, (TOKENS - 2) * 0.123, 0.08),
        grid(1.146 + 0.362 * z, (TOKENS - 2) * 0.123, 0.08),
        0.069,
        0.026,
        iv,
        0.68,
    )
    rule(r, (1.146, -0.322), (1.146, 0.322), red, 0.051)


def temperature(l, r, u, red, iv):
    # Common raw logits and three distributions on identical axes.
    z = D["base_logits"]
    z = 1.45 * z / np.max(abs(z))
    x = (SLOTS - 3.5) * 0.377
    rule(l, (-1.62, 0), (1.62, 0), iv * 0.55)
    wires(
        l,
        grid(x, 0, 0),
        grid(x, z, 0),
        0.119,
        0.096,
        np.where((z > 0)[:, None], red, iv * 0.62),
        0.72,
    )
    draw_pins(l, grid(x, z, 0.084), 0.20, 0.027, 0.019, iv, 0.73)
    stamp(l, -1.52, 1.74, "LOGITS", iv, 0.191)
    stamp(r, 1.51, -1.828, "softmax(z/T)", iv, 0.176, 1)
    for j, (t, p) in enumerate(zip(D["temp"], D["soft"])):
        y = 0.583 - 1.06 * j
        x = (SLOTS - 3.5) * 0.26 + 0.44
        rule(r, (-0.626, y), (1.521, y), iv * 0.56)
        wires(r, grid(x, y, 0), grid(x, y + 1.66 * p, 0), 0.164, 0.082, red, 0.74)
        draw_pins(r, grid(x, y + 1.66 * p, 0.087), 0.148, 0.034, 0.019, iv, 0.72)
        stamp(r, -0.835, y + 0.213, "%g" % t, iv, 0.174, 1)


def nucleus(l, r, u, red, iv):
    # Left is cumulative probability with a p=0.90 cut. Right is the
    # *renormalized* distribution, including the exact draw from the RNG.
    i = D["sample"].item()
    m = D["nucleus"] > 0
    v = D["sorted"]
    cum = np.cumsum(v)
    x = (SLOTS - 3.5) * 0.389
    y0 = -1.231
    top = y0 + cum * 2.48
    wires(
        l,
        grid(x, top - v * 2.48, 0),
        grid(x, top, 0),
        0.25,
        0.073,
        np.where(m[:, None], red, iv * 0.33),
        0.72,
    )
    wires(
        l, grid(x - 0.178, top, 0.062), grid(x + 0.193, top, 0.062), 0.022, 0.027, iv * 0.73, 0.77
    )
    rule(l, (-1.59, y0), (1.61, y0), iv * 0.54)
    y0 += D["p"] * 2.48
    rule(l, (-1.593, y0, 0.076), (1.611, y0, 0.076), red, 0.023)
    stamp(l, -1.54, 1.573, "TOP-p %.2f" % D["p"], iv, 0.211)
    notes(l, D["rank"], x, -1.538, 0.229, red * 0.85, i)
    a0 = 0.77
    arc = a0 + T * np.r_[0, np.cumsum(D["nucleus"])]
    rim(r, origin, 1.12, 0.014, iv * 0.57, 0.63)
    for j in SLOTS[m]:
        a, b = arc[j : j + 2]
        c = iv if i == j else red * (1.0 - j * 0.248)
        rim(r, origin, 0.932, 0.19, c, 0.69, a + 0.014, b - 0.014)
        mark(r, pol(0.609, (a + b) * 0.5, 0.068), D["rank"][j], 0.274, c)
    angle = a0 + T * D["u"]
    r.bar(origin, pol(1.269, angle), 0.027, 0.026, iv, 0.85, 5)
    draw_pins(r, pol(1.13, angle, 0.057)[None], 0.088, 0.088, 0.029, iv, 0.82)
    stamp(r, 0.0, -1.477, "u = %.5f" % D["u"], iv, 0.172, 0)


def choose(l, r, u, red, iv):
    values = D["scores"]
    j = int(D["winner"])
    y = (3.5 - SLOTS) * 0.408
    paths = np.cumsum(MOTION[D["paths"]], axis=1)
    extent = np.max(abs(paths[:, :, 1]))
    for k, row in enumerate(paths):
        # Same temporal abscissae for the eight branches. The displacement
        # perpendicular to each branch is its true cumulative second coordinate.
        p = grid(np.linspace(-1.46, 1.48, 6), y[k] + np.r_[0, row[:, 1]] * 0.193 / extent, 0.03)
        c = iv if k == j else red * 0.66
        chain(l, p, 0.048 if k == j else 0.024, 0.021, c, 0.69, 5)
        for h, v in enumerate(p[1:]):
            mark(l, v + 0.054 * Z, D["paths"][k, h], 0.155, c)
    stamp(l, -1.49, 1.823, "BEST OF %d" % len(values), iv, 0.2)
    x = values * 0.331
    rule(r, (0, -1.642), (0, 1.652), iv * 0.53)
    wires(
        r,
        grid(0, y, 0),
        grid(x, y, 0),
        0.017 + 0.061 * (SLOTS == j),
        0.041,
        np.where((SLOTS == j)[:, None], iv, red * 0.68),
        0.68,
    )
    draw_pins(
        r, grid(x, y, 0.048), 0.09, 0.159, 0.057, np.where((SLOTS == j)[:, None], iv, red), 0.76
    )
    rim(r, vec(x[j], y[j], 0.074), 0.16, 0.035, iv, 0.76, n=42)
    stamp(r, 1.49, -1.858, "r  %+.3f" % values[j], iv, 0.207, 1)


def autoregression(l, r, u, red, iv):
    # Nine readbacks, each writing one symbol to the following prompt.
    w = D["feedback"]
    ids = D["auto"]
    i, j = np.indices(w.shape)
    n = len(ids)
    x = (j - 3.5) * 0.294 - 0.26
    y = ((n - 1) / 2 - i) * 0.316
    p = grid(x, y, 0.041 * w)
    draw_pins(
        l, p, 0.249, 0.241, 0.04 + 0.091 * w, red * (0.036 + 0.87 * w[:, :, None] ** 0.52), 0.67
    )
    for k, t in enumerate(ids):
        x0, y0, z0 = p[k, t]
        rule(l, (x0, y0, 0.143), (1.108, y0, 0.143), iv * 0.51)
        mark(l, vec(1.352, y0, 0.13), t, 0.216, iv)
    stamp(l, -1.417, 1.717, "ARGMAX", iv, 0.199)
    a = pi * 0.55 - np.arange(n) * T / (n + 0.618)
    pale = w.max(-1)
    p = radial(a)
    for k in range(n):
        c = iv * (0.62 + 0.38 * pale[k])
        b = a[k]
        rim(r, origin, 1.07, 0.063, red, 0.72, b - 0.269, b + 0.269)
        rim(r, origin, 1.215, 0.092, c, 0.72, b - 0.269, b - 0.269 + 0.538 * pale[k])
        mark(r, p[k] * 0.761, ids[k], 0.253, c)
    r.bar(p[0] * 1.057, p[0] * 1.421, 0.022, 0.027, iv, 0.74)
    d = np.linspace(a[-1] - 0.291, a[0] - T, 54)
    path = radial(d) * np.linspace(1.07, 1.413, len(d))[:, None]
    chain(r, path, 0.032, 0.018, iv, 0.69, 5)
    # A continuous return to the first column, without a tenth token.
    rim(r, path[-1], 0.041, 0.023, iv, 0.75, n=20)
    stamp(r, 0.0, -1.659, "x[t+1]", iv, 0.211, 0)


PLATES = (
    loss,
    imitation,
    preference,
    reinforce,
    embedding,
    rotate,
    attention,
    experts,
    temperature,
    nucleus,
    choose,
    autoregression,
)


def shutters(q, step, phase, dist):
    g = plane(q, dist * 0.431)
    slope = q.camera[2]
    # Screen-space projection of the original rail. Do not overwrite its
    # marks, the central torus, its blades or any contact of the polyhedra.
    base = -0.647 * 4.5 / (dist * np.tan(radians(q.camera[3]) * 0.5))
    progress = s(-0.92, 0.61, phase)

    def side(sign):
        offset = 2.047 + (0.208 if step >= 9 else 0.0)
        x = 5.75 * sign
        y = (base + x * sin(slope)) / cos(slope) - sign * offset
        origin1 = vec(x, max(-2.355 if step == 1 else -2.113, y), -0.206 + 0.121 * progress)
        return local(
            g,
            origin1,
            rz(slope)
            @ ry(sign * (0.177 - 0.118 * progress))
            * (0.884 if step == 1 else 0.929 if step < 5 else 0.96),
        )

    l, r = side(-1), side(1)
    gain = (0.68 + 0.28 * s(-0.89, 0.06, phase)) * (0.8 + 0.2 * s(1.0, 4.0, step))
    PLATES[step - 1](l, r, progress, INK * 0.667 * gain, PAPER * 0.552 * gain)
    g.add(l)
    g.add(r)
    q.add(g)
