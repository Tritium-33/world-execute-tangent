"""The pause. A single lookup, rotation and attention score recur in the machine."""

from motion import *


@lru_cache(None)
def correlation(version=0, block=0, qid=19):
    # Complex multiplication here is two real operations on each of four axis pairs.
    a = PROJECTIONS[version, block]
    raw = a[..., ::2].astype(float) + 1j * a[..., 1::2]
    rotated = raw[:, :2] * np.exp(1j * np.arange(20)[:, None, None, None] * FREQ)
    pair = (rotated[qid, 0] * rotated[:, 1].conj()) / sqrt(8.0)
    score = pair.real.sum(-1)
    logits = score.copy()
    logits[qid + 1 :] = -np.inf
    weights = np.exp(logits - logits.max(0))
    weights /= weights.sum(0)
    if not np.allclose(weights.T, MAP[version, block, :, qid], rtol=0.0001, atol=0.000005):
        raise ValueError("Unregistered attention")
    return raw, rotated, pair, weights


def typecase(q, pos, i, h, c=W, light=0.76):
    if h <= 0.001:
        return
    if i < 6:
        glyph(q, pos, i, h, c, light)
    else:
        label(q, ("S", "L")[i - 6], pos, h * 0.76, c, font="bold", light=light)


def read(q, b, x):
    scale = win(b, 3.53, 8.13, 0.9, 0.74)
    if scale < 0.001:
        return
    # A cast of the 24 real lookup coordinates. A positive height grows to the
    # red side of the common axis. The inverse set descends in ivory.
    j = np.arange(24)
    y = HIDDEN[0, 0, 17].astype(float)
    xx = (j - 11.5) * 0.288
    exposure = sw(-0.31, 0.45, x - xx) * scale
    height = y * (0.083 * scale + 0.426 * exposure)
    path = grid(xx, np.sign(y) * 0.11, 0.142)
    end = path + grid(0, height, 0)
    shade = np.where((y > 0)[:, None], V(RED), V(W))
    wires(
        q,
        path,
        end,
        (0.062 + 0.104 * exposure) * scale,
        0.071 * scale,
        shade,
        0.096 + 0.59 * exposure,
    )
    draw_pins(q, end + Z * 0.054, 0.206 * scale, 0.03 * scale, 0.015, shade, 0.45 + 0.41 * exposure)
    ticks = np.arange(25)
    x0 = grid((ticks - 12) * 0.288, -0.077, 0.16)
    wires(q, x0, x0 - grid(0, 0.044 + 0.074 * (ticks % 8 == 0), 0), 0.012 * scale, 0.018, W, 0.48)
    q0 = q
    q = local(q, vec(0.04, 0.041, 0.942), I * 0.838)
    key(q, vec(-1.57, 1.119, 0.149), 3, 0.59 * scale, W, CHAR)
    label(
        q,
        "EMBEDDING",
        vec(-0.16, 1.121, 0.15),
        0.387,
        CREAM,
        font="narrow",
        width=1.87,
        alpha=scale,
        reveal=scale,
    )
    label(q, "24", vec(1.396, 1.121, 0.15), 0.394, RED, font="bold", alpha=scale)
    q.box([0.972, 1.119, 0.128], [0.021 * scale, 0.397 * scale, 0.023], W, 0.49)
    q.bar([-1.89, 0.731, 0.152], [1.72, 0.731, 0.152], 0.021 * scale, 0.018, R, 0.73)
    q0.add(q)
    # Two keys to the rotor are already stamped into the two ends of the lead.
    if b > 6.43:
        v = win(b, 6.43, 8.62, 0.63, 0.79)
        for sign, glyphid, index in [(-1.0, 3, "K"), (1.0, 5, "Q")]:
            label(q, index, vec(3.34 * sign, -0.78, 0.21), 0.34, W, font="bold", alpha=v)


def rotary_pair(d, b, band, r, gr):
    # Phase angles are evaluated from Q[19] and K[17], head 1 of block 0.
    raw, rot, pair, w = correlation()
    k = s(8.61, 12.72, b)
    for j, idx in enumerate([19, 17]):
        val = raw[idx, j, 1, band] * np.exp(1j * idx * FREQ[band] * k)
        theta = atan2(val.imag, val.real)
        tint = RED if j == 0 else W
        arm = pol(0.67 * r, theta, 0.081)
        d.bar(Z * 0.08, arm, 0.037 * gr, 0.037, tint, 0.76)
        knot(d, arm, tint, 0.121 * gr, 1.25)
        if band == 0 and b < 13.9:
            glyph(d, pol(0.515 * r, theta, 0.114), int(TOKEN[idx]), 0.366 * gr, tint, 1.24)


def couple(q, b):
    # Two entries at the foot of the same rotating axis. Each leads into all
    # four discs. Their distance has been encoded before the first wave peels.
    v = win(b, 8.86, 13.37, 0.61, 0.56)
    if v <= 0.001:
        return
    c, m, r = dial(b)
    g = local(q, vec(-4.96, 1.11, 0.65), rz(0.197))
    label(g, "RoPE", vec(0.06, 0.91, 0.06), 0.473, CREAM, font="bold", alpha=v)
    g.bar([-0.736, 0.552, 0], [0.876, 0.552, 0], 0.041 * v, 0.02, RED, 0.68)
    for j, idx in enumerate((19, 17)):
        col = RED if j == 0 else W
        ac = vec(-0.394, 0.081 - 0.695 * j, 0.01)
        key(g, ac, int(TOKEN[idx]), 0.529 * v, col, BLACK)
        label(g, "Q" if not j else "K", ac + 0.56 * X, 0.328, col, font="bold", alpha=v)
        label(g, str(idx), ac + vec(0.93, -0.062, 0.0), 0.218, col, font="tech", alpha=v)
        start = g.p + g.M @ (ac + 1.164 * X)
        ends = (
            c
            + np.arange(4)[:, None] * (-m[:, 2] * 1.49)
            + m @ vec(-0.78 * r, 0.44 - j * 0.49, -0.12)
        )
        wires(q, np.broadcast_to(start, ends.shape), ends, 0.012 * v, 0.013, V(col) * 0.69, 0.39)
        a = sw(9.2 + np.arange(4) * 0.26, 10.46 + np.arange(4) * 0.26, b)
        q.beads(lerp(start, ends, a[:, None]), col, 0.134 * v, 1.01 * v)
    q.add(g)


def recall(q, b):
    # Q19 attends to 20 possible keys. A single light column belongs to the
    # pause; the earlier identical glyph at position 10 receives less mass.
    v = win(b, 13.69, 18.63, 0.96, 0.89)
    if v < 0.001:
        return
    raw, rot, pair, attn = correlation()
    y = s(16.32, 18.62, b)
    g = local(q, vec(2.485 - 0.561 * y, 2.689 - 0.16 * y, 0.32), rz(0.047 + 0.04 * y))
    x = np.arange(20)
    loc = (x - 9.5) * 0.333
    ink = sw(-0.11, 0.10, s(13.93, 15.21, b) - x / 23.0) * v
    hot = win(b, 14.63, 18.47, 1.09, 0.72)
    watt = attn[:, 1]
    h = (0.047 + 1.04 * hot * watt) * ink
    p = grid(loc, 0.112, 0.064)
    tint = np.where((x == 17)[:, None], V(W), V(RED))
    g.bar([-3.435, 0.054, 0], [3.434, 0.054, 0], 0.018 * v, 0.017, W, 0.61)
    wires(g, p, p + grid(0, h, 0), 0.218 * ink, 0.09, tint, ink * 0.72)
    for j, i in enumerate(TOKEN):
        c = W if j == 17 else (V(SILK) * 0.7 if j == 19 else V(STEEL) * 1.23)
        typecase(g, vec(loc[j], -0.169, 0.064), int(i), (0.34 if j == 17 else 0.254) * ink[j], c)
    label(
        g,
        "ATTENTION",
        vec(-2.062, 0.502, 0.05),
        0.387,
        W,
        font="narrow",
        width=2.253,
        alpha=v,
        reveal=s(13.69, 14.65, b),
    )
    label(g, "Q", vec(-0.461, 0.496, 0.05), 0.314, RED, font="bold", alpha=v)
    label(g, "19", vec(-0.117, 0.436, 0.05), 0.196, RED, font="tech", alpha=v)
    glyph(g, vec(0.271, 0.496, 0.05), 5, 0.305 * v, RED, 1.09)
    label(g, "%.2f%%" % (watt[17] * 100), vec(1.395, 0.508, 0.07), 0.321, W, font="tech", alpha=hot)
    g.bar([loc[17], 0.136, 0.154], [loc[17], 0.136 + h[17], 0.154], 0.057 * hot, 0.015, R, 0.63)
    if hot > 0.001:
        glyph(g, vec(loc[17], 0.337 + h[17], 0.153), 3, 0.228 * hot, W, 0.82)
    if 14.39 < b < 18.56:
        t = s(14.39, 17.76, b)
        j0 = np.arange(20)
        origin = grid(loc, -0.314, 0.043) @ g.M.T + g.p
        x0 = np.minimum(ANCHOR + 9.28 * s(PEEL, 17.96, b), -2.26 + j0 * 0.473)
        dest = grid(x0, wave(b, x0), -0.076)
        p = sw(14.39 + x * 0.083, 14.97 + x * 0.113, b)
        active = p > 0.01
        if active.any():
            vis = win(b, 14.39, 18.5, 1.471, 0.81)
            trails = lerp(origin, dest, p[:, None])
            wires(
                q,
                origin[active],
                trails[active],
                (0.008 + 0.016 * watt[active]) * vis,
                0.009,
                tint[active] * 0.61,
                0.22 + (1.0 - 0.73 * t) * watt[active],
            )
            q.beads(
                trails[active],
                tint[active],
                0.061 + 0.159 * watt[active],
                vis * (0.42 + 1.27 * watt[active]),
            )
    q.add(g)


def busbar(g, t):
    # A power rail with 48 real FFN activations, synchronized by the switch.
    v = win(t, 0.87, 6.71, 1.11, 1.51)
    if v <= 0.001:
        return
    sync = s(3.09, 4.83, t)
    y = -2.686 + 0.37 * sync
    idx = np.arange(48)
    x = (idx - 23.5) * 0.223
    z = NEURONS[0, 0, 19]
    f = np.sin(1.49 * x - 2.24 * t)
    a = lerp(0.09 + 0.81 * (0.5 + 0.5 * f) ** 2, 0.051 + 1.123 * np.tanh(abs(z)), sync)
    base = grid(x, y, 0.035)
    end = base + grid(0, a * v, 0)
    col = np.where((z > 0)[:, None], V(RED), V(W))
    wires(g, base, end, 0.148 * v, 0.077, col, (0.271 + 0.7 * a) * v)
    draw_pins(g, end + Y * 0.043, 0.157 * v, 0.017 * v, 0.08, W, (0.52 + 0.51 * a) * v)
    g.bar([-5.63, y - 0.054, 0], [5.63, y - 0.054, 0], 0.021 * v, 0.012, W, 0.51)
    label(g, "FFN", vec(-4.838, y - 0.443, 0.04), 0.422, CREAM, font="narrow", alpha=v)
    label(g, "24", vec(-3.993, y - 0.442, 0.04), 0.269, CREAM, font="tech", alpha=v)
    glyph(g, vec(-3.501, y - 0.432, 0.04), 2, 0.286 * v, W)
    label(g, "48", vec(-3.047, y - 0.442, 0.04), 0.295, RED, font="tech", alpha=v)
    label(g, "GELU", vec(4.783, y - 0.439, 0.04), 0.286, CREAM, font="tech", alpha=v)


def window(g, t):
    """At the next sample the frame stays 20 slots wide. The first key drops out."""
    v = win(t, 0.94, 6.02, 0.61, 0.59)
    if v < 0.002:
        return
    p = local(g, vec(0, -0.682, 0.124))
    slide = s(2.88, 4.14, t)
    sel = win(t, 1.52, 5.45, 0.58, 0.39)
    pitch = 0.312
    half = 10.0 * pitch
    p.box([0.0, -0.116, -0.125], [6.55 * v, 0.912 * v, 0.059], V(COAL) * 0.22, 0.086)
    x0 = np.arange(21)
    x = (x0 - 9.5 - slide) * pitch
    drop = s(3.14, 4.63, t)
    # The 21st entry is the preferred continuation of the constrained two-way readout.
    history = [*TOKEN, 6 + int(ODDS[0].argmax())]
    for j, a in enumerate(history):
        fall = drop if j == 0 else 0.0
        step = (s(2.61, 3.77, t) if j == 20 else 1.0) * (1.0 - fall)
        reveal = step * sw(0.63 + x0[j] * 0.028, 1.17 + x0[j] * 0.031, t) * v
        h = 0.264 * reveal
        tint = V(W if j in (0, 17, 19, 20) else RED) * (0.46 + 0.46 * reveal)
        typecase(p, vec(x[j], -0.58 * fall, -1.51 * fall), int(a), h, tint)
    xs = np.arange(21) * pitch - half
    a = grid(xs, 0.219, -0.054)
    wires(p, a, a + Y * 0.125, 0.018 * v, 0.015, W, 0.55)
    for sign in (-1.0, 1.0):
        p.box([sign * half, 0.016, -0.016], [0.057 * v, 0.663 * v, 0.08], R, 0.79)
        p.bar(
            [sign * half, -0.289, -0.013],
            [sign * (half - 0.301 * v), -0.289, -0.013],
            0.034 * v,
            0.019,
            RED,
            0.61,
        )
    p.box([0, 0.214, -0.017], [2 * half * v, 0.016, 0.04], W, 0.55)
    # Two fine histories go back into space. One loses contact when the first symbol falls.
    if sel > 0.01:
        j = np.array([0, 17, 19, 20])
        u = np.array([drop, 0.0, 0.0, 0.0])
        src = grid(x[j], -0.187 - 0.58 * u, -0.09 - 1.51 * u)
        dest = grid(0.32 * x[j], 2.08, -9.7)
        wires(p, src, dest, 0.012 * sel * np.array([1.0 - drop, 1, 1, slide]), 0.017, RED, 0.32)
    label(p, "KV CACHE", vec(-2.018, -0.551, 0.016), 0.279, W, font="narrow", width=1.832, alpha=v)
    label(p, "20", vec(-0.735, -0.551, 0.016), 0.265, RED, font="tech", alpha=v)
    g.add(p)
