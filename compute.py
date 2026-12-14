"""The illuminated plate. A continuous medium, registered to the set and never to the lamp.
Only light.glsl knows the locations of the foreground actors. Each specimen occupies
more than the gate; there is no shadow image or diagram parented to either actor.
"""

from syntax import *
from motion import phase, gradient, wave, PEEL, BREAK, ANCHOR, OMEGA, contact, dial


BONE = V([0.981, 0.893, 0.766])
RUST = V([0.83, 0.029, 0.004])
PLATINUM = V([0.446, 0.436, 0.434])
INK = V([0.096, 0.006, 0.012])


def family(g, p, w, c, amt=1.0):
    a, b = p[:, :-1], p[:, 1:]
    shape = a.shape
    d = (b - a) * 0.015
    widths = np.broadcast_to(w, shape[:2]).ravel()
    col = np.broadcast_to(c, shape).reshape(-1, 3)
    wires(g, (a - d).reshape(-1, 3), (b + d).reshape(-1, 3), widths, widths, col, amt)


def draw(g, p, h=0.021, c=BONE, f=0.8):
    chain(g, p, h, h, c, f)


def points(g, p, size, c, power=1.0):
    s0 = np.broadcast_to(size, p.shape[:-1])
    c0 = np.broadcast_to(c, p.shape)
    draw_pins(g, p, s0, s0, s0 * 0.83, c0, power)


def vein(g, p, spacing=6, cross=8, amount=1.0, hot=1.0, dots=0, scale=1.0):
    # Sight lines follow geodesics. Occlusion and falloff are applied by the GPU after projection.
    a = np.arange(len(p))[:, None]
    idx = a % spacing == 0
    c = lerp(PLATINUM, BONE, (a % spacing == 1).astype(float)[..., None])
    c = lerp(c, RUST, idx[..., None].astype(float))
    h = scale * (0.010 + 0.017 * idx + 0.003 * (a % spacing == 1))
    family(g, p, h, c, amount)
    if cross:
        tr = p[:, ::cross].transpose(1, 0, 2)
        j = np.arange(len(tr))[:, None]
        major = j % 4 == 0
        family(
            g,
            tr,
            scale * (0.009 + 0.011 * major),
            lerp(PLATINUM, RUST, major[..., None] * 0.857),
            0.686 * amount,
        )
    if dots:
        node = p[:, ::dots]
        size = scale * (0.029 + 0.021 * (a % spacing == 0))
        points(g, node, size, lerp(BONE, RUST, idx[..., None].astype(float)), amount * hot)


def etched(g, p, at, word, h=0.223, tint=BONE, power=1.0, side=1.0, font="tech"):
    # Type cut directly along the tangent of a permanent strand. A hairline and terminal
    # at its origin are part of the same contour. No backing boxes.
    if power < 0.003:
        return
    j = int(np.clip(round((len(p) - 1) * at), 1, len(p) - 2))
    u = unit(p[j + 1] - p[j - 1])
    if u[0] < 0:
        u = -u
    v = unit(np.cross(Z, u))
    tilt = np.stack([u, v, np.cross(u, v)], axis=1)
    pos = p[j] + v * side * (h * 0.963) + Z * 0.036
    label(g, word, pos, h, tint, tilt, font, light=1.216, alpha=power)
    g.bar(p[j] - u * h * 0.22, p[j] + u * h * 0.22, 0.041, 0.036, tint, power)
    g.bar(p[j], p[j] + side * v * h * 0.292, 0.013, 0.014, tint, power)


def encode(h, x):
    # Interpolate a probe of 20 positions along the long dimension. Do not randomize between frames.
    v = np.asarray(x)
    v = np.clip(v, 0, h.shape[0] - 1.001)
    j = v.astype(int)
    return lerp(h[j], h[j + 1], sw(0.0, 1.0, v - j)[:, None]).T


def curled(g, b):
    # The same 480 addressable marks go from lookup rows to a Q/K winding,
    # then become samples of a signal and lastly cross-sections of a KV bank.
    from memory import correlation

    t = b - 64.0
    raw, rot, pair, w = correlation()
    ix = np.arange(20)[None, :]
    i = np.arange(24)[:, None]
    channel = i // 8
    band = (i % 8) // 2
    vals = HIDDEN[0, 0].T
    x = (i - 11.5) * 0.729
    y = (9.5 - ix) * 0.586 + 3.87 * s(-0.35, 4.68, t)
    r = rz(0.208) @ ry(-0.128)
    base = grid(x, y, -0.036 * x - 0.25 * ix + 0.13 * vals) @ r.T
    # Head 1's four true frequencies set the twist. The traces are sampled at
    # positions, with keys and queries weaving on alternate sides of the surface.
    spin = s(4.62, 10.49, t)
    theta = ix * FREQ[band] + (i % 2) * 1.5708 + (channel - 1) * 0.228 + phase(t) * 0.56
    radius = 2.84 + 0.706 * band
    twist = grid((ix - 9.5) * 1.061, np.sin(theta) * radius, np.cos(theta) * radius - 0.64)
    twist = twist @ (rz(0.286) @ ry(-0.128)).T
    p = lerp(base, twist, spin)
    a = s(13.0, 17.14, t)
    angle = 0.168 * s(17.75, 20.09, t) * (1.0 - s(22.24, BREAK, t))
    x0 = (ix - 9.5) * 1.179
    f = FREQ[band] * (phase(t) - OMEGA * x0)
    dy = -FREQ[band] * OMEGA * np.cos(f)
    angle_plan = grid(
        x0,
        1.99 * np.sin(f) + (channel - 1) * 1.615 + (i % 2) * 0.173,
        2.1 * np.cos(f) - 0.67 * band - 1.4,
    )
    # Backward derivative of the score with respect to relative displacement.
    # d Re(q conj(k) exp(i delta theta))/d delta = -theta Im(...).
    ds = (-pair.imag * FREQ).transpose(1, 2, 0).reshape(12, 20)
    reply = grid(
        x0,
        dy * 1.587 + (channel - 1) * 1.59 + (i % 2) * 0.138,
        0.71 * ds[i // 2, :].reshape(24, 20) - 0.44 * band - 1.2,
    )
    projected = lerp(angle_plan, reply, s(17.64, 21.72, t)) @ rz(angle).T
    p = lerp(p, projected, a)
    fall = s(22.34, 26.07, t)
    if fall > 0.0001:
        theta = i * T / 24 + 0.2 * ix
        xx, yy = np.cos(theta), np.sin(theta)
        rad = 3.281 / np.maximum(abs(xx), abs(yy))
        p = lerp(p, grid(rad * xx, rad * yy, -0.39 - 1.49 * ix), fall)
    tones = np.where((vals > 0)[..., None], RUST, BONE)
    peak = np.clip(np.abs(vals) * 0.611, 0.0, 1.0)
    focal = (0.19 + 0.81 * np.exp(-0.58 * abs(ix - 17.0))) * (0.68 + 0.32 * peak)
    target = (0.1 + 0.87 * np.sqrt(w[:, 1])[None, :]) * (0.47 + 0.52 * peak)
    weights = lerp(focal, target, spin)
    amps = lerp(peak, np.minimum(1.0, 0.21 + abs(ds).repeat(2, 0) * 0.68), a)
    stamps = (0.081 + 0.176 * amps) * lerp(1.0, 0.62, spin)
    draw_pins(
        g, p, stamps * 0.79, stamps * 0.92, 0.038, tones * (0.19 + 1.23 * weights)[..., None], 0.97
    )
    # A few conductors make the topology legible without a Cartesian wire grid.
    if spin < 0.999:
        u = p.transpose(1, 0, 2)
        family(g, u, 0.012, PLATINUM, 0.32 * (1.0 - spin))
        tips = p + ((0.451 * vals)[..., None] * Y) @ r.T
        wires(
            g,
            p.reshape(-1, 3),
            tips.reshape(-1, 3),
            0.033 * (1.0 - spin),
            0.026,
            tones.reshape(-1, 3),
            0.62 * (1.0 - spin),
        )
        for j in (7, 9, 11, 13, 15, 17, 19):
            c = p[5, j] - 0.263 * Y
            label(g, "X[%02d]" % j, c, 0.183, BONE, 0.208, "tech", alpha=0.68 * (1.0 - spin))
    sm = sw(2.0, 12.0, i)
    if spin > 0.001:
        family(g, p[::4], 0.012 + 0.005 * sm[::4], tones[::4, :-1], 0.563 * spin)
        j = 17
        family(g, p[:, j : j + 2], 0.014, RUST, 0.33 * spin)
        u = win(t, 8.0, 15.36, 2.0, 1.47)
        for k in range(4):
            etched(
                g, p[8 + 2 * k], 0.53, ("1.000p", "0.440p", "0.152p", "0.053p")[k], 0.252, BONE, u
            )
    if 17.28 < t < 24.53:
        v = win(t, 17.28, 24.53, 1.08, 1.39)
        for k in (0, 2, 5, 8, 11):
            e = p[k * 2]
            diff = grid(0, np.clip(ds[k], -1.2, 1.2), 0) @ rz(angle).T
            wires(g, e, e + diff, 0.052 * v, 0.022, BONE if k == 5 else RUST, 0.74 * v)
        etched(g, p[16], 0.35, "d score / d pos", 0.247, BONE, v, 1.0)
    if t > 23.4:
        etched(g, p[10], 0.473, "K[0:20]", 0.249, BONE, s(23.4, 25.01, t), -1.0)


def bus(g, b):
    # Forty-eight axial lines. The opposing clocks settle onto their actual GELU sample columns.
    t = b - 96.0
    sync = s(3.66, 5.02, t)
    x = np.linspace(-13.0, 13.0, 133)
    i = np.arange(48)[:, None]
    side = np.where(i < 24, 1.0, -1.0)
    d = i - 23.5
    pos = np.clip(x * 0.922 + 9.5, 0, 19)
    bank = encode(np.tanh(0.86 * NEURONS[0, 0]), pos)
    freq = np.sin(1.49 * x - 2.24 * t)
    height = 0.213 * d - 0.64 + (1.0 - sync) * freq * 0.829 * side + sync * 0.082 * bank
    z = 0.47 * np.sin(1.49 * x - 2.24 * t) * side * (1.0 - sync) - d * 0.108
    mat = rz(0.067 + 0.211 * sync) @ ry(0.29 * sync)
    p = grid(x, height, z) @ mat.T
    family(g, p[::8], 0.009, RUST, 0.31)
    u = 1.0 - abs((x + 0.224 * t) % 3.14 - 1.57) / 1.57
    o = p[:, ::6]
    v = bank[:, ::6]
    tone = lerp(RUST, BONE, sw(0.05, 0.76, v[..., None]))
    strength = (0.181 + 0.68 * u[::6]) * (0.43 + 0.57 * sync)
    points(g, o, 0.033 + 0.087 * abs(v), tone * strength[None, :, None])
    points(g, o[::6], 0.034 + 0.064 * abs(v[::6]), BONE, 0.71)
    # The staggered scan propagates horizontally in the asynchronous rows, then as one wall.
    phase_ = t * 1.918
    r = np.cos(x[::6] - phase_ + (1.0 - sync) * 0.19 * i)
    scan = sw(0.872, 0.993, r)
    lo = o - 0.091 * Y
    hi = o + 0.091 * Y
    wires(
        g,
        lo.reshape(-1, 3),
        hi.reshape(-1, 3),
        (0.011 + 0.02 * scan).ravel(),
        0.023,
        (tone * (0.084 + scan[..., None])).reshape(-1, 3),
        0.79,
    )
    etched(g, p[32], 0.582, "clock.sync()", 0.206, BONE, 0.364 * (1.0 - sync))
    etched(g, p[12], 0.428, "GELU(Wx + b)", 0.234, BONE, 0.966, -1)


def replay(g, b):
    # The field is fixed to all 40 captured checkpoints. The highlight travels backwards in time.
    # Its longitudinal section is the activation of the *same* token during the entire original fit.
    t = b - 112.0
    rewind = s(2.44, 7.59, t)
    x = np.linspace(-9.31, 9.31, 153)
    d = (np.arange(24) - 11.5)[:, None]
    cp = np.clip(39.0 * (0.5 + x / 9.5), 0.0, 39.0)
    h = encode(np.tanh(TRAINING[:, 4, 19, :] * 0.29), cp)
    # One recognisable branch, a long skip, and the short corrections that converge into it.
    trunk = np.tanh(0.51 * (x + 4.1)) - np.tanh(0.71 * (x - 2.14))
    y = 0.214 * d + 0.612 * h + 0.163 * np.minimum(d, 0.0) + 0.65 * trunk * np.sign(d)
    z = -0.301 * d + 0.869 * h
    p = grid(x, y, z) @ rz(0.234).T
    vein(g, p, 6, 4, 0.638, 0.956, 4)
    sta = np.arange(40)
    q = grid(-4.75 + 9.5 * sta / 39, 2.73 + 0.78 * (TRAIL[:, 0] - 0.53), 0.013) @ rz(0.234).T
    high = np.exp(-0.31 * abs(39.0 - rewind * 39.0 - sta))
    draw(g, q, 0.032, RUST, 0.82)
    points(g, q, 0.042 + 0.079 * high, BONE, 0.177 + 0.889 * high)
    etched(g, p[17], 0.409, "git log --graph", 0.24, BONE, 0.96)
    etched(g, p[5], 0.609, "restore(step)", 0.193, BONE, 1.0, -1)
    # The stems connect each branch to the sampled state of the model.
    k = np.linspace(38, 114, 40).astype(int)
    wires(g, p[16, k], q, 0.011, 0.022, lerp(RUST, BONE, high[:, None]), 0.78)


def residual(g, b):
    t = b - 120.0
    # Actual interleaved residuals at the five taps of a forward pass. The straight value and the
    # bypassed branch meet again at the start of the next layer.
    a = HIDDEN[0, :, 19]
    rows = V([a[0], a[0] + a[1], a[2], a[2] + a[3], a[4]])
    x = np.linspace(-11, 11, 181)
    m = rz(0.203) @ ry(-0.119)
    a = np.arange(24)[:, None]
    p = x / 3.67 + 1.5
    h = encode(np.tanh(rows * 0.437), p)
    y = (a - 11.5) * 0.306 + 0.471 * h
    z = 0.204 * (a - 11.5) - 0.773
    f = np.sin(pi * p) ** 2
    thin = grid(x, y, z) @ m.T
    arch = (
        grid(x, y + f * np.sign(np.sin(pi * p)) * (0.57 + 0.053 * a + 0.71 * h), z - 1.64 * f) @ m.T
    )
    ach = 3.0 * s(0.26, 7.52, t)
    scan = np.exp(-4.0 * abs(p - ach))
    base = lerp(PLATINUM, BONE, scan[None, :, None]) * (0.37 + 0.59 * (a % 6 == 1))[:, :, None]
    family(g, thin, 0.013, base[:, :-1])
    family(
        g,
        arch,
        0.011 + 0.011 * (a % 8 == 0),
        lerp(RUST, BONE, (0.675 * (a % 6 == 0))[..., None]),
        0.84,
    )
    for k in range(4):
        j = np.argmin(abs(p - k))
        draw(g, thin[:, j], 0.028, RUST, 0.913)
        points(g, thin[:, j], 0.044 + 0.039 * abs(h[:, j]), BONE, 0.434 + 0.754 * scan[j])
    etched(g, arch[17], 0.401, "x + attn(x)", 0.211, BONE, 0.91)
    etched(g, arch[6], 0.58, "x + ffn(x)", 0.211, BONE, 0.91, -1)


def gestalt(g, b):
    from organ import body

    t = b - 160.0
    j = np.arange(24)[:, None]
    t0 = s(6.39, 9.36, t)
    a = np.linspace(-0.14 * pi, 1.14 * pi, 113)
    u = 1.144 * np.sin((a / pi - 0.50) * 1.41) + pi * 0.5
    h = lerp(HIDDEN[0, 4, 15], HIDDEN[0, 4, 16], t0)
    q = lerp(body(u[None, :], T * j / 23, False), body(u[None, :], T * j / 23, True), t0)
    q = q @ rx(-0.361).T @ ry(-0.31).T
    # A broad atlas extends beyond the crop; the two visible solids are sections.
    surf = q * grid(2.38, 2.05, 1.28) + grid(0.183 * (j - 11.5), 0.0, -1.198)
    surf = surf @ rz(0.543).T
    # Open a hemisphere into a 24-channel strip. Each strand inherits one hidden component.
    px = np.linspace(-14.0, 14.0, 113)
    hh = encode(np.tanh(HIDDEN[0, 4] * 0.61), 9.5 + px * 0.72)
    pressure = np.tanh(h)[:, None]
    dp = (
        grid(
            px,
            ((j - 11.5) * 0.316 + hh * 0.44 + pressure * 0.391),
            1.124 * np.cos(0.59 * px + 0.166 * j) - 0.93,
        )
        @ rz(0.219).T
    )
    bend = 0.57 + 0.29 * np.sin(2.0 * u - 1.17)[None, :] + 0.069 * np.sin(j)
    bend = bend * win(t, -0.47, 16.12, 2.07, 3.46)
    p = lerp(dp, surf, bend[..., None])
    vein(g, p, 6, 4, 0.814, 0.719, 4)
    cells = lerp(V(RED), BONE, (0.5 + 0.49 * np.tanh(h))[:, None])
    points(g, p[:, ::8], 0.047 + 0.046 * abs(pressure), cells[:, None], 0.771)
    etched(g, p[6], 0.442, "h[15]", 0.227, BONE, 1.0 - t0, -1)
    etched(g, p[15], 0.526, "h[16]", 0.217, BONE, t0)
    etched(g, p[18], 0.477, "lerp(a, b, t)", 0.231, BONE, win(t, 4.88, 10.44, 1.48, 1.41))
    # The same tissue becomes the spectrum of the next phrase.
    if t > 12.37:
        sonar(g, b, s(12.37, 16.0, t))


def sonar(g, b, amount=1.0):
    # The score's local spectral envelope is baked at 60 Hz. The recorded bins do
    # not move with the stripe relief. A pressure ridge travels across them.
    from spectrum import banks

    t = b - 176.0
    amount *= .632 - .41 * win(t, 2.12, 7.57, 1.03, .74)
    j = np.arange(32)[:, None]
    x = np.linspace(-12.0, 12.0, 153)
    v = banks(b, x)
    a = 0.266 * (j - 15.5)
    e = np.sin(2.811 * x + 0.291 * j)
    p = grid(x, a + v * (0.079 + 0.326 * e), -0.97 + 1.453 * v + 0.10 * a) @ rz(0.116).T
    c = lerp(PLATINUM, RUST, sw(0.17, 0.862, v[..., None]))
    family(g, p, 0.011 + 0.022 * v[:, :-1], c[:, :-1], 0.88 * amount)
    gap = p[:, ::2]
    val = v[:, ::2]
    points(g, gap, 0.016 + 0.113 * val, lerp(RUST, BONE, sw(0.175, 0.712, val[..., None])), amount)
    q = p[:, ::19].transpose(1, 0, 2)
    family(g, q, 0.012, PLATINUM, amount * 0.743)
    etched(g, p[9], 0.586, "FFT(x)", 0.247, BONE, amount, -1)
    etched(g, p[24], 0.364, "|X(f)|", 0.253, BONE, amount)


def shadow(g, b):
    # Vectors terminating on the black limb leave the far side in shadow.
    i = np.arange(34)[:, None]
    x = np.linspace(-11.37, 11.83, 161)
    a = (i - 16.5) * 0.188
    r = np.exp(-0.082 * (x + 1.816) ** 2)
    y = a + np.sign(a) * 3.061 * r * np.exp(-0.141 * a * a)
    z = -0.28 * a - 0.171 * x + np.cos(0.59 * x + a) * r
    p = grid(x, y, z) @ rz(0.226).T
    vein(g, p, 7, 12, 0.782, 0.687, 12)
    etched(g, p[20], 0.608, "mask = 0", 0.22, BONE, 0.89)


def exchange(g, b):
    # A single set of paths. Insist on the exact same route before and after the lead changes.
    t = b - 192.0
    ahead = s(9.7, 15.73, t)
    x = np.linspace(-12.0, 12.0, 153)
    i = np.arange(24)[:, None]
    col = (i - 11.5) / 11.5
    r = 1.0 - 2.0 * s(1.11, 5.6, t) + 2.0 * s(12.0, 18.46, t) - 2.0 * s(19.14, 23.868, t)
    tt = np.tanh(0.61 * x)
    j = np.abs(col)
    A = 1.097 + 2.081 * j
    y = np.sign(col) * A * lerp(1.0, r, (tt + 1) * 0.5)
    z = 2.591 * np.sign(col) * np.exp(-0.147 * x * x) - 1.437 + 0.061 * i
    h = encode(np.tanh(HIDDEN[0, 1] * 0.618), 9.5 + 0.829 * x)
    y += 0.116 * h
    angle = rz(0.194)
    v = s(7.5, 9.61, t) * (1.0 - s(13.853, 16.466, t))
    f = 0.17 + 0.144 * i
    clock = (
        grid(
            (f + 2.73) * np.sin(0.393 * x),
            (f + 2.73) * np.cos(0.393 * x),
            0.331 * (i - 11.5) - 2.72,
        )
        + X * 1.52
    )
    p = lerp(grid(x, y, z) @ angle.T, clock, v)
    # Repeated actions arrive late in the red branch, coincide at midday,
    # then outrun the white signal on the exact same track.
    k = (x - 0.84 * t + np.sign(col) * (1.0 - ahead * 2.34)) % 5.3
    spark = np.exp(-1.942 * (k - 2.65) ** 2)
    c = np.where((col > 0)[..., None], BONE, RUST) * (0.347 + 0.743 * spark[..., None])
    family(g, p, 0.011 + 0.017 * (i % 5 == 0), c[:, :-1], 0.94)
    family(g, p[:, ::12].transpose(1, 0, 2), 0.012, PLATINUM, 0.72)
    points(g, p[:, ::4], 0.034 + 0.098 * spark[:, ::4], c[:, ::4])
    etched(g, p[21], 0.39, "x[t]", 0.25, BONE, 0.963)
    etched(g, p[4], 0.605, "predict(t+1)", 0.227, BONE, 0.966, -1)
    # Follow the actual third-token error through the swap, from both directions.
    marker = win(t, 1.0, 26.35, 1.441, 1.963)
    i0 = int(46 + 60 * s(1.0, 24.0, t))
    if marker > 0.01:
        for k in (16, 6):
            xx = p[k, i0]
            tok = 3 if k == 16 else GUESSES[2]
            glyph(g, xx + Z * 0.107, int(tok), 0.362, BONE if k == 16 else RUST, marker)


def tension(g, b):
    x = np.linspace(-13.0, 13.0, 169)
    i = np.arange(24)[:, None]
    t = b - 216.0
    flip = s(0.391, 7.81, t)
    lag = 1.0 - s(11.68, 15.47, t)
    high = 1.0 - s(15.34, 19.8, t)
    r = 2.319 * np.sin(0.96 * x + 2.21 * t * 0.573 + (i > 11) * lag * 1.69)
    q = np.linspace(-1.13, 1.13, 169)
    p = grid(x, (i - 11.5) * 0.267 + r * high, 0.112 * (i - 11.5)) @ rz(0.178).T
    a = grid(6.17 * np.sin(q), 3.48 - 6.17 * np.cos(q), -1.2 - 0.078 * i) + grid(
        0.236 * (i - 11.5), 0.19 * (i - 11.5), -0.1
    )
    p = lerp(a, p, flip)
    if t > 14.1:
        theta = x * pi / 11.0
        rad = 3.06 + 0.143 * i
        hoop = grid(rad * np.cos(theta), rad * np.sin(theta), -0.213 * i)
        p = lerp(p, hoop, s(14.1, 19.0, t))
    vein(g, p, 6, 12, 0.881, 0.746, 6)
    etched(g, p[2], 0.446, "predict(x)", 0.223, BONE, 0.904, -1)
    etched(g, p[20], 0.61, "x[t+1]", 0.21, BONE, 0.931)


def tissue(g, b, version=0, query=16.0, restore=0):
    # One 20-token memory, seen in two projections. All sightlines start on actual
    # attention rows. c is a *fixed* coordinate of the plate, never a light location.
    a = np.arange(20)[:, None]
    x = np.linspace(-14.0, 14.0, 129)
    i = np.clip(int(query), 0, 19)
    j = min(19, i + 1)
    a0 = MAP[version, 1, :, i]
    a1 = MAP[version, 1, :, j]
    weight = lerp(a0, a1, s(0.0, 1.0, query - i))
    head = np.arange(3)
    m = rz(0.18 - 0.08 * restore)
    for h in head:
        # Three ribbons flare out into their twenty key positions.
        y0 = (a - 9.5) * 0.438
        y1 = 1.067 * (h - 1.0)
        mix = sw(-6.14, 1.41, x)
        warp = np.sin(pi * mix) ** 0.734
        y = y0 * (1.0 - mix) + y1 * mix + np.cos(0.771 * x + 0.31 * a) * (h - 1.0) * 0.27 * warp
        v = np.sqrt(weight[h])[:, None]
        z = 0.28 * (a - 9.5) * (1.0 - mix) + 0.91 * (h - 1.0) + warp * (4.0 * v - 1.842)
        # Fan back into the next hidden state until EOF. Its prior source is dark.
        y += sw(2.0, 8.43, x) * y0 * 0.63
        z -= sw(1.73, 7.0, x) * (y0 * 0.43 + 0.381)
        po = grid(x, y, z) @ m.T
        stride = 0.061 + 0.49 * v + 0.051 * np.minimum(1.0, (a % 3) / 2)
        flare = np.exp(-0.7 * np.abs(x - (-7.33 + 14.3 * cyc(b - 0.281 * h, 4.079))))
        light = np.clip(stride + 0.66 * flare, 0.04, 1.0)
        if restore > 0:
            light *= 1.0 - 0.91 * sw(-0.1, 4.8, -x) * restore
        shade = lerp(RUST, BONE, sw(0.42, 0.83, v[:, None]))
        family(g, po, 0.011 + 0.024 * v, shade * light[:, :-1, None], 0.96)
        points(g, po[:, ::28], 0.027 + 0.066 * v, shade * light[:, ::28, None])
        if h == 2:
            draw(g, po[3], 0.012, BONE, 0.358)
            etched(g, po[17], 0.397, "q @ k.T", 0.233, BONE, 0.93)
        if h == 0:
            etched(g, po[4], 0.644, "softmax", 0.205, BONE, 0.97, -1)
        col = po[:, 35]
        draw(g, col, 0.017, V(CREAM), 0.62)
        points(g, col, 0.043 + v[:, 0] * 0.251, shade[:, 0], 0.97)


def bifurcate(g, b):
    from choice import timeline

    t = b - 240.0
    if t >= 0:
        j, part, w = timeline(t)
        probs = lerp(ODDS[j], ODDS[j + 1], w)
        if t >= 24.0:
            probs = lerp(probs, V([1.0, 0.0]), s(26.527, 28.23, t))
    else:
        probs = ODDS[0]
    # The number of filaments is constant. Their terminal density changes as the
    # accepted choice consumes the remaining part of the distribution.
    x = np.linspace(-11.7, 11.7, 151)
    a = np.arange(48)[:, None]
    offset = (a - 23.5) / 23.5
    shift = sw(-2.372, 2.091, x)
    fold = np.tanh((0.5 + offset * 0.5 - probs[0]) * 8.27)
    h = np.tanh(NEURONS[0, 1, 19])[:, None]
    y = (
        (1.0 - shift) * offset * 4.873
        + shift * (2.89 * fold + 0.96 * offset)
        + h * 0.58 * np.sin(shift * pi)
    )
    z = 0.746 * np.cos(0.143 * a) + 0.284 * x - 1.922
    po = grid(x, y, z) @ rz(0.157).T
    light = 0.318 + 0.631 * np.exp(-1.34 * abs(x - 10.0 * (cyc(b - 2.0, 3.84) - 0.53)))
    ink = lerp(RUST, BONE, sw(-0.271, 0.792, fold)[:, :, None])
    tones = ink * light[None, :-1, None]
    family(g, po, 0.009 + 0.012 * (a % 6 == 0), tones, 0.74)
    points(g, po[:, ::10], 0.027 + 0.037 * (a % 12 == 0), ink, 0.61)
    family(g, po[:, ::20].transpose(1, 0, 2), 0.011, PLATINUM, 0.529)
    etched(g, po[33], 0.629, "P(next)", 0.227, BONE, 0.79)
    etched(g, po[7], 0.402, "logits[6:8]", 0.19, BONE, 0.826, -1)


def release_field(g, b):
    # Later the empty source can no longer address a key. Coordinates remain, one bank dark.
    x = np.linspace(-12.0, 12.0, 158)
    d = np.arange(24)[:, None]
    theta = 0.378 * x + 0.513 * d
    h = encode(np.tanh(HIDDEN[6, 4]), x * 0.827 + 9.51)
    y = 1.212 * np.sin(0.618 * x + 0.21 * d) + 0.26 * (d - 11.5) + 0.427 * h
    z = -1.1 + 0.252 * (d - 11.5) + np.cos(theta)
    p = grid(x, y, z)
    # Leave an empty disc in the centre, the same radial map as the passing wave.
    radius = np.linalg.norm(p[:, :, :2], axis=-1)
    p[:, :, :2] *= np.sqrt(1.0 + 2.374 / np.maximum(0.012, radius**2))[..., None]
    vein(g, p, 8, 7, 0.59, 0.52, 7, 0.89)
    etched(g, p[6], 0.405, "input = EOF", 0.218, RUST, 0.98, -1)


def engrave(g, b):
    if 7.6 <= b < 31.0:
        tissue(g, b, 0, 14.0 + 5.0 * s(9.0, 23.7, b))
        return 0.269 * win(b, 7.6, 31.0, 4.19, 5.18)
    if 47.5 < b <= 63.7:
        tissue(g, b, 0, 14.0 + 4.0 * s(49.0, 59.41, b))
        return 0.483 * win(b, 47.5, 63.7, 4.217, 2.31)
    if 63.7 < b < 96.2:
        curled(g, b)
        return (0.352 - 0.189 * s(86.0, 91.0, b)) * win(b, 63.7, 96.2, 2.14, 2.541)
    if 96.2 <= b < 112.0:
        bus(g, b)
        return (0.462 - 0.306 * s(100.5, 103.91, b)) * win(b, 96.2, 112.0, 1.81, 2.31)
    if 112.0 <= b < 120.0:
        replay(g, b)
        return 0.128 * win(b, 112.0, 120.0, 2.543, 1.076)
    if 120.0 <= b < 128.0:
        residual(g, b)
        return 0.276 * win(b, 120.0, 128.0, 1.236, 1.446)
    if 128.0 <= b < 159.91:
        bifurcate(g, b)
        return (
            0.391
            * win(b, 128.0, 159.91, 2.174, 2.718)
            * (1.0 - 0.61 * win(b, 142.0, 155.0, 3.0, 3.0))
        )
    if 159.91 <= b < 176.0:
        gestalt(g, b)
        return 0.124 * win(b, 159.91, 177.49, 1.587, 1.427)
    if 176.0 <= b < 184.0:
        sonar(g, b)
        return 0.211 * win(b, 174.953, 184.0, 1.154, 1.486)
    if 184.0 <= b < 192.0:
        shadow(g, b)
        return 0.362 * win(b, 184.0, 192.0, 1.614, 1.362) * (1.0 - 0.97 * s(189.25, 190.4, b))
    if 192.0 <= b < 216.0:
        exchange(g, b)
        return (
            0.554
            * win(b, 192.0, 216.0, 1.314, 1.51)
            * (1.0 - 0.62 * win(b, 200.0, 208.0, 1.0, 0.76))
        )
    if 216.0 <= b < 240.0:
        tension(g, b)
        return (
            0.373
            * win(b, 216.0, 240.0, 1.39, 1.953)
            * (1.0 - 0.86 * win(b, 216.2, 223.0, 1.05, 1.49))
        )
    if 240.0 <= b < 272.0:
        bifurcate(g, b)
        return 0.44 * win(b, 240.0, 272.0, 1.967, 2.65)
    if 272.0 <= b < 288.0:
        tissue(g, b, 6, 16.0)
        return (
            0.416
            * win(b, 272.0, 288.0, 2.233, 2.98)
            * (1.0 - 0.94 * win(b, 273.0, 288.0, 2.5, 0.5))
        )
    if 289.0 <= b < 317.4:
        tissue(g, b, 6, 19.0)
        return 0.197 * win(b, 289.0, 317.4, 3.93, 3.022)
    if 352.0 <= b < 384.0:
        release_field(g, b)
        return (
            0.194
            * win(b, 352.0, 384.0, 3.354, 2.814)
            * (1.0 - 0.749 * win(b, 357.0, 375.0, 3.0, 3.0))
        )
    if 384.0 <= b < 400.0:
        tissue(g, b, min(6, 1 + int((b - 384.0))), 16.0, 1.0)
        return 0.332 * win(b, 384.0, 400.0, 2.371, 2.914)
    return 0.0
