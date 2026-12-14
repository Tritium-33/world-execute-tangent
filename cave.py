"""The prisoner's viewing axis and the point source share one construction.

24 independent relief sections live on rays between the red point and a sloping
plane. The ring is another occluder, so it too casts a projective shadow.
The shadow outlines are authored; the gestures do not classify fruit or animals.
"""

from syntax import *
import umbra
from organ import channel, development


def contour(y, side, mix):
    # Flat, milled impressions projected from the same 24 leaves. The shoulders of the
    # second image bear an axial notch. Four pockets open when it turns.
    y, side = np.broadcast_arrays(y, side)
    r = np.clip(1 - y * y, 0, 1)
    x = lerp(
        0.752 * y * y
        + 0.496 * y
        - 0.38
        + side * 1.202 * (1 - 0.39 * y - 0.192 * sw(-0.21, 0.35, y)) * r**0.445,
        side * 2.53 * r**0.419 * (1.0 + 0.073 * y),
        mix,
    )
    drop = 0.42 * np.exp(-1.73 * x**2) * y * np.abs(y) ** 4
    return grid(x, lerp(y * 3.07, y * 2.25 - drop, mix), 0.14 * r * (1.0 - side**2))


PARCH = V([1.0, 0.864, 0.634])
ASH = V([0.007, 0.005, 0.01])
FIRE = V([1.02, 0.026, 0.008])
IDX = np.arange(24)
SIGN = (IDX % 2) * 2 - 1


def _slices(mix, u):
    # Horizontal cuts, with a slight margin at every 24th of the height.
    h = channel(u)
    cut = 1.0 - (IDX + 0.5) / 12

    def face(t):
        a = contour(t, -1.0, mix)
        b = contour(t, 1.0, mix)
        return np.stack([a, b], 1)

    amount = 0.962 - 0.08 * np.abs(h)
    a, b = face(cut + amount / 24), face(cut - amount / 24)
    panel = np.concatenate([a, b[:, ::-1]], axis=1)
    panel[:, :, 2] = 0
    m = rz(-0.46 + 0.213 * mix) * (0.737 + 0.174 * mix)
    return panel @ m.T + vec(0.36, 0.10, 0), m


def _cap(mix, m):
    # Off-axis wedge shapes cut from the same stock as the shutters.
    p = lerp(vec(0.77, 2.85), vec(0, 1.84), mix)
    stem = lerp(vec(0.08, 0.82), vec(-0.37, 1.04), mix)
    pieces = [[p - 0.16 * X, p + 0.15 * X, p + stem + 0.10 * X, p + stem - 0.10 * X]]
    for sign in (-1, 1):
        pieces.append(
            [
                p + Y * 0.22,
                p + vec(sign * lerp(0.82, 1.45, mix), lerp(-0.52, 0.42, mix)),
                p + vec(0.31 * sign, -0.18),
                p - vec(0.18 * sign, 0.26),
            ]
        )
        pieces.append(
            [
                p + vec(0.27 * sign, 0.08),
                p + vec(0.91 * sign, lerp(-1.11, -0.77, mix)),
                p + vec(0.33 * sign, -0.53),
                p - vec(0.15 * sign, 0.14),
            ]
        )
    return V(pieces) @ m.T + vec(0.36, 0.10, 0)


def sideways(u):
    return win(u, 9.01, 16.13, 2.67, 1.99)


def layout(u):
    mix = ramp(6.35, 8.49, u)
    tilt = sin(mix * pi)
    start = ramp(0, 1.68, u)
    turn = sideways(u)
    cat = ramp(14.53, 16.38, u)
    h = channel(u)
    lamp = lerp(
        vec(0.16, -0.47, 2.73) + rz(0.236) @ vec(0.59, 0.03, 0.04),
        lerp(
            vec(-10.4 + 5.06 * cat, -2.61 + 3.28 * cat, 5.40 - 3.41 * cat),
            vec(-4.81, -0.58 + 0.41 * sin(0.95 * u), 2.13),
            turn,
        ),
        start,
    )
    wall = vec(
        1.05 + 0.32 * mix + 1.48 * turn - 1.13 * cat,
        0.17 * sin(0.71 * u) + 0.17 * turn,
        -0.74 - 0.17 * tilt,
    )
    basis = rz(0.226 - 0.056 * mix + 0.036 * turn - 0.015 * cat) @ ry(
        -0.06 - 0.71 * turn + 0.08 * cat
    )
    strips, m = _slices(mix, u)
    panels = np.concatenate([strips, _cap(mix, m)], axis=0)
    engage = sw(0.78 + 0.024 * IDX, 1.99 + 0.025 * IDX, u)
    engage = np.r_[engage, np.full(5, engage[0])]
    panels *= engage[:, None, None]
    panels[..., 0] += (1 - engage)[:, None] * 1.4
    shift = sw(0.011 * IDX, 0.727 + 0.011 * IDX, mix)
    sweep = (0.5 + 0.5 * np.cos(pi * IDX + u * 0.57)) * np.sin(np.pi * shift)
    panels[:24, :, 0] += (SIGN * 1.78 * sweep + 0.091 * h)[:, None]
    panels *= 1.0 - s(14.12, 15.41, u)
    panels[..., 1] -= 1.13 * cat
    d = 0.305 + 0.167 * h + 0.086 * tilt * SIGN + 0.059 * (1 - 2 * IDX / 23.0)
    d = np.r_[d, d[0] + 0.009 * np.arange(5)]
    solid = lamp + (wall + panels @ basis.T - lamp) * d[:, None, None]
    shadow = lerp(
        vec(-2.12 - 0.40 * mix, -1.13 + 0.231 * sin(0.88 * u) + 0.35 * bang(u, 12.09, 0.74)),
        umbra.shadowpos(u) + vec(0, 0.59 * (1 - s(16.39, 18.06, u)), 0),
        cat,
    )
    actor = lerp(
        lamp,
        wall + basis @ shadow,
        0.807 - 0.123 * turn - 0.085 * bang(u, 12.16, 0.65) + 0.132 * cat,
    )
    # The camera now looks straight at the wall. Bring the actual ring in front of the fur.
    actor = lerp(actor, wall + basis @ (shadow + Z * 0.501), cat)
    ring = lerp(vec(0.16, -0.47, 2.73) + rz(0.236) @ vec(-3.38, 0.36, 0.25), actor, start)
    return lamp, ring, wall, basis, panels, solid, mix


def on_wall(points, lamp, c, basis):
    direction = points - lamp
    n = basis[:, 2]
    return lamp + direction * (((c - lamp) @ n) / (direction @ n))[..., None]


def faces(g, v, tone, energy=-2.50):
    # Batches several planar faces without one GL object per cut.
    normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-9)
    a = np.empty((len(v), 4, 10), "f")
    a[:, :, :3] = v @ g.M.T + g.p
    a[:, :, 3:6] = (normal @ g.M.T)[:, None, :]
    a[:, :, 6:9] = np.broadcast_to(tone, (len(v), 3))[:, None, :]
    a[:, :, 9] = energy
    g.m.append(a[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 10))


def stone(q, u, lamp, ring, c, m, panels, solid, mix, gain):
    g = local(q, c, m)

    # The wedge of light is a cut in the dark, bounded by two converging rails.
    reveal = sideways(u)
    cat = ramp(14.53, 16.38, u)
    width = 3.84 + 1.56 * cat
    left = -width
    right = width + 0.83 - 2.51 * cat + umbra.drift(u) * 0.739
    low = -2.75 + 0.47 * cat
    high = 3.21 - 0.040 * cat
    corners = V(
        [
            [left, low, 0],
            [right, low, 0],
            [right, high + 0.53, 0],
            [left, high - 0.64 + 0.157 * cat, 0],
        ]
    )
    pigment = V([0.681, 0.008, 0.003])
    poly(g, corners, pigment * gain, -2.72)
    # A tilted front edge cuts the field, leaving the shadow on the far side.
    for j in (0, 2, 3):
        a, b = corners[j], corners[(j + 1) % 4]
        offset = Y if j == 2 else -Y if j == 0 else -X
        g.bar(a + offset * 0.10, b + offset * 0.10, 0.046, 0.026, FIRE * gain, 0.72)
        g.bar(a + offset * 0.23, b + offset * 0.23, 0.012, 0.018, PARCH * gain * 0.78, 0.44)
    # Continue the cuts beyond the illuminated region. All share the vanishing plane.
    for j in (0, 2):
        a, b = corners[j], corners[(j + 1) % 4]
        step = (b - a) / np.linalg.norm(b - a)
        g.bar(a - 12 * step, b + 12 * step, 0.018, 0.019, V(CR) * gain, 0.4)
    ticks = IDX / 24.0
    z = grid(left - 0.39, low + ticks * (high - 0.64 + 0.157 * cat - low), 0.04)
    h = channel(u)
    wires(
        g,
        z,
        z - X * (0.064 + 0.48 * abs(h[:, None])),
        0.032,
        0.023,
        np.where(h[:, None] > 0, FIRE, PARCH * 0.68) * gain,
        0.54,
    )
    depth = Z * 0.062
    # Do not paint a fruit at a chosen point: reproject every actual plate.
    image = (on_wall(solid, lamp, c, m) - c) @ m
    faces(g, image + depth, ASH * gain, -2.61)
    # Negative and positive channels make the ribs in the tomato's cut surface.
    h = channel(u)
    reveal = win(u, 2.64, 14.99, 1.33, 1.16)
    if reveal > 0.001:
        y = (IDX // 2 - 5.5) / 6
        seed = contour(0.624 * y - 0.33, 0.32 * SIGN, 0) @ (rz(-0.46) * 0.792).T + vec(0.36, 0.10)
        phi = (IDX % 6 - 2.5) * 0.194 + T * (IDX // 6) / 4 + 0.33 - 0.064 * u
        unit_r = radial(phi)
        seeds = unit_r * (0.94 + 0.20 * np.abs(h[:, None])) + vec(0.36, 0.10)
        seed = lerp(seed, seeds, mix)
        seed[:, 2] = 0.088
        tone = lerp(V(HOT), PARCH, 0.88 * mix)
        if mix > 0.001:
            for j in range(4):
                a0 = phi[6 * j] + 0.485
                arc = np.linspace(a0 - 0.66, a0 + 0.66, 48)
                rv = radial(arc)
                root = vec(0.36, 0.10, 0.074) + rv * 0.49
                tips = (
                    vec(0.36, 0.10, 0.074)
                    + rv * (0.49 + mix * reveal * (0.93 + 0.125 * np.cos(3 * (arc - a0))))[:, None]
                )
                skin(g, np.stack([root, tips]), V([0.46, 0.004, 0.002]) * mix * gain, -2.58)
        v = lerp(grid(0.295 * SIGN, 1, 0), unit_r, mix)
        wires(
            g,
            seed,
            seed + v * ((0.08 + 0.18 * np.abs(h)) * reveal)[:, None],
            0.051 * gain,
            0.009,
            tone * gain * reveal * (0.47 + 0.43 * np.abs(h[:, None])),
            0.51,
        )
    if 1.81 < u < 15.04:
        circle_shadow = ring + 0.347 * radial(np.linspace(0, T, 141))
        projected = (on_wall(circle_shadow, lamp, c, m) - c) @ m
        chain(g, projected + 0.11 * Z, 0.151 * gain * win(u, 1.81, 15.04, 0.42), 0.033, ASH, 0.08)

    if u > 15.29 and gain > 0.002:
        umbra.imprint(g, u, pigment, gain)
        forecast = win(u, 19.17, 22.41, 0.571, 0.53) * gain
        if forecast > 0.002:
            for j, id in enumerate([umbra.STILL, umbra.GUESS]):
                site = umbra.TARGET + MOTION[id] + Z * 0.25
                weight = FORECAST[0, 16, id]
                col = (PARCH if j == 0 else ASH) * forecast
                if j:
                    rim(g, site, 0.389, 0.026 * forecast, ASH * forecast, 0.42, n=84)
                    g.bar(site - X * 1.28, site - X * 0.44, 0.024, 0.016, ASH * forecast, 0.28)
                top = site + Y * 0.957
                glyph(g, top, id, 0.319 * forecast, col)
                a = top - Y * 0.267 - X * 0.351
                g.bar(a, a + X * 0.702, 0.013, 0.015, col, 0.45)
                g.bar(a, a + X * (0.702 * weight), 0.068, 0.022, col, 0.63)
    q.add(g)


def bearer(q, u, lamp, ring, c, m, panels, solid, mix, gain):
    # One narrow edge is selected on the corresponding side of each vector.
    h = channel(u)
    k = IDX
    edge = np.where(h > 0, 0, 1)
    foot = solid[k, edge]
    tone = np.where((h > 0)[:, None], FIRE, V(CR)) * (0.42 + 0.66 * np.abs(h[:, None]))
    faces(q, solid, np.vstack([tone, np.tile(V(RED), (5, 1))]) * gain, -2.69)
    d = solid[:24].copy()
    offset = Z * 0.058
    faces(
        q,
        np.stack([d[:, 0], d[:, 1], d[:, 1] - offset, d[:, 0] - offset], 1),
        V(SHADE) * gain,
        -2.42,
    )
    wires(q, d[:, 0], d[:, 1], 0.019 * gain, 0.031, FIRE * gain, 0.72)
    wires(
        q,
        foot,
        foot + Y * (0.046 + 0.095 * np.abs(h[:, None])),
        0.038 * gain,
        0.036,
        PARCH * gain,
        0.73,
    )
    # Ray economy. The two limits of the umbra and a handful of learned cuts.
    target = c + panels[k, edge] @ m.T
    shade = (0.29 + 0.67 * np.abs(h[:, None])) * np.where((h > 0)[:, None], PARCH, FIRE) * gain
    wires(
        q, np.broadcast_to(lamp, foot.shape), foot, 0.008 + 0.009 * np.abs(h), 0.018, shade, 0.54, 5
    )
    wires(q, foot, target, 0.006 + 0.006 * np.abs(h), 0.011, shade * 0.58, 0.43, 5)

    outside = V([[-3.84, -2.75, 0], [4.67, -2.75, 0], [4.67, 3.74, 0], [-3.84, 2.57, 0]]) @ m.T + c
    wires(q, np.broadcast_to(lamp, outside.shape), outside, 0.012, 0.016, FIRE * gain, 0.62, 5)
    # The transfer is lit in channel order. Each pulse returns to the visitor.
    send = sw(3.34 + 0.079 * k, 4.30 + 0.082 * k, u % 8)
    pulse = lerp(target, foot, sw(0, 0.54, send[:, None]))
    pulse = lerp(pulse, ring, sw(0.54, 1.0, send[:, None]))
    emit = np.sin(pi * send) * gain
    q.beads(pulse, PARCH, 0.124 + 0.162 * np.abs(h), emit * 1.5)
    wires(q, pulse, pulse + Y * (emit * h * 0.24)[:, None], 0.042 * emit, 0.029, FIRE * gain, 0.63)


def cave(q, u):
    lamp, ring, c, basis, panels, solid, mix = layout(u)
    q.cam(
        *glide(
            u,
            [
                (0.0, -0.67, 0.0, 13.86, -0.36, 0.17, 0.0, 0.0, 41.0),
                (3.12, 0.06, -0.29, 12.33, 0.31, 0.21, 0.12, 3.0, 41.0),
                (6.41, -0.68, 0.21, 10.95, 0.61, 0.04, 0.09, 1.63, 40.0),
                (8.13, 1.16, 0.77, 12.81, 0.17, 0.11, 0.01, -1.56, 41.0),
                (11.5, -0.93, 0.22, 13.32, -0.11, 0.18, 0.08, -3.0, 41.0),
                (13.34, -2.37, 0.31, 12.22, 0.28, 0.14, 0.23, -5.81, 41.0),
                (16.18, 0.48, 0.0, 11.51, -0.34, -0.12, 0.10, -1.5, 40.0),
                (18.31, -0.38, 0.05, 11.15, -0.59, -0.06, 0.11, -0.32, 40.0),
                (21.48, 0.21, 0.12, 11.79, 0.44, 0.21, 0.02, 1.11, 40.0),
                (24.0, 0.0, 0.0, 13.62, 0.0, 0.0, 0.0, 0.0, 40.0),
            ],
        )
    )
    if u < 3.63:
        i, j = np.indices((72, 96))
        coords = contour(1 - (i + 0.5) / 36, (j - 47.5) / 47.5, 0) @ (rz(-0.46) * 0.792).T + vec(
            0.36, 0.1
        )
        development(q, u, c + coords @ basis.T)
    gain = win(u, 0.66, 23.39, 1.26, 1.55)
    if gain > 0.002:
        stone(q, u, lamp, ring, c, basis, panels, solid, mix, gain)
    turn = sideways(u)
    if turn > 0.005:
        bearer(q, u, lamp, ring, c, basis, panels, solid, mix, turn)
    t = 1.0 - s(14.73, 16.12, u)
    if t > 0.001:
        rail(
            q,
            ring - vec(0, 0.36, 0.236),
            lamp - 0.04 * Z,
            (0.16 - 0.044 * s(0.0, 2.5, u)) * t,
            RED,
            0.53,
            False,
        )
    end = ramp(21.82, 24.0, u)
    lit = 1 - end
    m = rz(0.273)
    c = vec(-1.87, 0.21, 0.0)
    g = local(q, c, m)
    lamp = lerp(m.T @ (lamp - c), vec(0, 0, 0.26), end)
    ring = lerp(m.T @ (ring - c), vec(2.70, -2.10, 0.31), end)
    if end > 0.0001:
        # The torch and the sun keep the same line of sight, even off axis.
        e = m.T @ (q.camera[0] - c)

        def behind(z):
            return lamp + (lamp - e) * ((lamp[2] - z) / (e[2] - lamp[2]))

        r = 2.6 * end
        circle(g, lerp(behind(-0.51), -Z * 0.51, s(0.91, 1.0, end)), max(0.01, r), R, 0.47, n=312)
        rim(
            g,
            lerp(behind(-0.34), -Z * 0.34, s(0.91, 1.0, end)),
            r + 0.164 * end,
            0.022 * end,
            CREAM,
            0.56,
        )
        rail(g, [-9.4 * end, -2.56, 0.1], [3.36 * end, -2.56, 0.12], 0.202 * end)

    red(g, lamp, 0.217 + 0.011 * lit - 0.061 * (1 - s(0.0, 1.72, u)))
    white(g, ring, 0.331 + 0.024 * s(0, 2.53, u) + 0.031 * s(15.53, 17.74, u) - 0.042 * end)
    q.add(g)
    q.uniforms["alarm"] = 0.035 + 0.029 * gain
