"""A tangent, a stack, an archive, a world. Twelve returns to the same point."""

from syntax import *

# Absolute times from the twelve accented vocal attacks in the reference audio.
STRIKES = (
    148.311,
    149.251,
    150.166,
    151.096,
    152.011,
    152.941,
    153.866,
    154.791,
    155.696,
    156.636,
    157.556,
    158.476,
)


def exposure(j):
    # The vocal interval is fixed. The travel, settling time and exposure all contract.
    v = j / 11.0
    return 0.271 - 0.143 * v, 0.472 - 0.207 * v


def shutter(t):
    for j, peak in enumerate(STRIKES):
        into, tail = exposure(j)
        d = t - peak
        if -into <= d < tail:
            open_ = s(-into, -into * 0.42, d) * (1.0 - s(0.485 * tail, tail, d))
            return (j + 1, d / into if d < 0 else d / tail, open_)
    return 0.0, 0.0, 0.0


def facing(q):
    eye, target, roll, fov = q.camera
    forward = unit(target - eye)
    a = unit(np.cross(forward, Y))
    b = np.cross(a, forward)
    return np.stack((a, b, -forward), 1)


def voice(q, b, opening=1.0, glow=1.0, parallax=0.0, pressure=0.0):
    # This bridge is the differential from the first refrain. Its upper surface always remains tangent.
    m = rz(0.114 + 0.058 * cos(0.089 * b)) @ ry(0.216 + parallax) @ rx(0.08 * sin(0.121 * b))
    g = local(q, origin, m)
    r = 0.414 * max(1.0, np.linalg.norm(q.camera[0]) * 0.0408) if q.b < 320 else 0.486
    width = 13.24 * opening
    y = -r * 1.21
    rail(
        g,
        [-width, y - 0.121, 0],
        [width * 0.78, y - 0.121, 0],
        0.236,
        R,
        0.69 * glow,
        False,
        False,
        0.201,
        0.662,
    )
    g.box([-0.1 * width, y - 0.256, 0.104], [width * 2.18, 0.046, 0.145], V(RED) * 0.58, 0.41)
    g.box([-0.142 * width, y + 0.006, 0.131], [width * 2.04, 0.009, 0.004], V(CREAM) * 0.63, 0.56)
    if opening > 0.32:
        j = np.arange(-74, 58)
        i = j * 0.157
        cut = np.abs(i) < width * 0.71
        j = j[cut]
        i = i[cut]
        h = np.where(j % 8 == 0, 0.117, 0.053)
        p = grid(i, y - 0.034, 0.142)
        wires(
            g,
            p,
            p - Y * h[:, None],
            0.013,
            0.018,
            np.where((j % 8 == 0)[:, None], W, OXIDE_D),
            0.45,
        )
        for side in [-1.0, 1.0]:
            for d in (0.0, 0.098, 0.196):
                g.box(
                    [side * width * 0.642 + d, y - 0.118, 0.149],
                    [0.044, 0.188, 0.011],
                    W,
                    0.77,
                    rz(-0.41),
                )
    pc = vec(-0.883 + pressure * 0.618, y - 0.121, 0.156)
    q.contact = g.M @ pc + g.p
    red(g, pc, 0.151 + 0.018 * cos(b * 1.7), 1.18, outer=True, o=m.T @ facing(q))
    # The same fully illuminated torus remains in the cavity, even on the last shutter.
    q.eye_mesh = len(q.m) + len(g.m)
    white(g, origin, r, o=m.T @ facing(q), em=1.26)
    q.film_ring = (r, 1.0)
    q.add(g)


OXIDE_D = (0.19, 0.004, 0.001)

# In the instrumental the camera pulls out of a single fork, then drops back down among the folios.
TRACK = [
    [0.0, 1.3, 0.76, 9.92, 0.17, 0.02, 0.0, 3.4, 48.0],
    [2.35, 3.26, 1.83, 11.52, 0.21, -0.19, -0.17, -6.35, 49.0],
    [4.91, 3.12, 1.397, 19.12, 0.86, -0.54, -1.3, -12.4, 56.0],
    [8.01, -2.15, -1.83, 39.98, -0.16, 0.05, 0.0, 5.1, 61.0],
    [10.86, -4.22, -0.731, 64.6, -0.34, 0.01, 0.0, 22.8, 55.0],
    [12.0, -4.32, 0.617, 68.1, -0.67, 0.16, 0.0, 25.4, 55.0],
    [15.51, -1.18, 3.14, 53.16, -1.39, -0.55, 0.0, 13.7, 51.0],
    [18.68, 3.74, 1.98, 31.31, 0.68, -0.46, -0.04, -4.92, 48.0],
    [21.5, 3.27, -2.74, 16.91, 1.38, 0.52, 0.0, -11.1, 49.0],
    [24.23, -0.81, -2.69, 10.51, 0.82, 0.134, 0.0, 1.63, 49.0],
    [26.66, -4.37, -1.17, 6.65, 0.12, 0.41, 0.0, 17.1, 53.0],
    [28.34, -3.17, 1.94, 6.16, -0.09, 0.251, 0.0, 16.4, 50.0],
    [30.24, -1.72, 1.19, 8.91, -0.27, 0.081, 0.0, 12.2, 47.0],
    [32.0, 0.0, 0.01, 13.63, 0.0, 0.0, 0.0, 0.0, 46.0],
]


def tramway(q, b):
    # Perspective ruler on the underside of the loom. Six small shuttles replay the six seizures.
    v = win(b, 0.16, 30.0, 3.4, 4.37)
    if v < 0.006:
        return
    g = local(q, origin, 0.077)
    z = np.arange(-149.0, 85.0, 0.422)
    j = np.arange(len(z))
    # The off-axis vanishing point moves freely while the object remains registered.
    for side in (-1, 1):
        x = side * 1.41
        y = -6.23 if side < 0 else 6.28
        c = grid(x, y, z)
        power = np.zeros(len(c))
        for k in range(6):
            k1 = (b - 9.51 - k * 1.73) * 7.46
            power += np.exp(-0.617 * np.abs(z - k1))
        bright = power**2
        w = 2.52 + 0.47 * (j % 9 == 0)
        col = lerp(V([0.021, 0.016, 0.024]), V([0.91, 0.061, 0.028]), (0.48 * power)[:, None])
        draw_pins(g, c, w, 0.214, 0.26, col, 0.6, 9)
        a = j % 9 == 0
        draw_pins(g, c[a] - 0.132 * side * Y, 0.96, 0.043, 0.115, PEWTER_D, 0.19, 9)
        for j0 in (-1, 1):
            xm = x + j0 * 1.27
            g.box([xm, y, -31], [0.12, 0.21, 220.1], OXIDE_D, 0.31, kind=9)
            g.box([xm, y - side * 0.12, -31], [0.019, 0.038, 220.1], V(RED) * v, 0.27, kind=11)
            t = b - 9.5
            u = np.arange(6) * 1.73
            on = sw(8.7, 13.57, b - u) * (1 - sw(18.6, 23.5, b - u))
            pts = grid(xm, y - side * 0.124, (t - u) * 7.46)
            draw_pins(g, pts, 0.077, 0.092, (0.85 + on) * on, V(W) * on[:, None], 0.66, 11)
            g.beads(pts, P, 0.388, 1.18 * on)
            a = grid(xm - j0 * 0.32, y - side * 0.128, z)
            take = power > 0.03
            draw_pins(g, a[take], 0.49, 0.043, 0.163, V(RED) * (0.86 * power[take, None]), 0.64, 11)
        if side == -1:
            pts = grid(x + 1.668, y + 0.115, z[::3])
            g.beads(pts, R, 0.055, 0.139)
    q.add(g)


PEWTER_D = (0.366, 0.329, 0.317)


def machine(q, b):
    q.cam(*glide(b, TRACK))
    q.t = b
    q.layers.extend(("vault", "leaves"))
    tramway(q, b)
    voice(q, b, 1.0, 0.85, 0.041, 0.23 + 0.36 * s(3.0, 19.0, b))
    suspended(q, b)
    if b >= 16.0:
        from imprint import press

        press(q, b + 288.0)
    q.uniforms.update(
        veil=0.84 * s(0.0, 3.0, b),
        night=0.72 + 0.264 * s(18.1, 30.0, b),
        fade=1.0 - s(28.93, 31.334, b),
        alarm=0.06 + 0.084 * knock(b, 2.0),
    )


def instant(q, num, phase):
    from orrery import exposure as assemble

    assemble(q, num, phase)


def strikes(q, b):
    t = (b + 320.0) * SCALE + ORIGIN
    if t >= 158.811:
        if t < SENTENCE:
            from ledger import countdown

            q.uniforms.update(night=1.0, alarm=0.0, fade=1.0)
            countdown(q, t)
        else:
            aftermath(q, t)
        return
    num, rel, open_ = shutter(t)
    q.uniforms.update(night=1.0, fade=open_)
    if num:
        instant(q, num, rel)


# Six suspended pairs of printing formes take the place of the unearned, complete frame.
# Their slots trace the wrong labels in depth. Only on the vocal attack do they register.
def suspended(q, b):
    build = win(b, -0.3, 31.4, 4.88, 3.74)
    if build < 0.002:
        return
    vol = s(7.0, 19.6, b)
    gather = s(18.5, 30.85, b)
    b0 = 0.18 + 0.53 * sin(b * 0.187)
    z0 = -np.arange(6) * 1.59 - 0.86
    for j in range(6):
        phase = b0 - j * (0.117 + 0.08 * vol) + 0.064 * sin(b * 0.56 - j)
        f = win(b, 0.02 + j * 0.71, 31.83 - j * 0.22, 2.96, 3.11)
        if f < 0.002:
            continue
        for side in [-1, 1]:
            # Sweeping wings, mechanically separate. Open both above and below the ring.
            a = phase + pi * 0.5 * (side - 1) + side * 0.102
            m = (
                rz(a)
                @ rx(-0.02 + 0.18 * sin(b * 0.27 + j * 0.17))
                @ ry(side * (-0.93 + 0.64 * gather))
            )
            r = 3.08 + 0.76 * j + 1.88 * vol - 2.61 * gather + 1.44 * (1 - f)
            c = rz(a) @ vec(
                r, 0.1 + 0.75 * sin(0.33 * b + j * 1.42), z0[j] + (0.67 if side < 0 else 0.0)
            )
            g = local(q, c, m)
            l = 1.77 + (0.48 * j + 0.31) * vol + 0.91 * s(2.0, 11.0, b)
            strength = build * f * (0.88 if j == 0 else 0.68 if j == 3 else 0.35)
            ox = V(RED) * strength
            # Wide red mass, one light edge and thin cross-section of the learned state.
            g.box([0.068, 1.22, 0], [0.158 + 0.174 * j / 6, l * 1.55, 0.205], ox, 0.70, kind=11)
            g.box(
                [0.013, 1.22, -0.16], [0.72, l * 1.544, 0.116], V(BLOOD) * strength, 0.27, kind=11
            )
            g.box(
                [-0.129, 0.814, 0.139],
                [0.022, l * 1.58, 0.035],
                V(W) * strength * (0.73 if j % 3 == 0 else 0.25),
                0.56,
                kind=11,
            )
            g.box([-0.156, -0.42 * l, 0.031], [0.32, 0.114, 0.27], ox, 0.71, kind=11)
            a0 = np.arange(24)
            z = np.abs(HIDDEN[j + 1, 4, 19]) * 0.16
            ext = (0.176 + z * 0.66) * f
            y = l * (a0 / 23.0 - 0.43)
            p = grid(0.216 + ext / 2, y, 0.141)
            li = 0.1 + 0.64 * np.exp(-np.abs(a0 - ((b * 3.45 - 2.3 * j) % 31)))
            col = (
                lerp(V(RED), V(W), np.where(a0[:, None] % 8 == 0, 0.86, 0)) * li[:, None] * strength
            )
            draw_pins(g, p, ext, 0.063, 0.076, col, 0.75, 11)
            strand = vec(-0.111, 1.22 + 0.775 * l, 0.0)
            g.bar(strand, strand + Y * 27.0, 0.018, 0.017, V(CREAM) * strength * 0.61, 0.71, 11)
            q.add(g)
    # Brushed diagonal on the eye side. Six short pulses travel toward the registration plane.
    for side in [-1.0, 1.0]:
        k = np.arange(6)
        u = sw(0.0, 1.0, (b - k * 0.604 - 12.1) / 13.97)
        pos = grid(side * (3.71 - 2.30 * u), side * (2.971 - 1.79 * u), -24.0 + u * 23.1)
        col = V(RED) * ((1.0 - u) * build)[:, None]
        draw_pins(q, pos, 0.048, 0.065, 1.27, col, 0.74, 11)
        q.beads(pos + Z * 0.71, W, 0.154, build * (1.0 - u))


# The final exposure is the only one in which no direct ray reaches the ring.
COUNT_TIMES = tuple(ORIGIN + (344 + j) * SCALE for j in range(6))
SENTENCE = ORIGIN + 350 * SCALE
LAST = ORIGIN + 445 * SCALE


def aftermath(q, t):
    impact = t - SENTENCE
    a = s(0.0, 0.028, impact)
    q.uniforms.update(night=1.0, fade=a)
    if a <= 0.0001:
        return
    instant(q, 13, 0.0)
    outer = 1.0 - s(0.36, 0.655, impact)
    stage = 1.0 - s(0.506, 0.782, impact)
    q.uniforms.update(
        veil=0.97 * outer,
        metal=0.035,
        alarm=0.011 * stage + 0.27 * bang(impact, 0.087, 0.088),
        press=(outer, stage),
    )
    # A dying wave runs outwards. The blind remains between the eye and the
    # torus until the background is black. The output point carries the cut.
    for p in q.ps:
        p[:, 7] *= outer
    q.letters = [(*a[:6], a[6] * outer, *a[7:]) for a in q.letters]
    for a0 in q.instances:
        a0[:, 12:15] *= np.where(a0[:, 16:17] < 4.5, stage, 1.0)


@lru_cache(None)
def departure():
    q = Frame(350.0)
    instant(q, 13, 0.0)
    p = proj(*q.camera) @ np.r_[q.contact, 1.0]
    return (p[0] / p[3] * 8, p[1] / p[3] * 4.5)
