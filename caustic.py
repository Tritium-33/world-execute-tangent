"""The source on a circular mirror and the unseen focus of an ellipse.

All angular calculations take place in a single physical plane.  The affine
maps here are just camera moves and rigid changes of coordinates.  Negative
times in the first shot carry the last trace in from the inference scene.
"""

from syntax import *
from dynamics import level

A = 4.88
E = 0.742
B = A * sqrt(1.0 - E**2)
FOCUS = A * E * X
PERIOD = 8.0
OMEGA = T / PERIOD
PERI = 5.0  # beat 421, 429, 437. The camera tracks the last return.
HANDOVER = 28.97
PIN = -0.19 * Y
BONE = V([1.0, 0.849, 0.681])
BURN = V([1.0, 0.134, 0.037])


def mean_anomaly(t):
    """Time in beats relative to 416."""
    return (np.asarray(t) - PERI) * OMEGA


def anomaly(t):
    mean = mean_anomaly(t)
    turn = (mean + pi) % T - pi
    angle = turn + 0.85 * E * np.sign(np.sin(turn))
    for _ in range(6):
        angle -= (angle - E * np.sin(angle) - turn) / (1.0 - E * np.cos(angle))
    return angle + (mean - turn)


def position(t):
    angle = anomaly(t)
    return grid(A * np.cos(angle), B * np.sin(angle), 0.0)


def velocity(t):
    angle = anomaly(t)
    de = OMEGA / (1.0 - E * np.cos(angle))
    return grid(-A * np.sin(angle) * de, B * np.cos(angle) * de, 0.0)


def chords(theta):
    """Unit mirror. Source at X. Find both hits by the law of reflection."""
    p = radial(theta)
    incident = p - X
    v = incident - 2.0 * (p * incident).sum(1)[:, None] * p
    # |X→P| = |P→Q| by reflection in the radius OP.
    return p, p + v


@lru_cache(8)
def family(count):
    theta = (np.arange(count) + 0.5) * (T / count)
    return (theta, *chords(theta))


def orbit_pose(t):
    """One camera track. The ellipse and its focus never change in object space."""
    roll, tilt, az, x, y, z = glide(
        t,
        [
            (-0.125, 0.258, pi / 2, 0.0, -0.08, 0.246, 0.0),
            (0.0, 0.258, pi / 2, 0.0, -0.08, 0.246, 0.0),
            (1.75, 0.288, 0.54, -0.03, -0.12, 0.295, -0.25),
            (3.72, 0.295, 0.0, 0.0, -0.394, 0.10, -0.05),
            (6.18, 0.295, 0.0, 0.0, -0.394, 0.10, -0.05),
            (8.18, 0.316, -0.158, -0.073, -0.405, 0.21, 0.1),
            (10.9, 0.465, -0.60, -0.43, -0.872, 0.499, 0.924),
            (12.0, 0.527, -0.845, -0.688, -1.314, 0.262, 1.685),
            (13.0, 0.574, -1.05, -0.83, -1.725, -0.888, 2.264),
            (14.17, 0.596, -1.029, -0.938, -2.154, -0.86, 1.648),
            (17.12, 0.535, -0.694, -0.497, -0.818, 0.053, -0.307),
            (20.28, 0.268, -0.284, -0.083, -0.426, 0.245, -0.186),
            (22.08, 0.21, -0.18, 0.0, -0.48, 0.24, -0.273),
            (24.77, 0.147, 0.04, 0.04, -0.225, 0.145, -0.535),
            (27.86, 0.113, 0.186, 0.076, -0.164, 0.11, -0.767),
        ],
    )
    m = rz(roll) @ ry(az) @ rx(tilt)
    follow = s(25.12, 28.484, t)
    return lerp(vec(x, y, z), PIN - m @ position(t), follow), m


def mirror_pose(t):
    """The final chord and the first edge-on ellipse share their emitting point."""
    roll, tilt, spin, radius, dx, dy, dz = glide(
        t,
        [
            (-1.97, 0.213, -1.109, -0.44, 6.63, -2.853, -0.692, -2.459),
            (0.2, 0.292, -1.026, -0.647, 6.20, -1.32, -0.298, -1.947),
            (1.62, 0.299, -0.736, -1.094, 5.33, 0.12, 0.26, -1.38),
            (3.79, 0.181, 0.0, -0.5 * pi, 4.072, 1.296, 0.684, 0.0),
            (7.65, 0.174, 0.0, -0.5 * pi, 4.098, 1.309, 0.692, 0.0),
            (9.97, 0.162, 0.031, -1.598, 3.96, 0.663, 0.479, -0.284),
            (11.63, 0.115, 0.213, -1.841, 3.938, -0.382, 0.291, -0.118),
            (13.19, 0.181, 0.985, -2.678, 4.33, -0.098, 0.32, 0.12),
            (14.95, 0.258, 1.498, -3.173, 4.589, -0.08, 0.246, 0.0),
            (16.0, 0.258, pi / 2, -3.436, 4.619, -0.08, 0.246, 0.0),
            (16.125, 0.258, pi / 2, -3.436, 4.619, -0.08, 0.246, 0.0),
        ],
    )
    if t > 14.51:
        p = position(t - 16.0)
        converge = s(14.51, 15.92, t)
        radius = lerp(radius, np.linalg.norm(p), converge)
        spin = lerp(spin, atan2(p[1], p[0]) - T, converge)
    orient = rz(roll) @ rx(tilt) @ rz(spin)
    # The bottom quarter-line of the lens is reserved for pixel lyrics.
    center = vec(dx, dy + 0.186 * win(t, 0.217, 11.08, 2.04, 2.67), dz)
    if t < 0.13:
        from duet import locus

        last = rz(0.181) @ locus(4.0, True)
        center = lerp(last - radius * orient[:, 0], center, s(-1.97, 0.13, t))
    return center, orient, radius


def radius_at(t):
    return 0.232 + 0.071 * level(416.0 + t) + 0.027 * knock(t, 2.0)


def instrument(g, r, t, weight):
    """The register is cut by the chord lengths, not a decorative clock face."""
    if weight < 0.0004:
        return
    theta, p, q = family(288)
    u = np.linalg.norm(q - p, axis=1) * 0.5
    # Tangent / radius / depth. The slats are extruded away from the light.
    pulse = np.exp(-14.0 * (1 - np.cos(theta + 1.17 * t)))
    red_band = (0.06 + 0.16 * u + 0.22 * pulse) * weight
    colors = np.where((np.arange(len(p)) % 24 == 0)[:, None], BONE, V(RED))
    heights = 0.079 + 0.257 * u
    depths = 0.098 + 0.492 * u
    edges = np.cross(p, Z)
    rot = np.stack((edges, p, np.broadcast_to(Z, p.shape)), 2)
    bars(
        g,
        p * (r + 0.133 + 0.5 * heights)[:, None] - (0.55 * depths + 0.016)[:, None] * Z,
        grid(0.909 * r * T / len(theta), heights, depths),
        rot,
        colors * red_band[:, None],
        0.42,
    )
    # The first surface is always the analytic circle. Lip and recess extend outside it.
    rim(g, -0.058 * Z, r + 0.041, 0.079, V(RED) * weight * 0.485, 0.571, depth=0.104)
    rim(g, -0.004 * Z, r + 0.015, 0.025, BONE * weight, 0.309, depth=0.023)
    rim(g, -0.236 * Z, r + 0.118, 0.054, V(CR) * weight, 0.45, depth=0.29)
    rim(g, -0.717 * Z, r + 0.122, 0.083, V(RED) * weight * 0.297, 0.404)
    # Sparse datum marks land on individual angles. Each fourth pair marks a return.
    major = np.arange(0, len(p), 4)
    a = p[major]
    tail = heights[major] * np.where(major % 24 == 0, 1.45, 0.53)
    wires(
        g, a * (r + 0.144), a * (r + 0.144 + tail)[:, None], 0.019, 0.014, BONE, weight * 0.412, 5
    )
    phi = 2.0 * pi / 3
    for j in range(3):
        low = phi * j + 0.038
        rim(
            g,
            -0.37 * Z,
            r + 0.655,
            0.012,
            BONE * 0.326 * weight,
            0.635,
            low=low,
            high=low + phi * 0.924,
            depth=0.015,
        )
    # At the point source the two circumferential index marks match the last shot.
    g.box([r + 0.186, 0.121, 0.031], [0.344, 0.066, 0.04], BONE * weight, 0.722)
    g.box([r + 0.141, -0.052, 0.031], [0.253, 0.046, 0.04], BONE * weight, 0.722)


def fold(g, radius, t, strength):
    """Sample an additive bundle of reflected rays around its geometric fold.

    For the family P(theta) + u (Q(theta)-P(theta)) the Jacobian vanishes
    at u=1/3.  Samples are taken on both sides of this point along every ray.
    No heart primitive, mask, lookup texture or pre-drawn outline is used.
    """
    if strength < 0.0001:
        return
    theta, p, q = family(3072)
    k = s(1.18, 4.58, t)
    energy = sw(-0.071, 0.067, k * 1.09 - np.abs(theta - pi) / pi)
    # A thin band of the fan gets a second, brighter pass.
    crest = np.exp(-17 * (1 - np.cos(theta - 2.13 * t)))
    power = energy * strength * (0.90 + 0.43 * crest)
    # Exposure and sampling width fall with the derivative of the polar
    # curve. This limits the brightness where both rays meet at the cusp.
    # A fixed low-discrepancy shift avoids neatly stacked point rings.
    speed = np.abs(np.cos(theta / 2.0))
    power *= np.maximum(speed, 0.036) ** 0.807
    strata = (np.arange(len(p))[:, None] * 0.61803398875) % 1.0
    for n, span, tint, r0, flux in [
        (14, 0.114, V(RED), 0.087, 0.197),
        (7, 0.029, BONE, 0.053, 0.672),
    ]:
        u = (
            ((np.arange(n) + strata) / n * 2.0 - 1.0)
            * span
            * (0.087 + 0.913 * speed[:, None] ** 0.81)
        )
        rays = p[:, None, :] + (q - p)[:, None, :] * (1.0 / 3.0 + u[:, :, None])
        g.beads((rays * radius).reshape(-1, 3), tint, r0, np.repeat(flux * power, n))


def waves(g, r, t):
    """Launch the first ray, expose the family, close back to one reflected path."""
    theta, p, q = family(192)
    level0 = win(t, -0.04, 14.545, 3.416, 2.165)
    fan = sw(-0.126, 0.214, 1.22 * level0 - np.abs(theta - pi) / pi)
    signs = np.arange(len(p))
    intensity = (0.057 + 0.086 * (signs % 8 == 0)) * fan * level0
    incoming = signs[::4]
    u = p * r - 0.009 * Z
    wires(
        g,
        np.broadcast_to(X * r, (len(incoming), 3)),
        u[incoming],
        0.005,
        0.004,
        RED,
        intensity[incoming] * 0.4,
        5,
    )
    wires(g, u, q * r - 0.009 * Z, 0.008, 0.005, BURN, intensity, 5)
    g.beads(u, BONE, 0.042, fan * level0 * 0.4)
    fold(g, r, t, win(t, 1.476, 13.946, 2.81, 2.318))
    # Follow one reflected ray all the way around the mirror. The glint
    # traces the point of contact rather than an independent animation.
    glow = win(t, 3.27, 12.12, 0.69, 1.62)
    if glow > 0.001:
        phi = 2.13 * t
        a, b = chords(V([phi]))
        meet = (2 * a[0] + b[0]) * (r / 3)
        g.bar(X * r, a[0] * r, 0.011, 0.009, V(RED) * glow, 0.81, 5)
        g.bar(a[0] * r, b[0] * r, 0.018, 0.014, BONE * glow, 0.698, 5)
        g.beads(
            np.stack([a[0] * r, b[0] * r, meet]),
            BONE,
            [0.124, 0.096, 0.187],
            glow * V([1.7, 1.1, 1.68]),
        )
    # The highlighted ray is the one carrying the formula on its extension.
    phi = 4 * pi / 3
    for j, h in enumerate([phi, T - phi, pi, 1.51 * pi, 1.223 * pi]):
        t0 = t + 1.647 - j * 0.62
        arrive = s(-0.17, 0.825, t0)
        reflect = s(0.85, 1.837, t0)
        gain = win(t0, -0.17, 15.75 - j * 0.59, 0.68, 1.09)
        if gain < 0.001:
            continue
        a, e = chords(V([h]))
        hit = a[0] * r
        end = e[0] * r
        carrier = 1 if j == 0 else 0.59
        w = carrier * (0.026 - 0.017 * s(1.46, 4.51, t0))
        beam = gain * carrier * (1.0 - 0.926 * s(2.57, 4.18, t0) + 0.364 * s(10.19, 12.44, t0))
        p1 = lerp(X * r, hit, arrive)
        p2 = lerp(hit, end, reflect)
        g.bar(X * r, p1, w, 0.008, V(RED) * beam, 0.735, 5)
        if reflect > 0.001:
            g.bar(hit, p2, w * 1.142, 0.009, BONE * beam, 0.854, 5)
        g.beads(
            np.stack([hit, end, p2 if reflect > 0.001 else p1]),
            W,
            [0.157, 0.089, 0.226],
            beam * V([arrive, reflect, 1.0]),
        )
        # A travelling spark on each of the first three physical rays.
        if j < 3 and reflect > 0.95:
            z = (t0 * 0.573) % 1.0
            spot = lerp(X * r, hit, 2 * z) if z < 0.5 else lerp(hit, end, 2 * z - 1.0)
            g.beads(spot[None], BONE, 0.098, beam * 2.4)


def engraved_equation(g, r, t):
    # The polar origin is the cusp (-R/3,0), with +x toward the source. The
    # coefficient 2R/3 is the actual distance from the cusp to O, doubled.
    fade = win(t, 2.19, 7.98, 1.317, 1.14)
    if fade < 0.001:
        return
    p, q = chords(V([4 * pi / 3]))
    pt = p[0] * r
    u = unit(q[0] - p[0])
    m = np.stack((u, np.cross(Z, u), Z), 1)
    h = local(g, pt + 0.375 * Z, m)
    h.bar([-0.598, 0, 0.0], [-4.745, 0, 0.0], 0.023, 0.022, V(RED) * fade, 0.91, 5)
    h.bar([-4.745, 0.0, 0.0], [-4.398, 0.0, 0.0], 0.084, 0.044, BONE * fade, 0.95, 5)
    label(
        h,
        "3r = 2R(1 + cos θ)",
        [-2.62, 0.36, 0.0],
        0.358,
        BONE,
        font="mark",
        width=3.82,
        alpha=fade,
        reveal=s(2.2, 3.827, t),
    )
    g.add(h)


def proof(q, t):
    """t=0 is beat 400. The sight line sweeps from glancing to normal and back."""
    camera = s(-1.97, 0.15, t)
    q.cam(
        0.51 * (1 - camera),
        0.0,
        lerp(13.0, VIEW, camera),
        0.0,
        0.23 * (1 - camera),
        0.0,
        0.0,
        41.0 - camera,
    )
    center, m, r = mirror_pose(t)
    g = local(q, center, m)
    if t < 0.12:
        from duet import locus

        trace0 = locus(np.linspace(0.0, 4.0, 181), True) @ rz(0.181).T
        shift = s(-1.97, 0.12, t)
        if shift < 0.994:
            trail = lerp(trace0, np.broadcast_to(center + r * m[:, 0], trace0.shape), shift**2)
            chain(
                q,
                trail - Z * 0.141,
                0.021,
                0.019,
                V(RED) * (1.0 - shift) * s(-1.97, -1.71, t),
                0.571,
                5,
            )
    weight = win(t, -1.95, 15.803, 3.235, 1.822) * (1.0 - 0.47 * win(t, 2.206, 12.884, 2.11, 1.59))
    instrument(g, r, t, weight)
    if -1.875 < t < 14.8:
        waves(g, r, t)
    engraved_equation(g, r, t)
    q.add(g)
    # The nascent orbital plane is edge-on, on the same diagonal.
    if t > 15.22:
        point, axes = orbit_pose(0.0)
        orbit_edge = local(q, point, axes)
        ellipses(orbit_edge, 0.0, s(15.22, 16.0, t))
        q.add(orbit_edge)
    emitter = center + r * m[:, 0]
    if t > 7.824 and t < 12.212:
        # The cursor can cross the mirror. The source illuminating it cannot.
        pos = glide(
            t,
            [
                (7.824, 0.46, 1.49, 0.73),
                (9.07, 1.22, 0.51, 0.73),
                (10.36, 2.42, 1.73, 0.73),
                (10.77, 2.57, 1.66, 0.73),
                (11.04, 2.47, 1.66, 0.73),
                (11.63, 5.32, 2.49, 0.73),
                (12.212, 9.67, 3.17, 0.73),
            ],
        )
        q.mouse_at(pos, win(t, 7.824, 12.212, 0.518, 0.277), 1.0, click=bang(t, 10.48))
    k = s(14.1, 15.994, t)
    size = lerp(0.186 + 0.019 * level(400.0 + t), radius_at(t - 16.0), k)
    from_trace = 0.252 * (1.0 - s(13.418, 14.08, t + 16.0))
    red(q, emitter, lerp(from_trace, size, s(-1.97, -1.67, t)))


@lru_cache(1)
def plate():
    """A rim indexed in mean anomaly. A stiffened ledge at every equal time."""
    ts = np.arange(256) * (PERIOD / 256.0) + 0.5
    points = position(ts)
    normal = points / V([A * A, B * B, 1.0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    speed = np.linalg.norm(velocity(ts), axis=1)
    return ts, points, normal, speed / speed.max()


def ellipses(g, t, light):
    ts, p, n, fast = plate()
    j = np.arange(len(ts))
    u = np.roll(p, -1, axis=0)
    theta = (t - ts + 4.0) % PERIOD - 4.0
    flash = np.exp(-3.27 * np.abs(theta - 0.36))
    riffle = (0.197 + 0.57 * flash + 0.058 * (j % 8 == 0)) * light
    # The three rules share the exact ellipse and differ only in axial offset.
    # At a grazing angle the height and spacing of the type become legible.
    depth = win(t, 5.71, 22.31, 5.811, 4.88)
    wires(g, p, u, 0.024, 0.020, RED, riffle + 0.146 * light, 5)
    if depth > 0.004:
        z = -(0.347 + fast) * depth
        wires(
            g, p, p + Z * z[:, None], 0.034, 0.052, RED, (0.063 * light + 0.61 * riffle) * depth, 5
        )
        # Connect the ends of the height field. Distance below the rim
        # carries speed. Engravings on the upper register mark equal time.
        edge = p + Z * z[:, None]
        wires(
            g,
            edge,
            np.roll(edge, -1, axis=0),
            0.033,
            0.027,
            RED,
            (0.198 * light + 0.512 * riffle) * depth,
            5,
        )
        g.beads(edge[::8], BONE, 0.064, 0.692 * light * depth)
        for h in (0.291, 0.379):
            wires(
                g, p - Z * h * depth, u - Z * h * depth, 0.020, 0.013, RED, riffle * depth * 0.45, 5
            )
    l = (0.036 + 0.156 * fast + 0.114 * (j % 8 == 0) + 0.148 * (j % 32 == 0))[:, None]
    wires(g, p + n * 0.048, p + n * l, 0.017, 0.015, BONE, light * (0.256 + 0.65 * flash), 5)
    g.beads(p[::8] + n[::8] * l[::8], BONE, 0.059, light * (0.36 + flash[::8]))
    # Open cross hairs. A round source here would be a second white ring.
    for v in (X, Y):
        for side in (-1.0, 1.0):
            a = FOCUS + side * v * 0.17
            b = FOCUS + side * v * (0.371 if v is X else 0.444)
            g.bar(a, b, 0.015, 0.016, BONE * light, 0.57, 5)


def sector(g, start, end, ink, illum, z, opening=0.219):
    if end - start < 1.0e-4 or illum < 0.001:
        return
    arc = position(np.linspace(start, end, 289))
    cut = arc - FOCUS
    shell = local(g, FOCUS + z * Z)
    poly(shell, np.vstack([origin, cut[::-1]]), ink * illum * 0.546, 0.24)
    chain(shell, cut, 0.067, 0.04, ink * illum, 0.82, 5)
    wires(shell, np.zeros((2, 3)), cut[[0, -1]], 0.016, 0.018, ink * illum, 0.822, 5)
    ribs = cut[::24]
    d = ribs / np.linalg.norm(ribs, axis=1)[:, None]
    wires(shell, d * opening + 0.009 * Z, ribs + 0.009 * Z, 0.009, 0.008, ink * illum, 0.293, 5)
    g.add(shell)


def areas(g, t, light):
    # The two plaques subtend very different angles. Their areas are identical.
    # During the last turn, arrest the moving sweep at aphelion, then
    # expose its counterpart at perihelion and linger on their equality.
    for beat in (1.0, 5.0, 17.0, 21.0):
        end = min(t, beat + 0.50)
        if end < beat - 0.50:
            continue
        if beat == 17.0 and t < 17.50:
            continue
        if beat < 9.0:
            a = light * win(t, beat - 0.50, 10.112, 0.765, 1.865)
        else:
            a = light * win(t, beat - 0.50, 25.944, 0.597, 1.58)
        sector(g, beat - 0.50, end, V(RED), a, -0.045)
    if t > 9.63:
        return
    # An engraved scale: dA / dt = π a b / T, and fixed units on both arcs.
    ink = win(t, 3.13, 8.46, 0.76, 1.43)
    if ink > 0.001:
        term = local(g, vec(-1.89, 1.643, 0.19))
        label(term, "dA/dt = πab/T", origin, 0.312, BONE, font="mark", width=3.08, alpha=ink)
        term.bar([-1.54, -0.252, 0], [1.54, -0.252, 0], 0.024, 0.025, V(RED) * ink, 0.63, 5)
        g.add(term)


def sweep(g, t, light, actor):
    # A radial from the empty focus and a narrow print of its swept area.
    ray = actor - FOCUS
    u = unit(ray)
    g.bar(FOCUS + u * 0.14, actor, 0.026, 0.016, V(RED) * light, 0.99, 5)
    if 8.53 < t < 17.50:
        gain = s(8.53, 10.396, t) * light
        sector(g, t - 1.0, t, V(RED), gain, -0.045)
    # These are positions at equal time intervals. The bright return near
    # periapsis is the same exposure time seen at a greater linear speed.
    delay = np.linspace(0.0, 1.792, 230)
    tail = position(t - delay)
    line = light * np.exp(-delay * 2.69)
    ink = lerp(V(RED), BONE, np.exp(-delay * 9.68)[:, None])
    chain(
        g,
        tail + 0.028 * Z,
        0.017 + 0.131 * np.exp(-delay[:-1] * 2.497),
        0.043,
        ink[:-1],
        line[:-1] * 1.3,
        5,
    )
    g.beads(tail + 0.048 * Z, ink, 0.106, line * 1.3)
    # The same thirteen timesteps, not a resampling by arc length.
    ago = np.arange(1.0, 14.0) * 0.125
    p = position(t - ago)
    v = velocity(t - ago)
    n = np.cross(v, Z)
    n /= np.linalg.norm(n, axis=1)[:, None]
    wires(
        g,
        p + 0.026 * Z - n * 0.113,
        p + 0.026 * Z + n * 0.113,
        0.017,
        0.026,
        BONE,
        0.766 * light * np.exp(-ago * 0.881),
        5,
    )


def orbit(q, t):
    """An eight-beat ellipse. No speed ramp, easing or resets of the particle."""
    q.cam(z=lerp(VIEW, 12.14, s(22.16, 28.4, t)))
    c, m = orbit_pose(t)
    actor = position(t)
    point = c + m @ actor
    visible = 1.0 - s(22.954, 27.56, t)
    if visible > 0.0005:
        g = local(q, c, m)
        ellipses(g, t, visible)
        areas(g, t, visible)
        sweep(g, t, visible, actor)
        q.add(g)
    red(q, point, radius_at(t))
