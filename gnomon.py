"""The two appearances of the query. Each of the 20 hinges carries three leaves.

Use the trained network before the first misreading and after the sixth. An opening
in the crown lies over the point of tangency. The blades never fill this gap.
"""

from syntax import *
from dynamics import level


def normalized(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-8)


def blades(
    g,
    radius,
    version,
    ring,
    opening,
    tilt,
    phase,
    turn=0.0,
    focus=0.0,
    strike=0.0,
    dim=1.0,
    release=0.0,
):
    if opening < 0.001 or dim < 0.0001:
        return
    # One row of the measured attention matrix. The root compresses the range
    # so that the weak third head can be read even before the camera is inside.
    p = MAP[version, 1, :, -1, :].T.astype(float)
    key, head = np.indices(p.shape)
    key, head, p = key.ravel(), head.ravel(), p.ravel()
    weight = p**0.385
    j = head - 1.0
    gap = 0.815 + 0.135 * turn + 0.184 * release
    pitch = (T - gap) / 20
    a = phase - gap / 2 - pitch * (key + 0.5) + j * pitch * (0.294 - 0.042 * turn)
    u, v = radial(a), radial(a + pi * 0.5)
    view = atan2(ring[1], ring[0])
    span = radius * (1.034 + 0.016 * j + turn * 0.186 * head)
    foot = u * span[:, None] + Z * (radius * (-0.015 + j * 0.013 - turn * head * 0.154))[:, None]
    # Swing towards the visitor in the plane first. When the hinge rolls over
    # the metal face becomes the inside wall of a portico.
    angle = -0.07 + 0.53 * weight + 0.061 * j + tilt * np.sin(view - a)
    pitch0 = -0.093 - 0.39 * weight + 0.083 * j
    pitch1 = 1.733 - 0.071 * j + 0.24 * weight - 0.213 * release
    direction = lerp(pitch0, pitch1, turn)[:, None]
    lean = angle[:, None] * (1.0 - 0.86 * turn)
    axis = (u * np.cos(lean) + v * np.sin(lean)) * np.cos(direction) + Z * np.sin(direction)
    # Every key locks at once. The caps rotate all the way to face the ring.
    # The columns themselves lean in less, to keep their aisle open.
    aim = normalized(ring - foot)
    axis = normalized(lerp(axis, aim, 0.252 * focus))
    cross = normalized(v - axis * (axis * v).sum(1, keepdims=True))
    face = np.cross(axis, cross)
    twist = (
        (0.319 - 0.866 * weight + 0.581 * j) * (1 - turn)
        + (0.12 + 0.48 * j - 0.517 * weight) * turn
        + focus * (0.31 * np.sin(view - a) - 0.33 * j)
    )[:, None]
    side = cross * np.cos(twist) + face * np.sin(twist)
    front = np.cross(axis, side)
    h = radius * lerp(0.082 + 1.03 * weight, 1.342 + 1.89 * weight + 0.41 * head, turn)
    length = h * opening
    width = radius * (0.072 - 0.034 * j * (1.0 - turn) + 0.012 * weight + 0.057 * turn)
    depth = radius * (0.039 + 0.044 * turn + 0.018 * weight)
    fade = s(0.0, 0.439, opening)
    width *= fade
    depth *= fade
    M = np.stack((axis, side, front), axis=2)
    A, B, C = axis * length[:, None], side * width[:, None], front * depth[:, None]

    def plate(x, y, z, dx, dy, dz, col, lum=0.5, kind=0):
        bars(
            g,
            foot + x * A + y * B + z * C,
            grid(dx * length, dy * width, dz * depth),
            M,
            col * dim,
            lum,
            kind,
        )

    # The long reveal is blackened steel. A red ribbon is folded over the
    # leading edge and a thinner silver strip breaks at each three-way hinge.
    strength = (0.116 + 0.884 * weight)[:, None]
    tint = lerp(V([0.069, 0.026, 0.034]), V([0.69, 0.033, 0.013]), strength)
    warm = lerp(V(CR), V(HOT), strength)
    flint = lerp(V([0.061, 0.057, 0.063]), V(CREAM), strength)
    light = np.where((head == 1)[:, None], flint, warm)
    ink = lerp(tint * 1.28, tint * 0.107, turn)
    plate(0.50, 0.0, 0.0, 1.0, 1.0, 1.0, ink, 0.13)
    plate(0.536, -0.422, 0.507, 0.926, 0.154, 0.115, light, 0.41 + 0.25 * strike)
    plate(0.463, 0.334, 0.543, 0.825, 0.194, 0.204, V(BLACK), 0.02)
    plate(0.478, 0.438, 0.647, 0.913, 0.026, 0.054, flint, 0.73)
    plate(0.43, -0.52, 0.019, 0.86, 0.048, 0.86, tint * 1.18, 0.27)
    plate(0.628, 0.52, 0.019, 0.742, 0.048, 0.83, warm * (0.28 + 0.232 * strike), 0.31)
    plate(0.981, 0.059, 0.551, 0.035, 0.921, 0.137, light, 0.63)
    plate(0.914, 0.073, 0.506, 0.031, 0.661, 0.071, V(BLACK), 0.16)
    plate(0.06, 0.0, 0.511, 0.08, 1.016, 0.093, tint, 0.22)
    # A beam runs under each lintel. They become visible in edge-on views.
    plate(0.48, -0.35, -0.557, 0.968, 0.187, 0.153, warm * 0.377, 0.41)
    if turn > 0.002:
        # From the floor one sees the blind side of each extrusion. A drawn
        # return, two chamfers and a rib give it the profile of a folded leaf.
        plate(0.482, 0.311, -0.518, 0.938, 0.268, 0.087, V([0.037, 0.022, 0.028]), 0.11)
        plate(0.498, -0.03, -0.551, 0.987, 0.043, 0.113, flint * 0.213, 0.197)
        plate(0.484, 0.452, -0.586, 0.89, 0.026, 0.057, warm * 0.44, 0.543)
        plate(0.51, -0.534, -0.298, 0.94, 0.072, 0.092, flint * 0.23, 0.247)
        for station in (0.064, 0.415, 0.836):
            plate(station, 0.04, -0.551, 0.009, 1.077, 0.128, V([0.142, 0.025, 0.026]), 0.187)
            plate(station - 0.006, 0.04, -0.624, 0.0018, 1.077, 0.017, warm * 0.268, 0.539)
    top = foot + A + 0.71 * C
    g.beads(top, light, radius * (0.019 + 0.032 * weight), dim * opening * (0.36 + strike + weight))
    if turn <= 0.75:
        # Fine cuts in the long leaves terminate at their sampled value.
        k = np.arange(13)
        f = (0.136 + k * 0.054)[:, None, None]
        start = foot + A * f + B * -0.328 + C * 0.566
        end = start + (0.149 + 0.126 * (k % 3 == 0))[:, None, None] * B
        tint = np.broadcast_to(flint, start.shape)
        wires(
            g,
            start.reshape(-1, 3),
            end.reshape(-1, 3),
            radius * 0.0027,
            radius * 0.002,
            tint.reshape(-1, 3) * dim * (1.0 - turn / 0.75),
            0.834,
            5,
        )
    if turn > 0.035:
        # Glazing bars. Their spacing is fixed in object space, so that at
        # grazing angles separated blades read as one surface with deep relief.
        k = np.arange(23)
        f = (0.128 + k * 0.032)[:, None, None]
        start = foot + A * f + B * -0.242 + C * 0.533
        end = start + (0.164 + 0.241 * (k % 4 == 0))[:, None, None] * B
        tone = np.broadcast_to(flint * (0.172 + 0.3 * strike), start.shape)
        wires(
            g,
            start.reshape(-1, 3),
            end.reshape(-1, 3),
            0.0036 * turn * radius,
            0.0021 * radius,
            tone.reshape(-1, 3) * dim,
            0.46,
            5,
        )
        # Cut the same register into the back, right where the transmitted
        # light dies. The ribs are repeated across depth, never screen space.
        back = foot + A * f - 0.596 * C + 0.083 * B
        end = back + (0.107 + 0.142 * (k % 4 == 0))[:, None, None] * B
        tone = np.broadcast_to(light * (0.127 + 0.46 * strike), start.shape)
        wires(
            g,
            back.reshape(-1, 3),
            end.reshape(-1, 3),
            0.0021 * turn * radius,
            0.0019 * radius,
            tone.reshape(-1, 3) * dim,
            0.534,
            5,
        )
        # A secondary face rotates on each column. Its normal actually points
        # at the ring at the end of the movement.
        joint = foot + 0.378 * A + 0.68 * C
        normal = normalized(lerp(front, normalized(ring - joint), focus))
        lateral = normalized(side - (side * normal).sum(1, keepdims=True) * normal)
        upright = np.cross(lateral, normal)
        basis = np.stack((upright, lateral, normal), 2)
        bars(
            g,
            joint,
            grid(radius * 0.147, width * 0.77, depth * 0.40 * turn),
            basis,
            V([0.025, 0.022, 0.036]) * dim,
            0.18,
        )
        eye = joint + normal * depth[:, None] * 0.218
        bars(
            g,
            eye,
            grid(radius * 0.016 * turn, width * 0.59, depth * 0.04),
            basis,
            light * dim,
            0.584 + strike,
            5,
        )
        g.beads(eye, HOT, 0.137 * radius * turn, strike * dim * (weight + 0.85))
        if strike > 0.002:
            # Twenty groups, each split into three fibres. All terminate
            # on the same hollow centre. The scores govern brightness.
            end = lerp(eye, ring, strike)
            wires(
                g,
                eye,
                end,
                0.00149 * radius,
                0.00143 * radius,
                lerp(light, V(CREAM), 0.196) * (0.29 + 0.72 * strength) * dim,
                0.712 * strike,
                5,
            )


def structure(
    g,
    r,
    version,
    follower,
    opening,
    tilt,
    phase,
    turn=0.0,
    focus=0.0,
    strike=0.0,
    dim=1.0,
    release=0.0,
):
    """A central diaphragm and a continuous ring-bearing under the 60 leaves."""
    blades(g, r, version, follower, opening, tilt, phase, turn, focus, strike, dim, release)
    gap = 0.815 + 0.135 * turn + 0.184 * release
    low, high = phase + gap * 0.5, phase + T - gap * 0.5
    if opening * dim < 0.001:
        return
    light = dim * opening
    rim(
        g,
        -0.048 * r * Z,
        1.042 * r,
        0.078 * r * opening,
        V(SHADE) * light,
        0.204,
        low,
        high,
        depth=0.062 * r,
    )
    rim(g, 0.014 * r * Z, r * 1.021, 0.011 * r * opening, V(RED) * light, 0.68, low, high)
    rim(g, 0.028 * r * Z, r * 1.012, 0.0045 * r * opening, V(W) * light, 0.886, low, high)
    k = np.arange(20)
    bearing = radial(phase - gap / 2 - (k + 0.5) * (T - gap) / 20)
    g.beads((bearing * 1.015 + 0.061 * Z) * r, CREAM, 0.034 * r * opening, 0.841 * light)
    if turn > 0.025:
        # Return flanges at three radii. Most of these circles are off-screen.
        for j in range(3):
            p = Z * r * (-0.039 - 0.154 * j * turn)
            size = r * (1.065 + turn * (0.18 * j))
            rim(
                g, p, size, 0.046 * r * turn, V(CHAR) * dim, 0.12, low, high, depth=0.177 * r * turn
            )
            rim(g, p + 0.09 * r * turn * Z, size, 0.0087 * r * turn, V(RED) * dim, 0.76, low, high)


def shadow(g, radius, crossing, dark, theta=0.055):
    # Exact intersection of two discs. Restrict the black mask to the receiver
    # so it never severs the narrow slats outside the rim.
    d = lerp(2.217, 0.017, crossing)
    if d >= 2.0:
        return
    limit = np.arccos(0.5 * d)
    t = np.linspace(-limit, limit, 158)
    a = radial(t + theta) - pol(d, theta)
    b = radial(t + theta + pi)
    lens = np.concatenate([a, b], axis=0)
    poly(g, lens * radius + 0.005 * Z, [0.0013, 0.0014, 0.0023], 0.006)
    if dark < 0.999:
        chain(
            g,
            a * radius + 0.012 * Z,
            0.0044 * radius * (1.0 - dark),
            0.003,
            V(W) * (1.0 - dark),
            0.57,
        )


def hub(g, dot, r, flare):
    if flare > 0.001:
        circle(g, dot - 0.089 * Z, r * (1.26 + flare * 0.487), BLACK, 0.04, n=92)
        rim(
            g,
            dot - 0.067 * Z,
            r * 1.84,
            r * 0.028 * flare,
            V(CREAM) * flare,
            0.64,
            -0.39,
            2.31,
            depth=0.013,
        )
    red(g, dot, r)


def witness(q, u):
    open_ = ramp(0.05, 2.788, u)
    crossing = ramp(0.837, 5.979, u)
    dark = ramp(4.936, 6.52, u)
    align = ramp(6.486, 8.0, u)
    q.cam(
        *glide(
            u,
            (
                (0.0, 0.0, 0.0, 13.62, 0.0, 0.0, 0.0, 0.0, 40.0),
                (2.95, -1.37, -0.57, 11.924, -0.46, 0.02, 0.0, -3.0, 42.0),
                (5.79, 0.42, 0.16, 11.12, -0.714, 0.11, -0.05, 0.3, 41.0),
                (6.63, 0.21, 0.14, 11.751, -0.49, 0.01, -0.03, 1.56, 41.0),
                (8.0, -1.17, 0.42, 13.0, 0.0, -0.24, 0.0, 3.0, 40.0),
            ),
        )
    )
    m = rz(0.273 - 0.003 * align)
    centre = lerp(vec(-1.87, 0.21, 0.0), vec(0.0, -0.31, 0.0) + m @ Y * 2.56, align)
    g = local(q, centre, m)
    cover = 1.0 - s(6.6, 7.69, u)
    a = local(g, -Z * 0.51, I * max(0.0001, cover))
    r = 2.6
    # The ring stops twice, much as it did in the first recorded gesture.
    x = 2.7 - 1.83 * s(0.01, 2.77, u) + 0.61 * s(3.25, 3.985, u) - 1.48 * s(4.14, 6.14, u)
    ring = vec(x, -2.1 + 0.219 * align, 0.31 + 0.107 * align)
    angle = atan2(ring[1], ring[0])
    phase = -0.113 + angle * 0.94
    circle(a, origin, r, R, 0.47, n=312)
    rim(a, 0.17 * Z, r + 0.164, 0.022 * (1.0 - open_), CREAM, 0.56)
    structure(a, r, 0, ring + 0.51 * Z, open_ * (1.0 - dark), 0.42 * open_, phase, dim=1.0 - dark)
    if crossing > 0.0001:
        # Keep this near-coplanar with the emitting face. At totality the
        # trailing sliver is physically left exposed rather than overprinted.
        shadow(a, r, crossing, dark)
    rim(a, 0.037 * Z, r - 0.009, 0.009 * dark, V(WHITE) * dark, 0.697, -0.961, 1.02, depth=0.009)
    if cover > 0.001:
        g.add(a)
    dot = vec(0.0, -2.532 * align, 0.26 + 0.026 * align)
    hub(g, dot, 0.217 + 0.029 * align, open_ * (1.0 - dark))
    silence = s(5.21, 6.34, u) * (1.0 - s(6.67, 7.89, u))
    start = vec(-9.4 + 3.61 * align, -2.56, 0.1 * (1 - align))
    end = vec(3.36 + 2.43 * align, -2.56, 0.12 * (1 - align))
    rail(
        g,
        start,
        end,
        (0.202 + 0.108 * align) * (1 - 0.95 * silence),
        V(RED) * (1.0 - 0.99 * silence),
        rule=align > 0.52,
        active=1.0 - silence,
    )
    white(g, ring, 0.344 + 0.053 * align)
    q.add(g)
    q.uniforms.update(alarm=(0.049 + 0.14 * open_) * (1 - dark), night=0.67 * dark * (1 - align))
