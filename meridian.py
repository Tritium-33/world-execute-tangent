"""The support line becomes the edge of a folded sundial, then a pendulum."""

from syntax import *


def plate_light(g, r, start, stop, face, power, z):
    if stop - start < 0.0001:
        return
    angle = np.linspace(start, stop, 150)
    d = radial(angle)
    span = np.linspace(0.003, 1.0, 17)
    corners = d[None] * (span[:, None, None] * r) + z * Z
    corners[..., 1] *= 0.864
    skin(g, corners, V(face) * power, 0.157)


def edge(g, r, width, tone, power, start=0.038, stop=pi - 0.038, z=0.024):
    if width < 0.001 or stop - start < 0.001:
        return
    d = radial(np.linspace(start, stop, 202))
    d[:, 1] *= 0.864
    chain(g, d * r + z * Z, width, 0.027, V(tone) * power, 0.547)


def trace(angle, r, z=0.0):
    return vec(r * cos(angle), r * 0.864 * sin(angle), z)


def facet(g, x, face, active, size, name):
    if size < 0.001:
        return
    m = local(g, origin, rx(0.592 * (1 - active)))
    p = vec(0.121 * x, -0.196, -0.104)
    q = vec(size * 5.673 * x, -0.196, -0.104)
    a = vec(size * 5.022 * x, -0.196 - 1.389 * size, -0.104)
    b = vec(size * 1.831 * x, -0.196 - 1.389 * size, -0.104)
    poly(m, [p, q, a, b], V(face) * (0.23 + 0.77 * active), 0.165)
    m.bar(q, a, 0.034 * size, 0.098, V(RED) * size, 0.49)
    m.bar(a, b, 0.046 * size, 0.183, V(SHADE) * size, 0.33)
    m.bar(
        a - Y * 0.047,
        b - Y * 0.047,
        0.014 * size,
        0.067,
        V(CREAM) * (0.117 + 0.517 * active),
        0.361,
    )
    label(
        m,
        name,
        vec(x * 3.389 * size, -0.196 - 0.714 * size, -0.055),
        0.869 * size,
        CREAM,
        font="narrow",
        width=1.417 * size,
        light=0.569 + 0.681 * active,
        alpha=0.239 + 0.761 * active,
    )
    g.add(m)


def day(q, u):
    # Start on the F/M lever and finish on the S/M lever, at the same points
    # on the same edge. Both the edge and the camera rotate during the handover.
    q.cam(
        *glide(
            u,
            (
                (0.0, 1.19, 0.42, 12.17, 0.0, -0.24, 0.0, 0.0, 40.0),
                (1.82, -2.12, -3.681, 11.77, 0.83, 0.487, 0.0, 1.3, 43.0),
                (3.47, -2.941, -5.732, 10.787, 0.211, 0.45, 0.24, 3.58, 46.0),
                (4.87, 0.383, -6.383, 10.31, -0.23, 0.711, 0.079, 7.6, 47.0),
                (6.362, 2.971, -3.95, 10.844, -0.96, 0.821, -0.169, 3.7, 44.0),
                (8.0, -1.17, 0.42, 13.0, 0.0, -0.24, 0.0, 3.0, 40.0),
            ),
        )
    )
    enter = ramp(0.015, 1.666, u)
    clear = ramp(6.584, 8.0, u)
    lift = enter * (1.0 - clear)
    noon = ramp(4.031, 5.502, u)
    angle = 0.37 - 0.118 * enter + 0.018 * clear
    g = local(q, vec(0.0, -0.31, 0.0) + vec(0.0, -0.318 + 0.483 * noon, -0.076) * lift, rz(angle))

    def sun(t):
        return 0.193 + 2.738 * s(1.19, 7.21, t)

    alpha = sun(u)
    beta = sun(u + lerp(-0.913, 0.931, noon))
    home = vec(2.721 * (1.0 - clear), 0.679, 0.417)
    base = vec(2.721 * (1.0 - clear), 0.028, 0.286)
    ring = lerp(home, trace(alpha, 4.77, 0.464), lift)
    point = lerp(base, trace(beta, 4.137, 0.257), lift)
    if lift > 0.0005:
        scale = 5.51 * lift
        # Only the receiving face goes ivory. The angular boundary of the
        # exposed stock is set by the actual shadow tip, not a full-frame fade.
        low = max(0.016, beta - 0.736)
        high = min(pi - 0.016, beta + 0.736)
        plate_light(g, scale, 0.018, pi - 0.018, [0.019, 0.017, 0.024], 1.0, -0.195)
        plate_light(
            g,
            scale,
            low,
            high,
            lerp(V([0.746, 0.626, 0.474]), V([0.361, 0.013, 0.006]), noon),
            0.93,
            -0.143,
        )
        # A narrow, deep red umbra follows its source until the flip. The
        # second line is the direction the visitor actually chose.
        plate_light(
            g,
            scale,
            max(low, beta - 0.145),
            min(high, beta + 0.145),
            lerp(V([0.107, 0.006, 0.006]), V([0.016, 0.008, 0.009]), noon),
            1.0,
            -0.108,
        )
        end = trace(beta, scale, 0.008)
        ref = trace(alpha, scale, 0.022)
        poly(
            g,
            [origin, trace(beta - 0.029, scale, 0.027), trace(beta + 0.029, scale, 0.027)],
            V(HOT) * lift,
            0.771,
        )
        g.bar(origin, ref, 0.044 * lift, 0.028, V(WHITE) * (0.73 + 0.162 * noon), 0.635)
        edge(g, scale, 0.056 * lift, RED, 0.631, z=-0.137)
        edge(g, scale + 0.098, 0.012 * lift, CREAM, 0.601, z=-0.109)
        edge(g, scale * 0.811, 0.016 * lift, CREAM, 0.23, z=-0.061)
        edge(g, scale * 0.818, 0.036 * lift, SHADE, 0.58, z=-0.077)
        # The edge has returns over a blackened channel. The dial can be
        # seen almost edge-on for an instant, as the shadow passes the hinge.
        edge(g, scale + 0.016, 0.084 * lift, SHADE, 0.561, z=-0.229)
        edge(g, scale + 0.014, 0.034 * lift, RED, 0.384, z=-0.327)
        edge(g, scale - 0.031, 0.009 * lift, W, 0.816, z=-0.092)
        i = np.arange(1, 72, 2)
        ribs = radial(i * pi / 72.0)
        ribs[:, 1] *= 0.864
        wires(
            g,
            ribs * (scale + 0.066) - 0.167 * Z,
            ribs * (scale + 0.066) - 0.351 * Z,
            0.036 * lift,
            0.027 * lift,
            V(RED) * 0.68,
            0.314,
        )
        # The cut marks run only along the raised edge of the sector.
        i = np.arange(1, 72)
        a = i * pi / 72.0
        k = radial(a)
        k[:, 1] *= 0.864
        p = k * scale + 0.063 * Z
        h = np.where(i % 6 == 0, 0.346, 0.104)[:, None] * lift
        wires(
            g,
            p,
            p - k * h,
            0.019 * lift,
            0.017,
            np.where(((a > low) & (a < high))[:, None], V(BLACK), V(W) * 0.84),
            0.542,
            5,
        )
        edge(g, scale * 0.968, 0.021 * lift, RED, 0.937, low, high, 0.05)
        # Triangular gnomon projecting out of the engraving plane, split down
        # the middle. At noon the dark reverse comes round to the front.
        hinge = vec(0.0, 0.01, 0.123)
        peak = hinge + lift * vec(0.849 * (1.0 - 2.0 * noon), 1.38, 2.517)
        toe = hinge + Y * (2.163 * lift)
        wing = hinge + X * ((1.0 - 2 * noon) * 1.029 * lift)
        poly(g, [hinge, toe, peak], V([0.031, 0.009, 0.016]), 0.018)
        poly(g, [hinge, peak, wing], V(RED), 0.269)
        poly(g, [wing, peak, toe], lerp(V(CR), V([0.042, 0.008, 0.012]), noon), 0.217)
        g.bar(peak, toe, 0.046, 0.077, V(RED) * lift, 0.453)
        g.bar(hinge, peak, 0.045, 0.065, V(CREAM) * lift, 0.597)
        g.bar(wing, peak, 0.028 * lift, 0.045, W, 0.594)
        # Three silver lines along the folded edge become a single line
        # as the face turns over. They belong to the metal, not to the sky.
        for f in (0.106, 0.16, 0.214):
            g.bar(
                lerp(wing, hinge, f) + 0.011 * Z,
                peak + 0.011 * Z,
                0.009 * lift,
                0.008,
                V(CREAM) * 0.562,
                0.66,
                5,
            )
        g.bar(peak, point, 0.014 * lift, 0.012, V(RED) * lift, 0.639, 5)
        g.bar(point, end, 0.037 * lift, 0.039, V(HOT) * lift, 0.739)
        g.bar(ring, ref, 0.024 * lift, 0.023, V(W) * lift, 0.78, 5)
        g.beads(peak[None], W, 0.179 * lift, 0.613 + 0.682 * bang(u, 4.77, 0.36))
        facet(g, 1.0, RED, 1.0 - noon, lift, "AM")
        facet(g, -1.0, RED, noon, lift, "PM")
    rail(g, [-5.79 - 4.57 * lift, 0, 0], [5.79 + 4.51 * lift, 0, 0], 0.31 - 0.102 * lift, rule=True)
    # The black lip is mounted axially behind the luminous torus. It keeps
    # the ring legible on the lit wedge even at the most oblique camera angle.
    normal = unit(lerp(Z, unit(g.M.T @ (q.camera[0] - g.p) - ring), 0.87 * lift))
    right = unit(np.cross(Y, normal))
    orientation = np.stack((right, np.cross(normal, right), normal), 1)
    if lift > 0.01:
        g.ball(ring - 0.126 * normal, 0.397, BLACK, 0.014, 0.117 * lift, orientation)
    white(g, ring, 0.397, o=orientation)
    red(g, point, 0.246)
    q.add(g)
    q.mouse_at(
        g.p + g.M @ ring,
        win(u, 0.112, 5.119, 0.5, 1.241),
        0.85,
        off=(14.0, 17.0),
        click=bang(u, 3.811, 0.172),
    )
    q.uniforms.update(alarm=0.057 * lift + 0.113 * bang(u, 4.792, 0.484))


# The prompt is the one heard on beat 58. Restrict the ranking to the five
# gestures, excluding BOS and both choice tokens. Use their original eight-way
# probabilities. The rendering curve changes contrast but never renormalizes.
SCORES = FORECAST[0, 16]
FUTURES = np.argsort(-SCORES[1:6])[:3] + 1


def pendulum(q, u):
    q.cam(
        *glide(
            u,
            (
                (0.0, 1.19, 0.42, 12.17, 0.0, -0.24, 0.0, 0.0, 40.0),
                (1.361, -2.648, -0.784, 12.73, -0.361, 0.21, -0.14, -1.372, 43.0),
                (3.514, -0.155, 0.054, 11.96, 0.09, 0.07, -0.38, 1.156, 41.1),
                (5.258, 2.144, 1.012, 11.89, -0.267, -0.116, -0.48, 4.727, 40.14),
                (6.238, 2.267, 1.142, 11.08, -0.524, -0.08, -0.198, 6.72, 40.36),
                (8.0, 1.63, 1.52, 11.88, 0.0, 0.34, 0.0, -4.0, 40.0),
            ),
        )
    )
    # The two loads leave the end of the lever together. The dot climbs up
    # to the suspension point. The ring reaches its turning point and waits.
    lift = s(0.014, 1.161, u)
    shift = ramp(5.487, 8.0, u)
    lock = ramp(4.133, 5.258, u)
    start = vec(0.0, -0.31, 0.0)
    m = rz(0.37)
    x0 = start + m @ vec(2.721, 0.679, 0.417)
    x1 = start + m @ vec(2.721, 0.028, 0.286)
    p = vec(-0.274, 3.405, 0.06)
    length = 5.024
    arc0 = -0.864
    arc1 = 1.004
    rest = p + rz(arc0) @ vec(0.0, -length, 0.206)

    def flight(k, t):
        # Horizontal distance on these two drawn continuations denotes time.
        # A pause stays at the same height in its own plane. The three ends
        # separate in depth and project onto the three candidate glyphs.
        v = np.asarray(t)
        if k == 2:
            a = lerp(arc0, arc1, v)
            return p + grid(length * np.sin(a), -length * np.cos(a), 0.206)
        if k == 3:
            return rest + grid(6.63 * v, 0.0, -1.98 * v) @ rz(0.297).T
        return rest + grid(7.972 * v, -3.049 * v - 1.633 * np.sin(v * pi), -0.93 * v)

    # The tiny down-right option is just legible. The leading two paths split
    # at the instant that the bob stalls, well before it makes its next swing.
    grow = ramp(1.755, 3.143, u)
    hold = s(1.83, 2.447, u)
    attempt = ramp(3.352, 4.352, u)
    ang = lerp(0.728, arc0, s(0.52, 2.467, u))
    move = p + rz(ang) @ vec(0.0, -length, 0.206)
    initial = lerp(x0, move, lift)
    initial = lerp(initial, flight(3, 0.323 * attempt), hold)
    future = s(4.381, 6.48, u)
    chosen = flight(2, 0.293 + 0.458 * future)
    held = lerp(initial, chosen, lock)
    anchor = lerp(x1, p, lift)
    if lift < 0.999:
        lever = local(q, start, m)
        rail(
            lever,
            [lerp(-5.79, 2.72, lift), 0, 0],
            [lerp(5.79, 2.72, lift), 0, 0],
            0.31 * (1.0 - lift),
            rule=True,
        )
        q.add(lever)

    # Both waveforms are continued without a phase or camera jump at beat 224.
    wave_c = vec(-0.21, -0.33, 0.0)
    wave_m = rz(0.153)

    def wave(x, k):
        amp = (1.6 - 0.39 * k) * 1.08
        y = 0.32 * (1 - k) + amp * np.sin(0.96 * np.asarray(x) + k * 2.23)
        return grid(x, y, -0.26 * k) @ wave_m.T + wave_c

    ring = lerp(held, wave(-3.57, 0) + Z * 0.24, shift)
    dot = lerp(anchor, wave(-2.681, 1) + Z * 0.22, shift)
    # A fine suspension is visibly strained towards the wrong continuation.
    tension = win(u, 3.85, 5.482, 0.517, 0.331)
    if tension > 0.003:
        thread = lerp(initial, chosen, tension)
        q.bar(initial, thread, 0.047 * tension, 0.019, HOT, 0.631)
        knot(q, thread, WHITE, 0.18, 0.93 * tension)
    if shift < 0.9998:
        width = 0.291 * (1.0 - shift)
        if lift > 0.023:
            # The raised aluminium back of the support leads to the bearing.
            rim(
                q,
                anchor - 0.254 * Z,
                lift * 0.66,
                0.022 * lift * (1.0 - shift),
                CREAM,
                0.547,
                0.34,
                5.113,
            )
            rim(
                q,
                anchor - 0.23 * Z,
                lift * 0.574,
                0.117 * lift * (1.0 - shift),
                SHADE,
                0.38,
                -0.591,
                4.009,
            )
        rail(q, dot - Z * 0.095, ring - Z * 0.129, width, R, 0.547, False, False)
        flight0 = lift * (1.0 - shift) * (1.0 - 0.946 * grow)
        low, high = -pi * 0.5 + arc0 - 0.331, -pi * 0.5 + arc1 + 0.157
        rim(q, p - 0.218 * Z, length + 0.722, 0.018 * flight0, V(CREAM) * flight0, 0.437, low, high)
        if flight0 > 0.001:
            ticks(
                q,
                p - 0.218 * Z,
                length + 0.732,
                0.089 * flight0,
                V(STEEL) * flight0,
                0.405,
                low=low,
                high=high,
                count=82,
                major=8,
            )
    if grow > 0.001:
        for token in FUTURES:
            top = token == FUTURES[0]
            mass = float(SCORES[token]) ** 0.37
            lost = s(4.181, 5.16, u) if not top else 0.0
            life = (1.0 - lost) * (1.0 - shift)
            if life < 0.0002 and not top:
                continue
            span = np.linspace(0.0, grow, 350)
            line = flight(token, span)
            color = V(RED if top else (W if token == 3 else HOT))
            strength = 0.38 + 0.62 * mass
            if top:
                # The arc itself is the seed for the following red wave.
                line = lerp(line, wave(np.linspace(-10.5, 10.5, len(span)), 1), shift)
                chain(
                    q, line - Z * 0.144 * (1.0 - shift), lerp(0.136, 0.206, shift), 0.106, R, 0.67
                )
            else:
                dash = 1 if token == 3 else 5
                step = 1 if token == 3 else 11
                i = np.arange(0, len(line) - dash, step)
                wires(
                    q,
                    line[i],
                    line[i + dash],
                    (0.041 + 0.049 * mass) * life,
                    0.023,
                    color * strength * life,
                    0.733,
                    5,
                )
            if shift < 0.971:
                # The unchosen suspensions only exist in the distance. Their
                # weight and the light in their terminal print both come from p.
                tip = flight(token, 1.0)
                mark = tip + vec(0.948 if top else 0.84, 0.013, 0.16)
                show = s(0.741, 1.0, grow) * life * (1 - s(5.56, 6.187, u))
                if show > 0.004:
                    q.bar(
                        p - 0.144 * Z,
                        tip - 0.171 * Z,
                        (0.009 + 0.019 * mass) * show,
                        0.015,
                        color * (0.147 + 0.221 * mass) * show,
                        0.573,
                        5,
                    )
                    rim(
                        q,
                        tip + 0.084 * Z,
                        0.217,
                        (0.017 + 0.043 * mass) * show,
                        color * show,
                        0.693,
                    )
                    glyph(
                        q, mark, int(token), (0.687 + 0.252 * mass) * show, color * strength, 0.857
                    )
                knot(q, line[-1] + 0.064 * Z, color, 0.121 + 0.094 * mass, 0.89 * life)
                # A pulse travels down each open prediction. Both alternatives
                # lose contact at the same time. Only one pulse comes back.
                rr = ((u - 2.714) * 0.776) % 1.0
                pp = flight(token, min(rr, grow)) + 0.096 * Z
                knot(q, pp, W, 0.126 + 0.225 * mass, life * mass * (1 - s(5.56, 6.187, u)))
    if shift > 0.00001:
        values = np.linspace(-3.57 - 6.93 * shift, -3.57 + 14.07 * shift, 350)
        chain(q, wave(values, 0), 0.059 * shift, 0.106, W, 0.67)
        for j in range(1, 6):
            y = 1.3068 * np.sin(0.96 * values + 2.23 - 0.15 * j) + 0.16 * j
            deep = grid(values, y, -0.26 - 0.53 * j) @ wave_m.T + wave_c
            chain(q, deep, 0.018 * shift, 0.021, V(RED) * shift, 0.36)
        wires(q, wave(values[::5], 1), deep[::5], 0.013 * shift, 0.018, V(R) * shift, 0.46)
    pause = win(u, 2.12, 4.883, 0.514, 0.36)
    if pause > 0.002:
        circle(q, ring + Z * 0.066, 0.412 * pause, BLACK, 0.01, n=72)
        glyph(q, ring + 0.123 * Z, int(STROKE[2]), 0.483 * pause, W, 0.948)
        q.mouse_at(ring, 0.93 * pause, 0.831, off=(36.0, 23.0), click=bang(u, 3.41, 0.196))
    white(q, ring, 0.397 + 0.094 * lift - 0.071 * shift)
    red(q, dot, 0.246 + 0.03 * shift)
    q.uniforms.update(alarm=0.041 * lift * (1.0 - shift) + 0.109 * tension)
