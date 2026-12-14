"""One continuous projection from a cloud to two cubes, a rotor, a graph, a line, then to depth."""

from motion import *
import memory


@lru_cache(2)
def sample_cloud():
    rnd = np.random.default_rng(404)
    n = 23
    a = np.linspace(-1.0, 1.0, n)
    xyz = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
    size = len(xyz)
    return xyz, rnd.random(size), rnd.normal(size=(size, 3)), rnd.random(size), rnd.random(size)


def projection(q, b):
    cloud, jit, noise, phase0, light = sample_cloud()
    divide = s(2.73, 4.93, b)
    sent = s(4.31, 7.05, b)
    depth = 1.0 - sent
    dissolve = s(7.3, 9.48, b)
    fly = (1.0 - s(0.4, 2.46, b)) * s(-1.09, 0.0, b)
    redlight = vec(-0.84, 0.18, 0.7)
    center, mat, r = dial(b)
    for j in (0, 1):
        weight = s(2.96, 4.53, b) if j else 1.0
        if weight < 0.0001:
            continue
        scale = lerp(2.53, 1.92, divide)
        sign = j * 2 - 1
        c = vec(sign * 4.23 * divide, 0.864 * sign * divide, -0.45)
        m = (
            rz(0.144 - 0.147 * cos(1.33 * b))
            @ ry(
                0.51
                + 1.37 * (1 - s(0.0, 3.45, b))
                + 0.36 * sin(b * 1.11)
                - 0.44 * j * sent
                + 0.65 * sent * (1 - j)
            )
            @ rx(0.45 + 0.32 * sin(1.09 * b))
        )
        dz = max(0.003, sent if j else 1.0 - sent)
        x = cloud * [1.0, 1.0, dz]
        pt = x * scale @ m.T + c
        if b < 3.1:
            settle = sw(0.08 + 1.05 * jit, 1.73 + 1.08 * jit, b)
            pz = (0.5 * cloud[:, 2] + 0.48 + 0.49 * b + 0.015 * jit) % 1.0
            src = (
                grid(
                    9.67 * cloud[:, 0] + noise[:, 0] * 0.157,
                    6.44 * cloud[:, 1] + noise[:, 1] * 0.115,
                    -14.0 + 25.8 * pz,
                )
                @ rz(0.32 + 0.12 * sin(2 * b)).T
            )
            pt = lerp(src, pt, settle[:, None]) + noise * (3.7 * settle * (1.0 - settle))[:, None]
            pt[:, 2] = np.minimum(pt[:, 2], 11.59)
            if fly > 0.001:
                for k in [-0.79, -0.43, 0.29, 0.71]:
                    for y in [-0.63, -0.251, 0.397, 0.84]:
                        a0 = rz(0.32 + 0.12 * sin(b * 2.0)) @ vec(k * 9.68, y * 6.44, -19)
                        tip = a0 + Z * 30
                        q.bar(a0, tip, 0.019 * fly, 0.017, RED if y < 0 else W, 0.59)
                        k0 = (k + 1.5 * y + 0.77 * b) % 1.0
                        q.bar(
                            lerp(a0, tip, 0.82 * k0),
                            lerp(a0, tip, 0.82 * k0 + 0.16),
                            0.092 * fly,
                            0.056,
                            R,
                            0.53,
                        )
                for idx in (328, 883, 1881, 2973, 6012, 7694, 8241, 11141, 11684):
                    point = pt[idx]
                    if point[2] < 7.11:
                        knot(q, point, W, 0.246, 2 * fly)
                        for v in (Y, X):
                            q.bar(point - 0.113 * v, point + 0.113 * v, 0.011 * fly, 0.009, W, 0.89)
        plane_z = (1 - 2 * s(1.41, 7.31, b)) * (-sign)
        sheet = np.exp(-(((cloud[:, 2] - plane_z) * 4.8) ** 2))
        blend = sheet
        rgb = lerp(V(W), V(RED), blend[:, None])
        if b > 7.18:
            stage = sw(7.22 + 0.71 * jit, 8.93 + 0.86 * jit, b)
            a = phi(b) + T * phase0 + sign * 0.19 * cloud[:, 0]
            dest = radial(a)
            xyz = dest * r * (0.944 + 0.116 * light)[:, None] + grid(0, 0, 0.174 * cloud[:, 1])
            pt = (
                lerp(pt, xyz @ mat.T + center, stage[:, None])
                + dest @ mat.T * (3.61 * stage * (1.0 - stage))[:, None]
            )
            rgb = lerp(rgb, V(RED) if not j else V(CREAM), stage[:, None])
        val = (
            (0.43 + 0.5 * light + 0.11 * pt[:, 2].clip(-1.0, 1.0))
            * (0.36 + 0.64 * dz)
            * weight
            / (1.0 + 19.0 * (1 - dz) ** 6)
        )
        val += 0.051 + 0.49 * sheet
        lum = weight * val * (1.0 - 0.76 * dissolve) * (1.0 - s(9.1, 11.45, b)) * (1.0 + 0.21 * fly)
        q.beads(
            pt,
            rgb,
            0.028 + 0.014 * light + 0.016 * sheet + 0.023 * (jit > 0.977),
            lum * s(-2.23, 0.0, b),
        )
        if b < 0:
            return
        a = s(1.54, 2.89, b) * weight * (1.0 - s(7.16, 8.45, b))
        if a < 0.004:
            continue
        g = local(q, c, m)
        d = vec(scale, scale, dz * scale)
        for i in range(3):
            sign1 = I[i]
            for k in [-1.0, 1.0]:
                for l in [-1.0, 1.0]:
                    edge = (k * I[(i + 1) % 3] + l * I[(i + 2) % 3]) * d
                    g.bar(edge - d * sign1, edge + d * sign1, 0.013 * a, 0.012, W, 0.45)
            if i == 2 and dz < 0.09:
                continue
            start = -d
            end = -d + sign1 * (2 * d[i] + 0.58)
            arrow(g, start, end, 0.023 * a, RED if i == 2 else W)
            h = c + m @ (end + 0.24 * sign1)
            label(q, "xyz"[i], h, 0.187, WHITE, font="mark", alpha=a)
        if dz > 0.05:
            corners = (
                V(
                    [
                        [-1, -1, plane_z],
                        [-1, 1, plane_z],
                        [1, 1, plane_z],
                        [1, -1, plane_z],
                        [-1, -1, plane_z],
                    ]
                )
                * d
            )
            chain(g, corners, 0.036 * a, 0.028, R, 0.71)
        q.add(g)
    phase = s(7.05, 9.39, b)
    motor = rz(0.208)
    axis = local(q, vec(0, 0, 1.74), motor)
    h = s(3.24, 6.82, b)
    amt = win(b, 2.79, 8.77, 1.34, 0.97)
    z = -3.65 + 7.3 * h
    x = vec(z, 0, 0.27)
    if amt > 0.001:
        rail(axis, [-3.74, 0, 0], [3.74, 0, 0], 0.035 * amt, STEEL, 0.46, False)
        rail(axis, [-3.74, 0, 0.1], [z, 0, 0.1], 0.11 * amt, R, 0.72, False)
        memory.read(axis, b, z)
        q.add(axis)
    t = s(0.0, 3.57, b)
    p0 = lerp(redlight, axis.p + motor @ x, t)
    p1 = vec(8.04 - 4.04 * s(2.73, 5.21, b), 0.86, 1.54)
    ra = rimpoint(b, phi(b), 1.0, 0.252)
    rb = rimpoint(b, phi(PEEL), 1.0, 0.232)
    red(q, lerp(p0, ra, phase), lerp(0.214 + 0.11 * (1.0 - t), 0.171, phase))
    white(q, lerp(p1, rb, phase), 0.226 * s(2.82, 4.34, b))
    if b < 1.46:
        a = s(-0.05, 1.46, b)
        white(q, vec(0, 0, 1.0), 2.58 + 11.16 * a)


def rotary(q, b):
    gr = win(b, 7.91, 19.21, 2.33, 1.33)
    if gr < 0.001:
        return
    c, m, r = dial(b)
    spread = win(b, 7.95, 14.77, 1.65, 2.71)
    a = phi(b)
    # Positions undergo the same orthogonal transform within each frequency pair.
    if spread > 0.002:
        for i in [3, 2, 1]:
            d = local(q, c + (m @ Z) * (-i * 1.49 * spread), m @ rz(i * 0.087 * spread))
            rim(d, origin, r, 0.076 * spread, R if i == 1 else CR, 0.38, 0.03, 5.92, depth=0.08)
            ticks(
                d,
                origin,
                r + 0.17,
                0.07,
                COLD,
                0.38,
                low=0.14,
                high=6.1,
                count=51,
                major=6,
                w=0.011 * spread,
            )
            memory.rotary_pair(d, b, i, r, spread)
            q.add(d)
        memory.couple(q, b)
    g = local(q, c, m)
    rim(g, origin, r, 0.052 * gr, W, 0.554, depth=0.033)
    rim(g, origin, r * 1.186, 0.013 * gr, W, 0.457, low=0.088, high=5.66)
    for j in range(12):
        t = a + j * T / 12.0
        rim(
            g,
            vec(0, 0, -0.108),
            r * 0.931,
            r * 0.096 * gr,
            RED if j % 4 else CR,
            0.59,
            t,
            t + T / 12.0 - 0.037,
            depth=0.224 * gr,
            n=20,
        )
    rim(g, vec(0, 0, 0.024), 0.786 * r, 0.018 * gr, CREAM, 0.52, a - 1.43, a + 3.667)
    rim(g, vec(0, 0, 0.024), 0.802 * r, 0.077 * r * gr, R, 0.33, a + 0.12, a + 1.16)
    rim(g, vec(0, 0, 0.061), 1.049 * r, 0.029 * r * gr, CREAM, 0.76, a - 1.61, a + 0.021)
    ticks(
        g,
        vec(0, 0, 0.027),
        r * 1.083,
        r * 0.034,
        CREAM,
        0.57 * gr,
        count=128,
        major=8,
        w=0.015 * gr,
    )
    # The ivory point and the hot point are allowed to meet at the instant the wave begins.
    marker = pol(r, a, 0.193)
    g.bar(origin, marker, 0.025 * gr, 0.022, W, 0.65)
    g.bar(origin, pol(r, phi(PEEL), 0.087), 0.017 * gr, 0.022, RED, 0.56)
    rim(g, origin, 0.268 * gr, 0.014, R, 0.48, n=48)
    focus = win(b, 9.0, 13.97, 0.811, 0.68)
    if focus > 0.001:
        memory.rotary_pair(g, b, 0, r, focus)
    if b > 10.93:
        v = s(10.93, 12.31, b) * gr
        for j in range(4):
            h = pol(r * 1.32, j * pi / 2, 0.021)
            label(g, ["0", "π/2", "π", "3π/2"][j], h, 0.204, W, font="mark", alpha=v)
        delta = phi(PEEL) - T
        t = min(a, phi(PEEL))
        if t > delta:
            rim(g, vec(0, 0, 0.07), 1.186 * r, 0.059 * gr, RED, 0.72, delta, t)
            h = pol(1.186 * r, t, 0.065)
            knot(g, h, W, 0.113, 1.56 * gr)
            label(
                g,
                "2πr",
                pol(r * 1.433, 2.13, 0.169),
                0.373,
                W,
                font="mark",
                alpha=win(b, 12.08, 15.99, 0.78, 0.56),
            )
        g.bar(origin, [r, 0.0, 0.0], 0.014 * v, 0.014, S, 0.39)
        h = marker.copy()
        h[0] = 0
        g.bar(h, marker, 0.013 * v, 0.013, W, 0.36)
        g.bar(origin, h, 0.027 * v, 0.025, R, 0.65)
        knot(g, h, W, 0.081, 1.242 * gr)
        label(g, "r", marker * 0.51 + vec(0.12, 0.11, 0.015), 0.213, CREAM, font="mark", alpha=v)
    if b >= PEEL:
        knot(g, marker + Z * 0.09, R, 0.268, 1.704 * gr)
    q.add(g)


def sequence(q, b):
    from limit import converge

    if b >= BREAK:
        converge(q, b - BREAK)
        return
    q.cam()
    if b < PEEL:
        if b < 10.98:
            projection(q, b)
        else:
            white(q, rimpoint(b, phi(PEEL), 1.0, 0.232), 0.226)
            red(q, rimpoint(b, phi(b), 1.0, 0.252), 0.171)
    if b >= 7.9:
        rotary(q, b)
    if b >= PEEL:
        g = local(q, origin, rz(0.168 * s(17.75, 20.09, b) * (1.0 - s(22.24, BREAK, b))))
        draw_ribbon(g, b)
        q.add(g)
    memory.recall(q, b)
    q.uniforms.update(alarm=0.027 + 0.045 * bang(b, 9.14, 0.6), night=0.24)
