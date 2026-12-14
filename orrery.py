"""The user is the invariant centre of a chain of tangent spheres and solids.

All cells are real regular polyhedra. Their circumradii and inradii alternate,
so the outside of one sphere just kisses the planes of the next assembly.
Successive orders share the same boundary sphere.
"""

from itertools import product
from scipy.spatial import ConvexHull
from memory import *
from kepler import OX, CLARET, PALE, D as TWENTY, N as TWELVE, influence

GILT = V([1.172, 0.749, 0.437])
VERMILION = V([1.252, 0.023, 0.0015])
CRIMSON = V([0.437, 0.006, 0.0025])
BONE = V([1.087, 0.925, 0.726])
HEAT = V([1.82, 0.075, 0.005])
SUN = V([1.784, 1.388, 0.901])


class Orbit:
    def __init__(self, vertices, inner):
        p = V(vertices, dtype=float)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        h = ConvexHull(p)
        # Sort distinct face normals to give the projection a fixed phase.
        normal = np.unique(h.equations[:, :3].round(7), axis=0)
        self.inside = inner
        self.radius = r = inner / np.max(p @ normal[0])
        self.p = p * r
        self.faces = []
        edges = set()
        for n in normal:
            indices = np.flatnonzero(np.isclose(self.p @ n, inner, atol=1e-5))
            a = self.p[indices] - n * inner
            x = unit(a[0])
            y = unit(np.cross(n, x))
            idx = indices[np.argsort(np.arctan2(a @ y, a @ x))]
            self.faces.append(idx)
            for j, k in zip(idx, np.roll(idx, 1)):
                edges.add(tuple(sorted([j, k])))
        self.normal = normal
        self.edges = np.array(sorted(edges))
        self.ends = self.p[self.edges]
        self.length = float(np.linalg.norm(self.ends[0, 0] - self.ends[0, 1]))
        assert len(p) - len(self.edges) + len(self.faces) == 2
        assert np.ptp(np.linalg.norm(self.ends[:, 0] - self.ends[:, 1], axis=1)) < 2e-5


def cosmogram():
    corners = V(list(product([-1.0, 1.0], repeat=3)))
    source = [np.r_[I, -I], TWELVE, TWENTY, corners[corners.prod(axis=1) > 0], corners]
    core = 1.376
    result = []
    for vertices in source:
        unit_ = Orbit(vertices, core)
        result.append(unit_)
        core = unit_.radius
    return tuple(result)


HULLS = cosmogram()
BORDER = HULLS[-1].radius


def along(g, a, b, w, c, lum=0.5, k=0):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    wires(g, a, b, w, w, c, lum, k)


def rods(g, c, r, v, ink, e):
    bars(g, c, grid(r, r, r), v, ink, e)


def normalise(t):
    return t / np.maximum(1.0e-9, np.linalg.norm(t, axis=-1, keepdims=True))


def unit_axes(x):
    up = np.where((abs(x[:, 1:2]) > 0.953), Z[None], Y[None])
    v = normalise(np.cross(x, up))
    return np.stack((x, v, np.cross(x, v)), axis=2)


def decor(g, D, S, rate, power, pulse, axis, t):
    # The measurements on an edge, face or vertex survive after its exposure.
    # Choose each indexing domain once, never by screen position.
    h = D.radius
    u = D.ends[:, 0]
    v = D.ends[:, 1]
    if S == 0:  # 12 paired inlays hold the 24 embedding channels.
        j = np.arange(24)
        val = HIDDEN[0, 0, 17]
        d = normalise((u + v)[j // 2])
        a = lerp(u[j // 2], v[j // 2], (0.336 + 0.329 * (j % 2))[:, None])
        b = a + d * (0.053 + 0.26 * np.tanh(abs(val))[:, None]) * h
        ink = np.where(val[:, None] > 0, VERMILION, BONE) * power
        along(g, a, b, 0.044 * h * rate, ink, 0.62)
    if S == 3:  # The six training records match the six edges of the tetrahedron.
        a = D.p[D.edges[:, 0]]
        b = D.p[D.edges[:, 1]]
        m = normalise(a + b)
        x = normalise(b - a)
        z = np.cross(x, m)
        gap = ODDS[1:, 1]
        bars(
            g,
            (a + b) * 0.5,
            grid(0.259 * h * rate, h * 0.067, h * 0.058),
            np.stack((x, m, z), -1),
            V([1.2, 0.012, 0.001]) * power,
            0.629,
        )
        w = h * (0.048 + gap * 0.257) * rate
        bars(
            g,
            (a + b) * 0.5 - x * h * 0.044 + m * h * 0.037,
            grid(w, h * 0.028, h * 0.069),
            np.stack((x, m, z), -1),
            BONE * power,
            0.887,
        )
    if S == 1:  # Each triangular field is a position; its three sides are the three heads.
        x = D.p[np.asarray(D.faces)]
        ace = MAP[6, 1, :, 19].T
        norm = np.power(ace, 0.36)
        centre = x.mean(1)
        a = lerp(x, np.roll(x, -1, axis=1), 0.154)
        b = lerp(x, np.roll(x, -1, axis=1), 0.154 + 0.724 * norm[:, :, None])
        a = lerp(a, centre[:, None], 0.086)
        b = lerp(b, centre[:, None], 0.086)
        warm = sw(-0.52, 0.66, (centre @ axis) / h)
        tint = lerp(CRIMSON, SUN, norm[:, :, None]) * warm[:, None, None] * power
        along(g, a.reshape(-1, 3), b.reshape(-1, 3), 0.0103 * h * rate, tint.reshape(-1, 3), 1.034)
        strength = np.sqrt(ace.max(1)) * power * warm
        g.beads(centre, SUN, (0.009 + strength * 0.028) * h, 0.49 * strength * pulse)
    if S == 2:  # One pentagonal aperture per head / frequency pair.
        score, weight = influence()
        val = np.abs(score * weight.repeat(4, 0))
        mass = np.sqrt(val.sum(1) / val.sum(1).max())
        centre = D.normal * D.inside
        a = D.p[np.asarray(D.faces)]
        b = lerp(a, centre[:, None], (0.075 + 0.18 * mass[:, None, None]))
        k = sw(-0.84, 0.97, (centre @ axis) / h)
        ink = lerp(CLARET, VERMILION, (k * mass)[:, None]) * power
        along(g, a.reshape(-1, 3), b.reshape(-1, 3), 0.009 * h * rate, np.repeat(ink, 5, 0), 0.772)
        # The inset pentagons are engraved into the orbit, never flat labels.
        along(
            g,
            b.reshape(-1, 3),
            np.roll(b, -1, 1).reshape(-1, 3),
            0.0036 * h * rate,
            np.repeat(ink, 5, 0),
            0.479,
        )
        p = lerp(a, b, 0.88)
        g.beads(p.reshape(-1, 3), BONE, 0.017 * h * rate, np.repeat(mass * k, 5) * 0.793 * power)
    if S == 4:  # Four FFN units set into every one of the twelve outer rails.
        activ = NEURONS[6, 1, 19]
        i = np.arange(48)
        center = lerp(u[i // 4], v[i // 4], (0.325 + 0.117 * (i % 4))[:, None])
        x = normalise((v - u)[i // 4])
        y = normalise((v + u)[i // 4])
        z = np.cross(x, y)
        energy = np.abs(activ) ** 0.64
        energy /= max(energy)
        H = 0.023 + 0.137 * energy
        color = lerp(CRIMSON, VERMILION, energy[:, None]) * power
        matrix = np.stack([x, y, z], axis=-1)
        bars(
            g,
            center - y * (0.5 * H * h * rate)[:, None],
            grid(0.053 * h, H * h * rate, h * 0.046),
            matrix,
            color,
            0.618,
        )
        bars(
            g,
            center - y * (H * h * rate)[:, None],
            grid(0.055 * h, H * 0.15 * h * rate, h * 0.047),
            matrix,
            lerp(CRIMSON, SUN, energy[:, None]) * power,
            0.871,
        )
        # The six appropriated decisions occupy the six square faces.
        centres = D.normal * D.inside
        for j, (ind, o) in enumerate(zip(D.faces, centres)):
            p = ODDS[1 + j, 0]
            a = D.p[ind]
            step = unit(a[1] - a[0])
            side = unit(a[3] - a[0])
            off = a[0] + h * (0.123 * step + 0.073 * side)
            g.bar(
                off,
                off + step * (0.648 * h * p),
                h * 0.022 * rate,
                h * 0.028,
                VERMILION * power,
                0.68,
            )
            g.bar(
                off,
                off + step * (0.648 * h * (1 - p)),
                h * 0.025 * rate,
                h * 0.031,
                SUN * power,
                0.881,
            )


def facets(g, i, state, power, excite, camera, clock):
    D = HULLS[i]
    r = D.radius
    # Assemble from a single primed corner. Each branch only extends after the
    # previous branch has reached its joint. No complete polyhedron at entry.
    if state <= 0.001 or power < 0.0001:
        return
    localeye = g.M.T @ camera
    front = unit(localeye)
    priority = D.p @ normalise(vec(-0.76, 0.93, -0.574)) / r
    span = (priority.max() - priority) / (priority.max() - priority.min())
    pairs = D.edges.copy()
    pairs[span[pairs[:, 0]] > span[pairs[:, 1]]] = pairs[
        span[pairs[:, 0]] > span[pairs[:, 1]], ::-1
    ]
    begin, end = pairs.T
    start = span[begin] * 0.791
    stop = np.minimum(1.0, np.maximum(start + 0.208, span[end] * 0.781 + 0.214))
    f = sw(start, stop, state)
    a = D.p[begin]
    b = lerp(a, D.p[end], f[:, None])
    mid = (a + D.p[end]) * 0.5
    Zlevel = mid @ front / r
    light = sw(-0.615, 0.631, Zlevel)
    hline = np.clip((mid @ normalise(vec(-0.8, 0.62, 0.293))) / r + 0.185, 0, 1)
    full = np.clip(1.0 - np.abs(f - 0.63) * 3.0, 0, 1.0)
    alpha = power * (0.075 + 0.88 * light**1.46) + full * excite * 0.81
    # Limit the number of lines that can command the eye at any one depth.
    ink = lerp(CRIMSON, HEAT, (0.27 + excite * 0.39 + 0.47 * hline)[:, None]) * alpha[:, None]
    trim = lerp(VERMILION, BONE, (hline * 0.811 + full * 0.189)[:, None]) * alpha[:, None]
    amount = sw(0.005, 0.04, f)
    width = (0.031, 0.019, 0.021, 0.035, 0.025)[i] * r
    w = width * (0.79 + 0.36 * light) * amount * (0.48 + 0.52 * min(1.0, power))
    offset = normalise(mid) * w[:, None]
    along(g, a, b, w, ink, 0.613 + 0.16 * excite)
    along(g, a - offset * 0.893, b - offset * 0.893, w * 0.161, trim, 0.741)
    # Branch tips travel, then disappear as the node closes.
    g.beads(b, SUN, w * (1 + full * 1.71), full * 1.32)
    wake = sw(-0.084 + 0.849 * span, 0.027 + 0.849 * span, state)
    c = lerp(OX, VERMILION, sw(-0.76, 0.89, D.p @ front / r)[:, None]) * power
    rods(g, D.p, width * 2.04 * wake, unit_axes(D.p / r), c, 0.693)
    g.beads(
        D.p,
        BONE,
        width * 1.3 * wake,
        sw(-0.56, 0.971, D.p @ front / r) * power * (0.41 + 0.409 * excite),
    )
    activation = s(0.757, 0.99, state)
    if activation > 0.001:
        decor(g, D, i, activation, power, excite, front, clock)


# First comes the choice of a fixed point. A solid and its outer sphere
# alternate until the sixth sphere also becomes the first one of another order.
RADII = V([HULLS[0].inside, *[d.radius for d in HULLS]])
PERIOD = RADII[-1] / RADII[0]
HEADROAD = V(MAP[6, 1, :, 19])
CORAL = V([0.892, 0.012, 0.0023])


def aligned(d, n=0, twist=0):
    # A view along a face normal, with a vertex due north.
    h = d.normal[n]
    y = unit(d.p[d.faces[n][0]] - h * d.inside)
    return rz(twist) @ np.stack([unit(np.cross(y, h)), y, h], 0)


POSES = (
    aligned(HULLS[0], 0, 0.13),
    aligned(HULLS[1], 1, pi),
    aligned(HULLS[2], 0, 0.0),
    aligned(HULLS[3], 0, pi),
    aligned(HULLS[4], 0, 0.0),
)


def orientation(j, n, turn=0.0):
    d = (0.057, -0.031, 0.033, -0.032, 0.037)[j]
    bias = (0.064, 0.086, -0.053, 0.012, 0.093)[j]
    return rz(d * (n - 12) + turn) @ rx(bias) @ ry((0.015, -0.012, 0.009, 0.0, 0.003)[j]) @ POSES[j]


def ribbon(g, r, lo, hi, width, height, ink, lamp=0.58, z=0, m=I, count=128):
    if hi - lo < 0.0001 or width < 0.00005:
        return
    rim(
        g,
        m @ (Z * z),
        r,
        width,
        ink,
        lamp,
        lo,
        hi,
        m,
        height,
        max(12, int((hi - lo) * count / T)),
    )


def graduations(g, r, indices, arcs, width, h, depth, pigment, em=0.328, center=origin, m=I):
    v = radial(arcs)
    u = radial(arcs + 0.5 * pi)
    w = np.broadcast_to(Z, v.shape)
    axes = m @ np.stack([u, -v, w], axis=2)
    bars(
        g,
        center + v @ np.asarray(m).T * np.broadcast_to(r, arcs.shape)[:, None],
        grid(width, h, depth) + np.zeros((len(indices), 3)),
        axes,
        pigment,
        em,
    )


def tier(g, r, M, thickness, colors, hot, open_, pitch, slot_count, mode):
    f = local(g, origin, M)
    rr = np.arange(slot_count)
    a0 = pi * 0.5 + pitch
    a = a0 + T * (rr + 0.5) / slot_count
    active = sw(0.0, 0.081, open_ - np.abs(2 * (rr + 0.5) / slot_count - 1) + 0.081)
    far = sw(-0.874, 0.64, (radial(a) @ M.T)[:, 2])
    y = colors * (0.033 + 0.967 * far**1.33)[:, None]
    y *= active[:, None]
    # A floating arc has two real bevels. The return side can go into eclipse.
    u = pi * open_
    lo = a0 + pi - u
    hi = a0 + pi + u
    h = r * thickness
    ribbon(f, r, lo, hi, h, 0.69 * h, colors, 0.597, 0, count=218)
    ribbon(f, r + h * 0.512, lo, hi, r * 0.0039, h * 0.432, hot, 0.719, 0.33 * h, count=224)
    if slot_count:
        H = 0.4 + 0.47 * ((rr % 3) == 0) + 0.82 * ((rr % 15) == 0)
        if mode == 0:  # The signed coordinates of the pause.
            z = HIDDEN[0, 0, 17, rr % 24]
            H = 0.23 + 1.73 * np.tanh(abs(z))
            y = (
                np.where(z[:, None] > 0, colors, hot)
                * (0.175 + 0.825 * far[:, None])
                * active[:, None]
            )
        if mode == 3:
            z = NEURONS[6, 1, 19, rr % 48]
            H = 0.4 + 2.82 * abs(z) ** 0.6 / max(abs(z) ** 0.6)
            y = lerp(y, hot, (0.5 * far * active * (z > 0))[:, None])
        if mode == 4:
            z = MAP[6, 1, (rr // 20) % 3, 19, rr % 20]
            H = 0.36 + 1.51 * z**0.26
        graduations(
            f,
            r + 0.494 * h,
            rr,
            a,
            r * T / slot_count * (0.697 if mode in (0, 3) else 0.241),
            h * 0.645,
            H * h * active,
            y,
            0.497,
        )
        if mode in (0, 3):
            f.beads(radial(a) * r + grid(0, 0, H * 0.5 * h), hot, 0.0094 * r, far * active * 1.241)
    if open_ < 0.991:
        tip = V([pol(r, lo), pol(r, hi)])
        f.beads(tip, SUN, 0.084 * r, 1.36)
    g.add(f)


def causal(g, r, power, p, clock):
    # Triangular cuts wrap a spherical zone. Each pair faces its mirror.
    for side in (-1.0, 1.0):
        i, j = np.tril_indices(20)
        # Latitudes and longitudes on an actual sphere.
        a = 0.33 + 0.051 * i
        c = 0.41 + 0.045 * j
        x = np.cos(c) * np.sin(a)
        y = np.sin(c)
        z = np.cos(a) * np.cos(c)
        position = np.stack([x * side, y, z], 1)
        u = normalise(np.stack([z * side, 0 * y, -x], 1))
        v = np.cross(position, u)
        state = sw(-0.048, 0.04, p - i * 0.042)
        color = lerp(CRIMSON, BONE, (i == j)[:, None]) * power
        hidden = MAP[6, 1, 0, i, j]
        height = 0.012 + 0.074 * hidden**0.32
        axes = np.stack([u, v, position], 2)
        bars(
            g,
            position * (1 + height[:, None] * 0.46) * r,
            grid(r * 0.028, r * 0.037 * state, r * height),
            axes,
            color,
            0.61,
        )


def residual(g, r, power, p, clock):
    a = np.linspace(-pi, pi, 333)
    h = 1.17
    for j in (-1, 1):
        f = local(g, origin, rx(h))
        b = j * 0.318 * (0.5 - 0.5 * np.cos(3 * a))
        x = r * grid(np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b))
        amount = int(p * 166)
        thin = VERMILION if j == 1 else BONE
        c = x[166 - amount : 167 + amount]
        if len(c) > 1:
            chain(f, c, 0.022 * r, 0.029 * r, thin * power, 0.671)
            index = np.arange(len(c)) % 11 == 0
            f.beads(c[index], thin, 0.016 * r, 0.18 * power)
        g.add(f)


def sphere(g, j, r, power, open_, clock, active):
    if power < 0.002 or open_ < 0.001:
        return
    brass = (VERMILION if j % 2 == 0 else CORAL) * power
    white = BONE * power
    copper = GILT * power
    thick = (0.034, 0.035, 0.016, 0.037, 0.028, 0.016)[j]
    t = open_ * pi
    lo = 1.5 * pi - t
    hi = 1.5 * pi + t
    # Profile. Measurements have exactly the same centre as the cell.
    ribbon(g, r, lo, hi, r * thick, r * thick * 0.8, brass, 0.57, count=304)
    ribbon(
        g,
        r * (1.0 - thick * 0.72),
        lo,
        hi,
        r * 0.0043,
        0.007 * r,
        white,
        0.681,
        0.007 * r,
        count=246,
    )
    if active:
        ribbon(g, 1.057 * r, lo, hi, r * 0.00188, 0.007 * r, copper, 0.354, 0.0, count=257)
    # The sectors are latitude strips on the far side, so each shell has
    # material depth even when looked at dead on.
    if active or j == 5:
        i = np.arange(24 if j < 3 else 60)
        base = (2.8 + np.arange(5) * 4.35) * pi / 180.0
        for u, theta in enumerate(base):
            z = -r * sin(theta)
            k = r * cos(theta)
            a = T * (i + 0.5) / len(i)
            state = sw(-0.055, 0.045, open_ - np.abs(2 * (i + 0.5) / len(i) - 1))
            paint = (0.13 if u % 2 else 0.42) * brass
            if u == 2:
                paint = copper * 0.46
            scale = 0.61 if u % 2 else 0.903
            graduations(
                g,
                k,
                i,
                a,
                k * T / len(i) * scale,
                state * 0.021 * r,
                r * 0.052,
                paint,
                0.536,
                center=Z * z,
            )
    if j == 1 and active:
        causal(g, r, power * 0.986, open_, clock)
    if j == 2:
        residual(g, r, power, open_, clock)
    tilt = (1.112, 0.849, 1.155, 1.202, 0.961, 1.324)[j]
    # A band seen on edge is still a great circle.
    rotate = (0.06, 0.0, -0.04, 0.0, -0.101, 0.0)[j]
    if active or j in (0, 5):
        count = (24, 60, 60, 48, 120, 144)[j]
        tier(
            g,
            r,
            rz(rotate) @ rx(tilt),
            (0.028 if j != 3 else 0.043),
            brass,
            white,
            open_,
            0.033 * clock,
            count,
            j,
        )
    else:
        ribbon(g, r, lo, hi, r * 0.0077, r * 0.012, brass, 0.735, 0, m=rz(rotate) @ rx(tilt))
    for sign in (-1, 1):
        h = ry(sign * (0.763 if j % 2 else 0.897))
        ribbon(
            g,
            r,
            lo,
            hi,
            r * (0.0049 if j != 0 else 0.0089),
            r * 0.009,
            copper * (0.685 if j % 2 else 0.472),
            0.54,
            0,
            m=h,
        )
    if open_ < 0.982:
        g.beads(V([pol(r, lo), pol(r, hi)]), SUN, 0.081 * r, 1.27)


def quattro(g, d, n, p, v):
    # Four opposite face pairs of an octahedron carry four rotary phases.
    for j, idx in enumerate([0, 1, 2, 3]):
        w = FREQ[j]
        axis = d.normal[idx]
        u = unit(np.cross(axis, Y))
        v0 = np.cross(axis, u)
        theta = 19 * w + (n - 3.0) * w * 1.32
        m = np.stack([u, v0, axis], axis=1)
        y = local(g, origin, m)
        radius = d.radius * 0.992
        ribbon(
            y,
            radius,
            theta - p * pi,
            theta + p * pi,
            d.radius * 0.009,
            d.radius * 0.024,
            CORAL * v,
            0.632,
        )
        ribbon(y, radius, theta - 0.271 * p, theta, 0.026 * radius, 0.029 * radius, SUN * v, 0.678)
        y.beads([pol(radius, theta)], SUN, 0.044 * radius, 1.311)
        g.add(y)


def system(g, n, p, dist, clock, highest=12):
    for step in range(2, highest + 1):
        j = (step - 2) // 2
        f = p if step == highest else 1.0
        current = step == highest
        if f < 0.001:
            continue
        rem = highest - step
        if current:
            gain = 1.18 if step % 2 else 1.0
        elif rem == 1:
            gain = 0.472
        elif rem == 2:
            gain = 0.232
        else:
            gain = 0.113 * exp(-0.123 * (rem - 3))
        if rem > 0 and 5 <= highest <= 8:
            gain *= 0.502
        if step % 2:
            part = local(g, origin, orientation(j, clock))
            facets(part, j, f, gain, 1.0 if current else 0.0, Z * dist, clock)
            if step == 3 and current:
                quattro(part, HULLS[0], n, f, 0.537)
            g.add(part)
        else:
            sphere(g, j, RADII[j], gain, f, clock, current)
            if current:
                measurements(g, RADII[j], step, f, 1.0)


def tangencies(g, step, t):
    """Light is registered at true face contacts and spherical vertices."""
    if step <= 2:
        return
    heat = win(t, -0.33, 0.46, 0.302, 0.366)
    if heat < 0.002:
        return
    i = (step - 3) // 2
    d = HULLS[i]
    if step % 2:
        contacts = d.inside * d.normal
        scale = d.inside
    else:
        contacts = d.p
        scale = d.radius
    v = contacts @ orientation(i, step + 0.372 * t).T / scale
    use = (v[:, 2] > -0.28) & (v[:, 2] < 0.87)
    if not np.any(use):
        return
    e = v[use]
    p = e * scale
    axis = normalise(np.cross(e, Z))
    tip = axis * (0.026 + 0.034 * heat) * scale
    along(g, p - tip, p + tip, 0.011 * heat * scale, SUN, 1.147 * heat)
    g.beads(p + Z * 0.031 * scale, BONE, 0.078 * scale, heat * 1.54)


def reticle(g, r, f, principal):
    # Precision marks approach the only point that is never allowed to move.
    for i in range(4):
        x = local(g, origin, rz(pi * i / 2))
        height = r * 2.33
        stop = lerp(1.244, 0.092, f)
        x.bar([height, 0, -0.093], [stop, 0, -0.093], 0.011, 0.014, GILT, 0.522)
        x.bar([stop, 0, 0.16], [stop + 0.621, 0, 0.16], 0.032, 0.033, VERMILION, 0.982)
        u = np.arange(15)
        s0 = 0.849 + u * 0.094
        along(
            x,
            grid(s0, np.zeros(15), -0.008),
            grid(s0, (0.78 * (u % 5 == 0) + 0.63) * 0.061, -0.008),
            0.013,
            PALE,
            0.46,
        )
        g.add(x)
    if principal:
        g.beads([origin], VERMILION, 0.135, 1.961)


def witness(q, k, n, f, dist):
    # A red tangent and a white torus occupy the same two world coordinates at
    # every scale. Moving the eye never changes the dimensions of the torus.
    from kepler import aperture

    extent = dist * 0.604
    r = 0.486
    h = -r * 1.18 - r * 0.022
    depth = 0.007
    bridge = 0.126
    pigment = VERMILION if k < 13 else OX * 0.37
    highlight = BONE if k < 13 else VERMILION * 0.074
    q.bar(
        [-extent, h - 0.5 * bridge, -depth],
        [extent, h - 0.5 * bridge, -depth],
        bridge,
        0.118,
        pigment,
        0.73,
    )
    q.bar([-extent, h - 0.004, 0.059], [extent, h - 0.004, 0.059], 0.008, 0.009, highlight, 0.713)
    ix = np.arange(-63, 64)
    begin = grid(ix * 0.139, h - 0.01, 0.064)
    along(q, begin, begin - grid(0, 0.032 + 0.046 * (ix % 5 == 0), 0), 0.0068, highlight, 0.55)
    seek = s(8.0, 13.0, n)
    q.contact = vec(
        -0.036 - 0.69 * max(0.0, 1.0 - f) + 2.214 * seek, h - 0.07, 0.051 + 0.139 * seek
    )
    red(q, q.contact, 0.131 + 0.088 * seek, 1.18)
    q.eye_mesh = len(q.m)
    white(q, origin, r, em=1.26)
    q.film_ring = (r, 1.0)
    if k >= 2:
        aperture(q, n, k, 0.0 if k == 13 else (n - k) / 0.372, dist)


def azimuth(g, R, rate, clock):
    """A distant machine. Twenty histories recede down the optical axis.
    Long vignettes of the same keys flank the near rim of the lens."""
    if rate < 0.001:
        return
    units = np.arange(20)[:, None]
    key = np.arange(24)[None, :]
    angle = T * (key + 0.0) / 24
    a = angle + 0.0032 * (units - 11.0) + 0.015 * clock
    z = 0.277 - 0.158 * units - 0.0049 * units**2
    # The front and rear galleries line up through the same vanishing point.
    rad = R * (1.407 - 0.012 * units + 0.038 * np.sin(0.31 * clock + 0.96 * units))
    pos = grid(rad * np.cos(a), rad * np.sin(a), z * R).reshape(-1, 3)
    polar = np.broadcast_to(a, (20, 24)).ravel()
    v = radial(polar)
    m = np.stack([radial(polar + pi * 0.5), -v, np.broadcast_to(Z, v.shape)], 2)
    hidden = np.tanh(abs(HIDDEN[-1, 4]) * 1.27)
    power = hidden**1.5 * (0.52 + 0.48 * np.cos(0.431 * units + 0.1 * clock) ** 4)
    gain = rate * sw(-0.46, 0.62, np.sin(angle * 3 + pi / 2) + 0.11) * np.exp(-0.083 * units)
    c = lerp(V([0.042, 0.017, 0.032]), V([0.25, 0.024, 0.013]), power[..., None])
    c *= gain[..., None]
    dim = R * grid(0.038 + 0.051 * power, 0.016 + 0.277 * power, 0.129 + power * 0.019)
    bars(g, pos, dim.reshape(-1, 3), m, c.reshape(-1, 3), 0.393)
    centres = pos - v * dim.reshape(-1, 3)[:, 1:2] * 0.49 + Z * 0.064 * R
    width = 0.009 + 0.07 * power
    col = lerp(V([0.321, 0.011, 0.002]), BONE, (power**3)[..., None]) * gain[..., None] * 0.46
    bars(g, centres, R * grid(width, 0.012, 0.017).reshape(-1, 3), m, col.reshape(-1, 3), 0.701)
    select = ((key % 3 == 0) & (units < 13)).ravel()
    span = R * (0.078 + 0.28 * hidden.ravel()[select, None])
    a = centres[select]
    along(g, a, a + v[select] * span, R * 0.0028, col.reshape(-1, 3)[select] * 1.7, 0.41)
    # Thin, parallel grooves, repeated across the flanks of the housing.
    alpha = angle.ravel() + 0.015 * clock - 0.03
    vs = radial(alpha)
    zs = R * radial(alpha + 0.5 * pi)
    wall = vs * R * 1.397
    for i in (-1, 1):
        a = wall + zs * 0.106 * i
        along(g, a + Z * R * 0.97, a - Z * R * 4.33, R * 0.013, OX * rate, 0.388)
        along(g, a + Z * R * 0.74, a - Z * R * 4.3, R * 0.0031, BONE * rate * 0.21, 0.412)
    # Small punctures, sampled from the last attention row.
    i = np.arange(144)
    v = T * (i + 0.5) / 144
    cold = radial(v) * R * 1.154
    history = HEADROAD.ravel()[i % 60] ** 0.41
    c = lerp(CRIMSON, BONE, history[:, None]) * rate
    along(g, cold, cold + radial(v) * R * (0.025 + 0.096 * history[:, None]), R * 0.0032, c, 0.751)


def rays(g, r, power):
    # Axes are antipodal. The length of each of the sixty ray pairs is a
    # monotone image of a real attention value. A secondary line records rank.
    ij = np.arange(120)
    phase = ij * T / len(ij)
    direction = radial(phase)
    strength = HEADROAD.T.ravel()[ij % 60] ** 0.317
    emphasis = ((ij % 10) == 0) * 0.094 + ((ij % 30) == 0) * 0.37
    H = 0.041 + 0.39 * strength + emphasis
    L = 0.026 + 0.133 * strength
    c = lerp(GILT, SUN, strength[:, None]) * power
    block = direction * r
    stab = block + direction * H[:, None] * r
    along(g, block, stab, r * (0.0024 + 0.0021 * (ij % 10 == 0)), c, 0.761)
    film = direction + (radial(phase + pi / 2) * 0.008)
    along(g, film * r, film * r * (1 + L[:, None]), 0.0067 * r, VERMILION * power, 0.64)
    graduations(g, r * (1.0 + H), ij, phase, r * 0.013, r * 0.013, r * 0.014, c, 0.679)
    g.beads(stab, BONE, r * 0.023, power * (strength + 0.06))


def measurements(g, r, k, p, light):
    # The measured coordinates sit on the circumference as tiny printed
    # plates. Their illuminated leading edge moves out from the pole.
    if p < 0.01:
        return
    i = np.arange(240)
    a = T * i / len(i)
    v = radial(a)
    field = np.abs(HIDDEN[6, 4, 19 - (i // 24), (i % 24)]) ** 0.76
    w = field / (field.max() + 1.0e-6)
    w *= sw(0.0, 0.18, p - abs(i / 120.0 - 1.0) + 0.19)
    ink = lerp(CLARET, BONE, w[:, None] ** 2.17)
    tick = sw(-0.026, 0.063, p - abs(i / 120.0 - 1.0) + 0.086)
    gain = (0.048 + 0.383 * (i % 5 == 0) + 0.565 * w) * tick * light
    a0 = v * r * 1.009 - Z * r * 0.052
    along(
        g,
        a0,
        a0 + r * v * (0.006 + 0.044 * w + 0.058 * (i % 60 == 0))[:, None],
        r * (0.0046 + 0.012 * w) * tick,
        ink * gain[:, None],
        0.637,
    )
    if k >= 6:
        d = np.arange(120)
        a = d * T / 120
        strength = HEADROAD.ravel()[d % 60] ** 0.34
        h = 0.008 + 0.076 * strength
        heat = (0.058 + 0.8 * strength)[:, None] * light
        graduates = lerp(CRIMSON, SUN, strength[:, None])
        graduations(
            g,
            r * (0.906 + h * 0.47),
            d,
            a,
            0.033 * r,
            h * r,
            0.028 * r,
            graduates * heat,
            0.428,
            center=-Z * 0.229 * r,
        )


def seal_off(q, dist, n):
    from relief import seal

    seal(q)
    # Look into the structure. The central cell and its original twelve blades
    # have become a single sign. Keep the outer chambers darker than the mark.
    for i in (1, 2, 3, 4):
        g = local(q, origin, rz(0.201 if i > 2 else 0.0) @ orientation(i, 12.0))
        facets(g, i, 1.0, (0.0, 0.086, 0.629, 0.028, 0.041)[i], 0.097, Z * dist, n)
        q.add(g)
    azimuth(q, 10.3, 0.224, 12.0)


def exposure(q, k, t):
    # The origin remains invariant in projection. Each withdrawal of the eye
    # makes room for the next inscribed shell.
    n = k + 0.372 * t
    p = s(-0.94, -0.086, t) if k < 13 else 1.0
    h = RADII[(min(k, 12) - 1) // 2]
    dist = max(6.03, h * 4.079) * (1.0 - 0.05 * t)
    if k == 1:
        dist = 4.693 - 0.213 * t
    if k == 13:
        dist = 34.83
    tilt = 16.0 * (1.0 - s(7.1, 13.0, n))
    q.cam(z=dist, roll=tilt if k < 13 else 14.06, fov=32.4)
    q.uniforms.update(night=1.0, veil=0.235, metal=0.014, alarm=0.019)
    q.t = n
    if k == 1:
        reticle(q, 1.0, p, True)
    witness(q, k, n, p, dist)
    if k == 13:
        seal_off(q, dist, n)
    elif k > 1:
        azimuth(q, h, 0.046 + 0.283 * s(2.0, 12.0, n), n)
        system(q, n, p, dist, n, k)
        tangencies(q, k, t)
        if k == 12:
            rays(q, h * 1.054, p * 0.61)
    if k <= 12:
        from operators import shutters

        shutters(q, k, t, dist)


# The outer sphere and the first sphere of the following order have identical
# radii. Scale is expressed in orders, so a unit translation gives the same
# picture. We cull geometry at the pixel and lens limits, never at an order.
VIEWPORT = 80.0
ANGLE = 32.4


def coronet(g, r, light):
    # Each repeated gate carries the six votes and their exact complements.
    clock = ODDS[1:, 0]
    for j in range(6):
        step = T / 6
        a = step * j + pi * 0.5
        b = a + step
        x = a + 0.018
        y = b - 0.018
        joint = lerp(x, y, clock[j])
        lvl = light * (0.8 + 0.2 * (j % 2 == 0))
        ribbon(g, r * 0.979, x, joint, r * 0.027, r * 0.066, VERMILION * lvl, 0.742, z=-r * 0.036)
        ribbon(g, r * 0.979, joint, y, r * 0.027, r * 0.066, SUN * lvl, 0.638, z=-r * 0.036)
        ribbon(g, r * 0.991, x, y, r * 0.0026, r * 0.039, BONE * lvl, 0.627, z=-r * 0.011)
    rays(g, r * 1.031, light * 0.924)
    measurements(g, r, 12, 1.0, light)
    ribbon(
        g, r * 1.076, 0, T, 0.0018 * r, 0.003 * r, CRIMSON * light, 0.734, z=-r * 0.019, count=438
    )
    ribbon(g, r * 0.946, 0, T, 0.0016 * r, 0.006 * r, BONE * light, 0.751, z=0.048 * r, count=384)


def trim(g, r, power):
    # Two engraved armillae. They cross along one common horizontal hinge.
    for t in [-1, 1]:
        a = rx(t * 1.203)
        ribbon(g, r, 0, T, 0.008 * r, 0.022 * r, CRIMSON * power, 0.543, m=a, count=210)
        ribbon(g, r * 0.992, 0, T, 0.0017 * r, 0.007 * r, BONE * power, 0.937, m=a, count=274)
        z = np.arange(60)
        ticks(
            g,
            origin,
            r,
            0.026 * r,
            VERMILION * power,
            0.46,
            a,
            count=60,
            major=10,
            w=0.0057 * r,
            d=0.016 * r,
        )
        pts = radial(T * z / 60) @ a.T
        hot = HEADROAD.ravel() ** 0.415
        g.beads(r * pts, BONE, r * 0.016, power * hot)


def lightwell(g, r, li):
    """A dual ring of short type blocks. Each run holds a complete 3 x 20
    attention row under two opposed lights."""
    i = np.arange(240)
    a = T * (i + 0.0) / len(i)
    u = radial(a)
    t = radial(a + 0.5 * pi)
    z = np.broadcast_to(Z, t.shape)
    axes = np.stack([t, -u, z], 2)
    data = HEADROAD.T.ravel()[i % 60]
    ff = np.abs(NEURONS[6, 1, 19, i % 48])
    h0 = data**0.43
    h1 = ff**0.53 / np.max(ff**0.53)
    for j, h in enumerate([h0, h1]):
        a1 = 0.038 + 0.103 * h
        y0 = 0.832 + 0.064 * j
        center = u * r * (y0 + a1[:, None] * 0.51) + Z * r * (0.104 * j - 0.231)
        color = lerp(CRIMSON, VERMILION, h[:, None] ** 0.72) * li * (0.137 + 0.711 * j)
        bars(g, center, grid(r * 0.0167, r * a1, r * (0.094 + 0.147 * h)), axes, color, 0.32)
        load = lerp(CRIMSON, SUN, h[:, None] ** 1.37) * li
        bars(
            g,
            center + Z * r * (0.058 + 0.074 * h[:, None]),
            grid(0.0152 * r, a1 * r * 0.817, 0.006 * r),
            axes,
            load,
            0.571,
        )
        if j == 1:
            p = center + Z * r * (0.063 + 0.074 * h[:, None])
            along(
                g,
                p + u * a1[:, None] * r * 0.501,
                p + u * a1[:, None] * r * 0.117,
                0.0036 * r,
                BONE * li * 0.392,
                0.676,
            )
    ribbon(g, r * 0.836, 0, T, 0.006 * r, 0.016 * r, CRIMSON * li, 0.601, count=278)
    ribbon(g, r * 0.918, 0, T, 0.0031 * r, 0.011 * r, SUN * li, 0.592, z=0.027 * r, count=314)
    ribbon(g, r * 0.907, 0, T, 0.0021 * r, 0.011 * r, VERMILION * li, 0.668, z=0.027 * r, count=314)


def travelling_cell(g, d, i, intensity, horizon, etch):
    """Crests slip into view at the edges of the field. Projected size
    determines the thickness of the line long before the contour is cut."""
    r = d.radius
    front = g.M.T @ Z
    depth = d.ends.mean(1) @ unit(front) / r
    f = sw(-0.73, 0.54, depth)
    k = (0.096 + 0.904 * f**1.64) * intensity
    width = (0.014, 0.009, 0.018, 0.024, 0.018)[i]
    w = r * width * (0.38 + 0.62 * f) * (0.93 + 0.28 * (i == 4)) * horizon
    a = d.ends[:, 0]
    b = d.ends[:, 1]
    u = normalise(b - a)
    v = normalise(a + b)
    z = np.cross(u, v)
    axes = np.stack([u, v, z], -1)
    hue = lerp(CRIMSON, VERMILION, f[:, None])
    key = 1.17 if i in (3, 4) else 0.542
    ink = hue * (k * key)[:, None]
    trim = lerp(VERMILION, BONE, f[:, None] * 0.788) * k[:, None]
    along(g, a, b, w, ink, 0.717)
    for s0 in (-0.76, 0.76):
        shift = v * w[:, None] * s0
        along(g, a + shift, b + shift, w * 0.149, trim * 0.543, 0.62)
    tips = sw(-0.77, 0.649, d.p @ unit(front) / r)
    g.beads(d.p, SUN, width * r * 2.41 * horizon, tips * intensity * 1.383)
    rods(
        g,
        d.p,
        r * width * 0.978 * horizon,
        unit_axes(d.p / r),
        hue[: len(d.p)] * intensity,
        0.717,
    )
    if i < 3 or etch <= 0.001:
        return
    # Keep the white field free. The tiny calibrations can be read on the
    # face at rest, then become the next inner ring on withdrawal.
    c = (a + b) / 2
    z0 = horizon * r
    blocks = 4 if i == 4 else 1
    for j in range(blocks):
        shift = (j - (blocks - 1) * 0.5) * 0.074 * r
        p = c + shift * u
        if i == 4:
            field = np.abs(NEURONS[6, 1, 19, j::4]) ** 0.582
            field = field / max(field)
        else:
            field = ODDS[1:, 1] * 2.1
        h = (0.035 + 0.088 * field) * z0
        paint = lerp(CRIMSON, VERMILION, field[:, None]) * k[:, None]
        bars(g, p - 0.5 * h[:, None] * v, grid(z0 * 0.031, h, w * 0.78), axes, paint, 0.46)
        bars(g, p - h[:, None] * v, grid(z0 * 0.031, w * 0.466, w * 0.78), axes, trim * etch, 0.789)
    i0 = np.arange(17)
    H = 0.011 + 0.019 * (i0 % 4 == 0)
    a1 = lerp(a[:, None], b[:, None], (0.213 + 0.005 * r / 0.8 + 0.011 * i0)[None, :, None])
    end = a1 + z0 * v[:, None] * H[None, :, None]
    along(
        g,
        a1.reshape(-1, 3),
        end.reshape(-1, 3),
        0.0027 * z0,
        np.repeat(trim * etch, 17, 0),
        0.655,
    )


def witness_marks(g, r, exposure):
    """The two opposite register marks on a cube's circumsphere can be followed
    through the next order. Each stroke is broken at the original pause."""
    for pole in (0.0, pi):
        mid = pole + radians(24.0)
        for a, b in ((-0.148, 0.048), (0.076, 0.119)):
            ribbon(
                g,
                r * 0.974,
                mid + a,
                mid + b,
                0.060 * r,
                0.018 * r,
                CRIMSON * exposure,
                0.637,
                z=0.072 * r,
                count=324,
            )
            ribbon(
                g,
                r * 0.974,
                mid + a,
                mid + b,
                0.042 * r,
                0.014 * r,
                SUN * exposure,
                1.018,
                z=0.086 * r,
                count=324,
            )


def recurrence(g, scale, salience, projection=1.0, interior=1.0):
    # The first sphere belongs to both orders. Render it only once.
    for i, d in enumerate(HULLS):
        height = d.radius * scale * projection / BORDER
        if height < 0.005 or height > 2.49:
            continue
        horizon = win(height, 0.007, 2.485, 0.061, 1.261)
        focus = win(height, 0.006, 1.765, 0.055, 0.818)
        focus *= 1.0 - 0.56 * s(1.106, 1.612, height)
        etch = win(height, 0.053, 1.657, 0.287, 0.658)
        dim = salience * (0.008 * horizon + 0.992 * focus)
        dim *= lerp(interior, 1.0, s(0.42, 1.26, height))
        if dim < 0.0001:
            continue
        # All five cells share one optical axis. There is no orientation noise.
        axis = aligned(d, 0, (0.0, pi, 0.0, pi, 0.0)[i])
        sub = local(g, origin, axis)
        level = dim * (0.397, 0.267, 0.984, 0.927, 0.982)[i]
        travelling_cell(sub, d, i, level, horizon * (0.116 + 0.884 * focus), etch)
        g.add(sub)
        r = d.radius
        if i in (2, 4):
            engraving = dim * (1.0 if i == 4 else 0.45)
            coronet(g, r, engraving)
            if etch > 0.005:
                lightwell(g, r, engraving * etch)
            if i == 4:
                trim(g, r, dim)
                witness_marks(g, r, dim)
        elif i == 3:
            ribbon(g, r, 0, T, r * 0.012 * horizon, r * 0.031, VERMILION * dim, 0.616, count=282)
            ribbon(
                g, r * 1.018, 0, T, r * 0.0036 * horizon, r * 0.018, BONE * dim, 0.712, count=274
            )
            ticks(
                g,
                origin,
                r * 1.024,
                0.034 * r,
                VERMILION * dim,
                0.726,
                count=180,
                major=15,
                w=0.005 * r * horizon,
                d=0.019 * r,
            )
            for a in (ry(0.906), ry(-0.906)):
                ribbon(
                    g,
                    r,
                    0,
                    T,
                    r * 0.0038 * horizon,
                    r * 0.009,
                    GILT * dim * 0.655,
                    0.531,
                    m=a,
                    count=243,
                )
        else:
            bright = VERMILION if i == 0 else BONE
            ribbon(
                g,
                r,
                0,
                T,
                r * (0.012 if i == 0 else 0.0041) * horizon,
                r * 0.032,
                bright * dim,
                0.38,
                count=270,
            )
            for side in (-1, 1):
                ribbon(
                    g,
                    r,
                    0,
                    T,
                    r * 0.0038 * horizon,
                    0.018 * r,
                    CRIMSON * dim,
                    0.355,
                    m=rz(pi * 0.5) @ ry(0.413 * side),
                    count=227,
                )
    # A point sprite stores its world-space diameter separately.
    for p in g.ps:
        p[:, 6] *= scale


def underexpose(g, light):
    """Exposure of the existing shutter. Its surface never moves with the light."""
    if light >= 1.0:
        return
    for p in g.m:
        p[:, 6:9] *= light
    for p in g.q:
        p[12:15] = V(p[12:15]) * light
    for p in g.instances:
        p[:, 12:15] *= light
    for p in g.ps:
        p[:, 7] *= light


def lift(dt):
    """Height of the lens in units of its axial separation from the centre."""
    return 0.655 * s(1.45, 5.57, dt) * (1.0 - s(5.57, TRAVEL[1], dt))


def galleries(q, orders, eye, wake, height):
    """The outer galleries use the same change of units as the central pin."""
    if wake < 0.0001:
        return
    # Three registers in geometric progression between successive orders.
    # Dividing r by the normalization factor always gives BORDER * PERIOD**(j/3).
    # The current field can see at most two adjacent registers. The others
    # lie beyond the angular limits of the shot.
    root = orders - START_ORDER
    near = int(np.floor(3.0 * (root + np.log(eye / VIEWPORT) / np.log(PERIOD))))
    glow = 0.238 + 0.417 * s(0.0, 0.36, height)
    for j in (near, near + 1):
        r = BORDER * PERIOD ** (j / 3.0 - root)
        size = r * VIEWPORT / (BORDER * eye)
        light = win(size, 0.553, 2.291, 0.418, 0.803)
        if light > 0.0001:
            azimuth(q, r, glow * wake * light, 0.0)


def retreat(
    q, orders, time, wake=1.0, *, eye=VIEWPORT, pitch=0.0, interior=1.0, pin_scale=None, halo=0.0
):
    from kepler import aperture

    height = 0.0 if pin_scale is None else lift(time)
    q.cam(y=eye * height, z=eye, ty=eye * pitch, roll=0.0, fov=ANGLE)
    q.uniforms.update(
        night=1.0 - 0.025 * wake, alarm=0.008 * wake, drive=0.0, veil=0.08 * wake, metal=0.0
    )
    q.t = time
    rootScale = PERIOD ** (-orders)
    anchor = local(q, origin, I * rootScale)
    q.eye_mesh = len(q.m) + len(anchor.m)
    white(anchor, origin, 0.486, em=1.26)
    q.film_ring = (0.486, 1.0)
    # The engraved plates belong to the first order, even when the camera
    # is already two orders away. Register them just once in physical space.
    registration = VIEWPORT / rootScale if pin_scale is None else VIEWPORT * PERIOD**START_ORDER
    aperture(anchor, 13.0, 13, 0.0, registration)
    for a in anchor.m:
        a[:, 3:6] /= rootScale
    for a in anchor.ps:
        a[:, 6] *= rootScale
    underexpose(anchor, wake * interior**2)
    q.add(anchor)
    start = int(np.floor(orders))
    for i in range(max(start - 2, 0), start + 4):
        scale = PERIOD ** (i - orders)
        g = local(q, origin, I * scale)
        recurrence(g, scale, wake, VIEWPORT / eye, interior)
        q.add(g)
    galleries(q, orders, eye, wake, height)
    if pin_scale is None:
        # Separate seamless scale study.
        red(q, Z * PIN_Z, 0.143 + 0.319 * np.exp(-16.0 * max(0.0, time)), 1.166, outer=False)
    else:
        # The pin and the shutter have a fixed separation. Both use the same
        # change of world units as the complete hierarchy.
        key = Z * (PIN_Z * pin_scale)
        r = PIN_RADIUS * pin_scale
        red(q, key, r, 1.1, outer=False)
        if halo > 0.001:
            q.ball(key + Z * (0.12 * r), r * 1.23, W, 0.45, 0.063 * r * halo)
            q.ball(key - Z * (0.12 * r), r * 1.37, SHADE, 0.24, 0.039 * r * halo)


# Seconds from the last vocal. Both horizontal filaments have disappeared at
# +0.543. Start withdrawing the lens after a brief interval of complete stillness.
RELEASE = 0.707
TRAVEL = (RELEASE, 7.074)
IRIS = (7.442, 7.646)
START_ORDER = 0.031
PIN_Z = 6.71
PIN_RADIUS = 0.156
STOP_RADIUS = 0.242
BACK = 12.14 * np.tan(radians(20.0))
GATE = np.tan(radians(ANGLE * 0.5))
CLOSE = PIN_Z + BACK * PIN_RADIUS / (GATE * STOP_RADIUS)


def tracking(t, a, b, ramp=0.52):
    """Distance from a smoothstep velocity profile with a long constant glide."""

    def integral(t):
        u = max(0.0, min(t / ramp, 1.0))
        return ramp * u**3 * (1.0 - 0.5 * u) + max(0.0, t - ramp)

    d = min(max(t - a, 0.0), b - a)
    return (integral(d) - integral(d - (b - a - ramp))) / (b - a - ramp)


def withdrawal(dt):
    """Axial camera distance, normalization of units, and target elevation per unit distance."""
    u = tracking(dt, *TRAVEL, ramp=0.637)
    distance = CLOSE * ((VIEWPORT / CLOSE) * PERIOD**2) ** u
    # Keep the near and far planes precise. Once the camera reaches 80 m,
    # divide ALL world coordinates and the eye by the same factor.
    unit_scale = min(1.0, VIEWPORT / distance)
    slip = s(RELEASE, 1.504, dt) ** 1.56
    # With the eye at (0, h*d, d) and aimed at (0, p*d, 0), the projected
    # origin lies at -p / ((1 + h*h - p*h) * GATE). Invert this so the
    # descent and the depth parallax can be composed independently.
    drop = 0.19 / BACK + 0.648 * slip - 0.439 * s(1.504, 2.795, dt) + 0.226 * s(2.795, 5.81, dt)
    track = GATE * drop * (1.0 - s(5.92, TRAVEL[1], dt))
    h = lift(dt)
    pitch = track * (1.0 + h * h) / (1.0 + h * track)
    return distance, unit_scale, pitch


def infinity(q, dt, radius=STOP_RADIUS):
    """The falling key is an illusion of the moving camera. Nothing lands."""
    fade = 1.0 - s(*IRIS, dt)
    q.uniforms.update(fade=fade)
    if fade <= 0.00001:
        return
    if dt < RELEASE:
        q.cam(z=12.14)
        red(q, -0.19 * Y, lerp(radius, STOP_RADIUS, s(0.19, 0.53, dt)))
        return
    distance, unit_scale, pitch = withdrawal(dt)
    orders = START_ORDER - np.log(unit_scale) / np.log(PERIOD)
    # Reflected light first catches the oversized contours at the very edge of
    # the picture. The inner aperture remains in the dark for another moment.
    wake = s(0.845, 2.052, dt) ** 1.62
    interior = s(1.342, 2.286, dt)
    q.uniforms.update(press=(interior**2, s(1.027, 1.392, dt) ** 1.65))
    retreat(
        q,
        orders,
        dt,
        wake,
        eye=distance * unit_scale,
        pitch=pitch,
        interior=interior,
        pin_scale=unit_scale,
        halo=1.0 - s(1.21, 1.98, dt),
    )
