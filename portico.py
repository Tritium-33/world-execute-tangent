"""A challenge from the registration rail, seen from below the query."""

from syntax import *
from gnomon import hub, structure, shadow
from dynamics import level


@lru_cache(None)
def aperture():
    """Cut a condensed, geometric ILLEGAL into a lintel measured in cap heights.

    Each pair is the horizontal section of a hole. Splitting at the corners
    rather than sampling a bitmap keeps the openings clean in perspective.
    """

    def holes(y, row):
        x = 0.0
        for ch in "ILLEGAL":
            if ch == "I":
                yield x, x + 0.235
                x += 0.235
            elif ch == "L":
                yield x, x + (0.559 if row < 0.2 else 0.231)
                x += 0.559
            elif ch == "E":
                yield x, x + (
                    0.587 if row < 0.2 or row > 0.8 else 0.526 if 0.403 < row < 0.586 else 0.231
                )
                x += 0.587
            elif ch == "G":
                inset = max(0.0, 0.081 - y, y - 0.919)
                if row < 0.2 or row > 0.8:
                    yield x + inset, x + 0.701 - inset
                else:
                    yield x, x + 0.218
                    if row < 0.569:
                        yield x + (0.346 if row > 0.395 else 0.483), x + 0.701
                    elif row > 0.672:
                        yield x + 0.483, x + 0.701
                x += 0.701
            elif ch == "A":
                outer = 0.193 * y
                inner = 0.222 + 0.193 * y
                if 0.229 < row < 0.401 or row > 0.757:
                    yield x + outer, x + 0.736 - outer
                else:
                    yield x + outer, x + inner
                    yield x + 0.736 - inner, x + 0.736 - outer
                x += 0.736
            x += 0.094

    y = [
        -0.223,
        0.0,
        0.081,
        0.2,
        0.229,
        0.395,
        0.401,
        0.403,
        0.569,
        0.586,
        0.672,
        0.757,
        0.8,
        0.919,
        1.0,
        1.223,
    ]
    faces, wall, floor = [], [], []
    span = list(holes(0.0, 0.0))[-1][1]

    def section(v, r):
        parts = list(holes(v, r)) if 0.0 < r < 1.0 else []
        bounds = [-1.12] + [p for interval in parts for p in interval] + [span + 1.12]
        return np.array(bounds).reshape(-1, 2) - span / 2

    for y0, y1 in zip(y, y[1:]):
        middle = (y0 + y1) * 0.5
        lower = section(y0, middle)
        upper = section(y1, middle)
        for (l, r), (m, n) in zip(lower, upper):
            a, b = vec(l, y0 - 0.5, 0.0), vec(r, y0 - 0.5, 0.0)
            c, d = vec(n, y1 - 0.5, 0.0), vec(m, y1 - 0.5, 0.0)
            faces.append([a, b, c, d])
            for p, q in ((a, d), (c, b)):
                wall.append([p, q, q - 0.116 * Z, p - 0.116 * Z])
            for p, q in ((a, b), (c, d)):
                floor.append([q, p, p - 0.116 * Z, q - 0.116 * Z])
    return span, V(faces), V(wall), V(floor)


def surface(q, facets, tone, emission):
    verts = facets @ q.M.T + q.p
    normal = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    normal /= np.maximum(1.0e-9, np.linalg.norm(normal, axis=1, keepdims=True))
    data = np.empty((len(verts), 4, 10), np.float32)
    data[:, :, :3] = verts
    data[:, :, 3:6] = normal[:, None, :]
    data[:, :, 6:9] = tone
    data[:, :, 9] = emission
    q.m.append(data[:, [0, 1, 2, 2, 3, 0]].reshape(-1, 10))


def lintel(q, t, hinge, light):
    if t < 0.0002:
        return
    span, faces, walls, floors = aperture()
    g = local(q, origin, rx(hinge) * 1.893)
    surface(g, faces, V([0.008, 0.007, 0.011]) * t, 0.047)
    surface(g, walls, V([0.32, 0.021, 0.012]) * light, 0.192)
    surface(g, floors, V([0.76, 0.065, 0.021]) * light, 0.19)
    # The light is a real second surface, visible only through the cuts.
    lamp = lerp(V([1.47, 0.047, 0.009]), V([1.69, 0.554, 0.171]), light**3)
    g.box([0.0, 0.0, -0.133], [span + 2.15, 1.401, 0.029], lamp, light, kind=5)
    for side in (-1.0, 1.0):
        g.box([0.0, 0.755 * side, -0.086], [span + 2.24, 0.067, 0.222], CHAR, 0.13)
        g.box([0.0, 0.783 * side, 0.039], [span + 2.24, 0.012, 0.011], V(RED) * t, 0.74)
        x = (span / 2 + 5.11) * side
        g.box([x, 0.0, -0.077], [8.0, 1.573, 0.24], V([0.011, 0.008, 0.012]), 0.09)
        g.box([x, -0.765, 0.072], [8.0, 0.012, 0.018], V(RED) * t, 0.594)
        h = (span / 2 + 0.64) * side
        g.box([h, 0.0, -0.045], [0.063, 1.54, 0.156], V(SHADE) * t, 0.191)
        for i in range(3):
            g.box(
                [h + side * (0.11 + 0.051 * i), -0.66, 0.013],
                [0.018, 0.113, 0.023],
                V(CREAM) * light,
                0.571,
                rz(-0.41),
            )
    q.add(g)


# A single travelling shot. Neither the camera nor the vanishing point is at
# the centre of the disc. The last pose is the entrance to the well.
TRACK = (
    (0.0, 1.09, 0.19, 10.618, 0.28, 0.0, 0.0, 9.52, 41.0),
    (2.91, 2.73, -1.77, 12.32, 0.15, 0.81, -0.27, 4.87, 51.0),
    (5.92, 1.72, -4.06, 11.14, -0.24, 1.51, -0.96, 13.21, 59.0),
    (8.21, -1.68, -4.18, 10.13, -0.39, 1.65, -0.91, 17.7, 61.0),
    (10.31, -3.68, -3.42, 9.54, -0.81, 1.56, -0.85, 11.3, 63.0),
    (11.82, -2.84, -2.85, 9.741, -0.18, 1.29, -0.67, 8.11, 58.0),
    (14.18, 0.96, -2.19, 9.04, 0.04, 1.11, -0.43, 6.73, 52.3),
    (16.0, 1.3, 0.76, 9.92, 0.17, 0.02, 0.0, 3.4, 48.0),
)


def verdict(q, u):
    q.cam(*glide(u, TRACK))
    # The white mark tries to go back. The entire machine notices the halt.
    arrival = ramp(0.0, 2.47, u)
    turn = ramp(2.05, 7.372, u)
    focus = ramp(7.32, 8.85, u) * (1 - ramp(11.1, 12.7, u))
    attention = s(8.1, 9.16, u) * (1 - s(10.04, 11.72, u))
    disallow = ramp(9.793, 10.751, u)
    fall = ramp(10.923, 12.134, u)
    leave = ramp(14.15, 16.0, u)
    lit = 1.0 - ramp(14.64, 15.864, u)
    tilt = lerp(0.077, 0.172, leave)
    beam = rz(tilt) @ ry(0.257 * leave)
    stage = lerp(vec(-0.24, -0.26, 0.0), vec(0.0, -0.318, 0.0), arrival)
    stage = lerp(stage, beam @ vec(0.0, -0.62194, 0.0), leave)
    track = local(q, stage, beam)
    x = (0.71 + 0.753 * arrival - 2.97 * s(3.03, 7.77, u) + 0.561 * s(10.29, 12.216, u)) * (
        1.0 - leave
    )
    r = lerp(0.434, 0.219, turn)
    r = lerp(r, 0.414, leave)
    h = lerp(lerp(0.53, r * 1.226 + 0.077, arrival), 0.62194, leave)
    point = vec(x, h, lerp(0.24, 0.139, arrival) * (1 - leave))
    ring = stage + beam @ point
    rail(
        track,
        [-15.0, 0.0, 0.0],
        [15.0, 0.0, 0.0],
        lerp(0.275, 0.149, arrival) + 0.087 * leave,
        R,
        0.561,
        False,
        False,
        0.176,
    )
    track.box([0.0, -0.196 + 0.053 * leave, -0.163], [29.36, 0.106, 0.422], SHADE, 0.084)
    track.box([0.0, -0.252 + 0.085 * leave, 0.06], [29.34, 0.014, 0.042], RED, 0.31)
    # The scale on the bridge is stationary. It witnesses a real reversal.
    k = np.arange(-100, 101)
    starts = grid(k * 0.151, 0.055, 0.099)
    wires(
        track,
        starts,
        starts - Y * np.where(k % 8 == 0, 0.072, 0.034)[:, None],
        0.009,
        0.008,
        V(BLACK),
        0.32,
        5,
    )
    q.add(track)
    # The same twenty hinged modules as in the eclipse, now at a distance.
    # The moon retreats. As the radius increases, the bottom gap stays over the rail.
    radius = lerp(4.09, 9.63, arrival) + 1.94 * turn
    centre = glide(
        u,
        (
            (0.0, 2.39, 3.76, -8.76),
            (2.91, 2.67, 9.74, -10.14),
            (6.2, 2.571, 11.29, -11.42),
            (10.13, 0.83, 11.07, -11.17),
            (13.38, 1.241, 10.67, -10.34),
            (16.0, 0.12, 10.73, -14.74),
        ),
    )
    m = rz(0.116 - 0.067 * turn) @ ry(0.132 * turn) @ rx(0.068 * arrival)
    a = local(q, centre, m)
    target = m.T @ (ring - centre)
    phase = -1.462 + (atan2(target[1], target[0]) + 1.462) * 0.768
    # The bearing vanishes at the end of the shot. Keep the actor and the
    # bridge in the same depth buffer as the architecture throughout.
    if lit > 0.0002:
        circle(a, origin, radius, V([0.937, 0.016, 0.006]) * lit, 0.34, n=384)
        eclipse = 0.826 * ramp(5.25, 8.91, u)
        shadow(
            a,
            radius,
            1.0 - s(0.36, 3.391, u) + eclipse,
            1.0 - arrival + 0.88 * eclipse,
            0.055 + 0.784 * turn,
        )
        structure(
            a,
            radius,
            6,
            target,
            0.71 + 0.29 * arrival,
            0.293,
            phase,
            turn,
            focus,
            attention,
            lit,
            fall,
        )
        rim(a, 0.059 * Z, radius * 0.991, 0.011 * radius, V(CR) * lit, 0.514)
        rim(a, 0.079 * Z, radius * 0.981, 0.003 * radius, V(CREAM) * lit, 0.74, -0.79, 3.862)
        q.add(a)
    # The little dot is the query. It recedes to the middle of the aperture
    # and returns to its original place on the rail in front of the archive.
    dock = stage + beam @ vec(-0.741, 0.0, 0.156)
    ball = lerp(stage + beam @ vec(0.53, -0.004, 0.26), centre + m @ Z * 0.44, arrival)
    ball = lerp(ball, dock, leave)
    hub(q, ball, 0.229 + 0.414 * arrival - 0.474 * leave, arrival * (1 - leave))
    axis = unit(q.camera[0] - ring)
    right = unit(np.cross(Y, axis))
    plane = np.stack((right, np.cross(axis, right), axis), 1)
    white(q, ring, r, o=plane, em=1.28)
    pause = win(u, 6.49, 12.05, 0.83, 0.584)
    if pause > 0.001:
        # The remembered third gesture is enlarged above its source, then
        # scored out by the same sloping cut that removed LEAVE.
        mark = local(q, ring + beam @ Y * 0.927, plane @ rz(0.213))
        glyph(mark, 0.037 * Z, int(STROKE[2]), 0.794 * pause, W, 0.856)
        if disallow > 0.001:
            p = vec(-0.541, -0.358, 0.119)
            e = lerp(p, vec(0.541, 0.358, 0.119), disallow)
            mark.bar(p - 0.023 * Z, e - 0.023 * Z, 0.239 * pause, 0.044, BLACK, 0.016)
            mark.bar(p, e, 0.162 * pause, 0.052, HOT, 0.79)
        q.add(mark)
    if fall > 0.0001:
        # A solid girder drops into the light. The word is the negative space.
        base = vec(0.24, lerp(8.741, 2.891, fall) - 11.396 * leave, -3.891 + 1.56 * fall)
        girder = local(q, base, rz(0.128) @ ry(-0.136 + 0.248 * leave))
        lamp = s(11.472, 12.159, u) * (1.0 - s(14.28, 15.18, u))
        lintel(girder, fall, (1.0 - fall) * -0.97, lamp)
        q.add(girder)
    q.uniforms.update(
        alarm=0.044 + 0.145 * arrival + 0.168 * attention - 0.045 * leave,
        night=0.36 * turn + 0.36 * leave,
    )
