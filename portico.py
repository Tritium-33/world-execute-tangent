"""A challenge from the registration rail, seen from below the query."""

from syntax import *
from gnomon import hub, structure, shadow
from delight import register


def refused(track, u, eye, point, radius):
    """The same cutting die, at the far end of the same rail."""
    rise = ramp(10.223, 11.65, u)
    sink = ramp(14.14, 15.73, u)
    size = rise * (1.0 - sink)
    if size <= 0.001:
        return
    # Revisit the original opening, squeeze it to the final checkpoint's
    # measured aperture, then enforce the mask across the residual slit.
    narrow = ramp(11.12, 11.86, u)
    refuse = ramp(12.23, 12.69, u)
    gap = lerp(float(ODDS[0, 1]), float(ODDS[-1, 1]), narrow) * (1.0 - refuse)
    r = 2.317 * size
    center = vec(-2.346, 0.078 + 1.051 * r, 0.139)
    yaw = 1.301 - 0.692 * rise + 0.551 * refuse + 0.49 * sink
    register(track, center, r, yaw, gap, -1, 0.304 * size, 1.0 - sink)
    if 11.56 < u < 12.69:
        # Reject the attempted move on contact with the emitting face.
        # Account for both camera-facing tori, including the fine outer line.
        normal = ry(yaw) @ Z
        sight = unit(eye - (track.p + track.M @ point))
        front = sight @ (track.M @ normal)
        angle = sqrt(max(0.0, 1.0 - front * front))
        reach = max(radius * (angle + 0.133), radius * (angle * 1.18 + 0.022) + 0.013 * front)
        stop = 0.152 * size + 0.019 * r + reach
        point[0] += max(0.0, stop - normal @ (point - center)) / normal[0]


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
    if u > 10:
        # An abortive reverse traversal. The ring is held against the
        # entry face before ejecting it down the rail towards the well.
        motion = glide(
            u,
            (
                (10.0, -1.507, 0.346, 0.139),
                (10.72, -0.212, 0.782, 0.139),
                (11.21, -0.245, 1.985, 0.139),
                (11.99, -1.849, 2.514, 0.139),
                (12.27, -1.883, 2.513, 0.139),
                (12.69, -1.011, 2.183, 0.139),
                (13.23, -0.339, 0.345, 0.139),
                (13.67, -0.256, 0.677, 0.139),
                (14.19, -0.227, 0.345, 0.139),
            ),
        )
        point = lerp(point, motion, win(u, 10.0, 15.804, 0.411, 1.669))
        refused(track, u, q.camera[0], point, r)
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
    pause = win(u, 6.49, 11.514, 0.83, 0.633)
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
    q.uniforms.update(
        alarm=0.044 + 0.145 * arrival + 0.168 * attention - 0.045 * leave,
        night=0.36 * turn + 0.36 * leave,
    )
