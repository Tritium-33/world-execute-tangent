"""A family of surfaces shared by the fruit, the pupil and the oscillator."""

from syntax import *
from dynamics import level
from gnomon import witness
from meridian import day, pendulum


def body(u, a, is_berry):
    c = np.cos(u)
    r = np.maximum(0.0, np.sin(u))
    if is_berry:
        d = 2.421 * r**0.87 * (1.0 + 0.093 * c) * (1.0 + 0.063 * np.cos(6 * a) * r)
        x = d * np.cos(a)
        z = d * np.sin(a)
        y = 2.07 * c - 0.39 * np.exp(-13 * r**2) * c + 0.053 * r * np.cos(6 * a)
    else:
        d = 1.368 * r**0.79 * (1.0 - 0.46 * c)
        x = d * np.cos(a) + 0.42 * c * c + 0.17 * c
        z = d * np.sin(a)
        y = 2.93 * c
    return np.stack(np.broadcast_arrays(x, y, z), -1)


@lru_cache(2)
def emitter():
    i, j = np.indices((72, 96))
    u = pi * (i + 0.5) / 72
    a = T * j / 96
    bank = HIDDEN[0, 4, i % 20, j % 24]
    dots = grid((j - 47.5) * 0.101, (i - 35.5) * 0.055, -0.128 * bank)
    filaments = body(u, a, False)
    return dots, filaments, bank


def development(q, u, shadow=None):
    # Each coordinate of the held vector displaces one line in the wire model.
    # The fruit is analytical geometry. It is lit and unfolded by the learned representation.
    if u > 3.63 or u <= -1.0:
        return
    d = win(u, -1.0, 3.63, 0.674, 1.62)
    if d < 0.001:
        return
    u0 = max(0.0, u)
    east = 1.80 * X - 0.22 * Z + 0.12 * Y
    rot = (
        rz(-0.64 + 0.12 * sin(0.66 * u0))
        @ rx(0.24 - 0.55 * s(2.67, 6.35, u0))
        @ ry(1.06 * sin(0.34 * u0))
    )
    dots, fruit, h = emitter()
    k = sw(
        -0.22 + np.clip(0.33 + 0.172 * h, 0.0, 0.72) + 0.0056 * np.arange(72)[:, None],
        1.811 + 0.004 * np.arange(96)[None, :],
        u,
    )
    src = dots @ (rz(0.236) @ rx(1.05 - 0.31 * d)).T
    src += vec(-0.38, -1.29, 0.0)
    target = (fruit @ rot.T) + east
    if shadow is not None:
        target = lerp(target, shadow, s(0.0, 0.416, u))
    pts = lerp(src, target, k[..., None])
    pts[:, :, 1] += np.tanh(h) * np.sin(pi * k) * 0.846
    sh = 0.387 + 0.74 * np.abs(h)
    q.beads(
        pts.reshape(-1, 3),
        np.where((h > 0.43)[..., None], V(CREAM), V(R)).reshape(-1, 3),
        0.059,
        (sh * d).ravel(),
    )
    if u > 0.0:
        tone = win(u, 0.01, 2.687, 0.343, 0.822)
        idx = int(70 * s(0.0, 2.131, u))
        wire = lerp(src[idx], target[idx], s(0.01, 1.9, u))
        chain(q, wire, 0.023 * tone, 0.022, W, 0.712)


# The cabinet is seen end-on three times. Only the silhouette is figurative.
# Rows of the final hidden state open the slotted diaphragm and displace
# the corresponding louvres. The gesture model has no fruit or animal classes.
def channel(u):
    a = lerp(HIDDEN[0, 4, 15], HIDDEN[0, 4, 16], s(6.39, 9.36, u))
    return np.tanh(lerp(a, HIDDEN[0, 4, 17], s(14.41, 16.00, u)) / 3.4)


def fruit(q, b):
    if b < 24:
        from cave import cave

        cave(q, b)
    else:
        witness(q, b - 24)


def scales(q, u, role=False):
    a = s(1.334 if role else 2.602, 3.631 if role else 4.063, u)
    b = s(4.321 if role else 5.489, 6.092 if role else 6.89, u)
    y = 0.27 - 0.61 * a + 0.71 * b
    q.cam(
        -1.17 + 2.36 * b,
        0.42,
        13.0 - 0.83 * s(0, 7.4, u),
        0.0,
        -0.24,
        0.0,
        3.0 - 6.0 * a + 3.0 * b,
        40.0,
    )
    o = vec(0.0, -0.31, 0.0)
    m = rz(y)
    # A hinge pivots between opposed letter punches.
    g = local(q, o, m)
    rail(g, [-5.79, 0, 0], [5.79, 0, 0], 0.31, rule=True)
    punch = win(u, 0.006, 7.976, 0.576, 0.559)
    for j, ch in enumerate("SM" if role else "FM"):
        if punch < 0.002:
            break
        side = 2 * j - 1
        w = 1 - a + b if j else a - b
        k = side * 4.14
        pos = vec(k, 0, 0.32)
        # Each stamped foil folds up out of the rail. At the other end of
        # the shot the same lip is free to carry the shadow or the bob.
        flap = side * (1.0 - punch) * 1.37
        t = local(g, pos, rz(-y * 0.57) @ ry(flap) * punch)
        rim(t, vec(0, 0, -0.116), 1.141, 0.073, SHADE, 0.21, depth=0.193)
        rim(t, vec(0, 0, 0.015), 1.125, 0.015, V(CREAM) * (0.246 + 0.534 * w), 0.548)
        rim(
            t,
            vec(0, 0, -0.22),
            1.289,
            0.019,
            V(R) * (0.27 + 0.41 * w),
            0.487,
            3.19 - 0.87 * side,
            5.13 - 0.87 * side,
        )
        t.bar([0, -0.86, -0.11], [0, -2.27, -0.15], 0.017, 0.03, W, 0.32)
        rim(t, vec(0, 0, -0.1), 1.40, 0.017, W, 0.47, 0.39 + side * 0.87, 4.27 + side * 0.87)
        circle(t, origin, 1.148, lerp(V(CHAR), V(RED), w), 0.26)
        label(t, ch, vec(0, 0, 0.06), 1.44, CREAM if not j else W, font="bold", light=0.71)
        g.add(t)

    # Repeat the same reach twice. On the second pass the projected response leaves early.
    def grip(t):
        return -2.721 * s(0.477, 3.387, t) + 5.442 * s(3.822, 6.214, t)

    def location(x, k):
        return vec(x, 0.679 + 0.081 * k, 0.417)

    if not role:
        x = grip(u)
        x0 = grip(u - 0.731)
        pickup = location(x, 0.0)
        driver = vec(x0, 0.028, 0.286)
        q.mouse_at(
            o + m @ pickup,
            win(u, 0.12, 7.884, 0.3),
            1.06,
            click=bang(u, 3.405, 0.157) + bang(u, 6.247, 0.13),
        )
    else:
        x0 = grip(u + 0.498)
        # The borrowed arrow tries to go back once. It stays with its owner.
        wanted = grip(u - 0.571) - 1.571 * bang(u, 5.328, 0.49)
        x = lerp(wanted, x0, s(5.27, 6.789, u))
        pickup = location(x, 0.0)
        driver = vec(x0, 0.028, 0.286)
        # Quantize just the THIRD motion before connecting it to the red output.
        ink = win(u, 3.096, 6.76, 0.718, 0.518)
        if ink > 0.014:
            glyph(g, pickup + 0.037 * Z, 3, 0.346 * ink, W, 0.863 * ink)
            glyph(
                g, driver + vec(0.051, -0.629, 0.05), int(GUESSES[2]), 0.453 * ink, R, 0.807 * ink
            )
            near = vec(wanted, 0.754, 0.393)
            g.bar(near, pickup, 0.017, 0.018, V(CREAM) * ink, 0.612, 5)
            rim(g, near, 0.047, 0.024, WHITE, 0.66)
        q.mouse_at(
            o + m @ location(wanted, 0.0),
            win(u, 0.05, 7.79, 0.21, 0.57),
            0.886,
            off=(16.0, 19.0),
            click=bang(u, 4.86, 0.18),
        )
    g.bar(driver, pickup, 0.071 if role else 0.021, 0.049, RED if role else CREAM, 0.673)
    u0 = np.linspace(0.0, 1.0, 48)
    if abs(pickup[0] - driver[0]) > 0.01:
        rows = grid(lerp(driver[0], pickup[0], u0), lerp(driver[1], pickup[1], u0), 0.426)
        i = round(s(0.0, 1.0, (u * 1.8) % 1.0) * 47)
        if not role:
            i = 47 - i
        g.beads(rows[[i]], R if role else W, 0.135, 0.918)
    g.bar([driver[0], -0.196, 0.14], [driver[0], -0.454, 0.14], 0.061, 0.086, RED, 0.697)
    white(g, pickup, 0.397)
    red(g, driver, 0.246)
    q.add(g)
    # The bright designation changes to the precise sung letter.
    if u > 2.41:
        q.uniforms["alarm"] = 0.041 + 0.067 * bang(u, 3.01, 0.48) + 0.096 * bang(u, 5.28, 0.43)


def reversal(q, b):
    if b < 8:
        scales(q, b)
    elif b < 16:
        day(q, b - 8)
    elif b < 24:
        scales(q, b - 16, True)
    else:
        pendulum(q, b - 24)
