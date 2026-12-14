"""The animal appears only in the wall's umbra. No face or character mesh.

The silhouette has twenty-four cross sections. The sign and magnitude of the
two banks of GELU values cut the two sides of each stripe. The outline itself
is authored. A repeatable, wrong next step is the only horizontal translation.
"""

from syntax import *
from spectrum import banks

DARK = V([0.0041, 0.0023, 0.0057])
BONE = V([1.0, 0.848, 0.649])
HEAT = np.tanh(NEURONS[0, 1, 16].reshape(2, 24))
STILL = int(TOKEN[17])
GUESS = int(GUESSES[2])
STEP = float(MOTION[GUESS, 0])
TARGET = vec(0.795, 1.296, 0)


def drift(u):
    return STEP * s(19.55, 21.24, u)


def shadowpos(u):
    return TARGET + MOTION[STILL] * s(19.55, 21.24, u)


def caress(u):
    first = bang(u, 18.10, 0.61)
    second = bang(u, 21.36, 0.50)
    return first + second


def taper(center, w):
    # The tangent's normal produces two offset boundaries of a moving shadow.
    t = np.gradient(center, axis=0)
    n = grid(-t[:, 1], t[:, 0], 0)
    n /= np.maximum(0.000001, np.linalg.norm(n, axis=1)[:, None])
    return np.stack([center + n * w[:, None], center - n * w[:, None]])


def bez(a, b, c, d, n=26):
    t = np.linspace(0, 1, n)[:, None]
    return (
        (1 - t) ** 3 * vec(*a)
        + 3 * t * (1 - t) ** 2 * vec(*b)
        + 3 * t**2 * (1 - t) * vec(*c)
        + t**3 * vec(*d)
    )


def imprint(g, u, cut, fade):
    # Local coordinates in the plane of the wall, in units of the tangent.
    # The head leads the shoulders while the tail is the last part to follow.
    step = drift(u)
    press = caress(u)
    p0 = vec(step - 0.65 * (1 - s(15.26, 17.70, u)), 0, 0.117)
    shift = rz(0.025 * sin(4.0 * u))
    beat = sin((u - 16.425) * pi)
    body = local(g, p0, shift)
    matte = lerp(cut, DARK, s(15.29, 16.02, u)) * fade
    red = lerp(matte, cut * fade, s(15.29, 16.02, u))

    def fill(z, points, c=matte):
        poly(body, [vec(x, y, z) for x, y in points], c, -2.67)

    # Hindquarters, waist and scapula. The lifted spine flows up to the nape.
    def column(t):
        x = -2.775 + 3.55 * t
        j = 0.178 * press
        top = (
            -0.701
            + 1.276 * np.clip(4 * t * (1 - t), 0.0, 1.0) ** 0.56
            - 0.19 * t
            + j * np.sin(pi * t)
        )
        low = -1.131 + 0.233 * np.sin(pi * (t - 0.23)) - 0.153 * t
        return x, top, low

    t = np.linspace(0.0, 1.0, 97)
    x, top, low = column(t)
    skin(body, np.stack([grid(x, low, 0), grid(x, top, 0)]), matte, -2.77)
    # Paired legs and the plane on which they stand.
    for hip, knee, foot, far in [
        (-1.885, -1.68, -1.84, 1),
        (0.026, -0.031, -0.331, 1),
        (-2.34, -2.65, -2.657, 0),
        (0.438, 0.607, 0.737, 0),
    ]:
        z = 0.011 if far else 0.023
        x0 = hip + 0.085 * beat
        phase = (step / STEP * 2.0 + (0.5 if far else 0) + (0.22 if hip < 0 else 0)) * T
        stride = sin(pi * step / STEP)
        foot += 0.254 * cos(phase) * stride
        fy = -2.25 + 0.26 * stride * max(0.0, sin(phase))
        bend = (-0.134 if hip < 0 else 0.067) * (0.7 + 0.3 * cos(3.1 * u))
        x1 = knee + bend
        pigment = matte if far == 0 else lerp(matte, red, 0.163)
        fill(
            z,
            [
                (x0 - 0.283, -1.041 if far else -0.82),
                (x0 + 0.275, -1.024 if far else -0.78),
                (x1 + 0.141, -1.52),
                (x1 - 0.14, -1.48),
            ],
            pigment,
        )
        fill(
            z,
            [
                (x1 - 0.143, -1.41),
                (x1 + 0.145, -1.43),
                (foot + 0.117, fy + 0.067),
                (foot - 0.096, fy),
            ],
            pigment,
        )
        fill(
            z,
            [
                (foot - 0.11, fy),
                (foot - 0.11, fy + 0.158),
                (foot + 0.19, fy + 0.157),
                (foot + 0.306, fy),
            ],
            pigment,
        )
    # A single articulated hook. The end travels in a smaller, delayed arc.
    lag = 0.37 * sin(1.56 * (u - 16.48)) - 0.315 * press
    tail = bez((-2.36, -0.74), (-3.6, -0.292), (-3.00 + lag, 1.48), (-3.37 + lag, 1.86))
    tail = np.concatenate(
        [
            tail,
            bez(
                (-3.37 + lag, 1.86),
                (-3.61 + lag, 2.56),
                (-4.42 + lag, 2.33),
                (-4.312 + lag, 1.814 - 0.188 * sin(2.04 * u)),
                27,
            )[1:],
        ]
    )
    tail[:, 1] = -0.74 + (tail[:, 1] + 0.74) * 0.943
    w = np.linspace(0.161, 0.086, len(tail)) + 0.018 * np.cos(np.linspace(0.07, 2.74, len(tail)))
    skin(body, taper(tail, w), matte, -2.67)
    circle(body, tail[-1], w[-1], matte, -2.67, n=22)
    for j in range(6):
        i = 7 + j * 6
        v = tail[i + 1] - tail[i - 1]
        v = v / np.linalg.norm(v)
        n = np.cross(Z, v)
        body.bar(
            tail[i] - n * w[i] + Z * 0.049,
            tail[i] + n * w[i] * 0.52 + Z * 0.049,
            0.026 + 0.067 * abs(HEAT[1, j]),
            0.022,
            red * 0.74,
            0.7,
        )
    # A faceted throat and muzzle, two sharp ears, no facial features.
    neck = vec(0.45, 0.007, 0.038) + vec(-0.13 * press, 0.262 * press, 0.0)
    a = 0.216 * press - 0.164 + 0.032 * beat
    m = rz(a)

    def head(v):
        return neck + m @ vec(*v)

    poly(
        body,
        [
            vec(-0.66, -0.59, 0.018),
            head((-0.52, 0.446)),
            head((0.459, 0.038)),
            vec(0.63, -1.035, 0.018),
        ],
        matte,
        -2.61,
    )
    # Shadows are cut with a common winding and overlap along the jaw.
    face = [
        (-0.66, 0.381),
        (-0.409, 0.721),
        (0.197, 0.70),
        (0.473, 0.559),
        (0.558, 0.315),
        (0.836, 0.235),
        (0.739, 0.048),
        (0.489, -0.094),
        (0.256, -0.111),
        (0.051, -0.44),
        (-0.372, -0.383),
    ]
    for pts in [
        face,
        [(-0.60, 0.48), (-0.622, 1.114), (-0.135, 0.592)],
        [(-0.131, 0.611), (0.286, 1.054), (0.289, 0.521)],
    ]:
        p = [head(v) for v in pts]
        poly(body, [head((-0.083, 0.348)), *p, p[0]], matte, -2.63)
    # The trace of the body has twenty-four measured, tapering cuts.
    j = np.arange(24)
    a = (j + 0.49) / 24
    span, upper, lower = column(a)
    u0 = np.linspace(0, 1, 18)[None, :]
    v = HEAT[0, :, None]
    h = HEAT[1, :, None]
    y = (
        upper[:, None]
        - (upper - lower)[:, None] * (0.155 + 0.60 * np.abs(v) + 0.116 * np.abs(h)) * u0
    )
    x = span[:, None] + (0.33 - 0.53 * a[:, None] + 0.083 * v) * np.sin(2.9 * u0)
    w = (0.012 + 0.065 * np.abs(h)) * (1 - u0) ** 0.83
    top = grid(x - w, y, 0.078)
    bottom = grid(x + w, y, 0.078)
    pts = np.stack([top[:, :-1], bottom[:, :-1], bottom[:, 1:], top[:, 1:]], 2).reshape(-1, 4, 3)
    from cave import faces

    ink = lerp(matte, red * (0.24 + 0.49 * np.abs(h) + 0.145 * (v > 0)), s(15.29, 16.02, u))
    faces(body, pts, np.repeat(ink, 17, axis=0), -2.641)
    # Backlight travels along the spine as the voice arrives.
    x, y, _ = column(t)
    contour = grid(x, y, 0.075)
    vol = banks(u + 160.0, -np.abs(x) * 0.102).mean(0)
    a = s(18.82, 19.63, u)
    wires(
        body,
        contour,
        contour + Y * (0.01 + vol * 0.457 * a)[:, None],
        0.012,
        0.035,
        BONE * (vol[:, None] ** 0.68) * a * fade,
        0.73,
        5,
    )
    g.add(body)
