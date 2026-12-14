"""Motion vocabulary. Every table here comes from the gesture predictor in train.py."""

from studio import *

with np.load(root / "gesture.npz", allow_pickle=False) as _capture:
    ODDS, MAP, HIDDEN, FORECAST, TOKEN, FREQ, LOSS, LOGITS = (
        _capture[tag]
        for tag in ("choice", "weights", "hidden", "prediction", "ids", "freq", "loss", "logits")
    )
with np.load(root / "circuit.npz", allow_pickle=False) as _scope:
    TRAINING, TRAIL, NEURONS, PROJECTIONS, UPDATE, AUTO = (
        _scope[tag] for tag in ("pre", "progress", "neurons", "qkv", "gradients", "outputs")
    )
STROKE = TOKEN[-5:]
GUESSES = FORECAST[0, 14:19].argmax(-1)
MOTION = V(
    [
        [0, 0, 0],
        [2.82, 1.54, 0],
        [1.94, 0, 0],
        [0.0, 0.0, 0.0],
        [-1.42, 1.41, 0.0],
        [3.26, -1.38, 0.0],
    ]
)
JOINTS = V([0.0, 0.94, 1.79, 2.40, 3.20, 4.0])
ROUTE = V(
    [[-3.28, -0.91, 0.0], *[[-3.28, -0.91, 0.0] + v for v in np.cumsum(MOTION[STROKE], axis=0)]]
)
FORESEEN = ROUTE.copy()
FORESEEN[1:] += MOTION[GUESSES] - MOTION[STROKE]
GOLD = (1.0, 0.46, 0.132)
COLD = (0.44, 0.62, 0.79)
DUSK = (0.058, 0.077, 0.13)
BLOOD = (0.39, 0.005, 0.001)
COAL = (0.009, 0.012, 0.022)


def stroke(t, trace=ROUTE):
    v = np.asarray(t)
    j = (np.searchsorted(JOINTS, v, side="right") - 1).clip(0, 4)
    return lerp(trace[j], trace[j + 1], sw(JOINTS[j], JOINTS[j + 1], v)[..., None])


def grid(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def draw_pins(q, p, dx, dy, dz, c, e, kind=0, m=None):
    centers = p.reshape(-1, 3)

    def shape(x):
        return np.asarray(x).ravel() if np.ndim(x) > 0 else x

    dirs = np.broadcast_to(I, (len(centers), 3, 3)) if m is None else m
    dim = grid(shape(dx), shape(dy), shape(dz))
    tint = V(c).reshape(-1, 3) if np.ndim(c) > 1 else c
    bars(q, centers, dim, dirs, tint, shape(e), kind)


def glyph(q, c, token, size, tone, em=0.63, m=I):
    if size < 0.001:
        return
    g = local(q, c, m)
    if token == 3:
        for side in [-1, 1]:
            g.box(
                [side * 0.174 * size, 0.0, 0.0],
                [size * 0.211, size * 0.807, 0.009],
                tone,
                em,
                kind=5,
            )
    elif token in (1, 2, 4, 5):
        u = unit(MOTION[token])
        w = np.cross(Z, u)
        a = u * size * 0.508
        g.bar(-a, a, 0.148 * size, 0.009, tone, em, 5)
        for sign in [-1.0, 1.0]:
            d = a - u * size * 0.063 + sign * size * 0.039 * w
            g.bar(d, d - 0.421 * size * (u - sign * w), size * 0.149, 0.009, tone, em, 5)
    else:
        rim(g, origin, 0.36 * size, 0.12 * size, tone, em, n=30, depth=0.007)
    q.add(g)


def key(q, pos, token, size, face=RED, ink=BLACK, rot=I, em=0.53):
    if size < 0.01:
        return
    g = local(q, pos, rot)
    g.box([0, 0, -size * 0.144], [size, size, 0.288 * size], face, em)
    g.box([0, size * 0.469, 0.006], [size, 0.036 * size, 0.009], P, 0.36)
    glyph(g, vec(0, 0, 0.013), token, size * 0.69, ink, 0.83)
    q.add(g)


def row(q, n, origin1, xstep, ystep, fill, tone=R):
    # One sampled embedding. The sign is engraved on the two sides of the axis.
    h = HIDDEN[0, 0, n]
    p0 = origin1 + np.arange(24)[:, None] * xstep
    p1 = p0 + np.sign(h)[:, None] * ystep * np.abs(h)[:, None] * fill
    wires(q, p0, p1, np.linalg.norm(xstep) * 0.76, 0.024, np.where((h > 0)[:, None], tone, W), 0.52)
    q.beads(p1, W, 0.042, 0.68 * fill)


def matrix(
    q, loc, width, p=1.0, light=0.74, h=1, version=0, layer=1, depth=0.1, ink=None, scan=0.0
):
    if p < 0.001 or light < 0.0001:
        return
    a = MAP[version, layer, h]
    n = len(a)
    i, j = np.tril_indices(n)
    k = width / n
    x = (j - (n - 1) * 0.5) * k
    y = ((n - 1) * 0.5 - i) * k
    power = a[i, j] ** 0.46
    visibility = sw(-0.015, 0.07, p * 1.13 - (i + 0.23 * j) / (n * 1.22))
    lamp = 0.47 * np.exp(-np.abs(i - scan * n) * 1.48) if scan > 0.0 else 0.0
    w = visibility * light
    base = lerp(V(BLOOD if ink is None else ink), V(RED), np.clip(power[:, None] * 1.85, 0, 1))
    col = lerp(base, V(W), sw(0.43, 0.91, power)[:, None])
    cols = col * ((0.047 + 0.92 * power + lamp) * w)[:, None]
    draw_pins(
        q,
        loc + grid(x, y, depth * power * 0.5),
        k * 0.815,
        k * 0.828,
        depth * (0.128 + power),
        cols,
        0.87,
        5,
    )
    if scan > 0:
        active = np.abs(i - scan * n) < 1.4
        q.beads(
            loc + grid(x[active], y[active], depth * (power[active] + 0.127)),
            W,
            0.29 * k,
            power[active] * w[active] * 1.5,
        )


def strain(q, pathset, colors, width=0.01, em=0.52):
    a = np.asarray(pathset)
    wires(q, a[:, :-1].reshape(-1, 3), a[:, 1:].reshape(-1, 3), width, width, colors, em)
