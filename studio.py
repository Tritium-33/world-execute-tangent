"""Units on the registration plane. 16 by 9 is the neutral visible width and height."""

from stage import *
from typography import label, around, length
from math import log, log2, atan, ceil, floor

BPM = 130.0
SCALE = 60 / BPM
ORIGIN = 0.166
VIEW = 4.5 / np.tan(radians(20))
RED = (1.0, 0.032, 0.006)
HOT = (1.68, 0.105, 0.016)
CR = (0.64, 0.012, 0.003)
BLACK = (0.004, 0.004, 0.006)
CHAR = (0.030, 0.032, 0.038)
SHADE = (0.19, 0.012, 0.006)
STEEL = (0.206, 0.213, 0.238)
CREAM = (0.96, 0.822, 0.629)
SILK = (1.0, 0.934, 0.826)
WHITE = (1.0, 0.98, 0.93)
Z = V([0.0, 0.0, 1.0])
X, Y = I[:2]
origin = np.zeros(3)


def vec(x=0.0, y=0.0, z=0.0):
    return V([x, y, z], float)


def pol(r, a, z=0.0):
    return vec(r * cos(a), r * sin(a), z)


def flat(a):
    return rz(a) if np.isscalar(a) else a


def sw(l, r, x):
    t = np.clip((x - l) / (r - l), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def win(b, a, z, w=0.5, d=None):
    return s(a, a + w, b) * (1 - s(z - (d if d is not None else w), z, b))


def cyc(b, rate=1.0):
    return b / rate % 1.0


def bang(b, center=0.0, scale=0.18):
    return exp(-(((b - center) / scale) ** 2))


def knock(b, rate=2.0, offset=0.0, speed=4.6):
    return exp(-((b - offset) % rate) * speed)


def spring(x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    return 1.0 - exp(-6 * x) * (cos(9.74 * x) + 0.614 * sin(9.74 * x))


def path(b, anchors):
    if b < anchors[0][0]:
        return V(anchors[0][1:], float)
    for a, z in zip(anchors, anchors[1:]):
        if b < z[0]:
            return lerp(V(a[1:], float), V(z[1:], float), s(a[0], z[0], b))
    return V(anchors[-1][1:], float)


@lru_cache(50)
def glide_curve(keys):
    k = V(keys, float)
    return PchipInterpolator(k[:, 0], k[:, 1:])


def glide(b, keys):
    return glide_curve(tuple(map(tuple, keys)))(max(keys[0][0], min(keys[-1][0], b)))


def quad(q, name, c, h, slope=0.0, tone=W, **kw):
    label(q, name, c, h, tone, flat(slope), **kw)


def knot(q, p, c=R, d=0.13, lum=1.0):
    q.beads([p], c, d, lum)


def bars(q, centers, dims, axes, color=R, em=0.5, kind=0):
    p = np.asarray(centers)
    n = p.shape[0]
    if n <= 0:
        return
    a = np.empty((n, 17), "f")
    a[:, :3] = q.p + p @ q.M.T
    a[:, 3:12] = (
        (q.M @ np.asarray(axes)).transpose(0, 2, 1) * np.broadcast_to(dims, (n, 3))[:, :, None]
    ).reshape(n, 9)
    a[:, 12:15] = color
    a[:, 15] = em
    a[:, 16] = kind
    q.instances.append(a)


def wires(q, a, b, width=0.023, depth=0.02, color=R, em=0.45, kind=0):
    a = np.asarray(a)
    b = np.asarray(b)
    diff = b - a
    size = np.sqrt((diff**2).sum(1))
    u = diff / np.maximum(1.0e-9, size[:, None])
    v = np.stack([-u[:, 1], u[:, 0], u[:, 0] * 0.0], 1)
    v[np.abs(u[:, 2]) > 0.999999] = Y
    v /= np.maximum(1.0e-9, np.linalg.norm(v, axis=1)[:, None])
    rot = np.stack([u, v, np.cross(u, v)], 2)
    dims = np.stack(np.broadcast_arrays(size, width, depth), -1)
    bars(q, (a + b) * 0.5, dims, rot, color, em, kind)


def chain(q, pts, width=0.022, depth=0.018, color=R, em=0.65, kind=0):
    p = np.asarray(pts)
    if len(p) < 2:
        return
    d = (p[1:] - p[:-1]) * 0.008
    wires(q, p[:-1] - d, p[1:] + d, width, depth, color, em, kind)


def radial(a):
    return np.stack((np.cos(a), np.sin(a), a * 0.0), axis=1)


def rim(q, c, r, width=0.018, tone=R, em=0.51, low=0.0, high=T, m=I, depth=0.037, n=0):
    if r < 0.0001 or high - low < 0.0002 or width < 0.00015:
        return
    n = n or max(8, ceil(abs(high - low) * (22 if r < 1.6 else 38)))
    t = np.linspace(low, high, n + 1)
    p = radial(t) * r
    u = radial((t[1:] + t[:-1]) * 0.5)
    v = np.stack([u[:, 1], -u[:, 0], u[:, 2]], axis=1)
    B = np.stack((v, u, np.broadcast_to(Z, u.shape)), axis=-1)
    bars(
        q,
        V(c) + ((p[1:] + p[:-1]) * 0.5) @ m.T,
        ((r + width * 0.54) * (high - low) / n * 1.012, width, depth),
        m @ B,
        tone,
        em,
    )


def ticks(
    q, c, r, h, tone=W, alpha=0.45, m=I, low=0.0, high=T, count=96, major=8, w=0.018, d=0.039
):
    if alpha <= 0.0005 or high - low < 0.0001:
        return
    a = np.linspace(low, high, count, endpoint=False)
    u = radial(a) @ m.T
    length = np.where(np.arange(len(a)) % major == 0, h * 2.4, h)
    wires(q, c + u * r, c + u * (r + length)[:, None], w, d, tone, alpha)


def local(q, c, M=I):
    return Scene(q.p + q.M @ c, q.M @ flat(M))


def scar(q, pt, h, shift=0.0, z=0.0, rot=I):
    for i, cc in enumerate((W, BLACK, W)):
        q.box(
            V(pt) + rot @ vec(0.139 * (i - 1) + shift, 0, z),
            (0.082 if i != 1 else 0.054, h * 0.92, 0.012),
            cc,
            0.31,
            rot @ rz(-0.40),
        )


def rail(q, a, b, h=0.28, tone=R, em=0.57, marks=True, rule=False, depth=0.17, active=1.0):
    a = V(a)
    b = V(b)
    d = b - a
    L = np.linalg.norm(d)
    if L < 0.0004 or h < 0.0002:
        return
    right = d / L
    up = unit(np.cross(Z, right)) if abs(right[2]) < 0.999 else Y
    mat = np.stack((right, up, np.cross(right, up)), 1)
    g = local(q, (a + b) / 2, mat)
    g.box(origin, [L, h, depth], tone, em)
    g.box([0, h * 0.5 - 0.009, depth * 0.5], [L, 0.018, 0.014], W, 0.62 * active)
    g.box([0, -h * 0.51, -0.032], [L, 0.029, depth], SHADE, 0.09)
    if marks and L > 1.1:
        scar(g, [L / 2 - 0.50, 0, depth / 2 + 0.007], h)
        for x in [0.10, 0.18]:
            g.box([-L / 2 + x, 0, depth / 2 + 0.01], [0.027, h * 0.9, 0.016], P, 0.61)
    if rule and L > 1.4:
        x = np.arange(-L / 2 + 0.32, L / 2 - 0.88, 0.119)
        h0 = h * np.where(np.arange(len(x)) % 5 == 0, 0.36, 0.16)
        seq = np.stack([x, x * 0 + h * 0.46, x * 0 + depth * 0.5 + 0.014], 1)
        wires(g, seq, seq - h0[:, None] * Y, 0.013, 0.014, BLACK, 0.05)
    q.add(g)


def white(q, c, r=0.36, o=I, em=1.05, paper=False):
    if r < 0.0005:
        return
    q.sources.append((1, q.M @ V(c) + q.p, em, r))
    if paper:
        q.ball(V(c) - 0.049 * Z, r, BLACK, 0.04, r * 0.237, o)
    q.ball(c, r, WHITE, em, 0.133 * r, o)
    q.ball(V(c) - 0.013 * Z, r * 1.18, P, 0.55 * em, 0.022 * r, o)


def red(q, c, r=0.22, em=1.1, outer=True, o=I):
    if r < 0.0004:
        return
    q.sources.append((0, q.M @ V(c) + q.p, em, r))
    q.ball(c, r, RED, em)
    if outer:
        q.ball(V(c) + Z * 0.03, r * 1.23, W, 0.45, 0.063 * r, o)
        q.ball(V(c) - Z * 0.03, r * 1.37, SHADE, 0.24, 0.039 * r, o)


def dotfield(q, pts, c=R, diam=0.1, li=1):
    if len(pts):
        q.beads(np.array(pts), c, diam, li)


def lattice(q, c, m, w, h, nx, ny, li=0.74, tone=S, d=0.031):
    x, y = np.meshgrid(np.linspace(-w * 0.5, w * 0.5, nx), np.linspace(-h * 0.5, h * 0.5, ny))
    p = np.stack((x, y, x * 0.0), 2).reshape(-1, 3) @ m.T + c
    q.beads(p, tone, d, li)


def plate(
    q,
    c,
    angle,
    title,
    h=0.43,
    w=None,
    base=RED,
    ink=BLACK,
    font="bold",
    align=0,
    pad=1.5,
    d=0.059,
    amount=1.0,
    show=1.0,
    lit=0.44,
):
    if amount < 0.003 or h < 0.0002:
        return
    m = flat(angle)
    tw = length(title, h, font) if w is None else w
    span = tw + pad * h
    ctr = V(c) - m[:, 0] * (align * span / 2)
    q.box(ctr - m[:, 0] * (span * (1 - amount) / 2), [span * amount, h * 1.47, d], base, lit, m)
    label(
        q,
        title,
        ctr + m[:, 2] * (d * 0.5 + 0.009),
        h,
        ink,
        m,
        font,
        width=tw,
        light=0.91,
        reveal=min(amount, show),
    )


def poly(q, verts, color, em=0.45):
    v = np.array(verts)
    if len(v) < 3:
        return
    p = (q.M @ v.T).T + q.p
    n = unit(np.cross(p[1] - p[0], p[2] - p[0]))
    f = np.concatenate((p, np.tile([*n, *color, em], (len(p), 1))), axis=1)
    ix = np.stack([[0] * (len(v) - 2), np.arange(1, len(v) - 1), np.arange(2, len(v))], axis=1)
    q.m.append(f[ix].reshape(-1, 10).astype("f"))


def circle(q, c, r, tone, em=0.15, m=I, n=160):
    if r <= 0.001:
        return
    poly(q, radial(np.linspace(0, T, n, endpoint=False)) * r @ m.T + c, tone, em)


def arrow(q, a, b, w=0.035, tone=W):
    u = unit(V(b) - V(a))
    v = np.cross(Z, u)
    q.bar(a, V(b) - u * 0.20, w, 0.02, tone, 0.81)
    poly(q, [b, b - u * 0.29 + v * 0.12, b - u * 0.29 - v * 0.12], tone, 0.61)


class Frame(Scene):
    def __init__(self, beat):
        super().__init__()
        self.b = beat
        self.uniforms = dict(
            sourceA=(0.0, 0.0, 0.0, 0.0),
            sourceB=(0.0, 0.0, 0.0, 0.0),
            sheetLight=(0.0, 0.0, 0.0, 0.0),
            press=(1.0, 1.0),
            city=0.0,
            ignite=0.0,
            veil=0.0,
            metal=0.0,
            alarm=0.0,
            fade=1.0,
            night=0.0,
            inkred=0.0,
            paper=0.0,
        )
        self.layers = []
        self.cam()
        self.mouse = None
        self.t = beat

    def cam(self, x=0.0, y=0.0, z=VIEW, tx=0.0, ty=0.0, tz=0.0, roll=0.0, fov=40.0):
        self.camera = (vec(x, y, z), vec(tx, ty, tz), radians(roll), fov)

    def mouse_at(self, pt, a=1.0, k=1.0, off=(-3.0, -7.0), click=0.0):
        self.mouse = (pt, a, k, off, click)

    def complete(self, r):
        return r.draw(self.layers, self, self.camera, self.t, self.uniforms, self.mouse)


def plane(q, d=1.35):
    eye, target, roll, fov = q.camera
    look = unit(target - eye)
    right = unit(np.cross(look, Y))
    up = np.cross(right, look)
    basis = np.stack((right, up, -look), 1) @ rz(-roll)
    return local(q, eye + d * look, basis * (d * np.tan(radians(fov) * 0.5) / 4.5))


def skin(q, pts, color=R, em=0.27, reverse=False):
    p = np.asarray(pts)
    a, b = np.gradient(p, axis=(0, 1))
    n = np.cross(a, b)
    n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1.0e-7)
    f = np.empty((*p.shape[:2], 10), np.float32)
    f[:, :, :3] = p @ q.M.T + q.p
    f[:, :, 3:6] = (n @ q.M.T) * (-1 if reverse else 1)
    f[:, :, 6:9] = color
    f[:, :, 9] = em
    q.m.append(
        np.stack(
            (f[:-1, :-1], f[1:, :-1], f[1:, 1:], f[1:, 1:], f[:-1, 1:], f[:-1, :-1]), 2
        ).reshape(-1, 10)
    )


def swing(q, c, direction, txt, amount=1.0, w=0.55, ink=CREAM):
    v = unit(direction)
    m = rz(atan2(v[1], v[0]))
    label(q, txt, c, w, ink, m, reveal=amount)
