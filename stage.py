"""Geometry primitives. Origin on the first recording plane, all units in metres."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parent
if (root / "work" / "gl_kit").is_dir():
    sys.path.insert(0, str(root / "work" / "gl_kit"))
import moderngl as gl
import numpy as np
from math import pi, sin, cos, sqrt, exp, radians, atan2, degrees
from functools import lru_cache
from PIL import Image
from scipy.interpolate import PchipInterpolator

T = 2 * pi
R = (1, 0.038, 0.009)
O = (1, 0.177, 0.038)
W = (1, 0.90, 0.724)
P = (0.99, 0.966, 0.918)
S = (0.195, 0.207, 0.211)
D = (0.052, 0.06, 0.071)
K = (0.012, 0.014, 0.023)
V = np.array
I = np.eye(3)
unit = lambda x: x / max(1.0e-9, np.linalg.norm(x))


def s(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def ramp(a, b, x):
    u = max(0.0, min(1.0, (x - a) / (b - a)))
    return u * u * u * (10 + u * (6 * u - 15))


def sat(x):
    return max(0, min(1, x))


def lerp(a, b, t):
    return a + (b - a) * t


def ry(x):
    c = cos(x)
    v = sin(x)
    return V([[c, 0, v], [0, 1, 0], [-v, 0, c]])


def rx(x):
    c = cos(x)
    v = sin(x)
    return V([[1, 0, 0], [0, c, -v], [0, v, c]])


def rz(x):
    c = cos(x)
    v = sin(x)
    return V([[c, -v, 0], [v, c, 0], [0, 0, 1]])


def proj(eye, target, roll, fov):
    d = unit(target - eye)
    u = unit(np.cross(d, [0, 1.0, 0]))
    v = np.cross(u, d)
    F = np.eye(4)
    F[:3, :3] = rz(roll) @ V([u, v, -d])
    F[:3, 3] = -F[:3, :3] @ eye
    l = 1 / np.tan(radians(fov) * 0.5)
    dist = np.linalg.norm(eye - target)
    n = max(0.024, dist * 0.0018)
    f = 3600.0
    return (
        V(
            [
                [l * 9 / 16, 0, 0, 0],
                [0, l, 0, 0],
                [0, 0, -(f + n) / (f - n), -2 * n * f / (f - n)],
                [0, 0, -1, 0],
            ]
        )
        @ F
    )


def quad_data():
    vs = []
    for j in range(3):
        for sg in [-1, 1]:
            for u, v in [(-1, -1), (1, -1), (1, 1), (1, 1), (-1, 1), (-1, -1)]:
                vs.append([*np.roll([sg, u, v * sg], j), *np.roll([sg, 0, 0], j)])
    return np.array(vs, "f")


class Scene:
    def __init__(self, offset=V([0.0, 0.0, 0.0]), M=I):
        self.p = offset
        self.M = M
        self.q = []
        self.m = []
        self.ps = []
        self.instances = []
        self.letters = []
        self.sources = []

    def box(self, c, dim, col=R, lit=0.0, rot=I, kind=0):
        a = self.M @ rot
        self.q.append(
            [*(self.M @ c + self.p), *(a.T * np.asarray(dim)[:, None]).flat, *col, lit, kind]
        )

    def bar(self, a, b, w, d, c=R, lit=0.0, kind=0):
        a = V(a)
        b = V(b)
        dx = b - a
        L = np.linalg.norm(dx)
        if L < 0.00002:
            return
        u = dx / L
        v = np.array([-u[1], u[0], 0.0])
        v = unit(v) if abs(u[2]) < 0.99999 else I[1]
        self.box((a + b) * 0.5, (L, w, d), c, lit, np.stack((u, v, np.cross(u, v)), axis=1), kind)

    def arc(self, c, r, w, d, a, z, color=R, lit=0.0, rot=I, n=88, kind=0):
        t = (z - a) / n
        if t <= 0:
            return
        for j in range(n):
            m = a + (j + 0.5) * t
            self.box(
                V(c) + rot @ V([r * cos(m), r * sin(m), 0]),
                (r * t * 1.018, w, d),
                color,
                lit,
                rot @ rz(m + pi / 2),
                kind,
            )

    def beads(self, pts, c, r, em):
        pts = np.asarray(pts)
        n = len(pts)
        a = np.empty((n, 8), "f")
        a[:, :3] = pts @ self.M.T + self.p
        a[:, 3:6] = c
        a[:, 6] = r
        a[:, 7] = em
        self.ps.append(a)

    def ball(self, loc, r, color, lum=1.0, tube=0, orient=I):
        p = self.M @ V(loc) + self.p
        m = self.M @ orient
        u = np.linspace(0, T, 73)[:, None]
        v = np.linspace(0, T if tube else pi, 19)[None, :]
        x = np.cos(u)
        y = np.sin(u)
        z = np.sin(v) if tube else np.cos(v)
        a = np.cos(v) if tube else np.sin(v)
        n = np.stack(np.broadcast_arrays(x * a, y * a, z), -1)
        q = n * (tube if tube else r)
        if tube:
            q += np.stack(np.broadcast_arrays(x * r, y * r, np.zeros_like(u)), axis=-1)
        A = np.empty((*q.shape[:2], 10), "f")
        A[:, :, :3] = q @ m.T + p
        A[:, :, 3:6] = n @ m.T
        A[:, :, 6:9] = color
        A[:, :, 9] = lum
        self.m.append(
            np.stack(
                [A[:-1, :-1], A[1:, :-1], A[1:, 1:], A[1:, 1:], A[:-1, 1:], A[:-1, :-1]], 2
            ).reshape(-1, 10)
        )

    def arrays(self):
        boxes = np.asarray(self.q, "f").reshape(-1, 17)
        if self.instances:
            boxes = np.concatenate([boxes, *self.instances])
        return [
            boxes,
            np.concatenate(self.m) if self.m else None,
            np.concatenate(self.ps) if self.ps else None,
        ]

    def add(self, b):
        self.q.extend(b.q)
        self.m.extend(b.m)
        self.ps.extend(b.ps)
        self.instances.extend(b.instances)
        self.letters.extend(b.letters)
        self.sources.extend(b.sources)


def set_uniforms(q, **kw):
    for k, v in kw.items():
        if k not in q:
            continue
        if k == "vp":
            q[k].write(v.T.astype("f").tobytes())
        else:
            q[k].value = tuple(v) if isinstance(v, np.ndarray) else v


class Renderer:
    def program(self, v, f):
        return self.ctx.program(vertex_shader=self.sh[v], fragment_shader=self.sh[f])

    def __init__(self, w=1920, samples=4):
        self.w = w
        self.h = int(w * 9 / 16)
        self.ctx = g = gl.create_standalone_context(require=430)
        self.sh = {}
        for seg in (root / "light.glsl").read_text(encoding="utf8").split("//!")[1:]:
            key, code = seg.strip().split("\n", 1)
            self.sh[key.strip()] = "#version 430\n" + code
        self.sh["surface"] = self.sh["surface"].replace(
            "/*utils*/", self.sh["util"].split("\n", 1)[1]
        )
        self.sh["background"] = self.sh["background"].replace(
            "/*utils*/", self.sh["util"].split("\n", 1)[1]
        )
        for tag in ("surface", "print"):
            self.sh[tag] = self.sh[tag].replace(
                "/*lightwell*/", self.sh["lightwell"].split("\n", 1)[1]
            )
        self.quad = g.buffer(quad_data())
        self.progs = [
            self.program("unit", "surface"),
            self.program("round", "glass"),
            self.program("point", "spark"),
        ]
        self.full = {}
        for f in ["background", "blur", "develop", "planes"]:
            a = self.program("screen", f)
            self.full[f] = (a, g.vertex_array(a, []))
        self.ms = g.framebuffer(
            [g.renderbuffer((self.w, self.h), components=4, samples=samples, dtype="f2")],
            g.depth_renderbuffer((self.w, self.h), samples=samples),
        )

        def target(w, h, kind="f2"):
            txt = g.texture((w, h), 4, dtype=kind)
            txt.repeat_x = False
            txt.repeat_y = False
            txt.filter = (gl.LINEAR, gl.LINEAR)
            return g.framebuffer([txt])

        self.main = target(self.w, self.h)
        self.out = target(self.w, self.h, "f1")
        self.bloom = [
            (target(self.w // d, self.h // d), target(self.w // d, self.h // d))
            for d in [2, 6, 18, 54]
        ]
        self.planar = False
        self.subframe = (0, 1)
        self.accum = None
        self.packed = None
        self.fixed = {}
        self.press = self.program("typeface", "print")
        self.polygon = g.vertex_array(self.press, [])
        self.pages = {}
        self.bytes = 0

    def imprint(self, vp, item):
        k, center, u, v, col, light, alpha, show, bite, *tier = item
        if alpha <= 0.0002 or show <= 0.0001:
            return
        if k not in self.pages:
            from typography import ink

            g = self.ctx
            im = ink(*k)
            tex = g.texture(im.size, 1, im.tobytes())
            tex.repeat_x = False
            tex.repeat_y = False
            tex.build_mipmaps()
            tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
            self.pages[k] = tex
            self.bytes += im.width * im.height
            while self.bytes > 160000000 and len(self.pages) > 2:
                old = self.pages.pop(next(iter(self.pages)))
                self.bytes -= old.width * old.height
                old.release()
        self.pages[k].use(0)
        set_uniforms(
            self.press,
            vp=vp,
            base=center,
            t1=u,
            t2=v,
            inkColor=col,
            light=light,
            opacity=alpha,
            limit=show,
            bite=bite,
            tier=tier[0] if tier else 0,
            stencil=0,
        )
        self.polygon.render(gl.TRIANGLES, vertices=6)

    def upload(self, sets):
        out = []
        g = self.ctx
        for j, data in enumerate(sets):
            if data is None or len(data) == 0:
                continue
            a = self.progs[j]
            buf = g.buffer(data)
            if j == 0:
                vao = g.vertex_array(
                    a,
                    [
                        (self.quad, "3f 3f", "p", "n"),
                        (buf, "3f 3f 3f 3f 4f 1f /i", "orig", "a", "b", "c", "ink", "kind"),
                    ],
                )
            if j == 1:
                vao = g.vertex_array(a, [(buf, "3f 3f 4f", "p", "n", "ink")])
            if j == 2:
                vao = g.vertex_array(a, [(buf, "3f 3f 1f 1f", "p", "color", "diam", "lum")])
            out.append((j, len(data), vao, buf))
        return out

    def store(self, key, scene):
        self.fixed[key] = self.upload(scene.arrays())

    def layer(self, tag, **opts):
        a, b = self.full[tag]
        set_uniforms(a, **opts)
        b.render(gl.TRIANGLES, vertices=3)

    def draw(self, active, moving, cam, time, states, mouse=None):
        g = self.ctx
        self.ms.use()
        self.ms.clear(0, 0, 0, 1, depth=1)
        g.enable_only(0)
        vp = proj(*cam)
        common = dict(
            vp=vp, eye=cam[0], time=float(time), res=(float(self.w), float(self.h)), **states
        )
        self.layer("background", **common)
        g.enable_only(gl.DEPTH_TEST)
        dyn = self.upload(moving.arrays())
        objects = sum([self.fixed[key] for key in active], []) + dyn
        for j, pr in enumerate(self.progs):
            set_uniforms(pr, **common)
            if j == 2:
                g.enable(gl.PROGRAM_POINT_SIZE | gl.BLEND)
                g.blend_func = gl.ONE, gl.ONE
                self.ms.depth_mask = False
            for i, count, vao, buf in objects:
                if j != i:
                    continue
                if j == 0:
                    vao.render(gl.TRIANGLES, vertices=36, instances=count)
                else:
                    vao.render(gl.TRIANGLES if j == 1 else gl.POINTS, vertices=count)
        if moving.letters:
            set_uniforms(self.press, **common)
            self.ms.depth_mask = False
            g.enable_only(gl.DEPTH_TEST | gl.BLEND)
            g.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
            for item in moving.letters:
                self.imprint(vp, item)
        self.ms.depth_mask = True
        for _, _, vao, buf in dyn:
            vao.release()
            buf.release()
        g.enable_only(0)
        g.copy_framebuffer(self.main, self.ms)
        source = self.main
        for j, (aa, bb) in enumerate(self.bloom):
            source.color_attachments[0].use(0)
            aa.use()
            self.layer("blur", tex=0, delta=(0.95 / aa.width, 0.0), first=int(j == 0))
            aa.color_attachments[0].use(0)
            bb.use()
            self.layer("blur", tex=0, delta=(0.0, 0.97 / aa.height), first=0)
            source = bb
        self.main.color_attachments[0].use(0)
        for j, (_, buf) in enumerate(self.bloom):
            buf.color_attachments[0].use(j + 1)
        i, count = self.subframe
        cursor = (-110.0, -110.0, 1.0, 0.0)
        if mouse is not None:
            pt, alpha, k, off, click = mouse
            vec = vp @ np.r_[pt, 1.0]
            if vec[3] > 0.001:
                xy = vec[:2] / vec[3] * [960.0, -540.0] + [960.0, 540.0] + off
                cursor = (float(xy[0]), float(xy[1]), k * (1 - 0.2 * click), alpha)
        if count == 1:
            dst = self.out
            dst.use()
        else:
            if self.accum is None:
                self.accum = g.framebuffer([g.texture((self.w, self.h), 4, dtype="f2")])
                self.accum.color_attachments[0].repeat_x = False
                self.accum.color_attachments[0].repeat_y = False
            dst = self.accum
            dst.use()
            if i == 0:
                dst.clear(0, 0, 0, 0)
            g.enable_only(gl.BLEND)
            g.blend_func = gl.ONE, gl.ONE
        self.layer(
            "develop", raw=0, b0=1, b1=2, b2=3, b3=4, weight=1.0 / count, cursor=cursor, **common
        )
        g.enable_only(0)
        if i < count - 1:
            return None
        if self.planar:
            if self.h % 4 or self.w % 8:
                raise ValueError("Frame dimensions do not allow YUV packing")
            if self.packed is None:
                self.packed = g.framebuffer(
                    [g.texture((self.w // 4, self.h * 3 // 2), 4, dtype="f1")]
                )
            dst.color_attachments[0].use(0)
            self.packed.use()
            self.layer("planes", frame=0, size=(self.w, self.h))
            return self.packed.read(components=4, alignment=1)
        return Image.frombytes(
            "RGB", (self.w, self.h), dst.read(components=3, alignment=1)
        ).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
