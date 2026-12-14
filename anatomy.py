"""Independent control exposure and a turntable of one frozen sculpture, with no geometry edits."""

from lock import *
from movie import Movie
import copy


def ratio(f, q):
    x = q.eye_mesh
    neutral = copy.copy(q)
    ring = copy.copy(q)
    rest = copy.copy(q)
    for z in (neutral, ring, rest):
        z.uniforms = dict(q.uniforms, fade=1.0, alarm=0.0, drive=0.0)
        z.layers = []
        z.m = []
        z.ps = []
        z.q = []
        z.instances = []
    # The bare control must contain only the torus. In a shallow copy,
    # bright inscriptions would otherwise enter the denominator as white pixels.
    # Keep the original type in both the composite and the subtraction pass.
    ring.letters = []
    ring.m = q.m[x : x + 2]
    rest.m = q.m[:x] + q.m[x + 2 :]
    rest.instances = q.instances
    rest.q = q.q
    rest.layers = q.layers
    rest.ps = q.ps
    allf = copy.copy(q)
    allf.uniforms = neutral.uniforms
    active = np.asarray(allf.complete(f), dtype=np.float32)
    surface = np.asarray(rest.complete(f), dtype=np.float32)
    bare = np.asarray(ring.complete(f), dtype=np.float32)
    silhouette = bare[:, :, 1] > 135.0
    d = np.max(np.abs(active - surface), axis=2)
    return (
        float((silhouette & (d > 29.0)).sum() / max(1, silhouette.sum())),
        int(silhouette.sum()),
        d.max(),
    )


def final(f):
    # Warm up only the fixed casting; the dynamic shots below are frozen once.
    f.at(SENTENCE + 0.124)
    q = Frame(350.0)
    aftermath(q, SENTENCE + 0.124)
    return q


def angle(q, bearing, alt=0.0, radius=11.75, fov=43.0, target=origin):
    front = unit(q.camera[0])
    u = unit(np.cross(Y, front))
    basis = np.stack([u, np.cross(front, u), front], 1)
    side = copy.copy(q)
    side.camera = (
        basis @ ry(radians(bearing)) @ rx(-radians(alt)) @ (radius * Z),
        target,
        0.0,
        fov,
    )
    return side


def survey():
    f = Movie(592, 2)
    q = final(f)
    w = 243
    board = Image.new("RGB", (w * 5, round(w * 0.5625) * 5), "#242328")
    for j in range(25):
        b = [-93, -67, -46, 48, 76][j % 5]
        h = [-36, -15, 0, 18, 42][j // 5]
        side = angle(q, b, h, 7.57, 39.0)
        im = side.complete(f.r)
        board.paste(
            im.resize((w - 2, round(w * 0.5625) - 2), Image.Resampling.LANCZOS),
            ((j % 5) * w, (j // 5) * round(w * 0.5625)),
        )
    board.save(root / "work" / "survey.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    survey()
