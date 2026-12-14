"""CPU-only tests for world registration, falling motion and depth parallax."""

import numpy as np

import orrery as o
from studio import Frame, SCALE, proj


def frame(dt):
    q = Frame(445.0 + dt / SCALE)
    o.infinity(q, dt)
    return q


def project(q, points):
    clip = np.c_[points, np.ones(len(points))] @ proj(*q.camera).T
    return clip[:, :2] / clip[:, 3:4]


def gallery(q):
    # First gallery: twenty depth stations of twenty-four channels. Extract
    # the actual submitted boxes, before the second pass draws their tips.
    return next(a for a in q.instances if len(a) == 20 * 24)[:, :3].astype(float)


def verify():
    from recut import plan, FRAME_COUNT
    reels = plan({}, 0, {})
    assert reels[0].start == 0 and reels[-1].end == FRAME_COUNT
    assert all(i.end == j.start for i, j in zip(reels, reels[1:]))
    assert all(i.start < i.end for i in reels)
    # After the axial dolly has been renormalized, these two views still
    # share one entire gallery. Recover its positions in physical units.
    times = (4.52, 4.72)
    q, r = map(frame, times)
    a, b = gallery(q), gallery(r)
    scales = [o.withdrawal(t)[1] for t in times]
    np.testing.assert_allclose(a / scales[0], b / scales[1], rtol=2e-7, atol=1e-6)
    # Track one key in the nearest and farthest rows in the rendered view.
    # A screen-space zoom about the pin would give both the same ratio.
    marks = [0, 19 * 24]
    pa = project(q, a[marks]) - project(q, [o.origin])
    pb = project(r, b[marks]) - project(r, [o.origin])
    ratio = np.linalg.norm(pb, axis=1) / np.linalg.norm(pa, axis=1)
    assert 0.0 < ratio[0] < ratio[1] - 0.08, ratio
    assert np.all(project(r, [o.origin])[:, 1] < project(q, [o.origin])[:, 1])

    # The full eye distance must increase even as the camera comes level.
    dt = np.linspace(*o.TRAVEL, 601)
    path = [o.withdrawal(t)[0] * np.hypot(1, o.lift(t)) for t in dt]
    assert np.all(np.diff(path) > 0.0)
    end = frame(o.TRAVEL[1])
    assert end.camera[0][1] == end.camera[1][1] == 0.0
    # The separate scale study must still meet the same frontal register.
    study = Frame(460.65)
    o.retreat(study, o.START_ORDER + 3, 7.223, pin_scale=None)
    np.testing.assert_allclose(gallery(end), gallery(study), rtol=2e-7, atol=1e-6)
    print(f"Gallery registered. Projected near and far ratios {ratio[0]:.5f}, {ratio[1]:.5f}.")


if __name__ == "__main__":
    verify()
