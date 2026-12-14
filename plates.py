"""A moving sculpture, a light-sensitive calculation plane, a distant pair of consoles."""

import os
from syntax import *

MODE = os.environ.get("WE_CONSOLE", "adaptive")
MIDDLE = os.environ.get("WE_MATH", "1") != "0"


def illuminate(q, b):
    vp = proj(*q.camera)
    lights = [(0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)]
    power = [-1.0, -1.0]
    for k, p, em, r in q.sources:
        h = vp @ np.r_[p, 1.0]
        if h[3] < 0.01:
            continue
        x, y = h[:2] / h[3] * [8.0, 4.5]
        v = min(1.0, em) * max(0.1, min(1.0, r / 0.11))
        if abs(x) > 9.5 or abs(y) > 6.5 or v < power[k]:
            continue
        power[k] = v
        lights[k] = (float(x), float(y), float(v), 0.45 + 3.54 * cyc(b + 0.72 * k, 2.447))
    # The retreating city is tethered to the newest checkpoint, the only fixed
    # point in that shot. Elsewhere an unlit region stays dark.
    if power[0] < 0 and power[1] < 0 and 112.0 <= b < 116.0:
        peak = 4.75 * (1.0 - 2.0 * s(114.44, 119.59, b))
        lights[0] = (peak * cos(0.234), peak * sin(0.234), 0.82, 0.46 + 3.48 * cyc(b, 2.45))
    q.uniforms.update(sourceA=lights[0], sourceB=lights[1])
    return lights


def coat(q, g, tier):
    # Boxes, engraving and text all use the physical depth of this sheet.
    # Occlusion is done by the main MSAA depth buffer.
    for a in g.instances:
        a[:, 16] = 16 + tier
    for v in g.q:
        v[-1] = 16 + tier
    g.letters = [(*v, tier) for v in g.letters]
    q.add(g)


def deck(q, d, tier, b):
    plane0 = plane(q, d)
    eye, target, roll, fov = q.camera
    orbit = unit(eye - target)
    f = 1.0 if tier == 1 else 0.36
    yaw = f * 0.119 * orbit[0]
    pitch = f * 0.078 * orbit[1]
    x = -f * 0.527 * orbit[0]
    y = -f * 0.559 * orbit[1]
    return local(plane0, vec(x, y, 0.0), rz(-roll * f * 0.12) @ ry(yaw) @ rx(pitch))


def stage_exposure(b):
    # The deepest instruments develop slowly. They keep moving in the penumbra.
    if MODE == "off":
        return 0.0
    if MODE == "hold":
        return 0.86
    if b < 2.2:
        return 0.0
    x = glide(
        b,
        [
            (2.0, 0.0),
            (7.0, 0.106),
            (11.0, 0.164),
            (22.0, 0.074),
            (28.0, 0.092),
            (32.0, 0.034),
            (39.0, 0.035),
            (43.0, 0.083),
            (51.0, 0.065),
            (57.0, 0.145),
            (61.0, 0.11),
            (64.0, 0.041),
            (69.0, 0.142),
            (74.0, 0.077),
            (82.0, 0.136),
            (87.6, 0.091),
            (92.0, 0.024),
            (96.0, 0.089),
            (100.0, 0.122),
            (105.0, 0.051),
            (109.0, 0.04),
            (116.0, 0.127),
            (121.0, 0.132),
            (129.0, 0.091),
            (135.0, 0.08),
            (142.0, 0.078),
            (148.0, 0.048),
            (156.0, 0.113),
            (161.0, 0.124),
            (173.0, 0.138),
            (179.0, 0.108),
            (185.0, 0.061),
            (191.0, 0.049),
            (195.0, 0.111),
            (200.0, 0.048),
            (206.0, 0.048),
            (210.0, 0.158),
            (219.0, 0.154),
            (225.0, 0.11),
            (235.0, 0.132),
            (242.0, 0.061),
            (252.0, 0.073),
            (263.0, 0.092),
            (270.0, 0.063),
            (283.0, 0.063),
            (288.0, 0.053),
            (302.0, 0.101),
            (317.0, 0.119),
            (320.0, 0.0),
            (351.99, 0.0),
            (353.0, 0.087),
            (360.0, 0.036),
            (367.0, 0.103),
            (376.0, 0.08),
            (386.0, 0.043),
            (396.0, 0.094),
            (401.0, 0.081),
            (410.0, 0.058),
            (420.0, 0.067),
            (437.0, 0.045),
            (443.0, 0.0),
            (456.0, 0.0),
        ],
    )[0]
    return float(x)


def integrate(q, b):
    if b >= 438.0:
        from ledger import tail

        tail(q, b)
        return
    if b < 1.91 or 319.36 <= b < 352.0 or q.uniforms.get("fade", 1.0) < 0.002:
        return
    from ledger import instruments
    from compute import engrave

    power = illuminate(q, b)
    term = stage_exposure(b)
    paper = q.uniforms["paper"]
    brightness = 1.0 - 0.37 * paper
    if term > 0.0002:
        rear = deck(q, 337.0, 2, b)
        instruments(rear, b, power, paper)
        coat(q, rear, 2)
    strength = 0.0
    if MIDDLE:
        mid = deck(q, 46.0 + max(0.0, np.linalg.norm(q.camera[0]) - 12.0), 1, b)
        strength = engrave(mid, b)
        if strength > 0.0001:
            coat(q, mid, 1)
    q.uniforms.update(
        sheetLight=(
            float(strength) * brightness,
            term,
            0.688 * b,
            1.0 - q.uniforms["night"] + paper,
        )
    )
