"""Carry the pause at position 17 out of the archive and into the twelve leaves.

Everything in a plate is inked from one of the seven recorded checkpoints.
The camera, the printing press and its shutter are choreography.
"""

from memory import correlation
from syntax import *

PAUSE = 17
QUERY = 19
LAYER = 1
HEAD = 1
IVORY = V([1.04, 0.872, 0.653])
INDIA = V([0.021, 0.002, 0.004])
RUBY = V([1.18, 0.017, 0.003])
NIGHT = V([0.013, 0.011, 0.021])
ROWS, COLS = np.tril_indices(20)


@lru_cache(None)
def register(version):
    # Three heads, four rotated coordinate pairs. Last query vs. the pause.
    _, _, terms, weights = correlation(version, LAYER, QUERY)
    return terms[PAUSE].real.copy(), weights[PAUSE].copy()


def archive(g, version, exposure, scan, phase, tilt=0):
    """Twenty rows of causal self-attention. The final row writes a raised type."""
    pitch = 0.244
    score = MAP[version, LAYER, HEAD, ROWS, COLS]
    strength = score**0.431
    active = (ROWS == QUERY) & (COLS == PAUSE)
    dx = (COLS - PAUSE) * pitch
    dy = (QUERY - ROWS) * pitch
    illum = np.exp(-0.63 * np.abs(ROWS - scan))
    reveal = sw(-1.0, 1.0, scan - ROWS + 1.5)
    height = 0.048 + 0.24 * strength + 0.13 * active
    tint = lerp(INDIA, RUBY, sw(0.0, 0.7, strength)[:, None])
    tint = lerp(tint, IVORY, sw(0.52, 0.93, strength)[:, None])
    tint[active] = IVORY
    ink = exposure * reveal * (0.34 + 0.27 * strength + 0.44 * illum)
    pts = grid(dx, dy, height * 0.5 - 0.21)
    draw_pins(g, pts, 0.92 * pitch, 0.92 * pitch, height, tint * ink[:, None], 0.64)
    x = np.arange(20)
    y = np.arange(19)
    a = lerp(V(RED), IVORY, sw(0.0, 0.17, MAP[version, LAYER, HEAD, QUERY])[:, None])
    draw_pins(
        g, grid((x - PAUSE) * pitch, -0.23, 0.0), 0.175, 0.018, 0.012, a * exposure * 0.65, 0.67, 5
    )
    reveal = sw(-1, 1, scan - y + 1.5)
    draw_pins(
        g,
        grid(-4.396, (19 - y) * pitch, -0.146),
        0.057 + 0.093 * (y % 5 == 4),
        0.017,
        0.02,
        IVORY * (exposure * 0.37 * reveal)[:, None],
        0.6,
        5,
    )
    g.bar([-0.001, -0.248, 0.164], [0, 0.6, 0.164], 0.014, 0.014, IVORY * exposure * 0.55, 0.7)
    # The five tokens appear in their original order on the same rail as at the opening.
    for j, tok in enumerate(STROKE):
        x = j - 2
        amt = sw(0.06, 0.39, phase + 0.055 * (2 - j))
        if amt < 0.008:
            continue
        p = vec(x * 0.563, -0.817, 0.172)
        corner = vec(x * pitch, -0.231, 0.083)
        g.bar(corner, p, 0.01, 0.016, IVORY * exposure * 0.31, 0.9, 5)
        key(
            g,
            p,
            int(tok),
            (0.58 if j == 2 else 0.432) * amt,
            (IVORY if j == 2 else RUBY * 0.61) * exposure,
            (0.07 * RUBY if j == 2 else NIGHT) * exposure,
            em=0.87,
        )
    return vec(0, 0, 0.257)


def press(q, beat):
    """The central escape gesture is retrieved six times, once per relabelling."""
    if not 304.0 < beat < 319.32:
        return
    b = beat - 304.0
    register_in = s(0, 3.15, b)
    fold = s(10.0, 14.81, b)
    gain = register_in * (1.0 - s(12.6, 15.17, b))
    if gain < 0.003:
        return
    step = np.clip((b - 3.2) / 1.02, 0, 6)
    version = int(step)
    power = bang(step, version, 0.28) if 0 < step < 6 else 0.0
    terms, head = register(version)
    eye, target, *_ = q.camera
    depth = np.linalg.norm(eye - target)
    face = plane(q, depth * 0.56)
    # A folio turns towards the lens, then heels over on the tangent.
    M = (
        rz(0.152 + 0.054 * sin(b * 0.69))
        @ ry(-0.234 + 0.15 * sin(b * 0.55) + 1.18 * fold)
        @ rx(0.087)
    )
    pivot = vec(-2.48 - 3.74 * (1 - register_in) - 0.73 * fold, -1.169 + 0.243 * sin(0.5 * b), 0)
    page = local(face, pivot, M)
    corner = archive(page, version, gain, lerp(-1.0, 19.0, s(0.15, 3.91, b)), s(0.76, 3.78, b))
    U = pivot + M @ corner
    # Register key and query on the actual sides of the selected row.
    alpha = win(b, 0.89, 13.04, 1.66, 2.77)
    label(page, "Q19", vec(-4.489, -0.026, -0.02), 0.251, IVORY, font="tech", alpha=alpha, align=1)
    call = win(b, 1.53, 11.58, 1.483, 1.03)
    title = local(page, [0.368, 2.793, 0.206], I * 0.912)
    label(
        title,
        "SELF-ATTENTION",
        vec(),
        0.576,
        IVORY,
        align=-1,
        font="narrow",
        reveal=call,
        alpha=call,
    )
    title.bar(
        [-0.04, -0.411, -0.021],
        [-0.04 + 5.48 * call, -0.411, -0.021],
        0.038,
        0.02,
        RUBY * call,
        1.0,
        5,
    )
    label(title, "Q19", vec(0.034, -0.746, 0.043), 0.28, IVORY, font="tech", align=-1, alpha=call)
    glyph(title, vec(0.91, -0.742, 0.058), 2, 0.496 * call, RUBY * call, 1.0)
    label(title, "K17", vec(1.322, -0.746, 0.043), 0.28, IVORY, font="tech", align=-1, alpha=call)
    glyph(title, vec(2.267, -0.74, 0.061), 3, 0.446 * call, IVORY * call, 0.88)
    label(
        title,
        f"{head[HEAD]*100:.1f}%",
        vec(2.781, -0.738, 0.046),
        0.344,
        RUBY,
        font="tech",
        align=-1,
        alpha=call,
        light=1.0 + 0.2 * power,
    )
    page.add(title)
    face.add(page)
    # Resolve the projected ring centre in the same optical plane as the diagram.
    ray = unit(eye)
    center = face.p - ray * np.dot(face.p, face.M[:, 2]) / np.dot(ray, face.M[:, 2])
    offset = np.linalg.solve(face.M, center - face.p)
    # The powered key crosses the archive on a single ruling. It opens into three
    # channels, then four brass cuts per channel. The twelve cuts register at the centre.
    flow = s(2.98, 6.88, b)
    if flow > 0.001:
        fan(face, U, terms, head, b, fold, gain, flow, offset)
    q.add(face)


def fan(g, origin1, terms, head, b, fold, gain, flow, offset):
    strike = sw(3.15, 4.06, b)
    colour = IVORY * gain * 0.8
    g.beads([origin1], colour, 0.139, gain * strike)
    for h in range(3):
        amt = sw(0.07 * h, 0.811 + 0.07 * h, flow)
        if amt < 0.001:
            continue
        wave = (b * 0.858 + 0.77 - h * 0.174) % 1.0
        amp = np.sqrt(head[h])
        joint = lerp(
            vec(2.83 - 0.18 * h, (h - 1) * 1.2 - 0.784, 0.021),
            offset + pol(2.43, 0.446 + (h * 4 + 2) * T / 12 + 0.247),
            fold,
        )
        lines = np.linspace(0, amt, 28)[:, None]
        p = lerp(origin1, joint, lines)
        p += np.sin(lines * pi) * vec(0.21, -1.02 - 0.4 * h, -0.52)
        gain1 = gain * amt * (0.314 + 0.78 * amp)
        chain(g, p, 0.016 + 0.016 * amp, 0.012, (IVORY if h == 1 else RUBY) * gain1, 0.83, 5)
        g.beads(p[round(26 * wave) : round(26 * wave) + 1], IVORY, 0.079, gain1)
        q0 = local(g, joint, rz(0.16))
        rim(q0, origin, 0.112, 0.024, IVORY * gain1, 0.78, n=24)
        q0.beads([origin], RUBY, 0.097, gain1)
        g.add(q0)
        for j in range(4):
            val = terms[h, j]
            mag = np.tanh(abs(val))
            theta = 0.446 + (h * 4 + j + 0.5) * T / 12 + 0.247
            delta = vec(5.48 - 0.2 * h, ((h - 1) * 1.582 + (1.5 - j) * 0.302) - 0.467, 0.17)
            pos = lerp(delta, offset + pol(1.73, theta, 0.27), fold)
            normal = rz(lerp(0.131, theta, fold))
            reveal = s(0.12, 0.91, amt)
            li = gain1 * reveal
            pts = np.linspace(0, reveal, 14)[:, None]
            nodes = lerp(joint, pos, pts)
            nodes += np.sin(pts * pi) * vec(0.13, 0.288 - 0.139 * j, -0.817)
            chain(g, nodes, 0.009 + 0.013 * mag, 0.017, (IVORY if val < 0 else RUBY) * li, 0.71, 5)
            g.box(
                pos,
                [0.157 + 0.66 * mag, 0.114, 0.079],
                (RUBY if val > 0 else IVORY) * li,
                0.71,
                normal,
            )
            g.box(
                pos + normal @ vec(-0.18 - 0.33 * mag, 0, 0.035),
                [0.07, 0.14, 0.031],
                IVORY * li,
                0.79,
                normal,
            )
