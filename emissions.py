"""Contributions of one context position to the final two-way decision."""

from syntax import *

with np.load(root / "circuit.npz", allow_pickle=False) as _record:
    WEIGHTS = _record["parameters"].astype(float)


def _norm(x, gain):
    # At the observed variance, the centering operation is linear. Biases and
    # skip paths enter the recorded neuron values, never the drawn connections.
    return (np.eye(24) - 1.0 / 24) * (gain / np.sqrt(x.var() + 1e-5))[:, None]


@lru_cache(None)
def route(version, key):
    """GELU1[key] -> weighted values -> GELU2[last] -> candidate logits.

    Use the actual LayerNorm denominators and attention coefficients of this
    forward pass. These are summands, not counterfactuals or gradients.
    """
    w = WEIGHTS[version]
    h = HIDDEN[version]
    first, last = NEURONS[version, 0, key], NEURONS[version, 1, -1]
    a = np.repeat(MAP[version, 1, :, -1, key], 8)
    values = a * PROJECTIONS[version, 1, key, 2].ravel()
    v = w[6168:6744].reshape(24, 24) @ _norm(h[2, key], w[4968:4992])
    stem = a[:, None] * (v @ w[3792:4944].reshape(24, 48)) * first
    p = _norm(h[2, -1] + h[3, -1], w[7320:7344]) @ w[6744:7320].reshape(24, 24)
    branch = (w[7368:8520].reshape(48, 24) @ p) * values
    r = w[9936:9984].reshape(2, 24) @ _norm(h[4, -1], w[9744:9768])
    read = (r @ w[8568:9720].reshape(24, 48)) * last
    return first, values, last, stem, branch, read


def contrast(a):
    # Local exposure retains a weak head even when the next key is far stronger.
    v = np.abs(a)
    return np.tanh(v / (1.7 * np.mean(v) + 1e-9))


def bundle(g, start, end, products, stage, light, scale, count):
    """Light travels down only the strongest recorded products."""
    if len(end) == 2:
        # At readout there are only two targets. Retain a fan on each side.
        ix = np.argsort(np.abs(products), axis=1)[:, -count:]
        row, col = np.repeat(np.arange(2), count), ix.ravel()
    else:
        # Keep the largest term per receiving cell, then cull the weakest of these.
        col = np.argmax(np.abs(products), axis=1)
        val = products[np.arange(len(col)), col]
        row = np.argsort(np.abs(val))[-count:]
        col = col[row]
    weight = products[row, col]
    gain = np.sqrt(np.abs(weight) / (np.abs(weight).max() + 1e-9))
    p = start[col] - 0.027 * Z
    d = end[row] - 0.027 * Z - p
    order = 0.1 * (1 - gain)
    front = np.clip(1.15 * stage - order, 0, 1)
    peak = np.sin(front * pi) ** 0.62
    hue = np.where((weight > 0)[:, None], V(RED), V(CREAM))
    base = (0.032 + 0.086 * gain + 0.123 * peak) * light
    wires(g, p, p + d, scale * (0.006 + 0.011 * gain), 0.004, hue * base[:, None], 1, 5)
    if not np.any(peak > 0.001):
        return
    t = p + d * front[:, None] + 0.009 * Z
    tint = lerp(hue, V(WHITE), (0.55 * gain)[:, None])
    length = np.minimum(0.18, front)
    wires(
        g,
        t - d * length[:, None],
        t,
        scale * (0.014 + 0.019 * gain),
        0.005,
        tint * (peak * gain * light)[:, None],
        1,
        5,
    )
    draw_pins(
        g,
        t + 0.008 * Z,
        scale * 0.056,
        scale * 0.056,
        0.007,
        V(WHITE) * (peak * gain * light * 1.75)[:, None],
        1,
        5,
    )


def cells(g, pts, step, values, delta, energy, focus, light):
    # Size follows the GELU magnitude. Colour picks out changing units.
    amp = contrast(values)
    variance = contrast(delta)
    response = 0.31 * amp + 0.32 * variance + 0.37 * energy
    flare = focus * energy
    hot = np.clip(0.36 * amp + 0.64 * response + 0.28 * flare, 0, 1)
    lightness = (0.023 + 0.59 * response**2 + 1.83 * flare) * light
    hue = lerp(V(CR), V(RED), hot[:, None])
    hue = lerp(hue, V(SILK), sw(0.69, 0.987, hot)[:, None])
    draw_pins(
        g,
        pts,
        step[0] * (0.41 + 0.48 * hot),
        step[1] * (0.15 + 0.74 * hot),
        0.01,
        hue * lightness[:, None],
        1,
        5,
    )


def transmit(g, x, y, width, height, key, version, phase, light=1.0, posterior=None):
    """The same impulse in the far instruments and on the exposed counting plate."""
    tall = posterior is not None
    first, values, last, a, b, c = route(version, key)
    previous = route(max(0, version - int(tall)), 19 if key == 14 else key - 1)
    idx = np.arange(48)
    channel = np.arange(24)
    if tall:
        dx, dy = width / 16, height / 16
        x0 = x + (idx % 16 + 0.5) * dx
        row = (1 - idx // 16) * dy
        upper = grid(x0, y + row, 0.035)
        lower = grid(x0, y + row - 10 * dy, 0.035)
        core = grid(x + width * (channel + 0.5) / 24, y - 5 * dy, 0.035)
        output = grid(x + width * np.array([0.15, 0.85]), y - height, 0.035)
        first_time, last_time, scale = 0.095, 0.566, 1.0
    else:
        dx, dy = width * 0.29 / 6, height / 8
        upper = grid(x + dx * (0.5 + idx % 6), y + dy * (3.5 - idx // 6), 0.035)
        lower = upper + X * width * 0.71
        core = grid(x + width * 0.50, y + height * (11.5 - channel) / 24, 0.035)
        first_time, last_time, scale = 0.105, 0.774, 0.66
    mid_time = (first_time + last_time) / 2
    bundle(g, upper, core, a, (phase - first_time) / (mid_time - first_time), light, scale, 19)
    bundle(g, core, lower, b, (phase - mid_time) / (last_time - mid_time), light, scale, 24)
    cells(
        g,
        upper,
        (dx, dy),
        first,
        first - previous[0],
        contrast(np.abs(a).sum(axis=0)),
        bang(phase, first_time, 0.138),
        light,
    )
    variance = last - NEURONS[max(0, version - 1), 1, -1]
    cells(
        g,
        lower,
        (dx, dy),
        last,
        variance,
        contrast(b.sum(axis=1)),
        bang(phase, last_time, 0.139),
        light,
    )
    heat = bang(phase, mid_time, 0.118)
    vel = contrast(values)
    amp = (0.11 + 0.34 * vel + heat * 1.9 * vel) * light
    tint = np.where((values > 0)[:, None], V(RED), V(CREAM))
    ext = scale * (0.036 + (0.22 + heat * 0.18) * vel)
    d = Y if tall else X
    draw_pins(
        g,
        core + d * (0.42 * ext * np.sign(values))[:, None],
        0.092 if tall else ext,
        ext if tall else 0.031,
        0.012,
        tint * amp[:, None],
        1,
        5,
    )
    if tall:
        bundle(g, lower, output, c, (phase - last_time) / 0.271, light, scale, 13)
        e = np.sqrt([posterior, 1 - posterior])
        plume = bang(phase, 0.856, 0.1)
        draw_pins(
            g,
            output,
            0.077 + 0.165 * e,
            0.047 + e * (0.045 + 0.081 * plume),
            0.012,
            V([RED, CREAM]) * ((0.15 + 0.86 * e + 1.4 * plume * e) * light)[:, None],
            1,
            5,
        )
