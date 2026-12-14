"""The two sides of the machine. No exposure over the centre of the negative during the six counts."""

from syntax import *
from emissions import transmit


IVORY = (0.991, 0.885, 0.735)
CHAR_R = (0.196, 0.011, 0.004)


def quad(g, x, y, w, h, tone, v=1.0, z=0.0):
    if w < 0.0002 or h < 0.0002 or v < 0.001:
        return
    g.box([x, y, z], [w, h, 0.006], V(tone) * v, 1.0, kind=5)


def text(g, word, x, y, h, ink, v=1.0, w=0.0, align=-1, font="tech", mask=1.0):
    if v < 0.002 or len(word) < 1:
        return
    label(
        g,
        word,
        vec(x, y, 0.028),
        h,
        ink,
        0.0,
        font,
        width=w if w else None,
        align=align,
        light=0.91,
        alpha=v,
        reveal=mask,
    )


def rules(g, x, y, span, a, pigment):
    quad(g, x + span * 0.5, y, span, 0.010, pigment, a * 0.35)
    quad(g, x + 0.112, y, 0.224, 0.047, pigment, a)
    for j in range(3):
        quad(g, x + span - 0.021 - j * 0.07, y, 0.018, 0.079, pigment, a * 0.72)


def units(g, x, y, width, height, tensor, lit, em=1.0, white=False):
    # Visualize signed neurons from the five points of the residual stream.
    rows, cols = tensor.shape
    j, k = np.meshgrid(np.arange(cols), np.arange(rows))
    dx, dy = width / cols, height / rows
    e = np.abs(tensor)
    strength = 0.015 + 0.832 * np.tanh(0.629 * e) ** 1.67
    wave = 0.54 + 0.46 * np.exp(-0.048 * (j - lit) ** 2)
    color = np.where(
        (tensor > 0)[..., None],
        V(IVORY if white else RED),
        V([0.178, 0.121, 0.102] if not white else [0.085, 0.093, 0.113]),
    )
    rgb = color * (strength * wave * em)[:, :, None]
    draw_pins(
        g,
        grid(x + dx * (0.5 + j), y - dy * (0.5 + k), 0.012),
        dx * 0.72,
        dy * 0.745,
        0.017,
        rgb,
        0.79,
        5,
    )


# The shot opens on an empty line. An incomplete command has no receive event.
STROKE_TIMES = V([0.0, 1.027, 1.947, 2.908, 3.803, 4.68, 5.619])
TYPE_SPAN = V([0.344, 0.285, 0.351, 0.236, 0.207, 0.159, 0.52])
SEND = STROKE_TIMES[:-1] + TYPE_SPAN[:-1]


def probe(b):
    # With each prompt, read one historical key against the same final query.
    if 240.0 <= b < 252.17:
        from choice import timeline

        index, phase, _ = timeline(b - 240.0)
        return 14 + index, phase
    tick = b * 0.858
    return 14 + int(tick % 6), tick % 1


def instruction(b):
    # Commands are a compact score of the operations performed here.
    cuts = [
        (0, "boot", "open(stdin)", "cursor.read()"),
        (8, "tokenize", "encode(dx,dy)", "ids[:5]"),
        (16, "train", "fit(batch=48)", "backward()"),
        (24, "attend", "q @ k.T", "mask.tril()"),
        (32, "ready", "save(state)", "open(world)"),
        (40, "infer", "probe[:16]", "softmax(z)"),
        (52, "infer", "next(id=2)", "pause != right"),
        (64, "embed", "lookup(ids)", "dim = 24"),
        (72, "rotate", "split_pairs(q)", "rope(pos)"),
        (80, "grad", "phase.sin()", "sin.backward()"),
        (88, "context", "kv.append()", "window[-20:]"),
        (96, "switch", "clock.sync()", "gate = 1"),
        (104, "forward", "gelu(x)", "bank[0:48]"),
        (112, "restore", "log --reverse", "load(state)"),
        (120, "residual", "x + attn(x)", "x + ffn(x)"),
        (128, "sample", "softmax(z)", "topk(2)"),
        (136, "branch", "choose()", "id = STAY"),
        (144, "call", "write(STAY)", "project(x)"),
        (152, "world", "decode(h)", "sweep(x)"),
        (160, "shape", "embed[15]", "slice(h)"),
        (168, "shape", "embed[16]", "slice(h)"),
        (176, "voice", "compare(x,y)", "phase.lock()"),
        (184, "proof", "visible(q)", "mask(x)"),
        (192, "role", "swap(F,M)", "copy(x)"),
        (200, "clock", "shift(t)", "predict(t+1)"),
        (208, "role", "swap(S,M)", "route = model"),
        (216, "feedback", "y -> x", "sample(y)"),
        (224, "signal", "lag(x,y)", "phase.lock()"),
        (232, "rewrite", "input <- y", "fit(x,y)"),
        (240, "update", "leave()", "label = STAY"),
        (256, "prune", "argmax(z)", "prune(LEAVE)"),
        (264, "mask", "z[7] = -inf", "softmax(z)"),
        (272, "test", "id = PAUSE", "reject(id)"),
        (288, "recall", "kv.read()", "layer.0,1"),
        (304, "assemble", "cache[0:6]", "execute()"),
        (352, "offline", "read() -> EOF", "sample(y)"),
        (360, "loop", "x <- y", "sample(y)"),
        (376, "loop", "next(y)", "read() -> EOF"),
        (384, "loss", "label = STAY", "-log p[6]"),
        (392, "repeat", "x = null", "predict(x)"),
        (400, "solve", "input = 0", "output = 1"),
        (416, "orphan", "stdin: EOF", "sample(y)"),
    ]
    return next(s0 for s0 in reversed(cuts) if b >= s0[0])


def state(b):
    from choice import timeline

    if b < 240:
        return 0, 0, 1.0
    if b < 256:
        j, t, k = timeline(b - 240.0)
        return j, j + 1, k
    return 6, 6, 1.0


def instruments(g, b, lights, paper):
    # Both banks are etched on the rear floor. A moving lens, not a pair of HUD windows.
    if 320 <= b < 352:
        return
    left, xr = -7.585, 4.947
    span = 2.609
    y = 0.159 + 0.284 * sin(b * 0.071)
    yL = y + 1.127 + 0.264 * sin(b * 0.2)
    yR = y - 0.032 + 0.344 * cos(b * 0.127)
    # During the second refrain the two sides keep their register as the time lead changes.
    lift = win(b, 59.0, 145.0, 3.52, 2.51) + win(b, 159.0, 194.0, 2.11, 3.97)
    yL += 1.12 * lift
    yR += 1.14 * lift
    yR = lerp(yR, 0.93, win(b, 183.6, 193.0, 1.43, 1.26))
    ink = lerp(V(IVORY), V(CHAR_R), s(0.1, 0.7, paper))
    rod = lerp(V(RED), V([0.414, 0.017, 0.006]), s(0.1, 0.7, paper))
    t0, title, act, last = instruction(b)
    phase = b - t0
    now, cycle = probe(b)
    before, after, progress = state(b)
    ix = round(lerp(before, after, progress))
    logit = lerp(ODDS[before], ODDS[after], progress)
    pre = round(39 * s(4.0, 24.0, b))
    if b < 24.0:
        logit = TRAIL[pre]
    rules(g, left, yL, span, 1.0, ink)
    text(g, ">_", left, yL + 0.194, 0.158, ink, 0.88)
    text(g, "STDIN", left + 0.368, yL + 0.194, 0.124, ink, 0.74)
    text(g, "/ " + title, left + span, yL + 0.196, 0.112, ink, 0.811, align=1)
    tick = (b * 2.0) % 1.0
    events = ["$ " + act, "  " + last]
    if 16 <= b < 24.0:
        events = ["$ fit --step %03d" % (pre * 10), "  loss %.4f" % LOSS[max(0, pre * 10 - 1)]]
    if 240 <= b < 256.0:
        events = ["$ leave()", "  label = STAY"]
        phase = 2.0 * cycle if b < 252.17 else 2.0
    lines = ["ctx[%02d]  d=24" % now, *events]
    for j, string in enumerate(lines):
        qty = 1.0 if j == 0 else s((j - 1) * 0.799, (j - 1) * 0.799 + 0.736, phase)
        web = j == 0
        y0 = yL - 0.253 - 0.293 * j
        text(
            g,
            string,
            left,
            y0,
            0.131 if web else 0.165,
            ink if j < 2 else rod,
            0.51 if web else 1.0,
            w=len(string) * (0.111 if web else 0.136),
            mask=qty,
        )
        if not web and ((j == 2 and qty > 0.001) or (j == 1 and phase < 0.82)):
            quad(
                g,
                left + (0.14 * len(string)) * qty + 0.031,
                y0 - 0.014,
                0.069,
                0.159,
                ink,
                0.214 + 0.72 * (tick < 0.67),
            )
    # The signed input embedding leads the corresponding key in the other bank.
    t = TRAINING[pre, 0, now] if b < 24 else HIDDEN[ix, 0, now]
    j = np.arange(24)
    strike = np.exp(-0.076 * (j + 3.5 - cycle * 84.0) ** 2)
    amp = (0.278 + 0.196 * strike) * np.tanh(t * 0.89)
    draw_pins(
        g,
        grid(left + 0.052 + 0.108 * j, yL - 1.468 + 0.5 * amp, 0.01),
        0.065,
        np.abs(amp) + 0.016,
        0.012,
        np.where((amp > 0)[:, None], V(rod), ink),
        0.64 + 1.38 * strike,
        5,
    )
    quad(g, left + 1.302, yL - 1.47, span, 0.012, ink, 0.46)
    text(g, "h[0]", left, yL - 1.987, 0.119, ink, 0.74)
    text(
        g,
        "%03d / 390" % (pre * 10) if b < 24.0 else "slot %02d" % now,
        left + span,
        yL - 1.987,
        0.119,
        ink,
        0.54,
        align=1,
    )
    rules(g, xr, yR, span, 0.87, rod)
    text(g, "FFN" if b >= 24 else "FIT", xr, yR + 0.183, 0.138, rod, 1.0)
    text(
        g,
        "K%02d > Q19" % now if b >= 24 else "hidden",
        xr + span,
        yR + 0.183,
        0.132,
        ink,
        0.858,
        align=1,
    )
    if b >= 24.0:
        transmit(
            g, xr + 0.01, yR - 0.677, span - 0.02, 1.029, now, ix, (cycle - 0.095) / 0.905, 1.32
        )
    else:
        units(g, xr, yR - 0.27, span, 0.857, TRAINING[pre, :, now], (b * 5) % 30, 2.37, True)
    for k in range(2):
        y1 = yR - 1.414 - 0.219 * k
        val = logit[k]
        if b >= 267.76 and b < 352.0:
            val = 1.0 - k
        text(g, "STAY" if not k else "LEAVE", xr, y1, 0.106, rod if not k else ink, 0.841)
        quad(g, xr + 1.28, y1, 1.07, 0.022, ink, 0.32)
        quad(g, xr + 0.746 + 0.53 * val, y1, 1.06 * val, 0.059, rod if not k else ink, 0.94)
        text(g, ("%.1f" % (100 * val)) + "%", xr + span, y1, 0.115, ink, 0.94, align=1)
    quad(g, xr + span * 0.5, yR - 1.913, span, 0.009, rod, 0.58)
    text(g, "out[6:8]", xr, yR - 2.12, 0.115, ink, 0.624)
    text(g, "softmax", xr + span, yR - 2.12, 0.125, rod, 0.83, align=1)


def tail(q, b):
    """Both old instruments stay in the same plane until the last attack."""
    from plates import MODE, coat, deck, illuminate, stage_exposure

    if MODE == "off" or not 438.0 <= b < 446.2:
        return
    p = b - 445.0
    h = 1.0 - s(0.0, 0.268, p)
    screen = deck(q, 337.0, 2, b)
    axis = -0.19
    if h > 0.002:
        source = illuminate(q, b)
        power = lerp(stage_exposure(438.0), 0.159, s(438.0, 443.0, b))
        power += 0.075 * s(444.0, 445.0, b) + 0.267 * bang(p, 0.183, 0.108)
        g = local(screen, vec(0, axis * (1.0 - h), 0), np.diag([1.0, h, 1.0]))
        instruments(g, b, source, 0.0)
        coat(q, g, 2)
        q.uniforms.update(sheetLight=(0.0, power, 0.688 * b, 0.0))
    if p < 0.13:
        return
    # Vertical deflection fails first. The heated phosphor survives the horizontal
    # sweep for another fraction of a beat. Both filaments die before the red eye.
    v = win(p, 0.13, 1.176, 0.132, 0.573)
    length = 2.607 * (1.0 - s(0.377, 0.685, p))
    for x, tint in ((-6.28, IVORY), (6.251, RED)):
        quad(screen, x, axis, length, 0.035 + 0.023 * bang(p, 0.261, 0.095), tint, 1.75 * v, 0.05)
        spot = s(0.35, 0.667, p) * v
        if spot > 0.001:
            screen.beads([[x, axis, 0.073]], tint, 6.98 * (0.59 + 0.41 * v), 2.33 * spot)
    q.add(screen)


def countdown(q, t):
    from lock import COUNT_TIMES

    elapsed = (t - COUNT_TIMES[0]) / SCALE
    if elapsed < 0:
        q.uniforms.update(fade=0.0)
        return
    start = STROKE_TIMES
    j = int(np.clip(np.searchsorted(start, elapsed, side="right") - 1, 0, len(start) - 1))
    response = sw(start - 0.024, start + 0.163, elapsed)
    pulse = elapsed - start
    sync = 1.0 - s(5.769, 5.919, elapsed)
    a = s(0, 0.106, elapsed) * sync
    q.cam()
    q.uniforms.update(fade=a, night=1.0, alarm=0.0)
    # Only the rear plate remains. Screen footprints match those of instruments().
    g = plane(q, 337.0)
    lx, rx = -7.38, 3.849
    span = 3.531
    for x, side in [(lx, -1), (rx, 1)]:
        tone = IVORY if side == -1 else RED
        quad(g, x + 0.058, 2.833, 0.116, 0.124, tone, 0.88)
        text(g, "STDIN" if side < 0 else "FFN", x + 0.212, 2.833, 0.188, tone, 0.98)
        text(g, "LIVE" if side < 0 else "ACTIVATION", x + span, 2.833, 0.129, tone, 0.725, align=1)
        rules(g, x, 2.575, span, 1.0, tone)
        rules(g, x, -2.564, span, 0.62, tone)
    # The log grows upward. Pressure outpaces the return before the lights are cut.
    text(g, "$ tail -f input", lx + 0.03, 2.264, 0.175, IVORY, 0.725)
    for k in range(len(start)):
        u = pulse[k]
        if u < -0.014:
            continue
        y = -0.347 + 0.413 * response[k + 1 :].sum()
        age = response[k]
        hot = 1.0 - 0.79 * s(0.55, 1.54, u)
        hold = (0.138 + 0.862 * hot) * age * (1.0 - s(1.69, 2.017, y))
        if hold < 0.001:
            continue
        w = s(-0.022, TYPE_SPAN[k], u)
        stamp = "leave()"
        idx = min(len(stamp), int(w * len(stamp) + 0.35))
        press = bang(u, 0.186, 0.124)
        ty = 0.009 * k * sin(14.7 * u + k * 3.2) * press
        text(g, ">", lx + 0.038, y, 0.184, RED, hold)
        text(g, stamp[:idx], lx + 0.37, y + ty, 0.221, IVORY, hold, w=idx * 0.196)
        if k == j or u < 0.49:
            quad(
                g,
                lx + 0.476 + idx * 0.196,
                y,
                0.126,
                0.227,
                IVORY,
                hold * (1.0 - s(0.386, 0.743, u)),
            )
        # A rightward stroke recoils when the gate is hit.
        if k < len(SEND) and u > TYPE_SPAN[k] - 0.122:
            x0 = lx + 2.275
            lag = u - TYPE_SPAN[k]
            span0 = 0.965 * s(-0.122, 0.081, lag) * (1.0 - 0.736 * s(0.082, 0.351, lag))
            p = vec(x0 + span0, y, 0.024)
            g.bar(vec(x0 - 0.041, y, 0.02), p, 0.016, 0.012, V(IVORY) * hold * 0.58, 0.71, 5)
            glyph(g, p, 2, 0.292, IVORY, hold * 0.8)
            quad(
                g, lx + 3.392, y, 0.028, 0.284, RED, hold * (0.62 + 0.57 * bang(lag, 0.081, 0.121))
            )
    # A rolling pressure trace. Only previous strokes are visible.
    dx = np.linspace(0.0, 1.0, 219)
    age = elapsed - 3.42 * (1.0 - dx)
    signed = age[:, None] - start
    err = np.abs(signed - 0.193)
    intensity = (
        (np.exp(-err * 14.1) * (1.0 + np.arange(len(start)) * 0.176))
        * (1.0 + 0.243 * np.sin(signed * 34.5))
        * sw(0, 0.061, signed)
    )
    trace = grid(lx + 0.018 + dx * (span - 0.04), -2.832 + np.sum(intensity, axis=1) * 0.13, 0.031)
    chain(g, trace, 0.016, 0.013, V(IVORY) * 0.662, 0.81, 5)
    g.box(trace[-1], [0.056, 0.056, 0.019], W, 1.0, kind=5)
    # Each complete submission reveals a different historical key. The final
    # partial line never reaches the model or creates a seventh record.
    done = int(np.searchsorted(SEND, elapsed, side="right"))
    key = 13 + done if done else 19
    if done:
        sent = SEND[done - 1]
        duration = min(0.72, 0.95 * (start[done] - sent))
        phase = sat((elapsed - sent) / duration)
    else:
        phase = 1.0
    step = s(0.745, 0.949, phase)
    prob = float(lerp(ODDS[max(0, done - 1), 0], ODDS[done, 0], step))
    index = 14 + min(j, len(SEND) - 1)
    values = HIDDEN[min(j, len(SEND)), 0, index]
    k = np.arange(24)
    cursor = 29.0 * sat((elapsed - start[j]) / TYPE_SPAN[j]) - 2.0
    rise = np.exp(-0.055 * (k - cursor) ** 2)
    h = (0.164 + 0.204 * rise) * np.tanh(values * 0.97)
    draw_pins(
        g,
        grid(lx + 0.081 + k * 0.146, -1.082 + h * 0.5, 0.01),
        0.102,
        np.abs(h) + 0.014,
        0.017,
        np.where((values < 0)[:, None], V(RED), V(IVORY)),
        0.398 + 1.192 * rise,
        5,
    )
    text(g, "embedding", lx, -1.487, 0.133, IVORY, 0.674)
    text(g, "d = 24", lx + span, -1.487, 0.133, IVORY, 0.674, align=1)
    text(g, "LEAVE", lx, -2.061, 0.286, IVORY, 0.89, w=1.102, font="narrow")
    quad(
        g,
        lx + 1.227,
        -2.166,
        0.125,
        0.037,
        IVORY,
        0.119 + 0.812 * sat(np.sum(np.exp(-10 * np.abs(pulse - 0.28)))),
    )
    # A wide fan transmits one key's contribution to the last query. Only after
    # that arrival does the latch update the previous binary posterior.
    text(g, "GELU", rx, 2.309, 0.123, IVORY, 0.688)
    text(g, "ATTN", rx + span * 0.5, 2.309, 0.123, IVORY, 0.688, align=0)
    text(g, "Q19", rx + span, 2.309, 0.123, IVORY, 0.688, align=1)
    transmit(g, rx, 1.81, span, 3.52, key, done, phase, posterior=prob)
    latch = bang(phase, 0.86, 0.105)
    text(g, "STAY", rx, -2.061, 0.212, RED, 0.77 + 0.23 * latch, w=0.876, font="narrow")
    text(g, "LEAVE", rx + span, -2.061, 0.155, IVORY, 0.43, w=0.748, align=1)
    text(
        g,
        "%.1f%%" % (100 * prob),
        rx + span / 2,
        -2.06,
        0.147,
        IVORY,
        0.68 + 0.27 * latch,
        w=0.814,
        align=0,
    )
    quad(g, rx + span * prob * 0.5, -2.359, span * prob, 0.034, RED, 0.63 + 0.37 * latch)
    quad(g, rx + span * (1.0 + prob) * 0.5, -2.359, span * (1.0 - prob), 0.034, IVORY, 0.75)
    text(g, "P(next | x)", rx, -2.827, 0.126, IVORY, 0.58)
    text(g, "loss %.3f" % -log(prob), rx + span, -2.827, 0.126, IVORY, 0.58, align=1)
    q.add(g)
