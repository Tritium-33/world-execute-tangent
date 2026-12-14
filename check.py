"""Deterministic score checks. With a file argument, decode the deliverable end-to-end."""

from pathlib import Path
import argparse
import subprocess as sp
import numpy as np
from scipy.signal import correlate
import imageio_ffmpeg
from score import DURATION, MUSIC_END, FRAME_COUNT
from leader import LEADER

FF = [
    imageio_ffmpeg.get_ffmpeg_exe(),
    "-loglevel",
    "error",
    "-nostdin",
    "-xerror",
    "-threads",
    "4",
    "-filter_threads",
    "1",
]


def confirm(ok, detail):
    if not ok:
        raise AssertionError(detail)


def mathematics():
    from verify_orbit import verify as verify_orbit
    from verify_scene import verify as verify_scene
    from motion import (
        ANCHOR,
        BREAK,
        PEEL,
        cut,
        gradient,
        wave,
        rimpoint,
        phi,
        contact,
        draw_ribbon,
    )
    from syntax import ODDS, LOGITS, STROKE, GUESSES, MAP, HIDDEN, FREQ, FORECAST, LOSS, Frame
    from limit import split
    from choice import timeline
    from lock import STRIKES, exposure, shutter

    verify_orbit()
    verify_scene()
    # Check the projection with the true time and phase used on screen.
    err = []
    for b in np.linspace(PEEL, 17.62, 119):
        tip = rimpoint(b, phi(b))
        err.append(abs(tip[1] - wave(b, ANCHOR)))
    confirm(max(err) < 1.0e-10, "vertical projection")
    slope_err = []
    for b in np.linspace(17.51, BREAK, 149):
        org, ang, step = cut(b)
        x = contact(b)
        if step < 1.0e-7:
            step = 1.0e-5
        slope = (wave(b, x + step) - wave(b, x - step)) / (2 * step)
        slope_err.append(abs(slope - np.tan(ang)))
        if b >= 19.05:
            confirm(abs(np.tan(ang) - gradient(b, x)) < 1.0e-9, "analytic gradient")
    confirm(max(slope_err) < 1.0e-8, "secant mismatch")
    print(
        "Projection error %.1e, slope error %.1e"
        % (max(err), max(slope_err))
    )
    # The last point of the tangent has to be the first point of the converging construction.
    r0, p0 = draw_ribbon(Frame(64 + BREAK), BREAK)
    confirm(
        abs(np.linalg.norm(p0[:2]) - split(0.0)) < 1.0e-8 and np.linalg.norm(r0[:2]) < 1.0e-8,
        "beam handover",
    )
    confirm(split(7.8) < 0.01, "converged")
    # Recompute the relative rotation invariant of all four frequency pairs.
    for w in FREQ:

        def r(x):
            return np.array([[np.cos(w * x), -np.sin(w * x)], [np.sin(w * x), np.cos(w * x)]])

        confirm(np.allclose(r(3.0).T @ r(8.0), r(4.0).T @ r(9.0)), "relative phase")
    confirm(
        MAP.shape == (7, 2, 3, 20, 20) and HIDDEN.shape == (7, 5, 20, 24),
        "saved attention shapes",
    )
    confirm(
        np.all(np.isfinite(MAP))
        and np.all(np.isfinite(HIDDEN))
        and np.max(abs(np.triu(MAP, k=1))) == 0,
        "causal mask",
    )
    confirm(np.max(np.abs(MAP.sum(-1) - 1.0)) < 1e-6, "attention rows")
    confirm(np.min(FORECAST) >= 0 and np.allclose(FORECAST.sum(-1), 1.0), "probabilities")
    confirm(len(LOSS) == 390 and np.isfinite(LOSS).all() and LOSS[0] > LOSS[-1], "training")
    e = np.exp(LOGITS - LOGITS.max(-1, keepdims=True))
    confirm(np.allclose(e / e.sum(-1, keepdims=True), ODDS), "two possible destinations")
    confirm(np.all(np.diff(ODDS[:, 0]) > 0) and ODDS[-1, 1] > 0.0, "false feedback")
    confirm(
        tuple(np.nonzero(STROKE != GUESSES)[0]) == (2,) and STROKE[2] == 3 and GUESSES[2] == 2,
        "the missing pause",
    )
    confirm(np.all(FORECAST[:, 14:19].argmax(-1) == GUESSES), "consistent replay")
    for i in range(6):
        k, p, v = timeline(i * 2.0 + 2.16)
        confirm(k == i and v == 1.0, "six recorded returns")
    print("Forecast", GUESSES, "observed", STROKE, "P(STAY)", ODDS[:, 0].round(5))
    confirm(len(STRIKES) == 12, "strike count")
    times = np.arange(146 * 60, 163 * 60) / 60.0
    pick = np.array([shutter(t)[2] for t in times])
    result = windows(pick > 0.015)
    print("Expected exposure lengths @60 fps:", [e - s for s, e in result])
    confirm(
        len(result) == 12 and all(pick[round((t - 146) * 60)] > 0.9 for t in STRIKES),
        "exposure alignment",
    )
    confirm(
        all(shutter(t)[0] == 0 for t in np.arange(159.0, 162.59, 0.002)),
        "the 12-pulse shutter must relinquish the frame to the count and separate coda",
    )
    # Rebuild each QK pair from the same saved projection vectors used for the blades.
    from memory import correlation
    from construct import planetary
    from kepler import D, F, N, influence

    for v in range(7):
        for layer in range(2):
            for j in range(20):
                correlation(v, layer, j)
    weight = MAP[0, 0, 1, 19, 17]
    confirm(round(float(weight) * 100, 2) == 88.45, "the selected pause")
    inputs, weights = influence()
    confirm(
        inputs.shape == (12, len(D)) and len(F) == len(N) == 12,
        "twelve faces and twenty memories",
    )
    reference = MAP[6, 1, :, 19]
    scores = inputs.reshape(3, 4, 20).sum(1)
    mixed = np.exp(scores - scores.max(1, keepdims=True))
    confirm(np.allclose(mixed / mixed.sum(1, keepdims=True), reference, atol=5e-6), "shell weights")
    # A spoke's local tangential extent is proportional to the radius, even on a tilted rail.
    city = Frame(111.19)
    planetary(city)
    extent = np.linalg.norm(city.instances[0][:, 3:6], axis=1).astype(float)
    stride = 2 * 336
    ratio = extent[:-stride] / extent[stride:]
    err = np.max(abs(ratio - np.e))
    confirm(len(ratio) > 1000 and err < 1.0e-6, ("e pitch", err))
    print(f"Two-turn ratio {np.mean(ratio):.8f}, worst error {err:.2g}, K17 attention {weight:.2%}")
    # A sphere common to two steps must touch every face at its centre,
    # and every vertex of the next smaller solid. No guessed radii.
    from orrery import HULLS, RADII, PERIOD

    confirm(
        len(RADII) == 6 and 1 + len(RADII) + len(HULLS) == len(STRIKES),
        "one centre, six spheres, five solids",
    )
    counts = [(6, 12, 8), (12, 30, 20), (20, 30, 12), (4, 6, 4), (8, 12, 6)]
    for j, (solid, counts_j) in enumerate(zip(HULLS, counts)):
        v, e, f = counts_j
        confirm((len(solid.p), len(solid.edges), len(solid.faces)) == (v, e, f), counts_j)
        centres = np.stack([solid.p[face].mean(axis=0) for face in solid.faces])
        confirm(np.max(abs(centres - solid.normal * RADII[j])) < 2.0e-6, "insphere tangency")
        confirm(
            np.max(abs(np.linalg.norm(solid.p, axis=1) - RADII[j + 1])) < 2.0e-6,
            "circumsphere vertices",
        )
        confirm(np.max(np.abs(solid.p.mean(axis=0))) < 1.0e-6, "concentricity")
    confirm(abs(float(RADII[0] * PERIOD - RADII[-1])) < 1.0e-8, "seam between orders")
    confirm(abs(RADII[4] / RADII[3] - 3.0) < 1.0e-6, "tetrahedral withdrawal")
    print("Radii", RADII.round(6), "step ratio", float(PERIOD))
    from orrery import withdrawal, GATE, RELEASE, TRAVEL, PIN_RADIUS, PIN_Z, VIEWPORT

    # Recover the radius and depth of the pin from actual camera coordinates.
    # Its apparent fall must be entirely attributable to the pitch of the lens.
    from orrery import infinity

    eye_range = []
    for dt in np.linspace(RELEASE, TRAVEL[1], 27):
        d, units, pitch = withdrawal(dt)
        shot = Frame(445 + dt * 130 / 60)
        infinity(shot, dt)
        cam, target, _, _ = shot.camera
        mark = shot.sources[-1]
        confirm(np.isclose(cam[2] / units, d) and cam[2] <= VIEWPORT + 1e-7, "camera range")
        confirm(np.allclose(mark[1] / units, [0, 0, PIN_Z]), "the point moved")
        confirm(np.isclose(mark[3] / units, PIN_RADIUS), "the point changed size")
        confirm(np.isclose(target[1] / cam[2], pitch), "camera aim")
        eye_range.append(d)
    confirm(np.min(np.diff(eye_range)) > 0.0, "dolly reversed")
    confirm(np.isclose(eye_range[-1] / VIEWPORT, PERIOD**2), "not two complete orders")
    confirm(withdrawal(1.504)[2] / GATE > 0.65, "no apparent fall")
    print("Camera range %.2f to %.2f, pin invariant" % (eye_range[0], eye_range[-1]))
    print("score checks passed")


def windows(active):
    groups = np.diff(np.r_[0, np.asarray(active, dtype="i"), 0])
    return [(int(a), int(b)) for a, b in zip(np.where(groups == 1)[0], np.where(groups == -1)[0])]


def video(file, fps=60, leader=0):
    h, w = 108, 192
    proc = sp.Popen(
        FF
        + [
            "-i",
            str(file),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"scale={w}:{h}:flags=area,format=gray",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        stdout=sp.PIPE,
    )
    peaks = []
    avgs = []
    diff = []
    centre, leftp, rightp = [], [], []
    locus = []
    last = None
    while True:
        blob = proc.stdout.read(32 * w * h)
        if not blob:
            break
        a = np.frombuffer(blob, np.uint8).reshape(-1, h, w)
        peaks.extend(a.max(axis=(1, 2)).tolist())
        locus.extend(a[:, :97, 94:98].max(axis=2).argmax(axis=1).tolist())
        centre.extend(a[:, :, 54:138].max(axis=(1, 2)).tolist())
        leftp.extend(a[:, :, :52].max(axis=(1, 2)).tolist())
        rightp.extend(a[:, :, 140:].max(axis=(1, 2)).tolist())
        avgs.extend(a.mean(axis=(1, 2)).tolist())
        if last is not None:
            a = np.concatenate([last, a], 0)
        diff.extend(np.abs(np.diff(a.astype("f"), axis=0)).mean(axis=(1, 2)).tolist())
        last = a[-1:].copy()
    proc.stdout.close()
    confirm(proc.wait() == 0, "decode error")
    n = len(peaks)
    dur = n / fps
    print(f"{n} frames / {dur:.3f}s")
    confirm(n == round(DURATION * fps) + leader, "duration")
    if leader:
        confirm(leader == LEADER and fps == 60, "unrecognized leader")
        pre = np.array(avgs[:leader])
        held = pre[24:-25]
        confirm(held.min() > 3.5 and abs(np.ptp(held)) < 0.38, "unstable warning card")
        confirm(
            pre[0] < 2 and pre[-1] < 2 and min(peaks[24 : leader - 25]) > 120, "leader fades/type"
        )
        print(f"Warning leader: {leader} frames, stable type. Remaining offsets are on song time.")
        peaks, avgs, locus = peaks[leader:], avgs[leader:], locus[leader:]
        centre, leftp, rightp = centre[leader:], leftp[leader:], rightp[leader:]
        n -= leader
    pts = np.arange(n) / fps
    pk = np.array(peaks)
    core, left, right = np.array(centre), np.array(leftp), np.array(rightp)
    # Twelve exposures, then a count by the side terminals, then a distinct shutter.
    flashes = windows((core > 19) & (pts >= 147.82) & (pts < 158.811))
    print("Central exposures", [(round(a / fps, 3), round(z / fps, 3), z - a) for a, z in flashes])
    confirm(len(flashes) == 12, "twelve distinct exposures")
    confirm(
        all(b - a >= d - c - 1 for (a, b), (c, d) in zip(flashes, flashes[1:])),
        "exposure lengths",
    )
    from lock import STRIKES, COUNT_TIMES, SENTENCE, LAST

    for (a, z), t in zip(flashes, STRIKES):
        confirm(a < round(t * fps) < z, ("peak missing", t))
    count = (pts >= COUNT_TIMES[0] + 0.054) & (pts < SENTENCE - 0.139)
    print(
        "Count: peak at centre, weakest left and right peaks",
        core[count].max(),
        left[count].min(),
        right[count].min(),
    )
    confirm(
        core[count].max() <= 6 and min(left[count].min(), right[count].min()) > 20,
        "count silence/support",
    )
    ending = windows((core > 19) & (pts > SENTENCE - 0.05) & (pts < SENTENCE + 0.84))
    print("Final exposure", [(round(a / fps, 3), round(z / fps, 3), z - a) for a, z in ending])
    confirm(
        core[round((SENTENCE + 0.158) * fps)] > 95 and avgs[round((SENTENCE + 0.158) * fps)] > 8,
        "missing last exposure",
    )
    confirm(pk[round((SENTENCE + 0.848) * fps)] > 10, "the remaining red contact")
    confirm(core[round((LAST + 0.09) * fps)] > 62, "final vocal")
    dt = pts - LAST
    alone = (dt >= 0.60) & (dt < 0.84)
    confirm(left[alone].max() <= 5 and right[alone].max() <= 5, "terminals still on")
    confirm(np.min(core[alone]) > 60, "red key missing")
    falling = np.array(locus)[(dt >= 0.72) & (dt <= 1.35)]
    print("Key projection, rows", int(falling[0]), int(falling[-1]))
    confirm(
        49 <= falling[0] <= 64 and falling[-1] > 78 and np.min(np.diff(falling)) >= -6,
        "discontinuous fall",
    )
    confirm(np.min(core[(dt >= 1.94) & (dt <= 7.41)]) > 38, "missing final orrery")
    confirm(np.max(pk[dt >= 7.68]) <= 5, "black tail before cut")
    gaps = [
        (round(a / fps, 2), round(z / fps, 2))
        for a, z in windows(pk <= 4)
        if a / fps < 147.18 and z - a > 2
    ]
    confirm(not gaps, ("unintended blackouts", gaps))
    print("Decoded every frame. Checked twelve attacks, six returns and the final occlusion.")
    return flashes


def rings():
    """Evaluate visibility in the real depth buffer, never by counting white pixels alone."""
    from anatomy import Movie, ratio, final, angle
    from lock import Frame, STRIKES, instant, SENTENCE, aftermath

    f = Movie(1280, 4)
    for t in (STRIKES[0], STRIKES[10]):
        f.at(t)
    fractions = []
    for n in range(1, 14):
        q = Frame(321.0)
        q.uniforms.update(night=1.0, drive=0.0)
        instant(q, n, 0.0)
        visible, N, d = ratio(f.r, q)
        print("Shutter %02d, %5.1f%% of %d pixels, max contribution %g" % (n, 100 * visible, N, d))
        confirm(N > 135 and np.allclose(q.film_ring, [0.486, 1.0]), "fixed torus")
        confirm(np.allclose(q.m[q.eye_mesh][:, 9], 1.26), "lamp changed")
        fractions.append(visible)
    confirm(
        fractions[0] > 0.96 and fractions[-1] == 0 and fractions[-2] > 0.03, "occlusion endpoints"
    )
    confirm(np.all(np.diff(fractions) < 0), "occlusion reverses")
    last = final(f)
    side = angle(last, -63.0, -2.0, 7.13, 39.0)
    end = ratio(f.r, last)
    turn = ratio(f.r, side)
    print("Final frozen frontal / side visibility", end, turn)
    confirm(end[0] == 0 and turn[0] > 0.5, "no evidence of physical occlusion")
    for dt in (0.008, 0.17, 0.357, 0.518, 0.651, 0.75):
        q = Frame(350.0 + dt * 130.0 / 60.0)
        aftermath(q, SENTENCE + dt)
        end = ratio(f.r, q)
        confirm(end[0] == 0 and end[1] > 100, ("leaking ring", dt, end))
    return fractions


def captions(file, start_frame=0, end_frame=None, leader=0):
    """Read every finished line from the actual encoded picture, including EXECUTION."""
    from titles import events, gridcase

    end_frame = end_frame or round(DURATION * 60)
    cues = [
        (min(stop - 2, (stop + cuts[-1]) // 2), text)
        for start, stop, text, cuts in events()
        if start_frame <= start and stop <= end_frame
    ]
    confirm(len(cues) > 0, "no captions in this interval")
    choose = "+".join(f"eq(n\\,{n-start_frame+leader})" for n, _ in cues)
    filters = (
        f"select={choose},crop=iw:ih*64/1080:0:ih*976/1080," "scale=1920:64:flags=area,format=gray"
    )
    raw = sp.check_output(
        FF
        + [
            "-i",
            str(file),
            "-an",
            "-vf",
            filters,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
    band = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 64, 1920)
    confirm(len(band) == len(cues), "caption frames missing")
    alphabet = gridcase()
    scores = []
    for frame, (n, text) in zip(band, cues):
        left = round(960 - (len(text) * 24 - 4) / 2)
        confirm(left > 34 and left + len(text) * 24 + 16 < 1920, "unsafe title")
        mask = np.zeros_like(frame, bool)
        for i, char in enumerate(text):
            for col, row, w, h in alphabet[char]:
                x, y = left + 24 * i + 4 * col, 14 + 4 * row
                mask[y + 1 : y + 4 * h - 1, x + 1 : x + 4 * w - 1] = True
        score = float(np.mean(frame[mask] > 174))
        confirm(score > 0.97, ("missing or damaged pixel type", n, score))
        scores.append(score)
    print(
        "Read %d complete pixel lines, worst ink coverage %.3f%%" % (len(scores), min(scores) * 100)
    )


def sound(file, src=None, leader=0):
    def mono(path):
        samples = sp.check_output(
            FF
            + [
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "12000",
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
        return np.frombuffer(samples, np.float32)

    y = mono(file)
    if leader:
        n = leader * 12000 // 60
        confirm(len(y) > n and np.max(np.abs(y[: n - 128])) < 1.0e-5, "leader not silent")
        y = y[n:]
    confirm(abs(len(y) / 12000 - DURATION) < 0.055, "audio duration")
    print("Song and silent tail duration %.4fs (including decoder padding)" % (len(y) / 12000))
    confirm(
        np.max(abs(y[round((MUSIC_END + 0.05) * 12000) :])) < 1.0e-5, "chime in the silent tail"
    )
    if src is None:
        return
    x = mono(src)
    errors = []
    matches = []
    for t in (1, 16, 34, 58, 76, 90, 112, 135, 148, 157, 165, 179, 195, 205):
        a, b = t * 12000, (t + 2) * 12000
        v = x[a:b]
        corr = correlate(y[a - 400 : b + 400], v, mode="valid", method="fft")
        delta = np.argmax(corr) - 400
        u = y[a + delta : b + delta]
        matches.append(float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))
        errors.append(abs(delta) / 12)
    print("Worst offset %.3f ms, minimum correlation %.5f" % (max(errors), min(matches)))
    confirm(max(errors) < 10 and min(matches) > 0.92, "audio timing")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--captions", action="store_true", help="Verify all burned pixel lines")
    ap.add_argument("--occlusion", action="store_true", help="Render depth controls on OpenGL")
    args = ap.parse_args()
    if args.captions and (args.video is None or args.fps != 60):
        ap.error("--captions expects the full captioned 60 fps edition")
    mathematics()
    if args.video:
        from sampletable import track

        v = track(args.video)
        lead = len(v) - FRAME_COUNT
        confirm(lead in (0, LEADER), "expected full length with or without the warning")
        video(args.video, args.fps, lead)
        sound(args.video, args.reference, lead)
        if args.captions:
            captions(args.video, leader=lead)
    if args.occlusion:
        rings()
