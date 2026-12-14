"""The master clock. One frame is specified by its absolute beat in the song."""

from studio import *
from dynamics import level
import importlib
import argparse
import time

from score import DURATION

CHAPTERS = [
    (0, "birth", "spark"),
    (32, "birth", "fanfare"),
    (64, "calculus", "sequence"),
    (96, "construct", "current"),
    (112, "timepath", "history"),
    (128, "delight", "offer"),
    (160, "organ", "fruit"),
    (192, "organ", "reversal"),
    (224, "absence", "resonance"),
    (256, "absence", "trial"),
    (288, "lock", "machine"),
    (320, "lock", "strikes"),
    (352, "echo", "hollow"),
    (384, "echo", "proof"),
    (416, "echo", "coda"),
]


class Movie:
    def __init__(self, width=1920, samples=4):
        self.r = Renderer(width, samples)
        self.current = ""

    def render(self, beat):
        i, name, entry = next((i, n, f) for i, n, f in reversed(CHAPTERS) if beat >= i or i == 0)
        core = importlib.import_module(name)
        q = Frame(beat)
        q.uniforms["drive"] = 0.0 if 319.0 < beat < 352.0 or beat > 445.5 else level(beat) - 0.38
        getattr(core, entry)(q, beat - i)
        from plates import integrate

        integrate(q, beat)
        for name in q.layers:
            if name in self.r.fixed:
                continue
            if name == "coil":
                from construct import coil

                self.r.store(name, coil())
            else:
                from cathedral import cast

                self.r.store(name, cast(name))
        return q.complete(self.r)

    def at(self, t):
        return self.render((t - ORIGIN) / SCALE)


def sheet(name, beats, width, cols, supersample=2, samples=2):
    h = round(width * 9 / 16)
    pad = 4
    work = root / "work"
    work.mkdir(exist_ok=True)
    out = Image.new(
        "RGB", ((width + pad) * cols - pad, (h + pad) * ceil(len(beats) / cols) - pad), "#303034"
    )
    movie = Movie(int(width * supersample / 16) * 16, samples)
    t = time.perf_counter()
    for j, beat in enumerate(beats):
        frame = movie.render(beat)
        im = frame.resize((width, h), Image.Resampling.LANCZOS)
        out.paste(im, ((j % cols) * (width + pad), (j // cols) * (h + pad)))
    print("%s   %d frames, %.3fs" % (name, len(beats), time.perf_counter() - t), flush=True)
    out.save(work / (name + ".jpg"), quality=97, subsampling=0)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("name")
    arg.add_argument("beats", type=float, nargs="+")
    arg.add_argument("-w", type=int, default=480)
    arg.add_argument("-n", type=int, default=3)
    arg.add_argument("-s", type=float, default=2.0)
    arg.add_argument("-m", type=int, default=2)
    a = arg.parse_args()
    sheet(a.name, a.beats, a.w, a.n, a.s, a.m)
