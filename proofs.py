"""Print the director's sheets from frames of a finished WE-11 edit."""

from PIL import Image
import subprocess as sp
from export import FF, ROOT
from leader import LEADER
from score import FPS, FRAME_COUNT
from sampletable import track
from lock import STRIKES
import argparse

TRACE = [14.36, 21.84, 28.6, 58.4, 139.8, 241.34, 247.28, 252.548, 268.815, 284.6, 390.11, 395.88]
STORY = [14.36, 35.7, 81.55, 111.19, 165.42, 181.36, 247.1, 284.6, 335.021, 350.223, 421.76, 454.78]
CHANGES = [
    148.62,
    149.56,
    150.32,
    165.42,
    171.85,
    181.36,
    283.12,
    284.10,
    285.20,
    313.97,
    329.0,
    342.99,
]


OPTICS = [
    165.42,
    168.89,
    171.85,
    178.10,
    181.36,
    400.72,
    406.42,
    415.32,
    421.76,
    433.5,
    437.86,
    442.2,
]


def beat(b):
    return round((0.166 + b * 60 / 130) * FPS)


def frame(file, n, w=1024):
    height = w * 9 // 16
    rgb = sp.check_output(
        [
            *FF,
            "-xerror",
            "-threads",
            "4",
            "-filter_threads",
            "2",
            "-ss",
            f"{(n+LEADER)/FPS:.9f}",
            "-i",
            str(file),
            "-an",
            "-vf",
            f"scale={w}:{height}:flags=lanczos+accurate_rnd:in_color_matrix=bt709:out_range=full,format=rgb24",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
    if len(rgb) != w * height * 3:
        raise ValueError(f"missing picture at song frame {n}")
    return Image.frombytes("RGB", (w, height), rgb)


def sheet(source, keys, name, columns=3):
    compact = columns == 4
    w, h, pad = (944, 531, 8) if compact else (1024, 576, 10)
    dx, dy, edge = (960, 540, 0) if compact else (w + pad, h + pad, pad)
    plate = Image.new("RGB", (dx * columns + edge, dy * (len(keys) // columns) + edge), "#070809")
    for i, t in enumerate(keys):
        img = frame(source, t, w)
        plate.paste(img, (dx * (i % columns) + pad, dy * (i // columns) + (4 if compact else pad)))
    plate.save(name, quality=96, subsampling=0)
    print(name.name, keys, flush=True)


def main(prefix):
    file = ROOT / (prefix + "-4K-clean.mp4")
    if len(track(file)) != LEADER + FRAME_COUNT:
        raise ValueError("expected master with warning leader")
    sheet(file, [round(t * FPS) for t in STRIKES], ROOT / (prefix + "-XII.jpg"), 4)
    for tag, beats in [
        ("trace", TRACE),
        ("changes", CHANGES),
        ("story", STORY),
        ("optics", OPTICS),
    ]:
        sheet(file, [beat(b) for b in beats], ROOT / (prefix + "-" + tag + ".jpg"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="WE-11")
    main(p.parse_args().prefix)
