"""Resume the three UHD reels separately, or join them against a local soundtrack.

Frames 7920 and 12204 are storage boundaries only, not new camera cues.
"""

import argparse
from pathlib import Path
import re
from export import FF, ROOT, WORK, render_picture, sp, mux
from score import FPS, DURATION, FRAME_COUNT

BREAK_FRAME = 7920
REELS = (
    (WORK / "part-one.mp4", 0, BREAK_FRAME),
    (WORK / "part-two-head.mp4", BREAK_FRAME, 12204),
    (WORK / "part-coda.mp4", 12204, FRAME_COUNT),
)


def inspect(reel, expected):
    result = sp.run(
        [
            *FF,
            "-xerror",
            "-nostats",
            "-progress",
            "pipe:1",
            "-i",
            str(reel),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    frames = int(re.findall(r"(?m)^frame=\s*(\d+)", result.stdout)[-1])
    if expected != frames:
        raise ValueError(f"{reel.name} has {frames} frames, expected {expected}")
    print(reel.name, frames, flush=True)


def assemble(track, out):
    for reel, first, last in REELS:
        inspect(reel, last - first)
    playlist = WORK / "parts.txt"
    playlist.write_text("".join(f"file '{p.name}'\n" for p, *_ in REELS), encoding="ascii")
    tmp = out.with_suffix(".partial.mp4")
    silent = WORK / "picture.mp4" if track else tmp
    sp.run(
        FF
        + [
            "-xerror",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            str(playlist),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            str(silent),
        ],
        check=True,
    )
    if track:
        mux(silent, tmp, track)
    inspect(tmp, FRAME_COUNT)
    tmp.replace(out)
    print(out.name, out.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("first", "last", "coda", "join", "all"), default="all")
    parser.add_argument("--audio", type=Path, help="AAC m4a source starting at time zero")
    args = parser.parse_args()
    if args.audio and (not args.audio.is_file() or args.audio.suffix.lower() != ".m4a"):
        parser.error("Expected a local .m4a file. Use export.py to transcode other sources.")
    WORK.mkdir(exist_ok=True)
    for key, (reel, first, last) in zip(("first", "last", "coda"), REELS):
        if args.only in (key, "all"):
            render_picture(reel, 3840, FPS, 4, first / FPS, last / FPS, 14)
    if args.only in ("join", "all"):
        # Unshifted three-reel study. Never overwrite the baseline prints.
        (WORK / "legacy").mkdir(exist_ok=True)
        assemble(args.audio, WORK / "legacy" / "WE-08-4K-clean.mp4")
