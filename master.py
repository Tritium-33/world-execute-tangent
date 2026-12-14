"""Resume the two UHD reels separately, or join both against a local soundtrack.

The cut is at frame 7920. It is a storage boundary only, not a new camera cue.
"""

import argparse
from pathlib import Path
import re
from export import FF, ROOT, WORK, render_picture, sp
from score import FPS, DURATION, FRAME_COUNT

BREAK_FRAME = 7920
REELS = (
    (WORK / "part-one.mp4", 0, BREAK_FRAME),
    (WORK / "part-two.mp4", BREAK_FRAME, FRAME_COUNT),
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
    inputs = ["-f", "concat", "-safe", "1", "-i", str(playlist)]
    options = ["-map", "0:v:0", "-c:v", "copy"]
    if track:
        inputs.extend(["-i", str(track)])
        options.extend(["-map", "1:a:0", "-c:a", "copy"])
    sp.run(
        [
            *FF,
            "-xerror",
            *inputs,
            *options,
            "-t",
            str(DURATION),
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        check=True,
    )
    inspect(tmp, FRAME_COUNT)
    tmp.replace(out)
    print(out.name, out.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("first", "last", "join", "all"), default="all")
    parser.add_argument("--audio", type=Path, help="AAC m4a source starting at time zero")
    args = parser.parse_args()
    if args.audio and (not args.audio.is_file() or args.audio.suffix.lower() != ".m4a"):
        parser.error("Expected a local .m4a file. Use export.py to transcode other sources.")
    WORK.mkdir(exist_ok=True)
    for key, (reel, first, last) in zip(("first", "last"), REELS):
        if args.only in (key, "all"):
            render_picture(reel, 3840, FPS, 4, first / FPS, last / FPS, 14)
    if args.only in ("join", "all"):
        assemble(args.audio, ROOT / "WE-08-4K.mp4")
