"""Offline renderer. No network, no bundled audio, no dependency on the earlier film."""

from pathlib import Path
import subprocess as sp
import argparse
import math
import os
import time
import shutil
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
FF = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y"]
from score import DURATION as LENGTH, FPS, MUSIC_END, FRAME_COUNT, MUSIC_FRAMES


def double_sample(b):
    # The score is in beats. Protect sharp typographic holds and true black between the twelve attacks.
    return any(
        a < b < z
        for a, z in (
            (0.61, 3.19),
            (5.54, 14.32),
            (16.03, 19.58),
            (22.42, 26.98),
            (30.02, 34.21),
            (38.15, 54.18),
            (55.36, 57.24),
            (59.18, 75.34),
            (77.29, 95.54),
            (96.24, 98.22),
            (99.58, 109.28),
            (111.96, 119.86),
            (120.44, 135.916),
            (137.11, 141.68),
            (141.93, 148.65),
            (149.14, 155.97),
            (156.02, 162.8),
            (165.02, 171.75),
            (173.86, 177.55),
            (178.6, 187.39),
            (194.0, 198.42),
            (200.0, 201.84),
            (204.31, 208.0),
            (210.6, 213.98),
            (216.0, 234.0),
            (240.0, 252.16),
            (252.88, 256.0),
            (258.0, 264.0),
            (264.11, 271.87),
            (274.14, 279.62),
            (281.03, 283.94),
            (289.26, 317.16),
            (320.0, 351.83),
            (354.0, 366.0),
            (371.0, 381.64),
            (391.0, 394.0),
            (397.0, 409.0),
            (416.0, 425.0),
            (444.64, 460.45),
        )
    )


def render_picture(
    path, width=1920, fps=60, samples=4, start=0.0, end=LENGTH, crf=15, fast=False, shutter=True
):
    from movie import Movie, ORIGIN, SCALE, CHAPTERS

    if width % 64:
        raise ValueError("width must be a multiple of 64")
    height = width * 9 // 16
    gentle = os.getenv("WE_GENTLE") == "1"
    scene = Movie(width, samples)
    print(f'{width} x {height}  {fps} fps   {scene.r.ctx.info["GL_RENDERER"]}', flush=True)
    scene.r.planar = True
    n = round(end * fps) - round(start * fps)
    first = round(start * fps)
    args = FF + [
        "-f",
        "rawvideo",
        "-pixel_format",
        "yuv420p",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-filter_threads",
        "3",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast" if fast else "fast",
        "-crf",
        str(crf),
        "-threads",
        "4" if gentle else "8",
        "-g",
        str(2 * fps),
        "-x264-params",
        "colorprim=bt709:transfer=bt709:colormatrix=bt709:rc-lookahead=16",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(path),
    ]
    a = time.monotonic()
    count = 0
    with sp.Popen(args, stdin=sp.PIPE) as out:
        for i in range(n):
            b = ((i + first) / fps - ORIGIN) / SCALE
            samples = 1
            if shutter and double_sample(b) and 0.02 < b % 8 < 7.98:
                samples = (
                    4
                    if (
                        100.7 < b < 107.37
                        or 62.21 < b < 66.4
                        or 88.92 < b < 94.47
                        or 294.04 < b < 307.8
                        or 446.55 < b < 450.13
                    )
                    else 2
                )
            phase = 0.626 if 446.55 < b < 450.13 else 0.367 if samples > 2 else 0.226
            for k in range(samples):
                scene.r.subframe = (k, samples)
                t = b + phase * ((k + 0.5) / samples - 0.5) / (fps * SCALE)
                frame = scene.render(t)
            count += samples
            out.stdin.write(frame)
            if gentle:
                time.sleep(0.02)
            if i == 0 or i == n - 1 or (i + 1) % (fps * 4) == 0:
                print(
                    f"{i+1:5}/{n}   beat {b:7.2f}   {count:6} samples   {time.monotonic()-a:7.2f} s",
                    flush=True,
                )
        out.stdin.close()
        if out.wait():
            raise RuntimeError("H264 encoder failed")


def frame_aligned_music(track, out):
    """Rewrap LC stereo at 48 kHz without transcoding a single music packet."""

    def packets(raw):
        i = 0
        while i + 7 <= len(raw):
            header = raw[i : i + 7]
            n = ((header[3] & 3) << 11) | (header[4] << 3) | (header[5] >> 5)
            # AAC-LC, frequency index 3 and channel configuration 2.
            if (
                header[0] != 255
                or header[2] != 0x4C
                or (header[3] >> 6) != 2
                or n < 7
                or i + n > len(raw)
            ):
                return
            yield raw[i : i + n]
            i += n

    sample_rate = 48000
    block = 1024
    if track.suffix.lower() != ".m4a":
        return False
    try:
        data = sp.check_output(
            FF
            + [
                "-i",
                str(track),
                "-map",
                "0:a:0",
                "-c:a",
                "copy",
                "-t",
                str(MUSIC_END),
                "-f",
                "adts",
                "-",
            ],
            stderr=sp.PIPE,
        )
    except sp.CalledProcessError:
        return False
    music = list(packets(data))
    # These prints include one encoder priming packet. For other input
    # formats or a different encoder delay, trim and pad in PCM instead.
    n = MUSIC_FRAMES * sample_rate // (FPS * block)
    if len(music) != n + 1 or sum(map(len, music)) != len(data):
        return False
    tail = (FRAME_COUNT - MUSIC_FRAMES) * sample_rate // (FPS * block)
    blank = list(
        packets(
            sp.check_output(
                FF
                + [
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=48000:cl=stereo",
                    "-frames:a",
                    "3",
                    "-c:a",
                    "aac",
                    "-f",
                    "adts",
                    "-",
                ]
            )
        )
    )
    # Use a steady-state silent packet, not the encoder's priming packet.
    sp.run(
        FF
        + [
            "-itsoffset",
            str(-block / sample_rate),
            "-f",
            "aac",
            "-i",
            "pipe:0",
            "-bsf:a",
            "aac_adtstoasc",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ],
        input=data + blank[-1] * tail,
        check=True,
    )
    return True


def mux(path, dst, track, offset=0.0, dur=LENGTH, *, start=None):
    if not track:
        shutil.copyfile(path, dst)
        return
    start = offset if start is None else start
    if offset == start == 0 and abs(dur - LENGTH) < 1e-6:
        score = WORK / (dst.stem + "-score.m4a")
        if frame_aligned_music(track, score):
            sp.run(
                FF
                + [
                    "-i",
                    str(path),
                    "-i",
                    str(score),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(dst),
                ],
                check=True,
            )
            return
    # Work entirely on the film clock, even for a fragment in the silent coda.
    n = round(max(0.0, min(dur, MUSIC_END - start)) * 48000)
    total = round(dur * 48000)
    src = (
        ["-ss", str(offset), "-i", str(track)]
        if n
        else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    )
    filters = (
        f"aresample=48000,atrim=end_sample={max(n, 1)},asetpts=PTS-STARTPTS,"
        f"apad=whole_len={total},atrim=end_sample={total}"
    )
    sp.run(
        FF
        + [
            "-i",
            str(path),
            *src,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            "48000",
            "-af",
            filters,
            "-t",
            str(dur),
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
    )


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--msaa", type=int, default=4)
    parser.add_argument("--from-sec", type=float, default=0.0)
    parser.add_argument("--to-sec", type=float, default=LENGTH)
    parser.add_argument("--file", type=Path, default=WORK / "study.mp4")
    parser.add_argument("--crf", type=int, default=15)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--remux", action="store_true")
    a = parser.parse_args()
    if a.audio and not a.audio.is_file():
        parser.error("Local audio file unavailable")
    if not 0 <= a.from_sec < a.to_sec <= LENGTH:
        parser.error("Time range outside the score")
    if a.file.exists() and a.audio and a.file.resolve() == a.audio.resolve():
        parser.error("Output must differ from input")
    WORK.mkdir(exist_ok=True)
    dst = a.file.resolve()
    scratch = WORK / (dst.stem + "-silent.mp4")
    if not a.remux:
        render_picture(
            scratch,
            a.width,
            a.fps,
            a.msaa,
            a.from_sec,
            a.to_sec,
            a.crf,
            a.draft,
            not (a.draft or a.single),
        )
    mux(
        scratch,
        dst,
        a.audio,
        a.offset + round(a.from_sec * a.fps) / a.fps,
        round(a.to_sec * a.fps) / a.fps - round(a.from_sec * a.fps) / a.fps,
        start=round(a.from_sec * a.fps) / a.fps,
    )
    print("Done", dst.name, flush=True)


if __name__ == "__main__":
    run()
