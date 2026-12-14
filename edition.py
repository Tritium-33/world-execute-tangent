"""Build the viewing copy, short reels, poster and contact sheets from the UHD master."""

from pathlib import Path
import argparse
from subprocess import run, check_output
from PIL import Image
from imageio_ffmpeg import get_ffmpeg_exe
from lock import STRIKES
from score import FPS, DURATION

HERE = Path(__file__).resolve().parent
FF = [
    get_ffmpeg_exe(),
    "-hide_banner",
    "-loglevel",
    "error",
    "-nostdin",
    "-y",
    "-xerror",
    "-threads",
    "4",
    "-filter_threads",
    "3",
]
TITLE_FRAME = 1009


def uhd(src, folder):
    """Engrave the same bitmap alphabet at exactly two times the HD pixel pitch."""
    out = (folder / "WE-08-4K.mp4").resolve()
    if out == src.resolve():
        raise ValueError("The captioned print needs a separate clean source")
    tmp = out.with_suffix(".partial.mp4")
    print("UHD / English optical captions", flush=True)
    run(
        FF
        + [
            "-stats",
            "-stats_period",
            "20",
            "-i",
            str(src.resolve()),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            "ass=optical.ass",
            "-c:v",
            "libx264",
            "-threads",
            "10",
            "-crf",
            "14",
            "-preset",
            "fast",
            "-g",
            "120",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-x264-params",
            "colorprim=bt709:transfer=bt709:colormatrix=bt709:rc-lookahead=20",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        cwd=HERE,
        check=True,
    )
    tmp.replace(out)


def hd_pair(src, folder):
    """Scale once, then burn English bitmap type into just one of the two outputs."""
    target = (folder / "WE-08.mp4").resolve()
    clean = (folder / "WE-08-clean.mp4").resolve()
    if src.resolve() in (target, clean):
        raise ValueError("Use the original master, not one of the output files")
    graph = (
        "[0:v]scale=1920:1080:flags=lanczos+accurate_rnd:in_color_matrix=bt709"
        ":out_color_matrix=bt709,format=yuv420p,split=2[clean][sub];"
        "[sub]ass=optical.ass[screen]"
    )

    def edition(label, out):
        return [
            "-map",
            label,
            "-map",
            "0:a:0?",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-crf",
            "14",
            "-preset",
            "fast",
            "-g",
            "120",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-x264-params",
            "colorprim=bt709:transfer=bt709:colormatrix=bt709:rc-lookahead=20",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ]

    print("HD with pixel text + HD clean", flush=True)
    run(
        FF
        + [
            "-stats",
            "-stats_period",
            "20",
            "-filter_complex_threads",
            "3",
            "-i",
            str(src.resolve()),
            "-filter_complex",
            graph,
            *edition("[screen]", target),
            *edition("[clean]", clean),
        ],
        check=True,
        cwd=HERE,
    )


def portable(src, folder):
    """Compact clone-and-play master. Keep the same audio packets and timeline."""
    out = folder / "WE-08-preview.mp4"
    if src.resolve() == out.resolve():
        raise ValueError("Preview would overwrite its source")
    print("1280 x 720", out.name, flush=True)
    run(
        FF
        + [
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            "scale=1280:720:flags=lanczos+accurate_rnd:in_color_matrix=bt709:out_color_matrix=bt709,format=yuv420p",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-crf",
            "18",
            "-preset",
            "slow",
            "-maxrate",
            "2950k",
            "-bufsize",
            "5900k",
            "-g",
            "120",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )


def copy_hd(src, dst, trim=None, *, captions=False):
    seek, duration, audio = [], [], ["-c:a", "copy"]
    if trim is not None:
        start, end = (round(t * FPS) for t in trim)
        seek = ["-ss", f"{start / FPS:.9f}"]
        duration = ["-t", f"{(end-start) / FPS:.9f}"]
        audio = ["-c:a", "aac", "-b:a", "256k"]
    scale = (
        "scale=1920:1080:flags=lanczos+accurate_rnd:in_color_matrix=bt709"
        ":out_color_matrix=bt709,format=yuv420p"
    )
    if captions:
        t = start / FPS if trim else 0.0
        scale += f",setpts=PTS+{t}/TB,ass=optical.ass,setpts=PTS-STARTPTS"
    print("1920 x 1080", dst.name, flush=True)
    run(
        FF
        + [
            *seek,
            "-i",
            str(src),
            *duration,
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            scale,
            "-c:v",
            "libx264",
            "-threads",
            "8",
            "-crf",
            "14" if trim is not None else "15",
            "-preset",
            "fast",
            "-g",
            "120",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-x264-params",
            "colorprim=bt709:transfer=bt709:colormatrix=bt709:rc-lookahead=20",
            *audio,
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
    )


def stills(src, folder):
    jpeg = ["-frames:v", "1", "-an", "-pix_fmt", "yuvj444p", "-q:v", "1"]
    conversion = ":flags=lanczos+accurate_rnd:in_color_matrix=bt709:out_color_matrix=bt601:out_range=full,format=yuvj444p"
    print("Opening image", flush=True)
    run(
        FF
        + [
            "-ss",
            "16",
            "-i",
            str(src),
            "-vf",
            f"select=eq(n\\,{TITLE_FRAME-16*FPS}),scale=1920:1080" + conversion,
            *jpeg,
            str(folder / "WE-08.jpg"),
        ],
        check=True,
    )
    # An opening and a seal, sampled from two different scales of the machine.
    for tag, beat in (("e", 111.19), ("seal", 350.223), ("cosmos", 460.65)):
        second, index = divmod(round((0.166 + beat * 60 / 130) * FPS), FPS)
        frame = folder / f"WE-08-{tag}.png"
        flt = (
            f"select=eq(n\\,{index}),scale=iw:ih:flags=lanczos+accurate_rnd"
            ":in_color_matrix=bt709:out_range=full,format=rgb24"
        )
        run(
            FF
            + [
                "-ss",
                str(second),
                "-i",
                str(src),
                "-vf",
                flt,
                "-frames:v",
                "1",
                "-threads",
                "4",
                "-an",
                str(frame),
            ],
            check=True,
        )
        with Image.open(frame) as image:
            image.resize((1120, 630), Image.Resampling.LANCZOS).save(
                frame.with_suffix(".jpg"), quality=97, subsampling=0
            )
    # All twelve cells are extracted from real frames in the delivered film.
    zero = 147
    index = [round(t * FPS) - zero * FPS for t in STRIKES]
    terms = "+".join(f"eq(n\\,{i})" for i in index)
    vf = (
        "select="
        + terms
        + ",scale=944:531"
        + conversion
        + ",pad=960:540:8:4:color=0x08090a,tile=4x3"
    )
    print("Twelve exposures", index, flush=True)
    run(
        FF + ["-ss", str(zero), "-i", str(src), "-vf", vf, *jpeg, str(folder / "WE-08-XII.jpg")],
        check=True,
    )


def story(src, folder):
    # Each row follows one idea in the film. Use its actual encoded frames, without labels.
    beats = [
        14.36,
        21.84,
        28.6,
        58.4,
        139.8,
        241.34,
        247.28,
        252.548,
        268.815,
        284.6,
        390.11,
        395.88,
    ]
    contact(src, folder, beats, "trace")


def motif(src, folder):
    # The same twelve moments are indexed in the viewing room.
    beats = [
        69.96,
        74.81,
        76.68,
        79.91,
        81.55,
        82.39,
        85.19,
        91.59,
        98.77,
        104.78,
        108.19,
        111.19,
    ]
    contact(src, folder, beats, "motif")


def contact(src, folder, beats, name):
    size = (1024, 576)
    pad = 10
    width, height = size
    plate = Image.new("RGB", ((width + pad) * 3 + pad, (height + pad) * 4 + pad), "#070809")
    for i, b in enumerate(beats):
        f = round((0.166 + b * 60 / 130) * FPS)
        print(name, i + 1, f, flush=True)
        seek, local = divmod(f, FPS)
        flt = (
            f"select=eq(n\\,{local}),scale={width}:{height}"
            ":flags=lanczos+accurate_rnd:in_color_matrix=bt709:out_range=full,format=rgb24"
        )
        rgb = check_output(
            FF
            + [
                "-ss",
                str(seek),
                "-i",
                str(src),
                "-an",
                "-vf",
                flt,
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        )
        cell = Image.frombytes("RGB", size, rgb)
        plate.paste(cell, (pad + (i % 3) * (width + pad), pad + (i // 3) * (height + pad)))
    plate.save(folder / f"WE-08-{name}.jpg", quality=97, subsampling=0)


CUTS = (
    ("title", (12.93, 21.45)),
    ("e", (44.45, 54.25)),
    ("aperture", (133.05, 170.02)),
    ("Z", (146.91, 167.67)),
    ("math", (29.61, 59.27)),
    ("role", (73.9, 132.90)),
    ("infinity", (200.0, DURATION)),
)


def reels(src, folder):
    for name, trim in CUTS:
        out = folder / f"WE-08-{name}.mp4"
        if out.resolve() == src.resolve():
            raise ValueError("Output would replace the source")
        tmp = out.with_suffix(".partial.mp4")
        copy_hd(src, tmp, trim, captions=(name == "infinity"))
        tmp.replace(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=HERE / "work" / "legacy" / "WE-08-4K-clean.mp4")
    ap.add_argument(
        "--only",
        choices=[
            "uhd",
            "hd",
            "preview",
            "images",
            "trace",
            "motif",
            "story",
            "sheets",
            "reels",
            "all",
        ],
        default="all",
    )
    ap.add_argument("--folder", type=Path, default=HERE / "work" / "legacy")
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    if not args.source.is_file():
        ap.error("Render the 60 fps master first")
    if args.only in ("uhd", "all"):
        uhd(args.source, args.folder)
    if args.only in ("preview", "all"):
        portable(args.source, args.folder)
    if args.only in ("hd", "all"):
        hd_pair(args.source, args.folder)
    if args.only in ("images", "sheets", "all"):
        stills(args.source, args.folder)
    if args.only in ("trace", "sheets", "all"):
        story(args.source, args.folder)
    if args.only in ("motif", "sheets", "all"):
        motif(args.source, args.folder)
    if args.only in ("story", "sheets", "all"):
        contact(
            args.source,
            args.folder,
            [
                21.84,
                35.713,
                58.4,
                74.88,
                81.22,
                111.18,
                116.24,
                189.53,
                247.36,
                281.43,
                350.223,
                460.65,
            ],
            "story",
        )
    if args.only in ("reels", "all"):
        reels(args.source, args.folder)
    print("Done", flush=True)
