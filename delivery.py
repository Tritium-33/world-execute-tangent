"""Local checks for the rendered edition. No package includes a recording."""

from pathlib import Path
import argparse
import re
import subprocess as sp
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from imageio_ffmpeg import get_ffmpeg_exe
from edition import CUTS, FPS, HERE
from score import FRAME_COUNT

FF = [
    get_ffmpeg_exe(),
    "-hide_banner",
    "-nostdin",
    "-xerror",
    "-threads",
    "4",
    "-filter_threads",
    "2",
]
IMAGES = {
    "WE-08": (1920, 1080),
    "WE-08-XII": (3840, 1620),
    "WE-08-story": (3112, 2354),
    "WE-08-motif": (3112, 2354),
    "WE-08-trace": (3112, 2354),
    "WE-08-parallax": (3078, 864),
    "WE-08-e": (1120, 630),
    "WE-08-seal": (1120, 630),
    "WE-08-cosmos": (1120, 630),
}


def check_files():
    for stem, size in IMAGES.items():
        with Image.open(HERE / (stem + ".jpg")) as frame:
            assert frame.size == size, (stem, frame.size)
            frame.verify()
    for name in ("e", "seal", "cosmos"):
        with Image.open(HERE / f"WE-08-{name}.png") as frame:
            assert frame.size == (3840, 2160)
            frame.verify()
    player = (HERE / "审片.html").read_text(encoding="utf8")
    targets = re.findall(r"""["']([^"']+\.(?:jpg|mp4|js|png))["']""", player)
    for doc in ("README.md", "分镜.md"):
        targets.extend(re.findall(r"\]\(([^()]+)\)", (HERE / doc).read_text(encoding="utf8")))
    local = sorted({f for f in targets if "://" not in f})
    for item in local:
        assert (HERE / item).is_file(), item
    print("Checked", len(local), "local links and all still dimensions")


def stream(path, width, frames, sound=True):
    short = frames < FRAME_COUNT
    # Decode every excerpt. Check the payloads without decoding the full films again.
    mode = (
        ["-vf", "scale=64:36:flags=area", "-fps_mode", "passthrough", "-f", "null", "-"]
        if short
        else ["-c", "copy", "-f", "streamhash", "-hash", "SHA256", "pipe:1"]
    )
    p = sp.run(
        FF
        + [
            "-nostats",
            "-progress",
            "pipe:2",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            *mode,
        ],
        capture_output=True,
        check=True,
    )
    log = p.stderr.decode("utf8", "replace")
    src = log.split("Stream mapping:", 1)[0]
    assert f"{width}x{width*9//16}" in src and "60 fps" in src and "bt709" in src, src
    assert "Video: h264" in src and ("Audio: aac" in src) == sound, src
    assert re.search(r"(?im)^\s*(artist|album_artist|performer)\s*:", src) is None, src
    count = int(re.findall(r"(?m)^frame=\s*(\d+)", log)[-1])
    assert count == frames, (path, count, frames)
    print(path.name, width, count, "frames", flush=True)
    if not short:
        hashes = p.stdout.decode("ascii").splitlines()
        return next(line for line in hashes if ",a," in line)


def review():
    check_files()
    master = stream(HERE / "WE-08-4K.mp4", 3840, FRAME_COUNT)
    for name in ("WE-08-clean.mp4", "WE-08.mp4"):
        assert stream(HERE / name, 1920, FRAME_COUNT) == master, "soundtracks differ"
    print("Identical audio packets in the three films")
    for name, (a, b) in CUTS:
        stream(HERE / f"WE-08-{name}.mp4", 1920, round(b * FPS) - round(a * FPS))
    stream(HERE / "WE-08-parallax.mp4", 1920, 301, False)
    stream(HERE / "WE-08-order.mp4", 1920, 480, False)
    assert stream(HERE / "WE-08-preview.mp4", 1280, FRAME_COUNT) == master, "preview audio"


def pack():
    # Only include project source, data we computed, notes and generated guide images.
    suffixes = {".py", ".js", ".ass", ".html", ".md", ".glsl", ".npz", ".txt"}
    names = sorted(
        f
        for f in HERE.iterdir()
        if f.is_file() and (f.suffix in suffixes or f.stem in IMAGES and f.suffix == ".jpg")
    )
    output = HERE / "WE-08-source.zip"
    temp = output.with_suffix(".part.zip")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=8) as archive:
        for f in names:
            archive.write(f, f.name)
    with ZipFile(temp) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {x.name for x in names}
        for f in names:
            blob = archive.read(f.name)
            assert f.read_bytes() == blob
            if f.suffix == ".py":
                compile(blob, f.name, "exec")
    temp.replace(output)
    print(output.name, len(names), "files", output.stat().st_size, "bytes, all CRCs passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--pack-only", action="store_true")
    args = parser.parse_args()
    if not args.pack_only:
        review()
    if args.pack or args.pack_only:
        pack()
