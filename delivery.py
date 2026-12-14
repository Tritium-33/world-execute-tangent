"""Check the local WE-11 prints and assemble two explicit, self-contained file lists.

The source archive contains no audio or video. The portable edition adds the
preview with sound and the two silent inspection films used by the player.
"""

from pathlib import Path
import argparse
from hashlib import file_digest
import re
import subprocess as sp
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from PIL import Image
from imageio_ffmpeg import get_ffmpeg_exe
from score import FRAME_COUNT
from leader import LEADER

HERE = Path(__file__).resolve().parent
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
TOTAL = FRAME_COUNT + LEADER
FILMS = {
    "WE-11-4K-clean.mp4": 3840,
    "WE-11-4K.mp4": 3840,
    "WE-11-clean.mp4": 1920,
    "WE-11.mp4": 1920,
    "WE-11-preview.mp4": 1280,
}
CLIPS = {"WE-08-parallax.mp4": 301, "WE-08-order.mp4": 480}
IMAGES = {
    "WE-11-cover.jpg": (1920, 1080),
    "WE-11-cover-4x3.jpg": (2880, 2160),
    "WE-11-cover.png": (3840, 2160),
    "WE-11-XII.jpg": (3840, 1620),
    **{f"WE-11-{name}.jpg": (3112, 2354) for name in ("changes", "story", "trace", "optics")},
    "WE-08-motif.jpg": (3112, 2354),
    "WE-08-parallax.jpg": (3078, 864),
    **{f"WE-08-{name}.jpg": (1120, 630) for name in ("e", "seal", "cosmos")},
    **{f"WE-08-{name}.png": (3840, 2160) for name in ("e", "seal", "cosmos")},
}
# No globbing. Only these named, top-level project assets may enter either zip.
SOURCES = """
.gitattributes .gitignore README.md 分镜.md 审片.html 视频简介.txt requirements.txt
booth.js decoder.js gesture.js caption-data.js network-data.js probe.js verify_probe.js
circuit.npz gesture.npz purr.npz optical.ass light.glsl
absence.py anatomy.py birth.py calculus.py cathedral.py check.py choice.py chronos.py
compute.py construct.py cover.py delight.py delivery.py duet.py dynamics.py echo.py
edition.py emissions.py export.py gnomon.py imprint.py kepler.py leader.py ledger.py
limit.py lock.py master.py memory.py meridian.py motion.py movie.py organ.py orrery.py
pack_data.py parallax.py plates.py portico.py proofs.py recut.py relief.py sampletable.py
score.py spectrum.py splice.py stage.py studio.py syntax.py thought.py timepath.py
titles.py train.py typography.py verify_js.py
cave.py operators.py caustic.py experiment.py trials.npz 实验.md
verify_trials.py verify_orbit.py verify_scene.py verify_fall.py
umbra.py poster.py ASTRA.md
""".split()
SOURCE = sorted([*SOURCES, *IMAGES])
PORTABLE = sorted([*SOURCE, "WE-11-preview.mp4", *CLIPS])
BUNDLES = {"WE-11-source.zip": SOURCE, "WE-11-portable.zip": PORTABLE}


def safe(name):
    p = HERE / name
    if p.name != name or not p.is_file() or p.resolve() != p or p.is_symlink():
        raise ValueError(f"Missing or indirect project asset: {name}")
    return p


def check_files():
    assert len(PORTABLE) == len(set(PORTABLE))
    for name in PORTABLE:
        safe(name)
    for name, size in IMAGES.items():
        with Image.open(safe(name)) as frame:
            assert frame.size == size, (name, frame.size, size)
            frame.verify()
    player = (HERE / "审片.html").read_text(encoding="utf8")
    targets = re.findall(r"""["']([\w.-]+\.(?:jpg|mp4|js|png))["']""", player)
    for doc in ("README.md", "分镜.md", "ASTRA.md"):
        targets.extend(re.findall(r"\]\(([^()]+)\)", (HERE / doc).read_text(encoding="utf8")))
    local = sorted({f for f in targets if "://" not in f})
    for name in local:
        assert name in PORTABLE or name in FILMS, name
        if name not in FILMS:
            safe(name)
    print("Checked", len(local), "local links and", len(IMAGES), "stills")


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
    audio = {stream(safe(name), width, TOTAL) for name, width in FILMS.items()}
    assert len(audio) == 1, "soundtracks differ"
    print("All five films have identical AAC packets")
    for name, count in CLIPS.items():
        stream(safe(name), 1920, count, False)


def pack(name, names):
    output = HERE / name
    temp = output.with_suffix(".part.zip")
    with ZipFile(temp, "w") as archive:
        for item in names:
            f = safe(item)
            mode = ZIP_STORED if f.suffix in {".mp4", ".jpg", ".png", ".npz"} else ZIP_DEFLATED
            archive.write(f, item, compress_type=mode)
    with ZipFile(temp) as archive:
        if archive.namelist() != names or archive.testzip() is not None:
            raise ValueError("archive file list or CRC mismatch")
        for item in names:
            f = safe(item)
            with archive.open(item) as a, f.open("rb") as b:
                if file_digest(a, "sha256").digest() != file_digest(b, "sha256").digest():
                    raise ValueError(f"packed file differs: {item}")
            if f.suffix == ".py":
                compile(archive.read(item), item, "exec")
    temp.replace(output)
    print(name, len(names), "files", output.stat().st_size, "bytes, all CRCs and SHA-256 passed")


def checksums():
    lines = []
    for name in sorted([*FILMS, *BUNDLES, *CLIPS, *(x for x in IMAGES if x.startswith("WE-11-"))]):
        with safe(name).open("rb") as fp:
            lines.append(f"{file_digest(fp,'sha256').hexdigest()}  {name}\n")
    path = HERE / "WE-11-SHA256SUMS.txt"
    path.write_text("".join(lines), encoding="ascii", newline="\n")
    print(path.name, len(lines), "items")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--pack", action="store_true", help="review all prints and create both archives"
    )
    group.add_argument(
        "--pack-only", action="store_true", help="package without the optional HD/UHD files"
    )
    group.add_argument(
        "--source-only", action="store_true", help="create only the source bundle, no films needed"
    )
    args = parser.parse_args()
    if args.source_only:
        pack("WE-11-source.zip", SOURCE)
    else:
        if args.pack_only:
            check_files()
        else:
            review()
        if args.pack or args.pack_only:
            for name, names in BUNDLES.items():
                pack(name, names)
        if args.pack:
            checksums()
