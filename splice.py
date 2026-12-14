"""Packet-preserving joins for the 60p prints. Work in integer song frames."""

import os
from hashlib import sha256
import subprocess as sp

from export import FF, ROOT, WORK
from score import FPS, FRAME_COUNT
from leader import LEADER, card
from sampletable import track

EDITS = WORK / "edits"
# Suffix, width, engraved type
FORMATS = {
    "master": ("-4K-clean", 3840, False),
    "uhd": ("-4K", 3840, True),
    "clean": ("-clean", 1920, False),
    "hd": ("", 1920, True),
    "preview": ("-preview", 1280, False),
}
HEADER = [*FF, "-xerror", "-filter_threads", "3", "-threads", "4"]


def file_id(path):
    stat = path.stat()
    return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def token(*data):
    return sha256(repr(data).encode("utf8")).hexdigest()[:16]


def ensure(path, frames):
    v = track(path)
    if len(v) != frames:
        raise ValueError(f"{path.name}: expected {frames} frames, got {len(v)}")
    return path


def write_picture(dst, frames, args):
    if dst.exists():
        return ensure(dst, frames)
    partial = dst.with_suffix(".partial.mp4")
    sp.run([*HEADER, *args, "-an", "-movflags", "+faststart", str(partial)], check=True, cwd=ROOT)
    ensure(partial, frames).replace(dst)
    return dst


def extract(source, start, end, name):
    """Copy a half-open range bounded by closed GOPs. No B frames cross an edit."""
    dst = EDITS / f"{name}-{start}-{end}-{token(file_id(source))}.mp4"
    return write_picture(
        dst,
        end - start,
        [
            "-ss",
            f"{start/FPS:.9f}",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-frames:v",
            str(end - start),
            "-c:v",
            "copy",
        ],
    )


def join(parts, dst, sound=None):
    """Keep avcC out of the packets. Explicit duration avoids rounding each reel to ms."""
    manifest = EDITS / (dst.stem + ".ffconcat")
    seq = []
    count = 0
    first = None
    for part in parts:
        v = track(part)
        if first is None:
            first = v
        if (v.first, v.config) != (first.first, first.config):
            raise ValueError(f"AVC config mismatch between {first.path.name} and {part.name}")
        if part.parent != EDITS or "'" in part.name:
            raise ValueError("reels must live beside the playlist")
        seq.append(f"file '{part.name}'\nduration {len(v)/FPS:.9f}\n")
        count += len(v)
    manifest.write_text("".join(seq), encoding="utf8")
    temp = dst.with_suffix(".partial.mp4")
    args = (
        ["-i", str(sound), "-map", "0:v:0", "-map", "1:a:0"] if sound else ["-map", "0:v:0", "-an"]
    )
    sp.run(
        [
            *HEADER,
            "-f",
            "concat",
            "-auto_convert",
            "0",
            "-safe",
            "1",
            "-i",
            str(manifest),
            *args,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(temp),
        ],
        check=True,
    )
    ensure(temp, count)
    if sound:
        check_sound(temp, count)
    temp.replace(dst)
    return dst


def h264(width):
    preview = width == 1280
    rate = (
        [
            "-maxrate",
            "2950k",
            "-bufsize",
            "5900k",
            "-x264-params",
            "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        ]
        if preview
        else ["-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:rc-lookahead=20"]
    )
    return [
        "-c:v",
        "libx264",
        "-threads",
        "4" if os.getenv("WE_GENTLE") == "1" else str({3840: 10, 1920: 5, 1280: 6}[width]),
        "-crf",
        "18" if preview else "14",
        "-preset",
        "slow" if preview else "fast",
        *rate,
        "-g",
        "120",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ]


def opening(width):
    tag = token(file_id(ROOT / "leader.py"), h264(width), LEADER)
    out = EDITS / f"leader-{width}-{tag}.mp4"
    if out.exists():
        return ensure(out, LEADER)
    frame = out.with_suffix(".png")
    from PIL import Image

    card().resize((width, width * 9 // 16), Image.Resampling.LANCZOS).save(frame)
    return write_picture(
        out,
        LEADER,
        [
            "-framerate",
            "60",
            "-i",
            str(frame),
            "-vf",
            f"scale=iw:ih:out_color_matrix=bt709:out_range=tv,format=yuv420p,"
            f"loop=loop={LEADER-1}:size=1:start=0,setpts=N/(60*TB),"
            f"fade=in:s=0:n=14,fade=out:s={LEADER-22}:n=19",
            "-frames:v",
            str(LEADER),
            *h264(width),
        ],
    )


def develop(reel, origin, start, end, kind):
    """Scale once from clean UHD. Restore absolute song PTS for libass only."""
    _, width, letters = FORMATS[kind]
    if kind == "master":
        if origin != start:
            raise ValueError("master must start on the first frame of a source patch")
        return ensure(reel, end - start)
    filters = []
    if width != 3840:
        filters.append(
            f"scale={width}:{width*9//16}:flags=lanczos+accurate_rnd:"
            "in_color_matrix=bt709:out_color_matrix=bt709,format=yuv420p"
        )
    if letters:
        filters.extend(
            (f"setpts=PTS-STARTPTS+{start}/(60*TB)", "ass=optical.ass", "setpts=PTS-STARTPTS")
        )
    # The frame clock is exact at a 15360-Hz timebase. Round to the nearest tick.
    args = [
        "-ss",
        f"{(start-origin)/FPS:.9f}",
        "-i",
        str(reel),
        "-map",
        "0:v:0",
        "-frames:v",
        str(end - start),
        "-vf",
        ",".join(filters),
        *h264(width),
    ]
    stamp = token(file_id(reel), args, file_id(ROOT / "optical.ass") if letters else "")
    out = EDITS / f"print-{kind}-{start}-{end}-{stamp}.mp4"
    print(f"  {kind}  [{start}, {end})", flush=True)
    return write_picture(out, end - start, args)


def check_sound(file, frames):
    snd = track(file, b"soun")
    if snd.first != 1024 or (len(snd) - 1) * 1024 * FPS != frames * 48000:
        raise ValueError(
            f"AAC clock mismatch: {len(snd)} packets, starts {snd.first}, {frames} frames"
        )
    return snd


def sound_with_leader(source, existing):
    """Prepend 250 silent AAC frames. Keep the original priming packet next to the music."""
    snd = check_sound(source, FRAME_COUNT + existing)
    if existing == LEADER:
        return source
    if existing != 0 or LEADER * 48000 % (FPS * 1024):
        raise ValueError("leader must align with complete AAC-LC packets")
    extra = LEADER * 48000 // (FPS * 1024)
    out = EDITS / f"sound-{token(file_id(source),LEADER)}.m4a"
    if out.exists():
        check_sound(out, FRAME_COUNT + LEADER)
        return out
    adts = sp.check_output(
        [*FF, "-i", str(source), "-map", "0:a:0", "-c:a", "copy", "-f", "adts", "-"]
    )
    silence = sp.check_output(
        [
            *FF,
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
    packets = []
    i = 0
    while i < len(silence):
        n = (int.from_bytes(silence[i + 3 : i + 6], "big") >> 5) & 8191
        if n < 7 or i + n > len(silence):
            raise ValueError("bad silence packet")
        packets.append(silence[i : i + n])
        i += n
    temp = out.with_suffix(".partial.m4a")
    sp.run(
        [
            *FF,
            "-itsoffset",
            str(-1024 / 48000),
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
            str(temp),
        ],
        input=packets[-1] * extra + adts,
        check=True,
    )
    new = check_sound(temp, FRAME_COUNT + LEADER)
    if new.digest(extra) != snd.digest():
        raise ValueError("music changed when adding the leader")
    temp.replace(out)
    return out
