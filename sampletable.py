"""Read sample boundaries from the non-fragmented AVC/AAC prints made by this project.

No decoder or ffprobe required. Ordinal numbers are zero based in decode order.
Closed IDRs are also presentation boundaries. Reject unsupported layouts.
"""

from pathlib import Path
from dataclasses import dataclass
from struct import unpack_from, iter_unpack
import hashlib


def uint(buf, pos, size=4):
    if pos < 0 or pos + size > len(buf):
        raise ValueError("truncated MP4 atom")
    return int.from_bytes(buf[pos : pos + size], "big")


def atoms(data):
    pos = 0
    while pos + 8 <= len(data):
        n, tag = unpack_from(">I4s", data, pos)
        hdr = 8
        if n == 1:
            n, hdr = uint(data, pos + 8, 8), 16
        if n == 0:
            n = len(data) - pos
        if n < hdr or pos + n > len(data):
            raise ValueError(f"invalid {tag} atom")
        yield tag, data[pos + hdr : pos + n]
        pos += n


def child(buf, tag):
    return next(v for t, v in atoms(buf) if t == tag)


def moov(path):
    end = path.stat().st_size
    with path.open("rb") as fd:
        while fd.tell() + 8 <= end:
            p = fd.tell()
            n, tag = unpack_from(">I4s", fd.read(8))
            if n == 1:
                n = int.from_bytes(fd.read(8), "big")
            if n == 0:
                n = end - p
            if p + n < fd.tell() or p + n > end:
                raise ValueError(f"invalid MP4 size {n}")
            if tag == b"moov":
                return fd.read(p + n - fd.tell())
            fd.seek(p + n)
    raise ValueError(f"no moov in {path}")


def unpack_table(fmt, atom):
    return list(iter_unpack(">" + fmt, atom[8:]))


@dataclass
class Samples:
    path: Path
    codec: bytes
    config: bytes
    timescale: int
    ticks: int
    keys: list
    sizes: tuple
    offsets: list
    first: int

    def __len__(self):
        return len(self.sizes)

    def packets(self, start=0, stop=None):
        with self.path.open("rb", buffering=1024 * 1024) as fp:
            for i in range(start, len(self) if stop is None else stop):
                fp.seek(self.offsets[i])
                data = fp.read(self.sizes[i])
                if len(data) != self.sizes[i]:
                    raise ValueError(f"truncated packet {self.path.name} #{i}")
                yield data

    def digest(self, start=0, stop=None):
        result = hashlib.sha256()
        for packet in self.packets(start, stop):
            result.update(len(packet).to_bytes(4, "big"))
            result.update(packet)
        return result.hexdigest()


class MissingTrack(ValueError):
    """The print has no track of the requested type."""


def track(file, channel=b"vide"):
    path = Path(file)
    for tag, tr in atoms(moov(path)):
        if tag != b"trak":
            continue
        mdia = child(tr, b"mdia")
        if child(mdia, b"hdlr")[8:12] == channel:
            break
    else:
        raise MissingTrack(f"{path.name}: no {channel} track")
    hdr = child(mdia, b"mdhd")
    scale = uint(hdr, 20 if hdr[0] else 12)
    st = dict(atoms(child(child(mdia, b"minf"), b"stbl")))
    desc = st[b"stsd"]
    codec = desc[12:16]
    config = child(desc[94:], b"avcC") if codec == b"avc1" else b""
    sizes = st[b"stsz"]
    default, count = unpack_from(">II", sizes, 4)
    lengths = (default,) * count if default else unpack_from(f">{count}I", sizes, 12)
    keyframes = [v[0] - 1 for v in unpack_table("I", st[b"stss"])] if b"stss" in st else [0]
    stts = unpack_table("II", st[b"stts"])
    total, step = stts[0]
    if channel == b"vide":
        if total != count or len(stts) != 1 or step * 60 != scale or codec != b"avc1":
            raise ValueError(
                f"{path.name}: requires 60 fps CFR AVC, got {codec}, {scale}, {stts[:5]}"
            )
        delays = []
        if b"ctts" in st:
            for n, t in unpack_table("II", st[b"ctts"]):
                if t % step:
                    raise ValueError("sub-frame CTS")
                delays.extend([t // step] * n)
        if not delays:
            delays = [0] * count
        pts = [i + d - delays[0] for i, d in enumerate(delays)]
        if sorted(pts) != list(range(count)) or any(pts[k] != k for k in keyframes):
            raise ValueError(f"{path.name}: missing or misplaced frame")
    if channel == b"soun" and (scale != 48000 or step != 1024 or codec != b"mp4a"):
        raise ValueError("expected 48 kHz AAC")
    if b"stco" in st:
        chunks = unpack_table("I", st[b"stco"])
    else:
        chunks = unpack_table("Q", st[b"co64"])
    runs = dict((i, num) for i, num, _ in unpack_table("III", st[b"stsc"]))
    offsets, num = [], 0
    for i, (offset,) in enumerate(chunks, 1):
        num = runs.get(i, num)
        for _ in range(num):
            offset0 = offset
            offset += lengths[len(offsets)]
            offsets.append(offset0)
    if len(offsets) != count:
        raise ValueError("sample table does not cover the track")
    first = 0
    if b"edts" in dict(atoms(tr)):
        edit = child(child(tr, b"edts"), b"elst")
        if uint(edit, 4) != 1:
            raise ValueError("expected one edit-list entry")
        first = uint(edit, 16, 8) if edit[0] else uint(edit, 12)
    if channel == b"vide" and first != delays[0] * step:
        raise ValueError(f"presentation origin {first}, expected {delays[0]*step}")
    return Samples(path, codec, config, scale, step, keyframes, lengths, offsets, first)
