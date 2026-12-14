"""Replace only the requested shots. All edit decisions use the original song clock.

Use --only plan before rendering. --fresh builds without a previous print.
The common UHD patches are rendered once and reused by all five outputs.
"""

import argparse
from dataclasses import dataclass
import json
import re
import math
from pathlib import Path

from export import ROOT, render_picture
from sampletable import MissingTrack
from score import FPS, FRAME_COUNT
from leader import LEADER
from splice import (
    EDITS,
    FORMATS,
    track,
    ensure,
    file_id,
    token,
    extract,
    join,
    opening,
    develop,
    sound_with_leader,
    check_sound,
)

# Exact beats with a one-frame allowance for temporal multisampling.
SHOTS = {
    "gate": (146, 154.44),
    "cave": (160, 184),
    "veto": (282, 288),
    "recall": (304, 320),
    "operators": (320, 344),
    "pull": (398.03, 445),
    "fall": (444.97, 462),
}
# Keep the original edit names callable for projects that saved a WE-09 command.
SHOTS.update(shadow=SHOTS["cave"], shells=SHOTS["operators"])


def bounds(a, z):
    return max(0, math.floor((0.166 + a * 60 / 130) * FPS) - 1), min(
        FRAME_COUNT, math.ceil((0.166 + z * 60 / 130) * FPS) + 1
    )


def filename(prefix, kind):
    return ROOT / (prefix + FORMATS[kind][0] + ".mp4")


@dataclass
class Shot:
    name: str
    cuts: dict

    @property
    def start(self):
        return self.cuts["master"][0]

    @property
    def end(self):
        return self.cuts["master"][1]


def inputs(prefix, required=FORMATS):
    # Keep the common edit list stable if just the output selection changes.
    # With a portable package the only source needed is the preview.
    files = {
        kind: track(filename(prefix, kind)) for kind in FORMATS if filename(prefix, kind).is_file()
    }
    missing = [filename(prefix, k).name for k in required if k not in files]
    if missing:
        raise FileNotFoundError(
            "Missing baseline: "
            + ", ".join(missing)
            + ". Use --formats preview for a portable copy, or --fresh without a baseline."
        )
    lead = len(next(iter(files.values()))) - FRAME_COUNT
    if lead not in (0, LEADER):
        raise ValueError("unrecognized master length")
    for f in files.values():
        if len(f) != lead + FRAME_COUNT or lead not in f.keys:
            raise ValueError(f"clock differs in {f.path.name}")
    return files, lead


def before(keys, x):
    return max(k for k in keys if k <= x)


def after(keys, x):
    return min(k for k in keys if k >= x)


def plan(files, lead, requested):
    if not files:
        # Independent reels at chapter and shot boundaries for a cold build.
        marks = {0, FRAME_COUNT}
        marks.update(bounds(x, x)[0] + 1 for x in range(32, 449, 32))
        marks.update(bounds(x, x)[0] + 1 for pair in SHOTS.values() for x in pair)
        # Beat offsets can fall beyond the final sample or less than one
        # frame apart. Don't schedule a phantom reel after the silent tail.
        keys = [0]
        for frame in sorted(marks):
            if keys[-1] + 1 < frame < FRAME_COUNT - 1:
                keys.append(frame)
        keys.append(FRAME_COUNT)
        return [
            Shot(f"new-{j:02}", dict.fromkeys(FORMATS, (a, z)))
            for j, (a, z) in enumerate(zip(keys, keys[1:]))
        ]
    keys = {k: [n - lead for n in f.keys if n >= lead] + [FRAME_COUNT] for k, f in files.items()}
    result = []
    for name, (a, z) in sorted(requested.items(), key=lambda item: item[1]):
        cuts = {k: (before(g, a), after(g, z)) for k, g in keys.items()}
        # Clean master spans the union; derivative prints retain their own IDRs.
        first, last = min(x for x, y in cuts.values()), max(y for x, y in cuts.values())
        if "master" in keys:
            first, last = before(keys["master"], first), after(keys["master"], last)
        cuts["master"] = (first, last)
        if result and result[-1].end > cuts["master"][0]:
            prev = result.pop()
            name = prev.name + "-" + name
            cuts = {
                k: (min(prev.cuts[k][0], x), max(prev.cuts[k][1], y)) for k, (x, y) in cuts.items()
            }
        result.append(Shot(name, cuts))
    return result


def render_ranges(shots):
    # The two parts of the instrumental remain independently replaceable
    # even when their source GOPs meet in the same shot.
    boundary = bounds(320, 320)[0] + 1
    for shot in shots:
        stops = [shot.start]
        if shot.start + 30 < boundary < shot.end - 30:
            stops.append(boundary)
        stops.append(shot.end)
        yield shot, list(zip(stops, stops[1:]))


def picture(a, z):
    return EDITS / f"camera-11-{a}-{z}.mp4"


def render(a, z, force):
    path = picture(a, z)
    if not force and path.exists():
        ensure(path, z - a)
        print("Cached", path.name, flush=True)
        return
    temp = path.with_suffix(".partial.mp4")
    render_picture(temp, 3840, FPS, 4, a / FPS, z / FPS, 14)
    ensure(temp, z - a).replace(path)


def master(shot, parts):
    paths = [ensure(picture(a, z), z - a) for a, z in parts]
    if len(paths) == 1:
        return paths[0]
    name = EDITS / f"together-{token([file_id(p) for p in paths])}.mp4"
    return ensure(name, shot.end - shot.start) if name.exists() else join(paths, name)


def compare(old, lead, new, kept):
    copied = 0
    for a, z in kept:
        if old.digest(a + lead, z + lead) != new.digest(a + LEADER, z + LEADER):
            raise ValueError(f"original packets changed at [{a},{z})")
        copied += z - a
    print(f"  verified {copied:,} original encoded frames unchanged", flush=True)
    return copied


def print_one(kind, args, files, lead, shots, sound):
    old = files.get(kind)
    out = filename(args.out, kind)
    parts = [opening(FORMATS[kind][1])]
    kept = []
    cursor = 0

    def keep(a, z):
        if a < z:
            parts.append(extract(old.path, a + lead, z + lead, f"keep-{kind}"))
            kept.append((a, z))

    for shot, ranges in render_ranges(shots):
        a, z = shot.cuts[kind]
        keep(cursor, a)
        parts.append(develop(master(shot, ranges), shot.start, a, z, kind))
        cursor = z
    keep(cursor, FRAME_COUNT)
    print(f"Joining {len(parts)} reels into {out.name}", flush=True)
    temp = EDITS / (out.stem + "-verified.mp4")
    join(parts, temp, sound)
    result = track(temp)
    if len(result) != LEADER + FRAME_COUNT:
        raise ValueError("frame count drift")
    if (
        sound
        and check_sound(temp, len(result)).digest() != check_sound(sound, len(result)).digest()
    ):
        raise ValueError("AAC packet mismatch")
    if old:
        compare(old, lead, result, kept)
    receipt = {
        "file": out.name,
        "leader": LEADER,
        "frames": len(result),
        "previous": old.path.name if old else None,
        "previous_leader": lead,
        "reused": kept,
        "edit": {s.name: s.cuts[kind] for s in shots},
    }
    temp.replace(out)
    (EDITS / (out.stem + ".json")).write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(out.name, out.stat().st_size, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="WE-10", help="prefix of the existing prints")
    p.add_argument("--out", default="WE-11", help="new output prefix, never the base")
    p.add_argument(
        "--replace",
        action="store_true",
        help="allow replacing a previous output with the same name",
    )
    p.add_argument("--fresh", action="store_true", help="build all chapters without baseline files")
    p.add_argument("--audio", type=Path, help="supply the song from 0:00 for a fresh build")
    p.add_argument("--only", choices=("plan", "render", "print", "all"), default="all")
    p.add_argument("--formats", choices=FORMATS, nargs="+", default=list(FORMATS))
    p.add_argument("--shots", choices=SHOTS, nargs="+")
    p.add_argument(
        "--frames",
        metavar=("IN", "OUT"),
        nargs=2,
        type=int,
        action="append",
        help="absolute song-frame range [IN,OUT); repeatable",
    )
    p.add_argument(
        "--force", action="store_true", help="re-render selected source patches, keeping the rest"
    )
    args = p.parse_args()
    if args.fresh and (args.frames or args.shots):
        p.error("--fresh builds the whole film in small reels")
    if not args.fresh and args.audio:
        p.error("the source audio of an incremental build comes from its baseline")
    if args.audio and not args.audio.is_file():
        p.error("local audio unavailable")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in (args.out, args.base)):
        p.error("use plain file prefixes")
    destinations = {filename(args.out, k).resolve() for k in args.formats}
    protected = {filename(prefix, k).resolve() for prefix in (args.base, "WE-08") for k in FORMATS}
    if args.audio:
        protected.add(args.audio.resolve())
    if args.base.lower() == args.out.lower() or destinations & protected:
        p.error("keep the baseline and source media intact")
    if (
        args.only in ("print", "all")
        and not args.replace
        and any(dst.exists() for dst in destinations)
    ):
        p.error("output exists, use another --out prefix or explicitly pass --replace")
    EDITS.mkdir(parents=True, exist_ok=True)
    try:
        files, lead = ({}, 0) if args.fresh else inputs(args.base, args.formats)
    except FileNotFoundError as exc:
        p.error(str(exc))
    names = args.shots if args.shots else ([] if args.frames else ("cave", "fall"))
    requested = {name: bounds(*SHOTS[name]) for name in names}
    for j, (a, z) in enumerate(args.frames or []):
        if not 0 <= a < z <= FRAME_COUNT:
            p.error("invalid song frame range")
        requested[f"range-{j}"] = (a, z)
    shots = plan(files, lead, requested)
    for s, parts in render_ranges(shots):
        print(s.name, parts, s.cuts, flush=True)
    print(
        sum(s.end - s.start for s in shots), "of", FRAME_COUNT, "song frames scheduled", flush=True
    )
    if args.only in ("render", "all"):
        for shot, parts in render_ranges(shots):
            for a, z in parts:
                render(a, z, args.force)
    if args.only in ("print", "all"):
        if files:
            try:
                sound = sound_with_leader(next(iter(files.values())).path, lead)
            except MissingTrack:
                # --fresh without a score produces silent, editable prints.
                sound = None
        elif args.audio:
            from export import frame_aligned_music

            src = EDITS / "cut.m4a"
            if not frame_aligned_music(args.audio, src):
                p.error("expected a complete stereo 48 kHz AAC .m4a with one priming packet")
            sound = sound_with_leader(src, 0)
        else:
            sound = None
        for kind in args.formats:
            print_one(kind, args, files, lead, shots, sound)


if __name__ == "__main__":
    main()
