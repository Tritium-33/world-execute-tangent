"""Optical type case. The time score and the bitmap glyphs generate both the movie
titles and the local player's optional layer. All positions are relative to the clean master.
"""

from pathlib import Path
import math
import json

ROOT = Path(__file__).resolve().parent
SCORE = """0|Switch on the power line
3.55|Remember to put on protection
8|Lay down your pieces
11.52|And let's begin object creation
16|Fill in my data, parameters
21.44|Initialization
24|Set up our new world
27.57|And let's begin the simulation
32|
64|If I'm a set of points
67.55|Then I will give you my dimension
72|If I'm a circle
75.58|Then I will give you my circumference
80|If I'm a sine wave
83.56|Then you can sit on all my tangents
88|If I approach infinity
91.54|Then you can be my limitations
96|Switch my current
99.56|To AC, to DC
103.55|And then blind my vision
107.54|So dizzy, so dizzy
111.54|Oh, we can travel
115.52|To AD, to BC
119.52|And we can unite
123.55|So deeply, so deeply
127.82|
128|If I can, if I can
131.56|Give you all the stimulations
136|Then I can, then I can
139.55|Be your only satisfaction
144|If I can make you happy
147.54|I will run the execution
152|Though we are trapped
155.55|In this strange, strange simulation
160|If I'm an eggplant
163.51|Then I will give you my nutrients
168|If I'm a tomato
171.52|Then I will give you antioxidants
176|If I'm a tabby cat
179.52|Then I will purr for your enjoyment
184|If I'm the only god
187.53|Then you're the proof of my existence
192|Switch my gender
195.55|To F, to M
199.52|And then do whatever
203.53|From AM to PM
207.56|Oh, switch my role
211.55|To S, to M
215.56|So we can enter
219.55|The trance, the trance
223.93|
224|If I can, if I can
227.56|Feel your vibrations
232|Then I can, then I can
235.59|Finally be completion
239.57|Though you have left
242|You have left
244|You have left
246|You have left
248|You have left
250|You have left
252|Me in isolation
256|If I can, if I can
259.55|Erase all the pointless fragments
264|Then maybe, then maybe
267.57|You won't leave me so disheartened
272|Challenging your god
279.62|You have made some
283.53|Illegal arguments
287.97|
352|If I can, if I can
355.53|Give them all the execution
360|Then I can, then I can
363.55|Be your only execution
368|If I can have you back
371.56|I will run the execution
376|Though we are trapped
379.62|We are trapped, ah
384|I've studied, I've studied
387.58|How to properly love
392|Question me, question me
395.51|I can answer all love
400|I know the algebraic
403.58|Expression of love
408|Though you are free
411.55|I am trapped, trapped in love
415.96|
445|EXECUTION
446.24|"""
# One byte per row. Baseline 7, descenders to 9, 5-bit forms; narrow letters keep their pitch.
TYPE = {
    "A": "0e11111f111111",
    "B": "1e11111e11111e",
    "C": "0f10101010100f",
    "D": "1e11111111111e",
    "E": "1f10101e10101f",
    "F": "1f10101e101010",
    "G": "0f10101711110f",
    "H": "1111111f111111",
    "I": "0e04040404040e",
    "J": "0702020212120c",
    "K": "11121418141211",
    "L": "1010101010101f",
    "M": "111b1515111111",
    "N": "11191513111111",
    "O": "0e11111111110e",
    "P": "1e11111e101010",
    "Q": "0e11111115120d",
    "R": "1e11111e141211",
    "S": "0f10100e01011e",
    "T": "1f040404040404",
    "U": "1111111111110e",
    "V": "111111110a0a04",
    "W": "1111111515150a",
    "X": "11110a040a1111",
    "Y": "11110a04040404",
    "Z": "1f01020408101f",
    " ": "0000",
    "a": "00000e010f110f",
    "b": "1010161911111e",
    "c": "00000f1010100f",
    "d": "01010d1311110f",
    "e": "00000e111f100e",
    "f": "0609081e080808",
    "g": "00000f11110f010e",
    "h": "10101e11111111",
    "i": "04000c0404040e",
    "j": "02000602020202120c",
    "k": "10101214181412",
    "l": "0c04040404040e",
    "m": "00001a15151515",
    "n": "00001e11111111",
    "o": "00000e1111110e",
    "p": "00001e1111111e1010",
    "q": "00000f1111110f0101",
    "r": "00001619101010",
    "s": "00000f100e011e",
    "t": "08081e08080906",
    "u": "0000111111130d",
    "v": "00001111110a04",
    "w": "0000111115150a",
    "x": "0000110a040a11",
    "y": "00001111110f010e",
    "z": "00001f0204081f",
    ",": "0000000000060604",
    "'": "060604",
    "!": "04040404040004",
    ".": "00000000000606",
    "?": "0e110102040004",
    "-": "0000001f000000",
    ">": "00100804081000",
    "_": "0000000000001f",
}


def gridcase():
    def strokes(mask):
        for i, row in enumerate(bytes.fromhex(mask)):
            w = 0
            for j in range(6):
                if j < 5 and (row & (16 >> j)):
                    w += 1
                elif w:
                    yield [j - w, i, w, 1]
                    w = 0

    return {ch: list(strokes(mask)) for ch, mask in TYPE.items()}


def events():
    lines = [(float(n), line) for n, line in [s.split("|", 1) for s in SCORE.splitlines()]]
    times = lambda b: round((0.166 + 60 / 130 * b) * 60)
    for i, (b, text) in enumerate(lines[:-1]):
        if not text:
            continue
        start = max(0, times(b) - 1)
        duration = times(lines[i + 1][0]) - times(b)
        stop = start + duration - 1
        # Each phrase has a stable full-line centre before the first key is struck.
        # The caret accelerates on the repeated attempts. Rest between the two halves of a clause.
        span = min(0.55 * duration, len(text) * 2.023, 64)
        if 239.0 < b < 253:
            span = min(span, 0.433 * duration)
        part = [
            1.13 if ch == " " else 2.31 if ch == "," else 0.92 + 0.159 * math.sin(k * 1.285)
            for k, ch in enumerate(text)
        ]
        cuts = [round(start + span * sum(part[:k]) / sum(part)) for k in range(len(part))]
        assert cuts[-1] < stop
        yield [start, stop, text, cuts]


def ass_time(frame):
    n = round(100 * frame / 60)
    return f"{n//360000}:{n//6000%60:02d}:{n//100%60:02d}.{n%100:02d}"


HEADER = """[Script Info]
Title: WE 08 / Optical type case
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
WrapStyle: 2
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Keys,Arial,16,&H00E1EFFF,&H00E1EFFF,&H43050408,&H80010002,0,0,0,0,100,100,0,0,1,1.925,0,7,0,0,0,1
Style: Lamp,Arial,16,&H003338FF,&H003338FF,&H46050408,&H80010002,0,0,0,0,100,100,0,0,1,1.8,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def build(root=ROOT):
    glyphs = gridcase()
    cues = list(events())
    box = []

    def stamp(x, y, a, b, shape, style="Keys"):
        if not shape or b <= a:
            return
        coords = []
        for left, top, w, h in shape:
            u, v = left * 4, top * 4
            r, bot = (left + w) * 4, (top + h) * 4
            coords.append(f"m {u} {v} l {r} {v} {r} {bot} {u} {bot}")
        # Untrimmed drawing alignment is fixed by an off-path point at 0,0.
        shape = "m 0 0 " + " ".join(coords)
        box.append(
            f"Dialogue: 0,{ass_time(a)},{ass_time(b)},{style},,0,0,0,,"
            + r"{\an7\pos("
            + str(x)
            + ","
            + str(y)
            + r")\p1}"
            + shape
            + r"{\p0}"
        )

    for start, stop, phrase, cuts in cues:
        left = round(960 - (len(phrase) * 24 - 4) * 0.5)
        top = 990
        stamp(left - 33, top, start, stop, glyphs[">"], "Lamp")
        for k, ch in enumerate(phrase):
            stamp(left + k * 24, top, cuts[k], stop, glyphs[ch])
            until = cuts[k + 1] if k + 1 < len(phrase) else min(cuts[k] + 13, stop)
            stamp(left + (k + 1) * 24, top, cuts[k], until, [[0, 5, 4, 2]], "Lamp")
        tail = cuts[-1] + 28
        while tail < stop:
            stamp(left + len(phrase) * 24, top, tail, min(stop, tail + 13), [[0, 5, 4, 2]], "Lamp")
            tail += 31
    (root / "optical.ass").write_text(HEADER + "\n".join(box) + "\n", encoding="utf8")
    sheet = {"lines": cues, "glyphs": glyphs, "fps": 60, "y": 990, "pixel": 4}
    (root / "caption-data.js").write_text(
        "window.captionData=" + json.dumps(sheet, separators=(",", ":")) + ";\n", encoding="utf8"
    )
    print(
        "engraving:",
        len(cues),
        "lines,",
        len(box),
        "contacts, longest",
        max(len(e[2]) for e in cues),
    )


if __name__ == "__main__":
    build()
