"""Two independent movements: an orbit around the frozen seal and one order of scale."""

from anatomy import Movie, final, angle, Image, np, root, ratio
from export import FF, sp
import argparse


def pivot(q, u):
    eye, target, roll, fov = q.camera
    radius = np.linalg.norm(eye)
    k = 1 - u
    side = angle(q, -63 * u, -2 * u, radius * k + 7.13 * u, fov * k + 39 * u, target * k)
    side.camera = (side.camera[0], side.camera[1], roll * k, side.camera[3])
    return side


def test_card(f, q):
    width = 384
    h = width * 9 // 16
    board = Image.new("RGB", ((width + 4) * 3 - 4, (h + 4) * 4 - 4), "#343539")
    for i in range(12):
        side = pivot(q, i / 11)
        a = side.complete(f.r).resize((width, h), Image.Resampling.LANCZOS)
        board.paste(a, ((i % 3) * (width + 4), (i // 3) * (h + 4)))
    board.save(root / "work" / "side_check.jpg", quality=97, subsampling=0)


def proof(f, q):
    board = Image.new("RGB", (2 * 1536 + 6, 864), "#39393a")
    for i, u in enumerate((0.0, 1.0)):
        frame = pivot(q, u)
        print("View", i, ratio(f.r, frame), flush=True)
        a = frame.complete(f.r).resize((1536, 864), Image.Resampling.LANCZOS)
        board.paste(a, (i * 1542, 0))
    board.save(root / "WE-08-parallax.jpg", quality=97, subsampling=0)


def nested(u):
    from orrery import PERIOD, START_ORDER, retreat
    from studio import Frame

    q = Frame(460.65)
    retreat(q, START_ORDER + 2.0 + u, 7.223, pin_scale=PERIOD ** (-2.0 - u))
    return q


def seam(f):
    # The frame at the excluded endpoint is the next loop's first frame.
    a = np.asarray(nested(0.0).complete(f.r), dtype=np.int16)
    b = np.asarray(nested(1.0).complete(f.r), dtype=np.int16)
    delta = np.abs(a - b)
    print("One order, mean RGB difference", float(delta.mean()), "max", delta.max(), flush=True)
    assert delta.mean() < 0.01 and (delta > 10).sum() < 100


def turn(f, q, width, zoom=False):
    f.r.planar = True
    height = width * 9 // 16
    out = root / ("WE-08-order.mp4" if zoom else "WE-08-parallax.mp4")
    n = 480 if zoom else 301
    args = FF + [
        "-f",
        "rawvideo",
        "-pixel_format",
        "yuv420p",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        "60",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-preset",
        "fast",
        "-crf",
        "16" if zoom else "14",
        "-g",
        "12",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with sp.Popen(args, stdin=sp.PIPE) as p:
        for i in range(n):
            # Constant arc speed. A frame number is a bearing, including while scrubbing.
            a = nested(i / n) if zoom else pivot(q, i / float(n - 1))
            f.r.subframe = (0, 1)
            p.stdin.write(a.complete(f.r))
            if i % 60 == 0:
                print("Order" if zoom else "Arc", i, n, flush=True)
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Cannot encode the side view")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--only", choices=("arc", "order", "both"), default="both")
    args = ap.parse_args()
    w = 768 if args.preview else 1920
    f = Movie(w, 4)
    q = final(f)
    if args.only in ("order", "both"):
        seam(f)
    if args.preview:
        (root / "work").mkdir(exist_ok=True)
        test_card(f, q)
    else:
        if args.only in ("arc", "both"):
            proof(f, q)
            turn(f, q, w)
        if args.only in ("order", "both"):
            turn(f, q, w, True)
