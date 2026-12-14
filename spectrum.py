"""Thirty-two log-spaced spectral bands measured from the local soundtrack. No runtime audio reads."""

from syntax import *


@lru_cache(None)
def spectrum():
    with np.load(root / "purr.npz", allow_pickle=False) as archive:
        return archive["banks"]


def banks(b, x):
    # The spectrogram is scribed in world coordinates. Time goes horizontally.
    v = spectrum()
    index = np.clip(((b - 172) * SCALE + 2.8 + 0.316 * x) * 60, 0, len(v) - 1.001)
    lo = np.floor(index).astype(int)
    return lerp(v[lo], v[lo + 1], (index - lo)[:, None]).T


def bake():
    import subprocess, imageio_ffmpeg

    rate = 24000
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-v",
        "error",
        "-ss",
        str(ORIGIN + 172 * SCALE - 2.8),
        "-i",
        str(root / "work" / "sound.m4a"),
        "-t",
        "13.4",
        "-ar",
        str(rate),
        "-ac",
        "1",
        "-f",
        "f32le",
        "pipe:1",
    ]
    a = np.frombuffer(subprocess.check_output(cmd), dtype="<f4")
    n = 2048
    samples = np.lib.stride_tricks.sliding_window_view(np.pad(a, n // 2), n)[:: rate // 60]
    freq = np.fft.rfftfreq(n, 1.0 / rate)
    power = np.abs(np.fft.rfft(samples * np.hanning(n), axis=1)) ** 2
    bins = np.geomspace(60, 11000, 33)
    f = np.column_stack(
        [power[:, (lo <= freq) & (freq < hi)].sum(-1) for lo, hi in zip(bins, bins[1:])]
    )
    f = 10 * np.log10(f + 1e-9)
    norm = (f - np.percentile(f, 77, axis=0) + 10) / 29.7
    curve = np.clip(norm, 0, 1)
    assert curve.shape[1] == 32 and len(curve) >= 790 and np.isfinite(curve).all()
    np.savez_compressed(root / "purr.npz", banks=curve.astype("f4"))
    print(curve.shape, curve.mean(), curve.std())


if __name__ == "__main__":
    bake()
