"""Build the small offline performing score for the interactive decoder.
No runtime network, web server, credentials or Python dependencies in the player.
"""

from pathlib import Path
import base64, json, numpy as np

ROOT = Path(__file__).resolve().parent


def pack(a):
    data = np.asarray(a, dtype="<f4", order="C")
    assert np.isfinite(data).all()
    return base64.b64encode(data.tobytes()).decode("ascii")


def main():
    with np.load(ROOT / "gesture.npz") as g, np.load(ROOT / "circuit.npz") as e:
        assert g["ids"].shape == (20,)
        history = e["pre"][:, [0, 1, 2, 3, 4], -1, :]
        data = dict(
            weights=pack(e["parameters"]),
            trajectory=pack(history),
            ids=g["ids"].tolist(),
            learningRates=e["gradients"][:, 2].tolist(),
            freq=g["freq"].tolist(),
            probe=pack(e["progress"]),
            training=pack(g["loss"]),
        )
    (ROOT / "network-data.js").write_text(
        "globalThis.networkData=" + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf8"
    )
    print("Packed", len(data["weights"]), "characters for 7 decoder snapshots")


if __name__ == "__main__":
    main()
