"""Optional rebuild of the miniature gesture model. No files or user observations are read."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from math import sqrt

# 0 start, 1 northeast, 2 east, 3 pause, 4 northwest, 5 southeast, 6 stay, 7 leave.
PATTERNS = [
    [0, 1, 2, 3, 4, 5],
    [0, 1, 4, 3, 4, 5],
    [0, 5, 2, 3, 4, 5],
    [0, 1, 2, 2, 1, 2],
    [0, 5, 4, 3, 2, 1],
    [0, 4, 2, 3, 4, 5],
    [0, 3, 5, 1, 2, 5],
    [0, 1, 1, 2, 3, 4],
]
PS = np.array([0.55, 0.08, 0.94, 0.1, 0.86, 0.97, 0.22, 0.67])
CHOSEN = PATTERNS[0]
D = 24
H = 3
K = 8
FREQ = [1.0, 0.44, 0.152, 0.053]


def rotate(x):
    phase = torch.arange(x.shape[-2])[:, None] * torch.tensor(FREQ)[None, :]
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack(
        (a * phase.cos() - b * phase.sin(), b * phase.cos() + a * phase.sin()), -1
    ).flatten(-2)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 48), nn.GELU(), nn.Linear(48, D))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, H, K).permute(2, 0, 3, 1, 4)
        score = rotate(q) @ rotate(k).transpose(-1, -2) / sqrt(K)
        future = torch.ones(t, t, dtype=torch.bool).triu(1)
        attn = score.masked_fill(future, -torch.inf).softmax(-1)
        y = self.proj((attn @ v).transpose(1, 2).reshape(b, t, d))
        z = x + y
        return z + self.ff(z), attn, y


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, D)
        self.a = Head()
        self.b = Head()
        self.readout = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 8))

    def forward(self, seq):
        x = self.embed(seq)
        y, a, p = self.a(x)
        z, b, q = self.b(y)
        return self.readout(z), torch.stack((a, b)), torch.stack((x, p, y, q, z))


def fit():
    torch.set_num_threads(1)
    torch.manual_seed(29)
    rng = np.random.default_rng(31)
    net = Decoder()
    steps = []

    probe = torch.tensor([PATTERNS[3] + [7] + PATTERNS[2] + [6] + CHOSEN])
    # Snapshots are of the same probe. Capturing is deterministic and does not consume the RNG.
    pre, progress, states, activations, qkv, grads, extrapolation = [], [], [], [], [], [], []

    def observe():
        with torch.no_grad():
            scores, matrices, hidden = net(probe)
            progress.append(scores[0, -1, 6:8].softmax(-1).numpy().copy())
            pre.append(hidden[:, 0].numpy().copy())

    def sample():
        rows = rng.integers(0, len(PATTERNS), size=(48, 3))
        seq = np.array(PATTERNS, dtype="int64")[rows]
        choice = (6 + (rng.random(rows.shape) > PS[rows])).astype("int64")
        return torch.tensor(np.concatenate((seq, choice[:, :, None]), -1).reshape(48, -1))

    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    observe()
    for i in range(390):
        seq = sample()
        scores, att, _ = net(seq[:, :-1])
        loss = nn.functional.cross_entropy(scores.reshape(-1, 8), seq[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps.append(loss.item())

        if (i + 1) % 10 == 0:
            observe()

    # Only STAY and LEAVE are legal after a complete stroke.
    def logits():
        return net(probe)[0][0, -1, 6:8]

    def record():
        with torch.no_grad():
            z, a, h = net(probe)
            states.append(nn.utils.parameters_to_vector(net.parameters()).numpy().copy())
            codes, banks = [], []
            for layer, block in enumerate([net.a, net.b]):
                y = h[2 * layer]
                banks.append(block.ff[:3](y + h[2 * layer + 1])[0].numpy().copy())
                codes.append(block.qkv(block.norm(y))[0].reshape(20, 3, 3, 8).numpy().copy())
            activations.append(np.stack(banks))
            qkv.append(np.stack(codes))
            return (
                z[0, -1, 6:8].softmax(-1).numpy(),
                a[:, 0].numpy(),
                h[:, 0].numpy(),
                z[0].softmax(-1).numpy(),
                z[0, -1, 6:8].numpy(),
            )

    out = [record()]
    # Each blocked return is wrongly logged as an intentional decision.
    # The animation shows six such updates and the resulting conditional probabilities.
    for j in range(6):
        net.zero_grad()
        err = nn.functional.cross_entropy(logits()[None], torch.tensor([0]))
        err.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        grads.append((float(err.item()), float(norm), float(0.024 * 1.46**j)))
        with torch.no_grad():
            for p in net.parameters():
                p.add_(p.grad, alpha=-0.024 * (1.46**j))
        out.append(record())
    a, b, c, d, e = [np.stack(arr) for arr in zip(*out)]
    data = dict(
        choice=a,
        weights=b,
        hidden=c,
        prediction=d,
        logits=e,
        loss=steps,
        ids=probe[0].numpy(),
        freq=FREQ,
        trace=CHOSEN,
    )
    path = Path(__file__).with_name("gesture.npz")
    np.savez_compressed(path, **data)
    # Restart with the final trained parameters and no pointer. Greedy free-running continuation.
    with torch.no_grad():
        seq = probe.clone()
        for i in range(9):
            result = net(seq[:, -20:])[0][0, -1]
            ix = result.argmax()
            extrapolation.append(result.softmax(-1).numpy().copy())
            seq = torch.cat([seq, ix.view(1, 1)], -1)
    np.savez_compressed(
        path.with_name("circuit.npz"),
        pre=pre,
        progress=progress,
        qkv=qkv,
        neurons=activations,
        gradients=grads,
        parameters=states,
        outputs=extrapolation,
    )
    print("Free running", np.stack(extrapolation).argmax(-1))
    print("Two-layer causal model, parameters", sum(p.numel() for p in net.parameters()))
    print("P(stay), P(leave)", a)
    print("Forecast of direction tokens", d[0, 14:19].argmax(-1))
    print("Last layer attention to motion", b[0, 1, :, -1, :].round(2))


if __name__ == "__main__":
    fit()
