"""Measurements for WE-10. CPU only. Run 'python -B experiment.py --rebuild'.

Importing DATA only reads a small, immutable packet. Rebuilding uses the two
original archives and three lightweight training experiments, never a network
service or a GPU. All positions and expert indices are zero based.
"""

from pathlib import Path
import hashlib
import os

if __name__ == "__main__":
    for _backend in ("OMP", "MKL", "OPENBLAS", "BLIS", "VECLIB_MAXIMUM"):
        os.environ[_backend + "_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

ROOT = Path(__file__).resolve().parent
CAPTURE = ROOT / "trials.npz"
SOURCE = ("gesture.npz", "circuit.npz")
# The same five symbols as train.PATTERNS, without the start marker.
DEMOS = np.array(
    [
        [int(c) for c in row]
        for row in ("12345", "14345", "52345", "12212", "54321", "42345", "35125", "11234")
    ]
)
# The planar displacement columns of syntax.MOTION. Never import OpenGL here.
DELTA = np.array([[0.0, 0.0], [2.82, 1.54], [1.94, 0.0], [0.0, 0.0], [-1.42, 1.41], [3.26, -1.38]])
SCALE = 2.75  # action sampling temperature for the two policy experiments
SEED = 1917


def signature():
    h = hashlib.sha256()
    for name in SOURCE:
        with np.load(ROOT / name, allow_pickle=False) as z:
            for key in sorted(z.files):
                h.update(key.encode())
                h.update(z[key].tobytes())
    return np.frombuffer(h.digest(), np.uint8)


def read():
    with np.load(CAPTURE, allow_pickle=False) as z:
        values = dict(z)
    if not np.array_equal(values["source"], signature()):
        raise ValueError("Model recordings changed: run python -B experiment.py --rebuild")
    for v in values.values():
        v.setflags(write=False)
    return values


def softmax(z):
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def norm(x):
    y = x - x.mean(-1, keepdims=True)
    return y / np.sqrt((y * y).mean(-1, keepdims=True) + 1.0e-5)


def rotate(x, freq):
    # Shape (..., sequence, head, four frequency pairs, real/imaginary).
    n = x.shape[-4]
    angle = np.arange(n)[:, None, None] * freq
    a, b = x[..., 0], x[..., 1]
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((a * c - b * s, b * c + a * s), axis=-1)


def decoder(parameters, seq, freq):
    """Equivalent to the frozen train.Decoder. Return features and affine head."""
    from scipy.special import erf

    w = np.asarray(parameters, dtype=float)
    cursor = 0

    def take(*shape):
        nonlocal cursor
        n = int(np.prod(shape))
        view = w[cursor : cursor + n].reshape(shape)
        cursor += n
        return view

    def layer_norm(x):
        return norm(x) * take(24) + take(24)

    b, t = seq.shape
    x = take(8, 24)[seq]
    for _ in range(2):
        qkv = (layer_norm(x) @ take(72, 24).T).reshape(b, t, 3, 3, 4, 2)
        q, k = (rotate(qkv[:, :, j], freq).reshape(b, t, 3, 8).swapaxes(1, 2) for j in range(2))
        v = qkv[:, :, 2].reshape(b, t, 3, 8).swapaxes(1, 2)
        dots = q @ k.swapaxes(-1, -2) / np.sqrt(8)
        row, col = np.triu_indices(t, 1)
        dots[:, :, row, col] = -np.inf
        attended = softmax(dots) @ v
        x = x + attended.swapaxes(1, 2).reshape(b, t, 24) @ take(24, 24).T
        a = layer_norm(x) @ take(48, 24).T + take(48)
        x = x + (a * 0.5 * (1.0 + erf(a / np.sqrt(2)))) @ take(24, 48).T + take(24)
    features = np.concatenate((layer_norm(x), np.ones((b, t, 1))), axis=-1)
    head = np.vstack((take(8, 24).T, take(8)))
    if cursor != len(w):
        raise ValueError("unknown parameter layout")
    return x, features, head


def source_data(g, c):
    # 01, 05–07 and 12. Position 19 is the final prompt symbol.
    q = c["qkv"][6, 1, :, 0].reshape(20, 3, 4, 2)
    raw = q.astype(float)
    rotated = rotate(raw, g["freq"])
    return dict(
        source=signature(),
        loss=g["loss"],
        next=g["prediction"][0],
        ids=g["ids"],
        embed=g["hidden"][6, 0],
        rope=rotated[:, 1],
        raw_q=raw[:, 1],
        freq=g["freq"],
        attention=g["weights"][6, 1],
        feedback=c["outputs"],
        auto=c["outputs"].argmax(-1),
    )


def chosen(p, token):
    return np.take_along_axis(p, token[..., None], axis=-1)[..., 0]


def imitate(base, freq, ids):
    # 02. Learn to repeat the preceding five gestures; only score the reply.
    # Inputs [0..14] are a prompt. Logits [14..18] predict [15..19].
    prompts = np.tile(ids[:15], (len(DEMOS), 1))
    prompts[:, 8:13] = DEMOS
    seq = np.column_stack((prompts, DEMOS))
    _, x, w = decoder(base, seq, freq)
    x = x[:, 14:19].reshape(-1, 25)
    target = np.eye(8)[DEMOS.ravel()]
    losses, prob = [], []
    for step in range(33):
        p = softmax(x @ w)
        correct = chosen(p, DEMOS.ravel()).reshape(8, 5)
        losses.append(-np.mean(np.log(correct)))
        if step in (0, 32):
            prob.append(correct)
        if step < 32:
            w = w - 0.12 * x.T @ (p - target) / len(x)
    return dict(demo=DEMOS, prompts=prompts, sft=prob, sft_loss=losses, sft_head=w)


def radii(tokens):
    return np.linalg.norm(np.cumsum(DELTA[tokens], axis=-2), axis=-1)


def features(tokens):
    r = radii(tokens)
    return np.concatenate([r, r.max(-1, keepdims=True)], -1)


def rating(tokens, coeff):
    return features(tokens) @ coeff[:-1] + coeff[-1]


def preference():
    # 03. Synthetically prefer returning to the start. The ranker sees pair
    # order, not the numeric utility. Its additive constant is unidentifiable.
    examples = np.array([[2, 5, 3, 4, 4], [2, 5, 3, 5, 2]])
    rng = np.random.default_rng(SEED + 1)
    draws = rng.integers(1, 6, (384, 2, 5))
    x = features(draws)
    utility = 0.6 * x[..., -1] - x[..., -2]
    valid = np.abs(utility[:, 0] - utility[:, 1]) > 0.01
    valid &= ~(draws[:, :, None] == examples).all(-1).any((1, 2))
    pairs = x[valid][:256]
    order = np.sign((utility[:, 0] - utility[:, 1])[valid][:256])
    center = pairs.mean((0, 1))
    std = pairs.std((0, 1))
    diff = order[:, None] * (pairs[:, 0] - pairs[:, 1]) / std
    w = np.zeros(6)
    losses = []
    for step in range(121):
        margin = diff @ w
        losses.append(np.logaddexp(0, -margin).mean())
        if step < 120:
            w += 0.32 * diff.T @ (1 / (1 + np.exp(margin))) / len(diff)
    coeff = np.append(w / std, -center @ (w / std))
    return dict(
        reward_coeff=coeff,
        preference_loss=losses,
        pair=examples,
        reward=rating(examples, coeff),
        comparisons=len(diff),
    )


def rollout(base, freq, ids, w, rng):
    # Draw eight complete continuations, one fresh draw at each of five steps.
    seq = np.tile(ids[:15], (8, 1))
    tape = []
    for _ in range(5):
        _, x, _ = decoder(base, seq, freq)
        h = x[:, -1]
        p = softmax(h @ w[:, 1:6] / SCALE)
        u = rng.random((len(p), 1))
        token = 1 + (p.cumsum(-1) <= u).sum(-1)
        seq = np.column_stack((seq, token))
        tape.append(h)
    return seq[:, -5:], np.stack(tape, axis=1)


def policy(g, c, data):
    # 04. A single on-policy REINFORCE step with group-relative advantages.
    # Neither a value model nor a claim to implement all of PPO/GRPO.
    rng = np.random.default_rng(SEED + 2)
    args = c["parameters"][0], g["freq"], g["ids"]
    w = data["sft_head"]
    actions, x = rollout(*args, w, rng)
    r = rating(actions, data["reward_coeff"])
    adv = (r - r.mean()) / r.std()
    p = softmax(x @ w[:, 1:6] / SCALE)
    scores = np.eye(5)[actions - 1] - p
    grad = np.einsum("n,ntd,ntk->dk", adv, x, scores) / (len(x) * SCALE)
    updated = w.copy()
    updated[:, 1:6] += 0.08 * grad
    after = softmax(x @ updated[:, 1:6] / SCALE)
    lp = np.log(chosen(np.stack((p, after)), (actions - 1)[None])).sum(-1)
    # 11. Sample from the frozen updated model. The same ranker selects one.
    # Keep the first eight distinct paths, regardless of reward.
    pool = {}
    for batch in range(64):
        draws, _ = rollout(*args, updated, rng)
        pool.update(dict.fromkeys(map(tuple, draws)))
        if len(pool) >= 8:
            break
    else:
        raise ArithmeticError("insufficient distinct continuations")
    paths = np.array(list(pool)[:8])
    scores = rating(paths, data["reward_coeff"])
    return dict(
        group=actions,
        returns=r,
        adv=adv,
        rl=lp,
        updated_head=updated,
        paths=paths,
        drawn=(batch + 1) * len(draws),
        scores=scores,
        winner=np.argmax(scores),
        policy_temp=SCALE,
    )


def append_bias(x):
    return np.concatenate((x, np.ones((*x.shape[:-1], 1))), axis=-1)


def dispatch(x, router, up, down):
    """Gather two experts per token *before* evaluating the expert networks."""
    logits = x @ router
    ix = np.argsort(-logits, axis=1, kind="stable")[:, :2]
    g = softmax(np.take_along_axis(logits, ix, axis=1))
    h = np.tanh(np.einsum("ti,tkij->tkj", x, up[ix]))
    a = np.einsum("tki,tkij->tkj", append_bias(h), down[ix])
    combined = (g[..., None] * a).sum(1)
    return combined, ix, g, h, a


def train_experts(x, y, rng):
    # Eight independent 24→12→5 tanh MLPs classify a gesture from the frozen
    # decoder's final residual. Backpropagate through the two selected logits.
    router = rng.normal(size=(25, 8)) * 0.12
    up = rng.normal(size=(8, 25, 12)) * 0.20
    down = rng.normal(size=(8, 13, 5)) * 0.29
    hits = np.zeros(8, dtype=int)
    losses = []
    for step in range(61):
        combined, ix, g, h, a = dispatch(x, router, up, down)
        p = softmax(combined)
        losses.append(-np.mean(np.log(chosen(p, y))))
        if step == 60:
            break
        errors = (p - np.eye(5)[y]) / len(x)
        da = g[..., None] * errors[:, None, :]
        dh = np.einsum("tkoj,tkj->tko", down[ix, :-1], da) * (1 - h**2)
        dl = g * ((a - combined[:, None]) * errors[:, None]).sum(-1)
        d_router = np.zeros_like(router)
        d_up = np.zeros_like(up)
        d_down = np.zeros_like(down)
        # Accumulation by expert. A dispatch count of zero means no update.
        for e in range(8):
            t, k = np.where(ix == e)
            hits[e] += len(t)
            d_router[:, e] = x[t].T @ dl[t, k]
            d_up[e] = x[t].T @ dh[t, k]
            d_down[e] = append_bias(h[t, k]).T @ da[t, k]
        router -= 0.10 * d_router
        up -= 0.26 * d_up
        down -= 0.26 * d_down
    return router, up, down, hits, losses


def experts(g, c):
    # 08. Train on synthetic records. This side experiment is not a layer
    # installed in the two-block decoder that generated the film.
    rng = np.random.default_rng(SEED + 3)
    seq = np.zeros((20, 3, 7), dtype=int)
    seq[:, :, 1:6] = DEMOS[rng.integers(len(DEMOS), size=seq.shape[:2])]
    seq[:, :, 6] = rng.integers(6, 8, size=seq.shape[:2])
    ids = seq.reshape(-1, 21)[:, :20]
    valid = (ids > 0) & (ids < 6)
    raw, _, _ = decoder(c["parameters"][6], ids, g["freq"])
    x = append_bias(norm(raw[valid]))
    router, up, down, hits, losses = train_experts(x, ids[valid] - 1, rng)
    query = append_bias(norm(g["hidden"][6, -1].astype(float)))
    out, ix, gates, h, logits = dispatch(query, router, up, down)
    weights = np.zeros((20, 8))
    expert = np.zeros((20, 8, 5))
    t = np.arange(len(query))[:, None]
    weights[t, ix] = gates
    expert[t, ix] = logits
    return dict(
        router=softmax(query @ router),
        moe=weights,
        expert=expert,
        mixed=out,
        router_weights=router,
        up=up,
        down=down,
        dispatched=ix,
        active=h,
        expert_visits=hits,
        moe_loss=losses,
    )


def sample(g, c):
    # 09–10. Predict action two from the first, over the full eight-token vocabulary.
    _, x, w = decoder(c["parameters"][6], g["ids"][None], g["freq"])
    logits = x[0, 15] @ w
    temp = np.array([0.38, 1.0, 2.4])
    prob = softmax(logits[None] / temp[:, None])
    rank = np.argsort(-prob[1])
    ordered = prob[1, rank]
    p = 0.90
    stop = np.searchsorted(np.cumsum(ordered), p) + 1
    weights = ordered.copy()
    weights[stop:] = 0.0
    weights /= weights.sum()
    u = np.random.default_rng(SEED + 4).random()
    pick = np.searchsorted(np.cumsum(weights), u, side="right")
    return dict(
        temp=temp,
        soft=prob,
        rank=rank,
        sorted=ordered,
        nucleus=weights,
        u=u,
        sample=pick,
        p=p,
        sampled_token=rank[pick],
        base_logits=logits,
    )


def measure():
    with np.load(ROOT / SOURCE[0]) as first, np.load(ROOT / SOURCE[1]) as second:
        g, c = dict(first), dict(second)
    data = source_data(g, c)
    data.update(imitate(c["parameters"][0], g["freq"], g["ids"]))
    data.update(preference())
    data.update(policy(g, c, data))
    data.update(experts(g, c))
    data.update(sample(g, c))
    return {k: np.asarray(v) for k, v in data.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true", help="write the new measurements to trials.npz"
    )
    if parser.parse_args().rebuild:
        packet = measure()
        if not all(np.isfinite(v).all() for v in packet.values()):
            raise ValueError("non-finite calculation")
        np.savez_compressed(CAPTURE, **packet)
        print(CAPTURE.name, len(packet), "arrays", CAPTURE.stat().st_size, "bytes")
    else:
        for key, value in read().items():
            print(key, value.shape)
else:
    DATA = read()
