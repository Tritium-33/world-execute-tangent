"""Recompute each exposure and check its physical source. No GPU or file writes."""

import ast
import os
import time

if __name__ == "__main__":
    for _backend in ("OMP", "MKL", "OPENBLAS", "BLIS", "VECLIB_MAXIMUM"):
        os.environ[_backend + "_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

import experiment as e
from experiment import DATA as d


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def match(actual, expected, error=1.0e-9):
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=error)


def literal(filename, var):
    # Check the original vocabulary without importing torch or an OpenGL context.
    tree = ast.parse((e.ROOT / filename).read_text(encoding="utf8"))
    for expr in tree.body:
        if isinstance(expr, ast.Assign) and getattr(expr.targets[0], "id", None) == var:
            v = expr.value
            return np.array(ast.literal_eval(v.args[0] if isinstance(v, ast.Call) else v))
    raise KeyError(var)


def lineage(g, c):
    match(literal("train.py", "PATTERNS")[:, 1:], e.DEMOS)
    match(literal("syntax.py", "MOTION")[:, :2], e.DELTA)
    match(d["ids"], g["ids"])
    match(d["next"], g["prediction"][0])
    match(d["loss"], g["loss"])
    match(d["embed"], c["parameters"][6, :192].reshape(8, 24)[d["ids"]])
    ensure(len(d["loss"]) == 390, "pretraining step count")
    deltas = []
    for j, w in enumerate(c["parameters"]):
        hidden, feat, head = e.decoder(w, d["ids"][None], g["freq"])
        prediction = e.softmax(feat[0] @ head)
        deltas.append(np.abs(prediction - g["prediction"][j]).max())
        match(prediction, g["prediction"][j], 1.2e-5)
        match(hidden[0], g["hidden"][j, -1], 1.2e-5)
    print("01 05   decoder / seven recorded weights, maximum probability error %.3g" % max(deltas))


def angles(g, c):
    raw = c["qkv"][6, 1, :, :2]
    z = raw[..., ::2].astype(float) + 1j * raw[..., 1::2]
    matched = z * np.exp(1j * np.arange(20)[:, None, None, None] * g["freq"])
    match(d["rope"][..., 0] + 1j * d["rope"][..., 1], matched[:, 0, 1])
    dots = np.einsum("qhi,khi->hqk", matched[:, 0], matched[:, 1].conj()).real / np.sqrt(8)
    row, col = np.triu_indices(20, 1)
    dots[:, row, col] = -np.inf
    match(e.softmax(dots), d["attention"], 8.0e-6)
    match(np.triu(d["attention"], 1), 0)
    print(
        "06 07   query / key rotation, causal attention, Q19 K17 head 2 %.6f"
        % d["attention"][1, 19, 17]
    )


def posttrain(g, c):
    base = c["parameters"][0]

    def frozen(seq):
        return e.decoder(base, seq, g["freq"])[1][:, 14:19]

    match(d["prompts"][2], d["ids"][:15])
    prompts = np.column_stack((d["prompts"], d["demo"]))
    _, x, start = e.decoder(base, prompts, g["freq"])
    x = x[:, 14:19]
    match(x, frozen(prompts[:, :19]))  # holding out the last label cannot affect its prediction
    for j, w in enumerate((start, d["sft_head"])):
        p = e.softmax(x @ w)
        match(e.chosen(p, d["demo"]), d["sft"][j])
        match(-np.log(d["sft"][j]).mean(), d["sft_loss"][[0, -1][j]])
    for name in ("sft_loss", "preference_loss", "moe_loss"):
        a = d[name]
        ensure(a[-1] < a[0], name + " did not decrease")
    print(
        "02 03   SFT loss %.6f -> %.6f; %d synthetic comparison pairs"
        % (d["sft_loss"][0], d["sft_loss"][-1], d["comparisons"])
    )

    for field, output in (("pair", "reward"), ("group", "returns"), ("paths", "scores")):
        waypoints = np.cumsum(e.DELTA[d[field]], axis=1)
        radii = np.sqrt((waypoints**2).sum(-1))
        coeff = d["reward_coeff"]
        match(np.column_stack((radii, radii.max(1), np.ones(len(radii)))) @ coeff, d[output])
    ensure(d["reward"][0] > d["reward"][1], "held-out comparison")
    r = d["returns"]
    match((r - r.mean()) / r.std(), d["adv"])

    group = d["group"]
    x = frozen(np.column_stack((np.tile(d["ids"][:15], (len(group), 1)), group)))

    def likelihood(w):
        p = e.softmax(x @ w[:, 1:6] / d["policy_temp"])
        return np.log(e.chosen(p, group - 1)).sum(-1)

    w, w1 = d["sft_head"], d["updated_head"]
    match(d["rl"], np.stack((likelihood(w), likelihood(w1))))
    # Directional finite difference along the actual change of the policy.
    delta = w1 - w
    eps = 1.0e-5
    tangent = (likelihood(w + eps * delta) - likelihood(w - eps * delta)) / (2 * eps)
    match(np.mean(tangent * d["adv"]), np.sum(delta**2) / 0.08, 1.0e-8)
    gain = np.mean((likelihood(w1) - likelihood(w)) * d["adv"])
    ensure(gain > 0.0, "no policy gain on the observed group")
    ensure(len(np.unique(d["paths"], axis=0)) == 8, "duplicate finalist")
    ensure(d["winner"] == np.argmax(d["scores"]), "incorrect highest ranked path")
    print("04 11   group update gain %.6f, best of 8 score %.6f" % (gain, d["scores"].max()))


def moe(g):
    x = e.append_bias(e.norm(g["hidden"][6, -1].astype(float)))
    p = e.softmax(x @ d["router_weights"])
    match(p, d["router"])
    match((d["moe"] != 0).sum(-1), 2)
    match(d["expert"][d["moe"] == 0], 0)
    for t, row in enumerate(p):
        ix = np.argsort(-row, kind="stable")[:2]
        match(ix, d["dispatched"][t])
        match(d["moe"][t, ix], row[ix] / row[ix].sum())
        for rank, slot in enumerate(ix):
            h = np.tanh(x[t] @ d["up"][slot])
            match(h, d["active"][t, rank])
            match(np.append(h, 1) @ d["down"][slot], d["expert"][t, slot])
    match(np.einsum("ij,ijk->ik", d["moe"], d["expert"]), d["mixed"])
    ensure(np.all(d["expert_visits"] > 0), "one or more untrained experts")
    ensure(d["expert_visits"].sum() == 60 * 20 * 15 * 2, "lost dispatches")
    print("08      sparse 2/8, 40 dispatches checked, activation / expert scores match")


def generating(g, c):
    p = g["prediction"][6, 15].astype(float)
    for t, reference in zip(d["temp"], d["soft"]):
        power = p ** (1.0 / t)
        match(power / power.sum(), reference, 7.0e-6)
    sorted_p = d["soft"][1, d["rank"]]
    match(d["sorted"], sorted_p)
    ensure(np.all(np.diff(sorted_p) <= 0), "nucleus ordering")
    cut = np.count_nonzero(d["nucleus"])
    ensure(sorted_p[: cut - 1].sum() < d["p"] <= sorted_p[:cut].sum(), "nucleus boundary")
    match(d["nucleus"][:cut], sorted_p[:cut] / sorted_p[:cut].sum())
    pick = np.searchsorted(np.cumsum(d["nucleus"]), d["u"], side="right")
    ensure(pick == d["sample"] and d["rank"][pick] == d["sampled_token"], "draw")
    ids = d["ids"].copy()
    for step in range(9):
        _, h, w = e.decoder(c["parameters"][6], ids[None], g["freq"])
        pred = e.softmax(h[0, -1] @ w)
        match(pred, d["feedback"][step], 1.2e-5)
        ensure(pred.argmax() == d["auto"][step], "feedback token")
        ids = np.append(ids[1:], pred.argmax())
    print(
        "09 10 12 retained %d tokens, sampled %d, greedy suffix" % (cut, d["sampled_token"]),
        d["auto"],
    )


def verify():
    start = time.perf_counter()
    rebuilt = e.measure()
    ensure(set(rebuilt) == set(d), "different capture schema")
    for field in rebuilt:
        match(rebuilt[field], d[field], 2.0e-8)
    print("Rebuilt %d tensors in %.3f s" % (len(d), time.perf_counter() - start))
    with np.load(e.ROOT / e.SOURCE[0]) as f, np.load(e.ROOT / e.SOURCE[1]) as q:
        g, c = dict(f), dict(q)
    lineage(g, c)
    posttrain(g, c)
    angles(g, c)
    moe(g)
    generating(g, c)
    print("All twelve measurements passed.")


if __name__ == "__main__":
    verify()
