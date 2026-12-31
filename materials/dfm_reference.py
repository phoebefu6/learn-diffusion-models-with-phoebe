"""Independent Python check of the browser engine (numpy, double precision). Same seeds, own code.

    python3 materials/dfm_reference.py > canon-python.json

It reads only the shipped weights. Shapes, noise, schedule, sampler, metrics, compression and the
"perfect" denoiser are all written again here, not translated from the page's code at run time.
"""
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T = 100
PIECES, TOL, MIN_DOTS = 40, 0.10, 3        # fixed before any guidance result was looked at
NAMES = ["ring", "square", "triangle", "wave"]
MASK = 0xFFFFFFFF


def load(name):
    s = open(os.path.join(HERE, "..", "assets", name), encoding="utf-8").read()
    return json.loads(re.search(r"var W = (\{.*?\});\n", s, re.S).group(1))


W = load("dfm-weights.js")
LAYERS = {k: [(np.array(l["w"]).T, np.array(l["b"])) for l in W[k]["layers"]] for k in ("main", "copy")}


class Rng:
    """mulberry32, 32-bit arithmetic written out with masks."""

    def __init__(self, seed):
        self.a = seed & MASK

    def __call__(self):
        self.a = (self.a + 0x6D2B79F5) & MASK
        a = self.a
        t = ((a ^ (a >> 15)) * (1 | a)) & MASK
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & MASK)) & MASK) ^ t
        return ((t ^ (t >> 14)) & MASK) / 4294967296

    def normal(self):
        u, v = 1 - self(), self()
        return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def noise(seed, n):
    r = Rng(seed)
    return np.array([[r.normal(), r.normal()] for _ in range(n)])


# ---------- shapes ----------
def poly(k):
    i = np.arange(241)
    if k == 0:
        return np.c_[1.2 * np.cos(2 * np.pi * i / 240), 1.2 * np.sin(2 * np.pi * i / 240)]
    if k == 1:
        return np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)], float)
    if k == 2:
        a = np.pi * (0.5 + 2 * np.arange(4) / 3)
        return np.c_[1.45 * np.cos(a), 1.45 * np.sin(a) - 0.2]
    return np.c_[-1.7 + 3.4 * i / 240, 0.7 * np.sin(2 * np.pi * i / 240 * 1.5)]


POLY = [poly(k) for k in range(4)]


def locate(x, k):
    """distance to shape k and position along it, 0 to 1"""
    p = POLY[k]
    a, d = p[:-1], np.diff(p, axis=0)
    L = np.sqrt((d ** 2).sum(1))
    start = np.r_[0, np.cumsum(L)][:-1]
    f = np.clip(((x[:, None, :] - a) * d).sum(2) / L ** 2, 0, 1)
    q = np.sqrt(((x[:, None, :] - a - f[..., None] * d) ** 2).sum(2))
    j = q.argmin(1)
    r = np.arange(len(x))
    return q[r, j], (start[j] + f[r, j] * L[j]) / L.sum()


def draw(k, n, seed, jitter=0.02):
    p = POLY[k]
    d = np.diff(p, axis=0)
    L = np.sqrt((d ** 2).sum(1))
    c = np.r_[0, np.cumsum(L)]
    r = Rng(seed)
    out = []
    for _ in range(n):
        u = r() * c[-1]
        j = min(int(np.searchsorted(c, u, side="right")) - 1, len(L) - 1)
        out.append(p[j] + d[j] * (u - c[j]) / L[j] + jitter * np.array([r.normal(), r.normal()]))
    return np.array(out)


def measure(x, k):
    ds = np.stack([locate(x, m)[0] for m in range(4)], 1)
    d, pos = locate(x, k)
    on = d <= TOL
    # 1e-9: a dot that lands exactly on a corner of the outline belongs to the piece that starts there
    hits = np.bincount(np.minimum((pos[on] * PIECES + 1e-9).astype(int), PIECES - 1), minlength=PIECES)
    return {"label": float((ds.argmin(1) == k).mean()), "on": float(on.mean()), "dist": float(d.mean()),
            "cover": float((hits >= MIN_DOTS).mean())}


# ---------- schedule and networks ----------
BETA = 0.001 + (0.2 - 0.001) * np.arange(T) / (T - 1)
AB = np.r_[1.0, np.cumprod(1 - BETA)]


def net(which, x, t, label=None):
    a = t / T * math.pi * 2.0 ** np.arange(8) / 2
    row = np.r_[np.sin(a), np.cos(a)]
    if which == "main":
        one = np.zeros(5)
        one[4 if label is None else label] = 1
        row = np.r_[row, one]
    h = np.c_[x, np.tile(row, (len(x), 1))]
    ls = LAYERS[which]
    for i, (w, b) in enumerate(ls):
        h = h @ w + b
        if i < len(ls) - 1:
            h = h / (1 + np.exp(-h))
    return h


def guided(x, t, label, scale):
    if label is None or scale == 0:
        return net("main", x, t, None)
    c = net("main", x, t, label)
    if scale == 1:
        return c
    u = net("main", x, t, None)
    return u + scale * (c - u)


def perfect(dots):
    def f(x, t):
        a = AB[t]
        q = -((x[:, None, :] - math.sqrt(a) * dots) ** 2).sum(2) / (2 * (1 - a))
        q = np.exp(q - q.max(1, keepdims=True))
        x0 = (q / q.sum(1, keepdims=True)) @ dots
        return (x - math.sqrt(a) * x0) / math.sqrt(1 - a)
    return f


def times(steps):
    return [int(math.floor(T * (steps - i) / steps + 0.5)) for i in range(steps)] + [0]


def reverse(f, x, steps, fresh=False, seed=1):
    ts = times(steps)
    r = Rng(seed + 100000)
    for t, s in zip(ts[:-1], ts[1:]):
        e = f(x, t)
        x0 = (x - math.sqrt(1 - AB[t]) * e) / math.sqrt(AB[t])
        sig = math.sqrt((1 - AB[s]) / (1 - AB[t]) * (1 - AB[t] / AB[s])) if fresh and s > 0 else 0.0
        x = math.sqrt(AB[s]) * x0 + math.sqrt(max(0.0, 1 - AB[s] - sig ** 2)) * e
        if sig:
            x = x + sig * np.array([[r.normal(), r.normal()] for _ in range(len(x))])
    return x


def make(label, steps=50, scale=1, fresh=False, seed=1, n=400):
    return reverse(lambda x, t: guided(x, t, label, scale), noise(seed, n), steps, fresh, seed)


def middle(label, scale, lo, hi, steps, seed, n=400):
    """the push is applied only while the noise level is between lo and hi"""
    return reverse(lambda x, t: guided(x, t, label, scale if lo <= t <= hi else 1), noise(seed, n), steps, False, seed)


# ---------- session 1: how much of the label survives the noise ----------
def even(k, n=240):
    p = POLY[k]
    d = np.diff(p, axis=0)
    L = np.sqrt((d ** 2).sum(1))
    c = np.r_[0, np.cumsum(L)]
    u = (np.arange(n) + 0.5) / n * c[-1]
    j = np.minimum(np.searchsorted(c, u, side="right") - 1, len(L) - 1)
    return p[j] + d[j] * ((u - c[j]) / L[j])[:, None]


EVEN = [even(k) for k in range(4)]


def judge(t, n=400):
    """share of noisy dots whose shape the best possible judge still names, 400 dots of each shape"""
    a, good = AB[t], 0
    v = a * 0.0004 + 1 - a
    for k in range(4):
        x = math.sqrt(a) * draw(k, n, 11 + k) + math.sqrt(1 - a) * noise(21 + k, n)
        p = np.stack([np.exp(-((x[:, None] - math.sqrt(a) * e) ** 2).sum(2) / (2 * v)).sum(1) for e in EVEN], 1)
        good += int((p.argmax(1) == k).sum())
    return good / (4 * n)


# ---------- session 2: the clean guess from one noise level ----------
def guess(k, t, n=400):
    x0, e = draw(k, n, 5), noise(6, n)
    x = math.sqrt(AB[t]) * x0 + math.sqrt(1 - AB[t]) * e
    p = net("main", x, t, k)
    ref = perfect(EVEN[k])(x, t)
    g = (x - math.sqrt(1 - AB[t]) * p) / math.sqrt(AB[t])
    c = EVEN[k].mean(0)
    return {"loss": float(((p - e) ** 2).mean()), "floor": float(((ref - e) ** 2).mean()),
            "miss": float(np.sqrt(((g - x0) ** 2).sum(1)).mean()), "size": float(np.sqrt(((g - c) ** 2).sum(1)).mean()),
            "first": g[:3].tolist()}


# ---------- session 5: 16 x 16 pictures ----------
G = 16


def raster(p, cx, cy, s):
    c = (np.arange(G) + 0.5) / G * 4 - 2
    X, Y = np.meshgrid(c, -c)
    q = np.c_[X.ravel(), Y.ravel()]
    p = p * s + [cx, cy]
    a, d = p[:-1], np.diff(p, axis=0)
    f = np.clip(((q[:, None] - a) * d).sum(2) / (d ** 2).sum(1), 0, 1)
    r = np.sqrt(((q[:, None] - a - f[..., None] * d) ** 2).sum(2)).min(1)
    return np.clip(1 - (r - 0.06) / 0.22, 0, 1)


def bars():
    r, c = np.divmod(np.arange(G * G), G)
    return ((r % 4 < 3) & (c % 2 == 0)).astype(float)


def squeeze(x, k, S):
    m, P = np.array(S["mean"]) / S["scale"], np.array(S["parts"][:k]) / S["scale"]
    return m + ((x - m) @ P.T) @ P


def rms(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


# ---------- session 6 ----------
def near(x, dots, tol=0.05):
    return float((np.sqrt(((x[:, None] - dots) ** 2).sum(2)).min(1) <= tol).mean())


def frames(mode, seed=1, n=200, count=8, scale=2, label=0):
    a, b = noise(seed, n), noise(seed + 1, n)
    out = []
    for i in range(count):
        if mode == "fresh":
            z = noise(seed + 10 + i, n)
        elif mode == "same":
            z = a
        else:
            w = math.radians(6 * i)
            z = math.cos(w) * a + math.sin(w) * b
        out.append(reverse(lambda x, t: guided(x, t, label, scale), z, 50))
    return out


def jump(fr):
    return float(np.mean([np.sqrt(((p - q) ** 2).sum(1)).mean() for p, q in zip(fr, fr[1:])]))


def avg(ms):
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


SCALES, SEEDS = [0, 1, 2, 3, 4, 6, 8, 12], [1, 2, 3, 4, 5]


def main():
    S = load("dfm-squeeze.js")
    out = {"ab": AB[[1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]].tolist()}
    out["real"] = [avg([measure(draw(k, 400, s), k) for s in SEEDS]) for k in range(4)]
    out["judge"] = [judge(t) for t in range(0, 101, 10)]
    out["guess"] = [[guess(k, t) for t in (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)] for k in range(4)]
    out["scale"] = [[avg([measure(make(k, 50, w, seed=s), k) for s in SEEDS]) for w in SCALES] for k in range(4)]
    out["steps"] = {("fresh" if f else "plain"): [[avg([measure(make(k, n, 1, f, s), k) for s in SEEDS]) for n in (2, 3, 5, 10, 20, 50, 100)] for k in range(4)] for f in (False, True)}
    ends = {f: {n: make(0, n, 1, f, 1) for n in (5, 10, 20, 50, 100)} for f in (False, True)}
    out["same_start"] = {("fresh" if f else "plain"): [float(np.sqrt(((ends[f][n] - ends[f][100]) ** 2).sum(1)).mean()) for n in (5, 10, 20, 50)] for f in (False, True)}
    out["two_seeds"] = float(np.sqrt(((make(0, 100, 1, False, 1) - make(0, 100, 1, False, 2)) ** 2).sum(1)).mean())
    out["middle"] = {f"{lo}-{hi}": [avg([measure(middle(k, 8, lo, hi, 50, s), k) for s in SEEDS]) for k in range(4)] for lo, hi in ((20, 50), (0, 50), (20, 100), (51, 100), (0, 19))}
    out["single"] = [make(3, 50, w, f, 1)[:6].tolist() for w in (1, 6) for f in (False, True)]
    R = Rng(77)
    pics = [raster(POLY[i % 4], -.35 + .7 * R(), -.35 + .7 * R(), .7 + .35 * R()) for i in range(200)]
    ks = (2, 4, 8, 16, 32, 64)
    out["squeeze"] = {"test": [float(np.mean([rms(p, squeeze(p, k, S)) for p in pics])) for k in ks],
                      "bars": [rms(bars(), squeeze(bars(), k, S)) for k in ks],
                      "tiny": [rms(raster(POLY[0], .5, .5, .3), squeeze(raster(POLY[0], .5, .5, .3), k, S)) for k in ks],
                      "shapes": [[rms(raster(POLY[j], 0, 0, .9), squeeze(raster(POLY[j], 0, 0, .9), k, S)) for k in ks] for j in range(4)]}
    out["copy"] = {}
    for n in (5, 20, 100, 400):
        d = np.array(W["copy"]["dots"]) if n == 20 else draw(0, n, 31)
        x = reverse(perfect(d), noise(1, 400), 50)
        out["copy"][str(n)] = {"perfect": near(x, d), "chance": near(draw(0, 400, 3), d), "main": near(make(0, 50, 1, seed=1), d)}
    d = np.array(W["copy"]["dots"])
    out["copy"]["net20"] = near(reverse(lambda x, t: net("copy", x, t), noise(1, 400), 50), d)
    out["frames"] = {m: jump(frames(m)) for m in ("fresh", "same", "turn")}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
