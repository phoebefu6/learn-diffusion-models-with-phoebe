"""Train the small diffusion model behind the pages and write its weights to assets/dfm-weights.js.

    python3 materials/dfm_train.py            (needs torch; about a minute and a half on a laptop)

One data point is one dot (two numbers). Four shapes, one label each. The label is dropped for 1 training
dot in 10, which is what makes classifier-free guidance possible with one network.
Two networks are trained: "main" on an endless supply of fresh dots, "copy" on 20 fixed dots of the ring.
Weights are rounded to 5 significant digits before shipping. Every published number uses the rounded ones.
"""
import json
import math
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "assets", "dfm-weights.js")
T, HID, NTIME, SEED = 100, 64, 16, 7
SHAPES = ["ring", "square", "triangle", "wave"]


def polyline(name):
    if name == "ring":
        pts = [(1.2 * math.cos(2 * math.pi * i / 240), 1.2 * math.sin(2 * math.pi * i / 240)) for i in range(241)]
    elif name == "square":
        pts = [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]
    elif name == "triangle":
        pts = [(1.45 * math.cos(math.pi * (0.5 + 2 * i / 3)), 1.45 * math.sin(math.pi * (0.5 + 2 * i / 3)) - 0.2) for i in range(4)]
    else:
        pts = [(-1.7 + 3.4 * i / 240, 0.7 * math.sin(2 * math.pi * i / 240 * 1.5)) for i in range(241)]
    return torch.tensor(pts, dtype=torch.float64)


POLY = [polyline(s) for s in SHAPES]


def on_shape(k, n, g, jitter=0.02):
    p = POLY[k]
    d = (p[1:] - p[:-1]).norm(dim=1)
    c = torch.cat([torch.zeros(1, dtype=torch.float64), d.cumsum(0)])
    u = torch.rand(n, generator=g, dtype=torch.float64) * c[-1]
    i = torch.searchsorted(c, u, right=True).clamp(1, len(d)) - 1
    f = ((u - c[i]) / d[i]).unsqueeze(1)
    return p[i] * (1 - f) + p[i + 1] * f + jitter * torch.randn(n, 2, generator=g, dtype=torch.float64)


BETA = torch.linspace(0.001, 0.2, T, dtype=torch.float64)
AB = torch.cumprod(1 - BETA, 0)


def features(t):
    """t runs from 1 to T. Eight sines and eight cosines."""
    k = torch.arange(NTIME // 2, dtype=torch.float32)
    a = (t.float().unsqueeze(1) / T) * math.pi * torch.pow(2.0, k) / 2
    return torch.cat([torch.sin(a), torch.cos(a)], 1)


class Net(nn.Module):
    def __init__(self, labels):
        super().__init__()
        n = 2 + NTIME + labels
        self.l = nn.ModuleList([nn.Linear(n, HID), nn.Linear(HID, HID), nn.Linear(HID, HID), nn.Linear(HID, 2)])

    def forward(self, h):
        for m in self.l[:-1]:
            h = torch.nn.functional.silu(m(h))
        return self.l[-1](h)


def train(kind, steps, batch):
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    labels = 5 if kind == "main" else 0
    net = Net(labels)
    ema = Net(labels)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    fixed = on_shape(0, 20, g) if kind == "copy" else None
    pool = [on_shape(k, 200000, g).float() for k in range(4)] if kind == "main" else None
    hist = []
    for s in range(steps):
        for q in opt.param_groups:
            q["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * s / steps)) + 1e-5
        if kind == "main":
            y = torch.arange(batch) % 4
            x0 = torch.empty(batch, 2)
            for k in range(4):
                m = y == k
                x0[m] = pool[k][torch.randint(200000, (int(m.sum()),), generator=g)]
            lab = torch.where(torch.rand(batch, generator=g) < 0.1, torch.tensor(4), y)
            extra = torch.nn.functional.one_hot(lab, 5).float()
        else:
            x0 = fixed[torch.randint(20, (batch,), generator=g)].float()
            extra = torch.zeros(batch, 0)
        t = torch.randint(1, T + 1, (batch,), generator=g)
        a = AB[t - 1].float().unsqueeze(1)
        e = torch.randn(batch, 2, generator=g)
        xt = a.sqrt() * x0 + (1 - a).sqrt() * e
        loss = ((net(torch.cat([xt, features(t), extra], 1)) - e) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, 0.002 if s > 500 else 0.05)
        hist.append(loss.item())
        if s % 2000 == 0:
            print(kind, s, round(sum(hist[-200:]) / len(hist[-200:]), 4), file=sys.stderr)
    curve = [round(sum(hist[max(0, i - 100):i + 100]) / len(hist[max(0, i - 100):i + 100]), 4) for i in range(0, steps, steps // 40)]
    r5 = lambda v: float(f"{v:.5g}")
    out = {"layers": [{"w": [[r5(v) for v in row] for row in m.weight.tolist()], "b": [r5(v) for v in m.bias.tolist()]} for m in ema.l],
           "loss": curve, "steps": steps, "batch": batch}
    if fixed is not None:
        out["dots"] = [[r5(v) for v in row] for row in fixed.tolist()]
    return out


if __name__ == "__main__":
    data = {"T": T, "main": train("main", 20000, 1024), "copy": train("copy", 12000, 512)}
    js = ("/* The two small networks, trained by dfm_train.py with seed 7. Generated: do not edit. */\n"
          "(function (r) { var W = " + json.dumps(data, separators=(",", ":")) + ";\n"
          "if (typeof module !== \"undefined\" && module.exports) module.exports = W; else r.DFM_WEIGHTS = W; })(typeof window !== \"undefined\" ? window : this);\n")
    open(OUT, "w").write(js)
    print("wrote", os.path.normpath(OUT), len(js), "bytes", file=sys.stderr)
