"""CIFAR-100 RGB task with a CIFAR ResNet-18 (GroupNorm) for scale_localsgd.py.

Designs: "blocks" (two worker groups on different 10-class blocks sharing local labels 0-9), "null" (one block for
everyone, groups arbitrary), "flip" (null, but group 1 trains on horizontally flipped images: a stable nuisance; random
horizontal-flip augmentation is off in this design so the nuisance survives), "dirichlet" (20 classes, each class's
images spread over workers with Dirichlet(0.1) proportions; groups arbitrary). Pools come from
moe_cifar_fixed.make_pools, so worker, probe, selection and test pools are disjoint as in the CIFAR experiments.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import moe_cifar_fixed as base

_RAW: dict = {}
MEAN = (0.507, 0.487, 0.441)
STD = (0.267, 0.256, 0.276)


def raw(device):
    key = str(device)
    if key not in _RAW:
        root = Path(os.environ["DF_DATA"]) if os.environ.get("DF_DATA") else \
            Path(os.environ.get("DF_DATA_ROOT", "data")) / "cifar100" / "cifar-100-binary"
        out = {}
        for split in ("train", "test"):
            b = torch.frombuffer(bytearray((root / f"{split}.bin").read_bytes()), dtype=torch.uint8).view(-1, 3074)
            out["x" + split[:2]] = b[:, 2:].reshape(-1, 3, 32, 32).contiguous().to(device)
            out["y" + split[:2]] = b[:, 1].long().to(device)
        _RAW[key] = out
    return _RAW[key]


def gn(c):
    return nn.GroupNorm(32 if c % 32 == 0 else 8, c)


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = gn(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = gn(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), gn(cout))

    def forward(self, x):
        y = F.relu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.relu(y + (x if self.short is None else self.short(x)))


class ResNet18(nn.Module):
    def __init__(self, n_out, width=64):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        self.stem = nn.Sequential(nn.Conv2d(3, w[0], 3, 1, 1, bias=False), gn(w[0]), nn.ReLU())
        layers, cin = [], w[0]
        for i, c in enumerate(w):
            for j in range(2):
                layers.append(Block(cin, c, 2 if (j == 0 and i > 0) else 1))
                cin = c
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, n_out)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1))


class Router(nn.Module):
    def __init__(self, big=False):
        super().__init__()
        if big:
            self.net = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(),
                                     nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(),
                                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 2))
        else:
            self.net = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x)


class VisionTask:
    name = "vision"
    default_inner = "sgd"
    default_lrs = [0.003, 0.01, 0.03, 0.1]
    default_bsz = 64

    def __init__(self, design, block_seed, seed, n_workers, device, size="small"):
        self.design, self.device, self.n_workers = design, device, n_workers
        self.width = {"small": 32, "full": 64}[size]
        d = raw(device)
        classes = list(range(100))
        random.Random(block_seed).shuffle(classes)
        rng = random.Random(seed * 1000 + block_seed)
        self.augflip = design != "flip"
        if design == "dirichlet":
            self._dirichlet(classes[:20], rng, d)
            return
        same = design in ("null", "flip")
        blocks = [classes[:10], classes[:10]] if same else [classes[:10], classes[10:20]]
        base.M = n_workers
        base.HOLD_PER_CLASS, base.N_PROBE, base.M_GATE, base.M_SEL = 150, 512, 8, 2000
        base._DATA = {"ytr": d["ytr"].cpu(), "yte": d["yte"].cpu()}
        items, held, test, groups = base.make_pools(blocks, rng)
        base._DATA = None
        self.groups, self.n_out = list(groups), 10
        self.widx = [torch.tensor([e[0] for e in it], device=device) for it in items]
        self.wlab = [torch.tensor([e[1] for e in it], device=device) for it in items]
        self.wflip = [design == "flip" and groups[i] == 1 for i in range(n_workers)]
        self.pidx = torch.tensor([e[0] for e in held["sel"]], device=device)
        self.plab = torch.tensor([e[1] for e in held["sel"]], device=device)
        self.pown = torch.tensor([e[2] for e in held["sel"]], device=device)
        self.cidx = torch.tensor([e[0] for e in held["probe"][:128]], device=device)
        self.tidx = torch.tensor([e[0] for e in test], device=device)
        self.tlab = torch.tensor([e[1] for e in test], device=device)
        self.town = torch.tensor([e[2] for e in test], device=device)

    def _dirichlet(self, classes, rng, d):
        g = torch.Generator().manual_seed(rng.randrange(2**31))
        n, self.n_out = self.n_workers, 20
        self.groups = [i % 2 for i in range(n)]
        self.wflip = [False] * n
        widx, wlab, pidx, plab, cidx, tidx, tlab = [[] for _ in range(n)], [[] for _ in range(n)], [], [], [], [], []
        for local, cls in enumerate(classes):
            idx = (d["ytr"].cpu() == cls).nonzero().squeeze(1)
            idx = idx[torch.randperm(len(idx), generator=g)].tolist()
            hold, rest = idx[:150], idx[150:]
            pidx += hold[:100]
            plab += [local] * 100
            cidx += hold[100:107]
            share = torch.distributions.Dirichlet(torch.full((n,), 0.1)).sample()
            cuts = (torch.cumsum(share, 0) * len(rest)).long().tolist()
            start = 0
            for w in range(n):
                part = rest[start:cuts[w]]
                widx[w] += part
                wlab[w] += [local] * len(part)
                start = cuts[w]
            te = (d["yte"].cpu() == cls).nonzero().squeeze(1).tolist()
            tidx += te
            tlab += [local] * len(te)
        for w in range(n):
            if not widx[w]:
                widx[w], wlab[w] = [pidx[0]], [plab[0]]
        self.widx = [torch.tensor(v, device=self.device) for v in widx]
        self.wlab = [torch.tensor(v, device=self.device) for v in wlab]
        self.pidx, self.plab = torch.tensor(pidx, device=self.device), torch.tensor(plab, device=self.device)
        self.pown = torch.zeros_like(self.plab)
        self.cidx = torch.tensor(cidx[:128], device=self.device)
        self.tidx, self.tlab = torch.tensor(tidx, device=self.device), torch.tensor(tlab, device=self.device)
        self.town = torch.zeros_like(self.tlab)

    def _img(self, idx, split="tr"):
        x = raw(self.device)["x" + split][idx].float() / 255.0
        mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        return (x - mean) / std

    def _augment(self, x, gen):
        b = x.shape[0]
        pad = F.pad(x, (4, 4, 4, 4))
        ar = torch.arange(32, device=self.device)
        oy = torch.randint(0, 9, (b,), generator=gen, device=self.device)
        ox = torch.randint(0, 9, (b,), generator=gen, device=self.device)
        rows = (oy[:, None] + ar[None, :])[:, None, :, None]
        cols = (ox[:, None] + ar[None, :])[:, None, None, :]
        out = pad[torch.arange(b, device=self.device)[:, None, None, None],
                  torch.arange(3, device=self.device)[None, :, None, None], rows, cols]
        if self.augflip:
            flip = torch.rand(b, generator=gen, device=self.device) < 0.5
            out = torch.where(flip[:, None, None, None], out.flip(-1), out)
        return out

    def model(self):
        return ResNet18(self.n_out, self.width).to(self.device)

    def router(self):
        return Router(os.environ.get("DF_ROUTER", "small") == "big").to(self.device)

    def train_batch(self, worker, gen, bsz):
        sel = torch.randint(0, len(self.widx[worker]), (bsz,), generator=gen, device=self.device)
        x = self._img(self.widx[worker][sel])
        if self.wflip[worker]:
            x = x.flip(-1)
        return self._augment(x, gen), self.wlab[worker][sel]

    def loss(self, model, batch):
        return F.cross_entropy(model(batch[0]), batch[1])

    def example_loss(self, model, batch):
        return F.cross_entropy(model(batch[0]), batch[1], reduction="none")

    def example_score(self, model, batch):
        return (model(batch[0]).argmax(1) == batch[1]).float()

    def probe_batch(self, gen, m):
        sel = torch.randperm(len(self.pidx), generator=gen, device=self.device)[:m]
        return (self._img(self.pidx[sel]), self.plab[sel]), self.pown[sel]

    def router_inputs(self, batch):
        return batch[0]

    def router_batch(self, worker, gen, bsz):
        return self.train_batch(worker, gen, bsz)[0]

    def cluster_inputs(self):
        return (self._img(self.cidx),)

    def features_logits(self, model, x):
        h = F.adaptive_avg_pool2d(model.layers(model.stem(x)), 1).flatten(1)
        return h, model.fc(h)

    def model_outputs(self, model, batch):
        return F.log_softmax(model(batch[0]), 1)

    def test_batches(self):
        out = []
        for s in range(0, len(self.tidx), 500):
            out.append(((self._img(self.tidx[s:s + 500], "te"), self.tlab[s:s + 500]), self.town[s:s + 500]))
        return out

    def metrics(self, scores):
        res = {"acc": scores.mean().item()}
        for g in (0, 1):
            m = self.town == g
            if m.any():
                res[f"acc_g{g}"] = scores[m].mean().item()
        return res


def make_task(design, block_seed, seed, n_workers, device, size="small"):
    return VisionTask(design, block_seed, seed, n_workers, device, size)
