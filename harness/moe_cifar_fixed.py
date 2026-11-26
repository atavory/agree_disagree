"""The K-select decision on CIFAR-100 with disjoint pools.

Setup: probe, gate-train and selection pools are disjoint held-out TRAIN
images and test is the TEST split (asserted); every candidate (spectral K, random partitions, the true partition) is
served by the same learned linear gate; expert ~1.7M params; clustering probe N=128; overheads logged.
Design "blocks": two worker groups train on different 10-class blocks with local labels 0-9.
Design "null": all workers on one block, groups arbitrary. Decision at the final sync.

Run directly with Python; env DF_OUT, DF_PROCS, DF_SMOKE, DF_DATA.
"""

from __future__ import annotations

import json
import os
import random
import time
from multiprocessing import get_context
from pathlib import Path

import torch
import torch.nn.functional as F

M, B, BUDGET, N_PROBE, M_GATE, M_SEL, C_K, EPS = 16, 64, 256, 128, 512, 512, 0.005, 0.01
HOLD_PER_CLASS = 150
_DATA: dict | None = None


def rgb32() -> bool:
    return os.environ.get("DF_RES", "16gray") == "32rgb"


def load_split(path: Path):
    raw = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8).view(-1, 3074)
    img = raw[:, 2:].float().view(-1, 3, 32, 32) / 255.0
    if not rgb32():
        img = F.avg_pool2d(img.mean(1, keepdim=True), 2)
    return (img - 0.45) / 0.25, raw[:, 1].long()


def data() -> dict:
    global _DATA
    if _DATA is None:
        root = Path(os.environ.get("DF_DATA", "data/cifar100/cifar-100-binary"))
        xtr, ytr = load_split(root / "train.bin")
        xte, yte = load_split(root / "test.bin")
        _DATA = {"xtr": xtr, "ytr": ytr, "xte": xte, "yte": yte}
    return _DATA


def setup_device() -> None:
    """With DF_DEVICE=cuda, put this worker process on a GPU (processes spread over the visible GPUs by pid) and
    move the cached data there; otherwise stay on CPU. Call inside run_case, never in the parent before forking."""
    if os.environ.get("DF_DEVICE", "cpu") != "cuda" or not torch.cuda.is_available():
        return
    dev = torch.device("cuda", os.getpid() % torch.cuda.device_count())
    torch.cuda.set_device(dev)
    torch.set_default_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    d = data()
    for k in list(d):
        d[k] = d[k].to(dev)


def generator(seed: int) -> torch.Generator:
    return torch.Generator(device=torch.empty(0).device).manual_seed(seed)


def net() -> torch.nn.Module:
    c_in, flat_dim = (3, 2048) if rgb32() else (1, 512)
    return torch.nn.Sequential(
        torch.nn.Conv2d(c_in, 32, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(64, 128, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2), torch.nn.Flatten(),
        torch.nn.Linear(flat_dim, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 1024), torch.nn.ReLU(),
        torch.nn.Linear(1024, 10))


def avg(models):
    out = [p.detach().clone() for p in models[0].parameters()]
    for mdl in models[1:]:
        for o, p in zip(out, mdl.parameters()):
            o += p.detach()
    model = net()
    with torch.no_grad():
        for p, o in zip(model.parameters(), out):
            p.copy_(o / len(models))
    return model


def make_pools(blocks, rng):
    d = data()
    worker_idx, held = [[] for _ in range(M)], {"probe": [], "gate": [], "sel": []}
    groups = [i % 2 for i in range(M)]
    owners: dict[int, tuple[int, list[int]]] = {}
    for g, block in enumerate(blocks):
        for local, cls in enumerate(block):
            owners.setdefault(cls, (local, []))[1].append(g)
    test = []
    for cls, (local, gs) in owners.items():
        idx = (d["ytr"] == cls).nonzero().squeeze(1).tolist()
        rng.shuffle(idx)
        members = [i for i in range(M) if groups[i] in gs]
        for j, ex in enumerate(idx[HOLD_PER_CLASS:]):
            worker_idx[members[j % len(members)]].append((ex, local))
        for ex in idx[:HOLD_PER_CLASS]:
            held[rng.choice(["probe", "gate", "sel"])].append((ex, local, rng.choice(gs)))
        test += [(ex, local, rng.choice(gs)) for ex in (d["yte"] == cls).nonzero().squeeze(1).tolist()]
    for key in held:
        rng.shuffle(held[key])
    held["probe"], held["gate"], held["sel"] = held["probe"][:N_PROBE], held["gate"][:M_GATE], held["sel"][:M_SEL]
    ids = {k: {e[0] for e in v} for k, v in held.items()}
    assert not (ids["probe"] & ids["gate"]) and not (ids["probe"] & ids["sel"]) and not (ids["gate"] & ids["sel"])
    assert not set().union(*ids.values()) & {e[0] for w in worker_idx for e in w}
    return worker_idx, held, test, groups


def tensors(items, split):
    d = data()
    x = d["xtr"] if split == "train" else d["xte"]
    idx = torch.tensor([e[0] for e in items])
    return x[idx], torch.tensor([e[1] for e in items]), torch.tensor([e[2] for e in items]) if len(items[0]) > 2 else None


def train_worker(model, items, steps, gen):
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    x, y, _ = tensors(items, "train")
    for _ in range(steps):
        sel = torch.randint(0, len(x), (B,), generator=gen)
        opt.zero_grad()
        F.cross_entropy(model(x[sel]), y[sel]).backward()
        opt.step()
    return model


def spectral(models, xp, k):
    with torch.no_grad():
        out = torch.stack([mdl(xp) for mdl in models])
    out = out - out.mean(2, keepdim=True)
    u = (out - out.mean(0, keepdim=True)).reshape(M, -1)
    if not torch.isfinite(u).all():
        return [0] * M
    try:
        _, vecs = torch.linalg.eigh(u @ u.T)
    except RuntimeError:
        return [0] * M
    emb = vecs[:, -(k - 1):] if k > 2 else vecs[:, -1:]
    if k == 2:
        return (emb[:, 0] > 0).long().tolist()
    best, best_cost = None, float("inf")
    for rs in range(8):
        g = generator(rs)
        cent = emb[torch.randperm(M, generator=g)[:k]]
        for _ in range(30):
            lab = torch.cdist(emb, cent).argmin(1)
            cent = torch.stack([emb[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
        cost = ((emb - cent[lab]) ** 2).sum().item()
        if cost < best_cost:
            best, best_cost = lab.tolist(), cost
    return best


def evaluate(partition, workers, feats, pools):
    clusters = sorted(set(partition))
    experts = [avg([w for w, p in zip(workers, partition) if p == c]) for c in clusters]
    with torch.no_grad():
        logits = {k: torch.stack([e(pools[k][0]) for e in experts]) for k in ("gate", "sel", "test")}
    if len(experts) == 1:
        acc = {k: (logits[k][0].argmax(1) == pools[k][1]).float().mean().item() for k in ("sel", "test")}
        return {"k": 1, **acc, "sel_conf": acc["sel"], "test_conf": acc["test"], "test_oracle": acc["test"]}
    ce = torch.stack([F.cross_entropy(lg, pools["gate"][1], reduction="none") for lg in logits["gate"]])
    target = ce.argmin(0)
    gate = torch.nn.Linear(feats["gate"].shape[1], len(experts))
    opt = torch.optim.Adam(gate.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(150):
        opt.zero_grad()
        F.cross_entropy(gate(feats["gate"]), target).backward()
        opt.step()
    res = {"k": len(experts)}
    with torch.no_grad():
        for k in ("sel", "test"):
            for tag, route in (("", gate(feats[k]).argmax(1)),
                               ("_conf", torch.softmax(logits[k], 2).max(2).values.argmax(0))):
                pred = logits[k][route, torch.arange(len(route))].argmax(1)
                res[k + tag] = (pred == pools[k][1]).float().mean().item()
        best = torch.stack([(lg.argmax(1) == pools["test"][1]).float() for lg in logits["test"]]).max(0).values
        res["test_oracle"] = best.mean().item()
    return res


def run_case(case: dict) -> dict:
    torch.set_num_threads(1)
    rng = random.Random(case["seed"] * 1000 + case["block_seed"])
    gen = torch.Generator().manual_seed(case["seed"])
    torch.manual_seed(case["seed"])
    classes = list(range(100))
    random.Random(case["block_seed"]).shuffle(classes)
    blocks = [classes[:10], classes[10:20]] if case["design"] == "blocks" else [classes[:10], classes[:10]]
    worker_items, held, test, groups = make_pools(blocks, rng)
    common = net()
    h = case["h"]
    for _ in range(BUDGET // h):
        workers = [train_worker(avg([common]), worker_items[i], h, gen) for i in range(M)]
        common = avg(workers)
    pools = {"probe": tensors(held["probe"], "train"), "gate": tensors(held["gate"], "train"),
             "sel": tensors(held["sel"], "train"), "test": tensors(test, "test")}
    feat_net = torch.nn.Sequential(*list(common.children())[:-1])
    with torch.no_grad():
        feats = {k: feat_net(pools[k][0]) for k in ("gate", "sel", "test")}
    cands = {"fedavg": [0] * M, "oracle_partition": groups}
    for k in (2, 4, 8, 16):
        cands[f"spectral_k{k}"] = spectral(workers, pools["probe"][0], k) if k < M else list(range(M))
    prng = random.Random(case["seed"] + 77)
    for r in range(32):
        perm = list(range(M))
        prng.shuffle(perm)
        cands[f"random_{r}"] = [1 if i in perm[: M // 2] else 0 for i in range(M)]
    results = {name: evaluate(part, workers, feats, pools) for name, part in cands.items()}
    def select(names, tag):
        score = lambda r: r["sel" + tag] - C_K * (r["k"] - 1)
        best = max(names, key=lambda n: score(results[n]))
        return best if score(results[best]) > score(results["fedavg"]) + EPS else "fedavg"

    spec = ["fedavg"] + [n for n in results if n.startswith("spectral")]
    rand = ["fedavg"] + [n for n in results if n.startswith("random")]
    picks, test_acc = {}, {}
    for tag, label in (("", "gate"), ("_conf", "conf")):
        for menu, names in (("spectral", spec), ("random32", rand), ("all", spec + rand[1:])):
            pick = select(names, tag)
            picks[f"{menu}_{label}"] = pick
            test_acc[f"{menu}_{label}"] = results[pick]["test" + tag]
        test_acc[f"oracle_partition_{label}"] = results["oracle_partition"]["test" + tag]
    n_dec = 5 * (M_GATE + M_SEL) * 2.5
    out = {**case, "groups_true": groups, "results": results, "picks": picks,
           "test": test_acc, "fedavg_test": results["fedavg"]["test"],
           "params": sum(p.numel() for p in common.parameters()),
           "r_c_round": N_PROBE / (3 * h * B), "r_c_run": N_PROBE / (3 * h * B) / (BUDGET // h),
           "r_m": N_PROBE * 10 / sum(p.numel() for p in common.parameters()),
           "r_l_run_menu5": n_dec / (3 * M * BUDGET * B), "r_l_run_menu37": n_dec * 37 / 5 / (3 * M * BUDGET * B)}
    return out


def main() -> None:
    out = Path(os.environ.get("DF_OUT", "runs"))
    out.mkdir(parents=True, exist_ok=True)
    smoke = os.environ.get("DF_SMOKE") == "1"
    data()
    cases = [{"design": dz, "h": h, "block_seed": bs, "seed": s}
             for dz in ("blocks", "null") for h in ((16,) if smoke else (16, 64))
             for bs in ((1,) if smoke else (1, 2, 3, 4, 5)) for s in ((1,) if smoke else (1, 2, 3))]
    t0 = time.time()
    with get_context("fork").Pool(int(os.environ.get("DF_PROCS", "40"))) as pool, open(out / "results.jsonl", "w") as fh:
        for i, row in enumerate(pool.imap_unordered(run_case, cases), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"case {i}/{len(cases)} at {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
