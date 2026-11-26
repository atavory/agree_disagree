"""MovieLens-1M ranking task (two-tower recommender, no user-ID table) for scale_localsgd.py.

Data: $DF_DATA_ROOT/ml1m/*.npy written by data/prep_ml1m.py (default root ./data).
Implicit feedback; users split once (fixed seed) into disjoint train / probe / test users (80/10/10). Probe and test
users are leave-last-out with 100 sampled negatives; every train-user position after the first 5 is a training example.

Designs (worker i is in group i % 2 in all of them):
  blocks    group g's workers hold disjoint, even shares of the train users in genre-taste cluster g (shuffled by
            block_seed). Owner = taste cluster.
  null      train users split at random over all workers by block_seed; groups carry no meaning. Owner = taste cluster.
  conflict  a SYNTHETIC conflict, the ranking analogue of vision "blocks" (two groups sharing label indices with
            different meanings). Train users are split at random exactly as in null. Group-1 users (odd workers, and a
            random half of the probe and test users) see every item ID through a fixed random permutation pi without
            fixed points: histories, targets, negatives and candidates. pi and the probe/test halves are seeded by
            block_seed. Genres follow the ID, so item k's embedding and genre vector must serve movie k for group 0 and
            movie pi^-1(k) for group 1, and the genre histogram in user_feat is computed from the IDs the user sees.
            Owner = group. Nothing in the real data motivates pi; it exists to create conflict on purpose.
The data never depends on `seed`; model and router weights use torch's global RNG, as in scale_vision.py, so the
harness seeds them.

Batches are tuples of tensors sharing dim 0:
  train: (hist [B,50] long, hist_mask [B,50] bool, user_feat [B,48] float, pos_item [B] long, neg_items [B,4] long)
  eval:  (hist, hist_mask, user_feat, cand_items [B,101] long, target_index [B] long); the target is candidate 0.
Histories are right-aligned (most recent last) and padded with item 0 where hist_mask is False. user_feat is gender
one-hot (2), age bucket one-hot (7), occupation one-hot (21) and the genre histogram of the batch's history (18, sums
to 1).
Training loss: sampled-softmax cross-entropy of the positive against its 4 uniform negatives (a negative equal to the
positive is masked). Evaluation batches use cross-entropy over the 101 candidates; NDCG@10 and HR@10 count score ties
against the target.
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HIST, N_NEG, N_GENRES, N_DEMO, TOPK, CHUNK, N_CLUSTER = 50, 4, 18, 30, 10, 256, 128
N_FEAT = N_DEMO + N_GENRES
SIZES = {"small": (64, 256), "full": (128, 512), "large": (256, 1024), "xlarge": (512, 2048)}
DESIGNS = ("blocks", "null", "conflict")
_RAW: dict = {}


def data_dir() -> Path:
    return Path(os.environ.get("DF_DATA_ROOT", "data")) / "ml1m"


def _user_feat(r, users, hist, mask):
    g = (r["genres"][hist] * mask.unsqueeze(-1)).sum(1)
    return torch.cat([r["demo"][users], g / g.sum(1, keepdim=True).clamp(min=1e-12)], 1)


# Worker-data mixing (DF_MIX = m, conflict design only): each training example a worker draws is shown through the
# other group's view with probability m, so group separability shrinks by (1 - 2m); m = 0 (default) is bit-identical.
MIX = float(os.environ.get("DF_MIX", "0"))

# Router-information sweep (DF_RT_K): the router's genre profile uses only the k most recent history items (k = 0:
# demographics only). The model's own user features are unchanged.
RT_K = int(os.environ.get("DF_RT_K", str(HIST)))


def _router_feat(r, hist, mask, feat):
    if RT_K >= HIST:
        return feat
    keep = mask & (torch.arange(HIST, device=hist.device) >= HIST - RT_K)
    g = (r["genres"][hist] * keep.unsqueeze(-1)).sum(1)
    return torch.cat([feat[:, :N_DEMO], g / g.sum(1, keepdim=True).clamp(min=1e-12)], 1)


def raw(device):
    key = str(device)
    if key not in _RAW:
        d = data_dir()
        a = {p.stem: np.load(p, allow_pickle=False) for p in d.glob("*.npy")}

        def t(x, dtype=torch.long):
            return torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=dtype)

        r = {"seq": t(a["seq_items"]), "genres": t(a["item_genres"], torch.float32),
             "demo": t(a["user_demo"], torch.float32), "cluster": t(a["user_cluster"]),
             "ex_flat": t(a["train_ex_flat"]), "ex_user": t(a["train_ex_user"]), "ex_hlen": t(a["train_ex_hlen"]),
             "np_ex_user": a["train_ex_user"].astype(np.int64), "np_cluster": a["user_cluster"].astype(np.int64),
             "np_train_users": np.flatnonzero(a["user_split"] == 0)}
        for name in ("probe", "test"):
            users, hist, hlen = t(a[f"{name}_users"]), t(a[f"{name}_hist"]), t(a[f"{name}_hlen"])
            mask = torch.arange(HIST, device=device) >= (HIST - hlen)[:, None]
            cands = torch.cat([t(a[f"{name}_target"])[:, None], t(a[f"{name}_negs"])], 1)
            r[name] = (hist, mask, _user_feat(r, users, hist, mask), cands, torch.zeros_like(users))
            r[name + "_users"], r[name + "_owner"] = users, r["cluster"][users]
        r["cluster_sel"] = t(np.random.default_rng(0).permutation(len(a["probe_users"]))[:N_CLUSTER])
        _RAW[key] = r
    return _RAW[key]


class TwoTower(nn.Module):
    """Item vector = embedding + genre projection; user vector = MLP(masked mean of history item vectors, user
    features); score = dot product. The genre table is a non-persistent buffer: data, outside parameters and
    state_dict."""

    def __init__(self, item_genres, dim, hidden):
        super().__init__()
        self.item_emb = nn.Parameter(torch.randn(item_genres.shape[0], dim) * dim ** -0.5)
        self.genre_proj = nn.Linear(N_GENRES, dim, bias=False)
        self.user_mlp = nn.Sequential(nn.Linear(dim + N_FEAT, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        self.register_buffer("item_genres", item_genres, persistent=False)
        self.to(item_genres.device)

    def item_table(self):
        return self.item_emb + self.genre_proj(self.item_genres)

    def forward(self, hist, mask, feat, items):
        table = self.item_table()
        m = mask.unsqueeze(-1).to(table.dtype)
        user = self.user_mlp(torch.cat([(table[hist] * m).sum(1) / m.sum(1).clamp(min=1.0), feat], 1))
        return (table[items] * user.unsqueeze(1)).sum(-1)


class Router(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEAT, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x)


def ndcg_from_rank(rank):
    return torch.where(rank < TOPK, 1.0 / torch.log2(rank.to(torch.float32) + 2.0), 0.0)


def rank_from_logits(logits, target):
    t = logits.gather(1, target.unsqueeze(1))
    return (logits > t).sum(1) + (logits == t).sum(1) - 1


class RankTask:
    name = "rank"
    default_inner = "adam"
    default_lrs = [1e-4, 1e-3, 1e-2]
    default_bsz = 256

    def __init__(self, design, block_seed, seed, n_workers, device, size="small"):
        if design not in DESIGNS:
            raise ValueError(f"unknown design {design!r}; expected one of {DESIGNS}")
        if size not in SIZES:
            raise ValueError(f"unknown size {size!r}; expected one of {sorted(SIZES)}")
        if design != "null" and n_workers < 2:
            raise ValueError(f"design {design!r} needs at least two workers")
        self.design, self.block_seed, self.seed, self.n_workers, self.size = design, block_seed, seed, n_workers, size
        self.device = torch.device(device)
        self.dim, self.hidden = SIZES[size]
        r = self._r = raw(self.device)
        self.n_items = r["genres"].shape[0]
        self.groups = [i % 2 for i in range(n_workers)]
        rng = np.random.default_rng(block_seed)
        users, cl = r["np_train_users"], r["np_cluster"]
        if design == "blocks":
            parts = [None] * n_workers
            for g in (0, 1):
                ws = [i for i in range(n_workers) if self.groups[i] == g]
                for w, p in zip(ws, np.array_split(rng.permutation(users[cl[users] == g]), len(ws))):
                    parts[w] = np.sort(p)
        else:
            parts = [np.sort(p) for p in np.array_split(rng.permutation(users), n_workers)]
        self.worker_users = parts
        owner = np.full(len(cl), -1)
        for w, p in enumerate(parts):
            owner[p] = w
        ex_worker = owner[r["np_ex_user"]]
        self.worker_examples = [torch.from_numpy(np.flatnonzero(ex_worker == w)).to(self.device)
                                for w in range(n_workers)]
        self.item_perm = None
        if design == "conflict":
            prng, ident = np.random.default_rng([block_seed, 1]), np.arange(self.n_items)
            perm = prng.permutation(self.n_items)
            while (perm == ident).any():
                perm = prng.permutation(self.n_items)
            self.item_perm = torch.from_numpy(perm).to(self.device)
        self.worker_perm = [self.item_perm if g == 1 else None for g in self.groups]
        grng = np.random.default_rng([block_seed, 2])
        self.probe, self.probe_owner = self._eval_set("probe", grng)
        self.test, self.test_owner = self._eval_set("test", grng)
        self.cluster_batch = tuple(x[r["cluster_sel"]] for x in self.probe)
        self.test_chunks = [(tuple(x[s:s + CHUNK] for x in self.test), self.test_owner[s:s + CHUNK])
                            for s in range(0, len(self.test_owner), CHUNK)]

    def _eval_set(self, name, grng):
        r = self._r
        if self.item_perm is None:
            return r[name], r[name + "_owner"]
        users = r[name + "_users"]
        group = np.zeros(len(users), np.int64)
        group[grng.permutation(len(users))[:len(users) // 2]] = 1
        owner = torch.from_numpy(group).to(self.device)
        hist, mask, _, cands, target = r[name]
        flip = (owner == 1)[:, None]
        hist = torch.where(mask & flip, self.item_perm[hist], hist)
        cands = torch.where(flip, self.item_perm[cands], cands)
        return (hist, mask, _user_feat(r, users, hist, mask), cands, target), owner

    def model(self):
        return TwoTower(self._r["genres"], self.dim, self.hidden)

    def router(self):
        return Router().to(self.device)

    def _examples(self, worker, gen, bsz):
        r, idx, perm = self._r, self.worker_examples[worker], self.worker_perm[worker]
        ex = idx[torch.randint(len(idx), (bsz,), generator=gen, device=self.device)]
        flat, hlen, users = r["ex_flat"][ex], r["ex_hlen"][ex], r["ex_user"][ex]
        ar = torch.arange(HIST, device=self.device)
        mask = ar >= (HIST - hlen)[:, None]
        hist, pos = r["seq"][(flat[:, None] - HIST + ar).clamp(min=0)], r["seq"][flat]
        if MIX > 0 and self.item_perm is not None:
            use = (torch.rand(bsz, generator=gen, device=self.device) < MIX) ^ (perm is not None)
            hist = torch.where(use[:, None], self.item_perm[hist], hist)
            pos = torch.where(use, self.item_perm[pos], pos)
        elif perm is not None:
            hist, pos = perm[hist], perm[pos]
        hist = torch.where(mask, hist, 0)
        return hist, mask, _user_feat(r, users, hist, mask), pos

    def train_batch(self, worker, gen, bsz):
        hist, mask, feat, pos = self._examples(worker, gen, bsz)
        neg = torch.randint(self.n_items, (bsz, N_NEG), generator=gen, device=self.device)
        if self.worker_perm[worker] is not None:
            neg = self.worker_perm[worker][neg]
        return hist, mask, feat, pos, neg

    def _logits(self, model, batch):
        hist, mask, feat, a, b = batch
        if a.dim() == 2:
            return model(hist, mask, feat, a), b
        logits = model(hist, mask, feat, torch.cat([a.unsqueeze(1), b], 1))
        hit = torch.cat([torch.zeros_like(b[:, :1], dtype=torch.bool), b == a.unsqueeze(1)], 1)
        return logits.masked_fill(hit, torch.finfo(logits.dtype).min), torch.zeros_like(a)

    def example_loss(self, model, batch):
        return F.cross_entropy(*self._logits(model, batch), reduction="none")

    def loss(self, model, batch):
        return self.example_loss(model, batch).mean()

    def example_score_mix2(self, model0, model1, w0, batch):
        """NDCG@10 per row from the mixed logits w0 * logits_0 + (1 - w0) * logits_1 (w0 per row), evaluation batches."""
        l0, tgt = self._logits(model0, batch)
        l1, _ = self._logits(model1, batch)
        return ndcg_from_rank(rank_from_logits(w0[:, None] * l0 + (1 - w0[:, None]) * l1, tgt))

    def rank_of_target(self, model, batch):
        return rank_from_logits(*self._logits(model, batch))

    def hit_at_10(self, model, batch):
        return (self.rank_of_target(model, batch) < TOPK).float()

    def example_score(self, model, batch):
        if batch[3].dim() == 2:
            return ndcg_from_rank(self.rank_of_target(model, batch))
        return -self.example_loss(model, batch)

    def probe_batch(self, gen, m):
        n = len(self.probe_owner)
        if m <= n:
            sel = torch.randperm(n, generator=gen, device=self.device)[:m]
        else:
            sel = torch.randint(n, (m,), generator=gen, device=self.device)
        return tuple(x[sel] for x in self.probe), self.probe_owner[sel]

    def router_inputs(self, batch):
        return _router_feat(self._r, batch[0], batch[1], batch[2])

    def router_batch(self, worker, gen, bsz):
        hist, mask, feat, _ = self._examples(worker, gen, bsz)
        return _router_feat(self._r, hist, mask, feat)

    def cluster_inputs(self):
        return self.cluster_batch

    def model_outputs(self, model, batch):
        return F.log_softmax(self._logits(model, batch)[0], 1)

    def test_batches(self):
        return list(self.test_chunks)

    def metrics(self, scores):
        own = self.test_owner.to(scores.device)
        if scores.shape != own.shape:
            raise ValueError(f"expected one NDCG@10 per test user ({tuple(own.shape)}), got {tuple(scores.shape)}")
        scores = scores.float()
        res = {"ndcg10": scores.mean().item(), "hr10": (scores > 0).float().mean().item()}
        for g in (0, 1):
            s = scores[own == g]
            res[f"ndcg10_g{g}"], res[f"hr10_g{g}"] = s.mean().item(), (s > 0).float().mean().item()
        return res


def make_task(design: str, block_seed: int, seed: int, n_workers: int, device, size: str = "small") -> RankTask:
    return RankTask(design, block_seed, seed, n_workers, device, size)


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _check_partition(task):
    r = task._r
    users, cl = r["np_train_users"], r["np_cluster"]
    every = np.concatenate(task.worker_users)
    _check(len(every) == len(np.unique(every)), "worker user sets overlap")
    _check(np.array_equal(np.sort(every), users), "worker user sets do not cover the train users")
    for w, p in enumerate(task.worker_users):
        if task.design == "blocks":
            _check((cl[p] == task.groups[w]).all(), f"worker {w} holds users outside cluster {task.groups[w]}")
        ex_users = r["np_ex_user"][task.worker_examples[w].cpu().numpy()]
        _check(np.isin(ex_users, p).all() and np.isin(p, ex_users).all(), f"worker {w} examples do not match users")
    sizes = [(len(p), len(e), int((cl[p] == 0).sum())) for p, e in zip(task.worker_users, task.worker_examples)]
    print(f"[{task.design}] groups {task.groups}; per worker (users, examples, cluster-0 users): {sizes}")


def _check_interface(task):
    dev, n_items = task.device, task.n_items

    def on(x, shape, dtype):
        _check(x.device == dev and tuple(x.shape) == shape and x.dtype == dtype,
               f"got {x.device} {tuple(x.shape)} {x.dtype}, want {dev} {shape} {dtype}")

    gen = torch.Generator(device=dev).manual_seed(1)
    model, router = task.model(), task.router()
    bufs = dict(model.named_buffers())
    _check(set(bufs) == {"item_genres"} and bufs["item_genres"].device == dev, "model buffers")
    _check(not list(router.buffers()), "router has buffers")
    _check(set(model.state_dict()) == {n for n, _ in model.named_parameters()}, "state_dict holds non-parameters")
    b = task.train_batch(task.n_workers - 1, gen, 256)
    for x, shape, dtype in zip(b, [(256, HIST), (256, HIST), (256, N_FEAT), (256,), (256, N_NEG)],
                               [torch.long, torch.bool, torch.float32, torch.long, torch.long]):
        on(x, shape, dtype)
    hist, mask, feat = b[:3]
    _check((mask.sum(1) >= 5).all() and (hist[~mask] == 0).all() and (mask[:, -1]).all(), "bad history mask")
    _check(torch.allclose(feat[:, N_DEMO:].sum(1), torch.ones(256, device=dev)), "genre histogram not normalised")
    _check((feat[:, :N_DEMO].sum(1) == 3).all(), "demographics not one-hot")
    _check(((b[3] >= 0) & (b[3] < n_items)).all() and ((b[4] >= 0) & (b[4] < n_items)).all(), "item ids out of range")
    loss = task.loss(model, b)
    on(loss, (), torch.float32)
    loss.backward()
    _check(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()), "missing grads")
    with torch.no_grad():
        el, es = task.example_loss(model, b), task.example_score(model, b)
        on(el, (256,), torch.float32)
        _check(torch.equal(es, -el), "train example_score must be minus the loss")
        pb, own = task.probe_batch(gen, 64)
        for x, shape, dtype in zip(pb, [(64, HIST), (64, HIST), (64, N_FEAT), (64, 101), (64,)],
                                   [torch.long, torch.bool, torch.float32, torch.long, torch.long]):
            on(x, shape, dtype)
        on(own, (64,), torch.long)
        _check((pb[4] == 0).all() and ((own == 0) | (own == 1)).all(), "bad probe target index or owner")
        _check(all(len(set(row.tolist())) == 101 for row in pb[3]), "duplicate candidates")
        on(task.probe_batch(gen, 1000)[1], (1000,), torch.long)
        on(task.example_loss(model, pb), (64,), torch.float32)
        sc = task.example_score(model, pb)
        on(sc, (64,), torch.float32)
        _check(((sc >= 0) & (sc <= 1)).all(), "NDCG outside [0, 1]")
        hit = task.hit_at_10(model, pb)
        _check(torch.equal(hit > 0, sc > 0), "HR@10 and NDCG@10 disagree")
        on(router(task.router_inputs(pb)), (64, 2), torch.float32)
        on(task.router_batch(0, gen, 32), (32, N_FEAT), torch.float32)
        ci = task.cluster_inputs()
        _check(len(ci) == 5 and all(x.shape[0] == N_CLUSTER for x in ci), "cluster_inputs shape")
        _check(all(torch.equal(x, y) for x, y in zip(ci, task.cluster_inputs())), "cluster_inputs not fixed")
        mo = task.model_outputs(model, ci)
        on(mo, (N_CLUSTER, 101), torch.float32)
        _check(torch.allclose(mo.logsumexp(1), torch.zeros(N_CLUSTER, device=dev), atol=1e-5), "not log-softmax")
        on(task.model_outputs(model, b), (256, 1 + N_NEG), torch.float32)
        tb = task.test_batches()
        _check(all(len(x) == 5 and x[3].shape[1] == 101 and x[0].shape[0] <= CHUNK for x, _ in tb), "test batch")
        _check(torch.equal(torch.cat([o for _, o in tb]), task.test_owner), "test owners out of order")
        scores = torch.cat([task.example_score(model, x) for x, _ in tb])
        met = task.metrics(scores)
        _check(set(met) == {"ndcg10", "hr10", "ndcg10_g0", "ndcg10_g1", "hr10_g0", "hr10_g1"}, "metric keys")
        sub_mask = own == 0
        sub = tuple(x[sub_mask] for x in pb)
        _check(torch.equal(task.example_score(model, sub), sc[sub_mask]), "boolean-mask indexing changes scores")
        vec = torch.nn.utils.parameters_to_vector(model.parameters())
        twin = task.model()
        torch.nn.utils.vector_to_parameters(vec, twin.parameters())
        _check(torch.equal(torch.nn.utils.parameters_to_vector(twin.parameters()), vec), "vector round trip")
        _check(torch.equal(task.model_outputs(twin, ci), mo), "round-tripped model computes something else")
        _check(torch.equal(task.model_outputs(copy.deepcopy(model), ci), mo), "deepcopy computes something else")
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[{task.design}] interface ok: {n_par} model parameters, {sum(p.numel() for p in router.parameters())} "
          f"router parameters, test chunks {[x[0].shape[0] for x, _ in tb]}, test owners "
          f"{torch.bincount(task.test_owner).tolist()}, untrained metrics {({k: round(v, 4) for k, v in met.items()})}")


def _check_conflict(tc, tn):
    perm, n = tc.item_perm, tc.n_items
    ident = torch.arange(n, device=perm.device)
    _check(torch.equal(perm.sort().values, ident) and (perm != ident).all(), "pi is not a fixed-point-free permutation")
    _check(all(np.array_equal(a, b) for a, b in zip(tc.worker_users, tn.worker_users)), "conflict split differs from null")
    for w in (0, 1):
        bc = tc.train_batch(w, torch.Generator(device=tc.device).manual_seed(9), 64)
        bn = tn.train_batch(w, torch.Generator(device=tn.device).manual_seed(9), 64)
        if tc.groups[w] == 0:
            _check(all(torch.equal(x, y) for x, y in zip(bc, bn)), "group-0 batch differs from null")
        else:
            m = bn[1]
            _check(torch.equal(bc[1], m) and torch.equal(bc[0], torch.where(m, perm[bn[0]], 0))
                   and torch.equal(bc[3], perm[bn[3]]) and torch.equal(bc[4], perm[bn[4]])
                   and torch.equal(bc[2][:, :N_DEMO], bn[2][:, :N_DEMO]), "group-1 batch is not the pi-mapped null batch")
    for name in ("probe", "test"):
        xc, oc, xn = getattr(tc, name), getattr(tc, name + "_owner"), getattr(tn, name)
        f = oc == 1
        _check(int(f.sum()) == len(oc) // 2, f"{name} groups not balanced")
        _check(torch.equal(xc[3][~f], xn[3][~f]) and torch.equal(xc[3][f], perm[xn[3][f]]), f"{name} cands not mapped")
        _check(torch.equal(xc[0][~f], xn[0][~f]) and torch.equal(xc[0][f], torch.where(xn[1][f], perm[xn[0][f]], 0)),
               f"{name} histories not mapped")
    a, b = make_task("conflict", 3, 0, 8, tc.device), make_task("conflict", 3, 5, 8, tc.device)
    c = make_task("conflict", 4, 0, 8, tc.device)
    _check(torch.equal(a.item_perm, b.item_perm) and torch.equal(a.test_owner, b.test_owner), "pi not fixed by block_seed")
    _check(not torch.equal(a.item_perm, c.item_perm), "block_seed does not change pi")
    print(f"[conflict] pi is a fixed-point-free permutation of {n} items fixed by block_seed; group-0 batches equal null "
          f"batches and group-1 batches equal pi(null batches); probe/test owners (group 0, 1) "
          f"{torch.bincount(tc.probe_owner).tolist()} / {torch.bincount(tc.test_owner).tolist()}: ok")


def _router_accuracy(task, steps=1000, bsz=256, seed=0):
    torch.manual_seed(seed)
    router = task.router()
    opt = torch.optim.Adam(router.parameters(), lr=1e-3)
    gen = torch.Generator(device=task.device).manual_seed(seed)
    per = bsz // task.n_workers
    labels = torch.tensor(task.groups, device=task.device).repeat_interleave(per)
    for _ in range(steps):
        x = torch.cat([task.router_batch(w, gen, per) for w in range(task.n_workers)])
        loss = F.cross_entropy(router(x), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        hit = (router(task.router_inputs(task.probe)).argmax(1) == task.probe_owner).float()
    return hit.mean().item(), [hit[task.probe_owner == g].mean().item() for g in (0, 1)]


def _fit(task, workers, steps, seed=0, lr=1e-3, bsz=256):
    workers = (workers,) if isinstance(workers, int) else tuple(workers)
    torch.manual_seed(seed)
    model = task.model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator(device=task.device).manual_seed(seed)
    tail = []
    for s in range(steps):
        parts = [task.train_batch(w, gen, bsz // len(workers)) for w in workers]
        loss = task.loss(model, tuple(torch.cat(xs) for xs in zip(*parts)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s >= steps - 100:
            tail.append(loss.item())
    return model, float(np.mean(tail))


@torch.no_grad()
def _test_scores(task, model):
    return torch.cat([task.example_score(model, x) for x, _ in task.test_batches()])


@torch.no_grad()
def _popularity_scores(task):
    r = task._r
    pop = torch.bincount(r["seq"][r["ex_flat"]], minlength=task.n_items).float()
    return torch.cat([ndcg_from_rank(rank_from_logits(pop[x[3]], x[4])) for x, _ in task.test_batches()])


def _paired(a, b, m):
    d = (a - b)[m]
    return f"{d.mean().item():+.4f} +- {d.std().item() / len(d) ** 0.5:.4f}"


def _table(task, rows, owner_name):
    own = task.test_owner
    print(f"{'trained on':<27}{'ndcg10':>8}{'ndcg_' + owner_name + '0':>9}{'ndcg_' + owner_name + '1':>9}{'hr10':>8}"
          f"{'hr_' + owner_name + '0':>8}{'hr_' + owner_name + '1':>8}   (test users {owner_name}0 "
          f"{int((own == 0).sum())}, {owner_name}1 {int((own == 1).sum())})")
    for label, s, note in rows:
        m = task.metrics(s)
        print(f"{label:<27}{m['ndcg10']:8.4f}{m['ndcg10_g0']:9.4f}{m['ndcg10_g1']:9.4f}{m['hr10']:8.4f}"
              f"{m['hr10_g0']:8.4f}{m['hr10_g1']:8.4f}  {note or ''}")


def selftest(device="cpu", steps=2000):
    torch.set_num_threads(8)
    t_start = time.time()
    dev = torch.device(device)
    meta = json.loads((data_dir() / "meta.json").read_text())
    print(f"[data] {meta['n_users']} users, {meta['n_items']} items, {meta['n_interactions']} interactions; users "
          f"{meta['users_per_split']}; {meta['train_examples']} train examples")
    print(f"[data] cluster users (c0, c1) {meta['cluster_users']}; train examples {meta['cluster_train_examples']}")
    print(f"[data] centroid top genres c0 {meta['cluster_top_genres'][0]}; c1 {meta['cluster_top_genres'][1]}; "
          f"female share of train users c0/c1 {[round(x, 3) for x in meta['cluster_female_share_train']]}")
    tasks = {}
    for design in DESIGNS:
        tasks[design] = make_task(design, 0, 0, 8, dev)
        _check_partition(tasks[design])
        _check_interface(tasks[design])
    _check_conflict(tasks["conflict"], tasks["null"])
    a, b, c = make_task("blocks", 3, 0, 8, dev), make_task("blocks", 3, 7, 8, dev), make_task("blocks", 4, 0, 8, dev)
    _check(all(np.array_equal(x, y) for x, y in zip(a.worker_users, b.worker_users)), "partition not deterministic")
    _check(not np.array_equal(a.worker_users[0], c.worker_users[0]), "block_seed does not change the partition")
    ba = a.train_batch(2, torch.Generator(device=dev).manual_seed(5), 64)
    bb = b.train_batch(2, torch.Generator(device=dev).manual_seed(5), 64)
    _check(all(torch.equal(x, y) for x, y in zip(ba, bb)), "train_batch not deterministic given the generator")
    print("[determinism] partitions fixed by block_seed (independent of seed); batches fixed by the generator: ok")
    for design in ("blocks", "conflict"):
        acc, per = _router_accuracy(tasks[design])
        print(f"[router] {design}, 8 workers: router trained 1000 steps on router_batch (label = worker group) "
              f"predicts the owner of all probe users with accuracy {acc:.3f} (owner 0: {per[0]:.3f}, 1: {per[1]:.3f})")

    task_all = make_task("null", 0, 0, 1, dev)
    task_split = make_task("blocks", 0, 0, 2, dev)
    own = task_all.test_owner
    torch.manual_seed(0)
    rows = [("untrained (seed 0 init)", _test_scores(task_all, task_all.model()), None),
            ("popularity (train counts)", _popularity_scores(task_all), None)]
    models = {}
    for label, task, worker in (("cluster-0 train users", task_split, 0), ("cluster-1 train users", task_split, 1),
                                ("all train users", task_all, 0)):
        t0 = time.time()
        model, tail = _fit(task, worker, steps)
        models[label] = model
        rows.append((label, _test_scores(task_all, model), f"final loss {tail:.4f}, {time.time() - t0:.0f}s"))
    print(f"[cross: taste clusters] {steps} Adam steps, lr 1e-3, bsz 256, identical init; 100 negatives (random "
          f"NDCG@10 ~ 0.045)")
    _table(task_all, rows, "c")
    sc = {label: s for label, s, _ in rows}
    c0, c1, al = sc["cluster-0 train users"], sc["cluster-1 train users"], sc["all train users"]
    print(f"[cross: taste clusters] paired NDCG@10 differences (mean +- s.e. over test users): on c0 users c0-model "
          f"minus c1-model {_paired(c0, c1, own == 0)}, c0-model minus all-model {_paired(c0, al, own == 0)}; on c1 "
          f"users c1-model minus c0-model {_paired(c1, c0, own == 1)}, c1-model minus all-model {_paired(c1, al, own == 1)}")
    with torch.no_grad():
        pb, pown = task_all.probe_batch(torch.Generator(device=dev).manual_seed(0), 604)
        ps = task_all.example_score(models["all train users"], pb)
    print(f"[probe] all-users model on all {len(ps)} probe users: NDCG@10 {ps.mean().item():.4f} (c0 "
          f"{ps[pown == 0].mean().item():.4f}, c1 {ps[pown == 1].mean().item():.4f})")

    tc = make_task("conflict", 0, 0, 2, dev)
    rows = []
    for label, workers, n in (("group-0 train users", 0, steps), ("group-1 train users", 1, steps),
                              ("all train users", (0, 1), steps), (f"all train users, {2 * steps} st", (0, 1), 2 * steps)):
        t0 = time.time()
        model, tail = _fit(tc, workers, n)
        rows.append((label, _test_scores(tc, model), f"final loss {tail:.4f}, {time.time() - t0:.0f}s"))
    print(f"[cross: conflict] 2 workers (worker g = group g = half of the train users), {steps} Adam steps unless "
          f"marked, lr 1e-3, bsz 256 (all-users rows: 128 per group per step), identical init")
    _table(tc, rows, "g")
    sc, own = {label: s for label, s, _ in rows}, tc.test_owner
    g0, g1, al, al2 = (sc[label] for label, _, _ in rows)
    print(f"[cross: conflict] paired NDCG@10 differences: on group-0 users g0-model minus all-model "
          f"{_paired(g0, al, own == 0)}, minus all-model 2x steps {_paired(g0, al2, own == 0)}; on group-1 users "
          f"g1-model minus all-model {_paired(g1, al, own == 1)}, minus all-model 2x steps {_paired(g1, al2, own == 1)}")

    model = task_all.model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator(device=dev).manual_seed(0)
    timings = {}
    for phase, n in (("warmup", 20), ("timed", 100)):
        t0 = time.perf_counter()
        for _ in range(n):
            loss = task_all.loss(model, task_all.train_batch(0, gen, 256))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        timings[phase] = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for _ in range(100):
        task_all.train_batch(0, gen, 256)
    t_batch = (time.perf_counter() - t0) / 100
    t0 = time.perf_counter()
    _test_scores(task_all, model)
    t_eval = time.perf_counter() - t0
    print(f"[timing] {torch.get_num_threads()} CPU threads: one Adam step (batch + forward + backward + update, bsz 256) "
          f"{1000 * timings['timed']:.2f} ms, of which train_batch {1000 * t_batch:.2f} ms; NDCG over all test users "
          f"{1000 * t_eval:.1f} ms; whole self-test {time.time() - t_start:.0f}s")
    print("SELFTEST OK")
