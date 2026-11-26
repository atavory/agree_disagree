"""Byte-level language-modelling task for the local-SGD (DiLoCo-style) harness.

Four public text domains, byte vocabulary (256 symbols), context T = 256:
  0 tinystories (TinyStories V2-GPT4), 1 wikitext (WikiText-103 raw), 2 cpython (CPython .py files),
  3 french (French Project Gutenberg books).
Data: $DF_DATA_ROOT/lm/<domain>/{train,test}.bin (raw UTF-8 bytes stored as uint8), built by
data/prep_lm_data.py.

Splits. The first 95% of each train.bin is cut into 32 KiB chunks that are dealt to workers as
disjoint shards; a training window never leaves its chunk. The last 5% is the probe region: the fixed
labelled probe pool (non-overlapping windows) and the cluster inputs come from it. test.bin gives the
fixed test set (256 evenly spaced windows per domain).

Designs. "blocks": group 0 (even workers) holds TinyStories + WikiText, group 1 (odd workers) holds
CPython + French. "null": every worker holds a shard of all four domains. Mixtures are stratified: a
batch has an equal number of windows from each of the worker's domains (any remainder goes to random
domains). Owner of a window = its domain's group (blocks) or domain index % 2 (null).

Randomness. Batches use only the caller's generator `gen`. The shard assignment, the probe pool and
the cluster inputs depend only on block_seed. model() and router() draw their initialisation from the
global torch CPU RNG (seed it with torch.manual_seed), so `seed` is recorded but does not change the
task.
"""

from __future__ import annotations

import math
import os
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

DOMAINS: tuple[str, ...] = ("tinystories", "wikitext", "cpython", "french")
BLOCK_GROUP: tuple[int, ...] = (0, 0, 1, 1)
NULL_OWNER: tuple[int, ...] = (0, 1, 0, 1)
T = 256
VOCAB = 256
ROUTER_LEN = 64
# DF_LM_RT_LEN = L < ROUTER_LEN: the router pools only the first L bytes (a weaker router for the purity x router
# tests); suffix scoring still starts at ROUTER_LEN - 1.
RT_LEN = int(os.environ.get("DF_LM_RT_LEN", str(ROUTER_LEN)))
PROBE_FRAC = 0.05
CHUNK = 32768
TEST_PER_DOMAIN = 256
EVAL_CHUNK = 64
CLUSTER_PER_DOMAIN = 16
SIZES: dict[str, tuple[int, int, int]] = {"small": (6, 384, 6), "medium": (8, 512, 8), "large": (12, 768, 12)}
DEFAULT_DATA_ROOT = "data"

Batch = tuple[torch.Tensor, torch.Tensor]


class Block(nn.Module):
    def __init__(self, d: int, n_head: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
        qkv = self.qkv(self.ln1(h)).view(b, t, 3, self.n_head, d // self.n_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return h + self.out(F.gelu(self.fc(self.ln2(h))))


class GPT(nn.Module):
    """Pre-LayerNorm byte GPT, learned positions, tied input/output embedding, no buffers."""

    def __init__(self, n_layer: int, d: int, n_head: int) -> None:
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(T, d)
        self.blocks = nn.ModuleList(Block(d, n_head) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        resid = {id(m) for blk in self.blocks for m in (blk.proj, blk.out)}
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                std = 0.02 / math.sqrt(2 * n_layer) if id(mod) in resid else 0.02
                nn.init.normal_(mod.weight, std=std)
            if isinstance(mod, nn.Linear):
                nn.init.zeros_(mod.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for blk in self.blocks:
            h = blk(h)
        return F.linear(self.ln_f(h), self.tok.weight)


class Router(nn.Module):
    """Byte embedding (dim 64) mean-pooled over the first ROUTER_LEN bytes, then MLP 64 -> 64 -> 2."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 64)
        self.mlp = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.emb(x[:, :RT_LEN]).mean(1))


def _token_nll(model: nn.Module, batch: Batch) -> torch.Tensor:
    x, y = batch[0], batch[1]
    logits = model(x).float()
    nll = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1), reduction="none")
    return nll.view(y.shape)


class LMTask:
    name = "lm"
    default_inner = "adamw"
    default_bsz = 16

    def __init__(
        self,
        design: str,
        block_seed: int,
        seed: int,
        n_workers: int,
        device: torch.device | str,
        size: str,
    ) -> None:
        if design not in ("blocks", "null"):
            raise ValueError(f"design must be 'blocks' or 'null', got {design!r}")
        if size not in SIZES:
            raise ValueError(f"size must be one of {sorted(SIZES)}, got {size!r}")
        if n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {n_workers}")
        self.design, self.size = design, size
        self.block_seed, self.seed = int(block_seed), int(seed)
        self.n_workers = n_workers
        self.device = torch.device(device)
        self.groups = [i % 2 for i in range(n_workers)]
        self.default_lrs = [3e-4, 1e-3, 3e-3]
        self.domains = DOMAINS
        self.T = T
        dev = self.device
        self._owner = torch.tensor(BLOCK_GROUP if design == "blocks" else NULL_OWNER, device=dev)
        self._ar = torch.arange(T + 1, device=dev)
        seq = np.random.SeedSequence([self.block_seed % 2**32, 20261121])
        rngs = [np.random.default_rng(s) for s in seq.spawn(len(DOMAINS) + 2)]
        train_lens, test_lens = self._load()
        self._build_shards(train_lens, rngs[: len(DOMAINS)])
        self._build_probe(train_lens, rngs[-2], rngs[-1])
        self._build_test(test_lens)

    # ----- construction -----
    def _load(self) -> tuple[list[int], list[int]]:
        root = os.path.join(os.environ.get("DF_DATA_ROOT", DEFAULT_DATA_ROOT), "lm")
        arrays: dict[str, list[np.ndarray]] = {"train": [], "test": []}
        for split, out in arrays.items():
            for dom in DOMAINS:
                path = os.path.join(root, dom, f"{split}.bin")
                if not os.path.exists(path):
                    raise FileNotFoundError(f"{path} is missing; run data/prep_lm_data.py")
                out.append(np.fromfile(path, dtype=np.uint8))
        train_lens = [len(a) for a in arrays["train"]]
        test_lens = [len(a) for a in arrays["test"]]
        self.domain_sizes = {d: {"train": n, "test": m} for d, n, m in zip(DOMAINS, train_lens, test_lens)}
        self._train = torch.from_numpy(np.concatenate(arrays["train"])).to(self.device)
        self._test = torch.from_numpy(np.concatenate(arrays["test"])).to(self.device)
        self._train_off = np.cumsum([0] + train_lens)[:-1]
        self._test_off = np.cumsum([0] + test_lens)[:-1]
        return train_lens, test_lens

    def _build_shards(self, train_lens: list[int], rngs: list[np.random.Generator]) -> None:
        self._probe_lo = [int(n * (1 - PROBE_FRAC)) for n in train_lens]
        self._wdom: list[list[int]] = [[] for _ in range(self.n_workers)]
        self._wchunks: list[list[torch.Tensor]] = [[] for _ in range(self.n_workers)]
        for d, rng in enumerate(rngs):
            holders = [
                w for w in range(self.n_workers) if self.design == "null" or self.groups[w] == BLOCK_GROUP[d]
            ]
            perm = rng.permutation(self._probe_lo[d] // CHUNK)
            for j, w in enumerate(holders):
                mine = np.sort(perm[j :: len(holders)])
                if len(mine) == 0:
                    raise ValueError(f"{self.n_workers} workers is too many for {DOMAINS[d]}")
                starts = torch.from_numpy(mine * CHUNK + self._train_off[d]).to(self.device)
                self._wdom[w].append(d)
                self._wchunks[w].append(starts)

    def _build_probe(
        self, train_lens: list[int], rng_phase: np.random.Generator, rng_pick: np.random.Generator
    ) -> None:
        self._probe: list[torch.Tensor] = []
        for d, n in enumerate(train_lens):
            lo = self._probe_lo[d] + int(rng_phase.integers(T + 1))
            starts = self._train_off[d] + lo + (T + 1) * np.arange((n - lo) // (T + 1))
            self._probe.append(torch.from_numpy(starts).to(self.device))
        picks = [
            p[torch.from_numpy(rng_pick.choice(len(p), CLUSTER_PER_DOMAIN, replace=False)).to(p.device)]
            for p in self._probe
        ]
        starts = torch.stack(picks, 1).reshape(-1)
        self.cluster_domains = torch.arange(len(DOMAINS), device=self.device).repeat(CLUSTER_PER_DOMAIN)
        self._cluster = self._split(self._windows(self._train, starts))

    def _build_test(self, test_lens: list[int]) -> None:
        cols = [
            self._test_off[d] + np.linspace(0, n - (T + 1), TEST_PER_DOMAIN).round().astype(np.int64)
            for d, n in enumerate(test_lens)
        ]
        starts = torch.from_numpy(np.stack(cols, 1).reshape(-1)).to(self.device)
        self.test_domains = torch.arange(len(DOMAINS), device=self.device).repeat(TEST_PER_DOMAIN)
        x, y = self._split(self._windows(self._test, starts))
        owner = self._owner[self.test_domains]
        self._test_batches = [
            ((x[i : i + EVAL_CHUNK], y[i : i + EVAL_CHUNK]), owner[i : i + EVAL_CHUNK])
            for i in range(0, len(x), EVAL_CHUNK)
        ]

    # ----- sampling helpers -----
    def _windows(self, data: torch.Tensor, starts: torch.Tensor, length: int = T + 1) -> torch.Tensor:
        return data[starts[:, None] + self._ar[None, :length]].long()

    @staticmethod
    def _split(w: torch.Tensor) -> Batch:
        return w[:, :-1].contiguous(), w[:, 1:].contiguous()

    def _counts(self, gen: torch.Generator, n: int, k: int) -> list[int]:
        base, rem = divmod(n, k)
        counts = [base] * k
        if rem:
            for j in torch.randperm(k, generator=gen, device=self.device)[:rem].tolist():
                counts[j] += 1
        return counts

    def _shuffle(
        self, gen: torch.Generator, starts: list[torch.Tensor], doms: list[int], counts: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = torch.cat(starts)
        dom = torch.cat([torch.full((c,), d, device=self.device) for d, c in zip(doms, counts)])
        perm = torch.randperm(len(s), generator=gen, device=self.device)
        return s[perm], dom[perm]

    def _worker_starts(self, worker: int, gen: torch.Generator, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Global start offsets and domain ids of n stratified windows from the worker's shard."""
        if not 0 <= worker < self.n_workers:
            raise IndexError(f"worker {worker} out of range for {self.n_workers} workers")
        doms, chunk_sets = self._wdom[worker], self._wchunks[worker]
        counts = self._counts(gen, n, len(doms))
        starts = []
        for chunks, c in zip(chunk_sets, counts):
            ci = torch.randint(len(chunks), (c,), generator=gen, device=self.device)
            off = torch.randint(CHUNK - T, (c,), generator=gen, device=self.device)
            starts.append(chunks[ci] + off)
        return self._shuffle(gen, starts, doms, counts)

    def _probe_starts(self, gen: torch.Generator, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        counts = self._counts(gen, m, len(DOMAINS))
        starts = []
        for pool, c in zip(self._probe, counts):
            if c <= len(pool):
                sel = torch.randperm(len(pool), generator=gen, device=self.device)[:c]
            else:
                sel = torch.randint(len(pool), (c,), generator=gen, device=self.device)
            starts.append(pool[sel])
        return self._shuffle(gen, starts, list(range(len(DOMAINS))), counts)

    # ----- harness interface -----
    def model(self) -> nn.Module:
        return GPT(*SIZES[self.size]).to(self.device)

    def router(self) -> nn.Module:
        return Router().to(self.device)

    def train_batch(self, worker: int, gen: torch.Generator, bsz: int) -> Batch:
        return self._split(self._windows(self._train, self._worker_starts(worker, gen, bsz)[0]))

    def loss(self, model: nn.Module, batch: Batch) -> torch.Tensor:
        return _token_nll(model, batch).mean()

    def example_loss(self, model: nn.Module, batch: Batch) -> torch.Tensor:
        """Per-window probe loss; with DF_LM_SUFFIX=1, only target positions >= ROUTER_LEN - 1 (the bytes the
        router has not seen), so the step guard and the split gate select on the reported causal metric."""
        nll = _token_nll(model, batch)
        if os.environ.get("DF_LM_SUFFIX", "0") == "1":
            return nll[:, ROUTER_LEN - 1:].mean(1)
        return nll.mean(1)

    def example_score(self, model: nn.Module, batch: Batch) -> torch.Tensor:
        return -self.example_loss(model, batch)

    def example_scores_both(self, model: nn.Module, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-window score and suffix-only score: mean NLL over target positions >= ROUTER_LEN - 1, the targets
        the router (which sees the first ROUTER_LEN input bytes) has not seen."""
        nll = _token_nll(model, batch)
        return -nll.mean(1), -nll[:, ROUTER_LEN - 1:].mean(1)

    def probe_batch(self, gen: torch.Generator, m: int) -> tuple[Batch, torch.Tensor]:
        starts, dom = self._probe_starts(gen, m)
        return self._split(self._windows(self._train, starts)), self._owner[dom]

    def router_inputs(self, batch: Batch) -> torch.Tensor:
        return batch[0][:, :ROUTER_LEN]

    def router_batch(self, worker: int, gen: torch.Generator, bsz: int) -> torch.Tensor:
        starts = self._worker_starts(worker, gen, bsz)[0]
        return self._windows(self._train, starts, ROUTER_LEN)

    def cluster_inputs(self) -> Batch:
        return self._cluster

    def model_outputs(self, model: nn.Module, batch: Batch) -> torch.Tensor:
        return F.log_softmax(model(batch[0]).float(), dim=-1).mean(1)

    def test_batches(self) -> list[tuple[Batch, torch.Tensor]]:
        return list(self._test_batches)

    def metrics(self, scores: torch.Tensor) -> dict[str, float]:
        if scores.shape != self.test_domains.shape:
            raise ValueError(f"expected {tuple(self.test_domains.shape)} scores, got {tuple(scores.shape)}")
        nll = -scores.detach().double().cpu()
        dom = self.test_domains.cpu()
        mean_nll = float(nll.mean())
        out = {"nll": mean_nll, "ppl": math.exp(mean_nll), "bpb": mean_nll / math.log(2)}
        for d, name in enumerate(DOMAINS):
            dn = float(nll[dom == d].mean())
            out[f"ppl_{name}"] = math.exp(dn)
            out[f"bpb_{name}"] = dn / math.log(2)
        return out


def make_task(
    design: str,
    block_seed: int,
    seed: int,
    n_workers: int,
    device: torch.device | str,
    size: str = "small",
) -> LMTask:
    return LMTask(design, block_seed, seed, n_workers, device, size)


# ----- self-test -----
def _n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _on(t: torch.Tensor, dev: torch.device, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    assert t.device == dev and tuple(t.shape) == shape and t.dtype == dtype, (t.device, t.shape, t.dtype)


def _check_partition(task: LMTask) -> None:
    seen: set[int] = set()
    for w in range(task.n_workers):
        for d, chunks in zip(task._wdom[w], task._wchunks[w]):
            local = chunks.cpu().numpy() - task._train_off[d]
            assert local.min() >= 0 and local.max() + CHUNK <= task._probe_lo[d]
            ids = set((chunks.cpu().numpy()).tolist())
            assert not ids & seen, "a chunk is held by two workers"
            seen |= ids
        expect = [0, 1] if task.groups[w] == 0 else [2, 3]
        assert task._wdom[w] == (expect if task.design == "blocks" else [0, 1, 2, 3])
    for d, pool in enumerate(task._probe):
        local = pool.cpu().numpy() - task._train_off[d]
        assert local.min() >= task._probe_lo[d]
        assert local.max() + T + 1 <= task.domain_sizes[DOMAINS[d]]["train"]


def _check_sampling(task: LMTask, gen: torch.Generator) -> None:
    dev = task.device
    for w in range(task.n_workers):
        x, y = task.train_batch(w, gen, 8)
        _on(x, dev, (8, T), torch.long)
        _on(y, dev, (8, T), torch.long)
        assert torch.equal(x[:, 1:], y[:, :-1]) and int(x.max()) < VOCAB
        _, dom = task._worker_starts(w, gen, 400)
        counts = torch.bincount(dom, minlength=4).tolist()
        assert all(c in (0, 400 // len(task._wdom[w])) for c in counts), counts
        _on(task.router_batch(w, gen, 8), dev, (8, ROUTER_LEN), torch.long)
    (px, py), owner = task.probe_batch(gen, 10)
    _on(px, dev, (10, T), torch.long)
    _on(py, dev, (10, T), torch.long)
    _on(owner, dev, (10,), torch.long)
    _, pdom = task._probe_starts(gen, 10)
    assert sorted(torch.bincount(pdom, minlength=4).tolist()) == [2, 2, 3, 3]
    _on(task.router_inputs((px, py)), dev, (10, ROUTER_LEN), torch.long)
    assert torch.equal(task.router_inputs((px, py)), px[:, :ROUTER_LEN])


def _check_model_methods(task: LMTask, gen: torch.Generator) -> None:
    dev = task.device
    model, router = task.model(), task.router()
    assert all(p.device == dev for p in model.parameters()) and not list(model.buffers())
    assert set(model.state_dict()) == {n for n, _ in model.named_parameters()}
    batch = task.train_batch(0, gen, 8)
    loss, ex = task.loss(model, batch), task.example_loss(model, batch)
    _on(loss, dev, (), torch.float32)
    _on(ex, dev, (8,), torch.float32)
    assert torch.allclose(loss, ex.mean(), atol=1e-5) and abs(loss.item() - math.log(VOCAB)) < 0.3
    assert torch.equal(task.example_score(model, batch), -ex)
    _on(router(task.router_inputs(batch)), dev, (8, 2), torch.float32)
    cx, cy = task.cluster_inputs()
    _on(cx, dev, (64, T), torch.long)
    _on(cy, dev, (64, T), torch.long)
    assert task.cluster_inputs()[0] is cx
    _on(task.model_outputs(model, (cx, cy)), dev, (64, VOCAB), torch.float32)
    tb = task.test_batches()
    assert len(tb) == len(DOMAINS) * TEST_PER_DOMAIN // EVAL_CHUNK
    _on(task.test_domains, dev, (len(DOMAINS) * TEST_PER_DOMAIN,), torch.long)
    with torch.no_grad():
        scores = []
        for i, ((tx, ty), towner) in enumerate(tb):
            _on(tx, dev, (EVAL_CHUNK, T), torch.long)
            _on(towner, dev, (EVAL_CHUNK,), torch.long)
            dom = task.test_domains[i * EVAL_CHUNK : (i + 1) * EVAL_CHUNK]
            assert torch.equal(towner, task._owner[dom])
            scores.append(task.example_score(model, (tx, ty)))
    met = task.metrics(torch.cat(scores))
    assert abs(met["ppl"] - math.exp(met["nll"])) < 1e-9 and abs(met["bpb"] * math.log(2) - met["nll"]) < 1e-9
    print("  untrained test metrics: " + ", ".join(f"{k}={v:.3f}" for k, v in met.items()))


def _check_roundtrip(task: LMTask) -> None:
    m1, m2 = task.model(), task.model()
    v1 = parameters_to_vector(m1.parameters())
    assert v1.numel() == _n_params(m1) and v1.device == task.device
    assert not torch.equal(v1, parameters_to_vector(m2.parameters()))
    vector_to_parameters(v1.clone(), m2.parameters())
    assert torch.equal(parameters_to_vector(m2.parameters()), v1)
    x = task.cluster_inputs()[0][:4]
    with torch.no_grad():
        assert torch.equal(m1(x), m2(x))
    v3 = v1 + 0.01
    vector_to_parameters(v3, m2.parameters())
    assert torch.equal(parameters_to_vector(m2.parameters()), v3)
    print(f"  parameters_to_vector round-trip ok ({v1.numel():,} values)")


def _check_determinism(task: LMTask) -> None:
    twin = make_task(task.design, task.block_seed, task.seed, task.n_workers, task.device, task.size)
    other = make_task(task.design, task.block_seed + 1, task.seed, task.n_workers, task.device, task.size)
    assert torch.equal(twin.cluster_inputs()[0], task.cluster_inputs()[0])
    assert all(torch.equal(a, b) for a, b in zip(twin._probe, task._probe))
    assert torch.equal(twin.test_batches()[3][0][0], task.test_batches()[3][0][0])
    assert torch.equal(other.test_batches()[3][0][0], task.test_batches()[3][0][0])
    assert not torch.equal(other._wchunks[0][0], task._wchunks[0][0])
    g1 = torch.Generator(device=task.device).manual_seed(7)
    g2 = torch.Generator(device=task.device).manual_seed(7)
    assert torch.equal(task.train_batch(1, g1, 8)[0], twin.train_batch(1, g2, 8)[0])
    assert torch.equal(task.probe_batch(g1, 9)[1], twin.probe_batch(g2, 9)[1])


def _train_steps(task: LMTask, steps: int = 20, bsz: int = 8, lr: float = 1e-3) -> list[float]:
    torch.manual_seed(0)
    model = task.model()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    gen = torch.Generator(device=task.device).manual_seed(1)
    held = task.train_batch(0, torch.Generator(device=task.device).manual_seed(2), 32)
    with torch.no_grad():
        before = task.loss(model, held).item()
    losses = []
    for _ in range(steps):
        loss = task.loss(model, task.train_batch(0, gen, bsz))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        after = task.loss(model, held).item()
    print(f"  worker-0 train losses: {' '.join(f'{v:.3f}' for v in losses)}")
    print(f"  fixed 32-window worker-0 batch: loss {before:.3f} -> {after:.3f}")
    assert after < before - 0.2 and statistics.mean(losses[-5:]) < statistics.mean(losses[:5])
    return losses


def _time_step(task: LMTask, bsz: int = 16, reps: int = 3) -> float:
    torch.manual_seed(0)
    model = task.model()
    batch = task.train_batch(0, torch.Generator(device=task.device).manual_seed(3), bsz)
    times = []
    for i in range(reps + 1):
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        task.loss(model, batch).backward()
        if i:
            times.append(time.perf_counter() - t0)
    return statistics.median(times)


def selftest() -> None:
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    for design in ("blocks", "null"):
        t0 = time.perf_counter()
        task = make_task(design, block_seed=0, seed=0, n_workers=4, device=dev)
        print(f"[{design}] built in {time.perf_counter() - t0:.2f}s")
        assert (task.name, task.n_workers, task.groups) == ("lm", 4, [0, 1, 0, 1])
        assert (task.default_inner, task.default_lrs, task.default_bsz) == ("adamw", [3e-4, 1e-3, 3e-3], 16)
        gen = torch.Generator(device=dev).manual_seed(0)
        _check_partition(task)
        _check_sampling(task, gen)
        _check_model_methods(task, gen)
        _check_roundtrip(task)
        _check_determinism(task)
        shard = [[len(c) * CHUNK for c in task._wchunks[w]] for w in range(4)]
        print(f"  worker domains {task._wdom}; shard bytes {shard}")
        print(f"  probe pool windows per domain {[len(p) for p in task._probe]}")
        print(f"[{design}] all interface checks passed")
    task = make_task("blocks", 0, 0, 4, dev)
    for d, s in task.domain_sizes.items():
        print(f"domain {d:12s} train.bin {s['train']:>11,} B  test.bin {s['test']:>9,} B")
    print("20 AdamW steps (lr 1e-3, bsz 8), blocks design, worker 0:")
    _train_steps(task)
    print(f"router params: {_n_params(task.router()):,}")
    for size in SIZES:
        sized = make_task("blocks", 0, 0, 4, dev, size=size)
        n = _n_params(sized.model())
        print(f"{size}: {n:,} params; fwd+bwd bsz 16 x T {T} on CPU (8 threads): {_time_step(sized):.3f}s")
    print("SELFTEST PASSED")
