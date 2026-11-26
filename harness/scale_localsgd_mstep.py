"""Scale-up local-SGD harness: Double Fan outer-step control and dynamic MoE on vision (ResNet-18), LM (GPT) and
ranking (two-tower) tasks.

Environment:
  DF_TASK vision|lm|rank, DF_SIZE (task size), DF_M workers, DF_H local steps, DF_BUDGET local steps per
  worker over the run (rounds = BUDGET // H), DF_BSZ, DF_INNER sgd|adamw|adam, DF_REGIMES "lr:mom,..",
  DF_DESIGNS, DF_ARMS (or DF_SUITE), DF_BLOCKS, DF_SEEDS, DF_MPROBE, DF_CLIP, DF_KEEP_INNER,
  DF_DEVICE cuda|cpu, DF_PROCS, DF_OUT, DF_SMOKE.
Arms:
  fedavg (1, 0), fedavgm (1, 0.9), diloco (outer Nesterov 0.7, 0.9), const (frozen CIFAR-tuned 2.0, 0.9), c<a>_<b>
  (grid point), guard, rec (worker-side local-rate signal + guard + reject rule), rec_nr (rec without reject),
  lrfbw_fedavg_rj, dog (FedAvg with the tuning-free DoG inner optimizer); structure: moe (FedAvg + dynamic split),
  union (rec + dynamic split), oracle / oracle_union (true-group split at round 0), ifca (K = 2, IFCA assignment).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from multiprocessing import get_context
from pathlib import Path

import torch

TASK = os.environ.get("DF_TASK", "vision")
SIZE = os.environ.get("DF_SIZE", "small")
M = int(os.environ.get("DF_M", "16"))
H = int(os.environ.get("DF_H", "32"))
BUDGET = int(os.environ.get("DF_BUDGET", "1024"))
MPROBE = int(os.environ.get("DF_MPROBE", "192"))
ACT_CKPT = {int(v) for v in os.environ.get("DF_ACT_CKPT", "").split(",") if v}
CLIP = float(os.environ.get("DF_CLIP", "0"))
WARMUP = int(os.environ.get("DF_WARMUP", "0"))
FEDADAM = (0.01, 0.9, 0.99, 1e-3)
SERVE_PI = float(os.environ.get("DF_SERVE_PI", "-1"))
_SW = os.environ.get("DF_SERVE_PI_SWITCH", "")
SERVE_SWITCH = (int(_SW.split(":")[0]), float(_SW.split(":")[1])) if _SW else None
LAM, Z_STRUCT, MIN_AGE, R_STEP, R_INIT, REJECT = 0.7, 2.0, 3, 50, 600, 0.5
TUNED, NESTEROV = (2.0, 0.9), (0.7, 0.9)
LCLIP, SOPT_L = float(os.environ.get("DF_LCLIP", "2.0")), float(os.environ.get("DF_SOPT_L", "0.02"))
# DF_PDIAG=1: log each round's assignment error (fraction of workers misassigned, best label swap) of three split
# proposals while there is one expert: spectral on probe outputs (the current proposal), spectral on one round's
# parameter displacements, and Kim et al.'s accumulated displacement profiles. Diagnostic forwards are not charged.
PDIAG = os.environ.get("DF_PDIAG", "0") == "1"
# DF_SHRINK=1 (two experts, tasks with example_score_mix2): also serve with the routed expert's and the other
# expert's logits mixed by the router's reliability r estimated on the last probe (weight r on the routed expert), the
# output-space version of amplitude a = 2r - 1; logged as served["mix"].
SHRINK = os.environ.get("DF_SHRINK", "0") == "1"


def task_module():
    if TASK == "vision":
        import scale_vision as mod
    elif TASK == "lm":
        import scale_lm as mod
        mod.SIZES.setdefault("x2", (12, 384, 6))  # about 21.5M parameters, twice "small"
    else:
        import scale_rank as mod
    return mod


def get_device():
    """Pool workers are spread over the visible GPUs by their pool index (pids can share parity, which put every
    worker on GPU 0 on one host)."""
    if os.environ.get("DF_DEVICE", "cpu") == "cuda" and torch.cuda.is_available():
        import multiprocessing
        ident = multiprocessing.current_process()._identity
        idx = (ident[0] - 1) if ident else os.getpid()
        dev = torch.device("cuda", idx % torch.cuda.device_count())
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return dev
    return torch.device("cpu")


def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def load(model, vec):
    with torch.no_grad():
        off = 0
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[off:off + n].view_as(p))
            off += n
    return model


class DoG(torch.optim.Optimizer):
    """Distance over Gradients (Ivgi, Hinder and Carmon, 2023): step size max ||x_t - x_0|| / sqrt(sum ||g_t||^2)."""

    def __init__(self, params, reps_rel=1e-6):
        super().__init__(params, {"reps_rel": reps_rel})
        self.x0, self.rbar, self.g2 = None, None, None

    @torch.no_grad()
    def step(self):
        ps = [p for g in self.param_groups for p in g["params"] if p.grad is not None]
        if self.x0 is None:
            self.x0 = [p.detach().clone() for p in ps]
            norm0 = torch.sqrt(sum((p * p).sum() for p in ps))
            self.rbar = self.param_groups[0]["reps_rel"] * (1 + norm0)
            self.g2 = torch.zeros((), device=ps[0].device)
        dist = torch.sqrt(sum(((p - x0) ** 2).sum() for p, x0 in zip(ps, self.x0)))
        self.rbar = torch.maximum(self.rbar, dist)
        self.g2 = self.g2 + sum((p.grad * p.grad).sum() for p in ps)
        lr = self.rbar / torch.sqrt(self.g2 + 1e-12)
        for p in ps:
            p.add_(-lr * p.grad)


def arm_spec(arm):
    """Suffix _bd: the guard compares the bounded probe loss 1 - exp(-loss) (1 - p_y for classification) instead of the
    loss itself; suffix _sg: the guard compares the negated task score per probe row (NDCG@10 per user, accuracy per
    image; on the LM the score is the negated loss, so _sg equals the plain arm there). Both apply to the guard and
    restart statistics only; rate signals and the reject rule keep the loss. Suffix _ps (dynamic structure): check a
    candidate only after its spectral partition repeats in consecutive rounds; _pd: the same, with the partition taken
    from the workers' parameter endpoints instead of function-space outputs (no probe forwards for the screen).
    Suffix _at<S> (oracle structure): the static true-partition split happens at round S, both experts warm-started
    from the pooled controller's state, instead of at round 0; _atr<S>: the same, with the router trained on the true
    partition from round 0 (same router-step budget as the split at round 0)."""
    # _amp<alpha> scales every outer update by alpha; _shr<alpha> shrinks both experts (parameters and
    # outer momentum) toward their mean after every round's outer steps. Both must be the last suffix.
    m_uk = re.fullmatch(r"(.+)_(amp|shr)([0-9]*\.?[0-9]+)", arm)
    if m_uk:
        s = arm_spec(m_uk.group(1))
        s["uk_" + m_uk.group(2)] = float(m_uk.group(3))
        return s
    m_at = re.fullmatch(r"(.+)_at(r?)(\d+)", arm)
    if m_at:
        s = arm_spec(m_at.group(1))
        s["split_at"], s["router_early"] = int(m_at.group(3)), m_at.group(2) == "r"
        return s
    if arm.endswith("_bd"):
        s = _arm_spec(arm[:-3])
        s["bounded"] = True
        return s
    if arm.endswith("_sg"):
        s = _arm_spec(arm[:-3])
        s["gscore"] = True
        return s
    if arm.endswith("_ps"):
        s = _arm_spec(arm[:-3])
        s["pscreen"] = True
        return s
    if arm.endswith("_fe"):
        # fresh EMA: the guard's smoothed improvement is not updated during the forced warm-up calls, so the first
        # post-warm-up decision rests on post-warm-up evidence only
        s = arm_spec(arm[:-3])
        s["fresh_ema"] = True
        return s
    m_mis = re.fullmatch(r"(.+)_mis(\d+)", arm)
    if m_mis:
        # static split with k workers of each group swapped to the other expert (block-seeded), group sizes unchanged
        s = arm_spec(m_mis.group(1))
        s["mis_k"] = int(m_mis.group(2))
        return s
    if arm.endswith("_rt"):
        # the router is trained on the workers' true groups (expert c = majority group c), not on expert membership
        s = arm_spec(arm[:-3])
        s["router_true"] = True
        return s
    if arm.endswith("_gm"):
        # the split gate scores the candidate under reliability-weighted mixing (label-free reliability: how often the
        # router picks the candidate expert with the lower loss on a probe row) instead of plain routing
        s = arm_spec(arm[:-3])
        s["gmix"] = True
        return s
    if arm.endswith("_pk"):
        # split proposal from accumulated displacement profiles (CFL-GP, Kim et al., ICML 2024) instead of spectral on
        # probe outputs
        s = arm_spec(arm[:-3])
        s["pkim"] = True
        return s
    if arm.endswith("_sp"):
        # start in Nesterov and block the hysteresis exit until the probe has first favoured Nesterov (any call, the
        # warm-up included); afterwards the usual rules
        s = arm_spec(arm[:-3])
        s["start_n"], s["exit_after_pos"] = True, True
        return s
    if arm.endswith("_sn"):
        # start in Nesterov: the first post-warm-up call is treated as already in Nesterov mode, so leaving momentum
        # needs the hysteresis exit (EMA + hyst se < 0) instead of the entry rule; requires hyst
        s = arm_spec(arm[:-3])
        s["start_n"] = True
        return s
    if arm.endswith("_pd"):
        s = _arm_spec(arm[:-3])
        s["pscreen"], s["pdelta"] = True, True
        return s
    return _arm_spec(arm)


def _arm_spec(arm):
    s = {"step": ("fixed", 1.0, 0.0), "lrfbw": False, "reject": False, "structure": None, "inner": None,
         "opus": False, "opusdata": False}
    if arm in ("opusdata", "oracle_opusdata"):
        s["opusdata"] = True
        arm = {"opusdata": "fedavg", "oracle_opusdata": "oracle"}[arm]
    if arm in ("opus", "rec_opus", "rec_gdl_opus"):
        s["opus"] = True
        arm = {"opus": "fedavg", "rec_opus": "rec", "rec_gdl_opus": "rec_gdl"}[arm]
    base = arm
    s["gate"] = "evl" if arm.endswith("_evl") else "evb" if arm.endswith("_evb") else "ev" if arm.endswith("_ev") else "ema"
    arm = arm[:-4] if arm.endswith(("_evl", "_evb")) else arm[:-3] if arm.endswith("_ev") else arm
    s["joint"] = arm.endswith("_joint")
    arm = arm[:-6] if arm.endswith("_joint") else arm
    if arm == "rec_fo":
        s["step"], s["lrfbw"], s["reject"] = ("fo_guard",) + TUNED, True, True
        return s
    if arm in ("moe", "oracle", "ifca"):
        s["structure"] = {"moe": "dynamic", "oracle": "oracle", "ifca": "ifca"}[arm]
        return s
    if arm in ("union", "oracle_union", "union_gdl", "oracle_union_gdl", "ifca_gdl", "union_h3w2", "oracle_union_h3w2",
               "ifca_h3w2"):
        # *_h3w2: the same structures on the frozen default step (rec_gdlh3w2) instead of rec_gdl
        s["structure"] = "ifca" if arm.startswith("ifca") else "dynamic" if arm.startswith("union") else "oracle"
        base = "rec_gdl" if arm.endswith("_gdl") else "rec_gdlh3w2" if arm.endswith("_h3w2") else "rec"
    if base == "fedavgm":
        s["step"] = ("fixed", 1.0, 0.9)
    elif base == "diloco":
        s["step"] = ("nesterov",) + NESTEROV
    elif base == "const":
        s["step"] = ("fixed",) + TUNED
    elif base.startswith("c") and "_" in base and base[1].isdigit():
        a, b = base[1:].split("_")
        s["step"] = ("fixed", float(a), float(b))
    elif base.startswith("n") and "_" in base and base[1].isdigit():
        a, b = base[1:].split("_")
        s["step"] = ("nesterov", float(a), float(b))
    elif base == "guard":
        s["step"] = ("guard",) + TUNED
    elif base in ("rec", "rec_nr"):
        s["step"], s["lrfbw"], s["reject"] = ("guard",) + TUNED, True, base == "rec"
    elif base == "rec_fedavg":
        # matched worker-rate control: the controller's local-rate feedback and reject rule on the plain FedAvg step
        s["step"], s["lrfbw"], s["reject"] = ("fixed", 1.0, 0.0), True, True
    elif base == "rec_dl":
        s["step"], s["lrfbw"], s["reject"] = ("nesterov",) + NESTEROV, True, True
    elif base in ("rec_gdl", "gdl"):
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov",) + NESTEROV, base == "rec_gdl", base == "rec_gdl"
    elif base in ("rec_gdlc", "gdlc"):
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov_c",) + NESTEROV, base == "rec_gdlc", base == "rec_gdlc"
    elif base in ("rec_gdlr", "gdlr", "rec_gdlr1", "gdlr1", "rec_gdlr2", "gdlr2"):
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov_r",) + NESTEROV, base.startswith("rec"), base.startswith("rec")
        s["restart_z"] = float(base[-1]) if base[-1].isdigit() else 0.0
    elif base == "rec_gdlh3w2rb":
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov_h",) + NESTEROV, True, True
        s["restart_z"], s["hyst"], s["warm"], s["rb"] = 2.0, 3.0, 2, (0.15, 2, 4)
    elif base == "rec_gdlh3w2rbs":
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov_h",) + NESTEROV, True, True
        s["restart_z"], s["hyst"], s["warm"], s["rb"], s["rb_metric"] = 2.0, 3.0, 2, (0.15, 2, 4, False), "score"
    elif base == "rec_gdlrbs":
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov",) + NESTEROV, True, True
        s["rb"], s["rb_metric"] = (0.15, 2, 4, False), "score"
    elif base == "rec_gdlrb":
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov",) + NESTEROV, True, True
        s["rb"] = (0.15, 2, 4)
    elif base == "rec_gdlnp":
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov",) + NESTEROV, True, True
        s["normpres"] = True
    elif base == "fedavg_cal":
        s["cal"] = (int(os.environ.get("DF_CAL_ROUND", "32")), float(os.environ.get("DF_CAL_FACTOR", "1.22")))
    elif re.fullmatch(r"rec_gdlw\d+", base):
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov",) + NESTEROV, True, True
        s["warm"] = int(base[len("rec_gdlw"):])
    elif base in ("rec_gdlq2", "rec_gdlq3"):
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov_q",) + NESTEROV, True, True
        s["cusum_h"] = float(base[-1])
    elif re.fullmatch(r"rec_gdlh\d(w\d+)?r\d", base):
        # restart-threshold variants of rec_gdlh<h>w<w>: r<z> restarts at z probe standard errors (r9: effectively never)
        m_r = re.fullmatch(r"rec_gdlh(\d)(?:w(\d+))?r(\d)", base)
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov_h",) + NESTEROV, True, True
        s["hyst"], s["warm"], s["restart_z"] = float(m_r.group(1)), int(m_r.group(2) or 0), float(m_r.group(3))
    elif re.fullmatch(r"rec_gdlh\d(w\d+)?", base):
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov_h",) + NESTEROV, True, True
        s["restart_z"], s["hyst"] = 2.0, float(base[8])
        s["warm"] = int(base[10:]) if "w" in base[8:] else 0
    elif base in ("rec_dlr", "rec_dlr1", "rec_dlr2"):
        s["step"], s["lrfbw"], s["reject"] = ("guard_nesterov_a",) + NESTEROV, True, True
        s["restart_z"] = float(base[-1]) if base[-1].isdigit() else 0.0
    elif base in ("rec_fzh3w2", "rec_fzph3w2", "fzl_h3w2"):
        # source-frozen outer schedules (DF_FZ_SCHED, built from rec_gdlh3w2 runs on source blocks): the
        # controller's majority decision per round, outer Nesterov (0.7, 0.9) or the plain step, replayed without the
        # probe guard. rec_fzh3w2: the schedule for this Adam rate, with live worker-rate feedback and reject rule;
        # rec_fzph3w2: one schedule pooled over the source rates, same feedback; fzl_h3w2: the schedule for this rate and
        # the source runs' median worker-rate scale per round, open loop (no probe, no feedback)
        s["step"] = ("frozen",) + NESTEROV
        s["lrfbw"] = s["reject"] = base != "fzl_h3w2"
        s["fz_key"], s["fz_scale"] = ("pooled" if base == "rec_fzph3w2" else "rate"), base == "fzl_h3w2"
    elif base == "lrfbw_fedavg_rj":
        s["lrfbw"], s["reject"] = True, True
    elif base == "dog":
        s["inner"] = "dog"
    elif base == "fedadam":
        s["step"] = ("fedadam",) + FEDADAM
    elif base == "fedlaw":
        s["step"] = ("fedlaw",)
    elif base != "fedavg":
        raise ValueError(arm)
    return s


class Run:
    def __init__(self, case):
        self.case = case
        self.dev = get_device()
        torch.manual_seed(case["seed"])
        random.seed(case["seed"])
        self.rng = random.Random(case["seed"] * 31 + 7)
        self.task = task_module().make_task(case["design"], case["block_seed"], case["seed"], M, self.dev, SIZE)
        self.gen = torch.Generator(device=self.dev).manual_seed(case["seed"])
        self.pgen = torch.Generator(device=self.dev).manual_seed(case["seed"] * 7919 + 1)
        self.rgen = torch.Generator(device=self.dev).manual_seed(case["seed"] * 15485863 + 3)
        self.rrng = random.Random(case["seed"] * 104723 + 11)
        self.n_routers = 0
        self.spec = arm_spec(case["arm"])
        if self.spec["step"][0] == "frozen":
            with open(os.environ["DF_FZ_SCHED"]) as fh:
                sched = json.load(fh)
            self.fz = sched["pooled" if self.spec["fz_key"] == "pooled" else str(case["lr"])]
        self.inner = self.spec["inner"] or os.environ.get("DF_INNER", self.task.default_inner)
        self.keep_inner = os.environ.get("DF_KEEP_INNER", "1" if self.inner in ("adamw", "adam", "dog")
                                         else "0") == "1"
        self.bsz = int(os.environ.get("DF_BSZ", str(self.task.default_bsz)))
        self.base_lr, self.mom = case["lr"], case["mom"]
        self.worker_lr = [3.0 if case["design"] == "nuisance_lr" and self.task.groups[i] == 1 else 1.0
                          for i in range(M)]
        self.scratch = self.task.model()
        self.models = [self.task.model() for _ in range(M)]
        self.opts = [None] * M
        self.wsteps = [0] * M
        self.probe_fw = 0
        self.router_steps = 0
        self.train_fw = 0

    def make_opt(self, params, lr):
        if self.inner == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=self.mom)
        if self.inner == "adamw":
            return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
        if self.inner == "adam":
            return torch.optim.Adam(params, lr=lr)
        return DoG(params)

    def local(self, i, x, lr):
        m = load(self.models[i], x)
        if self.opts[i] is None or not self.keep_inner:
            self.opts[i] = self.make_opt(m.parameters(), lr)
        m.train()
        gproxy = self.opus_proxy(m, i) if self.spec["opusdata"] else None
        for _ in range(H):
            warm = min(1.0, (self.wsteps[i] + 1) / WARMUP) if WARMUP > 0 else 1.0
            for g in self.opts[i].param_groups:
                g["lr"] = lr * warm
            self.wsteps[i] += 1
            batch = self.opus_batch(m, i, gproxy) if gproxy is not None else \
                self.task.train_batch(i, self.gen, self.bsz)
            self.opts[i].zero_grad(set_to_none=True)
            self.task.loss(m, batch).backward()
            if CLIP > 0:
                torch.nn.utils.clip_grad_norm_(m.parameters(), CLIP)
            self.opts[i].step()
        self.train_fw += 3 * H * self.bsz
        return flat(m)

    @torch.no_grad()
    def ex_loss(self, vec, batch):
        self.probe_fw += len(batch[0])
        return self.task.example_loss(load(self.scratch, vec).eval(), batch)

    @torch.no_grad()
    def gloss(self, vec, batch):
        if self.spec.get("gscore"):
            return -self.ex_score(vec, batch).float()
        lv = self.ex_loss(vec, batch)
        return 1.0 - torch.exp(-lv) if self.spec.get("bounded") else lv

    @torch.no_grad()
    def ex_score(self, vec, batch):
        self.probe_fw += len(batch[0])
        return self.task.example_score(load(self.scratch, vec).eval(), batch)

    def worker_signal(self, e, endpoints, k=4, up_rounds=2, harm_rounds=1):
        pick = self.rng.sample(e["members"], min(k, len(e["members"])))
        ups, harms = [], []
        for i in pick:
            d = endpoints[i] - e["x"]
            batch = self.task.train_batch(i, self.gen, self.bsz)
            l0, l1, l2 = [self.ex_loss(e["x"] + a * d, batch).mean().item() for a in (0.0, 1.0, 2.0)]
            up, harm = l1 - l2, l1 - l0
            ups.append(up if math.isfinite(up) else -1e9)
            harms.append(harm if math.isfinite(harm) else 1e9)

        def sig(v):
            if len(v) < 2:
                return -1.0
            mean = sum(v) / len(v)
            sd = (sum((a - mean) ** 2 for a in v) / (len(v) - 1)) ** 0.5
            return mean - sd / math.sqrt(len(v))
        st = e["lr_state"]
        if sig(harms) > 0:
            st["up"], st["harm"] = 0, st.get("harm", 0) + 1
            if st["harm"] >= harm_rounds:
                st["harm"] = 0
                return 0.5
            return 1.0
        st["harm"] = 0
        st["up"] = st.get("up", 0) + 1 if sig(ups) > 0 else 0
        if st["up"] >= up_rounds:
            st["up"] = 0
            return 2.0
        return 1.0

    def guard(self, e, dbar, pb, a_c, b_c, z=1.0):
        if len(pb[0]) < 16:
            return 1.0, 0.0
        l_base = self.gloss(e["x"] + dbar, pb)
        l_c = self.gloss(e["x"] + a_c * (dbar + b_c * e["v"]), pb)
        imp = l_base - l_c
        if not torch.isfinite(imp).all():
            return 1.0, 0.0
        e["ema"] = LAM * e.get("ema", 0.0) + (1 - LAM) * imp.mean().item()
        se = z * imp.std().item() / math.sqrt(len(imp)) * math.sqrt((1 - LAM) / (1 + LAM))
        return (a_c, b_c) if e["ema"] + se >= 0 else (1.0, 0.0)

    def guard_nesterov(self, e, dbar, pb, a_n, b_n, z=1.0, conservative=False, restart=False, restart_z=0.0,
                       always=False, hyst=0.0, cusum_h=0.0, warm=0):
        """Guard between the plain FedAvg step and DiLoCo's outer Nesterov step on the probe rows. Default: Nesterov
        unless the probe finds it worse; conservative: plain averaging unless the probe finds Nesterov better;
        restart: as default, but a Nesterov step that would raise the probe loss above the current model's is replaced
        by a plain step with the momentum reset (function-value restart, O'Donoghue and Candes 2015); restart_z > 0
        restarts only when the paired probe increase exceeds restart_z standard errors; always: Nesterov every round
        unless the restart fires (adaptive restart of an always-on accelerated step); hyst = c > 0: a hysteresis band,
        enter Nesterov by the default rule (EMA + z se >= 0), leave it only when EMA + c se < 0 or the restart fires;
        cusum_h = h > 0: cumulative restart, S <- max(0, S + t) with t the paired increase over its standard error, restart
        (and reset S) when S > h; warm = W > 0: plain steps for the first W calls (a forced warm-up), the statistics
        still updated."""
        v_new = dbar + b_n * e["v"]
        if len(pb[0]) < 16:
            return False, v_new
        x_n = e["x"] + a_n * (dbar + b_n * v_new)
        lb_ce, ln_ce = self.ex_loss(e["x"] + dbar, pb), self.ex_loss(x_n, pb)
        if self.spec.get("gscore"):
            l_base, l_n = -self.ex_score(e["x"] + dbar, pb).float(), -self.ex_score(x_n, pb).float()
        elif self.spec.get("bounded"):
            l_base, l_n = 1.0 - torch.exp(-lb_ce), 1.0 - torch.exp(-ln_ce)
        else:
            l_base, l_n = lb_ce, ln_ce
        imp = l_base - l_n
        if not torch.isfinite(imp).all():
            return False, v_new
        # diagnostics: the paired improvement of the Nesterov candidate under the cross-entropy and under the bounded
        # loss (same forwards), and with DF_DIAG_SCORE=1 under the task score (two extra forwards, not counted)
        ic, ib = lb_ce - ln_ce, torch.exp(-ln_ce) - torch.exp(-lb_ce)
        diag = [round(ic.mean().item(), 5), round(ic.std().item() / math.sqrt(len(ic)), 5),
                round(ib.mean().item(), 5), round(ib.std().item() / math.sqrt(len(ib)), 5)]
        if os.environ.get("DF_DIAG_SCORE") == "1":
            with torch.no_grad():
                sb = self.task.example_score(load(self.scratch, e["x"] + dbar).eval(), pb).float()
                sn = self.task.example_score(load(self.scratch, x_n).eval(), pb).float()
            isc = sn - sb
            if torch.isfinite(isc).all():
                diag += [round(isc.mean().item(), 5), round(isc.std().item() / math.sqrt(len(isc)), 5)]
        if self.spec.get("exit_after_pos") and not e.get("seen_pos") and imp.mean().item() > 0:
            e["ema"] = 0.0  # the first favourable call ends the start-up transient; its evidence is not carried
        if not (self.spec.get("fresh_ema") and warm and e.get("gn_round", 0) < warm):
            e["ema"] = LAM * e.get("ema", 0.0) + (1 - LAM) * imp.mean().item()
        e.setdefault("ema", 0.0)
        se = z * imp.std().item() / math.sqrt(len(imp)) * math.sqrt((1 - LAM) / (1 + LAM))
        if self.spec.get("exit_after_pos") and imp.mean().item() > 0:
            e["seen_pos"] = True
        if self.spec.get("start_n") and hyst and e.get("gn_round", 0) == warm:
            e["n_mode"] = True
        use = True if always else e["ema"] - se > 0 if conservative else e["ema"] + se >= 0
        if hyst and e.get("n_mode"):
            use = e["ema"] + hyst * se / max(z, 1e-9) >= 0
            if self.spec.get("exit_after_pos") and not e.get("seen_pos"):
                use = True
        e["gn_round"] = e.get("gn_round", 0) + 1
        if warm and e["gn_round"] <= warm:
            use = False
        with torch.no_grad():
            m_cur = load(self.scratch, e["x"]).eval()
            l0 = self.task.example_loss(m_cur, pb)
            if self.spec.get("gscore"):
                l0 = -self.task.example_score(m_cur, pb).float()
            elif self.spec.get("bounded"):
                l0 = 1.0 - torch.exp(-l0)
            d = l_n - l0
            q0 = -self.task.example_score(m_cur, pb).float() if self.spec.get("rb_metric") == "score" else l0
        if torch.isfinite(q0).all():
            e["l0_stat"] = (q0.mean().item(), q0.std().item() / math.sqrt(len(q0)))
        if restart or cusum_h:
            self.probe_fw += len(pb[0])
        if torch.isfinite(d).all():
            e.setdefault("rstat", []).append([round(d.mean().item(), 5), round(d.std().item() / math.sqrt(len(d)), 5),
                                              round(imp.mean().item(), 5), round(imp.std().item() / math.sqrt(len(imp)), 5)]
                                             + diag + [0])
        if cusum_h and torch.isfinite(d).all():
            t = d.mean().item() / max(d.std().item() / math.sqrt(len(d)), 1e-12)
            e["cus"] = max(0.0, e.get("cus", 0.0) + t)
        if use and cusum_h:
            if e.get("cus", 0.0) > cusum_h:
                e["cus"] = 0.0
                e["restarts"] = e.get("restarts", 0) + 1
                e["v_reset"] = True
                if e.get("rstat"):
                    e["rstat"][-1][-1] = 1
                return False, v_new
        elif use and restart:
            if d.mean().item() > restart_z * d.std().item() / math.sqrt(len(d)):
                e["restarts"] = e.get("restarts", 0) + 1
                e["v_reset"] = True
                e["n_mode"] = False
                if e.get("rstat"):
                    e["rstat"][-1][-1] = 1
                return False, v_new
        if hyst:
            e["n_mode"] = use
        return use, v_new

    def fedlaw(self, e, endpoints, pb, steps=10, lr=0.05):
        """FedLAW (Li et al., ICML 2023): learn softmax aggregation weights and a global shrinking factor on the
        server proxy (here the probe rows) by Adam; the new model is gamma * sum_i lambda_i theta_i."""
        ths = torch.stack([endpoints[i] for i in e["members"]])
        w = torch.zeros(len(ths), device=self.dev)
        gam = torch.ones((), device=self.dev)
        st = {"mw": torch.zeros_like(w), "vw": torch.zeros_like(w), "mg": torch.zeros_like(gam),
              "vg": torch.zeros_like(gam)}
        for t in range(1, steps + 1):
            lam = torch.softmax(w, 0)
            base = lam @ ths
            m = load(self.scratch, gam * base)
            m.train()
            m.zero_grad(set_to_none=True)
            self.task.example_loss(m, pb).mean().backward()
            g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                           for p in m.parameters()]).detach()
            m.zero_grad(set_to_none=True)
            self.probe_fw += 3 * len(pb[0])
            if not torch.isfinite(g).all():
                break
            dlam = gam * (ths @ g)
            dw = lam * (dlam - (lam * dlam).sum())
            dg = base @ g
            for key, grad in (("w", dw), ("g", dg)):
                st["m" + key] = 0.9 * st["m" + key] + 0.1 * grad
                st["v" + key] = 0.999 * st["v" + key] + 0.001 * grad * grad
                step = lr * (st["m" + key] / (1 - 0.9 ** t)) / ((st["v" + key] / (1 - 0.999 ** t)).sqrt() + 1e-8)
                if key == "w":
                    w = w - step
                else:
                    gam = gam - step
        return gam * (torch.softmax(w, 0) @ ths), gam.item()

    @torch.no_grad()
    def opus_proxy(self, m, i):
        """Last-layer proxy gradient (C x D) of the probe rows this worker's expert serves (its group's rows when
        the layout is split, all rows otherwise), at the worker's round-start model."""
        pb, own = self.cur_probe
        if self.cur_split:
            rows = own == self.task.groups[i]
            pb = tuple(t[rows] for t in pb)
        if len(pb[0]) < 8:
            return None
        m.eval()
        h, logits = self.task.features_logits(m, pb[0])
        err = torch.softmax(logits, 1) - torch.nn.functional.one_hot(pb[1], logits.shape[1]).float()
        m.train()
        self.probe_fw += len(pb[0])
        return err.T @ h / len(pb[0])

    @torch.no_grad()
    def opus_batch(self, m, i, gproxy):
        """OPUS-style data selection with ghost last-layer gradients: score 2x candidates by alignment of their
        last-layer gradient with the proxy gradient, Boltzmann-sample the batch."""
        cand = self.task.train_batch(i, self.gen, 2 * self.bsz)
        m.eval()
        h, logits = self.task.features_logits(m, cand[0])
        m.train()
        err = torch.softmax(logits, 1) - torch.nn.functional.one_hot(cand[1], logits.shape[1]).float()
        u = torch.einsum("nc,cd,nd->n", err, gproxy, h)
        z = (u - u.mean()) / (u.std() + 1e-12)
        idx = torch.multinomial(torch.softmax(z, 0), self.bsz, replacement=False, generator=self.gen)
        self.probe_fw += 2 * self.bsz
        return tuple(t[idx] for t in cand)

    def probe_grad(self, x, pb):
        m = load(self.scratch, x)
        m.train()
        m.zero_grad(set_to_none=True)
        self.task.example_loss(m, pb).mean().backward()
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                       for p in m.parameters()]).detach()
        m.zero_grad(set_to_none=True)
        self.probe_fw += 3 * len(pb[0])
        return g

    def best_alpha(self, base, d, pb, alphas=(1.0, 2.0, 4.0)):
        """Re-tuned candidate: base + a d with a chosen on the probe rows (joint split scoring)."""
        if len(pb[0]) < 8:
            return base + d
        losses = [self.ex_loss(base + a * d, pb).mean().item() for a in alphas]
        losses = [v if math.isfinite(v) else 1e9 for v in losses]
        return base + alphas[min(range(len(alphas)), key=lambda j: losses[j])] * d

    def probe_sample(self):
        """Probe batch from the serving distribution: the task's own mix, or, with DF_SERVE_PI = pi, a share pi of
        rows owned by group 0 (serving-mixture shift; the workers' training mix is unchanged)."""
        pi = getattr(self, "serve_pi", SERVE_PI)
        if pi < 0:
            return self.task.probe_batch(self.pgen, MPROBE)
        big, own = self.task.probe_batch(self.pgen, 4 * MPROBE)
        n0 = int(round(pi * MPROBE))
        i0 = (own == 0).nonzero().squeeze(1)[:n0]
        i1 = (own == 1).nonzero().squeeze(1)[:MPROBE - len(i0)]
        idx = torch.cat([i0, i1])
        return tuple(t[idx] for t in big), own[idx]

    def opus_select(self, e, endpoints, pb, rho=0.5, tau=1.0):
        """OPUS-style worker selection (arXiv 2602.05400): utility of worker i = first-order probe-loss decrease of
        its effective update minus the redundancy with already-selected updates (H ~ I); Boltzmann sampling of
        ceil(rho * n) workers on standardized utilities; returns the mean selected update."""
        m = load(self.scratch, e["x"])
        m.train()
        m.zero_grad(set_to_none=True)
        self.task.example_loss(m, pb).mean().backward()
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                       for p in m.parameters()]).detach()
        m.zero_grad(set_to_none=True)
        self.probe_fw += 3 * len(pb[0])
        deltas = {i: endpoints[i] - e["x"] for i in e["members"]}
        remaining = list(e["members"])
        k = max(2, math.ceil(rho * len(remaining)))
        selected, acc = [], torch.zeros_like(g)
        for _ in range(k):
            u = torch.stack([-(deltas[i] @ g) / k - (deltas[i] @ acc) / (k * k) for i in remaining])
            u = torch.nan_to_num(u, nan=-1e9, posinf=-1e9, neginf=-1e9)
            z = (u - u.mean()) / (u.std() + 1e-12) if len(u) > 1 else torch.zeros_like(u)
            j = torch.multinomial(torch.softmax(z / tau, 0), 1, generator=self.gen).item()
            i = remaining.pop(j)
            selected.append(i)
            acc = acc + deltas[i]
        return torch.stack([deltas[i] for i in selected]).mean(0)

    def new_router(self):
        """Router with its own initialization stream, so creating it leaves the global RNG state untouched."""
        self.n_routers += 1
        devs = [self.dev] if self.dev.type == "cuda" else []
        with torch.random.fork_rng(devices=devs):
            torch.manual_seed(self.case["seed"] * 7907 + self.n_routers)
            return self.task.router()

    def train_router(self, router, ropt, assign, steps):
        """Router training draws only from its own streams (self.rrng, self.rgen), not the workers' data stream, so a
        candidate that is never committed leaves the training trajectory unchanged."""
        router.train()
        per = max(1, self.bsz // 4)
        for _ in range(steps):
            ws = self.rrng.sample(range(M), min(4, M))
            xs = torch.cat([self.task.router_batch(w, self.rgen, per) for w in ws])
            ys = torch.cat([torch.full((per,), assign[w], device=self.dev, dtype=torch.long) for w in ws])
            ropt.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(router(xs), ys).backward()
            ropt.step()
        self.router_steps += steps

    @torch.no_grad()
    def route(self, router, batch):
        router.eval()
        return router(self.task.router_inputs(batch)).argmax(1)

    @torch.no_grad()
    def spectral(self, endpoints, cbatch):
        out = torch.stack([self.task.model_outputs(load(self.scratch, endpoints[i]).eval(), cbatch)
                           for i in range(M)]).float()
        self.probe_fw += M * len(cbatch[0])
        out = out - out.mean(2, keepdim=True)
        u = (out - out.mean(0, keepdim=True)).reshape(M, -1)
        if not torch.isfinite(u).all():
            return [0] * M
        try:
            _, vecs = torch.linalg.eigh((u @ u.T).double().cpu())
        except RuntimeError:
            return [0] * M
        return (vecs[:, -1] > 0).long().tolist()

    @torch.no_grad()
    def spectral_delta(self, endpoints):
        """Candidate partition from the workers' parameter endpoints (centered, unit-normalized), no probe forwards."""
        d = torch.stack([endpoints[i] for i in range(M)]).float()
        d = d - d.mean(0, keepdim=True)
        d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-12)
        if not torch.isfinite(d).all():
            return [0] * M
        try:
            _, vecs = torch.linalg.eigh((d @ d.T).double().cpu())
        except RuntimeError:
            return [0] * M
        return (vecs[:, -1] > 0).long().tolist()

    @torch.no_grad()
    def kim_partition(self, endpoints):
        """Accumulated displacement profiles (CFL-GP, Kim et al., ICML 2024): each round adds every worker's centered,
        unit-normalized displacement from the shared start to its profile; the split is the sign of the top
        eigenvector of the profiles' Gram matrix. No probe forwards."""
        d = torch.stack([endpoints[i] for i in range(M)]).float()
        d = d - d.mean(0, keepdim=True)
        d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-12)
        if not torch.isfinite(d).all():
            return [0] * M
        d = d.cpu()
        self.kprof = d if getattr(self, "kprof", None) is None else self.kprof + d
        try:
            _, vecs = torch.linalg.eigh((self.kprof @ self.kprof.T).double())
        except RuntimeError:
            return [0] * M
        return (vecs[:, -1] > 0).long().tolist()

    def ev_gate(self, state, adv, k_cand, delta=0.05, sopt=0.01, lams=(5.0, 10.0, 20.0, 40.0, 80.0)):
        """Mixture e-process on per-round mean advantages with variance bound se^2 + sopt^2; restarted per
        candidate with delta-spending 6 delta / (pi^2 k^2)."""
        mean, se = adv.mean().item(), adv.std().item() / math.sqrt(max(len(adv), 2))
        state["split_n"] = state.get("split_n", 0) + 1
        s2 = se ** 2 + sopt ** 2
        logw = state.setdefault("split_logw", [0.0] * len(lams))
        for j, lam in enumerate(lams):
            logw[j] += lam * mean - lam * lam * s2 / 2
        lw = math.log(sum(math.exp(min(v, 700.0)) for v in logw) / len(logw))
        return lw >= math.log(math.pi ** 2 * k_cand ** 2 / (6 * delta))

    def evb_gate(self, state, adv, k_cand, delta=0.05, lams=(0.025, 0.05, 0.1, 0.2, 0.4)):
        """Betting e-process on per-example advantages clipped to [-LCLIP, LCLIP]: wealth prod (1 + lam x) for each lam
        with lam * LCLIP < 1, averaged over lams; a nonnegative supermartingale whenever the clipped advantage has
        conditional mean <= 0 given the past (no variance assumption). Restarted per candidate, delta-spending
        6 delta / (pi^2 k^2)."""
        x = adv.clamp(-LCLIP, LCLIP).double()
        state["split_n"] = state.get("split_n", 0) + 1
        logw = state.setdefault("split_logw_b", [0.0] * len(lams))
        for j, lam in enumerate(lams):
            logw[j] += torch.log1p(lam * x).sum().item()
        lw = math.log(sum(math.exp(min(v, 700.0)) for v in logw) / len(logw))
        return lw >= math.log(math.pi ** 2 * k_cand ** 2 / (6 * delta))

    def ema_gate(self, state, key, adv, z):
        mean, se = adv.mean().item(), adv.std().item() / math.sqrt(max(len(adv), 2))
        n = state.get(key + "_n", 0) + 1
        state[key + "_n"] = n
        state[key] = LAM * state.get(key, 0.0) + (1 - LAM) * mean
        corr = 1 - LAM ** n
        se_ema = se * math.sqrt((1 - LAM) / (1 + LAM) * (1 - LAM ** (2 * n))) / corr
        return state[key] / corr > z * se_ema

    @torch.no_grad()
    def sel_eval(self, x):
        """Selection-probe (score, loss) of a single model, on the same block-seeded selection probe as the end-of-run
        sel_score; draws only from its own generator (DF_SEL_CKPT=1 logs it at the 1/4, 1/2, 3/4 checkpoints)."""
        sgen = torch.Generator(device=self.dev).manual_seed(int(self.case.get("block_seed", 0)) * 104729 + 17)
        sel_pb, _ = self.task.probe_batch(sgen, 4 * MPROBE)
        m = load(self.scratch, x).eval()
        return [self.task.example_score(m, sel_pb).float().mean().item(), self.task.example_loss(m, sel_pb).mean().item()]

    @torch.no_grad()
    def routed_score(self, vecs, router, batch):
        scores = torch.stack([self.ex_score(v, batch) for v in vecs])
        if len(vecs) == 1:
            return scores[0]
        rt = self.route(router, batch)
        return scores[rt, torch.arange(scores.shape[1], device=self.dev)]

    @torch.no_grad()
    def routed_score_mix(self, vecs, router, batch):
        """Per-row score with the two experts' logits mixed by the router's label-free reliability on this batch."""
        if getattr(self, "scratch2", None) is None:
            with torch.random.fork_rng(devices=[self.dev] if self.dev.type == "cuda" else []):
                self.scratch2 = self.task.model()
        m0, m1 = load(self.scratch, vecs[0]).eval(), load(self.scratch2, vecs[1]).eval()
        self.probe_fw += 4 * len(batch[0])
        better = (self.task.example_loss(m1, batch) < self.task.example_loss(m0, batch)).long()
        rt = self.route(router, batch)
        w = min(max((rt == better).float().mean().item(), 0.5), 1.0)
        w0 = torch.where(rt == 0, torch.full_like(rt, w, dtype=torch.float), torch.full_like(rt, 1 - w, dtype=torch.float))
        return self.task.example_score_mix2(m0, m1, w0, batch)

    @torch.no_grad()
    def routed_loss(self, vecs, router, batch):
        losses = torch.stack([self.ex_loss(v, batch) for v in vecs])
        rt = self.route(router, batch)
        return losses[rt, torch.arange(losses.shape[1], device=self.dev)]

    def new_expert(self, x, members, v=None, parent=None):
        e = {"x": x, "v": torch.zeros_like(x) if v is None else v.clone(), "members": list(members),
             "lr_scale": parent["lr_scale"] if parent else 1.0, "lr_state": {}, "cusum": 0.0}
        if parent and "ema" in parent:
            e["ema"] = parent["ema"]
        return e

    @torch.no_grad()
    def evaluate(self, experts, router):
        groups = self.task.groups
        own_map = {g: max(range(len(experts)), key=lambda k: sum(groups[i] == g for i in experts[k]["members"]))
                   for g in set(groups)}
        routed, owned, hits, owners = [], [], [], []
        both = hasattr(self.task, "example_scores_both")
        routed_s, owned_s = [], []
        anti, anti_s = [], []  # two experts: each row served by the expert that does not own its group
        for batch, owner in self.task.test_batches():
            owners.append(owner)
            if both:
                pairs = [self.task.example_scores_both(load(self.scratch, e["x"]).eval(), batch) for e in experts]
                sc = torch.stack([p[0] for p in pairs])
                scs = torch.stack([p[1] for p in pairs])
            else:
                sc = torch.stack([self.task.example_score(load(self.scratch, e["x"]).eval(), batch) for e in experts])
                scs = sc
            ar = torch.arange(sc.shape[1], device=self.dev)
            if len(experts) == 1:
                routed.append(sc[0])
                owned.append(sc[0])
                routed_s.append(scs[0])
                owned_s.append(scs[0])
            else:
                rt = self.route(router, batch)
                routed.append(sc[rt, ar])
                routed_s.append(scs[rt, ar])
                om = torch.tensor([own_map[int(o)] for o in owner.tolist()], device=self.dev)
                owned.append(sc[om, ar])
                owned_s.append(scs[om, ar])
                if len(experts) == 2:
                    anti.append(sc[1 - om, ar])
                    anti_s.append(scs[1 - om, ar])
                hits.append((rt == om).float())
        served = self.task.metrics(torch.cat(routed))
        owner_m = self.task.metrics(torch.cat(owned))
        anti_m = self.task.metrics(torch.cat(anti)) if anti else None
        if SHRINK and len(experts) == 2 and hasattr(self.task, "example_score_mix2") and getattr(self, "cur_probe", None):
            pb, pown = self.cur_probe
            want = torch.tensor([own_map[int(o)] for o in pown.tolist()], device=self.dev)
            r_hat = (self.route(router, pb) == want).float().mean().item()
            w = min(max(r_hat, 0.5), 1.0)
            if getattr(self, "scratch2", None) is None:
                with torch.random.fork_rng(devices=[self.dev] if self.dev.type == "cuda" else []):
                    self.scratch2 = self.task.model()
            mods = [load(self.scratch, experts[0]["x"]).eval(), load(self.scratch2, experts[1]["x"]).eval()]
            mixed = []
            for batch, owner in self.task.test_batches():
                rt = self.route(router, batch)
                w0 = torch.where(rt == 0, torch.full_like(rt, w, dtype=torch.float), torch.full_like(rt, 1 - w, dtype=torch.float))
                with torch.no_grad():
                    mixed.append(self.task.example_score_mix2(mods[0], mods[1], w0, batch))
            served["mix"] = {**self.task.metrics(torch.cat(mixed)), "r_probe": r_hat, "a": 2 * w - 1}
            # label-free reliability: how often the router sends a probe row to the expert with the lower loss on it
            with torch.no_grad():
                better = (self.task.example_loss(mods[1], pb) < self.task.example_loss(mods[0], pb)).long()
            r_lf = (self.route(router, pb) == better).float().mean().item()
            w_lf = min(max(r_lf, 0.5), 1.0)
            mixed_lf = []
            for batch, owner in self.task.test_batches():
                rt = self.route(router, batch)
                w0 = torch.where(rt == 0, torch.full_like(rt, w_lf, dtype=torch.float),
                                 torch.full_like(rt, 1 - w_lf, dtype=torch.float))
                with torch.no_grad():
                    mixed_lf.append(self.task.example_score_mix2(mods[0], mods[1], w0, batch))
            served["mix_lf"] = {**self.task.metrics(torch.cat(mixed_lf)), "r_lf": r_lf, "a": 2 * w_lf - 1}
            # parameter-space version: shrink both experts toward their mean by a = 2w - 1, then route as usual
            c = (experts[0]["x"] + experts[1]["x"]) / 2
            xs = [c + (2 * w - 1) * (e["x"] - c) for e in experts]
            pm = [load(self.scratch, xs[0]).eval(), load(self.scratch2, xs[1]).eval()]
            psc = []
            for batch, owner in self.task.test_batches():
                rt = self.route(router, batch)
                with torch.no_grad():
                    s0, s1 = self.task.example_score(pm[0], batch), self.task.example_score(pm[1], batch)
                psc.append(torch.where(rt == 0, s0, s1))
            served["pshr"] = {**self.task.metrics(torch.cat(psc)), "a": 2 * w - 1}
        if both:
            for res, sc in ((served, torch.cat(routed_s)), (owner_m, torch.cat(owned_s))):
                nll_s = float(-sc.detach().double().mean().cpu())
                res["nll_suffix"], res["ppl_suffix"] = nll_s, math.exp(nll_s)
        if both:  # suffix NLL on two disjoint halves of the test windows (rule in uk_halves)
            dom = getattr(self.task, "test_domains", None)
            for res, scs_all in ((served, torch.cat(routed_s)), (owner_m, torch.cat(owned_s))):
                nll_ex = -scs_all.detach().double()
                if dom is not None and len(dom) == len(nll_ex):
                    d = dom.to(nll_ex.device)
                    half = torch.zeros_like(d)
                    for v in d.unique().tolist():
                        m = d == v
                        half[m] = torch.arange(int(m.sum()), device=d.device) % 2
                    names = list(getattr(self.task, "domains", ()))
                    res["uk_nll_suffix_dom_half"] = {
                        (names[v] if v < len(names) else str(v)): [float(nll_ex[(d == v) & (half == hh)].mean().cpu())
                                                                   for hh in (0, 1)]
                        for v in d.unique().tolist()}
                    res["uk_halves"] = "alternate_within_domain"
                else:
                    half = torch.arange(len(nll_ex), device=nll_ex.device) % 2
                    res["uk_halves"] = "index_parity"
                res["uk_nll_suffix_half0"] = float(nll_ex[half == 0].mean().cpu())
                res["uk_nll_suffix_half1"] = float(nll_ex[half == 1].mean().cpu())
                res["uk_half_n"] = [int((half == 0).sum()), int((half == 1).sum())]
                if getattr(self, "uk_final_eval", False):
                    res["uk_nll_suffix_windows"] = [round(x, 5) for x in nll_ex.cpu().tolist()]
        if both and anti:
            nll_a = float(-torch.cat(anti_s).detach().double().mean().cpu())
            anti_m["nll_suffix"], anti_m["ppl_suffix"] = nll_a, math.exp(nll_a)
        if anti_m is not None:
            owner_m["anti"] = anti_m
        if hits:
            served["routing_acc"] = torch.cat(hits).mean().item()
        pi = getattr(self, "serve_pi", SERVE_PI)
        if both:
            # per-group unseen-suffix NLL (groups = the test windows' owners) and its serving-share mixture, the
            # aggregation pi * mean(group 0) + (1 - pi) * mean(group 1)
            own = torch.cat(owners)
            for res, scs_all in ((served, torch.cat(routed_s)), (owner_m, torch.cat(owned_s))):
                nll_ex = -scs_all.detach().double()
                for g in (0, 1):
                    m = own == g
                    res[f"nll_suffix_g{g}"] = float(nll_ex[m].mean().cpu()) if m.any() else None
                    res[f"suffix_windows_g{g}"] = int(m.sum().item())
                if pi >= 0 and res["nll_suffix_g0"] is not None and res["nll_suffix_g1"] is not None:
                    mix = pi * res["nll_suffix_g0"] + (1 - pi) * res["nll_suffix_g1"]
                    res["nll_suffix_pi"], res["ppl_suffix_pi"] = mix, math.exp(mix)
        if pi >= 0:
            own = torch.cat(owners)
            for res, sc in ((served, torch.cat(routed)), (owner_m, torch.cat(owned))):
                parts = [sc[own == g].float().mean().item() if (own == g).any() else float("nan") for g in (0, 1)]
                res["score_pi"] = pi * parts[0] + (1 - pi) * parts[1]
        return served, owner_m

    def run(self):
        t0 = time.time()
        spec, task = self.spec, self.task
        rounds = max(1, BUDGET // H)
        if os.environ.get("DF_SMOKE") == "1":
            rounds = 3
        x0 = flat(task.model())
        experts = [self.new_expert(x0, range(M))]
        router, ropt, cand_key, sstate, events, actions = None, None, None, {}, [], []
        n_cand = 0
        prev_key = None
        diag = []
        probe_curve, checkpoints, pnorm, sel_ckpt = [], [], [], []
        pdiag, self.kprof = [], None
        with torch.random.fork_rng(devices=[self.dev] if self.dev.type == "cuda" else []):
            params = list(task.model().parameters())
            self.wmask = torch.cat([torch.full((p.numel(),), p.dim() >= 2, dtype=torch.bool)
                                    for p in params]).to(self.dev)
            self.conv_slices, off = [], 0
            for p in params:
                if p.dim() == 4:
                    self.conv_slices.append((off, off + p.numel()))
                off += p.numel()
        cbatch = task.cluster_inputs()
        if spec["structure"] == "ifca":
            torch.manual_seed(self.case["seed"] + 10007)
            x1 = flat(task.model())
            experts = [self.new_expert(x0, range(0, M, 2)), self.new_expert(x1, range(1, M, 2))]
            router = self.new_router()
            ropt = torch.optim.Adam(router.parameters(), lr=1e-3)
        if spec["structure"] == "oracle" and self.case["design"] != "null" and not spec.get("split_at"):
            g = list(task.groups)
            if spec.get("mis_k"):
                rng_m = random.Random(int(self.case.get("block_seed", 0)) * 7919 + 17)
                for c in (0, 1):
                    for i in rng_m.sample([w for w in range(M) if task.groups[w] == c], spec["mis_k"]):
                        g[i] = 1 - c
                events.append(["misassigned", [i for i in range(M) if g[i] != task.groups[i]]])
            experts = [self.new_expert(x0, [i for i in range(M) if g[i] == c]) for c in (0, 1)]
            router = self.new_router()
            ropt = torch.optim.Adam(router.parameters(), lr=1e-3)
            self.train_router(router, ropt, list(task.groups) if spec.get("router_true") else g, R_INIT)
            events.append(["split", 0])
        if spec["structure"] == "oracle" and self.case["design"] != "null" and spec.get("router_early"):
            router = self.new_router()
            ropt = torch.optim.Adam(router.parameters(), lr=1e-3)
            self.train_router(router, ropt, task.groups, R_INIT)
        self.serve_pi = SERVE_PI
        for r in range(rounds):
            if SERVE_SWITCH and r == SERVE_SWITCH[0]:
                self.serve_pi = SERVE_SWITCH[1]
                events.append(["serve_switch", r, SERVE_SWITCH[1]])
            if (spec["structure"] == "oracle" and spec.get("split_at") == r and len(experts) == 1
                    and self.case["design"] != "null"):
                g, parent = task.groups, experts[0]
                experts = [self.new_expert(parent["x"].clone(), [i for i in range(M) if g[i] == c], parent["v"], parent)
                           for c in (0, 1)]
                if not spec.get("router_early"):
                    router = self.new_router()
                    ropt = torch.optim.Adam(router.parameters(), lr=1e-3)
                    self.train_router(router, ropt, g, R_INIT)
                events.append(["split", r])
            pb, pown = self.probe_sample()
            if spec["structure"] == "ifca" and r > 0:
                for i in range(M):
                    batch = task.train_batch(i, self.gen, self.bsz)
                    losses = [self.ex_loss(e["x"], batch).mean().item() for e in experts]
                    losses = [v if math.isfinite(v) else 1e9 for v in losses]
                    best = min(range(len(experts)), key=lambda k: losses[k])
                    for e in experts:
                        if i in e["members"]:
                            e["members"].remove(i)
                    experts[best]["members"].append(i)
            self.cur_probe, self.cur_split = (pb, pown), len(experts) == 2
            if spec.get("fz_scale"):
                for e in experts:
                    e["lr_scale"] = self.fz["train_scale"][min(r, len(self.fz["train_scale"]) - 1)]
            endpoints = {}
            for e in experts:
                for i in e["members"]:
                    endpoints[i] = self.local(i, e["x"], self.base_lr * e["lr_scale"] * self.worker_lr[i])
            kparts = (self.kim_partition(endpoints) if len(experts) == 1 and (spec.get("pkim") or PDIAG)
                      and spec["structure"] in ("dynamic", None) else None)
            if PDIAG and kparts is not None:
                gt = list(task.groups)
                err = lambda p: min(sum(a != b for a, b in zip(p, gt)), sum(a == b for a, b in zip(p, gt))) / M
                fw0 = self.probe_fw
                po = self.spectral(endpoints, cbatch)
                self.probe_fw = fw0
                pdiag.append([r, err(po), err(self.spectral_delta(endpoints)), err(kparts)])
            route = self.route(router, pb) if len(experts) == 2 else torch.zeros(len(pb[0]), dtype=torch.long,
                                                                                    device=self.dev)
            acts = []
            uk_amp, uk_shr = spec.get("uk_amp", 1.0), spec.get("uk_shr", 1.0)
            for k, e in enumerate(experts):
                if not e["members"]:
                    acts.append([0.0, 0.0, e["lr_scale"]])
                    continue
                dbar = torch.stack([endpoints[i] for i in e["members"]]).mean(0) - e["x"]
                if not torch.isfinite(dbar).all() and (spec["lrfbw"] or spec["reject"]):
                    e["lr_scale"] = max(e["lr_scale"] / 2, 1 / 128)
                    acts.append([0.0, 0.0, e["lr_scale"]])
                    continue
                if len(experts) == 1 and r in ACT_CKPT:
                    # frozen candidate actions for the offline probe-power audit (DF_ACT_CKPT): the state before
                    # this round's outer step; plain = x + dbar, Nesterov = x + a (dbar + b (dbar + b v))
                    c = self.case
                    d = Path(os.environ.get("DF_OUT", "runs")) / "acts"
                    d.mkdir(parents=True, exist_ok=True)
                    torch.save({"case": c, "round": r, "x": e["x"].detach().cpu(), "v": e["v"].detach().cpu(),
                                "dbar": dbar.detach().cpu(), "nesterov": list(NESTEROV)},
                               d / f"{c['arm']}_{c['design']}_{c['lr']}_{c['mom']}_{c['block_seed']}_{c['seed']}_r{r}.pt")
                if spec["lrfbw"]:
                    e["lr_scale"] = min(max(e["lr_scale"] * self.worker_signal(e, endpoints), 1.0), 128.0)
                mask = route == k
                epb = tuple(t[mask] for t in pb)
                if spec["opus"] and len(e["members"]) >= 4 and len(epb[0]) >= 8:
                    dbar = self.opus_select(e, endpoints, epb)
                if uk_amp != 1.0:  # smaller outer step; the rules below all see the scaled update
                    dbar = uk_amp * dbar
                if spec["reject"] and len(epb[0]) >= 8:
                    sub = tuple(t[:128] for t in epb)
                    j0, j1 = [self.ex_loss(e["x"] + a * dbar, sub).mean().item() for a in (0.0, 1.0)]
                    if not math.isfinite(j1) or j1 > j0 + REJECT:
                        e["lr_scale"] = max(e["lr_scale"] / 2, 1 / 128)
                        acts.append([0.0, 0.0, e["lr_scale"]])
                        continue
                kind = spec["step"][0]
                if kind == "fo_guard":
                    a_c, b_c = spec["step"][1:]
                    ok = False
                    if len(epb[0]) >= 16:
                        g = self.probe_grad(e["x"], epb)
                        ok = bool((g @ (a_c * (dbar + b_c * e["v"]) - dbar)).item() <= 0)
                    a, b = (a_c, b_c) if ok else (1.0, 0.0)
                    direction = dbar + b * e["v"]
                    e["x"] = e["x"] + a * direction
                    e["v"] = direction
                    acts.append([a, b, e["lr_scale"]])
                    continue
                if kind == "fedlaw":
                    if len(epb[0]) >= 8:
                        x_new, gam = self.fedlaw(e, endpoints, epb)
                    else:
                        x_new, gam = e["x"] + dbar, 1.0
                    e["v"] = x_new - e["x"]
                    e["x"] = x_new
                    acts.append([gam, 0.0, e["lr_scale"]])
                    continue
                if kind == "fedadam":
                    eta, b1, b2, tau = spec["step"][1:]
                    e["m"] = b1 * e.get("m", torch.zeros_like(dbar)) + (1 - b1) * dbar
                    e["vv"] = b2 * e.get("vv", torch.zeros_like(dbar)) + (1 - b2) * dbar * dbar
                    e["x"] = e["x"] + eta * e["m"] / (e["vv"].sqrt() + tau)
                    acts.append([eta, b1, e["lr_scale"]])
                    continue
                if kind in ("guard_nesterov", "guard_nesterov_c", "guard_nesterov_r", "guard_nesterov_a",
                            "guard_nesterov_h", "guard_nesterov_q"):
                    a, b = spec["step"][1:]
                    use_n, v_new = self.guard_nesterov(e, dbar, epb, a, b, conservative=kind == "guard_nesterov_c",
                                                       restart=kind in ("guard_nesterov_r", "guard_nesterov_a",
                                                                        "guard_nesterov_h"),
                                                       restart_z=spec.get("restart_z", 0.0),
                                                       always=kind == "guard_nesterov_a",
                                                       hyst=spec.get("hyst", 0.0), cusum_h=spec.get("cusum_h", 0.0),
                                                       warm=spec.get("warm", 0))
                    if spec.get("rb") and e.get("l0_stat"):
                        # rollback safety net: best smoothed probe loss, return to it
                        # after `pat` rounds more than max(delta, 3 se) above it, zero momentum, halve the local rate,
                        # plain steps for `lock` rounds
                        delta, pat, lock = spec["rb"][:3]
                        m0, se0 = e.pop("l0_stat")
                        e["rb_ema"] = LAM * e.get("rb_ema", m0) + (1 - LAM) * m0
                        if "rb_best" not in e or e["rb_ema"] < e["rb_best"]:
                            e["rb_best"], e["rb_x"], e["rb_bad"] = e["rb_ema"], e["x"].clone(), 0
                        elif e["rb_ema"] > e["rb_best"] + max(delta, 3 * se0):
                            e["rb_bad"] = e.get("rb_bad", 0) + 1
                        else:
                            e["rb_bad"] = 0
                        if e["rb_bad"] >= pat:
                            e["x"], e["v"] = e["rb_x"].clone(), torch.zeros_like(dbar)
                            e["rb_ema"], e["rb_bad"], e["rb_lock"] = e["rb_best"], 0, lock
                            if len(spec["rb"]) < 4 or spec["rb"][3]:
                                e["lr_scale"] = max(e["lr_scale"] / 2, 1 / 128)
                            e["rollbacks"] = e.get("rollbacks", 0) + 1
                            acts.append([0.0, 0.0, e["lr_scale"]])
                            continue
                    if e.get("rb_lock", 0) > 0:
                        use_n = False
                        e["rb_lock"] -= 1
                        e["n_mode"] = False
                    if use_n:
                        e["v"] = v_new
                        x_new = e["x"] + a * (dbar + b * v_new)
                        if spec.get("normpres"):
                            x_plain = e["x"] + dbar
                            for lo, hi in self.conv_slices:
                                x_new[lo:hi] *= x_plain[lo:hi].norm() / x_new[lo:hi].norm().clamp_min(1e-12)
                        e["x"] = x_new
                        acts.append([a, b, e["lr_scale"]])
                    else:
                        e["v"] = torch.zeros_like(dbar) if e.pop("v_reset", False) else dbar
                        e["x"] = e["x"] + dbar
                        acts.append([1.0, 0.0, e["lr_scale"]])
                    continue
                if kind == "frozen":
                    a, b = spec["step"][1:]
                    if self.fz["use"][min(r, len(self.fz["use"]) - 1)]:
                        e["v"] = dbar + b * e["v"]
                        e["x"] = e["x"] + a * (dbar + b * e["v"])
                        acts.append([a, b, e["lr_scale"]])
                    else:
                        e["v"] = dbar
                        e["x"] = e["x"] + dbar
                        acts.append([1.0, 0.0, e["lr_scale"]])
                    continue
                if kind == "nesterov":
                    a, b = spec["step"][1:]
                    e["v"] = dbar + b * e["v"]
                    e["x"] = e["x"] + a * (dbar + b * e["v"])
                else:
                    a, b = spec["step"][1:] if kind == "fixed" else self.guard(e, dbar, epb, *spec["step"][1:])
                    direction = dbar + b * e["v"]
                    e["x"] = e["x"] + a * direction
                    e["v"] = direction
                acts.append([a, b, e["lr_scale"]])
            if uk_shr != 1.0 and len(experts) == 2:
                xbar = (experts[0]["x"] + experts[1]["x"]) / 2
                vbar = (experts[0]["v"] + experts[1]["v"]) / 2
                for e in experts:
                    e["x"] = xbar + uk_shr * (e["x"] - xbar)
                    e["v"] = vbar + uk_shr * (e["v"] - vbar)
            actions.append(acts)
            if spec.get("cal") and r + 1 == spec["cal"][0]:
                for e in experts:
                    for lo, hi in self.conv_slices:
                        e["x"][lo:hi] *= spec["cal"][1]
                events.append(["calibrate", r, spec["cal"][1]])
            if len(experts) == 1:
                probe_curve.append(self.ex_loss(experts[0]["x"], pb).mean().item())
                pnorm.append([round(experts[0]["x"].norm().item(), 4), round(experts[0]["x"][self.wmask].norm().item(), 4)])
                self.probe_fw -= len(pb[0])
            else:
                probe_curve.append(float("nan"))
            if spec["structure"] == "dynamic" and len(experts) == 1:
                parts = (kparts if spec.get("pkim") else
                         self.spectral_delta(endpoints) if spec.get("pdelta") else self.spectral(endpoints, cbatch))
                ok = min(parts.count(0), parts.count(1)) >= 2
                key = (tuple(parts) if parts[0] == 0 else tuple(1 - q for q in parts)) if ok else None
                # readiness screen (_ps): a candidate is checked (router fitted, routed probe score, gate update) only
                # once the same spectral partition has appeared in two consecutive rounds
                ready = ok and (not spec.get("pscreen") or key == prev_key)
                prev_key = key
                if ready:
                    if key != cand_key:
                        cand_key, router = key, self.new_router()
                        ropt = torch.optim.Adam(router.parameters(), lr=1e-3)
                        sstate = {}
                        age = 0
                        n_cand += 1
                    else:
                        age = sstate.get("split_n", 0)
                    self.train_router(router, ropt, list(key), R_STEP)
                    cand = [torch.stack([endpoints[i] for i in range(M) if key[i] == c]).mean(0) for c in (0, 1)]
                    single = torch.stack([endpoints[i] for i in range(M)]).mean(0)
                    psc = pb
                    if spec["joint"]:
                        x_cur = experts[0]["x"]
                        half = len(pb[0]) // 2
                        pa, psc = tuple(t[:half] for t in pb), tuple(t[half:] for t in pb)
                        rta = self.route(router, pa)
                        cand_s = [self.best_alpha(x_cur, cand[c] - x_cur, tuple(t[rta == c] for t in pa))
                                  for c in (0, 1)]
                        adv = self.routed_score(cand_s, router, psc) - self.ex_score(x_cur, psc)
                        vc, vs = cand_s, x_cur
                    else:
                        rs = (self.routed_score_mix(cand, router, pb) if spec.get("gmix")
                              and hasattr(task, "example_score_mix2") else self.routed_score(cand, router, pb))
                        adv = rs - self.ex_score(single, pb)
                        vc, vs = cand, single
                    g_true = list(task.groups)
                    diag.append([r, list(key) == g_true or [1 - q for q in key] == g_true, adv.mean().item(),
                                 adv.std().item() / math.sqrt(max(len(adv), 2)), age])
                    if spec["gate"] == "evl":
                        ladv = (self.ex_loss(vs, psc) - self.routed_loss(vc, router, psc)).clamp(-LCLIP, LCLIP)
                        diag[-1] += [ladv.mean().item(), ladv.std().item() / math.sqrt(max(len(ladv), 2))]
                        commit = self.ev_gate(sstate, ladv, n_cand, sopt=SOPT_L)
                    elif spec["gate"] == "ev":
                        commit = self.ev_gate(sstate, adv, n_cand)
                    elif spec["gate"] == "evb":
                        commit = self.evb_gate(sstate, adv, n_cand)
                    else:
                        commit = self.ema_gate(sstate, "split", adv, Z_STRUCT) and age >= MIN_AGE - 1
                    if commit:
                        parent = experts[0]
                        experts = [self.new_expert(vc[c],
                                                   [i for i in range(M) if key[i] == c], parent["v"], parent)
                                   for c in (0, 1)]
                        sstate = {}
                        events.append(["split", r])
                else:
                    cand_key = None
            elif len(experts) == 1 and spec.get("router_early") and router is not None:
                self.train_router(router, ropt, list(task.groups), R_STEP)
            elif len(experts) == 2 and spec["structure"] in ("dynamic", "oracle", "ifca"):
                assign = [0] * M
                for k, e in enumerate(experts):
                    for i in e["members"]:
                        assign[i] = k
                self.train_router(router, ropt, list(task.groups) if spec.get("router_true") else assign, R_STEP)
                if spec["structure"] == "dynamic" and r - events[-1][1] >= 3:
                    ends = [torch.stack([endpoints[i] for i in e["members"]]).mean(0) for e in experts]
                    merged = torch.stack([endpoints[i] for i in range(M)]).mean(0)
                    adv = self.ex_score(merged, pb) - self.routed_score(ends, router, pb)
                    if self.ema_gate(sstate, "merge", adv, Z_STRUCT):
                        experts = [self.new_expert(merged, range(M), torch.stack([e["v"] for e in experts]).mean(0),
                                                   experts[0])]
                        router, ropt, cand_key, sstate = None, None, None, {}
                        events.append(["merge", r])
            if (r + 1) in {rounds // 4, rounds // 2, (3 * rounds) // 4}:
                checkpoints.append([r + 1, self.evaluate(experts, router)[0]])
                if os.environ.get("DF_SEL_CKPT") == "1" and len(experts) == 1:
                    sel_ckpt.append([r + 1, *self.sel_eval(experts[0]["x"])])
        self.uk_final_eval = True  # per-window suffix NLL in the final evaluation only
        served, owner = self.evaluate(experts, router)
        diverged = not all(torch.isfinite(e["x"]).all().item() for e in experts)
        sgen = torch.Generator(device=self.dev).manual_seed(int(self.case.get("block_seed", 0)) * 104729 + 17)
        sel_pb, _ = self.task.probe_batch(sgen, 4 * MPROBE)
        with torch.no_grad():
            sel_loss = (self.task.example_loss(load(self.scratch, experts[0]["x"]).eval(), sel_pb).mean().item()
                        if len(experts) == 1 else float("nan"))
            sel_score = (self.task.example_score(load(self.scratch, experts[0]["x"]).eval(), sel_pb).float().mean().item()
                         if len(experts) == 1 else float("nan"))
            if len(experts) == 2 and router is not None:  # routed selection score
                rt = self.route(router, sel_pb)
                ar = torch.arange(len(rt), device=self.dev)
                sls = torch.stack([self.task.example_loss(load(self.scratch, e["x"]).eval(), sel_pb) for e in experts])
                scs = torch.stack([self.task.example_score(load(self.scratch, e["x"]).eval(), sel_pb).float()
                                   for e in experts])
                sel_loss, sel_score = sls[rt, ar].mean().item(), scs[rt, ar].mean().item()
        if os.environ.get("DF_SAVE_VECS") == "1":
            c = self.case
            vdir = Path(os.environ.get("DF_OUT", "runs")) / "vecs"
            vdir.mkdir(parents=True, exist_ok=True)
            torch.save({"experts": [e["x"].detach().cpu() for e in experts],
                        "members": [list(e["members"]) for e in experts],
                        "router": None if router is None else {k: v.detach().cpu()
                                                               for k, v in router.state_dict().items()},
                        "case": dict(c)},
                       vdir / f"{c['arm']}_{c['design']}_{c['lr']}_{c['mom']}_{c['block_seed']}_{c['seed']}.pt")
        return {**self.case, "task": TASK, "size": SIZE, "m_workers": M, "h": H, "rounds": rounds, "bsz": self.bsz,
                "serve_pi": getattr(self, "serve_pi", SERVE_PI), "serve_switch": SERVE_SWITCH,
                "inner": self.inner, "m_probe": MPROBE, "served": served, "owner": owner, "events": events,
                "actions": actions, "probe_curve": probe_curve, "checkpoints": checkpoints, "diverged": diverged,
                "split_diag": diag, "restarts": sum(e.get("restarts", 0) for e in experts),
                "rollbacks": sum(e.get("rollbacks", 0) for e in experts),
                "rstat": experts[0].get("rstat", []), "pdiag": pdiag, "pnorm": pnorm, "sel_loss": sel_loss, "sel_score": sel_score,
                "probe_overhead": self.probe_fw / max(1, self.train_fw), "router_steps": self.router_steps,
                "seconds": time.time() - t0, **({"sel_ckpt": sel_ckpt} if sel_ckpt else {}),
                "uk_harness": "scale_localsgd_mstep", "uk_amp": spec.get("uk_amp", 1.0),
                "uk_env": {k: os.environ.get(k) for k in ("DF_LM_RT_LEN", "DF_LM_SUFFIX", "DF_RT_K",
                                                          "DF_SIZE", "DF_SAVE_VECS")},
                "uk_shr": spec.get("uk_shr", 1.0),
                "uk_expert_gap": (experts[0]["x"] - experts[1]["x"]).norm().item() if len(experts) == 2 else None,
                "uk_expert_vgap": (experts[0]["v"] - experts[1]["v"]).norm().item() if len(experts) == 2 else None,
                **({"fz_sched": os.environ.get("DF_FZ_SCHED")} if spec["step"][0] == "frozen" else {})}


def run_case(case):
    torch.set_num_threads(int(os.environ.get("DF_THREADS", "1")))
    try:
        return Run(case).run()
    except Exception as exc:
        return {**case, "error": f"{type(exc).__name__}: {exc}"}


SUITES = {
    "df": ["fedavg", "fedavgm", "diloco", "const", "guard", "rec", "rec_nr", "dog", "rec_dl", "fedadam", "rec_gdl",
           "gdl"],
    "grid": ["c0.5_0.0", "fedavg", "c2.0_0.0", "c4.0_0.0", "c0.5_0.9", "fedavgm", "c2.0_0.5", "c2.0_0.8", "const",
             "c4.0_0.5"],
    "gridn": ["fedavg", "c2.0_0.0", "c0.5_0.9", "n0.35_0.9", "n0.7_0.9", "n1.0_0.9", "n0.7_0.8", "n1.0_0.8",
              "n1.4_0.8", "n0.35_0.95", "n0.7_0.95"],
    "moe": ["fedavg", "moe", "oracle", "ifca", "rec", "union", "oracle_union", "moe_ev", "union_ev"],
    "smoke": ["fedavg", "diloco", "rec", "dog", "moe", "union", "oracle", "ifca"],
}


def main():
    out = Path(os.environ.get("DF_OUT", "runs"))
    out.mkdir(parents=True, exist_ok=True)
    arms = os.environ.get("DF_ARMS", "").split(",") if os.environ.get("DF_ARMS") else \
        SUITES[os.environ.get("DF_SUITE", "smoke")]
    designs = os.environ.get("DF_DESIGNS", "blocks").split(",")
    regimes = [tuple(float(v) for v in p.split(":")) for p in os.environ.get("DF_REGIMES", "0.03:0.9").split(",")]
    blocks = [int(v) for v in os.environ.get("DF_BLOCKS", "1,2,3,4,5").split(",")]
    seeds = [int(v) for v in os.environ.get("DF_SEEDS", "51,52").split(",")]
    cases = [{"design": d, "arm": a, "lr": lr, "mom": mom, "block_seed": b, "seed": s}
             for d in designs for a in arms for lr, mom in regimes for b in blocks for s in seeds]
    random.Random(0).shuffle(cases)
    t0 = time.time()
    with get_context("fork").Pool(int(os.environ.get("DF_PROCS", "8"))) as pool, \
            open(out / "results.jsonl", "w") as fh:
        for i, row in enumerate(pool.imap_unordered(run_case, cases), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"case {i}/{len(cases)} at {time.time() - t0:.0f}s" + (f" ERROR {row['error']}" if "error" in row
                                                                          else ""), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
