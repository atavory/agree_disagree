"""Offline routability audit on frozen experts.

Usage: same env as the training runs, plus DF_RT_UNION (two-expert arm), DF_RT_POOLED (one-expert arm) and
DF_RT_DIRS=dir1,dir2 (vecs/ directories written by scale_localsgd.py with DF_SAVE_VECS=1) or
DF_RT_RUNS=run1,run2 (sibling run directories of DF_OUT). Writes results.jsonl to DF_OUT when set.

For each (design, lr, mom, block, seed) present in both arms, the test examples are split into a fit half (even
index) and an audit half (odd index). Per example: loss (LM: suffix NLL per byte; ranking: cross-entropy of the
held-out item among its candidates; vision: cross-entropy) and the reported score (LM: suffix log-likelihood;
ranking: NDCG@10; vision: correct). On the audit half it reports loss and score for:
  pooled; best single expert; the run's own router (fitted to worker ownership); a loss-aware router fitted on the
  fit half (label = lower-loss expert, weight = |loss gap|); an abstaining router (loss-aware route, then a
  specialist-vs-pooled classifier, label = specialist loss < pooled loss, weight = |gap|, threshold chosen on the fit
  half by fit-half loss); and the per-example oracles.
Label cost: 2 expert evaluations per fit example for the router, 3 with the pooled fallback; serving uses one.
Also: a router information sweep (DF_RT_PREFIX, LM) and the tag-reveal endpoints (best expert per group, and a
loss-aware router fitted within each group).
"""

from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scale_localsgd as harness  # noqa: E402


def per_example(task, model):
    both = hasattr(task, "example_scores_both")
    ls, sc, xs, own = [], [], [], []
    with torch.no_grad():
        for batch, owner in task.test_batches():
            if both:
                s = task.example_scores_both(model, batch)[1].float()
                ls.append(-s)
                sc.append(s)
            else:
                ls.append(task.example_loss(model, batch).float())
                sc.append(task.example_score(model, batch).float())
            xs.append(task.router_inputs(batch))
            own.append(owner)
    return torch.cat(ls), torch.cat(sc), torch.cat(xs), torch.cat(own)


def fit_router(task, xs, y, w, seed, steps=600, bsz=256):
    torch.manual_seed(seed)
    r = task.router()
    opt = torch.optim.Adam(r.parameters(), lr=1e-3)
    g = torch.Generator(device=xs.device).manual_seed(seed)
    w = w / w.mean().clamp_min(1e-12)
    r.train()
    for _ in range(steps):
        i = torch.randint(len(xs), (min(bsz, len(xs)),), generator=g, device=xs.device)
        loss = (torch.nn.functional.cross_entropy(r(xs[i]), y[i], reduction="none") * w[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    r.eval()
    return r


def audit(task, union, pooled, dev):
    model = task.model().to(dev)
    l_pool, s_pool, xs, own = per_example(task, harness.load(model, pooled["experts"][0].to(dev)).eval())
    per = [per_example(task, harness.load(model, v.to(dev)).eval()) for v in union["experts"]]
    l_e, s_e = torch.stack([p[0] for p in per]), torch.stack([p[1] for p in per])
    n = len(l_pool)
    fit, aud = torch.arange(0, n, 2, device=dev), torch.arange(1, n, 2, device=dev)
    seed = int(union["case"]["block_seed"]) * 7919 + int(union["case"]["seed"])
    out = {"n_fit": len(fit), "n_audit": len(aud)}

    def put(name, li, si):
        out[name] = [round(li.mean().item(), 5), round(si.mean().item(), 5)]

    put("pooled", l_pool[aud], s_pool[aud])
    k = int(l_e[:, fit].mean(1).argmin())
    put("best_single", l_e[k, aud], s_e[k, aud])
    ko = l_e[:, aud].argmin(0)
    put("oracle_experts", l_e[ko, aud], s_e[ko, aud])
    with torch.no_grad():
        if union.get("router") is not None:
            rr = task.router()
            rr.load_state_dict({kk: v.to(dev) for kk, v in union["router"].items()})
            rr.eval()
            rt = rr(xs[aud]).argmax(1)
            put("own_router", l_e[rt, aud], s_e[rt, aud])
            # routing accuracy of the run's own router against the best expert per owner group (chosen on the fit half)
            gm = {int(g): int(l_e[:, fit][:, own[fit] == g].mean(1).argmin()) for g in set(own[fit].tolist())}
            tgt = torch.tensor([gm.get(int(v), 0) for v in own[aud].tolist()], device=dev)
            out["own_router_acc"] = round((rt == tgt).float().mean().item(), 4)
            # selective serving with the run's own router: serve its expert when its softmax confidence is at least
            # t, else the pooled model; t chosen on the fit half by fit-half loss (t = 0.5 is own_router, t > 1 pooled)
            pr = torch.softmax(rr(xs), 1)
            conf, rt_all = pr.max(1).values, pr.argmax(1)
            lf_o, la_o, sa_o = l_e[rt_all[fit], fit], l_e[rt_all[aud], aud], s_e[rt_all[aud], aud]
            best_t, best_v, curve_o = 1.01, l_pool[fit].mean().item(), []
            for t in [0.5 + i / 40 for i in range(21)]:
                v_fit = torch.where(conf[fit] >= t, lf_o, l_pool[fit]).mean().item()
                use = conf[aud] >= t
                curve_o.append([round(t, 3), round(use.float().mean().item(), 4),
                                round(torch.where(use, la_o, l_pool[aud]).mean().item(), 5),
                                round(torch.where(use, sa_o, s_pool[aud]).mean().item(), 5)])
                if v_fit < best_v:
                    best_t, best_v = t, v_fit
            use = conf[aud] >= best_t
            put("own_abstain", torch.where(use, la_o, l_pool[aud]), torch.where(use, sa_o, s_pool[aud]))
            out.update({"own_abstain_coverage": round(use.float().mean().item(), 4),
                        "own_abstain_threshold": round(best_t, 3), "own_risk_coverage": curve_o})
    # owner classifier fitted on the same fit half and budget as the loss-aware router (label = true owner group,
    # unweighted), for a like-for-like comparison of routing for loss vs routing for ownership
    if len(set(own[fit].tolist())) == 2:
        ro = fit_router(task, xs[fit], own[fit].long(), torch.ones(len(fit), device=dev), seed + 3)
        with torch.no_grad():
            ra_o = ro(xs[aud]).argmax(1)
        # map each owner group to the expert with the lower fit-half loss on that group's rows
        gmap = {int(g): int(l_e[:, fit][:, own[fit] == g].mean(1).argmin()) for g in set(own[fit].tolist())}
        eo = torch.tensor([gmap.get(int(v), 0) for v in ra_o.tolist()], device=dev)
        put("owner_router_fit", l_e[eo, aud], s_e[eo, aud])
    r = fit_router(task, xs[fit], l_e[:, fit].argmin(0), (l_e[0, fit] - l_e[1, fit]).abs(), seed)
    with torch.no_grad():
        rt_fit, rt_aud = r(xs[fit]).argmax(1), r(xs[aud]).argmax(1)
    put("loss_router", l_e[rt_aud, aud], s_e[rt_aud, aud])
    lf, la = l_e[rt_fit, fit], l_e[rt_aud, aud]
    a = fit_router(task, xs[fit], (lf < l_pool[fit]).long(), (lf - l_pool[fit]).abs(), seed + 1)
    with torch.no_grad():
        p_fit, p_aud = torch.softmax(a(xs[fit]), 1)[:, 1], torch.softmax(a(xs[aud]), 1)[:, 1]
    best_t, best_v, curve = 1.01, l_pool[fit].mean().item(), []
    for t in [i / 20 for i in range(21)]:
        v_fit = torch.where(p_fit >= t, lf, l_pool[fit]).mean().item()
        use = p_aud >= t
        curve.append([t, round(use.float().mean().item(), 4),
                      round(torch.where(use, la, l_pool[aud]).mean().item(), 5)])
        if v_fit < best_v:
            best_t, best_v = t, v_fit
    use = p_aud >= best_t
    put("abstain", torch.where(use, la, l_pool[aud]), torch.where(use, s_e[rt_aud, aud], s_pool[aud]))
    out.update({"abstain_coverage": round(use.float().mean().item(), 4), "abstain_threshold": best_t,
                "risk_coverage": curve})
    best3 = torch.minimum(l_e[:, aud].min(0).values, l_pool[aud])
    out["oracle_with_pooled_loss"] = round(best3.mean().item(), 5)
    # router information sweep (DF_RT_PREFIX=8,16,32,64 on the LM): the loss-aware router sees only the first k
    # router bytes; the experts' context and the scored suffix are unchanged (k = 0 is best_single)
    for kb in [int(v) for v in os.environ.get("DF_RT_PREFIX", "").split(",") if v]:
        rk = fit_router(task, xs[fit, :kb], l_e[:, fit].argmin(0), (l_e[0, fit] - l_e[1, fit]).abs(), seed + 10 + kb)
        with torch.no_grad():
            ra = rk(xs[aud, :kb]).argmax(1)
        put(f"loss_router_k{kb}", l_e[ra, aud], s_e[ra, aud])
    # tag-reveal endpoints: with the owner tag revealed independently with probability q (and a missing flag), the
    # ideal best-route risk is (1 - q) R_X + q R_XG, linear in q. Input hidden: best constant expert (best_single) vs
    # best expert per group; input visible: loss_router vs a loss-aware router fitted within each group. Choices are
    # made on the fit half and scored on the audit half.
    la_all, sa_all, lf_all = l_e[:, aud], s_e[:, aud], l_e[:, fit]
    gsel_l, gsel_s = l_e[k, aud].clone(), s_e[k, aud].clone()
    grt_l, grt_s = la.clone(), s_e[rt_aud, aud].clone()
    for g in sorted(set(own.tolist())):
        mf, ma = own[fit] == g, own[aud] == g
        if int(mf.sum()) < 2 or not ma.any():
            continue
        kg = int(lf_all[:, mf].mean(1).argmin())
        gsel_l[ma], gsel_s[ma] = la_all[kg, ma], sa_all[kg, ma]
        lg_fit = lf_all[:, mf]
        rg = fit_router(task, xs[fit][mf], lg_fit.argmin(0), (lg_fit[0] - lg_fit[1]).abs(), seed + 100 + int(g))
        with torch.no_grad():
            rga = rg(xs[aud][ma]).argmax(1)
        idx = torch.arange(int(ma.sum()), device=dev)
        grt_l[ma], grt_s[ma] = la_all[:, ma][rga, idx], sa_all[:, ma][rga, idx]
    put("best_per_group", gsel_l, gsel_s)
    put("loss_router_per_group", grt_l, grt_s)
    for g in sorted(set(own.tolist())):
        m = own[aud] == g
        if m.any():
            out[f"g{g}"] = {"pooled": round(l_pool[aud][m].mean().item(), 5),
                            "loss_router": round(la[m].mean().item(), 5),
                            "abstain": round(torch.where(use, la, l_pool[aud])[m].mean().item(), 5)}
    return out


def main():
    union_arm, pooled_arm = os.environ["DF_RT_UNION"], os.environ["DF_RT_POOLED"]
    out = Path(os.environ["DF_OUT"]) if os.environ.get("DF_OUT") else None
    dirs = [Path(d) for d in os.environ.get("DF_RT_DIRS", "").split(",") if d]
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        dirs += [out.parent / r / "vecs" for r in os.environ.get("DF_RT_RUNS", "").split(",") if r]
    fh = open(out / "results.jsonl", "w") if out is not None else None
    files = collections.defaultdict(dict)
    for d in dirs:
        for f in Path(d).glob("*.pt"):
            v = torch.load(f, map_location="cpu")
            c = v["case"]
            files[(c["design"], c["lr"], c["mom"], c["block_seed"], c["seed"])][c["arm"]] = v
    dev = harness.get_device()
    torch.set_num_threads(int(os.environ.get("DF_THREADS", "4")))
    for key in sorted(files):
        arms = files[key]
        if union_arm not in arms or pooled_arm not in arms:
            continue
        if len(arms[union_arm]["experts"]) != 2:
            print(json.dumps({"key": key, "skip": f"{union_arm} has {len(arms[union_arm]['experts'])} expert(s)"}))
            continue
        task = harness.task_module().make_task(key[0], key[3], key[4], harness.M, dev, harness.SIZE)
        line = json.dumps({"key": key, "union": union_arm, "pooled": pooled_arm,
                           **audit(task, arms[union_arm], arms[pooled_arm], dev)})
        print(line, flush=True)
        if fh is not None:
            fh.write(line + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
