"""Post-hoc amplitude for saved two-expert runs (uses scale_localsgd_mstep unchanged).

For every vector file the training job saved (DF_SAVE_VECS=1, arm with two experts), and for every alpha in
DF_POST_ALPHAS (default 0, 0.1, ..., 1), both experts are shrunk toward their mean, x_g <- xbar + alpha (x_g - xbar),
and the pair is scored exactly as the harness scores a run: Run.evaluate (router-served and owner-served metrics on the
test windows, including the disjoint within-domain halves and the per-window suffix NLL) with the run's own saved
router, plus the routed selection score on the
same block-seeded selection draws the harness uses. alpha = 1 reproduces the training run's own evaluation (checked at
analysis time). The environment must match the training job (task, size, workers, H, budget, probe size, router length).

Env: DF_VECS_DIR (the training run's vecs/ folder), DF_POST_ALPHAS (comma list, optional), DF_POST_ARMS (comma list
of source arm names to use, optional; default all), DF_OUT (output folder).
"""

import json
import os
import time
from pathlib import Path

import torch

import scale_localsgd_mstep as h


def score_pair(run, xs, members, router):
    experts = [{"x": x, "members": list(m)} for x, m in zip(xs, members)]
    served, owner = run.evaluate(experts, router)
    sgen = torch.Generator(device=run.dev).manual_seed(int(run.case.get("block_seed", 0)) * 104729 + 17)
    sel_pb, _ = run.task.probe_batch(sgen, 4 * h.MPROBE)
    with torch.no_grad():
        rt = run.route(router, sel_pb)
        ar = torch.arange(len(rt), device=run.dev)
        sls = torch.stack([run.task.example_loss(h.load(run.scratch, x).eval(), sel_pb) for x in xs])
        scs = torch.stack([run.task.example_score(h.load(run.scratch, x).eval(), sel_pb).float() for x in xs])
    return served, owner, sls[rt, ar].mean().item(), scs[rt, ar].mean().item()


def main():
    vdir = Path(os.environ["DF_VECS_DIR"])
    alphas = [float(a) for a in os.environ.get("DF_POST_ALPHAS", "0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1").split(",")]
    out = Path(os.environ.get("DF_OUT", "runs"))
    out.mkdir(parents=True, exist_ok=True)
    keep = set(os.environ["DF_POST_ARMS"].split(",")) if os.environ.get("DF_POST_ARMS") else None
    files = sorted(vdir.glob("*.pt"))
    t0 = time.time()
    n = 0
    with open(out / "results.jsonl", "w") as fh:
        for f in files:
            saved = torch.load(f, map_location="cpu")
            case = dict(saved["case"])
            if len(saved["experts"]) != 2 or saved["router"] is None or (keep is not None and case["arm"] not in keep):
                continue
            try:
                run = h.Run(case)
                run.uk_final_eval = True  # per-window suffix NLL in every row, as in the training run's final row
                router = run.task.router()
                router.load_state_dict({k: v.to(run.dev) for k, v in saved["router"].items()})
                x0, x1 = (x.to(run.dev) for x in saved["experts"])
                xbar = (x0 + x1) / 2
                for a in alphas:
                    xs = [xbar + a * (x0 - xbar), xbar + a * (x1 - xbar)]
                    served, owner, sel_loss, sel_score = score_pair(run, xs, saved["members"], router)
                    row = {**case, "arm": f"{case['arm']}_post{a:g}", "uk_source_arm": case["arm"],
                           "uk_post_alpha": a, "task": h.TASK, "size": h.SIZE, "m_workers": h.M, "h": h.H,
                           "rounds": max(1, h.BUDGET // h.H), "bsz": run.bsz, "inner": run.inner, "m_probe": h.MPROBE,
                           "served": served, "owner": owner, "sel_loss": sel_loss, "sel_score": sel_score,
                           "uk_expert_gap": (xs[0] - xs[1]).norm().item(), "uk_harness": "posthoc_shrink",
                           "uk_source_vec": f.name, "uk_env": {k: os.environ.get(k) for k in ("DF_LM_RT_LEN", "DF_LM_SUFFIX", "DF_RT_K", "DF_SIZE")}, "diverged": not all(torch.isfinite(x).all().item() for x in xs)}
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    n += 1
            except Exception as exc:  # one bad file must not stop the others
                fh.write(json.dumps({**case, "arm": f"{case.get('arm')}_post", "error": repr(exc)[:500],
                                     "uk_source_vec": f.name}) + "\n")
                fh.flush()
            print(f"file {f.name} done at {time.time() - t0:.0f}s ({n} rows)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
