"""Matched-step split experiment on the byte-level GPT: grading script (stdlib only).

Rows come from harness/scale_localsgd_mstep.py (training runs) and harness/posthoc_shrink.py (post-hoc rows). Arms:
  split, inherited amplitude:  oracle_union_h3w2_rt                 (alpha = 1)
  split, per-round shrink:     oracle_union_h3w2_rt_shr<a>          family "shrink": {0.7, 0.9, 0.97, 0.99} + inherited
  split, smaller outer step:   oracle_union_h3w2_rt_amp<a>          family "step":   {0.5} + inherited
  split, post-hoc shrink:      oracle_union_h3w2_rt_post<a>         family "posthoc": alpha_s in {0, 0.1, ..., 1}
  pools (no router):           rec_gdlh3w2 and rec_gdlh3w2_amp0.5, size "small" (same size) or "x2" (twice one expert)
Only matched-step harness rows are used (served.uk_halves == "alternate_within_domain", with per-window values).

Halves (primary, --halves contiguous): computed here from each row's per-window suffix NLL (uk_nll_suffix_windows). The
1024 test windows are interleaved by domain (window i is in domain i % 4, the (i // 4)-th window of that domain in file
order, about 4 KB apart); half 0 is the first 128 windows of every domain, half 1 the last 128. Contiguous halves share at
most the one document that straddles the middle of each test file (alternating halves would put windows of the same
WikiText article, CPython file or French book, which span about 6, 6 and 85 windows, on both sides). Sensitivity
(--halves alternate): the harness's own alternating within-domain halves (uk_nll_suffix_half0 / half1).

Metric: router-served unseen-suffix NLL per byte (lower is better). Gain G = pool - split (positive: the split serves
better). Cells are (L, block, seed); L comes from each row's uk_env DF_LM_RT_LEN.
Primary rule (cross-fitting): every choice (an amplitude within a split family, an outer step for the pool) is made on
one half of the test windows and scored on the other half, both ways; G is the average of the two directions, so every
test window is scored exactly once and never by a choice it took part in. A family or pool whose candidate set is
incomplete in a cell is left out of that cell (reported). Non-finite NLL counts as +inf when choosing (never chosen).
References (reported only): the oracle pick (choose and score on the whole test set) and the probe-selection pick
(choose by sel_loss on the block-seeded selection draws, score on the whole test set).
Location of the post-hoc optimum (M3): alpha_hat = argmin over alpha_s of the block-mean whole-test-set NLL, over
blocks that have all 11 alpha_s.
Intervals: 95% t over blocks within a seed, and over seeds (each seed's block mean). A prediction holds if it holds at
the point estimate at every completed seed, with at least two completed seeds.

Usage: nice -n 19 python3 -I analysis/mstep_analysis.py [--selftest] [--halves contiguous|alternate]
           [--gate1 SEED REF.jsonl MSTEP.jsonl]... FILE [FILE ...]
A seed that fails G1 or G2 (or has no post-hoc rows) is left out of every prediction (all of M1-M6 use post-hoc rows).
"""

import json
import math
import os
import re
import statistics as st
import sys
import tempfile
from collections import defaultdict

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 15: 2.131, 20: 2.086, 23: 2.069}
SPLIT = "oracle_union_h3w2_rt"
POOL = "rec_gdlh3w2"
POST_GRID = [round(0.1 * i, 1) for i in range(11)]
GRIDS = {"posthoc": POST_GRID, "shrink": [0.7, 0.9, 0.97, 0.99, 1.0], "step": [0.5, 1.0]}
POOL_GRID = [0.5, 1.0]
FAMS = ["inherited", "posthoc", "shrink", "step"]
REF_AHAT = {64: 0.90, 8: 0.44, 4: 0.36}
SIZES = ("small", "x2")
N_DOM, PER_DOM = 4, 256
HALVES = ["contiguous"]  # set by --halves


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def ci(v):
    v = [x for x in v if fin(x)]
    if not v:
        return "n/a (n=0)"
    m = st.mean(v)
    if len(v) < 2:
        return f"{m:+.4f} (n=1)"
    h = T975.get(len(v) - 1, 1.96) * st.stdev(v) / math.sqrt(len(v))
    return f"{m:+.4f} [{m - h:+.4f}, {m + h:+.4f}] (n={len(v)})"


def classify(arm):
    if arm == SPLIT:
        return "inherited", 1.0
    m = re.fullmatch(re.escape(SPLIT) + r"_(shr|amp|post)([0-9.]+)", arm)
    if m:
        return {"shr": "shrink", "amp": "step", "post": "posthoc"}[m.group(1)], float(m.group(2))
    if arm == POOL:
        return "pool", 1.0
    m = re.fullmatch(re.escape(POOL) + r"_amp([0-9.]+)", arm)
    if m:
        return "pool", float(m.group(1))
    return None, None


def contiguous_halves(m):
    """(half0, half1) means from the per-window values: first vs last PER_DOM // 2 windows of every domain."""
    w = m.get("uk_nll_suffix_windows")
    if not isinstance(w, list) or len(w) != N_DOM * PER_DOM:
        return None
    h = ([], [])
    for i, x in enumerate(w):
        h[0 if (i // N_DOM) < PER_DOM // 2 else 1].append(x if fin(x) else math.inf)
    return tuple(sum(v) / len(v) for v in h)


def nll(r, half=None, owner=False):
    """Router-served (or owner-served) suffix NLL on half 0, half 1, or the whole test set; +inf if not finite."""
    m = r.get("owner" if owner else "served") or {}
    if half is None:
        v = m.get("nll_suffix")
    elif HALVES[0] == "contiguous":
        if "_uk_ch" not in m:
            m["_uk_ch"] = contiguous_halves(m)
        v = m["_uk_ch"][half] if m["_uk_ch"] else None
    else:
        v = m.get(f"uk_nll_suffix_half{half}")
    return v if fin(v) else math.inf


def sel(r):
    v = r.get("sel_loss")
    return v if fin(v) else math.inf


def pick(cands, key):
    """Label with the lowest key; ties (including all-inf) go to the smallest label, so row order never matters."""
    return min(sorted(cands), key=lambda a: (key(cands[a]), a))


def load(files):
    split, pool, notes = defaultdict(dict), defaultdict(dict), defaultdict(int)
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    notes[f"malformed line in {os.path.basename(f)}"] += 1
                    continue
                if r.get("error"):
                    notes[f"error row in {os.path.basename(f)}: arm {r.get('arm')} block {r.get('block_seed')} "
                          f"seed {r.get('seed')}"] += 1
                    continue
                if r.get("task") != "lm":
                    continue
                fam, a = classify(r.get("arm", ""))
                if fam is None:
                    notes["row with another arm"] += 1
                    continue
                if (r.get("served") or {}).get("uk_halves") != "alternate_within_domain":
                    notes["row without within-domain halves (skipped)"] += 1
                    continue
                if HALVES[0] == "contiguous" and contiguous_halves(r.get("served") or {}) is None:
                    notes["row without per-window values (skipped)"] += 1
                    continue
                if fam == "pool":
                    k = (r["size"], r["block_seed"], r["seed"])
                    if a in pool[k]:
                        raise SystemExit(f"duplicate pool cell {k} {a}")
                    pool[k][a] = r
                else:
                    L = int((r.get("uk_env") or {}).get("DF_LM_RT_LEN") or 64)
                    k = (L, r["block_seed"], r["seed"])
                    if (fam, a) in split[k]:
                        raise SystemExit(f"duplicate split cell {k} {fam} {a}")
                    split[k][(fam, a)] = r
    return split, pool, notes


def family(cell, fam):
    """Complete candidate set {a: row} of a family in a cell, or None."""
    if fam == "inherited":
        return {1.0: cell[("inherited", 1.0)]} if ("inherited", 1.0) in cell else None
    c = {a: r for (f, a), r in cell.items() if f == fam}
    if fam in ("shrink", "step") and ("inherited", 1.0) in cell:
        c[1.0] = cell[("inherited", 1.0)]
    return c if sorted(c) == sorted(GRIDS[fam]) else None


def pool_cands(pool, size, b, s):
    pc = pool.get((size, b, s))
    return pc if pc is not None and sorted(pc) == POOL_GRID else None


def crossfit(pc, sc, owner=False):
    """(G, picks): G = pool - split averaged over the two directions (choose on one half, score on the other)."""
    gs, picks = [], []
    for ch, sh in ((0, 1), (1, 0)):
        pa = pick(pc, lambda r: nll(r, ch))
        sa = pick(sc, lambda r: nll(r, ch, owner))
        gs.append(nll(pc[pa], sh) - nll(sc[sa], sh, owner))
        picks.append((pa, sa))
    g = (gs[0] + gs[1]) / 2 if all(fin(x) for x in gs) else math.nan
    return g, picks


def ref_picks(pc, sc):
    pa, sa = pick(pc, nll), pick(sc, nll)
    g_or = nll(pc[pa]) - nll(sc[sa])
    g_sel = math.nan
    if all(fin(sel(r)) for r in list(pc.values()) + list(sc.values())):
        pa, sa = pick(pc, sel), pick(sc, sel)
        g_sel = nll(pc[pa]) - nll(sc[sa])
    return (g_or if fin(g_or) else math.nan), g_sel


def analyse(split, pool, out=print, voided=None):
    res = {"G": {}, "fixed": {}, "arm": {}, "ahat": {}, "areal": {}, "owner": {}, "excluded": defaultdict(int)}
    Ls = sorted({k[0] for k in split})
    seeds = sorted({k[2] for k in split})
    for size in SIZES:
        for L in Ls:
            for s in seeds:
                for (LL, b, ss), cell in sorted(split.items()):
                    if LL != L or ss != s:
                        continue
                    pc = pool_cands(pool, size, b, s)
                    if pc is None:
                        res["excluded"][(size, "pool", L, s)] += 1
                        continue
                    for fam in FAMS:
                        sc = family(cell, fam)
                        if sc is None:
                            res["excluded"][(size, fam, L, s)] += 1
                            continue
                        g, picks = crossfit(pc, sc)
                        g_or, g_sel = ref_picks(pc, sc)
                        res["G"].setdefault((size, L, s, fam), {})[b] = (g, picks, g_or, g_sel)
                        go, _ = crossfit(pc, sc, owner=True)
                        res["owner"].setdefault((size, L, s, fam), {})[b] = go
                    for (f, a), r in cell.items():
                        if f in ("posthoc", "shrink", "step"):
                            g, _ = crossfit(pc, {a: r})
                            key = "fixed" if f == "posthoc" else "arm"
                            res[key].setdefault((size, L, s, f, a), {})[b] = g
    for L in Ls:
        for s in seeds:
            curve = defaultdict(lambda: ([], [], []))
            for (LL, b, ss), cell in split.items():
                if LL != L or ss != s or family(cell, "posthoc") is None:
                    continue
                for a, r in family(cell, "posthoc").items():
                    for i, h in enumerate((None, 0, 1)):
                        curve[a][i].append(nll(r, h))
            if curve:
                m = {i: {a: st.mean(v[i]) for a, v in curve.items()} for i in range(3)}
                res["ahat"][(L, s)] = (min(sorted(m[0]), key=lambda a: (m[0][a], a)),
                                       min(sorted(m[1]), key=lambda a: (m[1][a], a)),
                                       min(sorted(m[2]), key=lambda a: (m[2][a], a)), m, len(curve[1.0][0]))
            acc = defaultdict(list)
            for (LL, b, ss), cell in split.items():
                if LL != L or ss != s or ("inherited", 1.0) not in cell:
                    continue
                g1 = cell[("inherited", 1.0)].get("uk_expert_gap")
                for (f, a), r in cell.items():
                    if f == "shrink" and fin(g1) and g1 > 0 and fin(r.get("uk_expert_gap")):
                        acc[a].append(r["uk_expert_gap"] / g1)
            if acc:
                res["areal"][(L, s)] = {a: st.mean(v) for a, v in acc.items()}
    report(res, split, pool, Ls, seeds, out, voided or {})
    return res


def per_seed(res, key_fn, seeds, val=lambda e: e[0]):
    """{seed: [per-block values]} for the G entries selected by key_fn(seed)."""
    out = {}
    for s in seeds:
        d = res["G"].get(key_fn(s))
        if d:
            out[s] = [val(e) for e in d.values()]
    return out


def paired(res, k1, k2):
    """Per-block differences G(k1) - G(k2) over blocks present (and finite) in both."""
    d1, d2 = res["G"].get(k1, {}), res["G"].get(k2, {})
    return [d1[b][0] - d2[b][0] for b in sorted(set(d1) & set(d2)) if fin(d1[b][0]) and fin(d2[b][0])]


def seed_summary(vals_by_seed, out, label):
    pts = {s: st.mean([x for x in v if fin(x)]) for s, v in vals_by_seed.items() if any(fin(x) for x in v)}
    for s, v in sorted(vals_by_seed.items()):
        out(f"  {label} seed {s}: {ci(v)}")
    if len(pts) >= 2:
        out(f"  {label} over seeds (each seed's block mean): {ci(list(pts.values()))}")
    return pts


def verdict(pts, cond, need=2):
    if len(pts) < need:
        return "INSUFFICIENT (fewer than two completed seeds)"
    ok = all(cond(v) for v in pts.values())
    return ("HOLDS" if ok else "FAILS") + f" at {len(pts)} seeds"


def report(res, split, pool, Ls, seeds, out, voided):
    out(f"== Halves: {HALVES[0]} ==")
    out("== Gains G = pool - split, cross-fitted (choose on one half, score on the other, both ways) ==")
    for (size, L, s, fam), d in sorted(res["G"].items()):
        gs = [e[0] for e in d.values()]
        line = f"pool={size:5s} L={L:3d} seed={s} {fam:9s} G {ci(gs)}"
        if fam != "inherited":
            picks = [e[1][0][1] for e in d.values()] + [e[1][1][1] for e in d.values()]
            line += f" | split picks {sorted(picks)}"
            line += f" | oracle {st.mean([e[2] for e in d.values() if fin(e[2])] or [math.nan]):+.4f}"
            sels = [e[3] for e in d.values() if fin(e[3])]
            if sels:
                line += f" | probe-sel {st.mean(sels):+.4f}"
        out(line)
    out("\n== Fixed post-hoc amplitude: G(alpha_s), cross-fitted pool choice (M6 uses alpha_s = 0) ==")
    for (size, L, s, f, a), d in sorted(res["fixed"].items()):
        out(f"pool={size:5s} L={L:3d} seed={s} alpha_s={a:<4g} G {ci(list(d.values()))}")
    out("\n== Per-arm G of the per-round shrink and smaller-step arms (no choice), with realized amplitude ==")
    for (size, L, s, f, a), d in sorted(res["arm"].items()):
        ar = res["areal"].get((L, s), {}).get(a)
        out(f"pool={size:5s} L={L:3d} seed={s} {f}{a:g} G {ci(list(d.values()))}"
            + (f" | a_real {ar:.3f}" if ar is not None else ""))
    out("\n== Owner-served G (perfect routing; choices on owner-served halves) ==")
    for (size, L, s, fam), d in sorted(res["owner"].items()):
        out(f"pool={size:5s} L={L:3d} seed={s} {fam:9s} G_owner {ci(list(d.values()))}")
    out("\n== Post-hoc optimum (block-mean NLL by alpha_s; whole test set, then halves) ==")
    for (L, s), (a_all, a0, a1, m, nb) in sorted(res["ahat"].items()):
        pts = " ".join(f"{a:g}:{m[0][a]:.4f}" for a in sorted(m[0]))
        out(f"L={L:3d} seed={s} alpha_hat={a_all:g} (half0 {a0:g}, half1 {a1:g}; {nb} blocks) | {pts}")
    out("\n== Per-L table of every arm: block means of served NLL (whole, half0, half1), owner NLL, routing acc, gap ==")
    for L in Ls:
        for s in seeds:
            rows = defaultdict(list)
            for (LL, b, ss), cell in split.items():
                if LL == L and ss == s:
                    for k, r in cell.items():
                        rows[k].append(r)
            for (f, a), rs in sorted(rows.items()):
                ra = [r["served"].get("routing_acc") for r in rs if fin(r["served"].get("routing_acc"))]
                gp = [r.get("uk_expert_gap") for r in rs if fin(r.get("uk_expert_gap"))]
                nd = sum(bool(r.get("diverged")) for r in rs)
                out(f"L={L:3d} seed={s} {f}{a:g}: n={len(rs)} whole {st.mean([nll(r) for r in rs]):.4f} "
                    f"h0 {st.mean([nll(r, 0) for r in rs]):.4f} h1 {st.mean([nll(r, 1) for r in rs]):.4f} "
                    f"owner {st.mean([nll(r, None, True) for r in rs]):.4f}"
                    + (f" racc {st.mean(ra):.4f}" if ra else "") + (f" gap {st.mean(gp):.3f}" if gp else "")
                    + (f" DIVERGED {nd}" if nd else ""))
    for size in SIZES:
        for s in seeds:
            for a in POOL_GRID:
                rs = [pc[a] for (sz, b, ss), pc in pool.items() if sz == size and ss == s and a in pc]
                if rs:
                    nd = sum(bool(r.get("diverged")) for r in rs)
                    out(f"pool {size} seed={s} step {a:g}: n={len(rs)} whole {st.mean([nll(r) for r in rs]):.4f} "
                        f"h0 {st.mean([nll(r, 0) for r in rs]):.4f} h1 {st.mean([nll(r, 1) for r in rs]):.4f}"
                        + (f" DIVERGED {nd}" if nd else ""))
    if res["excluded"]:
        out("\n== Cells left out (incomplete candidate set) ==")
        for k, n in sorted(res["excluded"].items()):
            out(f"  {k}: {n} block(s)")
    out("\n== Registered predictions ==")
    for s, why in sorted(voided.items()):
        out(f"  seed {s} left out of every prediction: {why}")
    seeds = [s for s in seeds if s not in voided]
    pr = res.setdefault("pred", {})
    out("M1 (L = 8, same-size pool): G(inherited) < 0 and G(post hoc) > 0")
    p_inh = seed_summary(per_seed(res, lambda s: ("small", 8, s, "inherited"), seeds), out, "G(inherited)")
    p_post = seed_summary(per_seed(res, lambda s: ("small", 8, s, "posthoc"), seeds), out, "G(post hoc)")
    both = {s: (p_inh[s], p_post[s]) for s in set(p_inh) & set(p_post)}
    pr["M1"] = verdict(both, lambda v: v[0] < 0 < v[1])
    out(f"  M1: {pr['M1']}")
    out("M2 (L = 64, same-size pool): G(inherited) > 0 and G(post hoc) - G(inherited) <= 0.02 (paired by block)")
    p_inh64 = seed_summary(per_seed(res, lambda s: ("small", 64, s, "inherited"), seeds), out, "G(inherited)")
    d2 = {s: paired(res, ("small", 64, s, "posthoc"), ("small", 64, s, "inherited")) for s in seeds}
    p_d2 = seed_summary({s: v for s, v in d2.items() if v}, out, "G(post) - G(inh)")
    both = {s: (p_inh64[s], p_d2[s]) for s in set(p_inh64) & set(p_d2)}
    pr["M2"] = verdict(both, lambda v: v[0] > 0 and v[1] <= 0.02)
    out(f"  M2: {pr['M2']}")
    out("M3 (post-hoc optimum): alpha_hat(64) >= alpha_hat(8) >= alpha_hat(4), each within 0.2 of 0.90 / 0.44 / 0.36")
    m3 = {}
    for s in seeds:
        ah = {L: res["ahat"][(L, s)][0] for L in (64, 8, 4) if (L, s) in res["ahat"]}
        if len(ah) == 3:
            m3[s] = ah
            out(f"  seed {s}: alpha_hat {ah}")
    pr["M3"] = verdict(m3, lambda ah: ah[64] >= ah[8] >= ah[4]
                       and all(abs(ah[L] - REF_AHAT[L]) <= 0.2 + 1e-9 for L in ah))
    out(f"  M3: {pr['M3']}")
    out("M4 (L = 8 and L = 4): G(step) - G(inherited) < G(post hoc) - G(inherited), i.e. G(step) - G(post) < 0 (paired)")
    m4 = {}
    for L in (8, 4):
        d4 = {s: paired(res, ("small", L, s, "step"), ("small", L, s, "posthoc")) for s in seeds}
        p4 = seed_summary({s: v for s, v in d4.items() if v}, out, f"L={L} G(step) - G(post)")
        for s, v in p4.items():
            m4.setdefault(s, {})[L] = v
    m4 = {s: v for s, v in m4.items() if len(v) == 2}
    pr["M4"] = verdict(m4, lambda v: v[8] < 0 and v[4] < 0)
    out(f"  M4: {pr['M4']}")
    out("M5 (L = 64, x2 pool): G_x2(post hoc) > 0")
    p5 = seed_summary(per_seed(res, lambda s: ("x2", 64, s, "posthoc"), seeds), out, "G_x2(post hoc)")
    pr["M5"] = verdict(p5, lambda v: v > 0)
    out(f"  M5: {pr['M5']}")
    out("M6 (every L, same-size pool): G(alpha_s = 0) < 0")
    m6 = {}
    for L in (64, 8, 4):
        vals = {s: list(res["fixed"].get(("small", L, s, "posthoc", 0.0), {}).values()) for s in seeds}
        p6 = seed_summary({s: v for s, v in vals.items() if v}, out, f"L={L} G(0)")
        for s, v in p6.items():
            m6.setdefault(s, {})[L] = v
    m6 = {s: v for s, v in m6.items() if len(v) == 3}
    pr["M6"] = verdict(m6, lambda v: all(x < 0 for x in v.values()))
    out(f"  M6: {pr['M6']}")


def strip_uk(x):
    if isinstance(x, dict):
        return {k: strip_uk(v) for k, v in x.items() if not k.startswith("uk_")}
    if isinstance(x, list):
        return [strip_uk(v) for v in x]
    return x


def gate1(ref_file, uk_file, out=print, seed=None):
    """G1: the reference harness vs the copy, row by row: equal on every shared field except the wall-clock `seconds`,
    the uk_* additions (at any depth) and, for two-expert arms, sel_loss / sel_score (NaN before, routed now)."""
    ref = {r["arm"]: r for r in map(json.loads, filter(str.strip, open(ref_file)))}
    uk = {r["arm"]: r for r in map(json.loads, filter(str.strip, open(uk_file)))}
    ok = sorted(ref) == sorted(uk) and bool(ref)
    for arm in sorted(set(ref) & set(uk)):
        a, b = strip_uk(ref[arm]), strip_uk(uk[arm])
        skip = {"seconds"} | ({"sel_loss", "sel_score"} if uk[arm].get("uk_expert_gap") is not None else set())
        diff = sorted(k for k in set(a) | set(b) if k not in skip and json.dumps(a.get(k)) != json.dumps(b.get(k)))
        out(f"G1 seed {seed} {arm}: {'ok' if not diff else 'DIFFERS ' + str(diff)}")
        ok = ok and not diff
    out(f"G1 seed {seed} {'PASS' if ok else 'FAIL'} ({ref_file} vs {uk_file})")
    return ok


def gates23(split, out=print):
    """G2 per seed: the post-hoc alpha_s = 1 row reproduces the training row (whole set and both halves) within 1e-4; a
    pair that is non-finite on both sides agrees, one non-finite side fails. G3a: gap 0 at alpha_s = 0. G3b: for every
    (L, seed), with all four shrink factors present, the realized amplitude increases with the shrink factor.
    Returns ({seed: reason} for seeds failing G2 or without post-hoc rows, (G3a, G3b) as True / False / None)."""
    if not split:
        out("G2/G3: no LM split rows given")
        return {}, (None, None)
    g2, one_nonfin, both_nonfin = defaultdict(list), defaultdict(int), defaultdict(int)
    for (L, b, s), cell in sorted(split.items()):
        inh, p1 = cell.get(("inherited", 1.0)), cell.get(("posthoc", 1.0))
        if not (inh and p1):
            continue
        devs = []
        for h in (None, 0, 1):
            x, y = nll(inh, h), nll(p1, h)
            if fin(x) and fin(y):
                devs.append(abs(x - y))
            elif fin(x) or fin(y):
                one_nonfin[s] += 1
                devs.append(math.inf)
            else:
                both_nonfin[s] += 1
        g2[s].append((max(devs) if devs else 0.0, L, b))
    bad = {}
    for s in sorted({k[2] for k in split}):
        if s not in g2:
            bad[s] = "G2: no post-hoc alpha_s = 1 rows with a training row"
            out(f"G2 seed {s}: NO ROWS")
            continue
        worst = max(g2[s])
        ok = worst[0] <= 1e-4
        if not ok:
            bad[s] = f"G2 failed (worst {worst[0]:.2e} at L={worst[1]} block {worst[2]})"
        out(f"G2 seed {s}: {'PASS' if ok else 'FAIL'} ({len(g2[s])} cells; worst |post1 - training| {worst[0]:.2e} at "
            f"L={worst[1]} block {worst[2]}; one side non-finite {one_nonfin[s]}, both non-finite {both_nonfin[s]})")
    g3a = [abs(c[("posthoc", 0.0)].get("uk_expert_gap", math.inf)) <= 1e-6 for c in split.values() if ("posthoc", 0.0) in c]
    out(f"G3a {'PASS' if all(g3a) else 'FAIL'}: gap 0 at alpha_s = 0 in {sum(g3a)}/{len(g3a)} cells" if g3a
        else "G3a: no alpha_s = 0 rows")
    by = defaultdict(lambda: defaultdict(list))
    for (L, b, s), cell in split.items():
        inh = cell.get(("inherited", 1.0))
        if inh is None or not fin(inh.get("uk_expert_gap")) or inh["uk_expert_gap"] <= 0:
            continue
        for (f, a), r in cell.items():
            if f == "shrink" and fin(r.get("uk_expert_gap")):
                by[(L, s)][a].append(r["uk_expert_gap"] / inh["uk_expert_gap"])
    mono = []
    for k, d in sorted(by.items()):
        missing = [a for a in GRIDS["shrink"][:-1] if a not in d]
        if missing:
            mono.append(False)
            out(f"G3b {k}: FAIL, no rows for shrink factors {missing}")
            continue
        seq = [st.mean(d[a]) for a in GRIDS["shrink"][:-1]] + [1.0]
        mono.append(all(x < y for x, y in zip(seq, seq[1:])))
        out(f"G3b {k}: {'ok' if mono[-1] else 'NOT INCREASING'} "
            + " ".join(f"shr{a:g}={st.mean(d[a]):.3f}" for a in GRIDS["shrink"][:-1]))
    out(f"G3b {'PASS' if all(mono) else 'FAIL'}: increasing in {sum(mono)}/{len(mono)} (L, seed)" if mono
        else "G3b: no every-round shrink rows")
    return bad, (all(g3a) if g3a else None, all(mono) if mono else None)


def selftest():
    """Synthetic rows with a known quadratic gain whose optimum differs between the two halves."""
    rows = []
    D, c = 0.5, 0.02

    def gain(a, r_acc, half):
        return D * ((2 * r_acc - 1 + (0.1 if half == 0 else -0.1)) * a - a * a / 2) - c

    def served(n0, n1):
        w = [n0 if (i // N_DOM) < PER_DOM // 2 else n1 for i in range(N_DOM * PER_DOM)]
        return {"uk_nll_suffix_half0": n1, "uk_nll_suffix_half1": n0, "nll_suffix": (n0 + n1) / 2,
                "uk_halves": "alternate_within_domain", "routing_acc": 0.9, "uk_nll_suffix_windows": w}

    for seed in (52, 53):
        for L, r_acc in ((64, 0.98), (8, 0.83), (4, 0.76)):
            for b in (1, 2, 3):
                base = {"task": "lm", "block_seed": b, "seed": seed, "size": "small",
                        "uk_env": {"DF_LM_RT_LEN": str(L)}}
                for a in POST_GRID:
                    if (seed, L, b, a) == (53, 4, 3, 0.3):
                        continue  # incomplete post-hoc set: this cell must be left out of the post-hoc family
                    n0, n1 = 4.0 - gain(a, r_acc, 0) + 0.001 * b, 4.0 - gain(a, r_acc, 1) + 0.001 * b
                    rows.append({**base, "arm": f"{SPLIT}_post{a:g}", "served": served(n0, n1),
                                 "owner": served(n0 - 0.01, n1 - 0.01), "sel_loss": (n0 + n1) / 2,
                                 "uk_expert_gap": 10.0 * a})
                    if a == 1.0:
                        rows.append({**rows[-1], "arm": SPLIT})
                for a, gap, dn in ((0.7, 4.0, 0.03), (0.9, 6.0, 0.02), (0.97, 8.0, 0.01), (0.99, 9.0, 0.005)):
                    n0 = 4.0 - gain(1.0, r_acc, 0) + dn
                    rows.append({**base, "arm": f"{SPLIT}_shr{a:g}", "served": served(n0, n0 + 0.002),
                                 "owner": served(n0, n0), "sel_loss": n0, "uk_expert_gap": gap})
                n0 = 4.0 - gain(0.6, r_acc, 0) + 0.004
                rows.append({**base, "arm": f"{SPLIT}_amp0.5", "served": served(n0, n0 + 0.001),
                             "owner": served(n0, n0), "sel_loss": n0, "uk_expert_gap": 5.0})
        for b in (1, 2, 3):
            for size, p in (("small", 4.0), ("x2", 3.97)):
                for a in POOL_GRID:
                    n0 = p + (0.02 if a == 0.5 else 0.0) + 0.001 * b
                    n1 = p + (-0.01 if a == 0.5 else 0.0) + 0.001 * b
                    if (seed, size, b, a) == (52, "small", 2, 0.5):
                        n0 = n1 = float("nan")  # a diverged pool candidate: must never be chosen
                    rows.append({"task": "lm", "block_seed": b, "seed": seed, "size": size,
                                 "arm": POOL if a == 1.0 else f"{POOL}_amp{a:g}", "served": served(n0, n1),
                                 "owner": served(n0, n1), "sel_loss": (n0 + n1) / 2 if math.isfinite(n0) else n0})
    rows.append({"design": "blocks", "arm": SPLIT, "lr": 0.001, "mom": 0.0, "block_seed": 1, "seed": 52, "error": "boom"})
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows) + "{truncated")
        path = fh.name
    sp, po, notes = load([path])
    os.unlink(path)
    assert notes and any("malformed" in k for k in notes) and any("error row" in k for k in notes), notes
    res = analyse(sp, po, out=lambda s: None)
    # cross-fitting by hand, L = 8, seed 52, block 1, post hoc: pool picks 1.0 on half 0, 0.5 on half 1
    # (from the generating formulas, not through nll(), so a script reading the wrong halves fails here)
    a0 = max(POST_GRID, key=lambda a: (gain(a, 0.83, 0), -a))
    a1 = max(POST_GRID, key=lambda a: (gain(a, 0.83, 1), -a))
    assert a0 != a1, (a0, a1)
    p_h1, p_h0 = 4.0 + 0.001, 4.0 + 0.02 + 0.001  # step 1 (chosen on half 0) on half 1; step 0.5 (chosen on half 1) on half 0
    want = ((p_h1 - (4.0 - gain(a0, 0.83, 1) + 0.001)) + (p_h0 - (4.0 - gain(a1, 0.83, 0) + 0.001))) / 2
    entry = res["G"][("small", 8, 52, "posthoc")][1]
    assert abs(entry[0] - want) < 1e-9, (entry[0], want)
    assert entry[1] == [(1.0, a0), (0.5, a1)], entry[1]
    # the diverged pool candidate (seed 52, block 2) is never chosen and leaves G finite
    assert all(math.isfinite(e[0]) for e in res["G"][("small", 8, 52, "inherited")].values())
    assert all(p[0] == 1.0 for p in res["G"][("small", 8, 52, "posthoc")][2][1])
    # the incomplete post-hoc cell is left out; the other families keep it
    assert 3 not in res["G"][("small", 4, 53, "posthoc")] and 3 in res["G"][("small", 4, 53, "inherited")]
    # alpha_hat on the whole test set: the half shifts cancel, a* = 2r - 1 = 0.96, 0.66, 0.52 -> 1.0, 0.7, 0.5
    assert [res["ahat"][(L, 52)][0] for L in (64, 8, 4)] == [1.0, 0.7, 0.5], res["ahat"]
    # M6 table and the x2 pool and step family exist
    assert ("small", 8, 53, "posthoc", 0.0) in res["fixed"] and ("x2", 64, 52, "posthoc") in res["G"]
    assert len(res["G"][("small", 8, 52, "step")]) == 3
    assert set(res["pred"]) == {"M1", "M2", "M3", "M4", "M5", "M6"}
    assert res["pred"]["M3"].startswith("FAILS"), res["pred"]["M3"]  # 1.0 / 0.7 / 0.5 vs 0.90 / 0.44 / 0.36
    bad, g3 = gates23(sp, out=lambda s: None)
    assert bad == {} and g3 == (True, True), (bad, g3)
    r1 = sp[(8, 2, 53)][("posthoc", 1.0)]
    r1["served"] = {**r1["served"], "nll_suffix": r1["served"]["nll_suffix"] + 1e-3}
    bad, _ = gates23(sp, out=lambda s: None)
    assert set(bad) == {53}, bad
    res = analyse(sp, po, out=lambda s: None, voided=bad)
    assert all(v.startswith("INSUFFICIENT") for v in res["pred"].values()), res["pred"]
    res = analyse({k: v for k, v in sp.items() if k[0] != 4}, po, out=lambda s: None)
    assert res["pred"]["M6"].startswith("INSUFFICIENT"), res["pred"]["M6"]
    print("selftest ok")


def main():
    args = sys.argv[1:]
    if args and args[0] == "--selftest":
        selftest()
        return
    pairs = []
    while args and args[0] in ("--gate1", "--halves"):
        if args[0] == "--halves":
            if args[1] not in ("contiguous", "alternate"):
                raise SystemExit("--halves must be contiguous or alternate")
            HALVES[0] = args[1]
            args = args[2:]
        else:
            pairs.append((int(args[1]), args[2], args[3]))
            args = args[4:]
    voided = {}
    for seed, ref, uk in pairs:
        if not gate1(ref, uk, seed=seed):
            voided[seed] = "G1 failed"
    split, pool, notes = load(args)
    print(f"split cells {len(split)}, pool cells {len(pool)}")
    for k, n in sorted(notes.items()):
        print(f"note: {k}: {n}")
    bad, _ = gates23(split)
    for s, why in bad.items():
        voided.setdefault(s, why)
    analyse(split, pool, voided=voided)


if __name__ == "__main__":
    main()
