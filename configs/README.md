# Run configurations

## `matched_step_lm.sh`: the matched-step split experiment on the byte-level GPT

    SEED=52 sh configs/matched_step_lm.sh

runs the experiment for one seed (`SEED`, default 52) as ten plain `python3` commands, in order, from the
repository root. The registered design uses seeds 52, 53, 54 and 55, one seed per machine with two 80 GB A100
GPUs (planned at about 6 hours per seed); copy every machine's `runs/` folder into one place before grading.

The script needs the LM data in `data/lm` and, for the gate at the end, MovieLens-1M in `data/ml1m` (see the
top-level README); it stops before the first run if either is missing. It clears `DF_` variables inherited from the
calling shell, so every setting a run uses is on its command line. The LM runs set `DF_DEVICE=cuda`; without a
visible GPU the harness falls back to the CPU, which is much slower.

### What the experiment asks

A split replaces the pool (one model trained by all workers) with two experts, each trained by one group of workers,
and a router that sends every request to one expert. The amplitude a of a split says how far the experts sit from
their mean: serving them at xbar + a (x_g - xbar) moves them toward the mean (a < 1) or keeps them where training left
them (a = 1, the inherited amplitude). The design tests a quadratic model of the serving gain,
G(a) = D [(2r - 1) a - a^2 / 2] - c, with constants D > 0 and c and router reliability r, whose best amplitude is
a* = 2r - 1: scoring a split only at the inherited amplitude can reject a split that pays at its own best amplitude.
With the worker partition and the router held fixed, the experiment asks:

- whether tuning the experts' amplitude flips the keep-or-split decision where the inherited amplitude loses to the
  pool;
- where the best amplitude lies and whether it tracks the router;
- which mechanism carries the effect: shrinking the experts toward their mean (post hoc, or every round) or a smaller
  outer step;
- whether the split still pays with the full router against a pool with twice one expert's parameters, with every
  choice made on test windows other than those it is scored on.

### Settings shared by the LM runs

- Task: byte-level GPT language model (`DF_TASK=lm`), size `small` (6 layers, width 384, 6 heads, about 10.8M
  parameters), context 256 bytes.
- Workers: 16 (the `DF_M` default) in the `blocks` design: even workers hold TinyStories + WikiText, odd workers
  CPython + French.
- Inner optimizer: AdamW (the LM default) at learning rate 1e-3 (`DF_REGIMES=0.001:0.0`; the momentum entry is used
  only by SGD), batch 16 windows (`DF_BSZ`), gradient clipping at norm 1.0 (`DF_CLIP`), linear learning-rate warm-up
  over each worker's first 100 local steps (`DF_WARMUP`).
- Rounds: 50 local steps per round (`DF_H`) and 1500 local steps per worker (`DF_BUDGET`), so 30 rounds.
- Probe batch 64 (`DF_MPROBE`); probe and selection losses count only the bytes after the first 64 of a window, which
  no router reads (`DF_LM_SUFFIX=1`).
- Blocks 81-86 (`DF_BLOCKS`; a block fixes the worker shards and the probe pool) and seed `SEED` (`DF_SEEDS`; the seed
  fixes initialisation and batches).

### The runs, in order

| run (under `runs/`) | script | processes | rows |
|---|---|---|---|
| `lm_mstep_L64_s<SEED>`, `lm_mstep_L8_s<SEED>`, `lm_mstep_L4_s<SEED>` | `harness/scale_localsgd_mstep.py` | 8 | 36 each |
| `lm_mstep_pool_s<SEED>` | `harness/scale_localsgd_mstep.py` | 8 | 12 |
| `lm_mstep_poolx2_s<SEED>` | `harness/scale_localsgd_mstep.py` | 6 | 12 |
| `lm_mstep_post_L64_s<SEED>`, `lm_mstep_post_L8_s<SEED>`, `lm_mstep_post_L4_s<SEED>` | `harness/posthoc_shrink.py` | 1 | 66 each |
| `gate1_ref_s<SEED>` | `harness/scale_localsgd.py` | 2 | 2 |
| `gate1_mstep_s<SEED>` | `harness/scale_localsgd_mstep.py` | 2 | 2 |

**Split runs** (`lm_mstep_L<L>_s<SEED>`). The true worker partition is held fixed from round 0 and the router is
trained on the workers' true groups (arm suffix `_rt`); it reads only the first L = 64, 8 or 4 bytes of a window
(`DF_LM_RT_LEN`). Six arms times six blocks:

- `oracle_union_h3w2_rt`: the inherited amplitude; each expert runs the pool's outer-step controller, `rec_gdlh3w2`.
- `oracle_union_h3w2_rt_shr<s>`, s in {0.7, 0.9, 0.97, 0.99}: every-round shrink. After each round's outer steps,
  both experts' parameters and outer momentum buffers are shrunk toward their mean by the factor s (the guard decides
  before the shrink). Shrinking compounds over rounds; each row logs the final expert gap (`uk_expert_gap`), and the
  realized amplitude is that gap over the inherited run's gap.
- `oracle_union_h3w2_rt_amp0.5`: smaller outer step. Each expert's averaged worker update is scaled by 0.5 before the
  step rule, so the reject rule, the guard and restart statistics, the applied step and the momentum buffer all see
  the halved update.

`DF_SAVE_VECS=1` saves each case's final experts, worker memberships and router to `runs/<run>/vecs/`.

**Pools** (`lm_mstep_pool_s<SEED>`, `lm_mstep_poolx2_s<SEED>`). One model and no router, with the controller step
(`rec_gdlh3w2`) and with the halved outer step (`rec_gdlh3w2_amp0.5`), two arms times six blocks. Size `small` is the
size of one expert. Size `x2` (12 layers, width 384, about 21.5M parameters, 0.99 times the pair of experts) matches
the pair's parameters, not its compute (it doubles training and serving FLOPs): a capacity reference. The pool runs
save their final vectors too, so they can be re-scored later.

**Post-hoc amplitude** (`lm_mstep_post_L<L>_s<SEED>`). The six inherited-amplitude splits that the matching split run
saved (`DF_POST_ARMS=oracle_union_h3w2_rt`, read from that run's `vecs/` through `DF_VECS_DIR`) are re-served at
xbar + alpha (x_g - xbar) for alpha in {0, 0.1, ..., 1} (the `DF_POST_ALPHAS` default) by the run's own router, and
scored as the harness scores a run: router-served and owner-served test metrics and the routed selection score. Rows
are named `oracle_union_h3w2_rt_post<alpha>`. alpha = 1 reproduces the training run's evaluation (gate G2); alpha = 0
serves the experts' mean, a check for a loss barrier between the experts. The environment repeats the training run's
(task, size, workers, H, budget, probe size, router length), as the script requires.

**Gate G1** (`gate1_ref_s<SEED>`, `gate1_mstep_s<SEED>`). The same two MovieLens-1M cells on the CPU (rank task,
`conflict` design, arms `oracle_union_h3w2_rt` and `rec_gdlh3w2`, Adam at learning rate 1e-3, H 32, budget 1024,
block 151, seed 53 for every `SEED`, `DF_SEL_CKPT=1`), once with the reference harness and once with the matched-step
copy, on the training and evaluation code the two harnesses share (the LM-only additions are tested by the
post-hoc reproduction check G2, not by G1). They must agree on every shared field except the wall-clock `seconds`, the copy's added `uk_*` fields and, for
the split arm, `sel_loss` and `sel_score` (NaN in the reference harness, router-served in the copy). CPU runs are
deterministic; GPU runs are not bit-reproducible, so there is no GPU equality gate. The gate runs do not depend on
the GPU runs and can run at the same time as them. Check that neither gate file contains an `error` row: two
identical error rows would also agree.

Every run writes `runs/<run>/results.jsonl`: JSON lines, one row per case (for the post-hoc runs, one row per saved
vector file and alpha). A case that raises an exception is written as a row with an `error` field.

### Grading

    python3 -I analysis/mstep_analysis.py --selftest
    python3 -I analysis/mstep_analysis.py \
      --gate1 52 runs/gate1_ref_s52/results.jsonl runs/gate1_mstep_s52/results.jsonl \
      --gate1 53 runs/gate1_ref_s53/results.jsonl runs/gate1_mstep_s53/results.jsonl \
      --gate1 54 runs/gate1_ref_s54/results.jsonl runs/gate1_mstep_s54/results.jsonl \
      --gate1 55 runs/gate1_ref_s55/results.jsonl runs/gate1_mstep_s55/results.jsonl \
      runs/lm_mstep_*/results.jsonl

The options (`--gate1 SEED REF MSTEP`, once per seed, and `--halves contiguous|alternate`) come before the results
files. Give one `--gate1` triple for every seed you grade: a seed without one is not checked by G1 and is not
left out. The self-test runs the analysis on synthetic rows and prints `selftest ok`. The protocol the script applies:

- Metric: router-served unseen-suffix NLL per byte on the test windows (lower is better). Gain G = pool - split
  (positive: the split serves better). Cells are (L, block, seed).
- Halves: the 1024 test windows (256 evenly spaced windows per domain, the same in every block and seed) form two
  halves of 512 that are contiguous within each domain: half 0 is the first 128 windows of every domain's test file,
  half 1 the last 128. The script computes them from the per-window suffix NLL that every final evaluation logs
  (`uk_nll_suffix_windows`). Contiguous halves share at most the one document that straddles the middle of each test
  file; halves alternating window by window would put windows of the same WikiText article, CPython file or French
  book on both sides. `--halves alternate` repeats the analysis on the harness's alternating within-domain halves, a
  sensitivity check.
- Cross-fitting: in each cell, every choice is made on one half and scored on the other, both ways, and G is the
  average of the two directions, so every test window is scored once and never by a choice it informed. The choices:
  the pool's outer step (1 or 0.5) for each pool size, and the split's amplitude within each family (post hoc: the 11
  alphas; every-round shrink: {0.7, 0.9, 0.97, 0.99, 1}; smaller step: {0.5, 1}). Neither half is used by training,
  the guard or the router. A family or pool with an incomplete candidate set in a cell is left out of that cell (and
  reported); a non-finite NLL is never chosen.
- References, reported only: the oracle pick (choose and score on the whole test set) and the probe-selection pick
  (choose by the routed selection loss on the block-seeded selection draws from the probe region, score on the whole
  test set).
- Post-hoc optimum alpha_hat(L, seed): the alpha with the lowest block-mean whole-test-set NLL, over the blocks that
  have all 11 alphas.
- Intervals: 95% t intervals over the 6 blocks within a seed, and over seeds (each seed's block mean).
- Gates: G1 as above; G2, per seed: the post-hoc alpha = 1 row's router-served suffix NLL (whole set and both halves)
  equals the training row's within 1e-4; G3: the expert gap is 0 at alpha = 0, and the every-round shrink's realized
  amplitude increases with the shrink factor. A seed that fails G1 or G2, or has no post-hoc rows, is left out of every
  prediction.
- Predictions (same-size pool unless stated; cross-fitted G):
  - M1 (L = 8): G(inherited) < 0 and G(post hoc) > 0.
  - M2 (L = 64): G(inherited) > 0 and G(post hoc) - G(inherited) <= 0.02, paired by block.
  - M3: alpha_hat(64) >= alpha_hat(8) >= alpha_hat(4), each within 0.2 of the reference amplitudes 0.90, 0.44 and
    0.36.
  - M4 (L = 8 and L = 4): G(smaller step) - G(post hoc) < 0, paired by block.
  - M5 (L = 64, pool of size `x2`): G(post hoc) > 0.
  - M6 (L = 64, 8 and 4): G(alpha = 0) < 0, that is, the experts' mean serves worse than the pool.

  A prediction holds if it holds at the point estimate at every completed seed, with at least two completed seeds;
  the script prints HOLDS, FAILS or INSUFFICIENT for each.
- Caveat: the test windows are the same in every block and seed, so the intervals cover training variation, not
  test-window sampling.

Not covered by this experiment: late splits (experts split from a trained pool), other designs, compute-matched pools
and test-window sampling variance.
