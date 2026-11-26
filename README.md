# Outer-step control and keep-or-split decisions in simulated local SGD

Code and run configurations of a research paper on simulated data-parallel training. Workers take local steps and
are periodically combined by an outer step (local SGD, DiLoCo-style outer steps); a guarded controller sets the outer
step; and a keep-or-split decision can split the workers into two expert models served by a router. The repository
contains code and configurations only, no data and no results.

## Contents

| path | contents |
|---|---|
| `harness/scale_localsgd.py` | the simulation harness. Each case (arm, design, learning-rate regime, block, seed) runs in one process that simulates all workers. Outer-step arms: FedAvg, FedAvgM, DiLoCo-style outer Nesterov, fixed grid points, the guarded controller and its variants; structure arms: dynamic split, true-group split at round 0, IFCA. |
| `harness/scale_localsgd_mstep.py` | a copy of `scale_localsgd.py` with the matched-step additions: the arm suffixes `_amp<a>` (every outer update scaled by a) and `_shr<s>` (both experts shrunk toward their mean after every round), a router-served selection score for two experts, the LM size `x2`, test-window halves and per-window suffix NLL, and the logged `uk_*` fields. |
| `harness/posthoc_shrink.py` | post-hoc amplitude: re-serves the two experts a run saved at xbar + alpha (x_g - xbar) for a grid of alpha. |
| `harness/scale_lm.py` | byte-level language modelling with a small GPT on four text domains (TinyStories, WikiText-103, CPython source, French books from Project Gutenberg). |
| `harness/scale_rank.py` | MovieLens-1M ranking with a two-tower recommender. |
| `harness/scale_vision.py` | CIFAR-100 with a ResNet-18 (GroupNorm). |
| `harness/moe_cifar_fixed.py` | a CIFAR-100 choice of the number of experts, with every candidate partition (spectral, random, the true one) served by the same learned linear gate; it also builds the data pools of `scale_vision.py`. |
| `harness/routability.py` | offline routability audit of frozen experts saved with `DF_SAVE_VECS=1`. |
| `data/prep_lm_data.py`, `data/prep_ml1m.py` | data preparation for the LM and ranking tasks. |
| `configs/` | `matched_step_lm.sh`, the matched-step split experiment for one seed, and a README that describes every run, the protocol and the predictions. |
| `analysis/mstep_analysis.py` | the grading script of the matched-step experiment (standard library only), with its gates and a self-test. |

## Requirements

- Python 3.10 or newer, PyTorch 2.0 or newer, and NumPy.
- A CUDA GPU is optional: `DF_DEVICE=cuda` runs the cases on the visible GPUs; without one the harness uses the CPU.
- The grading script needs only the Python standard library.

## Data

Run every command from the repository root. Data lives under `data/` (`DF_DATA_ROOT`, default `data`);
`data/README.md` gives the sources, licenses, byte counts and sha256 sums to check a build against.

Byte-level LM data, four domains with up to 30 MiB of training text and 1 MiB of test text each, stored as raw UTF-8
bytes in `data/lm/<domain>/{train,test}.bin`:

    python3 -I data/prep_lm_data.py download
    python3 -I data/prep_lm_data.py build     # writes the .bin files and data/lm/manifest.json
    python3 -I data/prep_lm_data.py readme    # optional: data/lm/README.md from the manifest
    python3 -I data/prep_lm_data.py clean     # optional: deletes the raw downloads in data/lm/raw

MovieLens-1M, for the ranking task and the CPU gate of the matched-step experiment:

    python3 -I data/prep_ml1m.py download
    python3 -I data/prep_ml1m.py parse
    python3 data/prep_ml1m.py build           # NumPy stage: writes data/ml1m/*.npy and meta.json

GroupLens distributes MovieLens-1M for research use only and does not allow redistribution without its permission.
By downloading it you accept the GroupLens terms (data/README.md); publications that use it must cite F. M. Harper and
J. A. Konstan, "The MovieLens Datasets: History and Context", ACM TiiS 5(4):19, 2015, https://doi.org/10.1145/2827872.
Keep the downloaded and prepared files (and any saved model vectors) out of public repositories; .gitignore excludes
them. The vision task reads the binary version of CIFAR-100
(`train.bin`, `test.bin`) from `data/cifar100/cifar-100-binary`, or from the folder named in `DF_DATA`; the
matched-step experiment does not use it.

## Reproducibility

CPU runs (MovieLens, and CIFAR on the CPU) are deterministic: the same configuration gives the same rows. GPU runs
(the byte-level GPT) are not bit-for-bit reproducible, because some CUDA kernels in the backward pass are
nondeterministic; two runs of the same configuration can differ from the first round on, so GPU results reproduce
within run-to-run noise.

## The matched-step experiment

    SEED=52 sh configs/matched_step_lm.sh

runs one seed: the true split held fixed with its router at three router lengths, the same-size and twice-size
pools, the post-hoc amplitude jobs and a CPU check that the matched-step copy of the harness agrees with the
reference harness on two MovieLens cells (the training and evaluation code the two share). The registered design uses seeds 52, 53, 54 and 55, one machine per seed. Grade with

    python3 -I analysis/mstep_analysis.py --selftest
    python3 -I analysis/mstep_analysis.py \
      --gate1 52 runs/gate1_ref_s52/results.jsonl runs/gate1_mstep_s52/results.jsonl \
      runs/lm_mstep_*_s52/results.jsonl

adding one `--gate1` triple per seed when grading several seeds together (options come before the results files);
`--halves alternate` repeats the analysis on the alternative test-window halves. `configs/README.md` describes every
run, the protocol and what the script reports.

## Running the harness

The harness scripts are configured only through `DF_` environment variables and are run with plain `python3` (not
`python3 -I`: the modules in `harness/` import each other), for example

    DF_TASK=lm DF_ARMS=rec_gdlh3w2 DF_REGIMES=0.001:0.0 DF_BLOCKS=1 DF_SEEDS=1 DF_SMOKE=1 DF_OUT=runs/smoke \
      python3 harness/scale_localsgd.py

The cases are every combination of the comma lists in `DF_ARMS`, `DF_DESIGNS`, `DF_REGIMES`, `DF_BLOCKS` and
`DF_SEEDS`. Main variables:

| variable | default | meaning |
|---|---|---|
| `DF_TASK` | `vision` | task: `vision`, `lm` or `rank` |
| `DF_SIZE` | `small` | model size (LM: `small`, `medium`, `large`, and `x2` in `scale_localsgd_mstep.py`; rank: `small`, `full`, `large`, `xlarge`) |
| `DF_ARMS` | unset | comma list of arms; when unset, the named suite in `DF_SUITE` (default `smoke`) |
| `DF_DESIGNS` | `blocks` | comma list of worker-data designs (LM: `blocks`, `null`; rank: `blocks`, `null`, `conflict`; vision: `blocks`, `null`, `flip`, `dirichlet`) |
| `DF_REGIMES` | `0.03:0.9` | comma list of inner `learning_rate:momentum` pairs (the momentum is used by SGD only) |
| `DF_BLOCKS` | `1,2,3,4,5` | block seeds, which fix the data partition (worker shards, probe pool) |
| `DF_SEEDS` | `51,52` | training seeds, which fix initialisation and batches |
| `DF_M` | `16` | number of simulated workers |
| `DF_H` | `32` | local steps per round |
| `DF_BUDGET` | `1024` | local steps per worker over the run; rounds = `DF_BUDGET // DF_H` |
| `DF_BSZ` | task default (vision 64, LM 16, rank 256) | batch size of a local step |
| `DF_INNER` | task default (vision `sgd`, LM `adamw`, rank `adam`) | inner optimizer: `sgd`, `adamw` or `adam` |
| `DF_KEEP_INNER` | `1` for AdamW, Adam and DoG, else `0` | keep each worker's inner optimizer state across rounds |
| `DF_CLIP` | `0` (off) | gradient-norm clipping of local steps |
| `DF_WARMUP` | `0` | linear warm-up of the inner learning rate over each worker's first N local steps |
| `DF_MPROBE` | `192` | probe batch size |
| `DF_DEVICE` | `cpu` | `cuda` spreads the worker processes over the visible GPUs |
| `DF_PROCS` | `8` | number of cases run in parallel |
| `DF_THREADS` | `1` | torch CPU threads per process |
| `DF_OUT` | `runs` | output folder for `results.jsonl` and `vecs/`; give every run its own |
| `DF_SMOKE` | unset | `1`: run only 3 rounds, for a quick check |
| `DF_SAVE_VECS` | unset | `1`: save each case's final experts, worker memberships and router to `DF_OUT/vecs/` |
| `DF_SEL_CKPT` | unset | `1`: also log the selection loss and score at the 1/4, 1/2 and 3/4 checkpoints (runs with one expert) |
| `DF_DATA_ROOT` | `data` | data root (`lm/`, `ml1m/`, `cifar100/cifar-100-binary/`) |
| `DF_DATA` | unset | CIFAR-100 binary folder; overrides `DF_DATA_ROOT` for the vision task |
| `DF_LM_RT_LEN` | `64` | LM: the router reads only the first L bytes of a window |
| `DF_LM_SUFFIX` | `0` | LM: `1` scores probe and selection losses only on the bytes after the first 64, which no router reads |
| `DF_RT_K` | `50` | rank: the router's genre profile uses only the k most recent history items |
| `DF_MIX` | `0` | rank, `conflict` design: probability that a training example is shown through the other group's view |
| `DF_ROUTER` | `small` | vision: router size, `small` or `big` |
| `DF_VECS_DIR` | required | `posthoc_shrink.py`: the training run's `vecs/` folder |
| `DF_POST_ALPHAS` | `0,0.1,...,1` | `posthoc_shrink.py`: amplitudes to serve |
| `DF_POST_ARMS` | all | `posthoc_shrink.py`: source arms to use |

`DF_SERVE_PI`, `DF_SERVE_PI_SWITCH`, `DF_SHRINK`, `DF_PDIAG`, `DF_DIAG_SCORE`, `DF_ACT_CKPT`, `DF_FZ_SCHED`,
`DF_CAL_ROUND`, `DF_CAL_FACTOR`, `DF_LCLIP` and `DF_SOPT_L` set options of specific arms and diagnostics; the
matched-step experiment leaves them at their defaults. `moe_cifar_fixed.py` also reads `DF_RES` (`16gray`, the
default, or `32rgb`), and `routability.py` reads `DF_RT_UNION`, `DF_RT_POOLED`, `DF_RT_DIRS`, `DF_RT_RUNS` and
`DF_RT_PREFIX` (see its header). The table's defaults are those of `scale_localsgd*.py`: `moe_cifar_fixed.py` defaults
`DF_PROCS` to 40 and reads its data folder only from `DF_DATA`, and `routability.py` defaults `DF_THREADS` to 4.
The frozen-schedule arms (`rec_fzh3w2`, `rec_fzph3w2`, `fzl_h3w2`) need a schedule file in `DF_FZ_SCHED`, JSON of the
form `{"<lr>" or "pooled": {"use": [one bool per round], "train_scale": [one float per round]}}`, whose builder is not
included; `DF_ACT_CKPT` writes candidate actions for an offline audit that is not included either.

## Results files

Every run writes `results.jsonl` in `DF_OUT`: JSON lines, one row per case, in the order the cases finish (the
post-hoc script writes one row per saved vector file and alpha). A row repeats the case and the run settings and holds
the final router-served test metrics (`served`), the owner-served metrics (`owner`: every request served by the expert
of its group, that is, perfect routing), the selection loss and score, the controller's events and actions,
intermediate checkpoint evaluations, `diverged` and the wall-clock `seconds`. A case that raises an exception is
written as a row with an `error` field. Fields whose names start with `uk_` are the matched-step additions (amplitude,
shrink factor, expert gap, test-window halves, per-window suffix NLL and selected settings); the grading script reads
them.
