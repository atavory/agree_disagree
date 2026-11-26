#!/bin/sh
# Matched-step split experiment on the byte-level GPT, one seed per invocation (SEED, default 52); the registered
# design runs seeds 52, 53, 54 and 55. Usage, from any directory:  SEED=53 sh configs/matched_step_lm.sh
# Every run writes runs/<run>/results.jsonl (JSON lines, one row per case); configs/README.md describes the runs.
set -eu
cd "$(dirname "$0")/.."

SEED="${SEED:-52}"
SPLIT=oracle_union_h3w2_rt
SPLIT_ARMS=$SPLIT,${SPLIT}_shr0.7,${SPLIT}_shr0.9,${SPLIT}_shr0.97,${SPLIT}_shr0.99,${SPLIT}_amp0.5
POOL_ARMS=rec_gdlh3w2,rec_gdlh3w2_amp0.5

# DF_ settings from the caller's environment would leak into every run.
for v in $(env | sed -n 's/^\(DF_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done

for d in tinystories wikitext cpython french; do
  for s in train test; do
    if [ ! -f "data/lm/$d/$s.bin" ]; then
      echo "data/lm/$d/$s.bin is missing: run data/prep_lm_data.py first (see README.md)" >&2
      exit 1
    fi
  done
done
if [ ! -f data/ml1m/meta.json ]; then
  echo "data/ml1m is missing: run data/prep_ml1m.py first (see README.md)" >&2
  exit 1
fi

# The true split held fixed from round 0, router trained on the true groups and reading the first L = 64, 8, 4
# bytes: inherited amplitude, four every-round shrinks and a halved outer step. Final vectors are saved.
DF_PROCS=8 DF_OUT="runs/lm_mstep_L64_s$SEED" DF_DATA_ROOT=data \
DF_DEVICE=cuda DF_TASK=lm DF_BSZ=16 DF_CLIP=1.0 DF_WARMUP=100 DF_MPROBE=64 DF_LM_SUFFIX=1 DF_H=50 DF_BUDGET=1500 \
DF_DESIGNS=blocks DF_REGIMES=0.001:0.0 DF_BLOCKS=81,82,83,84,85,86 DF_SIZE=small DF_SEEDS="$SEED" \
DF_ARMS="$SPLIT_ARMS" DF_LM_RT_LEN=64 DF_SAVE_VECS=1 \
  python3 harness/scale_localsgd_mstep.py

DF_PROCS=8 DF_OUT="runs/lm_mstep_L8_s$SEED" DF_DATA_ROOT=data \
DF_DEVICE=cuda DF_TASK=lm DF_BSZ=16 DF_CLIP=1.0 DF_WARMUP=100 DF_MPROBE=64 DF_LM_SUFFIX=1 DF_H=50 DF_BUDGET=1500 \
DF_DESIGNS=blocks DF_REGIMES=0.001:0.0 DF_BLOCKS=81,82,83,84,85,86 DF_SIZE=small DF_SEEDS="$SEED" \
DF_ARMS="$SPLIT_ARMS" DF_LM_RT_LEN=8 DF_SAVE_VECS=1 \
  python3 harness/scale_localsgd_mstep.py

DF_PROCS=8 DF_OUT="runs/lm_mstep_L4_s$SEED" DF_DATA_ROOT=data \
DF_DEVICE=cuda DF_TASK=lm DF_BSZ=16 DF_CLIP=1.0 DF_WARMUP=100 DF_MPROBE=64 DF_LM_SUFFIX=1 DF_H=50 DF_BUDGET=1500 \
DF_DESIGNS=blocks DF_REGIMES=0.001:0.0 DF_BLOCKS=81,82,83,84,85,86 DF_SIZE=small DF_SEEDS="$SEED" \
DF_ARMS="$SPLIT_ARMS" DF_LM_RT_LEN=4 DF_SAVE_VECS=1 \
  python3 harness/scale_localsgd_mstep.py

# Pools (one model, no router) at the size of one expert and at twice its parameters; final vectors are saved.
DF_PROCS=8 DF_OUT="runs/lm_mstep_pool_s$SEED" DF_DATA_ROOT=data \
DF_DEVICE=cuda DF_TASK=lm DF_BSZ=16 DF_CLIP=1.0 DF_WARMUP=100 DF_MPROBE=64 DF_LM_SUFFIX=1 DF_H=50 DF_BUDGET=1500 \
DF_DESIGNS=blocks DF_REGIMES=0.001:0.0 DF_BLOCKS=81,82,83,84,85,86 DF_SIZE=small DF_SEEDS="$SEED" \
DF_ARMS="$POOL_ARMS" DF_SAVE_VECS=1 \
  python3 harness/scale_localsgd_mstep.py

DF_PROCS=6 DF_OUT="runs/lm_mstep_poolx2_s$SEED" DF_DATA_ROOT=data \
DF_DEVICE=cuda DF_TASK=lm DF_BSZ=16 DF_CLIP=1.0 DF_WARMUP=100 DF_MPROBE=64 DF_LM_SUFFIX=1 DF_H=50 DF_BUDGET=1500 \
DF_DESIGNS=blocks DF_REGIMES=0.001:0.0 DF_BLOCKS=81,82,83,84,85,86 DF_SIZE=x2 DF_SEEDS="$SEED" \
DF_ARMS="$POOL_ARMS" DF_SAVE_VECS=1 \
  python3 harness/scale_localsgd_mstep.py

# Post-hoc amplitude on the inherited-amplitude experts that each split run saved, in the split run's environment.
DF_PROCS=1 DF_OUT="runs/lm_mstep_post_L64_s$SEED" DF_DATA_ROOT=data \
DF_DEVICE=cuda DF_TASK=lm DF_BSZ=16 DF_CLIP=1.0 DF_WARMUP=100 DF_MPROBE=64 DF_LM_SUFFIX=1 DF_H=50 DF_BUDGET=1500 \
DF_DESIGNS=blocks DF_REGIMES=0.001:0.0 DF_BLOCKS=81,82,83,84,85,86 DF_SIZE=small DF_SEEDS="$SEED" \
DF_LM_RT_LEN=64 DF_POST_ARMS=oracle_union_h3w2_rt DF_VECS_DIR="runs/lm_mstep_L64_s$SEED/vecs" \
  python3 harness/posthoc_shrink.py

DF_PROCS=1 DF_OUT="runs/lm_mstep_post_L8_s$SEED" DF_DATA_ROOT=data \
DF_DEVICE=cuda DF_TASK=lm DF_BSZ=16 DF_CLIP=1.0 DF_WARMUP=100 DF_MPROBE=64 DF_LM_SUFFIX=1 DF_H=50 DF_BUDGET=1500 \
DF_DESIGNS=blocks DF_REGIMES=0.001:0.0 DF_BLOCKS=81,82,83,84,85,86 DF_SIZE=small DF_SEEDS="$SEED" \
DF_LM_RT_LEN=8 DF_POST_ARMS=oracle_union_h3w2_rt DF_VECS_DIR="runs/lm_mstep_L8_s$SEED/vecs" \
  python3 harness/posthoc_shrink.py

DF_PROCS=1 DF_OUT="runs/lm_mstep_post_L4_s$SEED" DF_DATA_ROOT=data \
DF_DEVICE=cuda DF_TASK=lm DF_BSZ=16 DF_CLIP=1.0 DF_WARMUP=100 DF_MPROBE=64 DF_LM_SUFFIX=1 DF_H=50 DF_BUDGET=1500 \
DF_DESIGNS=blocks DF_REGIMES=0.001:0.0 DF_BLOCKS=81,82,83,84,85,86 DF_SIZE=small DF_SEEDS="$SEED" \
DF_LM_RT_LEN=4 DF_POST_ARMS=oracle_union_h3w2_rt DF_VECS_DIR="runs/lm_mstep_L4_s$SEED/vecs" \
  python3 harness/posthoc_shrink.py

# Gate G1 on the CPU: the same two MovieLens-1M cells (seed 53 for every SEED) with the reference harness and with
# the matched-step copy.
CUDA_VISIBLE_DEVICES='' DF_PROCS=2 DF_OUT="runs/gate1_ref_s$SEED" DF_DATA_ROOT=data \
DF_TASK=rank DF_ARMS=oracle_union_h3w2_rt,rec_gdlh3w2 DF_DESIGNS=conflict DF_REGIMES=0.001:0.0 DF_BLOCKS=151 \
DF_SEEDS=53 DF_H=32 DF_BUDGET=1024 DF_SEL_CKPT=1 \
  python3 harness/scale_localsgd.py

CUDA_VISIBLE_DEVICES='' DF_PROCS=2 DF_OUT="runs/gate1_mstep_s$SEED" DF_DATA_ROOT=data \
DF_TASK=rank DF_ARMS=oracle_union_h3w2_rt,rec_gdlh3w2 DF_DESIGNS=conflict DF_REGIMES=0.001:0.0 DF_BLOCKS=151 \
DF_SEEDS=53 DF_H=32 DF_BUDGET=1024 DF_SEL_CKPT=1 \
  python3 harness/scale_localsgd_mstep.py

echo "done; grade with: python3 -I analysis/mstep_analysis.py --gate1 $SEED runs/gate1_ref_s$SEED/results.jsonl" \
  "runs/gate1_mstep_s$SEED/results.jsonl runs/lm_mstep_*_s$SEED/results.jsonl"
