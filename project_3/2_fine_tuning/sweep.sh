#!/bin/bash
# The LoRA sweep, one stage at a time. Training settings stay fixed
# (full SNLI train, lr 2e-4, 1 epoch, batch 32, seed 0); only LoRA changes.
# Each run is ~1 hour on an A100.
#
# Run from this folder:   bash sweep.sh 1      (then 2, then 3, then 4)
# Before stages 2-4, set BEST_R / BEST_ALPHA / BEST_MODULES from the previous
# stage's results (compare test/val accuracy in runs/*/results.json, or use the notebook).

mkdir -p logs
STAGE=${1:?usage: bash sweep.sh <stage 1-4>}

BEST_R=8            # fill in after stage 1
BEST_ALPHA=16       # fill in after stage 2
BEST_MODULES=attn   # fill in after stage 3

case $STAGE in
  1)  # Rank: capacity of the update. alpha = 2r keeps the update scale (alpha/r) fixed.
      for r in 2 8 32 64; do
        sbatch -J vb-r$r job_lora.sh --r $r --lora_alpha $((2 * r)) --modules attn
      done ;;
  2)  # Alpha: update strength. Scale alpha/r = 1, 2, 4 at the best rank.
      for scale in 1 4; do   # scale 2 already ran in stage 1
        sbatch -J vb-a$((scale * BEST_R)) job_lora.sh --r $BEST_R --lora_alpha $((scale * BEST_R)) --modules attn
      done ;;
  3)  # Target modules: where the adapters go.
      for m in qv attn_mlp; do   # attn already ran in stage 1
        sbatch -J vb-$m job_lora.sh --r $BEST_R --lora_alpha $BEST_ALPHA --modules $m
      done ;;
  4)  # Final configuration with three seeds, to measure run-to-run variance.
      for s in 1 2; do       # seed 0 already ran
        sbatch -J vb-final-s$s job_lora.sh --r $BEST_R --lora_alpha $BEST_ALPHA --modules $BEST_MODULES --seed $s
      done ;;
  *)  echo "stage must be 1, 2, 3 or 4"; exit 1 ;;
esac
