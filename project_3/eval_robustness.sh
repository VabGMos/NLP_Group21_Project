#!/bin/bash
# Evaluate the zero-shot, few-shot and LoRA Qwen models on all robustness conditions (one GPU).
#
# Submit from the repository root:
#     sbatch project_3/eval_robustness.sh                       # all models in configs/robustness_eval.yaml
#     sbatch -J eval-lora project_3/eval_robustness.sh --models lora_s0 lora_s1 lora_s2
#     sbatch -J eval-fs   project_3/eval_robustness.sh --models few_shot   # few-shot is the slowest
#
# Arguments go to project_3.robustness_eval.predict (--models, --conditions, --overwrite).
# Finished prediction files are skipped, so a timed-out job can just be resubmitted.
# Afterwards (any machine, no GPU): python -m project_3.robustness_eval.summarise
#
# Needs in the repo: data/robustness/*.jsonl (generated, gitignored: copy it over) and the adapters
# in project_3/2_fine_tuning/runs/. The environment needs torch, transformers, peft, datasets,
# scikit-learn, scipy, pandas, pyyaml, matplotlib: the tutorial venv (nlp1-student) plus
# `pip install peft` if missing, or `uv sync --group eval`.

#SBATCH --job-name=eval-robustness
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=project_3/robustness_eval/logs/%x_%j.out

set -e

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR}}
cd "${PROJECT_HOME}"
mkdir -p project_3/robustness_eval/logs

echo "Activating environment"
if [ -n "${VENV}" ]; then
  source "${VENV}/bin/activate"            # e.g. VENV=$HOME/nlp1-student/.venv sbatch ...
else
  uv sync --group eval
  source .venv/bin/activate
fi

export HF_HOME=${HF_HOME:-${TMPDIR:-/tmp}/huggingface}
export PYTHONPATH="${PROJECT_HOME}:${PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

echo "job ${SLURM_JOB_ID} on $(hostname); args: $*"
python -u -m project_3.robustness_eval.predict "$@"

echo "Summarising"
python -u -m project_3.robustness_eval.summarise

date '+[%H:%M:%S-%d/%m/%y]'
