#!/bin/bash
# Qwen reasoning model on the full SNLI test split (one GPU).
#
# Submit from the repository root; arguments go to project_3.reasoning.run:
#     sbatch project_3/reasoning/job_reasoning.sh --name qwen3_4b_test --model_id Qwen/Qwen3-4B --eval_set test --batch_size 128
#     sbatch -J qwen3-8b project_3/reasoning/job_reasoning.sh --name qwen3_8b_test --model_id Qwen/Qwen3-8B --eval_set test --batch_size 64
#
# Progress is saved after every batch (results/<name>.partial.jsonl): if the job times out,
# resubmit with the same arguments and it resumes. Lower --batch_size on out-of-memory.
# The environment needs torch, transformers, datasets, scikit-learn, numpy, tqdm
# (the nlp1-student venv or `uv sync`).

#SBATCH --job-name=reasoning-snli
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=project_3/reasoning/logs/%x_%j.out

set -e

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR}}
cd "${PROJECT_HOME}"
mkdir -p project_3/reasoning/logs

echo "Activating environment"
if [ -n "${VENV}" ]; then
  source "${VENV}/bin/activate"            # e.g. VENV=$HOME/nlp1-student/.venv sbatch ...
else
  uv sync
  source .venv/bin/activate
fi

export HF_HOME=${HF_HOME:-${TMPDIR:-/tmp}/huggingface}
export PYTHONPATH="${PROJECT_HOME}:${PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

echo "job ${SLURM_JOB_ID} on $(hostname); args: $*"
python -u -m project_3.reasoning.run --max_new_tokens 4096 "$@" 

date '+[%H:%M:%S-%d/%m/%y]'
