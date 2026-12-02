#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --mem=16G

date '+[%H:%M:%S-%d/%m/%y]'

set -e

PROJECT_HOME=${PROJECT_HOME:-${SLURM_SUBMIT_DIR}} # submit with: cd <project dir>; sbatch project_3/paraphrase.sh
CONFIG="configs/robustness.yaml" # model, prompt, sampling, seed and sample size live here

cd "${PROJECT_HOME}"

echo "Activating environment"
uv sync --group paraphrase
source .venv/bin/activate

export HF_HOME=${TMPDIR:-/tmp}/huggingface # node-local scratch; /tmp can be RAM-backed and counts towards the job's memory
export HF_DATASETS_CACHE=${HF_HOME}/datasets

echo "Downloading paraphrase model"
python3 - <<'EOF'
from huggingface_hub import snapshot_download
from src.robustness.common import load_config

cfg = load_config("configs/robustness.yaml")["paraphrase"]
snapshot_download(cfg["model"], max_workers=1)
# The tokenizer repo also holds the full T5-XXL weights (tens of GB); only the tokenizer files are needed.
snapshot_download(cfg["tokenizer"], max_workers=1, allow_patterns=["*.json", "*.model", "*.txt"])
EOF

echo "Starting paraphrasing"
# Builds paraphrase_original (300 class-balanced SNLI test items), rewrites premise-only and
# hypothesis-only versions, caches raw outputs, writes quality report and review CSV.
python3 -m src.robustness.paraphrase_gen --config "${CONFIG}"

date '+[%H:%M:%S-%d/%m/%y]'
