#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=${HOME}/NLP_Group21_Project #Change to the directory you have saved the project
CONFIG="configs/robustness.yaml" # model, prompt, sampling, seed and sample size live here

echo "Activating environment"
#Add the path to the virtual environment you have created
#(needs: uv sync --group paraphrase, or pip install accelerate sentencepiece)
source ${PROJECT_HOME}/.venv/bin/activate

export HF_HOME=/projects/0/gusr0466/eilia/hf_cache
export HF_DATASETS_CACHE=${HF_HOME}/datasets

cd "${PROJECT_HOME}"

echo "Downloading paraphrase model"
python3 - <<'EOF'
from huggingface_hub import snapshot_download
from src.robustness.common import load_config

cfg = load_config("configs/robustness.yaml")["paraphrase"]
for repo in {cfg["model"], cfg["tokenizer"]}:
    snapshot_download(repo, max_workers=1)
EOF

echo "Starting paraphrasing"
# Builds paraphrase_original (300 class-balanced SNLI test items), rewrites premise-only and
# hypothesis-only versions, caches raw outputs, writes quality report and review CSV.
python3 -m src.robustness.paraphrase_gen --config "${CONFIG}"

date '+[%H:%M:%S-%d/%m/%y]'
