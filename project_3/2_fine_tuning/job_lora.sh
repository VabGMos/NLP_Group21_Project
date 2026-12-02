#!/bin/bash
# One LoRA run on Snellius. Every argument is passed on to lora_snli.py.
#
# Submit from this folder (2_fine_tuning/):
#     sbatch -J vb-r8 job_lora.sh --r 8 --lora_alpha 16
#     sbatch -J vb-r32 job_lora.sh --r 32 --lora_alpha 64 --modules attn_mlp
#
# The log goes to logs/<job name>_<job id>.out

#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00          # full SNLI train is ~17k steps (~1 h); quick runs (--n_train 20000) need far less
#SBATCH --output=logs/%x_%j.out

VENV=${VENV:-$HOME/nlp1-student/.venv}   # override with: VENV=/path/to/.venv sbatch ...

module load 2025
module load Python/3.13.5-GCCcore-14.3.0
source "$VENV/bin/activate"

cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "args: $*"

python -u lora_snli.py "$@"

echo "finished at $(date)"
