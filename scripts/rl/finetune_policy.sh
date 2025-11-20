#!/bin/bash
#SBATCH -J refgen-rlft
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100l:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --partition=short-unkillable
#SBATCH --time=3:00:00

source .venv/bin/activate
export HF_HOME=/home/mila/d/diego.calanzone/scratch/cache
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
CONFIG=configs/training/grpo.yaml
ALGORITHM=grpo

echo "[-] Training $CONFIG using $ALGORITHM algorithm..."
accelerate launch --config-file configs/accelerate.yaml src/rl/${ALGORITHM}.py --config $CONFIG