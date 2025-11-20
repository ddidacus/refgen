#!/bin/bash
#SBATCH -J refgen-pretraining
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100l:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --partition=long
#SBATCH --time=336:00:00

source .venv/bin/activate
export HF_HOME=/home/mila/d/diego.calanzone/scratch/cache
CONFIG=configs/training/base.yaml

# Training
echo "[-] Training base model..."
accelerate launch --config-file configs/accelerate.yaml src/sft/pretrain.py --config $CONFIG
