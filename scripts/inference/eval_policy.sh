#!/bin/bash
#SBATCH -J refgen-cop-eval
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100l:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --partition=short-unkillable
#SBATCH --time=3:00:00

source .venv/bin/activate

# Directory where the Python script is located
SCRIPT_DIR="scripts/inference"
PYTHON_SCRIPT="${SCRIPT_DIR}/compute_molecule_scores.py"

# --- arguments for the Python script ---
MODEL_PATH="../models/experts/refgen-all-seed-208786-0.00-clean-v2-multiply/checkpoint-1330"
OUT_NAME="rlft_cop_results/all_diversity_no_fluorine/refgen-all-seed-208786-0.00-clean-v2-multiply-1330-65536-1B-morl.json"
TASKS=("LooseTCReward")
PROMPT_TEXT="<smiles>"

# --- Script execution ---

# Ensure output directory exists for default out_name
mkdir -p "$(dirname "$OUT_NAME")"

echo "Running model evaluation..."
echo "Model: $MODEL_PATH"
echo "Python script: $PYTHON_SCRIPT"
echo "Prompt: $PROMPT_TEXT"

python "$PYTHON_SCRIPT" \
    --model_name "$MODEL_PATH" \
    --n_samples 65536 \
    --batch_size 4096 \
    --out_name "$OUT_NAME" \
    --device cuda \
    --tasks "${TASKS[@]}" \
    --prompt "$PROMPT_TEXT" \
    --parsing molgen \
    --top_p 0.9 \
    --seed 42 \
    --reward_threshold 0.499999 \
    --max_length 50 \
    --temperature 1.0 \


echo "Evaluation finished. Results are in: ${OUT_NAME}"
