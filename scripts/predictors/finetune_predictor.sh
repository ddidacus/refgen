#!/bin/bash

#SBATCH --job-name=finetune_predictor
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=0-24:00:00

module purge
module load cuda/12.6.0
source .venv/bin/activate

PREDICTOR_NAME=$1

# Validate PREDICTOR_NAME
if [[ ! "$PREDICTOR_NAME" =~ ^(lfl|nasa_poly|omega|Pc|re|Tc)$ ]]; then
    echo "Error: PREDICTOR_NAME must be one of: lfl, nasa_poly, omega, Pc, re, Tc"
    echo "Provided: $PREDICTOR_NAME"
    exit 1
fi

# Set predictor-specific parameters
case $PREDICTOR_NAME in
    "Pc")
        PYTHON_SCRIPT="src/smi_ted/finetune_regression.py"
        MAX_EPOCHS=65
        DATA_ROOT="data/smi_ted_finetune_data/thermo_properties/Pc"
        DATASET_NAME="critical_pressure"
        MEASURE_NAME="TARGET"
        CHECKPOINTS_FOLDER="smi_ted_checkpoints/ckpt_pc_model"
        ADDITIONAL_ARGS="--augment --early_stopping_patience 10 --early_stopping_delta 0.0001"
        ;;
    "Tc")
        PYTHON_SCRIPT="src/smi_ted/finetune_regression.py"
        MAX_EPOCHS=65
        DATA_ROOT="data/smi_ted_finetune_data/thermo_properties/Tc"
        DATASET_NAME="critical_temperature"
        MEASURE_NAME="TARGET"
        CHECKPOINTS_FOLDER="smi_ted_checkpoints/ckpt_tc_model"
        ADDITIONAL_ARGS="--augment --early_stopping_patience 10 --early_stopping_delta 0.0001"
        ;;
    "lfl")
        PYTHON_SCRIPT="src/smi_ted/finetune_regression.py"
        MAX_EPOCHS=10
        DATA_ROOT="data/smi_ted_finetune_data/flammability/LFL"
        DATASET_NAME="LFL"
        MEASURE_NAME="TARGET"
        CHECKPOINTS_FOLDER="smi_ted_checkpoints/ckpt_lfl_model"
        ADDITIONAL_ARGS="--augment --early_stopping_patience 10 --early_stopping_delta 0.0001"
        ;;
    "nasa_poly")
        PYTHON_SCRIPT="src/smi_ted/finetune_regression.py"
        MAX_EPOCHS=65
        DATA_ROOT="data/smi_ted_finetune_data/nasa_polynomials"
        DATASET_NAME="nasa_polynomials"
        MEASURE_NAME="a1 a2 a3 a4 a5 a6 a7"
        CHECKPOINTS_FOLDER="smi_ted_checkpoints/ckpt_nasa_model"
        ADDITIONAL_ARGS="--n_output 7 --augment --early_stopping_patience 10 --early_stopping_delta 0.0001"
        ;;
    "omega")
        PYTHON_SCRIPT="src/smi_ted/finetune_regression.py"
        MAX_EPOCHS=65
        DATA_ROOT="data/smi_ted_finetune_data/thermo_properties/omega"
        DATASET_NAME="omega"
        MEASURE_NAME="TARGET"
        CHECKPOINTS_FOLDER="smi_ted_checkpoints/ckpt_omega_model"
        ADDITIONAL_ARGS="--augment --early_stopping_patience 10 --early_stopping_delta 0.0001"
        ;;
    "re")
        PYTHON_SCRIPT="src/smi_ted/finetune_regression.py"
        MAX_EPOCHS=50
        DATA_ROOT="data/smi_ted_finetune_data/gwp/RF_scaled"
        DATASET_NAME="RF_scaled"
        MEASURE_NAME="TARGET"
        CHECKPOINTS_FOLDER="smi_ted_checkpoints/ckpt_rf_model"
        ADDITIONAL_ARGS="--early_stopping_patience 10 --early_stopping_delta 0.0001"
        ;;
esac

# Convert MEASURE_NAME to array format for multiple values (needed for nasa_poly)
if [[ "$MEASURE_NAME" == *" "* ]]; then
    # Multiple measure names - convert to array format
    MEASURE_ARGS=""
    for name in $MEASURE_NAME; do
        MEASURE_ARGS="$MEASURE_ARGS $name"
    done
    MEASURE_ARGS="--measure_name $MEASURE_ARGS"
else
    # Single measure name
    MEASURE_ARGS="--measure_name $MEASURE_NAME"
fi

# Run the unified Python training command
python $PYTHON_SCRIPT \
    --n_batch 256 \
    --n_layer 12 \
    --n_head 12 \
    --n_embd 768 \
    --max_len 202 \
    --d_dropout 0.1 \
    --dropout 0.1 \
    --lr_start 3e-5 \
    --lr_multiplier 1 \
    --max_epochs $MAX_EPOCHS \
    --num_feats 32 \
    --smi_ted_version 'v1' \
    --model_path 'src/smi_ted/smi_ted_light/' \
    --ckpt_filename 'smi-ted-Light_40.pt' \
    --data_root "$DATA_ROOT" \
    --dataset_name $DATASET_NAME \
    $MEASURE_ARGS \
    --checkpoints_folder "$CHECKPOINTS_FOLDER" \
    --loss_fn 'mae' \
    --target_metric 'mae_ws' \
    --save_ckpt 1 \
    --train_decoder 1 \
    --skip_validation \
    $ADDITIONAL_ARGS

SCRIPT_EXIT_CODE=$?

exit $SCRIPT_EXIT_CODE