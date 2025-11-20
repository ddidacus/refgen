#!/bin/bash

#SBATCH --job-name=create_dataset_splits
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

# Set predictor-specific parameters and execute
case $PREDICTOR_NAME in
    "Pc")
        echo "Creating dataset splits for Pc..."
        python src/smi_ted/dataset_utils/property_split_random_shuffle.py \
            --input_path="data/chedl_thermo_properties.csv" \
            --output_dir="data/smi_ted_finetune_data/thermo_properties" \
            --target_cols="Pc" \
            --smiles_col="SMILES" \
            --train_ratio=0.70 \
            --test_ratio=0.30 \
            --valid_to_test_ratio=0.5 \
            --skip_coolprop_filter
        ;;
    "Tc")
        echo "Creating dataset splits for Tc..."
        python src/smi_ted/dataset_utils/property_split_random_shuffle.py \
            --input_path="data/chedl_thermo_properties.csv" \
            --output_dir="data/smi_ted_finetune_data/thermo_properties" \
            --target_cols="Tc" \
            --smiles_col="SMILES" \
            --train_ratio=0.70 \
            --test_ratio=0.30 \
            --valid_to_test_ratio=0.5 \
            --skip_coolprop_filter
        ;;
    "omega")
        echo "Creating dataset splits for omega..."
        python src/smi_ted/dataset_utils/property_split_random_shuffle.py \
            --input_path="data/chedl_thermo_properties.csv" \
            --output_dir="data/smi_ted_finetune_data/thermo_properties" \
            --target_cols="omega" \
            --smiles_col="SMILES" \
            --train_ratio=0.70 \
            --test_ratio=0.30 \
            --valid_to_test_ratio=0.5 \
            --skip_coolprop_filter
        ;;
    "lfl")
        echo "Creating dataset splits for LFL..."
        python src/smi_ted/dataset_utils/property_split_random_shuffle.py \
            --input_path="data/chen_jaquemin_lfl.csv" \
            --output_dir="data/smi_ted_finetune_data/flammability" \
            --target_cols="LFL" \
            --smiles_col="SMILES" \
            --train_ratio=0.70 \
            --test_ratio=0.30 \
            --valid_to_test_ratio=0.5 \
            --skip_coolprop_filter
        ;;
    "nasa_poly")
        echo "Creating dataset splits for NASA polynomials (7 coefficients)..."
        python src/smi_ted/dataset_utils/train_test_split_nasa_7_coeffs.py
        ;;
    "re")
        echo "Creating dataset splits for RF_scaled..."
        python src/smi_ted/dataset_utils/property_split_random_shuffle.py \
            --input_path="data/muthiah_rf.csv" \
            --output_dir="data/smi_ted_finetune_data/gwp" \
            --target_cols="RF_scaled" \
            --smiles_col="SMILES" \
            --train_ratio=0.70 \
            --test_ratio=0.30 \
            --valid_to_test_ratio=0.5 \
            --skip_coolprop_filter
        ;;
esac

echo "Dataset splitting completed for $PREDICTOR_NAME"


