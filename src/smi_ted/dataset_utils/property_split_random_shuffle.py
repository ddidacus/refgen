from utils_cleanup_augment_dataset import is_single_elemental_atom, contains_metal_or_metalloid, analyze_and_plot_scaffolds, generate_augmented_smiles, _generate_scaffold_str
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
import numpy as np
import os
import argparse
import sys

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Split dataset by scaffolds for molecular property prediction')
    parser.add_argument('--input_path', required=True, help='Path to input CSV file')
    parser.add_argument('--output_dir', required=True, help='Output directory for split datasets')
    parser.add_argument('--target_cols', required=True, help='Comma-separated list of target columns')
    parser.add_argument('--smiles_col', default='SMILES', help='Name of SMILES column (default: SMILES)')
    parser.add_argument('--train_ratio', type=float, default=0.70, help='Training set ratio (default: 0.70)')
    parser.add_argument('--test_ratio', type=float, default=0.30, help='Test set ratio (default: 0.30)')
    parser.add_argument('--valid_to_test_ratio', type=float, default=0.5, help='Validation to test ratio within test set (default: 0.5)')
    parser.add_argument('--skip_coolprop_filter', action='store_true', help='Skip filtering out CoolProp SMILES')
    
    args = parser.parse_args()
    
    # --- Configuration from arguments ---
    FULL_TC_DATASET_PATH = args.input_path
    OUTPUT_DATA_ROOT = args.output_dir
    TARGET_COLS = [col.strip() for col in args.target_cols.split(',')]
    SMILES_COL_NAME = args.smiles_col
    TRAIN_RATIO = args.train_ratio
    TEST_RATIO = args.test_ratio
    VALID_TO_TEST_RATIO = args.valid_to_test_ratio
    
    print(f"Processing dataset: {FULL_TC_DATASET_PATH}")
    print(f"Target columns: {TARGET_COLS}")
    print(f"Output directory: {OUTPUT_DATA_ROOT}")
    print(f"SMILES column: {SMILES_COL_NAME}")
    print(f"Train/Test ratio: {TRAIN_RATIO}/{TEST_RATIO}")
    print(f"Validation to test ratio: {VALID_TO_TEST_RATIO}")
    print(f"Skip CoolProp filter: {args.skip_coolprop_filter}")
    print("="*50)

    # --- Load Your Raw Data ---
    df = pd.read_csv(FULL_TC_DATASET_PATH, low_memory=False)
    print(f"Successfully loaded {FULL_TC_DATASET_PATH}. Initial rows: {len(df)}")

    cols_to_dropna = [SMILES_COL_NAME] + TARGET_COLS

    # 1. Drop rows with NaNs in critical columns
    initial_rows = len(df)
    df.dropna(subset=cols_to_dropna, inplace=True)
    print(f"1. Rows after dropping NaNs in '{cols_to_dropna}': {len(df)} (dropped {initial_rows - len(df)})")

    # 2. Drop duplicates
    initial_rows = len(df)
    df.drop_duplicates(subset=[SMILES_COL_NAME] + TARGET_COLS, inplace=True)
    print(f"2. Rows after dropping duplicates: {len(df)} (dropped {initial_rows - len(df)})")

    # 3. Delete single elemental atoms and metals
    initial_rows = len(df)
    df = df[~df[SMILES_COL_NAME].apply(is_single_elemental_atom)]
    print(f"3. Rows after filtering single elemental atoms: {len(df)} (dropped {initial_rows - len(df)})")
    initial_rows = len(df)
    df = df[~df[SMILES_COL_NAME].apply(contains_metal_or_metalloid)]
    print(f"3.5 Rows after filtering metals and metalloids: {len(df)} (dropped {initial_rows - len(df)})")

    # 4. Delete CoolProp SMILES (conditional)
    if not args.skip_coolprop_filter:
        initial_rows = len(df)
        coolprop_path = "data/smi_ted_finetune_data/coolprop_thermo_data.csv"
        if os.path.exists(coolprop_path):
            coolprop_df = pd.read_csv(coolprop_path, low_memory=False)
            coolprop_smiles = set(coolprop_df['SMILES'].unique())
            df = df[~df['SMILES'].isin(coolprop_smiles)]
            print(f"4. Rows after removing CoolProp SMILES: {len(df)} (removed {initial_rows - len(df)})")
        else:
            print(f"4. CoolProp file not found at {coolprop_path}, skipping filter")
    else:
        print("4. Skipping CoolProp SMILES filter (--skip_coolprop_filter flag set)")

    # 5. Analyze scaffolds 
    scaffold_analysis_output = f"output/scaffold_analysis/dataset_splits/{TARGET_COLS[0]}"
    analyze_and_plot_scaffolds(df, SMILES_COL_NAME, output_dir=scaffold_analysis_output)

    # 6. Group into scaffolds
    df['Scaffold'] = df[SMILES_COL_NAME].apply(_generate_scaffold_str)
    print(f'Added scaffold column. Unique scaffolds: {df["Scaffold"].nunique()}')

    # 7. Get unique scaffolds and shuffle them
    unique_scaffolds = df['Scaffold'].unique()
    np.random.shuffle(unique_scaffolds) # Randomly shuffle the scaffolds
    print(f"7. Shuffled {len(unique_scaffolds)} unique scaffolds.")

    # 8. Split scaffolds into train, validation, and test sets
    num_scaffolds = len(unique_scaffolds)
    train_scaffold_cutoff = int(TRAIN_RATIO * num_scaffolds)
    # The remaining scaffolds are for test and validation
    remaining_scaffolds_count = num_scaffolds - train_scaffold_cutoff

    val_scaffold_cutoff_abs = int(num_scaffolds * TRAIN_RATIO) + int(num_scaffolds * TEST_RATIO * VALID_TO_TEST_RATIO)
    train_scaffolds = unique_scaffolds[:train_scaffold_cutoff]
    # The remaining part after train is split based on VALID_TO_TEST_RATIO from the TEST_RATIO pool
    # Let's define the actual number of scaffolds for each set
    num_train_scaffolds = int(TRAIN_RATIO * num_scaffolds)
    # The remaining scaffolds are for validation and test
    num_remaining_scaffolds = num_scaffolds - num_train_scaffolds
    # From these remaining, determine validation scaffolds
    num_valid_scaffolds = int(num_remaining_scaffolds * VALID_TO_TEST_RATIO) # This assumes VALID_TO_TEST_RATIO splits the remainder
    num_test_scaffolds = num_remaining_scaffolds - num_valid_scaffolds


    train_scaffolds_set = set(unique_scaffolds[:num_train_scaffolds])
    valid_scaffolds_set = set(unique_scaffolds[num_train_scaffolds : num_train_scaffolds + num_valid_scaffolds])
    test_scaffolds_set = set(unique_scaffolds[num_train_scaffolds + num_valid_scaffolds:])

    # Ensure all scaffolds are assigned and sets are disjoint
    assert len(train_scaffolds_set) + len(valid_scaffolds_set) + len(test_scaffolds_set) == num_scaffolds
    assert len(train_scaffolds_set.intersection(valid_scaffolds_set)) == 0
    assert len(train_scaffolds_set.intersection(test_scaffolds_set)) == 0
    assert len(valid_scaffolds_set.intersection(test_scaffolds_set)) == 0

    print(f"  Number of train scaffolds: {len(train_scaffolds_set)}")
    print(f"  Number of validation scaffolds: {len(valid_scaffolds_set)}")
    print(f"  Number of test scaffolds: {len(test_scaffolds_set)}")

    # Assign molecules to train, validation, and test sets based on their scaffolds
    train_df = df[df['Scaffold'].isin(train_scaffolds_set)].copy()
    valid_df = df[df['Scaffold'].isin(valid_scaffolds_set)].copy()
    test_df = df[df['Scaffold'].isin(test_scaffolds_set)].copy()

    # Report the number of molecules in each set
    print(f"  Molecules in training set: {len(train_df)}, percentage of total: {len(train_df) / len(df) * 100:.2f}%")
    print(f"  Molecules in validation set: {len(valid_df)}, percentage of total: {len(valid_df) / len(df) * 100:.2f}%")
    print(f"  Molecules in test set: {len(test_df)}, percentage of total: {len(test_df) / len(df) * 100:.2f}%")
    print(f"  Total molecules assigned: {len(train_df) + len(valid_df) + len(test_df)} (Original: {len(df)})")

    # Check for data leakage (molecules in multiple sets)
    merged_sets = pd.concat([train_df, valid_df, test_df])
    assert len(merged_sets) == len(df), "Mismatch in total molecules after splitting. Check logic."
    assert len(merged_sets.drop_duplicates()) == len(df), "Duplicate molecules found across splits. This should not happen with scaffold split."


    # Handle multiple target columns for augmentation and saving
    if len(TARGET_COLS) == 1:
        # Single target column - use original logic
        target_col_name = TARGET_COLS[0]
        
        # 9. Augment the training set with smiles
        NUM_ADDITIONAL_RANDOM_SMILES = 4
        print(f"\nAugmenting training set for '{target_col_name}' which has {len(train_df)} unique molecules...")
        augmented_train_rows_list = []
        for _, row in train_df.iterrows():
            base_smiles = row[SMILES_COL_NAME]
            target_value = row[target_col_name] # Use the actual target column name

            smiles_variants = generate_augmented_smiles(
                base_smiles,
                NUM_ADDITIONAL_RANDOM_SMILES,
                include_base_smiles=True
            )
            for smi_variant in smiles_variants:
                augmented_train_rows_list.append({'smiles': smi_variant, 'TARGET': target_value})

        # Convert augmented training data to DataFrame
        df_train_augmented_to_save = pd.DataFrame(augmented_train_rows_list)
        print(f"Generated {len(df_train_augmented_to_save)} augmented training samples.")

        # Prepare non-augmented train, validation, and test sets for saving
        # Select and rename columns
        df_train_no_augment_to_save = train_df[[SMILES_COL_NAME, target_col_name]].copy()
        df_train_no_augment_to_save.rename(columns={SMILES_COL_NAME: 'smiles', target_col_name: 'TARGET'}, inplace=True)

        df_valid_to_save = valid_df[[SMILES_COL_NAME, target_col_name]].copy()
        df_valid_to_save.rename(columns={SMILES_COL_NAME: 'smiles', target_col_name: 'TARGET'}, inplace=True)

        df_test_to_save = test_df[[SMILES_COL_NAME, target_col_name]].copy()
        df_test_to_save.rename(columns={SMILES_COL_NAME: 'smiles', target_col_name: 'TARGET'}, inplace=True)

        # 10. Save the datasets
        target_save_dir = os.path.join(OUTPUT_DATA_ROOT, target_col_name) # Use target_col_name for directory
    else:
        # Multiple target columns - keep all targets
        print(f"\nProcessing multiple target columns: {TARGET_COLS}")
        
        # 9. Augment the training set with smiles
        NUM_ADDITIONAL_RANDOM_SMILES = 4
        print(f"\nAugmenting training set which has {len(train_df)} unique molecules...")
        augmented_train_rows_list = []
        for _, row in train_df.iterrows():
            base_smiles = row[SMILES_COL_NAME]
            target_values = {col: row[col] for col in TARGET_COLS}

            smiles_variants = generate_augmented_smiles(
                base_smiles,
                NUM_ADDITIONAL_RANDOM_SMILES,
                include_base_smiles=True
            )
            for smi_variant in smiles_variants:
                row_dict = {'smiles': smi_variant}
                row_dict.update(target_values)
                augmented_train_rows_list.append(row_dict)

        # Convert augmented training data to DataFrame
        df_train_augmented_to_save = pd.DataFrame(augmented_train_rows_list)
        print(f"Generated {len(df_train_augmented_to_save)} augmented training samples.")

        # Prepare non-augmented train, validation, and test sets for saving
        columns_to_save = [SMILES_COL_NAME] + TARGET_COLS
        df_train_no_augment_to_save = train_df[columns_to_save].copy()
        df_train_no_augment_to_save.rename(columns={SMILES_COL_NAME: 'smiles'}, inplace=True)

        df_valid_to_save = valid_df[columns_to_save].copy()
        df_valid_to_save.rename(columns={SMILES_COL_NAME: 'smiles'}, inplace=True)

        df_test_to_save = test_df[columns_to_save].copy()
        df_test_to_save.rename(columns={SMILES_COL_NAME: 'smiles'}, inplace=True)

        # 10. Save the datasets  
        target_save_dir = OUTPUT_DATA_ROOT

    # Create the target directory if it doesn't exist
    os.makedirs(target_save_dir, exist_ok=True)
    print(f"\nEnsuring output directory exists: {target_save_dir}")

    train_augmented_path = os.path.join(target_save_dir, "train_augmented.csv")
    train_no_augment_path = os.path.join(target_save_dir, "train.csv")
    valid_path = os.path.join(target_save_dir, "valid.csv")
    test_path = os.path.join(target_save_dir, "test.csv")

    # Save to CSV, excluding the DataFrame index
    df_train_augmented_to_save.to_csv(train_augmented_path, index=False)
    print(f"Saved augmented training data to: {train_augmented_path}")

    df_train_no_augment_to_save.to_csv(train_no_augment_path, index=False)
    print(f"Saved non-augmented training data to: {train_no_augment_path}")

    df_valid_to_save.to_csv(valid_path, index=False)
    print(f"Saved validation data to: {valid_path}")

    df_test_to_save.to_csv(test_path, index=False)
    print(f"Saved test data to: {test_path}")

    print("\nScaffold-based splitting and saving process complete.")


if __name__ == "__main__":
    main()