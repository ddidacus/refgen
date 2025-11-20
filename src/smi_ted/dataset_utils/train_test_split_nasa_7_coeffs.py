"""
Fused NASA Polynomial Processing and Train/Test Split Script

This script combines the functionality of:
1. Converting NASA polynomial data from 19-parameter format to 7-coefficient format
2. Performing scaffold-based train/test splitting with SMILES augmentation

Process Overview:
- STEP 1: Convert NASA polynomial data from original format to 7-coefficient format
- STEP 2: Data cleaning (NaN removal, duplicate removal, filtering)
- STEP 3: Scaffold analysis and splitting into train/validation/test sets
- STEP 4: SMILES augmentation for training data
- STEP 5: Save all datasets to CSV files

Input: Original NASA polynomial CSV with 'SMILES' and 'thermo_G4' columns
Output: Train/validation/test CSV files with 7 NASA coefficients (a1-a7)
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import os
import numpy as np
import re
from scipy.optimize import least_squares
from tqdm.auto import tqdm
from pathlib import Path
from typing import Optional

from utils_cleanup_augment_dataset import generate_augmented_smiles, is_single_elemental_atom, contains_metal_or_metalloid
from utils_cleanup_augment_dataset import analyze_and_plot_scaffolds, _generate_scaffold_str

# --- Configuration ---
# Input path now points to the original 19-parameter NASA data
ORIGINAL_NASA_DATA_PATH = "data/nasa_polynomials.csv"  # Original 19-parameter data
OUTPUT_DATA_ROOT = "data/smi_ted_finetune_data/nasa_polynomials/"
coolprop_path = "data/smi_ted_finetune_data/coolprop_thermo_data.csv"

# --- Constants for NASA polynomial calculations ---
R = 8.314462618  # J/mol·K

SMILES_COL_NAME = 'SMILES'  
TARGET_COLS_STR = 'a1, a2, a3, a4, a5, a6, a7'

# Convert target columns string to a list
TARGET_COL_NAMES = [col.strip() for col in TARGET_COLS_STR.split(',')]

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15
TEST_RATIO = 0.15

# --- NASA Polynomial Conversion Functions ---

def calculate_thermo_nasa(T: float, coeffs_low: np.ndarray, coeffs_high: np.ndarray,
                          Tmin: float, Tmid: float, Tmax: float) -> tuple[float, float, float]:
    """
    Calculate Cp, H, S using the standard two-polynomial NASA format.
    """
    if not (np.all(np.isfinite(coeffs_low)) and np.all(np.isfinite(coeffs_high))):
        return np.nan, np.nan, np.nan
    if not (np.isfinite(T) and np.isfinite(Tmin) and np.isfinite(Tmid) and np.isfinite(Tmax)):
        return np.nan, np.nan, np.nan

    T_clipped = np.clip(T, Tmin, Tmax)
    T_safe = max(T_clipped, 1e-10)

    coeffs = coeffs_low if T_clipped <= Tmid else coeffs_high
    a1, a2, a3, a4, a5, a6, a7 = coeffs

    try:
        T_pows = np.array([1, T_safe, T_safe**2, T_safe**3, T_safe**4])
        cp_over_R = np.dot(coeffs[:5], T_pows)
        h_over_RT_terms = np.array([1, T_safe/2, T_safe**2/3, T_safe**3/4, T_safe**4/5, 1/T_safe])
        h_over_RT = np.dot(coeffs[:6], h_over_RT_terms)
        log_T_safe = np.log(T_safe)
        s_over_R_terms = np.array([log_T_safe, T_safe, T_safe**2/2, T_safe**3/3, T_safe**4/4, 1])
        s_over_R = np.dot(coeffs[[0,1,2,3,4,6]], s_over_R_terms)

        cp = R * cp_over_R
        h = R * T_safe * h_over_RT
        s = R * s_over_R
        return cp if np.isfinite(cp) else np.nan, \
               h if np.isfinite(h) else np.nan, \
               s if np.isfinite(s) else np.nan
    except (ValueError, FloatingPointError, OverflowError):
        return np.nan, np.nan, np.nan

def calculate_thermo_single_poly7(T: float, coeffs7: np.ndarray) -> tuple[float, float, float]:
    """
    Calculate Cp, H, S using a SINGLE 7-coefficient NASA polynomial.
    """
    if coeffs7 is None or len(coeffs7) != 7 or not np.all(np.isfinite(coeffs7)):
        return np.nan, np.nan, np.nan
    if not np.isfinite(T):
        return np.nan, np.nan, np.nan

    a1, a2, a3, a4, a5, a6, a7 = coeffs7
    T_safe = max(T, 1e-10)

    try:
        T_pows = np.array([1, T_safe, T_safe**2, T_safe**3, T_safe**4])
        cp_over_R = np.dot(coeffs7[:5], T_pows)
        h_over_RT_terms = np.array([1, T_safe/2, T_safe**2/3, T_safe**3/4, T_safe**4/5, 1/T_safe])
        h_over_RT = np.dot(coeffs7[:6], h_over_RT_terms)
        log_T_safe = np.log(T_safe)
        s_over_R_terms = np.array([log_T_safe, T_safe, T_safe**2/2, T_safe**3/3, T_safe**4/4, 1])
        s_over_R = np.dot(coeffs7[[0,1,2,3,4,6]], s_over_R_terms)
        cp = R * cp_over_R
        h = R * T_safe * h_over_RT
        s = R * s_over_R
        return cp if np.isfinite(cp) else np.nan, \
               h if np.isfinite(h) else np.nan, \
               s if np.isfinite(s) else np.nan
    except (ValueError, FloatingPointError, OverflowError):
        return np.nan, np.nan, np.nan

def fit_single_7coeff_nasa_poly(coeffs_low: np.ndarray, coeffs_high: np.ndarray,
                                T_params: np.ndarray, num_points: int = 100) -> Optional[np.ndarray]:
    """
    Fits a single 7-coefficient NASA polynomial to thermodynamic data generated 
    from a two-polynomial (14-coefficient) set.
    """
    Tmin, Tmid, Tmax = T_params
    if not (np.all(np.isfinite(coeffs_low)) and len(coeffs_low) == 7 and
            np.all(np.isfinite(coeffs_high)) and len(coeffs_high) == 7 and
            np.all(np.isfinite(T_params)) and len(T_params) == 3 and
            Tmin < Tmid < Tmax and Tmin >= 0):
        return None

    temperatures = np.linspace(Tmin, Tmax, num_points)
    target_thermo = np.array([
        calculate_thermo_nasa(T, coeffs_low, coeffs_high, Tmin, Tmid, Tmax)
        for T in temperatures
    ])
    cp_target, h_target, s_target = target_thermo.T

    if not np.any(np.isfinite(target_thermo)):
        return None
    
    finite_mask_target = np.all(np.isfinite(target_thermo), axis=1)
    if not np.all(finite_mask_target):
        temperatures = temperatures[finite_mask_target]
        cp_target = cp_target[finite_mask_target]
        h_target = h_target[finite_mask_target]
        s_target = s_target[finite_mask_target]
        num_points = len(temperatures)
        if num_points < 7:
            return None

    scale_cp = max(np.std(cp_target), 1e-6)
    scale_h = max(np.std(h_target), 1e-3)
    scale_s = max(np.std(s_target), 1e-3)
    scale_cp = scale_cp if scale_cp > 1e-9 else 1.0
    scale_h = scale_h if scale_h > 1e-9 else 1.0
    scale_s = scale_s if scale_s > 1e-9 else 1.0

    def residuals(coeffs7_trial):
        if not np.all(np.isfinite(coeffs7_trial)):
            return np.full(num_points * 3, 1e10)
        fit_thermo = np.array([
            calculate_thermo_single_poly7(T, coeffs7_trial) for T in temperatures
        ])
        if not np.all(np.isfinite(fit_thermo)):
            return np.full(num_points * 3, 1e10)
        cp_fit, h_fit, s_fit = fit_thermo.T
        res_cp = (cp_fit - cp_target) / scale_cp
        res_h = (h_fit - h_target) / scale_h
        res_s = (s_fit - s_target) / scale_s
        return np.concatenate((res_cp, res_h, res_s))

    initial_guess = coeffs_low
    try:
        result = least_squares(residuals, initial_guess, method='lm',
                               ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=1000)
        if result.success and np.all(np.isfinite(result.x)):
            return result.x
        else:
            return None
    except Exception:
        return None

def load_and_parse_nasa19_data(csv_path: str) -> tuple[list[str], np.ndarray]:
    """Load and parse 19-parameter NASA polynomial data from the specified CSV file."""
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path, usecols=['SMILES', 'thermo_G4'], keep_default_na=False, na_filter=False)
    print(f"Found {len(df)} rows in CSV")

    def parse_nasa_polynomial_str(nasa_str: str) -> Optional[np.ndarray]:
        if not isinstance(nasa_str, str) or not nasa_str.strip(): return None
        try:
            pattern = r"NASAPolynomial\(coeffs=\[(.*?)\],\s*Tmin=\([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?,'K'\),\s*Tmax=\([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?,'K'\)\)"
            polynomials_coeffs_str = re.findall(pattern, nasa_str)
            
            # Regex to find Tmin, Tmid, Tmax for the two ranges
            temp_pattern = (r"NASAPolynomial\(coeffs=\[.*?],\s*Tmin=\(([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?),'K'\),\s*Tmax=\(([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?),'K'\)\).*?"
                            r"NASAPolynomial\(coeffs=\[.*?],\s*Tmin=\(([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?),'K'\),\s*Tmax=\(([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?),'K'\)\)")
            temp_match = re.search(temp_pattern, nasa_str)

            if len(polynomials_coeffs_str) != 2 or not temp_match:
                return None

            coeffs_low_str = polynomials_coeffs_str[0]
            coeffs_high_str = polynomials_coeffs_str[1]
            coeffs_low = [float(x) for x in coeffs_low_str.split(',')]
            coeffs_high = [float(x) for x in coeffs_high_str.split(',')]

            if len(coeffs_low) != 7 or len(coeffs_high) != 7:
                return None

            Tmin1_str, Tmax1_str, Tmin2_str, Tmax2_str = temp_match.groups()
            Tmin = float(Tmin1_str)
            Tmid = float(Tmax1_str) 
            Tmax = float(Tmax2_str)

            if abs(float(Tmin2_str) - Tmid) > 1e-4: # Check consistency of Tmid
                return None
            if not (Tmin < Tmid < Tmax):
                return None
            
            # Return 17 params: 7 low, 7 high, Tmin, Tmid, Tmax
            combined_coeffs_and_T = np.array(coeffs_low + coeffs_high + [Tmin, Tmid, Tmax])
            
            if not np.all(np.isfinite(combined_coeffs_and_T)):
                return None
            return combined_coeffs_and_T
        except Exception:
            return None

    smiles_list_all = df['SMILES'].tolist()
    parsed_data_list = []
    valid_smiles_list = []
    parse_errors = 0
    valid_rows = 0

    for i, nasa_str in enumerate(tqdm(df['thermo_G4'], desc="Parsing NASA strings")):
        if not isinstance(nasa_str, str) or not nasa_str.strip():
            continue
        
        parsed_17_params = parse_nasa_polynomial_str(nasa_str) 
        if parsed_17_params is not None and len(parsed_17_params) == 17:
            parsed_data_list.append(parsed_17_params)
            valid_smiles_list.append(smiles_list_all[i])
            valid_rows += 1
        else:
            if isinstance(nasa_str, str) and nasa_str.strip():
                parse_errors += 1
    
    print(f"Successfully parsed and validated {valid_rows} rows for 17 parameters (2x7 coeffs + 3 T values).")
    if parse_errors > 0: print(f"Failed to parse {parse_errors} non-empty thermo strings.")
    if not valid_smiles_list: raise ValueError("No valid NASA polynomial data could be parsed from the file.")

    return valid_smiles_list, np.array(parsed_data_list)

def convert_nasa19_to_7coeffs(input_csv_path: str) -> pd.DataFrame:
    """
    Convert NASA polynomial data from 19-parameter format to 7-coefficient format.
    Returns a DataFrame with SMILES and a1-a7 columns.
    """
    print(f"Converting NASA polynomial data from {input_csv_path}...")
    
    try:
        all_smiles, coeffs_data_nasa17 = load_and_parse_nasa19_data(input_csv_path)
    except ValueError as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame()
    
    if not all_smiles:
        print("No SMILES data loaded.")
        return pd.DataFrame()

    fitted_results = []
    fit_failures = 0

    for i in tqdm(range(len(all_smiles)), desc="Fitting single 7-coefficient polynomials"):
        smiles = all_smiles[i]
        nasa17_params = coeffs_data_nasa17[i]

        coeffs_l = nasa17_params[0:7]
        coeffs_h = nasa17_params[7:14]
        T_params = nasa17_params[14:17] # [Tmin, Tmid, Tmax]

        # Ensure T_params are valid before fitting
        if not (len(T_params) == 3 and T_params[0] < T_params[1] < T_params[2] and T_params[0] >=0):
            fit_failures += 1
            continue

        coeffs7_fitted = fit_single_7coeff_nasa_poly(coeffs_l, coeffs_h, T_params)

        if coeffs7_fitted is not None and len(coeffs7_fitted) == 7:
            result_row = {'SMILES': smiles}
            for j, coeff_val in enumerate(coeffs7_fitted):
                result_row[f'a{j+1}'] = coeff_val
            fitted_results.append(result_row)
        else:
            fit_failures += 1
            
    print(f"Successfully fitted 7-coefficients for {len(fitted_results)} molecules.")
    if fit_failures > 0:
        print(f"Failed to fit 7-coefficients for {fit_failures} molecules.")

    if not fitted_results:
        print("No molecules were successfully fitted.")
        return pd.DataFrame()

    # Create DataFrame with correct column order
    output_df = pd.DataFrame(fitted_results)
    desired_columns = ['SMILES'] + [f'a{j+1}' for j in range(7)]
    output_df = output_df[desired_columns]
    
    return output_df

# --- Load and Convert Raw Data ---
print("=== STEP 1: Converting NASA polynomial data from 19-parameter to 7-coefficient format ===")

# Check if converted data already exists
converted_data_path = os.path.join(OUTPUT_DATA_ROOT, "nasa_7coeffs_converted.csv")
if os.path.exists(converted_data_path):
    print(f"Found existing converted data at {converted_data_path}, loading...")
    df = pd.read_csv(converted_data_path)
    print(f"Loaded {len(df)} rows from existing converted data.")
else:
    print("No existing converted data found, performing conversion...")
    df = convert_nasa19_to_7coeffs(ORIGINAL_NASA_DATA_PATH)
    if df.empty:
        print("Failed to convert NASA data. Exiting.")
        exit(1)
    
    # Save the converted data for future use
    os.makedirs(OUTPUT_DATA_ROOT, exist_ok=True)
    df.to_csv(converted_data_path, index=False)
    print(f"Saved converted data to {converted_data_path} for future use.")

print(f"Successfully converted data. Initial rows: {len(df)}")
print(df.head())

print("\n=== STEP 2: Data Cleaning ===")
# --- Step 2.1: Drop NaNs ---
cols_to_clean_for_nan = [SMILES_COL_NAME] + TARGET_COL_NAMES # SMILES and all target coefficients

initial_rows = len(df)
df.dropna(subset=cols_to_clean_for_nan, inplace=True)
print(f"2.1. Rows after dropping NaNs in '{cols_to_clean_for_nan}': {len(df)} (dropped {initial_rows - len(df)})")

# 2.2. Drop duplicates based on SMILES and all target coefficients
initial_rows = len(df)
# Note: if two rows have the same SMILES but different coefficients, they are considered different.
# If only SMILES should define uniqueness for this step, use subset=[SMILES_COL_NAME]
df.drop_duplicates(subset=cols_to_clean_for_nan, inplace=True)
print(f"2.2. Rows after dropping duplicates (based on SMILES and all coeffs): {len(df)} (dropped {initial_rows - len(df)})")

# 2.3. Delete single elemental atoms and metals
initial_rows = len(df)
df = df[~df[SMILES_COL_NAME].apply(is_single_elemental_atom)]
print(f"2.3. Rows after filtering single elemental atoms: {len(df)} (dropped {initial_rows - len(df)})")
initial_rows = len(df)
df = df[~df[SMILES_COL_NAME].apply(contains_metal_or_metalloid)]
print(f"2.4. Rows after filtering metals and metalloids: {len(df)} (dropped {initial_rows - len(df)})")

"""
# Optional: Delete CoolProp SMILES
initial_rows = len(df)
coolprop_df = pd.read_csv(coolprop_path, low_memory=False)
coolprop_smiles = set(coolprop_df['SMILES'].unique())
df = df[~df['SMILES'].isin(coolprop_smiles)]
print(f"2.5. Rows after removing CoolProp SMILES: {len(df)} (removed {initial_rows - len(df)})")
"""

print("\n=== STEP 3: Scaffold Analysis and Splitting ===")
# 3.1. Analyze scaffolds
# The output directory for scaffold analysis can be more generic now
scaffold_analysis_output_dir = os.path.join(OUTPUT_DATA_ROOT, "scaffold_analysis")
analyze_and_plot_scaffolds(df, SMILES_COL_NAME, output_dir=scaffold_analysis_output_dir)

# 3.2. Group into scaffolds
df['Scaffold'] = df[SMILES_COL_NAME].apply(_generate_scaffold_str)
print(f'3.2. Added scaffold column. Unique scaffolds: {df["Scaffold"].nunique()}')

# 3.3. Get unique scaffolds and shuffle them
unique_scaffolds = df['Scaffold'].unique()
np.random.seed(42) # for reproducibility
np.random.shuffle(unique_scaffolds)
print(f"3.3. Shuffled {len(unique_scaffolds)} unique scaffolds.")

# 3.4. Split scaffolds into train, validation, and test sets
num_scaffolds = len(unique_scaffolds)
train_scaffold_cutoff = int(TRAIN_RATIO * num_scaffolds)
valid_scaffold_cutoff = train_scaffold_cutoff + int(VALID_RATIO * num_scaffolds)

train_scaffolds_set = set(unique_scaffolds[:train_scaffold_cutoff])
valid_scaffolds_set = set(unique_scaffolds[train_scaffold_cutoff:valid_scaffold_cutoff])
test_scaffolds_set = set(unique_scaffolds[valid_scaffold_cutoff:])

# Ensure all scaffolds are assigned and sets are disjoint
assert len(train_scaffolds_set) + len(valid_scaffolds_set) + len(test_scaffolds_set) == num_scaffolds, \
    f"Scaffold set math error: {len(train_scaffolds_set)} + {len(valid_scaffolds_set)} + {len(test_scaffolds_set)} != {num_scaffolds}"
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
total_molecules_in_sets = len(train_df) + len(valid_df) + len(test_df)
print(f"  Molecules in training set: {len(train_df)}, percentage of total: {len(train_df) / len(df) * 100:.2f}%")
print(f"  Molecules in validation set: {len(valid_df)}, percentage of total: {len(valid_df) / len(df) * 100:.2f}%")
print(f"  Molecules in test set: {len(test_df)}, percentage of total: {len(test_df) / len(df) * 100:.2f}%")
print(f"  Total molecules assigned: {total_molecules_in_sets} (Original after filtering: {len(df)})")

# Check for data leakage (molecules in multiple sets)
# This also serves as a check that all molecules were assigned if counts match
if total_molecules_in_sets != len(df):
    print(f"Warning: Number of molecules in splits ({total_molecules_in_sets}) does not match original count ({len(df)}).")
    print("This might happen if some scaffolds present in the dataframe were not in unique_scaffolds (should not occur with current logic) or due to rounding in cutoffs leading to unassigned scaffolds.")

# More robust check for disjointness of DataFrames by SMILES ID
train_smiles = set(train_df[SMILES_COL_NAME])
valid_smiles = set(valid_df[SMILES_COL_NAME])
test_smiles = set(test_df[SMILES_COL_NAME])

assert train_smiles.isdisjoint(valid_smiles), "SMILES overlap between train and validation sets!"
assert train_smiles.isdisjoint(test_smiles), "SMILES overlap between train and test sets!"
assert valid_smiles.isdisjoint(test_smiles), "SMILES overlap between validation and test sets!"


print("\n=== STEP 4: SMILES Augmentation ===")
# 4.1. Augment the training set with smiles
NUM_ADDITIONAL_RANDOM_SMILES = 4
print(f"4.1. Augmenting training set which has {len(train_df)} unique molecules...")
augmented_train_rows_list = []
for _, row in train_df.iterrows():
    base_smiles = row[SMILES_COL_NAME]
    # Get all target values for the current row
    target_values_dict = row[TARGET_COL_NAMES].to_dict()

    smiles_variants = generate_augmented_smiles(
        base_smiles,
        NUM_ADDITIONAL_RANDOM_SMILES,
        include_base_smiles=True
    )
    for smi_variant in smiles_variants:
        # Create a new row for the augmented data
        augmented_row = {'smiles': smi_variant}
        augmented_row.update(target_values_dict) # Add all target coefficients
        augmented_train_rows_list.append(augmented_row)

# Convert augmented training data to DataFrame
df_train_augmented_to_save = pd.DataFrame(augmented_train_rows_list)
# df_train_augmented_to_save will have 'smiles' and all TARGET_COL_NAMES columns
print(f"Generated {len(df_train_augmented_to_save)} augmented training samples (includes originals).")

# Prepare non-augmented train, validation, and test sets for saving
# Select SMILES and all target columns, then rename SMILES column to 'smiles'
columns_to_save = [SMILES_COL_NAME] + TARGET_COL_NAMES

df_train_no_augment_to_save = train_df[columns_to_save].copy()
df_train_no_augment_to_save.rename(columns={SMILES_COL_NAME: 'smiles'}, inplace=True)

df_valid_to_save = valid_df[columns_to_save].copy()
df_valid_to_save.rename(columns={SMILES_COL_NAME: 'smiles'}, inplace=True)

df_test_to_save = test_df[columns_to_save].copy()
df_test_to_save.rename(columns={SMILES_COL_NAME: 'smiles'}, inplace=True)


print("\n=== STEP 5: Save Datasets ===")
# 5.1. Save the datasets
# Files will be saved in the OUTPUT_DATA_ROOT directory.
train_augmented_path = os.path.join(OUTPUT_DATA_ROOT, "train_augmented.csv")
train_no_augment_path = os.path.join(OUTPUT_DATA_ROOT, "train.csv")
valid_path = os.path.join(OUTPUT_DATA_ROOT, "valid.csv")
test_path = os.path.join(OUTPUT_DATA_ROOT, "test.csv")

# Save to CSV, excluding the DataFrame index
df_train_augmented_to_save.to_csv(train_augmented_path, index=False)
print(f"5.1. Saved augmented training data to: {train_augmented_path}")

df_train_no_augment_to_save.to_csv(train_no_augment_path, index=False)
print(f"5.2. Saved non-augmented training data to: {train_no_augment_path}")

df_valid_to_save.to_csv(valid_path, index=False)
print(f"5.3. Saved validation data to: {valid_path}")

df_test_to_save.to_csv(test_path, index=False)
print(f"5.4. Saved test data to: {test_path}")

print(f"\n=== PROCESS COMPLETE ===")
print(f"NASA polynomial conversion and scaffold-based splitting process complete.")
print(f"All files are saved in: {OUTPUT_DATA_ROOT}")
print("Example of columns in saved train_augmented.csv:")
print(df_train_augmented_to_save.head())