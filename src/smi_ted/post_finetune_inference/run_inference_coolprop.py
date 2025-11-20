import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import joblib
import os
import argparse
from tqdm import tqdm
from sklearn.metrics import mean_absolute_error, r2_score
from scipy import stats # For Spearman correlation
import shutil
from sklearn.metrics import mean_squared_error
import time

# --- Add parent directory to sys.path to find utils.py ---
import sys

current_script_path = os.path.abspath(__file__)
current_script_dir = os.path.dirname(current_script_path)
parent_dir = os.path.dirname(current_script_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
    
utils_dir = os.path.join(parent_dir, 'utils')
if utils_dir not in sys.path:
    sys.path.insert(0, utils_dir)

# --- Import utilities from utils.py ---
from dataset_utils.utils_cleanup_augment_dataset import is_single_elemental_atom

# --- Adapted CoolProp Evaluation Function ---
def test_on_coolprop_smi_ted(models_data, target_properties, device, output_csv_path="coolprop_predictions_by_error.csv", sort_by_error_of_property='Pc', input_csv_file="coolprop_thermo_data.csv"):
    """
    Evaluates trained SMI-TED model(s) against data from a CSV file and saves results.
    Each property is evaluated independently based on available true data.
    """
    print(f"\n--- SMI-TED Model Evaluation on Data from {input_csv_file} ---")
    start_time = time.perf_counter()

    if not os.path.exists(input_csv_file):
        print(f"Error: Input CSV file not found: {input_csv_file}")
        raise FileNotFoundError(f"Required data file {input_csv_file} not found.")

    try:
        thermo_df = pd.read_csv(input_csv_file)
        print(f"Successfully loaded data from {input_csv_file}, found {len(thermo_df)} entries.")
    except Exception as e:
        print(f"Error reading CSV file {input_csv_file}: {e}")
        raise

    csv_column_map = {'Tc': 'Tc', 'Pc': 'Pc', 'omega': 'omega'}
    for prop in target_properties:
        if prop not in csv_column_map:
            if prop in thermo_df.columns:
                csv_column_map[prop] = prop
                print(f"Info: Using direct column name '{prop}' for target property '{prop}' as it was not in csv_column_map but exists in CSV.")
            else:
                raise ValueError(f"Missing CSV column mapping for target property: {prop}. Please update 'csv_column_map' or ensure column '{prop}' exists in the CSV.")

    all_true_values = {t: [] for t in target_properties}
    all_pred_values = {t: [] for t in target_properties}
    processed_fluids_contributing_data = 0
    processed_fluids_total_attempted = 0
    results_for_csv = []

    for index, row in tqdm(thermo_df.iterrows(), desc="Processing Fluids from CSV", total=thermo_df.shape[0]):
        processed_fluids_total_attempted += 1
        
        try:
            fluid_name = row['FluidName']
            smiles = row.get('SMILES')

            if not smiles or pd.isna(smiles):
                # print(f"Skipping {fluid_name} (Row {index}): No SMILES found in CSV row.")
                continue
            
            if is_single_elemental_atom(smiles):
                print(f"Skipping {fluid_name} (SMILES: {smiles}): SMILES represents a single elemental atom or is excluded.")
                continue
            
            current_fluid_csv_data = {'SMILES': smiles, 'FluidName': fluid_name}
            fluid_contributed_at_least_one_valid_pair = False

            for tc_name in target_properties: # e.g., 'Pc', then 'Tc', then 'omega'
                current_true_val = np.nan
                current_pred_val = np.nan
                
                # 1. Get TRUE value for the current tc_name from CSV
                csv_col_for_prop = csv_column_map.get(tc_name)
                if csv_col_for_prop and csv_col_for_prop in row:
                    try:
                        val_from_csv = row[csv_col_for_prop]
                        if pd.notna(val_from_csv): # Check for pandas NaN first
                            val_float = float(val_from_csv) # Try to convert to float
                            if np.isfinite(val_float):    # Check if it's a finite number
                                current_true_val = val_float
                            # else: print(f"Debug: Fluid {fluid_name}, Prop {tc_name}, Value {val_from_csv} is non-finite.")
                        # else: print(f"Debug: Fluid {fluid_name}, Prop {tc_name}, Value is NaN in CSV.")
                    except ValueError:
                        # print(f"Debug: Fluid {fluid_name}, Prop {tc_name}, Value '{row[csv_col_for_prop]}' could not be converted to float.")
                        pass # current_true_val remains np.nan
                    except TypeError: # Handles cases like float(None)
                        pass # current_true_val remains np.nan

                current_fluid_csv_data[f'True_{tc_name}'] = current_true_val

                # 2. Predict with the model if a model for tc_name exists
                if tc_name in models_data:
                    current_model_data = models_data[tc_name]
                    current_model = current_model_data['model']
                    current_scaler = current_model_data['scaler']
                    current_scale_flag = current_model_data['scale_flag']
                    current_model.eval()

                    with torch.no_grad():
                        try:
                            smiles_embeddings = current_model.extract_embeddings(smiles)
                            smiles_embeddings = smiles_embeddings.to(device)
                            pred_output = current_model.net(smiles_embeddings)
                            pred_scaled_np = pred_output.cpu().numpy() # Renamed to avoid conflict

                            temp_pred_val = np.nan # Initialize temp_pred_val

                            if pred_scaled_np.ndim == 0: pred_scaled_np = pred_scaled_np.reshape(1, 1)
                            elif pred_scaled_np.ndim == 1: pred_scaled_np = pred_scaled_np.reshape(1, -1)
                            
                            if pred_scaled_np.shape[0] > 0 and pred_scaled_np.shape[1] > 0 :
                                if pred_scaled_np.shape[1] != 1:
                                    # Assuming first column is the target if multi-output somehow happens
                                    pred_value_to_use = pred_scaled_np[0, 0]
                                else:
                                    pred_value_to_use = pred_scaled_np[0,0]

                                if current_scale_flag:
                                    if current_scaler and hasattr(current_scaler, 'inverse_transform'):
                                        # Reshape for scaler: scaler expects 2D array
                                        pred_reshaped = np.array([[pred_value_to_use]]) 
                                        if pred_reshaped.shape[1] == getattr(current_scaler, 'n_features_in_', 1):
                                            pred_original_scale = current_scaler.inverse_transform(pred_reshaped)
                                            temp_pred_val = pred_original_scale[0, 0]
                                        # else: print(f"Debug: Scaler feature mismatch for {tc_name}, {fluid_name}")
                                    else: # Scaler missing or invalid but flag was true
                                        temp_pred_val = pred_value_to_use # Use scaled value
                                        # print(f"Debug: Scaler issue for {tc_name}, {fluid_name}, using scaled value.")
                                else: # Not scaled
                                    temp_pred_val = pred_value_to_use
                            # else: print(f"Debug: Bad pred_scaled_np shape for {tc_name}, {fluid_name}")
                            
                            if np.isfinite(temp_pred_val): # Ensure prediction is finite
                                current_pred_val = temp_pred_val

                        except Exception as model_pred_e:
                            # print(f"Error predicting with model for {tc_name} on {fluid_name} (SMILES: {smiles}): {model_pred_e}")
                            pass # current_pred_val remains np.nan
                # else: print(f"Debug: No model for {tc_name}")
                
                current_fluid_csv_data[f'Pred_{tc_name}'] = current_pred_val

                # 3. Aggregate for metrics if BOTH true and pred are valid for THIS property
                if pd.notna(current_true_val) and np.isfinite(current_true_val) and \
                   pd.notna(current_pred_val) and np.isfinite(current_pred_val):
                    all_true_values[tc_name].append(current_true_val)
                    all_pred_values[tc_name].append(current_pred_val)
                    current_fluid_csv_data[f'AbsError_{tc_name}'] = abs(current_true_val - current_pred_val)
                    fluid_contributed_at_least_one_valid_pair = True
                else:
                    current_fluid_csv_data[f'AbsError_{tc_name}'] = np.nan
            
            # After processing all properties for this fluid
            if fluid_contributed_at_least_one_valid_pair:
                processed_fluids_contributing_data += 1
                results_for_csv.append(current_fluid_csv_data)
            # else:
                # Optionally, if you want to include rows in CSV even if no valid pairs were found
                # but SMILES was valid:
                # results_for_csv.append(current_fluid_csv_data) 
                # print(f"Debug: Fluid {fluid_name} did not contribute any valid pair.")


        except KeyboardInterrupt:
            print("\nInterrupted by user during fluid processing.")
            raise
        except Exception as e:
            # import traceback
            # print(f"Warning: Skipping fluid entry (Index: {index}, Name: {row.get('FluidName', 'N/A')}) due to unexpected error: {e}\n{traceback.format_exc()}")
            print(f"Warning: Major error processing fluid entry (Index: {index}, Name: {row.get('FluidName', 'N/A')}): {e}")
            continue
    
    print(f"\nFinished processing {processed_fluids_total_attempted} fluids from {input_csv_file}.")
    print(f"Aggregated data for metrics from {processed_fluids_contributing_data} fluids (fluids with at least one valid true/pred pair).")

    # --- Aggregate Metrics Calculation (logic remains the same) ---
    print(f"--- Evaluation Metrics (SMI-TED Model vs {input_csv_file}) ---")
    epsilon = 1e-9 # for NRMSE calculation
    for tc_name_metric in target_properties: # Use a different variable name to avoid conflict
        y_true = np.array(all_true_values[tc_name_metric])
        y_pred = np.array(all_pred_values[tc_name_metric])
        n_valid_pairs = len(y_true)
        print(f"\nTarget: {tc_name_metric} ({n_valid_pairs} valid comparison pairs)") # Changed tc to tc_name_metric
        if n_valid_pairs > 1:
            # ... (rest of metrics calculation: R2, MAE, RMSE, NRMSE - unchanged) ...
            try:
                r2 = r2_score(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                mse = mean_squared_error(y_true, y_pred)
                rmse = np.sqrt(mse)
                mean_y_true = np.mean(y_true)
                if abs(mean_y_true) > epsilon: nrmse = rmse / mean_y_true
                elif rmse < epsilon: nrmse = 0.0 
                else: nrmse = np.nan
                print(f"  R²    : {r2:.4f}")
                print(f"  MAE   : {mae:.4f}")
                print(f"  RMSE  : {rmse:.4f}")
                print(f"  NRMSE : {nrmse:.4f}" if pd.notna(nrmse) else "  NRMSE : NaN (Mean near zero or RMSE high)")
            except Exception as metric_e:
                print(f"  Error calculating metrics for {tc_name_metric}: {metric_e}")
        elif n_valid_pairs == 1:
            print("  Cannot calculate R²/RMSE/NRMSE (only 1 valid pair).")
            try:
                mae = mean_absolute_error(y_true, y_pred)
                print(f"  MAE   : {mae:.4f}")
            except Exception as metric_e:
                print(f"  Error calculating MAE for {tc_name_metric}: {metric_e}")
        else:
            print("  No valid comparison pairs found for this property.")


    # --- Save to CSV (logic remains mostly the same) ---
    if results_for_csv:
        results_df = pd.DataFrame(results_for_csv)
        sort_column_name = f'AbsError_{sort_by_error_of_property}' # Renamed variable
        
        if sort_column_name not in results_df.columns or results_df[sort_column_name].isnull().all():
            print(f"Warning: Sort column '{sort_column_name}' not found or all NaN. Attempting fallback.")
            fallback_sorted = False
            for prop_iter in target_properties:
                fallback_col = f'AbsError_{prop_iter}'
                if fallback_col in results_df.columns and not results_df[fallback_col].isnull().all():
                    sort_column_name = fallback_col
                    print(f"Falling back to sort by: {sort_column_name}")
                    fallback_sorted = True
                    break
            if not fallback_sorted:
                print("No suitable column found for sorting. Saving unsorted.")
                sort_column_name = None 

        if sort_column_name and sort_column_name in results_df.columns: # Ensure sort column exists
            print(f"Sorting results by {sort_column_name} in descending order.")
            # Handle cases where the sort column might be all NaNs after filtering
            if results_df[sort_column_name].notna().any():
                 results_df_sorted = results_df.sort_values(by=sort_column_name, ascending=False, na_position='last')
            else:
                print(f"Sort column {sort_column_name} contains all NaNs. Saving unsorted.")
                results_df_sorted = results_df
        else:
            results_df_sorted = results_df
        
        cols_ordered = ['SMILES', 'FluidName'] # Renamed variable
        for prop_iter in target_properties: 
            if f'True_{prop_iter}' in results_df_sorted.columns:
                 cols_ordered.extend([f'True_{prop_iter}', f'Pred_{prop_iter}', f'AbsError_{prop_iter}'])
        
        cols_ordered = [c for c in cols_ordered if c in results_df_sorted.columns] # Ensure all columns exist
        results_df_sorted = results_df_sorted[cols_ordered]

        try:
            results_df_sorted.to_csv(output_csv_path, index=False, float_format='%.5g')
            print(f"\nDetailed results saved to {output_csv_path}")
        except Exception as e:
            print(f"\nError saving CSV to {output_csv_path}: {e}")
    else:
        print("\nNo data to save to CSV (no fluids contributed valid pairs).")

    total_time = time.perf_counter() - start_time
    print(f"\nSMI-TED CSV data evaluation finished in {total_time:.2f} seconds.")

def predict_multiple_models(args):
    print("--- Starting Multi-Model Prediction Script ---")
    # print(f"Arguments: {args}") # Can be verbose

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    global TARGET_PROPERTIES
    TARGET_PROPERTIES = ['Pc', 'Tc', 'omega'] 
    
    model_checkpoint_paths = {
        'Pc': args.checkpoint_path_pc,
        'Tc': args.checkpoint_path_tc,
        'omega': args.checkpoint_path_omega,
    }

    active_properties_checkpoints = { # Use this to preserve order if needed, or just iterate keys
        prop: path for prop, path in model_checkpoint_paths.items() if path is not None
    }
    
    # Filter target properties to only those with provided checkpoints
    target_properties_to_run = [p for p in TARGET_PROPERTIES if p in active_properties_checkpoints]


    if not target_properties_to_run: # Changed from active_properties
        raise ValueError("No model checkpoints provided for Pc, Tc, or omega. Please specify at least one checkpoint path.")

    print(f"Attempting to load models for: {target_properties_to_run}")

    models_data = {}

    for prop_name in target_properties_to_run: # Iterate in defined order
        checkpoint_path = active_properties_checkpoints[prop_name]
        print(f"\n--- Loading model and scaler for: {prop_name} ---")
        print(f"Checkpoint path: {checkpoint_path}")

        if not os.path.exists(checkpoint_path):
            print(f"Warning: Checkpoint file not found for {prop_name}: {checkpoint_path}. Skipping this model.")
            continue # Skip this property
        
        try:
            checkpoint = torch.load(checkpoint_path, map_location=torch.device(device), weights_only=False)
        except Exception as e:
            print(f"Error loading checkpoint file {checkpoint_path} for {prop_name}: {e}. Skipping this model.")
            continue

        hparams_dict = checkpoint.get('hparams', {})
        if isinstance(hparams_dict, argparse.Namespace): # If hparams is already a Namespace
            hparams = hparams_dict
        else:
            hparams = argparse.Namespace(**hparams_dict) # Convert dict to Namespace

        # Determine model parameters
        smi_ted_version = getattr(hparams, 'smi_ted_version', args.smi_ted_version_default)
        n_output_from_ckpt = getattr(hparams, 'n_output', 1)
        if n_output_from_ckpt != 1:
            print(f"  Warning: Checkpoint for {prop_name} reports n_output={n_output_from_ckpt}. Overriding to 1 for single property prediction.")
        n_output = 1 # Hardcode for single property prediction model
        
        ckpt_measure_name_raw = getattr(hparams, 'measure_name', prop_name)
        ckpt_measure_name = ckpt_measure_name_raw[0] if isinstance(ckpt_measure_name_raw, list) and ckpt_measure_name_raw else \
                            ckpt_measure_name_raw if isinstance(ckpt_measure_name_raw, str) else prop_name
        
        if ckpt_measure_name.lower() != prop_name.lower():
            print(f"  Info: Checkpoint for {prop_name} has hparams.measure_name='{ckpt_measure_name}'. Using '{prop_name}' as target key.")

        scale_target_flag = getattr(hparams, 'scale_targets', args.scale_targets)
        dataset_name_from_ckpt = getattr(hparams, 'dataset_name', "dataset") 
        seed_from_ckpt = getattr(hparams, 'start_seed', getattr(hparams,'seed',0)) # Look for start_seed or seed

        if not smi_ted_version:
            print(f"Warning: SMI-TED version for {prop_name} could not be determined (hparams: {hparams_dict.get('smi_ted_version')}, default: {args.smi_ted_version_default}). Skipping this model.")
            continue

        print(f"  Model effective hparams for {prop_name}: SMI-TED Version: {smi_ted_version}, N_Output: {n_output}, Scale Target: {scale_target_flag}")

        checkpoints_folder = os.path.dirname(checkpoint_path)
        
        load_smi_ted = None
        if smi_ted_version == 'v1':
            try:
                from smi_ted_light.load import load_smi_ted
            except ImportError:
                print(f"Error: Could not import 'load_smi_ted' from 'smi_ted_light'. Make sure the package is installed. Skipping {prop_name}.")
                continue
        else:
            print(f"Unsupported smi_ted_version: {smi_ted_version} for {prop_name}. Skipping.")
            continue
        
        vocab_file = 'bert_vocab_curated.txt'
        vocab_path_in_checkpoints_folder = os.path.join(checkpoints_folder, vocab_file)
        if not os.path.exists(vocab_path_in_checkpoints_folder):
            try:
                smi_ted_package_path = os.path.dirname(load_smi_ted.__code__.co_filename) # Path to the loaded module
                source_vocab_path = os.path.join(smi_ted_package_path, vocab_file)
                if os.path.exists(source_vocab_path):
                    shutil.copy(source_vocab_path, checkpoints_folder)
                    print(f"  Copied {vocab_file} to {checkpoints_folder} for {prop_name} model")
                else:
                    print(f"  Warning: Source vocab file {source_vocab_path} not found. Model loading for {prop_name} might fail.")
            except Exception as e:
                print(f"  Warning: Could not copy vocab file for {prop_name}: {e}.")

        try:
            model_inf = load_smi_ted(
                folder=checkpoints_folder,
                ckpt_filename=os.path.basename(checkpoint_path),
                n_output=n_output,
                eval=True # Explicitly set eval_mode=True if available, or ensure .eval() is called
            )
            model_inf.to(device)
            model_inf.eval() # Ensure it's in eval mode
            print(f"  Model for {prop_name} loaded successfully.")
        except Exception as e:
            # import traceback
            # print(f"Error loading model for {prop_name}: {e}\n{traceback.format_exc()}. Skipping this model.")
            print(f"Error loading model for {prop_name}: {e}. Skipping this model.")
            continue

        target_scaler = None
        if scale_target_flag:
            scaler_filename_base = f"{dataset_name_from_ckpt}_TARGET_scaler_seed{seed_from_ckpt}.joblib"
            scaler_filename = os.path.join(checkpoints_folder, scaler_filename_base)
            if os.path.exists(scaler_filename):
                try:
                    target_scaler = joblib.load(scaler_filename)
                    print(f"  Loaded scaler for {prop_name} from {scaler_filename}")
                except Exception as e:
                    print(f"  Error loading scaler {scaler_filename} for {prop_name}: {e}. Predictions will not be unscaled.")
                    scale_target_flag = False # Cannot unscale if scaler loading failed
            else:
                print(f"  Warning: Scaler file not found: {scaler_filename}. Predictions for {prop_name} will not be unscaled if they were originally scaled.")
                # Decide if this should prevent scaling or just use scaled values.
                # If scale_target_flag was True from hparams, this is a problem.
                # Forcing scale_target_flag to False might be too aggressive if the model outputs raw values.
                # Let's assume if scaler is not found, we cannot unscale.
                scale_target_flag = False


        models_data[prop_name] = {
            'model': model_inf,
            'scaler': target_scaler,
            'scale_flag': scale_target_flag,
            'smi_ted_version': smi_ted_version
        }

    if not models_data:
        print("No models were successfully loaded. Exiting.")
        return

    final_active_properties_list = list(models_data.keys())
    print(f"\nSuccessfully loaded models for: {final_active_properties_list}")

    if not final_active_properties_list:
        print("No models available for CoolProp evaluation. Exiting.")
        return
    
    test_on_coolprop_smi_ted(
        models_data, 
        final_active_properties_list, 
        device,
        output_csv_path=args.output_csv, 
        sort_by_error_of_property=args.sort_by_mae_prop,
        input_csv_file=args.input_csv
    )
    


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run predictions with multiple trained SMI-TED models for Pc, Tc, and omega.")
    
    parser.add_argument('--checkpoint_path_pc', type=str, default=None,
                        help="Full path to the Pc model checkpoint .pt file.")
    parser.add_argument('--checkpoint_path_tc', type=str, default=None,
                        help="Full path to the Tc model checkpoint .pt file.")
    parser.add_argument('--checkpoint_path_omega', type=str, default=None,
                        help="Full path to the omega model checkpoint .pt file.")
    parser.add_argument('--smi_ted_version_default', type=str, default='v1',)
    
    parser.add_argument('--scale_targets', type=lambda x: (str(x).lower() == 'true'), default=None,
                        help="Whether targets were scaled during training (True/False). If None, inferred from checkpoint.")
    
    parser.add_argument('--input_csv', type=str, default="../../../data/smi_ted_finetune_data/coolprop_thermo_data.csv",
                        help="Path to the input CSV file containing FluidName, SMILES, and true thermo properties (default: coolprop_thermo_data.csv).")
    
    parser.add_argument('--output_csv', type=str, default="coolprop_predictions_by_error.csv",
                        help="Path to save the output CSV file with detailed predictions and errors.")
    parser.add_argument('--sort_by_mae_prop', type=str, default='Tc', choices=['Pc', 'Tc', 'omega'],
                        help="Property ('Pc', 'Tc', or 'omega') whose absolute error will be used to sort the output CSV in descending order.")
    
    
    parsed_args = parser.parse_args()

    if not any([parsed_args.checkpoint_path_pc, parsed_args.checkpoint_path_tc, parsed_args.checkpoint_path_omega]):
        parser.error("At least one model checkpoint path (--checkpoint_path_pc, --checkpoint_path_tc, or --checkpoint_path_omega) must be provided.")

    predict_multiple_models(parsed_args)