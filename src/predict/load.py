import os
import sys
import torch
import shutil
import joblib
import argparse
from src.smi_ted.smi_ted_light.load import load_smi_ted

def load_nn_model_and_scaler(checkpoint_path, property_name_for_scaler, device,
                             default_smi_ted_version='v1', default_n_output=1):
    """
    Loads a SMI-TED NN model from a .pt checkpoint and its corresponding scaler(s).
    Can load a single "group" scaler or multiple "individual" scalers for multi-output models.

    Args:
        checkpoint_path (str): Full path to the model checkpoint .pt file.
        property_name_for_scaler (str): Generic name for the property (e.g., 'Tc', 'nasa_polynomials').
                                      Used as a hint for group scaler filenames.
        device (str): 'cuda' or 'cpu'.
        default_smi_ted_version (str): Default SMI-TED version if not in hparams.
        default_n_output (int): Default number of outputs if not in hparams.

    Returns:
        tuple: (model, scaler_or_scaler_list, hparams) or (None, None, None) on model loading failure.
               Scaler can be a single scaler object, a list of scaler objects, or None.
    """

    checkpoints_folder = checkpoint_path 
    checkpoint_file = os.path.join(checkpoint_path, "model.pt")

    if not os.path.exists(checkpoints_folder):
        print(f"Error: Checkpoint file not found: {checkpoints_folder}")
        return None, None, None

    # Loading checkpoint
    print(f"Loading checkpoint from: {checkpoint_file} for property related to '{property_name_for_scaler}'")
    try:
        checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)
    except Exception as e:
        print(f"Error loading checkpoint file {checkpoint_file}: {e}")
        return None, None, None

    # HParams for scaling
    hparams = argparse.Namespace(**checkpoint.get('hparams', {}))
    smi_ted_version = getattr(hparams, 'smi_ted_version', default_smi_ted_version)
    actual_n_output = getattr(hparams, 'n_output', default_n_output) # Use n_output from hparams primarily
    scale_targets = getattr(hparams, 'scale_targets', True) # Assume scaling by default if not specified
    dataset_name_from_ckpt = getattr(hparams, 'dataset_name', "dataset")
    seed_from_ckpt = getattr(hparams, 'start_seed', 0)
    
    hparams_measure_name_val = getattr(hparams, 'measure_name', None)
    if isinstance(hparams_measure_name_val, str):
        hparams_measure_names_list = [hparams_measure_name_val]
    elif isinstance(hparams_measure_name_val, list):
        hparams_measure_names_list = hparams_measure_name_val
    else:
        hparams_measure_names_list = None


    print(f"  Model hparams: SMI-TED Version: {smi_ted_version}, N_Output (effective): {actual_n_output}, Scale Targets: {scale_targets}")
    print(f"                   Dataset Name (from ckpt): {dataset_name_from_ckpt}, Seed (from ckpt): {seed_from_ckpt}")
    if hparams_measure_names_list:
        print(f"                   Measure Names (from hparams): {hparams_measure_names_list}")
    else:
        print(f"                   Measure Names (from hparams): Not specified")

    # Tokenizer
    vocab_path_in_checkpoints_folder = os.path.join(checkpoint_path, 'bert_vocab_curated.txt')
    assert os.path.exists(vocab_path_in_checkpoints_folder)
    model_inf = None

    # Loading model
    try:
        model_inf = load_smi_ted(
            folder=checkpoint_path,
            ckpt_filename="model.pt",
            n_output=actual_n_output, # Use actual_n_output derived from hparams
            eval=True
        )
    except Exception as e:
        print(f"Error loading SMI-TED model {checkpoint_path}: {e}")
        print("  This might be due to an incorrect smi_ted_version, missing vocab file, or n_output mismatch.")
        return None, None, hparams
    model_inf.to(device)
    model_inf.eval()
    print(f"  Model {os.path.basename(checkpoint_path)} loaded successfully to {device}.")

    loaded_scaler_obj = None # This will hold a single scaler, a list of scalers, or None

    # Scaling HParams
    if scale_targets:
        print(f"  Attempting to load scaler(s) for '{property_name_for_scaler}' (actual_n_output={actual_n_output}).")
        print(f"  Expected target names from hparams: {hparams_measure_names_list}")

        if not hparams_measure_names_list:
            print(f"  Critical Error: 'scale_targets' is True, but 'measure_name' is missing in hparams. Cannot determine scaler names.")
        elif len(hparams_measure_names_list) != actual_n_output:
            print(f"  Critical Error: Mismatch between number of 'measure_name' entries in hparams ({len(hparams_measure_names_list)}) and model's n_output ({actual_n_output}).")
        else:
            scalers_for_outputs = []
            all_scalers_loaded_successfully = True
            for i, target_name in enumerate(hparams_measure_names_list):
                scaler_filename = f"{dataset_name_from_ckpt}_{target_name}_scaler_seed{seed_from_ckpt}.joblib"
                scaler_path = os.path.join(checkpoints_folder, scaler_filename)
                print(f"    Searching for scaler for output '{target_name}': {scaler_path}")

                current_scaler = None
                if os.path.exists(scaler_path):
                    try:
                        current_scaler = joblib.load(scaler_path)
                        print(f"      Successfully loaded scaler for '{target_name}'.")
                        scalers_for_outputs.append(current_scaler)
                    except Exception as e:
                        print(f"      Error loading scaler file {scaler_path}: {e}")
                        all_scalers_loaded_successfully = False
                        scalers_for_outputs.append(None) 
                        break 
                else:
                    print(f"      Error: Scaler file not found: {scaler_path}")
                    all_scalers_loaded_successfully = False
                    scalers_for_outputs.append(None)
                    break # Stop if one is missing

            if all_scalers_loaded_successfully:
                if actual_n_output == 1:
                    loaded_scaler_obj = scalers_for_outputs[0] # Return single scaler object
                    print(f"  Successfully loaded single scaler for '{hparams_measure_names_list[0]}'.")
                else:
                    loaded_scaler_obj = scalers_for_outputs # Return list of scalers
                    print(f"  Successfully loaded all {actual_n_output} individual scalers.")
            else:
                print(f"  Error: Failed to load one or more required scalers. Predictions might be incorrect if they proceed.")

        if loaded_scaler_obj is None and hparams_measure_names_list and len(hparams_measure_names_list) == actual_n_output : # Check added to only print this if loading was attempted based on valid hparams counts
            print(f"  Warning: Scaler(s) could not be loaded for '{property_name_for_scaler}'. Predictions will be on model's working scale.")

    else: # if not scale_targets
        print(f"  Scaling not indicated for '{property_name_for_scaler}' (scale_targets is False). No scaler will be loaded.")

    return model_inf, loaded_scaler_obj, hparams

