# Deep learning
import torch
import torch.nn as nn
from torch import optim
from trainers import TrainerRegressor
from utils import RMSELoss, get_optim_groups
from smi_ted_light.load import load_smi_ted

# Data
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# Standard library
import args
import os

import time
import hashlib


def main(config):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if config.augment: # This 'augment' attribute comes from your args parser
        train_data_filename = "train_augmented.csv"
        print(f"INFO: Loading AUGMENTED training data from: {config.data_root}/{train_data_filename}")
    else:
        train_data_filename = "train.csv"
        print(f"INFO: Loading NON-AUGMENTED training data from: {config.data_root}/{train_data_filename}")

    # load dataset
    df_train_orig = pd.read_csv(f"{config.data_root}/{train_data_filename}")
    
    if config.skip_validation:
        # Skip validation mode: combine all available datasets for training
        dataframes_to_concat = [df_train_orig]
        
        try:
            df_valid_orig = pd.read_csv(f"{config.data_root}/valid.csv")
            dataframes_to_concat.append(df_valid_orig)
            print("INFO: Loaded validation data for combined training")
        except FileNotFoundError:
            print("INFO: No validation file found, proceeding without it")
        
        try:
            df_test_orig = pd.read_csv(f"{config.data_root}/test.csv")
            dataframes_to_concat.append(df_test_orig)
            print("INFO: Loaded test data for combined training")
        except FileNotFoundError:
            print("INFO: No test file found, proceeding without it")
        
        print(f"INFO: Combining {len(dataframes_to_concat)} dataset(s) for final training.")
        df_all_data = pd.concat(dataframes_to_concat, ignore_index=True)
        
        df_train = df_all_data.copy()
        # Create empty dataframes with proper column structure for validation and test
        # This will be set up after scaling processing
        df_valid_orig = None
        df_test_orig = None
    else:
        # Normal mode: use separate train/valid/test splits
        df_valid_orig = pd.read_csv(f"{config.data_root}/valid.csv")
        df_test_orig  = pd.read_csv(f"{config.data_root}/test.csv")
        
        df_train = df_train_orig.copy()
        df_valid = df_valid_orig.copy()
        df_test = df_test_orig.copy()
    
    if config.start_seed is None:
        timestamp = int(time.time())
        seed_hash = int(hashlib.sha256(str(timestamp).encode('utf-8')).hexdigest(), 16) % (2**32 - 1)
        config.start_seed = seed_hash
        print(f"No start_seed provided, using hashed timestamp as seed: {config.start_seed}")
    else:
        print(f"Using provided start_seed: {config.start_seed}")
    # init trainer
    
    target_scalers = {} # Will only be populated if scaling is True
    # current_target_cols_for_dataset will be either original or scaled names
    current_target_cols_for_dataset = list(config.measure_name) # Start with original names
    
    checkpoints_folder = config.checkpoints_folder

    if config.scale_targets:
        print("INFO: Applying StandardScaler to target variables.")
        scaled_target_column_names_temp = []
        if not os.path.exists(checkpoints_folder):
            os.makedirs(checkpoints_folder)

        for target_col_name in config.measure_name: # These are the original names
            scaler = StandardScaler()
            scaled_col_name = f"{target_col_name}_scaled"

            df_train[scaled_col_name] = scaler.fit_transform(df_train[[target_col_name]])
            if not config.skip_validation:
                df_valid[scaled_col_name] = scaler.transform(df_valid[[target_col_name]])
                df_test[scaled_col_name] = scaler.transform(df_test[[target_col_name]])

            target_scalers[target_col_name] = scaler # Keyed by original name
            scaled_target_column_names_temp.append(scaled_col_name)

            scaler_filename = os.path.join(checkpoints_folder, f"{config.dataset_name}_{target_col_name}_scaler_seed{config.start_seed}.joblib")
            joblib.dump(scaler, scaler_filename)
            print(f"  Std Dev (scaler.scale_): {scaler.scale_}")
            print(f"  Mean (scaler.mean_): {scaler.mean_}")
            print(f"Fitted scaler for {target_col_name} and saved to {scaler_filename}")

        current_target_cols_for_dataset = scaled_target_column_names_temp # Switch to using scaled names for dataset
    else:
        print("INFO: Target variables will not be scaled.")
    
    # Create empty validation and test dataframes if in skip_validation mode
    if config.skip_validation:
        print(f"Initializing empty df_valid and df_test with columns from processed df_train: {list(df_train.columns)}")
        df_valid = pd.DataFrame(columns=df_train.columns)
        df_test = pd.DataFrame(columns=df_train.columns)
        
    # Optional but recommended: Add a check for consistency
    if isinstance(config.measure_name, list) and len(config.measure_name) != config.n_output:
        raise ValueError(f"Mismatch: Number of measure_names ({len(config.measure_name)}) "
                        f"does not match --n_output ({config.n_output}). Please ensure they are consistent.")
    elif not isinstance(config.measure_name, list) and config.n_output != 1: # handles if measure_name is single string
        if config.measure_name is not None and len([config.measure_name]) != config.n_output: # check for single non-list measure_name
            raise ValueError(f"Mismatch: Number of measure_names (1) "
                        f"does not match --n_output ({config.n_output}). Please ensure they are consistent.")


    model = load_smi_ted(folder=config.model_path, ckpt_filename=config.ckpt_filename, n_output=config.n_output, eval=False)
    model.net.apply(model._init_weights)
    print(model.net)

    lr = config.lr_start*config.lr_multiplier
    optim_groups = get_optim_groups(model, keep_decoder=bool(config.train_decoder))
    if config.loss_fn == 'rmse':
        loss_function = RMSELoss()
    elif config.loss_fn == 'mae':
        loss_function = nn.L1Loss()

    trainer = TrainerRegressor(
        raw_data=(df_train, df_valid, df_test), # df_train etc. now have scaled columns if scaling was on
        dataset_name=config.dataset_name,
        target=current_target_cols_for_dataset,  # Pass the correct list of column names
        batch_size=config.n_batch,
        hparams=config,
        target_metric=config.target_metric,
        seed=config.start_seed,
        smi_ted_version=config.smi_ted_version,
        checkpoints_folder=checkpoints_folder,
        restart_filename=config.restart_filename,
        device=device,
        save_every_epoch=bool(config.save_every_epoch),
        save_ckpt=bool(config.save_ckpt),
        target_scalers=target_scalers if config.scale_targets else None, # Pass scalers dict (or None)
        original_target_names=config.measure_name, # Always pass original names for reference
        early_stopping_patience=config.early_stopping_patience,
        early_stopping_metric=config.target_metric,
        early_stopping_delta=config.early_stopping_delta,
        skip_validation=config.skip_validation,
    )
    trainer.compile(
        model=model,
        optimizer=optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.99)),
        loss_fn=loss_function
    )
    trainer.fit(max_epochs=config.max_epochs)
    
    # Only perform evaluation if not skipping validation
    if not config.skip_validation:
        trainer.evaluate(
            df_test_orig=df_test_orig if config.scale_targets else None, # Only needed if unscaling for comparison
            targets_were_scaled=config.scale_targets # Pass flag to evaluate
        )


if __name__ == '__main__':
    parser = args.get_parser()
    config = parser.parse_args()
    main(config)