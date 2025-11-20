# Deep learning
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from utils import CustomDataset, CustomDatasetMultitask, RMSELoss
from smi_ted_light import load

# Data
import pandas as pd
import numpy as np
import joblib

# Standard library
import random
import os
import shutil
from tqdm import tqdm
import csv
from datetime import datetime

# Machine Learning
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, roc_auc_score, roc_curve, auc, precision_recall_curve
from scipy import stats
from utils import RMSE, sensitivity, specificity


class Trainer:

    def __init__(self, raw_data, dataset_name, target, batch_size, hparams,
                 target_metric='rmse', seed=0, smi_ted_version=None, checkpoints_folder='./checkpoints', restart_filename=None, save_every_epoch=False, save_ckpt=True, device='cpu',
                 target_scalers=None, original_target_names=None,
                 early_stopping_patience=20,
                 early_stopping_delta=0.0,
                 early_stopping_metric='val_loss_ws',
                 skip_validation=False
                 ):
        # data
        self.df_train = raw_data[0]
        self.df_valid = raw_data[1]
        self.df_test = raw_data[2]
        self.dataset_name = dataset_name  # These are the names of columns CustomDataset will use (scaled or original)
        self.target = target
        self.batch_size = batch_size
        self.hparams = hparams
        self._prepare_data() # Uses self.target for CustomDataset

        # config
        self.target_metric = target_metric
        self.seed = seed
        self.smi_ted_version = smi_ted_version
        
        self.checkpoints_folder = checkpoints_folder
        self.restart_filename = restart_filename
        self.start_epoch = 1
        self.save_every_epoch = save_every_epoch
        self.save_ckpt = save_ckpt
        self.device = device
        self.best_vloss_or_metric = float('inf')
        self.last_filename = None
        self._set_seed(seed)
        
        # Store scalers and original names
        self.target_scalers = target_scalers if target_scalers else {} # Ensure it's a dict
        self.original_target_names = original_target_names if original_target_names else self.target
        
        self.metrics_history = []

        # Use original_target_names for a more consistent log filename if available
        base_log_name_part = self.original_target_names[0] if isinstance(self.original_target_names, list) and self.original_target_names else \
                             (self.target[0] if isinstance(self.target, list) else self.target)
        self.metrics_file_path = os.path.join(
            self.checkpoints_folder,
            f"{self.dataset_name}_{base_log_name_part}_metrics_history_seed{self.seed}.csv"
        )
        self.header_written = False
        
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_delta = early_stopping_delta
        self.early_stopping_metric = early_stopping_metric # The key from val_metrics_dict to monitor
        self.epochs_no_improve = 0
        self.early_stop_triggered = False
        self.best_early_stopping_metric_val = float('inf')
        self.skip_validation = skip_validation

    def _prepare_data(self):
        # normalize dataset
        self.df_train = self.df_train.dropna(subset=['smiles'] + self.target)
        self.df_valid = self.df_valid.dropna(subset=['smiles'] + self.target)
        self.df_test = self.df_test.dropna(subset=['smiles'] + self.target)
        
        print(f"Dropping duplicates based on 'smiles' and target columns: {self.target}...")
        
        subset_for_duplicates = ['smiles'] + self.target
        
        self.df_train.drop_duplicates(subset=subset_for_duplicates, keep='first', inplace=True)
        self.df_valid.drop_duplicates(subset=subset_for_duplicates, keep='first', inplace=True)
        self.df_test.drop_duplicates(subset=subset_for_duplicates, keep='first', inplace=True)

        print(f"After duplicate drop: Train={len(self.df_train)}, Valid={len(self.df_valid)}, Test={len(self.df_test)}")
        
        # create dataloader
        self.train_loader = DataLoader(
            CustomDataset(self.df_train, self.target), 
            batch_size=self.batch_size, 
            shuffle=True, 
            pin_memory=True
        )
        self.valid_loader = DataLoader(
            CustomDataset(self.df_valid, self.target), 
            batch_size=self.batch_size, 
            shuffle=False, 
            pin_memory=True
        )
        self.test_loader = DataLoader(
            CustomDataset(self.df_test, self.target), 
            batch_size=self.batch_size, 
            shuffle=False, 
            pin_memory=True
        )

    def compile(self, model, optimizer, loss_fn):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self._print_configuration()
        if self.restart_filename:
            self._load_checkpoint(self.restart_filename)
            print('Checkpoint restored!')

    def fit(self, max_epochs=500):

        for epoch in range(self.start_epoch, max_epochs + 1):
            print(f'\n=====Epoch [{epoch}/{max_epochs}]=====')

            self.model.to(self.device)
            self.model.train()
            train_loss = self._train_one_epoch() # Loss on working scale

            current_epoch_log = {'epoch': epoch, 'train_loss': train_loss}

            if not self.skip_validation:
                self.model.eval()
                # val_metrics_dict contains metrics on working scale, and potentially unscaled ones
                val_preds, val_loss_working_scale, val_metrics_dict = self._validate_one_epoch(self.valid_loader)
                
                print(f"[VALID] Loss (Working Scale): {round(val_loss_working_scale, 4)}")
                for m_key, m_val in val_metrics_dict.items():
                    if m_key not in ['val_loss_scaled', 'val_loss_unscaled']: # Avoid re-printing loss if it's already in dict
                        print(f"[VALID] {m_key.replace('_', ' ').title()}: {round(m_val, 4) if isinstance(m_val, (int, float)) else m_val}")

                current_epoch_log.update(val_metrics_dict) # Add all validation metrics
            else:
                print(f'[TRAINING] Train Loss: {round(train_loss, 4)}')

            self.metrics_history.append(current_epoch_log)

            if not os.path.exists(self.checkpoints_folder):
                os.makedirs(self.checkpoints_folder)
            
            # Dynamic fieldnames for CSV
            if not self.header_written:
                # Ensure all keys from the first logged metric are present
                # Sort for consistent column order
                current_fieldnames = sorted(list(current_epoch_log.keys()))
                with open(self.metrics_file_path, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=current_fieldnames)
                    writer.writeheader()
                    # Write all historical rows if this is the first time writing full header
                    for row_data in self.metrics_history:
                        # Ensure all expected fields are present, fill with None or "" if missing
                        row_to_write = {key: row_data.get(key) for key in current_fieldnames}
                        writer.writerow(row_to_write)
                self.header_written = True
                self.csv_fieldnames = current_fieldnames # Store for subsequent appends
            else:
                with open(self.metrics_file_path, 'a', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=self.csv_fieldnames)
                    row_to_write = {key: current_epoch_log.get(key) for key in self.csv_fieldnames}
                    writer.writerow(row_to_write)
            
            # Checkpoint saving logic
            if not self.skip_validation:
                metric_to_check = val_metrics_dict.get(self.target_metric)
                print(f"Current metric to check: {metric_to_check} for  and best val loss {self.best_vloss_or_metric}")
                improved = False
                if metric_to_check < self.best_vloss_or_metric:
                    self.best_vloss_or_metric = metric_to_check
                    print(f"Improved! Best {self.target_metric} so far: {self.best_vloss_or_metric:.4f}")
                    improved = True
                else :
                    print(f"Metric ({self.target_metric}): {metric_to_check:.4f} did not improve from best {self.target_metric}: {self.best_vloss_or_metric:.4f}.")

                if (improved or self.save_every_epoch) and self.save_ckpt:
                    if (self.last_filename is not None) and (not self.save_every_epoch) and improved: # only remove if improved and not saving every epoch
                        try:
                            os.remove(os.path.join(self.checkpoints_folder, self.last_filename))
                        except FileNotFoundError:
                            print(f"Warning: Could not find previous checkpoint {self.last_filename} to remove.")

                    # Use standard model filename
                    self.last_filename = "model.pt"
                    
                    print(f'Saving checkpoint (metric {self.target_metric}: {round(metric_to_check,4)})...')
                    self._save_checkpoint(epoch, self.last_filename)
                    
                # --- Early Stopping Logic ---
                current_early_stopping_metric_val = val_metrics_dict.get(self.early_stopping_metric)
                if current_early_stopping_metric_val is None:
                    print(f"Warning: early_stopping_metric '{self.early_stopping_metric}' not found in validation metrics. Early stopping disabled for this epoch.")
                else:
                    # Assuming lower is better for the early stopping metric
                    print(f"Early stopping check: current {self.early_stopping_metric} = {current_early_stopping_metric_val:.4f}, best = {self.best_early_stopping_metric_val:.4f}, delta = {self.early_stopping_delta}")
                    if current_early_stopping_metric_val < self.best_early_stopping_metric_val - self.early_stopping_delta:
                        self.best_early_stopping_metric_val = current_early_stopping_metric_val
                        self.epochs_no_improve = 0
                        print(f"Early stopping metric improved to {self.best_early_stopping_metric_val:.4f}. Resetting patience.")
                    else:
                        self.epochs_no_improve += 1
                        print(f"Early stopping metric did not improve. Epochs without improvement: {self.epochs_no_improve}/{self.early_stopping_patience}")

                    if self.epochs_no_improve >= self.early_stopping_patience:
                        self.early_stop_triggered = True
                        print(f"\nEarly stopping triggered after {epoch} epochs due to no improvement in '{self.early_stopping_metric}' for {self.early_stopping_patience} epochs.")
                        break # Exit the training loop
            else:
                # No validation mode: save checkpoints based on different criteria
                if self.save_ckpt:
                    saved_this_epoch = False
                    ckpt_filename_to_save = None 

                    if self.save_every_epoch:
                        ckpt_filename_to_save = f"model_epoch_{epoch}.pt"
                        print(f'Saving checkpoint (epoch {epoch}, train_loss: {round(train_loss,4)})...')
                        saved_this_epoch = True
                    
                    if epoch == max_epochs and not saved_this_epoch: # Save final model if not already saved by save_every_epoch
                        ckpt_filename_to_save = "model.pt"
                        print(f'Saving final model checkpoint (train_loss: {round(train_loss,4)})...')

                    if ckpt_filename_to_save: 
                        self._save_checkpoint(epoch, ckpt_filename_to_save)
                        self.last_filename = ckpt_filename_to_save
            # --- End Early Stopping Logic ---
            
        if self.early_stop_triggered:
            print(f"Training stopped early.")
        else:
            print("Finished training all epochs.")

        
        # Reload best model for final evaluation if not saving every epoch and validation was used
        if not self.skip_validation and not self.save_every_epoch and self.last_filename and self.save_ckpt :
            print(f"Restoring best model from {self.last_filename} for final evaluation.")
            self._load_checkpoint(self.last_filename)

    def evaluate(self, verbose=True, df_test_orig=None, targets_were_scaled=False):
        if verbose:
            print("\n=====Test Evaluation=====")

        # copy vocabulary to checkpoint folder
        if not os.path.exists(os.path.join(self.checkpoints_folder, 'bert_vocab_curated.txt')):
            smi_ted_path = os.path.dirname(load.__file__)
            shutil.copy(os.path.join(smi_ted_path, 'bert_vocab_curated.txt'), self.checkpoints_folder)

        # load model for inference
        model_inf = load.load_smi_ted(
            folder=self.checkpoints_folder,
            ckpt_filename=self.last_filename,
            eval=True,
        ).to(self.device)

        # set model evaluation mode
        model_inf.eval()

        tst_preds_working_scale, tst_loss_working_scale, tst_metrics_working_scale_dict = self._validate_one_epoch(self.test_loader, model_inf)

        if verbose:
            print("\n--- Test Metrics (Working/Scaled) ---")
            for m_key, m_val in tst_metrics_working_scale_dict.items():
                 if m_key not in ['val_loss_scaled', 'val_loss_unscaled']: # Avoid re-printing loss
                    print(f"[TEST_WORKING_SCALE] {m_key.replace('_', ' ').title()}: {round(m_val, 4) if isinstance(m_val, (int, float)) else m_val}")
            print(f"[TEST_WORKING_SCALE] Loss: {round(tst_loss_working_scale, 4)}")

        # --- Unscale predictions and targets for original scale metrics ---
        final_predictions_to_save = tst_preds_working_scale
        final_pred_col_names = self.target # Default to working scale column names

        if targets_were_scaled and self.target_scalers and self.original_target_names:
            print("\n--- Test Metrics (Original Scale) ---")
            tst_preds_unscaled = np.zeros_like(tst_preds_working_scale)
            
            if df_test_orig is None:
                print("Warning: df_test_orig not provided. Cannot compute unscaled metrics against ground truth.")
                # Try to load df_test_orig if path is known (e.g. from hparams) - for standalone eval
                # For now, we'll just unscale predictions.
            else:
                tgts_unscaled_orig = df_test_orig[self.original_target_names].values

            for i, original_col_name in enumerate(self.original_target_names):
                scaler = self.target_scalers.get(original_col_name)
                if scaler:
                    tst_preds_unscaled[:, i] = scaler.inverse_transform(tst_preds_working_scale[:, i].reshape(-1, 1)).ravel()
                    if df_test_orig is not None:
                        mae_unscaled = mean_absolute_error(tgts_unscaled_orig[:, i], tst_preds_unscaled[:, i])
                        r2_unscaled = r2_score(tgts_unscaled_orig[:, i], tst_preds_unscaled[:, i])
                        rmse_unscaled = RMSE(tst_preds_unscaled[:, i], tgts_unscaled_orig[:, i])
                        print(f"[TEST_UNSCALED] {original_col_name} - MAE: {round(mae_unscaled, 4)}, R2: {round(r2_unscaled, 4)}, RMSE: {round(rmse_unscaled, 4)}")
                else:
                    print(f"Warning: No scaler found for {original_col_name}. Using working-scale predictions.")
                    tst_preds_unscaled[:, i] = tst_preds_working_scale[:, i] # Fallback

            if df_test_orig is not None:
                overall_mae_unscaled = mean_absolute_error(tgts_unscaled_orig, tst_preds_unscaled)
                overall_r2_unscaled = r2_score(tgts_unscaled_orig, tst_preds_unscaled, multioutput='uniform_average')
                overall_rmse_unscaled = RMSE(tst_preds_unscaled.ravel(), tgts_unscaled_orig.ravel())
                print(f"[TEST_UNSCALED] Overall - MAE: {round(overall_mae_unscaled, 4)}, R2: {round(overall_r2_unscaled, 4)}, RMSE: {round(overall_rmse_unscaled, 4)}")
            
            final_predictions_to_save = tst_preds_unscaled
            final_pred_col_names = self.original_target_names

        if verbose:
            # Save final predictions (unscaled if possible, otherwise working scale)
            df_preds_to_save = pd.DataFrame(final_predictions_to_save, columns=final_pred_col_names)
            
            # Use original target name for file naming consistency
            base_pred_filename_part = self.original_target_names[0] if isinstance(self.original_target_names, list) and self.original_target_names else \
                                   (self.target[0] if isinstance(self.target, list) else self.target)
            
            suffix = "_unscaled" if (targets_were_scaled and self.target_scalers and self.original_target_names) else ""
            
            pred_filename = f'{self.dataset_name}_{base_pred_filename_part}_predict_test_seed{self.seed}{suffix}.csv'
            
            df_preds_to_save.to_csv(
                os.path.join(self.checkpoints_folder, pred_filename),
                index=False
            )
            print(f"Saved test predictions to {pred_filename}")

    def _train_one_epoch(self):
        raise NotImplementedError

    def _validate_one_epoch(self, data_loader, model=None):
        raise NotImplementedError

    def _print_configuration(self):
        print('----Finetune information----')
        print('Dataset:\t', self.dataset_name)
        print('Target Cols:\t', self.target) # Will show scaled names if scaling is on
        if self.original_target_names and list(self.original_target_names) != list(self.target) : # Avoid duplicate printing
             print('Original Targets:\t', self.original_target_names)
        print('Targets Scaled:\t', bool(self.target_scalers))
        print('Batch size:\t', self.batch_size)
        print('LR:\t\t', self._get_lr())
        print('Device:\t\t', self.device)
        print('Optimizer:\t', self.optimizer.__class__.__name__)
        print('Loss function:\t', self.loss_fn.__class__.__name__)
        print('Seed:\t\t', self.seed)
        print('Train size:\t', self.df_train.shape[0])
        print('Valid size:\t', self.df_valid.shape[0])
        print('Test size:\t', self.df_test.shape[0])

    def _load_checkpoint(self, filename): # filename is just the name, not full path
        ckpt_path = os.path.join(self.checkpoints_folder, filename)
        if not os.path.exists(ckpt_path):
            print(f"Warning: Checkpoint file {ckpt_path} not found. Cannot load.")
            self.restart_filename = None # Prevent trying to load a non-existent file again
            return

        ckpt_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        
        # Ensure model is on CPU before loading state_dict to avoid GPU mismatches if saved on GPU
        self.model.cpu() 
        self.model.load_state_dict(ckpt_dict['MODEL_STATE'])
        self.model.to(self.device) # Move back to configured device

        self.start_epoch = ckpt_dict['EPOCHS_RUN'] + 1
        
        # Restore best_vloss_or_metric
        # Handle both old and new checkpoint formats for best_vloss_or_metric
        if 'finetune_info' in ckpt_dict and 'best_vloss' in ckpt_dict['finetune_info']:
            self.best_vloss_or_metric = ckpt_dict['finetune_info']['best_vloss'] 
        elif 'best_vloss_or_metric' in ckpt_dict:
             self.best_vloss_or_metric = ckpt_dict['best_vloss_or_metric']
        
        # Restore original_target_names if saved in checkpoint (for standalone eval)
        if 'finetune_info' in ckpt_dict and 'original_target_names' in ckpt_dict['finetune_info']:
            if not self.original_target_names: # Only restore if not already set by __init__
                self.original_target_names = ckpt_dict['finetune_info']['original_target_names']
        
        # If scalers need to be reloaded and weren't passed during __init__ (e.g. standalone script)
        # This assumes scalers are saved with a predictable naming convention.
        if not self.target_scalers and self.original_target_names and self.hparams.scale_targets: # Check if scaling was enabled for this run
            print("Attempting to reload target scalers...")
            loaded_scalers_count = 0
            for original_name in self.original_target_names:
                # Construct scaler filename based on convention used in finetune_regression.py
                scaler_path = os.path.join(self.checkpoints_folder, f'{self.dataset_name}_{original_name}_scaler_seed{self.seed}.joblib')
                if os.path.exists(scaler_path):
                    try:
                        self.target_scalers[original_name] = joblib.load(scaler_path)
                        loaded_scalers_count +=1
                    except Exception as e:
                        print(f"Warning: Could not load scaler for {original_name} from {scaler_path}: {e}")
                else:
                    print(f"Warning: Scaler file not found for {original_name} at {scaler_path}")
            if loaded_scalers_count > 0:
                 print(f"Reloaded {loaded_scalers_count} target scalers.")
            elif self.hparams.scale_targets: # If scaling was on but no scalers found
                 print("Warning: Scaling was enabled for this checkpoint, but no scalers were reloaded. Unscaling might not work.")

    def _save_checkpoint(self, current_epoch, filename):
        if not os.path.exists(self.checkpoints_folder):
            os.makedirs(self.checkpoints_folder)

        # copy vocabulary to checkpoint folder alongside model
        if not os.path.exists(os.path.join(self.checkpoints_folder, 'bert_vocab_curated.txt')):
            smi_ted_path = os.path.dirname(load.__file__)
            shutil.copy(os.path.join(smi_ted_path, 'bert_vocab_curated.txt'), self.checkpoints_folder)

        ckpt_dict = {
            'MODEL_STATE': self.model.state_dict(),
            'EPOCHS_RUN': current_epoch,
            'hparams': vars(self.hparams), # Saves the config from the run
            'finetune_info': {
                'dataset': self.dataset_name,
                'target_cols_used': self.target, # Scaled or original names used by CustomDataset
                'original_target_names': self.original_target_names, # Always save original names
                'batch_size': self.batch_size,
                'lr': self._get_lr(),
                'device': self.device,
                'optim': self.optimizer.__class__.__name__,
                'loss_fn': self.loss_fn.__class__.__name__,
                'train_size': self.df_train.shape[0],
                'valid_size': self.df_valid.shape[0],
                'test_size': self.df_test.shape[0],
                # 'best_vloss': self.best_vloss_or_metric, # Replaced by top-level key
            },
            'best_vloss_or_metric': self.best_vloss_or_metric, # Save the tracking metric
            'target_metric_name': self.target_metric, # Name of the metric used for best_vloss_or_metric
            'seed': self.seed,
        }
        torch.save(ckpt_dict, os.path.join(self.checkpoints_folder, filename))

    def _set_seed(self, value):
        random.seed(value)
        torch.manual_seed(value)
        np.random.seed(value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(value)
            torch.cuda.manual_seed_all(value)
            cudnn.deterministic = True
            cudnn.benchmark = False

    def _get_lr(self):
        for param_group in self.optimizer.param_groups:
            return param_group['lr']


class TrainerRegressor(Trainer):
    def __init__(self, raw_data, dataset_name, target, batch_size, hparams,
                 target_metric='mae_scaled', # Default to a scaled metric if scaling is common
                 seed=0, smi_ted_version=None,
                 checkpoints_folder='./checkpoints', restart_filename=None,
                 save_every_epoch=False, save_ckpt=True, device='cpu',
                 target_scalers=None, original_target_names=None,                  
                 early_stopping_patience=20,
                 early_stopping_delta=0.0,
                 early_stopping_metric='val_loss_ws',
                 skip_validation=False ):
        super().__init__(raw_data, dataset_name, target, batch_size, hparams,
                         target_metric, seed, smi_ted_version, checkpoints_folder,
                         restart_filename, save_every_epoch, save_ckpt, device,
                         target_scalers, original_target_names,
                         early_stopping_patience=early_stopping_patience,
                         early_stopping_delta=early_stopping_delta,
                         early_stopping_metric=early_stopping_metric,
                         skip_validation=skip_validation) 

    def _train_one_epoch(self):
        running_loss = 0.0
        self.model.train() # Ensure model is in training mode

        for idx, data in enumerate(pbar := tqdm(self.train_loader)):
            smiles, targets_working_scale = data # targets are from CustomDataset (scaled or original)
            targets_working_scale = targets_working_scale.clone().detach().to(self.device)

            self.optimizer.zero_grad()
            embeddings = self.model.extract_embeddings(smiles).to(self.device)
            outputs_working_scale = self.model.net(embeddings) # Shape [batch_size, n_output]
            
            # Loss is calculated on the working scale
            loss = self.loss_fn(outputs_working_scale, targets_working_scale)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item()

            pbar.set_description('[TRAINING]')
            pbar.set_postfix(loss=running_loss / (idx + 1))
            pbar.refresh()
        return running_loss / len(self.train_loader)

    def _validate_one_epoch(self, data_loader, model=None):
        data_targets_collected_ws = [] # ws = working scale
        data_preds_collected_ws = []
        running_loss_ws = 0.0
        eval_model = model if model is not None else self.model
        eval_model.eval() # Ensure model is in eval mode

        with torch.no_grad():
            for idx, data in enumerate(pbar := tqdm(data_loader)):
                smiles, targets_ws = data # targets are from CustomDataset (scaled or original)
                targets_ws = targets_ws.clone().detach().to(self.device)

                embeddings = eval_model.extract_embeddings(smiles).to(self.device)
                predictions_ws = eval_model.net(embeddings) # Shape [batch_size, n_output]

                loss = self.loss_fn(predictions_ws, targets_ws)
                running_loss_ws += loss.item()

                data_targets_collected_ws.append(targets_ws.cpu())
                data_preds_collected_ws.append(predictions_ws.cpu())
                
                pbar.set_description('[VALIDATION/EVALUATION]')
                pbar.set_postfix(loss=running_loss_ws / (idx + 1))
                pbar.refresh()

        preds_all_ws_np = torch.cat(data_preds_collected_ws, dim=0).numpy()
        tgts_all_ws_np = torch.cat(data_targets_collected_ws, dim=0).numpy()

        # --- Calculate metrics on Working Scale (Scaled or Original) ---
        metrics_dict = {}
        metrics_dict['mae_ws'] = mean_absolute_error(tgts_all_ws_np, preds_all_ws_np)
        metrics_dict['r2_ws'] = r2_score(tgts_all_ws_np, preds_all_ws_np, multioutput='uniform_average')
        # RMSE and Spearman often expect 1D, or calculate per output. Using .ravel() for an overall sense.
        metrics_dict['rmse_ws'] = RMSE(preds_all_ws_np.ravel(), tgts_all_ws_np.ravel())
        try:
            metrics_dict['spearman_ws'] = stats.spearmanr(tgts_all_ws_np.ravel(), preds_all_ws_np.ravel()).statistic
        except ValueError:
            metrics_dict['spearman_ws'] = float('nan')
        
        metrics_dict['valid_loss_ws'] = running_loss_ws / len(data_loader)


        # --- If scaling was applied, also calculate Overall Unscaled Metrics for logging ---
        if self.target_scalers and self.original_target_names and \
           preds_all_ws_np.shape[1] == len(self.original_target_names):
            
            preds_unscaled_np = np.zeros_like(preds_all_ws_np)
            tgts_unscaled_np = np.zeros_like(tgts_all_ws_np) # Unscale the targets from data_loader
            
            possible_to_unscale_all = True
            for i, original_col_name in enumerate(self.original_target_names):
                scaler = self.target_scalers.get(original_col_name)
                if scaler:
                    preds_unscaled_np[:, i] = scaler.inverse_transform(preds_all_ws_np[:, i].reshape(-1, 1)).ravel()
                    tgts_unscaled_np[:, i] = scaler.inverse_transform(tgts_all_ws_np[:, i].reshape(-1, 1)).ravel()
                else:
                    # If a scaler is missing for any target, unscaled overall metrics might be misleading
                    # Or we can fill with working scale values if that's desired (but less comparable)
                    print(f"Warning: No scaler found for {original_col_name} during validation metric calculation.")
                    preds_unscaled_np[:, i] = preds_all_ws_np[:,i] # Fallback to working scale
                    tgts_unscaled_np[:, i] = tgts_all_ws_np[:,i]   # Fallback to working scale
                    possible_to_unscale_all = False # Mark that unscaling was partial

            if possible_to_unscale_all : # Only report if all were properly unscaled
                metrics_dict['mae_unscaled_overall'] = mean_absolute_error(tgts_unscaled_np, preds_unscaled_np)
                metrics_dict['r2_unscaled_overall'] = r2_score(tgts_unscaled_np, preds_unscaled_np, multioutput='uniform_average')
                metrics_dict['rmse_unscaled_overall'] = RMSE(preds_unscaled_np.ravel(), tgts_unscaled_np.ravel())
                # Per-target unscaled MAE for logging
                # for i, original_col_name in enumerate(self.original_target_names):
                #    metrics_dict[f'mae_unscaled_{original_col_name}'] = mean_absolute_error(tgts_unscaled_np[:, i], preds_unscaled_np[:, i])
            else:
                metrics_dict['mae_unscaled_overall'] = float('nan') # Indicate it couldn't be fully computed
                metrics_dict['r2_unscaled_overall'] = float('nan')
                metrics_dict['rmse_unscaled_overall'] = float('nan')


        return preds_all_ws_np, running_loss_ws / len(data_loader), metrics_dict