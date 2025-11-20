"""
This script evaluates the impact of three different k(OH) prediction methods 
on the calculation of Global Warming Potential (GWP100):
1. Atkinson group contribution method
2. Atkinson + SMI-TED correction method (SMI-TED trained on correction factors)
3. SMI-TED direct k(OH) prediction method
"""
import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.stats import spearmanr, kendalltau
from scipy.sparse import hstack as sparse_hstack
import torch
import argparse
import shutil
from src.predict.load import load_nn_model_and_scaler

from atkinson_gc import get_kOH_from_smiles

script_dir = os.path.dirname(os.path.abspath(__file__))
rf_dir = os.path.join(script_dir, 'radiative_efficiency')
sys.path.insert(0, rf_dir)

# Add path for SMI-TED functionality
repo_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.smi_ted.smi_ted_light.load import load_smi_ted

# --- GWP Calculation Function ---
def calculate_mw(smiles):
    """
    Calculates the Molecular Weight (MW) from a SMILES string using RDKit.

    Args:
        smiles (str): The SMILES string of the chemical compound.

    Returns:
        float: The calculated molecular weight in g/mol.
               Returns `np.nan` if the SMILES string is invalid or
               if any error occurs during calculation.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.nan
        mw = Descriptors.MolWt(mol)
        return mw
    except Exception:
        return np.nan

def calculate_gwp100_referenced(rf_ppb_values, koh_values, mw_values):
    """
    Calculates GWP100 relative to CO2 using physical properties.
    Based on : https://egusphere.copernicus.org/preprints/2025/egusphere-2024-3918/egusphere-2024-3918.pdf

    Args:
        rf_ppb_values (pd.Series): Predicted Radiative Efficiency (RE) in W m^-2 ppb^-1.
        koh_values (pd.Series): Predicted k(OH) rate constant in cm^3 molecule^-1 s^-1.
        mw_values (pd.Series): Molecular Weight of the substance in g/mol.

    Returns:
        pd.Series: Estimated GWP100 (unitless).
    """
    # Constants
    C_OH = 1.0e6  # molecules cm^-3
    
    SECS_PER_YEAR = 365.25 * 24 * 3600
    
    MW_AIR_KG = 0.02896  # Molecular weight of dry air kg/mol
    MASS_ATM_KG = 5.14e18 # Dry mass of the atmosphere in kg (Myhre et al., 2013a)
    
    AGWP_CO2_100 = 9.0e-14  # W m^-2 yr kg^-1 (IPCC AR6)

    # Ensure inputs are numpy arrays
    rf_ppb = np.array(rf_ppb_values, dtype=float)
    koh = np.array(koh_values, dtype=float)
    mw_g_mol = np.array(mw_values, dtype=float)

    # --- Calculate Lifetime ---
    tau_atm_s = 1 / (koh * C_OH)
    tau_atm_yr = tau_atm_s / SECS_PER_YEAR

    # --- Calculate Lifetime Integral Term ---
    exp_term = np.exp(-100.0 / tau_atm_yr)
    lifetime_integral_term = tau_atm_yr * (1.0 - exp_term)

    # --- Calculate Radiative Efficiency in W m^-2 kg^-1 ---
    # Need MW in kg/mol for conversion factor
    mw_kg_mol = mw_g_mol / 1000.0 # Convert g/mol to kg/mol

    # RE [W m^-2 kg^-1] = RE [W m^-2 ppb^-1] * (MW_air [kg/mol] / MW_X [kg/mol]) * 1e9
    
    """
    From the paper : https://egusphere.copernicus.org/preprints/2025/egusphere-2024-3918/egusphere-2024-3918.pdf
    Radiative efficiency (RE) is the change in RF for a change in the atmospheric abundance. It is converted from per ppb to per
    kg by multiplying with (MA/Mi)*(10^9/matm), where MA and Mi are the molecular weight of dry air (28.97 g.mol-1) and the
    studied gas i respectively, and matm is the mean dry mass of the atmosphere (5.1352 x 1018 kg) (Myhre et al., 2013a)
    """
    
    re_kg = rf_ppb * (MW_AIR_KG / mw_kg_mol) / (MASS_ATM_KG * 1e-9)

    # --- Calculate AGWP_X(100) ---
    agwp_x_100 = re_kg * lifetime_integral_term

    # --- Calculate GWP100 ---
    gwp100 = agwp_x_100 / AGWP_CO2_100

    return pd.Series(gwp100, index=rf_ppb_values.index if isinstance(rf_ppb_values, pd.Series) else None)


def predict_single_property_smi_ted(model, scaler, smiles_string, property_name):
    """
    Predict a single property using a loaded SMI-TED model.
    """
    mol = Chem.MolFromSmiles(smiles_string)
    if mol is None:
        print(f"Error: Invalid SMILES for {property_name}: {smiles_string}")
        return np.nan

    if model is None:
        print(f"Model not loaded for {property_name}")
        return np.nan
    
    # Handle list scalers
    if isinstance(scaler, list):
        scaler = scaler[0] if scaler else None

    smiles_input = [smiles_string]
    scaled_prediction_np = np.array([[np.nan]])

    try:
        with torch.no_grad():
            embeddings = model.extract_embeddings(smiles_input)
            scaled_prediction_tensor = model.net(embeddings)
            scaled_prediction_np = scaled_prediction_tensor.cpu().numpy()
    except Exception as e:
        print(f"Error during model prediction for {property_name}: {e}")
        return np.nan

    if scaled_prediction_np.shape[1] != 1:
        if scaled_prediction_np.shape[1] > 0:
            scaled_prediction_np = scaled_prediction_np[:, 0:1]
        else:
            return np.nan

    final_prediction_val = scaled_prediction_np[0, 0]

    if scaler:
        try:
            original_scale_prediction_np = scaler.inverse_transform(scaled_prediction_np)
            final_prediction_val = original_scale_prediction_np[0, 0]
        except Exception as e:
            print(f"Error during inverse_transform for {property_name}: {e}")
            final_prediction_val = scaled_prediction_np[0, 0]

    return final_prediction_val 

# --- Property Prediction Function with Three Methods ---
def predict_properties_three_methods(smiles_list,
                                    rf_smi_ted_model, rf_smi_ted_scaler,
                                    koh_correction_smi_ted_model, koh_correction_smi_ted_scaler,
                                    koh_smi_ted_model, koh_smi_ted_scaler):
    """
    Predicts Radiative Efficiency (RF) and k(OH) using three methods for a list of SMILES strings.

    Methods:
    1. Atkinson group contribution
    2. Atkinson + SMI-TED correction (SMI-TED trained on correction factors)
    3. SMI-TED direct k(OH) prediction

    Args:
        smiles_list (list): A list of SMILES strings.
        rf_smi_ted_model: SMI-TED model for RF prediction.
        rf_smi_ted_scaler: Scaler for SMI-TED RF model.
        koh_correction_smi_ted_model: SMI-TED model for predicting k(OH) corrections.
        koh_correction_smi_ted_scaler: Scaler for SMI-TED k(OH) correction model.
        koh_smi_ted_model: SMI-TED model for direct k(OH) prediction.
        koh_smi_ted_scaler: Scaler for SMI-TED k(OH) predictions.

    Returns:
        pandas.DataFrame: DataFrame with predicted values for all three methods.
    """
    n_smiles = len(smiles_list)
    print(f"Processing {n_smiles} SMILES...")

    # --- Predict RF using SMI-TED ---
    print("Predicting RF using SMI-TED...")
    y_pred_rf_full = np.full(n_smiles, np.nan)
    for i, smiles in enumerate(smiles_list):
        y_pred = predict_single_property_smi_ted(rf_smi_ted_model, rf_smi_ted_scaler, smiles, "RF")
        if not np.isnan(y_pred):
            y_pred_rf_full[i] = y_pred
    
    valid_rf_count = np.sum(~np.isnan(y_pred_rf_full))
    print(f"Successfully predicted RF for {valid_rf_count} out of {n_smiles} SMILES.")

    # --- Method 1: Atkinson k(OH) ---
    print("Predicting k(OH) using Atkinson group contribution...")
    y_pred_atkinson_koh = np.full(n_smiles, np.nan)
    for i, smiles in enumerate(smiles_list):
        y_pred = get_kOH_from_smiles(smiles)
        if y_pred == 0:
            y_pred = 1e-20  # Small constant if no reaction
        y_pred_atkinson_koh[i] = y_pred
        print(f"Predicted k(OH) with Atkinson for {smiles}: {y_pred_atkinson_koh[i]}")

    # --- Method 2: Atkinson + SMI-TED additive correction ---
    print("Predicting k(OH) using Atkinson + SMI-TED additive correction...")
    y_pred_koh_correction = np.full(n_smiles, np.nan)
    for i, smiles in enumerate(smiles_list):
        # Predict additive correction factor using SMI-TED correction model
        additive_correction = predict_single_property_smi_ted(
            koh_correction_smi_ted_model, koh_correction_smi_ted_scaler, smiles, "kOH_corr"
        )
        if np.isnan(additive_correction):
            print(f"Warning: No additive correction predicted for {smiles}")
            additive_correction = 0.0  # No correction if prediction fails
        
        # Apply additive correction in log space: log_corrected = log_atkinson + correction
        # Then convert back: corrected_kOH = 10^(log_corrected)
        if y_pred_atkinson_koh[i] > 0:
            log_atkinson = np.log10(y_pred_atkinson_koh[i])
            log_corrected = log_atkinson + additive_correction
            y_pred_koh_correction[i] = 10**log_corrected
            print(f"Predicted k(OH) with Atkinson+SMI-TED additive correction for {smiles}: {y_pred_koh_correction[i]}")
        else:
            print(f"Warning: Invalid Atkinson prediction for {smiles}")
            y_pred_koh_correction[i] = np.nan

    # --- Method 3: SMI-TED k(OH) ---
    print("Predicting k(OH) using SMI-TED neural network...")
    y_pred_smi_ted_koh = np.full(n_smiles, np.nan)
    for i, smiles in enumerate(smiles_list):
        y_pred_log = predict_single_property_smi_ted(koh_smi_ted_model, koh_smi_ted_scaler, smiles, "kOH")
        print(f"raw SMI-TED log10 k(OH) prediction: {y_pred_log}")
        if not np.isnan(y_pred_log):
            y_pred_smi_ted_koh[i] = 10**y_pred_log
            print(f"Predicted k(OH) with SMI-TED for {smiles}: {y_pred_smi_ted_koh[i]}")
        else:
            print(f"Warning: NaN prediction for {smiles}")
            y_pred_smi_ted_koh[i] = np.nan

    # --- Create Output DataFrame ---
    results_df = pd.DataFrame({
        'SMILES': smiles_list,
        'Predicted_RF': y_pred_rf_full,
        'Predicted_Atkinson_kOH': y_pred_atkinson_koh,
        'Predicted_corrected_kOH': y_pred_koh_correction,
        'Predicted_SMI_TED_kOH': y_pred_smi_ted_koh,
    }, index=pd.RangeIndex(len(smiles_list)))

    return results_df

def calculate_metrics(y_true, y_pred, method_name):
    """
    Calculates and prints a comprehensive set of performance metrics
    comparing true values (`y_true`) against predicted values (`y_pred`).
    """
    # Drop NaNs for comparison
    comparison_df = pd.DataFrame({'true': y_true, 'pred': y_pred}).dropna()
    if comparison_df.empty:
        print(f"\nNo non-NaN pairs found for {method_name} comparison.")
        return None

    # Ensure working with numpy arrays
    y_true_comp = np.array(comparison_df['true'])
    y_pred_comp = np.array(comparison_df['pred'])
    n_compared = len(comparison_df)

    if n_compared == 0:
        print(f"\nNo valid data points for {method_name} comparison.")
        return None

    metrics = {'N': n_compared}
    try:
        # --- Standard Metrics ---
        metrics['MAE'] = mean_absolute_error(y_true_comp, y_pred_comp)
        metrics['MedAE'] = np.median(np.abs(y_true_comp - y_pred_comp))

        # Calculate MedAPE safely
        non_zero_true_mask_medape = y_true_comp != 0
        if np.any(non_zero_true_mask_medape):
            ape = np.abs((y_true_comp[non_zero_true_mask_medape] - y_pred_comp[non_zero_true_mask_medape]) / y_true_comp[non_zero_true_mask_medape])
            metrics['MedAPE'] = np.median(ape) * 100.0
        else:
            metrics['MedAPE'] = np.nan

        metrics['MSE'] = mean_squared_error(y_true_comp, y_pred_comp)
        metrics['RMSE'] = np.sqrt(metrics['MSE'])
        mean_y_true = np.mean(y_true_comp)
        metrics['NRMSE'] = metrics['RMSE'] / mean_y_true if mean_y_true != 0 else np.nan

        ss_res = np.sum((y_true_comp - y_pred_comp) ** 2)
        ss_tot = np.sum((y_true_comp - mean_y_true) ** 2)
        metrics['R2'] = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
        
        # --- Logarithmic RMSE ---
        mask_both_positive = (y_true_comp > 0) & (y_pred_comp > 0)
        y_true_pos = y_true_comp[mask_both_positive]
        y_pred_pos = y_pred_comp[mask_both_positive]
        n_positive = len(y_true_pos)
        metrics['N_pos'] = n_positive

        if n_positive > 0:
            log10_true = np.log10(y_true_pos)
            log10_pred = np.log10(y_pred_pos)
            mse_log10 = mean_squared_error(log10_true, log10_pred)
            metrics['RMSE_log10'] = np.sqrt(mse_log10)
            metrics['Factor_log10RMSE'] = 10**metrics['RMSE_log10']
        else:
            metrics['RMSE_log10'] = np.nan
            metrics['Factor_log10RMSE'] = np.nan

        # --- Correlation ---
        if n_compared >= 2 and np.std(y_true_comp) > 0 and np.std(y_pred_comp) > 0:
            metrics['Spearman_Corr'], metrics['Spearman_P'] = spearmanr(y_true_comp, y_pred_comp)
            metrics['Kendall_Corr'], metrics['Kendall_P'] = kendalltau(y_true_comp, y_pred_comp)
            if not np.isnan(metrics['R2']):
                metrics['Fit_Slope'], metrics['Fit_Intercept'] = np.polyfit(y_pred_comp, y_true_comp, 1)
            else:
                metrics['Fit_Slope'], metrics['Fit_Intercept'] = np.nan, np.nan
        else:
            metrics['Spearman_Corr'], metrics['Spearman_P'] = np.nan, np.nan
            metrics['Kendall_Corr'], metrics['Kendall_P'] = np.nan, np.nan
            metrics['Fit_Slope'], metrics['Fit_Intercept'] = np.nan, np.nan

        # --- Factor Error Calculations ---
        mask_true_zero = (y_true_comp == 0)
        mask_pred_zero = (y_pred_comp == 0)
        mask_both_zero = mask_true_zero & mask_pred_zero
        mask_one_zero = (mask_true_zero | mask_pred_zero) & (~mask_both_zero)
        mask_both_nonzero = (~mask_true_zero) & (~mask_pred_zero)

        ratio = np.ones_like(y_true_comp, dtype=float)
        if np.any(mask_both_nonzero):
            ratio[mask_both_nonzero] = y_pred_comp[mask_both_nonzero] / y_true_comp[mask_both_nonzero]

        err_f2 = mask_one_zero | (mask_both_nonzero & ((ratio > 2.0) | (ratio < 0.5)))
        err_f5 = mask_one_zero | (mask_both_nonzero & ((ratio > 5.0) | (ratio < 0.2)))
        err_f10 = mask_one_zero | (mask_both_nonzero & ((ratio > 10.0) | (ratio < 0.1)))

        count_f2 = np.sum(err_f2)
        count_f5 = np.sum(err_f5)
        count_f10 = np.sum(err_f10)

        metrics['Perc_Factor_2'] = (count_f2 / n_compared) * 100.0
        metrics['Perc_Factor_5'] = (count_f5 / n_compared) * 100.0
        metrics['Perc_Factor_10'] = (count_f10 / n_compared) * 100.0

        # --- Print Results ---
        print("-" * 40)
        print(f"{method_name} Performance (on {metrics['N']} compounds):")
        print(f"  Median AE:  {metrics['MedAE']:.4f}")
        print(f"  Median APE: {metrics['MedAPE']:.2f}%")
        print(f"  MAE:        {metrics['MAE']:.4f}")
        print(f"  RMSE:       {metrics['RMSE']:.4f}")
        print(f"  NRMSE:      {metrics['NRMSE']:.4f}")
        print(f"  RMSD (log10): {metrics['RMSE_log10']:.4f}")
        print(f"  Factor Error (log10): {metrics['Factor_log10RMSE']:.4f}x")
        print(f"  Spearman:   {metrics['Spearman_Corr']:.4f} (p={metrics['Spearman_P']:.2e})")
        print(f"  Kendall:    {metrics['Kendall_Corr']:.4f} (p={metrics['Kendall_P']:.2e})")
        print(f"  R^2:        {metrics['R2']:.4f}")
        print(f"  Fit Line:   True = {metrics['Fit_Slope']:.2f} * Pred + {metrics['Fit_Intercept']:.2f}")
        print(f"  % Off by Factor <2:  {100 - metrics['Perc_Factor_2']:.2f}%")
        print(f"  % Off by Factor <5:  {100 - metrics['Perc_Factor_5']:.2f}%")
        print(f"  % Off by Factor <10: {100 - metrics['Perc_Factor_10']:.2f}%")
        print("-" * 40)

    except Exception as e:
        print(f"Error calculating metrics for {method_name}: {e}")
        return None

    return metrics 

# --- Main Execution Block ---
if __name__ == "__main__":
    """
    Main execution block for predicting RF, k(OH), and GWP100 using three methods,
    and evaluating performance.
    """

    smiles_csv = "data/gwp_with_smiles.csv"
    smiles_col = "SMILES"
    actual_gwp_col = "Prioritized_GWP_100"

    save_folder = "output/gwp"
    os.makedirs(save_folder, exist_ok=True)

    # SMI-TED model paths - update these to point to your SMI-TED models
    rf_smi_ted_model_path = "smi_ted_checkpoints/ckpt_rf_model/20250624_100034/smi-ted-Light-Finetune_seed124110902_RF_scaled_epoch=50_FINAL_trainloss=0.112.pt"
    koh_correction_smi_ted_model_path = "../scratch/models/kOH_models/checkpoints_kOH_corr_seed_456/20250625_154749/smi-ted-Light-Finetune_seed1816905338_kOH_corr_epoch=13_mae_ws=0.3109000027179718.pt"
    koh_smi_ted_model_path = "../scratch/models/kOH_models/checkpoints_kOH_seed_456/20250625_155504/smi-ted-Light-Finetune_seed210508557_kOH_epoch=42_mae_ws=0.1762000024318695.pt"
    print(f"Expecting SMI-TED RF model at: {rf_smi_ted_model_path}")
    print(f"Expecting SMI-TED k(OH) correction model at: {koh_correction_smi_ted_model_path}")
    print(f"Expecting SMI-TED k(OH) model at: {koh_smi_ted_model_path}")

    # Device for SMI-TED model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # --- Load Components ---
    print("Loading pre-trained components...")
    
    # SMI-TED RF model
    rf_smi_ted_model, rf_smi_ted_scaler, rf_smi_ted_hparams = load_nn_model_and_scaler(
        rf_smi_ted_model_path, 'RF_scaled', device, default_smi_ted_version='v1', default_n_output=1)
    
    if rf_smi_ted_model is None:
        print("Failed to load SMI-TED RF model. Exiting.")
        sys.exit(1)
    
    # SMI-TED kOH correction model
    koh_correction_smi_ted_model, koh_correction_smi_ted_scaler, koh_correction_smi_ted_hparams = load_nn_model_and_scaler(
        koh_correction_smi_ted_model_path, 'kOH_corr', device, default_smi_ted_version='v1', default_n_output=1)
    
    if koh_correction_smi_ted_model is None:
        print("Failed to load SMI-TED kOH correction model. Exiting.")
        sys.exit(1)
    
    # SMI-TED kOH direct model
    koh_smi_ted_model, koh_smi_ted_scaler, koh_smi_ted_hparams = load_nn_model_and_scaler(
        koh_smi_ted_model_path, 'kOH', device, default_smi_ted_version='v1', default_n_output=1)
    
    if koh_smi_ted_model is None:
        print("Failed to load SMI-TED kOH direct model. Exiting.")
        sys.exit(1)
    
    print("All SMI-TED models and scalers loaded successfully.")

    # --- Load Input SMILES ---
    print(f"Loading SMILES from: {smiles_csv}")
    input_df = pd.read_csv(smiles_csv)
    print(f"Read {len(input_df)} total rows from the file.")

    # --- Filtering Step ---
    valid_smiles_mask = input_df[smiles_col].ne('Not Found') & input_df[smiles_col].notna()
    filtered_df = input_df[valid_smiles_mask].copy()
    removed_invalid_count = len(input_df) - len(filtered_df)
    if removed_invalid_count > 0:
        print(f"Filtered out {removed_invalid_count} rows where SMILES were 'Not Found' or missing.")

    # --- Deduplicate SMILES ---
    initial_valid_rows = len(filtered_df)
    analysis_df = filtered_df.drop_duplicates(subset=[smiles_col], keep='first').copy()
    duplicates_dropped = initial_valid_rows - len(analysis_df)
    print(f"Dropped {duplicates_dropped} duplicate SMILES rows, keeping the first occurrence.")
    print(f"Processing {len(analysis_df)} unique SMILES entries.")

    # Get the list of unique SMILES to predict
    smiles_to_predict = analysis_df[smiles_col].tolist()

    # --- Perform Predictions with All Three Methods ---
    predictions_df = predict_properties_three_methods(
        smiles_list=smiles_to_predict,
        rf_smi_ted_model=rf_smi_ted_model, rf_smi_ted_scaler=rf_smi_ted_scaler,
        koh_correction_smi_ted_model=koh_correction_smi_ted_model, 
        koh_correction_smi_ted_scaler=koh_correction_smi_ted_scaler,
        koh_smi_ted_model=koh_smi_ted_model, koh_smi_ted_scaler=koh_smi_ted_scaler
    )

    # --- Calculate MW and GWP100 for all methods ---
    print("Calculating Molecular Weights...")
    predictions_df['MolecularWeight'] = predictions_df['SMILES'].apply(calculate_mw)
    mw_failed_count = predictions_df['MolecularWeight'].isna().sum()
    if mw_failed_count > 0:
        print(f"Warning: Failed to calculate MW for {mw_failed_count} unique SMILES.")

    print("Calculating CO2-referenced GWP100 for all three methods...")
    predictions_df['Predicted_Atkinson_GWP100'] = calculate_gwp100_referenced(
        predictions_df['Predicted_RF'],
        predictions_df['Predicted_Atkinson_kOH'],
        predictions_df['MolecularWeight']
    )
    predictions_df['Predicted_corrected_GWP100'] = calculate_gwp100_referenced(
        predictions_df['Predicted_RF'],
        predictions_df['Predicted_corrected_kOH'],
        predictions_df['MolecularWeight']
    )
    predictions_df['Predicted_SMI_TED_GWP100'] = calculate_gwp100_referenced(
        predictions_df['Predicted_RF'],
        predictions_df['Predicted_SMI_TED_kOH'],
        predictions_df['MolecularWeight']
    )

    print("Merging predictions with the unique SMILES data...")
    cols_to_merge = [
        'SMILES', 'Predicted_RF', 'Predicted_Atkinson_kOH','Predicted_corrected_kOH', 'Predicted_SMI_TED_kOH',
        'MolecularWeight', 'Predicted_Atkinson_GWP100', 'Predicted_corrected_GWP100', 'Predicted_SMI_TED_GWP100'
    ]
    cols_to_merge = [col for col in cols_to_merge if col in predictions_df.columns]

    analysis_df = pd.merge(
        analysis_df,
        predictions_df[cols_to_merge],
        on=smiles_col,
        how='left'
    )
    print(f"Final analysis DataFrame shape after merging predictions: {analysis_df.shape}")

    # --- Calculate Performance Metrics for k(OH) ---
    print("\nCalculating performance metrics for k(OH)...")
    
    # Define filter condition for k(OH) metrics (same as original)
    filter_condition = lambda pred_col: (
        (analysis_df[pred_col] < 1e-18) & 
        (analysis_df['k(OH)'] > 1e-18)
    )

    # 1. Atkinson metrics - both unfiltered and filtered
    comp_df_atkinson = analysis_df[['k(OH)', 'Predicted_Atkinson_kOH']].dropna()
    
    # Unfiltered metrics
    metrics_atkinson_unfiltered = calculate_metrics(
        comp_df_atkinson['k(OH)'],
        comp_df_atkinson['Predicted_Atkinson_kOH'],
        "Atkinson k(OH) (Unfiltered)"
    )
    
    # Filtered metrics
    filter_atkinson = filter_condition('Predicted_Atkinson_kOH')
    comp_df_atkinson_filtered = comp_df_atkinson[~filter_atkinson.reindex(comp_df_atkinson.index).fillna(False)]
    
    metrics_atkinson = calculate_metrics(
        comp_df_atkinson_filtered['k(OH)'],
        comp_df_atkinson_filtered['Predicted_Atkinson_kOH'],
        "Atkinson k(OH) (Filtered)"
    )
    
    # 2. Corrected Atkinson metrics - both unfiltered and filtered
    comp_df_corrected = analysis_df[['k(OH)', 'Predicted_corrected_kOH']].dropna()
    
    # Unfiltered metrics
    metrics_corrected_unfiltered = calculate_metrics(
        comp_df_corrected['k(OH)'],
        comp_df_corrected['Predicted_corrected_kOH'],
        "Atkinson k(OH) (corrected) (Unfiltered)"
    )
    
    # Filtered metrics
    filter_corrected = filter_condition('Predicted_corrected_kOH')
    comp_df_corrected_filtered = comp_df_corrected[~filter_corrected.reindex(comp_df_corrected.index).fillna(False)]
    
    metrics_corrected = calculate_metrics(
        comp_df_corrected_filtered['k(OH)'],
        comp_df_corrected_filtered['Predicted_corrected_kOH'],
        "Atkinson k(OH) (corrected) (Filtered)"
    )
    
    # 3. SMI-TED metrics - both unfiltered and filtered
    comp_df_smi_ted = analysis_df[['k(OH)', 'Predicted_SMI_TED_kOH']].dropna()
    
    # Unfiltered metrics
    metrics_smi_ted_unfiltered = calculate_metrics(
        comp_df_smi_ted['k(OH)'],
        comp_df_smi_ted['Predicted_SMI_TED_kOH'],
        "SMI-TED k(OH) (Unfiltered)"
    )
    
    # Filtered metrics
    filter_smi_ted = filter_condition('Predicted_SMI_TED_kOH')
    comp_df_smi_ted_filtered = comp_df_smi_ted[~filter_smi_ted.reindex(comp_df_smi_ted.index).fillna(False)]
    
    metrics_smi_ted = calculate_metrics(
        comp_df_smi_ted_filtered['k(OH)'],
        comp_df_smi_ted_filtered['Predicted_SMI_TED_kOH'],
        "SMI-TED k(OH) (Filtered)"
    )

    # --- Generate k(OH) Comparison Plot ---
    print(f"\nGenerating True vs. Predicted k(OH) comparison plot (3 methods)...")
    fig_koh, ax_koh = plt.subplots(figsize=(12, 8))

    # Data for plotting
    plot_df_atkinson = analysis_df[['k(OH)', 'Predicted_Atkinson_kOH']].dropna()
    plot_df_corrected = analysis_df[['k(OH)', 'Predicted_corrected_kOH']].dropna()
    plot_df_smi_ted = analysis_df[['k(OH)', 'Predicted_SMI_TED_kOH']].dropna()

    y_true_atkinson = plot_df_atkinson['k(OH)']
    y_pred_atkinson = plot_df_atkinson['Predicted_Atkinson_kOH']
    y_true_corrected = plot_df_corrected['k(OH)']
    y_pred_corrected = plot_df_corrected['Predicted_corrected_kOH']
    y_true_smi_ted = plot_df_smi_ted['k(OH)']
    y_pred_smi_ted = plot_df_smi_ted['Predicted_SMI_TED_kOH']

    # Plot limits and lines
    plot_limit_min_koh, plot_limit_max_koh = 1e-20, 1e-10
    line_x_range_koh = np.geomspace(plot_limit_min_koh, plot_limit_max_koh, 100)

    # Scatter plots with both filtered and unfiltered metrics in legend
    # Helper function to safely format metrics
    def format_metrics(metrics, prefix):
        if metrics and 'R2' in metrics and 'N' in metrics and 'Perc_Factor_10' in metrics:
            r2 = metrics['R2'] if not np.isnan(metrics['R2']) else 0.0
            n = metrics['N']
            perc_within_10x = 100 - metrics['Perc_Factor_10'] if not np.isnan(metrics['Perc_Factor_10']) else 0.0
            return f"{prefix}: R²={r2:.3f}, N={n}, {perc_within_10x:.1f}% < 10x"
        else:
            return f"{prefix}: No data"
    
    ax_koh.scatter(y_pred_atkinson, y_true_atkinson, alpha=0.6, color='orange', marker='^',
                label=f'Atkinson\n{format_metrics(metrics_atkinson_unfiltered, "Unfilt")}\n{format_metrics(metrics_atkinson, "Filt")}')
    ax_koh.scatter(y_pred_corrected, y_true_corrected, alpha=0.6, color='red', marker='s',
                label=f'Atkinson+SMI-TED\n{format_metrics(metrics_corrected_unfiltered, "Unfilt")}\n{format_metrics(metrics_corrected, "Filt")}')
    ax_koh.scatter(y_pred_smi_ted, y_true_smi_ted, alpha=0.6, color='blue', marker='o',
                label=f'SMI-TED Direct\n{format_metrics(metrics_smi_ted_unfiltered, "Unfilt")}\n{format_metrics(metrics_smi_ted, "Filt")}')

    # Reference lines
    ax_koh.plot(line_x_range_koh, line_x_range_koh, 'k--', alpha=0.7, label='1:1 Line')
    ax_koh.plot(line_x_range_koh, line_x_range_koh * 10, 'k:', alpha=0.5, label='1:10 Line')
    ax_koh.plot(line_x_range_koh, line_x_range_koh / 10, 'k:', alpha=0.5, label='10:1 Line')

    ax_koh.set_xlabel('Predicted k(OH) / cm$^3$ molecule$^{-1}$ s$^{-1}$')
    ax_koh.set_ylabel('True k(OH) / cm$^3$ molecule$^{-1}$ s$^{-1}$')
    ax_koh.set_title('True vs. Predicted k(OH): Three Methods Comparison')
    ax_koh.set_xlim(plot_limit_min_koh, plot_limit_max_koh)
    ax_koh.set_ylim(plot_limit_min_koh, plot_limit_max_koh)
    ax_koh.legend(fontsize=7, loc='lower right')
    ax_koh.grid(True, which='both', linestyle=':')
    ax_koh.set_xscale('log')
    ax_koh.set_yscale('log')

    plot_filename_koh = os.path.join(save_folder, "koh_prediction_three_methods.png")
    plt.savefig(plot_filename_koh, dpi=300, bbox_inches='tight')
    plt.close(fig_koh)
    print(f"k(OH) comparison plot saved to {plot_filename_koh}")

    # --- Calculate Performance Metrics for GWP100 ---
    print("\nCalculating performance metrics for GWP100...")
    
    metrics_gwp_atkinson = calculate_metrics(
        analysis_df[actual_gwp_col],
        analysis_df['Predicted_Atkinson_GWP100'],
        "Atkinson GWP100"
    )
    
    metrics_gwp_corrected = calculate_metrics(
        analysis_df[actual_gwp_col],
        analysis_df['Predicted_corrected_GWP100'],
        "Atkinson+SMI-TED GWP100"
    )
    
    metrics_gwp_smi_ted = calculate_metrics(
        analysis_df[actual_gwp_col],
        analysis_df['Predicted_SMI_TED_GWP100'],
        "SMI-TED GWP100"
    )

    # --- Generate GWP100 Comparison Plot ---
    print(f"\nGenerating True vs. Predicted GWP100 comparison plot (3 methods)...")
    fig_gwp, ax_gwp = plt.subplots(figsize=(12, 8))

    # Data for plotting
    comp_df_gwp_atkinson = analysis_df[[actual_gwp_col, 'Predicted_Atkinson_GWP100']].dropna()
    comp_df_gwp_corrected = analysis_df[[actual_gwp_col, 'Predicted_corrected_GWP100']].dropna()
    comp_df_gwp_smi_ted = analysis_df[[actual_gwp_col, 'Predicted_SMI_TED_GWP100']].dropna()
    
    y_true_gwp_atkinson = comp_df_gwp_atkinson[actual_gwp_col]
    y_pred_gwp_atkinson = comp_df_gwp_atkinson['Predicted_Atkinson_GWP100']
    y_true_gwp_corrected = comp_df_gwp_corrected[actual_gwp_col]
    y_pred_gwp_corrected = comp_df_gwp_corrected['Predicted_corrected_GWP100']
    y_true_gwp_smi_ted = comp_df_gwp_smi_ted[actual_gwp_col]
    y_pred_gwp_smi_ted = comp_df_gwp_smi_ted['Predicted_SMI_TED_GWP100']

    plot_limit_min_gwp, plot_limit_max_gwp = 1, 100000
    line_x_range_gwp = np.geomspace(plot_limit_min_gwp, plot_limit_max_gwp, 100)

    # Plot GWP predictions
    if metrics_gwp_atkinson and metrics_gwp_atkinson['N'] > 0:
        ax_gwp.scatter(y_pred_gwp_atkinson, y_true_gwp_atkinson, alpha=0.6, color='orange', marker='^',
                    label=f'Atkinson (R²={metrics_gwp_atkinson["R2"]:.3f}, N={metrics_gwp_atkinson["N"]})')
        
        factor_atkinson = metrics_gwp_atkinson.get('Factor_log10RMSE', np.nan)
        if not np.isnan(factor_atkinson) and factor_atkinson > 0:
            y_upper_atkinson = line_x_range_gwp * factor_atkinson
            y_lower_atkinson = line_x_range_gwp / factor_atkinson
            ax_gwp.plot(line_x_range_gwp, y_upper_atkinson, color='#FFDAB9', linestyle=':', 
                       label=f'Atkinson Factor Error ({factor_atkinson:.2f}x)')
            ax_gwp.plot(line_x_range_gwp, y_lower_atkinson, color='#FFDAB9', linestyle=':')

    if metrics_gwp_corrected and metrics_gwp_corrected['N'] > 0:
        ax_gwp.scatter(y_pred_gwp_corrected, y_true_gwp_corrected, alpha=0.6, color='red', marker='s',
                    label=f'Atkinson+SMI-TED (R²={metrics_gwp_corrected["R2"]:.3f}, N={metrics_gwp_corrected["N"]})')
        
        factor_corrected = metrics_gwp_corrected.get('Factor_log10RMSE', np.nan)
        if not np.isnan(factor_corrected) and factor_corrected > 0:
            y_upper_corrected = line_x_range_gwp * factor_corrected
            y_lower_corrected = line_x_range_gwp / factor_corrected
            ax_gwp.plot(line_x_range_gwp, y_upper_corrected, color='lightcoral', linestyle=':', 
                       label=f'Atkinson+SMI-TED Factor Error ({factor_corrected:.2f}x)')
            ax_gwp.plot(line_x_range_gwp, y_lower_corrected, color='lightcoral', linestyle=':')

    if metrics_gwp_smi_ted and metrics_gwp_smi_ted['N'] > 0:
        ax_gwp.scatter(y_pred_gwp_smi_ted, y_true_gwp_smi_ted, alpha=0.6, color='blue', marker='o',
                    label=f'SMI-TED Direct (R²={metrics_gwp_smi_ted["R2"]:.3f}, N={metrics_gwp_smi_ted["N"]})')
        
        factor_smi_ted = metrics_gwp_smi_ted.get('Factor_log10RMSE', np.nan)
        if not np.isnan(factor_smi_ted) and factor_smi_ted > 0:
            y_upper_smi_ted = line_x_range_gwp * factor_smi_ted
            y_lower_smi_ted = line_x_range_gwp / factor_smi_ted
            ax_gwp.plot(line_x_range_gwp, y_upper_smi_ted, color='lightblue', linestyle=':', 
                       label=f'SMI-TED Direct Factor Error ({factor_smi_ted:.2f}x)')
            ax_gwp.plot(line_x_range_gwp, y_lower_smi_ted, color='lightblue', linestyle=':')

    # Plot ideal line
    ax_gwp.plot([plot_limit_min_gwp, plot_limit_max_gwp], [plot_limit_min_gwp, plot_limit_max_gwp], 
               color='black', linestyle='--', label='Ideal (y=x)')

    ax_gwp.set_xlabel('Predicted GWP100')
    ax_gwp.set_ylabel('True GWP100 (Prioritized)')
    ax_gwp.set_title('True vs. Predicted GWP100: Three Methods Comparison')
    ax_gwp.set_xlim(plot_limit_min_gwp, plot_limit_max_gwp)
    ax_gwp.set_ylim(plot_limit_min_gwp, plot_limit_max_gwp)
    ax_gwp.legend(fontsize=8)
    ax_gwp.grid(True, linestyle=':')
    ax_gwp.set_xscale('log')
    ax_gwp.set_yscale('log')

    plot_filename_gwp = os.path.join(save_folder, "gwp100_prediction_three_methods.png")
    plt.savefig(plot_filename_gwp, dpi=300, bbox_inches='tight')
    plt.close(fig_gwp)
    print(f"GWP100 comparison plot saved to {plot_filename_gwp}")

    # --- Calculate Errors and Sort ---
    print("\nCalculating prediction errors...")
    analysis_df['Absolute_Atkinson_GWP_Error'] = (analysis_df[actual_gwp_col] - analysis_df['Predicted_Atkinson_GWP100']).abs()
    analysis_df['Absolute_corrected_GWP_Error'] = (analysis_df[actual_gwp_col] - analysis_df['Predicted_corrected_GWP100']).abs()
    analysis_df['Absolute_SMI_TED_GWP_Error'] = (analysis_df[actual_gwp_col] - analysis_df['Predicted_SMI_TED_GWP100']).abs()
    
    # Sort by SMI-TED error
    analysis_df_sorted = analysis_df.sort_values(by='Absolute_SMI_TED_GWP_Error', ascending=False, na_position='last')

    # --- Display Top Errors ---
    print("\n--- Top 30 Molecules with Largest SMI-TED GWP100 Prediction Error ---")
    top_30_errors = analysis_df_sorted.head(30)
    display_cols = ['SMILES', actual_gwp_col, 'Predicted_Atkinson_GWP100', 'Predicted_corrected_GWP100', 
                   'Predicted_SMI_TED_GWP100', 'Absolute_SMI_TED_GWP_Error', 'Absolute_corrected_GWP_Error', 
                   'Absolute_Atkinson_GWP_Error']
    display_cols = [col for col in display_cols if col in top_30_errors.columns]

    if not top_30_errors.empty and 'Absolute_SMI_TED_GWP_Error' in top_30_errors.columns:
        print(top_30_errors.dropna(subset=['Absolute_SMI_TED_GWP_Error'])[display_cols].to_string(index=False, float_format='{:,.2f}'.format))
    else:
        print("No valid SMI-TED errors found to display.")

    # --- Save Final Results ---
    output_columns = [
        'SMILES',
        actual_gwp_col,
        'Predicted_Atkinson_kOH',
        'Predicted_corrected_kOH',
        'Predicted_SMI_TED_kOH',
        'Predicted_RF',
        'Predicted_Atkinson_GWP100',
        'Predicted_corrected_GWP100',
        'Predicted_SMI_TED_GWP100',
        'Absolute_Atkinson_GWP_Error',
        'Absolute_corrected_GWP_Error',
        'Absolute_SMI_TED_GWP_Error',
    ]

    output_columns = [col for col in output_columns if col in analysis_df_sorted.columns]
    final_output_df = analysis_df_sorted[output_columns]

    output_csv = os.path.join(save_folder, "gwp100_predictions_three_methods.csv")
    print(f"Saving final predictions to: {output_csv}")
    final_output_df.to_csv(output_csv, index=False, float_format='%.5g')
    print("Predictions saved successfully.")

    print("\nPrediction script finished (Three methods: Atkinson, Atkinson+SMI-TED, SMI-TED Direct).") 