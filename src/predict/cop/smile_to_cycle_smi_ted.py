import sys
import os
import shutil
import argparse
from src.predict.load import load_nn_model_and_scaler

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.smi_ted.smi_ted_light.load import load_smi_ted

simulation_dir = os.path.join(script_dir, 'simulation')
if simulation_dir not in sys.path:
    sys.path.insert(0, simulation_dir)
    
features_dir = os.path.join(script_dir, 'prediction', 'thermo_properties')
if features_dir not in sys.path:
    sys.path.insert(0, features_dir)

nasa_poly_dir = os.path.join(script_dir, 'prediction', 'nasa_polynomials')
if nasa_poly_dir not in sys.path:
    sys.path.insert(0, nasa_poly_dir)

import joblib
from rdkit import Chem 
from rdkit.Chem import Descriptors
import CoolProp.CoolProp as CP
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import torch


from departure import calculate_real_fluid_properties

from calculate_saturation_dome import (
    calculate_saturation_dome_pr,
    calculate_reference_offsets
)

from simulate_vcc_nasa import (
    calculate_cycle_coolprop_temp,
    calculate_cycle_pr_nasa_temp,
)

def predict_single_property_nn(model_pt_path, smiles_string, property_name, device,
                               default_smi_ted_version='v1'):
    mol = Chem.MolFromSmiles(smiles_string)
    if mol is None:
        print(f"Error: Invalid SMILES string provided for {property_name} prediction: {smiles_string}")
        return np.nan

    model, scaler, hparams = load_nn_model_and_scaler(
        model_pt_path,
        property_name_for_scaler=property_name,
        device=device,
        default_smi_ted_version=default_smi_ted_version,
        default_n_output=1 # Single properties expect 1 output
    )

    if model is None:
        print(f"Failed to load model for {property_name}. Cannot predict.")
        return np.nan
    
    # For single property, scaler should be an object or None, not a list.
    if isinstance(scaler, list):
        print(f"  Warning: Expected a single scaler for '{property_name}', but got a list. Using the first scaler if available, or None.")
        scaler = scaler[0] if scaler else None

    smiles_input = [smiles_string]
    scaled_prediction_np = np.array([[np.nan]])

    try:
        with torch.no_grad():
            embeddings = model.extract_embeddings(smiles_input)
            scaled_prediction_tensor = model.net(embeddings)
            scaled_prediction_np = scaled_prediction_tensor.cpu().numpy()
    except Exception as e:
        print(f"Error during model prediction for {property_name} ({smiles_string}): {e}")
        return np.nan

    if scaled_prediction_np.shape[1] != 1:
        print(f"  Warning: Model for {property_name} output {scaled_prediction_np.shape[1]} values, expected 1. Using the first value.")
        if scaled_prediction_np.shape[1] > 0:
            scaled_prediction_np = scaled_prediction_np[:, 0:1]
        else:
            print(f"  Error: Model for {property_name} produced no output values.")
            return np.nan

    final_prediction_val = scaled_prediction_np[0, 0]

    if scaler:
        try:
            original_scale_prediction_np = scaler.inverse_transform(scaled_prediction_np)
            final_prediction_val = original_scale_prediction_np[0, 0]
            print(f"  Predicted {property_name} (scaled): {scaled_prediction_np[0,0]:.4f}, Unscaled: {final_prediction_val:.4f}")
        except Exception as e:
            print(f"  Error during inverse_transform for {property_name} with scaler {scaler}: {e}")
            print(f"  Prediction before attempting unscaling was: {scaled_prediction_np[0,0]}")
            final_prediction_val = scaled_prediction_np[0,0] # Fallback to scaled
            print(f"  Returning scaled value {final_prediction_val:.4f} for {property_name} due to unscaling error.")
    else:
        print(f"  Predicted {property_name} (no scaler applied): {final_prediction_val:.4f}")
        if getattr(hparams, 'scale_targets', False):
            print(f"  Warning: Prediction for {property_name} was expected to be scaled, but no scaler was applied/found.")

    return final_prediction_val


def predict_nasa_coeffs_nn(nasa_model_pt_path, smiles_string, device, default_smi_ted_version='v1'):
    mol = Chem.MolFromSmiles(smiles_string)
    if mol is None:
        print(f"Error: Invalid SMILES string provided for NASA prediction: {smiles_string}")
        return None

    # NASA models output 7 coefficients. n_output in hparams should reflect this.
    # default_n_output=7 is a hint if hparams doesn't specify n_output.
    model, scalers, hparams = load_nn_model_and_scaler(
        nasa_model_pt_path,
        property_name_for_scaler="nasa_polynomials",
        device=device,
        default_smi_ted_version=default_smi_ted_version,
        default_n_output=7 # Crucial hint for expected number of outputs
    )

    if model is None:
        print("Failed to load NASA model. Cannot predict.")
        return None

    actual_n_output = getattr(hparams, 'n_output', 7) # Get the true n_output

    smiles_input = [smiles_string]
    predicted_coeffs_scaled_np = np.empty((1, actual_n_output)) 
    predicted_coeffs_scaled_np[:] = np.nan

    try:
        with torch.no_grad():
            embeddings = model.extract_embeddings(smiles_input)
            predicted_coeffs_tensor = model.net(embeddings)
            predicted_coeffs_scaled_np = predicted_coeffs_tensor.cpu().numpy() # Shape (1, actual_n_output)
    except Exception as e:
        print(f"Error during NASA model prediction ({smiles_string}): {e}")
        return None

    if predicted_coeffs_scaled_np.shape[1] != actual_n_output:
        print(f"  Error: NASA model output {predicted_coeffs_scaled_np.shape[1]} coefficients, expected {actual_n_output} based on hparams/default.")
        return None
    
    # For NASA, we typically expect 7 coefficients to be used later.
    # If actual_n_output from model/hparams is different, this might need adjustment.
    # For now, we'll proceed assuming the first 7 are the target if actual_n_output >= 7.
    num_coeffs_to_process = min(actual_n_output, 7)


    predicted_coeffs_flat_np = predicted_coeffs_scaled_np[0, :num_coeffs_to_process].copy() # Work with a 1D array of relevant size

    if scalers:
        unscaled_coeffs = np.zeros(num_coeffs_to_process)
        try:
            if isinstance(scalers, list): # Individual scalers
                if len(scalers) >= num_coeffs_to_process and all(s is not None for s in scalers[:num_coeffs_to_process]):
                    print("  Applying list of individual scalers for NASA coeffs...")
                    for i in range(num_coeffs_to_process):
                        val_scaled_i = predicted_coeffs_scaled_np[0, i].reshape(1, 1) # Scaler expects 2D
                        unscaled_coeffs[i] = scalers[i].inverse_transform(val_scaled_i)[0, 0]
                    predicted_coeffs_flat_np = unscaled_coeffs
                    print(f"  Predicted NASA coeffs (scaled, first {num_coeffs_to_process}): {predicted_coeffs_scaled_np[0, :num_coeffs_to_process]}, Unscaled: {predicted_coeffs_flat_np}")
                else:
                    raise ValueError(f"Mismatch or None in scaler list for NASA. Expected {num_coeffs_to_process} scalers, got {len(scalers)} with some potentially None.")
            else: # Single group scaler
                print("  Applying single group scaler for NASA coeffs...")
                # Group scaler expects (n_samples, n_features)
                # If it was trained on num_coeffs_to_process features:
                reshaped_for_scaler = predicted_coeffs_scaled_np[0, :num_coeffs_to_process].reshape(1, -1)
                unscaled_group = scalers.inverse_transform(reshaped_for_scaler)
                predicted_coeffs_flat_np = unscaled_group[0]
                print(f"  Predicted NASA coeffs (scaled, first {num_coeffs_to_process}): {predicted_coeffs_scaled_np[0, :num_coeffs_to_process]}, Unscaled: {predicted_coeffs_flat_np}")

        except Exception as e:
            print(f"  Error during NASA inverse_transform: {e}")
            print(f"  NASA Prediction (first {num_coeffs_to_process} scaled) before attempting unscaling was: {predicted_coeffs_scaled_np[0, :num_coeffs_to_process]}")
            # Fallback to scaled values if unscaling fails for any reason
            predicted_coeffs_flat_np = predicted_coeffs_scaled_np[0, :num_coeffs_to_process].copy()
            print(f"  Returning scaled NASA coeffs (first {num_coeffs_to_process}) due to unscaling error.")
    else:
        print(f"  Predicted NASA coeffs (no scaler applied, first {num_coeffs_to_process}): {predicted_coeffs_flat_np}")
        if getattr(hparams, 'scale_targets', False):
            print(f"  Warning: NASA predictions were expected to be scaled, but no scaler(s) were applied/found.")

    # Ensure we have 7 coefficients for the dictionary, padding with NaN or erroring if not enough.
    # The original code hardcodes usage of 7.
    final_coeffs_for_dict = np.full(7, np.nan)
    coeffs_to_take = min(len(predicted_coeffs_flat_np), 7)
    final_coeffs_for_dict[:coeffs_to_take] = predicted_coeffs_flat_np[:coeffs_to_take]

    if coeffs_to_take < 7:
        print(f"  Warning: Processed {coeffs_to_take} coefficients, but 7 are typically used for NASA dict. Remaining will be NaN.")


    nasa_coeffs_low = final_coeffs_for_dict[0:7] # Will take up to 7, padded with NaN if fewer
    nasa_coeffs_high = nasa_coeffs_low # As per original code
    nasa_T_params = tuple([10, 400, 3000])

    predicted_nasa_coeffs_dict = {
        'low': np.array(nasa_coeffs_low),
        'high': np.array(nasa_coeffs_high),
        'T_params': np.array(nasa_T_params),
    }
    print("  Formatted NASA coefficients for dictionary.")
    return predicted_nasa_coeffs_dict

def calculate_dome_metrics(h_liq_cp_kg, h_vap_cp_kg, h_liq_pr_kg, h_vap_pr_kg):
    """Calculates Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and 
    Normalized Root Mean Squared Error (NRMSE) for the latent heat of vaporization.

    The comparison is made between latent heats derived from CoolProp data and
    those from a Peng-Robinson (PR) based model. NRMSE is normalized by the
    mean of the CoolProp latent heat values.

    Args:
        h_liq_cp_kg (np.ndarray): Array of saturated liquid enthalpies from CoolProp (kJ/kg).
        h_vap_cp_kg (np.ndarray): Array of saturated vapor enthalpies from CoolProp (kJ/kg).
        h_liq_pr_kg (np.ndarray): Array of saturated liquid enthalpies from PR model (kJ/kg).
        h_vap_pr_kg (np.ndarray): Array of saturated vapor enthalpies from PR model (kJ/kg).
                                  These arrays are expected to correspond to the same
                                  temperature points or conditions.

    Returns:
        tuple[float, float, float]: A tuple containing:
            - mse (float): Mean Squared Error of the latent heats.
            - rmse (float): Root Mean Squared Error of the latent heats.
            - nrmse (float): Normalized Root Mean Squared Error of the latent heats.
            Returns (np.nan, np.nan, np.nan) if calculation is not possible due to
            insufficient valid data points (less than 2) or other errors.
    """
    mse = np.nan
    rmse = np.nan
    nrmse = np.nan
    try:
        # Ensure inputs are numpy arrays
        h_liq_cp = np.array(h_liq_cp_kg)
        h_vap_cp = np.array(h_vap_cp_kg)
        h_liq_pr = np.array(h_liq_pr_kg)
        h_vap_pr = np.array(h_vap_pr_kg)

        # Calculate latent heats (kJ/kg)
        delta_h_cp = (h_vap_cp - h_liq_cp)
        delta_h_pr = (h_vap_pr - h_liq_pr)

        # Find where *both* latent heats are valid numbers
        valid_mask = np.isfinite(delta_h_cp) & np.isfinite(delta_h_pr)

        num_valid_points = np.sum(valid_mask)

        if num_valid_points < 2: # Need at least 2 points for meaningful MSE/RMSE/NRMSE
            # print("Warning: Less than 2 valid common points for MSE calculation.")
            return mse, rmse, nrmse # Return NaNs

        # Calculate MSE using only valid points
        squared_errors = (delta_h_pr[valid_mask] - delta_h_cp[valid_mask])**2
        mse = np.mean(squared_errors)

        # Calculate RMSE and NRMSE if MSE is valid
        if np.isfinite(mse):
            rmse = np.sqrt(mse)
            # Calculate mean of the *actual* (CoolProp) values used in the comparison
            mean_delta_h_cp_valid = np.mean(delta_h_cp[valid_mask])

            # Avoid division by zero or near-zero
            if abs(mean_delta_h_cp_valid) > 1e-9: # Use a small threshold
                 nrmse = rmse / abs(mean_delta_h_cp_valid) # Often expressed as positive fraction
            # else: NRMSE remains NaN if mean is too small

        return mse, rmse, nrmse

    except Exception as e:
        print(f"Error during MSE/RMSE/NRMSE calculation: {e}")
        return mse, rmse, nrmse # Return NaNs on error


def smiles_molar_mass(smiles_string):
    """
    Calculate the molar mass of a compound from its SMILES string.
    Uses RDKit to parse the SMILES and calculate the molar mass.
    
    Args:
        smiles_string (str): The SMILES string of the molecule.
    
    Returns:
        float: Molar mass in kg/mol.
    """
    mol = Chem.MolFromSmiles(smiles_string)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles_string}")
        
    # Calculate molecular weight in g/mol using the correct function
    MM = Descriptors.ExactMolWt(mol)
    
    # Convert from g/mol to kg/mol
    MM_kg_per_mol = MM * 0.001
        
    return MM_kg_per_mol

if __name__ == "__main__":
    """
    Main execution script for predicting refrigerant thermodynamic properties from a SMILES string,
    using machine learning models, simulating a Vapor Compression Cycle (VCC),
    and visualizing results on an interactive P-H diagram.
    """
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # --- Variables to Edit ---
    Tc_model_path = "smi_ted_checkpoints/ckpt_tc_model/20250603_215712/smi-ted-Light-Finetune_seed1117480323_critical_temperature_epoch=65_FINAL_trainloss=0.0517.pt"
    Pc_model_path = "smi_ted_checkpoints/ckpt_pc_model/20250603_215808/smi-ted-Light-Finetune_seed3513356990_critical_pressure_epoch=65_FINAL_trainloss=0.059.pt"
    omega_model_path = "smi_ted_checkpoints/ckpt_omega_model/20250604_001520/smi-ted-Light-Finetune_seed3820006382_omega_epoch=65_FINAL_trainloss=0.0712.pt"
    nasa_model_path = "smi_ted_checkpoints/ckpt_nasa_model/20250604_001604/smi-ted-Light-Finetune_seed713240205_nasa_polynomials_epoch=65_FINAL_trainloss=0.0887.pt"
    
    smiles_to_predict = "CCC" #Propylene (R-1270) Hydrocarbon refrigerant
    MM = smiles_molar_mass(smiles_to_predict) # Molar Mass in g/mol
    print(f'Calculated Molar Mass: {MM} kg/mol')


    # --- Predict Critical Properties using NN Models ---
    print(f"\n--- Predicting Properties for {smiles_to_predict} using NN Models ---")
    # Assuming SMI-TED Light (v1) for these properties, adjust if needed
    predicted_Tc = predict_single_property_nn(Tc_model_path, smiles_to_predict, "Tc", device, default_smi_ted_version='v1')
    predicted_Pc = predict_single_property_nn(Pc_model_path, smiles_to_predict, "Pc", device, default_smi_ted_version='v1')
    predicted_w = predict_single_property_nn(omega_model_path, smiles_to_predict, "omega", device, default_smi_ted_version='v1')

    T_min_for_domes = 20
    if any(np.isnan([predicted_Tc, predicted_Pc, predicted_w])):
        print("\nError: One or more critical property predictions failed. Exiting.")
        sys.exit(1)
        
    """
        
    print(f'\nSuccessfully Predicted Properties with NN:')
    print(f'  Predicted Tc: {predicted_Tc:.2f} K)')
    print(f'  Predicted Pc: {predicted_Pc:.2f} Pa)')
    print(f'  Predicted w: {predicted_w:.4f})')
    print("-------------------------")
    """
    
    # --- Predict NASA Coefficients using NN Model ---
    # The nasa_model_path provided seems to be 'SMI-TED Light', so 'v1' is a good default.
    raw_nasa_coeffs_dict = predict_nasa_coeffs_nn(nasa_model_path, smiles_to_predict, device, default_smi_ted_version='v1')

    if raw_nasa_coeffs_dict is None:
        print("\nError: NASA coefficient prediction failed. Exiting.")
        sys.exit(1)

    """
    print(f'\nRaw Predicted NASA Coefficients (Tmid={raw_nasa_coeffs_dict["T_params"][1]:.1f} K):')
    print(f"  Low: {raw_nasa_coeffs_dict['low']}")
    print(f"  High: {raw_nasa_coeffs_dict['high']}")
    """
    final_nasa_coeffs_dict = raw_nasa_coeffs_dict
        
    # Store necessary parameters in a dict for passing around
    param_dict = {
        'Tc': predicted_Tc, 'Pc': predicted_Pc, 'omega': predicted_w,
        'nasa_coeffs_low': final_nasa_coeffs_dict['low'],
        'nasa_coeffs_high': final_nasa_coeffs_dict['high'],
        'nasa_T_params': final_nasa_coeffs_dict['T_params'],
        'MM': MM
    }
    
    h_offset, s_offset = calculate_reference_offsets(param_dict)
    param_dict['h_offset'] = h_offset
    param_dict['s_offset'] = s_offset
    print(f"Reference state offsets: h_offset={h_offset:.3f} J/mol, s_offset={s_offset:.3f} J/mol-K")
    
    print("Pre-calculating saturation dome data...")

    results = calculate_saturation_dome_pr(
        param_dict['Tc'], param_dict['Pc'], param_dict['omega'], T_min_for_domes, param_dict, h_offset, s_offset
    )
    
    (pressures_sat_pr_pa, h_liq_pr_mol, h_vap_pr_mol, s_liq_pr_mol, s_vap_pr_mol, v_vap_pr_mol, temps) = results


    # Store PR dome results in a dictionary for easier passing
    dome_data_pr = {
        'pressures_sat_pr': pressures_sat_pr_pa,
        'h_liq_pr': h_liq_pr_mol, 'h_vap_pr': h_vap_pr_mol,
        's_liq_pr': s_liq_pr_mol, 's_vap_pr': s_vap_pr_mol,
        'v_vap_pr': v_vap_pr_mol,
        'temps': temps,
    }
    print("Dome calculation successful.")
        
    valid_p_mask = np.isfinite(pressures_sat_pr_pa)
    P_pr_for_limits = np.sort(pressures_sat_pr_pa[valid_p_mask])

    # --- Plotting Setup ---
    fig, ax = plt.subplots(figsize=(10, 8)) # Increased height slightly
    plt.subplots_adjust(left=0.1, bottom=0.35) # More space for 2 COP texts + sliders

    # PR+NASA Dome (Mass Basis)
    mask_pr_dome = np.isfinite(h_liq_pr_mol) & np.isfinite(h_vap_pr_mol) & np.isfinite(pressures_sat_pr_pa)
    h_liq_pr_kg = h_liq_pr_mol[mask_pr_dome] / MM / 1000 # kJ/kg
    h_vap_pr_kg = h_vap_pr_mol[mask_pr_dome] / MM / 1000 # kJ/kg
    p_pr_MPa = pressures_sat_pr_pa[mask_pr_dome] / 1e6  # MPa
    ax.plot(h_liq_pr_kg, p_pr_MPa, 'r-', lw=1.5, label=f'PR+NASA Sat. Liq.')
    ax.plot(h_vap_pr_kg, p_pr_MPa, 'r-', lw=1.5, label=f'PR+NASA Sat. Vap.')

    # Plot Critical Points
    try: # Recalculate PR critical H on molar basis first
        crit_results_pr = calculate_real_fluid_properties(T=predicted_Tc, P=predicted_Pc, **param_dict) # Pass params needed
        Hc_pr_mol = crit_results_pr['h'] # J/mol
        Hc_pr_kg = Hc_pr_mol / MM / 1000 if not np.isnan(Hc_pr_mol) else np.nan # kJ/kg
    except Exception: Hc_pr_kg = np.nan
    if not np.isnan(Hc_pr_kg): ax.plot(Hc_pr_kg, predicted_Pc/1e6, 'ro', markersize=7, label='PR+NASA Crit Pt')

    # --- Initial Cycle Plot ---
    t_evap_init_c = 10  # °C
    t_cond_init_c = 40   # °C
    t_evap_init_k = t_evap_init_c + 273.15
    t_cond_init_k = t_cond_init_c + 273.15

    h_pr_init, p_pr_init, cop_pr_init, q_vol_pr_init = calculate_cycle_pr_nasa_temp(t_evap_init_k, t_cond_init_k, param_dict, dome_data_pr)

    # Plot initial cycle
    line_pr, = ax.plot(h_pr_init if h_pr_init is not None else [], p_pr_init if p_pr_init is not None else [], 'rs-', markersize=5, lw=1.5, label='VCC PR+NASA')

    # COP Text
    cop_text_pr = ax.text(0.15, 0.85, f'COP PR = {cop_pr_init:.2f}' if not np.isnan(cop_pr_init) else 'COP PR = Err', transform=ax.transAxes, fontsize=11, bbox=dict(boxstyle='round,pad=0.3', fc='lightcoral', alpha=0.7))
    
    # Q_vol Text
    q_vol_text_pr = ax.text(0.15, 0.78, f'Q_vol PR = {q_vol_pr_init:.2f} MJ/m³' if not np.isnan(q_vol_pr_init) else 'Q_vol PR = Err', transform=ax.transAxes, fontsize=11, bbox=dict(boxstyle='round,pad=0.3', fc='lightgreen', alpha=0.7))
    
    #Plotting the T_mid isotherm to look if there is a discontinuity
    T_mid_to_plot = param_dict['nasa_T_params'][1]
    print(f"\nCalculating Tmid isotherm for T = {T_mid_to_plot:.2f} K using PR+NASA model...")

    T_mid_to_plot = param_dict['nasa_T_params'][1]
    print(f"\nPlotting two-phase line for Tmid = {T_mid_to_plot:.2f} K using PR+NASA dome data...")

    try:
        # Find the index in the pre-calculated dome data closest to Tmid
        temp_diff = np.abs(dome_data_pr['temps'] - T_mid_to_plot)

        # Check if any valid temperatures exist before finding index
        if not np.all(np.isnan(temp_diff)):
             idx_mid = np.nanargmin(temp_diff) # Use nanargmin to handle potential NaNs

             # Check if the closest temperature is reasonably close (e.g., within 1K)
             if temp_diff[idx_mid] < 1.0:
                 P_mid_Pa = dome_data_pr['pressures_sat_pr'][idx_mid]
                 h_liq_mid_mol = dome_data_pr['h_liq_pr'][idx_mid]
                 h_vap_mid_mol = dome_data_pr['h_vap_pr'][idx_mid]

                 # Check if data is valid before plotting
                 if not np.isnan(P_mid_Pa) and not np.isnan(h_liq_mid_mol) and not np.isnan(h_vap_mid_mol):
                     # Convert to plot units
                     P_mid_MPa = P_mid_Pa / 1e6
                     h_liq_mid_kg = h_liq_mid_mol / MM / 1000
                     h_vap_mid_kg = h_vap_mid_mol / MM / 1000

                     # Plot the horizontal line segment across the dome
                     ax.plot([h_liq_mid_kg, h_vap_mid_kg], [P_mid_MPa, P_mid_MPa],
                             color='darkorange', linestyle='--', linewidth=1.5, marker='|', markersize=8,
                             label=f'Tmid = {T_mid_to_plot:.0f} K (PR+NASA Sat)')
                     print(f"Plotted Tmid two-phase line at P={P_mid_MPa:.3f} MPa from h={h_liq_mid_kg:.1f} to {h_vap_mid_kg:.1f} kJ/kg.")
                     ax.legend(loc='lower right', fontsize=9) # Update legend
                 else:
                     print("Warning: NaN data found for Tmid point in saturation dome arrays.")
             else:
                 print(f"Warning: Could not find temperature close enough to Tmid ({T_mid_to_plot:.2f} K) in dome data. Closest: {dome_data_pr['temps'][idx_mid]:.2f} K.")
        else:
             print("Warning: All dome temperatures are NaN, cannot plot Tmid line.")

    except Exception as e:
        print(f"An error occurred during Tmid two-phase line plotting: {e}")
    
    # Plot Formatting
    ax.set_xlabel('Enthalpy (kJ/kg)', fontsize=12)
    ax.set_ylabel('Pressure (MPa)', fontsize=12)
    ax.set_yscale('log')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_ylim(max(0.001, p_pr_MPa[0] * 0.9) if len(p_pr_MPa)>0 else 0.01, predicted_Pc/1e6 * 1.2)
    plt.show()
    plt.savefig(f'vcc_comparison_plot_{smiles_to_predict}.png', dpi=300, bbox_inches='tight')
