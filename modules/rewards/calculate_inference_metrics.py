import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import sys
import os
import concurrent.futures
from functools import partial
from typing import Union, Tuple, List, Dict
import pandas as pd
from tqdm import tqdm

current_script_file_path = os.path.abspath(__file__)
project_root_dir = os.path.abspath(os.path.join(current_script_file_path, '..', '..', '..'))
src_predict_cop_dir = os.path.join(project_root_dir, 'src', 'predict', 'cop')
src_predict_gwp_dir = os.path.join(project_root_dir, 'src', 'predict', 'gwp')

# 1. Add project root to sys.path
if project_root_dir not in sys.path:
    sys.path.insert(0, project_root_dir)

# 2. Add src/predict/cop/ to sys.path
if src_predict_cop_dir not in sys.path:
    sys.path.insert(0, src_predict_cop_dir)

# 4. Add GWP directories to sys.path
if src_predict_gwp_dir not in sys.path:
    sys.path.insert(0, src_predict_gwp_dir)

from src.predict.cop.calculate_saturation_dome import (
    calculate_saturation_dome_pr,
)
from src.predict.cop.simulate_vcc_nasa import (
    calculate_cycle_pr_nasa_temp, calculate_saturation_pressures_pr
)
from src.predict.cop.smile_to_cycle_smi_ted import load_nn_model_and_scaler
from src.predict.gwp.atkinson_gc import get_kOH_from_smiles

def calculate_gwp100_referenced(rf_ppb, koh_value, mw_value):
    """
    Calculates GWP100 relative to CO2 using physical properties.
    Based on : https://egusphere.copernicus.org/preprints/2025/egusphere-2024-3918/egusphere-2024-3918.pdf
    """
    # Constants
    C_OH = 1.0e6  # molecules cm^-3
    SECS_PER_YEAR = 365.25 * 24 * 3600
    MW_AIR_KG = 0.02896  # Molecular weight of dry air kg/mol
    MASS_ATM_KG = 5.14e18 # Dry mass of the atmosphere in kg (Myhre et al., 2013a)
    AGWP_CO2_100 = 9.0e-14  # W m^-2 yr kg^-1 (IPCC AR6)

    # --- Calculate Lifetime ---
    tau_atm_s = 1 / (koh_value * C_OH)
    tau_atm_yr = tau_atm_s / SECS_PER_YEAR

    # --- Calculate Lifetime Integral Term ---
    exp_term = np.exp(-100.0 / tau_atm_yr)
    lifetime_integral_term = tau_atm_yr * (1.0 - exp_term)

    # --- Calculate Radiative Efficiency in W m^-2 kg^-1 ---
    # Need MW in kg/mol for conversion factor
    mw_kg_mol = mw_value / 1000.0 # Convert g/mol to kg/mol

    # RE [W m^-2 kg^-1] = RE [W m^-2 ppb^-1] * (MW_air [kg/mol] / MW_X [kg/mol]) * 1e9
    re_kg = rf_ppb * (MW_AIR_KG / mw_kg_mol) / (MASS_ATM_KG * 1e-9)

    # --- Calculate AGWP_X(100) ---
    agwp_x_100 = re_kg * lifetime_integral_term

    # --- Calculate GWP100 ---
    gwp100 = agwp_x_100 / AGWP_CO2_100

    return gwp100

class InferenceMetrics:
    def __init__(self,
                 tc_model_path: str = "../../smi_ted_checkpoints/ckpt_tc_model/20250803_231115/smi-ted-Light-Finetune_seed4262025868_critical_temperature_epoch=65_FINAL_trainloss=0.0499.pt",
                 pc_model_path: str = "../../smi_ted_checkpoints/ckpt_pc_model/20250803_231735/smi-ted-Light-Finetune_seed2179361615_critical_pressure_epoch=65_FINAL_trainloss=0.0584.pt",
                 omega_model_path: str = "../../smi_ted_checkpoints/ckpt_omega_model/20250804_011541/smi-ted-Light-Finetune_seed2663178598_omega_epoch=65_FINAL_trainloss=0.0708.pt",
                 nasa_model_path: str = "../../smi_ted_checkpoints/ckpt_nasa_model/20250810_125331/smi-ted-Light-Finetune_seed1734870744_nasa_polynomials_epoch=65_FINAL_trainloss=0.0881.pt",
                 re_model_path: str = "../../smi_ted_checkpoints/ckpt_rf_model/20250804_013312/smi-ted-Light-Finetune_seed3388421693_RF_scaled_epoch=50_FINAL_trainloss=0.1117.pt",
                 lfl_model_path: str = "../../smi_ted_checkpoints/ckpt_lfl_model/20250804_013106/smi-ted-Light-Finetune_seed942834390_LFL_epoch=10_FINAL_trainloss=0.1157.pt",
                 device: str = 'cpu',
                 t_evap: float = 10,
                 t_cond: float = 40,
                 ):
        """
        Initializes the InferenceMetrics class.
        Models for Tc, Pc, omega, NASA coefficients, RE, and LFL are loaded here.
        """
        print("[+] Initializing InferenceMetrics...")
        self.device = device
        self.t_cond = t_cond + 273.15  # Convert to Kelvin
        self.t_evap = t_evap + 273.15  # Convert to Kelvin

        # --- Load Models ---
        print("  Loading Tc model...")
        self.tc_model, self.tc_scaler, self.tc_hparams = load_nn_model_and_scaler(
            tc_model_path, 'Tc', self.device, default_smi_ted_version='v1', default_n_output=1
        )
        print("  Loading Pc model...")
        self.pc_model, self.pc_scaler, self.pc_hparams = load_nn_model_and_scaler(
            pc_model_path, 'Pc', self.device, default_smi_ted_version='v1', default_n_output=1
        )
        print("  Loading omega model...")
        self.omega_model, self.omega_scaler, self.omega_hparams = load_nn_model_and_scaler(
            omega_model_path, 'omega', self.device, default_smi_ted_version='v1', default_n_output=1
        )
        print("  Loading NASA model...")
        self.nasa_model, self.nasa_scalers, self.nasa_hparams = load_nn_model_and_scaler(
            nasa_model_path, "nasa_polynomials", self.device, default_smi_ted_version="v1", default_n_output=7
        )
        
        print("  Loading Radiative Efficiency (RE) model...")
        self.re_model, self.re_scaler, self.re_hparams = load_nn_model_and_scaler(
            re_model_path, 'RF_scaled', self.device, default_smi_ted_version='v1', default_n_output=1
        )

        print("  Loading LFL model...")
        self.lfl_model, self.lfl_scaler, self.lfl_hparams = load_nn_model_and_scaler(
            lfl_model_path, 'LFL', self.device, default_smi_ted_version='v1', default_n_output=1
        )

        if not all([self.tc_model, self.pc_model, self.omega_model, self.nasa_model, self.re_model, self.lfl_model]):
            raise ValueError("One or more models failed to load. InferenceMetrics cannot function.")

        print("[+] InferenceMetrics initialized successfully with all models loaded.")
        
    def _predict_single_property(self, model, scaler, smiles_string, property_name):

        smiles_input = [smiles_string]
        with torch.no_grad():
            embeddings = model.extract_embeddings(smiles_input)
            target_device = next(model.parameters()).device 
            embeddings = embeddings.to(target_device) 
            scaled_prediction_tensor = model.net(embeddings)
            scaled_prediction_np = scaled_prediction_tensor.cpu().numpy()

        if scaled_prediction_np.shape[1] == 0: return np.nan
        final_prediction_val = scaled_prediction_np[0, 0]

        if scaler:
            try:
                original_scale_prediction_np = scaler.inverse_transform(scaled_prediction_np)
                final_prediction_val = original_scale_prediction_np[0, 0]
            except Exception:
                print(f"Warning: Unscaling failed for {property_name}. Using scaled value: {final_prediction_val:.4f}")
        return final_prediction_val

    def _predict_nasa_coeffs(self, model, scalers, hparams, smiles_string):

        actual_n_output = getattr(hparams, 'n_output', 7)
        smiles_input = [smiles_string]
        try:
            with torch.no_grad():
                embeddings = model.extract_embeddings(smiles_input)
                predicted_coeffs_tensor = model.net(embeddings)
                predicted_coeffs_scaled_np = predicted_coeffs_tensor.cpu().numpy()
        except Exception: return None

        if predicted_coeffs_scaled_np.shape[1] != actual_n_output: return None
        num_coeffs_to_process = min(actual_n_output, 7)
        predicted_coeffs_flat_np = predicted_coeffs_scaled_np[0, :num_coeffs_to_process].copy()

        if scalers:
            unscaled_coeffs = np.zeros(num_coeffs_to_process)
            try:
                if isinstance(scalers, list):
                    if len(scalers) >= num_coeffs_to_process and all(s is not None for s in scalers[:num_coeffs_to_process]):
                        for i in range(num_coeffs_to_process):
                            val_scaled_i = predicted_coeffs_scaled_np[0, i].reshape(1, 1)
                            unscaled_coeffs[i] = scalers[i].inverse_transform(val_scaled_i)[0, 0]
                        predicted_coeffs_flat_np = unscaled_coeffs
                    else: raise ValueError("Scaler list mismatch for NASA.")
                else: # Single group scaler
                    reshaped_for_scaler = predicted_coeffs_scaled_np[0, :num_coeffs_to_process].reshape(1, -1)
                    unscaled_group = scalers.inverse_transform(reshaped_for_scaler)
                    predicted_coeffs_flat_np = unscaled_group[0]
            except Exception as e:
                print(f"Warning: NASA unscaling failed: {e}. Using scaled values.")
                predicted_coeffs_flat_np = predicted_coeffs_scaled_np[0, :num_coeffs_to_process].copy()

        final_coeffs_for_dict = np.full(7, np.nan)
        coeffs_to_take = min(len(predicted_coeffs_flat_np), 7)
        final_coeffs_for_dict[:coeffs_to_take] = predicted_coeffs_flat_np[:coeffs_to_take]

        return {
            'low': final_coeffs_for_dict, 
            'high': final_coeffs_for_dict,
            'T_params': np.array(getattr(hparams, 'T_params', [10, 400, 3000])),
        }

    def _predict_properties_parallel(self, smiles_string: str):
        """
        Predict all properties (Tc, Pc, omega, NASA coeffs, LFL) in parallel.
        This can significantly speed up inference when using multiple models.
        """
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            # Submit all prediction tasks
            tc_future = executor.submit(self._predict_single_property, 
                                      self.tc_model, self.tc_scaler, smiles_string, "Tc")
            pc_future = executor.submit(self._predict_single_property, 
                                      self.pc_model, self.pc_scaler, smiles_string, "Pc")
            omega_future = executor.submit(self._predict_single_property, 
                                        self.omega_model, self.omega_scaler, smiles_string, "omega")
            nasa_future = executor.submit(self._predict_nasa_coeffs, 
                                        self.nasa_model, self.nasa_scalers, self.nasa_hparams, smiles_string)
            lfl_future = executor.submit(self._predict_single_property,
                                       self.lfl_model, self.lfl_scaler, smiles_string, "LFL")
            
            # Collect results
            predicted_Tc = tc_future.result()
            predicted_Pc = pc_future.result()
            predicted_w = omega_future.result()
            nasa_coeffs_dict = nasa_future.result()
            predicted_lfl = lfl_future.result()
            
        return predicted_Tc, predicted_Pc, predicted_w, nasa_coeffs_dict, predicted_lfl

    def __call__(self, smiles_string: str) -> Dict[str, float]:
        """
        Calculates comprehensive metrics for a given SMILES string.
        Returns a dictionary with COP, GWP, and all thermodynamic properties.
        """
        print(f'Calculating comprehensive metrics for SMILES: {smiles_string}')
        
        # Initialize result dictionary
        result = {
            'smiles': smiles_string,
            'cop': np.nan,
            'predicted_Tc': np.nan,
            'predicted_Pc': np.nan,
            'predicted_omega': np.nan,
            'p_evap_pa': np.nan,
            'p_cond_pa': np.nan,
            'pred_re': np.nan,
            'pred_koh': np.nan,
            'gwp100': np.nan,
            'pred_lfl_vol_percent': np.nan,
            'pred_lfl_kg_m3': np.nan,
            'success': False
        }
        
        # Check SMILES validity
        mol = Chem.MolFromSmiles(smiles_string)
        if mol is None:
            print(f"Invalid SMILES string: {smiles_string}")
            return result
        
        try:
            # 1. Predict all thermodynamic properties in parallel
            predicted_Tc, predicted_Pc, predicted_w, nasa_coeffs_dict, predicted_lfl = self._predict_properties_parallel(smiles_string)
            print(f'Predicted Tc: {predicted_Tc:.4f}, Pc: {predicted_Pc:.4f}, omega: {predicted_w:.4f}')
            
            result['predicted_Tc'] = predicted_Tc
            result['predicted_Pc'] = predicted_Pc
            result['predicted_omega'] = predicted_w
            
            # 2. Calculate COP
            MM = Descriptors.ExactMolWt(mol) / 1000.0 # kg/mol (RDKit's ExactMolWt is g/mol)

            param_dict = {
                'Tc': predicted_Tc, 'Pc': predicted_Pc, 'omega': predicted_w,
                'nasa_coeffs_low': nasa_coeffs_dict['low'],
                'nasa_coeffs_high': nasa_coeffs_dict['high'],
                'nasa_T_params': nasa_coeffs_dict['T_params'],
                'MM': MM
            }

            h_offset, s_offset = 0.0, 0.0  # Default offsets
            param_dict['h_offset'] = h_offset
            param_dict['s_offset'] = s_offset
            
            T_min_dome = 40
            
            dome_results_pr = calculate_saturation_dome_pr(
                predicted_Tc, predicted_Pc, predicted_w, T_min_dome, param_dict,
                h_offset, s_offset
            )
            
            (P_sat_pr_pa, h_liq_pr_mol, h_vap_pr_mol, s_liq_pr_mol, s_vap_pr_mol, v_vap_pr_mol, temps_pr) = dome_results_pr
            
            dome_data_pr_for_cycle = {
                'pressures_sat_pr': P_sat_pr_pa,
                'h_liq_pr': h_liq_pr_mol,        
                'h_vap_pr': h_vap_pr_mol,        
                's_liq_pr': s_liq_pr_mol,         
                's_vap_pr': s_vap_pr_mol,         
                'v_vap_pr': v_vap_pr_mol,
                'temps': temps_pr,    
            }
            
            p_evap_pa, p_cond_pa = calculate_saturation_pressures_pr(
                self.t_evap, self.t_cond, dome_data_pr_for_cycle
            )
            
            result['p_evap_pa'] = p_evap_pa
            result['p_cond_pa'] = p_cond_pa
            
            _, _, cop_pr_calc, q_vol_pr_calc = calculate_cycle_pr_nasa_temp(
                self.t_evap, self.t_cond, param_dict, dome_data_pr_for_cycle 
            )
            
            print(f'Calculated COP (PR): {cop_pr_calc:.4f}')
            if cop_pr_calc is not None and not np.isnan(cop_pr_calc):
                result['cop'] = cop_pr_calc
            else:
                print("Warning: COP calculation failed or returned NaN.")
            
            print(f'Calculated Q_vol (PR): {q_vol_pr_calc:.4f}')
            if q_vol_pr_calc is not None and not np.isnan(q_vol_pr_calc):
                result['q_vol'] = q_vol_pr_calc
            else:
                print("Warning: Q_vol calculation failed or returned NaN.")
                result['q_vol'] = np.nan
            
            # 3. Calculate GWP-related properties
            if not np.isnan(MM):
                # Predict radiative efficiency
                predicted_re = self._predict_single_property(self.re_model, self.re_scaler, smiles_string, "RE")
                result['pred_re'] = predicted_re
                
                if not np.isnan(predicted_re):
                    # Get k(OH) using Atkinson group contribution
                    baseline_koh = get_kOH_from_smiles(smiles_string)
                    if baseline_koh == 0:
                        baseline_koh = 1e-20  # Small constant if no reaction
                    
                    result['pred_koh'] = baseline_koh
                    
                    print(f'Predicted RE: {predicted_re:.4f}, k(OH): {baseline_koh:.2e}')
                    
                    # Calculate GWP100
                    # Note: calculate_gwp100_referenced expects MW in g/mol, but MM is in kg/mol
                    mw_g_mol = MM * 1000.0  # Convert kg/mol to g/mol
                    gwp100 = calculate_gwp100_referenced(predicted_re, baseline_koh, mw_g_mol)
                    result['gwp100'] = gwp100
                    
                    print(f'Calculated GWP100: {gwp100:.4f}')
                else:
                    print(f"Failed to predict radiative efficiency for: {smiles_string}")
            else:
                print(f"Failed to calculate molecular weight for: {smiles_string}")
            
            # 4. Calculate LFL-related properties
            result['pred_lfl_vol_percent'] = predicted_lfl
            
            if not np.isnan(predicted_lfl) and not np.isnan(MM):
                # Convert LFL from volume percent to kg/m³
                pressure_pascal = 101325.0  # Standard atmospheric pressure in Pa
                temperature_kelvin = 298.15  # Standard room temperature in K
                R = 8.314  # Ideal Gas Constant in J/(mol·K)
                
                molar_mass_fuel_g_mol = MM * 1000.0  # Convert back to g/mol
                
                # Conversions to kg.m-3 for ashrae standard
                lfl_vol_fraction = predicted_lfl / 100.0  # Convert % to fraction
                molar_mass_fuel_kg_mol = molar_mass_fuel_g_mol / 1000.0  # Convert g/mol to kg/mol

                # Calculation using Ideal Gas Law: LFL (kg/m³) = (P * M * LFL_frac) / (R * T)
                lfl_kg_m3 = (pressure_pascal * molar_mass_fuel_kg_mol * lfl_vol_fraction) / (R * temperature_kelvin)
                result['pred_lfl_kg_m3'] = lfl_kg_m3
                
                print(f'Predicted LFL: {predicted_lfl:.4f}% vol, {lfl_kg_m3:.4f} kg/m³')
            else:
                print(f"Failed to calculate LFL metrics for: {smiles_string}")
            
            result['success'] = True
            
        except Exception as e:
            print(f"Error calculating metrics for {smiles_string}: {e}")
            result['success'] = False
        
        return result

    def _predict_single_property_batch(self, model, scaler, smiles_list, property_name):
        """
        Predict a single property for a batch of SMILES strings.
        """
        with torch.no_grad():
            embeddings = model.extract_embeddings(smiles_list)
            target_device = next(model.parameters()).device 
            embeddings = embeddings.to(target_device) 
            scaled_prediction_tensor = model.net(embeddings)
            scaled_prediction_np = scaled_prediction_tensor.cpu().numpy()

        if scaled_prediction_np.shape[1] == 0: 
            return [np.nan] * len(smiles_list)
        
        final_predictions = scaled_prediction_np[:, 0]

        if scaler:
            try:
                original_scale_prediction_np = scaler.inverse_transform(scaled_prediction_np)
                final_predictions = original_scale_prediction_np[:, 0]
            except Exception:
                print(f"Warning: Unscaling failed for {property_name}. Using scaled values.")
        
        return final_predictions.tolist()

    def _predict_nasa_coeffs_batch(self, model, scalers, hparams, smiles_list):
        """
        Predict NASA coefficients for a batch of SMILES strings.
        """
        actual_n_output = getattr(hparams, 'n_output', 7)
        
        try:
            with torch.no_grad():
                embeddings = model.extract_embeddings(smiles_list)
                predicted_coeffs_tensor = model.net(embeddings)
                predicted_coeffs_scaled_np = predicted_coeffs_tensor.cpu().numpy()
        except Exception: 
            return [None] * len(smiles_list)

        if predicted_coeffs_scaled_np.shape[1] != actual_n_output: 
            return [None] * len(smiles_list)
        
        batch_results = []
        num_coeffs_to_process = min(actual_n_output, 7)
        
        for i in range(len(smiles_list)):
            predicted_coeffs_flat_np = predicted_coeffs_scaled_np[i, :num_coeffs_to_process].copy()

            if scalers:
                unscaled_coeffs = np.zeros(num_coeffs_to_process)
                try:
                    if isinstance(scalers, list):
                        if len(scalers) >= num_coeffs_to_process and all(s is not None for s in scalers[:num_coeffs_to_process]):
                            for j in range(num_coeffs_to_process):
                                val_scaled_j = predicted_coeffs_scaled_np[i, j].reshape(1, 1)
                                unscaled_coeffs[j] = scalers[j].inverse_transform(val_scaled_j)[0, 0]
                            predicted_coeffs_flat_np = unscaled_coeffs
                        else: 
                            raise ValueError("Scaler list mismatch for NASA.")
                    else: # Single group scaler
                        reshaped_for_scaler = predicted_coeffs_scaled_np[i, :num_coeffs_to_process].reshape(1, -1)
                        unscaled_group = scalers.inverse_transform(reshaped_for_scaler)
                        predicted_coeffs_flat_np = unscaled_group[0]
                except Exception as e:
                    print(f"Warning: NASA unscaling failed for sample {i}: {e}. Using scaled values.")
                    predicted_coeffs_flat_np = predicted_coeffs_scaled_np[i, :num_coeffs_to_process].copy()

            final_coeffs_for_dict = np.full(7, np.nan)
            coeffs_to_take = min(len(predicted_coeffs_flat_np), 7)
            final_coeffs_for_dict[:coeffs_to_take] = predicted_coeffs_flat_np[:coeffs_to_take]

            batch_results.append({
                'low': final_coeffs_for_dict, 
                'high': final_coeffs_for_dict,
                'T_params': np.array(getattr(hparams, 'T_params', [10, 400, 3000])),
            })
        
        return batch_results

    def calculate_cop_batch(self, smiles_list: list) -> list:
        """
        Calculate COP and LFL for a batch of SMILES strings.
        This method leverages batch processing for model inference and can be much faster
        than calling __call__ individually for each molecule.
        
        Args:
            smiles_list: List of SMILES strings to process
            
        Returns:
            List of tuples: (cop_value, predicted_Tc, predicted_Pc, predicted_w, p_evap_pa, p_cond_pa, 
                           predicted_lfl_vol_percent, predicted_lfl_kg_m3) for each molecule
        """
        print(f'Calculating COP for batch of {len(smiles_list)} molecules...')
        
        # 1. Predict all properties in batches
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            tc_future = executor.submit(self._predict_single_property_batch, 
                                      self.tc_model, self.tc_scaler, smiles_list, "Tc")
            pc_future = executor.submit(self._predict_single_property_batch, 
                                      self.pc_model, self.pc_scaler, smiles_list, "Pc")
            omega_future = executor.submit(self._predict_single_property_batch, 
                                        self.omega_model, self.omega_scaler, smiles_list, "omega")
            nasa_future = executor.submit(self._predict_nasa_coeffs_batch, 
                                        self.nasa_model, self.nasa_scalers, self.nasa_hparams, smiles_list)
            lfl_future = executor.submit(self._predict_single_property_batch,
                                       self.lfl_model, self.lfl_scaler, smiles_list, "LFL")
            
            # Collect batch results
            tc_batch = tc_future.result()
            pc_batch = pc_future.result()
            omega_batch = omega_future.result()
            nasa_batch = nasa_future.result()
            lfl_batch = lfl_future.result()
        
        print(f'Completed batch predictions for {len(smiles_list)} molecules')
        
        # 2. Process each molecule's cycle calculation
        results = []
        for i, smiles_string in enumerate(smiles_list):
            try:
                predicted_Tc = tc_batch[i]
                predicted_Pc = pc_batch[i] 
                predicted_w = omega_batch[i]
                nasa_coeffs_dict = nasa_batch[i]
                predicted_lfl = lfl_batch[i]
                
                if nasa_coeffs_dict is None:
                    results.append((0.0, predicted_Tc, predicted_Pc, predicted_w, np.nan, np.nan, predicted_lfl, np.nan))
                    continue
                
                # Prepare parameters for cycle simulation
                mol = Chem.MolFromSmiles(smiles_string)
                if mol is None:
                    results.append((0.0, predicted_Tc, predicted_Pc, predicted_w, np.nan, np.nan, predicted_lfl, np.nan))
                    continue
                MM = Descriptors.MolWt(mol) / 1000.0

                param_dict = {
                    'Tc': predicted_Tc, 'Pc': predicted_Pc, 'omega': predicted_w,
                    'nasa_coeffs_low': nasa_coeffs_dict['low'],
                    'nasa_coeffs_high': nasa_coeffs_dict['high'],
                    'nasa_T_params': nasa_coeffs_dict['T_params'],
                    'MM': MM
                }

                h_offset, s_offset = 0.0, 0.0
                param_dict['h_offset'] = h_offset
                param_dict['s_offset'] = s_offset
                
                T_min_dome = 40
                
                dome_results_pr = calculate_saturation_dome_pr(
                    predicted_Tc, predicted_Pc, predicted_w, T_min_dome, param_dict,
                    h_offset, s_offset
                )
                
                (P_sat_pr_pa, h_liq_pr_mol, h_vap_pr_mol, s_liq_pr_mol, s_vap_pr_mol, v_vap_pr_mol, temps_pr) = dome_results_pr
                
                dome_data_pr_for_cycle = {
                    'pressures_sat_pr': P_sat_pr_pa,
                    'h_liq_pr': h_liq_pr_mol,        
                    'h_vap_pr': h_vap_pr_mol,        
                    's_liq_pr': s_liq_pr_mol,         
                    's_vap_pr': s_vap_pr_mol,         
                    'v_vap_pr': v_vap_pr_mol,
                    'temps': temps_pr,    
                }

                p_evap_pa, p_cond_pa = calculate_saturation_pressures_pr(
                    self.t_evap, self.t_cond, dome_data_pr_for_cycle
                )

                _, _, cop_pr_calc, q_vol_pr_calc = calculate_cycle_pr_nasa_temp(
                    self.t_evap, self.t_cond, param_dict, dome_data_pr_for_cycle 
                )
                
                if cop_pr_calc is None or np.isnan(cop_pr_calc):
                    cop_pr_calc = 0.0
                
                if q_vol_pr_calc is None or np.isnan(q_vol_pr_calc):
                    q_vol_pr_calc = 0.0
                
                # Calculate LFL in kg/m³
                lfl_kg_m3 = np.nan
                if not np.isnan(predicted_lfl) and not np.isnan(MM):
                    pressure_pascal = 101325.0
                    temperature_kelvin = 298.15
                    R = 8.314
                    
                    molar_mass_fuel_g_mol = MM * 1000.0
                    lfl_vol_fraction = predicted_lfl / 100.0
                    molar_mass_fuel_kg_mol = molar_mass_fuel_g_mol / 1000.0
                    
                    lfl_kg_m3 = (pressure_pascal * molar_mass_fuel_kg_mol * lfl_vol_fraction) / (R * temperature_kelvin)
                
                results.append((cop_pr_calc, predicted_Tc, predicted_Pc, predicted_w, p_evap_pa, p_cond_pa, predicted_lfl, lfl_kg_m3, q_vol_pr_calc))
                
            except Exception as e:
                print(f"Error processing molecule {i} ({smiles_string}): {e}")
                results.append((0.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0.0))
        
        print(f'Completed COP calculations for batch of {len(smiles_list)} molecules')
        return results

if __name__ == '__main__':
    # --- Configuration for Testing ---
    TEST_TC_MODEL_PATH = "smi_ted_checkpoints/ckpt_tc_model/20250603_215712/smi-ted-Light-Finetune_seed1117480323_critical_temperature_epoch=65_FINAL_trainloss=0.0517.pt"
    TEST_PC_MODEL_PATH = "smi_ted_checkpoints/ckpt_pc_model/20250603_215808/smi-ted-Light-Finetune_seed3513356990_critical_pressure_epoch=65_FINAL_trainloss=0.059.pt"
    TEST_OMEGA_MODEL_PATH = "smi_ted_checkpoints/ckpt_omega_model/20250604_001520/smi-ted-Light-Finetune_seed3820006382_omega_epoch=65_FINAL_trainloss=0.0712.pt"
    TEST_NASA_MODEL_PATH = "smi_ted_checkpoints/ckpt_nasa_model/20250604_001604/smi-ted-Light-Finetune_seed713240205_nasa_polynomials_epoch=65_FINAL_trainloss=0.0887.pt"
    TEST_RE_MODEL_PATH = "smi_ted_checkpoints/ckpt_rf_model/20250624_100034/smi-ted-Light-Finetune_seed124110902_RF_scaled_epoch=50_FINAL_trainloss=0.112.pt"
    TEST_LFL_MODEL_PATH = "smi_ted_checkpoints/ckpt_lfl_model/20250630_171746/smi-ted-Light-Finetune_seed3085252253_LFL_epoch=10_FINAL_trainloss=0.1174.pt"

    # Check if running on GPU or CPU
    if torch.cuda.is_available():
        DEVICE = 'cuda'
        print("Testing on GPU.")
    else:
        DEVICE = 'cpu'
        print("Testing on CPU.")

    #data_path = os.path.join(project_root_dir, 'data', 'smi_ted_finetune_data', 'coolprop_thermo_data.csv')
    #output_path = os.path.join(project_root_dir, 'data', 'smi_ted_finetune_data', 'coolprop_thermo_data_with_metrics.csv')
    data_path = os.path.join(project_root_dir, 'data', 'mclinden_refrigerants.csv')
    output_path = os.path.join(project_root_dir, 'data', 'mclinden_refrigerants_with_metrics.csv')

    print(f"Loading CoolProp dataset from: {data_path}")
    df = pd.read_csv(data_path, sep=';')
    print("Dataset loaded successfully.")
    
    # Ensure 'SMILES' column exists
    if 'SMILES' not in df.columns:
        raise ValueError("Dataset must contain a 'SMILES' column.")

    # Initialize the metrics calculator
    metrics_calculator = InferenceMetrics(
        tc_model_path=TEST_TC_MODEL_PATH,
        pc_model_path=TEST_PC_MODEL_PATH,
        omega_model_path=TEST_OMEGA_MODEL_PATH,
        nasa_model_path=TEST_NASA_MODEL_PATH,
        re_model_path=TEST_RE_MODEL_PATH,
        lfl_model_path=TEST_LFL_MODEL_PATH,
        device=DEVICE
    )

    # Get the list of SMILES strings to process
    smiles_to_process = df['SMILES'].tolist()
    print(f"Found {len(smiles_to_process)} SMILES to process. First 5: {smiles_to_process[:5]}")

    # Process SMILES one-by-one and collect comprehensive results
    all_results = []
    print("\nProcessing SMILES strings one by one...")

    # Use tqdm for a progress bar
    for smiles in tqdm(smiles_to_process, desc="Calculating comprehensive metrics"):
        try:
            # The __call__ method now returns a comprehensive dictionary
            result_dict = metrics_calculator(smiles)
            all_results.append(result_dict)
        except Exception as e:
            # If an unexpected error occurs, log it and append a failure dict
            print(f"\nERROR: Could not process SMILES '{smiles}'. Reason: {e}")
            # Append a failure dictionary
            failure_dict = {
                'smiles': smiles,
                'cop': np.nan,
                'predicted_Tc': np.nan,
                'predicted_Pc': np.nan,
                'predicted_omega': np.nan,
                'p_evap_pa': np.nan,
                'p_cond_pa': np.nan,
                'pred_re': np.nan,
                'pred_koh': np.nan,
                'gwp100': np.nan,
                'pred_lfl_vol_percent': np.nan,
                'pred_lfl_kg_m3': np.nan,
                'success': False
            }
            all_results.append(failure_dict)

    # Convert results to DataFrame columns
    df['pred_COP'] = [res['cop'] for res in all_results]
    df['pred_Tc'] = [res['predicted_Tc'] for res in all_results]
    df['pred_Pc'] = [res['predicted_Pc'] for res in all_results]
    df['pred_omega'] = [res['predicted_omega'] for res in all_results]
    df['p_evap_pa'] = [res['p_evap_pa'] for res in all_results]
    df['p_cond_pa'] = [res['p_cond_pa'] for res in all_results]
    df['pred_re'] = [res['pred_re'] for res in all_results]
    df['pred_koh'] = [res['pred_koh'] for res in all_results]
    df['gwp100'] = [res['gwp100'] for res in all_results]
    df['pred_lfl_vol_percent'] = [res['pred_lfl_vol_percent'] for res in all_results]
    df['pred_lfl_kg_m3'] = [res['pred_lfl_kg_m3'] for res in all_results]
    df['pred_qvol'] = [res.get('q_vol', np.nan) for res in all_results]
    df['calculation_success'] = [res['success'] for res in all_results]

    print(f"\nComprehensive metrics calculation complete. Sorting by GWP (lowest to highest)...")
    
    # Sort the DataFrame by GWP100 from lowest to highest
    df = df.sort_values('gwp100', ascending=True)
    
    # Reorder columns: original columns first, then priority calculated columns, then the rest
    original_columns = ['SMILES']  # Assuming SMILES is the main original column, adjust if there are others
    if 'SMILES' not in df.columns:
        # Find the original columns by excluding the newly added prediction columns
        new_pred_columns = ['pred_COP', 'pred_Tc', 'pred_Pc', 'pred_omega', 'p_evap_pa', 'p_cond_pa', 
                           'pred_re', 'pred_koh', 'gwp100', 'pred_lfl_vol_percent', 'pred_lfl_kg_m3', 'pred_qvol', 'calculation_success']
        original_columns = [col for col in df.columns if col not in new_pred_columns]
    else:
        new_pred_columns = ['pred_COP', 'pred_Tc', 'pred_Pc', 'pred_omega', 'p_evap_pa', 'p_cond_pa', 
                           'pred_re', 'pred_koh', 'gwp100', 'pred_lfl_vol_percent', 'pred_lfl_kg_m3', 'pred_qvol', 'calculation_success']
        original_columns = [col for col in df.columns if col not in new_pred_columns]
    
    priority_calculated_columns = ['gwp100', 'pred_COP', 'pred_qvol', 'pred_Tc', 'pred_lfl_kg_m3']
    remaining_calculated_columns = [col for col in df.columns if col not in original_columns and col not in priority_calculated_columns]
    
    new_column_order = original_columns + priority_calculated_columns + remaining_calculated_columns
    df = df[new_column_order]
    
    # Round all numerical columns to 2 decimal places
    numerical_columns = df.select_dtypes(include=[np.number]).columns
    df[numerical_columns] = df[numerical_columns].round(2)
    
    print(f"Saving sorted and reordered dataset to: {output_path}")

    # Save the updated DataFrame to a new CSV file
    df.to_csv(output_path, index=False)

    print("\nProcess finished successfully.")
    print("\nFirst 5 rows of the output data:")
    print(df.head())