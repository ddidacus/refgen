import torch
import numpy as np
from rdkit import Chem
from modules.constants import PROPERTY_PREDICTORS_CKPTS
import sys
import os

current_script_file_path = os.path.abspath(__file__)
project_root_dir = os.path.abspath(os.path.join(current_script_file_path, '..', '..', '..'))
src_predict_cop_dir = os.path.join(project_root_dir, 'src', 'predict', 'cop')

# 1. Add project root to sys.path
if project_root_dir not in sys.path:
    sys.path.insert(0, project_root_dir)

# 2. Add src/predict/cop/ to sys.path
if src_predict_cop_dir not in sys.path:
    sys.path.insert(0, src_predict_cop_dir)

from src.predict.cop.calculate_saturation_dome import (
    calculate_saturation_dome_pr,
)
from src.predict.cop.simulate_vcc_nasa import (
    calculate_cycle_pr_nasa_temp,
)
from src.predict.cop.smile_to_cycle_smi_ted import load_nn_model_and_scaler

def increasing_logistic_function(x, L=1.0, x0=2500.0, k=0.005):
    """
    An increasing logistic (sigmoid) function.

    Args:
        x (numpy.array or float): The input value(s).
        L (float): The upper asymptote (maximum value). Defaults to 1.0.
        x0 (float): The x-value of the sigmoid's midpoint (center of the rise). Defaults to 2500.0.
        k (float): The steepness of the curve. A larger positive k means a steeper rise.
                   Defaults to 0.005.

    Returns:
        numpy.array or float: The output value(s).
    """
    return L / (1 + np.exp(-k * (x - x0)))

class COPQVolReward:
    def __init__(self,
                 tc_model_path=PROPERTY_PREDICTORS_CKPTS["ckpt_tc_model"],
                 pc_model_path=PROPERTY_PREDICTORS_CKPTS["ckpt_pc_model"],
                 omega_model_path=PROPERTY_PREDICTORS_CKPTS["ckpt_omega_model"],
                 nasa_model_path=PROPERTY_PREDICTORS_CKPTS["ckpt_nasa_model"],
                 device: str = 'cpu',
                 t_evap_k: float = 10,
                 t_cond_k: float = 40,
                 verbose: bool = False,
                 ):
        """
        Initializes the COPReward class.
        Models for Tc, Pc, omega, and NASA coefficients are loaded here.
        """
        print("[+] Initializing COPReward...")
        self.device = device
        self.t_evap_k = t_evap_k + 273.15  # Convert to Kelvin
        self.t_cond_k = t_cond_k + 273.15  # Convert to Kelvin
        self.verbose = verbose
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

        if not all([self.tc_model, self.pc_model, self.omega_model, self.nasa_model]):
            raise ValueError("One or more models failed to load. COPReward cannot function.")

        print("[+] COPReward initialized successfully with all models loaded.")
        
    def _predict_single_property(self, model, scaler, smiles_string, property_name):

        smiles_input = [smiles_string]
        with torch.no_grad():
            embeddings = model.extract_embeddings(smiles_input)
            target_device = next(model.parameters()).device 
            #print(f'  Using device: {target_device}')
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

    def __call__(self, smiles_string: str) -> float:
        """
        Calculates the COP for a given SMILES string and returns a reward.
        Higher COP generally means a better reward.
        
        """
        mol = Chem.MolFromSmiles(smiles_string)
        if mol is None:
            if self.verbose:
                print(f"Invalid SMILES string: {smiles_string}")
            return 0.0
        
        # 1. Predict Tc, Pc, omega
        #print(f'Calculating COP for SMILES: {smiles_string}')
        predicted_Tc = self._predict_single_property(self.tc_model, self.tc_scaler, smiles_string, "Tc")
        predicted_Pc = self._predict_single_property(self.pc_model, self.pc_scaler, smiles_string, "Pc")
        predicted_w = self._predict_single_property(self.omega_model, self.omega_scaler, smiles_string, "omega")
        #print(f'Predicted Tc: {predicted_Tc:.4f}, Pc: {predicted_Pc:.4f}, omega: {predicted_w:.4f}')
        
        # 2. Predict NASA Coefficients
        nasa_coeffs_dict = self._predict_nasa_coeffs(self.nasa_model, self.nasa_scalers, self.nasa_hparams, smiles_string)
        
        # 3. Prepare parameters for cycle simulation
        MM = Chem.Descriptors.ExactMolWt(mol) / 1000.0 # kg/mol (RDKit's ExactMolWt is g/mol)

        param_dict = {
            'Tc': predicted_Tc, 'Pc': predicted_Pc, 'omega': predicted_w,
            'nasa_coeffs_low': nasa_coeffs_dict['low'],
            'nasa_coeffs_high': nasa_coeffs_dict['high'],
            'nasa_T_params': nasa_coeffs_dict['T_params'],
            'MM': MM
        }

        #h_offset, s_offset = calculate_reference_offsets(param_dict)
        h_offset, s_offset = 0.0, 0.0  # Default offsets as,not needed for COP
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

        _, _, cop_pr_calc, q_vol_pr_calc = calculate_cycle_pr_nasa_temp(
            self.t_evap_k, self.t_cond_k, param_dict, dome_data_pr_for_cycle 
        )
        if self.verbose:
            print(f'Smiles {smiles_string} Calculated COP (PR): {cop_pr_calc:.4f}')
            print(f'Smiles {smiles_string} Calculated Q_vol (PR): {q_vol_pr_calc:.4f}')
        
        # COP Filtering    
        if cop_pr_calc is None or np.isnan(cop_pr_calc):
            if self.verbose:
                print("Warning: COP calculation failed or returned NaN. Returning 0 reward.")
            return 0.
        
        if cop_pr_calc < 5:
            if self.verbose:
                print("Warning: COP value is too low, returning 0 reward.")
            return 0.
        
        if cop_pr_calc > 10 :
            if self.verbose:
                print("Warning: COP value is unusually high > 10, capping at 10.")
            cop_pr_calc = 10.0  # Cap the COP value to prevent extreme rewards
        
        
        # Q_vol Filtering
        if q_vol_pr_calc is None or np.isnan(q_vol_pr_calc):
            if self.verbose:
                print("Warning: Q_vol calculation failed or returned NaN. Returning 0 reward.")
            return 0.

        #target_value = 3 # R410A value accoridng to Coolprop is 6.61 MJ/kg^3, this gives us 1 for arounf half
        #final_reward = parameterized_logistic_function(q_vol_pr_calc, target_value)
        x0, k, L = 2, 2, 1.0
        final_reward = increasing_logistic_function(q_vol_pr_calc, L, x0, k)
        
        if self.verbose:
            print(f'Smiles {smiles_string} Calculated Q_vol Reward: {final_reward:.4f}')
        
        return float(final_reward)
