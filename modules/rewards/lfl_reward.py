import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from modules.constants import PROPERTY_PREDICTORS_CKPTS
import sys
import os

current_script_file_path = os.path.abspath(__file__)
project_root_dir = os.path.abspath(os.path.join(current_script_file_path, '..', '..', '..'))
src_predict_cop_dir = os.path.join(project_root_dir, 'src', 'predict', 'cop')
src_predict_cop_simulation_dir = os.path.join(src_predict_cop_dir, 'simulation')

# 1. Add project root to sys.path
if project_root_dir not in sys.path:
    sys.path.insert(0, project_root_dir)

# 2. Add src/predict/cop/ to sys.path
if src_predict_cop_dir not in sys.path:
    sys.path.insert(0, src_predict_cop_dir)

# 3. Add src/predict/cop/simulation/ to sys.path
if src_predict_cop_simulation_dir not in sys.path:
    sys.path.insert(0, src_predict_cop_simulation_dir)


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


class LFLReward:
    def __init__(self,
                 lfl_model_path=PROPERTY_PREDICTORS_CKPTS["ckpt_lfl_model"],
                 device: str = 'cpu',
                 verbose: bool = False,
                 ):
        """
        Initializes the LFLReward class.
        Models for LFL prediction is loaded here.
        """
        print("[+] Initializing LFLReward...")
        self.device = device
        self.verbose = verbose

        # --- Load Models ---
        print("  Loading LFL model...")
        self.lfl_model, self.lfl_scaler, self.lfl_hparams = load_nn_model_and_scaler(
            lfl_model_path, 'LFL', self.device, default_smi_ted_version='v1', default_n_output=1)

        if not self.lfl_model:
            raise ValueError("LFL models failed to load.")

        print("[+] LFLReward initialized successfully with all models loaded.")
        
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

    def __call__(self, smiles_string: str) -> float:
        """
        Calculates the LFL for a given SMILES string and returns a reward.
        
        """
        pressure_pascal = 101325.0  # Standard atmospheric pressure in Pa
        temperature_kelvin = 298.15  # Standard room temperature in K
        R = 8.314  # Ideal Gas Constant in J/(mol·K)
        
        #print(f'Calculating LFL for SMILES: {smiles_string}')
        lfl_vol_percent = self._predict_single_property(self.lfl_model, self.lfl_scaler, smiles_string, "LFL")
        mol = Chem.MolFromSmiles(smiles_string)
        molar_mass_fuel_g_mol = Descriptors.MolWt(mol)


        # Conversions to kg.m-3 for ashrae standard
        lfl_vol_fraction = lfl_vol_percent / 100.0  # Convert % to fraction
        molar_mass_fuel_kg_mol = molar_mass_fuel_g_mol / 1000.0 # Convert g/mol to kg/mol

        # Calculation using Ideal Gas Law: LFL (kg/m³) = (P * M * LFL_frac) / (R * T)
        # Where:
        # P = pressure_pascal (Pa)
        # M = molar_mass_fuel_kg_mol (kg/mol)
        # LFL_frac = lfl_vol_fraction (unitless)
        # R = Ideal Gas Constant (Pa·m³/mol·K)
        # T = temperature_kelvin (K)
        lfl_kg_m3 = (pressure_pascal * molar_mass_fuel_kg_mol * lfl_vol_fraction) / (R * temperature_kelvin)
        if self.verbose:
            print(f' (LFLReward) Predicted LFL kg/m3: {lfl_kg_m3:.4f}, LFL vol percent: {lfl_vol_percent:.4f}% for {smiles_string}')
        
        L = 1.0  # Climbs to 1
        x0 = 0.1  # Midpoint at 0.1 kg/m3
        k = 70 # Steepness, adjusted for the new range
        reward = increasing_logistic_function(lfl_kg_m3, L, x0, k)
        if self.verbose:
            print(f' (LFLReward) Reward: {reward:.4f}')
        return reward

if __name__ == '__main__':
    # --- Configuration for Testing ---
    SMILES_TO_TEST = "CC1CC1"  # Example SMILES for testing
    # Check if running on GPU or CPU
    if torch.cuda.is_available():
        DEVICE = 'cuda'
        print("Testing on GPU.")
    else:
        DEVICE = 'cpu'
        print("Testing on CPU.")

    lfl_reward_calculator = LFLReward(device=DEVICE, verbose=True)

    print(f"\nCalculating reward for SMILES: {SMILES_TO_TEST}")
    reward_value = lfl_reward_calculator(SMILES_TO_TEST) 

    print(f"\n--- FINAL RESULT for {SMILES_TO_TEST} ---")
    print(f"Calculated Reward Value: {reward_value:.6f}")