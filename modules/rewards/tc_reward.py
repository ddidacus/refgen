import torch
import numpy as np
from rdkit import Chem
from modules.constants import PROPERTY_PREDICTORS_CKPTS
import sys
import os
import math

current_script_file_path = os.path.abspath(__file__)
project_root_dir = os.path.abspath(os.path.join(current_script_file_path, '..', '..', '..'))
src_predict_cop_dir = os.path.join(project_root_dir, 'src', 'predict', 'cop')

# 1. Add project root to sys.path
if project_root_dir not in sys.path:
    sys.path.insert(0, project_root_dir)

# 2. Add src/predict/cop/ to sys.path
if src_predict_cop_dir not in sys.path:
    sys.path.insert(0, src_predict_cop_dir)


from src.predict.cop.smile_to_cycle_smi_ted import load_nn_model_and_scaler

def custom_decay_function_plateau(temperature_k, plateau_min=320, plateau_max=420, target_min_temp=300, target_max_temp=550, target_reward=0.5):
    """
    Generates a function with a plateau at reward=1.0 between plateau_min and plateau_max,
    with exponential decay to reach target_reward at target boundaries, and strong decay beyond target_max_temp.

    Args:
        temperature_k (float or np.array): The temperature in Kelvin.
        plateau_min (float): Start of plateau region (reward = 1.0)
        plateau_max (float): End of plateau region (reward = 1.0)
        target_min_temp (float): Target temperature below plateau where reward = target_reward
        target_max_temp (float): Target temperature above plateau where reward = target_reward
        target_reward (float): Target reward at the boundary temperatures

    Returns:
        float or np.array: The function value at the given temperature(s).
    """
    # Calculate decay rates
    # For left side: target_reward = exp(-k_left * (plateau_min - target_min_temp))
    k_left = -np.log(target_reward) / (plateau_min - target_min_temp)
    
    # For middle right side (plateau to target_max_temp): target_reward = exp(-k_right * (target_max_temp - plateau_max))
    k_right = -np.log(target_reward) / (target_max_temp - plateau_max)
    
    if isinstance(temperature_k, (int, float)):
        if plateau_min <= temperature_k <= plateau_max:
            # Plateau region: constant reward of 1.0
            return 1.0
        elif temperature_k < plateau_min:
            # Left exponential decay from 1.0 at plateau_min
            return np.exp(-k_left * (plateau_min - temperature_k))
        elif plateau_max < temperature_k <= target_max_temp:
            # Middle right: gentler decay from 1.0 at plateau_max to target_reward at target_max_temp
            return np.exp(-k_right * (temperature_k - plateau_max))
        else: # temperature_k > target_max_temp
            # Far right: strong decay using same rate as left side, starting from target_reward
            return target_reward * np.exp(-k_left * (temperature_k - target_max_temp))
    else: # Assume numpy array
        result = np.zeros_like(temperature_k, dtype=float)
        
        # Plateau region: reward = 1.0
        mask_plateau = (temperature_k >= plateau_min) & (temperature_k <= plateau_max)
        result[mask_plateau] = 1.0
        
        # Left side: exponential decay with strong rate
        mask_left = temperature_k < plateau_min
        result[mask_left] = np.exp(-k_left * (plateau_min - temperature_k[mask_left]))

        # Middle right side: gentler decay to reach target at target_max_temp
        mask_middle_right = (temperature_k > plateau_max) & (temperature_k <= target_max_temp)
        result[mask_middle_right] = np.exp(-k_right * (temperature_k[mask_middle_right] - plateau_max))
        
        # Far right side: strong decay using same rate as left side
        mask_far_right = temperature_k > target_max_temp
        result[mask_far_right] = target_reward * np.exp(-k_left * (temperature_k[mask_far_right] - target_max_temp))

        return result

def simple_decay_function_plateau(decay_rate, temperature_k, plateau_min=320, plateau_max=420):
    
    if isinstance(temperature_k, (int, float)):
        if plateau_min <= temperature_k <= plateau_max:
            # Plateau region: constant reward of 1.0
            return 1.0
        elif temperature_k < plateau_min:
            # Left exponential decay from 1.0 at plateau_min
            return np.exp(-decay_rate * (plateau_min - temperature_k))
        else: # temperature_k > plateau_max
            # Right side: exponential decay from 1.0 at plateau_max (FIXED: added negative sign)
            return np.exp(-decay_rate * (temperature_k - plateau_max))
    else: # Assume numpy array
        result = np.zeros_like(temperature_k, dtype=float)
        result[temperature_k < plateau_min] = np.exp(-decay_rate * (plateau_min - temperature_k[temperature_k < plateau_min]))
        # FIXED: added negative sign for proper exponential decay on the right side
        result[temperature_k > plateau_max] = np.exp(-decay_rate * (temperature_k[temperature_k > plateau_max] - plateau_max))
        result[np.logical_and(temperature_k >= plateau_min, temperature_k <= plateau_max)] = 1.0

        return result
    
def gaussian_reward(x, mu, sigma):
    """
    Calculates a reward based on a Gaussian (normal) distribution.
    - x: The measured property value.
    - mu: The ideal target value (mean of the distribution), gets reward 1.0.
    - sigma: The spread (standard deviation). A smaller sigma makes the peak sharper.
    """
    return math.exp(-0.5 * ((x - mu) / sigma) ** 2)


class TCReward:
    def __init__(self,
                 tc_model_path=PROPERTY_PREDICTORS_CKPTS["ckpt_tc_model"],
                 device: str = 'cpu',
                 mu: float = 1.0,
                 verbose: bool = False,
                 ):
        """
        Initializes the COPReward class.
        Models for Tc, Pc, omega, and NASA coefficients are loaded here.
        """
        print("[+] Initializing TCReward...")
        self.device = device
        self.verbose = verbose
        self.mu = mu 

        # --- Load Models ---
        print("  Loading Tc model...")
        self.tc_model, self.tc_scaler, self.tc_hparams = load_nn_model_and_scaler(
            tc_model_path, 'Tc', self.device, default_smi_ted_version='v1', default_n_output=1)

        if not self.tc_model:
            raise ValueError("Tc models failed to load. TCReward cannot function.")

        print("[+] TCReward initialized successfully with all models loaded.")
        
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
        Calculates the COP for a given SMILES string and returns a reward.
        Higher COP generally means a better reward.
        
        """
        mol = Chem.MolFromSmiles(smiles_string)
        if mol is None:
            print(f"Invalid SMILES string: {smiles_string}")
            return 0.0
        
        # 1. Predict Tc, Pc, omega
        #print(f'Calculating COP for SMILES: {smiles_string}')
        predicted_Tc = self._predict_single_property(self.tc_model, self.tc_scaler, smiles_string, "Tc")
        if self.verbose:
            print(f'  Predicted Tc: {predicted_Tc:.4f} K')
        
        # 2. Define the key points of the reward function
        reward = custom_decay_function_plateau(predicted_Tc, plateau_min=320, plateau_max=420, target_min_temp=300, target_max_temp=550, target_reward=0.5)
        #reward = simple_decay_function_plateau(0.03, predicted_Tc, plateau_min=320, plateau_max=420)
        #mu = 385.0
        #sigma = 30.0
        #reward = gaussian_reward(predicted_Tc, mu, sigma)
        if self.verbose:
            print(f'(Tc) SMILES: {smiles_string}, Predicted Tc: {predicted_Tc:.4f} K,Getting TC reward {reward}')
        
        return reward


if __name__ == '__main__':
    # --- Configuration for Testing ---
    smiles_to_test = [
    "C(F)N(F)N(F)F"
    ]
    # Check if running on GPU or CPU
    if torch.cuda.is_available():
        DEVICE = 'cuda'
        print("Testing on GPU.")
    else:
        DEVICE = 'cpu'
        print("Testing on CPU.")

    cop_reward_calculator = TCReward(device=DEVICE,)

    for smiles in smiles_to_test:
        print(f"\nCalculating reward for SMILES: {smiles}")
        reward_value = cop_reward_calculator(smiles) 
        print(f"Calculated Reward Value: {reward_value:.6f}")