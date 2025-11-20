import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from modules.constants import PROPERTY_PREDICTORS_CKPTS
import sys
import os

# Add necessary paths to sys.path
current_script_file_path = os.path.abspath(__file__)
project_root_dir = os.path.abspath(os.path.join(current_script_file_path, '..', '..', '..'))
src_predict_gwp_dir = os.path.join(project_root_dir, 'src', 'predict', 'gwp')

# Add project root and gwp directories to sys.path
if project_root_dir not in sys.path:
    sys.path.insert(0, project_root_dir)
if src_predict_gwp_dir not in sys.path:
    sys.path.insert(0, src_predict_gwp_dir)
    
# Import required functions
from src.predict.gwp.atkinson_gc import get_kOH_from_smiles
from src.predict.gwp.gwp_pred_smi_ted import load_nn_model_and_scaler

def plateau_exponential_decay(x, plateau_end=1.0, decay_rate=0.1):
    """
    Returns 1.0 up to the plateau_end, then starts an exponential decay.

    The decay is fastest immediately after the plateau and slows down as x increases.

    Args:
        x (float): The input value (e.g., GWP).
        plateau_end (float): The value at which the 1.0 plateau ends.
        decay_rate (float): Controls how steep the decay is. Higher values mean a faster drop.
    """
    if x <= plateau_end:
        return 1.0
    else:
        # This ensures the decay starts from 1.0 right at the plateau_end
        return np.exp(-decay_rate * (x - plateau_end))
    
def two_tiered_exponential_decay(x, decay_rate_1, decay_rate_2):
    """
    Returns a value that starts at 1 at x=0, and then undergoes a two-tiered
    exponential decrease, with the tier change occurring when the function's
    value reaches 0.5.

    Parameters:
    x (float or np.array): The input value(s).
    decay_rate_1 (float): The decay rate for the first tier (when y > 0.5).
                          Higher values mean a steeper initial drop.
    decay_rate_2 (float): The decay rate for the second tier (when y <= 0.5).
                          Higher values mean a steeper drop after 0.5.

    Returns:
    float or np.array: The calculated function value(s).
    """
    if not isinstance(x, (np.ndarray, list)):
        x = np.array([x])

    y_values = np.zeros_like(x, dtype=float)

    # Find the x-value where the first exponential decay reaches 0.5
    # We want 1 * exp(-decay_rate_1 * x_transition) = 0.5
    # So, -decay_rate_1 * x_transition = ln(0.5)
    # x_transition = ln(0.5) / -decay_rate_1 = -ln(0.5) / decay_rate_1 = ln(2) / decay_rate_1
    x_transition = np.log(2) / decay_rate_1

    for i, xi in enumerate(x):
        if xi <= x_transition:
            # First tier exponential decay
            y_values[i] = np.exp(-decay_rate_1 * xi)
        else:
            # Second tier exponential decay
            # We need to ensure continuity at the transition point.
            # Value at transition for the first tier is 0.5.
            # For the second tier, we start from 0.5 at x_transition and decay from there.
            y_values[i] = 0.5 * np.exp(-decay_rate_2 * (xi - x_transition))

    # Ensure f(0) is exactly 1, accounting for potential floating point
    if 0 in x:
        zero_index = np.where(x == 0)[0]
        if len(zero_index) > 0:
            y_values[zero_index[0]] = 1.0
    elif x[0] > 0 and y_values[0] > 1.0: # If x starts just above 0, and calcs result in > 1
        y_values[0] = 1.0

    return y_values if len(y_values) > 1 else y_values[0]

class GWPReward:
    def __init__(self,
                 re_model_path=PROPERTY_PREDICTORS_CKPTS["ckpt_rf_model"],
                 device: str = 'cpu',
                 verbose: bool = False,
                 ):
        """
        Initializes the GWPReward class.
        Models for radiative efficiency and kOH correction are loaded here.
        """
        print("[+] Initializing GWPReward...")
        self.device = device
        self.verbose = verbose

        # --- Load Models ---
        print("  Loading Radiative Efficiency (RE) model...")
        self.re_model, self.re_scaler, self.re_hparams = load_nn_model_and_scaler(
            re_model_path, 'RF_scaled', self.device, default_smi_ted_version='v1', default_n_output=1
        )
        

        if not all([self.re_model]):
            raise ValueError("One or more models failed to load. GWPReward cannot function.")

        print("[+] GWPReward initialized successfully with all models loaded.")
        
    def _predict_single_property(self, model, scaler, smiles_string, property_name):
        """
        Predict a single property using a loaded SMI-TED model.
        """
        smiles_input = [smiles_string]
        with torch.no_grad():
            embeddings = model.extract_embeddings(smiles_input)
            target_device = next(model.parameters()).device 
            embeddings = embeddings.to(target_device) 
            scaled_prediction_tensor = model.net(embeddings)
            scaled_prediction_np = scaled_prediction_tensor.cpu().numpy()

        if scaled_prediction_np.shape[1] == 0: 
            return np.nan
        final_prediction_val = scaled_prediction_np[0, 0]

        if scaler:
            try:
                original_scale_prediction_np = scaler.inverse_transform(scaled_prediction_np)
                final_prediction_val = original_scale_prediction_np[0, 0]
            except Exception:
                print(f"Warning: Unscaling failed for {property_name}. Using scaled value: {final_prediction_val:.4f}")
        return final_prediction_val

    def calculate_mw(self, smiles):
        """
        Calculates the Molecular Weight (MW) from a SMILES string using RDKit.
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return np.nan
            mw = Descriptors.MolWt(mol)
            return mw
        except Exception:
            return np.nan

    def calculate_gwp100_referenced(self, rf_ppb, koh_value, mw_value):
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

    def __call__(self, smiles_string: str) -> float:
        """
        Calculates the GWP for a given SMILES string and returns a reward.
        Lower GWP generally means a better reward (less environmental impact).
        """
        mol = Chem.MolFromSmiles(smiles_string)
        if mol is None:
            print(f"Invalid SMILES string: {smiles_string}")
            return 0.0
        
        #print(f'Calculating GWP for SMILES: {smiles_string}')
        
        # 1. Calculate molecular weight
        mw = self.calculate_mw(smiles_string)
        if np.isnan(mw):
            print(f"Failed to calculate molecular weight for: {smiles_string}")
            return 0.0
        
        # 2. Predict radiative efficiency using SMI-TED
        predicted_re = self._predict_single_property(self.re_model, self.re_scaler, smiles_string, "RE")
        if np.isnan(predicted_re):
            print(f"Failed to predict radiative efficiency for: {smiles_string}")
            return 0.0
        
        # 3. Get baseline k(OH) using Atkinson group contribution
        baseline_koh = get_kOH_from_smiles(smiles_string)
        if baseline_koh == 0:
            baseline_koh = 1e-20  # Small constant if no reaction
        
        if self.verbose:
            print(f'(GWP) Predicted RE: {predicted_re:.4f}, Baseline k(OH): {baseline_koh:.2e}, MW: {mw:.2f}')
        
        # 6. Calculate GWP100
        try:
            gwp100 = self.calculate_gwp100_referenced(predicted_re, baseline_koh, mw)
            #print(f'Calculated GWP100: {gwp100:.4f}')
            
            if gwp100 is None or np.isnan(gwp100) or gwp100 <= 0:
                if self.verbose:
                    print(f"Invalid GWP100 calculated: {gwp100}")
                return 0.0
            
            
            if gwp100 > 0:
                reward = plateau_exponential_decay(gwp100, plateau_end=0.5, decay_rate=0.15)
                #reward = two_tiered_exponential_decay(gwp100, decay_rate_1=0.8, decay_rate_2=0.5)
            else:
                reward = 0.0
            
            if self.verbose:
                print(f'SMILES: {smiles_string}, Calculated GWP100: {gwp100:.4f} GWP reward: {reward:.4f}')
            return reward
            
        except Exception as e:
            if self.verbose:
                print(f"Error calculating GWP100 for {smiles_string}: {e}")
            return 0.0


# Test functionality
if __name__ == "__main__":
    # Test with some example SMILES
    test_smiles = [
        "CCOC(N)C(F)(F)OC(F)(F)F"
    ]
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    try:
        gwp_reward = GWPReward(device=device, verbose=True)
        
        for smiles in test_smiles:
            print(f"\nTesting SMILES: {smiles}")
            reward = gwp_reward(smiles)
            print(f"Final reward: {reward}")
            
    except Exception as e:
        print(f"Error during testing: {e}")
