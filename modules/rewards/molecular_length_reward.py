import torch
import numpy as np
from rdkit import Chem
import sys
import os
import math 

def plateau_logistic_function(x, plateau_end=18, dropoff_midpoint=22, steepness=1.0):
    """
    Returns 1.0 up to the plateau_end, then starts a logistic dropoff.
    """
    if x <= plateau_end:
        return 1.0
    else:
        # The logistic function is shifted to start its drop after the plateau
        return 1.0 / (1 + np.exp(steepness * (x - dropoff_midpoint)))
    
def gaussian_reward(x, mu, sigma):
    """
    Calculates a reward based on a Gaussian (normal) distribution.
    - x: The measured property value.
    - mu: The ideal target value (mean of the distribution), gets reward 1.0.
    - sigma: The spread (standard deviation). A smaller sigma makes the peak sharper.
    """
    return math.exp(-0.5 * ((x - mu) / sigma) ** 2)

def sharper_plateau_reward(x, plateau_start, plateau_end, sigma, steepness=4):
    """
    Calculates a reward that is 1.0 within a specified range [plateau_start, plateau_end]
    and decays with a steeper, "super-Gaussian" curve outside of this range.
    
    - x: The measured property value (number of atoms).
    - plateau_start: The start of the ideal range.
    - plateau_end: The end of the ideal range.
    - sigma: The spread (standard deviation) for the decay outside the plateau.
    - steepness: Controls the sharpness of the decay. A standard Gaussian is 2.
                 Higher values (e.g., 4, 6) create a steeper drop-off.
    """
    if x < plateau_start:
        # Steeper-than-Gaussian decay to the left of the plateau
        return math.exp(-0.5 * (abs(x - plateau_start) / sigma) ** steepness)
    elif x > plateau_end:
        # Steeper-than-Gaussian decay to the right of the plateau
        return math.exp(-0.5 * (abs(x - plateau_end) / sigma) ** steepness)
    else:
        # Constant reward of 1.0 within the plateau
        return 1.0

class MolLenReward:
    def __init__(self,
                 device: str = 'cpu'):
        """
        Initializes the MolLenReward class.
        """
        self.L = 1.0  # Upper asymptote (maximum value)
        self.x0 = 20.0  # x-value of the sigmoid's midpoint (center of the drop)
        self.k = 1  # Steepness of the
        self.device = device
    
    def __call__(self, smiles_string: str) -> float:
        """
        Calculates the Molecular Length for a given SMILES string and returns a reward.
        Lower Molecular Length (< 18 atoms) means a better reward.
        
        """
        mol = Chem.MolFromSmiles(smiles_string)
        if mol is None:
            print(f"Invalid SMILES string: {smiles_string}")
            return 0.0
        num_atoms = mol.GetNumAtoms()
        # Add hydrogens to the molecule
        #mol_with_h = Chem.AddHs(mol)
        #num_atoms = mol_with_h.GetNumAtoms() 
        
        
        #reward = plateau_logistic_function(num_atoms)
        #mu = 7.0
        #sigma = 3.0
        plateau_start_len = 7.0
        plateau_end_len = 18.0
        # Spread of the function
        sigma_len = 3.0
        # Steepness of the decay curve (power > 2 for sharper drop)
        steepness_val = 4.0
        reward = sharper_plateau_reward(num_atoms, plateau_start_len, plateau_end_len, sigma_len, steepness_val)
        #reward = gaussian_reward(num_atoms, mu, sigma)
        #print(f"Number of atoms no H: {num_atoms_no_h}")
        #print(f"Number of atoms: {num_atoms}, Reward: {reward}")
      
        return float(reward)

if __name__ == '__main__':
    
    if torch.cuda.is_available():
        DEVICE = 'cuda'
        print("Testing on GPU.")
    else:
        DEVICE = 'cpu'
        print("Testing on CPU.")
        
    reward_calculator = MolLenReward(device=DEVICE)
    
    smiles_to_test = [
        "C(F)N(F)N(F)OC(F)(F)F"
    ]
    for smiles in smiles_to_test:
        reward = reward_calculator(smiles)
        print(f"SMILES: {smiles}, Reward: {reward}")
        
        