from transformers import set_seed, AutoTokenizer, AutoModelForCausalLM
from modules.constants import SPECIAL_CHARS
from modules.rewards import (
    COPQVolReward,
    DiversityReward,
    GWPReward,
    LFLReward,
    MolLenReward,
    SaturationPressureReward,
    TCReward,
    LooseTCReward
)
from tqdm import tqdm
import numpy as np
import argparse
import json
import re
import os
import concurrent.futures
from functools import partial
import warnings
import contextlib
import gc
import torch
import sys
import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys, Scaffolds
from rdkit import DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger   
from rdkit.Chem import Descriptors
import multiprocessing
RDLogger.DisableLog('rdApp.*') 

os.environ["TOKENIZERS_PARALLELISM"] = "false"

@contextlib.contextmanager
def suppress_warnings():
    """Context manager to suppress warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield

def is_pfas(mol):
    """
    Detect PFAS by checking for perfluorinated methyl (CF3) or methylene (CF2) groups.
    
    PFAS definition: substances containing at least one fully fluorinated 
    methyl group (–CF3) or methylene group (–CF2–), with exceptions for 
    H/Cl/Br/I attached atoms.
    
    Returns True if the molecule contains PFAS patterns.
    """
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 6:  # Carbon atom
            neighbors = atom.GetNeighbors()
            
            # Count fluorine neighbors and other neighbors
            fluorine_count = 0
            other_neighbors = []
            
            for neighbor in neighbors:
                if neighbor.GetAtomicNum() == 9:  # Fluorine
                    fluorine_count += 1
                else:
                    other_neighbors.append(neighbor)
            
            # Check for perfluorinated methyl group (CF3)
            # Carbon with 3 fluorines and 1 other atom (not H/Cl/Br/I)
            if fluorine_count == 3 and len(other_neighbors) == 1:
                other_atom = other_neighbors[0]
                # Exclude H, Cl, Br, I (atomic numbers 1, 17, 35, 53)
                if other_atom.GetAtomicNum() not in [1, 17, 35, 53]:
                    return True
            
            # Check for perfluorinated methylene group (CF2)
            # Carbon with 2 fluorines and 2 other atoms (not H/Cl/Br/I)
            elif fluorine_count == 2 and len(other_neighbors) == 2:
                valid_cf2 = True
                for other_atom in other_neighbors:
                    # Exclude H, Cl, Br, I (atomic numbers 1, 17, 35, 53)
                    if other_atom.GetAtomicNum() in [1, 17, 35, 53]:
                        valid_cf2 = False
                        break
                if valid_cf2:
                    return True
    
    return False

def enhanced_validity_filter(smiles):
    """Enhanced validity filter that checks for valence errors and radicals, matching GRPO training logic."""
    try:
        # Check for spaces in SMILES - valid SMILES should never contain spaces
        if ' ' in smiles:
            return False  # Reject molecules with spaces
        
        # Check for chiral centers to prevent reward hacking
        if '@' in smiles:
            return False  # Reject molecules with chiral center notation
        
        # First, try to create molecule with full sanitization
        # This will catch most invalid molecules including valence errors
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False
        
        # Check molecular weight
        if Descriptors.MolWt(mol) <= 0:
            return False
        
        """
        # Check for PFAS (Per- and polyfluoroalkyl substances)
        if is_pfas(mol):
            return False  # Reject PFAS molecules
        """
        # Check for radicals (atoms with unpaired electrons)
        # This works after sanitization
        for atom in mol.GetAtoms():
            try:
                if atom.GetNumRadicalElectrons() > 0:
                    return False  # Reject molecules with radicals
            except:
                # If we can't check radicals, assume it might be problematic
                return False
        
        # If we reach here, molecule passes all validity checks
        return True
        
    except:
        return False

def score_molecule(mol, oracles):
    """Score a single molecule using all oracles."""
    mol_scores = {}
    mol_avg = []
    for key in oracles:
        try:
            # Suppress any warnings during oracle calls
            with suppress_warnings():
                score = oracles[key](mol)
        except:
            score = 0.0
        # Convert any numpy types to Python float
        score = float(score)
        mol_scores[key] = score
        mol_avg.append(score)
    mol_scores["avg"] = float(np.mean(mol_avg))
    return mol, mol_scores, mol_avg

def calculate_scaffold_diversity(smiles_list):
    """Calculate scaffold diversity of a list of SMILES strings."""
    valid_mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    valid_mols = [m for m in valid_mols if m is not None]
    
    if not valid_mols:
        return 0.0
    
    # Extract Bemis-Murcko scaffolds
    scaffolds = [Scaffolds.MurckoScaffold.GetScaffoldForMol(mol) for mol in valid_mols]
    scaffold_smiles = [Chem.MolToSmiles(scaffold) for scaffold in scaffolds if scaffold.GetNumAtoms() > 0]
    
    # Calculate diversity as unique scaffolds / total molecules
    if len(valid_mols) > 0:
        scaffold_diversity = len(set(scaffold_smiles)) / len(valid_mols)
        return scaffold_diversity
    return 0.0

def calculate_tanimoto_diversity(smiles_list, fingerprint_type='morgan'):
    """
    Calculate average Tanimoto distance between all pairs of molecules.
    
    Args:
        smiles_list: List of SMILES strings
        fingerprint_type: Type of fingerprint to use ('morgan', 'maccs', etc.)
    
    Returns:
        Average Tanimoto distance (1 - similarity)
    """
    valid_mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    valid_mols = [m for m in valid_mols if m is not None]
    
    if len(valid_mols) <= 1:
        return 0.0
    
    # Generate fingerprints
    fps = []
    for mol in valid_mols:
        if fingerprint_type == 'morgan':
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        elif fingerprint_type == 'maccs':
            fp = MACCSkeys.GenMACCSKeys(mol)
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        fps.append(fp)
    
    # Calculate all pairwise Tanimoto similarities
    similarities = []
    for i in range(len(fps)):
        for j in range(i+1, len(fps)):
            sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            similarities.append(sim)
    
    # Return average Tanimoto distance (1 - similarity)
    if similarities:
        avg_similarity = sum(similarities) / len(similarities)
        return 1.0 - avg_similarity
    return 0.0

def eval_model(args):
    # Loading training distribution
    if args.train_set:
        with open(args.train_set) as f:
            train_set = json.load(f)
            f.close()

    # Loading the model
    print(f"[-] Run seed: {args.seed}")
    set_seed(args.seed)
    device = args.device

    # Preparing oracles
    oracles = {}
    print("--- Preparing Oracles ---")
    for i, task in enumerate(args.tasks):
        print(f"Attempting to load task: '{task}'")
        task_class = getattr(sys.modules[__name__], task)
        # Pass the device from the script arguments to the reward class constructor
        oracles[task] = task_class(device=args.device)
    print("--------------------------")

    # Prepare model soup
    model = AutoModelForCausalLM.from_pretrained(args.model_name, trust_remote_code=True).to(device)    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    print(f'Using max length: {args.max_length}')
    generation_kwargs = {
        "max_new_tokens": args.max_length,
        "min_length": -1,
        "top_k": 0.0,
        "top_p": args.top_p,
        "do_sample": True,
        "pad_token_id": tokenizer.eos_token_id,
        "temperature": args.temperature
    }

    # Inference
    scores = {}
    samples = []
    tot_gen_mols = []
    scores["avg"] = []
    molecules_with_scores = [] 
    iterations = args.n_samples // args.batch_size
    prompt = args.prompt
    print(f"[-] Prompt: {prompt}")
    unparsed = 0
    total_generated = 0
    total_valid = 0
    valid_temp_mols = 0

    for itx in tqdm(range(iterations)):
        # Generate molecules
        toks = tokenizer([prompt]*args.batch_size, return_tensors="pt")["input_ids"].to(device)
        with torch.no_grad():
            prompt_responses = model.generate(toks, **generation_kwargs)
        prompt_responses = tokenizer.batch_decode(prompt_responses)
        
        total_generated += len(prompt_responses)
        
        # Clear GPU cache after generation to free memory for parallel scoring
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
            gc.collect()
        
        # Parsing
        batch_valid_mols = []
        for pr in prompt_responses:
            try:
                if args.parsing == "instructed":
                    parsed = pr.split("Answer: ")[1].split("[END]")[0].replace(" ", "")
                    # Use enhanced validity check for instructed parsing too
                    if enhanced_validity_filter(parsed):
                        batch_valid_mols.append(parsed)
                    else:
                        unparsed += 1
                        print(f"Failed enhanced validity check: {parsed}")
                else:
                    parsed = pr.split(SPECIAL_CHARS["bos"])[1].split(SPECIAL_CHARS["eos"])[0].replace(" ", "")
                    print(f"Parsed SMILES: {parsed}")
                    # Use enhanced validity check instead of basic mol is not None
                    if enhanced_validity_filter(parsed):
                        batch_valid_mols.append(parsed)
                    else:
                        unparsed += 1
                        print(f"Failed enhanced validity check: {parsed}")
            except: 
                unparsed += 1
                print(f"Failed to parse: {pr}")
                
        tot_gen_mols.extend(batch_valid_mols)
        total_valid += len(batch_valid_mols)
        
        print(f'Total valid molecules generated: {len(tot_gen_mols)} of {args.n_samples} requested.')

        # Parallel scoring with thread pool (no pickling issues)
        score_fn = partial(score_molecule, oracles=oracles)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.n_workers) as executor:
            # Submit all tasks and create a dictionary to track them
            futures = {executor.submit(score_fn, mol): mol for mol in batch_valid_mols}
            results = []
            
            # Process results as they complete with progress bar
            for future in tqdm(concurrent.futures.as_completed(futures), 
                               total=len(futures), 
                               desc=f"Scoring batch {itx+1}/{iterations}"):
                try:
                    results.append(future.result())
                    print(f'Result {len(results)}: {results[-1]}')
                except Exception as e:
                    mol = futures[future]
                    print(f"Error processing molecule {mol}: {str(e)}")
                    # Create empty results for failed molecules
                    empty_scores = {key: 0.0 for key in oracles.keys()}
                    empty_scores["avg"] = 0.0
                    empty_avg = [0.0] * len(oracles)
                    results.append((mol, empty_scores, empty_avg))
        # Process results
        
        for mol, mol_scores, mol_avg in results:
            if mol_scores["avg"] >= args.reward_threshold:
                molecules_with_scores.append({"molecule": mol, "scores": mol_scores})
                valid_temp_mols += 1
                
            # Ensure mol_avg is a list of native Python floats, not numpy arrays
            if isinstance(mol_avg, np.ndarray):
                mol_avg = mol_avg.tolist()
            samples.append(mol_avg)
            scores["avg"].append(mol_scores["avg"])
            
            # Update scores dictionary
            for key in mol_scores:
                if key != "avg":  # Skip avg as we already added it
                    if key not in scores:
                        scores[key] = []
                    scores[key].append(mol_scores[key])

    # Aggregate scores
    for key in scores:
        # get best N for that score, compute the mean
        idx_best_n = np.argpartition(scores[key], -args.n_best)[-args.n_best:]
        mean_best_n = np.mean([scores[key][idx] for idx in idx_best_n])
        scores[key] = {
            "mean": float(np.mean(scores[key])),
            "std": float(np.std(scores[key])),
            "max": float(np.max(scores[key])),
            "min": float(np.min(scores[key])),
            "median": float(np.median(scores[key])),
            "mean_best_n": float(mean_best_n),
            "avg_score_vector": [float(x) for x in np.array(samples).mean(0)]
        }

    scores["validity"] = float(total_valid / total_generated)
    scores["of_valid_in_threshold"] = float(valid_temp_mols / total_valid if total_valid > 0 else 0.0)
    
    valid_smiles_above_threshold = [item['molecule'] for item in molecules_with_scores]
    """
    # Calculate scaffold diversity
    print("Calculating scaffold diversity on valid molecules...")
    scaffold_diversity = calculate_scaffold_diversity(valid_smiles_above_threshold)
    scores["scaffold_diversity"] = float(scaffold_diversity)
    
    # Calculate Tanimoto diversity
    print("Calculating Tanimoto diversity on valid molecules...")
    tanimoto_diversity = calculate_tanimoto_diversity(valid_smiles_above_threshold, fingerprint_type='morgan')
    scores["tanimoto_diversity"] = float(tanimoto_diversity)
    """
    # Write stats
    print(f"unparsed%: {(unparsed/len(tot_gen_mols))*100}")
    print(scores)
    with open(args.out_name, "w") as f:
        json.dump({
            "total_molecules":args.n_samples,
            "samples": samples,
            "scores": scores,
            "molecules_with_scores": molecules_with_scores,
        }, f, indent=4)

    # Write molecules too
    if args.out_molecules:
        with open(args.out_molecules, "w") as f:
            for smiles in tot_gen_mols:
                f.write(f"{smiles}\n")


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser(prog='python score_sample_quality.py')
    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--temperature', type=float, default=1.0) 
    parser.add_argument('--n_samples', type=int, required=True)  
    parser.add_argument('--n_best', type=int, default=1)  
    parser.add_argument('--batch_size', type=int, required=True)  
    parser.add_argument('--out_name', type=str, required=True)  
    parser.add_argument('--out_molecules', type=str, default=None) 
    parser.add_argument('--device', type=str, required=True) 
    parser.add_argument('--train_set', type=str, default=None) 
    parser.add_argument('--tasks', type=str, nargs="+", required=True) 
    parser.add_argument('--top_k', type=int, default=50) 
    parser.add_argument('--seed', type=int, default=42) 
    parser.add_argument('--top_p', type=float, default=1.0) 
    parser.add_argument('--prompt', type=str, default=SPECIAL_CHARS["bos"])
    parser.add_argument('--parsing', type=str, choices=["molgen", "instructed"], default="molgen")
    parser.add_argument('--n_workers', type=int, default=16, help='Number of parallel workers for scoring. None uses all available cores.')
    parser.add_argument('--reward_threshold', type=float, default=0.0, help='Threshold for filtering molecules based on average score.')
    parser.add_argument('--max_length', type=int, default=128, help='Maximum length of generated sequences.')
    args = parser.parse_args()
    
    eval_model(args)