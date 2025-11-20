import pandas as pd
from rdkit import Chem
import os
from rdkit.Chem.Scaffolds import MurckoScaffold
import matplotlib.pyplot as plt
import random
import math
from typing import List, Dict, Any

# Some heavier transactinide elements that are classified as metals.
_METAL_ATOMIC_NUMBERS = set([
    3, 4,                                                               # Li, Be
    11, 12, 13,                                                         # Na, Mg, Al
    19, 20, *range(21, 31 + 1),                                          # K, Ca, Sc, Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, Ga
    37, 38, *range(39, 50 + 1),                                          # Rb, Sr, Y, Zr, Nb, Mo, Tc, Ru, Rh, Pd, Ag, Cd, In, Sn
    55, 56, *range(57, 71 + 1),                                          # Cs, Ba, Lanthanides (La-Lu)
    *range(72, 84 + 1),                                                  # Hf, Ta, W, Re, Os, Ir, Pt, Au, Hg, Tl, Pb, Bi, Po
    87, 88, *range(89, 103 + 1),                                         # Fr, Ra, Actinides (Ac-Lr)
    *range(104, 116 + 1)                                                 # Transactinide Metals (Rf-Lv: Rf, Db, Sg, Bh, Hs, Mt, Ds, Rg, Cn, Nh, Fl, Mc, Lv)
])

# Metalloids typically include: B, Si, Ge, As, Sb, Te
_METALLOID_ATOMIC_NUMBERS = set([
    5,  # Boron (B)
    14, # Silicon (Si)
    32, # Germanium (Ge)
    33, # Arsenic (As)
    51, # Antimony (Sb)
    52  # Tellurium (Te)
])

# Combine both sets for a single lookup
_ELEMENTS_TO_FILTER_ATOMIC_NUMS = _METAL_ATOMIC_NUMBERS.union(_METALLOID_ATOMIC_NUMBERS)

def contains_metal_or_metalloid(smiles: str) -> bool:
    """
    Checks if a SMILES string represents a molecule containing any metal or metalloid elements.

    Args:
        smiles: The SMILES string to check.

    Returns:
        True if a metal or metalloid element is found in the molecule,
        False otherwise (including if the SMILES string is invalid or empty).
    """
    if not isinstance(smiles, str) or not smiles:
        # Input is not a valid non-empty string
        # Depending on requirements, you might want to log this or raise an error.
        # For now, returning False as it doesn't contain the specified elements.
        return False

    mol = Chem.MolFromSmiles(smiles)

    if not mol:
        # RDKit could not parse the SMILES string
        # Depending on requirements, you might want to log this.
        # Returning False as it's not a valid molecule to check.
        return False

    # Iterate through each atom in the molecule
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in _ELEMENTS_TO_FILTER_ATOMIC_NUMS:
            return True  # Found a metal or metalloid

    return False

def is_single_elemental_atom(smiles: str) -> bool:
    """
    Identifies if a canonical SMILES string represents a single elemental atom or ion,
    which might be problematic for molecular QSPR models.
    Aims to filter out things like [Fe], [Na+], elemental [C], [H],
    while keeping molecules like methane (C), water (O), or [CH4].
    """
    if not isinstance(smiles, str) or not smiles:
        return False # Not a valid string to check

    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return False # Invalid SMILES

    # A SMILES string represents a single elemental atom/ion if:
    # 1. The RDKit molecule graph contains exactly one atom node.
    #    (Note: For [CH4], GetNumAtoms() is 1, atom is C. For C (methane), GetNumAtoms() is 1)
    if mol.GetNumAtoms() == 1:
        atom = mol.GetAtomWithIdx(0)

        # 2. If the SMILES string is bracketed (e.g., "[Fe]", "[C]", "[H]", "[Na+]")
        #    This helps distinguish elemental "[C]" from molecular "C" (methane).
        if smiles.startswith("[") and smiles.endswith("]"):
            # 3. And it's not a common molecular hydride written in brackets (like [CH4], [NH3])
            #    These have explicit hydrogens making them molecules. Elemental atoms usually don't list explicit Hs
            #    unless it's an isotope like [2H].
            #    GetNumExplicitHs() counts H atoms directly attached specified in brackets (e.g. in [CH4], [NH3]).
            #    For [Fe], [C], [H], [Na+], GetNumExplicitHs() is 0.
            #    We check if it's a common central atom for simple hydrides and has multiple explicit Hs.
            if atom.GetNumExplicitHs() > 1 and atom.GetAtomicNum() in [6, 7, 8, 15, 16]: # C, N, O, P, S
                return False # Likely [CH4], [NH3], [OH2] etc. - keep as molecule
            return True # It's a bracketed single atom like [Fe], [Na+], elemental [C], [H]
        else:
            # Not bracketed, and GetNumAtoms() == 1.
            # This covers canonical SMILES like "C" (methane), "N" (ammonia), "O" (water).
            # These are molecules, so we don't filter them.
            return False
    return False

# --- SMILES Normalization and Validation Function ---
def normalize_smiles_rdkit(smi, canonical=True, isomeric=False):
    """
    Normalizes a SMILES string to its canonical form using RDKit.
    Returns None if the SMILES string is invalid or an error occurs.
    """
    if pd.isna(smi): # Handle potential NaN SMILES values explicitly
        return None
    try:
        mol = Chem.MolFromSmiles(str(smi)) # Ensure input is string
        if mol is None:  # RDKit failed to parse the SMILES
            return None
        # Canonicalize the SMILES string
        normalized = Chem.MolToSmiles(mol, canonical=canonical, isomericSmiles=isomeric)
    except Exception as e:
        # print(f"Warning: Error normalizing SMILES '{smi}': {e}") # Optional: for debugging
        normalized = None
    return normalized

def generate_augmented_smiles(base_smiles: str, num_variants_to_generate: int, include_base_smiles: bool = True):
    """
    Generates a list of SMILES strings: the original canonical and a number of random variants.

    Args:
        base_smiles (str): The canonical SMILES string for a molecule.
        num_variants_to_generate (int): The number of *additional* random (non-canonical)
                                        SMILES to generate.
        include_base_smiles (bool): Whether to include the original canonical SMILES
                                  in the output list.

    Returns:
        list: A list of SMILES strings (canonical + random variants).
              Returns a list containing only the canonical SMILES (if valid and include_canonical is True)
              or an empty list if the input SMILES is invalid and include_canonical is False.
    """
    mol = Chem.MolFromSmiles(base_smiles)
    if not mol:
        if include_base_smiles and isinstance(base_smiles, str):
            return [base_smiles] # Return original if it was meant to be included, even if invalid
        return []

    results = set() # Use a set to store unique SMILES
    if include_base_smiles:
        results.add(base_smiles)

    if num_variants_to_generate > 0:
        # Generate N random SMILES.
        # MolToRandomSmilesVect can sometimes return duplicates or the canonical one,
        # so we generate a bit more if needed and rely on the set for uniqueness.
        # For very small/symmetric molecules, the number of unique random SMILES can be limited.
        max_attempts_factor = 5 # Try up to 5x num_variants to get unique ones
        
        # If only a few unique variants exist, Chem.MolToRandomSmilesVect might return duplicates
        # or fewer than requested. We'll try to get as many unique as possible.
        random_smiles_list = Chem.MolToRandomSmilesVect(mol, num_variants_to_generate * max_attempts_factor)
        for smi_variant in random_smiles_list:
            if len(results) < (num_variants_to_generate + (1 if include_base_smiles else 0)):
                results.add(smi_variant)
            else:
                break
                
    return list(results)

def analyze_and_plot_scaffolds(
    input_df: pd.DataFrame,
    smiles_col: str,
    output_dir: str = ".",
    csv_filename: str = "scaffold_analysis.csv",
    plot_filename: str = "scaffold_distribution.png",
    top_n_plot: int = 20
):
    """
    Analyzes Bemis-Murcko scaffolds in a DataFrame of molecules.

    Args:
        input_df (pd.DataFrame): DataFrame containing a SMILES column.
        smiles_col (str): Name of the column containing SMILES strings.
        output_dir (str): Directory to save the CSV and plot.
        csv_filename (str): Filename for the output CSV.
        plot_filename (str): Filename for the output plot.
        top_n_plot (int): Number of top scaffolds to display in the plot.

    Returns:
        pd.DataFrame: DataFrame with scaffold SMILES and their counts, ordered by count.
                      Returns an empty DataFrame if input is empty or SMILES column is missing.
    """
    if input_df.empty:
        print("Input DataFrame is empty. Cannot analyze scaffolds.")
        return pd.DataFrame(columns=['scaffold_smiles', 'molecule_count'])
    if smiles_col not in input_df.columns:
        print(f"SMILES column '{smiles_col}' not found in DataFrame. Cannot analyze scaffolds.")
        return pd.DataFrame(columns=['scaffold_smiles', 'molecule_count'])

    print(f"\n--- Starting Scaffold Analysis for column '{smiles_col}' ---")
    
    scaffolds_list = []
    valid_smiles_count = 0
    invalid_smiles_for_scaffold_gen = 0

    for smi in input_df[smiles_col]:
        if pd.isna(smi):
            scaffolds_list.append("INVALID_INPUT_SMILES") # Placeholder for NaN SMILES
            invalid_smiles_for_scaffold_gen +=1
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol:
                valid_smiles_count += 1
                # Generate Bemis-Murcko scaffold
                # includeChirality=False is common to group stereoisomers under the same scaffold
                scaffold_smi = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                if not scaffold_smi:  # If no scaffold (e.g., for methane CH4, or single atoms)
                    scaffolds_list.append(smi) # Use the original SMILES as its own scaffold
                else:
                    scaffolds_list.append(scaffold_smi)
            else:
                scaffolds_list.append("INVALID_RDKIT_MOL") # Placeholder for SMILES RDKit couldn't parse
                invalid_smiles_for_scaffold_gen +=1
        except Exception as e:
            # print(f"Error processing SMILES '{smi}' for scaffold generation: {e}") # Optional debug
            scaffolds_list.append("ERROR_PROCESSING_SMILES")
            invalid_smiles_for_scaffold_gen +=1
            
    print(f"Processed {len(input_df[smiles_col])} SMILES strings for scaffold generation.")
    print(f"  Successfully parsed by RDKit for scaffold attempt: {valid_smiles_count}")
    print(f"  Could not be parsed or were NaN: {invalid_smiles_for_scaffold_gen}")


    if not scaffolds_list:
        print("No scaffolds could be generated (list is empty).")
        return pd.DataFrame(columns=['scaffold_smiles', 'molecule_count'])

    # Create a DataFrame of scaffolds
    df_scaffolds = pd.DataFrame(scaffolds_list, columns=['scaffold_smiles'])

    # Count occurrences of each scaffold
    df_scaffold_counts = df_scaffolds['scaffold_smiles'].value_counts().reset_index()
    df_scaffold_counts.columns = ['scaffold_smiles', 'molecule_count']

    # Sort by molecule_count in descending order
    df_scaffold_counts = df_scaffold_counts.sort_values(by='molecule_count', ascending=False)
    
    print(f"Found {len(df_scaffold_counts)} unique scaffolds.")

    # Save to CSV
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, csv_filename)
    try:
        df_scaffold_counts.to_csv(csv_path, index=False)
        print(f"Scaffold analysis saved to: {csv_path}")
    except Exception as e:
        print(f"Error saving scaffold analysis CSV: {e}")

    # --- Plotting ---
    if not df_scaffold_counts.empty:
        plot_path = os.path.join(output_dir, plot_filename)
        
        # Determine how many scaffolds to plot
        num_scaffolds_to_plot = min(top_n_plot, len(df_scaffold_counts))
        
        if num_scaffolds_to_plot > 0:
            plt.figure(figsize=(12, max(6, num_scaffolds_to_plot * 0.3))) # Adjust height based on N
            
            # Plot data
            plot_data = df_scaffold_counts.head(num_scaffolds_to_plot)
            bars = plt.barh(plot_data['scaffold_smiles'], plot_data['molecule_count'], color='skyblue')
            
            plt.xlabel("Number of Molecules")
            plt.ylabel("Scaffold SMILES")
            plt.title(f"Distribution of Top {num_scaffolds_to_plot} Molecular Scaffolds")
            plt.gca().invert_yaxis() # Display the largest bar at the top
            plt.tight_layout() # Adjust layout to prevent labels from overlapping

            # Add counts at the end of the bars
            for bar in bars:
                plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                         f'{int(bar.get_width())}',
                         va='center', ha='left')
            
            try:
                plt.savefig(plot_path)
                print(f"Scaffold distribution plot saved to: {plot_path}")
                # plt.show() # Uncomment if you want to display the plot in an interactive environment
                plt.close() # Close the plot to free memory
            except Exception as e:
                print(f"Error saving scaffold plot: {e}")
        else:
            print("No scaffolds to plot (counts DataFrame might be empty or only contains error placeholders).")
    else:
        print("Scaffold counts DataFrame is empty, skipping plot generation.")
        
    print("--- Scaffold Analysis Finished ---")
    return df_scaffold_counts

def _generate_scaffold_str(smiles_string: str) -> str:
    """
    Generates a Bemis-Murcko scaffold SMILES string for a given molecule SMILES.
    If a scaffold cannot be generated, it returns the original SMILES string as 
    the scaffold identifier.

    Args:
        smiles_string (str): The input SMILES string of the molecule.

    Returns:
        str: The scaffold SMILES string, the original SMILES string, or a placeholder
             indicating an issue.
    """
    try:
        mol = Chem.MolFromSmiles(smiles_string)
        if mol:
            # Generate Bemis-Murcko scaffold, typically non-chiral for broader grouping
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if scaffold:
                return scaffold
            return smiles_string
        else:
            return "INVALID_RDKIT_MOL_FOR_SCAFFOLD" # RDKit couldn't parse SMILES
    except Exception:
        # Catch any other RDKit errors during scaffold generation
        return "ERROR_PROCESSING_SMILES_FOR_SCAFFOLD"

def split_data_by_scaffold(
    df_molecules: pd.DataFrame,
    smiles_col: str,
    train_frac: float,
    valid_frac: float,
    test_frac: float,
    random_seed: int = 42,
    assign_largest_scaffold_to_train: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits a DataFrame of molecules into train, validation, and test sets
    based on molecular scaffolds. Ensures all molecules belonging to the same
    scaffold are in the same set.

    Args:
        df_molecules (pd.DataFrame): DataFrame containing at least a SMILES column
                                     and typically one or more target property columns.
        smiles_col (str): The name of the column containing SMILES strings.
        train_frac (float): Desired fraction of data for the training set.
        valid_frac (float): Desired fraction of data for the validation set.
        test_frac (float): Desired fraction of data for the test set.
        random_seed (int): Seed for random shuffling of scaffolds.
        assign_largest_scaffold_to_train (bool): If True, the scaffold group
                                                 with the most molecules is
                                                 assigned to the training set first.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            A tuple containing the training, validation, and test DataFrames.
            Returns empty DataFrames with original columns if input is empty.
    """
    if not math.isclose(train_frac + valid_frac + test_frac, 1.0):
        raise ValueError("Fractions for train, validation, and test sets must sum to 1.0.")
    if df_molecules.empty:
        print("Warning: Input DataFrame for scaffold splitting is empty.")
        return (pd.DataFrame(columns=df_molecules.columns),
                pd.DataFrame(columns=df_molecules.columns),
                pd.DataFrame(columns=df_molecules.columns))
    if smiles_col not in df_molecules.columns:
        raise ValueError(f"SMILES column '{smiles_col}' not found in DataFrame.")

    # Create a working copy to avoid modifying the original DataFrame
    df_working = df_molecules.copy()

    # 1. Generate scaffolds for each molecule
    # Store original indices to correctly reconstruct DataFrames later
    df_working['_original_index_'] = df_working.index
    df_working['_scaffold_str_'] = df_working[smiles_col].apply(_generate_scaffold_str)

    # 2. Group molecule indices by their scaffold string
    scaffold_to_indices_map = {}
    for scaffold_key, group_df in df_working.groupby('_scaffold_str_'):
        scaffold_to_indices_map[scaffold_key] = group_df['_original_index_'].tolist()
    
    if not scaffold_to_indices_map:
        print("Warning: No scaffolds could be generated or grouped. Returning original data distribution based on fractions (random split).")
        # Fallback to random split if no scaffolds (should be rare if SMILES are valid)
        # This part can be enhanced, or raise an error. For now, simple random split.
        df_shuffled = df_molecules.sample(frac=1, random_state=random_seed)
        n_total = len(df_shuffled)
        n_train = int(round(train_frac * n_total))
        n_valid = int(round(valid_frac * n_total))
        
        df_train = df_shuffled.iloc[:n_train]
        df_valid = df_shuffled.iloc[n_train : n_train + n_valid]
        df_test = df_shuffled.iloc[n_train + n_valid :]
        return df_train, df_valid, df_test


    # 3. Initialize sets for molecule indices for each split
    train_mol_indices = set()
    valid_mol_indices = set()
    test_mol_indices = set()
    
    processed_scaffold_keys = set()

    # 4. Optionally assign the largest scaffold to the training set
    if assign_largest_scaffold_to_train and scaffold_to_indices_map:
        # Find the scaffold with the most molecules
        largest_scaffold_key = None
        max_mol_count = -1
        for s_key, indices_list in scaffold_to_indices_map.items():
            if len(indices_list) > max_mol_count:
                max_mol_count = len(indices_list)
                largest_scaffold_key = s_key
        
        if largest_scaffold_key:
            train_mol_indices.update(scaffold_to_indices_map[largest_scaffold_key])
            processed_scaffold_keys.add(largest_scaffold_key)
            # print(f"  Assigned largest scaffold '{largest_scaffold_key}' ({max_mol_count} mols) to training set.")

    # 5. Prepare and shuffle remaining scaffold keys
    remaining_scaffold_keys = [
        s_key for s_key in scaffold_to_indices_map 
        if s_key not in processed_scaffold_keys
    ]
    # Sort by size (descending) then shuffle to break ties somewhat consistently before random shuffle
    # This can help in making assignments slightly more stable if multiple shuffles are run,
    # though the random.shuffle is the main source of randomness.
    remaining_scaffold_keys.sort(key=lambda s_key: len(scaffold_to_indices_map[s_key]), reverse=True)
    random.Random(random_seed).shuffle(remaining_scaffold_keys)

    # 6. Determine target molecule counts for train and validation sets
    # These are targets to guide the greedy assignment of scaffold groups.
    N_total_molecules = len(df_molecules)
    
    # Calculate integer counts for each set, ensuring they sum to N_total_molecules
    target_n_train = int(round(train_frac * N_total_molecules))
    target_n_valid = int(round(valid_frac * N_total_molecules))

    # Adjust if sum of rounded train and valid exceeds total or is too small
    if target_n_train + target_n_valid > N_total_molecules:
        if target_n_train > N_total_molecules : # train alone is too big
            target_n_train = N_total_molecules
            target_n_valid = 0
        else: # train is okay, valid made it too big
            target_n_valid = N_total_molecules - target_n_train
    
    # target_n_test is implicitly N_total_molecules - target_n_train - target_n_valid

    # 7. Distribute remaining scaffold groups
    for s_key in remaining_scaffold_keys:
        current_scaffold_mol_indices = scaffold_to_indices_map[s_key]
        
        # Decide which set this scaffold group goes to based on current molecule counts
        # Priority: Train, then Validation, then Test
        if len(train_mol_indices) < target_n_train:
            train_mol_indices.update(current_scaffold_mol_indices)
        elif len(valid_mol_indices) < target_n_valid:
            valid_mol_indices.update(current_scaffold_mol_indices)
        else:
            test_mol_indices.update(current_scaffold_mol_indices)

    # Ensure disjointness (though the above logic should maintain it if indices are unique per scaffold)
    # If a molecule index ended up in multiple sets (should not happen with this logic), prioritize: train > valid > test
    valid_mol_indices = valid_mol_indices - train_mol_indices
    test_mol_indices = test_mol_indices - train_mol_indices - valid_mol_indices
    
    # 8. Create the final DataFrames
    df_train = df_molecules.loc[list(train_mol_indices)].copy()
    df_valid = df_molecules.loc[list(valid_mol_indices)].copy()
    df_test = df_molecules.loc[list(test_mol_indices)].copy()

    # --- Print diagnostics about the split ---
    print(f"Scaffold split diagnostics for SMILES column '{smiles_col}':")
    print(f"  Total molecules: {N_total_molecules}")
    print(f"  Target counts: Train={target_n_train}, Valid={target_n_valid}, Test={N_total_molecules - target_n_train - target_n_valid}")
    print(f"  Actual counts: Train={len(df_train)}, Valid={len(df_valid)}, Test={len(df_test)}")
    
    temp_df_train = df_working[df_working['_original_index_'].isin(train_mol_indices)]
    temp_df_valid = df_working[df_working['_original_index_'].isin(valid_mol_indices)]
    temp_df_test  = df_working[df_working['_original_index_'].isin(test_mol_indices)]
    
    print(f"  Unique scaffolds: Train={temp_df_train['_scaffold_str_'].nunique() if not temp_df_train.empty else 0}, "
        f"Valid={temp_df_valid['_scaffold_str_'].nunique() if not temp_df_valid.empty else 0}, "
        f"Test={temp_df_test['_scaffold_str_'].nunique() if not temp_df_test.empty else 0}")
    print("-" * 30)

    return df_train, df_valid, df_test

def analyze_duplicate_smiles_and_properties(
    input_df: pd.DataFrame,
    smiles_col: str,
    target_cols: List[str],
    output_dir: str,
    csv_filename: str = "duplicate_smiles_property_analysis.csv"
) -> None:
    """
    Analyzes a DataFrame to find duplicate SMILES and lists the associated
    values for specified target columns. Saves the analysis to a CSV file.

    This function should be called after SMILES normalization but before
    the main deduplication step based on these normalized SMILES.

    Args:
        input_df (pd.DataFrame): DataFrame containing a normalized SMILES column
                                 and target property columns.
        smiles_col (str): Name of the column containing the normalized SMILES strings.
        target_cols (List[str]): A list of target column names whose values will be reported.
        output_dir (str): Directory to save the output CSV file.
        csv_filename (str): Name of the CSV file to save the analysis.
    """
    if input_df.empty:
        print("Input DataFrame is empty. Skipping duplicate SMILES analysis.")
        return

    if smiles_col not in input_df.columns:
        print(f"SMILES column '{smiles_col}' not found. Skipping duplicate SMILES analysis.")
        return

    # Ensure target columns exist, filter out those that don't
    actual_target_cols = [col for col in target_cols if col in input_df.columns]
    print(f'Target cols {target_cols} found in DataFrame (colums = {input_df.columns}): {actual_target_cols}')
    if not actual_target_cols:
        print("None of the specified target columns found in DataFrame. Skipping duplicate SMILES analysis.")
        return
    
    print(f"Analyzing duplicates for SMILES column '{smiles_col}' and target columns: {actual_target_cols}")

    # Filter out rows where the smiles_col is NaN, as these cannot be compared.
    # This step might be redundant if already handled before calling this function.
    df_to_analyze = input_df.dropna(subset=[smiles_col]).copy()
    if df_to_analyze.empty:
        print(f"DataFrame is empty after dropping NaNs in '{smiles_col}'. Skipping duplicate SMILES analysis.")
        return

    # Identify rows that are part of a duplicate set based on the smiles_col
    # keep=False marks all occurrences of duplicates as True
    df_duplicates_all_rows = df_to_analyze[df_to_analyze.duplicated(subset=[smiles_col], keep=False)]

    if df_duplicates_all_rows.empty:
        print(f"No duplicate SMILES found in column '{smiles_col}'. No analysis report generated.")
        return

    print(f"Found {df_duplicates_all_rows[smiles_col].nunique()} unique SMILES strings that have duplicates.")

    analysis_results = []
    # Group by the SMILES column to process each set of duplicates
    for smiles_value, group in df_duplicates_all_rows.groupby(smiles_col):
        duplicate_count = len(group)
        result_row: Dict[str, Any] = {
            smiles_col: smiles_value,
            'duplicate_count': duplicate_count
        }
        for target in actual_target_cols:
            # Store values as a list (will be stringified in CSV)
            result_row[f'{target}_values'] = group[target].tolist()
        analysis_results.append(result_row)

    if not analysis_results:
        print("No results from duplicate analysis. This should not happen if duplicates were found.")
        return

    df_analysis_output = pd.DataFrame(analysis_results)

    # Ensure output directory exists
    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError as e:
        print(f"Error creating output directory {output_dir}: {e}. Cannot save duplicate analysis.")
        return

    output_path = os.path.join(output_dir, csv_filename)
    try:
        df_analysis_output.to_csv(output_path, index=False)
        print(f"Duplicate SMILES analysis saved to: {output_path}")
    except Exception as e:
        print(f"Error saving duplicate SMILES analysis CSV: {e}")
        

def preprocess_and_augment_dataset(
    input_df: pd.DataFrame,
    original_smiles_col: str,
    perform_augmentation: bool = True,
    num_additional_aug_variants: int = 4 # Number of *additional* random variants
):
    """
    Processes a DataFrame containing SMILES data:
    1. Handles NaNs in smiles
    2. Normalizes SMILES to 'processed_smiles' (canonical).
    3. Filters invalid SMILES.
    4. Filters single elemental atomic species.
    5. Deduplicates based on 'processed_smiles'.
    6. Optionally performs SMILES augmentation, preserving all other columns.
       The final SMILES column will be named 'smiles'.
    Returns a processed (and potentially augmented) DataFrame.
    """
    df = input_df.copy() # Work on a copy to avoid modifying the original DataFrame

    print(f"\nStarting preprocessing & augmentation. Initial rows: {len(df)}")

    # 1. Drop rows with missing original SMILES
    cols_to_dropna = [original_smiles_col]
    
    initial_rows = len(df)
    df.dropna(subset=cols_to_dropna, inplace=True)
    print(f"1. Rows after dropping NaNs in '{cols_to_dropna}': {len(df)} (dropped {initial_rows - len(df)})")
    if df.empty: return pd.DataFrame() # Return empty if nothing left

    # 2. Normalize SMILES
    df['processed_smiles'] = df[original_smiles_col].apply(normalize_smiles_rdkit)
    print(f"2. Rows with normalizable SMILES: {df['processed_smiles'].notna().sum()} (out of {len(df)})")

    # 3. Filter invalid SMILES
    initial_rows = len(df)
    df.dropna(subset=['processed_smiles'], inplace=True)
    print(f"3. Rows after filtering invalid SMILES: {len(df)} (dropped {initial_rows - len(df)})")
    if df.empty: return pd.DataFrame()

    initial_rows = len(df)

    # Identify rows to be deleted BEFORE filtering
    deleted_rows_df = df[df['processed_smiles'].apply(is_single_elemental_atom)].copy()

    # Apply the filter to the original DataFrame
    df = df[~df['processed_smiles'].apply(is_single_elemental_atom)].copy() # Ensure it's a copy after filtering

    print(f"3b. Rows after filtering single atomic species: {len(df)} (dropped {initial_rows - len(df)})")

    if not deleted_rows_df.empty:
        print(f"\n--- Deleted Rows ({len(deleted_rows_df)}) ---")
        # Option A: Print the deleted rows (or a sample)
        print(deleted_rows_df.head()) # Print first 5 deleted rows
        # print(deleted_rows_df) # Uncomment to print all deleted rows (can be very long)

        # Option B: Save deleted rows to a CSV
        deleted_rows_df.to_csv('deleted_single_atomic_species.csv', index=False)
        print("\nDeleted rows saved to 'deleted_single_atomic_species.csv'")

    if df.empty:
        # return pd.DataFrame() # Assuming pd is imported as pandas
        pass
    
    # 4. Deduplicate based on canonical 'processed_smiles'
    initial_rows = len(df)
    df.drop_duplicates(subset=['processed_smiles'], inplace=True, keep='first')
    print(f"4. Rows after deduplication (unique molecules): {len(df)} (dropped {initial_rows - len(df)})")
    if df.empty: return pd.DataFrame()

    # 5. SMILES Augmentation
    if perform_augmentation and num_additional_aug_variants >= 0: # Allow 0 for just canonical
        print(f"5. Augmenting {len(df)} unique molecules (target: 1 canonical + {num_additional_aug_variants} random variants)...")
        augmented_data_list = []
        
        expected_total_variants_per_mol = num_additional_aug_variants + 1
        molecules_with_fewer_variants = 0

        for _, original_row_series in df.iterrows():
            canonical_smi = original_row_series['processed_smiles']
            
            # Prepare the base data by converting the original row to a dictionary
            # and removing SMILES columns that will be replaced by the new 'smiles' column.
            base_row_data = original_row_series.to_dict()
            base_row_data.pop('processed_smiles', None) # Remove the temporary canonical SMILES column
            if original_smiles_col in base_row_data:    # Remove the original input SMILES column
                base_row_data.pop(original_smiles_col, None)

            all_smiles_variants = generate_augmented_smiles(
                canonical_smi,
                num_additional_aug_variants,
                include_canonical=True
            )

            if len(all_smiles_variants) < expected_total_variants_per_mol and num_additional_aug_variants > 0:
                molecules_with_fewer_variants += 1
            
            for smi_variant in all_smiles_variants:
                new_row = base_row_data.copy()    # Start with all other original data
                new_row['smiles'] = smi_variant   # Add the new 'smiles' field (canonical or augmented)
                augmented_data_list.append(new_row)
        
        if augmented_data_list:
            df = pd.DataFrame(augmented_data_list)
            print(f"   Dataset size after augmentation: {len(df)} rows.")
            if molecules_with_fewer_variants > 0:
                 print(f"   Info: {molecules_with_fewer_variants} unique molecules yielded fewer than the targeted {expected_total_variants_per_mol} total variants.")
        else: # Fallback if augmentation list is empty but df had data
            print("Warning: Augmentation resulted in an empty list. Reverting to canonical SMILES for existing unique molecules.")
            if 'processed_smiles' in df.columns : # Should be true if df wasn't empty
                df['smiles'] = df['processed_smiles']
                df.drop(columns=['processed_smiles'], inplace=True, errors='ignore')
                if original_smiles_col in df.columns and original_smiles_col != 'smiles':
                     df.drop(columns=[original_smiles_col], inplace=True, errors='ignore')
            else: # This case means df was empty before augmentation loop anyway
                 print("   Original dataframe before augmentation loop was already empty or problematic.")


        if df.empty and initial_rows > 0 : # initial_rows here refers to before deduplication
             print("Warning: Dataset became empty after augmentation step.")
        elif df.empty:
             print("Error: Dataset is empty after SMILES augmentation.")
             return pd.DataFrame()
    else:
        print("5. SMILES Augmentation skipped.")
        # If augmentation is skipped, rename 'processed_smiles' to 'smiles' for consistency
        # and drop the original SMILES column if it's different and still exists.
        if 'processed_smiles' in df.columns:
            df.rename(columns={'processed_smiles': 'smiles'}, inplace=True)
        if original_smiles_col in df.columns and original_smiles_col != 'smiles':
            df.drop(columns=[original_smiles_col], inplace=True, errors='ignore')

    # Ensure the final DataFrame has a 'smiles' column if it's not empty
    if not df.empty and 'smiles' not in df.columns:
        if 'processed_smiles' in df.columns: # Should have been renamed or created
            df.rename(columns={'processed_smiles': 'smiles'}, inplace=True)
        elif original_smiles_col in df.columns: # Fallback to original if nothing else
             df.rename(columns={original_smiles_col: 'smiles'}, inplace=True)
        else:
            print("Error: Could not establish a 'smiles' column in the final DataFrame.")
            return pd.DataFrame()


    print(f"Preprocessing and augmentation finished. Final DataFrame has {len(df)} rows.")
    return df