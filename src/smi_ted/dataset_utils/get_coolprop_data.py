import CoolProp.CoolProp as CP
import pubchempy as pcp
import pandas as pd
import time
from tqdm import tqdm # For progress bar
import os

# Attempt to import RDKit, as it's used for SMILES validation in the original function
try:
    from rdkit import Chem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: RDKit is not installed. SMILES validation will be skipped.")
    print("To install RDKit, consider 'conda install -c conda-forge rdkit' or 'pip install rdkit-pypi'")

def get_smiles_from_coolprop_fluid_with_retry(fluid_name, max_retries=3, delay_seconds=5):
    """
    Attempts to retrieve and validate a SMILES string for a given CoolProp fluid name,
    with retries for PubChem queries.
    """
    inchi_key = CP.get_fluid_param_string(fluid_name, "InChIKey")
    smiles_cp_direct = CP.get_fluid_param_string(fluid_name, "SMILES") # Get CoolProp's own SMILES

    # Validate CoolProp's direct SMILES if available
    valid_smiles_cp_direct = None
    if smiles_cp_direct:
        if RDKIT_AVAILABLE:
            if Chem.MolFromSmiles(smiles_cp_direct):
                valid_smiles_cp_direct = smiles_cp_direct
            else:
                print(f"Warning: CoolProp direct SMILES '{smiles_cp_direct}' for {fluid_name} is invalid according to RDKit.")
        else: # If RDKit not available, trust CoolProp's SMILES if it exists
            valid_smiles_cp_direct = smiles_cp_direct


    if inchi_key and len(inchi_key) > 5: # Basic check if InChIKey looks valid
        for attempt in range(max_retries):
            try:
                compounds = pcp.get_compounds(inchi_key, 'inchikey')
                if compounds:
                    smiles_pubchem = compounds[0].canonical_smiles if compounds[0].canonical_smiles else compounds[0].isomeric_smiles
                    if smiles_pubchem:
                        if RDKIT_AVAILABLE:
                            if Chem.MolFromSmiles(smiles_pubchem):
                                return smiles_pubchem # Prefer valid PubChem SMILES
                        else: # If RDKit not available, trust PubChem's SMILES
                            return smiles_pubchem
                        print(f"Warning: PubChem SMILES '{smiles_pubchem}' for {fluid_name} (InChIKey: {inchi_key}) is invalid according to RDKit.")
                        # If PubChem SMILES is invalid, but CoolProp's direct one was valid, return that
                        if valid_smiles_cp_direct:
                            print(f"Falling back to RDKit-validated CoolProp SMILES for {fluid_name} after invalid PubChem SMILES.")
                            return valid_smiles_cp_direct
                        return None # PubChem SMILES invalid, no valid CP SMILES
                    # No SMILES from PubChem, but CoolProp's direct one might be valid
                    if valid_smiles_cp_direct:
                        # print(f"Found no SMILES on PubChem for {fluid_name}, using CoolProp's direct SMILES.")
                        return valid_smiles_cp_direct
                # No compounds found via InChIKey on PubChem
                # print(f"No compounds found on PubChem for {fluid_name} (InChIKey: {inchi_key}).")
                break # No need to retry if InChIKey yields no compounds
            except pcp.PubChemHTTPError as e:
                print(f"PubChem HTTP Error for {fluid_name} (InChIKey: {inchi_key}) on attempt {attempt + 1}: {e}")
                if e.msg == "PUGREST.NotFound": # e.g., "Identity exchange query yielded no results"
                    # print(f"InChIKey {inchi_key} for {fluid_name} not found on PubChem. No further retries for this key.")
                    break # Don't retry if PubChem says it's not found
                if attempt < max_retries - 1:
                    print(f"Waiting {delay_seconds} seconds before retrying...")
                    time.sleep(delay_seconds)
                else:
                    print(f"Max retries reached for PubChem query for {fluid_name}.")
            except Exception as e:
                print(f"Warning: PubChemPy error for {fluid_name} (InChIKey: {inchi_key}) on attempt {attempt + 1}: {e}")
                if attempt < max_retries - 1:
                    print(f"Waiting {delay_seconds} seconds before retrying...")
                    time.sleep(delay_seconds)
                else:
                    print(f"Max retries reached for PubChem query due to other errors for {fluid_name}.")
        # If PubChem attempts failed or InChIKey was bad, and we have a valid direct SMILES from CoolProp
        if valid_smiles_cp_direct:
            # print(f"Using CoolProp's direct SMILES for {fluid_name} after PubChem attempts.")
            return valid_smiles_cp_direct

    # Fallback if InChIKey is not useful/found, or PubChem failed, and we already checked direct SMILES
    if valid_smiles_cp_direct:
        # print(f"No usable InChIKey for {fluid_name}, using CoolProp's direct SMILES.")
        return valid_smiles_cp_direct

    # print(f"Could not retrieve a valid SMILES for {fluid_name} from any source.")
    return None


def get_coolprop_data_to_csv(output_csv_path="coolprop_fluid_data.csv"):
    """
    Retrieves SMILES, Tc, Pc, and omega for all CoolProp fluids and saves them to a CSV.
    """
    print("--- Starting CoolProp Data Extraction ---")
    start_time = time.time()

    all_fluids = CP.get_global_param_string("FluidsList").split(',')
    print(f"Found {len(all_fluids)} fluids listed in CoolProp.")

    results_data = []
    processed_count = 0
    skipped_no_smiles = 0
    skipped_no_properties = 0

    for fluid_name in tqdm(all_fluids, desc="Processing CoolProp Fluids"):
        # print(f"\nProcessing: {fluid_name}") # Can be verbose
        smiles = get_smiles_from_coolprop_fluid_with_retry(fluid_name)

        if not smiles:
            # print(f"Skipping {fluid_name}: No valid SMILES found.")
            smiles = "N/A" # Use "N/A" for SMILES if not found, to still list the fluid
            # skipped_no_smiles += 1
            # continue # Uncomment this line if you only want fluids with successfully retrieved SMILES

        tc, pc, w = None, None, None
        properties_found = False
        try:
            tc = CP.PropsSI(fluid_name, "Tcrit")
            pc = CP.PropsSI(fluid_name, "Pcrit")
            w = CP.PropsSI(fluid_name, "acentric")
            properties_found = True
            # print(f"  Tc: {tc:.2f} K, Pc: {pc/1e6:.3f} MPa, omega: {w:.4f}")
        except ValueError as e:
            # This often means the property is not available for the fluid
            # print(f"  Warning: Could not retrieve one or more critical properties for {fluid_name}: {e}")
            # We will store None for these properties if they fail
            pass # tc, pc, w will remain None or partially filled
        except Exception as e:
            # Catch any other unexpected CoolProp errors
            print(f"  Error retrieving properties for {fluid_name}: {e}")
            pass # tc, pc, w will remain None or partially filled

        if not properties_found and smiles == "N/A":
            # If we couldn't get SMILES AND couldn't get any properties, maybe skip entirely
            skipped_no_properties +=1
            # continue # Uncomment if you want to skip fluids with no SMILES and no properties
        
        results_data.append({
            "FluidName": fluid_name,
            "SMILES": smiles,
            "Tc": tc if tc is not None and CP.PropsSI("Tmin",fluid_name) < tc < CP.PropsSI("Tmax",fluid_name) else "N/A", # Basic check
            "Pc": pc if pc is not None else "N/A",
            "omega": w if w is not None else "N/A"
        })
        processed_count += 1

    # Create DataFrame
    results_df = pd.DataFrame(results_data)

    # Save to CSV
    try:
        results_df.to_csv(output_csv_path, index=False, na_rep='N/A')
        print(f"\nSuccessfully saved data for {processed_count} fluids to {output_csv_path}")
    except Exception as e:
        print(f"\nError saving CSV to {output_csv_path}: {e}")

    end_time = time.time()
    total_time = end_time - start_time
    print(f"Total fluids attempted: {len(all_fluids)}")
    # print(f"Fluids skipped due to no SMILES: {skipped_no_smiles}") # Only if continue is active
    # print(f"Fluids skipped due to no SMILES and no properties: {skipped_no_properties}") # Only if continue is active
    print(f"Data extraction finished in {total_time:.2f} seconds.")

if __name__ == "__main__":
    if not RDKIT_AVAILABLE:
        print("-" * 50)
        print("Reminder: RDKit is not available, so SMILES strings obtained from PubChem or CoolProp")
        print("will not be validated for chemical correctness by this script. They will be used as-is.")
        print("The script will still prefer PubChem SMILES if found, then CoolProp's own SMILES.")
        print("-" * 50)
    
    # Define the output file path
    save_path = "data/smi_ted_finetune_data"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    csv_file = "data/smi_ted_finetune_data/coolprop_thermo_data.csv"
    get_coolprop_data_to_csv(csv_file)