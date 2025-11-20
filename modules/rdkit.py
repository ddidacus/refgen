from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger 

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

def validity_filter(text):
    """ Enhanced validity filter that checks for valence errors and radicals"""
    try:
        # Extract SMILES from text
        smiles = text.split("</smiles>")[0]
        
        # First, try to create molecule with full sanitization
        # This will catch most invalid molecules including valence errors
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Check molecular weight
        if Descriptors.MolWt(mol) <= 0:
            return None
        
        #Check for PFAS (Per- and polyfluoroalkyl substances)
        if is_pfas(mol):
            return None
        
        # Check for radicals (atoms with unpaired electrons)
        # This works after sanitization
        for atom in mol.GetAtoms():
            try:
                if atom.GetNumRadicalElectrons() > 0:
                    return None  # Reject molecules with radicals
            except:
                # If we can't check radicals, assume it might be problematic
                return None
        
        # If we reach here, molecule passes all validity checks
        return smiles
        
    except:
        return None