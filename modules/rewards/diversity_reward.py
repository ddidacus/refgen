import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from collections import defaultdict, OrderedDict
import time
from typing import List, Set, Dict

class DiversityReward:
    def __init__(self, 
                 device: str = 'cpu',
                 fp_radius: int = 2,
                 fp_bits: int = 2048,
                 penalty_type: str = 'exponential',  # 'exponential', 'linear', 'binary'
                 memory_size: int = 200,  # How many molecules to remember
                 similarity_threshold: float = 0.9,
                 verbose: bool = False
                 ):  # Tanimoto similarity threshold
        """
        Initializes the DiversityReward class with robust parameter handling.
        """
        self.device = device
        self.verbose = verbose
        
        self.fp_radius = fp_radius
        self.fp_bits = fp_bits
        self.penalty_type = penalty_type
        self.memory_size = memory_size
        self.similarity_threshold = similarity_threshold
        
        # Memory structures - using OrderedDict to maintain insertion order
        self.seen_molecules: OrderedDict = OrderedDict()  # {canonical_smiles: timestamp}
        self.molecule_fingerprints: List[tuple] = []  # (fingerprint, canonical_smiles, count, timestamp)
        self.molecule_counts: Dict[str, int] = defaultdict(int)  # Count of each molecule
        
        print(f"[+] DiversityReward initialized with {penalty_type} penalty, memory_size={memory_size}")

    def _get_fingerprint(self, smiles: str):
        """Generate Morgan fingerprint for a SMILES string."""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol, self.fp_radius, nBits=self.fp_bits
            )
            return fp
        except:
            return None

    def _find_similar_molecules(self, smiles: str, fingerprint):
        """Find molecules in memory that are similar to the given SMILES."""
        if fingerprint is None:
            return []
        
        similar_molecules = []
        for stored_fp, stored_smiles, count, timestamp in self.molecule_fingerprints:
            similarity = DataStructs.TanimotoSimilarity(fingerprint, stored_fp)
            if similarity >= self.similarity_threshold:
                similar_molecules.append((stored_smiles, similarity, count))
        
        return similar_molecules

    def _calculate_penalty(self, count: int) -> float:
        """Calculate penalty based on how many times we've seen this molecule."""
        if count <= 1:
            return 0.0
        
        if self.penalty_type == 'exponential':
            # Exponential penalty: penalty increases exponentially with count
            return 1.0 - np.exp(-0.5 * (count - 1))
        elif self.penalty_type == 'linear':
            # Linear penalty: penalty increases linearly
            return min(0.9, 0.1 * (count - 1))
        elif self.penalty_type == 'binary':
            # Binary penalty: 0 for first occurrence, fixed penalty for repeats
            return 0.5 if count > 1 else 0.0
        else:
            raise ValueError(f"Unknown penalty type: {self.penalty_type}")

    def _update_memory(self, smiles: str, fingerprint):
        """Update the memory with the new molecule"""
        # Convert to canonical SMILES for consistent comparison
        try:
            mol = Chem.MolFromSmiles(smiles)
            canonical_smiles = Chem.MolToSmiles(mol, canonical=True) if mol else smiles
        except:
            canonical_smiles = smiles
        
        current_time = time.time()
        
        # Update exact matches count and OrderedDict
        self.molecule_counts[canonical_smiles] += 1
        self.seen_molecules[canonical_smiles] = current_time  # This will update timestamp if exists
        
        # Update fingerprint memory
        if fingerprint is not None:
            # Check if we already have this fingerprint
            found = False
            for i, (stored_fp, stored_smiles, count, timestamp) in enumerate(self.molecule_fingerprints):
                if DataStructs.TanimotoSimilarity(fingerprint, stored_fp) >= 0.99:  # Almost identical
                    # Update count and timestamp
                    self.molecule_fingerprints[i] = (stored_fp, stored_smiles, count + 1, current_time)
                    found = True
                    break
            
            if not found:
                # Add new fingerprint
                self.molecule_fingerprints.append((fingerprint, canonical_smiles, 1, current_time))
        
        # Cleanup memory if it gets too large - remove OLDEST entries
        if len(self.molecule_fingerprints) > self.memory_size:
            # Sort by timestamp and keep most recent
            self.molecule_fingerprints.sort(key=lambda x: x[3])  # Sort by timestamp
            self.molecule_fingerprints = self.molecule_fingerprints[-self.memory_size:]
        
        if len(self.seen_molecules) > self.memory_size:
            # Remove oldest entries from OrderedDict (FIFO behavior)
            to_remove = len(self.seen_molecules) - self.memory_size
            for _ in range(to_remove):
                oldest_smiles, _ = self.seen_molecules.popitem(last=False)  # Remove oldest (FIFO)
                if oldest_smiles in self.molecule_counts:
                    del self.molecule_counts[oldest_smiles]

    def __call__(self, smiles_string: str) -> float:
        """
        Calculate diversity reward for a given SMILES string.
        Returns values in [0, 1] range.
        """
        mol = Chem.MolFromSmiles(smiles_string)
        if mol is None:
            print(f"Invalid SMILES string: {smiles_string}")
            return 0.0
        
        # Convert to canonical SMILES
        try:
            canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        except:
            canonical_smiles = smiles_string
        
        # Get fingerprint
        fingerprint = self._get_fingerprint(canonical_smiles)
        
        # Check for exact matches first
        exact_count = self.molecule_counts.get(canonical_smiles, 0)
        
        # Check for similar molecules
        similar_molecules = self._find_similar_molecules(canonical_smiles, fingerprint)
        
        # Calculate penalty
        max_penalty = 0.0
        
        # Penalty for exact matches
        if exact_count > 0:
            exact_penalty = self._calculate_penalty(exact_count + 1)  # +1 because we're adding this one
            max_penalty = max(max_penalty, exact_penalty)
            if self.verbose:
                print(f"Exact match found for {canonical_smiles}, count: {exact_count + 1}, penalty: {exact_penalty:.3f}")
        
        # Penalty for similar molecules
        for similar_smiles, similarity, count in similar_molecules:
            if similar_smiles != canonical_smiles:  # Don't double-count exact matches
                similar_penalty = self._calculate_penalty(count) * similarity
                max_penalty = max(max_penalty, similar_penalty)
                if self.verbose:
                    print(f"Similar molecule found: {similar_smiles} (sim: {similarity:.3f}, count: {count}), penalty: {similar_penalty:.3f}")
        
        # Update memory
        self._update_memory(canonical_smiles, fingerprint)
        
        # Calculate final reward (1.0 - penalty) - NO diversity_weight applied here
        diversity_reward = 1.0 - max_penalty
        if self.verbose:
            print(f"Diversity reward for {canonical_smiles}: {diversity_reward:.3f} (penalty: {max_penalty:.3f})")
        return float(diversity_reward)

    def reset_memory(self):
        """Reset the diversity memory (useful for new training runs)."""
        self.seen_molecules.clear()
        self.molecule_fingerprints.clear()
        self.molecule_counts.clear()
        if self.verbose:
            print("[+] Diversity reward memory reset")

    def get_memory_stats(self) -> dict:
        """Get statistics about the current memory state."""
        return {
            'unique_molecules': len(self.seen_molecules),
            'total_fingerprints': len(self.molecule_fingerprints),
            'most_common_count': max(self.molecule_counts.values()) if self.molecule_counts else 0,
            'average_count': np.mean(list(self.molecule_counts.values())) if self.molecule_counts else 0
        } 