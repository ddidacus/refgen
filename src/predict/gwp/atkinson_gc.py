"""
This script estimates the atmospheric reaction rate constant between a chemical compound and hydroxyl (OH) radicals.
The estimation is based on the AOPWIN (Atmospheric Oxidation Program for Windows) methodology,
primarily using group contribution methods and substituent factors documented in AOPWIN's Appendix I
as well as the methodology and data described in the paper by Kwok and Atkinson (1995).

The script parses a SMILES string of a molecule, identifies relevant structural fragments,
and applies rate constants and factors from various tables.
to calculate contributions from different reaction pathways:
1.  H-atom abstraction from C-H, O-H, S-H, and Si-O-H bonds.
2.  OH radical addition to non-aromatic carbon-carbon double and triple bonds.
3.  OH radical addition to aromatic rings.
4.  OH radical interaction with specific functional groups (e.g., containing N, S, P).

The data for rate constants and factors (k_group_rate_298k, F_X_factors_298k,
k_add_unsaturated_298k, C_X_factors_298k, aromatic_parent_k_298k, sigma_plus_factors)
"""

from rdkit import Chem   
import math
import json

# --- Data from AOPWIN Appendix I ---
# Based on Tables 1-10. All rates/factors assumed at 298 K unless noted.

# Table 1 & Others: Group Rate Constants for H-Abstraction & Radical Reaction (k x 10^12 cm3/molecule/sec)
# Consolidates H-abstraction, N/S/P interactions, initial additions etc.
k_group_rate_298k = {
    # H-Abstraction Base Rates
    'k(-CH3)': 0.136,
    'k(-CH2-)': 0.934,
    'k(>CH-)': 1.94,
    'k(>C<)': 0.0,    # Explicitly zero
    'k(-OH_abst)': 0.14, # H abstraction from O-H
    # N-containing Group Rates (Interaction/Abstraction - see footnotes for restrictions)
    'k(-NH2_aliph)': 21.0, # Aliphatic only
    'k(-NH-_aliph)': 63.0,  # Aliphatic only
    'k(>N-_aliph)': 66.0,   # Aliphatic only
    'k(-NH-C(=O))': 5.5,   # Amide NH
    'k(>N-C(=O))': 15.0,    # Amide N<
    'k(NH2-C(=O))': 2.0,    # Primary Amide group itself? Ambiguous, could be interaction or alpha-H effect. Assume interaction.
    'k(>N-NO)': 0.0,
    'k(>N-NO2)': 1.3,
    'k(N-OH)': 0.0,
    'k(N+5_valence)': 0.0, # Non-aromatic N+5
    'k(aromatic_N+5)': 10.0, # Aromatic N+5
    'k(-N<_3mem_ring)': 6.0, # Aziridine type
    'k(-N<_4mem_ring)': 15.0,
    'k(multi_ring_N)': 6.0,  # Nitrogen in fused rings?
    'k(N-C(=O)-N)': 1.0,  # Urea type interaction?
    'k(N-P(=O))': 27.5,
    'k(P(=S)NH-)': 178.0, # Interaction with NH in this group?
    'k(N-C(=O)-O)': 2.7, # Carbamate N-interaction?
    # S-containing Group Rates
    'k(-SH_abst)': 32.5,   # H abstraction from S-H
    'k(-S-)': 1.7,     # Sulfide interaction
    'k(-S-S-)': 225.0,   # Disulfide interaction
    'k(>P=S)': 53.0,     # P=S interaction
    'k(N-C(=O)-S)': 11.9, # Thiocarbamate interaction (N side)
    'k(S-C(=O)-N)': 11.9, # Thiocarbamate interaction (S side)
    'k(SH-C(=O))': 11.9,  # Thioacid SH interaction? Or alpha H? Assume interaction.
    'k(-S-C(=O))': 1.0,   # Thioester S interaction? Or alpha H? Assume interaction.
    'k(-S(=O)-)': 60.0,   # Sulfoxide interaction
    # P-containing Group Rates
    'k(>P=O)': 0.0,     # P=O interaction
    # Se-containing Group Rates
    'k(-Se-)': 65.0,    # Selenide interaction
    'k(-Se-C(=O))': 12.0, # Selenoester interaction?
    # O-containing Group Rates (Specific additions/interactions)
    'k(C(=O)-OH)': 0.52, # Carboxylic acid addition
    'k(-O-OH)': 4.0,    # Hydroperoxide group interaction? (-OOH H abstraction likely covered by k(-OH))
    'k(R-ONO2)': 0.36,   # Alkyl nitrate addition
    'k(R-NO2)': 0.13,    # Nitroalkane addition
    'k(-O-N=O)': 0.13,   # Alkyl nitrite addition
    # Si-containing Group Rates
    'k(Si-OH_abst)': 3.45, # H abstraction from Si-O-H
    'k(-SCl)': 0.0,
    'k(-SF)': 0.0,
    'k(-SN)': 0.0,
}

# Table 5 & 10: Substituent F(X) Factors for H-Abstraction at 298 K
# Includes Ring Strain Factors from Table 10
F_X_factors_298k = {
    '-CH3': 1.00,
    '-CH2-': 1.23,
    '>CH-': 1.23,
    '>C<': 1.23, # Paper used 1.23, AOPWIN Table 5 seems consistent
    # Halogenated Aliphatics
    '-F': 0.094,
    '-Cl': 0.38,
    '-Br': 0.28,
    '-I': 0.53,
    '-CH2Cl': 0.36,
    '-CH2Br': 0.46,
    '-CH2F': 0.61,
    '-CH2I': 0.46, # Estimated = -CH2Br
    '-CHCl2': 0.36,
    '-CHF2': 0.13,
    '-CHBr2': 0.46,
    '-CHI2': 0.46, # Estimated = -CHBr2
    '-CCl3': 0.069,
    '-CF3': 0.071,
    '-CBr3': 0.07, # Estimated
    '-CI3': 0.07,  # Estimated
    '-CF2Cl': 0.031,
    '-CFCl2': 0.044, # New value from AOPWIN Appendix I
    '-CHFCl': 0.21, # Assumed = -CHF- factor below? Needs clarification how AOPWIN uses this. Assigning to -CHF-.
    '-CHF-': 0.21,  # Kwok 1995 value for this group (Table 2) / AOPWIN T5 #101 -CH-F
    '-CF2-': 0.018, # New value (T5 #105)
    '-CH(Halogen)C=O': 3.1, # T5 #73 - special combination factor
    '-CH(NO2)C=O': 1.3,    # T5 #74 - special combination factor
    '-CH(NO2)Halogen': 0.21,# T5 #75 - special combination factor
    '>C(NO2)C=O-': 1.3,    # T5 #76 - special combination factor
    '>C(ONO2)C=O-': 1.3,   # T5 #77 - special combination factor
    '-CH(ONO2)C=O': 1.3,   # T5 #78 - special combination factor
    '-CH-Cl': 0.36, # T5 #57 (Same as -CHCl2 ?)
    '-CH-Br': 0.46, # T5 #102 (Same as -CHBr2 ?)
    '-CH-I': 0.53,  # T5 #103 (Same as -I ?)
    '-C-2Halogens': 0.25, # T5 #106 Estimated
    '-C-3Halogens': 0.069, # T5 #62 Estimated = -CCl3
    '-C-Halogen': 1.00,  # T5 #107
    # Carbonyls / Esters / Acids
    '-CH2C(=O)-': 3.9, # Alpha to carbonyl C=O
    '>CHC(=O)-': 3.9,  # Alpha to carbonyl C=O
    '>CC(=O)-': 3.9,   # Alpha to carbonyl C=O
    'alpha-C=O': 3.9,  # Generic factor for H alpha to C=O
    '=O': 8.7,       # Factor for H *on* C=O (aldehydic H) - applied differently? See calc function. AOPWIN T5#29
    '-C(=O)-': 0.75,   # Group attached *to* the C=O carbon (ketone) T5#37
    '-CHO': 0.75,      # Group attached *to* the C=O carbon (aldehyde) T5#38
    '-C(=O)Cl': 0.067, # T5 #36
    '-C(=O)OR': 0.74,  # Ester group attached via C (T5 #39)
    '-OC(=O)R': 1.6,   # Ester group attached via O (T5 #35)
    '-C(=O)OH': 0.74,  # Carboxylic acid group (From Kwok '95 Table 2, not explicitly in AOPWIN T5?) Retaining.
    '-C(=O)-halogen': 0.067, # T5 #90 Estimated
    '-C(=O)-C(3 halogens)': 0.11, # T5 #91
    '-C(=O)-C(2 halogens)': 0.4,  # T5 #92 Estimated
    # Oxygenated (non-carbonyl)
    '-OH': 3.5,       # T5 #31
    '>C-OH': 3.8,      # T5 #108 Factor for H alpha to tert-alcohol C
    '-O-': 6.1,       # AOPWIN Value
    # --- Specific Fluoroalkoxy Substituent Factors from Kwok & Atkinson (1995) Table 2 ---
    '-OCF3': 0.17,
    '-OCF2-': 0.17, # Assuming this factor applies if O attached to a CF2 within a chain
    '-OCHF2': 0.17,
    '-OCH2F': 0.17,
    '-OCH2CF3': 0.44,
    '-OCH(CF3)2': 0.44,
    '-OCHClCF3': 0.44, # Added from K&A95 Table 2 factors
    'CH2-O-': 3.5,     # T5 #69 Factor for H on CH2 if one substituent is -O-
    '>CH-O-': 3.5,     # T5 #69 Factor for H on CH if one substituent is -O- (Assumed same as CH2-O-)
    '>C-O-': 3.5,      # T5 #79 Factor for H on CH3/CH2/CH if one substituent is >C-O- group (tert-ether C)?
    '2nd_-O-_factor': 0.6, # T5 #70 Multiplicative factor if >1 ether linkage on same C? Applied AFTER F(-O-)? Needs clarification. Assuming multiplicative.
    '-O-O-': 1.0,     # T5 #64 Peroxide linkage - Estimated
    '-O-N=': 0.18,     # T5 #65 Nitrite/Nitrosamine O-linkage?
    '-O-C(=O)-CF3': 0.36, # T5 #85
    '-O-C(=O)C(3 halogens)': 0.36, # T5 #86 Estimated
    '-O-C(=O)C(2 halogens)': 0.80, # T5 #87 Estimated
    '-O-C(=O)C(1 halogen)': 1.0,  # T5 #88 Estimated
    '-O-S(=O)': 0.7, # T5 #89 Sulfate/sulfonate ester O-linkage
    '-O-C(fluorinated)': 0.2, # T5 #94 Factor for H on C alpha to this type of ether O
    '-O-C(halogenated)': 1.0, # T5 #95 Factor for H on C alpha to this type of ether O
    '-O-C-C(fluorinated)': 0.75,# T5 #96 Factor for H on C beta to this type of ether O
    '-O-C-C(halogenated)': 1.0, # T5 #97 Factor for H on C beta to this type of ether O
    '-C(fluorinated)-O-': 0.35, # T5 #98 Factor for H on C alpha to O, where C itself is fluorinated
    '-C(halogenated)-O-': 0.75, # T5 #99 Factor for H on C alpha to O, where C itself is halogenated
    '2nd_-CF2-_factor': 1.23,   # T5 #109 Multiplicative factor for H on C attached to a CF2 *and* another CF2? Needs clarification.
    # Nitrogenated
    '-NH2': 9.3,       # T5 #45
    '-NH-': 9.3,       # T5 #46
    '-N<': 9.3,        # T5 #47 (tertiary amine N)
    '-NNO': 9.3,       # T5 #48 Nitrosamine group
    '-NNO2': 9.3,      # T5 #49 Nitramine group
    '-NO2': 0.0,       # T5 #50 Nitro group
    '-CH2NO2': 0.14,   # T5 #68 (also >CHNO2, >CNO2)
    '>CHNO2': 0.14,    # T5 #67
    '>CNO2': 0.14,     # T5 #66
    '-CH2ONO2': 0.20,  # T5 #7 Alpha to nitrate
    '>CHONO2': 0.20,   # T5 #16 Alpha to nitrate
    '>CONO2': 0.20,    # T5 #23 Alpha to nitrate
    '-ONO2': 0.04,      # T5 #33 Nitrate group itself
    '-CN': 0.19,       # T5 #34 Nitrile group
    '-CH2CN': 0.12,    # T5 #8 Alpha to nitrile
    '=N': 1.0,         # T5 #55 Estimated (imine N?)
    'N-C(=O)-S': 4.1,  # T5 #81 Thiocarbamate N-side
    'S-C(=O)-N': 4.1,  # T5 #82 Thiocarbamate S-side
    'N-C(=O)': 4.1,    # T5 #83 Amide N-side? Estimated
    'S-C(=O)': 4.1,    # T5 #84 Thioester S-side? Estimated
    'N+5_valence_factor': 9.3, # T5 #100 Estimated = -N<
    'N-C(=O)O-': 7.5,   # T5 #110 Carbamate N-side
    'N-C(=O)N-': 4.8,   # T5 #111 Urea N-side
    # Sulfur / Phosphorus / Silicon / Metals
    '-SH': 7.8,        # T5 #42 Thiol group
    '-S-': 7.8,        # T5 #43 Thioether linkage
    '-SS-': 7.8,       # T5 #44 Disulfide linkage
    '=S': 7.8,         # T5 #56 Estimated (thione S?)
    'S(+4,+6)': 7.8,    # T5 #58 Estimated (sulfoxide/sulfone S?)
    'Sulfonic_acid': 1.0,# T5 #71 Estimated
    '-OP-': 20.5,       # T5 #51 Phosphate/phosphonate O-P link
    '-SP-': 20.5,       # T5 #52 Thiophosphate/thiophosphonate S-P link
    '-P-': 1.0,        # T5 #53 Estimated (phosphine P?)
    '=P': 1.0,         # T5 #54 Estimated (phosphinidene?)
    '-Si-': 1.1,       # T5 #80 Silane group
    '-Se-': 7.8,       # T5 #93 Estimated = -S-
    'Hg': 60.0,        # T5 #112 Factor for group attached to Hg? Very high.
    'Pb': 13.0,        # T5 #113 Factor for group attached to Pb? High.
    # Other / Unsaturated / Aromatic
    '-Aromatic': 1.0,   # T5 #30 (Phenyl or other aromatic ring)
    '>C=C<': 1.0,       # T5 #40 Alkene group
    '-C#C-': 1.0,       # T5 #41 Alkyne group (# used for triple bond)
    # Ring Strain Factors (Table 10 - same as Kwok 1995)
    'Ring-3': 0.020,
    'Ring-4': 0.28,
    'Ring-5': 0.64,
    'Ring-6': 1.00,
    'Ring-7': 1.00, # Assumed 1.0 if not specified
    'Ring-8': 1.00, # Assumed 1.0 if not specified
}

# Tables 2, 3, 4: OH Addition Rate Constants to Unsaturated Bonds at 298 K (k x 10^12 cm3/molecule/s)
k_add_unsaturated_298k = {
    # Single Olefins (Table 2)
    'CH2=CH-': 26.3,
    'CH2=C<': 51.4, # Note typo in AOPWIN table (CH2=CH<), assuming CH2=C<
    'cis-CH=CH-': 56.4,
    'trans-CH=CH-': 64.0,
    '-CH=C<': 86.9,
    '>C=C<': 110.0,
    'cyclic_-CH=CH-': 56.4, # Assumed same as cis
    # Alkynes (Table 2)
    'HC#C-': 7.0,  # (# used for triple bond)
    '-C#C-': 27.0,
    # Allenes (Table 3)
    'CH2=C=CH-': 31.0,
    '-CH=C=CH-': 57.0,
    'CH2=C=C<': 57.0, # Estimated
    '-CH=C=C<': 85.0, # Estimated
    '>C=C=C<': 110.0, # Estimated
    # Conjugated Dienes (Table 4 - identified by structure/alkyl count)
    # Key format: 'Conj_AlkylCount_StructureExample'
    'Conj_1_CH2=CH-CH=CH-': 105.0,
    'Conj_1_CH2=CH-C(=CH2)-': 105.0, # Isoprene unit
    'Conj_2_CH2=CH-CH=C<': 142.0,
    'Conj_2_CH2=CH-C(=CH)-': 142.0,
    'Conj_2_CH2=C(-)-CH=CH-': 142.0,
    'Conj_2_-CH=CH-CH=CH-': 142.0, # Internal conjugated
    'Conj_2_CH2=C(-)-C(=CH2)-': 142.0, # 2,3-dimethylbutadiene type
    'Conj_3_CH2=CH-C=C<': 190.0,
    'Conj_3_CH2=C(-)-CH=C<': 190.0,
    'Conj_3_-CH=CH-CH=C<': 190.0,
    'Conj_3_CH2=C(-)-C(=CH)-': 190.0,
    'Conj_3_-CH=CH-C(=CH)-': 190.0,
    'Conj_4_>C=CH-CH=C<': 260.0,
    'Conj_4_-CH=C(-)-CH=C<': 260.0,
    'Conj_4_-CH=CH-C=C<': 260.0,
    'Conj_4_CH2=C(-)-C=C<': 260.0,
    'Conj_4_-CH=C(-)-C(=CH)-': 260.0,
    'Conj_5_>C=C(-)-C(=CH)-': 285.0, # Estimated
    'Conj_5_>C=CH-C=C<': 285.0, # Estimated
    'Conj_6_>C=C(-)-C=C<': 350.0, # Estimated
}

# Table 6: Substituent Factors C(X) for OH Addition to C=C / C#C at 298 K
C_X_factors_298k = {
    '-F': 0.21,
    '-Cl': 0.21, # Corrected typo CL -> Cl
    '-Br': 0.26,
    '-I': 0.26,  # Estimated = -Br
    '-CH2Cl': 0.76, # Corrected typo CL -> Cl
    '-CH2Br': 0.76, # Estimated
    '-CH2F': 0.76,  # Estimated
    '-CH2I': 0.76,  # Estimated
    '-CN': 0.16,
    '-CHO': 0.34,
    '-C(=O)CH3': 0.90, # Ketone
    '-C(=O)X': 0.35,   # Carbonyl attached to non-carbon (e.g., acid halide, anhydride C=O?)
    '-C(=O)-C-': 0.90, # Ketone attached to non-CH3 alkyl? (Same as C(=O)CH3)
    '-OCH3': 1.3,      # Methoxy
    '-OR': 1.3,        # Alkoxy (Estimated = -OCH3) T6#18 '-OC **'
    '=O': 1.0,         # Carbonyl oxygen itself (T6#9)? Seems unlikely to be a C(X) factor. Ignore unless context clarifies.
    '-C#C': 0.85,      # Adjacent alkyne? (T6#14 '-C=C **' assuming typo C=C->C#C) OR adjacent alkene? Use 1.3 if alkene. Check context. Assume adjacent alkene.
    '-C=C': 1.3,       # Adjacent alkene (T6#19)
    '-Phenyl': 1.0,
    '-S-': 1.0,        # Attached Sulfur (Estimated)
    '-O-': 1.0,        # Attached Oxygen (Ether O?) (Estimated)
    '-P': 1.0,         # Attached Phosphorus (Estimated)
    '-N': 0.6,         # Attached Nitrogen (Estimated)
    '=S': 1.0,         # Attached Thione S? (Estimated)
    '=P': 1.0,         # Attached =P ? (Estimated)
    '=N': 1.0,         # Attached Imine N? (Estimated)
    '-NO2': 0.2,
    '-ONO2': 0.2,      # Estimated = -NO2
    'cyclic_C=O': 0.20, # Carbonyl in a ring attached? (e.g. quinone C=C)
    '-C-ONO2': 0.47,   # Alkyl group with nitrate attached (alpha to C=C)
    '-C-NO2': 0.47,    # Alkyl group with nitro attached (alpha to C=C) (Estimated)
    '-C-Halogen': 0.76,# Alkyl group with halogen attached (alpha to C=C)
    '-C-CN': 0.5,      # Alkyl group with cyano attached (alpha to C=C) (Estimated)
    # Alkyl groups have C(X) = 1.0 by definition
    'Alkyl': 1.0,
}

# Table 8: Parent Values for OH Addition to Aromatic Rings at 298 K (k x 10^12 cm3/molecule/sec)
aromatic_parent_k_298k = {
    'Benzene': 1.95, # Value from Kwok & Atkinson 1995 used by AOPWIN
    'Pyrrole': 110.0,
    'Furan': 40.5,
    'Thiophene': 9.53, # Thiofuran -> Thiophene
    'Imidazole': 36.0,
    'Oxazole': 9.1,
    'Thiazole': 1.4,
    'Pyridine': 0.37,
    '1,3,5-Triazine': 0.15,
    'Naphthalene': 21.6,
    'Quinoline': 10.0,
    'Isoquinoline': 14.4, # Estimated IP based
    'Quinoxaline': 2.0,   # Estimated IP based
    'Quinazoline': 2.0,   # Estimated IP based
    'Anthracene': 40.0,  # Revised value
    'Phenanthrene': 13.0, # Revised value
    'Acridine': 27.5,   # Estimated IP based
    'Benzofuran': 37.3,
    'Dibenzofuran': 3.9,
    'Benzopyrrole': 110.0,  # Indole - Analogy
    'Benzothiophene': 30.0, # Analogy
    'Benzimidazole': 36.0,  # Analogy
    'Benzotriazole': 10.0,  # Analogy
    'Benzoxazole': 9.0,     # Analogy
    'Benzothiazole': 7.0,     # Analogy
    'Dibenzothiophene': 30.0, # Analogy
    'Carbazole': 130.0,     # Analogy
    '4_fused_benzenes': 50.0, # Chrysene/Pyrene etc. Estimated IP based
    '5_fused_benzenes': 50.0, # Perylene etc. Estimated IP based
    '6_fused_benzenes': 50.0, # Coronene etc. Estimated IP based
    'Pyrazole': 20.0, # Placeholder - FIND ACTUAL/BETTER ESTIMATE if possible
    '1,2,3-Triazole': 1.0, # Placeholder - FIND ACTUAL/BETTER ESTIMATE if possible
    '1,2,4-Triazole': 1.0, # Placeholder - FIND ACTUAL/BETTER ESTIMATE if possible
    'Tetrazole': 0.5, # Placeholder - FIND ACTUAL/BETTER ESTIMATE if possible
    'Pyrimidine': 0.5, # Placeholder - FIND ACTUAL/BETTER ESTIMATE if possible
    'Pyridazine': 1.0, # Placeholder - FIND ACTUAL/BETTER ESTIMATE if possible
    'Pyrazine': 0.5, # Placeholder - FIND ACTUAL/BETTER ESTIMATE if possible
    'Purine': 10.0, # Placeholder - FIND ACTUAL/BETTER ESTIMATE if possible
}

AROMATIC_PARENT_SMARTS = {
    # --- Fused Systems (Order from more specific/larger to less specific/smaller) ---
    'Purine': Chem.MolFromSmarts('c1nc2[nH]cnc2n1'), # Add before Imidazole, Pyrimidine
    'Carbazole': Chem.MolFromSmarts('c1ccc2c(c1)[nH]c1ccccc12'),
    'Dibenzothiophene': Chem.MolFromSmarts('c1ccc2c(c1)sc1ccccc12'),
    'Dibenzofuran': Chem.MolFromSmarts('c1ccc2c(c1)oc1ccccc12'),
    'Acridine': Chem.MolFromSmarts('c1ccc2nc3ccccc3cc12'),
    'Benzotriazole': Chem.MolFromSmarts('c1ccc2nn[nH]c12'), # Keep before Triazoles
    'Benzimidazole': Chem.MolFromSmarts('[nH]1c2ccccc2nc1'), # Keep before Imidazole
    'Benzoxazole': Chem.MolFromSmarts('c1ccc2ocnc12'),   # Keep before Oxazole
    'Benzothiazole': Chem.MolFromSmarts('c1ccc2scnc12'),   # Keep before Thiazole
    'Quinoxaline': Chem.MolFromSmarts('c1ccc2nccnc12'),   # Keep before Pyrazine
    'Quinazoline': Chem.MolFromSmarts('c1cccc2cncnc12'),  # Keep before Pyrimidine
    'Isoquinoline': Chem.MolFromSmarts('c1ccc2cnccc12'),  # Keep before Pyridine
    'Quinoline': Chem.MolFromSmarts('c1cccc2ncccc12'),   # Keep before Pyridine
    'Benzothiophene': Chem.MolFromSmarts('c1cccc2sccc12'), # Keep before Thiophene
    'Benzofuran': Chem.MolFromSmarts('c1cccc2occc12'),   # Keep before Furan
    'Benzopyrrole': Chem.MolFromSmarts('c1cccc2[nH]ccc12'), # Indole, Keep before Pyrrole
    'Phenanthrene': Chem.MolFromSmarts('c1ccc2c(c1)ccc3ccccc23'), # Keep before Naphthalene/Benzene
    'Anthracene': Chem.MolFromSmarts('c1ccc2cc3ccccc3cc12'),   # Keep before Naphthalene/Benzene
    'Naphthalene': Chem.MolFromSmarts('c1cccc2ccccc12'),       # Keep before Benzene
    # --- Single Rings ---
    '1,3,5-Triazine': Chem.MolFromSmarts('c1ncncn1'), # Specific isomer
    '1,2,3-Triazole': Chem.MolFromSmarts('c1nn[nH]c1'),
    '1,2,4-Triazole': Chem.MolFromSmarts('c1n[nH]cn1'),
    'Tetrazole': Chem.MolFromSmarts('c1nnn[nH]1'),
    'Pyrimidine': Chem.MolFromSmarts('c1cncnc1'),
    'Pyridazine': Chem.MolFromSmarts('c1cnnc1'),
    'Pyrazine': Chem.MolFromSmarts('c1nccn1'),
    'Pyridine': Chem.MolFromSmarts('c1ncccc1'),
    'Thiazole': Chem.MolFromSmarts('c1scnc1'),
    'Oxazole': Chem.MolFromSmarts('c1ocnc1'),
    'Imidazole': Chem.MolFromSmarts('c1[nH]cnc1'),
    'Pyrazole': Chem.MolFromSmarts('c1cn[nH]c1'),
    'Thiophene': Chem.MolFromSmarts('c1sccc1'),
    'Furan': Chem.MolFromSmarts('c1occc1'),
    'Pyrrole': Chem.MolFromSmarts('c1[nH]ccc1'),
    'Benzene': Chem.MolFromSmarts('c1ccccc1') # Last resort for single 6-C ring
}

# Table 7: Electrophilic Substituent Factors (sigma+) for OH Addition to Aromatics
sigma_plus_factors = {
    # Group: [sigma_meta+, sigma_para+]
    '-NH2': [-0.16, -1.3],
    '-N(CH3)2': [-0.16, -1.7], # Dimethylamino
    '-NHPh': [-0.16, -1.4],    # Anilino
    '-NHC(=O)CH3': [0.21, -0.6], # Acetylamino
    '-NHC(=O)Ph': [0.21, -0.6], # Benzoylamino
    '-OH': [0.121, -0.92],
    '-OCH3': [0.047, -0.778], # Methoxy
    '-OPh': [0.10, -0.50],    # Phenoxy
    '-SCH3': [0.158, -0.604], # Methylthio
    '-CH3': [-0.066, -0.311], # Methyl
    '-CH2CH3': [-0.064, -0.295],# Ethyl
    '-CH(CH3)2': [-0.060, -0.280],# Isopropyl
    '-C(CH3)3': [-0.059, -0.256],# tert-Butyl
    '-Ph': [0.109, -0.179],    # Phenyl
    '-CH2Cl': [0.14, -0.01],   # Chloromethyl
    '-F': [0.352, -0.073],
    '-Br': [0.405, 0.150],
    '-Cl': [0.399, 0.114],
    '-I': [0.359, 0.135],
    '-CF3': [0.520, 0.612],
    '-CN': [0.562, 0.659],
    '-NO2': [0.674, 0.790],
    '-C(=O)OH': [0.322, 0.421], # Carboxy
    '-C(=O)OCH3': [0.368, 0.489],# Carbomethoxy
    '-C(=O)OEt': [0.366, 0.482], # Carboethoxy
    '-CH2C(=O)OEt': [-0.01, -0.164],# Carbethoxymethyl
    '-CH2Br': [0.14, -0.01],   # Bromomethyl (Estimated)
    '-CH2I': [0.14, -0.01],    # Iodomethyl (Estimated)
    '-ONO2': [0.674, 0.790],   # Nitrate (Estimated = -NO2)
    '-C=C': [0.02, 0.02],      # Olefinic (Estimated)
    '-C#C': [0.21, 0.23],      # Acetylenic (Estimated)
    '-OR': [0.047, -0.778],   # Alkoxy (Estimated = -OCH3)
    '-P': [0.0, 0.0],         # Phosphorus (Estimated)
    '-S-': [0.158, -0.604],   # Sulfur (Thioether type, Estimated = -SCH3)
    '-C=O': [0.03, 0.28],      # Carbonyl (Ketone type? Estimated)
    '-CHO': [0.36, 0.22],      # Aldehyde (Estimated)
    '-CCl3': [0.55, 0.65],     # Trichloromethyl (Estimated)
    '-CBr3': [0.55, 0.65],     # Tribromomethyl (Estimated)
    '-CI3': [0.55, 0.65],      # Triiodomethyl (Estimated)
    '-CH2F': [0.10, -0.05],    # Fluoromethyl (Estimated)
    '-CH2-': [-0.064, -0.295], # Methylene link (Estimated = Ethyl)
    '-CH<': [-0.06, -0.280],   # Methine link (Estimated = Isopropyl)
    '-CH(Halogen)-': [0.14, -0.01],# Halo-methine link (Estimated = -CH2Cl)
    '>C<': [-0.059, -0.256],  # Quaternary C link (Estimated = t-Butyl)
    '-NH-': [-0.16, -1.0],     # Secondary Amine (Estimated)
    '-N=': [-0.03, 0.15],      # Imine N? (Estimated)
    '-CH2CN': [0.17, 0.01],    # Cyanomethyl (Estimated)
    '-N=N-': [0.30, 0.64],    # Azo group (Estimated)
    '-OC(=O)-': [0.10, -0.10], # Ester O-link (Estimated)
    '-O-P': [0.10, -0.20],     # Phosphate Ester O-link (Estimated)
    '-S-CN': [0.30, 0.25],     # Thiocyanate (Estimated)
    '-S-CO': [0.20, 0.15],     # Thioester S-link? (Estimated)
    '-O-Halogen': [0.15, -0.10],# Hypohalite? (Estimated)
    # Substituted Phenyl Rings (X=Halogen, NO2, CN primarily)
    '-C6H4X': [0.15, -0.08],   # Monosubst. Phenyl (Used for PCBs)
    '-C6H3X2': [0.28, 0.03],   # Disubst. Phenyl (Used for PCBs)
    '-C6H2X3': [0.40, 0.20],   # Trisubst. Phenyl (Used for PCBs)
    '-C6H1X4': [0.50, 0.35],   # Tetrasubst. Phenyl (Used for PCBs)
    '-C6X5': [0.60, 0.45],     # Pentasubst. Phenyl (Used for PCBs)
    '-S(+6)': [0.50, 0.50],    # Sulfone S? (Estimated)
    '-S(+4)': [0.50, 0.50],    # Sulfoxide S? (Estimated)
    '-N<(carbons)': [-0.16, -1.40], # Tertiary Amine N (Estimated)
    'N+5_valence_sigma': [0.50, 0.50], # N+5 group (Estimated)
    '-SH': [0.20, -0.57],      # Thiol (Estimated)
    '-N<': [0.21, -0.60],      # Tertiary Amine N (Alt Estimate?) T7#65 vs #62? Use #62.
    # Substituted Phenyl Rings attached via Oxygen (X=Halogen, NO2, CN primarily)
    '-O-C6H4X': [0.08, -0.21],  # Monosubst. Phenoxy (Used for PCDD/Fs)
    '-O-C6H3X2': [0.14, -0.12], # Disubst. Phenoxy (Used for PCDD/Fs)
    '-O-C6H2X3': [0.21, -0.02], # Trisubst. Phenoxy (Used for PCDD/Fs)
    '-O-C6H1X4': [0.28, 0.08],  # Tetrasubst. Phenoxy (Used for PCDD/Fs)
}


# --- Calculation Functions (Updated for AOPWIN constants and 298K) ---

def get_atom_f_factor_key(substituant_atom,attached_to_idx, mol):
    """
    Maps an RDKit atom object (a substituent neighbor) to an AOPWIN F(X) factor key.

    This function determines the appropriate key for the `F_X_factors_298k` dictionary
    based on the properties of the `substituant_atom`. It handles various functional
    groups, including simple elements (halogens), carbon groups (aliphatic, aromatic,
    carbonyls, nitriles, unsaturated), oxygen groups (hydroxyl, ethers, specific
    fluoroalkoxy groups), nitrogen groups, sulfur groups, and other elements like P, Si, Se.
    The `attached_to_idx` is used to resolve context for some groups, like ethers.

    Args:
        substituant_atom (rdkit.Chem.Atom): The RDKit atom object representing the substituent
                                           group whose F(X) factor key is needed.
        attached_to_idx (int): The index of the atom in `mol` to which `substituant_atom`
                               is attached. This helps provide context, for example,
                               to identify the "other side" of an ether oxygen.
        mol (rdkit.Chem.Mol): The parent RDKit molecule object.

    Returns:
        str: The AOPWIN F(X) factor key corresponding to the substituent atom.
             Returns the atom's symbol as a fallback if no specific key is found.
    """
    atom = substituant_atom
    symbol = atom.GetSymbol()
    degree = atom.GetDegree()
    hs = atom.GetTotalNumHs()
    is_aromatic = atom.GetIsAromatic()
    charge = atom.GetFormalCharge()
    idx = atom.GetIdx() # Get index of the substituent atom
    
    # Simple elements (Halogens directly attached to the H-abstraction site)
    # These apply when the *neighbor* atom itself is a halogen.
    if symbol == 'F' and degree == 1: return '-F'
    if symbol == 'Cl' and degree == 1: return '-Cl'
    if symbol == 'Br' and degree == 1: return '-Br'
    if symbol == 'I' and degree == 1: return '-I' # Use AOPWIN's -I factor if available, otherwise estimate

    # Carbon groups (The neighbor atom is a Carbon group)
    if symbol == 'C':
        if is_aromatic: return '-Aromatic'

        # --- Check for Carbonyls, Nitriles, Unsaturated first ---
        # (Keep your existing logic here for C=O, C#N, C=C, C#C mapping)
        is_carbonyl_carbon = False
        is_acyl_halide_carbon = False
        is_nitrile_carbon = False
        is_alkene_carbon = False
        is_alkyne_carbon = False

        for bond in atom.GetBonds():
            other_atom = bond.GetOtherAtom(atom)
            bond_type = bond.GetBondType()
            if bond_type == Chem.BondType.DOUBLE and other_atom.GetSymbol() == 'O':
                is_carbonyl_carbon = True
                # Check if it's an acyl halide carbon (bonded to C, =O, and Halogen)
                for neighbor in atom.GetNeighbors():
                    if neighbor.GetSymbol() != 'O' and neighbor.GetAtomicNum() in [9, 17, 35, 53]: # F, Cl, Br, I
                         # Ensure it's not just e.g., F-C=O but R-C(=O)-X
                        if any(n.GetSymbol() == 'C' for n in atom.GetNeighbors()):
                            is_acyl_halide_carbon = True
                            break
                break # Found C=O
            elif bond_type == Chem.BondType.TRIPLE and other_atom.GetSymbol() == 'N':
                is_nitrile_carbon = True
                break
            elif bond_type == Chem.BondType.DOUBLE and other_atom.GetSymbol() == 'C':
                is_alkene_carbon = True
                # Don't break here, check for other bonds too? No, C=C is defining.
                break
            elif bond_type == Chem.BondType.TRIPLE and other_atom.GetSymbol() == 'C':
                is_alkyne_carbon = True
                break

        if is_carbonyl_carbon:
            # Check for specific carbonyl types
            neighbors = atom.GetNeighbors()
            is_aldehyde = any(n.GetSymbol() == 'H' for n in neighbors) # Aldehyde C (neighbor is C-H=O)
            is_acid = any(n.GetSymbol() == 'O' and n.GetTotalNumHs() == 1 and n.GetDegree() == 2 for n in neighbors) # Acid C (neighbor is C(=O)OH)
            # Check for Ester C: Bonded to =O and an -OR group (O degree 2, not OH)
            is_ester_co = any(n.GetSymbol() == 'O' and n.GetDegree() == 2 and n.GetTotalNumHs() == 0 for n in neighbors if n.GetSymbol() == 'O')

            if is_acyl_halide_carbon: return '-C(=O)-halogen' # Factor for C=O attached to Halogen (e.g., -C(=O)Cl) T5#90/36
            if is_aldehyde: return '-CHO'              # Factor for C=O in Aldehyde (T5#38)
            if is_acid: return '-C(=O)OH'          # Factor for C=O in Acid (Use value from F_X, likely 0.74 like ester)
            if is_ester_co: return '-C(=O)OR'          # Factor for C=O in Ester (T5#39)

            # Check for halogenated ketone type neighbors
            num_alpha_halogens = 0
            for n in neighbors:
                 if n.GetSymbol() == 'C': # Check C neighbor of C=O
                     num_alpha_halogens = sum(1 for nn in n.GetNeighbors() if nn.GetAtomicNum() in [9, 17, 35, 53])
                     break # Assume only one C neighbor matters for this check? Needs review.
            if num_alpha_halogens >= 3: return '-C(=O)-C(3 halogens)' # T5#91
            if num_alpha_halogens == 2: return '-C(=O)-C(2 halogens)' # T5#92
            # If not aldehyde, acid, ester, or halo-ketone, assume generic Ketone
            return '-C(=O)-' # Factor for generic Ketone C=O (T5#37)

        if is_nitrile_carbon: return '-CN' # Factor for C#N group (T5#34)
        if is_alkene_carbon: return '>C=C<' # Factor for C=C group (T5#40)
        if is_alkyne_carbon: return '-C#C-' # Factor for C#C group (T5#41)

        # --- Handle Halogenated Aliphatic Carbon Groups ---
        # Count specific halogens attached *to this neighbor carbon*
        num_F = 0
        num_Cl = 0
        num_Br = 0
        num_I = 0
        for neighbor in atom.GetNeighbors():
            atomic_num = neighbor.GetAtomicNum()
            if atomic_num == 9: num_F += 1
            elif atomic_num == 17: num_Cl += 1
            elif atomic_num == 35: num_Br += 1
            elif atomic_num == 53: num_I += 1
        num_halogens = num_F + num_Cl + num_Br + num_I

        # Effective degree (non-hydrogen neighbors)
        effective_degree = atom.GetDegree() - hs

        # Based on Hydrogen count (hs)
        if hs == 3: # -CH3 group (neighbor is methyl)
             return '-CH3' # T5#1

        elif hs == 2: # -CH2X groups (neighbor is methylene)
            if num_F == 1: return '-CH2F' # T5#5
            if num_Cl == 1: return '-CH2Cl' # T5#3 (Typo in table? CL)
            if num_Br == 1: return '-CH2Br' # T5#4
            if num_I == 1: return '-CH2I' # T5#9
            # Check for other substituents if not halogenated
            if any(n.GetSymbol() == 'O' for n in atom.GetNeighbors()): # Simple check for -CH2-O- type
                 # Check if O is part of ONO2 -> -CH2ONO2 (T5#7)
                 is_ono2 = False
                 for n in atom.GetNeighbors():
                     if n.GetSymbol() == 'O':
                         # Check if this O is bonded to N which is bonded to =O and O
                         for nn in n.GetNeighbors():
                             if nn.GetSymbol() == 'N':
                                 o_count = 0
                                 has_double_bond_o = False
                                 for nnn in nn.GetNeighbors():
                                     if nnn.GetSymbol() == 'O':
                                         o_count += 1
                                         bond = mol.GetBondBetweenAtoms(nn.GetIdx(), nnn.GetIdx())
                                         if bond and bond.GetBondType() == Chem.BondType.DOUBLE:
                                             has_double_bond_o = True
                                 # Basic check for O-N(=O)O structure
                                 if o_count >= 2: #and has_double_bond_o: # simplified check
                                     is_ono2 = True
                                     break
                         if is_ono2: break
                 if is_ono2: return '-CH2ONO2'

            if any(n.GetSymbol() == 'N' for n in atom.GetNeighbors()):
                 # Check for -CH2NO2 (T5#68)
                 is_no2 = False
                 for n in atom.GetNeighbors():
                    if n.GetSymbol() == 'N' and n.GetFormalCharge() == 1:
                         o_neighbors = [nn for nn in n.GetNeighbors() if nn.GetSymbol() == 'O']
                         if len(o_neighbors) == 2:
                             is_no2 = True
                             break
                 if is_no2: return 'CH2-NO2' # Key is specific T5#68

            # If no specific group identified, return base methylene
            return '-CH2-' # T5#2

        elif hs == 1: # >CHX or >CHX2 groups (neighbor is methine)
            # Check dihalo first
            if num_F == 2: return '-CHF2' # T5#12
            if num_Cl == 2: return '-CHCl2' # T5#11
            if num_Br == 2: return '-CHBr2' # T5#13
            if num_I == 2: return '-CHI2' # T5#14
            # Check mixed dihalo
            if num_F == 1 and num_Cl == 1: return '-CHF-' # Use T5#101 as approximation for -CHFCl (0.21 vs 0.2)
            # Add other mixed dihalos if needed, e.g., -CHFBr -> use -CHF-?
            # Check monohalo
            if num_F == 1: return '-CHF-' # T5#101
            if num_Cl == 1: return '-CH-Cl' # T5#57 (Typo CL?)
            if num_Br == 1: return '-CH-Br' # T5#102
            if num_I == 1: return '-CH-I' # T5#103
            # Check for other substituents if not halogenated
            if any(n.GetSymbol() == 'O' for n in atom.GetNeighbors()):
                # Check >CHONO2 (T5#16)
                # Similar logic as for CH2ONO2 needed here... omitted for brevity, assume fall through for now
                # Check >CH-O- (T5#69 applies to H *on* CH)
                 pass # Fall through to >CH-

            if any(n.GetSymbol() == 'N' for n in atom.GetNeighbors()):
                 # Check for >CHNO2 (T5#67)
                 is_no2 = False # Redundant check, simplify later
                 for n in atom.GetNeighbors():
                    if n.GetSymbol() == 'N' and n.GetFormalCharge() == 1:
                         o_neighbors = [nn for nn in n.GetNeighbors() if nn.GetSymbol() == 'O']
                         if len(o_neighbors) == 2:
                             is_no2 = True
                             break
                 if is_no2: return '>CHNO2' # Key T5#67

            # If no specific group identified, return base methine
            return '>CH-' # T5#10

        elif hs == 0: # Quaternary C or internal X2C< / X3C-
            # Check trihalo first (usually terminal like -CF3 attached to only one other C)
            if num_halogens == 3:
                if num_F == 3: return '-CF3' # T5#19
                if num_Cl == 3: return '-CCl3' # T5#18
                if num_Br == 3: return '-CBr3' # T5#20
                if num_I == 3: return '-CI3' # T5#21
                if num_F == 2 and num_Cl == 1: return '-CF2Cl' # T5#24
                if num_F == 1 and num_Cl == 2: return '-CFCl2' # T5#104
                # Fallback for other mixed trihalos
                return '-C-3Halogens' # T5#62

            # Check dihalo (can be internal like -CF2- or part of C(X)2R1R2 )
            elif num_halogens == 2:
                # Prioritize the specific Fluorine case which has a unique factor
                if num_F == 2:
                    return '-CF2-' # T5#105
                # Add specific checks here if -CCl2-, -CBr2- etc. get specific factors later
                # Fallback for other dihalos (mixed or Cl/Br/I)
                return '-C-2Halogens' # T5#106

            # Check monohalo (Quaternary C bonded to 1 halogen and >=1 other non-H groups)
            elif num_halogens == 1:
                return '-C-Halogen' # T5#107 (Factor is 1.0)

            # Check for >CNO2 if needed before final fallback
            # (Keeping the >CNO2 check logic you might have added)
            is_no2 = False
            for n in atom.GetNeighbors():
                if n.GetSymbol() == 'N' and n.GetFormalCharge() == 1:
                    o_neighbors = [nn for nn in n.GetNeighbors() if nn.GetSymbol() == 'O']
                    if len(o_neighbors) == 2:
                        is_no2 = True
                        break
            if is_no2: return '>CNO2' # Key T5#66

            # If no halogens or specific groups identified, it's a standard quaternary C
            else: # num_halogens == 0
                return '>C<'

    # --- Oxygen groups ---
    # Need to differentiate -O-C(fluorinated) vs -O-C(halogenated) vs -O- regular ether based on *neighbor of O*
    if symbol == 'O':
        # Hydroxyl group attached directly
        if degree == 1 and hs == 1: return '-OH' # T5#31

        # Ether linkage or similar
        if degree == 2 and hs == 0:
            # Find the atom on the "other side" of this Oxygen
            other_neighbor = None
            for n in atom.GetNeighbors():
                if n.GetIdx() != attached_to_idx:
                    other_neighbor = n
                    break

            # Check if the other side defines a specific Fluoroalkoxy group
            if other_neighbor and other_neighbor.GetSymbol() == 'C':
                other_C = other_neighbor
                other_C_hs = other_C.GetTotalNumHs()
                num_F_on_other_C = sum(1 for nn in other_C.GetNeighbors() if nn.GetSymbol() == 'F')
                # We need the degree of the other C *excluding* the bond to the current Oxygen atom
                # For terminal groups like -CF3, this is complex. Let's check specific structures.

                # Check for -OCF3: Other C bonded only to this O and 3 F
                if other_C.GetDegree() == 4 and other_C_hs == 0 and num_F_on_other_C == 3:
                     # Verify other_C is only bonded to atom (Oxygen) and 3 F
                     actual_neighbors = [neigh.GetSymbol() for neigh in other_C.GetNeighbors()]
                     if actual_neighbors.count('F') == 3 and actual_neighbors.count('O') == 1:
                          # Ensure the 'O' neighbor is the current Oxygen atom 'atom'
                          o_neighbor_idx = [neigh.GetIdx() for neigh in other_C.GetNeighbors() if neigh.GetSymbol() == 'O'][0]
                          if o_neighbor_idx == atom.GetIdx():
                               print(f"DEBUG: Correctly identified -OCF3 substituent for O atom {atom.GetIdx()}")
                               return '-OCF3' # Factor 0.17

                # Check for -OCHF2: Other C bonded only to this O, 1 H, 2 F
                if other_C.GetDegree() == 4 and other_C_hs == 1 and num_F_on_other_C == 2:
                     actual_neighbors = [neigh.GetSymbol() for neigh in other_C.GetNeighbors()]
                     num_H_explicit_other_C = sum(1 for nn in other_C.GetNeighbors() if nn.GetSymbol() == 'H') # Explicit H check
                     if actual_neighbors.count('F') == 2 and actual_neighbors.count('O') == 1 and (other_C_hs == 1 or num_H_explicit_other_C == 1) :
                          o_neighbor_idx = [neigh.GetIdx() for neigh in other_C.GetNeighbors() if neigh.GetSymbol() == 'O'][0]
                          if o_neighbor_idx == atom.GetIdx():
                               print(f"DEBUG: Correctly identified -OCHF2 substituent for O atom {atom.GetIdx()}")
                               return '-OCHF2' # Factor 0.17

                # Check for -OCH2F: Other C bonded only to this O, 2 H, 1 F
                if other_C.GetDegree() == 4 and other_C_hs == 2 and num_F_on_other_C == 1:
                     actual_neighbors = [neigh.GetSymbol() for neigh in other_C.GetNeighbors()]
                     num_H_explicit_other_C = sum(1 for nn in other_C.GetNeighbors() if nn.GetSymbol() == 'H')
                     if actual_neighbors.count('F') == 1 and actual_neighbors.count('O') == 1 and (other_C_hs == 2 or num_H_explicit_other_C == 2):
                          o_neighbor_idx = [neigh.GetIdx() for neigh in other_C.GetNeighbors() if neigh.GetSymbol() == 'O'][0]
                          if o_neighbor_idx == atom.GetIdx():
                               print(f"DEBUG: Correctly identified -OCH2F substituent for O atom {atom.GetIdx()}")
                               return '-OCH2F' # Factor 0.17

                # Check for -OCF2- (part of chain like -OCF2CF3): Other C bonded to this O, 2 F, and *another non-H*
                if other_C.GetDegree() == 4 and other_C_hs == 0 and num_F_on_other_C == 2:
                     non_F_non_O_neighbors = [n for n in other_C.GetNeighbors() if n.GetIdx() != atom.GetIdx() and n.GetSymbol() != 'F']
                     if len(non_F_non_O_neighbors) == 1 and non_F_non_O_neighbors[0].GetSymbol() != 'H':
                         # Check the neighbor is not the atom we attached from
                         if non_F_non_O_neighbors[0].GetIdx() != attached_to_idx:
                              print(f"DEBUG: Correctly identified -OCF2- substituent for O atom {atom.GetIdx()}")
                              return '-OCF2-' # Factor 0.17

                # Add robust checks for the 0.44 factor groups using SMARTS if needed:
                # pattern_OCHCF32 = Chem.MolFromSmarts('[OX2H0]-[CX4H1](-[#6](-[#9])(-[#9])-[#9])-[#6](-[#9])(-[#9])-[#9]')
                # pattern_OCH2CF3 = Chem.MolFromSmarts('[OX2H0]-[CX4H2]-[#6](-[#9])(-[#9])-[#9]')

            # --- Fallback if no specific fluoroalkoxy group matched ---
            # Check for Ester O, Nitrite O, Sulfate O, Peroxide O
            is_ester_oc = any(n.GetSymbol() == 'C' and any(nn.GetSymbol() == 'O' and nn.GetDegree()==1 for nn in n.GetNeighbors()) for n in atom.GetNeighbors() if n.GetSymbol() == 'C')
            is_nitrite = any(n.GetSymbol() == 'N' and any(nn.GetSymbol() == 'O' and nn.GetDegree()==1 for nn in n.GetNeighbors()) for n in atom.GetNeighbors() if n.GetSymbol() == 'N')
            is_sulfate = any(n.GetSymbol() == 'S' and n.GetHybridization() == Chem.HybridizationType.SP3 for n in atom.GetNeighbors() if n.GetSymbol() == 'S') # Basic check
            is_peroxide = any(n.GetSymbol() == 'O' and n.GetIdx() != attached_to_idx for n in atom.GetNeighbors()) # Check for OTHER O neighbor

            if is_ester_oc: return '-OC(=O)R' # T5#35
            if is_nitrite: return '-O-N=' # T5#65
            if is_sulfate: return '-O-S(=O)' # T5#89
            if is_peroxide: return '-O-O-' # T5#64

            # If none of the specific cases match, return the generic ether factor
            return '-O-'

    # --- Nitrogen groups ---
    if symbol == 'N':
         # Basic checks
        is_amine = hs > 0 or (degree <= 3 and charge == 0 and not is_aromatic)
        is_nitro = charge == 1 and degree == 3 and sum(1 for n in atom.GetNeighbors() if n.GetSymbol()=='O') == 2
        # is_nitrate_n = ... complex check needed
        is_nitrile_n = any(b.GetBondType() == Chem.BondType.TRIPLE and b.GetOtherAtom(atom).GetSymbol() == 'C' for b in atom.GetBonds())
        is_amide_n = any(n.GetSymbol() == 'C' and any(nn.GetSymbol() == 'O' and nn.GetDegree()==1 for nn in n.GetNeighbors()) for n in atom.GetNeighbors() if n.GetSymbol() == 'C')
        is_nitrosamine = degree==3 and any(n.GetSymbol()=='O' and n.GetDegree()==1 for n in atom.GetNeighbors()) # Check N-N=O

        if is_nitrile_n: return '-CN' # T5#34 (Applied to alpha C H-abstraction)
        if is_nitro: return '-NO2' # T5#50 (Factor 0.0!)
        # if is_nitrate_n: return '-ONO2' # T5#33 (Factor 0.04)
        if is_amide_n:
             if hs == 1: return 'N-C(=O)' # Approx key for -NHC(=O)- factor T5#83? Use specific N-C(=O)N or N-C(=O)O if match
             if hs == 0: return 'N-C(=O)' # Approx key for >NC(=O)- factor T5#83?
             # Primary amide NH2C(=O) doesn't have F(X) factor in T5? Only interaction rate?
        if is_nitrosamine: return '-NNO' # T5#48

        if is_amine:
            # Check specific amine contexts if possible (e.g., N-C(=O)S T5#81)
             if hs == 2: return '-NH2' # T5#45
             if hs == 1: return '-NH-' # T5#46
             if hs == 0: return '-N<' # T5#47

        # Add checks for N+5 etc. T5#100
        if charge >= 1 and atom.GetExplicitValence() >= 5: return 'N+5_valence_factor'

        # Fallback for unclassified N?
        return '-N<' # Default guess

    # --- Sulfur groups ---
    # (Keep existing logic, ensure maps to T5 keys -SH, -S-, -SS-, S(+4,+6), etc.)
    if symbol == 'S':
        if degree == 1 and hs == 1: return '-SH' # T5#42
        if degree == 2 and hs == 0:
             is_disulfide = any(n.GetSymbol() == 'S' for n in atom.GetNeighbors())
             if is_disulfide: return '-SS-' # T5#44
             # Add check for S-C(=O)N (T5#82) or S-C(=O) (T5#84)?
             return '-S-' # T5#43
        if degree > 2: # Sulfoxide/Sulfone
            # Basic check, might need valence check
            if any(n.GetSymbol() == 'O' for n in atom.GetNeighbors()):
                return 'S(+4,+6)' # T5#58 (Estimate)
        # Fallback for S
        return '-S-'

    # --- Other Elements ---
    if symbol == 'P':
         # Need to check for -OP- (T5#51), -SP- (T5#52), maybe =P (T5#54)
         if any(n.GetSymbol() == 'O' for n in atom.GetNeighbors()): return '-OP-' # Approx
         if any(n.GetSymbol() == 'S' for n in atom.GetNeighbors()): return '-SP-' # Approx
         return '-P-' # T5#53 (Estimate)
    if symbol == 'Si': return '-Si-' # T5#80
    if symbol == 'Se': return '-Se-' # T5#93 (Estimate)
    if symbol == 'Hg': return 'Hg' # T5#112
    if symbol == 'Pb': return 'Pb' # T5#113


    # Fallback for unmapped neighbors
    # print(f"Warning: Unmapped neighbor atom for F(X) key: {symbol} (degree {degree}, Hs {hs}, aromatic {is_aromatic})")
    return symbol


# --- Calculation Functions ---

def calculate_k_h_abstraction_aopwin(molecule_groups):
    """
    Calculates the total rate constant for C-H hydrogen abstraction by OH radicals.

    This function iterates through identified CH3, CH2, and CH groups in the molecule.
    For each group instance, it applies a base rate constant and multiplies it by
    the product of F(X) substituent factors for all neighboring groups.
    It also handles special factors like those for aldehydic hydrogens, ring strain,
    and multiple ether linkages on the same carbon.

    Args:
        molecule_groups (dict): A dictionary where keys are C-H group types
                                ('CH3', 'CH2', 'CH') and values are lists of
                                dictionaries. Each inner dictionary represents an
                                instance of that group and contains:
                                  'subs' (list): List of F(X) keys for substituents.
                                  'ring' (int, optional): Size of the ring the C-H is in.
                                  'is_aldehyde' (bool, optional): True if it's an aldehydic C-H.

    Returns:
        float: The total calculated H-abstraction rate constant from C-H bonds
               (in $cm^3 molecule^{-1} s^{-1}$).
    """

    k_total = 0.0
    #print("\n--- STARTING H-ABSTRACTION CALCULATION ---") # Debug start

    # --- H from C-H ---
    for group_type in ['CH3', 'CH2', 'CH']: # >C< has k=0
        if group_type == 'CH3':
            k_base_key = 'k(-CH3)'
        elif group_type == 'CH2':
            k_base_key = 'k(-CH2-)'
        else: # CH
            k_base_key = 'k(>CH-)'
        k_base = k_group_rate_298k.get(k_base_key)
        if k_base is None or k_base == 0.0: continue

        k_base_val = k_base * 1e-12 # Convert from 1e12 unit

        if group_type in molecule_groups:
            #print(f"Processing groups of type: {group_type} (k_base = {k_base_val:.4e})") # Debug group type
            for i, group_info in enumerate(molecule_groups[group_type]):
                #print(f"  Instance {i}: Substituents = {group_info.get('subs', [])}") # Debug instance
                F_product = 1.0
                substituents = group_info.get('subs', [])
                if not substituents:
                    #print("    No substituents found, skipping.")
                    continue

                num_ethers = 0

                for sub_key in substituents:
                    factor = 1.0
                    original_factor_key = sub_key # Store original key for debug

                    # Check if the sub_key is one of the new specific fluoroalkoxy keys
                    if sub_key in ['-OCF3', '-OCF2-', '-OCHF2', '-OCH2F', '-OCH2CF3', '-OCH(CF3)2', '-OCHClCF3']:
                         factor = F_X_factors_298k.get(sub_key, 1.0)
                    elif sub_key == '-O-':
                         num_ethers += 1
                         factor = F_X_factors_298k.get(sub_key, 1.0) # Default 6.1
                         # Refined check for CH2-O- / >CH-O- based on T5#69 (value 3.5)
                         if group_type == 'CH2':
                              factor = F_X_factors_298k.get('CH2-O-', factor) # Use 3.5 if CH2-O- defined, else keep 6.1
                         elif group_type == 'CH':
                              factor = F_X_factors_298k.get('>CH-O-', factor) # Use 3.5 if >CH-O- defined, else keep 6.1
                    else: # Other non-ether substituents
                        factor = F_X_factors_298k.get(sub_key, 1.0)

                    #print(f"    Sub: {original_factor_key}, Factor Found: {factor:.4f}") # Debug factor
                    F_product *= factor
                    #print(f"      -> Running F_product = {F_product:.4e}") # Debug F_product

                # Apply 2nd Ether Factor ONLY if multiple REGULAR ethers were counted
                if num_ethers > 1:
                    #print(f"    Found {num_ethers} standard ether groups.") # Debug multi-ether
                    second_ether_factor = F_X_factors_298k.get('2nd_-O-_factor', 1.0)
                    correction_factor = (second_ether_factor**(num_ethers - 1))
                    #print(f"    Applying 2nd ether correction factor: {correction_factor:.4f}") # Debug 2nd ether factor
                    F_product *= correction_factor
                    #print(f"      -> F_product after 2nd ether = {F_product:.4e}") # Debug F_product

                k_contribution = k_base_val * F_product
                #print(f"    Base*F_product = {k_base_val:.4e} * {F_product:.4e} = {k_contribution:.4e}") # Debug contribution base calc

                # Aldehyde check
                if group_info.get('is_aldehyde', False): # Check the flag from parser
                    aldehyde_factor = F_X_factors_298k.get('=O', 1.0) # Get the 8.7 factor
                    #print(f"    Applying aldehyde factor: {aldehyde_factor:.4f}") # Debug aldehyde
                    k_contribution *= aldehyde_factor

                # Ring strain check
                ring_size = group_info.get('ring')
                if ring_size and ring_size != 6:
                    ring_factor_name = f'Ring-{ring_size}'
                    ring_factor = F_X_factors_298k.get(ring_factor_name, 1.0)
                    #print(f"    Applying ring strain factor {ring_factor_name}: {ring_factor:.4f}") # Debug ring
                    k_contribution *= ring_factor

                #print(f"    -> Final k_contribution for this instance = {k_contribution:.4e}") # Debug final contrib
                k_total += k_contribution
                #print(f"    --> Running k_total = {k_total:.4e}") # Debug running total

    #print(f"--- FINISHED H-ABSTRACTION CALCULATION --- Total = {k_total:.4e}\n") # Debug end
    return k_total

def calculate_k_oh_addition_unsaturated_aopwin(molecule_unsaturated_groups):
    """
    Calculates the total rate constant for OH radical addition to non-aromatic unsaturated bonds.

    This includes C=C (olefins), C#C (alkynes), allenes, and conjugated dienes.
    For each identified unsaturated group, it fetches a base rate constant and
    multiplies it by the product of C(X) substituent factors for groups attached
    to the unsaturated carbons.

    Args:
        molecule_unsaturated_groups (dict): A dictionary where keys are categories
                                            of unsaturated bonds (e.g., 'C=C', 'C#C')
                                            and values are lists of dictionaries.
                                            Each inner dictionary represents an instance
                                            and contains:
                                              'type' (str): The specific type of unsaturated group.
                                              'subs' (list): List of C(X) keys for substituents.

    Returns:
        float: The total calculated OH addition rate constant to non-aromatic
               unsaturated bonds (in $cm^3 molecule^{-1} s^{-1}$). Returns 0.0 if input is invalid.
    """
    k_total = 0.0
    if not isinstance(molecule_unsaturated_groups, dict): return 0.0

    for bond_category, groups in molecule_unsaturated_groups.items():
        if groups and isinstance(groups, list):
            for group_info in groups:
                if not isinstance(group_info, dict): continue
                group_type = group_info.get('type')
                if not group_type: continue
                k_base = k_add_unsaturated_298k.get(group_type)
                if k_base is None: continue
                k_base *= 1e-12
                C_product = 1.0
                substituents = group_info.get('subs', [])
                for sub in substituents:
                    factor_key = sub
                    if sub not in C_X_factors_298k and isinstance(sub, str) and \
                       (sub.startswith('-CH') or sub.startswith('>CH') or sub.startswith('>C')):
                         factor_key = 'Alkyl'
                    factor = C_X_factors_298k.get(factor_key, 1.0)
                    C_product *= factor
                k_total += k_base * C_product
    return k_total

def calculate_k_oh_addition_aromatic_aopwin(sum_sigma_plus, parent_ring_name='Benzene'):
    """
    Calculates the rate constant for OH addition to aromatic rings using AOPWIN 298K values.

    For Benzene, it uses the formula: $log_{10}(k_{add}) = -11.71 - 1.34 \cdot \Sigma\sigma^+$.
    For other parent aromatic systems (e.g., Naphthalene, Pyridine), it uses a generalized
    formula: $log_{10}(k_{add}) = log_{10}(k_{parent}) - \rho \cdot \Sigma\sigma^+$, where $k_{parent}$ is
    the base rate for the unsubstituted parent ring and $\rho$ (rho) is a sensitivity factor
    (assumed to be 1.34, the same as for benzene, if not otherwise specified for that parent).
    The `sum_sigma_plus` ($\Sigma\sigma^+$) represents the sum of electrophilic substituent constants
    for the most reactive site on the ring.

    Args:
        sum_sigma_plus (float): The sum of electrophilic substituent constants ($\Sigma\sigma^+$)
                                for the most reactive site on the aromatic ring.
        parent_ring_name (str, optional): The name of the parent aromatic ring system
                                          (e.g., 'Benzene', 'Naphthalene', 'Pyridine').
                                          Defaults to 'Benzene'.

    Returns:
        float: The calculated OH addition rate constant to the aromatic ring
               (in $cm^3 molecule^{-1} s^{-1}$). Returns 0.0 if the parent ring
               is not found or if calculation errors occur.
    """
    k_add = 0.0
    rho = 1.34 # Sensitivity factor (rho), assumed same as benzene for non-benzene rings

    if parent_ring_name == 'Benzene':
        # Use the specific formula derived for benzene
        log10_k = -11.71 - rho * sum_sigma_plus
    elif parent_ring_name in aromatic_parent_k_298k:
        k_parent_base = aromatic_parent_k_298k.get(parent_ring_name)
        if k_parent_base is None or k_parent_base <= 0:
             print(f"Warning: Invalid or missing parent rate for {parent_ring_name} in dictionary.")
             return 0.0 # Cannot calculate without parent rate

        k_parent_val = k_parent_base * 1e-12 # Convert from E-12 unit

        # Use generalized formula with parent rate and assumed rho
        # log10(k) = log10(k_parent) - rho * sum_sigma+
        try:
             log10_k_parent = math.log10(k_parent_val)
             log10_k = log10_k_parent - rho * sum_sigma_plus
             #print(f"INFO: Applying generalized aromatic addition formula for {parent_ring_name} with assumed rho={rho}.")
             #print(f"DEBUG: log10(k_parent) = {log10_k_parent:.4f}, -rho*sum_sigma+ = {-rho * sum_sigma_plus:.4f}")
        except ValueError:
             print(f"Error: Cannot take log10 of k_parent={k_parent_val} for {parent_ring_name}.")
             return 0.0
    else:
        #print(f"Warning: Parent ring '{parent_ring_name}' not found in aromatic_parent_k_298k. Cannot calculate aromatic addition.")
        return 0.0 # Cannot calculate if parent type unknown or not in dict

    # --- Calculate k from log10(k) ---
    if log10_k < -30: # Avoid underflow or nonsensical rates
        k_add = 0.0
    else:
        try:
            k_add = 10**log10_k
        except OverflowError:
            print(f"Warning: Overflow calculating 10**({log10_k}). Setting aromatic addition to effective zero.")
            k_add = 0.0

    return k_add

def calculate_k_interaction_group_aopwin(molecule_functional_groups, molecule_description):
    """
    Calculates the rate constant for OH interaction with specific functional groups.

    This includes direct OH radical reactions with groups containing N, S, P, Se,
    as well as H-abstraction from O-H, S-H, and Si-O-H bonds.
    It applies AOPWIN restriction rules for N-containing groups:
    Rule 1: Ignores aliphatic amine contributions if "bad substituents" (halogens,
            nitro, cyano) are present on alpha or beta carbons.
    Rule 2: Ignores aliphatic amine contributions if the compound is multi-fluorinated
            (defined as having >= 3 fluorine atoms).

    Args:
        molecule_functional_groups (list): A list of identified functional groups.
                                           Entries can be:
                                           - str: Keys from `k_group_rate_298k` for non-N groups
                                                  or N-groups without specific context.
                                           - dict: For N-groups, providing 'key', 'n_idx' (nitrogen atom index),
                                                   'alpha_bad' (bool), and 'beta_bad' (bool).
        molecule_description (dict): The overall parsed molecule description, used here to
                                     access `total_fluorine_count` for AOPWIN Rule 2.

    Returns:
        float: The total calculated rate constant for OH interactions with these
               specific groups (in $cm^3 molecule^{-1} s^{-1}$). Returns 0.0 if input is invalid.
    """
    k_total = 0.0
    processed_groups = set()
    h_abst_keys = {'k(-CH3)', 'k(-CH2-)', 'k(>CH-)', 'k(>C<)'} # Exclude C-H base rates

    # AOPWIN Rule 2 Check (Multi-fluorinated compound)
    # Apply a threshold, e.g., >= 3 Fluorine atoms total in molecule
    total_fluorine = molecule_description.get('total_fluorine_count', 0)
    is_multi_fluorinated = total_fluorine >= 3 # Example threshold

    if not isinstance(molecule_functional_groups, list): return 0.0

    # Process interaction groups
    for group_info in molecule_functional_groups:
        is_n_group = isinstance(group_info, dict)

        if is_n_group:
            # Handle dictionary representing N-group with context
            group_key = group_info.get('key')
            if not group_key or group_key in processed_groups or group_key in h_abst_keys:
                continue

            # Apply AOPWIN Rule 1 (Halogen/Nitro/Cyano on alpha/beta carbons)
            ignore_due_to_rule1 = group_info.get('alpha_bad', False) or group_info.get('beta_bad', False)

            # Apply AOPWIN Rule 2 (Multi-fluorinated compound)
            # Check if the key corresponds to an aliphatic amine group
            is_aliph_amine_key = group_key in ['k(-NH2_aliph)', 'k(-NH-_aliph)', 'k(>N-_aliph)']
            ignore_due_to_rule2 = is_aliph_amine_key and is_multi_fluorinated

            if ignore_due_to_rule1:
                print(f"INFO: Ignoring N-rate for key {group_key} (Atom {group_info.get('n_idx')}) due to Rule 1 (neighboring bad subs).")
                processed_groups.add(group_key + str(group_info.get('n_idx'))) # Avoid reprocessing same atom instance
                continue
            if ignore_due_to_rule2:
                print(f"INFO: Ignoring N-rate for key {group_key} (Atom {group_info.get('n_idx')}) due to Rule 2 (multi-fluorinated: {total_fluorine} F atoms).")
                processed_groups.add(group_key + str(group_info.get('n_idx'))) # Avoid reprocessing same atom instance
                continue

            # If rules passed, add the rate
            k_group = k_group_rate_298k.get(group_key)
            if k_group is not None and k_group > 0.0:
                k_total += k_group * 1e-12
                processed_groups.add(group_key + str(group_info.get('n_idx'))) # Mark specific instance as processed

        else:
            # Handle simple string for non-N interaction groups (or N-groups without context if parser wasn't fully updated)
            group_key = group_info
            if group_key in k_group_rate_298k and group_key not in h_abst_keys and group_key not in processed_groups:
                # Special handling for OH/SH/SiOH abstraction rates (count handled separately earlier maybe? Or handle here)
                # Let's handle count here for simplicity now
                if group_key in ['k(-OH_abst)', 'k(-SH_abst)', 'k(Si-OH_abst)']:
                     # Check if this specific key has already been added (e.g. multiple OH groups)
                     # This simple check doesn't distinguish between multiple OH groups.
                     # A better approach would count them in the parser and add total here.
                     # For now, let's assume the parser adds one entry per group found.
                     pass # Let it be added below

                k_group = k_group_rate_298k.get(group_key)
                if k_group is not None and k_group > 0.0:
                    k_total += k_group * 1e-12
                    processed_groups.add(group_key) # Avoid potential duplicates if key appears multiple times as string

    return k_total

def has_bad_substituent(atom):
    """
    Checks if an RDKit atom is a "bad substituent" for AOPWIN N-group interaction rules.

    "Bad substituents" are defined as halogens (F, Cl, Br, I), nitro groups (NO2),
    or cyano groups (CN). This check is applied to alpha and beta carbons relative
    to an aliphatic amine nitrogen.

    Args:
        atom (rdkit.Chem.Atom): The RDKit atom object to check.

    Returns:
        bool: True if the atom is identified as a halogen, or the head atom
              of a nitro or cyano group; False otherwise.
    """
    if atom.GetAtomicNum() in [9, 17, 35, 53]: # Halogens
        return True
    if atom.GetSymbol() == 'N':
        # Basic check for Nitro (N bonded to two O, positive charge)
        if atom.GetFormalCharge() == 1 and atom.GetDegree() == 3:
             o_neighbors = [n for n in atom.GetNeighbors() if n.GetSymbol() == 'O']
             if len(o_neighbors) == 2: return True # Likely NO2
        # Basic check for Cyano (N triple bonded to C)
        for bond in atom.GetBonds():
             if bond.GetBondType() == Chem.BondType.TRIPLE and bond.GetOtherAtom(atom).GetSymbol() == 'C':
                 return True # Cyano N
    if atom.GetSymbol() == 'C':
         # Basic check for Cyano (C triple bonded to N)
         for bond in atom.GetBonds():
             if bond.GetBondType() == Chem.BondType.TRIPLE and bond.GetOtherAtom(atom).GetSymbol() == 'N':
                 return True # Cyano C
    return False

# --- RDKit SMILES Parser ---
def parse_smiles_for_aopwin(smiles):
    """
    Parses a SMILES string to identify molecular fragments for AOPWIN OH rate constant estimation.

    The function uses RDKit to:
    1.  Convert SMILES to a molecule object and sanitize it.
    2.  Count total fluorine atoms (for AOPWIN Rule 2 for N-groups).
    3.  Identify specific interaction groups (N, S, P, O-containing, etc.) using SMARTS patterns.
        - For aliphatic N-groups, it checks for "bad substituents" on alpha/beta carbons.
    4.  Identify aromatic ring systems using a prioritized list of SMARTS patterns.
        - If an aromatic system is found, it calculates the sum of sigma-plus ($\Sigma\sigma^+$)
          electrophilic substituent constants for the most reactive site (assumed to be a C-H).
    5.  Identify C-H groups for H-abstraction (-CH3, -CH2-, >CH-), noting their substituents,
        ring membership, and whether they are aldehydic.
    6.  Identify O-H, S-H, and Si-O-H groups for H-abstraction.
    7.  Identify non-aromatic C=C, C#C, allene, and conjugated diene groups for OH addition,
        noting their substituents.

    Args:
        smiles (str): The SMILES string of the molecule.

    Returns:
        dict: A dictionary containing the parsed molecular information:
              'h_abstraction_groups': Details for C-H abstraction sites.
              'unsaturated_groups': Details for non-aromatic C=C and C#C sites.
              'aromatic_info': {'parent_ring': name, 'calculated_sum_sigma_plus': value} or None.
              'interaction_groups': List of keys or dicts for other reactive groups (N, S, P, OH/SH abst.).
              'total_fluorine_count': Integer count of fluorine atoms.
              Returns None if SMILES parsing fails.
    """

    mol = Chem.MolFromSmiles(smiles)
    Chem.SanitizeMol(mol)
    #print(f"INFO: Parsing SMILES: {smiles}")
    #mol = Chem.AddHs(mol) 

    description = {
        'h_abstraction_groups': {'CH3': [], 'CH2': [], 'CH': []},
        'unsaturated_groups': {'C=C': [], 'C#C': [], 'Allene': [], 'Conj_Diene': []},
        'aromatic_info': None,
        'interaction_groups': [],
        'total_fluorine_count':0,
    }
    processed_atom_indices = set()
    
    description['total_fluorine_count'] = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 9)

    # --- Identify Interaction Groups (including N-groups with context) ---
    # Define patterns for ALIPHATIC N-groups separately to add context
    aliphatic_n_patterns = {
        'k(-NH2_aliph)': (Chem.MolFromSmarts('[#7X3H2][#6!a]'), 0), # N atom is index 0
        'k(-NH-_aliph)': (Chem.MolFromSmarts('[#7X3H1]([#6!a])[#6!a]'), 0), # N atom is index 0
        'k(>N-_aliph)': (Chem.MolFromSmarts('[#7X3H0]([#6!a])([#6!a])[#6!a]'), 0), # N atom is index 0
    }
    # Other interaction patterns (non-N or non-aliphatic N)
    other_interaction_patterns = {
        # S-Groups
        'k(-SCl)': Chem.MolFromSmarts('[#16X2H0]-[#17]'),
        'k(-SF)': Chem.MolFromSmarts('[#16X2H0]-[#9]'),
        'k(-SN)': Chem.MolFromSmarts('[#16X2H0]-[#7]'),

        'k(-S-)': Chem.MolFromSmarts('[#16X2H0](-[#6])-[#6]'),
        'k(-S-S-)': Chem.MolFromSmarts('[#16X2H0][#16X2H0]'),
        'k(>P=S)': Chem.MolFromSmarts('[#15](=[#16])'),
        'k(-S(=O)-)': Chem.MolFromSmarts('[#16X3](=[#8])'),
        'k(N-C(=O)-S)': Chem.MolFromSmarts('[#7][#6](=[#8])[#16]'), # Thiocarbamate N-side
        'k(S-C(=O)-N)': Chem.MolFromSmarts('[#16][#6](=[#8])[#7]'), # Thiocarbamate S-side
        'k(SH-C(=O))': Chem.MolFromSmarts('[#16H1][#6](=[#8])'), # Thioacid
        'k(-S-C(=O))': Chem.MolFromSmarts('[#16X2H0][#6](=[#8])'), # Thioester S-link

        # P-Groups
        'k(>P=O)': Chem.MolFromSmarts('[#15](=[#8])'),
        'k(N-P(=O))': Chem.MolFromSmarts('[#7][#15](=[#8])'),
        'k(P(=S)NH-)': Chem.MolFromSmarts('[#15](=[#16])[#7H1]'),

        # Se-Groups
        'k(-Se-)': Chem.MolFromSmarts('[#34X2]'),
        'k(-Se-C(=O))': Chem.MolFromSmarts('[#34X2][#6](=[#8])'), # Selenoester

        # O-Groups (non OH/SiOH abstraction)
        'k(R-ONO2)': Chem.MolFromSmarts('[#6][OX2][NX3](=[OX1])'), # Organic Nitrate
        'k(R-NO2)': Chem.MolFromSmarts('[#6][NX3](=[O])O'), # Nitroalkane (adjust SMARTS if needed)
        'k(-O-N=O)': Chem.MolFromSmarts('[OX2][NX2]=[OX1]'), # Organic Nitrite
        'k(C(=O)-OH)': Chem.MolFromSmarts('[#6](=[#8])[#8X2H1]'), # Carboxylic acid group
        'k(-O-OH)': Chem.MolFromSmarts('[#8X2H1][#8X2H0]'), # Hydroperoxide

        # N-Groups (non-aliphatic or specific structures)
        'k(-NH-C(=O))': Chem.MolFromSmarts('[#7X3H1][#6](=[#8])'), # Amide NH
        'k(>N-C(=O))': Chem.MolFromSmarts('[#7X3H0]([#6;!a])([#6;!a])[#6](=[#8])'), # Tert Amide N (non-H)
        'k(NH2-C(=O))': Chem.MolFromSmarts('[#7X3H2][#6](=[#8])'), # Primary Amide group
        'k(>N-NO)': Chem.MolFromSmarts('[#7X3H0]([#6])([#6])[#7X2]=[#8]'), # Nitrosamine N >N-N=O
        'k(>N-NO2)': Chem.MolFromSmarts('[#7X3H0]([#6])([#6])[#7X3+](=[#8])[#8-]'), # Nitramine N >N-NO2
        'k(N-OH)': Chem.MolFromSmarts('[#7][OH1]'), # Hydroxylamine type
        'k(N+5_valence)': Chem.MolFromSmarts('[#7v5;!a]'), # Non-aromatic N(V)
        'k(aromatic_N+5)': Chem.MolFromSmarts('[#7v5;a]'), # Aromatic N(V)
        'k(-N<_3mem_ring)': Chem.MolFromSmarts('[#7r3]'), # N in 3-member ring (basic)
        'k(-N<_4mem_ring)': Chem.MolFromSmarts('[#7r4]'), # N in 4-member ring (basic)
        'k(multi_ring_N)': Chem.MolFromSmarts('[#7R2]'), # N in >1 ring (bridgehead?)
        'k(N-C(=O)-N)': Chem.MolFromSmarts('[#7][#6](=[#8])[#7]'), # Urea type
        'k(N-C(=O)-O)': Chem.MolFromSmarts('[#7][#6](=[#8])[#8]'), # Carbamate N-link
    }
    
    # Process Aliphatic N groups first to gather context
    processed_n_indices = set() # Keep track of N atoms processed here
    for key, (pattern, n_atom_local_idx) in aliphatic_n_patterns.items():
        if pattern is None: continue
        try:
            matches = mol.GetSubstructMatches(pattern)
            for match in matches:
                n_idx = match[n_atom_local_idx]
                if n_idx in processed_n_indices or n_idx in processed_atom_indices: continue

                n_atom = mol.GetAtomWithIdx(n_idx)
                alpha_bad = False
                beta_bad = False

                # Find alpha carbons and check them
                alpha_carbons = []
                for neighbor in n_atom.GetNeighbors():
                    if neighbor.GetSymbol() == 'C' and not neighbor.GetIsAromatic():
                        alpha_carbons.append(neighbor)
                        if has_bad_substituent(neighbor): # Check the C itself first - does it match C#N?
                             alpha_bad = True
                             # No need to break, check all alpha C neighbors for bad subs
                        for sub in neighbor.GetNeighbors():
                            if sub.GetIdx() != n_idx and has_bad_substituent(sub):
                                alpha_bad = True
                                break # Found bad substituent on this alpha C
                    if alpha_bad: break # Found bad substituent on an alpha C

                # Find beta carbons and check them (only if alpha wasn't bad)
                if not alpha_bad:
                     beta_carbons_indices = set()
                     for alpha_c in alpha_carbons:
                         for beta_neighbor in alpha_c.GetNeighbors():
                             if beta_neighbor.GetSymbol() == 'C' and \
                                beta_neighbor.GetIdx() != n_idx and \
                                beta_neighbor.GetIdx() not in {ac.GetIdx() for ac in alpha_carbons} and \
                                not beta_neighbor.GetIsAromatic():
                                 beta_carbons_indices.add(beta_neighbor.GetIdx())

                     for beta_idx in beta_carbons_indices:
                          beta_c = mol.GetAtomWithIdx(beta_idx)
                          if has_bad_substituent(beta_c): # Check beta C itself first
                                beta_bad = True
                                break
                          for sub in beta_c.GetNeighbors():
                              # Avoid going back to alpha carbon
                              if sub.GetIdx() not in {ac.GetIdx() for ac in alpha_carbons} and has_bad_substituent(sub):
                                  beta_bad = True
                                  break # Found bad substituent on this beta C
                          if beta_bad: break # Found bad substituent on a beta C

                # Store N group info with context
                description['interaction_groups'].append({
                    'key': key,
                    'n_idx': n_idx,
                    'alpha_bad': alpha_bad,
                    'beta_bad': beta_bad
                })
                processed_n_indices.add(n_idx)
                processed_atom_indices.add(n_idx) # Mark N as processed generally

        except Exception as e:
            print(f"Warning: RDKit pattern matching failed for {key}: {e}")

    # Process other interaction groups (simple strings)
    for key, pattern in other_interaction_patterns.items():
        if pattern is not None:
            try:
                matches = mol.GetSubstructMatches(pattern)
                if matches:
                    # Avoid adding duplicates if pattern matches multiple times but represents one group type
                    is_already_present = False
                    for item in description['interaction_groups']:
                         if isinstance(item, str) and item == key:
                             is_already_present = True
                             break
                         # Could also check if a dictionary entry matches the key, but less likely for these
                    if not is_already_present:
                         # Check if any atom in the first match hasn't been processed yet as part of an N-group
                         if not any(idx in processed_n_indices for idx in matches[0]):
                              description['interaction_groups'].append(key)
                              # Mark atoms in this match as processed IF they are central heteroatoms?
                              # E.g., mark S in k(-S-), P in k(>P=O) etc. to avoid double counting later?
                              # This needs careful definition of which atoms to mark per pattern.
                              # For now, mainly rely on processed_n_indices.

            except Exception as e:
                print(f"Warning: RDKit pattern matching failed for {key}: {e}")


    # --- Identify Aromatic Rings ---
    parent_ring_name = None # Initialize
    min_sum_sigma_plus = 0.0 # Default sum if no calculation needed/possible
    aromatic_atom_indices = {atom.GetIdx() for atom in mol.GetAtoms() if atom.GetIsAromatic()}

    if aromatic_atom_indices: # Proceed only if aromatic atoms exist
        # --- New Ring Identification Logic ---
        identified_parent_name = None
        try:
            # Use the pre-defined ordered SMARTS dictionary
            for name, pattern in AROMATIC_PARENT_SMARTS.items():
                if pattern is not None and mol.HasSubstructMatch(pattern):
                    # More robust check: Check if *all* atoms in the pattern match are aromatic in the molecule
                    matches = mol.GetSubstructMatches(pattern)
                    for match in matches:
                        is_fully_aromatic_match = all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in match)
                        # Check if the match involves atoms identified as aromatic
                        if is_fully_aromatic_match and any(idx in aromatic_atom_indices for idx in match):
                            identified_parent_name = name
                            break # Stop after finding the first, most specific match
                    if identified_parent_name:
                        break

            if identified_parent_name is None:
                 # Fallback if no specific SMARTS matched
                 is_only_carbon_aromatic = all(mol.GetAtomWithIdx(idx).GetSymbol() == 'C' for idx in aromatic_atom_indices)
                 try:
                     ssr = Chem.GetSymmSSSR(mol)
                     is_6_membered_c_ring = any(len(ring) == 6 and all(mol.GetAtomWithIdx(idx).GetSymbol() == 'C' for idx in ring) for ring in ssr if set(ring).issubset(aromatic_atom_indices))
                 except Exception:
                     is_6_membered_c_ring = False # Error getting rings

                 if is_only_carbon_aromatic and is_6_membered_c_ring:
                      identified_parent_name = 'Benzene'
                 else:
                      # Unidentified aromatic system
                      identified_parent_name = None # Set to None if truly unidentified

        except Exception as e:
            print(f"Error during aromatic SMARTS matching for {smiles}: {e}")
            identified_parent_name = None
        # --- End of New Ring Identification Logic ---

        if identified_parent_name:
            parent_ring_name = identified_parent_name # Assign the identified name
            processed_atom_indices.update(aromatic_atom_indices) # Mark aromatic atoms as processed

            # --- Calculate Sum Sigma Plus (Keep your existing logic here, but be aware of its limitations) ---
            substituents_on_ring = {}
            attachment_points = {}
            ring_indices = aromatic_atom_indices # Use all aromatic atoms as potential ring points

            for atom in mol.GetAtoms():
                idx = atom.GetIdx()
                if idx not in ring_indices:
                      for neighbor in atom.GetNeighbors():
                          if neighbor.GetIdx() in ring_indices:
                              if neighbor.GetIdx() not in attachment_points:
                                  attachment_points[neighbor.GetIdx()] = []
                              sub_key = get_atom_f_factor_key(atom,idx, mol) # Using F(X) key for identity
                              substituents_on_ring[atom.GetIdx()] = sub_key
                              attachment_points[neighbor.GetIdx()].append(atom.GetIdx())
                              break

            # Find most reactive site (lowest sum sigma plus) - CHECK VALIDITY FOR HETEROCYCLES
            # AOPWIN/Kwok likely consider only C atoms as potential addition sites?
            potential_sites = [idx for idx in ring_indices if mol.GetAtomWithIdx(idx).GetSymbol() == 'C' and mol.GetAtomWithIdx(idx).GetTotalNumHs() > 0]
            # Fallback: If no C-H, consider all aromatic C atoms? This needs clarification from AOPWIN logic.
            if not potential_sites:
                potential_sites = [idx for idx in ring_indices if mol.GetAtomWithIdx(idx).GetSymbol() == 'C']
                if not potential_sites:
                     print(f"Warning: No aromatic Carbon atoms found in identified ring '{parent_ring_name}' for {smiles}. Skipping sigma+ calculation.")
                     min_sum_sigma_plus = 0.0 # Assign default if no C sites at all

            if potential_sites: # Proceed only if potential C sites exist
                min_sum_sigma_plus = float('inf')
                for site_idx in potential_sites:
                    current_sum_sigma_plus = 0.0
                    paths = {}
                    try:
                        for attach_idx in attachment_points:
                            if attach_idx != site_idx:
                                # Ensure path calculation occurs within the ring system if possible - may need refinement for fused systems
                                path = Chem.GetShortestPath(mol, site_idx, attach_idx)
                                if not path: continue
                                path_len = len(path) - 1
                                paths[attach_idx] = path_len
                    except Exception as e:
                        print(f"Warning: Error calculating shortest path for aromatic ring site {site_idx}: {e}")
                        continue # Skip this site

                    # Apply sigma factors based on path length (assuming Benzene-like positions for now)
                    for attach_idx, path_len in paths.items():
                        pos = 'unknown'
                        # Basic ortho/meta/para logic - refine if AOPWIN has specific rules for heterocycles
                        if path_len == 1: pos = 'ortho'
                        elif path_len == 2: pos = 'meta'
                        elif path_len == 3: pos = 'para'

                        attached_sub_indices = attachment_points.get(attach_idx, [])
                        for sub_idx in attached_sub_indices:
                            sub_key = substituents_on_ring.get(sub_idx)
                            if sub_key:
                                sigma_vals = sigma_plus_factors.get(sub_key)
                                if sigma_vals:
                                    sigma_meta, sigma_para = sigma_vals
                                    if pos == 'meta': current_sum_sigma_plus += sigma_meta
                                    elif pos == 'para' or pos == 'ortho': current_sum_sigma_plus += sigma_para
                                    # else: contribution is zero if position unknown/further away

                    if current_sum_sigma_plus < min_sum_sigma_plus:
                        min_sum_sigma_plus = current_sum_sigma_plus

                if min_sum_sigma_plus == float('inf'): min_sum_sigma_plus = 0.0 # Case: sites exist but no substituents found

            # --- Store results ---
            description['aromatic_info'] = {
                'parent_ring': parent_ring_name,
                'calculated_sum_sigma_plus': min_sum_sigma_plus
            }
            processed_atom_indices.update(ring_indices)

        else :
            print(f"Error during aromatic ring processing for {smiles}")
            description['aromatic_info'] = None # Ensure it's None on error


    # --- Identify H-Abstraction & OH/SH/SiOH Groups ---
    # (Logic for finding sites remains similar, but stores OH/SH/SiOH differently)
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        if idx in processed_atom_indices: continue
        if atom.GetIsAromatic(): continue

        symbol = atom.GetSymbol()
        hs = atom.GetTotalNumHs()
        degree = atom.GetDegree()

        # C-H Abstraction
        if symbol == 'C':
            hs = atom.GetTotalNumHs() # GetTotalNumHs = GetNumImplicitHs + GetNumExplicitHs
            neighbors = atom.GetNeighbors()
            # --- Original check proceeds only if atom wasn't skipped ---
            # Note: Now we rely on 'hs' calculated above
            if hs > 0: # Only consider carbons WITH hydrogens reported by RDKit (unless skipped above)
                degree = atom.GetDegree() # Use the correct degree
                group_type = None
                effective_degree = sum(1 for n in neighbors if n.GetSymbol()!='H') # Recalculate neighbors if needed or use degree-hs
                # effective_degree = degree - hs # Simpler if degree includes implicit H reliably

                hybridization = atom.GetHybridization()
                if hs == 3 and effective_degree == 1: group_type = 'CH3'
                elif hs == 2 and effective_degree == 2: group_type = 'CH2'
                elif hs == 1 and effective_degree == 3: group_type = 'CH'
                elif hs == 1 and effective_degree == 2 and hybridization == Chem.HybridizationType.SP2: group_type = 'CH'
                elif hs == 1 and effective_degree == 1 and hybridization == Chem.HybridizationType.SP: group_type = 'CH'

                if group_type:
                    neighbors = atom.GetNeighbors()
                    subs_keys = [get_atom_f_factor_key(n,idx, mol) for n in neighbors if n.GetSymbol() != 'H']

                    ring_size = None
                    if atom.IsInRing():
                        # Use RDKit's SSSR implementation
                        try:
                            ssr = Chem.GetSymmSSSR(mol)
                            for ring in ssr:
                                if idx in ring:
                                    current_size = len(ring)
                                    if ring_size is None or current_size < ring_size:
                                        ring_size = current_size
                        except Exception as e:
                            print(f"Warning: Error getting ring info: {e}")
                    
                    is_aldehyde_ch = False
                    if group_type == 'CH':
                        # Check if this CH atom is bonded to a C=O oxygen
                        for neighbor in atom.GetNeighbors():
                            # Check if neighbor is Oxygen AND bond is double
                            bond = mol.GetBondBetweenAtoms(atom.GetIdx(), neighbor.GetIdx())
                            if neighbor.GetSymbol() == 'O' and bond is not None and bond.GetBondType() == Chem.BondType.DOUBLE:
                                is_aldehyde_ch = True
                                break


                    description['h_abstraction_groups'][group_type].append({'subs': subs_keys, 'ring': ring_size, 'is_aldehyde': is_aldehyde_ch})
                    # Don't mark as processed here, let C=C/C#C take precedence if applicable

        # O-H Group Identification (for interaction list)
        elif symbol == 'O' and hs == 1 and degree == 2:
             if 'interaction_groups' not in description:
                 description['interaction_groups'] = []
             # Append for EACH OH group found
             description['interaction_groups'].append('k(-OH_abst)')
             processed_atom_indices.add(idx) # Mark O as processed

        # S-H Group Identification (for interaction list)
        elif symbol == 'S' and hs == 1 and degree >= 1: # Allow degree 1 or 2 for SH
             if 'k(-SH_abst)' not in description['interaction_groups']:
                 description['interaction_groups'].append('k(-SH_abst)')
             processed_atom_indices.add(idx)

        # Si-O-H Group Identification (for interaction list)
        elif symbol == 'O' and hs == 1 and degree == 2 and any(n.GetSymbol()=='Si' for n in atom.GetNeighbors()):
             if 'k(Si-OH_abst)' not in description['interaction_groups']:
                 description['interaction_groups'].append('k(Si-OH_abst)')
             processed_atom_indices.add(idx)

    # --- Identify Unsaturated Groups ---
    processed_bond_indices = set()
    for bond in mol.GetBonds():
        bond_idx = bond.GetIdx()
        if bond_idx in processed_bond_indices: continue

        bond_type = bond.GetBondType()
        atom1 = bond.GetBeginAtom()
        atom2 = bond.GetEndAtom()

        if atom1.GetSymbol() == 'C' and atom2.GetSymbol() == 'C':
            # --- Double Bonds (C=C) ---
            if bond_type == Chem.BondType.DOUBLE and not (atom1.GetIsAromatic() or atom2.GetIsAromatic()):
                a1_hs = atom1.GetTotalNumHs()
                a2_hs = atom2.GetTotalNumHs()
                group_key = None
                if a1_hs == 2 and a2_hs == 1: group_key = 'CH2=CH-'
                elif a1_hs == 1 and a2_hs == 2: group_key = 'CH2=CH-'
                elif a1_hs == 2 and a2_hs == 0: group_key = 'CH2=C<'
                elif a1_hs == 0 and a2_hs == 2: group_key = 'CH2=C<'
                elif a1_hs == 1 and a2_hs == 1:
                     is_cyclic = bond.IsInRing()
                     if is_cyclic: group_key = 'cyclic_-CH=CH-'
                     else: group_key = 'cis-CH=CH-' # Default
                elif (a1_hs == 1 and a2_hs == 0) or (a1_hs == 0 and a2_hs == 1): group_key = '-CH=C<'
                elif a1_hs == 0 and a2_hs == 0: group_key = '>C=C<'

                if group_key:
                    subs = []
                    for atom, other_atom in [(atom1, atom2), (atom2, atom1)]:
                        for neighbor in atom.GetNeighbors():
                            if neighbor.GetIdx() != other_atom.GetIdx() and neighbor.GetSymbol() != 'H':
                                c_factor_key = get_atom_c_factor_key(neighbor)
                                subs.append(c_factor_key)
                    description['unsaturated_groups']['C=C'].append({'type': group_key, 'subs': subs})
                    processed_bond_indices.add(bond_idx)
                    processed_atom_indices.add(atom1.GetIdx()) # Mark C=C atoms
                    processed_atom_indices.add(atom2.GetIdx())

            # --- Triple Bonds (C#C) ---
            elif bond_type == Chem.BondType.TRIPLE:
                 a1_hs = atom1.GetTotalNumHs()
                 a2_hs = atom2.GetTotalNumHs()
                 group_key = None
                 if a1_hs == 1 or a2_hs == 1: group_key = 'HC#C-'
                 else: group_key = '-C#C-'
                 subs = []
                 for atom, other_atom in [(atom1, atom2), (atom2, atom1)]:
                     for neighbor in atom.GetNeighbors():
                         if neighbor.GetIdx() != other_atom.GetIdx() and neighbor.GetSymbol() != 'H':
                             c_factor_key = get_atom_c_factor_key(neighbor)
                             subs.append(c_factor_key)
                 description['unsaturated_groups']['C#C'].append({'type': group_key, 'subs': subs})
                 processed_bond_indices.add(bond_idx)
                 processed_atom_indices.add(atom1.GetIdx())
                 processed_atom_indices.add(atom2.GetIdx())


    # Clean up empty lists/dictionaries
    description['h_abstraction_groups'] = {k: v for k, v in description['h_abstraction_groups'].items() if v}
    description['unsaturated_groups'] = {k: v for k, v in description['unsaturated_groups'].items() if v}
    # Keep aromatic_info even if sum_sigma_plus is 0 (for unsubstituted)
    if description.get('aromatic_info') is None:
         if 'aromatic_info' in description: del description['aromatic_info'] # Only delete if key exists but value is None
    if not description['interaction_groups']:
         if 'interaction_groups' in description: del description['interaction_groups']

    return description

def get_atom_c_factor_key(atom):
    """
    Maps an RDKit atom (substituent on C=C or C#C) to an AOPWIN C(X) factor key.

    This function determines the C(X) factor key from `C_X_factors_298k` for an atom
    that is a substituent on a carbon involved in a non-aromatic double or triple bond.
    It identifies halogens, various carbon-based groups (CN, carbonyls, phenyl, alkyls,
    halogenated alkyls), oxygen-containing groups (OR), and nitrogen-containing groups (NO2, N).

    Args:
        atom (rdkit.Chem.Atom): The RDKit atom object representing the substituent.

    Returns:
        str: The AOPWIN C(X) factor key. Returns 'Alkyl' for unclassified carbon groups
             or the atom's symbol as a general fallback.
    """
    symbol = atom.GetSymbol()
    if symbol == 'F': return '-F'
    if symbol == 'Cl': return '-Cl'
    if symbol == 'Br': return '-Br'
    if symbol == 'I': return '-I'

    if symbol == 'C':
        # Check common groups attached to C
        hs = atom.GetTotalNumHs()
        is_nitrile_c = any(n.GetSymbol() == 'N' and b.GetBondType() == Chem.BondType.TRIPLE for n,b in zip(atom.GetNeighbors(), atom.GetBonds())) if atom.GetDegree() > 1 else False
        is_carbonyl_c = any(n.GetSymbol() == 'O' and b.GetBondType() == Chem.BondType.DOUBLE for n,b in zip(atom.GetNeighbors(), atom.GetBonds())) if atom.GetDegree() > 1 else False
        is_part_of_phenyl = atom.GetIsAromatic() # Simple check

        if is_nitrile_c: return '-CN' # If C is part of CN group attached
        if is_carbonyl_c:
            
            is_aldehyde = any(n.GetSymbol() == 'H' for n in atom.GetNeighbors())
            if is_aldehyde: return '-CHO'
            
            # Distinguish -C(=O)X vs -C(=O)CH3 vs -C(=O)C-
            non_oxygen_neighbors = [n for n in atom.GetNeighbors() if n.GetSymbol() != 'O']

            # Check if any non-oxygen neighbor is a heteroatom (like in acid halides, esters, amides)
            if any(neighbor.GetSymbol() in ['F', 'Cl', 'Br', 'I', 'O', 'N', 'S'] for neighbor in non_oxygen_neighbors):
                 return '-C(=O)X'

            # Check if any non-oxygen neighbor is a Carbon with exactly 3 Hydrogens
            if any(neighbor.GetSymbol() == 'C' and neighbor.GetTotalNumHs() == 3 for neighbor in non_oxygen_neighbors):
                 return '-C(=O)CH3'

            # Check if any non-oxygen neighbor is *any* Carbon (that wasn't a CH3 checked above)
            if any(neighbor.GetSymbol() == 'C' for neighbor in non_oxygen_neighbors):
                 return '-C(=O)-C-'
            return '-C(=O)X' # Default if not ketone/aldehyde

        if is_part_of_phenyl: return '-Phenyl'

        # Check for halogenated methyl/alkyl attached
        num_halogens = sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() in [9, 17, 35, 53])
        if hs == 2 and num_halogens == 1: return '-CH2Cl' # Approx CH2X -> Use -C-Halogen? T6#34
        if hs == 2 and num_halogens == 0: return 'Alkyl' # If CH2 attached directly
        if hs == 1 and num_halogens == 0: return 'Alkyl' # If CH attached directly
        if hs == 0 and num_halogens == 0: return 'Alkyl' # If C attached directly
        if num_halogens > 0 : return '-C-Halogen' # Generic C-X substituent key from T6#34

        # Default to Alkyl if it's carbon based and not otherwise classified
        return 'Alkyl'

    if symbol == 'O': return '-OR' # Ether/Alcohol O attached
    if symbol == 'N':
         if atom.GetFormalCharge() == 1 and atom.GetDegree() == 3 : # Basic nitro check
              o_neighbors = [n for n in atom.GetNeighbors() if n.GetSymbol()=='O']
              if len(o_neighbors) == 2: return '-NO2'
         if atom.GetDegree() == 4 and atom.GetFormalCharge() == 1 : # Basic nitrate check (N in -ONO2)
             return '-ONO2' # Representing the group
         return '-N' # Amine N attached

    # Fallback
    return symbol


# --- Main Calculation ---

def estimate_k_oh_aopwin(molecule_description, verbose=False):
    """
    Estimates the total atmospheric OH radical reaction rate constant.

    This function sums the contributions from various reaction mechanisms:
    1.  H-atom abstraction from C-H bonds.
    2.  OH addition to non-aromatic unsaturated bonds (olefins, alkynes).
    3.  OH addition to aromatic rings.
    4.  OH interaction with specific functional groups (N, S, P containing, etc.)
        and H-abstraction from O-H, S-H, Si-O-H bonds.

    Args:
        molecule_description (dict): A dictionary containing the parsed molecular
                                     information, as returned by `parse_smiles_for_aopwin`.
        verbose (bool, optional): If True, prints a detailed breakdown of the calculated
                                  rate constants for each contributing mechanism.
                                  Defaults to False.

    Returns:
        float: The total estimated OH rate constant (in $cm^3 molecule^{-1} s^{-1}$).
    """
    k_total = 0.0
    calculation_details = {}

    # 1. H-atom abstraction (C-H ONLY)
    k_habs = 0.0
    if 'h_abstraction_groups' in molecule_description and molecule_description['h_abstraction_groups']:
        k_habs = calculate_k_h_abstraction_aopwin(molecule_description['h_abstraction_groups'])
        if abs(k_habs) > 1e-30: calculation_details['H Abstraction (C-H)'] = f"{k_habs:.4e}"
        k_total += k_habs

    # 2. OH addition to unsaturated bonds
    k_add_unsat = 0.0
    if 'unsaturated_groups' in molecule_description and molecule_description['unsaturated_groups']:
        k_add_unsat = calculate_k_oh_addition_unsaturated_aopwin(molecule_description['unsaturated_groups'])
        if abs(k_add_unsat) > 1e-30 : calculation_details['Addition to Olefinic/Triple Bonds'] = f"{k_add_unsat:.4e}"
        k_total += k_add_unsat

    # 3. OH addition to aromatic rings
    k_add_arom = 0.0
    # Check if aromatic_info exists AND has a valid parent_ring
    if molecule_description.get('aromatic_info') and molecule_description['aromatic_info'].get('parent_ring'):
        arom_info = molecule_description['aromatic_info']
        sum_sigma_plus = arom_info.get('calculated_sum_sigma_plus', 0.0)
        parent_ring = arom_info.get('parent_ring') # Get the identified parent ring
        # Pass the identified parent ring name to the calculation function
        k_add_arom = calculate_k_oh_addition_aromatic_aopwin(sum_sigma_plus, parent_ring)
        if abs(k_add_arom) > 1e-30 : calculation_details[f'Addition to {parent_ring} Ring'] = f"{k_add_arom:.4e}"
        k_total += k_add_arom
    elif molecule_description.get('aromatic_info'):
         # Case where aromatic info exists but parent ring is None (unidentified)
         print("INFO: Skipping aromatic addition calculation due to unidentified parent ring.")

    # 4. OH interaction with specific functional groups (N, S, P, etc. + OH/SH/SiOH abstraction)
    k_interact = 0.0
    if 'interaction_groups' in molecule_description and molecule_description['interaction_groups']:
        k_interact = calculate_k_interaction_group_aopwin(molecule_description['interaction_groups'], molecule_description)
        if abs(k_interact) > 1e-30: calculation_details['Reaction with N, S, P, OH, SH'] = f"{k_interact:.4e}"
        k_total += k_interact

    # Print calculation summary
    
    if verbose:
        print("--- Calculation Summary ---")
        for mechanism, value in calculation_details.items():
            print(f"{mechanism:<30} = {value} cm3/molecule-sec")
        if not calculation_details: print("No contributing mechanisms found.")
        print("---------------------------")
        print(f"{'OVERALL OH Rate Constant':<30} = {k_total:.4e} cm3/molecule-sec")
        print("---------------------------")

    return k_total


def get_kOH_from_smiles(smiles, verbose=False):
    """
    High-level function to estimate the total kOH rate constant directly from a SMILES string.

    It first parses the SMILES string to identify relevant molecular fragments and
    parameters using `parse_smiles_for_aopwin`. Then, it uses these parsed details
    to estimate the overall OH rate constant via `estimate_k_oh_aopwin`.

    Args:
        smiles (str): The SMILES string of the molecule.
        verbose (bool, optional): If True, enables detailed output during both parsing
                                  (prints the JSON of the parsed structure) and calculation
                                  (prints the breakdown of kOH contributions).
                                  Defaults to False.

    Returns:
        float or None: The total estimated OH radical reaction rate constant
                       (in $cm^3 molecule^{-1} s^{-1}$), or None if SMILES parsing
                       or the subsequent calculation fails.
    """
    description = parse_smiles_for_aopwin(smiles)
    
    if verbose:
        # Debugging: Print the parsed description
        print(json.dumps(description, indent=2))
        
    if description is None:
        print("Failed to parse SMILES or RDKit not available.")
        return None

    k_oh = estimate_k_oh_aopwin(description, verbose=verbose)
    return k_oh


# --- Example Usage with SMILES ---
if __name__ == "__main__":
    
    smiles_list = {
        'C(C(F)(F)Br)(F)(F)Br',
        'C(F)(Cl)(Cl)Cl',
        'C(C(F)(Cl)Cl)(F)(Cl)Cl',
        'C(C(F)(Cl)Cl)(F)(F)Cl' 
    }
    for smiles in smiles_list:
        constant = get_kOH_from_smiles(smiles, verbose=True)
        print(f"Final kOH of {smiles} is {constant}")