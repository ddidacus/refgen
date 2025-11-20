import json
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import csv
import pandas as pd
import seaborn as sns
import torch
import os
from rdkit import Chem

from modules.rewards.calculate_inference_metrics import InferenceMetrics

def analyze_molecular_data_pipeline(json_file_path):
    """
    Complete pipeline for molecular data analysis.
    Creates an output folder based on the JSON filename and runs both analysis functions.
    
    Args:
        json_file_path (str): Path to the JSON file containing molecular data
    
    Returns:
        str: Path to the output directory containing all generated files
    """
    # Extract base name from JSON file path (without extension)
    json_basename = os.path.splitext(os.path.basename(json_file_path))[0]
    
    # Create output directory
    output_dir = f"analysis_{json_basename}"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Creating analysis outputs in directory: {output_dir}")
    
    # Step 1: Load and analyze molecular data from JSON
    csv_output_path = os.path.join(output_dir, f"{json_basename}_unique_molecules.csv")
    load_and_analyze_molecular_data(json_file_path, csv_output_path, output_dir)
    
    # Step 2: Calculate comprehensive metrics and create comprehensive plots
    # Use the CSV file generated in step 1 if it exists, otherwise create a minimal CSV from JSON
    if os.path.exists(csv_output_path):
        input_csv_path = csv_output_path
    else:
        # Create CSV from JSON if unique molecules CSV wasn't created
        input_csv_path = create_csv_from_json(json_file_path, output_dir)
    
    calculate_comprehensive_metrics_and_plot(input_csv_path, output_dir)
    
    print(f"\nAll analysis outputs saved in: {output_dir}")
    return output_dir

def create_csv_from_json(json_file_path, output_dir):
    """
    Helper function to create a CSV file from JSON data if unique molecules CSV doesn't exist.
    """
    with open(json_file_path, 'r') as f:
        data = json.load(f)
    
    # Extract molecules from JSON
    molecules_data = data.get('molecules_with_scores', [])
    if not molecules_data:
        # Fallback: try to get molecules from samples
        samples = data.get('samples', [])
        molecules_list = [sample[1] if len(sample) > 1 else '' for sample in samples]
        molecules_data = [{'molecule': mol} for mol in molecules_list if mol]
    
    # Create DataFrame
    molecules_list = [mol['molecule'] for mol in molecules_data]
    df = pd.DataFrame({'SMILES': molecules_list})
    
    # Remove duplicates and add count
    molecule_counts = Counter(molecules_list)
    df_unique = pd.DataFrame([
        {'SMILES': mol, 'Count': count} 
        for mol, count in molecule_counts.items()
    ]).sort_values('Count', ascending=False)
    
    # Save CSV
    json_basename = os.path.splitext(os.path.basename(json_file_path))[0]
    csv_path = os.path.join(output_dir, f"{json_basename}_molecules.csv")
    df_unique.to_csv(csv_path, index=False)
    
    return csv_path

def load_and_analyze_molecular_data(json_file_path, csv_output_path=None, output_dir=None):
    """
    Load JSON data and create visualizations for molecular reward analysis.
    
    Args:
        json_file_path (str): Path to the JSON file containing molecular data
        csv_output_path (str): Path for saving unique molecules CSV
        output_dir (str): Directory for saving all outputs
    """
    
    # Set default output directory if not provided
    if output_dir is None:
        json_basename = os.path.splitext(os.path.basename(json_file_path))[0]
        output_dir = f"analysis_{json_basename}"
        os.makedirs(output_dir, exist_ok=True)
    
    # Load the JSON data
    with open(json_file_path, 'r') as f:
        data = json.load(f)
    
    # Molecular data extraction
    total_molecules = data['total_molecules']
    reward_scores = [sample[0] for sample in data['samples']]
    
    validity_rate = data['scores'].get('validity', 1.0)  # Default to 1.0 if not present
    of_valid_in_threshold = data['scores'].get('of_valid_in_threshold', 0.0)

    valid_molecules = len(reward_scores)
    invalid_molecules = total_molecules - valid_molecules
    valid_in_threshold = int(valid_molecules * of_valid_in_threshold)
    valid_out_threshold = valid_molecules - valid_in_threshold
    
    # Extracting molecules with scores
    molecules_data = data['molecules_with_scores']
    molecules_list = [mol['molecule'] for mol in molecules_data]
    
    # Process unique molecules if available
    unique_molecules_info = {}
    if molecules_list:
        # Get unique molecules and their counts
        molecule_counts = Counter(molecules_list)
        
        # Create a list of dictionaries with molecule SMILES and count
        valid_molecules_data = [{'smiles': mol, 'count': count} for mol, count in molecule_counts.items()]
        
        unique_molecules_info = {
            'total_unique': len(valid_molecules_data),
            'valid_molecules_data': valid_molecules_data,
        }
        
    # Create figure with subplots (2x3)
    fig = plt.figure(figsize=(18, 12))
    
    # 1. Violin plot of reward scores
    ax1 = plt.subplot(2, 3, 1)
    
    # Create violin plot
    violin_parts = ax1.violinplot([reward_scores], positions=[0], widths=0.5, 
                                  showmeans=True, showmedians=True, showextrema=True)
    
    # Customize violin plot colors
    for pc in violin_parts['bodies']:
        pc.set_facecolor('#3498db')
        pc.set_alpha(0.7)
    
    # Add statistics as text
    mean_score = np.mean(reward_scores)
    median_score = np.median(reward_scores)
    q25 = np.percentile(reward_scores, 25)
    q75 = np.percentile(reward_scores, 75)
    
    # Plot quantile lines
    ax1.axhline(y=q25, color='red', linestyle='--', alpha=0.7, label=f'Q25: {q25:.3f}')
    ax1.axhline(y=q75, color='red', linestyle='--', alpha=0.7, label=f'Q75: {q75:.3f}')
    
    # Add text annotations
    ax1.text(0.1, mean_score, f'Mean: {mean_score:.3f}', fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    ax1.text(0.1, median_score, f'Median: {median_score:.3f}', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="orange", alpha=0.7))
    
    ax1.set_title('Distribution of Reward Scores', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Reward Score')
    ax1.set_xticks([0])
    ax1.set_xticklabels(['Rewards'])
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. Pie chart for valid vs invalid molecules
    ax2 = plt.subplot(2, 3, 2)
    
    validity_labels = ['Valid', 'Invalid']
    validity_sizes = [valid_molecules, invalid_molecules]
    validity_colors = ['#2ecc71', '#e74c3c']
    
    wedges, texts, autotexts = ax2.pie(validity_sizes, labels=validity_labels, 
                                       colors=validity_colors, autopct='%1.1f%%',
                                       startangle=90, textprops={'fontsize': 11})
    
    ax2.set_title(f'Molecule Validity\n(Total: {total_molecules} molecules)', 
                  fontsize=14, fontweight='bold')
    
    # 3. Pie chart for valid molecules in/out of threshold
    ax3 = plt.subplot(2, 3, 3)
    
    threshold_labels = ['In Threshold', 'Out of Threshold']
    threshold_sizes = [valid_in_threshold, valid_out_threshold]
    threshold_colors = ['#27ae60', '#f39c12']
    
    wedges2, texts2, autotexts2 = ax3.pie(threshold_sizes, labels=threshold_labels,
                                          colors=threshold_colors, autopct='%1.1f%%',
                                          startangle=90, textprops={'fontsize': 11})
    
    ax3.set_title(f'Valid Molecules in Target Range\n(Valid molecules: {valid_molecules})', 
                  fontsize=14, fontweight='bold')
    
    # 4. NEW: Pie chart for unique molecules
    ax4 = plt.subplot(2, 3, 4)
    
    if unique_molecules_info:
        unique_labels = ['Unique in threshold', '']
        unique_sizes = [unique_molecules_info['total_unique'], valid_in_threshold - unique_molecules_info['total_unique']]
        unique_colors = ['#9b59b6', '#e67e22']
        
        wedges3, texts3, autotexts3 = ax4.pie(unique_sizes, labels=unique_labels,
                                              colors=unique_colors, autopct='%1.1f%%',
                                              startangle=90, textprops={'fontsize': 11})
        
        ax4.set_title(f'Unique Molecules\n(Total unique: {unique_molecules_info["total_unique"]})', 
                      fontsize=14, fontweight='bold')
    else:
        ax4.text(0.5, 0.5, 'No molecule data\navailable', ha='center', va='center', 
                 fontsize=12, transform=ax4.transAxes)
        ax4.set_title('Unique Molecules', fontsize=14, fontweight='bold')
    ax4.axis('equal')
    
    # 5. Summary statistics table
    ax5 = plt.subplot(2, 3, 5)
    ax5.axis('off')
    
    # Create summary statistics
    stats_data = [
        ['Statistic', 'Value'],
        ['Total Molecules', f'{total_molecules}'],
        ['Valid Molecules', f'{valid_molecules} ({validity_rate:.1%})'],
        ['Invalid Molecules', f'{invalid_molecules} ({1-validity_rate:.1%})'],
        ['Valid in Threshold', f'{valid_in_threshold} ({of_valid_in_threshold:.1%} of valid)'],
        ['Mean Reward', f'{mean_score:.4f}'],
        ['Median Reward', f'{median_score:.4f}'],
        ['Std Reward', f'{np.std(reward_scores):.4f}'],
        ['Min Reward', f'{np.min(reward_scores):.4f}'],
        ['Max Reward', f'{np.max(reward_scores):.4f}']
    ]
    
    # Add diversity metrics if available
    if 'scores' in data:
        if 'scaffold_diversity' in data['scores']:
            stats_data.append(['Scaffold Diversity', f'{data["scores"]["scaffold_diversity"]:.3f}'])
        if 'tanimoto_diversity' in data['scores']:
            stats_data.append(['Tanimoto Diversity', f'{data["scores"]["tanimoto_diversity"]:.3f}'])
    
    # Add unique molecule stats
    if unique_molecules_info:
        stats_data.extend([
            ['Total Unique', f'{unique_molecules_info["total_unique"]}']
        ])
    
    # Create table
    table = ax5.table(cellText=stats_data[1:], colLabels=stats_data[0],
                      cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    
    # Style the table
    for i in range(len(stats_data)):
        for j in range(2):
            if i == 0:  # Header
                table[(i, j)].set_facecolor('#34495e')
                table[(i, j)].set_text_props(weight='bold', color='white')
            else:
                table[(i, j)].set_facecolor('#ecf0f1' if i % 2 == 0 else 'white')
    
    ax5.set_title('Summary Statistics', fontsize=14, fontweight='bold')
    
    # 6. Unique molecules display
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    if unique_molecules_info and unique_molecules_info['total_unique'] > 0:
        # Display top 15 unique molecules by count
        sorted_molecules = sorted(unique_molecules_info['valid_molecules_data'], 
                                  key=lambda x: x['count'], reverse=True)[:15]
        
        molecule_display = [['Count', 'SMILES']]
        for mol_data in sorted_molecules:
            molecule_display.append([
                str(mol_data['count']),
                mol_data['smiles'][:30] + '...' if len(mol_data['smiles']) > 30 else mol_data['smiles']
            ])
        
        # Create molecule table
        mol_table = ax6.table(cellText=molecule_display[1:], colLabels=molecule_display[0],
                              cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
        mol_table.auto_set_font_size(False)
        mol_table.set_fontsize(8)
        mol_table.scale(1, 1.2)
        
        # Style the molecule table
        for i in range(len(molecule_display)):
            for j in range(2):
                if i == 0:  # Header
                    mol_table[(i, j)].set_facecolor('#2c3e50')
                    mol_table[(i, j)].set_text_props(weight='bold', color='white')
                else:
                    mol_table[(i, j)].set_facecolor('#f8f9fa' if i % 2 == 0 else 'white')
        
        ax6.set_title(f'Top {len(sorted_molecules)} Unique Valid Molecules\n(by frequency)', 
                      fontsize=14, fontweight='bold')
    else:
        ax6.text(0.5, 0.5, 'No valid unique\nmolecules found', ha='center', va='center', 
                 fontsize=12, transform=ax6.transAxes)
        ax6.set_title('Unique Molecules Display', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    # Save the plot in the output directory
    json_basename = os.path.splitext(os.path.basename(json_file_path))[0]
    plot_path = os.path.join(output_dir, f"{json_basename}_molecular_analysis.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Molecular analysis plot saved to: {plot_path}")
    
    plt.show()
    
    # Print additional analysis
    print("\n" + "="*50)
    print("MOLECULAR REWARD ANALYSIS SUMMARY")
    print("="*50)
    print(f"Total molecules analyzed: {len(reward_scores)}")
    print(f"Validity rate: {validity_rate:.1%}")
    print(f"Of valid molecules, {of_valid_in_threshold:.1%} are in the target threshold")
    print(f"Overall success rate: {validity_rate * of_valid_in_threshold:.1%}")
    print(f"\nReward Score Statistics:")
    print(f"  Mean: {mean_score:.4f}")
    print(f"  Median: {median_score:.4f}")
    print(f"  Standard deviation: {np.std(reward_scores):.4f}")
    print(f"  Range: [{np.min(reward_scores):.4f}, {np.max(reward_scores):.4f}]")
    print(f"  25th percentile: {q25:.4f}")
    print(f"  75th percentile: {q75:.4f}")
    
    # Print diversity metrics if available
    if 'scores' in data:
        print(f"\nDiversity Metrics:")
        if 'scaffold_diversity' in data['scores']:
            print(f"  Scaffold diversity: {data['scores']['scaffold_diversity']:.3f}")
        if 'tanimoto_diversity' in data['scores']:
            print(f"  Tanimoto diversity: {data['scores']['tanimoto_diversity']:.3f}")
    
    # Print unique molecule analysis
    if unique_molecules_info:
        print(f"\nUnique Molecule Analysis:")
        print(f"  Total unique molecules: {unique_molecules_info['total_unique']}")
                
    if csv_output_path:
        if unique_molecules_info and unique_molecules_info['total_unique'] > 0:
            print(f"\nSaving unique molecules and counts to {csv_output_path}...")
            try:
                # Sort data by count in descending order for the CSV
                sorted_molecules = sorted(
                    unique_molecules_info['valid_molecules_data'],
                    key=lambda x: x['count'],
                    reverse=True
                )
                
                with open(csv_output_path, 'w', newline='', encoding='utf-8') as csvfile:
                    csv_writer = csv.writer(csvfile)
                    
                    # Write header
                    csv_writer.writerow(['SMILES', 'Count'])
                    
                    # Write data rows
                    for mol_data in sorted_molecules:
                        csv_writer.writerow([mol_data['smiles'], mol_data['count']])
                        
                print(f"Successfully saved data for {len(sorted_molecules)} unique molecules.")
                
            except IOError as e:
                print(f"Error: Could not write to file {csv_output_path}. {e}")
        else:
            print("\nNo unique molecule data to save.")

def calculate_comprehensive_metrics_and_plot(csv_path, output_dir=None):
    """
    Calculates comprehensive metrics including COP and GWP using InferenceMetrics, 
    and generates a 4x4 plot grid with analysis.
    
    Args:
        csv_path (str): Path to CSV file containing SMILES
        output_dir (str): Directory for saving all outputs
    """
    # Get the absolute path to the project root
    # Handle both /network/scratch and /home/mila/g/goldszaa/scratch paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(current_dir, '..', '..')
    project_root = os.path.abspath(project_root)
    
    # Fix path if running from /network/scratch but checkpoints are in /home/mila
    if project_root.startswith('/network/scratch/g/goldszaa'):
        project_root = project_root.replace('/network/scratch/g/goldszaa', '/home/mila/g/goldszaa/scratch/refgen')
        print(f"DEBUG: Corrected project_root from network/scratch to: {project_root}")
    else:
        print(f"DEBUG: Using project_root: {project_root}")
    
    # Model paths using absolute paths
    tc_model_path = os.path.join(project_root, "smi_ted_checkpoints/ckpt_tc_model/20250803_231115/smi-ted-Light-Finetune_seed4262025868_critical_temperature_epoch=65_FINAL_trainloss=0.0499.pt")
    pc_model_path = os.path.join(project_root, "smi_ted_checkpoints/ckpt_pc_model/20250803_231735/smi-ted-Light-Finetune_seed2179361615_critical_pressure_epoch=65_FINAL_trainloss=0.0584.pt")
    omega_model_path = os.path.join(project_root, "smi_ted_checkpoints/ckpt_omega_model/20250804_011541/smi-ted-Light-Finetune_seed2663178598_omega_epoch=65_FINAL_trainloss=0.0708.pt")
    nasa_model_path = os.path.join(project_root, "smi_ted_checkpoints/ckpt_nasa_model/20250810_125331/smi-ted-Light-Finetune_seed1734870744_nasa_polynomials_epoch=65_FINAL_trainloss=0.0881.pt")
    re_model_path = os.path.join(project_root, "smi_ted_checkpoints/ckpt_rf_model/20250804_013312/smi-ted-Light-Finetune_seed3388421693_RF_scaled_epoch=50_FINAL_trainloss=0.1117.pt")
    lfl_model_path = os.path.join(project_root, "smi_ted_checkpoints/ckpt_lfl_model/20250804_013106/smi-ted-Light-Finetune_seed942834390_LFL_epoch=10_FINAL_trainloss=0.1157.pt")
    
    # Verify the checkpoint directory exists
    checkpoint_dir = os.path.join(project_root, "smi_ted_checkpoints")
    print(f"DEBUG: Checkpoint directory: {checkpoint_dir}")
    print(f"DEBUG: Checkpoint directory exists: {os.path.exists(checkpoint_dir)}")
    if os.path.exists(checkpoint_dir):
        print(f"DEBUG: LFL model exists: {os.path.exists(lfl_model_path)}")
    
    # Set default output directory if not provided
    if output_dir is None:
        csv_basename = os.path.splitext(os.path.basename(csv_path))[0]
        output_dir = f"analysis_{csv_basename}"
        os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    df = pd.read_csv(csv_path)
    csv_name = os.path.basename(csv_path)

    # Initialize the comprehensive metrics calculator
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Initializing InferenceMetrics on device: {device}")

    metrics_calculator = InferenceMetrics(
        device=device,
        tc_model_path=tc_model_path,
        pc_model_path=pc_model_path,
        omega_model_path=omega_model_path,
        nasa_model_path=nasa_model_path,
        re_model_path=re_model_path,
        lfl_model_path=lfl_model_path
    )

    # Initialize lists for metrics
    cops = []
    tcs = []
    p_evaps = []
    gwp100s = []
    lfl_kg_m3s = []
    q_vols = []

    # Calculate comprehensive metrics for each SMILES string
    print(f"Calculating comprehensive metrics for {len(df)} molecules...")
    for i, smile in enumerate(df['SMILES']):
        print(f"Processing molecule {i+1}/{len(df)}: {smile}")
        
        # Get comprehensive results
        result = metrics_calculator(smile)
        
        cops.append(result['cop'])
        tcs.append(result['predicted_Tc'])
        p_evaps.append(result['p_evap_pa'])
        gwp100s.append(result['gwp100'])
        lfl_kg_m3s.append(result['pred_lfl_kg_m3'])
        q_vols.append(result.get('q_vol', np.nan))

    # Add the new data to the DataFrame
    df['COP'] = cops
    df['Tc'] = tcs
    df['p_evap_pa'] = p_evaps
    df['GWP100'] = gwp100s
    df['LFL_kg_m3'] = lfl_kg_m3s
    df['Q_vol'] = q_vols

    # Sort by critical temperature
    df = df.sort_values(by='Tc', ascending=True)

    # Calculate num_atoms for filtering BEFORE saving CSV files
    mol = df['SMILES'].apply(Chem.MolFromSmiles)
    num_atoms = mol.apply(lambda x: x.GetNumAtoms() if x is not None else np.nan)
    df['num_atoms'] = num_atoms

    # Save results in output directory
    csv_basename = os.path.splitext(csv_name)[0]
    output_csv_path = os.path.join(output_dir, f"{csv_basename}_with_metrics.csv")
    df.to_csv(output_csv_path, index=False)
    print(f"\nUpdated CSV saved to: {output_csv_path}")
    
    # Save filtered subsets to separate CSV files
    # Good candidates criteria (removed Qvol constraint)
    good_candidates_criteria = (df['COP'] > 5) & (df['p_evap_pa'] > 5000) & (df['num_atoms'] < 18) & (df['GWP100'] < 10) & (df['LFL_kg_m3'] > 0.1)
    good_candidates = df[good_candidates_criteria].copy()
    
    if len(good_candidates) > 0:
        good_candidates_path = os.path.join(output_dir, f"{csv_basename}_good_candidates.csv")
        good_candidates.to_csv(good_candidates_path, index=False)
        print(f"Good candidates CSV saved to: {good_candidates_path} ({len(good_candidates)} molecules)")
    
    # Good candidates + (with relaxed Qvol constraint)
    good_candidates_plus_criteria = (df['COP'] > 5) & (df['p_evap_pa'] > 5000) & (df['num_atoms'] < 18) & (df['GWP100'] < 10) & (df['LFL_kg_m3'] > 0.1) & (df['Q_vol'] > 6.61/6)
    good_candidates_plus = df[good_candidates_plus_criteria].copy()
    
    if len(good_candidates_plus) > 0:
        good_candidates_plus_path = os.path.join(output_dir, f"{csv_basename}_good_candidates_plus.csv")
        good_candidates_plus.to_csv(good_candidates_plus_path, index=False)
        print(f"Good candidates + CSV saved to: {good_candidates_plus_path} ({len(good_candidates_plus)} molecules)")
    
    # Best refrigerants (No constraints) - removed Qvol constraint
    best_no_gwp_criteria = (df['COP'] > 5) & (df['Tc'] >= 320) & (df['Tc'] <= 420) & (df['p_evap_pa'] > 5000) & (df['num_atoms'] < 18)
    best_no_gwp = df[best_no_gwp_criteria].copy()
    
    if len(best_no_gwp) > 0:
        best_no_gwp_path = os.path.join(output_dir, f"{csv_basename}_best_refrigerants_no_gwp.csv")
        best_no_gwp.to_csv(best_no_gwp_path, index=False)
        print(f"Best refrigerants (No constraints) CSV saved to: {best_no_gwp_path} ({len(best_no_gwp)} molecules)")
    
    # Best refrigerants (all criteria including GWP) - removed Qvol constraint
    best_all_criteria = (df['COP'] > 5) & (df['Tc'] >= 320) & (df['Tc'] <= 420) & (df['p_evap_pa'] > 5000) & (df['num_atoms'] < 18) & (df['GWP100'] < 10)
    best_refrigerants = df[best_all_criteria].copy()
    
    if len(best_refrigerants) > 0:
        best_refrigerants_path = os.path.join(output_dir, f"{csv_basename}_best_refrigerants_all_criteria.csv")
        best_refrigerants.to_csv(best_refrigerants_path, index=False)
        print(f"Best refrigerants (all criteria) CSV saved to: {best_refrigerants_path} ({len(best_refrigerants)} molecules)")
    
    # Print summary of saved files
    print(f"\nSummary of saved CSV files in {output_dir}:")
    print(f"  - Complete dataset with metrics: {len(df)} molecules")
    print(f"  - Good candidates: {len(good_candidates)} molecules")
    print(f"  - Good candidates +: {len(good_candidates_plus)} molecules")
    print(f"  - Best refrigerants (No constraints): {len(best_no_gwp)} molecules") 
    print(f"  - Best refrigerants (all criteria): {len(best_refrigerants)} molecules")

    """Generate and group all visualization plots into a single figure."""

    # Create a figure with a 4x4 grid of subplots to accommodate all plots
    fig, axes = plt.subplots(nrows=4, ncols=4, figsize=(32, 24))
    fig.suptitle(f'Comprehensive Analysis of Molecules from {csv_name}', fontsize=20)

    # --- Plot 1: Distribution of COP (Row 1, Col 1) ---
    ax1 = axes[0, 0]
    valid_cop_data = df['COP'].dropna()

    if len(valid_cop_data) > 0:
        sns.histplot(valid_cop_data, kde=True, alpha=0.7, ax=ax1)

        # Calculate statistics
        quartiles_cop = valid_cop_data.quantile([0.25, 0.5, 0.75])
        mean_cop = valid_cop_data.mean()
        std_cop = valid_cop_data.std()

        # Add statistical lines
        ax1.axvline(mean_cop, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_cop:.2f}')
        ax1.axvline(quartiles_cop[0.5], color='green', linestyle='-', linewidth=2, label=f'Median: {quartiles_cop[0.5]:.2f}')
        ax1.axvline(quartiles_cop[0.25], color='purple', linestyle=':', linewidth=1, label=f'Q1: {quartiles_cop[0.25]:.2f}')
        ax1.axvline(quartiles_cop[0.75], color='purple', linestyle=':', linewidth=1, label=f'Q3: {quartiles_cop[0.75]:.2f}')

        ax1.set_title(f'Distribution of Coefficient of Performance\n(n={len(valid_cop_data)}, μ={mean_cop:.2f}, σ={std_cop:.2f})')
        ax1.set_xlabel('Coefficient of Performance')
        ax1.set_ylabel('Frequency')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    else:
        ax1.text(0.5, 0.5, "No valid data for COP", ha='center', va='center')
        ax1.set_title('Distribution of Coefficient of Performance')

    # --- Plot 2: Distribution of Tc (Row 1, Col 2) ---
    ax2 = axes[0, 1]
    valid_tc_data = df['Tc'].dropna()

    if len(valid_tc_data) > 0:
        sns.histplot(valid_tc_data, kde=True, alpha=0.7, ax=ax2)

        # Calculate statistics
        quartiles_tc = valid_tc_data.quantile([0.25, 0.5, 0.75])
        mean_tc = valid_tc_data.mean()
        std_tc = valid_tc_data.std()

        # Add statistical lines
        ax2.axvline(mean_tc, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_tc:.2f}')
        ax2.axvline(quartiles_tc[0.5], color='green', linestyle='-', linewidth=2, label=f'Median: {quartiles_tc[0.5]:.2f}')
        ax2.axvline(quartiles_tc[0.25], color='purple', linestyle=':', linewidth=1, label=f'Q1: {quartiles_tc[0.25]:.2f}')
        ax2.axvline(quartiles_tc[0.75], color='purple', linestyle=':', linewidth=1, label=f'Q3: {quartiles_tc[0.75]:.2f}')

        ax2.set_title(f'Distribution of Critical Temperature (K)\n(n={len(valid_tc_data)}, μ={mean_tc:.2f}, σ={std_tc:.2f})')
        ax2.set_xlabel('Critical Temperature (K)')
        ax2.set_ylabel('Frequency')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "No valid data for Critical Temperature", ha='center', va='center')
        ax2.set_title('Distribution of Critical Temperature (K)')

    # --- Plot 3: Distribution of GWP (Row 1, Col 3) ---
    ax3 = axes[0, 2]
    valid_gwp_data = df['GWP100'].dropna()

    if len(valid_gwp_data) > 0:
        # Filter out zero and negative values for log scale
        positive_gwp_data = valid_gwp_data[valid_gwp_data > 0]
        filtered_out_gwp = len(valid_gwp_data) - len(positive_gwp_data)
        
        if len(positive_gwp_data) > 0:
            # Create logarithmic bins for better visualization
            min_gwp = positive_gwp_data.min()
            max_gwp = positive_gwp_data.max()
            
            # Create log-spaced bins
            log_bins = np.logspace(np.log10(max(min_gwp, 0.1)), np.log10(max_gwp), num=30)
            
            # Use matplotlib histogram with log bins, then plot
            counts, bin_edges = np.histogram(positive_gwp_data, bins=log_bins)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            
            # Plot histogram with log-spaced bins
            ax3.hist(positive_gwp_data, bins=log_bins, alpha=0.7, density=True, label='Distribution')
            
            # Calculate statistics
            quartiles_gwp = positive_gwp_data.quantile([0.25, 0.5, 0.75])
            mean_gwp = positive_gwp_data.mean()
            std_gwp = positive_gwp_data.std()
            gwp_threshold = 10

            # Add statistical lines
            ax3.axvline(mean_gwp, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_gwp:.2f}')
            ax3.axvline(quartiles_gwp[0.5], color='green', linestyle='-', linewidth=2, label=f'Median: {quartiles_gwp[0.5]:.2f}')
            ax3.axvline(gwp_threshold, color='orange', linestyle='-', linewidth=2, label=f'GWP Threshold: {gwp_threshold}')

            ax3.set_xscale('log')
            ax3.set_yscale('log')  # Also use log scale for y-axis to better show the distribution
            
            ax3.set_title(f'Distribution of Global Warming Potential\n(n={len(positive_gwp_data)}, μ={mean_gwp:.2f}, σ={std_gwp:.2f})')
            ax3.set_xlabel('GWP100 (log scale)')
            ax3.set_ylabel('Density (log scale)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Add text showing number of molecules in different GWP ranges and filtered out count
            low_gwp = len(positive_gwp_data[positive_gwp_data < 10])
            med_gwp = len(positive_gwp_data[(positive_gwp_data >= 10) & (positive_gwp_data < 100)])
            high_gwp = len(positive_gwp_data[positive_gwp_data >= 100])
            
            stats_text = f'GWP < 10: {low_gwp}\n10 ≤ GWP < 100: {med_gwp}\nGWP ≥ 100: {high_gwp}\nFiltered out (≤0): {filtered_out_gwp}'
            ax3.text(0.02, 0.98, stats_text, transform=ax3.transAxes, fontsize=9,
                    verticalalignment='top', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        else:
            ax3.text(0.5, 0.5, "No positive GWP data", ha='center', va='center')
            ax3.set_title('Distribution of Global Warming Potential')
    else:
        ax3.text(0.5, 0.5, "No valid data for GWP", ha='center', va='center')
        ax3.set_title('Distribution of Global Warming Potential')

    # --- Plot 4: Pie Chart of Molecules with Qvol > 6.61/6 (Row 1, Col 4) ---
    ax4 = axes[0, 3]
    qvol_threshold = 6.61/6
    valid_qvol_data = df['Q_vol'].dropna()
    
    if len(valid_qvol_data) > 0:
        molecules_with_good_qvol = len(df[df['Q_vol'] > qvol_threshold])
        molecules_with_low_qvol = len(valid_qvol_data) - molecules_with_good_qvol

        pie_labels_qvol = f'Qvol > {qvol_threshold:.2f}\n({molecules_with_good_qvol})', f'Qvol <= {qvol_threshold:.2f}\n({molecules_with_low_qvol})'
        pie_sizes_qvol = [molecules_with_good_qvol, molecules_with_low_qvol]
        colors_qvol = ['lightblue', 'lightcoral']
        ax4.pie(pie_sizes_qvol, labels=pie_labels_qvol, autopct='%1.1f%%', startangle=140, colors=colors_qvol)
        ax4.set_title('Proportion of Molecules by Q_vol Threshold')
        ax4.axis('equal')
    else:
        ax4.text(0.5, 0.5, "No valid data for Q_vol", ha='center', va='center')
        ax4.set_title('Proportion of Molecules by Q_vol Threshold')
        ax4.axis('equal')

    # --- Plot 5: Pie Chart of Molecules with COP >= 5 (Row 2, Col 1) ---
    ax5 = axes[1, 0]
    cop_threshold = 5
    molecules_with_good_cop = len(df[df['COP'] >= cop_threshold])
    total_molecules = len(df)
    molecules_without_cop = total_molecules - molecules_with_good_cop

    pie_labels_good_cop = f'COP >= {cop_threshold}\n({molecules_with_good_cop})', f'COP < {cop_threshold}\n({molecules_without_cop})'
    pie_sizes_good_cop = [molecules_with_good_cop, molecules_without_cop]
    colors_good_cop = ['lightblue', 'lightcoral']
    ax5.pie(pie_sizes_good_cop, labels=pie_labels_good_cop, autopct='%1.1f%%', startangle=140, colors=colors_good_cop)
    ax5.set_title('Proportion of Molecules by COP Threshold')
    ax5.axis('equal')

    # --- Plot 6: Pie Chart of Molecules with GWP < 10 (Row 2, Col 2) ---
    ax6 = axes[1, 1]
    gwp_threshold = 10
    molecules_with_low_gwp = len(df[df['GWP100'] < gwp_threshold])
    molecules_with_high_gwp = total_molecules - molecules_with_low_gwp

    pie_labels_gwp = f'GWP < {gwp_threshold}\n({molecules_with_low_gwp})', f'GWP >= {gwp_threshold}\n({molecules_with_high_gwp})'
    pie_sizes_gwp = [molecules_with_low_gwp, molecules_with_high_gwp]
    colors_gwp = ['lightgreen', 'lightyellow']
    ax6.pie(pie_sizes_gwp, labels=pie_labels_gwp, autopct='%1.1f%%', startangle=140, colors=colors_gwp)
    ax6.set_title('Proportion of Molecules by GWP Threshold')
    ax6.axis('equal')

    # --- Plot 7: Pie Chart of Molecules with p_evap >= 5KPa (Row 2, Col 3) ---
    ax7 = axes[1, 2]
    p_evap_threshold = 5000  # 5 KPa = 5000 Pa
    valid_p_evap_data = df['p_evap_pa'].dropna()
    
    if len(valid_p_evap_data) > 0:
        molecules_with_high_p_evap = len(df[df['p_evap_pa'] >= p_evap_threshold])
        molecules_with_low_p_evap = len(valid_p_evap_data) - molecules_with_high_p_evap

        pie_labels_p_evap = f'p_evap >= 5KPa\n({molecules_with_high_p_evap})', f'p_evap < 5KPa\n({molecules_with_low_p_evap})'
        pie_sizes_p_evap = [molecules_with_high_p_evap, molecules_with_low_p_evap]
        colors_p_evap = ['lightcyan', 'lightseagreen']
        ax7.pie(pie_sizes_p_evap, labels=pie_labels_p_evap, autopct='%1.1f%%', startangle=140, colors=colors_p_evap)
        ax7.set_title('Proportion of Molecules by Evaporation Pressure')
        ax7.axis('equal')
    else:
        ax7.text(0.5, 0.5, "No valid data for p_evap", ha='center', va='center')
        ax7.set_title('Proportion of Molecules by Evaporation Pressure')
        ax7.axis('equal')

    # --- Plot 8: Pie Chart of Molecules with Under 18 Atoms (Row 2, Col 4) ---
    ax8 = axes[1, 3]
    atom_threshold = 18
    molecules_with_few_atoms = len(df[df['num_atoms'] < atom_threshold])
    molecules_with_many_atoms = total_molecules - molecules_with_few_atoms

    pie_labels_atoms = f'< {atom_threshold} atoms\n({molecules_with_few_atoms})', f'>= {atom_threshold} atoms\n({molecules_with_many_atoms})'
    pie_sizes_atoms = [molecules_with_few_atoms, molecules_with_many_atoms]
    colors_atoms = ['lightpink', 'lightgray']
    ax8.pie(pie_sizes_atoms, labels=pie_labels_atoms, autopct='%1.1f%%', startangle=140, colors=colors_atoms)
    ax8.set_title(f'Proportion of Molecules by Atom Count (<{atom_threshold})')
    ax8.axis('equal')

    # --- Plot 9: Pie Chart for Good Candidates (Row 3, Col 1) ---
    ax9 = axes[2, 0]
    lfl_threshold = 0.1
    good_candidates_criteria = (df['COP'] > cop_threshold) & (df['p_evap_pa'] > p_evap_threshold) & (df['num_atoms'] < atom_threshold) & (df['GWP100'] < gwp_threshold) & (df['LFL_kg_m3'] > lfl_threshold)
    good_candidates = df[good_candidates_criteria]
    num_good_candidates = len(good_candidates)
    num_other_molecules_gc = total_molecules - num_good_candidates

    pie_labels_gc = f'Good Candidates\n({num_good_candidates})', f'Other Molecules\n({num_other_molecules_gc})'
    pie_sizes_gc = [num_good_candidates, num_other_molecules_gc]
    colors_gc = ['orange', 'lightsteelblue']
    ax9.pie(pie_sizes_gc, labels=pie_labels_gc, autopct='%1.1f%%', startangle=90, colors=colors_gc)
    ax9.set_title(f'Good Candidates\n(COP> {cop_threshold}, p_evap> {p_evap_threshold}Pa, <{atom_threshold} atoms, GWP<{gwp_threshold}, LFL>{lfl_threshold})', fontsize=9, pad=20)
    ax9.axis('equal')

    # --- Plot 10: Pie Chart for Good Candidates + (Row 3, Col 2) ---
    ax10 = axes[2, 1]
    good_candidates_plus_criteria = (df['COP'] > cop_threshold) & (df['p_evap_pa'] > p_evap_threshold) & (df['num_atoms'] < atom_threshold) & (df['GWP100'] < gwp_threshold) & (df['LFL_kg_m3'] > lfl_threshold) & (df['Q_vol'] > qvol_threshold)
    good_candidates_plus = df[good_candidates_plus_criteria]
    num_good_candidates_plus = len(good_candidates_plus)
    num_other_molecules_gcp = total_molecules - num_good_candidates_plus

    pie_labels_gcp = f'Good Candidates +\n({num_good_candidates_plus})', f'Other Molecules\n({num_other_molecules_gcp})'
    pie_sizes_gcp = [num_good_candidates_plus, num_other_molecules_gcp]
    colors_gcp = ['darkorange', 'lightsteelblue']
    ax10.pie(pie_sizes_gcp, labels=pie_labels_gcp, autopct='%1.1f%%', startangle=90, colors=colors_gcp)
    ax10.set_title(f'Good Candidates +\n(Good Candidates + Qvol>{qvol_threshold:.2f})', fontsize=9, pad=20)
    ax10.axis('equal')

    # --- Plot 11: Pie Chart for Best Refrigerants (No constraints) (Row 3, Col 3) ---
    ax11 = axes[2, 2]
    
    # Best refrigerants with no constraints (removed Qvol)
    best_refrigerant_no_gwp_criteria = (df['COP'] > cop_threshold) & (df['Tc'] >= 320) & (df['Tc'] <= 420) & (df['p_evap_pa'] > p_evap_threshold) & (df['num_atoms'] < atom_threshold)
    molecules_of_interest_no_gwp = df[best_refrigerant_no_gwp_criteria]
    num_best_refrigerants_no_gwp = len(molecules_of_interest_no_gwp)
    num_other_molecules_no_gwp = total_molecules - num_best_refrigerants_no_gwp

    pie_labels_no_gwp = f'Best Refrigerants\n(No Constraints)\n({num_best_refrigerants_no_gwp})', f'Other Molecules\n({num_other_molecules_no_gwp})'
    pie_sizes_no_gwp = [num_best_refrigerants_no_gwp, num_other_molecules_no_gwp]
    colors_no_gwp = ['lightsteelblue', 'lightgrey']
    ax11.pie(pie_sizes_no_gwp, labels=pie_labels_no_gwp, autopct='%1.1f%%', startangle=90, colors=colors_no_gwp)
    ax11.set_title(f"Best Refrigerants (No Constraints)\n(COP>{cop_threshold}, 320≤Tc≤420K, p_evap>{p_evap_threshold}Pa, <{atom_threshold} atoms)", fontsize=9, pad=20)
    ax11.axis('equal')

    # --- Plot 12: Pie Chart for Best Refrigerants (All Criteria + GWP) (Row 3, Col 4) ---
    ax12 = axes[2, 3]
    best_refrigerant_criteria = (df['COP'] > cop_threshold) & (df['Tc'] >= 320) & (df['Tc'] <= 420) & (df['p_evap_pa'] > p_evap_threshold) & (df['num_atoms'] < atom_threshold) & (df['GWP100'] < gwp_threshold)
    molecules_of_interest = df[best_refrigerant_criteria]
    num_best_refrigerants = len(molecules_of_interest)
    num_other_molecules_br = total_molecules - num_best_refrigerants

    pie_labels_best = f'Best Refrigerants\n({num_best_refrigerants})', f'Other Molecules\n({num_other_molecules_br})'
    pie_sizes_best = [num_best_refrigerants, num_other_molecules_br]
    colors_best = ['gold', 'lightgrey']
    ax12.pie(pie_sizes_best, labels=pie_labels_best, autopct='%1.1f%%', startangle=90, colors=colors_best)
    ax12.set_title(f"Best Refrigerants (All Criteria)\n(COP> {cop_threshold}, 320≤Tc≤420K, p_evap> {p_evap_threshold}Pa, <{atom_threshold} atoms, GWP<{gwp_threshold})", fontsize=9, pad=20)
    ax12.axis('equal')

    # --- Plot 13: Distribution of LFL (Row 4, Col 1) ---
    ax13 = axes[3, 0]
    valid_lfl_data = df['LFL_kg_m3'].dropna()

    if len(valid_lfl_data) > 0:
        sns.histplot(valid_lfl_data, kde=True, alpha=0.7, ax=ax13)

        # Calculate statistics
        quartiles_lfl = valid_lfl_data.quantile([0.25, 0.5, 0.75])
        mean_lfl = valid_lfl_data.mean()
        std_lfl = valid_lfl_data.std()
        lfl_threshold = 0.1

        # Add statistical lines
        ax13.axvline(mean_lfl, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_lfl:.3f}')
        ax13.axvline(quartiles_lfl[0.5], color='green', linestyle='-', linewidth=2, label=f'Median: {quartiles_lfl[0.5]:.3f}')
        ax13.axvline(lfl_threshold, color='orange', linestyle='-', linewidth=2, label=f'LFL Threshold: {lfl_threshold}')

        ax13.set_title(f'Distribution of Lower Flammability Limit\n(n={len(valid_lfl_data)}, μ={mean_lfl:.3f}, σ={std_lfl:.3f})')
        ax13.set_xlabel('LFL (kg/m³)')
        ax13.set_ylabel('Frequency')
        ax13.legend()
        ax13.grid(True, alpha=0.3)
        
        # Add text showing number of molecules above threshold (safer)
        safe_lfl = len(valid_lfl_data[valid_lfl_data > lfl_threshold])
        unsafe_lfl = len(valid_lfl_data) - safe_lfl
        
        stats_text = f'LFL > 0.1: {safe_lfl}\nLFL ≤ 0.1: {unsafe_lfl}'
        ax13.text(0.98, 0.98, stats_text, transform=ax13.transAxes, fontsize=9,
                verticalalignment='top', horizontalalignment='right', 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    else:
        ax13.text(0.5, 0.5, "No valid data for LFL", ha='center', va='center')
        ax13.set_title('Distribution of Lower Flammability Limit')

    # --- Plot 14: Pie Chart of Molecules with LFL > 0.1 kg/m³ (Row 4, Col 2) ---
    ax14 = axes[3, 1]
    lfl_threshold = 0.1
    valid_lfl_data = df['LFL_kg_m3'].dropna()
    
    if len(valid_lfl_data) > 0:
        molecules_with_safe_lfl = len(df[df['LFL_kg_m3'] > lfl_threshold])
        molecules_with_unsafe_lfl = len(valid_lfl_data) - molecules_with_safe_lfl

        pie_labels_lfl = f'LFL > {lfl_threshold}\n({molecules_with_safe_lfl})', f'LFL <= {lfl_threshold}\n({molecules_with_unsafe_lfl})'
        pie_sizes_lfl = [molecules_with_safe_lfl, molecules_with_unsafe_lfl]
        colors_lfl = ['lightgreen', 'lightcoral']
        ax14.pie(pie_sizes_lfl, labels=pie_labels_lfl, autopct='%1.1f%%', startangle=140, colors=colors_lfl)
        ax14.set_title('Proportion of Molecules by LFL Safety')
        ax14.axis('equal')
    else:
        ax14.text(0.5, 0.5, "No valid data for LFL", ha='center', va='center')
        ax14.set_title('Proportion of Molecules by LFL Safety')
        ax14.axis('equal')

    # Hide unused subplots in the 4th row
    axes[3, 2].set_visible(False)
    axes[3, 3].set_visible(False)

    # Apply tight layout to the entire figure to adjust spacing
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # Save the combined plot in output directory
    plot_filename = os.path.join(output_dir, f"{csv_basename}_combined_analysis.png")
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"\nCombined analysis plot saved as {plot_filename}")

    plt.show()

# For backward compatibility, create an alias
def calculate_cop_metrics_and_plot(csv_path, output_dir=None):
    """Alias for backward compatibility"""
    return calculate_comprehensive_metrics_and_plot(csv_path, output_dir)

def stability_filtering(json_file_path):
    """
    Filters molecules from the best_refrigerants_all_criteria and good_candidates CSV files
    to remove molecules containing unstable groups (=CF2 and -OF).
    
    Args:
        json_file_path (str): Path to the original JSON file used for analysis
        
    Returns:
        dict: Dictionary containing paths to the filtered CSV files and filtering statistics
    """
    # Extract base name from JSON file path (without extension)
    json_basename = os.path.splitext(os.path.basename(json_file_path))[0]
    
    # Construct expected output directory name
    output_dir = f"analysis_{json_basename}"
    
    # Check if output directory exists
    if not os.path.exists(output_dir):
        print(f"Output directory not found: {output_dir}")
        print(f"Please run analyze_molecular_data_pipeline('{json_file_path}') first.")
        return {'filtered_files': [], 'statistics': {}}
    
    # Define unstable SMARTS patterns
    unstable_patterns = {
        '=CF2': '[C](=*)(F)(F)',  # Carbon with double bond and two fluorines
        '-OF': '[O][F]'            # Oxygen-fluorine single bond
    }
    
    results = {
        'filtered_files': [],
        'statistics': {}
    }
    
    # Construct expected CSV file names (they include _unique_molecules in the name)
    expected_files = [
        f"{json_basename}_unique_molecules_best_refrigerants_all_criteria.csv",
        f"{json_basename}_unique_molecules_good_candidates.csv"
    ]
    
    # List all CSV files in the directory for debugging
    actual_csv_files = [f for f in os.listdir(output_dir) if f.endswith('.csv')]
    print(f"All CSV files in directory: {actual_csv_files}")
    
    # Check which files actually exist
    csv_files_to_filter = []
    for filename in expected_files:
        file_path = os.path.join(output_dir, filename)
        if os.path.exists(file_path):
            csv_files_to_filter.append(filename)
        else:
            print(f"Expected file not found: {filename}")
    
    if not csv_files_to_filter:
        print(f"No expected CSV files found in directory: {output_dir}")
        print(f"Expected files: {expected_files}")
        print(f"Available CSV files: {actual_csv_files}")
        return results
    
    print(f"Processing JSON file: {json_file_path}")
    print(f"Output directory: {output_dir}")
    print(f"Found {len(csv_files_to_filter)} CSV files to filter:")
    for filename in csv_files_to_filter:
        print(f"  - {filename}")
    
    # Process each CSV file
    for csv_filename in csv_files_to_filter:
        csv_path = os.path.join(output_dir, csv_filename)
        
        print(f"\nProcessing: {csv_filename}")
        
        try:
            # Load the CSV file
            df = pd.read_csv(csv_path)
            initial_count = len(df)
            print(f"  Loaded {initial_count} molecules")
            
            if 'SMILES' not in df.columns:
                print(f"  Warning: No 'SMILES' column found in {csv_filename}, skipping...")
                continue
            
            # Track molecules to remove
            molecules_to_remove = set()
            pattern_stats = {}
            
            # Check each unstable pattern
            for pattern_name, smarts_pattern in unstable_patterns.items():
                pattern_matches = []
                
                for idx, smiles in enumerate(df['SMILES']):
                    try:
                        mol = Chem.MolFromSmiles(smiles)
                        if mol is not None:
                            # Check if molecule contains the unstable pattern
                            pattern_mol = Chem.MolFromSmarts(smarts_pattern)
                            if pattern_mol is not None and mol.HasSubstructMatch(pattern_mol):
                                molecules_to_remove.add(idx)
                                pattern_matches.append(idx)
                    except Exception as e:
                        print(f"    Warning: Error processing SMILES '{smiles}': {e}")
                        continue
                
                pattern_stats[pattern_name] = {
                    'count': len(pattern_matches),
                    'molecules': [df.iloc[idx]['SMILES'] for idx in pattern_matches[:5]]  # Show first 5 examples
                }
                
                print(f"  Found {len(pattern_matches)} molecules with {pattern_name} pattern")
                if len(pattern_matches) > 0 and len(pattern_matches) <= 5:
                    print(f"    Examples: {', '.join([df.iloc[idx]['SMILES'] for idx in pattern_matches])}")
                elif len(pattern_matches) > 5:
                    print(f"    Examples (first 5): {', '.join([df.iloc[idx]['SMILES'] for idx in pattern_matches[:5]])}")
            
            # Remove unstable molecules
            stable_indices = [i for i in range(len(df)) if i not in molecules_to_remove]
            df_stable = df.iloc[stable_indices].copy()
            
            final_count = len(df_stable)
            removed_count = initial_count - final_count
            
            print(f"  Removed {removed_count} unstable molecules ({removed_count/initial_count*100:.1f}%)")
            print(f"  Remaining stable molecules: {final_count}")
            
            # Generate output filename with STABLE_ prefix
            base_name = os.path.splitext(csv_filename)[0]
            stable_filename = f"STABLE_{base_name}.csv"
            stable_path = os.path.join(output_dir, stable_filename)
            
            # Save filtered DataFrame
            df_stable.to_csv(stable_path, index=False)
            print(f"  Saved stable molecules to: {stable_filename}")
            
            # Store results
            results['filtered_files'].append(stable_path)
            results['statistics'][csv_filename] = {
                'initial_count': initial_count,
                'final_count': final_count,
                'removed_count': removed_count,
                'removal_percentage': removed_count/initial_count*100 if initial_count > 0 else 0,
                'pattern_stats': pattern_stats,
                'output_file': stable_filename
            }
            
        except Exception as e:
            print(f"  Error processing {csv_filename}: {e}")
            continue
    
    # Print summary
    print(f"\n" + "="*60)
    print("STABILITY FILTERING SUMMARY")
    print("="*60)
    
    total_files_processed = len(results['statistics'])
    print(f"Files processed: {total_files_processed}")
    print(f"Filtered files created: {len(results['filtered_files'])}")
    
    for csv_filename, stats in results['statistics'].items():
        print(f"\n{csv_filename}:")
        print(f"  Initial molecules: {stats['initial_count']}")
        print(f"  Stable molecules: {stats['final_count']}")
        print(f"  Removed molecules: {stats['removed_count']} ({stats['removal_percentage']:.1f}%)")
        print(f"  Output file: {stats['output_file']}")
        
        print(f"  Breakdown by unstable pattern:")
        for pattern_name, pattern_info in stats['pattern_stats'].items():
            print(f"    {pattern_name}: {pattern_info['count']} molecules")
    
    return results 