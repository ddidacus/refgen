#!/usr/bin/env python3
"""
Comprehensive script to compare molecular property distributions between base and finetuned models.
Uses InferenceMetrics for full property calculation including TC, COP, GWP, LFL, etc.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import argparse
import json
import os
from tqdm import tqdm
from rdkit import Chem
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from modules.rewards.calculate_inference_metrics import InferenceMetrics
from modules.constants import SPECIAL_CHARS

def generate_unique_molecules(model, tokenizer, device, n_unique=100, batch_size=32, 
                             temperature=1.0, top_p=0.9, max_length=50, prompt="<smiles>", max_attempts=1000):
    """Generate unique molecules from a model"""
    
    generation_kwargs = {
        "max_new_tokens": max_length,
        "min_length": -1,
        "top_k": 0.0,
        "top_p": top_p,
        "do_sample": True,
        "pad_token_id": tokenizer.eos_token_id,
        "temperature": temperature
    }
    
    unique_molecules = set()
    total_generated = 0
    
    print(f"Generating {n_unique} unique molecules (max {max_attempts} attempts)...")
    
    pbar = tqdm(total=n_unique, desc="Unique molecules")
    
    while len(unique_molecules) < n_unique and total_generated < max_attempts:
        # Calculate remaining molecules needed
        remaining = min(batch_size, n_unique - len(unique_molecules))
        if remaining <= 0:
            break
            
        # Generate batch
        toks = tokenizer([prompt] * batch_size, return_tensors="pt")["input_ids"].to(device)
        with torch.no_grad():
            responses = model.generate(toks, **generation_kwargs)
        responses = tokenizer.batch_decode(responses)
        
        # Parse molecules
        for response in responses:
            try:
                # Extract SMILES from response
                parsed = response.split(SPECIAL_CHARS["bos"])[1].split(SPECIAL_CHARS["eos"])[0].replace(" ", "")
                mol = Chem.MolFromSmiles(parsed)
                if mol is not None:
                    unique_molecules.add(parsed)
                    pbar.update(1)
                    if len(unique_molecules) >= n_unique:
                        break
            except:
                pass  # Skip failed parses
        
        total_generated += batch_size
    
    pbar.close()
    
    final_molecules = list(unique_molecules)
    print(f"Generated {len(final_molecules)} unique molecules from {total_generated} attempts")
    print(f"Success rate: {len(final_molecules)/total_generated*100:.1f}%")
    
    return final_molecules

def calculate_comprehensive_properties(molecules, device='cpu'):
    """Calculate comprehensive properties using InferenceMetrics"""
    
    print(f"Calculating comprehensive properties for {len(molecules)} unique molecules...")
    
    TEST_TC_MODEL_PATH = "../../smi_ted_checkpoints/ckpt_tc_model/20250603_215712/smi-ted-Light-Finetune_seed1117480323_critical_temperature_epoch=65_FINAL_trainloss=0.0517.pt"
    TEST_PC_MODEL_PATH = "../../smi_ted_checkpoints/ckpt_pc_model/20250603_215808/smi-ted-Light-Finetune_seed3513356990_critical_pressure_epoch=65_FINAL_trainloss=0.059.pt"
    TEST_OMEGA_MODEL_PATH = "../../smi_ted_checkpoints/ckpt_omega_model/20250604_001520/smi-ted-Light-Finetune_seed3820006382_omega_epoch=65_FINAL_trainloss=0.0712.pt"
    TEST_NASA_MODEL_PATH = "../../smi_ted_checkpoints/ckpt_nasa_model/20250604_001604/smi-ted-Light-Finetune_seed713240205_nasa_polynomials_epoch=65_FINAL_trainloss=0.0887.pt"
    TEST_RE_MODEL_PATH = "../../smi_ted_checkpoints/ckpt_rf_model/20250624_100034/smi-ted-Light-Finetune_seed124110902_RF_scaled_epoch=50_FINAL_trainloss=0.112.pt"
    TEST_LFL_MODEL_PATH = "../../smi_ted_checkpoints/ckpt_lfl_model/20250630_171746/smi-ted-Light-Finetune_seed3085252253_LFL_epoch=10_FINAL_trainloss=0.1174.pt"
    
    # Initialize InferenceMetrics with correct paths
    metrics_calculator = InferenceMetrics(
        tc_model_path=TEST_TC_MODEL_PATH,
        pc_model_path=TEST_PC_MODEL_PATH,
        omega_model_path=TEST_OMEGA_MODEL_PATH,
        nasa_model_path=TEST_NASA_MODEL_PATH,
        re_model_path=TEST_RE_MODEL_PATH,
        lfl_model_path=TEST_LFL_MODEL_PATH,
        device=device
    )
    
    results = []
    
    for smiles in tqdm(molecules, desc="Computing comprehensive properties"):
        try:
            # Basic molecular properties
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
                
            num_atoms = mol.GetNumAtoms()
            
            # Calculate comprehensive metrics using InferenceMetrics
            result = metrics_calculator(smiles)            
            # Compile results
            property_result = {
                'smiles': smiles,
                'num_atoms': num_atoms,
                'tc': result.get('predicted_Tc', np.nan),
                'p_evap_pa': result.get('p_evap_pa', np.nan),
                'omega': result.get('predicted_omega', np.nan),
                'cop': result.get('cop', np.nan),
                'gwp100': result.get('gwp100', np.nan),
                'lfl_kg_m3': result.get('pred_lfl_kg_m3', np.nan),
                'lfl_vol_percent': result.get('pred_lfl_vol_percent', np.nan),
                'p_evap_pa': result.get('p_evap_pa', np.nan),
                'p_cond_pa': result.get('p_cond_pa', np.nan),
                'radiative_efficiency': result.get('pred_re', np.nan),
                'koh': result.get('pred_koh', np.nan),
                'success': result.get('success', False)
            }
            
            results.append(property_result)
            
        except Exception as e:
            print(f"Error processing {smiles}: {e}")
            continue
    
    return pd.DataFrame(results)

def create_comprehensive_plots(base_df, finetuned_df=None, output_dir="comprehensive_plots"):
    """Create comprehensive comparison plots for all properties"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Properties to plot
    properties = {
        'num_atoms': {'label': 'Number of Atoms', 'units': '', 'bins': range(0, 30, 1), 'log': False},
        'tc': {'label': 'Critical Temperature', 'units': 'K', 'bins': 30, 'log': False},
        'p_evap_pa': {'label': 'Evaporator Saturation Pressure', 'units': 'Pa', 'bins': 30, 'log': True},
        'cop': {'label': 'Coefficient of Performance', 'units': '', 'bins': 30, 'log': False},
        'gwp100': {'label': 'Global Warming Potential (100yr)', 'units': '', 'bins': 30, 'log': True},
        'lfl_kg_m3': {'label': 'Lower Flammability Limit', 'units': 'kg/m³', 'bins': 30, 'log': True}
    }
    
    # Create individual plots
    for prop, config in properties.items():
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{config["label"]} Analysis', fontsize=16)
        
        # Filter out NaN values
        base_values = base_df[prop].dropna()
        
        # For logarithmic properties, also filter out non-positive values
        if config['log']:
            base_values = base_values[base_values > 0]
        
        if finetuned_df is not None:
            finetuned_values = finetuned_df[prop].dropna()
            if config['log']:
                finetuned_values = finetuned_values[finetuned_values > 0]
            
            if len(base_values) == 0 or len(finetuned_values) == 0:
                print(f"Skipping {prop} - insufficient data")
                plt.close(fig)
                continue
        else:
            finetuned_values = None
            if len(base_values) == 0:
                print(f"Skipping {prop} - insufficient data")
                plt.close(fig)
                continue
        
        # Plot 1: Overlapping histograms
        ax1 = axes[0, 0]
        
        # Use logarithmic bins for log-scale properties
        if config['log']:
            # Create logarithmic bins spanning both distributions
            min_val = base_values.min()
            max_val = base_values.max()
            if finetuned_values is not None:
                min_val = min(min_val, finetuned_values.min())
                max_val = max(max_val, finetuned_values.max())
            bins = np.logspace(np.log10(min_val), np.log10(max_val), 30)
        else:
            bins = config['bins']
        
        ax1.hist(base_values, bins=bins, alpha=0.7, label=f'Base (n={len(base_values)})', density=False)
        if finetuned_values is not None:
            ax1.hist(finetuned_values, bins=bins, alpha=0.7, label=f'Finetuned (n={len(finetuned_values)})', density=False)
        ax1.set_xlabel(f"{config['label']} {config['units']}")
        ax1.set_ylabel('Count')
        ax1.set_title('Distribution Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        if config['log']:
            ax1.set_xscale('log')
        
        # Plot 2: Box plots
        ax2 = axes[0, 1]
        if finetuned_values is not None:
            box_data = [base_values, finetuned_values]
            box_labels = [f'Base (n={len(base_values)})', f'Finetuned (n={len(finetuned_values)})']
        else:
            box_data = [base_values]
            box_labels = [f'Base (n={len(base_values)})']
        ax2.boxplot(box_data, tick_labels=box_labels)
        ax2.set_ylabel(f"{config['label']} {config['units']}")
        ax2.set_title('Box Plot Comparison')
        ax2.grid(True, alpha=0.3)
        if config['log']:
            ax2.set_yscale('log')
        
        # Plot 3: Cumulative distributions
        ax3 = axes[1, 0]
        base_sorted = np.sort(base_values)
        ax3.plot(base_sorted, np.linspace(0, 1, len(base_sorted)), label=f'Base (n={len(base_values)})', linewidth=2)
        if finetuned_values is not None:
            finetuned_sorted = np.sort(finetuned_values)
            ax3.plot(finetuned_sorted, np.linspace(0, 1, len(finetuned_sorted)), label=f'Finetuned (n={len(finetuned_values)})', linewidth=2)
        ax3.set_xlabel(f"{config['label']} {config['units']}")
        ax3.set_ylabel('Cumulative Probability')
        ax3.set_title('Cumulative Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        if config['log']:
            ax3.set_xscale('log')
        
        # Plot 4: Statistics table
        ax4 = axes[1, 1]
        stats_data = {
            'Metric': ['Count', 'Mean', 'Std', 'Median', 'Min', 'Max', '25%', '75%'],
            'Base': [
                len(base_values),
                base_values.mean(),
                base_values.std(),
                base_values.median(),
                base_values.min(),
                base_values.max(),
                base_values.quantile(0.25),
                base_values.quantile(0.75)
            ]
        }
        
        if finetuned_values is not None:
            stats_data['Finetuned'] = [
                len(finetuned_values),
                finetuned_values.mean(),
                finetuned_values.std(),
                finetuned_values.median(),
                finetuned_values.min(),
                finetuned_values.max(),
                finetuned_values.quantile(0.25),
                finetuned_values.quantile(0.75)
            ]
        
        stats_df = pd.DataFrame(stats_data)
        ax4.axis('tight')
        ax4.axis('off')
        
        # Format numbers for display
        formatted_data = []
        for i, row in stats_df.iterrows():
            if i == 0:  # Count row
                if finetuned_values is not None:
                    formatted_row = [row['Metric'], str(int(row['Base'])), str(int(row['Finetuned']))]
                else:
                    formatted_row = [row['Metric'], str(int(row['Base']))]
            else:
                if finetuned_values is not None:
                    formatted_row = [row['Metric'], f"{row['Base']:.3f}", f"{row['Finetuned']:.3f}"]
                else:
                    formatted_row = [row['Metric'], f"{row['Base']:.3f}"]
            formatted_data.append(formatted_row)
        
        table = ax4.table(cellText=formatted_data,
                         colLabels=stats_df.columns,
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        ax4.set_title('Statistical Summary')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{prop}_comprehensive.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Create summary comparison plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Property Distribution Summary', fontsize=20)
    axes = axes.flatten()
    
    for i, (prop, config) in enumerate(properties.items()):
        if i >= len(axes):
            break
            
        ax = axes[i]
        
        # Filter out NaN values
        base_values = base_df[prop].dropna()
        
        # For logarithmic properties, also filter out non-positive values
        if config['log']:
            base_values = base_values[base_values > 0]
        
        if finetuned_df is not None:
            finetuned_values = finetuned_df[prop].dropna()
            if config['log']:
                finetuned_values = finetuned_values[finetuned_values > 0]
            
            if len(base_values) == 0 or len(finetuned_values) == 0:
                ax.text(0.5, 0.5, f'No data for {prop}', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(config['label'])
                continue
        else:
            finetuned_values = None
            if len(base_values) == 0:
                ax.text(0.5, 0.5, f'No data for {prop}', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(config['label'])
                continue
        
        # Overlapping histograms
        # Use logarithmic bins for log-scale properties
        if config['log']:
            # Create logarithmic bins spanning both distributions
            min_val = base_values.min()
            max_val = base_values.max()
            if finetuned_values is not None:
                min_val = min(min_val, finetuned_values.min())
                max_val = max(max_val, finetuned_values.max())
            bins = np.logspace(np.log10(min_val), np.log10(max_val), 30)
        else:
            bins = config['bins']
            
        ax.hist(base_values, bins=bins, alpha=0.7, label=f'Base (n={len(base_values)})', density=False)
        if finetuned_values is not None:
            ax.hist(finetuned_values, bins=bins, alpha=0.7, label=f'Finetuned (n={len(finetuned_values)})', density=False)
        ax.set_xlabel(f"{config['label']} {config['units']}")
        ax.set_ylabel('Count')
        ax.set_title(config['label'])
        ax.legend()
        ax.grid(True, alpha=0.3)
        if config['log']:
            ax.set_xscale('log')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'summary_comprehensive.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Comprehensive plots saved to {output_dir}/")

def main(base_model, finetuned_model, temperature, base_only=False):
    parser = argparse.ArgumentParser(description='Comprehensive comparison of base vs finetuned model molecular properties')
    parser.add_argument('--base_model', type=str, default=base_model, 
                       help='Path to base model')
    parser.add_argument('--finetuned_model', type=str, default=finetuned_model,
                       help='Path to finetuned model checkpoint')
    parser.add_argument('--n_samples', type=int, default=500,
                       help='Number of unique molecules to generate and analyze from each model')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size for generation')
    parser.add_argument('--temperature', type=float, default=temperature,
                       help='Temperature for generation')
    parser.add_argument('--top_p', type=float, default=0.9,
                       help='Top-p for generation')
    parser.add_argument('--max_length', type=int, default=50,
                       help='Maximum sequence length')
    parser.add_argument('--max_attempts', type=int, default=1000,
                       help='Maximum attempts to generate unique molecules')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--output_dir', type=str, default='comprehensive_comparison',
                       help='Output directory for results')
    parser.add_argument('--base_only', action='store_true', default=base_only,
                       help='Only analyze base model (skip finetuned model)')
    
    args = parser.parse_args()
    
    # Set see
    set_seed(args.seed)
    
    # Extract model name from finetuned model path for subfolder (or use base_only)
    if args.base_only:
        folder_name = f"base_only_temp_{args.temperature}"
    else:
        path = args.finetuned_model.rstrip('/')
        if os.path.basename(path).startswith('checkpoint-'):
            # It's a checkpoint directory, get the parent directory name
            finetuned_model_name = os.path.basename(os.path.dirname(path))
        else:
            # It's the model directory itself
            finetuned_model_name = os.path.basename(path)
        
        # Include temperature in folder name
        folder_name = f"{finetuned_model_name}_temp_{args.temperature}"
    
    # Create model-specific output directory
    model_output_dir = os.path.join(args.output_dir, folder_name)
    os.makedirs(model_output_dir, exist_ok=True)
    
    print(f"Results will be saved to: {model_output_dir}")
    
    print("=" * 80)
    if args.base_only:
        print("COMPREHENSIVE MOLECULAR PROPERTY ANALYSIS: BASE MODEL ONLY")
    else:
        print("COMPREHENSIVE MOLECULAR PROPERTY COMPARISON: BASE vs FINETUNED")
    print("=" * 80)
    
    # Load models
    print("\n1. Loading models...")
    print(f"Base model: {args.base_model}")
    if not args.base_only:
        print(f"Finetuned model: {args.finetuned_model}")
    
    # Load base model
    base_tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model).to(args.device)
    base_tokenizer.pad_token = base_tokenizer.eos_token
    
    # Load finetuned model (only if not base_only)
    if not args.base_only:
        finetuned_tokenizer = AutoTokenizer.from_pretrained(args.finetuned_model)
        finetuned_model = AutoModelForCausalLM.from_pretrained(args.finetuned_model).to(args.device)
        finetuned_tokenizer.pad_token = finetuned_tokenizer.eos_token
    else:
        finetuned_tokenizer = None
        finetuned_model = None
    
    # Generate molecules
    print("\n2. Generating unique molecules...")
    
    print("  Generating from base model...")
    base_molecules = generate_unique_molecules(
        base_model, base_tokenizer, args.device,
        n_unique=args.n_samples, batch_size=args.batch_size,
        temperature=args.temperature, top_p=args.top_p, max_length=args.max_length,
        max_attempts=args.max_attempts
    )
    
    if not args.base_only:
        print("  Generating from finetuned model...")
        finetuned_molecules = generate_unique_molecules(
            finetuned_model, finetuned_tokenizer, args.device,
            n_unique=args.n_samples, batch_size=args.batch_size,
            temperature=args.temperature, top_p=args.top_p, max_length=args.max_length,
            max_attempts=args.max_attempts
        )
    else:
        finetuned_molecules = []
    
    # Save generated molecules
    with open(os.path.join(model_output_dir, 'base_molecules.txt'), 'w') as f:
        for mol in base_molecules:
            f.write(f"{mol}\n")
    
    if not args.base_only:
        with open(os.path.join(model_output_dir, 'finetuned_molecules.txt'), 'w') as f:
            for mol in finetuned_molecules:
                f.write(f"{mol}\n")
    
    # Calculate comprehensive properties
    print("\n3. Calculating comprehensive molecular properties...")
    
    print("  Calculating properties for base model molecules...")
    base_df = calculate_comprehensive_properties(base_molecules, args.device)
    
    if not args.base_only:
        print("  Calculating properties for finetuned model molecules...")
        finetuned_df = calculate_comprehensive_properties(finetuned_molecules, args.device)
    else:
        finetuned_df = None
    
    # Save property data
    base_df.to_csv(os.path.join(model_output_dir, 'base_comprehensive_properties.csv'), index=False)
    if not args.base_only:
        finetuned_df.to_csv(os.path.join(model_output_dir, 'finetuned_comprehensive_properties.csv'), index=False)
    
    # Generate comprehensive plots
    print("\n4. Creating comprehensive comparison plots...")
    plot_dir = os.path.join(model_output_dir, 'plots')
    create_comprehensive_plots(base_df, finetuned_df, plot_dir)
    
    # Print summary statistics
    print("\n5. Comprehensive Summary Statistics:")
    print("=" * 80)
    
    # Properties configuration (matching the plotting function)
    properties_config = {
        'num_atoms': {'label': 'Number of Atoms', 'log': False},
        'tc': {'label': 'Critical Temperature', 'log': False},
        'p_evap_pa': {'label': 'Evaporator Saturation Pressure', 'log': True},
        'cop': {'label': 'Coefficient of Performance', 'log': False},
        'gwp100': {'label': 'Global Warming Potential (100yr)', 'log': True},
        'lfl_kg_m3': {'label': 'Lower Flammability Limit', 'log': True}
    }
    
    for prop, config in properties_config.items():
        base_vals = base_df[prop].dropna()
        
        # For logarithmic properties, also filter out non-positive values (matching plot logic)
        if config['log']:
            base_vals = base_vals[base_vals > 0]
        
        if len(base_vals) > 0:
            print(f"\n{prop.upper()}:")
            print(f"  Base:      Count={len(base_vals)}, Mean={base_vals.mean():.3f}, Std={base_vals.std():.3f}, Median={base_vals.median():.3f}")
            
            if not args.base_only:
                finetuned_vals = finetuned_df[prop].dropna()
                if config['log']:
                    finetuned_vals = finetuned_vals[finetuned_vals > 0]
                
                if len(finetuned_vals) > 0:
                    print(f"  Finetuned: Count={len(finetuned_vals)}, Mean={finetuned_vals.mean():.3f}, Std={finetuned_vals.std():.3f}, Median={finetuned_vals.median():.3f}")
                    
                    # Statistical test (Kolmogorov-Smirnov)
                    try:
                        from scipy.stats import ks_2samp, mannwhitneyu
                        ks_stat, ks_p = ks_2samp(base_vals, finetuned_vals)
                        mw_stat, mw_p = mannwhitneyu(base_vals, finetuned_vals, alternative='two-sided')
                        print(f"  KS test:   statistic={ks_stat:.4f}, p-value={ks_p:.4f}")
                        print(f"  MW test:   statistic={mw_stat:.4f}, p-value={mw_p:.4f}")
                    except ImportError:
                        print("  Tests:     scipy not available")
                else:
                    print(f"  Finetuned: Insufficient data")
        else:
            print(f"\n{prop.upper()}: Insufficient data")
    
    # Save configuration
    config = {
        'base_model': args.base_model,
        'base_only': args.base_only,
        'n_samples': args.n_samples,
        'max_attempts': args.max_attempts,
        'temperature': args.temperature,
        'top_p': args.top_p,
        'max_length': args.max_length,
        'seed': args.seed,
        'base_molecules_generated': len(base_molecules),
        'base_molecules_analyzed': len(base_df)
    }
    
    if not args.base_only:
        config.update({
            'finetuned_model': args.finetuned_model,
            'finetuned_molecules_generated': len(finetuned_molecules),
            'finetuned_molecules_analyzed': len(finetuned_df)
        })
    
    with open(os.path.join(model_output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n Comprehensive analysis complete! Results saved to {model_output_dir}/")
    print(f"   - Generated molecules: base_molecules.txt" + ("" if args.base_only else ", finetuned_molecules.txt"))
    print(f"   - Property data: base_comprehensive_properties.csv" + ("" if args.base_only else ", finetuned_comprehensive_properties.csv"))
    print(f"   - Plots: plots/")
    print(f"   - Configuration: config.json")

if __name__ == "__main__":
    base_model = "../models/base/base-llama-1b/"
    finetuned_model = "../models/experts/refgen-all-seed-208786-0.00-clean-v2-multiply/checkpoint-1330"
    temperature = 1.0   
    base_only = False
    main(base_model, finetuned_model, temperature, base_only) 