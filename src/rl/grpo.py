from trl.trainer.grpo_trainer import GRPOConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import set_seed, GenerationConfig  
from datasets import Dataset
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger 
RDLogger.DisableLog('rdApp.*')

import argparse
import yaml
import wandb
import json
import os
import sys
import torch

from modules.rdkit import validity_filter
from modules.constants import SPECIAL_CHARS
from modules.rewards import (
    COPQVolReward,
    DiversityReward,
    GWPReward,
    LFLReward,
    MolLenReward,
    SaturationPressureReward,
    TCReward,
    validity_reward,
)
from modules.rlhf import (
    EarlyStoppingCallback, 
    MaxEntGRPOTrainer,
    prepare_unconditioned_refgen_inputs,
    get_stateful_rewarding_strategy
)
from modules.utils import (
    DictToObject, 
    load_run_folder,
    is_master_rank,
    mprint
)


def main(config: object):
    mprint("[+] Starting GRPO training...")
    
    # ================  Device ================
    current_device_for_scoring_functions = "cpu"
    if torch.cuda.is_available():
        local_rank_env = os.environ.get("LOCAL_RANK")
        if local_rank_env is not None:
            current_device_for_scoring_functions = f"cuda:{local_rank_env}"
        else:
            if torch.cuda.device_count() > 0:
                current_device_for_scoring_functions = "cuda:0" # Or handle more gracefully
            mprint("[!] LOCAL_RANK not found, defaulting COPReward device. This might be an issue in multi-GPU.")
    mprint(f"[+] Rank {os.environ.get('RANK', 'N/A')}, Local Rank {os.environ.get('LOCAL_RANK', 'N/A')}: COPReward models will use device: {current_device_for_scoring_functions}")
    
    # ================  Model ================
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    policy = AutoModelForCausalLM.from_pretrained(config.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    generation_kwargs = {
        "max_new_tokens": config.max_output_len,
        "min_length": -1,
        "top_k": 0.0,
        "top_p": config.top_p,
        "do_sample": config.do_sample,
        "pad_token_id": tokenizer.eos_token_id,
        "temperature": config.temperature,
        "num_return_sequences": 1
    }
    policy.generation_config = GenerationConfig(**generation_kwargs)

    # Resume model if requested
    resume_checkpoint = None
    if config.enable_resume:
        run_path, do_resume_ckpt = load_run_folder(path=config.output_path)
        if do_resume_ckpt:
            mprint(f"[+] Resuming from checkpoint {run_path}")
            resume_checkpoint = run_path
        
    # ================  RL Algorithm ================
    early_stopping_metric = "rewards/scoring_reward/mean"
    early_stopping_callback = EarlyStoppingCallback(
        metric=early_stopping_metric,
        patience=config.patience,
        min_delta=config.min_delta
    )
        
    # Load scoring functions
    scoring_functions = []
    for i, task in enumerate(config.tasks):
        mprint(f"[+] Loading reward model {i+1}/{len(config.tasks)}: {task}")
        task_class = getattr(sys.modules[__name__], task)
        mprint(f"[+] Initializing {task}...")
        rm = task_class(device=current_device_for_scoring_functions)
        mprint(f"[+] Successfully loaded {task}")
        task = {"name": task, "rm": rm}
        if config.multi_weights: 
            task["weight"] = config.multi_weights[i]
        scoring_functions.append(task)
        
    # Prepare reward strategy 
    trainer_state = [None]
    scoring_function_state = {"patience": config.patience, "reward_idx": 0, "best_reward": 0}
    reward_funcs = [ 
        validity_reward,
        get_stateful_rewarding_strategy(
            config=config, 
            trainer_state=trainer_state, 
            scoring_functions=scoring_functions, 
            scoring_function_state=scoring_function_state
        )
    ]
    
    # Prepare input prompts
    input_prompts_dataset, _ = prepare_unconditioned_refgen_inputs(config.num_samples)

    # Set trainer
    accumulation_steps = config.batch_size // config.max_gpu_batch_size
    grpo_config = GRPOConfig(
        run_name=config.run_name,
        output_dir=config.output_path,
        seed=config.seed,
        learning_rate=float(config.lr),
        per_device_train_batch_size=config.max_gpu_batch_size,
        gradient_accumulation_steps=accumulation_steps,
        logging_strategy="steps",
        logging_steps=config.logging_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        # GRPO specific parameters
        beta=config.beta,
        epsilon=0.2,  # Common default for GRPO
        num_iterations=1,
        temperature=config.temperature,
        top_p=config.top_p,
        max_prompt_length=512,
        max_completion_length=config.max_output_len,
        loss_type="dr_grpo",
        scale_rewards=True,
        num_generations=config.num_generations,  # Number of generations per prompt
    )

    grpo_config.entreg_coef = float(config.entreg_coef)
    rl_trainer = MaxEntGRPOTrainer(
        model=policy,
        reward_funcs=reward_funcs,
        args=grpo_config,
        train_dataset=input_prompts_dataset,
        processing_class=tokenizer,
    )
    trainer_state[0] = rl_trainer
    rl_trainer.add_callback(early_stopping_callback)
    
    if resume_checkpoint:
        rl_trainer.train(resume_from_checkpoint=resume_checkpoint)
    else:
        rl_trainer.train(resume_from_checkpoint=None)

    policy.save_pretrained(os.path.join(config.output_path, "consolidated"))
    tokenizer.save_pretrained(os.path.join(config.output_path, "consolidated"))
    

if __name__ == "__main__":

    # Load training run
    parser = argparse.ArgumentParser(prog='python shifting_rewards_grpo.py')
    parser.add_argument('--config', help="path to yaml config file", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        config = DictToObject(yaml.load(f, Loader=yaml.FullLoader))
    set_seed(config.seed)

    # Prepare logging
    if is_master_rank() and config.wandb_project_name:
        # Check if we should resume a previous wandb run
        wandb_info_file = os.path.join(config.output_path, "wandb_run_info.json")
        wandb_id = None
        
        if os.path.exists(wandb_info_file):
            try:
                with open(wandb_info_file, 'r') as f:
                    wandb_info = json.load(f)
                    wandb_id = wandb_info.get('run_id')
                    mprint(f"[+] Resuming wandb run with ID: {wandb_id}")
            except Exception as e:
                mprint(f"[!] Error reading wandb run info file: {e}")
        
        # Initialize wandb run (new or resumed)
        wandb_run = wandb.init(
            project=config.wandb_project_name,
            name=config.output_model_name,
            id=wandb_id,
            resume="allow" if wandb_id else None,
            config=config.to_dict(),
            settings=wandb.Settings(init_timeout=180) 
        )
        
        # Save wandb run info to file for potential future resuming
        os.makedirs(config.output_path, exist_ok=True)
        with open(wandb_info_file, 'w') as f:
            json.dump({
                'run_id': wandb_run.id,
                'run_name': wandb_run.name,
                'project': wandb_run.project
            }, f)
        mprint(f"[+] Saved wandb run info to {wandb_info_file}")

    main(config)

    
