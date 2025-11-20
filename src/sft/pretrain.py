from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Optional

import torch
import wandb
import yaml
from accelerate import PartialState
from datasets import load_from_disk
from tokenizers.processors import TemplateProcessing
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerFast,
    set_seed,
)
from trl import SFTConfig, SFTTrainer

from modules.utils import (
    DictToObject,
    is_master_rank,
    load_run_folder,
    mprint,
    print_trainable_parameters,
)


NONE_LIKE = {"", "-", "none", "null", "n/a"}


def _normalize_path(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        candidate = value.strip()
        if candidate.lower() in NONE_LIKE:
            return None
        return os.path.expanduser(candidate)
    return value


def _ensure_int(value: Any, field: str) -> int:
    if value is None:
        raise ValueError(f"{field} must be provided in the config.")
    return int(value)


def _ensure_float(value: Any, field: str) -> float:
    if value is None:
        raise ValueError(f"{field} must be provided in the config.")
    return float(value)


def main(config: DictToObject):
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    device_string = PartialState().process_index

    train_dataset_path = _normalize_path(getattr(config, "hf_dataset", None))
    if not train_dataset_path:
        raise ValueError("`hf_dataset` must point to a valid Hugging Face dataset directory.")

    eval_dataset_path = _normalize_path(getattr(config, "eval_dataset", None))
    dataset_text_field = getattr(config, "hf_dataset_text_field", "text")
    is_pretokenized = bool(getattr(config, "pre_tokenized", False))
    seed = _ensure_int(getattr(config, "seed", None), "seed")
    max_length = _ensure_int(getattr(config, "max_length", 1024), "max_length")

    # ======== Data loading
    train_dataset = load_from_disk(train_dataset_path)
    if not is_pretokenized:
        if dataset_text_field not in train_dataset.column_names:
            raise ValueError(
                f"Dataset text field '{dataset_text_field}' was not found in the train dataset columns "
                f"{train_dataset.column_names}. Update `hf_dataset_text_field` or provide a pre-tokenized dataset."
            )
    train_dataset = train_dataset.shuffle(seed=seed)

    eval_dataset = None
    if eval_dataset_path:
        eval_dataset = load_from_disk(eval_dataset_path)
        if not is_pretokenized and dataset_text_field not in eval_dataset.column_names:
            raise ValueError(
                f"Dataset text field '{dataset_text_field}' was not found in the eval dataset columns "
                f"{eval_dataset.column_names}. Update `hf_dataset_text_field` or provide a pre-tokenized dataset."
            )

    mprint(f"[-] Training on {len(train_dataset)} molecules")
    if eval_dataset:
        mprint(f"[-] Evaluating on {len(eval_dataset)} molecules")

    # ======== Tokenizer
    tokenizer_path = _normalize_path(getattr(config, "tokenizer_path", None)) or config.base_model
    mprint(f"[-] Loading tokenizer from: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        use_fast=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        tokenizer.model_max_length = max_length
    except Exception:
        pass

    if isinstance(tokenizer, PreTrainedTokenizerFast):
        tokenizer._tokenizer.post_processor = TemplateProcessing(
            single=f"{tokenizer.bos_token} $A {tokenizer.eos_token}",
            pair=f"{tokenizer.bos_token} $A {tokenizer.eos_token} $B:1 {tokenizer.eos_token}:1",
            special_tokens=[
                (tokenizer.bos_token, tokenizer.bos_token_id),
                (tokenizer.eos_token, tokenizer.eos_token_id),
            ],
        )

    # ======== Model
    model_kwargs: Dict[str, Any] = dict(
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    if getattr(config, "ignore_mismatched_sizes", True):
        model_kwargs["ignore_mismatched_sizes"] = True
    if torch.cuda.is_available():
        model_kwargs["device_map"] = {"": device_string}

    model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)

    tokenizer_vocab_size_total = len(tokenizer)
    model.resize_token_embeddings(tokenizer_vocab_size_total)
    embedding_size = model.get_input_embeddings().weight.shape[0]

    model.config.vocab_size = tokenizer_vocab_size_total
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.bos_token_id = tokenizer.bos_token_id
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    token_field = dataset_text_field
    if not is_pretokenized:
        try:
            sample_texts = [
                example[token_field] for example in train_dataset.select(range(min(8, len(train_dataset))))
            ]
            encodings = tokenizer(
                sample_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            max_token_id = int(encodings["input_ids"].max().item())
            if max_token_id >= embedding_size:
                raise ValueError(
                    f"Tokenizer produced token id {max_token_id} which exceeds embedding size {embedding_size}. "
                    f"Ensure embeddings are resized with len(tokenizer) and tokenizer is correct."
                )
            mprint(
                f"[+] Sanity check passed: max token id in sample batch = {max_token_id} < embedding size {embedding_size}"
            )
        except Exception as exc:
            mprint(f"[!] Tokenization sanity check warning: {exc}")

    print_trainable_parameters(model)

    # Resume model if requested
    resume_checkpoint = None
    if getattr(config, "enable_resume", False):
        run_path, do_resume_ckpt = load_run_folder(path=config.output_path)
        if do_resume_ckpt:
            mprint(f"[+] Resuming from checkpoint {run_path}")
            resume_checkpoint = run_path

    # ======== Training arguments
    n_cpus = os.cpu_count() or 1
    batch_size = _ensure_int(getattr(config, "batch_size", None), "batch_size")
    max_gpu_batch_size = _ensure_int(getattr(config, "max_gpu_batch_size", None), "max_gpu_batch_size")

    accumulation_steps = batch_size // max_gpu_batch_size
    if accumulation_steps < 1:
        raise ValueError(
            f"Invalid batch size configuration: batch_size ({batch_size}) "
            f"must be >= max_gpu_batch_size ({max_gpu_batch_size})"
        )

    per_device_eval_batch_size = (
        max_gpu_batch_size * 2 if eval_dataset is not None else None
    )
    eval_steps_raw = getattr(config, "eval_steps", None)
    eval_steps = int(eval_steps_raw) if eval_steps_raw not in (None, "none", "None") else None
    evaluation_strategy = "no"
    if eval_dataset is not None:
        evaluation_strategy = "steps" if eval_steps else "epoch"

    dataset_num_proc = _ensure_int(getattr(config, "dataset_num_proc", min(16, n_cpus)), "dataset_num_proc")
    logging_steps = _ensure_int(getattr(config, "logging_steps", 10), "logging_steps")
    save_steps = _ensure_int(getattr(config, "save_steps", 100), "save_steps")
    warmup_steps = _ensure_int(getattr(config, "warmup_steps", 0), "warmup_steps")
    num_epochs = _ensure_int(getattr(config, "epochs", 1), "epochs")
    weight_decay = _ensure_float(getattr(config, "weight_decay", 0.0), "weight_decay")

    mprint("[+] Training configuration:")
    mprint(f"    Total batch size: {batch_size}")
    mprint(f"    Per-device batch size: {max_gpu_batch_size}")
    mprint(f"    Gradient accumulation steps: {accumulation_steps}")
    mprint(f"    Effective total batch size: {accumulation_steps * max_gpu_batch_size}")
    mprint(f"    Number of CPUs for data loading: {n_cpus}")

    train_config = SFTConfig(
        run_name=config.run_name,
        output_dir=config.output_path,
        seed=seed,
        learning_rate=_ensure_float(getattr(config, "lr", None), "lr"),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=max_gpu_batch_size,
        gradient_accumulation_steps=accumulation_steps,
        lr_scheduler_type=getattr(config, "lr_scheduler_type", "linear"),
        adam_beta1=_ensure_float(getattr(config, "adam_beta1", None), "adam_beta1"),
        adam_beta2=_ensure_float(getattr(config, "adam_beta2", None), "adam_beta2"),
        adam_epsilon=_ensure_float(getattr(config, "adam_epsilon", None), "adam_epsilon"),
        warmup_steps=warmup_steps,
        logging_strategy="steps",
        logging_steps=logging_steps,
        save_strategy="steps",
        save_steps=save_steps,
        eval_steps=eval_steps if evaluation_strategy == "steps" else None,
        evaluation_strategy=evaluation_strategy,
        weight_decay=weight_decay,
        dataloader_num_workers=n_cpus,
        dataset_num_proc=dataset_num_proc,
        max_length=max_length,
        do_eval=bool(eval_dataset),
        use_liger_kernel=bool(getattr(config, "use_liger_kernel", True)),
        save_total_limit=4,
        bf16=True,
        dataset_text_field=dataset_text_field if not is_pretokenized else None,
        per_device_eval_batch_size=per_device_eval_batch_size,
        packing=bool(getattr(config, "packing", False)),
    )

    trainer_kwargs: Dict[str, Any] = dict(
        model=model,
        args=train_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    if not is_pretokenized:
        trainer_kwargs.update(
            tokenizer=tokenizer,
            dataset_text_field=dataset_text_field,
            max_seq_length=max_length,
            packing=bool(getattr(config, "packing", False)),
        )

    trainer = SFTTrainer(**trainer_kwargs)

    # Training
    mprint("[-] Training...")
    trainer.train(resume_from_checkpoint=resume_checkpoint)

    # Saving the final model and tokenizer
    final_path = os.path.join(config.output_path, "consolidated")
    os.makedirs(final_path, exist_ok=True)
    trainer.save_model(final_path)
    if not is_pretokenized:
        tokenizer.save_pretrained(final_path)
    model.config.save_pretrained(final_path)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.save_pretrained(final_path)

    # Delete wandb run info file since training completed successfully
    wandb_info_file = os.path.join(config.output_path, "wandb_run_info.json")
    if os.path.exists(wandb_info_file):
        mprint("[+] Training completed successfully, removing wandb run info file")
        os.remove(wandb_info_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python pretrain.py")
    parser.add_argument("--local_rank", type=int)
    parser.add_argument("--config", help="path to yaml config file", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as handle:
        config = DictToObject(yaml.load(handle, Loader=yaml.FullLoader))

    set_seed(_ensure_int(getattr(config, "seed", 0), "seed"))

    if is_master_rank() and getattr(config, "wandb_project_name", None):
        wandb_info_file = os.path.join(config.output_path, "wandb_run_info.json")
        wandb_id = None

        if os.path.exists(wandb_info_file):
            try:
                with open(wandb_info_file, "r") as info_stream:
                    wandb_info = json.load(info_stream)
                    wandb_id = wandb_info.get("run_id")
                    mprint(f"[+] Resuming wandb run with ID: {wandb_id}")
            except Exception as exc:
                mprint(f"[!] Error reading wandb run info file: {exc}")

        try:
            wandb_run = wandb.init(
                project=config.wandb_project_name,
                name=config.output_model_name,
                id=wandb_id,
                resume="allow" if wandb_id else None,
                config=config.to_dict(),
                settings=wandb.Settings(init_timeout=300),
            )
        except Exception as exc:
            mprint(f"[!] Failed to initialize wandb online: {exc}")
            mprint("[+] Falling back to offline mode")
            wandb_run = wandb.init(
                project=config.wandb_project_name,
                name=config.output_model_name,
                id=wandb_id,
                resume="allow" if wandb_id else None,
                config=config.to_dict(),
                mode="offline",
            )

        os.makedirs(config.output_path, exist_ok=True)
        with open(wandb_info_file, "w") as info_stream:
            json.dump(
                {"run_id": wandb_run.id, "run_name": wandb_run.name, "project": wandb_run.project},
                info_stream,
            )
        mprint(f"[+] Saved wandb run info to {wandb_info_file}")

    main(config)
