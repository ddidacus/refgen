from transformers import TrainerCallback
import torch.nn as nn
import torch
import os
import torch.nn as nn
import shutil
from collections import deque
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.utils import (
    OnlineTrainerState,
    batch_generation,
    disable_dropout_in_model,
    exact_div,
    first_true_indices,
    forward,
    get_reward,
    prepare_deepspeed,
    print_rich_table,
    truncate_response,
    log_table_to_comet_experiment
)
import math
INVALID_LOGPROB = 1.0
import gc
import torch
import torch.nn as nn
from trl.trainer.rloo_trainer import RLOOTrainer
from transformers import (
    BaseImageProcessor,
    DataCollatorWithPadding,
    FeatureExtractionMixin,
    GenerationConfig,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Trainer,
    TrainerCallback,
    TrainerControl,
    is_wandb_available,
)
from trl.trainer.utils import OnlineTrainerState
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, get_last_checkpoint
from transformers.trainer_callback import (
    CallbackHandler,
    DefaultFlowCallback,
    ExportableState,
    PrinterCallback,
    ProgressCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
import time
import torch.nn.functional as F
import numpy as np
from typing import Optional, Union
from collections import deque
import os

# Name of the files used for checkpointing
TRAINING_ARGS_NAME = "training_args.bin"
TRAINER_STATE_NAME = "trainer_state.json"
OPTIMIZER_NAME = "optimizer.pt"
OPTIMIZER_NAME_BIN = "optimizer.bin"
SCHEDULER_NAME = "scheduler.pt"
SCALER_NAME = "scaler.pt"
FSDP_MODEL_NAME = "pytorch_model_fsdp"

from modules.utils import mprint
from transformers import GenerationConfig, get_scheduler

# =======================================================================================================

class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self

# =======================================================================================================

class OnLogSaveCallback(TrainerCallback):
    def __init__(self, accelerator, save_steps, log_steps, output_dir, tokenizer, max_checkpoints):
        self.output_dir = output_dir
        self.tokenizer = tokenizer
        self.idx = 0
        self.log_steps = log_steps
        self.max_checkpoints = max_checkpoints
        self.checkpoint_queue = deque(maxlen=max_checkpoints)
        self.accelerator = accelerator
        self.save_steps = save_steps

    def on_log(self, args, state, control, model, **kwargs):
        do_save = ((self.log_steps*self.idx) % self.save_steps == 0)
        if self.accelerator.is_main_process and do_save:
            print("[-] Saving checkpoint...")
            path = os.path.join(self.output_dir, f"step-{self.idx * self.save_steps}")
            
            # Save the new checkpoint
            model.save_pretrained(path)
            self.tokenizer.save_pretrained(path)
            
            # Add the new checkpoint to the queue
            self.checkpoint_queue.append(path)
            
            # If we've exceeded the max number of checkpoints, remove the oldest one
            if len(self.checkpoint_queue) == self.max_checkpoints:
                oldest_checkpoint = self.checkpoint_queue[0]
                if os.path.exists(oldest_checkpoint):
                    shutil.rmtree(oldest_checkpoint)
            
        self.idx += 1
        self.accelerator.wait_for_everyone()
        
# =======================================================================================================

class EarlyStoppingCallback(TrainerCallback):
    def __init__(self, metric, patience=3, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_reward = float('-inf')
        self.counter = 0
        self.metric = metric
        
    def on_log(self, args, state, control, logs=None, **kwargs):
        current_reward = logs.get(self.metric, None)
        if current_reward is None:
            return
        
        if current_reward > self.best_reward + self.min_delta:
            self.best_reward = current_reward
            self.counter = 0
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            control.should_training_stop = True
            print("===early stopping===")