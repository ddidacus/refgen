from trl.trainer.grpo_trainer import GRPOTrainer
import torch
import torch.nn.functional as F

def entropy_from_logits(logits):
    """Calculate entropy from logits."""
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    entropy = -torch.sum(probs * log_probs, dim=-1)
    return entropy

class MaxEntGRPOTrainer(GRPOTrainer):
    """
    A subclass of GRPOTrainer that adds entropy regularization to the loss function.
    This implementation follows maximum entropy reinforcement learning principles (MaxEnt RL)
    to encourage exploration and diversity in generation.
    """
    
    def __init__(self, *args, **kwargs):
        """Initialize the trainer with additional entropy tracking."""
        super().__init__(*args, **kwargs)
        self.current_entropy = 0.0
        # Set a default entreg_coef only if not provided at all
        if not hasattr(self.args, 'entreg_coef'):
            print("[MaxEntGRPOTrainer] WARNING: entreg_coef is not set. Setting to default value 0.01")
            self.args.entreg_coef = 0.01
        else:
            print(f"[MaxEntGRPOTrainer] Using entreg_coef = {self.args.entreg_coef}")
            if self.args.entreg_coef == 0.0:
                print("[MaxEntGRPOTrainer] Entropy regularization is disabled (entreg_coef = 0.0)")

    def _compute_loss(self, model, inputs):
        """Override _compute_loss to reuse forward pass for both GRPO loss and entropy."""
        
        # Extract inputs (same as TRL)
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        # SINGLE forward pass - get full logits
        batch_size = input_ids.size(0)
        all_logps = []
        all_full_logits = []  # Store for entropy
        
        for i in range(0, input_ids.size(0), batch_size):
            input_ids_batch = input_ids[i : i + batch_size]
            attention_mask_batch = attention_mask[i : i + batch_size]

            # Same logic as TRL's _get_per_token_logps
            logits = model(
                input_ids=input_ids_batch, attention_mask=attention_mask_batch, 
                logits_to_keep=logits_to_keep + 1
            ).logits
            logits = logits[:, :-1, :]  
            input_ids_batch = input_ids_batch[:, -logits_to_keep:]
            logits = logits[:, -logits_to_keep:]
            logits = logits / self.temperature
            
            # Store full logits for entropy
            all_full_logits.append(logits) # LM heads (per token)
            
            # Get selective logps for GRPO (same as TRL)
            from trl.trainer.utils import selective_log_softmax
            logps = selective_log_softmax(logits, input_ids_batch)
            all_logps.append(logps)
            
        per_token_logps = torch.cat(all_logps, dim=0)
        full_logits = torch.cat(all_full_logits, dim=0)

        # === Classic MaxEntropy RL Implementation ===

        if hasattr(self.args, 'entreg_coef') and self.args.entreg_coef > 0.0:
            # Use the full logits we already computed!
            per_token_entropy = entropy_from_logits(full_logits)  # No extra forward pass!
            mean_entropy = torch.mean(per_token_entropy[completion_mask.bool()])
            
            # Store entropy statistics for logging
            self.current_entropy = mean_entropy.item()
            entropy_value = mean_entropy.item()
            
            # Store metrics for logging via the parent class's mechanism
            mode = "train" if self.model.training else "eval"
            
            # Add entropy metrics to the metrics dictionary that will be logged by the parent class
            if "entropy" not in self._metrics[mode]:
                self._metrics[mode]["entropy"] = []
            self._metrics[mode]["entropy"].append(entropy_value)
            
            if "entreg_weight" not in self._metrics[mode]:
                self._metrics[mode]["entreg_weight"] = []
            self._metrics[mode]["entreg_weight"].append(self.args.entreg_coef)
            
            if "weighted_entropy" not in self._metrics[mode]:
                self._metrics[mode]["weighted_entropy"] = []
            self._metrics[mode]["weighted_entropy"].append(entropy_value * self.args.entreg_coef)
        else:
            # When entropy regularization is disabled, set entropy to 0.0 for logging
            self.current_entropy = 0.0
            entropy_value = 0.0
            
            # Store metrics for logging - all entropy-related metrics are 0.0
            mode = "train" if self.model.training else "eval"
            
            # Add entropy metrics to the metrics dictionary that will be logged by the parent class
            if "entropy" not in self._metrics[mode]:
                self._metrics[mode]["entropy"] = []
            self._metrics[mode]["entropy"].append(entropy_value)
            
            if "entreg_weight" not in self._metrics[mode]:
                self._metrics[mode]["entreg_weight"] = []
            self._metrics[mode]["entreg_weight"].append(self.args.entreg_coef)
            
            if "weighted_entropy" not in self._metrics[mode]:
                self._metrics[mode]["weighted_entropy"] = []
            self._metrics[mode]["weighted_entropy"].append(entropy_value * self.args.entreg_coef)
        
        # === KL Divergence ===
        if self.beta != 0.0:
            with torch.no_grad():
                if self.ref_model is not None:
                    ref_per_token_logps = self._get_per_token_logps(
                        self.ref_model, input_ids, attention_mask, logits_to_keep
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps = self._get_per_token_logps(
                            self.model, input_ids, attention_mask, logits_to_keep
                        )
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )

        # GRPO loss computation (copy exact logic from TRL)
        advantages = inputs["advantages"]
        old_per_token_logps = inputs.get("old_per_token_logps")
        old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)

        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)

        if hasattr(self.args, 'entreg_coef') and self.args.entreg_coef > 0.0:
            per_token_loss1 = per_token_loss1 + self.args.entreg_coef * per_token_entropy
            per_token_loss2 = per_token_loss2 + self.args.entreg_coef * per_token_entropy

        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "grpo":
            grpo_loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == "bnpo":
            grpo_loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            grpo_loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        total_loss = grpo_loss

        return total_loss

    def training_step(self, *args, **kwargs):
        """Override training_step to ensure entropy is logged."""
        loss_output = super().training_step(*args, **kwargs)
        
        # Instead of calling self.log() directly, just print the current entropy
        # The metrics will be logged by the parent class's mechanism
        if hasattr(self, 'state') and self.state.global_step > 0 and self.state.global_step % 10 == 0:
            print(f"[ENTROPY STEP LOG] Step {self.state.global_step}: current_entropy={self.current_entropy:.4f}")
        
        return loss_output

    def log_stats(self, stats, train=True):
        """
        Override log_stats method to include entropy loss in the logged metrics.
        The parent class will call this method when it's ready to log metrics.
        """
        # Call parent class log_stats without adding anything that would cause issues
        super().log_stats(stats, train) 