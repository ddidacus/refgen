import os
import torch
import glob

def mprint(string:str):
    if is_master_rank(): print(string)

def batchify(iterable, n=1):
    l = len(iterable)
    for ndx in range(0, l, n):
        yield iterable[ndx:min(ndx + n, l)]

def count_subfolders(path):
    count = 0
    for entry in os.listdir(path):
        if os.path.isdir(os.path.join(path, entry)):
            count += 1
    return count
        
def load_run_folder(path):
    """
        Creates the run folder or handles existing checkpoints
        Arguments:
            path:str    path to run folder
            rank:int    process rank (parallelism)
        Returns:
            path:str    path to run folder or checkpoint to load
            load:bool   flag on whether to load from checkpoint or not
    """
    # Master rank makes the run folder
    if is_master_rank() and not os.path.exists(path):
        print("[-] Creating run folder...")
        os.mkdir(path) 

    # Look for a valid checkpoint folder
    if os.path.exists(path) and count_subfolders(path) > 0:
        # Get all checkpoint folders sorted by creation time (newest first)
        checkpoint_folders = sorted(
            glob.glob(os.path.join(path, "checkpoint-*")),
            key=os.path.getctime,
            reverse=True
        )
        
        if not checkpoint_folders:
            return path, False
            
        # Try each checkpoint folder until we find a valid one
        for ckpt_path in checkpoint_folders:
            try:
                # Check if critical files exist
                if not os.path.exists(os.path.join(ckpt_path, "pytorch_model.bin")) and \
                   not os.path.exists(os.path.join(ckpt_path, "adapter_model.bin")) and \
                   not os.path.exists(os.path.join(ckpt_path, "model.safetensors")):
                    print(f"[!] Checkpoint {ckpt_path} missing model files, trying previous checkpoint...")
                    continue
                
                # Check for trainer_state.json which is required by the Trainer to properly resume
                if not os.path.exists(os.path.join(ckpt_path, "trainer_state.json")):
                    print(f"[!] Checkpoint {ckpt_path} missing trainer_state.json, trying previous checkpoint...")
                    continue
                    
                # Try to validate RNG state file
                rng_file = os.path.join(ckpt_path, "rng_state.pth")
                if os.path.exists(rng_file):
                    try:
                        # Use a minimal validation - just check if the file can be loaded
                        # We trust the source so we can use weights_only=False
                        torch.load(rng_file, weights_only=False)
                    except Exception as e:
                        print(f"[!] Checkpoint {ckpt_path} has corrupted RNG state file: {str(e)}")
                        print(f"[!] Trying previous checkpoint...")
                        continue
                
                # If we got here, this checkpoint seems valid
                print(f"[+] Found valid checkpoint: {ckpt_path}")
                return ckpt_path, True
                
            except Exception as e:
                print(f"[!] Error validating checkpoint {ckpt_path}: {str(e)}")
                print(f"[!] Trying previous checkpoint...")
                continue
                
        print("[!] No valid checkpoints found. Starting from scratch.")
        return path, False
    return path, False


def is_master_rank():
    try:
        RANK = int(os.environ["LOCAL_RANK"]) if "LOCAL_RANK" in os.environ else 0
        return RANK == 0
    except: return True

def print_trainable_parameters(model):
    """
    Logs the number of trainable parameters in the provided model.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    percent = (trainable_params / total_params * 100) if total_params else 0.0
    mprint(f"[+] Trainable parameters: {trainable_params:,} / {total_params:,} ({percent:.2f}%)")

class DictToObject:
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            setattr(self, key, value)
            
    def to_dict(self):
        """Converts the object's attributes back into a dictionary."""
        return vars(self)