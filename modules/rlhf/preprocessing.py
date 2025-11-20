from datasets import Dataset
from modules.constants import SPECIAL_CHARS

def prepare_unconditioned_refgen_inputs(num_samples):
    train_generation_inputs = [f"{SPECIAL_CHARS['bos']}"] * num_samples
    eval_generation_inputs = [f"{SPECIAL_CHARS['bos']}"] * int(num_samples * 0.01)

    data_dict = {"prompt": train_generation_inputs}
    train_dataset = Dataset.from_dict(data_dict)
    
    data_dict = {"prompt": eval_generation_inputs}
    eval_dataset = Dataset.from_dict(data_dict)
    return train_dataset, eval_dataset