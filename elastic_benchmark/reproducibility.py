import os
import random
import numpy as np
import torch

def lock_reproducibility(seed: int = 42):
    """
    Lock all possible sources of randomness for exact reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # CuDNN determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # If using newer PyTorch versions where algorithms can be forced:
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except:
        pass
        
    print(f"[REPRO] Locked hardware seeds to {seed}")
    print(f"[REPRO] Disabled cudnn benchmark, enabled deterministic kernels.")
