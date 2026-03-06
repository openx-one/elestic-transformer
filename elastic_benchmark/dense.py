import torch
import torch.nn as nn
import torch.nn.functional as F

class DenseFFN(nn.Module):
    """Standard dense feed-forward network. Control Baseline."""
    def __init__(self, config):
        super().__init__()
        self.W1 = nn.Linear(config["d_model"], config["d_ff"], bias=False)
        self.W2 = nn.Linear(config["d_ff"], config["d_model"], bias=False)

    def forward(self, x):
        return self.W2(F.gelu(self.W1(x)))
