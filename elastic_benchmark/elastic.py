import torch
import torch.nn as nn
import torch.nn.functional as F

class ElasticFFN(nn.Module):
    """
    Elastic FFN utilizing structured conditional compute.
    Implements Sigmoid routing and top-k selection mathematically
    to determine exactly how it impacts scaling loss preservation.

    NOTE: The simple index gather operation here ruins coalesced contiguous 
          streaming and limits real hardware efficiency! This validates 
          *total* FLOP capacity preservation algorithms explicitly, not hardware timing.
    """
    def __init__(self, config):
        super().__init__()
        self.d_model = config["d_model"]
        self.d_ff = config["d_ff"]
        self.block_size = config["block_size"]
        self.n_blocks = config["n_blocks"]      # d_ff // block_size
        self.k_blocks = config["k_blocks"]      # active blocks

        # Linear projections
        self.W1 = nn.Linear(self.d_model, self.d_ff, bias=False)
        self.W2 = nn.Linear(self.d_ff, self.d_model, bias=False)

        # Gate router
        self.gate = nn.Linear(self.d_model, self.n_blocks, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        # x is [B, T, D]
        # Gate routing -> [B, T, n_blocks]
        logits = self.gate(x)
        # Smooth activation profile
        scores = torch.sigmoid(logits)

        # Select top-k blocks indices across n_blocks 
        topk_scores, topk_indices = torch.topk(scores, self.k_blocks, dim=-1)

        # Expand indices to match W1/W2 granular output spaces
        # (each block has `self.block_size` neurons)
        expanded_indices = (
            topk_indices.unsqueeze(-1) * self.block_size 
            + torch.arange(self.block_size, device=x.device).unsqueeze(0).unsqueeze(0).unsqueeze(0)
        )
        expanded_indices = expanded_indices.view(B, T, -1) 
        # Output shape is [B, T, k_blocks * block_size] (k subset of total d_ff)

        # -------------------------------------------------------------
        # Gather operation
        # WARNING! Non-contiguous uncoalesced memory fetch boundary
        # -------------------------------------------------------------
        w1_full = self.W1(x)  # Compute FULL W1 to match pure pyTorch memory handling simply
        # In a real kernel, we wouldn't evaluate W1 fully. We only evaluate the selected index!
        # But in PyTorch index indexing across dynamic ranges is slow. For exact algorithm equivalency 
        # (loss checking), we apply zero-masking.
        
        # We index it functionally:
        # Create mask
        mask = torch.zeros(B, T, self.d_ff, device=x.device, dtype=w1_full.dtype)
        mask.scatter_(-1, expanded_indices, 1.0)
        
        # Compute gated post-gelu
        h = F.gelu(w1_full) * mask
        
        # Up-project mask application
        return self.W2(h)

