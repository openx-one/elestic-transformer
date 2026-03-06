import torch
import torch.nn.functional as F
import json
import math
from pathlib import Path

class GateDiagnostics:
    """Monitors ElasticFFN gate behavior to detect collapse.

    Tracks:
    - Expected entropy of block selection (should be high)
    - KL divergence from uniform block distribution
    - Maximum single-block selection frequency
    """

    def __init__(self, model, log_dir):
        self.model = model
        self.log_dir = Path(log_dir) / "gate_diagnostics"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._hooks = []
        self._gate_scores = {}

    def _register_hooks(self):
        self._hooks = []
        self._gate_scores = {}

        for layer_idx, block in enumerate(self.model.blocks):
            # Only track if it's an ElasticFFN
            if not hasattr(block.ffn, 'gate'):
                continue
                
            name = f"layer_{layer_idx}"

            # Hook the gate output specifically (before top-k but after sigmoid)
            # In our elastic.py, we compute sigmoid(logits). We can hook the gate output logits.
            def hook_fn(module, input, output, name=name):
                with torch.no_grad():
                    # output is [B, T, n_blocks] logits
                    scores = torch.sigmoid(output).detach().cpu()
                    self._gate_scores[name] = scores

            h = block.ffn.gate.register_forward_hook(hook_fn)
            self._hooks.append(h)

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @torch.no_grad()
    def check_collapse(self, input_ids, step):
        """Run diagnostics on a batch and return collapse warnings if any."""
        self._register_hooks()
        
        self.model.eval()
        _ = self.model(input_ids)
        self.model.train()
        
        results = {}
        warnings = []
        
        for name, scores in self._gate_scores.items():
            # scores: [B, T, n_blocks]
            B, T, n_blocks = scores.shape
            scores_flat = scores.reshape(-1, n_blocks)  # [B*T, n_blocks]
            
            # Normalize scores to probabilities for entropy calc
            # (treating scores as pseudo-probabilities for the blocks)
            probs = scores_flat / (scores_flat.sum(dim=-1, keepdim=True) + 1e-9)
            
            # 1. Expected Entropy (across n_blocks) per token, then averaged
            entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=-1).mean().item()
            
            # 2. Block selection frequency (across tokens)
            # which blocks are in the top-k?
            # get the actual k_blocks from model config if possible, or assume 20%
            k_blocks = getattr(self.model.blocks[0].ffn, 'k_blocks', max(1, n_blocks // 5))
            
            _, topk_indices = torch.topk(scores_flat, k=k_blocks, dim=-1)
            # count frequencies
            freqs = torch.zeros(n_blocks, dtype=torch.float32)
            for i in range(k_blocks):
                freqs.scatter_add_(0, topk_indices[:, i], torch.ones(B*T))
            freqs = freqs / (B * T * k_blocks) # normalize to sum=1.0 over n_blocks
            
            max_freq = freqs.max().item()
            std_freq = freqs.std().item()
            
            # Uniform distribution for KL
            uniform = torch.ones(n_blocks) / n_blocks
            kl_div = F.kl_div(freqs.log() + 1e-9, uniform, reduction='batchmean').item()
            
            results[name] = {
                "mean_entropy": entropy,
                "kl_div_from_uniform": kl_div,
                "max_block_freq": max_freq,
                "std_block_freq": std_freq
            }
            
            # Alerting
            if entropy < 0.5:
                warnings.append(f"{name}: LOW ENTROPY ({entropy:.2f} < 0.5 nats)")
            if kl_div > 3.0:
                warnings.append(f"{name}: HIGH IMBALANCE (KL {kl_div:.2f} > 3.0)")
            if max_freq > 0.5:
                warnings.append(f"{name}: COLLAPSE DETECTED (block freq {max_freq:.1%} > 50%)")
                
        self._remove_hooks()
        
        with open(self.log_dir / f"diag_{step:05d}.json", "w") as f:
            json.dump(results, f, indent=2)
            
        if warnings:
            print("\n[WARNING] GATE COLLAPSE DETECTED:")
            for w in warnings:
                print(f"  {w}")
        
        return results, len(warnings) > 0
