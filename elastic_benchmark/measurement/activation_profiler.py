import torch
import json
from pathlib import Path

class ActivationProfiler:
    """Profile FFN activation patterns in the dense baseline.

    This runs BEFORE ET exists. It measures:
    - Per-layer neuron activation rates (after GELU)
    - Activation magnitude distribution
    - Neuron redundancy (correlation between neurons)
    """

    def __init__(self, model, log_dir, profile_every=1000):
        self.model = model
        self.log_dir = Path(log_dir) / "activation_profiles"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.profile_every = profile_every
        self._hooks = []
        self._activations = {}

    def _register_hooks(self):
        """Register forward pre-hooks on FFN W2 to capture post-activation."""
        self._hooks = []
        self._activations = {}

        for layer_idx, block in enumerate(self.model.blocks):
            name = f"layer_{layer_idx}"

            def hook_fn(module, input, name=name):
                # Capture post-activation (after GELU) magnitudes by hooking W2 input
                with torch.no_grad():
                    self._activations[name] = input[0].detach().cpu()

            h = block.ffn.W2.register_forward_pre_hook(hook_fn)
            self._hooks.append(h)

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @torch.no_grad()
    def profile_step(self, input_ids):
        """Run one profiling pass and save results."""
        self._register_hooks()

        # Forward pass to capture activations
        self.model.eval()
        _ = self.model(input_ids[:4])  # Small batch for profiling
        self.model.train()

        results = {}
        for name, act in self._activations.items():
            act_flat = act.reshape(-1, act.shape[-1])  # [batch*seq, d_ff]
            magnitudes = act_flat.abs()

            threshold = 0.01
            activation_rate = (magnitudes > threshold).float().mean(dim=0)

            # Magnitude distribution
            sorted_mags, _ = magnitudes.mean(dim=0).sort(descending=True)
            cumulative_energy = torch.cumsum(sorted_mags, dim=0) / sorted_mags.sum()

            d_ff = act.shape[-1]
            top20_energy = cumulative_energy[int(0.2 * d_ff)].item()
            top50_energy = cumulative_energy[int(0.5 * d_ff)].item()

            # Neuron correlation
            sample_idx = torch.randperm(d_ff)[:256]
            sample = act_flat[:, sample_idx].float()
            if sample.shape[0] > 100:
                corr = torch.corrcoef(sample.T)
                mean_corr = corr.abs().mean().item()
            else:
                mean_corr = 0.0

            results[name] = {
                "mean_activation_rate": activation_rate.mean().item(),
                "std_activation_rate": activation_rate.std().item(),
                "top_20pct_energy": top20_energy,
                "top_50pct_energy": top50_energy,
                "mean_neuron_correlation": mean_corr,
                "mean_magnitude": magnitudes.mean().item(),
                "max_magnitude": magnitudes.max().item(),
            }

        self._remove_hooks()

        step = len(list(self.log_dir.glob("profile_*.json")))
        with open(self.log_dir / f"profile_{step:05d}.json", "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n[PROFILE] Activation analysis (step {step}):")
        for name, r in results.items():
            print(f"  {name}: rate={r['mean_activation_rate']:.2%}, "
                  f"top-20%={r['top_20pct_energy']:.1%} energy, "
                  f"corr={r['mean_neuron_correlation']:.3f}")

        return results
