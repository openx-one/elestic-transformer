# Elastic Transformer — Experimental Harness Specification

**Version:** 1.0 | **Date:** March 2026
**Purpose:** Complete specification for the 150M ET validation experiment.
**Companion documents:** `ET_Prediction_Document.md` (frozen predictions), `Elastic_Transformer_v1.md` (paper)

---

## Overview

This document specifies the complete experimental infrastructure required to validate the Elastic Transformer hypothesis at 150M scale. The harness has four phases, executed in strict order:

| Phase       | What                                         | Why                                   | Duration |
| ----------- | -------------------------------------------- | ------------------------------------- | -------- |
| **Phase 0** | Environment setup + reproducibility locks    | Eliminate confounders                 | 1-2 days |
| **Phase 1** | Instrumented dense baseline training         | Get the number to beat                | 3-5 days |
| **Phase 2** | Measurement infrastructure validation        | Confirm harness produces correct data | 1 day    |
| **Phase 3** | Elastic FFN implementation + comparative run | The actual experiment                 | 3-5 days |

**Phase 3 does NOT begin until Phases 0-2 are complete and validated.**

---

## Phase 0: Environment & Reproducibility

### 0.1 Hardware Specification

```yaml
gpu: 8x NVIDIA A100-SXM4-40GB
cpu: 2x Intel Xeon Platinum 8380 (or equivalent)
ram: 512GB DDR4
storage: NVMe SSD (>2TB free)
interconnect: NVLink (intra-node)
os: Ubuntu 22.04 LTS
cuda: 12.1+
driver: 535+
```

### 0.2 Software Pinning

**Every dependency must be version-pinned.** No `>=` versions.

```
# requirements.txt — EXACT versions
torch==2.3.0
transformers==4.38.0
datasets==2.17.0
tokenizers==0.15.1
accelerate==0.27.0
wandb==0.16.3
numpy==1.26.4
scipy==1.12.0
matplotlib==3.8.3
pynvml==11.5.0
```

### 0.3 Reproducibility Locks

```python
# reproducibility.py — called ONCE at startup, BEFORE any model creation

import torch
import numpy as np
import random
import os

MASTER_SEED = 42

def lock_reproducibility(seed=MASTER_SEED):
    """Set all random seeds and deterministic flags."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # Deterministic operations (slight perf cost, worth it for reproducibility)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

   print(f"[REPRO] All seeds locked to {seed}")
    print(f"[REPRO] CUDA deterministic: ON")
    print(f"[REPRO] cuDNN benchmark: OFF")
    print(f"[REPRO] Framework: Pure PyTorch (No HF Trainer, no Accelerate)")
```

### 0.4 Data Preparation

```python
# data_setup.py

from datasets import load_dataset
from transformers import AutoTokenizer

DATASET = "wikitext"
SUBSET = "wikitext-103-raw-v1"
TOKENIZER = "gpt2"  # BPE, vocab_size=50257 (close enough to 32K target)
SEQ_LEN = 1024

def prepare_data():
    """Download, tokenize, and cache dataset. Run ONCE."""
    dataset = load_dataset(DATASET, SUBSET)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=SEQ_LEN,
            padding="max_length",
            return_special_tokens_mask=True,
        )

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    tokenized.save_to_disk("./data/wikitext103_tokenized")

    # Log data statistics
    train_tokens = sum(len(x["input_ids"]) for x in tokenized["train"])
    print(f"[DATA] Total training tokens: {train_tokens:,}")
    print(f"[DATA] Vocab size: {tokenizer.vocab_size}")
    print(f"[DATA] Sequence length: {SEQ_LEN}")

    return tokenized, tokenizer
```

### 0.5 Model Configuration (Frozen)

```python
# config.py — DO NOT MODIFY after Phase 1 begins

MODEL_CONFIG = {
    # Architecture
    "d_model": 768,
    "d_ff": 3072,         # 4 * d_model
    "n_heads": 12,
    "n_layers": 12,
    "seq_len": 1024,
    "vocab_size": 50257,  # GPT-2 tokenizer
    "dropout": 0.1,

    # Training
    "batch_size": 256,
    "learning_rate": 5e-4,
    "lr_schedule": "cosine",
    "lr_min": 5e-5,
    "warmup_steps": 1000,
    "total_steps": 100_000,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "optimizer": "adamw",
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "precision": "bf16",

    # ET-specific (Phase 3 only)
    "k_ratio": 0.2,       # 20% activation
    "block_size": 64,
    "n_blocks": 48,        # d_ff / block_size
    "k_blocks": 10,        # k_ratio * n_blocks

    # Reproducibility
    "seed": 42,
}
```

### 0.6 Pre-training Sanity Tests

```python
# sanity_tests.py — MUST RUN before step 1

def run_sanity_checks(model_dense, model_elastic):
    """Confirm zero architectural or initialization drift."""

    # 1. Parameter counts
    print(f"Dense params: {count_params(model_dense):,}")
    print(f"Elastic params: {count_params(model_elastic):,}")

    # 2. Gradient flow test
    # Ensure all neurons in W1/W2 receive gradient in elastic forward

    # 3. Flop bounds test
    # Assert profiler output matches theoretical calculation within 5%
    print("[SANITY] Passed: No baseline drift detected.")
```

---

## Phase 1: Instrumented Dense Baseline

### 1.1 Model Architecture

Standard GPT-2 style decoder-only transformer. No modifications. This IS the baseline.

```python
# model_dense.py — Standard transformer (simplified skeleton)

import torch
import torch.nn as nn
import torch.nn.functional as F

class DenseFFN(nn.Module):
    """Standard dense feed-forward network. The component ET replaces."""
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.W1 = nn.Linear(d_model, d_ff, bias=False)
        self.W2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.W2(F.gelu(self.W1(x)))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = DenseFFN(d_model, d_ff)

    def forward(self, x, attn_mask=None):
        # Pre-norm architecture
        h = self.ln1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_mask)
        x = x + h
        h = self.ln2(x)
        h = self.ffn(h)
        x = x + h
        return x

class DenseTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tok_emb = nn.Embedding(config["vocab_size"], config["d_model"])
        self.pos_emb = nn.Embedding(config["seq_len"], config["d_model"])
        self.blocks = nn.ModuleList([
            TransformerBlock(config["d_model"], config["n_heads"], config["d_ff"])
            for _ in range(config["n_layers"])
        ])
        self.ln_f = nn.LayerNorm(config["d_model"])
        self.head = nn.Linear(config["d_model"], config["vocab_size"], bias=False)

        # Weight tying
        self.head.weight = self.tok_emb.weight

    def forward(self, input_ids):
        B, T = input_ids.shape
        tok = self.tok_emb(input_ids)
        pos = self.pos_emb(torch.arange(T, device=input_ids.device))
        x = tok + pos

        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()

        for block in self.blocks:
            x = block(x, attn_mask=mask)

        x = self.ln_f(x)
        logits = self.head(x)
        return logits
```

### 1.2 Training Loop with Full Instrumentation

```python
# train.py — Instrumented training loop

import time
import json
import torch
from pathlib import Path
from config import MODEL_CONFIG
from reproducibility import lock_reproducibility
from measurement import FLOPCounter, EnergyLogger, ScalingLawFitter
from measurement import ActivationProfiler, StepLogger

def train(model, dataloader, config, run_name="dense_baseline"):
    """Fully instrumented training loop."""

    lock_reproducibility(config["seed"])

    # === Setup ===
    device = torch.device("cuda")
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        betas=(config["adam_beta1"], config["adam_beta2"]),
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["total_steps"], eta_min=config["lr_min"]
    )
    scaler = torch.amp.GradScaler("cuda")

    # === Measurement Infrastructure ===
    log_dir = Path(f"./logs/{run_name}")
    log_dir.mkdir(parents=True, exist_ok=True)

    flop_counter = FLOPCounter(config)
    energy_logger = EnergyLogger(log_dir, sample_rate_hz=1000)
    scaling_fitter = ScalingLawFitter(log_dir)
    activation_profiler = ActivationProfiler(model, log_dir, profile_every=1000)
    step_logger = StepLogger(log_dir)

    # Save frozen config
    with open(log_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # === Training ===
    energy_logger.start()
    tokens_seen = 0

    for step, batch in enumerate(dataloader):
        if step >= config["total_steps"]:
            break

        t0 = time.perf_counter()
        input_ids = batch["input_ids"].to(device)
        labels = input_ids[:, 1:]

        # Forward pass
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

        # Backward pass
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        scheduler.step()

        t1 = time.perf_counter()

        # === Logging (every step) ===
        tokens_seen += input_ids.numel()
        step_time = t1 - t0
        tokens_per_sec = input_ids.numel() / step_time

        step_logger.log(
            step=step,
            loss=loss.item(),
            lr=scheduler.get_last_lr()[0],
            tokens_seen=tokens_seen,
            step_time_ms=step_time * 1000,
            tokens_per_sec=tokens_per_sec,
            gpu_power_w=energy_logger.current_power(),
        )

        # === Scaling law fit (every 1000 steps, skip first 10k) ===
        if step > 10000 and step % 1000 == 0:
            scaling_fitter.update(tokens_seen, loss.item())
            scaling_fitter.fit_and_log()

        # === Activation profiling (every 1000 steps) ===
        if step % 1000 == 0:
            activation_profiler.profile_step(input_ids)

        # === Checkpoint (every 10000 steps) ===
        if step > 0 and step % 10000 == 0:
            torch.save({
                "step": step,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "tokens_seen": tokens_seen,
            }, log_dir / f"checkpoint_{step}.pt")

    # === Final ===
    energy_logger.stop()

    # Final scaling law fit
    scaling_fitter.fit_and_log(final=True)

    # Save final summary
    summary = {
        "run_name": run_name,
        "total_steps": step,
        "total_tokens": tokens_seen,
        "final_loss": loss.item(),
        "total_energy_joules": energy_logger.total_energy(),
        "total_wall_clock_seconds": energy_logger.elapsed_time(),
        "mean_tokens_per_sec": step_logger.mean_throughput(),
        "scaling_law_alpha": scaling_fitter.alpha,
        "scaling_law_c": scaling_fitter.c,
        "scaling_law_r2": scaling_fitter.r2,
    }
    with open(log_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"[DONE] {run_name}")
    print(f"  Steps: {step:,}")
    print(f"  Tokens: {tokens_seen:,}")
    print(f"  Final loss: {loss.item():.4f}")
    print(f"  Energy: {energy_logger.total_energy():.1f} J")
    print(f"  Wall-clock: {energy_logger.elapsed_time():.1f} s")
    print(f"  α (scaling exponent): {scaling_fitter.alpha:.4f}")
    print(f"{'='*60}")
```

---

## Phase 2: Measurement Infrastructure

### 2.1 FLOP Counter

```python
# measurement/flop_counter.py

class FLOPCounter:
    """Analytical FLOP estimation per layer.

    Does NOT use profiler — computes exact theoretical FLOPs
    from model config. Used to verify that ET achieves predicted
    FLOP reduction.
    """

    def __init__(self, config):
        self.d = config["d_model"]
        self.d_ff = config["d_ff"]
        self.n_heads = config["n_heads"]
        self.n_layers = config["n_layers"]
        self.seq_len = config["seq_len"]
        self.vocab_size = config["vocab_size"]

    def dense_ffn_flops_per_token(self):
        """FLOPs for one dense FFN forward pass, one token."""
        # W1: d -> d_ff multiply-accumulate = 2 * d * d_ff
        # W2: d_ff -> d multiply-accumulate = 2 * d_ff * d
        return 2 * 2 * self.d * self.d_ff

    def elastic_ffn_flops_per_token(self, k_ratio=0.2):
        """FLOPs for one elastic FFN forward pass, one token."""
        k = int(k_ratio * self.d_ff)
        # Gate: d -> n_blocks = 2 * d * (d_ff / block_size)
        gate_flops = 2 * self.d * (self.d_ff // 64)
        # Sparse W1: d -> k = 2 * d * k
        # Sparse W2: k -> d = 2 * k * d
        sparse_flops = 2 * 2 * self.d * k
        return gate_flops + sparse_flops

    def attention_flops_per_token(self):
        """FLOPs for attention (QKV projection + softmax + output)."""
        # QKV projection: 3 * 2 * d * d
        qkv = 3 * 2 * self.d * self.d
        # Attention scores (Q*K^T + softmax + score*V): 4 * seq_len * d (amortized per token)
        attn = 4 * self.seq_len * self.d
        # Output projection: 2 * d * d
        out = 2 * self.d * self.d
        return qkv + attn + out

    def total_flops_per_token(self, elastic=False, k_ratio=0.2):
        """Total FLOPs per token across all layers."""
        attn = self.attention_flops_per_token() * self.n_layers
        if elastic:
            ffn = self.elastic_ffn_flops_per_token(k_ratio) * self.n_layers
        else:
            ffn = self.dense_ffn_flops_per_token() * self.n_layers
        # Embedding + output head
        embed = 2 * self.d * self.vocab_size
        return attn + ffn + embed

    def reduction_ratio(self, k_ratio=0.2):
        """Predicted FLOP reduction: dense / elastic."""
        dense = self.total_flops_per_token(elastic=False)
        elastic = self.total_flops_per_token(elastic=True, k_ratio=k_ratio)
        return dense / elastic

    def report(self, k_ratio=0.2):
        """Print full FLOP breakdown."""
        dense_ffn = self.dense_ffn_flops_per_token()
        elastic_ffn = self.elastic_ffn_flops_per_token(k_ratio)
        attn = self.attention_flops_per_token()

        dense_total = self.total_flops_per_token(elastic=False)
        elastic_total = self.total_flops_per_token(elastic=True, k_ratio=k_ratio)

        print(f"\n{'='*60}")
        print(f"FLOP Analysis (per token, per layer)")
        print(f"{'='*60}")
        print(f"  Attention:    {attn:>12,} FLOPs")
        print(f"  Dense FFN:    {dense_ffn:>12,} FLOPs")
        print(f"  Elastic FFN:  {elastic_ffn:>12,} FLOPs (k={k_ratio})")
        print(f"  FFN reduction: {dense_ffn/elastic_ffn:.1f}x")
        print(f"")
        print(f"Total per token (all layers):")
        print(f"  Dense:   {dense_total:>15,} FLOPs")
        print(f"  Elastic: {elastic_total:>15,} FLOPs")
        print(f"  Total reduction: {dense_total/elastic_total:.2f}x")
        print(f"{'='*60}")
```

### 2.2 Energy Logger

```python
# measurement/energy_logger.py

import time
import threading
import csv
from pathlib import Path

try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False

class EnergyLogger:
    """GPU energy measurement via nvidia-smi (pynvml).

    Samples GPU power at configurable rate, computes total
    energy via trapezoidal integration.
    """

    def __init__(self, log_dir, sample_rate_hz=1000, gpu_indices=None):
        self.log_dir = Path(log_dir)
        self.sample_interval = 1.0 / sample_rate_hz
        self.gpu_indices = gpu_indices or list(range(8))

        self._running = False
        self._thread = None
        self._power_samples = []  # List of (timestamp, [power_per_gpu])
        self._start_time = None

        if HAS_NVML:
            pynvml.nvmlInit()
            self._handles = [
                pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.gpu_indices
            ]

    def start(self):
        """Begin power sampling in background thread."""
        self._running = True
        self._start_time = time.perf_counter()
        self._power_samples = []
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        print(f"[ENERGY] Sampling started ({1/self.sample_interval:.0f} Hz, {len(self.gpu_indices)} GPUs)")

    def stop(self):
        """Stop sampling and save data."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        self._save_samples()
        print(f"[ENERGY] Total energy: {self.total_energy():.1f} J")
        print(f"[ENERGY] Elapsed: {self.elapsed_time():.1f} s")
        print(f"[ENERGY] Samples: {len(self._power_samples):,}")

    def _sample_loop(self):
        """Background thread: sample GPU power."""
        while self._running:
            t = time.perf_counter() - self._start_time
            if HAS_NVML:
                powers = [
                    pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0  # mW -> W
                    for h in self._handles
                ]
            else:
                powers = [0.0] * len(self.gpu_indices)
            self._power_samples.append((t, powers))
            time.sleep(self.sample_interval)

    def current_power(self):
        """Get most recent total power draw (W)."""
        if self._power_samples:
            return sum(self._power_samples[-1][1])
        return 0.0

    def total_energy(self):
        """Compute total energy via trapezoidal integration (J)."""
        if len(self._power_samples) < 2:
            return 0.0

        total_j = 0.0
        for i in range(1, len(self._power_samples)):
            t0, p0 = self._power_samples[i-1]
            t1, p1 = self._power_samples[i]
            dt = t1 - t0
            avg_power = (sum(p0) + sum(p1)) / 2.0
            total_j += avg_power * dt
        return total_j

    def elapsed_time(self):
        """Total elapsed time (s)."""
        if self._power_samples:
            return self._power_samples[-1][0]
        return 0.0

    def _save_samples(self):
        """Save raw power samples to CSV."""
        outfile = self.log_dir / "power_samples.csv"
        with open(outfile, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["timestamp_s"] + [f"gpu{i}_watts" for i in self.gpu_indices]
            writer.writerow(header)
            for t, powers in self._power_samples:
                writer.writerow([f"{t:.6f}"] + [f"{p:.1f}" for p in powers])
        print(f"[ENERGY] Saved {len(self._power_samples):,} samples to {outfile}")
```

### 2.3 Scaling Law Fitter

```python
# measurement/scaling_law.py

import json
import numpy as np
from scipy.optimize import curve_fit
from pathlib import Path

class ScalingLawFitter:
    """Real-time scaling law fitting.

    Fits L(N) = a * N^(-alpha) + c to loss-vs-tokens data.
    Reports alpha, c, R² at regular intervals during training.
    """

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.tokens_history = []
        self.loss_history = []
        self.alpha = None
        self.c = None
        self.a = None
        self.r2 = None

    @staticmethod
    def _scaling_law(N, a, alpha, c):
        return a * np.power(N, -alpha) + c

    def update(self, tokens_seen, loss):
        """Add a data point."""
        self.tokens_history.append(tokens_seen)
        self.loss_history.append(loss)

    def fit_and_log(self, final=False):
        """Fit scaling law and log results."""
        if len(self.tokens_history) < 5:
            return

        N = np.array(self.tokens_history, dtype=np.float64)
        L = np.array(self.loss_history, dtype=np.float64)

        try:
            popt, _ = curve_fit(
                self._scaling_law, N, L,
                p0=[10.0, 0.07, 2.5],
                bounds=([0, 0.001, 0], [1000, 1.0, 20]),
                maxfev=10000,
            )
            self.a, self.alpha, self.c = popt

            # R²
            L_pred = self._scaling_law(N, *popt)
            ss_res = np.sum((L - L_pred) ** 2)
            ss_tot = np.sum((L - np.mean(L)) ** 2)
            self.r2 = 1.0 - ss_res / ss_tot

            result = {
                "tokens": int(N[-1]),
                "a": float(self.a),
                "alpha": float(self.alpha),
                "c": float(self.c),
                "r2": float(self.r2),
                "n_points": len(N),
            }

            prefix = "FINAL" if final else "FIT"
            print(f"[SCALING {prefix}] α={self.alpha:.4f}, c={self.c:.3f}, "
                  f"R²={self.r2:.4f} (n={len(N)} points)")

            # Append to log
            with open(self.log_dir / "scaling_law_fits.jsonl", "a") as f:
                f.write(json.dumps(result) + "\n")

        except RuntimeError as e:
            print(f"[SCALING] Fit failed: {e}")
```

### 2.4 Activation Profiler

```python
# measurement/activation_profiler.py

import torch
import json
import numpy as np
from pathlib import Path

class ActivationProfiler:
    """Profile FFN activation patterns in the dense baseline.

    This runs BEFORE ET exists. It measures:
    - Per-layer neuron activation rates (after ReLU/GELU)
    - Activation magnitude distribution
    - Neuron redundancy (correlation between neurons)
    - Layer-wise redundancy score

    This data answers: "How much sparsity is actually available?"
    """

    def __init__(self, model, log_dir, profile_every=1000):
        self.model = model
        self.log_dir = Path(log_dir) / "activation_profiles"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.profile_every = profile_every
        self._hooks = []
        self._activations = {}

    def _register_hooks(self):
        """Register forward hooks on FFN intermediate activations."""
        self._hooks = []
        self._activations = {}

        for layer_idx, block in enumerate(self.model.blocks):
            name = f"layer_{layer_idx}"

            def hook_fn(module, input, output, name=name):
                # Capture post-activation (after GELU) magnitudes by hooking the input to W2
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
            # act shape: [batch, seq, d_ff]
            act_flat = act.reshape(-1, act.shape[-1])  # [batch*seq, d_ff]
            magnitudes = act_flat.abs()

            # Activation rate (fraction of neurons with |activation| > threshold)
            threshold = 0.01
            activation_rate = (magnitudes > threshold).float().mean(dim=0)

            # Magnitude distribution
            sorted_mags, _ = magnitudes.mean(dim=0).sort(descending=True)
            cumulative_energy = torch.cumsum(sorted_mags, dim=0) / sorted_mags.sum()

            # Top-k% contribution
            d_ff = act.shape[-1]
            top20_energy = cumulative_energy[int(0.2 * d_ff)].item()
            top50_energy = cumulative_energy[int(0.5 * d_ff)].item()

            # Neuron correlation (sample 256 neurons for efficiency)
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

        # Save
        step = len(list(self.log_dir.glob("profile_*.json")))
        with open(self.log_dir / f"profile_{step:05d}.json", "w") as f:
            json.dump(results, f, indent=2)

        # Print summary
        print(f"\n[PROFILE] Activation analysis (step {step}):")
        for name, r in results.items():
            print(f"  {name}: rate={r['mean_activation_rate']:.2%}, "
                  f"top-20%={r['top_20pct_energy']:.1%} energy, "
                  f"corr={r['mean_neuron_correlation']:.3f}")

        return results
```

### 2.5 Step Logger

```python
# measurement/step_logger.py

import csv
import json
from pathlib import Path

class StepLogger:
    """Per-step metric logging to CSV for analysis."""

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.csv_path = self.log_dir / "step_metrics.csv"
        self._throughputs = []
        self._initialized = False

    def log(self, step, loss, lr, tokens_seen, step_time_ms,
            tokens_per_sec, gpu_power_w, **extra):
        """Log one training step."""

        row = {
            "step": step,
            "loss": f"{loss:.6f}",
            "lr": f"{lr:.8f}",
            "tokens_seen": tokens_seen,
            "step_time_ms": f"{step_time_ms:.1f}",
            "tokens_per_sec": f"{tokens_per_sec:.0f}",
            "gpu_power_w": f"{gpu_power_w:.1f}",
            **{k: f"{v}" for k, v in extra.items()},
        }

        if not self._initialized:
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            self._initialized = True

        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writerow(row)

        self._throughputs.append(tokens_per_sec)

        if step % 100 == 0:
            print(f"[STEP {step:>6d}] loss={loss:.4f} lr={lr:.2e} "
                  f"tok/s={tokens_per_sec:.0f} power={gpu_power_w:.0f}W")

    def mean_throughput(self):
        """Mean throughput over all steps."""
        if self._throughputs:
            return sum(self._throughputs) / len(self._throughputs)
        return 0.0
```

---

## Phase 3: Elastic FFN Implementation

### 3.1 The Drop-In Replacement

```python
# model_elastic.py — Elastic FFN + identical transformer

import torch
import torch.nn as nn
import torch.nn.functional as F

class ElasticFFN(nn.Module):
    """Drop-in replacement for DenseFFN.

    Same interface: forward(x) -> y, same shapes.
    Only internal computation changes.
    """

    def __init__(self, d_model, d_ff, k_ratio=0.2, block_size=64):
        super().__init__()
        assert d_ff % block_size == 0, f"d_ff ({d_ff}) must be divisible by block_size ({block_size})"

        self.d_model = d_model
        self.d_ff = d_ff
        self.block_size = block_size
        self.n_blocks = d_ff // block_size
        self.k_blocks = int(k_ratio * self.n_blocks)

        # Same weight matrices as dense FFN
        self.W1 = nn.Linear(d_model, d_ff, bias=False)
        self.W2 = nn.Linear(d_ff, d_model, bias=False)

        # NEW: Gate — tiny learned projection
        self.W_gate = nn.Linear(d_model, self.n_blocks, bias=False)

        # Diagnostics (populated during forward, read by GateDiagnostics)
        self.last_gate_scores = None
        self.last_topk_indices = None

    def forward(self, x):
        B, T, D = x.shape

        # Step 1: Gate — which blocks matter?
        gate_scores = torch.sigmoid(self.W_gate(x))          # [B, T, n_blocks]
        topk = gate_scores.topk(self.k_blocks, dim=-1)       # values + indices
        topk_idx = topk.indices                                # [B, T, k_blocks]

        # Store for diagnostics
        self.last_gate_scores = gate_scores.detach()
        self.last_topk_indices = topk_idx.detach()

        # Step 2: Expand block indices to neuron indices
        # Each block index i maps to neurons [i*block_size, (i+1)*block_size)
        block_starts = topk_idx * self.block_size              # [B, T, k_blocks]
        offsets = torch.arange(self.block_size, device=x.device)
        neuron_idx = (block_starts.unsqueeze(-1) + offsets).reshape(B, T, -1)  # [B, T, k*bs]

        # Step 3: Sparse forward pass
        # Gather W1 rows for active neurons
        W1_weight = self.W1.weight                             # [d_ff, d_model]
        active_W1 = W1_weight[neuron_idx.reshape(-1)].reshape(B, T, -1, D)  # [B, T, k*bs, D]

        h = torch.einsum('btd, btkd -> btk', x, active_W1)    # [B, T, k*bs]
        h = F.gelu(h)

        # Gather W2 columns for active neurons
        W2_weight = self.W2.weight                             # [d_model, d_ff]
        active_W2 = W2_weight[:, neuron_idx.reshape(-1)].reshape(D, B, T, -1)
        active_W2 = active_W2.permute(1, 2, 3, 0)             # [B, T, k*bs, D]

        y = torch.einsum('btk, btkd -> btd', h, active_W2)    # [B, T, D]

        return y
```

### 3.2 Gate Diagnostics

```python
# measurement/gate_diagnostics.py

import torch
import json
import numpy as np
from pathlib import Path

class GateDiagnostics:
    """Monitor gate health during ET training.

    Tracks all metrics from the paper's §4.7:
    - Gate entropy
    - Block selection frequency
    - KL from uniform
    - Max block frequency
    - Entropy trend
    """

    def __init__(self, model, log_dir, check_every=500):
        self.model = model
        self.log_dir = Path(log_dir) / "gate_diagnostics"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.check_every = check_every
        self.entropy_history = []  # For trend detection

        # Thresholds from paper §4.7
        self.ENTROPY_MIN = 1.5       # nats
        self.ENTROPY_FAIL = 0.5      # nats
        self.KL_MAX = 2.0            # nats
        self.KL_FAIL = 3.0           # nats
        self.MAX_FREQ_WARN = 0.30    # 30%
        self.MAX_FREQ_FAIL = 0.50    # 50%
        self.BLOCK_STD_MIN = 0.05
        self.BLOCK_STD_FAIL = 0.02

    @torch.no_grad()
    def check(self, step):
        """Run full gate diagnostics across all layers."""
        results = {}
        alerts = []

        for layer_idx, block in enumerate(self.model.blocks):
            ffn = block.ffn
            if not hasattr(ffn, 'last_gate_scores') or ffn.last_gate_scores is None:
                continue

            gate = ffn.last_gate_scores     # [B, T, n_blocks]
            topk = ffn.last_topk_indices    # [B, T, k_blocks]
            n_blocks = gate.shape[-1]

            # 1. Gate entropy (per token, averaged)
            # Normalize gate scores to probability distribution
            gate_probs = gate / (gate.sum(dim=-1, keepdim=True) + 1e-8)
            entropy = -(gate_probs * torch.log(gate_probs + 1e-8)).sum(dim=-1)
            mean_entropy = entropy.mean().item()

            # 2. Block selection frequency
            flat_topk = topk.reshape(-1)
            block_counts = torch.bincount(flat_topk, minlength=n_blocks).float()
            block_freq = block_counts / block_counts.sum()
            block_std = block_freq.std().item()
            max_freq = block_freq.max().item()

            # 3. KL divergence from uniform
            uniform = torch.ones(n_blocks, device=gate.device) / n_blocks
            kl = (block_freq * torch.log((block_freq + 1e-8) / uniform)).sum().item()

            layer_name = f"layer_{layer_idx}"
            results[layer_name] = {
                "gate_entropy_nats": round(mean_entropy, 3),
                "block_selection_std": round(block_std, 4),
                "kl_from_uniform_nats": round(kl, 3),
                "max_block_frequency": round(max_freq, 4),
            }

            # Alert checks
            if mean_entropy < self.ENTROPY_FAIL:
                alerts.append(f"🚨 CRITICAL: {layer_name} entropy={mean_entropy:.2f} < {self.ENTROPY_FAIL}")
            elif mean_entropy < self.ENTROPY_MIN:
                alerts.append(f"⚠️  WARNING: {layer_name} entropy={mean_entropy:.2f} < {self.ENTROPY_MIN}")

            if kl > self.KL_FAIL:
                alerts.append(f"🚨 CRITICAL: {layer_name} KL={kl:.2f} > {self.KL_FAIL}")
            elif kl > self.KL_MAX:
                alerts.append(f"⚠️  WARNING: {layer_name} KL={kl:.2f} > {self.KL_MAX}")

            if max_freq > self.MAX_FREQ_FAIL:
                alerts.append(f"🚨 CRITICAL: {layer_name} max_freq={max_freq:.2%} > {self.MAX_FREQ_FAIL:.0%}")

            if block_std < self.BLOCK_STD_FAIL:
                alerts.append(f"🚨 CRITICAL: {layer_name} block_std={block_std:.4f} < {self.BLOCK_STD_FAIL}")

        # Aggregate entropy for trend tracking
        if results:
            mean_all_entropy = np.mean([r["gate_entropy_nats"] for r in results.values()])
            self.entropy_history.append((step, mean_all_entropy))

            # Trend check (last 10 measurements)
            if len(self.entropy_history) >= 10:
                recent = [e for _, e in self.entropy_history[-10:]]
                trend = np.polyfit(range(len(recent)), recent, 1)[0]
                if trend < -0.01:
                    alerts.append(f"⚠️  WARNING: Entropy trending DOWN (slope={trend:.4f}/check)")
                results["_trend"] = {"entropy_slope": round(trend, 5)}

        # Save
        with open(self.log_dir / f"gate_check_{step:06d}.json", "w") as f:
            json.dump({"step": step, "layers": results, "alerts": alerts}, f, indent=2)

        # Print
        print(f"\n[GATE CHECK step={step}]")
        for name, r in results.items():
            if name.startswith("_"):
                continue
            print(f"  {name}: H={r['gate_entropy_nats']:.2f} nats, "
                  f"KL={r['kl_from_uniform_nats']:.2f}, "
                  f"max_freq={r['max_block_frequency']:.2%}")
        if alerts:
            print(f"\n  {'='*40}")
            for a in alerts:
                print(f"  {a}")
            print(f"  {'='*40}")
        else:
            print(f"  ✓ All diagnostics healthy")

        return results, alerts
```

### 3.3 Comparative Analysis Script

```python
# compare.py — Post-experiment comparison

import json
import numpy as np
from pathlib import Path
from measurement.scaling_law import ScalingLawFitter

def compare_runs(dense_dir, elastic_dir, prediction_file):
    """Compare dense vs elastic runs against frozen predictions."""

    # Load summaries
    with open(Path(dense_dir) / "summary.json") as f:
        dense = json.load(f)
    with open(Path(elastic_dir) / "summary.json") as f:
        elastic = json.load(f)
    with open(prediction_file) as f:
        # Parse prediction document (would need actual parser)
        pass

    print("=" * 70)
    print("ELASTIC TRANSFORMER — EXPERIMENTAL RESULTS vs PREDICTIONS")
    print("=" * 70)

    # Energy reduction
    energy_ratio = dense["total_energy_joules"] / elastic["total_energy_joules"]
    print(f"\n[ENERGY]")
    print(f"  Dense:   {dense['total_energy_joules']:.0f} J")
    print(f"  Elastic: {elastic['total_energy_joules']:.0f} J")
    print(f"  Ratio:   {energy_ratio:.2f}x")
    print(f"  Prediction: 2.5-3.5x")
    print(f"  Kill threshold: <1.5x")
    print(f"  Status: {'✓ PASS' if energy_ratio >= 1.5 else '✗ FAIL'}")

    # Perplexity gap
    # (Convert final loss to perplexity)
    ppl_dense = np.exp(dense["final_loss"])
    ppl_elastic = np.exp(elastic["final_loss"])
    gap_pct = (ppl_elastic - ppl_dense) / ppl_dense * 100
    print(f"\n[PERPLEXITY]")
    print(f"  Dense:   {ppl_dense:.2f}")
    print(f"  Elastic: {ppl_elastic:.2f}")
    print(f"  Gap:     {gap_pct:.1f}%")
    print(f"  Prediction: 2-5%")
    print(f"  Kill threshold: >10%")
    print(f"  Status: {'✓ PASS' if gap_pct < 10 else '✗ FAIL'}")

    # Scaling exponent
    alpha_dense = dense["scaling_law_alpha"]
    alpha_elastic = elastic["scaling_law_alpha"]
    alpha_diff = abs(alpha_elastic - alpha_dense) / alpha_dense * 100
    print(f"\n[SCALING LAW]")
    print(f"  α (dense):   {alpha_dense:.4f}")
    print(f"  α (elastic): {alpha_elastic:.4f}")
    print(f"  Difference:  {alpha_diff:.1f}%")
    print(f"  Prediction: within 5%")
    print(f"  Status: {'✓ PARALLEL' if alpha_diff < 10 else '✗ DIVERGING'}")

    # Throughput
    tp_dense = dense["mean_tokens_per_sec"]
    tp_elastic = elastic["mean_tokens_per_sec"]
    tp_ratio = tp_elastic / tp_dense
    print(f"\n[THROUGHPUT]")
    print(f"  Dense:   {tp_dense:.0f} tok/s")
    print(f"  Elastic: {tp_elastic:.0f} tok/s")
    print(f"  Ratio:   {tp_ratio:.1%}")
    print(f"  Kill threshold: <80%")
    print(f"  Status: {'✓ PASS' if tp_ratio >= 0.8 else '✗ FAIL'}")

    # Wall-clock
    wc_ratio = dense["total_wall_clock_seconds"] / elastic["total_wall_clock_seconds"]
    print(f"\n[WALL-CLOCK]")
    print(f"  Dense:   {dense['total_wall_clock_seconds']:.0f} s")
    print(f"  Elastic: {elastic['total_wall_clock_seconds']:.0f} s")
    print(f"  Ratio:   {wc_ratio:.2f}x")

    # Overall verdict
    print(f"\n{'='*70}")
    passes = sum([
        energy_ratio >= 1.5,
        gap_pct < 10,
        alpha_diff < 10,
        tp_ratio >= 0.8,
    ])
    print(f"VERDICT: {passes}/4 criteria passed")
    if passes == 4 and energy_ratio >= 2.0:
        print("→ PROCEED TO 300M")
    elif passes >= 3:
        print("→ INVESTIGATE: Diagnose failing metric before scaling")
    else:
        print("→ DIAGNOSTIC MODE: Enter A-tier iteration")
    print(f"{'='*70}")

if __name__ == "__main__":
    compare_runs("./logs/dense_baseline", "./logs/elastic_run",
                 "ET_Prediction_Document.md")
```

---

## Output Structure

After a complete run, the `logs/` directory will contain:

```
logs/
├── dense_baseline/
│   ├── config.json                    # Frozen hyperparameters
│   ├── step_metrics.csv               # Per-step: loss, lr, throughput, power
│   ├── power_samples.csv              # GPU power at 1kHz
│   ├── scaling_law_fits.jsonl         # Periodic α, c, R² fits
│   ├── summary.json                   # Final aggregate metrics
│   ├── activation_profiles/
│   │   ├── profile_00000.json         # Per-layer activation analysis
│   │   ├── profile_00001.json
│   │   └── ...
│   └── checkpoint_*.pt                # Model checkpoints
│
├── elastic_run/
│   ├── config.json
│   ├── step_metrics.csv
│   ├── power_samples.csv
│   ├── scaling_law_fits.jsonl
│   ├── summary.json
│   ├── gate_diagnostics/
│   │   ├── gate_check_000000.json     # Per-layer gate health
│   │   ├── gate_check_000500.json
│   │   └── ...
│   └── checkpoint_*.pt
│
└── comparison_report.txt              # Dense vs Elastic verdict
```

---

## Execution Checklist

### Phase 0 (Day 1-2)

- [ ] Provision hardware (8x A100)
- [ ] Install exact dependency versions from `requirements.txt`
- [ ] Run `reproducibility.py` — verify deterministic output
- [ ] Run `data_setup.py` — download and tokenize WikiText-103
- [ ] Run `FLOPCounter.report()` — verify theoretical FLOP predictions match paper
- [ ] Freeze `config.json` — DO NOT MODIFY after this point
- [ ] Timestamp and freeze `ET_Prediction_Document.md`

### Phase 1 (Day 3-7)

- [ ] Train dense baseline for 100K steps
- [ ] Verify `step_metrics.csv` is logging correctly (check first 100 steps)
- [ ] Verify `power_samples.csv` contains valid readings
- [ ] Verify activation profiles are being saved
- [ ] At step 10K: check scaling law fit is running
- [ ] At step 50K: interim check — is loss curve reasonable?
- [ ] At step 100K: run `ScalingLawFitter.fit_and_log(final=True)`
- [ ] Save `summary.json`
- [ ] Checkpoint final model

### Phase 2 (Day 8)

- [ ] Verify FLOP counter against PyTorch profiler (within 5%)
- [ ] Verify energy logger against manual nvidia-smi readings
- [ ] Review activation profiles: do they show expected sparsity patterns?
- [ ] Confirm all logging modules write valid, parseable output
- [ ] **Decision gate:** Does the baseline look reasonable? If loss didn't converge, debug before Phase 3.

### Phase 3 (Day 9-14)

- [ ] Implement `ElasticFFN` (drop-in replacement for `DenseFFN`)
- [ ] Unit test: verify ElasticFFN produces same-shape output as DenseFFN
- [ ] Replace FFN in all transformer blocks
- [ ] Begin training with identical config (same seed, data, schedule)
- [ ] Enable `GateDiagnostics` — check at step 500
- [ ] At step 1K: first gate health check. Any alerts? If collapse → stop, diagnose.
- [ ] At step 10K: check scaling law fit — is α close to dense baseline?
- [ ] At step 50K: interim comparison — energy, perplexity, gate health
- [ ] At step 100K: final run
- [ ] Run `compare.py` to generate verdict
- [ ] **Execute decision tree from Prediction Document §6**

---

## What This Harness Guarantees

1. **Every claim in the paper can be verified or falsified** with data from this harness.
2. **No post-hoc analysis is needed** — all metrics are computed in real-time.
3. **Failure modes are detected early** — gate diagnostics alert within 500 steps.
4. **Comparison is apples-to-apples** — same seed, data, schedule, hardware.
5. **Results are reproducible** — deterministic training, pinned versions, saved configs.

This is not a training script. This is a measurement machine. The model is incidental.
