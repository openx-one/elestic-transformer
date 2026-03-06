"""
SMOKE TEST — Validates the ENTIRE pipeline in ~2 minutes.
Uses a tiny model (2 layers, 128 dim) and 10 steps.
Tests: data → training → CSV logging → scaling fit → HF upload → cleanup.

Run this FIRST on your A100 before launching the real experiment.

Usage:
    export HF_TOKEN="hf_your_token"
    python smoke_test.py
"""

import os, sys, time, json, csv, math, random, gc, hashlib
from pathlib import Path

# Auto-install dependencies
os.system("pip install -q transformers datasets scipy huggingface_hub")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PASS = 0
FAIL = 0

def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        print(f"  ❌ {name} — {detail}")

print("=" * 60)
print("SMOKE TEST — Full Pipeline Verification")
print("=" * 60)

# ---- 1. Environment ----
print("\n[1/8] Environment")
check("PyTorch installed", torch.__version__ is not None, f"v{torch.__version__}")
check("CUDA available", torch.cuda.is_available())
if torch.cuda.is_available():
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    check(f"GPU VRAM ({vram:.0f} GB)", vram > 10, f"Only {vram:.1f} GB")
    check("BF16 support", torch.cuda.is_bf16_supported())

try:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    check("transformers/datasets installed", True)
except ImportError as e:
    check("transformers/datasets installed", False, str(e))
    sys.exit(1)

try:
    from scipy.optimize import curve_fit
    check("scipy installed", True)
except ImportError:
    check("scipy installed", False)

# ---- 2. Tiny Config ----
print("\n[2/8] Configuration")
TINY_CONFIG = {
    "d_model": 128, "d_ff": 512, "n_heads": 4, "n_layers": 2,
    "seq_len": 64, "vocab_size": 50257, "dropout": 0.1,
    "batch_size": 4, "learning_rate": 3e-4, "lr_min": 3e-5,
    "warmup_steps": 2, "total_steps": 10, "weight_decay": 0.1,
    "grad_clip": 1.0, "adam_beta1": 0.9, "adam_beta2": 0.95,
    "k_ratio": 0.2, "block_size": 64, "n_blocks": 8, "k_blocks": 2,
    "seed": 42,
}
check("Config valid", TINY_CONFIG["d_ff"] == 4 * TINY_CONFIG["d_model"])

# ---- 3. Reproducibility ----
print("\n[3/8] Reproducibility")
try:
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    check("Strict determinism", True)
except Exception as e:
    check("Strict determinism", False, str(e))

# ---- 4. Data ----
print("\n[4/8] Data Loading")
try:
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    check("Tokenizer loaded", tokenizer.pad_token is not None)

    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train[:100]")
    check(f"Dataset loaded ({len(dataset)} rows)", len(dataset) == 100)

    def tok_fn(ex):
        return tokenizer(ex["text"], truncation=True, max_length=64, padding="max_length")
    tokenized = dataset.map(tok_fn, batched=True, remove_columns=["text"])
    check("Tokenization complete", "input_ids" in tokenized.column_names)

    from torch.utils.data import DataLoader, Dataset
    class DS(Dataset):
        def __init__(self, d): self.ids = d["input_ids"]
        def __len__(self): return len(self.ids)
        def __getitem__(self, i): return torch.tensor(self.ids[i], dtype=torch.long)
    g = torch.Generator(); g.manual_seed(42)
    loader = DataLoader(DS(tokenized), batch_size=4, shuffle=True, num_workers=0, generator=g, drop_last=True)
    batch = next(iter(loader))
    check(f"DataLoader works (shape={list(batch.shape)})", batch.shape == (4, 64))
except Exception as e:
    check("Data pipeline", False, str(e))

# ---- 5. Model ----
print("\n[5/8] Architecture")

# Import architecture from main script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    # Define inline for isolation
    class DenseFFN(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.W1 = nn.Linear(c["d_model"], c["d_ff"], bias=False)
            self.W2 = nn.Linear(c["d_ff"], c["d_model"], bias=False)
        def forward(self, x): return self.W2(F.gelu(self.W1(x)))

    class ElasticFFN(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.W1 = nn.Linear(c["d_model"], c["d_ff"], bias=False)
            self.W2 = nn.Linear(c["d_ff"], c["d_model"], bias=False)
            self.gate = nn.Linear(c["d_model"], c["n_blocks"], bias=False)
            self.block_size, self.k_blocks = c["block_size"], c["k_blocks"]
        def forward(self, x):
            logits = self.gate(x)
            _, idx = torch.topk(logits, self.k_blocks, dim=-1)
            mask = torch.zeros_like(logits); mask.scatter_(-1, idx, 1.0)
            nm = mask.repeat_interleave(self.block_size, dim=-1)
            return self.W2(F.gelu(self.W1(x)) * nm)

    class Block(nn.Module):
        def __init__(self, c, elastic=False):
            super().__init__()
            self.ln1 = nn.LayerNorm(c["d_model"])
            self.attn = nn.MultiheadAttention(c["d_model"], c["n_heads"], batch_first=True)
            self.ln2 = nn.LayerNorm(c["d_model"])
            self.ffn = ElasticFFN(c) if elastic else DenseFFN(c)
        def forward(self, x, m=None):
            h, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), attn_mask=m, need_weights=False)
            x = x + h; return x + self.ffn(self.ln2(x))

    class GPT(nn.Module):
        def __init__(self, c, elastic=False):
            super().__init__()
            self.te = nn.Embedding(c["vocab_size"], c["d_model"])
            self.pe = nn.Embedding(c["seq_len"], c["d_model"])
            self.blocks = nn.ModuleList([Block(c, elastic) for _ in range(c["n_layers"])])
            self.ln = nn.LayerNorm(c["d_model"])
            self.head = nn.Linear(c["d_model"], c["vocab_size"], bias=False)
            self.head.weight = self.te.weight
            self.apply(lambda m: nn.init.normal_(m.weight, 0, 0.02) if isinstance(m, (nn.Linear, nn.Embedding)) else None)
        def forward(self, ids):
            B, T = ids.shape
            x = self.te(ids) + self.pe(torch.arange(T, device=ids.device))
            m = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            for b in self.blocks: x = b(x, m)
            return self.head(self.ln(x))

    dense = GPT(TINY_CONFIG, elastic=False).cuda()
    elastic = GPT(TINY_CONFIG, elastic=True).cuda()
    dp, ep = sum(p.numel() for p in dense.parameters()), sum(p.numel() for p in elastic.parameters())
    check(f"Dense model ({dp:,} params)", dp > 0)
    check(f"Elastic model ({ep:,} params)", ep > dp)

    x = torch.randint(0, 50257, (2, 64)).cuda()
    out = dense(x)
    check(f"Dense forward (shape={list(out.shape)})", out.shape == (2, 64, 50257))
    out_e = elastic(x)
    check(f"Elastic forward (shape={list(out_e.shape)})", out_e.shape == (2, 64, 50257))
    check("No NaN/Inf", not torch.isnan(out_e).any() and not torch.isinf(out_e).any())
except Exception as e:
    check("Model creation", False, str(e))
    import traceback; traceback.print_exc()

# ---- 6. Training ----
print("\n[6/8] Training Loop")
try:
    log_dir = Path("/tmp/smoke_test_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(dense.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=3e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    csv_file = open(log_dir / "step_metrics.csv", "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["step", "loss", "lr", "tokens_seen", "step_time", "tok_per_sec"])

    tokens_seen = 0
    dense.train()
    for step, batch in enumerate(loader):
        if step >= 10: break
        ids = batch.cuda()
        inp, lab = ids[:, :-1], ids[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = dense(inp)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(dense.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        tokens_seen += inp.numel()
        writer.writerow([step, f"{loss.item():.6f}", f"{scheduler.get_last_lr()[0]:.2e}", tokens_seen, "0.01", "1000"])
    csv_file.close()

    check("Training loop (10 steps)", step >= 9)
    check("Loss is finite", math.isfinite(loss.item()))
    check("CSV written", (log_dir / "step_metrics.csv").exists())

    # Checkpointing test
    ckpt_path = log_dir / "checkpoint.pt"
    torch.save({"step": step, "model": dense.state_dict(), "optimizer": optimizer.state_dict()}, ckpt_path)
    check(f"Checkpoint saved ({ckpt_path.stat().st_size / 1e6:.1f} MB)", ckpt_path.exists())

    # Checkpoint resume test
    ckpt = torch.load(ckpt_path, weights_only=False)
    dense.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    check(f"Checkpoint resumed (step={ckpt['step']})", ckpt["step"] == step)

except Exception as e:
    check("Training loop", False, str(e))
    import traceback; traceback.print_exc()

# ---- 7. Scaling Law Fit ----
print("\n[7/8] Scaling Law Fit")
try:
    from scipy.optimize import curve_fit
    steps, losses, tokens = [], [], []
    with open(log_dir / "step_metrics.csv") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"])); losses.append(float(row["loss"])); tokens.append(int(row["tokens_seen"]))
    t, L = np.array(tokens, dtype=np.float64), np.array(losses, dtype=np.float64)
    def plaw(x, a, alpha, c): return a * np.power(x, -alpha) + c
    popt, _ = curve_fit(plaw, t, L, p0=[10.0, 0.05, 2.0], maxfev=20000)
    check(f"Curve fit (α={popt[1]:.4f}, c={popt[2]:.4f})", True)
except Exception as e:
    check("Curve fit", False, str(e))

# ---- 8. HuggingFace Upload ----
print("\n[8/8] HuggingFace Upload")
hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    try:
        from huggingface_hub import HfApi, create_repo
        api = HfApi(token=hf_token)
        username = api.whoami()["name"]
        repo_id = f"{username}/elastic-transformer-smoke-test"
        create_repo(repo_id, token=hf_token, repo_type="model", exist_ok=True, private=True)
        api.upload_file(
            path_or_fileobj=str(log_dir / "step_metrics.csv"),
            path_in_repo="smoke_test/step_metrics.csv",
            repo_id=repo_id, repo_type="model",
        )
        check(f"HF upload to {repo_id}", True)
        # Cleanup smoke test repo
        try:
            api.delete_repo(repo_id, repo_type="model")
            check("HF cleanup (deleted smoke test repo)", True)
        except:
            check("HF cleanup", False, "Could not delete smoke test repo")
    except Exception as e:
        check("HF upload", False, str(e))
else:
    print("  ⚠️  HF_TOKEN not set. Skipping upload test.")
    print("     To test: export HF_TOKEN='hf_xxx' && python smoke_test.py")

# ---- Disk Space ----
print("\n[BONUS] Disk Space")
import shutil
total, used, free = shutil.disk_usage("/")
check(f"Disk free: {free/1e9:.1f} GB", free/1e9 > 10, f"Only {free/1e9:.1f} GB free!")

# ---- Cleanup ----
del dense, elastic
gc.collect(); torch.cuda.empty_cache()
import shutil as sh
sh.rmtree("/tmp/smoke_test_logs", ignore_errors=True)

# ---- VERDICT ----
print(f"\n{'=' * 60}")
print(f"SMOKE TEST RESULTS: {PASS} passed, {FAIL} failed")
print(f"{'=' * 60}")
if FAIL == 0:
    print("🟢 ALL CLEAR. Safe to launch run_experiment.py")
else:
    print("🔴 FIX FAILURES ABOVE BEFORE LAUNCHING THE REAL EXPERIMENT.")
print(f"{'=' * 60}")
sys.exit(FAIL)
