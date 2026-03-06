"""
Elastic Transformer: Phase 1 — Dense + Elastic Baseline (~304M)
================================================================
Fully autonomous fire-and-forget script for RunPod A40 (48GB VRAM).
Runs Dense → Elastic → α comparison → uploads to HuggingFace Hub.

Hardware: 1× A40, 48GB VRAM, 50GB RAM, 60GB disk, $0.40/hr

Usage:
    export HF_TOKEN="hf_your_token_here"
    nohup python run_experiment.py > experiment_log.txt 2>&1 &
"""

import os, math, time, random, hashlib, json, gc, csv, sys, shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

print("=" * 60)
print("ELASTIC TRANSFORMER — AUTONOMOUS EXPERIMENT")
print("=" * 60)
print(f"PyTorch {torch.__version__}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"BF16: {torch.cuda.is_bf16_supported()}")
else:
    print("WARNING: No GPU detected!")

# ============================================================
# 1. CONFIGURATION (~304M params)
# ============================================================
MODEL_CONFIG = {
    "d_model": 1024,
    "d_ff": 4096,
    "n_heads": 16,
    "n_layers": 20,
    "seq_len": 1024,
    "vocab_size": 50257,
    "dropout": 0.1,
    "batch_size": 16,       # Conservative for A40 48GB VRAM
    "learning_rate": 3e-4,
    "lr_min": 3e-5,
    "warmup_steps": 1000,
    "total_steps": 25000,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "k_ratio": 0.2,
    "block_size": 64,
    "n_blocks": 64,
    "k_blocks": 13,
    "seed": 42,
}

tokens_per_step = MODEL_CONFIG["batch_size"] * MODEL_CONFIG["seq_len"]
total_tokens = tokens_per_step * MODEL_CONFIG["total_steps"]
print(f"\nTokens/step: {tokens_per_step:,}")
print(f"Total tokens: {total_tokens:,} ({total_tokens/1e9:.2f}B)")

# ============================================================
# 2. STRICT REPRODUCIBILITY
# ============================================================
def lock_reproducibility(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    print(f"[REPRO] STRICT determinism locked. Seed={seed}")

def clear_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    print(f"[GPU] Flushed. Allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# ============================================================
# 3. DATA
# ============================================================
def prepare_data(subset_size=None):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    split = "train" if subset_size is None else f"train[:{subset_size}]"
    print(f"[DATA] Loading wikitext-103 (split='{split}')...")
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)
    def tokenize(examples):
        return tokenizer(examples["text"], truncation=True, max_length=MODEL_CONFIG["seq_len"], padding="max_length")
    print("[DATA] Tokenizing...")
    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"], num_proc=4)
    print(f"[DATA] Ready. {len(tokenized):,} sequences.")
    return {"train": tokenized}, tokenizer

def get_dataloader(tokenized_dataset, split="train", batch_size=32, seed=42):
    from torch.utils.data import DataLoader, Dataset
    class TokenDS(Dataset):
        def __init__(self, ds): self.ids = ds["input_ids"]
        def __len__(self): return len(self.ids)
        def __getitem__(self, i): return torch.tensor(self.ids[i], dtype=torch.long)
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(TokenDS(tokenized_dataset[split]), batch_size=batch_size, shuffle=(split=="train"),
                      num_workers=4, pin_memory=True, generator=g, drop_last=True)

# ============================================================
# 4. ARCHITECTURE
# ============================================================
class DenseFFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.W1 = nn.Linear(config["d_model"], config["d_ff"], bias=False)
        self.W2 = nn.Linear(config["d_ff"], config["d_model"], bias=False)
    def forward(self, x): return self.W2(F.gelu(self.W1(x)))

class ElasticFFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.d_model, self.d_ff = config["d_model"], config["d_ff"]
        self.block_size, self.n_blocks, self.k_blocks = config["block_size"], config["n_blocks"], config["k_blocks"]
        self.W1 = nn.Linear(self.d_model, self.d_ff, bias=False)
        self.W2 = nn.Linear(self.d_ff, self.d_model, bias=False)
        self.gate = nn.Linear(self.d_model, self.n_blocks, bias=False)
    def forward(self, x):
        logits = self.gate(x)
        _, idx = torch.topk(logits, self.k_blocks, dim=-1)
        mask = torch.zeros_like(logits)
        mask.scatter_(-1, idx, 1.0)
        neuron_mask = mask.repeat_interleave(self.block_size, dim=-1)
        return self.W2(F.gelu(self.W1(x)) * neuron_mask)

class TransformerBlock(nn.Module):
    def __init__(self, config, use_elastic=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(config["d_model"])
        self.attn = nn.MultiheadAttention(config["d_model"], config["n_heads"], batch_first=True)
        self.ln2 = nn.LayerNorm(config["d_model"])
        self.ffn = ElasticFFN(config) if use_elastic else DenseFFN(config)
    def forward(self, x, attn_mask=None):
        h = self.ln1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + h
        return x + self.ffn(self.ln2(x))

class GPTModel(nn.Module):
    def __init__(self, config, use_elastic=False):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config["vocab_size"], config["d_model"])
        self.pos_emb = nn.Embedding(config["seq_len"], config["d_model"])
        self.blocks = nn.ModuleList([TransformerBlock(config, use_elastic) for _ in range(config["n_layers"])])
        self.ln_f = nn.LayerNorm(config["d_model"])
        self.head = nn.Linear(config["d_model"], config["vocab_size"], bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.LayerNorm): nn.init.zeros_(m.bias); nn.init.ones_(m.weight)
    def forward(self, input_ids):
        B, T = input_ids.shape
        x = self.tok_emb(input_ids) + self.pos_emb(torch.arange(T, device=input_ids.device))
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        for block in self.blocks: x = block(x, attn_mask=mask)
        return self.head(self.ln_f(x))

def count_params(m): return sum(p.numel() for p in m.parameters())

# ============================================================
# 5. FLOP COUNTER
# ============================================================
class FLOPCounter:
    def __init__(self, c):
        self.d, self.ff, self.L, self.T, self.V = c["d_model"], c["d_ff"], c["n_layers"], c["seq_len"], c["vocab_size"]
    def dense_ffn(self): return 4 * self.d * self.ff
    def elastic_ffn(self, k=0.2): return 2*self.d*(self.ff//64) + 4*self.d*int(k*self.ff)
    def attn(self): return 8*self.d**2 + 4*self.T*self.d
    def total(self, elastic=False):
        ffn = self.elastic_ffn() if elastic else self.dense_ffn()
        return (self.attn() + ffn) * self.L + 4*self.d*self.V

# ============================================================
# 6. TRAINER
# ============================================================
CHECKPOINT_EVERY = 2500  # Save checkpoint every N steps

def train_model(model, dataloader, config, log_dir, label="dense"):
    device = torch.device("cuda")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  betas=(config["adam_beta1"], config["adam_beta2"]),
                                  weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["total_steps"], eta_min=config["lr_min"])
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # ---- RESUME FROM CHECKPOINT IF EXISTS ----
    ckpt_path = log_path / "checkpoint.pt"
    start_step = 0
    tokens_seen = 0
    if ckpt_path.exists():
        print(f"[RESUME] Found checkpoint at {ckpt_path}")
        ckpt = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"] + 1
        tokens_seen = ckpt["tokens_seen"]
        print(f"[RESUME] Resuming from step {start_step}, {tokens_seen:,} tokens seen")

    # CSV: append if resuming, create if fresh
    csv_mode = "a" if start_step > 0 else "w"
    csv_file = open(log_path / "step_metrics.csv", csv_mode, newline="")
    writer = csv.writer(csv_file)
    if csv_mode == "w":
        writer.writerow(["step", "loss", "lr", "tokens_seen", "step_time", "tok_per_sec"])

    cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    print(f"\n[TRAIN-{label.upper()}] Config hash: {cfg_hash}")
    print(f"[TRAIN-{label.upper()}] Params: {count_params(model):,} | Steps: {start_step}/{config['total_steps']}")

    t_start = time.time()
    model.train()

    for step, batch in enumerate(dataloader):
        if step < start_step: continue  # Skip already-completed steps
        if step >= config["total_steps"]: break
        t0 = time.perf_counter()
        input_ids = batch.to(device)
        inputs, labels = input_ids[:, :-1], input_ids[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        t1 = time.perf_counter()
        step_tokens = inputs.numel()
        tokens_seen += step_tokens
        tok_s = step_tokens / (t1 - t0)
        lr = scheduler.get_last_lr()[0]
        writer.writerow([step, f"{loss.item():.6f}", f"{lr:.2e}", tokens_seen, f"{t1-t0:.4f}", f"{tok_s:.0f}"])

        if step % 500 == 0:
            csv_file.flush()  # Ensure CSV is written to disk
            elapsed = (time.time() - t_start) / 3600
            eta = (elapsed / max(step - start_step, 1)) * (config["total_steps"] - step) if step > start_step else 0
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(f"  Step {step:05d}/{config['total_steps']} | Loss {loss.item():.4f} | LR {lr:.2e} | "
                  f"{tok_s:.0f} tok/s | VRAM {vram:.1f}GB | Elapsed {elapsed:.1f}h | ETA {eta:.1f}h",
                  flush=True)

        # ---- PERIODIC CHECKPOINT ----
        if (step + 1) % CHECKPOINT_EVERY == 0:
            torch.save({
                "step": step, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "tokens_seen": tokens_seen,
            }, ckpt_path)
            csv_file.flush()
            print(f"  [CHECKPOINT] Saved at step {step}", flush=True)
            # Also do intermediate upload every checkpoint
            upload_results()

    csv_file.close()
    total_time = (time.time() - t_start) / 3600

    # Archive final state
    opt_stats = {}
    for name, param in model.named_parameters():
        state = optimizer.state.get(param, {})
        if state:
            opt_stats[name] = {
                "grad_abs": param.grad.abs().mean().item() if param.grad is not None else 0.0,
                "exp_avg": state["exp_avg"].abs().mean().item(),
                "exp_avg_sq": state["exp_avg_sq"].abs().mean().item(),
            }
    with open(log_path / "optimizer_snapshot.json", "w") as f: json.dump(opt_stats, f, indent=2)
    with open(log_path / "config.json", "w") as f: json.dump(config, f, indent=2)
    with open(log_path / "summary.json", "w") as f:
        json.dump({"label": label, "params": count_params(model), "tokens": tokens_seen,
                   "steps": config["total_steps"], "hours": round(total_time, 2),
                   "cfg_hash": cfg_hash}, f, indent=2)

    # Clean up checkpoint after successful completion
    if ckpt_path.exists(): ckpt_path.unlink()
    print(f"\n[TRAIN-{label.upper()}] DONE. {tokens_seen:,} tokens | {total_time:.2f} hours", flush=True)
    return model

# ============================================================
# 7. SCALING LAW FIT
# ============================================================
def fit_scaling_law(csv_path, skip_frac=0.2, label="model"):
    from scipy.optimize import curve_fit
    steps, losses, tokens = [], [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"])); losses.append(float(row["loss"])); tokens.append(int(row["tokens_seen"]))
    skip = int(len(steps) * skip_frac)
    t, L = np.array(tokens[skip:], dtype=np.float64), np.array(losses[skip:], dtype=np.float64)
    def plaw(x, a, alpha, c): return a * np.power(x, -alpha) + c
    try:
        popt, _ = curve_fit(plaw, t, L, p0=[10.0, 0.05, 2.0], maxfev=20000)
        a, alpha, c = popt
        r2 = 1 - np.sum((L - plaw(t, *popt))**2) / np.sum((L - L.mean())**2)
        print(f"\n{'='*55}")
        print(f"SCALING FIT [{label.upper()}]: L(t) = {a:.4f} · t^(-{alpha:.6f}) + {c:.4f}")
        print(f"  α = {alpha:.6f}  |  c = {c:.4f}  |  R² = {r2:.6f}")
        print(f"{'='*55}")
        return {"a": float(a), "alpha": float(alpha), "c": float(c), "r2": float(r2)}
    except Exception as e:
        print(f"Fit failed: {e}")
        return None

# ============================================================
# 8. UPLOAD TO HUGGING FACE HUB
# ============================================================
def upload_results(repo_name="elastic-transformer-results"):
    """Upload all experiment artifacts to HuggingFace Hub."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("\n[UPLOAD] No HF_TOKEN found. Skipping upload.")
        print("[UPLOAD] To enable: export HF_TOKEN='hf_your_token_here'")
        print("[UPLOAD] Results are saved locally in dense_baseline_logs/ and elastic_baseline_logs/")
        return False

    try:
        from huggingface_hub import HfApi, create_repo
        api = HfApi(token=token)
        username = api.whoami()["name"]
        repo_id = f"{username}/{repo_name}"

        # Create repo if it doesn't exist
        try:
            create_repo(repo_id, token=token, repo_type="model", exist_ok=True, private=True)
        except Exception:
            pass

        # Upload all result directories
        files_uploaded = 0
        for folder in ["dense_baseline_logs", "elastic_baseline_logs"]:
            if Path(folder).exists():
                for fpath in Path(folder).glob("*"):
                    if fpath.is_file():
                        api.upload_file(
                            path_or_fileobj=str(fpath),
                            path_in_repo=f"{folder}/{fpath.name}",
                            repo_id=repo_id,
                            repo_type="model",
                        )
                        files_uploaded += 1

        # Upload comparison summary
        if Path("comparison_summary.json").exists():
            api.upload_file(
                path_or_fileobj="comparison_summary.json",
                path_in_repo="comparison_summary.json",
                repo_id=repo_id,
                repo_type="model",
            )
            files_uploaded += 1

        print(f"\n[UPLOAD] SUCCESS! {files_uploaded} files uploaded to:")
        print(f"  https://huggingface.co/{repo_id}")
        return True

    except ImportError:
        print("[UPLOAD] Installing huggingface_hub...")
        os.system("pip install -q huggingface_hub")
        return upload_results(repo_name)
    except Exception as e:
        print(f"[UPLOAD] Failed: {e}")
        return False

# ============================================================
# 9. MAIN — FIRE AND FORGET
# ============================================================
def main():
    experiment_start = time.time()

    # ---- SANITY TESTS ----
    print("\n" + "=" * 50 + "\nSANITY TESTS\n" + "=" * 50)
    lock_reproducibility(42)
    dense = GPTModel(MODEL_CONFIG, use_elastic=False)
    lock_reproducibility(42)
    elastic = GPTModel(MODEL_CONFIG, use_elastic=True)

    d_p, e_p = count_params(dense), count_params(elastic)
    print(f"Dense: {d_p:,} | Elastic: {e_p:,} | Δ: {e_p-d_p:,} ({(e_p-d_p)/d_p:.2%})")

    elastic.load_state_dict(dense.state_dict(), strict=False)
    d_dict, e_dict = dict(dense.named_parameters()), dict(elastic.named_parameters())
    for n, p in d_dict.items():
        if n in e_dict: assert torch.allclose(p, e_dict[n])
    print("[PASS] Weight Parity")

    x = torch.randint(0, 50257, (2, 64))
    assert dense(x).shape == elastic(x).shape
    print("[PASS] Output Shape")

    h = torch.randn(2, 64, MODEL_CONFIG["d_model"])
    p = torch.sigmoid(elastic.blocks[0].ffn.gate(h))
    p = p / (p.sum(-1, keepdim=True) + 1e-9)
    ent = -torch.sum(p * torch.log(p + 1e-9), -1).mean().item()
    assert ent > 0.8 * math.log(MODEL_CONFIG["n_blocks"])
    print(f"[PASS] Gate Entropy ({ent:.2f})")

    fc = FLOPCounter(MODEL_CONFIG)
    r = fc.dense_ffn() / fc.elastic_ffn()
    assert 4.0 < r < 5.5
    print(f"[PASS] FFN FLOP Ratio: {r:.2f}x")
    del dense, elastic
    print("=" * 50 + "\nALL SANITY TESTS PASSED\n" + "=" * 50)

    # ---- LOAD DATA (full wikitext-103) ----
    tokenized, _ = prepare_data()

    # ---- DENSE BASELINE ----
    dense_fit = None
    try:
        print("\n" + "=" * 60)
        print("PHASE 1A: DENSE BASELINE — 25,000 steps")
        print("=" * 60)
        lock_reproducibility(42)
        loader = get_dataloader(tokenized, "train", MODEL_CONFIG["batch_size"], 42)
        model = GPTModel(MODEL_CONFIG, use_elastic=False).cuda()
        trained = train_model(model, loader, MODEL_CONFIG, "dense_baseline_logs", "dense")
        torch.save(trained.state_dict(), "dense_baseline_logs/model_final.pt")
        print("[ARCHIVE] Dense baseline FROZEN.")
        del trained, loader; clear_gpu()

        dense_fit = fit_scaling_law("dense_baseline_logs/step_metrics.csv", label="dense")
        if dense_fit:
            with open("dense_baseline_logs/scaling_fit.json", "w") as f:
                json.dump(dense_fit, f, indent=2)
        upload_results()  # Intermediate upload after Dense
    except Exception as e:
        print(f"\n[ERROR] Dense baseline crashed: {e}")
        import traceback; traceback.print_exc()
        print("[RECOVERY] Uploading partial results...")
        upload_results()

    # ---- ELASTIC BASELINE ----
    elastic_fit = None
    try:
        print("\n" + "=" * 60)
        print("PHASE 1B: ELASTIC BASELINE — 25,000 steps")
        print("=" * 60)
        lock_reproducibility(42)
        loader = get_dataloader(tokenized, "train", MODEL_CONFIG["batch_size"], 42)
        model = GPTModel(MODEL_CONFIG, use_elastic=True).cuda()
        print(f"[ELASTIC] Params: {count_params(model):,}")
        trained = train_model(model, loader, MODEL_CONFIG, "elastic_baseline_logs", "elastic")
        torch.save(trained.state_dict(), "elastic_baseline_logs/model_final.pt")
        print("[ARCHIVE] Elastic baseline FROZEN.")
        del trained, loader; clear_gpu()

        elastic_fit = fit_scaling_law("elastic_baseline_logs/step_metrics.csv", label="elastic")
        if elastic_fit:
            with open("elastic_baseline_logs/scaling_fit.json", "w") as f:
                json.dump(elastic_fit, f, indent=2)
    except Exception as e:
        print(f"\n[ERROR] Elastic baseline crashed: {e}")
        import traceback; traceback.print_exc()
        print("[RECOVERY] Uploading partial results...")
        upload_results()

    # ---- THE VERDICT ----
    print("\n" + "=" * 60)
    print("         SCALING LAW COMPARISON: DENSE vs. ELASTIC")
    print("=" * 60)

    if dense_fit and elastic_fit:
        alpha_d, alpha_e = dense_fit["alpha"], elastic_fit["alpha"]
        c_d, c_e = dense_fit["c"], elastic_fit["c"]
        alpha_dev = abs(alpha_e - alpha_d) / alpha_d
        c_gap = c_e - c_d

        print(f"\n{'Metric':<20} {'Dense':>12} {'Elastic':>12} {'Gap':>12}")
        print("-" * 58)
        print(f"{'α (scaling slope)':<20} {alpha_d:>12.6f} {alpha_e:>12.6f} {alpha_dev:>11.1%}")
        print(f"{'c (floor)':<20} {c_d:>12.4f} {c_e:>12.4f} {c_gap:>+12.4f}")
        print(f"{'R²':<20} {dense_fit['r2']:>12.6f} {elastic_fit['r2']:>12.6f}")

        if alpha_dev < 0.10:
            print("\n✅ α PRESERVED (<10% deviation). ET hypothesis HOLDS at 300M.")
        else:
            print(f"\n⚠️  α DIVERGED ({alpha_dev:.1%}). Investigate.")

        if c_gap < 0.15:
            print("✅ c gap acceptable. No capacity damage.")
        else:
            print(f"⚠️  c gap large ({c_gap:.4f}). Possible bottleneck.")

        summary = {"dense": dense_fit, "elastic": elastic_fit,
                   "alpha_ratio": alpha_e / alpha_d,
                   "alpha_deviation_pct": round(alpha_dev * 100, 2),
                   "c_gap": round(c_gap, 4)}
        with open("comparison_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
    else:
        print("\n⚠️  One or both fits missing. Check logs above.")

    print("=" * 60)

    # ---- FINAL UPLOAD ----
    upload_results()

    total_hours = (time.time() - experiment_start) / 3600
    est_cost = total_hours * 0.40
    print(f"\n{'=' * 60}")
    print(f"EXPERIMENT COMPLETE")
    print(f"Total time: {total_hours:.2f} hours")
    print(f"Estimated cost: ${est_cost:.2f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    os.system("pip install -q transformers datasets scipy huggingface_hub")
    try:
        main()
    except Exception as e:
        print(f"\n[FATAL] Experiment crashed: {e}")
        import traceback; traceback.print_exc()
        print("[FATAL] Attempting emergency upload of whatever results exist...")
        upload_results()
        sys.exit(1)
