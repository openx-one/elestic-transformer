import torch
import torch.nn.functional as F
import time
import hashlib
import json
from pathlib import Path

def train_baseline(model, dataloader, config, log_dir):
    """Clean, pure PyTorch training loop strictly following Phase 1 spec.
       No HuggingFace metrics, no Accelerate, no hidden batch accumulation.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    
    scaler = torch.amp.GradScaler("cuda", enabled=config.get("precision") in ("bf16", "fp16"))
    
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[TRAIN] Beginning Baseline Training")
    
    print("[TRAIN] Hashing source files for PREREGISTRATION integrity...")
    hashes = {}
    for fpath in ["config.py", "model.py", "trainer.py", "dense.py", "elastic.py", "data.py"]:
        path = Path(fpath)
        if path.exists():
            hashes[fpath] = hashlib.sha256(path.read_bytes()).hexdigest()
    with open(log_dir / "source_hashes.json", "w") as f:
        json.dump(hashes, f, indent=2)
    
    tokens_seen = 0
    model.train()
    
    for step, batch in enumerate(dataloader):
        if step >= config["total_steps"]:
            break
            
        t0 = time.perf_counter()
        input_ids = batch.to(device)
        # Shift inputs/labels by 1 for causal LM
        inputs = input_ids[:, :-1].contiguous()
        labels = input_ids[:, 1:].contiguous()

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))

        scaler.scale(loss).backward()
        
        # Unscale before clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        t1 = time.perf_counter()
        
        tokens_seen += inputs.numel()
        step_time = t1 - t0
        
        if step % 10 == 0:
            tokens_per_sec = inputs.numel() / step_time
            print(f"Step {step:05d} | Loss {loss.item():.4f} | "
                  f"LR {scheduler.get_last_lr()[0]:.2e} | "
                  f"{tokens_per_sec:.0f} tok/s")
                  
    print("\n[TRAIN] Snapshotting final optimizer dynamics...")
    opt_stats = {}
    for name, param in model.named_parameters():
        state = optimizer.state[param]
        if len(state) > 0:
            opt_stats[name] = {
                "mean_grad_abs": param.grad.abs().mean().item() if param.grad is not None else 0.0,
                "mean_exp_avg_abs": state["exp_avg"].abs().mean().item(),
                "mean_exp_avg_sq_abs": state["exp_avg_sq"].abs().mean().item()
            }
    with open(log_dir / "optimizer_snapshot.json", "w") as f:
        json.dump(opt_stats, f, indent=2)
        
    print("[TRAIN] Complete. Baseline Frozen.")
    return model
