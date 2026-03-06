MODEL_CONFIG = {
    # Architecture (Colab T4 optimized - ~50M params)
    "d_model": 512,
    "d_ff": 2048,         # 4 * d_model
    "n_heads": 8,
    "n_layers": 8,
    "seq_len": 256,       # Aggressively reduced for T4 logit memory safety
    "vocab_size": 50257,  # GPT-2 tokenizer
    "dropout": 0.1,

    # Training
    "batch_size": 16,     # Reduced to fit in 15GB T4 VRAM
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

    # ET-specific
    "k_ratio": 0.2,       # 20% activation
    "block_size": 64,
    "n_blocks": 32,       # d_ff / block_size (2048 / 64)
    "k_blocks": 6,        # int(k_ratio * n_blocks) => 0.2 * 32 = 6
    
    # Reproducibility
    "seed" : 42,
}
