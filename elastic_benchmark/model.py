import torch
import torch.nn as nn

try:
    from dense import DenseFFN
except ImportError:
    pass

class TransformerBlock(nn.Module):
    def __init__(self, config, use_elastic=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(config["d_model"])
        self.attn = nn.MultiheadAttention(config["d_model"], config["n_heads"], batch_first=True)
        self.ln2 = nn.LayerNorm(config["d_model"])
        
        if use_elastic:
            from elastic import ElasticFFN
            self.ffn = ElasticFFN(config)
        else:
            self.ffn = DenseFFN(config)

    def forward(self, x, attn_mask=None):
        # Pre-norm architecture
        h = self.ln1(x)
        h, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + h
        
        h = self.ln2(x)
        h = self.ffn(h)
        x = x + h
        return x

class GPTModel(nn.Module):
    """Clean, minimalist GPT architecture without HF wrappers."""
    def __init__(self, config, use_elastic=False):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config["vocab_size"], config["d_model"])
        self.pos_emb = nn.Embedding(config["seq_len"], config["d_model"])
        self.blocks = nn.ModuleList([
            TransformerBlock(config, use_elastic=use_elastic)
            for _ in range(config["n_layers"])
        ])
        self.ln_f = nn.LayerNorm(config["d_model"])
        self.head = nn.Linear(config["d_model"], config["vocab_size"], bias=False)

        # Weight tying
        self.head.weight = self.tok_emb.weight
        
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, input_ids):
        B, T = input_ids.shape
        tok = self.tok_emb(input_ids)
        # Position embedding
        pos = self.pos_emb(torch.arange(T, device=input_ids.device))
        x = tok + pos

        # Causal mask creation (upper triangular = True)
        # True means masked out in pyTorch MHA
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()

        for block in self.blocks:
            x = block(x, attn_mask=mask)

        x = self.ln_f(x)
        logits = self.head(x)
        return logits

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
