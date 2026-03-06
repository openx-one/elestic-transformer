from config import MODEL_CONFIG

class FLOPCounter:
    """Analytical FLOP estimation per layer.

    Does NOT use profiler — computes exact theoretical FLOPs
    from model config. Used to verify that ET achieves predicted
    FLOP reduction.
    """

    def __init__(self, config=MODEL_CONFIG):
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
        # Gate: d -> n_blocks = 2 * d * (self.d_ff // 64)
        gate_flops = 2 * self.d * (self.d_ff // 64)
        # Sparse W1: d -> k = 2 * d * k
        # Sparse W2: k -> d = 2 * k * d
        sparse_flops = 2 * 2 * self.d * k
        return gate_flops + sparse_flops

    def attention_flops_per_token(self):
        """FLOPs for attention (QKV projection + softmax + output)."""
        # QKV projection: 3 * 2 * d * d
        qkv = 3 * 2 * self.d * self.d
        # Attention scores: Q*K^T + score*V = 4 * seq_len * d (amortized per token)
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
        embed = 2 * 2 * self.d * self.vocab_size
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
        print(f"{'='*60}\n")
