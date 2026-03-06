import csv
import json
from pathlib import Path
import numpy as np

class StepLogger:
    """Logs per-step training metrics (loss, throughput, power)."""

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.csv_path = self.log_dir / "step_metrics.csv"
        
        # Initialize CSV with header
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "step", "loss", "lr", "tokens_seen", 
                "step_time_ms", "tokens_per_sec", "gpu_power_w"
            ])
            
        self.throughputs = []

    def log(self, step, loss, lr, tokens_seen, step_time_ms, tokens_per_sec, gpu_power_w):
        """Append one step of metrics."""
        self.throughputs.append(tokens_per_sec)
        
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                step, 
                f"{loss:.4f}", 
                f"{lr:.2e}", 
                tokens_seen,
                f"{step_time_ms:.1f}", 
                f"{tokens_per_sec:.1f}", 
                f"{gpu_power_w:.1f}"
            ])

    def mean_throughput(self):
        """Calculate mean tokens/sec (ignoring first 5 steps as warmup)."""
        if len(self.throughputs) > 5:
            return float(np.mean(self.throughputs[5:]))
        elif self.throughputs:
            return float(np.mean(self.throughputs))
        return 0.0
