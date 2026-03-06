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
            try:
                pynvml.nvmlInit()
                # Auto-detect available GPUs if 8 aren't available
                count = pynvml.nvmlDeviceGetCount()
                self.gpu_indices = [i for i in self.gpu_indices if i < count]
                self._handles = [
                    pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.gpu_indices
                ]
            except Exception as e:
                print(f"[ENERGY] Warning: NVML init failed: {e}")
                HAS_NVML = False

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
                try:
                    powers = [
                        pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0  # mW -> W
                        for h in self._handles
                    ]
                except pynvml.NVMLError:
                    powers = [0.0] * len(self.gpu_indices)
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
