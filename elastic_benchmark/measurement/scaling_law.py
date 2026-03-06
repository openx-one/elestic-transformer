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

            # R² Formulation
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
