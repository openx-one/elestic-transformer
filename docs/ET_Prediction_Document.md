# Elastic Transformer — Frozen Prediction Document

**Timestamp:** 2026-03-03T20:05:00+05:30
**Status:** FROZEN — Do not modify after experiment begins
**Author:** [Your name]
**Purpose:** Pre-registered predictions for 150M ET validation experiment

---

> **This document is timestamped and frozen before any ET training run begins.**
> Any divergence between predictions and results must be reported honestly.
> This prevents unconscious goalpost movement.

---

## 1. Primary Predictions (150M Scale)

| Metric                               | Prediction      | Acceptable Range | Kill Threshold | Derivation                                |
| ------------------------------------ | --------------- | ---------------- | -------------- | ----------------------------------------- |
| **FLOP reduction (FFN only)**        | 5x              | 4-5.5x           | <3x            | Exact: 1/0.2 at k=20%                     |
| **FLOP reduction (total model)**     | ~2.1x           | 1.8-2.3x         | <1.5x          | 1/(0.35 + 0.2×0.65) = 1/0.48              |
| **GPU energy reduction**             | 1.6-2.0x        | 1.4-2.2x         | <1.3x          | Total FLOP ceiling minus memory overhead  |
| **Wall-clock reduction**             | 1.1-1.25x       | 1.05-1.3x        | <1.05x         | Attention unchanged; memory-bound at 150M |
| **Perplexity gap vs baseline**       | 2-5%            | <8%              | >10%           | MoE literature at similar sparsity        |
| **Throughput overhead (tokens/sec)** | <5% degradation | <10%             | >20%           | Gate is <1% of total FLOPs                |

## 2. Scaling Law Predictions

| Parameter                           | Prediction           | Acceptable Range |
| ----------------------------------- | -------------------- | ---------------- |
| Dense baseline α (scaling exponent) | 0.06-0.09            | 0.04-0.12        |
| ET α (scaling exponent)             | Within 5% of dense α | Within 10%       |
| Offset c difference (ET - dense)    | 0.02-0.08            | <0.15            |
| R² fit quality (both models)        | >0.99                | >0.95            |

**Critical prediction:** `alpha_ET ≈ alpha_dense`. If scaling exponents diverge by >10%, the thesis is weakened.

## 3. Gate Behavior Predictions

| Metric                              | Prediction           | Healthy Range  | Failure Signal     |
| ----------------------------------- | -------------------- | -------------- | ------------------ |
| Gate entropy (mean, per layer)      | 2.0-3.5 nats         | >1.5 nats      | <0.5 nats          |
| KL from uniform block selection     | 0.5-1.5 nats         | <2.0 nats      | >3.0 nats          |
| Max single-block frequency          | 5-15%                | <30%           | >50%               |
| Block selection std (across blocks) | 0.08-0.15            | >0.05          | <0.02              |
| Entropy trend over training         | Stable or increasing | Non-decreasing | Monotonic decrease |

## 4. Activation Pattern Predictions

| Input Type            | Expected Gate Entropy  | Expected Block Overlap             |
| --------------------- | ---------------------- | ---------------------------------- |
| Stop words / padding  | Low (1.0-1.5 nats)     | High (>80% overlap between tokens) |
| Common factual tokens | Medium (1.5-2.5 nats)  | Medium (50-70% overlap)            |
| Complex reasoning     | High (2.5-3.5 nats)    | Low (30-50% overlap)               |
| Novel / rare tokens   | Highest (3.0-4.0 nats) | Lowest (<40% overlap)              |

## 5. Training Dynamics Predictions

| Observation                    | Prediction                                       |
| ------------------------------ | ------------------------------------------------ |
| First stable loss              | Within 500 steps (same as dense baseline)        |
| Gate entropy at initialization | Near-uniform (high entropy)                      |
| Gate specialization onset      | Steps 1K-5K (entropy decreases then stabilizes)  |
| Loss spikes / NaN              | None expected (sigmoid is smooth)                |
| Learning rate sensitivity      | Similar to baseline (no special schedule needed) |

## 6. Decision Points (Pre-Committed)

### At 150M completion:

**Primary gate:** Does alpha match?

| α Result              | Energy Result            | Decision                                                             |
| --------------------- | ------------------------ | -------------------------------------------------------------------- |
| α matches (within 5%) | ≥1.8x energy AND <5% gap | → **Proceed to 300M**                                                |
| α matches (within 5%) | 1.5-1.8x energy          | → Proceed, but invest in kernel optimization first                   |
| α matches (within 5%) | 1.3-1.5x energy          | → Proceed cautiously — architecture sound, implementation needs work |
| α matches (within 5%) | <1.3x energy             | → Investigate: implementation may be fundamentally memory-bound      |
| **α diverges (>10%)** | **Any**                  | → **Stop. Diagnose capacity problem. This is structural.**           |
| Gate collapse         | Any                      | → Apply entropy regularization, retry once                           |
| α matches, gap >8%    | ≥1.5x energy             | → Try k=25%, k=30% before 300M                                       |
| All iteration fails   | <1.3x after optimization | → Publish negative result                                            |

**Alpha is the gate. Energy is the gradient.**

### These decisions are binding. They are not negotiable after training begins.

---

## 7. What This Document Does NOT Predict

- Exact perplexity values (only gap relative to baseline)
- Behavior beyond 150M scale (deferred to 300M prediction document)
- Long-context performance (not tested at this stage)
- Downstream task performance (only language modeling perplexity)
- Custom kernel speedups (deferred to kernel optimization phase)

---

**Signed pre-experiment. Any post-hoc modification is intellectual dishonesty.**

**Experiment start date:** **\*\***\_\_\_**\*\***
**Experiment end date:** **\*\***\_\_\_**\*\***
