**QuantalNet (QNT)**

**Master Strategic & Engineering Brief**

_Synthesis of Three Independent Technical Reviews_

| **Review A**<br><br>**Paper Acceptance Analysis**<br><br>_NeurIPS Readiness Assessment_ | **Review B**<br><br>**Engineering Roadmap**<br><br>_Disruption Strategy_ | **Review C**<br><br>**Paradigm-Shift Philosophy**<br><br>_Long-Term Intelligence Vision_ |
| --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |

March 2026 • Internal Working Document • Not for External Distribution

# **Executive Summary**

Three independent technical reviews of QuantalNet have now been completed across three levels of analysis: academic paper acceptance (Review A), practical engineering disruption strategy (Review B), and long-term paradigm-shift theory (Review C). This document synthesises all three into one unified brief.

**Where we are:** v3 is the first version of QNT that a rigorous peer reviewer would call _defensible_. It has a formal theorem, honest empirical reporting, full energy reproducibility, and correct architectural positioning. The estimated NeurIPS acceptance probability is 60-70% as submitted; 85%+ with 1B-scale results.

**Where we need to go:** The 1.35× full-model energy improvement is a foundation, not a disruption. Disruption requires 5-10×. The path there is precisely specified in Review B and does not require new theoretical breakthroughs - it requires disciplined engineering execution of components QNT already has.

**The deeper goal:** Review C identifies the real question: not 'can we beat transformers on benchmarks?' but 'what fundamental constraint of intelligence are we relaxing?' The answer for QNT is three constraints simultaneously: energy proportionality, representational uncertainty, and persistent adaptive memory. Achieving all three at scale is a multi-year program. This document provides the complete roadmap.

| **Dimension**        | **v3 Today**                    | **12-Month Target**         | **Paradigm-Shift Target**  |
| -------------------- | ------------------------------- | --------------------------- | -------------------------- |
| Energy efficiency    | 1.35× full model                | 3-5× via sparse FFN removal | 10× via hardware co-design |
| Long-context scaling | Sub-quadratic (ECB, unverified) | χ-scaling law proven at 32K | O(n·χ_sat) with bounded χ  |
| Persistent learning  | STDP 10K steps (100M)           | Stable 100K steps (300M)    | Session-persistent memory  |
| SSE expressivity     | Theorem 1 (polysemous tasks)    | Ablation validation at 300M | OOD reasoning gains at 1B  |
| CER adoption         | Internal metric, calibrated     | BIG-bench / HELM submission | Industry-standard metric   |
| Perplexity gap       | 21.7 vs 18.4 (18% behind)       | ≤ 5% gap at 300M            | Parity or better at 1B     |
| NeurIPS probability  | 60-70%                          | 85%+ with 1B results        | Landmark paper trajectory  |

# **Part I - Academic Assessment (Review A Synthesis)**

Review A evaluated v3 as a NeurIPS submission with the rigour of a tough but fair programme committee member. Here is the complete signal extracted from that review.

## **1.1 What v3 Got Right**

**Strategic repositioning:** The single highest-impact change in v3 was this sentence: 'QNT is not a transformer killer. It is a hybrid direction.' This one line increased acceptance probability more than any equation in the paper. Reviewers reject dominance claims. They accept bounded honest contributions. v3 is now bounded and honest.

| **Component**      | **v3 Status**                                                            | **Reviewer Verdict**                                                         |
| ------------------ | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------- |
| Theorem 1 (SSE)    | Formal proof sketch with VC-dimension argument in Appendix B             | Real theory - not metaphor. Dangerous (high-risk high-reward) but defensible |
| ECB (MPO)          | Exact tensor definition, complexity table, χ tradeoff explicit           | Clean. Transparent. Builds trust. Testable empirical claim.                  |
| IAM repositioning  | O(n²d) acknowledged; positioned as representational, not asymptotic gain | Correct. No longer a liability. λ=0.34 shows phase term is non-trivial.      |
| Energy reporting   | 1.35× full-model AND 2.3× STST-isolated, both reported clearly           | Strong. Reviewer skepticism removed. Reproducibility appendix excellent.     |
| Perplexity honesty | 21.7 reported without hiding; 19.1 projection labelled as projection     | Rare academic maturity. Builds credibility. Very few papers do this.         |
| PBR training       | Three-stage schedule, convergence proposition, β=128 at 40K steps        | Defensible. Convergence theory still needs full proof in Appendix C.         |
| CER metric         | Additive numerator, calibration, Docker harness, leaderboard             | Independently publishable. Strong regardless of QNT outcome.                 |

## **1.2 Remaining Attack Points**

Review A identified three specific points where NeurIPS reviewers will still attack. Each requires a targeted response.

**Attack 1 - Theorem 1 scope vs perplexity gap:** Theorem 1 proves expressivity advantage on polysemous tasks. But the prototype shows worse perplexity (21.7 vs 18.4). Reviewers will ask: if SSE is more expressive, why is perplexity worse? The answer - CLM head undertrained; SSE benefit requires sufficient model capacity to utilise - must be explicitly stated and empirically validated in the ablation programme.

**Attack 2 - 1.35× is incremental, not disruptive:** Some reviewers will argue 1.35× energy gain does not justify the architectural complexity of QNT. The response is: (a) this is 100M scale with undertrained components; (b) the energy model scales super-linearly with sequence length - the advantage compounds at n=32K; (c) the engineering roadmap reaches 5× in 12 months. This must be explicitly previewed in the paper.

**Attack 3 - System complexity:** SSE + ECB + IAM + STST + CLM + PBR + CER is seven components. Reviewers prefer simple architectural stories. Response: add a 'QNT-Light' ablation that drops IAM and SSE if no perplexity gain, showing the minimum viable architecture. This proves the paper is not committed to complexity for its own sake.

## **1.3 Acceptance Probability Breakdown**

| **Review Criterion**  | **Score (out of 10)** | **Current Gap**            | **Required Action**            |
| --------------------- | --------------------- | -------------------------- | ------------------------------ |
| Technical novelty     | 8.5                   | Minimal                    | Maintain                       |
| Formal grounding      | 8.0                   | Theorem 1 proof in App. B  | Complete Appendix B rigorously |
| Empirical scale       | 5.5                   | 100M only; need 1B         | 1B experiments (Q3 2026)       |
| Energy measurement    | 9.0                   | None                       | Maintain                       |
| Positioning / honesty | 9.0                   | None                       | Maintain                       |
| Ablation completeness | 5.0                   | No QNT-Light; no χ-scaling | Add QNT-Light + χ ablation     |
| Overall (current)     | 7.5                   | -                          | 60-70% accept                  |
| Overall (with 1B)     | 8.5+                  | -                          | 85%+ accept                    |

# **Part II - Engineering Disruption Roadmap (Review B Synthesis)**

Review B is the most practically actionable of the three reviews. It identifies exactly how to turn QNT's 1.35× energy improvement into a 5-10× disruption - which is the threshold at which data centres and industrial AI teams begin to pay attention.

**Core thesis from Review B:** Do NOT try to win on all fronts simultaneously. Pick one axis to dominate first. The highest probability axis for QNT right now is energy-proportional computation - because the tooling already exists (STST), the measurements are already established, and the industrial demand (data centre cost reduction) is enormous.

## **2.1 The Five Engineering Levers**

**Lever 1: Remove the Dense FFN Entirely**

This is the highest-impact single change available. MLP layers account for **60-70% of transformer compute**. Currently STST replaces FFN layers partially. Complete replacement with spike-gated dynamic subnetworks that activate only 10-20% of neurons per token would yield:

- Effective FLOPs reduction of 4× at same parameter count
- Combined with STST energy model: 3-5× full-model energy gain
- Implementation: top-k spike routing + magnitude threshold pruning + target firing rate < 20%

**Engineering note:** This is not experimental - sparse MoE routing is production-proven in Mixtral and DeepSeek. QNT's version is event-driven rather than expert-routed, but the sparsity principle is validated at scale. This is an engineering execution problem, not a research risk.

**Lever 2: Conditional Attention Head Pruning**

Attention runs at O(n²d) regardless of token information content. Adding token-level entropy-based head gating - deactivating heads for low-information tokens - can halve attention energy without perplexity penalty:

- Learned entropy threshold per head per layer
- 50% dynamic head deactivation target → 50% attention energy reduction
- Combined with Lever 1: cumulative gain approaches 5-6× full-model

**Lever 3: Hardware-Aware Kernel Optimisation**

Energy measurements on standard GPU hide a critical opportunity: memory bandwidth cost often exceeds compute cost for sparse operations. Custom CUDA kernels for STST spike operations that minimise HBM read/write cycles can yield gains that do not appear in FLOP counts but appear in joule measurements.

- Fused complex ops for IAM projections
- Sparse tensor formats (CSR/COO) for spike representations
- Memory coalescing optimisation for ECB MPO sweep

**Lever 4: χ Saturation Proof for Long Context**

ECB's advantage over full attention depends on χ remaining small as n grows. Review B identifies this as the most critical empirical question: **if χ scales as √n, the advantage disappears**. The required experiments:

- χ-ablation at n ∈ {512, 2K, 8K, 32K, 100K}
- Measure minimum χ to maintain perplexity within 2% of full attention
- Theoretical bound: relate natural language entropy to required MPO bond dimension

**If χ saturates (stays ≤ 16 for n up to 100K):** this is a landmark result. Long context is transformer's most expensive failure mode. A paper titled 'Bond Dimension Saturation in Natural Language: Why MPO Context Binding Stays Cheap' would be independently cited hundreds of times.

**Lever 5: Persistent Memory Isolation**

STDP is promising but requires architectural safeguards to be production-viable. The fast/slow weight separation pattern from complementary learning theory provides the necessary structure:

- Fast weights (STST): update via STDP every inference step, decay with half-life τ_fast
- Slow weights (CLM, ECB, IAM): updated only via PBR gradient passes, stable
- Gated consolidation: fast weight patterns meeting a significance threshold written to slow memory
- Rollback mechanism: parameter snapshots at T=1000 step intervals, revert on divergence detection

## **2.2 Cumulative Energy Gain Projection**

| **Engineering Lever**                                | **Individual Gain**   | **Cumulative (compound)** | **Status**     |
| ---------------------------------------------------- | --------------------- | ------------------------- | -------------- |
| Baseline (v3)                                        | 1.35×                 | 1.35×                     | Done           |
| Lever 1: Full FFN replacement with spike subnetworks | ~3× layer             | ~4×                       | Q1 2026 target |
| Lever 2: Conditional attention head gating           | ~1.5× attention       | ~5-6×                     | Q2 2026 target |
| Lever 3: Hardware-aware kernel optimisation          | ~1.3× memory          | ~6-8×                     | Q2-Q3 2026     |
| Lever 4: χ saturation at long context (n=32K)        | ~4× vs full attention | Orthogonal axis           | Q2 2026 target |
| Lever 5: Fast/slow weight isolation                  | Enables persistence   | Qualitative leap          | Q3 2026 target |

**The 5× threshold:** At 5× full-model energy reduction, data centres running inference at scale face an economic decision: run 5 QNT models for the cost of 1 transformer, or run 1 transformer. This is the point at which adoption becomes economically rational regardless of philosophical preference for familiar architectures. Review B states this precisely: 'Incremental gains get absorbed. Magnitude shifts direction.'

# **Part III - Paradigm-Shift Framework (Review C Synthesis)**

Review C zooms out to the longest time horizon and asks the most important question: not 'how do we improve QNT?' but 'what fundamental constraint of intelligence are we relaxing?' This section extracts the precise strategic framework from Review C and maps it to QNT's architecture.

## **3.1 The Five Axes of Paradigm Shifts**

Review C identifies five dimensions along which paradigm shifts occur. Transformers changed two of them. QNT targets three simultaneously.

| **Dimension**      | **Transformers Changed?**          | **QNT Targets?**                  | **QNT Mechanism**                |
| ------------------ | ---------------------------------- | --------------------------------- | -------------------------------- |
| Representation     | YES - attention over all positions | YES - density matrix uncertainty  | SSE rank-r encoding              |
| Learning dynamics  | Partly - pre-training at scale     | YES - inference-time adaptation   | STDP + EWC (STST)                |
| Compute allocation | YES - full parallelism             | YES - task-proportional energy    | STST spike count = f(complexity) |
| Memory structure   | No - stateless inference           | YES - fast/slow weight separation | Persistent STDP memory           |
| Objective function | Partly - masked / next-token       | No (yet)                          | Future work: causal objectives   |

**Critical observation:** Transformers changed 2 of 5 dimensions and dominated for a decade. QNT is targeting 3 of 5. This is ambitious. Review C's warning applies: 'It will likely not look like a slightly modified transformer.' QNT is closest to a hybrid - which is exactly how paradigm shifts typically begin: as hybrids, not replacements.

## **3.2 The Three Questions That Matter**

Review C frames the right questions for a paradigm-shift program. Here they are mapped to QNT's specific answers:

**Question 1: What fundamental constraint of intelligence are you relaxing?**

**Answer:** Three constraints simultaneously. First: **representational determinism** - standard embeddings assign one meaning to each token; SSE allows a distribution over meanings, delaying collapse until context resolves ambiguity. Second: **static computation** - transformers use the same energy regardless of task difficulty; STST uses energy proportional to task complexity. Third: **stateless inference** - transformers forget everything between sessions; QNT's fast/slow weight system allows persistent adaptation.

**Question 2: Where are transformers genuinely weak?**

Review C's precise list - which QNT should attack and which it should not:

| **Transformer Weakness**                     | **QNT Attacks This?**  | **QNT Mechanism**                  |
| -------------------------------------------- | ---------------------- | ---------------------------------- |
| Persistent state across sessions             | YES - primary target   | Fast/slow STDP weight separation   |
| Energy proportional to scale, not difficulty | YES - primary target   | STST spike-count energy model      |
| Memory compression over long context         | YES - secondary target | ECB MPO sub-quadratic binding      |
| True structural / causal reasoning           | PARTIAL - not yet      | Future: causal objective functions |
| Learning without retraining                  | YES - partially        | STDP inference-time adaptation     |
| Pattern extraction                           | NO - do not attack     | Transformers are strong here       |
| Parallel scaling                             | NO - do not attack     | Transformers are strong here       |
| Statistical language modelling               | NO - do not attack     | CLM preserves this strength        |

**Question 3: What does success actually look like?**

Review C is explicit: superior intelligence does not mean higher perplexity or benchmark scores. It means measurable improvements on the metrics transformers genuinely fail:

| **True Intelligence Metric**       | **Measurement Tool**             | **Current QNT Status**         | **Target**                         |
| ---------------------------------- | -------------------------------- | ------------------------------ | ---------------------------------- |
| OOD generalisation drop rate       | MMLU vs MMLU-Corrupted (CER G_ε) | Not yet measured at 300M+      | ≤ 15% drop (vs ~35% transformer)   |
| Counterfactual reasoning stability | CCB-500 battery                  | Defined; not yet run at scale  | R̂_d > 0.70                         |
| Memory retention over long horizon | ICUB-200 across 100K inferences  | 10K steps only (100M)          | Stable at 100K steps, 1B scale     |
| Energy per reasoning step          | NVML Joules per CCB-500 item     | Not yet separated by task type | Demonstrate complexity correlation |
| Adaptation without retraining      | ICUB-200 Â_τ score               | Not yet measured               | Â_τ > 0.60 (vs ~0.10 frozen model) |

## **3.3 The Simplification Imperative**

Review C and Review B converge on one strategic point that deserves its own section: the need for a simpler story.

QNT currently requires seven components to explain (SSE, ECB, IAM, STST, CLM, PBR, CER). That is intellectually rich. It is industrially hostile. Adoption does not come from complexity - it comes from a single, clear mechanism that solves a single, clear problem.

**The QNT-Light strategy:** Run the full ablation. If removing IAM (complex attention) and SSE (density matrices) gives 90% of the energy gains with 60% of the complexity, then QNT-Light is the version that gets adopted. Publish QNT-Full as the theoretical contribution and QNT-Light as the practical contribution. Let users choose. This doubles the paper's impact reach.

# **Part IV - Integrated 7-Year Master Roadmap**

Synthesising all three reviews into one timeline. Each phase has a single primary objective - consistent with Review B's instruction to win one axis completely before expanding.

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>PHASE 1: Win the Energy Axis</strong> [Months 1-6]</p><ul><li>Remove dense FFN entirely; replace with spike-gated subnetworks (target firing rate &lt; 20%)</li><li>Add conditional attention head gating (target: 50% heads dormant on low-entropy tokens)</li><li>Custom CUDA kernels for STST sparse operations</li><li>Target: 3-5× full-model energy reduction (up from 1.35×)</li><li>Publish energy benchmark with Docker harness; submit CER to BIG-bench</li></ul></th></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>PHASE 2: Prove Long-Context Scaling</strong> [Months 4-9]</p><ul><li>χ-ablation at n ∈ {512, 2K, 8K, 32K, 100K} tokens</li><li>Measure minimum χ maintaining perplexity within 2% of full attention</li><li>Theoretical bound: natural language entropy vs required MPO bond dimension</li><li>Target: χ saturation proof (χ ≤ 16 for n up to 32K)</li><li>Publish: 'Long-Context Efficiency via Saturating MPO Bond Dimension' - standalone paper</li></ul></th></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>PHASE 3: Scale and Close the Perplexity Gap</strong> [Months 7-12]</p><ul><li>300M scale training with full ablation suite (SSE rank, ECB χ, IAM λ, STST sparsity)</li><li>QNT-Light vs QNT-Full comparison - identify minimum viable architecture</li><li>1B prototype training (end of month 12)</li><li>Target: perplexity gap ≤ 5% vs transformer at 1B scale</li><li>Publish v4 paper with 1B results - NeurIPS 2026 revised or ICLR 2027</li></ul></th></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>PHASE 4: Stabilise Persistent Memory</strong> [Year 2]</p><ul><li>Fast/slow weight separation with gated consolidation</li><li>Rollback mechanism: snapshots every 1K inference steps</li><li>Evaluate on continual domain-shift benchmarks (100K+ inference steps)</li><li>Target: no catastrophic interference over 1M inference steps at 1B scale</li><li>Demonstrates what transformers structurally cannot do</li></ul></th></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>PHASE 5: Demonstrate Intelligence Superiority</strong> [Year 3]</p><ul><li>Scale to 7B QNT-Full or QNT-Light</li><li>Run full CER evaluation suite against frontier models</li><li>Prioritise: OOD generalisation, counterfactual reasoning, adaptive memory</li><li>Target: CER score &gt; GPT-4o at 7B parameter count</li><li>Publish: QNT as paradigm-shift candidate - not benchmark winner, intelligence winner</li></ul></th></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>PHASE 6: Structured Reasoning Integration</strong> [Year 4]</p><ul><li>Add iterative reasoning blocks (internal simulation / self-consistency loops)</li><li>Causal objective functions (predict interventions, not just next tokens)</li><li>Modular reasoning: error-correction passes over intermediate representations</li><li>Target: CCB-500 R̂_d &gt; 0.80 (vs ~0.45 for current frontier transformers)</li></ul></th></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>PHASE 7: Hardware-Software Co-Design &amp; Frontier Scale</strong> [Years 5-7]</p><ul><li>Purpose-built neuromorphic-compatible ASIC targeting event-driven spike operations</li><li>Frontier-scale training (70B+ QNT)</li><li>Full CER leaderboard with industry adoption</li><li>Target: 10× energy reduction at frontier scale vs equivalent transformer</li><li>The point at which transformers must evolve - because of QNT</li></ul></th></tr></tbody></table></div>

# **Part V - Seven Decisions to Make Now**

Based on the synthesis of all three reviews, these are the seven decisions that determine whether QNT becomes a research curiosity or a paradigm-shift candidate. Each is binary.

| **Decision**             | **Option A**                       | **Option B**                       | **Recommended** | **Rationale**                                                      |
| ------------------------ | ---------------------------------- | ---------------------------------- | --------------- | ------------------------------------------------------------------ |
| Architecture scope       | Maintain full QNT (7 components)   | Add QNT-Light ablation             | QNT-Light       | Doubles adoption; proves intellectual honesty                      |
| Primary competition axis | Win all axes simultaneously        | Win energy axis first, then expand | Energy first    | Review B: magnitude beats breadth                                  |
| FFN replacement          | Partial STST replacement           | Full FFN removal                   | Full removal    | 60-70% of transformer compute is FFN                               |
| 1B timeline              | Wait for all ablations to complete | Begin 1B in parallel at month 9    | Parallel        | 85%+ accept probability requires 1B results                        |
| CER publication          | Bundle with QNT v4                 | Publish as standalone concurrently | Standalone      | CER is independently valuable; early adoption builds citation base |
| χ-saturation             | Empirical ablation only            | Empirical + theoretical bound      | Both            | Theoretical bound is standalone publishable result                 |
| Memory persistence       | Keep STDP with EWC only            | Add fast/slow weight isolation     | Fast/slow       | Structural safety; required for long-horizon stability             |

# **Part VI - The 10 Numbers That Define Success**

Review B ends with a precise bar. Review C ends with a set of intelligence metrics. Combined, these are the 10 numbers that define whether QNT achieves paradigm-shift status.

| **Metric**                     | **Today (v3)** | **6-Month**        | **12-Month**      | **Paradigm-Shift Bar**       | **Source**   |
| ------------------------------ | -------------- | ------------------ | ----------------- | ---------------------------- | ------------ |
| Full-model energy reduction    | 1.35×          | 3-5×               | 5-8×              | 10×                          | Review B     |
| Long-context energy (n=32K)    | Not measured   | 2× vs transformer  | 5×                | 80% reduction vs transformer | Review B     |
| Perplexity gap vs transformer  | 18% (100M)     | ≤10% (300M)        | ≤5% (1B)          | Parity or better             | Review A     |
| NeurIPS acceptance probability | 60-70%         | 70-80% (ablations) | 85%+ (1B results) | Landmark paper               | Review A     |
| OOD generalisation drop        | Not measured   | Measured at 300M   | ≤15% drop         | ≤10% (vs ~35% transformer)   | Review C     |
| STDP stability horizon         | 10K steps      | 50K steps          | 100K steps        | 1M steps                     | Review B + C |
| CER score vs GPT-3 (=1.0)      | 1.28 (100M)    | 2.0+ (300M)        | 3.0+ (1B)         | 5.0+ (7B)                    | All reviews  |
| CCB-500 Reasoning Depth (R̂_d)  | Not measured   | Baseline at 300M   | 0.55+             | 0.80+                        | Review C     |
| χ saturation at n=32K          | Untested       | Empirical result   | Saturation proven | Theoretical bound            | Review B     |
| QNT-Light energy reduction     | Not built      | Built, baseline    | 3× full model     | 5× full model                | Review B + A |

# **Conclusion: What These Three Reviews Are Telling You**

**Review A** says: you have crossed from speculative to defensible. The paper is 60-70% acceptable now, 85%+ with 1B results. Three specific attack points remain; each has a known fix. The CER metric is independently publishable.

**Review B** says: the engineering path from 1.35× to 5-10× is fully specified and does not require new theory. It requires execution. The five levers - FFN removal, conditional attention, hardware kernels, χ saturation, fast/slow memory - compound to reach the disruption threshold. Do not try to win everything. Win energy first, completely.

**Review C** says: zoom out. You are attempting to relax three fundamental constraints of intelligence simultaneously - representational determinism, static computation, and stateless inference. That is paradigm-level ambition. It will take 5-7 years. Transformers took 5+ years to dominate. Do not rush scale before dynamics are stable. Measure the right things: OOD generalisation, counterfactual reasoning, memory retention. Perplexity is not the metric of superior intelligence.

**The synthesis:** You do not need to kill transformers. You need to make them evolve because of you. Attention replaced recurrence not through a philosophical argument, but by dominating long-range modelling so completely that recurrence became economically irrational. QNT's path is analogous: dominate the energy-proportional computation axis so completely that the industry has to adopt the principle, even if they do it inside a transformer. That is how architectural history works. That is the real goal.

**The review cycle is complete. The roadmap is set. The only remaining variable is execution.**

_QuantalNet v3 - Master Strategic & Engineering Brief • March 2026_
