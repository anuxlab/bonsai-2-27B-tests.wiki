# 19 · Further Optimization: Is More Possible?

[Home](Home) › Part IV — Engineering and what comes next › **Further Optimization Directions**

**In this chapter:** a quantified answer to *"can this be pushed further, and what would it cost?"* — information-theoretic limits · bit-level directions (scale compression, entropy coding, vector quantization) · architecture and system directions (kernels, speculative decoding, reasoning efficiency, MoE) · a trade-off matrix · concrete experiments you can run with our pipeline.

> **Status of every number.** Gains below are **modeled** ([CALC], from the Gaussian-weight model and published formulas) or **reported elsewhere** ([BG]). None is a measurement of Bonsai's actual weights, which we did not have access to. Treat them as *upper-bound sketches*, not predictions.

---

## 1. Core ideas

**Yes — but unevenly.** Think of end-to-end latency for a task as

$$
T\;\approx\;\underbrace{\frac{n_{\text{prompt}}}{r_{\text{prefill}}}}_{\text{read the prompt}}\;+\;\underbrace{\frac{n_{\text{gen}}}{r_{\text{decode}}}}_{\text{write the answer}},\qquad
r_{\text{decode}}\approx\frac{\beta_{\text{eff}}}{B_{\text{token}}}
$$

Four independent factors can be improved — **bytes per token** $B$ (bit-level and architecture), **effective bandwidth** $\beta_{\text{eff}}$ (kernels, hardware), **tokens generated** $n_{\text{gen}}$ (reasoning efficiency, speculation), and **quality** at a given $B$ (training/assignment). They multiply.

In our CI measurements 81 % of generated text is reasoning and decode runs at 8–22 GB/s of effective weight traffic, so *tokens* and *kernel efficiency* offer larger near-term gains than another bit shaved from the weights.

## 2. Where the hard limits are

| Limit | Value | Meaning |
|---|---|---|
| information in a trit | $\log_2 3=1.585$ bits | fixed-length ternary cannot go lower |
| scalar ternary on Gaussian data | MSE 0.190 (relative error 43.6 %), code entropy 1.537 bits | rounding floor ([Quantization](03-Quantization-Fundamentals#4-how-good-can-a-quantizer-be-information-theoretic-limits)) |
| Shannon bound at the same distortion | $R=\tfrac12\log_2(1/0.190)=1.196$ bits | a *better code* (vector/trellis) could in principle reach MSE 0.19 with ≈ 0.34 fewer bits |
| scale overhead | 0.125 bit (16 bits / 128 weights) = 7.3 % of 1.71 | removable in part |
| memory bandwidth | hardware | decode speed ∝ 1 / bytes |

## 3. Bit-level directions

| Direction | Mechanism | Modeled size | Saving vs 1.71 bpw | Cost / trade-off | Evidence |
|---|---|---|---|---|---|
| **A. Compress the scales** | 8-bit (or shared) scale per 128 instead of FP16 | 1.6475 bpw → 5.54 GB | **−3.6 %** | tiny extra rounding error; kernel changes | in-principle; common in 4-bit formats [BG] |
| **B. Entropy-code the trits** | 46 % of codes are 0, so $H=1.537<1.585$ bits | 1.662 bpw → 5.59 GB | **−2.8 %** | variable-length decode on the critical path; breaks simple SIMD unpack | Gaussian *model*; real code statistics unknown |
| A + B | | 1.600 bpw → 5.38 GB | **−6.5 %** | both costs | modeled |
| **C. Vector / trellis quantization** (QTIP, AQLM-style) | code *groups* of weights jointly to approach the rate–distortion bound | ≥ ≈ 1.32 bpw at equal MSE (Shannon bound) → 4.44 GB | up to **−23 %** in principle; ≈ −10–15 % plausible | heavy decoders (lookup tables / trellis walk) — slow on CPU unless kernels are co-designed | demonstrated at 2–4 bits [BG]; not at 1.7 bits for 27 B hybrids |
| **D. Per-layer / per-tensor bit allocation** | give sensitive layers 2 bits, tolerant ones 1 bit (or fewer) | average can drop with equal quality | −5–15 % | needs a sensitivity analysis (Hessian trace or ablation); kernel handles several formats | standard in mixed-precision PTQ [BG] |
| **E. Exploit zeros as sparsity** | skip lanes where $t_i=0$ (46 % of weights) | memory unchanged | compute only | SIMD lanes rarely benefit from unstructured sparsity | speculative |
| **F. Embedding / `lm_head`** | 2.54 B parameters (9.4 % of the model): lower-bit or factorized | | −1–3 % of the file | embeddings are sensitive to precision | open |

Why the modest numbers? Because the format is *already close to its information limit* for scalar codes: the entire gap between 1.71 bpw and the Shannon bound (1.32) is **0.39 bit**, and half of it needs vector quantization.

## 4. System and architecture directions

| Direction | Mechanism | Modeled / reported gain | Cost / trade-off |
|---|---|---|---|
| **G. Kernel efficiency on CPUs** | better SIMD kernels, avoid duplicate weight copies (our RSS ≈ 2× file), NUMA/thread tuning | our runners used 8–22 GB/s; the same file reaches **201 GB/s** on an M5 Pro. **2–4×** headroom is plausible on CPUs [INF] | engineering effort; platform-specific |
| **H. Speculative decoding** | MTP head or small drafter proposes $\gamma$ tokens; verify in one pass | $S=\dfrac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c+1)}$ ⇒ **×1.4 – ×3.4** for $\alpha=0.6$–$0.9$ ([Runtime](08-Runtime-Kernels-and-Memory#6-speculative-decoding)) | draft memory and compute; acceptance depends on task |
| **I. Reasoning efficiency** | shorter chains: effort controls, budget forcing, training to think concisely | 81 % of tokens are reasoning; halving it ⇒ ×0.595 total tokens ⇒ **×1.68** latency; quartering ⇒ **×2.55** | accuracy loss on hard tasks if cut too far |
| **J. Activation quantization** | W1.58A8: 8-bit activations ⇒ integer kernels, less activation traffic | modest at batch 1; large for prefill/batching | rotation also tames activation outliers (good synergy) |
| **K. KV / state compression** | 4-bit KV already (3.56×); 3-bit or token eviction for the 16 attention layers | cache 4.5 GiB → ≈ 3 GiB at 262 K | recall loss at extreme lengths |
| **L. Mixture-of-experts base** | read only active experts | 10× fewer bytes/token (30 B-total / 3 B-active at 1.76 bpw) | capacity unchanged; needs a different base model |
| **M. Distillation / QAT to close the last gap** | train quantization-aware with teacher logits | closes part of the 1.5-point (98.2 %) gap and the long-horizon agent gap (≈ 75 %) | large GPU budget; training data |
| **N. Learned rotations** | optimize $R$ per layer (SpinQuant-style) instead of fixed | possible better codes | rotation no longer free to fuse; extra search |
| **O. Rotation fusion** | share one transform among matrices reading the same activation; merge into neighbouring ops where legal | lowers the critical-path latency the whitepaper calls the main remaining lever on decode | kernel complexity |
| **P. Dedicated hardware** | ternary/1-bit multiply-free units, in-memory compute | orders of magnitude in energy | years; fixed function |

### 4.1 How the levers combine

For a latency-bound reasoning workload, a *plausible* near-term stack is:

$$
\underbrace{1.10}_{\text{bits: A+B}}\times\underbrace{2.0}_{\text{speculation}}\times\underbrace{1.5}_{\text{shorter reasoning}}\times\underbrace{1.0\text{–}2.0}_{\text{CPU kernels}}\;\approx\;\times3.3\ \text{to}\ \times6.6
$$

— versus a one-time gain of 6.5 % from the best pure bit-level tweak. **Software and token efficiency dominate bit-shaving.** (Illustrative arithmetic, not a forecast.)

## 5. A trade-off matrix

| Direction | Gain | Risk to quality | Engineering effort | Verdict |
|---|---|---|---|---|
| G CPU kernels / memory layout | **high** on CPUs | none | medium | do first for low-end targets |
| H speculative decoding | **high** | none (exact) | low–medium (drafters exist for small models) | do early |
| I reasoning efficiency / budget forcing | **high** | medium | low (inference-side) | do early; evaluate carefully |
| A scale compression | low–medium | low | low–medium | cheap win |
| D mixed precision | medium | low–medium | medium | worthwhile |
| M QAT / distillation | quality | none (improves) | **very high** | for the next generation |
| B entropy coding | low | none | high (kernel) | marginal |
| C vector/trellis | medium–high | low | **very high** (and slower decoders) | research |
| L MoE base | high | needs new base | very high | different model family |
| P hardware | very high | — | very high | long-term |

## 6. Experiments you can run now with our pipeline

| Question | How | What a result would tell us |
|---|---|---|
| What is the *real* ternary code distribution (P(0), entropy per tensor)? | read the GGUF and histogram trits per tensor | true headroom for direction B/C instead of the Gaussian model |
| Is the 2× RSS due to repacking? | run `llama-server` with `--no-mmap`, log buffer sizes, compare `PTQ1_0` | direction G, capacity on 16 GB machines |
| How does thread count scale on the 4-vCPU runner? | `-t 1/2/4/8`, record tok/s | bandwidth vs compute limits |
| What does speculative decoding give *on our suites*? | enable the MTP/drafter path; measure acceptance and tok/s | direction H, empirical α |
| How many of the 9 truncated tests are really solved? | re-run with cap 4,096 + budget forcing (`test_filter`) | separates capability from budget |
| Does 4-bit KV hurt long-context recall? | repeat the 8 k suite with Q4 KV | direction K |
| Does a second sampling profile change results? | rerun with T = 1.0, top-p 0.95, top-k 20, 3 repeats | greedy vs vendor-recommended |

---

## Questions and answers

<details>
<summary><b>Q1. What is the theoretical minimum bits per weight for the same ternary-level distortion on Gaussian weights?</b></summary>

Shannon's rate–distortion function gives $R=\tfrac12\log_2(1/D)$. For $D=0.190$ (the optimal ternary scalar MSE) $R=1.196$ bits, versus 1.537 bits for the entropy of the ternary code — a gap of 0.34 bit that only vector/trellis quantizers can close, at the cost of heavy decoders.

</details>

<details>
<summary><b>Q2. Why is entropy-coding the trits not a big win?</b></summary>

The modeled saving is 1.585 → 1.537 bits (−3 %), it needs variable-length decoding on the critical path, and it breaks the simple SIMD unpack that makes the kernels fast. The real distribution is unknown, so even that 3 % is unverified.

</details>

<details>
<summary><b>Q3. If bits are nearly at their limit, where does the next 2× come from?</b></summary>

From **tokens and kernels**: speculative decoding (×1.4–3.4), shorter reasoning (×1.7–2.5 if 81 % of tokens are reasoning and can be halved/quartered), and CPU kernel efficiency (our runners used 8–22 GB/s versus 201 GB/s on a laptop SoC).

</details>

<details>
<summary><b>Q4. Why can speculative decoding speed up a bandwidth-bound model without changing its outputs?</b></summary>

Verification of $\gamma$ drafted tokens costs about one weight pass (the weights are read once for the whole block), and accepted tokens are *exactly* what the target model would have produced; rejected ones are discarded. So the output distribution is unchanged and tokens per weight-read increases.

</details>

<details>
<summary><b>Q5. Compute the speculative speed-up for α = 0.9, γ = 8, c = 0.1.</b></summary>

$S=(1-0.9^9)/((1-0.9)(8\cdot0.1+1))=(1-0.3874)/(0.1\times1.8)=0.6126/0.18=3.40$.

</details>

<details>
<summary><b>Q6. Could Bonsai go below 1 bit per weight?</b></summary>

In principle yes, via vector quantization, sparsity or pruning; in practice the 1-bit Bonsai line already shows a sizable quality cost, and decoders for sub-1-bit codes are slow. The Shannon bound for a Gaussian at distortion 0.19 is ≈ 1.2 bits, so going *below* 1 bit means accepting more distortion or exploiting non-Gaussian structure.

</details>

---

◀ [18 · Innovations in Bonsai](18-Innovations-in-Bonsai) · **Next ▶** [20 · Deployment Guide for Low-End Machines](20-Deployment-Guide-Low-End)
