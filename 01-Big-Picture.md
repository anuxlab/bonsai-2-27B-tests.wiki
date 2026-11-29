# 01 · Big Picture

[Home](Home) › Part I — The model › **Big Picture**

**In this chapter:** the problem Bonsai solves · the family timeline · headline results · what is open and what is closed · how all the pieces fit together.

---

## 1. The problem: a 27 B model does not fit

A weight stored in 16 bits costs 2 bytes, so a 27-billion-parameter model is a **~54 GB** file. A typical laptop has 16 GB of memory. The usual remedy is quantization — storing each weight in fewer bits — but:

| Build | Size | Fits in 16 GB? | Quality on hard tasks |
|---|---|---|---|
| FP16 | 53.8 GB | no | baseline (85.4 average) |
| 4-bit (Q4_K_XL) | 17.6 GB [WP] | no (and no room for context) | near baseline |
| 2-bit (IQ2_XXS) | 7.3 GB [WP] | yes | **75.2 average**; AIME26 falls to 78.6 and LiveCodeBench to 70.05 [WP][ART] |
| **Ternary Bonsai 2** | **5.93 GB** [WP] | **yes** | **83.9 average** (98.2 % of baseline) |

The interesting fact is the third row: a conventional 2-bit build *loads fine and reads fine* but quietly loses 16 points on hard reasoning. Whitepaper: *"Long context reasoning and coding deteriorate first, while surface fluency and short tool calls retain high performance… the failure is easy to miss in casual testing and expensive to discover in production."* [WP] — which is exactly why this wiki also documents an **evaluation pipeline**: casual tests would not have told us anything.

## 2. The Bonsai family timeline

| Date | Release | Idea |
|---|---|---|
| 31 Mar 2026 | **1-bit Bonsai 8B** | binary weights {−1, +1}, one FP16 scale per 128 weights (`Q1_0`, 18 bytes / 128 weights = 1.125 bpw ⇒ ≈ 1.15 GB) [DEMO][CALC] |
| 16 Apr 2026 | **Ternary Bonsai 1.7B / 4B / 8B** | ternary {−1, 0, +1}, group 128, 2-bit container (`Q2_0`, 2.125 bpw) [DEMO] |
| Jul 2026 | **Bonsai 27B** (1-bit and ternary) | first hybrid-attention model; kept ≈ 95 % of baseline [ART] |
| **17 Sep 2026** | **Bonsai 2 27B** (this wiki) | rotated basis, selected full-precision tensors, `PTQ1_0` dense packing, 98.2 % retention [WP][ART] |
| Oct 2026 | **Bonsai 2 small** (2B / 4B / 9B) | smaller sizes with multi-token-prediction head and speculative-decoding drafters [DEMO] |

Each step added one mathematical idea: *shared scales* (1-bit), *a third level* (ternary), *hybrid-attention kernels* (27B), *rotation + protected tensors* (Bonsai 2).

## 3. Headline results (from PrismML, thinking mode, xhigh effort) [WP]

| Category | Qwen3.8-27B FP16 | **Ternary Bonsai 2** | Qwen3.6-27B FP16 |
|---|---|---|---|
| Agentic / tool calling | 79.74 | **77.57** | 80.05 |
| Coding | 82.17 | **81.58** | 82.57 |
| Math | 97.06 | **96.57** | 94.64 |
| Knowledge & reasoning | 86.66 | **83.95** | 84.71 |
| Instruction following | 81.25 | **82.66** | 74.53 |
| Vision | 81.64 | **78.59** | 79.82 |
| **Overall (20 benchmarks)** | **85.4** | **83.9** | **83.6** |

Two long-horizon agent benchmarks sit outside the average: **Terminal-Bench 2.1: 52.8 vs 69.7** and **SWE-bench Verified: 60.8 vs 80.6** — "roughly three quarters" of full precision [WP]. So "98.2 %" is a ratio of *averages*; on the hardest agentic work the gap is larger. [ART] stresses the same point: *score the category that matches your workload.*

## 4. What is open and what is closed

| Layer | Status |
|---|---|
| Weights (GGUF, MLX) | **open** download |
| Storage formats `PQ2_0`, `PTQ1_0` | **documented**; implemented in PrismML's llama.cpp fork (not mainline) [DEMO][ART] |
| Rotation `R = H S / √n`, n = 1024 | **published**; reproducible from prior work (QuIP#, QuaRot) [WP][ART] |
| Which tensors stay in full precision | **published** (Table 2, exactly 26,238,464 parameters) [WP] |
| **How ternary codes and scales are chosen** | **not published** [ART] — a PTQ search? quantization-aware training? distillation? unknown |
| Training data / compute | not published |
| Evaluation protocol | **published** (EvalScope + vLLM on H100, sampled with top-p 0.95 / top-k 20 and each model's recommended temperature, 32 K–82 K output budgets) [WP] |

> **Why this matters for the rest of the wiki.** In [Recipe step by step](07-Compression-Recipe-Step-by-Step) we show with a runnable toy that *rounding* alone leaves a ~43 % per-layer error floor for ternary weights. Reaching 98 % benchmark retention therefore requires a much stronger assignment stage than rounding — and that stage is the closed part.

## 5. How the pieces fit

```mermaid
flowchart LR
  A["Qwen3.8-27B FP16<br/>53.8 GB, hybrid attention"] --> B["keep 26.2 M sensitive<br/>params in bf16"]
  A --> C["rotate weights<br/>blockwise Hadamard n=1024"]
  C --> D["ternary codes {-1,0,+1}<br/>FP16 scale per 128"]
  D --> E["pack: PQ2_0 7.25 GB<br/>PTQ1_0 5.93 GB"]
  B --> F["GGUF file"]
  E --> F
  F --> G["fused low-bit kernels<br/>+ activation FWHT"]
  G --> H["27.7 tok/s on a laptop"]
  V["vision tower<br/>HQQ 4-bit, 0.63 GB"] --> F
```

## 6. Four numbers to remember

1. **1.585** = log₂ 3, the information in one ternary weight.
2. **1.71 / 1.76 / 2.16** bits per weight = ideal / PTQ1_0 / PQ2_0 (whitepaper), and our script reproduces them: 1.71, 1.764, 2.139 [CALC].
3. **1024** = the block size of the Hadamard rotation; it divides the hidden size 5120 five times.
4. **98.2 %** = 83.9 / 85.4, retention of the average benchmark score.

---

## Questions and answers

<details>
<summary><b>Q1. Why isn't a plain 2-bit build good enough?</b></summary>

A shared scale per group must stretch to cover the largest weight in the group. Small weights then fall into the "zero" bin and vanish. The loss is concentrated in a handful of weights that matter for hard reasoning, so averages look fine but AIME or LiveCodeBench collapse (78.6 and 70.05 for IQ2_XXS versus 95.83 and 90.07 for Bonsai) [WP]. See [Outliers and Smoothness](04-Outliers-and-Smoothness).

</details>

<details>
<summary><b>Q2. Is "98.2 % retention" the same as "98.2 % as accurate"?</b></summary>

No. It is the ratio of two averages (83.9 / 85.4) across 20 benchmarks. Individual categories differ (vision 78.59 vs 81.64; SWE-bench Verified 60.8 vs 80.6), and benchmark scores are not probabilities of being right on *your* task. See [Metrics](11-Metrics-and-Intelligence-Density).

</details>

<details>
<summary><b>Q3. Which parts of Bonsai can I reproduce myself?</b></summary>

The rotation, the block structure, the packing formats and the kernels' *design* are reproducible from the whitepaper plus prior art. The ternary-assignment procedure and the training data are not published, so an open re-implementation would match the *format* but not necessarily the *quality*.

</details>

<details>
<summary><b>Q4. Why does the whitepaper call PQ2_0 "2-bit" if it is 2.16 bits per weight?</b></summary>

Each ternary weight occupies a 2-bit slot (one of four codes is unused), plus 16 bits of scale per 128 weights: $2 + 16/128 = 2.125$ bits, and the few full-precision tensors lift the all-parameter average to ≈ 2.14–2.16 [CALC][WP]. "2-bit" names the slot width, not the average.

</details>

<details>
<summary><b>Q5. What is the single biggest practical limitation today?</b></summary>

Runtime support. Mainline llama.cpp cannot read `PQ2_0`/`PTQ1_0`; you need PrismML's fork (our CI downloads its release tarball) or the MLX loader [ART][DEMO]. Rotation overhead on the critical path at batch size 1 is the main remaining speed lever [WP].

</details>

---

◀ [Home](Home) · **Next ▶** [02 · Qwen Architecture](02-Qwen-Architecture)
