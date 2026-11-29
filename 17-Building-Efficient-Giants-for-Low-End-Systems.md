# 17 · Building Efficient Giants for Low-End Systems

[Home](Home) › Part IV — Engineering and what comes next › **Building Efficient Giants**

**In this chapter:** how one would design a high-parameter model that runs on weak hardware — the **memory and speed equations**, the five levers, a **capacity calculator**, a 13-step playbook with typical gains and risks, and how Bonsai applies each step.

> Everything here is a general engineering method [BG] illustrated with Bonsai's published choices [WP][ART] and our measurements [OURS]. It is not a description of PrismML's internal process, which is not public.

---

## 1. Core ideas

A "low-end system" is limited by three numbers:

| Limit | Symbol | Typical value |
|---|---|---|
| memory capacity | $M$ | 8–32 GB |
| memory bandwidth | $\beta$ | 20–200 GB/s (our CI: 8–22 GB/s; M5 Pro: ≈ 200 GB/s) |
| compute | $\pi$ | rarely binding at batch 1 |

A model with $N$ parameters at $b$ bits per weight must satisfy two inequalities:

$$
\underbrace{\frac{Nb}{8}+M_{\text{KV/state}}(T)+M_{\text{act}}+M_{\text{rt}}}_{\text{must fit}}\;\le\;M
\qquad\text{and}\qquad
v_{\text{tok/s}}\;\lesssim\;\frac{\beta}{\,Nb/8+B_{\text{KV/state}}\,}
$$

**Capacity** is set by *total* bytes; **speed** by the bytes *read per token*. Every technique below attacks one of them. The art is increasing **quality per byte** — Bonsai's "intelligence density" ([Metrics](11-Metrics-and-Intelligence-Density)).

## 2. The five levers

| Lever | Attacks | Mechanism | Typical gain | Typical risk |
|---|---|---|---|---|
| **Weight bits** $b$ | capacity and speed | quantization (4 → 2 → 1.6 bit) | 4–10× smaller | outliers, accuracy collapse on hard tasks |
| **Context memory** | capacity at long context | hybrid/linear attention, GQA, KV quantization | 4–24× smaller cache | exact-recall loss; prefix reuse complexity |
| **Active bytes per token** | speed | mixture-of-experts, layer skipping, speculative decoding | 2–10× fewer bytes per token or tokens per pass | capacity unchanged (MoE); acceptance-rate dependence |
| **Tokens generated** | latency | reasoning-effort control, shorter chains, budget forcing | up to ≈ 2–5× lower latency on reasoning workloads | accuracy loss if reasoning is cut |
| **Software efficiency** | speed | fused kernels, repacked layouts, NEON/AVX, rotation fusion | 1.5–3× (our CPU used ≈ 8–22 GB/s of what DRAM could deliver) | engineering cost; hardware-specific |

## 3. Capacity calculator

**Max parameters** that fit in RAM $M$ with $R$ GB reserved for OS, KV/state and activations:

$$
\boxed{\,N_{\max}=\frac{8\,(M-R)}{b}\,}
$$

[CALC] (billions of parameters; $b$ = effective bits per weight):

| RAM $M$ | reserve $R$ | ternary (1.76 bit) | 4-bit (4.5) | FP16 |
|---|---|---|---|---|
| 8 GB | 3 GB | **22.7 B** | 8.9 B | 2.5 B |
| 16 GB | 4 GB | **54.5 B** | 21.3 B | 6.0 B |
| 32 GB | 6 GB | **118 B** | 46 B | 13 B |
| 64 GB | 8 GB | **255 B** | 100 B | 28 B |

> **Reality check from our runs.** On a CPU-only 16 GB runner the 7.2 GB file used ≈ 13–15 GB resident, i.e. ≈ 2× its size ([Runtime](08-Runtime-Kernels-and-Memory#5-memory-accounting-what-we-actually-observed)). If a runtime duplicates weights, divide the table by ≈ 2 — a 16 GB CPU machine then tops out near the 27 B class, not 54 B. Always **measure resident memory**, never assume file size.

**Decode ceiling:** $v_{\max}=\beta/(Nb/8)$. A 27 B model at 1.75 bpw (5.9 GB) on a 100 GB/s machine: $\le16.9$ tok/s; our 22 GB/s best-case runner: $\le3.7$ tok/s (measured 3.10); our 8 GB/s worst case: $\le1.4$ (measured 1.12) [CALC][OURS].

**Mixture-of-experts arithmetic.** Memory scales with *total* parameters, speed with *active* parameters. A 30 B-total / 3 B-active MoE at 1.76 bpw needs 6.6 GB of capacity but reads only 0.66 GB per token — 10× less than the dense 27 B ternary model. MoE and ternary storage multiply: capacity from bits, speed from sparsity. (Caveat: expert routing is irregular; fast random access to all experts must be affordable.) [BG][CALC]

## 4. The playbook, step by step

| # | Step | What to do | Output / check |
|---|---|---|---|
| 1 | **Define the envelope** | device RAM and bandwidth, target tok/s, context length, quality bar, *workload mix* (chat vs agent vs code) | numbers, not adjectives |
| 2 | **Budget the bytes** | solve the two inequalities for $N\cdot b$ | e.g. ≤ 6 GB weights ⇒ 27 B at ≤ 1.76 bit |
| 3 | **Choose a cheap-context architecture** | hybrid linear/softmax attention, GQA, sliding windows; compute KV and state per token | KV 64 KiB/token, state ≈ 72 MiB for Qwen3.8 |
| 4 | **Pick the largest strong base that fits** | at a fixed byte budget a *bigger, more aggressively quantized* model usually beats a smaller higher-precision one down to ≈ 2–3 bits [BG]; Bonsai extends that regime to ≈ 1.7 bits | benchmark the FP16 teacher first |
| 5 | **Inventory tensors and protect the fragile** | find tensors whose errors compound or are tiny (norms, gates, decay, embeddings?) and keep them in bf16 | Bonsai: 26.2 M params = 0.0976 % |
| 6 | **Make weights quantizer-friendly** | measure crest factor/kurtosis per tensor; apply fixed orthogonal rotation (Hadamard + signs); fold it | crest ≤ ≈ 5 guaranteed ([Hadamard](05-Hadamard-and-Rotations#7-a-worst-case-guarantee-on-outliers)) |
| 7 | **Choose code and group** | ternary vs 2-bit vs 4-bit; group size $g$ so $b_{\text{eff}}=b+16/g$ fits the byte budget | Bonsai: ternary, $g=128$ ⇒ 1.71 bit |
| 8 | **Optimize the assignment** | RTN → calibrated error-compensating PTQ → QAT/distillation as compute allows; measure per-layer *output* error and end-task quality | the hard part; per-layer floor 43.6 % for ternary rounding |
| 9 | **Co-design format and kernel** | packed layouts that the kernel can unpack cheaply; fused unpack + scale + accumulate; ship two formats if hardware differs | `PQ2_0` vs `PTQ1_0` trade-off |
| 10 | **Compress everything else** | KV cache (4-bit), activations (8-bit), vision/audio encoders (4-bit), embeddings | KV Q4_0: 3.56× |
| 11 | **Cut generated tokens and passes** | reasoning-effort control, budget forcing, speculative decoding (MTP head, drafters) | latency ∝ tokens ÷ speed |
| 12 | **Evaluate at the right budget** | long output limits, per-category, confidence intervals, density *and* tok/s on **target hardware** | avoid truncated "failures" ([Chapter 15](15-What-Worked-and-What-Did-Not)) |
| 13 | **Ship reproducibly** | pinned formats, hashes, runtime version, documented sampling | `config/model.json`-style manifest |

### 4.1 What to watch at each step

* **Step 4** — retention depends on the *category*: Bonsai keeps 99.5 % on math but 75 % on long-horizon coding agents ([Metrics](11-Metrics-and-Intelligence-Density#2-retention-and-what-hides-inside-it)).
* **Step 6** — rotation helps *clipping* quantizers and neutralizes outliers; it does not make Gaussian data cheaper to code ([Outliers](04-Outliers-and-Smoothness#5-the-experiment-nobody-puts-in-the-blog-post-when-does-rotation-actually-help)).
* **Step 8** — the single most expensive and most consequential step; unpublished for Bonsai.
* **Step 9** — a kernel that unpacks poorly can erase the bandwidth saving (`PTQ1_0` is *slower* than `PQ2_0` on H100: 77 vs 103 tok/s [WP]).
* **Step 12** — *our own pipeline* would have scored higher with a larger token cap; evaluation design is part of the engineering.

## 5. Bonsai through the playbook

| Step | Bonsai's choice |
|---|---|
| 2 | ≈ 6 GB weights for 27 B ⇒ 1.7–1.8 bits |
| 3 | Qwen3.8 hybrid backbone: 16/64 layers grow a KV cache |
| 4 | largest open 27 B-class base available |
| 5 | protect 26,238,464 params (DeltaNet control path + norms) |
| 6 | blockwise Hadamard $n=1024$, fixed signs |
| 7 | ternary, FP16 scale per 128 |
| 8 | **undisclosed** |
| 9 | custom CUDA/Metal kernels; `PQ2_0` and `PTQ1_0`; MLX 2-bit package |
| 10 | vision tower HQQ 4-bit; 4-bit KV option |
| 11 | thinking-effort modes; MTP / drafter heads in the small models |
| 12 | 20 benchmarks, 32 K–82 K budgets, density metric |
| 13 | GGUF + MLX releases, whitepaper, demo repo |

## 6. Common failure modes (checklist)

1. **Averages hide collapses** — test hard categories at the real budget.
2. **A format the kernel cannot read fast** — save bytes but lose speed.
3. **Rotation without the matching activation transform** — garbage output (120 %+ error in our toy).
4. **Protecting too little** — recurrence gates/norms quantized; **protecting too much** — wasted bytes.
5. **Measuring file size instead of RAM** — a 7.2 GB file used ≈ 15 GB.
6. **Tiny evaluation budgets for reasoning models** — 26 % of our generation time produced no answer.
7. **Hardware variance** — a 2.8× spread on one runner label.
8. **Unpinned runtime** — formats evolve (the fork has moved past our `b10777`).

---

## Questions and answers

<details>
<summary><b>Q1. A device has 12 GB of RAM and 60 GB/s of bandwidth. Which 27 B build fits, and how fast could it decode?</b></summary>

Reserve ≈ 3 GB ⇒ 9 GB for weights; the 5.9 GB ternary file fits (7.2 GB `PQ2_0` also fits if there is no duplication). Ceiling $60/5.93\approx10$ tok/s; expect lower. A 4-bit build (15 GB) does not fit.

</details>

<details>
<summary><b>Q2. Why does a MoE not solve the *capacity* problem of low-end systems?</b></summary>

Total parameters must still be stored (or fetched from slow storage); MoE reduces bytes *read per token*, not bytes *held*. Combine it with low-bit storage for both.

</details>

<details>
<summary><b>Q3. Why prefer a bigger model at fewer bits over a smaller model at more bits?</b></summary>

For a fixed byte budget, scaling studies find that larger parameter counts retain more capability even when aggressively quantized, until bits fall below ≈ 2–3 bits where naive methods collapse — the regime Bonsai attacks with rotation, protected tensors and (unpublished) optimized assignment [BG][WP].

</details>

<details>
<summary><b>Q4. What is the cheapest way to reduce user-visible latency on a reasoning model?</b></summary>

Generate fewer tokens: reasoning-effort controls, budget forcing, or speculative decoding. Since 81 % of generated text was reasoning in our run, tokens — not bytes per token — dominate wall-clock.

</details>

<details>
<summary><b>Q5. How would you decide between PQ2_0 and PTQ1_0 for a new device?</b></summary>

Benchmark both on the target hardware at your batch size: `PTQ1_0` wins where decode is purely bandwidth-bound and unpacking is cheap (Ada-class GPUs); `PQ2_0` wins where unpacking cost matters (H100, A100, Apple GPUs) [WP].

</details>

---

◀ [16 · Why Only These Tests](16-Why-Only-These-Tests) · **Next ▶** [18 · Innovations in Bonsai](18-Innovations-in-Bonsai)
