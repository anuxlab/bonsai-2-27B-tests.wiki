# 07 · The Compression Recipe, Step by Step

[Home](Home) › Part II — Mathematics › **The Recipe, Step by Step**

**In this chapter:** the complete path from a 53.8 GB FP16 checkpoint to a 5.93 GB file, one stage at a time — what is done, **why**, the math, **what PrismML has published and what it has not** — followed by a runnable toy and an honest account of what is reproducible.

> **Reading guide.** Stages 1, 2, 3, 5, 6, 7, 8, 9 are documented in the whitepaper or demo. **Stage 4 (choosing the ternary codes) is not** [ART]. For stage 4 we give the standard candidate methods, labelled [BG], and our reasoning about which is plausible, labelled [INF].

---

## 1. Overview and size ledger

```mermaid
flowchart TB
  S0["0 · Base model<br/>Qwen3.8-27B FP16, 53.79 GB"] --> S1["1 · Tensor inventory<br/>protect 26.2 M params in bf16"]
  S1 --> S2["2 · Choose rotation<br/>R = H S / sqrt n, n = 1024"]
  S2 --> S3["3 · Rotate weights offline<br/>W' = W R^T per 1024-block"]
  S3 --> S4["4 · Ternary assignment (UNPUBLISHED)<br/>codes t in {-1,0,+1}, FP16 scale / 128"]
  S4 --> S5["5 · Pack<br/>PQ2_0 / PTQ1_0 / MLX"]
  S1 --> S5
  S6["6 · Vision tower<br/>HQQ 4-bit, separate mmproj"] --> S7
  S5 --> S7["7 · GGUF + runtime metadata<br/>rotation declared, no weights added"]
  S7 --> S8["8 · Fused low-bit kernels<br/>+ activation FWHT"]
  S8 --> S9["9 · Evaluate<br/>EvalScope + vLLM, xhigh & medium"]
```

| After stage | Representation | Size (language model) | bits / weight |
|---|---|---|---|
| 0 | FP16 / bf16 | 53.79 GB | 16.00 |
| 1–4 (ideal) | ternary + FP16 scale / 128, protected tensors bf16 | **5.80 GB** | 1.72 [WP] |
| 5 (`PTQ1_0`) | 28 B per 128 weights | **5.93 GB** | 1.76 [WP] |
| 5 (`PQ2_0`) | 34 B per 128 weights | **7.25 GB** (our downloaded file: 7.206 GB) | 2.16 [WP][OURS] |
| 6 (extra file) | vision tower, HQQ 4-bit | +0.63 GB | — [WP Table 4] |

Our reconstruction: $(26.896\text{ B}-26.24\text{ M})\times1.75/8+26.24\text{ M}\times2\text{ B}=5.93\text{ GB}$ ✔ — i.e. the whitepaper's `PTQ1_0` figure is *exactly* "28 bytes per block on the ternary tensors, plus 52 MB of bf16" [CALC].

## 2. The lineage: how each release added one idea

| Release | New ingredient | What it fixed |
|---|---|---|
| 1-bit Bonsai (8B) | binary $\pm1$ + FP16 scale per 128 | proved end-to-end low-bit on a dense model [DEMO] |
| Ternary Bonsai (1.7B–8B) | add the 0 level (`Q2_0`, 2.125 bpw) | recovers accuracy at +0.6 bit [DEMO] |
| Bonsai 27B | **hybrid-attention kernels** (Qwen3.6-27B base) | first 27 B; ≈ 95 % retention [ART] |
| **Bonsai 2 27B** | **rotated basis · protected tensors · `PTQ1_0` · Qwen3.8 base** | 98.2 % retention; the whitepaper does *not* split the 95 → 98.2 gain between these causes [ART] |

## 3. Stage by stage

### Stage 0 — Pick a base model whose structure suits compression

*What:* Qwen3.8-27B (hybrid attention, 64 blocks) [WP]. *Why:* 99.9 % of its language-model parameters sit in large dense matrices; its fragile control tensors are tiny; its constant-size recurrent state keeps context memory small ([Qwen Architecture](02-Qwen-Architecture)). *Check:* count parameters per tensor type before touching anything — ours reproduces 24.35 B + 2.54 B exactly [CALC].

### Stage 1 — Inventory tensors and protect the fragile ones

*What:* hold **26,238,464 parameters (0.0976 %, 52 MB at bf16)** above the low-bit representation — "neither rotated nor quantized" [WP §2.2]: `in_proj_a/b` (5120×48 per DeltaNet layer), `conv1d` (10240×4), `A_log`, `dt_bias`, gated-norm weights, all RMSNorms, QK-norms.
*Why:* the first three control the recurrence's **decay and write gates**; errors there are applied *every token for the whole context* and compound ([why](09-Hybrid-Attention-Math#5-why-the-small-state-path-tensors-stay-in-full-precision)). The previous release ternarized them [WP][ART].
*Cost/benefit:* +0.01 bit per weight (1.71 → 1.72) for protecting the control path.

### Stage 2 — Choose the rotation

*What:* $R=\tfrac1{\sqrt n}H_nS$ with $n=1024$ and a fixed sign diagonal $S$ [WP §2.4]; block-diagonal across the input dimension. *Why:* bound every block's crest factor at ≈ 5 whatever the weights look like ([Hadamard](05-Hadamard-and-Rotations#7-a-worst-case-guarantee-on-outliers)); make every group of 128 statistically alike so one rule and one cheap scale work everywhere. *Check:* orthogonality $RR^\top=I$ (we verify to $10^{-13}$) [CALC].

### Stage 3 — Rotate the weights, offline, once

For each weight matrix $W\in\mathbb R^{d_{\text{out}}\times d_{\text{in}}}$ and each 1024-wide input block $b$:

$$
W'_{(b)}=W_{(b)}\,R^\top
$$

*Why:* the layer computes $Wx=(WR^\top)(Rx)$ exactly. *Check:* $\max|Wx-W'(Rx)|\approx10^{-13}$ before quantization [CALC]. Anything quantized *after* this point lives in the rotated basis; the file stores $W'$-ternary.

### Stage 4 — Assign ternary codes and scales (the unpublished stage)

*What:* turn each 128-weight group of $W'$ into $(s_g,t)$ with $t\in\{-1,0,1\}^{128}$.
*What is published:* the format ($\hat w=s_gt_i$, FP16 scale, group 128) [WP §2.1]. *Not published:* the objective, the optimizer, any calibration or training data [ART].

Candidate families (all standard in the literature [BG]):

| Family | Objective | Cost | Expected ceiling |
|---|---|---|---|
| **(a) Rounding with optimal group scale** | $\min_{s,t}\lVert w-st\rVert ^2$ per group (closed form, [Chapter 6](06-Ternary-Weights-and-Codes#3-the-optimal-ternary-quantizer-for-one-group)) | seconds | per-layer error ≥ 43.6 % on Gaussian data |
| **(b) Error-compensating PTQ** (GPTQ-style) | $\min_{\hat W}\lVert (W-\hat W)X\rVert _F^2$, columns quantized in turn with the Hessian $H=XX^\top$ used to update the remaining columns | GPU-hours | better than (a); still limited at ~1.6 bits |
| **(c) QAT / distillation** | $\min_{W,s}\ \mathrm{KL}\big(p_{\text{teacher}}\,\Vert\,p_{\text{student}}\big)$ with straight-through gradients through the ternarizer | large GPU budget | best; can *reshape* the weights to be ternary-friendly |
| **(d) Hybrid** | (b) to initialize, (c) to repair | both | — |

**[INF] Which is plausible?** See [§5](#5-why-rounding-alone-cannot-be-the-whole-story): our numbers say (a) cannot deliver 98 % retention; the result needs (b)–(d). We do not know which PrismML uses.

### Stage 5 — Pack the codes

*What:* write `PQ2_0` (34 B / block) and/or `PTQ1_0` (28 B / block) ([Ternary codes](06-Ternary-Weights-and-Codes#4-how-the-codes-are-packed-into-bytes)); the MLX package uses a 36-B block with a redundant bias (8.49 GB total with the full-precision vision tower) [WP]. *Check:* round-trip exactness and sizes — verified with our illustrative packers (`figures/pack_demo.py`, 1000 random blocks) [CALC].

### Stage 6 — Treat the vision tower separately

The 27-block, 0.47 B vision encoder is *not* ternarized. GGUF ships it as an `mmproj` file in **HQQ 4-bit (0.63 GB in a Q8_0 container)**, with a BF16 reference at 0.93 GB; MLX keeps it in full precision [WP Table 4]. Text-only inference never loads it ([Multimodal](10-Multimodal-Inputs)).

### Stage 7 — Declare the rotation in the file

The rotation costs **no storage and no weight traffic** — the file declares it as metadata and the runtime applies it to each activation [ART]. *Failure mode:* a runtime that ignores the declaration multiplies rotated weights by unrotated activations and produces garbage from the first token (120–137 % error in our toy).

### Stage 8 — Run it with kernels that keep the savings

Custom kernels read packed trits and apply group scales **inside** the matrix multiply on Metal and CUDA; activations and "numerically sensitive operations remain in higher precision"; a fused sign-flip + block FWHT precedes each folded matmul [WP §3, §A]. Mainline llama.cpp cannot read these formats; PrismML's fork is required [ART][DEMO] (our CI downloads `prism-b10777-e3de715`; the demo now pins a newer build).

### Stage 9 — Evaluate honestly

20 benchmarks, thinking mode, EvalScope + vLLM on H100; reasoning effort **xhigh** (headline) and **medium** (appendix); sampled (not greedy) with top-p 0.95, top-k 20 and each model's recommended temperature; output budgets 32 K–82 K tokens; code scored by sandboxed pass@1 [WP §4, App. B]. Results and intelligence density in [Metrics](11-Metrics-and-Intelligence-Density).

## 4. A runnable toy

`figures/toy_pipeline.py` implements stages 2, 3, 5 and a *rounding-only* stage 4 on a synthetic layer (128 × 2048), then measures the **output** error of $\hat W$ against $W$ on random activations:

```python
R  = hadamard(1024) * S / 32                       # stage 2: R = H S / sqrt(n)
Wr = concat([W[:, i:i+1024] @ R.T for i in range(0, 2048, 1024)], axis=1)   # stage 3
Wq = quantize_groups_of_128(Wr, ternary_quantizer)                             # stage 4 (rounding only!)
y  = Wq @ concat([R @ x[i:i+1024] for i in range(0, 2048, 1024)])              # stage 8: rotate x online, then multiply
```

| Scenario | Output error, rounding-only ternary, **with** rotation (absmean / oracle) |
|---|---|
| Gaussian weights | 51.2 % / 43.3 % |
| sparse weight outliers | 43.6 % / 38.1 % |
| massive activation channels | 51.9 % / 44.1 % |
| both | 51.5 % / 46.7 % |

Size of that layer: FP16 512 KiB → `PQ2_0` 68 KiB → `PTQ1_0` 56 KiB [CALC]. Full tables, including the no-rotation runs, are in [Outliers](04-Outliers-and-Smoothness#toy-layer-results).

## 5. Why rounding alone cannot be the whole story

1. **A floor.** Even with the *optimal* threshold, ternary rounding of Gaussian data keeps 43.6 % relative error per layer ([Quantization](03-Quantization-Fundamentals#4-how-good-can-a-quantizer-be-information-theoretic-limits)); our toy measures 43–51 % *output* error. A 64-block network composed of such layers would not be expected to retain 98 % of benchmark quality unless later stages compensate. [INF]
2. **Evidence from a rival.** `IQ2_XXS` — a mature, calibrated, importance-weighted 2-bit scheme — spends *more* bits (≈ 2.2 vs 1.76) and retains only **88.4 %** (75.2 vs 85.4; the whitepaper's table lists 88.4 %, computed from unrounded averages — the rounded values give 88.1 %) [WP]. A method that spends fewer bits and retains 98.2 % must be doing something qualitatively stronger. [INF]
3. **PrismML's own framing.** The article stresses that "rotation makes the weights easy to round" but that the assignment method is unpublished — "the rotation itself can be reproduced from public work; the full model can't" [ART].
4. **Attribution gap.** The whitepaper does not apportion the 95 % → 98.2 % improvement between the new base model, the protected tensors and the rotation [ART]; that is an open question for anyone trying to replicate it.

> The honest summary: **rotation + ternary format + protected tensors are the visible, reproducible parts; the quality comes from an additional, undisclosed optimization of the codes.**

## 6. What can and cannot be reproduced

| Stage | Reproducible from public material? | How |
|---|---|---|
| 0 base model | ✔ | Qwen3.8-27B is open |
| 1 protected tensors | ✔ | Table 2 lists them (exact count 26,238,464) |
| 2–3 rotation and folding | ✔ | Hadamard + signs; QuIP#/QuaRot recipes |
| 4 ternary assignment | ✖ (format ✔, objective ✖) | you can build (a)–(d), but quality is not guaranteed to match |
| 5 packing | ✔ (sizes) / partial (bit order) | our packers match sizes; use the fork's code for exact layout |
| 6 vision tower | partial | HQQ is open; exact config unpublished |
| 8 kernels | partial | design described; fork is open source |
| 9 evaluation | ✔ | EvalScope + vLLM; but cost is high (see [Why only these tests](16-Why-Only-These-Tests)) |

---

## Questions and answers

<details>
<summary><b>Q1. List the stages in order and say which one is unpublished.</b></summary>

Base model → tensor inventory (protect 26.2 M) → choose rotation (n=1024, signs) → rotate offline → **assign ternary codes and scales (unpublished)** → pack (PQ2_0/PTQ1_0/MLX) → vision tower separately → declare rotation → fused kernels with online FWHT → evaluate.

</details>

<details>
<summary><b>Q2. Reconstruct the 5.93 GB from first principles.</b></summary>

Ternary tensors: $(26.896\text{ B}-26.24\text{ M})\times28\text{ B}/128\text{ weights}=5.876$ GB. Protected bf16: $26.24\text{ M}\times2=0.0525$ GB. Total 5.929 GB ≈ 5.93 GB [CALC].

</details>

<details>
<summary><b>Q3. Why must the rotation be applied to activations at inference?</b></summary>

The stored weights are $W R^\top$. Only $(WR^\top)(Rx)=Wx$ recovers the original layer output; skipping $Rx$ computes $WR^\top x$, an unrelated vector.

</details>

<details>
<summary><b>Q4. What evidence suggests the code assignment is stronger than plain rounding?</b></summary>

(i) Plain ternary rounding has a ≥ 43.6 % per-layer error floor on bell-shaped weights (our toy: 43–51 % output error); (ii) a calibrated 2.2-bit baseline retains only 88.4 % while Bonsai at 1.76 bits retains 98.2 % [WP]; so the assignment must exploit calibration, error compensation or training. This is an inference, not a disclosure.

</details>

<details>
<summary><b>Q5. Why keep `in_proj_a/b`, `conv1d`, `A_log`, `dt_bias` in bf16?</b></summary>

They set the recurrent state's decay and write strength and short-range mixing. Their errors act on every token and compound across the context; they are only 0.0976 % of parameters, so protecting them costs 52 MB.

</details>

<details>
<summary><b>Q6. What would an open re-implementation of Bonsai look like, and what could differ?</b></summary>

Rotate (stages 2–3), run error-compensating or QAT-based assignment (stage 4 option b–d), pack with the fork's formats, evaluate. It would match the *format* and sizes; the achieved quality would depend entirely on the stage-4 method and compute.

</details>

---

◀ [06 · Ternary Weights and Codes](06-Ternary-Weights-and-Codes) · **Next ▶** [08 · Runtime, Kernels and Memory](08-Runtime-Kernels-and-Memory)
