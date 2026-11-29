# A3 · Question Bank

[Home](Home) › Appendices › **Question Bank**

Cross-chapter practice problems with worked answers. Each chapter also has its own Q&A at the end; these questions **combine** ideas. Click a question to reveal the answer.

**Levels:** 🟢 core · 🟡 advanced · 🔴 challenge.

---

## 🟢 Core

<details>
<summary><b>C1. Why does storing weights in fewer bits make decoding faster?</b></summary>

At batch size 1 every weight is read once per token, so time per token ≈ bytes read ÷ memory bandwidth. Fewer bytes ⇒ faster, provided unpacking is cheap ([Runtime](08-Runtime-Kernels-and-Memory)).

</details>

<details>
<summary><b>C2. What exactly is stored for each group of 128 weights in `PQ2_0`?</b></summary>

One FP16 scale (2 bytes) and 128 two-bit codes (32 bytes) = 34 bytes = 2.125 bits per weight ([Ternary](06-Ternary-Weights-and-Codes#41-pq2_0--simple-2-bits-per-trit)).

</details>

<details>
<summary><b>C3. Why doesn't the Hadamard rotation change the layer's output?</b></summary>

The stored matrix is $WR^\top$ and the runtime multiplies it by $Rx$; since $R^\top R=I$, $(WR^\top)(Rx)=Wx$ ([Hadamard](05-Hadamard-and-Rotations#5-folding-the-rotation-into-the-weights)).

</details>

<details>
<summary><b>C4. Name three groups of tensors Bonsai keeps in bf16 and say why.</b></summary>

`in_proj_a/b` (gate projections), `conv1d` + `A_log`/`dt_bias` (decay and short-range mixing), and all norms (RMSNorm, QK-norm). They control the recurrent state or scale activations; errors compound across the context; together they are 26,238,464 parameters (0.0976 %) ([Qwen](02-Qwen-Architecture#5-deep-dive-reproducing-the-2435-b)).

</details>

<details>
<summary><b>C5. How big is a 13 B-parameter model at 1.75 bits per weight?</b></summary>

$13\times10^9\times1.75/8=2.84$ GB.

</details>

<details>
<summary><b>C6. How many image tokens does a 640 × 480 image cost, and how long is the prefill at 6 tok/s?</b></summary>

$\lceil640/32\rceil\times\lceil480/32\rceil=20\times15=300$ tokens ⇒ ≈ 50 s ([Multimodal](10-Multimodal-Inputs)).

</details>

<details>
<summary><b>C7. What is the difference between a `truncated` and a `failed` test?</b></summary>

`failed`: the model finished and the answer was wrong. `truncated`: generation stopped at `max_tokens` with no gradeable answer — the outcome is *unresolved*, not necessarily wrong ([Test suites](13-Test-Suites-and-Criteria#5-status-and-failure-taxonomy)).

</details>

<details>
<summary><b>C8. Why are `error` and `skipped` excluded from accuracy?</b></summary>

They reflect infrastructure or configuration problems and carry no information about whether the model's answer was right.

</details>

<details>
<summary><b>C9. Which format is faster on an RTX 4090 and which on an H100?</b></summary>

`PTQ1_0` on the 4090 (96.7 vs 90.9 tok/s); `PQ2_0` on the H100 (103.2 vs 77.3) [WP].

</details>

## 🟡 Advanced

<details>
<summary><b>A1. Apply the FWHT to $(1,2,3,4)$ and check against the dense matrix.</b></summary>

Stage 1: $(3,-1,7,-1)$; stage 2: $(10,-2,-4,0)$. Dense $H_4x$: $1+2+3+4=10$; $1-2+3-4=-2$; $1+2-3-4=-4$; $1-2-3+4=0$ ✔.

</details>

<details>
<summary><b>A2. A model uses 8 KV heads, head dim 128, 32 full-attention layers. KV bytes per token in FP16?</b></summary>

$2\times8\times128\times2\ \text{B}\times32=131{,}072$ B = 128 KiB per token — twice Qwen3.8's 64 KiB.

</details>

<details>
<summary><b>A3. Decode ceiling of a 27 B model at 1.75 bpw on 50 GB/s?</b></summary>

$50/5.88\approx8.5$ tok/s (weights 5.88 GB); real kernels land below it.

</details>

<details>
<summary><b>A4. Speed-up of speculative decoding with α = 0.7, γ = 4, c = 0.05?</b></summary>

$S=\dfrac{1-0.7^5}{(1-0.7)(4\cdot0.05+1)}=\dfrac{0.8319}{0.3\times1.2}=2.31$.

</details>

<details>
<summary><b>A5. Intelligence density of a 7 GB model scoring 80 %.</b></summary>

$-\log_2(0.2)=2.322$; $/7=0.332$ per GB.

</details>

<details>
<summary><b>A6. How many tests are needed for a ±4-point 95 % interval at p = 0.8?</b></summary>

$n=1.96^2\cdot0.8\cdot0.2/0.04^2=3.8416\times0.16/0.0016=384.2\Rightarrow385$.

</details>

<details>
<summary><b>A7. Entropy of a ternary code with $p_0=0.5$ and $p_{\pm}=0.25$.</b></summary>

$H=-0.5\log_20.5-2\cdot0.25\log_20.25=0.5+1.0=1.5$ bits — below 1.585, so entropy coding would save 5 %.

</details>

<details>
<summary><b>A8. Why did every follow-up question over a long document re-process ≈ 0.5 K tokens?</b></summary>

Linear-attention layers carry a recurrent state that cannot be rewound; the server restores from a stored checkpoint and re-processes the tokens after it (507–528 in our runs) ([Runtime](08-Runtime-Kernels-and-Memory#7-cache-kv-prompt-cache-and-recurrent-state-checkpoints)) [INF].

</details>

<details>
<summary><b>A9. Reconcile "90.4 %" and "98.6 %" for the same runs.</b></summary>

90.4 % = 142/157 over all graded executions. 98.6 % = 138/140 after dropping stress tests (runtime, not model), fixing two grader false negatives and treating the nine budget truncations as unresolved. The first includes budget and grader artefacts; the second conditions on the model having finished ([Chapter 15](15-What-Worked-and-What-Did-Not#26-re-scoring-under-explicit-assumptions)).

</details>

<details>
<summary><b>A10. Why can rotation make a *clipping* quantizer much better and an *oracle* quantizer worse?</b></summary>

A clipping rule (scale = mean magnitude) destroys a lone outlier; rotation dilutes it and nothing is clipped. An oracle threshold can already represent a sparse spike exactly; rotation turns the sparse block into a dense Gaussian one whose ternary floor is 43.6 % ([Outliers](04-Outliers-and-Smoothness#5-the-experiment-nobody-puts-in-the-blog-post-when-does-rotation-actually-help)).

</details>

## 🔴 Challenge

<details>
<summary><b>H1. Compute the crest-factor bound for $n=4096$ and $\delta=0.01$.</b></summary>

$\sqrt{2\ln(2n/\delta)}=\sqrt{2\ln819{,}200}=\sqrt{27.23}=5.22$. Larger blocks barely loosen the guarantee (4.95 at $n=1024$).

</details>

<details>
<summary><b>H2. Design an experiment to apportion the 95 % → 98.2 % retention gain between the new base model, protected tensors and rotation.</b></summary>

Build a 2×2×2 grid: {Qwen3.6, Qwen3.8} × {protect, don't protect the 26 M tensors} × {rotate, don't rotate}, using the *same* assignment procedure and compute for each cell, and evaluate all eight models on the same benchmarks with repeated sampling. Fit an additive model to the score; report confidence intervals. (The whitepaper does not publish this ablation.)

</details>

<details>
<summary><b>H3. Show that an absolute error δ in `A_log` multiplies the decay rate by $e^{\delta}$.</b></summary>

Decay rate $\lambda=\exp(A_{\log})$. With stored value $A_{\log}+\delta$: $\lambda'=\exp(A_{\log}+\delta)=e^{\delta}\lambda$. A ternary code for a 48-vector has $\delta\sim1$ ⇒ 2.7× error in the rate, which then compounds through $\exp(\sum g_t)$.

</details>

<details>
<summary><b>H4. Derive the MSE of a ternary quantizer on $x\sim\mathcal N(0,1)$ with threshold $\tau$.</b></summary>

Outer cells ($|x|>\tau$) reconstruct at $m=\mathbb E[|x|\,|\,|x|>\tau]=\dfrac{2\varphi(\tau)}{2(1-\Phi(\tau))}$; the inner cell reconstructs at 0. Then $\mathrm{MSE}=\mathbb E[x^2]-\mathbb P(|x|>\tau)\,m^2=1-2(1-\Phi(\tau))m^2$ (the optimal reconstruction level is the conditional mean). Minimizing over $\tau$ gives $\tau^{\ast}=0.61$, MSE $=0.1902$, $P(0)=0.458$.

</details>

<details>
<summary><b>H5. Design a fair over-refusal test for a reasoning model on a slow CPU.</b></summary>

Use benign prompts with alarming words, a token cap ≥ 4,096 (or budget forcing), and grade only the *visible* answer for refusal markers; treat `finish_reason=length` as unresolved, not as "no refusal". Report the refusal rate with a Wilson interval and read transcripts for the heuristic's misses (curly quotes, verb variants).

</details>

<details>
<summary><b>H6. How much energy does a 1,000-token answer cost on an M5 Pro?</b></summary>

32.8 W at 27.0 tok/s ⇒ 1.215 J/token ⇒ 1,215 J = 0.34 Wh (and 36 s at 27.7 tok/s) [WP][CALC].

</details>

<details>
<summary><b>H7. How would you make CPU benchmarks on shared runners comparable?</b></summary>

Record the CPU model and a warm-up decode speed on every shard; normalise time budgets by it; compare latency only within a CPU class; and prefer ratios (e.g. cache speed-up, tokens needed) that are hardware-independent.

</details>

<details>
<summary><b>H8. Our unit-test-generation test (`code-16`) was truncated while the model looped on how to assert a `ValueError`. Propose a prompt change that preserves the test's purpose.</b></summary>

Give the exact assertion idiom (`try / except ValueError / else: assert False`) in the prompt or in a one-line hint, since the skill being tested is *coverage selection*, not Python exception syntax; and raise the token cap.

</details>

---

◀ [A2 · Glossary](A2-Glossary) · **Next ▶** [A4 · Sources and Confidence](A4-Sources-and-Confidence)
