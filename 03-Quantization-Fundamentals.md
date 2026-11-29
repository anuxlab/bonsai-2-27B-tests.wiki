# 03 · Quantization Fundamentals

[Home](Home) › Part II — Mathematics › **Quantization Fundamentals**

**In this chapter:** why bytes are the real cost · uniform quantization and its error · group scales and the *effective* bits-per-weight formula · information-theoretic limits · post-training vs quantization-aware methods · a catalogue of formats with exact byte layouts.

---

## 1. Core ideas

A language model is a stack of matrix multiplications $y=Wx$. The weights $W$ are fixed after training. Two facts drive everything in this wiki:

1. **File size** $=\ N\cdot b/8$ bytes for $N$ weights at $b$ bits each.
2. **Decode speed** is limited by how many bytes must be streamed from memory per generated token — at batch size 1 the whole weight file is read once per token ([Runtime](08-Runtime-Kernels-and-Memory)).

So fewer bits per weight help twice: the model *fits*, and it *runs faster*. **Quantization** replaces each real weight by a code from a small codebook plus a shared scale.

> $N=26.896\times10^9$ language-model weights. FP16 ($b=16$): 53.79 GB. At $b=1.76$: 5.92 GB. [CALC]

## 2. Uniform (affine) quantization

For a group of weights with scale $s>0$ and integer zero-point $z$, with $b$ bits ($q\in\{0,\dots,2^b-1\}$):

$$
q=\operatorname{clip}\!\Big(\operatorname{round}\!\big(\tfrac{w}{s}\big)+z,\;0,\;2^b-1\Big),\qquad \hat w = s\,(q-z)
$$

*Symmetric* quantization fixes $z$ at the midpoint (no zero-point stored). Bonsai's ternary weights are symmetric: $\hat w = s\,t$ with $t\in\{-1,0,+1\}$ ([Ternary](06-Ternary-Weights-and-Codes)).

### 2.1 Rounding error

Within a bin of width $s$ the error $e=\hat w-w$ is roughly uniform on $[-s/2,s/2]$ (if the weight distribution is smooth relative to $s$):

$$
\mathbb{E}[e]=0,\qquad \mathbb{E}[e^2]=\frac{1}{s}\int_{-s/2}^{s/2}u^2\,du=\frac{s^2}{12}
$$

If the range $[-A,A]$ is divided into $L=2^b$ bins, $s=2A/L$ and $\mathrm{MSE}=A^2/(3L^2)$. For a signal uniform on $[-A,A]$ (variance $A^2/3$) the signal-to-quantization-noise ratio is

$$
\mathrm{SQNR}=\frac{A^2/3}{A^2/(3L^2)}=L^2=2^{2b}\;\Longrightarrow\;10\log_{10}2^{2b}\approx \mathbf{6.02\,b}\ \text{dB}
$$

— the familiar **"6 dB per bit"** rule. It holds only when the scale is well matched to the data; the next chapter shows what happens when it is not.

### 2.2 From weight error to output error

A layer computes $y_j=\sum_i w_{ji}x_i$. With quantized weights the output error is $\Delta y_j=\sum_i e_{ji}x_i$. If the errors $e_{ji}$ are zero-mean, independent of $x$ and identically distributed,

$$
\mathbb{E}\big[\Delta y_j^2\big]=\sigma_e^2\,\|x\|^2\quad\Rightarrow\quad
\frac{\|\Delta y\|}{\|y\|}\;\approx\;\frac{\|W-\hat W\|_F}{\|W\|_F}
$$

so **relative weight error ≈ relative output error** in the benign case. Our toy experiments confirm this ([Recipe](07-Compression-Recipe-Step-by-Step#4-a-runnable-toy)). It also shows the danger: *error that is correlated with large activations* is not averaged away.

<details>
<summary><b>Check yourself — a 3-bit uniform quantizer vs a 4-bit one: how much SQNR do we lose?</b></summary>

About 6 dB. Each bit removed doubles the step size $s$, which quadruples the noise power ($s^2/12$), i.e. a loss of $10\log_{10}4\approx6.02$ dB per bit (12 dB for 4 → 2 bits).

</details>

## 3. Group scales and the effective bit-width

One FP16 scale for the whole matrix is too coarse; one per weight is too expensive. **Group-wise quantization** shares one scale among $g$ consecutive weights. The cost per weight is

$$
\boxed{\,b_{\text{eff}}=b_{\text{code}}+\frac{b_{\text{scale}}}{g}\,}\qquad
\text{ternary, FP16 scale:}\quad \log_2 3+\frac{16}{g}
$$

| group size $g$ | ternary $b_{\text{eff}}$ [CALC] | trade-off |
|---|---|---|
| 32 | 2.085 | adapts to local range; high overhead |
| 64 | 1.835 | |
| **128** | **1.710** | Bonsai's choice: 0.125 bit overhead |
| 256 | 1.648 | cheaper; outliers hurt more |

Smaller groups track local magnitude better (smaller $A$ per group ⇒ smaller error) but cost more bits. Rotation ([Chapter 5](05-Hadamard-and-Rotations)) makes every group look alike, which is what lets a *large* group (128) work.

## 4. How good can a quantizer be? Information-theoretic limits

For i.i.d. Gaussian weights $w\sim\mathcal N(0,\sigma^2)$, rate–distortion theory gives the best achievable mean-squared error at rate $R$ bits/weight [BG]:

$$
D(R)=\sigma^2\,2^{-2R}
$$

Practical *scalar* quantizers (Lloyd–Max, fixed rate $\log_2 L$) fall short:

| Levels $L$ | rate $R=\log_2L$ | Lloyd–Max MSE (σ=1) [BG] | Shannon bound $2^{-2R}$ [CALC] | gap |
|---|---|---|---|---|
| 2 | 1.000 | 0.3634 | 0.2500 | 1.6 dB |
| **3 (ternary)** | **1.585** | **0.1902** | 0.1111 | 2.3 dB |
| 4 | 2.000 | 0.1175 | 0.0625 | 2.7 dB |
| 8 | 3.000 | 0.0345 | 0.0156 | 3.4 dB |

Reading the ternary row: **the best possible 3-level quantizer of Gaussian weights still has MSE 0.19, i.e. a relative error of $\sqrt{0.19}=43.6\%$** (SQNR 7.21 dB). Our script derives the optimal threshold $t^{\ast}=0.61\sigma$ and finds that 45.8 % of weights quantize to zero [CALC]. This is a *hard floor* for plain scalar rounding; Chapter 7 shows how a real model must work around it.

<details>
<summary><b>Check yourself — why can't we just pick a better threshold to beat 43.6 %?</b></summary>

We already did: the threshold $0.61\sigma$ is the MSE-optimal one for Gaussian data (a 1-D Lloyd–Max solution). Beating it needs a different *kind* of quantizer (vector quantization / trellis codes, error-compensating rounding like GPTQ, or training the network to tolerate the error), not a better scalar threshold.

</details>

## 5. Post-training quantization vs quantization-aware training

| Family | Idea | Examples [BG] | Typical regime |
|---|---|---|---|
| **Round-to-nearest (RTN)** | quantize each weight independently | llama.cpp `Q4_0`, `Q8_0` | ≥ 4 bit |
| **Calibrated PTQ** | use a small calibration set to choose scales/importance or compensate rounding | GPTQ (Hessian-based), AWQ (activation-aware scaling), HQQ (half-quadratic, no calibration data) | 3–4 bit |
| **Incoherence processing** | rotate so weights are well-behaved *before* rounding | QuIP#, QuaRot, SpinQuant | 2–4 bit |
| **QAT / distillation** | train with the quantizer in the loop (straight-through estimator) | BitNet b1.58, ternary weight networks | 1–2 bit |

The straight-through estimator treats $\partial\hat w/\partial w\approx1$ in the backward pass so gradients reach the underlying real-valued weights. **Which family Bonsai's ternary assignment belongs to is unpublished** [ART]; the 98 % retention at 1.76 bits strongly suggests more than RTN (see [Recipe](07-Compression-Recipe-Step-by-Step)) [INF].

## 6. A catalogue of formats and their exact byte layouts

| Format | Block | Bytes / block | bits / weight | 26.9 B weights |
|---|---|---|---|---|
| FP16 / bf16 | 1 | 2 | 16 | 53.8 GB |
| `Q8_0` [BG] | 32 | 34 (2 B scale + 32 B) | 8.5 | 28.6 GB |
| `Q4_0` [BG] | 32 | 18 (2 B scale + 16 B) | 4.5 | 15.1 GB |
| `IQ2_XXS` [BG] | 256 | 66 | 2.06 nominal (≈ 2.2 avg [WP]) | ≈ 7.3 GB |
| **`PQ2_0`** [DEMO][WP] | 128 | **34** (2 B scale + 32 B codes) | **2.125** | 7.14 GB (+ protected) |
| **`PTQ1_0`** [DEMO] | 128 | **28** (24 B `qs` + 2 B `qh` + 2 B scale) | **1.75** | 5.88 GB (+ protected) |
| MLX 2-bit [WP] | 128 | 36 (scale **and** bias) | 2.25 | — |
| `Q1_0` (1-bit Bonsai) [DEMO] | 128 | 18 | 1.125 | — |

All "bits / weight" values are exact byte arithmetic ($\text{bytes}\times8/128$) [CALC]. The whitepaper's *average* figures (1.76 and 2.16) are slightly higher because they average over all parameters including the 26.2 M bf16 tensors; our reconstruction gives 1.764 and 2.139 [CALC].

## 7. Worked example — sizing a model by hand

*Question:* how large is a 27 B-parameter model at 1.76 bits per weight, and how many such parameters fit in 12 GB?

$$
\frac{26.9\times10^9\times1.76}{8}=5.92\ \text{GB},\qquad
N_{\max}=\frac{12\times10^9\times8}{1.76}=54.5\ \text{B}
$$

So a 16 GB machine that reserves 4 GB for the OS, KV cache and activations could in principle hold a **~54 B-parameter** model at this density — versus 21 B at 4.5 bits and 6 B in FP16 ([capacity table](17-Building-Efficient-Giants-for-Low-End-Systems#3-capacity-calculator)). In practice our CPU runs used far more memory than the file size suggests ([Runtime](08-Runtime-Kernels-and-Memory#5-memory-accounting-what-we-actually-observed)).

---

## Questions and answers

<details>
<summary><b>Q1. Derive the effective bits per weight of ternary weights with an FP16 scale per 128.</b></summary>

Each weight carries $\log_2 3=1.585$ bits of information; each group adds one 16-bit scale shared by 128 weights, i.e. $16/128=0.125$ bits per weight. Total 1.710 bits [WP][CALC].

</details>

<details>
<summary><b>Q2. Why is "6 dB per bit" misleading for 1.6-bit quantizers?</b></summary>

The rule assumes a uniform signal and a well-matched scale. Ternary quantizers operate at SQNR ≈ 7.2 dB for Gaussian data (not 9.5 dB = 1.585 × 6.02), because 3 levels cannot match a bell-shaped density, and any outlier makes the scale mismatch worse.

</details>

<details>
<summary><b>Q3. What is the Shannon limit for a Gaussian source at 1.585 bits, and how far is ternary from it?</b></summary>

$D=2^{-2\cdot1.585}=0.111$ versus the ternary quantizer's 0.190 — a gap of 2.3 dB. Closing part of it is the goal of vector/trellis quantization ([Further directions](19-Further-Optimization-Directions)).

</details>

<details>
<summary><b>Q4. Why does group size 128 suit rotated weights?</b></summary>

After a Hadamard rotation every coordinate is approximately Gaussian with the same variance, so the best scale is nearly the same for every group; a coarse group (128) loses little, and the scale overhead is only 0.125 bit.

</details>

<details>
<summary><b>Q5. Is relative weight error the same as relative model error?</b></summary>

For independent errors it predicts per-layer output error well, but model quality depends on how errors propagate through 64 layers, on correlation with large activations, and on training-time compensation. That is why we ultimately judge Bonsai by task benchmarks, not by weight error.

</details>

---

◀ [02 · Qwen Architecture](02-Qwen-Architecture) · **Next ▶** [04 · Outliers and Smoothness](04-Outliers-and-Smoothness)
