# 06 · Ternary Weights and the Ternary Matrix Code

[Home](Home) › Part II — Mathematics › **Ternary Weights and Codes**

**In this chapter:** what ternary means · matrix multiplication as add / skip / subtract · the **optimal ternary quantizer (derived)** with a hand-worked example · the Gaussian limit (threshold 0.61 σ, 46 % zeros) · the exact **PQ2_0 and PTQ1_0 byte layouts** and base-3 packing · why the "smaller" format is not always faster.

---

## 1. Core ideas

Each weight is restricted to $\{-1,0,+1\}$, multiplied by one shared scale per group of 128:

$$
\hat w_i=s_g\,t_i,\qquad t_i\in\{-1,0,+1\}\quad (i\in\text{group } g) \qquad[\text{WP §2.1}]
$$

* **Information:** $\log_2 3=1.585$ bits per weight; with an FP16 scale per 128 weights, $1.585+0.125=1.710$ bits [WP][CALC].
* **No multiplications by weights:** $t_i x_i$ is "add $x_i$", "skip", or "subtract $x_i$".
* **Zero is a feature:** ternary can *switch a weight off*, which binary ($\pm1$) cannot — the third level lets the code express sparsity.

## 2. The ternary matrix–vector product

For one row and one group $g$ of 128 inputs:

$$
y_g=\sum_{i\in g}\hat w_ix_i = s_g\Big(\sum_{i:\,t_i=+1}x_i\;-\;\sum_{i:\,t_i=-1}x_i\Big)
$$

The inner sums use only additions and subtractions; **one multiplication per group** applies the scale. A row of 5120 inputs has 40 groups ⇒ 40 multiplications instead of 5120. The result of all groups is summed into the output.

In practice the weights are *not* turned back into FP16; the fused kernel reads the packed codes and does this inside the GEMM ("avoiding materialization of dense FP16 weights" [WP §3]). On GPUs the arithmetic may use integer dot-product instructions on int8 activations; on CPUs, SIMD adds — implementation detail we do not need here.

## 3. The optimal ternary quantizer for one group

**Problem.** Given real weights $w\in\mathbb R^{g}$ choose $t\in\{-1,0,1\}^g$ and $s\ge0$ minimizing $\|w-st\|^2$.

**Step 1 — optimal scale for fixed $t$.** Setting the derivative to zero:

$$
s^{\ast}=\frac{\langle w,t\rangle}{\|t\|^2},\qquad \|w-s^{\ast}t\|^2=\|w\|^2-\frac{\langle w,t\rangle^2}{\|t\|^2}
$$

**Step 2 — optimal $t$.** To maximize $\langle w,t\rangle^2/\|t\|^2$, put $t_i=\operatorname{sign}(w_i)$ on the $k$ largest-magnitude weights and 0 elsewhere. Then $\langle w,t\rangle=\sum_{j\le k}|w|_{(j)}$ (the sum of the $k$ largest magnitudes) and $\|t\|^2=k$. Choose $k$ to maximize

$$
\boxed{\,\frac{\big(\sum_{j\le k}|w|_{(j)}\big)^2}{k}\,},\qquad s^{\ast}=\frac1k\sum_{j\le k}|w|_{(j)}
$$

Sorting gives the best $k$ in $O(g\log g)$. This is the "oracle threshold" quantizer used in our experiments: the threshold is data-dependent per group, and it is *optimal in the squared-error sense for that group*.

### 3.1 Worked example (one group of 8)

$w=(0.31,\,-0.05,\,0.62,\,-0.44,\,0.02,\,0.18,\,-0.71,\,0.09)$ with $\|w\|^2=1.2216$.

| $k$ | sum of top-$k$ magnitudes | $(\text{sum})^2/k$ |
|---|---|---|
| 1 | 0.71 | 0.504 |
| 2 | 1.33 | 0.884 |
| 3 | 1.77 | 1.044 |
| **4** | **2.08** | **1.082** ← maximum |
| 5 | 2.26 | 1.021 |
| 6 | 2.35 | 0.920 |

Best $k=4$: $s^{\ast}=2.08/4=0.52$, $t=(+1,0,+1,-1,0,0,-1,0)$, so $\hat w=0.52\,t$. Residual energy $=1.2216-1.082=0.140$; **relative error $\sqrt{0.140/1.2216}=33.8\%$**. Note the threshold is implicit: weights below 0.31 (the 4th magnitude) were zeroed.

<details>
<summary><b>Check yourself — what would an absmax scale ($s=0.71$, codes $\operatorname{round}(w/s)$) have given?</b></summary>

Only $|w|\ge0.355$ round to ±1: $0.62\to+1,\ -0.44\to-1,\ -0.71\to-1$; everything else (including 0.31) becomes 0. So $\hat w=(0,0,0.71,-0.71,0,0,-0.71,0)$ with error energy $0.0961+0.0025+0.0081+0.0729+0.0004+0.0324+0+0.0081=0.2205$, a relative error of $\sqrt{0.2205/1.2216}=42.5\%$ — versus 33.8 % for the optimal scale and threshold.

</details>

### 3.2 The Gaussian limit

For $w\sim\mathcal N(0,\sigma^2)$ the same optimization over a continuous threshold $\tau$ gives [CALC]:

| Quantity | Value |
|---|---|
| optimal threshold | $\tau^{\ast}=0.61\,\sigma$ |
| fraction quantized to 0 | **45.8 %** |
| MSE | $0.1902\,\sigma^2$ → relative error 43.6 % |
| SQNR | 7.21 dB |
| entropy of the code $(p_0,p_\pm)$ | **1.537 bits** (vs 1.585 fixed-length) |

<p align="center"><img src="images/fig_ternary_entropy.png" width="640" alt="Entropy and MSE of a ternary code as a function of threshold"></p>

Two consequences: (1) **plain rounding has a hard 43.6 % error floor** on bell-shaped data; (2) because 46 % of codes are zero, the code is compressible: entropy coding could save ≈ 3 % of bits in principle ([Further directions](19-Further-Optimization-Directions)). Both are properties of a *Gaussian model*, not measured Bonsai statistics.

### 3.3 Practical heuristics (and how far they are from optimal)

| Rule | Formula | Source |
|---|---|---|
| absmean | $s=\operatorname{mean}\lvert w\rvert$, $t=\operatorname{clip}(\operatorname{round}(w/s),-1,1)$ | BitNet b1.58 [BG] |
| TWN threshold | $\Delta=0.7\,\operatorname{mean}\lvert w\rvert$, $s=$ mean of $\lvert w\rvert$ above $\Delta$ | Ternary Weight Networks [BG] |
| oracle (above) | maximize $(\sum_{j\le k}\lvert w\rvert_{(j)})^2/k$ | this page |

On Gaussian data absmean gives ≈ 51 % output error against the oracle's 43 % in our toy [CALC]; on outlier-contaminated data the gap is huge (84.6 % vs 32.5 %).

## 4. How the codes are packed into bytes

Hardware reads bytes, so trits must be arranged in memory. Both Bonsai formats use **blocks of 128 weights with one FP16 scale** (2 bytes).

### 4.1 `PQ2_0` — "simple": 2 bits per trit

| Field | Bytes | Content |
|---|---|---|
| `d` | 2 | FP16 scale $s_g$ |
| `qs` | 32 | 128 two-bit codes (4 per byte); $q\in\{0,1,2\}$ means $t=q-1$; code 3 unused [DEMO] |
| **Total** | **34** | $34\times8/128=\mathbf{2.125}$ bits per weight |

Unpacking is a shift and a mask — cheap — at the price of wasting $2-1.585=0.415$ bit per weight.

### 4.2 `PTQ1_0` — "dense": base-3 packing

Three-valued digits (trits) pack five to a byte because $3^5=243\le256$, i.e. $8/5=1.6$ bits per trit (only 0.95 % above the $\log_2 3$ limit). From the llama.cpp fork's description [DEMO]:

| Field | Bytes | Content |
|---|---|---|
| `qs` | 24 | 120 trits, 5 per byte (base-3 digits) |
| `qh` | 2 | the remaining 8 trits |
| `d` | 2 | FP16 scale |
| **Total** | **28** | $28\times8/128=\mathbf{1.75}$ bits per weight |

*Base-3 packing example.* Five trits $(1,0,2,2,1)$ (storing $t+1\in\{0,1,2\}$) are encoded as $1\cdot1+0\cdot3+2\cdot9+2\cdot27+1\cdot81=154$. Decoding: $154\bmod3=1,\ \lfloor154/3\rfloor=51;\ 51\bmod3=0,\ 17;\ 17\bmod3=2,\ 5;\ 5\bmod3=2,\ 1;\ 1\bmod3=1$ → $(1,0,2,2,1)$ ✔. Fast kernels replace division by multiplications with precomputed powers of 3.

### 4.3 Comparison

| | `PQ2_0` | `PTQ1_0` | ideal |
|---|---|---|---|
| bits / weight (pack) | 2.125 | 1.75 | 1.710 |
| bytes read per token (all LM weights) | ≈ 7.2 GB | ≈ 5.9 GB | 5.8 GB |
| unpack cost | shift + mask | multiply/shift per trit | — |
| traffic ratio | 1 | **0.824** (17.6 % less) | 0.805 |

### 4.4 Neither format is uniformly faster

Less traffic helps a **bandwidth-bound** kernel; costlier unpacking hurts a **compute-bound** one. From [WP Table 5] (tok/s, TG128):

| Hardware | `PQ2_0` | `PTQ1_0` | winner |
|---|---|---|---|
| RTX 4090 | 90.9 | **96.7** | PTQ1_0 |
| RTX 6000 Ada | 84.8 | **92.0** | PTQ1_0 |
| L40S | 74.6 | **82.8** | PTQ1_0 |
| L4 | 29.7 | **32.1** | PTQ1_0 |
| RTX 5090 | **142.5** | 134.4 | PQ2_0 |
| H100 SXM | **103.2** | 77.3 | PQ2_0 |
| A100 SXM | **74.0** | 54.6 | PQ2_0 |
| M5 Pro (Metal) | **27.7** | 27.1 | PQ2_0 |

The whitepaper lists making `PTQ1_0` as fast as `PQ2_0` everywhere as an open engineering target [WP §5]. We ran `PQ2_0` (7.206 GB file) on CPU: [Results](14-Results).

## 5. MLX and the 1-bit cousin

* **MLX 2-bit** stores *scale and bias* per group (36 B / 128 ⇒ 2.25 bpw); ternary needs no bias, so 2 B per block are wasted [WP].
* **1-bit Bonsai (`Q1_0`)** stores $\pm1$ only: 2 B scale + 16 B signs = 18 B / 128 = 1.125 bpw. Ternary adds the zero level for +0.6 bit and substantially better accuracy [DEMO][CALC].

---

## Questions and answers

<details>
<summary><b>Q1. Show that the best scale for fixed ternary codes is $\langle w,t\rangle/\|t\|^2$.</b></summary>

$\|w-st\|^2=\|w\|^2-2s\langle w,t\rangle+s^2\|t\|^2$. Derivative $-2\langle w,t\rangle+2s\|t\|^2=0\Rightarrow s=\langle w,t\rangle/\|t\|^2$. For $t=\operatorname{sign}(w)$ on a support of size $k$ this is the mean magnitude on the support.

</details>

<details>
<summary><b>Q2. How many bytes does a 5120×5120 ternary matrix take in PQ2_0 and PTQ1_0?</b></summary>

$5120\cdot5120=26{,}214{,}400$ weights = 204,800 blocks. PQ2_0: $204{,}800\times34=6.96$ MB. PTQ1_0: $204{,}800\times28=5.73$ MB. (FP16: 52.4 MB.)

</details>

<details>
<summary><b>Q3. Why is ternary 1.585 bits but PTQ1_0 is 1.75 bits per weight?</b></summary>

Scale: +0.125 bit (16 bits / 128). Packing: 128 trits need 202.9 bits ideal but use 26 bytes = 208 bits (+0.04 bit). So $1.585+0.125+0.04=1.75$ [CALC].

</details>

<details>
<summary><b>Q4. Why can zero help accuracy compared with binary weights?</b></summary>

With $\{-1,+1\}$ every weight must contribute $\pm s$; small, unimportant weights inject noise of magnitude $s$. With a zero level they can be dropped, and the scale can adapt to the *significant* weights — at the Gaussian optimum MSE is 0.19 for 3 levels versus 0.36 for 2.

</details>

<details>
<summary><b>Q5. A kernel reads 5.9 GB per token on a 200 GB/s machine. What is the decode ceiling?</b></summary>

$200/5.9\approx34$ tok/s for PTQ1_0 versus $200/7.2\approx28$ tok/s for PQ2_0 if purely bandwidth-bound; measured PQ2_0 on an M5 Pro reaches 27.7 tok/s. PTQ1_0 measured 27.1 because unpacking is not free [WP].

</details>

---

◀ [05 · Hadamard and Rotations](05-Hadamard-and-Rotations) · **Next ▶** [07 · The Recipe, Step by Step](07-Compression-Recipe-Step-by-Step)
