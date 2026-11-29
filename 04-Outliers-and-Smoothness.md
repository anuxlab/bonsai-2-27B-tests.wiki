# 04 · Outliers and Tensor Smoothness

[Home](Home) › Part II — Mathematics › **Outliers and Smoothness**

**In this chapter:** what an outlier is · why one large weight ruins a group · three ways to measure "smoothness" (crest factor, kurtosis, incoherence) · activation outliers · **an experiment showing when rotation helps and when it does not**.

---

## 1. Core ideas

A weight matrix is *mostly* small numbers with a few very large ones. Those few are the **outliers**. For a quantizer with a shared scale, outliers are the enemy: the scale must stretch to cover them, and every ordinary weight in the group then lands in the lowest bin.

### The six-weight example [ART]

A group holds $(0.12,\,-0.31,\,0.07,\,\mathbf{8.42},\,-0.18,\,0.09)$. A ternary quantizer whose scale is set by the maximum has levels $\{-8.42,\,0,\,+8.42\}$; anything with $|w|<4.21$ rounds to zero. **Five of the six weights become 0.** That is not "a small error" — it is total information loss for 83 % of the group.

The damage is *uneven across tasks*: knowledge recall tolerates it better than multi-step math or long-horizon code. The 2-bit build of Qwen3.8-27B scores 85.79 vs 91.46 on MMLU-Redux but 65.45 vs 90.51 on GPQA Diamond [WP] — a collapse hidden inside a decent average.

## 2. Measuring "smoothness"

We call a tensor *smooth* when its magnitudes are spread evenly (no spikes) and *rough* when a few entries dominate. Three standard numbers:

### 2.1 Crest factor (max over RMS)

$$
\kappa_\infty(w)=\frac{\max_i|w_i|}{\operatorname{rms}(w)}=\frac{\sqrt n\,\max_i|w_i|}{\|w\|_2}
$$

* all entries equal magnitude: $\kappa_\infty=1$ (perfectly smooth, the minimum);
* one spike of size $a$ among $n-1$ values of scale $\sigma$: $\kappa_\infty\approx \dfrac{a\sqrt n}{\sqrt{a^2+n\sigma^2}}$. For $a=8.42,\ \sigma=0.1,\ n=1024$: $\kappa_\infty=29.9$ [CALC] — the "about 30× the typical size" of the article;
* Gaussian noise: $\mathbb E\max|w_i|\approx\sigma\sqrt{2\ln n}$, so $\kappa_\infty\approx\sqrt{2\ln n}=3.7$ for $n=1024$ (we measure 3.4) [CALC].

### 2.2 Kurtosis (tail heaviness)

$$
\operatorname{Kurt}(w)=\frac{\mathbb E\big[(w-\mu)^4\big]}{\sigma^4}
$$

Gaussian = 3, Laplace = 6, a "few huge values" distribution can reach hundreds. High kurtosis ⇒ rare large entries ⇒ shared-scale quantizers suffer. [BG]

### 2.3 Incoherence

QuIP defines the *incoherence* of a matrix $W\in\mathbb R^{m\times n}$ as $\mu(W)=\sqrt{mn}\,\max_{ij}|W_{ij}|/\|W\|_F$ [BG]. For a vector this is exactly the crest factor above. Low incoherence ⇒ no entry carries a disproportionate share of the energy ⇒ rounding errors are spread evenly. **Rotations are the tool to lower it** ([next chapter](05-Hadamard-and-Rotations)).

<details>
<summary><b>Check yourself — compute the crest factor of $(1,1,1,1)$ and of $(2,0,0,0)$.</b></summary>

$(1,1,1,1)$: rms $=1$, max $=1$ ⇒ $\kappa_\infty=1$. $(2,0,0,0)$: rms $=\sqrt{4/4}=1$, max $=2$ ⇒ $\kappa_\infty=2=\sqrt n$, the maximum possible for $n=4$. In general $1\le\kappa_\infty\le\sqrt n$.

</details>

## 3. Why heavy tails exist in LLMs

* **Weights**: trained networks develop a few very large weights, often in particular rows/columns (input channels feeding "massive" activation dimensions) [BG].
* **Activations**: specific hidden channels take huge values on special tokens ("massive activations", attention sinks). SmoothQuant moves the difficulty from activations into weights by per-channel rescaling [BG]; rotation-based methods (QuaRot, SpinQuant) instead spread it across all channels [BG].
* **Group boundaries are arbitrary**: a group of 128 consecutive weights is a slice of a row; whether it contains an outlier is luck. Roughly, if a fraction $p$ of weights are outliers, the probability that a group of $g$ is clean is $(1-p)^g$ — for $p=0.4\%$ and $g=128$ only 60 % of groups are clean.

## 4. What does a rotation do to the numbers?

Take the article's block: 1,023 weights of scale 0.1 and one weight of 8.42. After a normalized Hadamard rotation of size $n=1024$, every output is $y_j=\tfrac1{32}\sum_i \pm w_i$. The outlier contributes $\pm 8.42/32=\pm0.263$ to **every** coordinate, and the 1,023 small weights add random-sign noise of standard deviation $\approx0.1$:

$$
y_j \;\approx\; \pm0.263 \;+\;\mathcal N(0,\,0.1^2)\quad\Longrightarrow\quad \max_j|y_j|\approx 0.263+3.3\times0.1\approx0.6
$$

— the measured peak is 0.57–0.62 [CALC]. The crest factor falls from 29.9 to ≈ 2.0 while the vector's norm is unchanged (9.01 → 9.01). **Rotation does not delete the outlier; it dilutes it across 1,024 coordinates.**

<p align="center"><img src="images/fig_hadamard_outlier.png" width="900" alt="One block before and after Hadamard rotation"></p>

## 5. The experiment nobody puts in the blog post: when does rotation actually help?

The article describes a toy: random weights with **4 outliers per 1,024**, rounded to three levels with "a simple rule", averaged over **200 random blocks** — relative error falls **from 93 % to 38 %** after rotation ("an illustration, not PrismML's method") [ART]. The rule and outlier sizes are not given, so we re-ran the idea with three different **quantizer rules** on 200 random blocks (bulk weights of scale 0.1, outliers of ±8.42, ternary codes, groups of 128; `figures/outlier_experiment.py`). The figure and table show the *one-outlier* case; four outliers are reported below.

<p align="center"><img src="images/fig_rotation_vs_quantizer.png" width="640" alt="Relative weight error with and without rotation for three quantizer rules"></p>

| Quantizer rule | Description | error without rotation | error with rotation |
|---|---|---|---|
| **absmean + clip** (BitNet-style) | $s=\operatorname{mean}\lvert w\rvert$, codes $\operatorname{clip}(\operatorname{round}(w/s),-1,1)$ | **93.6 %** | **30.9 %** |
| absmax | $s=\max\lvert w\rvert$ | 28.3 % | 67.4 % |
| oracle threshold | best threshold per group (brute force) | 19.0 % | 30.2 % |

**What this teaches:**

1. The article's pattern (93 % → 38 %) is reproduced **only for a clip-style quantizer**: 93.6 % → 31.0 % with one outlier per block and **96.7 % → 47.0 % with four** (the article's exact rule is unstated, so the numbers differ, not the shape). The mechanism: with scale = mean magnitude the outlier is clipped to $1\cdot s\approx0.17$ instead of 8.42, which wipes out about 94 % of that group's energy ($8.25^2/72.2$). Rotation removes the thing that gets clipped.
2. With an *oracle* quantizer that can place a threshold anywhere, the sparse block is **easy**: one non-zero code captures the outlier exactly. Rotation turns the sparse block into a dense, Gaussian-like block, which has the ternary floor of 43.6 % per Chapter 3 — so rotation *hurts* (19 % → 30 %).
3. Therefore rotation is **not a free lunch**. It trades *sparse structure* for *predictability*: after rotation every group looks Gaussian, so a single cheap rule works everywhere and nothing is clipped catastrophically. Whether it is the right trade depends on (a) how heavy-tailed real LLM weights are, (b) which quantizer the pipeline actually uses, and (c) the end-to-end result. **We found no rotation-vs-no-rotation ablation in the whitepaper**, so the model-level benefit is not quantified publicly; the case rests on the benchmark retention of the final model and on prior work (QuIP#, QuaRot) [INF].

### Toy layer results

We also pushed a synthetic linear layer (128×2048) through the full chain — rotate, ternarize, rotate activations online — and measured the *output* error $\|(W-\hat W)X\|/\|WX\|$ (`figures/toy_pipeline.py`) [CALC]:

| Scenario | absmean raw | absmean rotated | oracle raw | oracle rotated |
|---|---|---|---|---|
| S1 Gaussian weights and activations | 51.0 % | 51.2 % | 43.1 % | 43.3 % |
| S2 sparse large weight outliers | **84.6 %** | **43.6 %** | 32.5 % | 38.1 % |
| S3 massive activation channels only | 51.4 % | 51.9 % | 43.8 % | 44.1 % |
| S4 both | 73.8 % | 51.5 % | 40.3 % | 46.7 % |
| *Bug:* rotated weights, **un**rotated activations | 120 – 137 % | | | |

Rotation is neutral on already-Gaussian data (S1), rescues clipping quantizers from outlier weights (S2, S4), and — in this *independent-error* toy — does not by itself fix activation outliers (S3), because the error pattern is independent of the activation pattern. Real networks have correlated structure, so S3 understates the benefit of rotating *both* sides. The last row is the practical warning: **pairing rotated weights with unrotated activations is garbage** (>100 % error).

---

## Questions and answers

<details>
<summary><b>Q1. Define the crest factor and give its range for an $n$-vector.</b></summary>

$\kappa_\infty=\max|w_i|/\operatorname{rms}(w)$. It lies in $[1,\sqrt n]$: 1 for a flat vector of equal magnitudes, $\sqrt n$ for a single non-zero entry.

</details>

<details>
<summary><b>Q2. Why does a shared scale hurt more when the group contains an outlier?</b></summary>

The scale (or threshold) is tied to the largest magnitude; ordinary weights are far below the first non-zero level and round to zero, so most of the group's information is lost while the outlier is preserved.

</details>

<details>
<summary><b>Q3. In our experiment rotation *hurt* the oracle quantizer. Does that contradict Bonsai's design?</b></summary>

No. The oracle is an idealized per-group threshold search; a production pipeline rarely uses exactly that, and — crucially — Bonsai's real quantizer is unpublished. The experiment shows rotation's benefit is *conditional*, which is why the model-level result matters more than any toy.

</details>

<details>
<summary><b>Q4. After rotation the block is ≈ Gaussian. What is the best a ternary code can do on Gaussian data?</b></summary>

Relative error $\sqrt{0.1902}=43.6\%$ at threshold $0.61\sigma$ with 45.8 % zeros (SQNR 7.21 dB). Any additional quality must come from outside plain scalar rounding.

</details>

<details>
<summary><b>Q5. Why do activation outliers matter if only the weights are stored in 1.76 bits?</b></summary>

The output error is $\sum_i e_i x_i$; if large errors $e_i$ coincide with large activations $x_i$ the damage is amplified. Rotating weights *and* activations with the same orthogonal matrix preserves $Wx$ exactly while spreading both distributions — see the folding identity in [Chapter 5](05-Hadamard-and-Rotations#5-folding-the-rotation-into-the-weights).

</details>

---

◀ [03 · Quantization Fundamentals](03-Quantization-Fundamentals) · **Next ▶** [05 · Hadamard and Rotations](05-Hadamard-and-Rotations)
