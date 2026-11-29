# 05 · Hadamard Transforms and Rotations

[Home](Home) › Part II — Mathematics › **Hadamard and Rotations**

**In this chapter:** orthogonal transforms and why they are "free" · the Hadamard matrix and its recursive construction · the **fast Walsh–Hadamard transform** (FWHT) with a worked example · random sign flips and a **worst-case guarantee on outliers** · blockwise rotation for non-power-of-two sizes · **folding** the rotation into the weights.

> Bonsai 2 stores each weight matrix in a rotated basis: $R=\tfrac{1}{\sqrt n}H_nS$ with $n=1024$, where $H_n$ is a Walsh–Hadamard matrix and $S$ a fixed diagonal of ±1 signs [WP §2.4].

---

## 1. Core ideas

* A **rotation** (orthogonal matrix) changes the *coordinates* of a vector but not its length or its angles to other vectors — so it changes **no information**.
* A **Hadamard matrix** is a rotation (after scaling) whose entries are only $\pm1$ — applying it needs **no multiplications**, only additions and subtractions, and a fast algorithm applies it in $n\log_2 n$ steps.
* Each output coordinate is a signed sum of **all** inputs, so no single large input can dominate any single output: outliers are *diluted*.
* Because $R^\top R=I$ the rotation can be **folded**: rotate the weights once offline, rotate the activations online, and the layer's output is *exactly* unchanged.

## 2. Orthogonal matrices

A square matrix $Q$ is orthogonal if $Q^\top Q=QQ^\top=I$. Then for any vectors $a,b$:

$$
\langle Qa,Qb\rangle=a^\top Q^\top Qb=a^\top b,\qquad \|Qa\|_2=\|a\|_2
$$

So lengths and angles are preserved. A linear layer is a set of dot products, $y_j=\langle W_{j,:},x\rangle$, and the identity

$$
\boxed{\,W x=(W Q^\top)(Q x)\,}
$$

holds for *any* orthogonal $Q$ because $Q^\top Q=I$. This is the entire reason rotation is "safe". [ART]

<details>
<summary><b>Check yourself — why is $\|Qa\|=\|a\|$?</b></summary>

$\|Qa\|^2=(Qa)^\top(Qa)=a^\top Q^\top Qa=a^\top a=\|a\|^2$.

</details>

## 3. Hadamard matrices

A **Hadamard matrix** of order $n$ is an $n\times n$ matrix $H_n$ with entries $\pm1$ and

$$
H_nH_n^\top=n\,I
$$

— its rows are mutually orthogonal. Dividing by $\sqrt n$ gives an orthogonal matrix: $\big(\tfrac{1}{\sqrt n}H_n\big)\big(\tfrac{1}{\sqrt n}H_n\big)^\top=I$.

### 3.1 Sylvester construction (powers of two)

$$
H_1=[1],\qquad H_{2n}=\begin{pmatrix}H_n&H_n\\ H_n&-H_n\end{pmatrix}
\qquad\Longrightarrow\qquad
H_2=\begin{pmatrix}1&1\\1&-1\end{pmatrix},\quad
H_4=\begin{pmatrix}1&1&1&1\\1&-1&1&-1\\1&1&-1&-1\\1&-1&-1&1\end{pmatrix}
$$

*Proof of orthogonality by induction.* Suppose $H_nH_n^\top=nI$. Then

$$
H_{2n}H_{2n}^\top=\begin{pmatrix}H_nH_n^\top+H_nH_n^\top & H_nH_n^\top-H_nH_n^\top\\ H_nH_n^\top-H_nH_n^\top & H_nH_n^\top+H_nH_n^\top\end{pmatrix}=\begin{pmatrix}2nI&0\\0&2nI\end{pmatrix}=2n\,I.\ \ \blacksquare
$$

Equivalently $H_{2^k}=H_2^{\otimes k}$ (a $k$-fold Kronecker product). Ten doublings give $H_{1024}$: 1,048,576 entries, each $\pm1$, and normalizer $\sqrt{1024}=32$. We verified numerically that $H_{1024}H_{1024}^\top=1024\,I$ [CALC].

<p align="center"><img src="images/fig_hadamard_outlier.png" width="900" alt="Hadamard matrix H16 and a block before/after rotation"></p>

### 3.2 Walsh functions

The rows of $H_n$ are the **Walsh functions** (square waves). The transform $x\mapsto H_nx$ is the Walsh–Hadamard transform, an analogue of the Fourier transform using ±1 "waves" ordered by *sequency* (number of sign changes) [BG]. It needs only integer additions for integer inputs.

## 4. The fast Walsh–Hadamard transform (FWHT)

Because $H_{2^k}=H_2^{\otimes k}$, the product $H_nx$ factors into $k=\log_2n$ sparse stages, each applying the $2\times2$ butterfly $(a,b)\mapsto(a+b,\,a-b)$ to pairs at distance $1,2,4,\dots,n/2$:

```text
x = (1, 2, 3, 4)             n = 4, k = 2 stages
stage 1 (pairs 1 apart):     (1+2, 1-2, 3+4, 3-4) = ( 3, -1,  7, -1)
stage 2 (pairs 2 apart):     (3+7, -1+(-1), 3-7, -1-(-1)) = (10, -2, -4, 0)
dense check  H_4 x :         row1·x=10, row2·x=1-2+3-4=-2, row3·x=1+2-3-4=-4, row4·x=1-2-3+4=0   ✔
```

**Cost.** Each stage does $n$ additions/subtractions, so the total is $n\log_2n$ with **zero multiplications**:

| $n=1024$ | multiply-adds | additions/subtractions |
|---|---|---|
| dense $H_{1024}x$ | 1,048,576 | — |
| FWHT | 0 | **10,240** (102× fewer) [CALC] |

At batch size 1 this cost is small in FLOPs but sits on the **critical path of every projection**; the whitepaper calls it "one of the larger non-matrix-multiply costs of a decode step" and fuses the sign flip into the transform's load path on Metal and parallelizes it over a full thread block on CUDA [WP §A.2, §5].

<details>
<summary><b>Check yourself — how many additions does a 4096-point FWHT need?</b></summary>

$n\log_2n=4096\times12=49{,}152$ additions/subtractions.

</details>

## 5. Folding the rotation into the weights

Let the stored (ternary) matrix be $\tilde W\approx WR^\top$ — the original weights expressed in rotated coordinates. At inference:

$$
y=Wx=(WR^\top)(Rx)\approx\tilde W\,(Rx)
$$

* **Offline (once):** compute $WR^\top$, ternarize, pack. **No extra storage** — the rotation is a fixed function declared by the file format, not stored data [ART].
* **Online (per token, per projection):** compute $x'=Rx$ by sign-flip + FWHT, then run the low-bit matmul on $x'$.

Numerically, with random $W$ and $x$, $\max|Wx-(WR^\top)(Rx)|=10^{-13}$ (floating-point noise). The wrong pairing — rotated weights with **un**rotated activations — gives a **120–137 % output error** (garbage) in our toy [CALC].

In block form with $n=1024$ and an input dimension $d_{\text{in}}=1024\,m$, $R=\operatorname{blockdiag}(R_1,\dots,R_m)$: each 1024-wide slice of the input is rotated independently. All input dimensions in this model are multiples of 1024: 5120 (5 blocks), 17408 (17), 6144 (6) [CALC][QWEN].

> **[INF]** Matrices that read the *same* normalized activation (Q/K/V, or gate/up) can share one transform of $x$. Whether the runtime exploits this is not stated in the whitepaper.

## 6. Why random signs?

A *fixed* Hadamard transform has bad inputs: $w=(1,1,1,1)$ maps to $H_4w=(4,0,0,0)$ — a flat vector becomes a single spike, the **opposite** of what we want. Structured weight patterns could do this by accident. Multiplying first by a random ±1 diagonal $S$ breaks any such alignment: $R=\tfrac1{\sqrt n}H_nS$. The family is called the **randomized Hadamard transform** [BG] (used by QuIP# and QuaRot); Bonsai uses one *fixed* draw of $S$, shared by all blocks [WP].

## 7. A worst-case guarantee on outliers

Fix any input vector $w$ and let the signs $s_i$ be i.i.d. $\pm1$. The $j$-th output is

$$
y_j=\frac1{\sqrt n}\sum_{i=1}^n h_{ji}\,s_i\,w_i\;=\;\sum_i a_i\,\epsilon_i,\qquad a_i=\frac{h_{ji}w_i}{\sqrt n},\ \ \epsilon_i=\pm1\ \text{random}
$$

Its variance is $\sum a_i^2=\|w\|^2/n$ regardless of how $w$ is distributed. **Hoeffding's inequality** for Rademacher sums gives

$$
\Pr\big(|y_j|>t\big)\le2\exp\!\Big(-\frac{t^2\,n}{2\|w\|^2}\Big)
$$

and a union bound over the $n$ outputs shows that with probability $\ge1-\delta$

$$
\max_j|y_j|\;\le\;\|w\|\sqrt{\frac{2\ln(2n/\delta)}{n}}\quad\Longleftrightarrow\quad
\boxed{\kappa_\infty(Rw)\le\sqrt{2\ln(2n/\delta)}}
$$

For $n=1024,\ \delta=0.01$ this is $\sqrt{2\ln204800}=4.95$: **after rotation, any vector — however spiky — has crest factor ≤ ≈ 5 with 99 % probability.** The article's block went from 29.9 to 2.0, well inside the bound.

*Block-size trade-off.* A spike of size $a$ contributes $a/\sqrt n$ to each coordinate, so bigger $n$ dilutes more; the bound grows only as $\sqrt{\ln n}$, but FWHT cost per element grows as $\log_2n$. PrismML chose $n=1024$ [WP]; for the small Bonsai 2 models the project materials reportedly use other widths (512 for the smallest, 4096 for 9B) [DEMO — not re-verified].

<details>
<summary><b>Check yourself — a block has one entry of 100 and 1,023 zeros. What are its coordinates after rotation?</b></summary>

Every coordinate becomes $\pm100/32=\pm3.125$ — a perfectly flat magnitude, crest factor 1. (The Hadamard matrix turns a one-hot vector into a column of ±1.)

</details>

## 8. Putting numbers on it

| Quantity | Before rotation | After rotation |
|---|---|---|
| Crest factor of the article's block | 29.9 | **2.0** |
| Peak magnitude | 8.42 | **≈ 0.6** |
| $\ell_2$ norm | 9.01 | 9.01 (unchanged) |
| Information | all of it | all of it |

---

## Questions and answers

<details>
<summary><b>Q1. Prove that $\tfrac{1}{\sqrt n}H_n$ is orthogonal.</b></summary>

From $H_nH_n^\top=nI$: $\big(\tfrac{1}{\sqrt n}H_n\big)\big(\tfrac{1}{\sqrt n}H_n\big)^\top=\tfrac1nH_nH_n^\top=I$. A square matrix with $QQ^\top=I$ is orthogonal.

</details>

<details>
<summary><b>Q2. Why can the rotation be "free" in storage and exact in outputs?</b></summary>

It is a fixed, known function ($H_n$ and the sign vector $S$), so nothing about it is stored per layer; and $Wx=(WR^\top)(Rx)$ exactly because $R^\top R=I$. The only runtime cost is computing $Rx$ with an FWHT.

</details>

<details>
<summary><b>Q3. Why doesn't the FWHT need multiplications?</b></summary>

Every entry of $H_n$ is ±1, and the butterfly $(a,b)\mapsto(a+b,a-b)$ uses only addition and subtraction. The $1/\sqrt n$ normalization can be folded into the scales or applied once.

</details>

<details>
<summary><b>Q4. Why is the hidden size 5120 not a problem for a power-of-two Hadamard?</b></summary>

$5120=5\times1024$, so the rotation is block-diagonal with five independent $1024\times1024$ blocks. The other input dimensions (17408, 6144) are also multiples of 1024 [CALC].

</details>

<details>
<summary><b>Q5. A flat vector $(1,1,\dots,1)$ is rotated by an *unsigned* Hadamard. What happens?</b></summary>

It becomes $(n,0,\dots,0)/\sqrt n=(\sqrt n,0,\dots,0)$ — maximally spiky (crest $\sqrt n$). Random signs $S$ prevent this: the Hoeffding bound guarantees crest ≤ $\sqrt{2\ln(2n/\delta)}$ for every input.

</details>

<details>
<summary><b>Q6. Why does rotating weights alone break the model?</b></summary>

The stored matrix is $WR^\top$; multiplying it by the *unrotated* activation computes $WR^\top x\ne Wx$. Our toy shows 120–137 % output error. The activation must be rotated by the same $R$ at runtime.

</details>

---

◀ [04 · Outliers and Smoothness](04-Outliers-and-Smoothness) · **Next ▶** [06 · Ternary Weights and Codes](06-Ternary-Weights-and-Codes)
