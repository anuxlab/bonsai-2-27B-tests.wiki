# A1 · Mathematical Notation

[Home](Home) › Appendices › **Math Notation**

Symbols used across the wiki, with the chapter where each is introduced.

## 1. Vectors, matrices, norms

| Symbol | Meaning | Chapter |
|---|---|---|
| $w,\ W$ | a weight vector / matrix | [03](03-Quantization-Fundamentals) |
| $x$ | an activation vector (input to a layer) | [03](03-Quantization-Fundamentals) |
| $W\in\mathbb R^{d_{\text{out}}\times d_{\text{in}}}$ | layer weights; $y=Wx$ | [03](03-Quantization-Fundamentals) |
| $\lVert w\rVert _2=\sqrt{\sum_iw_i^2}$ | Euclidean norm | [04](04-Outliers-and-Smoothness) |
| $\lVert W\rVert _F$ | Frobenius norm $=\sqrt{\sum_{ij}W_{ij}^2}$ | [04](04-Outliers-and-Smoothness) |
| $\langle a,b\rangle=a^\top b$ | inner (dot) product | [05](05-Hadamard-and-Rotations) |
| $I$ | identity matrix | [05](05-Hadamard-and-Rotations) |
| $A^\top$ | transpose | |
| $\operatorname{blockdiag}(R_1,\dots,R_m)$ | block-diagonal matrix | [05](05-Hadamard-and-Rotations) |

## 2. Quantization

| Symbol | Meaning |
|---|---|
| $b$ | bits per weight code |
| $g$ | group size (128 in Bonsai) |
| $s,\ s_g$ | scale (FP16), shared by a group |
| $z$ | zero point (asymmetric quantizers) |
| $q$ | integer code; $\hat w=s(q-z)$ |
| $t_i\in\{-1,0,+1\}$ | ternary code (a "trit") |
| $\hat w_i=s_gt_i$ | dequantized weight |
| $b_{\text{eff}}=b+\dfrac{16}{g}$ | effective bits per weight with an FP16 scale |
| $\mathrm{MSE}=\mathbb E[(w-\hat w)^2]$ | mean squared error |
| $\mathrm{SQNR}=10\log_{10}\dfrac{\sigma^2}{\mathrm{MSE}}$ | signal-to-quantization-noise ratio (dB) |
| $D(R)=\sigma^22^{-2R}$ | Gaussian rate–distortion function |
| $H=-\sum p\log_2p$ | entropy |
| $\Phi(\cdot)$ | standard normal CDF |

## 3. Outliers and rotations

| Symbol | Meaning |
|---|---|
| $\kappa_\infty(w)=\dfrac{\max_i\lvert w_i\rvert}{\operatorname{rms}(w)}$ | crest factor (≡ incoherence of a vector) |
| $\operatorname{Kurt}(w)$ | kurtosis (Gaussian = 3) |
| $\mu(W)=\sqrt{mn}\,\max\lvert W_{ij}\rvert/\lVert W\rVert _F$ | incoherence of a matrix |
| $H_n$ | Hadamard matrix of order $n$, entries ±1, $H_nH_n^\top=nI$ |
| $S=\operatorname{diag}(s_1,\dots,s_n)$, $s_i=\pm1$ | fixed random sign diagonal |
| $R=\tfrac{1}{\sqrt n}H_nS$ | normalized randomized Hadamard rotation ($n=1024$) |
| $\otimes$ | Kronecker product; $H_{2^k}=H_2^{\otimes k}$ |
| $WR^\top$ | weights in the rotated basis (what is stored) |
| $\delta$ | failure probability in a concentration bound |

## 4. Attention and state

| Symbol | Meaning |
|---|---|
| $d$ | hidden size (5120) |
| $d_h$ | head dimension (256 full attention; 128 linear attention) |
| $h_q,\ h_{kv}$ | query / key-value head counts (24 / 4) |
| $Q,K,V$ | query, key, value matrices |
| $T,\ t$ | context length, position |
| $M$ | causal mask |
| $S_t\in\mathbb R^{d_v\times d_k}$ | recurrent state at step $t$ |
| $\alpha_t,\ \beta_t$ | decay (forget) and write-strength gates |
| $g_t=-\exp(A_{\log})\operatorname{softplus}(a_t+\text{dt\_bias})$ | log-decay, $\alpha_t=e^{g_t}$ |
| $\sigma(\cdot)$, $\operatorname{SiLU}$, $\operatorname{GELU}$ | sigmoid and activation functions |

## 5. Performance and statistics

| Symbol | Meaning |
|---|---|
| $\beta$ | memory bandwidth (GB/s) — *not* the write gate $\beta_t$ |
| $\pi$ | compute throughput |
| $B$ | bytes read per token |
| $v$ | decode speed, tokens per second |
| $r_{\text{prefill}},\ r_{\text{decode}}$ | prefill and decode rates |
| $\alpha$ (in speculation) | per-token draft acceptance probability |
| $\gamma$ | draft length |
| $c$ | drafter cost ratio |
| $S$ | speed-up factor |
| $P_e=1-p$ | error probability |
| $\mathrm{ID}=-\log_2(P_e)/\text{GB}$ | intelligence density |
| $z=1.96$ | 95 % normal quantile |
| $\hat p=k/n$ | observed pass rate |

> **Note on reused letters.** $\alpha$ and $\beta$ appear both as attention gates and as speculation/bandwidth quantities; each chapter defines them locally.

---

◀ [20 · Deployment Guide](20-Deployment-Guide-Low-End) · **Next ▶** [A2 · Glossary](A2-Glossary)
