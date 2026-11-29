# 02 · The Qwen3.8-27B Architecture

[Home](Home) › Part I — The model › **Qwen Architecture**

**In this chapter:** the hybrid layer pattern · every dimension · the two attention types · SwiGLU, RMSNorm, RoPE · embeddings, MTP, vision tower · a **first-principles parameter count that reproduces the whitepaper's 24.35 B** · why this base model suits aggressive compression.

> Bonsai 2 27B *"uses the same hybrid-attention architecture as Qwen3.8-27B"* [WP]. Nothing in the network topology is changed — only how the numbers are stored. So to understand what is being compressed we must understand Qwen3.8-27B.

---

## 1. Core ideas

Qwen3.8-27B is a **decoder-only language model with 64 blocks** and a hidden size of **5120**. Its distinguishing feature is *hybrid attention*: three of every four blocks use a **linear-attention** layer (Gated DeltaNet) whose memory does **not** grow with context; every fourth block uses a conventional **full softmax attention** layer (Gated Attention) with a growing KV cache.

$$
\text{64 blocks} \;=\; 16 \times \Big[\, 3 \times (\text{Gated DeltaNet} \to \text{FFN}) \;+\; 1 \times (\text{Gated Attention} \to \text{FFN}) \Big]
$$

```mermaid
flowchart TB
  T["token ids"] --> E["embedding 248,320 x 5120"]
  E --> G1
  subgraph G1["group x16"]
    direction TB
    L1["Gated DeltaNet + FFN"] --> L2["Gated DeltaNet + FFN"] --> L3["Gated DeltaNet + FFN"] --> L4["Gated Attention + FFN"]
  end
  G1 --> N["final RMSNorm"] --> H["lm_head 5120 x 248,320"] --> P["next-token logits"]
  M["MTP layer (multi-token prediction)"] -.-> H
```

| Property | Value | Source |
|---|---|---|
| Hidden size $d$ | 5120 | [QWEN] |
| Blocks | 64 = 48 linear-attention + 16 full-attention | [QWEN][WP Table 2] |
| Gated DeltaNet heads | 16 for Q/K, 48 for V, head dim 128 | [QWEN] |
| Gated Attention heads | 24 query heads, **4 KV heads**, head dim 256, partial RoPE (dim 64) | [QWEN] |
| FFN intermediate size | 17,408 (SwiGLU) | [QWEN] |
| Vocabulary | 248,320 (padded) | [QWEN] |
| Native context | 262,144 tokens (extensible to ≈ 1 M with YaRN) | [QWEN] |
| Vision encoder | 27 blocks, 0.47 B parameters | [WP Table 1] |
| Modes | thinking by default; `reasoning_effort` (medium / xhigh) | [QWEN][WP] |

## 2. The two attention layers in one page

### 2.1 Full (softmax) attention with grouped-query heads

For a sequence of $T$ tokens with hidden states $X\in\mathbb{R}^{T\times d}$:

$$
Q = XW_Q,\quad K = XW_K,\quad V = XW_V,\qquad
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_h}}+M\Big)V
$$

$M$ is the causal mask. **Grouped-query attention (GQA)** uses $h_q=24$ query heads but only $h_{kv}=4$ key/value heads, so each KV head serves $24/4 = 6$ query heads. This shrinks the cache by 6× relative to 24 KV heads. "Gated" attention multiplies the attention output elementwise by a learned sigmoid gate, $o = \sigma(g)\odot \mathrm{Attn}(\cdot)$ [BG, Qwen3-Next lineage]; consistent with the doubled query projection in the parameter count below [INF].

The **KV cache per token** is $2\,h_{kv}\,d_h$ values per full-attention layer:

$$
\underbrace{16}_{\text{layers}}\times 2\times \underbrace{4\times 256}_{h_{kv}d_h}\times 2\ \text{B} = 65{,}536\ \text{B} = 64\ \text{KiB/token}
$$

— exactly the 64 KiB the model card states [CALC]. At 262,144 tokens this is **16 GiB in FP16**; a *pure* full-attention 64-layer model of the same width would need **64 GiB** ([figure](#figure)).

### 2.2 Gated DeltaNet (linear attention with a learned update rule)

Instead of storing every past key and value, each head keeps a **fixed-size state matrix** $S_t\in\mathbb{R}^{d_k\times d_v}$ updated recurrently (derivation in [Hybrid Attention Math](09-Hybrid-Attention-Math)):

$$
S_t=\alpha_t\,S_{t-1}\big(I-\beta_t k_t k_t^{\top}\big)+\beta_t\,v_t k_t^{\top},\qquad o_t=S_t\,q_t
$$

The decay $\alpha_t$ and write strength $\beta_t$ are produced from the tiny `in_proj_a` / `in_proj_b` projections (5120 × 48), with learned `A_log` and `dt_bias` parameters; a short causal convolution (`conv1d`, kernel 4) mixes neighbouring tokens before the recurrence. These are exactly the tensors the whitepaper keeps in full precision (Table 2) — a fact that only makes sense once you know what they do ([why](09-Hybrid-Attention-Math#5-why-the-small-state-path-tensors-stay-in-full-precision)).

State size is **independent of context**: 48 layers × 48 V-heads × 128 × 128 = 37.7 M values ≈ 72 MiB in FP16 [CALC][INF].

<details>
<summary><b>Check yourself — why does hybrid attention make long context cheap?</b></summary>

Only 16 of 64 layers grow a KV cache, and each uses just 4 KV heads (GQA). The other 48 layers carry a constant-size state. Versus an all-attention stack of the same width the cache is 4× smaller; at 262 K tokens it is 16 GiB in FP16 instead of 64 GiB.

</details>

## 3. The feed-forward network, normalization and positions

* **SwiGLU FFN** [BG]: $\mathrm{FFN}(x)=W_{\text{down}}\big(\mathrm{SiLU}(W_{\text{gate}}x)\odot W_{\text{up}}x\big)$ with three matrices of size $5120\times17408$ ⇒ $3\cdot5120\cdot17408 = 267.4$ M parameters per block, **17.1 B in total — 63 % of the model**.
* **RMSNorm** [BG]: $\mathrm{RMSNorm}(x)=\dfrac{x}{\sqrt{\tfrac1d\sum_i x_i^2+\epsilon}}\odot\gamma$. Two norms per block (pre-attention, pre-FFN) plus a final one: $5120\times(2\cdot64+1)=660{,}480$ parameters — kept in full precision [WP].
* **QK-norm** on the 16 attention layers: 256-wide $\gamma$ for Q and for K ($2\cdot256\cdot16 = 8{,}192$ parameters), also full precision [WP].
* **RoPE** [BG] rotates pairs of query/key coordinates by position-dependent angles. Only 64 of the 256 head dimensions are rotated ("partial RoPE"), leaving the rest position-free.

## 4. Embeddings, MTP and the vision tower

* **Token embedding and `lm_head` are untied**: $2\times248{,}320\times5120 = 2.54$ B parameters — matches the whitepaper's 2.54 B [CALC]. (In the whitepaper's accounting these are quantized with the rest of the language model.)
* **Multi-token prediction (MTP)**: an auxiliary layer that predicts further-ahead tokens; useful as a built-in drafter for speculative decoding ([Runtime](08-Runtime-Kernels-and-Memory#6-speculative-decoding)) [QWEN][DEMO].
* **Vision tower**: a 27-block transformer (0.47 B) that turns image patches into embeddings; shipped as a separate `mmproj` file ([Multimodal](10-Multimodal-Inputs)).

## 5. Deep dive: reproducing the 24.35 B

We can rebuild the whitepaper's Table 1 from the dimensions alone (`figures/verify_numbers.py`, section B):

| Component | Formula | Parameters |
|---|---|---|
| Gated DeltaNet layer (× 48) | $d(2\cdot2048+6144)+d\cdot6144\ (\text{z-gate})+d\cdot6144\ (\text{out})+2\cdot d\cdot48\ (a,b)+10240\cdot4\ (\text{conv})+224$ | 115.88 M each → **5.562 B** |
| Gated Attention layer (× 16) | $d\cdot2\cdot6144\ (Q+\text{gate})+2\cdot d\cdot1024\ (K,V)+6144\cdot d\ (O)+512$ | 104.86 M each → **1.678 B** |
| SwiGLU FFN (× 64) | $3\cdot5120\cdot17408$ | 267.39 M each → **17.113 B** |
| RMSNorm | $5120\cdot129$ | 0.66 M |
| **Blocks total** | | **24.353 B** (whitepaper: 24.35 B) ✔ |
| Embedding + `lm_head` | $2\cdot248320\cdot5120$ | **2.543 B** (whitepaper: 2.54 B) ✔ |
| **Language model** | | **26.896 B → 53.79 GB in FP16** (whitepaper: 53.80 GB) ✔ |

Here $2048 = 16\times128$ (Q and K width) and $6144 = 48\times128$ (V width), so the fused QKV projection is $5120\to10240$, matching the `conv1d` channel count 10,240 in the whitepaper's Table 2 [INF mapping, CALC arithmetic]. The full-precision list from the whitepaper adds up exactly:

| Tensor (kept in bf16) [WP Table 2] | Shape | Count | Parameters |
|---|---|---|---|
| `in_proj_a`, `in_proj_b` | 5120 × 48 | 48 layers × 2 | 11,796,480 × 2 |
| `conv1d` | 10240 × 4 | 48 | 1,966,080 |
| `A_log`, `dt_bias`, gated-norm `weight` | 48, 48, 128 | 48 | 10,752 |
| layer norms | 5120 | 129 | 660,480 |
| `q_norm`, `k_norm` | 256 | 16 × 2 | 8,192 |
| **Total** | | | **26,238,464 = 0.0976 %** ✔ |

This agreement (to the digit) is why we trust the structural reading: the architecture *is* what the model card says, and Bonsai's "protected tensors" are precisely the small recurrence-control path of the DeltaNet layers plus normalizations.

<a id="figure"></a>
<p align="center"><img src="images/fig_kv_cache.png" width="640" alt="KV cache memory versus context for hybrid and full attention"></p>

## 6. Why this base model is a good compression target

1. **Most parameters are in huge dense matrices** — 99.9 % of the language model is in the FFN, QKV/out projections and embeddings, all amenable to ternary storage.
2. **The fragile parts are tiny** — the recurrence-control tensors are 0.0976 % of parameters, so keeping them in bf16 costs 52 MB.
3. **Context memory is already small** — hybrid attention makes the *non-weight* memory low enough that a 5.9 GB model leaves room for long contexts on a 16 GB machine.
4. **The architecture is new for kernels** — existing low-bit inference stacks target pure full-attention models, which is why PrismML wrote custom hybrid kernels [WP §3].

---

## Questions and answers

<details>
<summary><b>Q1. How many layers use full attention, and why not all of them?</b></summary>

16 of 64 (25 %). Full attention is precise at retrieving exact tokens but its KV cache grows linearly with context and its compute grows quadratically; linear-attention layers keep a constant-size state. The 3 : 1 mix keeps retrieval ability while making 262 K-token contexts affordable.

</details>

<details>
<summary><b>Q2. Compute the KV-cache size at 100,000 tokens in FP16 and Q4_0.</b></summary>

Per token 65,536 B. FP16: $100{,}000\times65{,}536 = 6.55\times10^9$ B ≈ **6.10 GiB**. Q4_0 stores 4.5 bits per value (18 bytes per 32), a 3.56× reduction ⇒ **1.72 GiB** [CALC]. (The demo quotes ≈ 6.3 GiB for "100 K" because it uses a slightly larger token count.)

</details>

<details>
<summary><b>Q3. Why does the vocabulary matter for model size?</b></summary>

Untied input and output embeddings are each $V\times d = 248{,}320\times5120 = 1.27$ B parameters — 9.4 % of the whole language model. Large vocabularies shorten sequences but cost parameters.

</details>

<details>
<summary><b>Q4. What does "protected tensors stay in bf16" cost and buy?</b></summary>

Cost: 26.2 M parameters × 2 B = 52 MB, moving the model from 1.71 to 1.72 bits per weight. Benefit: the recurrence-control path (decay/write gates, short convolution, norms) is sensitive — errors there compound over the whole context — and the previous Bonsai release ternarized these tensors too [WP][ART].

</details>

<details>
<summary><b>Q5. Where is 63 % of the model, and why does that help quantization?</b></summary>

In the 64 SwiGLU FFNs (17.1 B of 26.9 B). They are plain dense matrix multiplications with no recurrence or normalization inside, so ternary + rotation applies uniformly and the fused low-bit GEMM kernel does most of the work.

</details>

---

◀ [01 · Big Picture](01-Big-Picture) · **Next ▶** [03 · Quantization Fundamentals](03-Quantization-Fundamentals)
