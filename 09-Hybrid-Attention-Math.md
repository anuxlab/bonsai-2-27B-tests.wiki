# 09 · Hybrid Attention Mathematics

[Home](Home) › Part II — Mathematics › **Hybrid Attention Math**

**In this chapter:** softmax attention and its cost · linear attention as a recurrent state · the **delta rule** derived as online gradient descent · the gated delta rule and how its parameters map onto the tensors Bonsai keeps in bf16 · **why errors in the state path compound** · complexity and memory tables · why a 3 : 1 hybrid.

> Qwen3.8-27B interleaves **Gated DeltaNet** (linear attention) and **Gated Attention** (softmax) in a 3 : 1 pattern [QWEN]. The whitepaper never names the layer type; we infer it from tensor names (`A_log`, `dt_bias`, `in_proj_a/b`, `conv1d`) and shapes, which match the published Qwen3-Next / Gated-DeltaNet design [INF][BG]. The *principle* below does not depend on that identification.

---

## 1. Core ideas

* **Softmax attention** keeps *every* past key and value: exact, but memory and per-token work grow with the context length $T$.
* **Linear attention** replaces the growing cache by a **fixed-size matrix state** $S_t$ updated token by token: memory is constant, per-token work is constant.
* **The delta rule** makes that state behave like an *error-correcting associative memory* instead of a running sum; **gating** adds forgetting.
* **Hybrid** = mostly cheap recurrent layers (48 of 64) plus a few exact-retrieval layers (16 of 64).

## 2. Softmax attention: cost model

For a new token at position $t$ with query $q_t$ and cached $K_{1:t},V_{1:t}$:

$$
o_t=\sum_{s\le t}\frac{\exp(q_t^\top k_s/\sqrt{d_h})}{\sum_{r\le t}\exp(q_t^\top k_r/\sqrt{d_h})}\,v_s
$$

| | per decoded token | stored |
|---|---|---|
| compute | $O(t\,d_h)$ per head — grows with context | |
| memory | | $O(t\,d_h)$ per head (the KV cache) |
| prefill (all $T$ tokens) | $O(T^2d_h)$ | $O(Td_h)$ |

For this model: 64 KiB per token across the 16 attention layers [CALC].

## 3. Linear attention: attention as a running memory

Drop the softmax: $o_t=\sum_{s\le t}v_s\,(k_s^\top q_t)$. Because $k_s^\top q_t=q_t^\top k_s$ and the sum is linear, regroup it:

$$
o_t=\Big(\sum_{s\le t}v_sk_s^\top\Big)q_t=S_t\,q_t,\qquad S_t=S_{t-1}+v_tk_t^\top\in\mathbb R^{d_v\times d_k}
$$

$S_t$ has a **fixed size** ($128\times128$ per head here) no matter how long the context. Per-token work: one outer-product update and one matrix-vector product, $O(d_kd_v)$.

**The catch.** Adding outer products stores at most $d_k$ *independent* associations; later writes interfere with earlier ones (retrieval is noisy when keys are not orthogonal). That is the exact-recall weakness the full-attention layers compensate for.

## 4. The delta rule: write only the *error*

View $S$ as a memory that should map a key to its value, $Sk\approx v$. After seeing the pair $(k_t,v_t)$ take one gradient step on $\tfrac12\|Sk_t-v_t\|^2$ with step size $\beta_t$:

$$
S_t=S_{t-1}-\beta_t\,(S_{t-1}k_t-v_t)\,k_t^\top=S_{t-1}\big(I-\beta_tk_tk_t^\top\big)+\beta_t\,v_tk_t^\top
$$

* $S_{t-1}(I-\beta_tk_tk_t^\top)$ **erases** what the memory currently predicts for key $k_t$;
* $\beta_tv_tk_t^\top$ **writes** the new value.

If $\|k_t\|=1$ then $S_tk_t=(1-\beta_t)S_{t-1}k_t+\beta_tv_t$, and for $\beta_t=1$ the stored value is *replaced exactly*: $S_tk_t=v_t$. Unlike pure accumulation, repeated writes to the same key do not pile up.

**Gating** adds a forgetting factor $\alpha_t\in(0,1)$ [BG, Gated DeltaNet]:

$$
\boxed{\,S_t=\alpha_t\,S_{t-1}\big(I-\beta_tk_tk_t^\top\big)+\beta_t\,v_tk_t^\top,\qquad o_t=S_t\,q_t\,}
$$

### 4.1 Where the parameters come from (mapping to the tensors in the whitepaper) [INF]

| Quantity | Computation | Tensor kept in bf16 [WP Table 2] |
|---|---|---|
| decay $\alpha_t=e^{g_t}$, $g_t=-\exp(A_{\log})\cdot\operatorname{softplus}(a_t+\text{dt\_bias})$ | $a_t=x_tW_a$ | `in_proj_a` (5120×48), `A_log` (48), `dt_bias` (48) |
| write strength $\beta_t=\sigma(b_t)$ | $b_t=x_tW_b$ | `in_proj_b` (5120×48) |
| short causal convolution (kernel 4) over the 10,240 q/k/v channels | $\tilde x_t=\sum_{j=0}^3c_j\odot x_{t-j}$ | `conv1d` (10240×4) |
| output normalization | gated RMSNorm, 128 wide | `norm.weight` (128) |

*One 5120→48 projection yields one scalar per value-head per token*, which is why these matrices are small (245,760 parameters each) yet decisive.

## 5. Why the small state-path tensors stay in full precision

*Decay compounds.* After $T$ tokens a memory written at time $s$ survives with factor

$$
\prod_{t=s+1}^{T}\alpha_t=\exp\Big(\sum_{t=s+1}^{T}g_t\Big)
$$

An error $\varepsilon$ (relative) on the log-decay changes this to $\exp\big((1+\varepsilon)\sum g_t\big)$, i.e. the *log-retention error* is $\varepsilon\sum g_t$ — **linear in the context length**. Worked example: average $g=-0.01$ per token, $T=1000$: $\sum g=-10$, retention $e^{-10}$; with a 5 % error the exponent is $-9.5$ — a 65 % change ($e^{0.5}=1.65$) in how strongly the distant past survives, applied on *every* later token.

*`A_log` sits in an exponent.* The decay rate is $\exp(A_{\log})$; an absolute error $\delta$ in $A_{\log}$ multiplies the decay rate by $e^{\delta}$. A ternary code for a 48-vector would have errors of order 1 ⇒ rates off by $e^{\pm1}\approx2.7\times$. And the saving is trivial (48 numbers).

*`conv1d` has 4 taps per channel.* A ternary code of a 4-tap filter is an extremely coarse filter; the tensor is only 1.97 M parameters.

*Gates multiply the state*, so their errors are not averaged out the way independent weight noise is in a dense matmul ([Quantization](03-Quantization-Fundamentals#22-from-weight-error-to-output-error)).

**Conclusion.** The tensors that control *how the state evolves* are tiny (26.2 M parameters ≈ 0.0976 % of the model) and disproportionately sensitive, so protecting them costs 52 MB. The previous Bonsai release ternarized them [WP]; Bonsai 2 does not, and PrismML lists this among the changes behind the quality improvement [ART] (without isolating its contribution).

<details>
<summary><b>Check yourself — a layer has $g=-0.002$ per token. After 4,000 tokens, what fraction of an old memory remains, and what if $g$ is mis-stored by 10 %?</b></summary>

$\sum g=-8$, retention $e^{-8}=3.4\times10^{-4}$. With $g$ off by 10 %: $e^{-8.8}=1.5\times10^{-4}$ — less than half of the correct value (a factor $e^{-0.8}=0.45$). A 10 % error in a gate becomes a 2.2× change in long-range memory.

</details>

## 6. Chunkwise computation for prefill [BG]

A token-by-token recurrence is too slow for long prompts. The **chunkwise** algorithm splits the sequence into chunks of size $C$: inside a chunk the update is expressed with dense matrix products (with a causal, decay-weighted mask), and only the $d_k\times d_v$ state is passed between chunks. Cost $O(TCd+Td^2)$ — linear in $T$ — with GPU-friendly matmuls. This is what the fused hybrid kernels implement.

## 7. Complexity and memory at a glance

| | Softmax attention | (Gated) DeltaNet |
|---|---|---|
| per-token decode compute | $O(t\,d_h)$ | $O(d_kd_v)$ |
| memory vs context | **grows** $O(t)$: 64 KiB/token for the 16 layers | **constant**: 48 layers × 48 heads × 128 × 128 ≈ 37.7 M values (≈ 72 MiB FP16) [CALC][INF] |
| exact recall of a distant token | yes | approximate (finite capacity) |
| prefix reuse (prompt cache) | any position | only at stored **checkpoints** ([observed](08-Runtime-Kernels-and-Memory#7-cache-kv-prompt-cache-and-recurrent-state-checkpoints)) |

## 8. Why a 3 : 1 hybrid, and what we measured

*Capacity.* A linear layer can hold only ~$d_k=128$ independent associations per head; a softmax layer indexes *all* $t$ tokens exactly. Interleaving one softmax layer after three recurrent ones lets the network use the cheap layers for fluent local/global mixing and the expensive ones for precise lookup.

*Memory.* The all-attention counterpart would need 64 GiB of KV at 262 K tokens versus 16 GiB here (and 4.5 GiB with Q4_0) [CALC].

*Our evidence (consistent, not a proof).* In our synthetic long-context test the model retrieved needles placed at start/middle/end, resolved a "correction" statement, and added two retrieved numbers at 1 K, 2 K, 4 K **and 6.8 K** tokens with **20 of 20 correct** — including against near-duplicate distractors ([Results](14-Results#6-long-context)). Five questions per length and a simple needle structure cannot test the finite-capacity limit; they only show it is not hit at these lengths.

---

## Questions and answers

<details>
<summary><b>Q1. Derive the delta-rule update from a loss function.</b></summary>

Loss $\mathcal L=\tfrac12\|Sk_t-v_t\|^2$. Gradient w.r.t. $S$: $(Sk_t-v_t)k_t^\top$. One step of size $\beta_t$: $S_t=S_{t-1}-\beta_t(S_{t-1}k_t-v_t)k_t^\top=S_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$.

</details>

<details>
<summary><b>Q2. Why is the state of a linear-attention layer constant-size?</b></summary>

It is a $d_k\times d_v$ matrix that is *updated in place* each token; the whole past is compressed into it. Nothing indexed by position is stored.

</details>

<details>
<summary><b>Q3. What does the gate $\alpha_t$ do, and what would $\alpha_t\equiv1$ mean?</b></summary>

$\alpha_t<1$ exponentially forgets old content, keeping the state from saturating. $\alpha\equiv1$ means never forget; with the delta write the state can still overwrite per key, but unrelated old associations persist and interfere.

</details>

<details>
<summary><b>Q4. Compute the recurrent-state size per layer and in total (values).</b></summary>

Per layer: 48 value heads × 128 × 128 = 786,432 values. Total for 48 layers: 37,748,736 ≈ 37.7 M values ⇒ 72 MiB at FP16 / 144 MiB at FP32 [CALC][INF].

</details>

<details>
<summary><b>Q5. Why does hybrid attention complicate prompt caching?</b></summary>

The KV part can be truncated to any prefix length, but the recurrent state cannot be rewound. Servers store state checkpoints at coarse positions and resume from the nearest — we saw ≈ 0.5 K tokens re-processed after every cached prefix.

</details>

<details>
<summary><b>Q6. Argue why quantizing `A_log` to 1.6 bits is a bad idea.</b></summary>

It lies in an exponent: absolute error $\delta$ multiplies the decay rate by $e^{\delta}$; ternary coding of 48 values has $\delta\sim1$ ⇒ rates off by ≈ 2.7×, and the memory saved is a few bytes.

</details>

---

◀ [08 · Runtime, Kernels and Memory](08-Runtime-Kernels-and-Memory) · **Next ▶** [10 · Multimodal Inputs](10-Multimodal-Inputs)
