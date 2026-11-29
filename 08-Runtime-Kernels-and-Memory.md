# 08 · Runtime, Kernels and Memory

[Home](Home) › Part II — Mathematics › **Runtime, Kernels and Memory**

**In this chapter:** why decoding is a *bandwidth* problem · the roofline model with real GPU/laptop/CI numbers · fused low-bit kernels and the activation FWHT · prefill vs decode · **what we actually observed about memory** · speculative decoding math · KV cache, prompt cache and recurrent-state checkpoints · energy per token.

---

## 1. Core ideas

A compressed file saves nothing if the runtime expands it back to FP16 in memory. Bonsai's kernels therefore read the **packed** weights and unpack inside the matrix multiply [WP §3]. Then the cost of generating one token is dominated by how many bytes must be streamed from memory:

$$
t_{\text{token}}\;\approx\;\max\!\Big(\frac{B_{\text{weights}}+B_{\text{KV/state}}}{\beta},\ \frac{F}{\pi}\Big)
$$

with $\beta$ the memory bandwidth, $\pi$ the compute throughput, $B$ the bytes read per token and $F$ the arithmetic operations. At **batch size 1** every weight is used once per token (≈ 2 FLOPs per weight, i.e. ≈ 2 FLOPs per 0.22 bytes at 1.75 bpw), so the bandwidth term wins on essentially all hardware.

## 2. The roofline in numbers

**Decode throughput ≈ $\beta_{\text{eff}}/B_{\text{weights}}$.** Rearranged, a measured tok/s tells us the *effective weight-read bandwidth* $\beta_{\text{eff}}=\text{tok/s}\times B$ (with $B=7.25$ GB for `PQ2_0`):

| Hardware | tok/s (TG128) [WP] | $\beta_{\text{eff}}$ [CALC] | rough peak bandwidth [BG] | utilization |
|---|---|---|---|---|
| RTX 5090 | 142.5 | 1033 GB/s | ≈ 1790 | ≈ 58 % |
| RTX 4090 | 90.9 | 659 GB/s | ≈ 1010 | ≈ 65 % |
| L4 (72 W) | 29.7 | 215 GB/s | ≈ 300 | ≈ 72 % |
| H100 SXM | 103.2 | 748 GB/s | ≈ 3350 | ≈ 22 % |
| A100 SXM | 74.0 | 537 GB/s | ≈ 2040 | ≈ 26 % |
| **M5 Pro (Metal)** | **27.7** | **201 GB/s** | — | the whitepaper's "≈ 201 GB/s of weight traffic" ✔ |
| *GitHub runner, Xeon 6975P-C* [OURS] | 1.12 | **8.1 GB/s** | — | — |
| *GitHub runner, EPYC 9V45* [OURS] | 3.10 | **22.3 GB/s** | — | — |

<p align="center"><img src="images/fig_roofline.png" width="680" alt="Roofline: decode tokens per second versus memory bandwidth for several model sizes"></p>

Observations:

* **Big data-center GPUs reach only 22–26 % of peak bandwidth** at batch 1: a 5120-wide matvec cannot keep 100+ SMs busy and kernel-launch/synchronization latency dominates. This is why a 4090 (cheaper, lower bandwidth) can *beat* an H100 on single-stream decoding with the `PTQ1_0` pack (96.7 vs 77.3 tok/s) [WP]. [INF]
* **Our CPU numbers are 8–22 GB/s** — far below typical DRAM peaks of tens to hundreds of GB/s for server parts. Part of that is that 4 vCPUs (shared hyper-threads) cannot saturate a many-channel memory system; part is kernel efficiency. There is headroom ([Further directions](19-Further-Optimization-Directions)).
* **Why quantization helps twice**: the same 201 GB/s that gives 27.7 tok/s for 7.25 GB would give $\le3.7$ tok/s for the 53.8 GB FP16 model [CALC].

<details>
<summary><b>Check yourself — predict decode speed of the 5.93 GB `PTQ1_0` file on a pure 100 GB/s machine.</b></summary>

$100/5.93\approx16.9$ tok/s as a ceiling; real kernels land below it, and `PTQ1_0`'s heavier unpacking may reduce it further.

</details>

## 3. Fused kernels and the activation FWHT

* **Fused low-bit GEMM** (CUDA): unpack ternary codes and apply group-wise scales *inside* the matrix multiply; "activations and numerically sensitive operations remain in higher precision" [WP §A.1]. **Metal/MLX**: packed weights, per-group FP16 scales, custom kernels for the hybrid stack, shared by the Python and Swift runtimes [WP].
* **Rotated basis**: before each folded matmul, "a fixed sign flip followed by a blockwise fast Walsh–Hadamard transform" [WP §A.2]. At batch 1 it is on the critical path of every projection. Two optimizations are described: **fusing the sign flip into the transform's load path** (Metal) and **parallelizing the transform across a full thread block** instead of one warp (CUDA) [WP].
* FLOP-wise the transform is negligible: for a $5120\to5120$ projection the matvec costs $2\times5120^2=52$ MFLOP versus $5\times10{,}240=51$ k additions for the FWHT — a ratio of 0.1 %. Its cost is **latency and memory passes**, not arithmetic, which is why the whitepaper lists rotation overhead as "the most direct remaining lever on on-device decode latency" [WP §5][CALC].

## 4. Prefill is a different regime

Prompt processing multiplies a $d\times T$ block of activations by the weights, reusing each weight $T$ times — **compute-bound**. Whitepaper PP512 (tok/s): RTX 5090 4121, H100 SXM 2467, M5 Max 765, M5 Pro 397, M4 Pro 125 [WP]. The rotation cost is amortized over many tokens, so it matters little here. On CPUs we measured **4.5–6.3 tok/s** prefill that *rises with prompt length* (batching efficiency): 4.5 (19-token prompt) → 6.0 (135) → 6.2 (423) → 6.3 (811) [OURS]. At that rate a 4 K-token prompt costs ≈ 10 minutes and an 8 K-token prompt ≈ 12 minutes on the faster CPU ([Results](14-Results#6-long-context)).

## 5. Memory accounting: what we actually observed

A clean model of memory use:

$$
M_{\text{total}}\;=\;\underbrace{B_{\text{weights}}}_{7.2\text{ GB}}+\underbrace{M_{\text{KV}}}_{64\text{ KiB}\times T}+\underbrace{M_{\text{state}}}_{\approx72\text{–}144\text{ MiB}}+\underbrace{M_{\text{act}}}_{\text{compute buffers}}+M_{\text{runtime}}+M_{\text{OS}}
$$

On paper a 7.2 GB model with an 8 K context should need ≈ 8 GB. **We measured much more** on 16 GB GitHub runners [OURS]:

| Measurement | Value |
|---|---|
| model file | 7.206 GB (7,206,168,928 B) |
| server resident set (RSS), 5 s after load | **≈ 13.4 GB** |
| peak server RSS across all shards | **15,142 MB** |
| lowest `MemAvailable` | **124 MB** |
| peak swap in use | ≈ 1.3 GB (of 3 GiB) |
| peak memory-pressure (PSI `some` avg10) | up to **38.8 %** (stress shard) |
| server restarts caused by memory | **0** (one intentional `kill -9` test) |

The model never crashed, but a 7.2 GB file used ≈ **2×** its size in RSS. Two candidate explanations, neither confirmed because our server log does not print buffer sizes [INF]:

1. **Duplicate weights.** CPU backends often *repack* weights into an interleaved layout for SIMD. If the repacked copy is anonymous memory while the original file stays memory-mapped, resident memory ≈ 2× file size — the mapped pages are reclaimable but counted in RSS.
2. **`MemAvailable` is conservative.** The pages of a memory-mapped file that are touched on every token are the *working set*; the kernel's `MemAvailable` heuristic may not count them as freely reclaimable, so "124 MB available" overstates the danger — yet swap use and PSI of up to 38.8 % show real pressure.

> **Practical consequence.** On a 16 GB CPU-only machine the usable model footprint is closer to **2 × 7.2 GB** than 7.2 GB. Experiments worth running: `--no-mmap`, a smaller file (`PTQ1_0`, 5.9 GB), smaller context, and logging buffer sizes at load.

Also from our logs: **model load ≈ 8–10 s** (memory-mapped), server ready in ≈ 10 s, and a post-`kill -9` restart took ≈ 20 s ([Results](14-Results#8-stress-and-reliability)).

**A harness bug we found here.** Our workflow tried to create an 8 GiB swapfile to relieve pressure; the log shows `fallocate: Text file busy` — the runner's existing 3 GiB `/swapfile` was already active, so the extra swap never existed ([What worked](15-What-Worked-and-What-Did-Not#4-infrastructure-and-harness-lessons)).

## 6. Speculative decoding

Because decoding is bandwidth-bound, producing several tokens per weight pass is a pure win. A cheap **drafter** proposes $\gamma$ tokens; the big model verifies all of them in one pass (cost ≈ one decode step) and accepts the longest correct prefix. With per-token acceptance probability $\alpha$ and drafter cost ratio $c$ (drafter time / target time), the expected speed-up is

$$
S=\frac{1-\alpha^{\gamma+1}}{(1-\alpha)\,(\gamma c+1)}
$$

| $\alpha$ | $\gamma=4,\ c=0.1$ | $\gamma=8,\ c=0.1$ |
|---|---|---|
| 0.6 | ×1.65 | ×1.37 |
| 0.7 | ×1.98 | ×1.78 |
| 0.8 | ×2.40 | ×2.40 |
| 0.9 | ×2.93 | ×3.40 |

[CALC]. The Qwen model has a built-in **MTP head** (multi-token prediction), and the small Bonsai 2 models ship with MTP heads and separate "DFlash" drafters in the demo repo [QWEN][DEMO]; the 27B demo uses its own drafter options. We did not benchmark speculative decoding.

## 7. Cache: KV, prompt cache and recurrent-state checkpoints

* **KV cache** (16 attention layers): 64 KiB/token in FP16, **18 KiB/token** with Q4_0 (3.56×) ⇒ 4.5 GiB at 262 K tokens [CALC][DEMO].
* **Prompt cache.** llama-server reuses the cached prefix when a new prompt starts the same way. In our performance test an identical 227-token prompt went from **38.4 s to 1.9 s (20×)** with 223 of 227 tokens served from cache [OURS].
* **A hybrid-model subtlety — we observed a near-constant uncached remainder.** In the long-context suite every follow-up question over the same document reported `cached_tokens` that left **507–528 prompt tokens to re-process** (the question itself plus the gap back to the last checkpoint) — at 1 k, 2 k, 4 k and 8 k contexts alike — so follow-up latency stayed ≈ 60–94 s regardless of document length ([figure](#cache-figure)). A KV cache can be truncated to any position, but a *recurrent* state cannot be rewound; the server must restore the state from a stored **checkpoint**, and only checkpoints at coarse positions exist [INF, consistent with the demo's prompt-cache notes]. The practical rule: *ask many questions about one long document in one session* — the cold prefill is paid once, but each follow-up still re-processes ≈ 0.5 K tokens.

<a id="cache-figure"></a>
<p align="center"><img src="images/fig_long_context_latency.png" width="640" alt="Cold versus cached latency for long-context questions"></p>

## 8. Energy per token

$$
e\;[\text{mWh/token}]=\frac{P\,[\text{W}]}{3.6\times\text{tok/s}}
$$

Whitepaper RTX 5090: 0.582 mWh/token at 142.5 tok/s ⇒ implied board power $0.582\times3.6\times142.5=299$ W; L4: 0.629 mWh at 29.7 tok/s ⇒ 67 W (the table labels it "72 W") [WP][CALC]. For the M5 Pro the whitepaper reports power directly (32.8 W CPU+GPU at 27.0 tok/s ⇒ 1.21 J/token) and refuses a cross-platform energy comparison because Apple's `powermetrics` excludes DRAM power [WP].

---

## Questions and answers

<details>
<summary><b>Q1. Why does halving the weight bytes roughly double decode speed?</b></summary>

At batch 1 each token reads all weights once, so $t_{\text{token}}\approx B/\beta$. Halving $B$ halves $t$ if the kernel stays bandwidth-bound and unpacking is cheap.

</details>

<details>
<summary><b>Q2. A runner decodes `PQ2_0` at 1.12 tok/s. What is the effective bandwidth?</b></summary>

$1.12\times7.206\text{ GB}=8.1$ GB/s [CALC]; at 3.10 tok/s (EPYC 9V45) it is 22.3 GB/s. The same labeled runner gave a 2.8× spread.

</details>

<details>
<summary><b>Q3. Why is the Hadamard transform cheap in FLOPs but still a latency issue?</b></summary>

It is 0.1 % of the matvec FLOPs, but it is a separate pass over the activation (memory traffic), has $\log_2n$ dependent stages that serialize within a thread block, and sits on the critical path before *every* projection at batch 1 [WP].

</details>

<details>
<summary><b>Q4. Our 7.2 GB model showed ≈ 15 GB RSS. Name two possible reasons and one experiment.</b></summary>

(1) Repacked weights held as an anonymous copy while the mmapped file pages remain resident; (2) mmapped working-set pages counted in RSS and treated conservatively by `MemAvailable`. Experiment: run with `--no-mmap` and log load-time buffer sizes; compare with `PTQ1_0`.

</details>

<details>
<summary><b>Q5. Compute the speculative speed-up for $\alpha=0.8,\gamma=4,c=0.1$.</b></summary>

$S=(1-0.8^5)/((1-0.8)(4\cdot0.1+1))=(1-0.32768)/(0.2\times1.4)=0.67232/0.28=2.40$ ✔.

</details>

<details>
<summary><b>Q6. Why can't a hybrid model's prompt cache restore an arbitrary prefix?</b></summary>

The linear-attention layers carry a *state* that summarizes the whole prefix in a fixed-size matrix; it cannot be "un-updated" to an earlier position. The server keeps checkpoints and restarts from the nearest one, which explains the near-constant 507–528-token remainder we measured [INF].

</details>

---

◀ [07 · The Recipe, Step by Step](07-Compression-Recipe-Step-by-Step) · **Next ▶** [09 · Hybrid Attention Math](09-Hybrid-Attention-Math)
