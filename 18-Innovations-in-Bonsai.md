# 18 · Innovations in Bonsai (and in Our Harness)

[Home](Home) › Part IV — Engineering and what comes next › **Innovations**

**In this chapter:** what is genuinely new in Ternary Bonsai 2, what is a smart *combination* of prior art, what is simply good engineering — with a prior-art map — plus the ideas in our own evaluation harness worth reusing.

> **Method.** We label each item **New**, **New combination** or **Prior art + engineering** based on the public record we could read. Novelty claims about an unpublished training process cannot be verified; those are marked *unknown*. Prior art is cited from general knowledge [BG].

---

## 1. Core ideas

Bonsai's contribution is less a single trick than an **integrated system**: a quantization format, a numerical trick (rotation), a selective-precision policy, kernels, and an evaluation protocol that *together* deliver 98 % retention at 1.76 bits per weight on a 27 B hybrid-attention model.

## 2. The prior-art map

| Prior work [BG] | Idea | Bits | Relation to Bonsai |
|---|---|---|---|
| Ternary Weight Networks (2016) | ternary weights with a scale and threshold | 1.58 | the quantizer family |
| **BitNet b1.58** (2024) | ternary weights, absmean scale, *trained from scratch* | 1.58 | same code alphabet; Bonsai converts an *existing* 27 B model |
| GPTQ (2022), AWQ (2023) | calibrated post-training weight quantization | 3–4 | candidate methods for the unpublished assignment stage |
| SmoothQuant (2022) | migrate activation outliers into weights | 8 | outlier problem, different remedy |
| **QuIP / QuIP#** (2023–24) | *incoherence processing* by random orthogonal transforms + lattice codebooks | 2–4 | rotation idea and its guarantees |
| **QuaRot** (2024) | randomized Hadamard rotations to remove outliers in weights, activations and KV | 4 | rotation, applied end-to-end |
| SpinQuant (2024) | *learned* rotations | 4 | alternative to fixed rotations |
| HQQ (2023) | calibration-free half-quadratic quantization | 2–4 | used for Bonsai's vision tower |
| llama.cpp `TQ1_0` / `TQ2_0` (2024) | ternary block formats (base-3 packing; 2-bit) | 1.69 / 2.06 | close relatives of `PTQ1_0` / `PQ2_0` |

## 3. Item by item

### 3.1 Ternary at 27 B with 98.2 % retention — *New (empirical result)*
BitNet-style ternary models were trained from scratch at small scale. Converting a **27-billion-parameter hybrid model** to ≈ 1.7 bits and retaining 83.9 / 85.4 on 20 hard benchmarks (xhigh reasoning) [WP] is a new data point. *How* it was achieved is the undisclosed stage ([Recipe](07-Compression-Recipe-Step-by-Step#3-stage-by-stage), stage 4).

### 3.2 Rotation as part of the *file format* — *New combination*
QuIP# and QuaRot rotate to make 2–4-bit quantization work; Bonsai (a) uses a **fixed** randomized Hadamard $R=\tfrac1{\sqrt n}H_nS$ with $n=1024$, (b) stores weights **in the rotated basis**, (c) lets the runtime apply the transform to activations as a fused sign-flip + FWHT, and (d) pays **zero storage** — the rotation is declared, not stored [WP][ART]. Our experiments show *why the combination matters*: with clipping-style ternary rounding the rotation cuts error from 93.6 % to 30.9 % on an outlier block — but it can *hurt* an oracle quantizer ([Outliers](04-Outliers-and-Smoothness#5-the-experiment-nobody-puts-in-the-blog-post-when-does-rotation-actually-help)).

### 3.3 Protecting the recurrence control path — *New for hybrid models*
Keeping 26,238,464 parameters (0.0976 %) — `in_proj_a/b`, `conv1d`, `A_log`, `dt_bias`, gated norms, RMSNorms and QK-norms — in bf16 is an architecture-aware policy: it identifies *which* tensors in a Gated-DeltaNet hybrid have compounding error ([Hybrid math](09-Hybrid-Attention-Math#5-why-the-small-state-path-tensors-stay-in-full-precision)). The previous release ternarized them; the effect of this one change is not isolated in the whitepaper [WP][ART].

### 3.4 Two packings for two bottlenecks — *Prior art + engineering*
`PQ2_0` (2.125 bpw, shift-and-mask unpack) and `PTQ1_0` (1.75 bpw, base-3 dense) mirror llama.cpp's ternary types but with an **FP16 scale per 128** and a documented trade-off per GPU ([Ternary](06-Ternary-Weights-and-Codes#44-neither-format-is-uniformly-faster)). The honest finding: *the denser format is not always faster.*

### 3.5 Hybrid-attention kernels with fused rotation — *Engineering (hard)*
Custom CUDA and Metal kernels that unpack ternary codes inside the GEMM, handle linear-attention layers, and fuse the sign flip into the transform's load path / parallelize FWHT over a thread block [WP]. Low-bit kernels for *hybrid* architectures are a real gap in open tooling.

### 3.6 Intelligence density — *New metric (with caveats)*
$-\log_2(1-p)/\text{GB}$ puts accuracy and size on one axis and rewards the high-score regime ([Metrics](11-Metrics-and-Intelligence-Density#3-intelligence-density-derived)). Useful for ranking; averages-as-probabilities and file-size-as-footprint limit it.

### 3.7 Evaluation transparency — *Good practice, rarely done*
Headline at **xhigh** effort *and* a **medium-effort appendix** (96.0 % retention); reporting **category** retention and the two long-horizon agent benchmarks outside the average (≈ 75 %) [WP]. The article itself highlights this honesty [ART].

### 3.8 Small-model extras — *Prior art + productization*
Multi-token-prediction heads and separate drafter models ("DFlash") for speculative decoding, a 4-bit KV option and image-token budgets, all documented in the demo repo [DEMO]. Speculative decoding is established; shipping it *with* a ternary base is a practical step.

### 3.9 Upstreaming — *Ecosystem*
The project's notes indicate that Hadamard-runtime support has been contributed to mainline llama.cpp while `PQ2_0`/`PTQ1_0` remain fork-specific [DEMO — verify current status before relying on it].

## 4. Summary table

| Item | Classification | Evidence in public record |
|---|---|---|
| ternary 27 B, 98.2 % retention | **New result** | whitepaper tables |
| fixed rotation stored-in-basis, zero storage | **New combination** | whitepaper §2.4, article |
| protect DeltaNet control path | **New for hybrids** | whitepaper Table 2 |
| `PTQ1_0` / `PQ2_0` | prior art + engineering | demo / PR notes |
| fused hybrid kernels | engineering | whitepaper §3, §A |
| intelligence density | new metric | whitepaper, article |
| code-assignment procedure | *unknown* | not published |

## 5. Innovations in *our* harness worth reusing

| Idea | Why it is useful |
|---|---|
| **`truncated` as its own status** + accuracy defined over graded tests only | makes token-budget effects visible instead of hiding them in "failures" |
| **reference / wrong self-test** for every grader | catches grader bugs before they masquerade as model failures |
| **mutation scoring** of model-written unit tests | grades test *quality*, not just test *existence* |
| **tool-trace grader** with injected failures and injections | measures agentic robustness, not tool-name mentions |
| **prefix groups** in the shard planner | long-context cost paid once, per the prompt cache |
| **fake OpenAI-compatible server** + e2e job | test the pipeline without the 27 B model; run on every push |
| **locally generated vision images** with hashes | unambiguous ground truth, no network dependence |
| **resource monitor + failure classification** (`-9` ⇒ OOM) | failures are *diagnosable* |

---

## Questions and answers

<details>
<summary><b>Q1. What is the main difference between BitNet b1.58 and Bonsai?</b></summary>

BitNet b1.58 trains a ternary model from scratch; Bonsai starts from a pre-trained 27 B FP16 model and converts it (with rotation, protected tensors and an unpublished assignment procedure), keeping most of its benchmark quality.

</details>

<details>
<summary><b>Q2. Which Bonsai ingredient directly reuses QuIP#/QuaRot ideas?</b></summary>

The use of randomized Hadamard rotations to reduce outliers before low-bit quantization. Bonsai's twist is the fixed block size (1024), storing weights in the rotated basis with zero extra storage, and fusing the activation transform into the kernels.

</details>

<details>
<summary><b>Q3. Why is protecting 0.0976 % of parameters an "innovation" rather than a footnote?</b></summary>

It encodes an architectural insight: in a hybrid recurrent layer a handful of control tensors dominate error propagation. Knowing *which* tensors to protect — and that they total only 52 MB — is what makes extreme compression of the rest safe.

</details>

<details>
<summary><b>Q4. Can we call the rotation "novel" given QuaRot?</b></summary>

Not by itself. The novelty is in the combination and integration (format, kernels, scale of application). Our toy experiment even shows rotation's benefit is conditional on the quantizer, so the *system* matters more than the transform.

</details>

<details>
<summary><b>Q5. Which of our harness ideas would you adopt first in another project?</b></summary>

The reference/wrong self-test and the `truncated` status. Together they stopped two grader bugs from being misread as model weaknesses and exposed that a quarter of our compute went to unfinished reasoning.

</details>

---

◀ [17 · Building Efficient Giants](17-Building-Efficient-Giants-for-Low-End-Systems) · **Next ▶** [19 · Further Optimization Directions](19-Further-Optimization-Directions)
