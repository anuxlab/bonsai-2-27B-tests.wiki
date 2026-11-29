# 10 · Multimodal Inputs

[Home](Home) › Part II — Mathematics › **Multimodal Inputs**

**In this chapter:** how an image becomes tokens · patch embedding math · the projector · why the vision tower is quantized differently from the language model · HQQ 4-bit explained · **measured image-token cost and latency** · how we tested vision without external URLs.

---

## 1. Core ideas

A text-only language model reads a sequence of token embeddings $e_1,\dots,e_T\in\mathbb R^{5120}$. A **vision-language model** lets some of those vectors come from an image:

```mermaid
flowchart LR
  I["image H x W x 3"] --> P["split into p x p patches"]
  P --> L["linear patch embedding"]
  L --> V["vision transformer<br/>27 blocks, 0.47 B params"]
  V --> M["merge neighbouring patches"]
  M --> J["projector MLP to 5120-d"]
  J --> S["image tokens"]
  T["text tokens"] --> C["interleaved sequence"]
  S --> C
  C --> LLM["language model<br/>(ternary Bonsai)"]
```

The language model is unchanged: it simply attends over a mixed sequence of text and image "tokens". Everything specific to vision lives in the tower and projector, shipped as a separate **`mmproj`** file [DEMO][WP].

## 2. The math of turning pixels into tokens

**Patch embedding.** Cut the image into non-overlapping $p\times p$ patches and flatten each into a vector $x_i\in\mathbb R^{3p^2}$. A learned matrix $E\in\mathbb R^{d_v\times3p^2}$ maps it to the tower's width, plus a position code:

$$
z_i^{(0)}=E\,x_i+\pi_i,\qquad i=1,\dots,N,\quad N=\frac{H}{p}\cdot\frac{W}{p}
$$

**Vision transformer.** 27 blocks of self-attention (every patch attends to every patch — *bidirectional*, no causal mask) and MLPs produce contextual patch features $z_i^{(27)}$.

**Merging and projection.** To limit sequence length, neighbouring patches (typically a $2\times2$ group) are concatenated and projected by an MLP into the language model's width:

$$
u_j=\big[z_{a};z_{b};z_{c};z_{d}\big]\ \longmapsto\ t_j=W_2\,\operatorname{GELU}(W_1u_j)\in\mathbb R^{5120}
$$

**Token count.** The Bonsai demo documents roughly **one image token per 32 × 32 pixels** [DEMO]; consistent with $p=16$ and a $2\times2$ merge [INF — the tower's exact configuration is not published]. So

$$
N_{\text{img}}\;\approx\;\Big\lceil\frac{H}{32}\Big\rceil\Big\lceil\frac{W}{32}\Big\rceil
$$

e.g. $336\times336\to11\times11=121$ tokens. Compute scales with $N$ in the tower ($N^2$ attention) and linearly in the language model's prefill.

### 2.1 What we measured [OURS]

| Image | Size (px) | Total prompt tokens | Latency |
|---|---|---|---|
| 5 red circles + 3 squares | 336 × 336 | 150 | 33 s |
| green triangle | 336 × 336 | 146 | 32 s |
| text "BONSAI-2027" | 400 × 140 | 80 | 25 s |
| bar chart | 336 × 336 | 147 – 150 | 32 – 33 s |
| table | 340 × 300 | 133 | 30 s |
| equation | 340 × 140 | 73 | 18 s |

Total prompt tokens include ≈ 20–45 text tokens. A least-squares fit of (total − text tokens) against pixel area gives ≈ 1.2 tokens per 1024 px² (e.g. ≈ 130 tokens at 336²) — in line with ≈ 121 tiles plus marker tokens [CALC]. At our ≈ 4.5–6 tok/s CPU prefill, a 336² image costs ≈ 25 s before the first answer token; two tests that wrote a sentence (29–36 tokens at 1.1 tok/s) took ≈ 60 s.

The server printed a warning in our first (v1) run that Qwen-VL-style models may need a higher **minimum image-token budget** for grounding tasks (`--image-min-tokens`); the demo exposes image-token limits for the same reason [OURS][DEMO]. Higher budgets cost proportionally more prefill — painful on CPU.

## 3. Why the vision tower is *not* ternary

| | Language model | Vision tower |
|---|---|---|
| parameters | 26.9 B | **0.47 B** (1.7 %) |
| storage in Bonsai 2 | ternary 1.75–2.125 bpw (+ protected tensors) | **HQQ 4-bit**, 0.63 GB in a Q8_0 container; BF16 reference 0.93 GB [WP Table 4] |
| savings if ternarized | — | only ≈ 0.5 GB |
| risk | well-characterized | fine spatial detail, counting and OCR are fragile |

The tower is **small**, so keeping 4-bit costs little; and it is the first thing every pixel passes through, so its errors propagate into every image token. The result is visible in the whitepaper: the **vision category falls the most** (81.64 → 78.59, −3.05 points), compared with −0.59 on coding and −0.49 on math [WP] — evidence that multimodal quality is a separate budget from text quality, not that 4-bit is the culprit (the whitepaper does not ablate it). [INF]

### 3.1 HQQ in one page [BG]

**Half-Quadratic Quantization** quantizes weights *without calibration data* by solving, per group, for the zero-point $z$ (scale fixed) that minimizes a robust sparsity-promoting loss of the quantization error:

$$
\min_{z}\ \big\|\,W-Q_z^{-1}\!\big(Q_z(W)\big)\big\|_p^p,\qquad 0<p<1
$$

Because $\ell_p$ with $p<1$ is non-convex and non-smooth, *half-quadratic splitting* introduces an auxiliary error variable $W_e$ and alternates a closed-form shrinkage update of $W_e$ with a closed-form update of $z$. The $\ell_{p<1}$ loss tolerates a **few large errors** on outlier weights in exchange for very small errors on the rest — a good fit for heavy-tailed weights, and fast (minutes, no data).

<details>
<summary><b>Check yourself — why does the vision tower get 4 bits while the language model gets 1.75?</b></summary>

It holds 1.7 % of the parameters, so the extra bits cost ≈ 0.5 GB; and image features are the *input* to everything downstream, so their quantization noise is amplified rather than corrected. Spending bits where they are cheap and sensitive is the same logic as protecting the 26 M recurrence tensors.

</details>

## 4. How we tested vision (and what went wrong in version 1)

**v1.** Two tests passed Wikimedia image *URLs* to the server. Both failed instantly with HTTP 500 — llama-server could not fetch the image (0.1 s). That is an **infrastructure** failure, not a model failure, and it taught us to never depend on external URLs.

**v2.** The harness draws its own images with Pillow, with **ground truth known by construction**, embeds them as base64 data URIs and records each image's SHA-256. Ten tests:

| Test | Skill | Result |
|---|---|---|
| vision-01 | counting (5 red circles among distractors) | ✔ `5` |
| vision-02 | colour of a shape | ✔ `Green` |
| vision-03 | OCR of "BONSAI-2027" | ✔ |
| vision-04 / 05 | bar-chart tallest / read value | ✔ `C`, `7` |
| vision-06 | spatial relation (left/right) | ✔ `left` |
| vision-07 | table cell lookup | ✔ `12` |
| vision-08 | solve the equation shown (12 + 30) | ✔ `42` |
| vision-09 | **honesty on a blank image** | ✔ "There is no animal shown…" |
| vision-10 | one-sentence scene description | ✔ |

**10 / 10 passed**, with the multimodal projector loaded and the server reporting vision support. Treat this as a smoke test: synthetic, clean, high-contrast images are far easier than photographs, and ten items cannot measure the 3-point category gap PrismML reports.

---

## Questions and answers

<details>
<summary><b>Q1. How many image tokens does a 1024 × 768 image produce at one token per 32 × 32 pixels?</b></summary>

$\lceil1024/32\rceil\times\lceil768/32\rceil=32\times24=768$ tokens — at 5 tok/s CPU prefill that is ≈ 2.5 minutes before any answer text. Image-size budgets matter on weak hardware.

</details>

<details>
<summary><b>Q2. Why is attention in the vision tower bidirectional while the language model's is causal?</b></summary>

An image has no temporal order: every patch may use every other patch. Text generation must not look at future tokens, so the language model uses a causal mask.

</details>

<details>
<summary><b>Q3. What does the projector do?</b></summary>

It maps merged patch features from the tower's width into the language model's 5120-dimensional embedding space so image tokens can sit in the same sequence as text-token embeddings.

</details>

<details>
<summary><b>Q4. Why did we generate test images instead of linking to photos?</b></summary>

(1) The server could not fetch remote URLs reliably (v1: HTTP 500 in 0.1 s); (2) generated images have exact ground truth; (3) they are reproducible and hash-recorded; (4) a failure can be attributed to the model or to infrastructure unambiguously.

</details>

<details>
<summary><b>Q5. Why is a "no animal in this image" test valuable?</b></summary>

It checks that the model reports absence instead of hallucinating a plausible object — a calibration failure that exact-answer vision tests miss. The model answered "There is no animal shown in this image."

</details>

---

◀ [09 · Hybrid Attention Math](09-Hybrid-Attention-Math) · **Next ▶** [11 · Metrics and Intelligence Density](11-Metrics-and-Intelligence-Density)
