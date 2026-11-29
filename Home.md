# Bonsai-2-27B — How a 27 B model fits in 6 GB, and how we tested it

> A complete, equation-level guide to **Ternary Bonsai 2 27B** (PrismML), the **Qwen3.8-27B** hybrid architecture it compresses, the **mathematics** that makes 1.76 bits per weight work, and the **CI/CD evaluation pipeline** we built and ran on free GitHub-hosted runners — with every result, every failure and every caveat.

<p align="center"><img src="images/fig_bits_per_weight.png" width="640" alt="Storage cost of the 26.9B language-model weights at different bit-widths"></p>

*Knowledge as of 27 November 2026. Sources: the Bonsai 2 27B whitepaper, the PrismML `Bonsai-demo` repository and docs, the Hugging Face model cards, the Qwen3.8-27B model card, a long-form engineering article, and **our own measured runs** ([run 45939184700](https://github.com/anuxlab/bonsai-2-27B-tests/actions/runs/45939184700) and [run 45943583265](https://github.com/anuxlab/bonsai-2-27B-tests/actions/runs/45943583265)).*

---

## The story in six numbers

| | Value | Where it comes from |
|---|---|---|
| Language-model weights | **26.9 B** parameters, 53.8 GB in FP16 | whitepaper Table 1, reproduced from first principles in [Qwen Architecture](02-Qwen-Architecture) |
| Shipped size | **5.93 GB** (PTQ1_0, 1.76 bpw) or **7.25 GB** (PQ2_0, 2.16 bpw) | whitepaper Table 3; our downloaded file was 7.206 GB |
| Quality kept | **83.9 / 85.4 = 98.2 %** on 20 benchmarks (xhigh reasoning) | whitepaper |
| Key trick | weights are **ternary {−1, 0, +1}** in a **Hadamard-rotated basis** | [Hadamard](05-Hadamard-and-Rotations) · [Ternary](06-Ternary-Weights-and-Codes) |
| Speed on a laptop | **27.7 tok/s** on an M5 Pro (≈ 201 GB/s of weight traffic) | whitepaper Table 5 |
| Speed on a free CI runner | **1.1 – 3.1 tok/s** on 4 vCPUs (depends on the CPU GitHub assigns) | our runs, [Results](14-Results) |

**Our own evaluation in one line:** 167 test executions, **142 passed**, 9 truncated by our token budget, 6 failed, 10 measured-only — and of the 15 non-passing, only **2 were genuine model errors** ([What worked and what did not](15-What-Worked-and-What-Did-Not)).

---

## Choose your path

| You are… | Read in this order |
|---|---|
| **In a hurry (20 min)** | [Big Picture](01-Big-Picture) → [Recipe step by step](07-Compression-Recipe-Step-by-Step) → [Results](14-Results) |
| **A mathematician / researcher** | [Quantization](03-Quantization-Fundamentals) → [Outliers](04-Outliers-and-Smoothness) → [Hadamard](05-Hadamard-and-Rotations) → [Ternary codes](06-Ternary-Weights-and-Codes) → [Hybrid attention](09-Hybrid-Attention-Math) → [Further optimization](19-Further-Optimization-Directions) |
| **An evaluation / CI engineer** | [Our pipeline](12-Our-Pipeline) → [Test suites](13-Test-Suites-and-Criteria) → [Results](14-Results) → [What worked](15-What-Worked-and-What-Did-Not) → [Why these tests](16-Why-Only-These-Tests) |
| **Deploying on weak hardware** | [Runtime and memory](08-Runtime-Kernels-and-Memory) → [Deployment guide](20-Deployment-Guide-Low-End) → [Building giants for low-end systems](17-Building-Efficient-Giants-for-Low-End-Systems) |
| **Building your own compressed model** | [Quantization](03-Quantization-Fundamentals) → [Recipe](07-Compression-Recipe-Step-by-Step) → [Innovations](18-Innovations-in-Bonsai) → [Further optimization](19-Further-Optimization-Directions) |

---

## Contents

### Part I — The model and where it comes from
| Chapter | What you learn |
|---|---|
| [01 · Big Picture](01-Big-Picture) | the problem, the Bonsai family timeline, headline results, what is open and what is not |
| [02 · Qwen Architecture](02-Qwen-Architecture) | the hybrid Gated-DeltaNet / Gated-Attention backbone, every dimension, a first-principles parameter count |

### Part II — The mathematics of extreme compression
| Chapter | What you learn |
|---|---|
| [03 · Quantization Fundamentals](03-Quantization-Fundamentals) | bits per weight, group scales, error, information limits |
| [04 · Outliers and Smoothness](04-Outliers-and-Smoothness) | why a single large weight breaks low-bit rounding; kurtosis, crest factor, incoherence |
| [05 · Hadamard and Rotations](05-Hadamard-and-Rotations) | orthogonal transforms, the Walsh–Hadamard matrix, the O(n log n) fast transform, folding |
| [06 · Ternary Weights and Codes](06-Ternary-Weights-and-Codes) | optimal ternary quantizer, the PQ2_0 and PTQ1_0 byte layouts, add/skip/subtract matmul |
| [07 · The Recipe, Step by Step](07-Compression-Recipe-Step-by-Step) | the whole compression pipeline, stage by stage, with a runnable toy |
| [08 · Runtime, Kernels and Memory](08-Runtime-Kernels-and-Memory) | roofline, fused kernels, KV cache, prompt cache, speculative decoding |
| [09 · Hybrid Attention Math](09-Hybrid-Attention-Math) | softmax vs linear attention vs the (gated) delta rule, recurrent state |
| [10 · Multimodal Inputs](10-Multimodal-Inputs) | patches → tokens, the vision tower, HQQ 4-bit, image-token cost |
| [11 · Metrics and Intelligence Density](11-Metrics-and-Intelligence-Density) | retention, −log₂Pₑ / GB, confidence intervals |

### Part III — Our pipeline, tests and results
| Chapter | What you learn |
|---|---|
| [12 · Our Pipeline](12-Our-Pipeline) | how we built, ingested the model and ran it in parallel on GitHub Actions |
| [13 · Test Suites and Criteria](13-Test-Suites-and-Criteria) | 11 suites, graders, status taxonomy |
| [14 · Results](14-Results) | accuracy, latency, throughput by CPU, memory, long context (up to 8 k), vision, stress |
| [15 · What Worked and What Did Not](15-What-Worked-and-What-Did-Not) | post-mortem of every non-passing test, bugs in *our* harness |
| [16 · Why Only These Tests](16-Why-Only-These-Tests) | cost model, statistical power, what we deliberately left out |

### Part IV — Engineering for low-end systems, and what comes next
| Chapter | What you learn |
|---|---|
| [17 · Building Efficient Giants for Low-End Systems](17-Building-Efficient-Giants-for-Low-End-Systems) | a design playbook with capacity calculators |
| [18 · Innovations in Bonsai](18-Innovations-in-Bonsai) | what is new, what is prior art |
| [19 · Further Optimization Directions](19-Further-Optimization-Directions) | is more possible? where, how much, at what cost |
| [20 · Deployment Guide for Low-End Machines](20-Deployment-Guide-Low-End) | practical settings and expectations from what we measured |

### Appendices
[A1 · Math Notation](A1-Math-Notation) · [A2 · Glossary](A2-Glossary) · [A3 · Question Bank](A3-Question-Bank) · [A4 · Sources and Confidence](A4-Sources-and-Confidence) · [A5 · All 167 Results](A5-All-Results) · [A6 · Reproduce and Verify](A6-Reproduce-and-Verify)

---

## How to read the confidence tags

Not every claim in this wiki has the same footing. Each important claim carries a tag:

| Tag | Meaning |
|---|---|
| **[WP]** | stated in the Bonsai 2 27B whitepaper |
| **[ART]** | stated in the engineering article *"How Bonsai 2 Fits a 27B Model in 6 GB"* |
| **[DEMO]** | stated in the PrismML `Bonsai-demo` repo or its docs / model cards |
| **[QWEN]** | stated in the Qwen3.8-27B model card |
| **[OURS]** | measured in our own GitHub Actions runs (data in `data/`) |
| **[CALC]** | derived by a script in `figures/` — re-run it to check |
| **[BG]** | general background from the published literature (not specific to Bonsai) |
| **[INF]** | our inference; plausible and consistent with the evidence but **not confirmed** by PrismML |

> **The most important caveat.** PrismML publishes the *format*, the *rotated basis*, the *kernels* and the *results* — but **not the procedure that chooses the ternary codes and scales** ([ART], and the whitepaper has no section on it). Everything the wiki says about that stage is labelled [INF] or [BG].

## How the Q&A blocks work

Every chapter ends with a **Questions and answers** section, and the math chapters also have short *Check yourself* blocks after each sub-topic. Click a question to reveal the answer. A consolidated list is in the [Question Bank](A3-Question-Bank).

<details>
<summary><b>Example question — why is the storage cost of 128 ternary weights not 128 × log₂ 3 bits?</b></summary>

Because of the shared FP16 scale: every group of 128 weights also stores 16 bits. The effective cost is $\log_2 3 + 16/128 = 1.585 + 0.125 = 1.71$ bits per weight, and real packing formats add a little more ([Ternary Weights](06-Ternary-Weights-and-Codes)).

</details>

---

## Repository layout (this wiki is also a data repository)

```
Home.md  _Sidebar.md  _Footer.md   ← navigation
01-…20-*.md  A1-…A6-*.md           ← chapters and appendices
images/                            ← figures (generated by figures/make_figures.py)
figures/                           ← verify_numbers.py, outlier_experiment.py, toy_pipeline.py, make_figures.py, check_wiki.py
data/                              ← raw run reports, per-test results, verification output
```

Related repositories: [`anuxlab/bonsai-2-27B-tests`](https://github.com/anuxlab/bonsai-2-27B-tests) (the pipeline) · [`PrismML-Eng/Bonsai-demo`](https://github.com/PrismML-Eng/Bonsai-demo) (the model's own demo) · [`anuxlab/deep-learning-systems` wiki](https://github.com/anuxlab/deep-learning-systems/wiki) (companion wiki on the underlying deep-learning concepts).
