# A4 · Sources and Confidence

[Home](Home) › Appendices › **Sources and Confidence**

This wiki mixes four kinds of material: *published facts*, *our measurements*, *our derivations* and *our inferences*. This page says where each came from and how far to trust it.

---

## 1. Sources

| Tag | Source | Used for |
|---|---|---|
| **[WP]** | *Bonsai 2 27B whitepaper* (PrismML, PDF in the `Bonsai-demo` repository; read in full) | architecture mapping, formats, tensor list (Table 2), sizes (Table 3), vision file sizes (Table 4), throughput (Table 5), benchmark protocol and results, limitations |
| **[ART]** | *"Bonsai 2: How a 27B Model Fits in 6 GB"*, LevelUp / GitConnected | outlier example, rotation narrative, density discussion, what is unpublished |
| **[DEMO]** | PrismML `Bonsai-demo` README and linked docs (formats, KV cache, vision, speculative decoding, backend support), model cards on Hugging Face | sampling recommendations, KV cache notes, image-token rule of thumb, `PTQ1_0` layout, small-model features |
| **[QWEN]** | *Qwen3.8-27B* model card | hidden size, layer pattern, head counts, FFN width, vocabulary, context, MTP |
| **[OURS]** | our GitHub Actions runs `45939184700` and `45943583265` (data in `data/`) | all measured results |
| **[CALC]** | scripts in `figures/` (`verify_numbers.py`, `outlier_experiment.py`, `toy_pipeline.py`, `pack_demo.py`) | every derived number |
| **[BG]** | general literature (BitNet b1.58, TWN, GPTQ, AWQ, SmoothQuant, QuIP#, QuaRot, SpinQuant, HQQ, DeltaNet, speculative decoding, rate–distortion theory …) written from background knowledge, **not re-fetched** during this work | explanations of established techniques |
| **[INF]** | our inference | anything marked as such |

## 2. What is verified

| Claim | How verified |
|---|---|
| Qwen3.8 dimensions reproduce the whitepaper's 24.35 B + 2.54 B + 53.80 GB | recomputed from [QWEN] dimensions in `verify_numbers.py` §B |
| 26,238,464 protected parameters (0.0976 %) | rebuilt row by row from Table 2 shapes |
| 1.71 / 1.75 / 2.125 bpw; 5.93 GB and ≈ 7.19 GB sizes | byte arithmetic; 5.93 GB matches exactly |
| `PQ2_0` and `PTQ1_0` sizes (34 / 28 B per 128) | round-trip packers (`pack_demo.py`) |
| KV cache 64 KiB/token; Q4_0 ≈ 18 KiB | recomputed |
| intelligence density values | recomputed for three models |
| energy figures consistent with board power | implied 299 W (RTX 5090), 67 W (L4) |
| Hadamard properties, FWHT, folding identity | numerical checks to $10^{-13}$ |
| every number in our results | recomputed from the raw `results.jsonl` / `summary.json` files |

## 3. What is inferred rather than confirmed

| Item | Why it is an inference |
|---|---|
| The layers are **Gated DeltaNet** and **Gated Attention** with the gate/decay parameterization shown in Chapter 9 | the whitepaper gives tensor names and shapes (`A_log`, `dt_bias`, `in_proj_a/b`, `conv1d`); the identification follows the published Qwen3-Next design and matches the parameter count exactly, but the exact equations were not read from source code |
| Ternary assignment is stronger than rounding | follows from our 43.6 % floor and the IQ2_XXS comparison; PrismML has not said |
| Weights are duplicated in memory on CPU (≈ 2× RSS) | consistent with our measurements; no buffer-size log to confirm |
| ≈ 0.5 K-token uncached remainder = state checkpoints | consistent with 20 observations and with hybrid-model caching; not confirmed from server source |
| Vision tower uses 16 px patches and a 2×2 merge | consistent with "≈ 1 token per 32×32 px" and our token counts; not published |
| Big GPUs underutilize bandwidth at batch 1 | typical behaviour of small matvecs; not measured by us |
| Gaussian code statistics (P(0) = 46 %, entropy 1.537 bits) | model of the weight distribution; we did not read the actual GGUF codes |

## 4. Known uncertainties and limits of this wiki

1. **Not every whitepaper table number was re-checked** after the full read; we cite table numbers only where we are sure (Tables 1–5) and otherwise cite `[WP]`.
2. The **timeline of earlier Bonsai releases** (dates, sizes) comes from project pages found by search and was not re-read against primary documents; treat dates as approximate.
3. Details of the **small Bonsai 2 models** (block widths, DFlash naming) are from the demo materials and are flagged "not re-verified" where used.
4. The **status of upstream llama.cpp support** changes quickly; check the repository.
5. **Hardware peak-bandwidth figures** in Chapter 8 are approximate public specifications.
6. Our results are **one run per configuration**, with greedy decoding, small token caps and heuristic safety graders ([Chapters 15–16](15-What-Worked-and-What-Did-Not)).
7. The wiki's mathematics is textbook-level and was **checked numerically**, but proofs are sketches intended for understanding, not formal publication.
8. We **did not have the model's weights** in the analysis environment, so statements about actual weight statistics (outliers, zero fraction, entropy) are models, not measurements — Chapter 19 lists how to measure them.

## 5. How to challenge a claim

Every derived number can be re-run: `python3 figures/verify_numbers.py`. Every results number can be recomputed from `data/`. If a claim here conflicts with the whitepaper, **the whitepaper wins** — please open an issue on the wiki.

---

◀ [A3 · Question Bank](A3-Question-Bank) · **Next ▶** [A5 · All 167 Results](A5-All-Results)
