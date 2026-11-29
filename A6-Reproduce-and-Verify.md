# A6 · Reproduce and Verify

[Home](Home) › Appendices › **Reproduce and Verify**

Everything derived in this wiki can be re-run. This page lists the scripts, the checks they perform, the expected outputs, and how to publish the wiki to GitHub.

---

## 1. Scripts (in `figures/`)

| Script | Needs | What it does |
|---|---|---|
| `verify_numbers.py` | Python 3, NumPy | sections A–J: bits per weight, parameter accounting from the Qwen3.8 spec, KV cache, roofline, intelligence density, Hadamard / FWHT / folding checks, outlier experiment, entropy of ternary codes, Wilson intervals, energy, rate–distortion, speculative decoding, capacity |
| `outlier_experiment.py` | NumPy | three quantizer rules × two error metrics, with and without rotation ([Outliers §5](04-Outliers-and-Smoothness#5-the-experiment-nobody-puts-in-the-blog-post-when-does-rotation-actually-help)) |
| `toy_pipeline.py` | NumPy | rotate → ternarize → rotate activations on a synthetic layer, four scenarios plus the "unrotated activations" bug |
| `pack_demo.py` | NumPy | `PQ2_0` and `PTQ1_0` illustrative packers; 1,000 random blocks round-trip |
| `make_figures.py` | NumPy, Matplotlib | regenerates every PNG in `images/` from the code and from `data/results_rows.json` |
| `check_math.js` | Node.js + `katex` | parses **every** inline and display equation (731 at the time of writing) with KaTeX and fails on any syntax error |
| `check_mermaid.mjs` | Node.js + `mermaid@10`, `jsdom` | parses every Mermaid diagram with the real Mermaid parser |
| `check_wiki.py` | Python 3 | validates internal links and anchors, images, math delimiters and Q&A blocks; regenerates `_Sidebar.md` |

```bash
python3 figures/verify_numbers.py > data/verify_output.txt
python3 figures/outlier_experiment.py
python3 figures/toy_pipeline.py
python3 figures/pack_demo.py
python3 figures/make_figures.py
python3 figures/check_wiki.py

# optional: syntax-check the equations and diagrams (needs: npm install katex mermaid@10.9.1 jsdom)
node figures/check_math.js .
node figures/check_mermaid.mjs .
```

## 2. Expected agreements (derived vs published)

| Quantity | Derived here | Published |
|---|---|---|
| blocks (attention + FFN + norms) | **24.353 B** | 24.35 B [WP Table 1] |
| embedding + `lm_head` | **2.543 B** | 2.54 B |
| language model, FP16 | **53.79 GB** | 53.80 GB |
| protected parameters | **26,238,464** | 26,238,464 [WP Table 2] |
| share of protected | 0.0976 % | 0.0976 % |
| ideal ternary bpw | 1.710 | 1.71 |
| `PTQ1_0` file | 5.929 GB (1.764 bpw) | 5.93 GB (1.76) |
| ideal ternary file | 5.795 GB | 5.80 GB |
| `PQ2_0` file | 7.19 GB (+ metadata) | 7.25 GB; our downloaded file 7.206 GB |
| KV cache per token | 65,536 B | 64 KiB |
| intelligence density (Bonsai / IQ2_XXS / FP16) | 0.444 / 0.276 / 0.052 | 0.444 / 0.276 / 0.051 |
| M5 Pro effective weight bandwidth | 200.8 GB/s | ≈ 201 GB/s |
| Hadamard identity $H_{1024}H_{1024}^\top=1024I$ | True | — |
| folding $\max\lvert Wx-(WR^\top)(Rx)\rvert$ | $\sim10^{-13}$ | — |

## 3. Data files (`data/`)

| File | Content |
|---|---|
| `results_rows.json` | one row per execution (167): suite, test, level, category, status, tokens, latency, t/s |
| `run_45939184700_overall.json` | the main run's consolidated report (suites, levels, categories, consistency, perf) |
| `run_45943583265_overall.json` | the 8 k long-context run |
| `verify_output.txt` | captured output of the verification scripts |
| `toy_pipeline_output.txt` | captured output of the toy pipeline |

## 4. Publishing this wiki to GitHub

A GitHub wiki is a separate Git repository. After enabling the wiki once (create any first page in the web UI):

```bash
git clone https://github.com/anuxlab/bonsai-2-27B-tests.wiki.git
cd bonsai-2-27B-tests.wiki
cp -r /path/to/this/wiki/* .          # Home.md, _Sidebar.md, _Footer.md, chapters, images/, figures/, data/
git add -A && git commit -m "Add Bonsai-2-27B wiki" && git push
```

Notes:
* `Home.md` is the landing page; `_Sidebar.md` and `_Footer.md` appear on every page (the sidebar is the navigation on the right).
* Links are flat page names (`[text](05-Hadamard-and-Rotations)`) and anchors follow GitHub's heading rules; `check_wiki.py` verifies them.
* Images are referenced as `images/…` relative to the wiki root; keep the folder layout.
* Math uses `$…$` and `$$…$$`; Mermaid blocks render natively on GitHub.
* The `figures/` and `data/` folders live in the wiki repository too, so every number is checkable from the same place.

---

◀ [A5 · All 167 Results](A5-All-Results) · [Home](Home)
