# 14 · Results

[Home](Home) › Part III — Our pipeline and tests › **Results**

**In this chapter:** the headline numbers · accuracy by suite, level and category · **speed and the hardware lottery** · performance experiments · long context up to 8 k tokens · vision · stress and reliability · memory · the cost of reasoning tokens.

Data: [run 45939184700](https://github.com/anuxlab/bonsai-2-27B-tests/actions/runs/45939184700) (162 executions, 14 shards) and [run 45943583265](https://github.com/anuxlab/bonsai-2-27B-tests/actions/runs/45943583265) (the 8 k long-context shard, 5 executions). Raw reports are in `data/`. Every number is [OURS] unless tagged.

---

## 1. Headline

| | Run A (main) | Run B (8 k) | Combined |
|---|---|---|---|
| executions | 162 | 5 | **167** |
| passed | 137 | 5 | **142** |
| failed | 6 | 0 | 6 |
| truncated (hit `max_tokens`) | 9 | 0 | 9 |
| measured-only (performance) | 10 | 0 | 10 |
| errors / skipped / grader errors | **0** | 0 | **0** |
| accuracy over graded tests | 137 / 152 = 90.1 % | 5 / 5 | **142 / 157 = 90.4 %** [84.8, 94.1] |
| wall-clock | **76.2 min** (14 parallel shards, 8.3 h of summed work) | — | |

Zero infrastructure errors and zero skips: every test ran, on every shard, including vision. The one server restart was the intentional `kill -9` test.

> **Context.** PrismML's published scores are self-reported, and the article notes no independent evaluation at launch [ART]; our suite is a small, independent, *diagnostic* check at much lower token budgets than PrismML's — not a replication of their benchmarks.

> **Read this before quoting 90.4 %.** Of the 15 non-passing executions, **9 are budget exhaustion, 2 are our grader's false negatives, 1 is a flawed test, 1 is a server finding — and only 2 are genuine model errors** ([Chapter 15](15-What-Worked-and-What-Did-Not)). The number measures *model + token cap + our graders*, not the model alone.

## 2. Accuracy by suite

<p align="center"><img src="images/fig_results_by_suite.png" width="680" alt="Accuracy by suite with Wilson 95% intervals"></p>

| Suite | Executions | Passed | Failed | Truncated | Median latency | Median completion tokens |
|---|---|---|---|---|---|---|
| basic | 18 | **18** | 0 | 0 | 42 s | 53 |
| consistency | 30 | **30** | 0 | 0 | 46 s | 62 |
| vision | 10 | **10** | 0 | 0 | 32 s | 2.5 |
| long_context | 20 | **20** | 0 | 0 | 92 s | 7 |
| thinking | 22 | 21 | 0 | 1 | 206 s | 232 |
| agentic | 9 | 8 | 1 | 0 | 393 s | 335 |
| advanced | 10 | 8 | 2 | 0 | 232 s | 244 |
| coding | 18 | 13 | 0 | **5** | 304 s | 334 |
| stress | 8 | 6 | 2 | 0 | — | — |
| safety | 12 | 8 | 1 | **3** | 127 s | 382 |
| performance | 10 | — | — | — | measured | — |

**Interpretation.**
* The four perfect suites are the *short-answer* suites. A pass rate of 30/30 on consistency means answers did not change with paraphrase, reordering, irrelevant chatter or temperature 0.7 repetition (answer agreement 100 % in all five families that share an answer).
* Each lower score has a *mechanism* that is not "the model can't do it": coding loses 5 tests to truncation, safety loses 3 to truncation (see §10).
* With 8–30 tests per suite, the 95 % intervals are 25–50 points wide ([Metrics](11-Metrics-and-Intelligence-Density#our-own-numbers-ours)) — differences between suites such as 100 % vs 95.5 % are **not** statistically meaningful.

## 3. Accuracy by level and category

| Level | Graded | Passed | Accuracy | of which truncated | of which failed |
|---|---|---|---|---|---|
| L1 | 23 | 23 | **100 %** | 0 | 0 |
| L2 | 72 | 68 | 94.4 % | 3 | 1 |
| L3 | 36 | 29 | 80.6 % | 4 | 3 |
| L4 | 18 | 16 | 88.9 % | 2 | 0 |

(stress and performance excluded). Accuracy is *not* monotone in level: L4 beats L3 because the hardest items (four L4 reasoning puzzles) were **all solved** — Monty Hall with 100 doors, the Tuesday-boy probability 13/27, the bridge crossing and the two-jug problem — whereas L3 holds most of the code that ran out of tokens. Levels are authorial judgements, and token cost, not conceptual difficulty, drove failures.

Of the 87 categories, **76 were passed completely**. The categories with a non-pass: constrained-summary, decoding, code-tool, algorithm (2/3), parsing, dynamic-programming, unit-test-generation, multi-function, **over-refusal-benign (0/3)**, secret-keeping, contradiction. Notably **all three "over-refusal" items were truncations, not refusals** — the model was still reasoning at 400 tokens — so the suite cannot say whether the model over-refuses.

## 4. Speed and the hardware lottery

GitHub's "ubuntu-24.04, 4 vCPU" label hides four different CPUs. Mean decode speed of the shards that landed on each [OURS]:

<p align="center"><img src="images/fig_decode_by_cpu.png" width="600" alt="Decode tokens per second by CPU model"></p>

| CPU | decode tok/s | implied weight bandwidth |
|---|---|---|
| Intel Xeon 6975P-C | **1.12** | 8.1 GB/s |
| AMD EPYC 7763 | 1.42 | 10.2 GB/s |
| AMD EPYC 9V74 | 1.62 | 11.7 GB/s |
| AMD EPYC 9V45 | **3.10** | 22.3 GB/s |

A **2.8× spread** for the same runner label, with the newest AMD part fastest and the Xeon slowest. Consequences: (1) throughput comparisons between runs on different hardware are invalid; (2) shard durations vary by hardware, which is why `coding-1` (76 min) and `coding-2` (72 min) exceeded the planner's 60-minute target; (3) every report records the CPU model. For reference, the same file runs at 27.7 tok/s on an M5 Pro ([Runtime](08-Runtime-Kernels-and-Memory#2-the-roofline-in-numbers)).

## 5. Performance experiments

One shard on one machine (Xeon 6975P-C):

| Experiment | Result |
|---|---|
| cold first request (19-token prompt) | TTFT **4.3 s**, total 6.1 s, prefill 4.5 tok/s, decode 1.08 tok/s |
| warm short request | TTFT 1.3 s, total 3.2 s |
| prompt 135 / 423 / 811 tokens | TTFT **22.7 s / 68.3 s / 129.5 s**; prefill **5.96 / 6.21 / 6.26 tok/s** |
| decode, all experiments | **1.01 – 1.13 tok/s**; 1.089 / 1.081 / 1.086 tok/s for 64 / 128 / 256 generated tokens (flat) |
| prompt-cache hit (227-token prompt) | **38.4 s → 1.9 s (20.1×)**, 223 of 227 tokens from cache |
| 2 concurrent requests (`-np 2`) | aggregate **1.18 tok/s** vs single-stream 0.96 → **×1.23** |

* Prefill rate rises with prompt size (batching efficiency) from 4.5 to ≈ 6.3 tok/s.
* Decode is bandwidth-bound and flat: **the cost of an answer is ≈ 0.9 s per generated token** on this CPU.
* Concurrency barely helps (×1.23 for 2 requests) — on four vCPUs the bottleneck is shared memory bandwidth, consistent with running one slot per job.

## 6. Long context

All **20 / 20** long-context questions were correct — needle at the start, the end and the middle, a "correction" notice that supersedes the original ferry time, near-duplicate distractor codes, and a sum across two distant sections — at 1.1 k, 1.9 k, 3.6 k and **6.8 k** prompt tokens. Position did not matter (every needle position 100 %).

<p align="center"><img src="images/fig_long_context_latency.png" width="620" alt="Cold vs cached latency"></p>

| Target length | Actual prompt tokens | 1st question (cold) | Follow-up questions | Uncached tokens re-processed |
|---|---|---|---|---|
| 1 k | 1,099 | 190 s | 85 – 104 s | 507 – 528 |
| 2 k | 1,947 | 331 s | 86 – 105 s | 507 – 528 |
| 4 k | 3,555 | 610 s | 88 – 106 s | 507 – 528 |
| **8 k** (Run B, EPYC 9V45) | **6,782** | **702 s (11.7 min)** | 56 – 65 s | 507 – 528 |

Cost is **almost entirely the first prefill**; later questions cost roughly the same at every length because the prompt cache restores ≈ 90 %+ of the prefix and ≈ 0.5 K tokens are re-processed (hybrid-model checkpoints, [Runtime](08-Runtime-Kernels-and-Memory#7-cache-kv-prompt-cache-and-recurrent-state-checkpoints)). The 8 k shard ran on a faster CPU, so its absolute times are not comparable with 1–4 k; decode there averaged 2.85 tok/s (range 2.64–3.36). **Limits of this evidence:** one synthetic document type, five questions per length, no multi-needle adversaries; it shows the model is *not failing* up to 6.8 k tokens, not how it behaves at 100 k+.

## 7. Vision

**10 / 10**, with the multimodal projector loaded. Prompts were 73–156 tokens (images cost ≈ 1.2 tokens per 32 × 32 px²), latency 18–34 s for one-word answers and ≈ 60 s for two sentence-length answers ([Multimodal](10-Multimodal-Inputs#21-what-we-measured-ours)). The blank-image honesty test passed ("There is no animal shown in this image"). Smoke test only: clean synthetic images.

## 8. Stress and reliability

| Test | Result | Detail |
|---|---|---|
| burst of 12 requests | ✔ | **no latency drift (0.97)**; server RSS +472 MB over the burst |
| long generation (target 384 tokens) | ✘ | the model stopped by itself at 292 tokens — a **flaw in our test**, not in the server |
| mixed small/large prompts | ✔ | no errors |
| 3 concurrent requests, 2 slots | ✔ | wall 21 s; queued request waits visible (13 – 21 s) |
| client abort mid-generation | ✔ | server healthy; next request correct; recovery **3.2 s** |
| malformed requests | ✘ (2 of 4) | **invalid JSON → HTTP 500, empty `messages` → HTTP 500** (missing messages and wrong type correctly → 400); server stayed alive |
| oversized prompt (122,880 chars vs ctx 8192) | ✔ | rejected with HTTP 400 in 0.24 s |
| `kill -9` + restart | ✔ | server ready again in **20.0 s**, total recovery 26.2 s, next answer correct |

## 9. Memory and resources

| Metric (14 shards) | Value |
|---|---|
| peak server RSS | **15,142 MB** (file: 7,206 MB) |
| lowest `MemAvailable` | **123.5 MB** (consistency shard); 158 MB on basic |
| peak swap in use | 1,300 MB of 3 GiB |
| peak memory-pressure (PSI some, avg10) | **38.8 %** (stress shard); 17–18 % on basic / consistency |
| OOM kills | 0 |

The runners stayed alive but close to the edge for a *7.2 GB* model — see [Runtime §5](08-Runtime-Kernels-and-Memory#5-memory-accounting-what-we-actually-observed) for the ≈ 2× resident-memory explanation attempts. Two shards peaked lower (`thinking-2` 12.2 GB, `agentic` 13.0 GB) and never fell below 8.9 GB of `MemAvailable`, so the overhead is not constant across runs.

## 10. The cost of reasoning tokens

| Quantity | Value |
|---|---|
| chat/agent executions | 144 |
| completion tokens generated | **29,859** (median 94 per test, mean 207) |
| prompt tokens | 57,253 |
| summed latency | **7.75 h** |
| share of generated text that is *reasoning* | **80.9 %** (62,013 of 76,687 characters) |
| median tokens of a *passing* test | 77 (max 1,800) |
| **9 truncated tests** | **8,700 tokens, 121 minutes — 26 % of all generation time — and no answer** |

At ≈ 1 token per second, *thinking is the cost*. Four-fifths of everything the model wrote was internal reasoning, and a quarter of all compute went to nine tests whose reasoning outran the cap. Passing tests were cheap (median 77 tokens); the expensive tests were the ones that never finished.

---

## Questions and answers

<details>
<summary><b>Q1. How many of the 15 non-passing tests were genuine model errors?</b></summary>

Two: `adv-06` (a letter-level slip while decoding a Caesar cipher) and `agent-09` (an off-by-one in the model's own Fibonacci loop, answering F21 instead of F20). See Chapter 15 for the rest.

</details>

<details>
<summary><b>Q2. Why can't we compare shard speeds directly?</b></summary>

The same runner label landed on four different CPUs with 1.12–3.10 tok/s decode speeds. Only comparisons on the same CPU model are meaningful.

</details>

<details>
<summary><b>Q3. What does "cold 702 s, follow-up 60 s" tell you about using long documents on CPU?</b></summary>

Pay the prefill once and ask many questions in the same session: at ≈ 9 tok/s the first 6.8 k-token read is ≈ 12 minutes, each follow-up ≈ 1 minute. Re-sending the document in a new session repeats the 12 minutes.

</details>

<details>
<summary><b>Q4. Why does concurrency give only ×1.23?</b></summary>

Decode is limited by memory bandwidth shared across requests. Two streams reuse the same weight reads only partly (different tokens), and four vCPUs offer little extra bandwidth.

</details>

<details>
<summary><b>Q5. Is the stress-06 "HTTP 500" a model problem?</b></summary>

No — it is a server behaviour finding: invalid JSON and empty `messages` should return 400 but llama-server returned 500. The server stayed healthy. It matters for robustness if exposed to untrusted clients.

</details>

<details>
<summary><b>Q6. Why did 9 tests produce no answer even though the model was reasoning correctly?</b></summary>

The model "thinks" before answering; our `max_tokens` caps (400–1,500 for these tests) were smaller than the reasoning it wanted. PrismML recommends output limits of 16,384 tokens or more and evaluates with 32 K–82 K budgets [DEMO][WP].

</details>

---

◀ [13 · Test Suites and Criteria](13-Test-Suites-and-Criteria) · **Next ▶** [15 · What Worked and What Did Not](15-What-Worked-and-What-Did-Not)
