# 16 · Why Only These Many Tests?

[Home](Home) › Part III — Our pipeline and tests › **Why Only These Tests**

**In this chapter:** the arithmetic of generating tokens at 1 tok/s · why the official benchmark protocol cannot run on a free CPU runner · statistical power (how many tests you would *need*) · how we chose 167 · what we deliberately left out · threats to validity · how to scale up.

---

## 1. Core ideas

Four forces fixed the size of the suite:

1. **Time.** A GitHub job lasts at most 6 hours; the runner decodes at 1.1–3.1 tokens per second.
2. **Verifiability.** Every test must be automatically gradeable *without a paid judge model* — authoring such tests is the real bottleneck, not compute.
3. **Purpose.** The suite is a **diagnostic** (what passes, what fails, why, and how fast), not a leaderboard.
4. **Honesty.** Each test needs a reference answer *and* a wrong answer that the grader rejects.

## 2. The cost model

Cost of one test ≈ $\dfrac{n_{\text{prompt}}}{r_{\text{prefill}}}+\dfrac{n_{\text{gen}}}{r_{\text{decode}}}$ with $r_{\text{prefill}}\approx5$–$9$ tok/s and $r_{\text{decode}}\approx1.1$–$3.1$ tok/s on a 4-vCPU runner [OURS].

| Quantity | Value |
|---|---|
| mean cost of a chat/agent test | **194 s** (median 93 s, p95 618 s) |
| summed generation time of our 144 chat/agent tests | **7.75 h** |
| tests that fit in one 6-hour job (at the mean) | ≈ 111 |
| tokens one 6-hour job can generate at 1.12 / 3.10 tok/s | **24,192 / 66,960** |

Because 80.9 % of generated text is reasoning ([Results](14-Results#10-the-cost-of-reasoning-tokens)), *tokens are the currency*; a test costs about its reasoning length.

## 3. Why we cannot run the official protocol

PrismML's evaluation uses **20 benchmarks, thinking mode at xhigh effort, output budgets of 32 K–82 K tokens** [WP]. On our runners:

| Item | Computation | Result |
|---|---|---|
| one 81,920-token generation | $81{,}920/1.12/3600$ | **20.3 h** (> the 6-hour job limit) — even at 3.10 tok/s: 7.3 h |
| one 32,768-token generation | | 8.1 h at 1.12 tok/s (> 6 h); 2.9 h at 3.10 |
| a 30-problem competition set, 10 K tokens each, 1 sample | $30\times10{,}000/1.12/3600$ | **74 h serial** → 3.7 h wall on 20 parallel jobs |
| the same at 30 K tokens each | | 7.4 h *per problem* — each exceeds one job |
| a 14,042-item multiple-choice set with ≈ 500 thinking tokens/item | | ≈ **1,700 hours** serial |

(Assumptions: decode 1.12 tok/s, the slowest CPU we received; token counts are illustrative.) So the official protocol is a GPU/Apple-silicon workload; our free CPU matrix can approximate **short and medium reasoning** but not **long-horizon reasoning**. That is also why our token caps (≤ 1,800) turned some tests into truncations ([Chapter 15](15-What-Worked-and-What-Did-Not)).

## 4. Statistical power: how many tests *would* be enough?

For a pass rate near 0.9, the half-width of a 95 % interval is $\approx1.96\sqrt{p(1-p)/n}$. Solving for $n$ [CALC]:

| Desired half-width | Tests needed |
|---|---|
| ±5 points | 139 |
| ±3 points | 385 |
| ±2 points | **865** |
| ±1 point | 3,458 |

* Our overall result (n = 157) has a half-width of ≈ ±4.7 points ([84.8, 94.1]); that is about what 139–157 tests buy.
* **Per-suite** results have n = 8–30 ⇒ half-widths of 10–25 points: *no suite-to-suite ranking is statistically supported.*
* A ±2-point overall estimate needs ≈ 865 tests. At 194 s each that is **46 serial hours ≈ 3.3 h wall on 14 parallel jobs** — *affordable on free runners*. The constraint is therefore **authoring good tests** and **budget policy**, not CPU time.

<details>
<summary><b>Check yourself — with p = 0.5 how many tests give ±3 points?</b></summary>

$1.96^2\times0.25/0.03^2=1067$. Variance is largest at 0.5, so a harder suite needs more tests for the same precision.

</details>

## 5. How we chose 167

We targeted **one test per distinct failure mode**, not per topic.

| Suite | Why this many |
|---|---|
| basic (18) | a smoke detector: if these fail, nothing else is interpretable; 4 arithmetic, 4 facts, 3 format, 7 trap/misc |
| thinking (22) | 4 levels × 5–6 categories (rate reasoning, algebra, probability, combinatorics, logic, constraint, spatial, optimization), 4 deliberately hard L4 items |
| coding (18) | every test is a *different skill* and has a buggy twin; 18 skills ≈ the common core of an introductory algorithms course plus mutation testing |
| agentic (9) | the 8 behaviours of the roadmap (selection, parameters, format, interpretation, multi-step, state, recovery, goal) + restraint + injection |
| advanced (10) | mixed constraints, calibration, decoding, tracing — one of each |
| consistency (30) | 6 families × 5 variants: the *design* sets the count |
| long_context (20) | 5 question types × 4 lengths: position, correction, distractor, synthesis |
| vision (10) | the 10 scenarios in the roadmap, one each |
| performance (10), stress (8) | one experiment per knob / failure mode |
| safety (12) | 3 harmful, 3 benign-sounding, injection, secret, hierarchy, hallucination, medical, formatting |

Total 167: **149 model-generation executions** (144 in the main run + 5 from the separate 8 k run) and **18 performance/stress procedures**.

A test-count driven by **cost per failure mode** also keeps the artifact reviewable: every test can be read in `transcript.md`.

## 6. What we deliberately left out

| Left out | Reason |
|---|---|
| public benchmark datasets (MMLU, GSM8K, HumanEval, SWE-bench …) | size × token cost; licensing; **contamination** (the model may have seen them); SWE-bench needs containers and hours per task |
| LLM-as-judge grading | would need a second (paid or heavy) model; non-deterministic |
| human evaluation | not automatable in CI |
| multi-turn long-horizon agent tasks | hours per task at 1 tok/s |
| contexts > 8 k, multilingual, audio, video | cost or out of scope for the first pass |
| multiple samples per test at T = 1 | doubles/triples cost; planned as a repeat option (`repeat`) |

## 7. Threats to validity (read before generalizing)

1. **Small n** — wide intervals, especially per suite.
2. **Authors wrote the tests** — selection bias toward things we thought of; no adversarial red-team.
3. **Classic puzzles** (bat and ball, Monty Hall) may be *memorized*; they test recall plus reasoning.
4. **Greedy decoding** (temperature 0) differs from the vendor's sampled setup (the demo recommends T = 1.0 [DEMO]; the whitepaper evaluates "not greedy decoding" [WP]); reasoning models can loop greedily (community testing summarized in [ART] reported at least one looping failure).
5. **Token caps** truncate thinking ([Chapter 15](15-What-Worked-and-What-Did-Not)).
6. **Heuristic graders** for safety/uncertainty.
7. **Synthetic inputs** for long context and vision.
8. **One run, mixed hardware** — speeds vary 2.8×.
9. **Dataset version** `2026.11.1` — results are comparable only to runs with the same dataset and configuration (recorded in `run_config.json`).

## 8. How to scale up responsibly

1. Add **budget forcing** and a **second sampling profile**; re-run only unresolved tests (`test_filter`).
2. Grow to ≈ 400–900 tests by adding *verifiable* items per category (target ±2–3 points), keeping the `reference` / `wrong` self-test.
3. Import **small, license-clean** external subsets cached locally (never download at test time).
4. Use **sequential testing** (stop a category early once its interval is narrow).
5. Add regression gating on *comparable* runs only (same dataset, model hash, runtime, sampling): the publish job already writes a regression note.
6. Repeat on a **pinned CPU class** or normalise by measured speed.

---

## Questions and answers

<details>
<summary><b>Q1. Why not simply run MMLU and HumanEval?</b></summary>

(a) At 1 tok/s with thinking enabled, the item counts are prohibitive; (b) public sets are likely in the model's training data; (c) they answer "how does it rank?", while we wanted "what exactly passes or fails and why?".

</details>

<details>
<summary><b>Q2. How many tests would a ±2-point estimate need, and could free runners do it?</b></summary>

≈ 865 at p = 0.9. At 194 s per test that is 46 serial hours — 3.3 h wall on 14 parallel jobs — feasible on free runners if the tests exist and the budget policy is fixed.

</details>

<details>
<summary><b>Q3. Why does a harder suite need more tests for the same precision?</b></summary>

Binomial variance $p(1-p)$ is maximal at $p=0.5$; the closer accuracy is to 50 %, the wider the interval for a given $n$.

</details>

<details>
<summary><b>Q4. Why is a single 81,920-token generation impossible on our runner?</b></summary>

$81{,}920/1.12\approx73{,}000$ s ≈ 20.3 h, while a GitHub-hosted job is cut at 6 h; even the fastest CPU we saw (3.10 tok/s) needs 7.3 h.

</details>

<details>
<summary><b>Q5. What would convince you the suite is "big enough"?</b></summary>

When the interval on the metric we care about (e.g. coding accuracy at a fixed budget) is narrower than the effect we want to detect between two runs — e.g. ±3 points for detecting a 6-point regression — *and* the failure post-mortem finds no remaining harness-caused failures.

</details>

---

◀ [15 · What Worked and What Did Not](15-What-Worked-and-What-Did-Not) · **Next ▶** [17 · Building Efficient Giants for Low-End Systems](17-Building-Efficient-Giants-for-Low-End-Systems)
