# 11 · Metrics and Intelligence Density

[Home](Home) › Part II — Mathematics › **Metrics and Intelligence Density**

**In this chapter:** retention and its pitfalls · PrismML's **intelligence density** $-\log_2(1-\text{score})/\text{GB}$, derived and re-computed · why it is useful and where it misleads · confidence intervals for benchmark and test-suite scores (Wilson interval, worked).

---

## 1. Core ideas

Compression papers need one number that says "how much quality per byte?". Two are in play:

* **Retention** $=\dfrac{\text{score}_{\text{compressed}}}{\text{score}_{\text{baseline}}}$ — Bonsai: $83.9/85.4=98.2\%$ [WP].
* **Intelligence density** $=\dfrac{-\log_2(1-\text{score})}{\text{model size in GB}}$ — rewards *both* high accuracy and small size [WP][ART].

## 2. Retention and what hides inside it

$$
\text{retention}=\frac{\overline{s}_{\text{Bonsai}}}{\overline{s}_{\text{FP16}}}\qquad(\overline s=\text{mean over 20 benchmarks})
$$

It is a **ratio of averages**, so it hides spread:

| Slice | FP16 | Bonsai 2 | retention |
|---|---|---|---|
| all 20 benchmarks, xhigh effort | 85.4 | 83.9 | **98.2 %** |
| same, medium effort | 82.6 | 79.3 | **96.0 %** [ART][CALC] |
| Math | 97.06 | 96.57 | 99.5 % |
| Vision | 81.64 | 78.59 | 96.3 % |
| Terminal-Bench 2.1 | 69.7 | 52.8 | **75.8 %** |
| SWE-bench Verified | 80.6 | 60.8 | **75.4 %** |

The last two are long-horizon agentic benchmarks reported *outside* the 20-benchmark average [WP]. Lesson: *retention on the average is not retention on your workload.* [ART] says the same: pick the category that matches what you will actually run.

## 3. Intelligence density, derived

**Idea.** Treat the average score as a probability of success $p$ and the error probability as $P_e=1-p$. The **surprisal** (information content) of "the model is *not* wrong" is $-\log_2P_e$ bits: each halving of the error rate adds one bit of "evidence of capability". Divide by the storage cost:

$$
\boxed{\,\mathrm{ID}=\frac{-\log_2(1-p)}{\text{GB}}\,}
$$

| Model | score $p$ | $P_e$ | $-\log_2P_e$ | size | **ID** [CALC] | whitepaper |
|---|---|---|---|---|---|---|
| **Ternary Bonsai 2 27B** | 0.839 | 0.161 | 2.635 | 5.93 GB | **0.444** | 0.444 |
| Qwen3.8-27B IQ2_XXS | 0.752 | 0.248 | 2.013 | 7.3 GB | 0.276 | 0.276 |
| Qwen3.8-27B FP16 | 0.854 | 0.146 | 2.777 | 53.80 GB | 0.052 | 0.051 |

So Bonsai is **8.6×** the FP16 model's density and **1.6×** the 2-bit build's — we reproduce all three published values. (A model-card variant uses the natural logarithm, which differs by the constant factor $1/\ln2=1.443$; compare like with like.)

### 3.1 How the transform behaves

| score | $-\log_2(1-p)$ |
|---|---|
| 50 % | 1.00 |
| 75 % | 2.00 |
| 90 % | 3.32 |
| 95 % | 4.32 |
| 99 % | 6.64 |

It is **convex in $p$**: gaining 4 points from 95 to 99 % is worth more "bits" (2.3) than gaining 25 points from 50 to 75 % (1.0). It therefore rewards compressions that keep the top of the scale — exactly the hard-task regime where a naive 2-bit build breaks.

### 3.2 Critique

1. **Averages are not probabilities.** A mean across heterogeneous benchmarks is not "P(success)"; the log transform amplifies whatever the average hides.
2. **Size is the file, not the footprint.** KV cache, recurrent state, runtime buffers — and in our CPU runs a **~2× resident-memory overhead** — are excluded ([Runtime](08-Runtime-Kernels-and-Memory#5-memory-accounting-what-we-actually-observed)).
3. **Saturation at both ends.** $p\to1$ gives $\infty$; $p\to0$ gives 0; small models near chance have tiny density regardless of size.
4. **Baseline-dependent comparisons.** It ranks models; it does not say how much quality you lose against *your* alternative.
5. **Speed is absent.** Two files of the same size can differ 1.5× in tok/s (`PQ2_0` vs `PTQ1_0` on H100: 103.2 vs 77.3 tok/s [WP]).
6. **Baselines are all Qwen-27B variants.** Every comparison in the release is against other builds of the same 27 B model; Bonsai is not scored against a native 8–9 B model at 4-bit, which would fit in similar memory [ART, citing a third-party review]. Density rankings depend on which alternatives you allow.
7. **Self-reported.** All published scores are PrismML's own; the article notes that a third-party review found no independent evaluation at launch [ART]. Independent checks — like the small one in Part III of this wiki — matter.

<details>
<summary><b>Check yourself — a 3 GB model scoring 70 % vs a 6 GB model scoring 85 %: which has the higher ID?</b></summary>

3 GB: $-\log_2(0.30)=1.737$ ⇒ 0.579/GB. 6 GB: $-\log_2(0.15)=2.737$ ⇒ 0.456/GB. The smaller model has higher density — but if your task needs ≥ 85 %, density is the wrong criterion.

</details>

## 4. Uncertainty: how much can we trust a score?

A pass rate from $n$ independent tests is a binomial proportion. We use the **Wilson score interval** (accurate for small $n$ and extreme $p$):

$$
\text{CI}=\frac{\hat p+\frac{z^2}{2n}\ \pm\ z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}},\qquad z=1.96
$$

Worked example — a 30-problem benchmark where the model solves 27: $\hat p=0.90$, CI $=[0.744,\,0.965]$ — a 21-point-wide interval. Repeated sampling (e.g. 8 attempts per problem) reduces *sampling* noise but not *problem-sample* noise. Consequence: **differences of a few points between models on small benchmarks are often not statistically meaningful.**

### Our own numbers [OURS]

| Slice | Passed / graded | Accuracy | 95 % Wilson interval |
|---|---|---|---|
| all executions | 142 / 157 | 90.4 % | [84.8, 94.1] |
| model suites only (stress excluded) | 136 / 149 | 91.3 % | [85.6, 94.8] |
| … after fixing 2 grader false negatives | 138 / 149 | 92.6 % | [87.3, 95.8] |
| coding | 13 / 18 | 72.2 % | [49.1, 87.5] |
| safety | 8 / 12 | 66.7 % | [39.1, 86.2] |
| thinking | 21 / 22 | 95.5 % | [78.2, 99.2] |

Notice that suites with 10–20 tests have intervals 25–50 points wide: **our suite is diagnostic, not a benchmark** ([Why only these tests](16-Why-Only-These-Tests)). Also note that our `coding` and `safety` percentages are mostly depressed by our own token cap, not by wrong answers ([What worked](15-What-Worked-and-What-Did-Not)).

---

## Questions and answers

<details>
<summary><b>Q1. Verify the intelligence density of Ternary Bonsai 2 from the table of inputs.</b></summary>

$p=0.839\Rightarrow P_e=0.161$; $-\log_2(0.161)=2.635$; divide by 5.93 GB ⇒ **0.444 per GB** ✔.

</details>

<details>
<summary><b>Q2. Why does the density formula use $-\log_2(1-p)$ rather than $p$?</b></summary>

It measures information: each halving of the error rate is one bit. That gives credit for pushing a 95 % model to 99 % (2.3 bits) far more than a linear score would, matching the intuition that the last few points of reliability are the hardest.

</details>

<details>
<summary><b>Q3. Is 98.2 % retention enough to say the model is "as good" on coding?</b></summary>

Not on its own. Coding retention (81.58/82.17 = 99.3 %) is high, but the long-horizon SWE-bench Verified retention is 75.4 %. Choose the metric that matches the task.

</details>

<details>
<summary><b>Q4. Compute the Wilson interval's centre for 18/18 successes.</b></summary>

$\hat p=1$, $n=18$: centre $=\dfrac{1+1.96^2/36}{1+1.96^2/18}=\dfrac{1.1067}{1.2134}=0.912$; the interval is $[0.824,\,1.000]$ — even a perfect 18/18 only bounds the true rate above 82 % [CALC].

</details>

<details>
<summary><b>Q5. Why does file size understate real memory in our CPU runs?</b></summary>

The 7.2 GB file ran with ≈ 14–15 GB resident memory (≈ 2×) and the KV cache and buffers add more; density per *file* GB therefore overstates density per *RAM* GB on that runtime.

</details>

---

◀ [10 · Multimodal Inputs](10-Multimodal-Inputs) · **Next ▶** [12 · Our Pipeline](12-Our-Pipeline)
