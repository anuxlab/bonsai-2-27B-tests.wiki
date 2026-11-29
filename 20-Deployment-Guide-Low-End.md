# 20 · Deployment Guide for Low-End Machines

[Home](Home) › Part IV — Engineering and what comes next › **Deployment Guide**

**In this chapter:** what to expect on weak hardware (from what we measured) · a memory checklist · recommended settings · how long real tasks take · long documents and images · troubleshooting · how to rerun our evaluation yourself.

---

## 1. Core ideas

Ternary Bonsai 2 27B is a **7.2 GB file** (`PQ2_0`) or **5.9 GB** (`PTQ1_0`). It *runs* on a 16 GB CPU-only machine — but slowly (≈ 1–3 tok/s on a 4-vCPU slice) and with more resident memory than the file size suggests. A *thinking* model needs several hundred to thousands of tokens per answer, so **plan in minutes, not seconds**, unless you have a laptop-class SoC or a GPU.

## 2. What to expect

| Hardware | Decode | Source |
|---|---|---|
| Apple M5 Pro (Metal) | **27.7 tok/s** | [WP] |
| RTX 4090 / 5090 | 90.9 / 142.5 tok/s | [WP] |
| L4 (72 W) | 29.7 tok/s | [WP] |
| GitHub runner, 4 vCPU, AMD EPYC 9V45 | **3.1 tok/s** | [OURS] |
| GitHub runner, 4 vCPU, AMD EPYC 9V74 / 7763 | 1.6 / 1.4 tok/s | [OURS] |
| GitHub runner, 4 vCPU, Intel Xeon 6975P-C | **1.1 tok/s** | [OURS] |

For context, community testing summarized in the article reported speeds from **about 7 to 120 tok/s across different machines** [ART]; our CPU-only 4-vCPU runners (1.1–3.1 tok/s) sit below that range.

Time for an answer of $n$ tokens (reasoning + visible) is $n/v$:

| Task | Typical tokens (our data) | Xeon 1.1 tok/s | EPYC 9V45 3.1 tok/s | M5 Pro 27.7 tok/s |
|---|---|---|---|---|
| one-word answer, thinking on | ≈ 55 | 50 s | 18 s | 2 s |
| median passing test | 77–230 | 1–3.5 min | 25–75 s | 3–8 s |
| a function with tests (coding) | 300–1,500 | 5–23 min | 1.6–8 min | 11–54 s |
| hard puzzle at L4 | ≈ 800–1,800 | 12–27 min | 4–10 min | 29–65 s |

## 3. Memory checklist (16 GB class)

1. **File size ≠ footprint.** We observed **13–15 GB resident** for the 7.2 GB file on CPU ([Runtime §5](08-Runtime-Kernels-and-Memory#5-memory-accounting-what-we-actually-observed)). Budget ≈ 2× until you measure otherwise.
2. **Try the smaller file** (`PTQ1_0`, 5.9 GB) if your runtime supports it; and try `--no-mmap` to see whether duplicated weights are the cause.
3. **Size the context.** KV cache is 64 KiB/token in FP16:

| Context | FP16 KV | 4-bit KV |
|---|---|---|
| 8,192 | 0.5 GiB | 0.14 GiB |
| 32,768 | 2.0 GiB | 0.56 GiB |
| 100,000 | 6.1 GiB | 1.7 GiB |
| 262,144 | 16 GiB | 4.5 GiB |

plus ≈ 72–144 MiB of recurrent state, independent of context [CALC].
4. **Add swap, and verify it.** Our attempt to add 8 GiB failed silently (`Text file busy`); check `swapon --show` afterwards.
5. **Watch pressure, not just free memory.** `MemAvailable` hit 124 MB without a crash, but PSI reached 38.8 %; if `some avg10` stays above ≈ 20 %, expect stalls.
6. **Close everything else.** At 15 GB resident there is no spare capacity.

## 4. Recommended settings

**Runtime** (what our harness uses): `llama-server -m model.gguf -ngl 0 -fa on -c 8192 -t <vCPUs> -np 1 --jinja --host 127.0.0.1`; add `--mmproj <file>` only for images. Use **one slot** on small CPUs (two concurrent requests gave only ×1.23 aggregate throughput). Use a **PrismML-fork build** (mainline cannot read `PQ2_0`/`PTQ1_0`) [ART][DEMO].

**Sampling** (the vendor's recommendation, not ours): temperature **1.0**, top-p **0.95**, top-k **20**, min-p **0.05**; give the model a **generous output limit — 16,384 tokens or more** — because a small cap "ends generation mid-thought" [DEMO]. Our 400–1,800-token caps and greedy decoding are why 9 tests produced no answer ([Chapter 15](15-What-Worked-and-What-Did-Not)).

**Reasoning effort:** *medium* retains 96.0 % of full-precision quality (vs 98.2 % at xhigh) and uses fewer tokens [WP][ART] — the first lever to pull when time is the constraint. (The whitepaper notes that only *xhigh* and *medium* are meaningful: "Low does not reduce thinking" [WP].)

## 5. Long documents and images

| Input | Cost on a 4-vCPU runner |
|---|---|
| 1–4 K-token document | cold prefill 190–610 s (≈ 6 tok/s) |
| 6.8 K tokens | ≈ 702 s on the fastest CPU we saw (≈ 9 tok/s) |
| follow-up question, same session | ≈ 60–100 s (prompt cache + ≈ 0.5 K tokens re-processed) |
| one 336 × 336 image | ≈ 130–150 prompt tokens ≈ 25–30 s |

**Rule:** keep the document in one session and ask all your questions there; give images the smallest resolution that preserves the detail you need (≈ 1 token per 32 × 32 px).

## 6. Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| gibberish from the first token | runtime ignores the rotation declaration | use PrismML's fork/MLX loader that implements the rotated basis |
| empty answer, `finish_reason = length` | reasoning consumed the token cap | raise `max_tokens` (≥ 4,096) or use budget forcing |
| first token takes minutes | long prompt prefill at 4–9 tok/s | shorten the prompt; reuse the session |
| process killed (`-9`), `dmesg` OOM lines | memory exhausted | smaller context, `PTQ1_0`, `--no-mmap`, more swap, free RAM |
| vision silently skipped | no `--mmproj` or server reports no vision | pass `--mmproj`; check `/props` modalities |
| HTTP 500 on odd requests | server returns 500 for invalid JSON / empty `messages` | validate input before sending |
| speeds differ between runs | different CPU on shared runners | record CPU model; compare only like with like |
| `fallocate: Text file busy` for swap | a swapfile is already active | use another path or `swapoff` first |

## 7. Re-running our evaluation

1. In the repository **Actions → "Bonsai-2-27B evaluation (matrix)" → Run workflow**, or with the CLI:

```bash
gh workflow run bonsai-eval.yml \
  -f suites=coding,agentic -f max_tokens=4096 -f thinking=auto -f temperature=1.0 -f top_p=0.95 -f repeat=2
```

2. Re-run only some tests: `-f test_filter='^(code-11|code-13|safety-0[456])'`.
3. Locally, without the 27 B model: `python3 -m bench selftest --e2e` (graders + full pipeline against a fake server).
4. Locally against your own server: `python3 -m bench run --shard basic --out-dir out/basic --base-url http://127.0.0.1:8080/v1`.
5. Compare only runs with the same `dataset_version`, model hash, runtime and sampling.

---

## Questions and answers

<details>
<summary><b>Q1. I have 16 GB of RAM and no GPU. Is Bonsai 2 27B usable?</b></summary>

Usable for patient, offline tasks: expect ≈ 1–3 tok/s and ≈ 13–15 GB resident. Use `PTQ1_0` if available, a small context, medium reasoning effort and a long output limit; interactive chat is impractical, batch jobs are fine.

</details>

<details>
<summary><b>Q2. Why does the first question about a long document take minutes but later ones about a minute?</b></summary>

Prefill runs at ≈ 6–9 tok/s: a 4 K-token prompt is ≈ 10 minutes. Later questions reuse the cached prefix, re-processing only ≈ 0.5 K tokens.

</details>

<details>
<summary><b>Q3. Which single setting would most reduce wasted compute in our evaluation?</b></summary>

A larger, policy-driven `max_tokens` with budget forcing; 26 % of our generation time went to tests that hit the cap without producing an answer.

</details>

<details>
<summary><b>Q4. How can I tell whether memory pressure is hurting speed?</b></summary>

Check swap usage and the PSI file `/proc/pressure/memory`; sustained `some avg10` above ≈ 20 % or growing swap while decoding means the working set does not fit. Our monitor logs both every 5 s.

</details>

<details>
<summary><b>Q5. Is it safe to expose the server to a network?</b></summary>

Not without a proxy: we found HTTP 500 on malformed inputs, there is no authentication in our setup, and the process is a heavy resource consumer. Bind to localhost and put validated, rate-limited access in front.

</details>

---

◀ [19 · Further Optimization Directions](19-Further-Optimization-Directions) · **Next ▶** [A1 · Math Notation](A1-Math-Notation)
