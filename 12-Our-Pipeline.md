# 12 · How We Built the Pipeline

[Home](Home) › Part III — Our pipeline and tests › **Our Pipeline**

**In this chapter:** the goal and constraints · version 1 and what it taught us · the architecture of version 2 · **how the model and runtime are ingested** (pinned, resumable, hash-verified) · the components · parallelism and resource awareness · what every run leaves behind.

Repository: [`anuxlab/bonsai-2-27B-tests`](https://github.com/anuxlab/bonsai-2-27B-tests).

---

## 1. Core ideas

**Goal:** a *reproducible, resource-aware, parallel* evaluation of the locally served Bonsai-2-27B on **free GitHub-hosted runners**, producing evidence a person can open and audit — not just a pass/fail badge.

Non-negotiable constraints we set at the start:

1. local inference only (`llama-server`), no paid APIs;
2. everything runs through GitHub Actions (manual dispatch);
3. explicit resource limits (RAM, swap, CPU, disk) and **no uncontrolled parallelism**;
4. no model binaries or runtime binaries in Git;
5. every configuration, hash, prompt and output preserved;
6. skipped / failed / errored / timed-out / passed are **distinguishable**;
7. generated code and simulated agent actions are sandboxed;
8. *no fabricated numbers*: a missing measurement stays missing.

## 2. Version 1 and what it taught us

| | Version 1 | What we learned |
|---|---|---|
| Tests | 27 cases, 6 suites, one job, one Python evaluator (`scripts/evaluate.py`) | wall-clock = sum of all generations |
| Grading | substring / pattern heuristics | **false negative** on `adv-05`: the model answered `\frac{3}{10}` correctly, the grader looked for "0.3" |
| Vision | two tests with Wikimedia URLs | both failed with **HTTP 500 in 0.1 s** — the server could not fetch the image; infrastructure, not model |
| Speed | ≈ 1.6 tok/s decode, ≈ 4 tok/s prefill on a 4-vCPU runner | 27 tests took ≈ 56 min; budget every token |
| Memory | 15 GiB RAM, only 3 GiB swap, pressure visible | monitor resources, don't guess |
| Exit code | job turned red whenever a test failed | separate *test failure* from *infrastructure failure* |

We wrote these observations into a 26-section modification roadmap (resource preflight → parallel matrix → better graders → specialised suites → analytics), then implemented it in phases.

## 3. Architecture of version 2

```mermaid
flowchart LR
  D["manual dispatch<br/>inputs"] --> P["plan job<br/>self-test + shard plan"]
  P --> M{"matrix: 14 shards<br/>fail-fast false"}
  M --> S1["basic"] & S2["thinking-1..3"] & S3["coding-1..2"] & S4["agentic"] & S5["advanced"] & S6["vision"] & S7["consistency"] & S8["long_context"] & S9["performance"] & S10["stress"] & S11["safety"]
  S1 & S2 & S3 & S4 & S5 & S6 & S7 & S8 & S9 & S10 & S11 --> A["aggregate job<br/>overall.json / csv / md + charts"]
  A --> U["artifact: benchmark-run-id"]
  A -.optional.-> R["publish job<br/>benchmark-results branch"]
```

**Each shard is its own VM** that does the same eight things:

1. **Preflight** — CPU/RAM/swap/disk/cgroup/PSI snapshot *before downloading anything*; abort on insufficient disk.
2. **Ingest** — download model, projector (vision shard only) and runtime; verify SHA-256 ([§4](#4-how-the-model-and-runtime-are-ingested)).
3. **Start** `llama-server` under a supervisor (own process group, log capture, health checks, bounded restarts).
4. **Warm up** once (5.5 s in our run) so the first test isn't penalised — except in the *performance* suite, which measures the cold start itself.
5. **Run tests** with timeouts, retries and a time budget; write one JSON per test, even for failures.
6. **Monitor** resources every 5 s into `memory.jsonl`; record peaks.
7. **Summarize** and append Markdown to the job summary.
8. **Upload** an artifact — always, even if earlier steps failed.

A final **aggregate** job downloads all shard artifacts and builds the consolidated report, flagging any shard that never reported.

## 4. How the model and runtime are ingested

`config/model.json` pins everything:

| Item | Pinned value |
|---|---|
| model file | `Ternary-Bonsai-2-27B-PQ2_0.gguf`, SHA-256 `3907dc16…2ec1` |
| projector (vision only) | `Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`, SHA-256 `6807ede6…1903` |
| runtime | PrismML's llama.cpp fork release `prism-b10777-e3de715` (`llama-server 0.2.0-dev, build 10777`) |

`scripts/prepare_model.sh` downloads with `curl -C -` (**resume**), retries on transient errors, computes SHA-256 and **deletes and rejects** a file whose hash does not match (we tested this path with a deliberately wrong hash). It records size, hash, download seconds and throughput in `metadata/model_info.json`.

Measured in the CI runs [OURS]:

| Step | Result |
|---|---|
| model size | **7,206,168,928 B** (7.21 GB) |
| download | **22.4 s at 322 MB/s**, hash verified ✔ |
| runtime tarball SHA-256 (recorded, not pinned) | `3f97b6fb…9713` |
| server ready (text shards) | **8.1 s** (memory-mapped load) |
| server ready (with projector) | 10.0 s |
| warm-up request | 5.5 s |

Because the download is only ≈ 22 s we did **not** add an Actions cache — it would add integrity risk for no gain. The runtime tarball and models live in the runner workspace and are never uploaded or committed.

## 5. The components

| Module | Role | Lines |
|---|---|---|
| `server.py` | start / readiness / liveness / restart / exit-code analysis (`-9` ⇒ probable OOM) | 117 |
| `client.py` | request IDs, retry with exponential backoff, HTTP-error classification, optional streaming for TTFT, tool-call support | 186 |
| `graders.py` | 17 declarative grader types (+ a no-op for measure-only tests) ([Chapter 13](13-Test-Suites-and-Criteria#4-graders)) | 621 |
| `sandbox.py` | isolated execution of model-generated code | 165 |
| `tools.py` | deterministic mock tools + native tool-calling agent loop | 196 |
| `generators.py` | long-context documents and Pillow-drawn vision images | 239 |
| `procs.py` | performance and stress procedures | 291 |
| `plan.py`, `cases.py` | cost model and shard planner | 127 |
| `runner.py` | executes a shard | 391 |
| `report.py` | per-shard and cross-shard reports, charts | 276 |
| `fake_server.py`, `selftest.py`, `e2e.py` | **test the harness without the model** | 187 |
| `tests/*.json` | the 167 test definitions | ≈ 4,150 |

### 5.1 The sandbox

Model-generated code is **never** executed in the evaluator process. Layers: a separate `python -I` process with a scrubbed environment (no `GITHUB_TOKEN`), temp working directory, `rlimit`s on CPU/memory/file size/open files, wall-clock timeout with process-group kill, a network namespace via `unshare -rn` when the kernel allows it (else in-process guards on sockets, subprocess and file access). We verified that network access, shell commands, subprocesses and file reads outside the sandbox raise `PermissionError`, that `GITHUB_TOKEN` is not visible, that an infinite loop is cut off and that a memory hog gets `MemoryError`. It is **best-effort, not a security boundary** — hence also a read-only token and no secrets in eval jobs.

### 5.2 Testing the tests

* `python -m bench selftest`: for **120 test cases** the reference answer must pass its grader and a plausible wrong answer must fail. This caught two grader blind spots before any model ran.
* For coding, every buggy solution fails — including a deliberately O(n²) `two_sum` that times out on 50,000 elements.
* `selftest --e2e` runs the whole pipeline (all 14 shards + aggregation) against a **fake OpenAI-compatible server** that replays reference answers, and the same job runs on every push (`harness-ci.yml`, no model needed).
* Failure paths were exercised: dead server, server that will not start (exit code 3, logs preserved), a "bad model" returning wrong answers and truncations, and a missing shard.

## 6. Parallelism and resource awareness

**Across VMs, not inside one.** Each matrix job owns a 4-vCPU / ≈ 16 GB runner, so jobs cannot starve each other. Inside a job the server runs one slot (`-np 1`) — more slots on four cores would only split the same throughput — except `performance` and `stress`, which test concurrency (`-np 2`).

**A cost model sizes the shards.** From the v1 run: 1.6 tok/s decode, 4 tok/s prefill. Each test has an estimated prompt and output size; the planner packs tests into shards by longest-processing-time-first (a *prefix group* — questions about one long document — stays together so the prompt cache pays off). Suites whose value is a clean measurement (`performance`, `stress`, `vision`) are never split. Result: **14 shards**, ≈ 8 hours of serial work.

**Measured outcome:** the run finished in **76.2 minutes** for **8.3 hours** of summed shard time — a **6.5× speed-up**. The longest shards were `coding-1` (76 min) and `coding-2` (72 min): the planner had aimed at 60 min but underestimated how long a *truncated reasoning* test takes ([What worked](15-What-Worked-and-What-Did-Not)).

| Control | Mechanism |
|---|---|
| `max-parallel`, `fail-fast: false` | matrix |
| per-shard time budget | remaining tests become `skipped`, not failed |
| memory floor | heavy tests skipped if `MemAvailable` < 700 MB |
| server crash | restart (max 2), exit code recorded |
| permissions | eval jobs `contents: read`; only the optional publish job can write |

## 7. What every run leaves behind

```
benchmark-run-<run-id>/
├── metadata/    run_config.json · model_info.json (hashes) · runtime_info.json · environment.json
├── diagnostics/ preflight_<shard>.txt
├── suites/<shard>/
│   ├── transcript.md            ← prompt → reasoning → response → checks, human-readable
│   ├── tests/<id>__r0.json      ← raw request/response, tool trace, every grading check, tokens, timings, retries, resources before/after
│   ├── results.jsonl · summary.json · summary.md
│   └── diagnostics/ memory.jsonl · server.log · events.log · swap.log · oom_check.txt
├── reports/     overall.json · overall.csv · overall.md · suite_summaries/ · charts · results_compact.jsonl.gz
└── manifest.json            ← SHA-256 of every file
```

Each shard's Actions console prints a one-line status per test (`PASS / FAIL / TRNC / TIME / ERR / SKIP`) plus an expandable group with prompt, reasoning, response and the grading checks — so the question *"which test was running, what was sent, what came back, how was it graded and why did it fail?"* can be answered from one artifact.

---

## Questions and answers

<details>
<summary><b>Q1. Why shard the run instead of using one big job?</b></summary>

At ≈ 1.1–3.1 tok/s the sum of all generations was ≈ 8.3 hours; GitHub limits a job to 6 hours. Separate VMs also remove memory contention. Sharding cut wall-clock to 76 minutes.

</details>

<details>
<summary><b>Q2. Why didn't we cache the model between runs?</b></summary>

The download took 22 s, a cache restore of 7 GB is comparable, and caching adds integrity and versioning risk. The hash is verified on every run instead.

</details>

<details>
<summary><b>Q3. What does the harness do when the server is killed by the OOM killer?</b></summary>

The client sees a connection error; the runner checks the supervisor, records the exit code (−9 ⇒ probable OOM), classifies the failure as `resource`, restarts the server (bounded to two restarts) and continues; remaining tests are never lost.

</details>

<details>
<summary><b>Q4. Why is "accuracy" computed only over passed/failed/truncated/timeout?</b></summary>

Errors (infrastructure), grader errors and skips are not evidence about the model. Counting them as failures would punish the model for a runner problem. They are reported separately.

</details>

<details>
<summary><b>Q5. How do we know the graders aren't the problem?</b></summary>

We don't fully — we *test* them: reference/wrong pairs in the self-test, and a post-mortem of every non-passing test. Even so, two of 15 non-passing tests turned out to be grader false negatives ([Chapter 15](15-What-Worked-and-What-Did-Not)).

</details>

---

◀ [11 · Metrics and Intelligence Density](11-Metrics-and-Intelligence-Density) · **Next ▶** [13 · Test Suites and Criteria](13-Test-Suites-and-Criteria)
