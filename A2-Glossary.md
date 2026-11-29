# A2 · Glossary

[Home](Home) › Appendices › **Glossary**

Alphabetical. Chapter references show where the idea is developed.

| Term | Definition |
|---|---|
| **Absmax / absmean scaling** | choose the group scale from the maximum or the mean of the absolute weights; absmean + clipping is the BitNet-style ternary rule ([04](04-Outliers-and-Smoothness)) |
| **Activation** | the vector flowing between layers (as opposed to a weight) |
| **AWQ / GPTQ** | calibrated post-training quantization methods (activation-aware scaling; Hessian-based error compensation) [BG] |
| **Base-3 packing** | storing five trits in one byte since $3^5=243\le256$ ([06](06-Ternary-Weights-and-Codes)) |
| **Batch size 1** | generating one token stream at a time — the on-device case; decode is bandwidth-bound |
| **bf16 / FP16** | 16-bit floating-point formats; the "protected" tensors are kept in bf16 |
| **bpw** | bits per weight, including shared scales |
| **Budget forcing** | after a token cap, instruct the model to stop reasoning and answer, so slowness isn't scored as failure ([15](15-What-Worked-and-What-Did-Not)) |
| **Causal mask** | forbids attending to future positions |
| **Chunkwise form** | parallel algorithm for linear attention prefill ([09](09-Hybrid-Attention-Math)) |
| **Crest factor** | $\max\lvert w\rvert/\mathrm{rms}(w)$; spikiness of a vector ([04](04-Outliers-and-Smoothness)) |
| **Decode / prefill** | generating tokens one by one / processing the prompt in parallel |
| **Delta rule** | update that writes only the *error* between the memory's prediction and the new value ([09](09-Hybrid-Attention-Math)) |
| **DFlash / MTP** | drafter model / multi-token-prediction head for speculative decoding [DEMO] |
| **EvalScope** | the evaluation framework named in the whitepaper's protocol [WP] |
| **FFN / SwiGLU** | feed-forward block; gated variant with SiLU ([02](02-Qwen-Architecture)) |
| **Fine-grained / group quantization** | one scale per group of $g$ weights ([03](03-Quantization-Fundamentals)) |
| **Folding** | absorbing the rotation into stored weights so the layer output is unchanged: $Wx=(WR^\top)(Rx)$ ([05](05-Hadamard-and-Rotations)) |
| **FWHT** | fast Walsh–Hadamard transform, $n\log_2n$ additions ([05](05-Hadamard-and-Rotations)) |
| **Gated Attention** | softmax attention with an output gate; the 16 full-attention layers [QWEN] |
| **Gated DeltaNet** | linear attention with delta-rule write and decay gate; 48 layers [QWEN][INF] |
| **GGUF** | llama.cpp's single-file model format |
| **GQA** | grouped-query attention: few KV heads shared by many query heads |
| **Hadamard matrix** | ±1 matrix with $HH^\top=nI$ ([05](05-Hadamard-and-Rotations)) |
| **Heuristic grader** | keyword-based grading (refusal, uncertainty), flagged as less reliable ([13](13-Test-Suites-and-Criteria)) |
| **HQQ** | half-quadratic quantization, calibration-free ([10](10-Multimodal-Inputs)) |
| **Incoherence** | measure of how evenly a matrix's energy is spread; lowered by rotations ([04](04-Outliers-and-Smoothness)) |
| **Intelligence density** | $-\log_2(1-\text{score})/\text{GB}$ ([11](11-Metrics-and-Intelligence-Density)) |
| **Kurtosis** | normalized fourth moment; tail heaviness |
| **KV cache** | stored keys/values of past tokens; 64 KiB/token here ([02](02-Qwen-Architecture)) |
| **Linear attention** | attention with a constant-size recurrent state ([09](09-Hybrid-Attention-Math)) |
| **llama-server** | llama.cpp's OpenAI-compatible HTTP server |
| **Lloyd–Max quantizer** | MSE-optimal scalar quantizer for a given density ([03](03-Quantization-Fundamentals)) |
| **MLX** | Apple's array framework; Bonsai ships an MLX 2-bit package |
| **mmproj** | multimodal projector file containing the vision tower ([10](10-Multimodal-Inputs)) |
| **MTP** | multi-token prediction |
| **Mutation scoring** | grading tests by how many deliberately broken implementations they catch ([13](13-Test-Suites-and-Criteria)) |
| **Orthogonal matrix** | $Q^\top Q=I$; preserves lengths and angles ([05](05-Hadamard-and-Rotations)) |
| **Outlier** | a weight (or activation) far larger than its neighbours ([04](04-Outliers-and-Smoothness)) |
| **PSI** | Linux pressure-stall information; share of time tasks stall on memory |
| **PQ2_0** | 34-byte / 128-weight format, 2.125 bpw ([06](06-Ternary-Weights-and-Codes)) |
| **PTQ1_0** | 28-byte / 128-weight dense base-3 format, 1.75 bpw ([06](06-Ternary-Weights-and-Codes)) |
| **PTQ / QAT** | post-training quantization / quantization-aware training ([03](03-Quantization-Fundamentals)) |
| **Prompt cache** | reuse of a processed prompt prefix; limited to checkpoints for recurrent layers ([08](08-Runtime-Kernels-and-Memory)) |
| **Rate–distortion** | theory of the best error at a given bit rate |
| **Recurrent state** | the fixed-size matrix a linear-attention layer carries ([09](09-Hybrid-Attention-Math)) |
| **RMSNorm** | root-mean-square normalization |
| **RoPE** | rotary position embedding |
| **Roofline** | speed bound set by bandwidth or compute ([08](08-Runtime-Kernels-and-Memory)) |
| **Shard** | one matrix job of our workflow ([12](12-Our-Pipeline)) |
| **Speculative decoding** | draft-and-verify scheme that produces several tokens per weight pass ([08](08-Runtime-Kernels-and-Memory)) |
| **STE** | straight-through estimator for training through rounding |
| **Ternary** | weights in $\{-1,0,+1\}$ times a scale ([06](06-Ternary-Weights-and-Codes)) |
| **Token** | unit of text the model reads/writes |
| **Truncated** | status: generation stopped at `max_tokens` ([13](13-Test-Suites-and-Criteria)) |
| **TTFT** | time to first token |
| **Vision tower** | image encoder (27 blocks, 0.47 B) ([10](10-Multimodal-Inputs)) |
| **Wilson interval** | confidence interval for a binomial proportion ([11](11-Metrics-and-Intelligence-Density)) |
| **YaRN** | method to extend rotary-position context length [QWEN] |

---

◀ [A1 · Math Notation](A1-Math-Notation) · **Next ▶** [A3 · Question Bank](A3-Question-Bank)
