# Needle 3 (Cactus Compute) — local fine-tuning, training speed, and a PyTorch port

Measured locally on one RTX 3090 (24 GB), 2026-12-13. Everything below was run,
not estimated; estimates are labelled as such. Artefacts from this session live in
/tmp/bottest/ (scripts/data), /tmp/needle3-cuda (patched clone),
/tmp/gpts3venv (CPU torch + JAX), /tmp/cudavenv (CUDA torch venv).

Questions driving the work:

1. Is Needle 3 good, and what is it actually for?
2. Can it be fine-tuned locally?
3. Why does local training run at only ~16K tok/s for a 121M model in 24 GB VRAM?
4. Has anyone made a faster implementation? Can the PyTorch port be trained on?

---

## 1. TL;DR

| Question | Answer |
|---|---|
| What is Needle 3? | 121M-param structured-output model (tool calls / extraction / embeddings). Not a chat/dialogue LLM — outputs JSON tool calls only. Apache-2.0. |
| Good at? | On-device player-intent to action parsing (game commands, device control). Vendor bench: Mobile Actions 86.0% exact-match; BFCL v4 only 50.2% (LFM2.5-350M: 59.1%) — task-selective marketing. |
| Fine-tune locally? | Yes: official LoRA path, cactus finetune + cactus build. Proven end-to-end (smoke test §4). Platform (hosted, paid) additionally trains confidence head + 2-bit export. |
| Official trainer speed (3090) | 16.1K tok/s steady = 63 ex/s at bs64 x seq256 (1.016 s/step), identical loaded vs idle machine. bs128 same ex/s; bs256 OOMs. |
| Why so slow? | Not GEMMs (TF32 rerun: 1.038 vs 1.016 s/step, no change). Manual materialized attention + no rematerialization, fake-quant STE over weights+activations every step, unrolled 20-layer graph (200 s compile), fp32 throughout, many small-op families at only 16K tokens/step. ~12 TFLOPS effective vs 20.6 TFLOPS achievable fp32 / 51.6 TFLOPS TF32 (8192-cubed GEMM microbench). |
| Faster implementation exists? | No faster trainer found anywhere (parallel-cli + GitHub API search, 2026-12-13). Best raw material: ahmadsalahudin/needle3-cuda PyTorch inference port — differentiable, SDPA, full-sequence forward. |
| Training on needle3-cuda? | Works. Naive eager: 10.7K tok/s (slower than JAX, OOM at bs16). With torch.compile: 27K at bs8, 31K at bs32 (8.9 GB), 32K at bs64 (17.3 GB), approx 2x official. Loss decreases. |
| Missing piece | Export: needle3-cuda has no .cact writer. Path: split trained fused QKV, write safetensors with JAX checkpoint keys, official cactus build. Unbuilt/untested. |

Token/s everywhere = padded tokens (batch x padded seq len), steady-state
excluding compile/first-step costs, unless stated.

---

## 2. Model facts (verified from HF card/config + local inspection)

- Repo Cactus-Compute/needle3; safetensors checkpoint 242 MB BF16, .cact 35.3 MB.
  121M params max, laddered 2-20 layers (29-121M) from one checkpoint.
- Config: vocab 8,192 (tied embeddings), hidden 768, 20 layers, 12 Q / 2 KV heads,
  head_dim qk48/v64, sliding window 1024, global attention layers [4,9,14,19]
  (4 of 20), kv_window 256, 8-bit KV cache, engram n-gram memory sites
  (engram_heads 128, table dim 16), Hadamard MLP, MHC (mhc_lanes 4),
  quant scheme cactus-quants: embedding 4-bit, MHC 4-bit, default weights
  2-bit (group 128), KV/activations 8-bit.
- 70.8M of 121M params are the engram n-gram table; transformer core ~50M
  (ReviewRamble teardown, ran shipped binary independently).
- Trained on 360B tokens of proprietary structured data. Context 8,192.
  Whether pretraining was true QAT is unverified; local fine-tune numerics are
  quantization-aware for the 4-bit export (log line: numerics CQ W4 STE + A8).
- KV footprint: bounded single-digit MB/session (windowed, 8-bit KV) vs e.g.
  BotPsy/Qwen3.5-0.8B ~96 MiB at 8K ctx fp16 (12 KiB/token: 6 full-attn layers x
  2 KV heads x 256 dim).
- Published speed claims: 400-4,000 tok/s on Pi 5; locally measured 0.0-0.5 s/query
  on CPU with the small-memory binary. Set CACTUS_TELEMETRY=0 (telemetry on by default).

### Sibling models (not LLMs)

- Mirage: vision/VLM (based on Gemma-4-E2B hybrid GGUF), object detection etc.
- Whistle: speech-to-text.

---

## 3. Own black-box test battery (/tmp/bottest/needle_test2.py, needle_battery.py)

API: pip install cactus-compute; @cactus.tool-decorated functions;
cactus.Cactus(tools=[...]) as agent, agent.run(q)["results"].
Fresh agent per query required — reusing one agent across unrelated queries
returned stale/mixed results (observed; check session semantics in-engine).

12-case battery, ~0.1 s/query, fresh agent each:

- PASS (7 clean): explicit single call; "a couple of potions" gives quantity 2;
  negation ("Do NOT give... set rain" gives only weather); unseen tool
  teleport_player(x=120,y=45) exact; triple call all correct; no-tool
  question gives empty list; pronoun/no antecedent gives empty list.
- PASS-ish abstention: "Set the weather." (missing arg) gives runtime error object
  {"error":"ungrounded weather"} (confidence/grounding head refusing — desirable).
- FAIL (4): distractor entity ("goblin holds iron sword, give wooden shield"
  gives give_item(item='goblin')); enum violation ("hail" passed through despite
  sunny/rain/snow description — grammar-constrained decoding guarantees parseable
  syntax, not semantic validity; validate enums/ranges engine-side); conditional
  ("give sword, only if sunny spawn goblins" gives empty list); declarative
  force-fit ("My name is Kael, I have 30 gold" gives give_item('Kael',30));
  chat gives empty list by design (no dialogue).

Verdict: good as an on-device player-intent/action parser shipped in the client;
not an NPC dialogue LLM. Recommended pairing: Needle 3 decides the action, a real
LLM (BotPsy/Qwen fine-tune) produces the words. Split large tool catalogs; disable
telemetry; validate arguments engine-side.

### BotPsy-0.8B comparison (tested same session, test1.py to test5.py)

qvac/BotPsy-0.8B = fine-tune of Qwen3.5-0.8B (same arch/KV), tool-calling
specialized, Apache-2.0. Strong zero-shot action dispatcher (perfect dual tool
calls, JSON-only mode, enum schemas), but weak creative prose/persona (8-token
quest text, role slips). Test rig was BF16 CPU reference kernels (~2-4 tok/s
generation), not representative of speed. Schema design matters:
spawn_enemy(enemy,count) dithered on wolves; explicit enum incl. wolf worked.

---

## 4. Local fine-tuning — proven end-to-end

Commands:

    pip install "cactus-compute[train,gpu]"    # CPU: [train]; Apple: [train,metal]
    cactus finetune data.jsonl --epochs N --batch-size B --lora-rank 16 --lora-alpha 32
                               --max-len 1024 --val-split 0.15 --out adapter.safetensors
    cactus build --lora adapter.safetensors --layers 2..20 --out tuned.cact
    # inference: cactus.Cactus(tools=[...], weights="tuned.cact")

Mechanics: LoRA rank 16/alpha 32 on the five attention projections of every
layer, base frozen, merged at export via cactus build (any depth 2-20 from one
adapter; --platform also fetches engine+header for target). Training is plain
JAX, float32 on every backend. Padding rounds up to the longest rendered example
(so terse tool schemas are a ~4x throughput lever via shorter seq len).

Data JSONL per example: fields query, tools, answers (list of {name, arguments}),
reasoning ("'span' -> arg"), optional system. Rules: args only copied from query
spans; omit unsupported optionals; about 1 in 8 off-topic examples with
"answers":[] (else it calls tools on everything); include ambiguous similar-tool
examples; rendered example truncated at --max-len (default 1024). Optional
synthetic data: cactus generate-data / finetune --generate N via OpenRouter
(data leaves the machine; needs API key).

| | Local (cactus finetune) | Platform (hosted, billing) |
|---|---|---|
| Trains | LoRA (attn projections), base frozen | Full model, every depth 2-20 |
| Data | yours only | reinforced w/ original dataset (anti-forgetting) |
| Confidence head | untouched, dropped at build; confidence is None | trained + calibrated |
| Export precision | 4-bit (W4A8) | 2-bit (CQ2, same as stock) |
| Feedback | validation loss only | accuracy per depth |

Smoke test actually run (/tmp/bottest/make_data.py producing needle_train.jsonl,
28 templated game examples incl. no-calls): CPU JAX, 2 epochs bs8, 103.3 s incl.
downloads+compile, loss 1.47 to ~1.53 (barely moved, tiny run), held-out accuracy
4/4 exact on W4 weights. cactus build produced a 63.44 MB W4A8 .cact (vs stock
35.3 MB CQ2). Tuned inference: statement force-fit fixed; untrained failure modes
(distractor entity, enum passthrough) persisted. Lesson: LoRA only fixes patterns
present in the data — include adversarial examples (distractors, invalid enums,
declaratives). Local tuning teaches JSON calls only — no dialogue ability; vocab
and architecture fixed; full fine-tune locally only via raw JAX manual work
(unsupported).

---

## 5. Official JAX trainer speed — measured (/tmp/bottest/bench1.py, bench2.py)

Setup: cactus-compute[train,gpu] (JAX 0.12.1, CUDA backend), synthetic dataset
(gen_big.py: 4 tools, concise descriptions, ~8% no-call) rendered at seq len 256.
Steady-state = core steps excluding compile. Machine idle (load ~1.9) for the
clean rerun; an earlier run under load-average 80-100 gave identical steady
throughput (steps are GPU-bound; contention only inflated compile).

| Config | Steady s/step | ex/s | tok/s (padded) | Notes |
|---|---|---|---|---|
| bs64, n=4096, 1 ep (loaded) | 1.020 | 63 | 16,384 | first step at 296 s |
| bs64, n=4096, 2 ep (idle) | 1.016 | 63.0 | 16,123 | first step at 201 s (compile, excluded) |
| bs128, n=4096 | 1.977 | 65 | 16,384-equiv | flat vs bs64 |
| bs256 | — | — | — | OOM: tried to allocate 22.84 GiB in jit_train_step |

Extrapolation (steady only): 4,096 ex x 1 epoch ≈ 65 s; 10K ex x 3 epochs ≈ 8 min.
GPU 100%, ~345 W during steps. JAX preallocates most VRAM by default — an
~22 GB nvidia-smi footprint at bs64 is mostly reservation, not need, but the
bs256 OOM is real activation memory (see §6).

Operational notes: every new (batch, seq-len) shape recompiles from scratch
(~200-300 s; JAX_COMPILATION_CACHE_DIR did not avoid cross-process recompiles).
Keep shapes fixed; train multiple epochs per invocation; shrink seq len via
terse schemas.

---

## 6. Diagnosis: why only 16K tok/s? (/tmp/bottest/matmul_bench.py + source inspection)

Effective compute: 6 x 121M x 16,384 tok ≈ 11.9 TFLOP/step / 1.016 s ≈ 11.7 TFLOPS.
Reference ceilings on this 3090 (8192-cubed GEMM, median of 10 via JAX):
fp32 highest 20.6 TFLOPS, TF32 high 51.6 TFLOPS.

| # | Suspect | Verdict |
|---|---|---|
| 1 | No TF32 (code sets no matmul_precision; JAX default = true fp32) | Real but irrelevant: rerun with JAX_DEFAULT_MATMUL_PRECISION=high gives 1.038 s/step (vs 1.016). GEMMs are not the bottleneck. |
| 2 | Manual materialized attention (q@kT, softmax, @v; no fused SDPA; architecture.py lines 231-238) | Primary. Attn matrix at bs64 = 201 MB fp32/layer retained for backward x20 layers; explains bs256 OOM. |
| 3 | No rematerialization; unrolled 20-layer graph (Metal-port design) | Primary. Huge retained activations; 200 s compile is the tell. |
| 4 | Fake-quant STE every step (quantize.py: groupwise amax/scale/round/clamp/dequant over all weights and Q/K/V activations, group 128) | Primary. Multiple full passes over weights+activations per forward, purely to simulate export numerics. |
| 5 | Many small ops at 16K tok/step: RMSNorms, Hadamard einsums, MHC lane mixing, engram gathers/scatters over 70M table, rotary, gates | Contributing: elementwise/launch-bound at tiny token counts; batch-invariant ex/s (64 to 128 flat) confirms non-GEMM bound. |
| 6 | fp32 logits (16,384 x 8,192) + fp32 everywhere | Contributing. |

Conclusion: the trainer is correctness/portability-first (identical numerics on
CPU/CUDA/Metal, matching the shipped binary quantization exactly), designed for
laptop LoRA-tuning, never throughput-optimized. Cactus guide quotes M5 Max
0.71 s/step vs CPU 2.90 s same shape — same order of magnitude; this is how it
performs everywhere. A conventional bf16 + flash-attention trainer would
plausibly run this model at 150-300K tok/s (estimate, unbuilt).

---

## 7. Search for a faster implementation (2026-12-13)

Method: parallel-cli advanced+basic searches ("Needle 3 fine-tuning slow",
"PyTorch port", "github fork faster training") + GitHub API repo search
(needle3 / cactus+needle). No faster trainer exists. What exists:

| Repo | What it is | Training? |
|---|---|---|
| ahmadsalahudin/needle3-cuda (Apache-2.0, Sep 2026) | Full PyTorch/CUDA inference runtime: tokenizer, 20-layer model (SDPA), grammar decode, repair/gating, embed. CUDA-graph fast decode with NVRTC fused kernels (RTX 2060 laptop: 3.1 ms/step-driven at 128 convs; eager torch was 318 ms/token). Reads stock .cact. Token-exact fixtures vs reference. | Not provided — but model is differentiable (§8) |
| HiQS-Labs/Needle-fork | Only fork exercising training/export pipeline; uses stock JAX on M1 Max CPU. MLX port exists only as a planned issue; no spike branch found. | Stock |
| Geekgineer/needle-rs, awdemos/needle-rs, ddrscott/needle-rs, Lixquid/go-needle3, shasankp000/needle3-java, awdemos/needle3-asm, etc. | Rust/WASM (600 KB), Go, Java, AArch64 asm inference engines, token-exact/bit-identical claims | Inference only |

Why nothing faster: model launched 2026-09-17; community energy is "run this tiny
thing everywhere," not training optimization.

---

## 8. Training on needle3-cuda — attempted, works (/tmp/bottest/train_cuda_smoke.py, train_cuda_opt.py)

Clone: /tmp/needle3-cuda (depth-1). Two environment facts: the existing venv
torch is CPU-only (2.15.0+cpu), so created /tmp/cudavenv (uv, python 3.13,
torch 2.11.0+cu128 + numpy). GPU: RTX 3090.

Required patch (the only code change): the model's full-sequence forward(), step(),
and heads helpers are decorated @torch.inference_mode() (4 sites in model.py).
Removing those decorator lines is sufficient for autograd to flow — weights are
plain leaf tensors stored in dicts (self.layers[i]["w_qkv"] etc.), and forward()
is a no-cache full-sequence forward over right-padded batches matching the JAX
reference (causal mask, sliding-window banding, want_logits="all").

Smoke protocol: NeedleModel(quant=False, kv_quant=False, q_quant=False,
mlp_quant=False, dtype=bfloat16); trainable = all layers w_qkv/w_gate/out_proj
plus tied head (full-rank direct weights, not LoRA — simpler in this dict-based
model, and stronger); AdamW lr 1e-4; CE loss on answer tokens only (prompt
masked to -100); prompts rendered with the repo own prompt.render() +
CactTokenizer; answer wire format is think-block, then tool_call JSON array,
then im_end (from generate.py). TF32 enabled in opt runs (allow_tf32=True,
which the engine deliberately disables for parity).

### Results (steady-state tok/s, padded, seq approx 256, compile excluded)

| Config | tok/s | s/step | Peak mem | Notes |
|---|---|---|---|---|
| Eager bs4 | 9.8K | 0.312 | — | loss 0.785 to 0.762 over 10 steps |
| Eager bs8 | 10.7K | 0.579 | — | slower than JAX; bs16 OOM (17.7 GB in forward) |
| torch.compile bs8 | 27.0K | 0.075 | 2.6 GB | first step 123 s |
| torch.compile bs32 | 31.1K | 0.264 | 8.9 GB | first step 160 s |
| torch.compile bs64 | 32.2K | 0.511 | 17.3 GB | ~2x JAX; saturates bs32 to 64 |

Loss decreased steadily in every run (repeated-batch smoke, not a real training
validation — no held-out accuracy measured through the official engine yet).

### Why the ceiling is ~32K, not more

- fp32 islands: 18 hard .float() casts in model.py (norms xf = x.float(),
  Hadamard rotation, RoPE, attention output/gate, logits). Naively casting all
  weights to bf16 breaks immediately (mat1 float vs BFloat16 mismatch at the
  phi einsum). A proper bf16 rewrite of those helpers is real numerics-sensitive
  surgery — untested, could plausibly reach well beyond 32K (estimate).
- No gradient checkpointing in the port (bs64 already 17.3 GB); throughput
  saturates at bs32 anyway, so checkpointing buys memory, not speed.
- torch.compile costs ~2 min per batch shape (same fixed-shape tax as JAX).

### Missing piece: export

needle3-cuda is read-only for .cact (read_cact/unpack_named only; no writer).
To ship a model trained this way:

1. Split trained fused w_qkv back into q/k/v_proj (keep gate/out/head as-is).
2. Write a safetensors checkpoint using the JAX checkpoint exact tensor names
   (mapping from unpack_named W names needs verifying against cactus build.py).
3. cactus build on that checkpoint produces .cact (official tool handles CQ2
   quantization; note training was unquantized, so STE-mismatch accuracy loss
   vs the official W4 path must be validated after export).

Also unbuilt: LoRA wiring (optional — full-weight training of projections
worked), checkpointing, a proper multi-epoch training run with held-out eval.

---

## 9. Practical guidance

- Use Needle 3 as an on-device intent-to-action parser; pair with a dialogue LLM
  for words. Validate enums/ranges engine-side; fresh agent per query; telemetry off.
- Fine-tune locally with official cactus finetune when correctness/export fidelity
  matter (confidence head dropped; 4-bit export). Budget ~65 s/epoch per 4K
  examples at seq256; keep batch/seq shapes fixed (compile tax); terse schemas.
- Data quality over quantity: ~1/8 no-call examples + adversarial distractors /
  invalid-enum / declarative cases, or those failure modes survive tuning (§3, §4).
- 2x faster path: needle3-cuda + torch.compile (patch = strip 4 inference_mode
  decorators) once the safetensors export step is built+validated.
- Expect every "fast" claim about this model to be inference-only until proven otherwise.

## 10. Sources and artefacts

- HF: Cactus-Compute/needle3, qvac/BotPsy-0.8B (+GGUFs)
- Docs: cactuscompute.com/blog/finetuning-needle (local vs platform table),
  needle3 eval page; ReviewRamble Needle 3 review (70.8M engram teardown, benchmarks)
- Code: cactus-compute/cactus (JAX trainer: model/finetune.py, model/quantize.py,
  model/architecture.py); ahmadsalahudin/needle3-cuda; HiQS-Labs/Needle-fork
- Local: /tmp/bottest/ (needle_test2/needle_battery, bench1/bench2, matmul_bench,
  train_cuda_smoke/opt, gen_big datasets), /tmp/needle3-cuda (patched clone),
  /tmp/cudavenv, /tmp/gpts3venv, search JSON in /tmp/par4/

---

## 11. RL: GRPO on the PyTorch port (2026-12-13, later same day)

Official Cactus path has **no RL at all** (no GRPO/DPO/PPO/reward code in the
cactus-compute package; platform fine-tune is SFT). No Needle-specific RL exists
online either. So GRPO was implemented on needle3-cuda following TRL's
implementation exactly (trl/trainer/grpo_trainer.py compute_loss +
grpo_config.py defaults; fetched from GitHub main).

### GRPO math used (TRL loss_type="grpo")

- Advantages, group-scaled (TRL scale_rewards="group"):
  A_i = (r_i - mean_g) / (std_g + 1e-4), groups of G=16 sampled completions/prompt.
- Importance ratio per token: coef_1 = exp(lp - lp_old), **not detached**
  (gradient flows through coef_1; clipping via coef_2 = clamp(coef_1, 1-0.2, 1+0.2)).
- Per-token loss: -min(coef_1*A, coef_2*A) + beta * KL_k3, with Schulman k3 estimator
  KL = exp(ref_lp - lp) - (ref_lp - lp) - 1.
- Aggregation (loss_type="grpo"): per-sequence token-mean, then batch mean.
  (Note: current TRL *default* loss_type is "dapo", token-mean over the global
  batch; "grpo" is the classic DeepSeekMath form. Either is defensible; we used grpo.)
- Hyperparameters: temperature 1.0 (TRL default; also makes rollout old-logprobs
  exact), epsilon 0.2, beta 0.001 (DeepSeek-R1 value cited in TRL docs; TRL code
  default is 0.0), mu (num_iterations) = 2 (TRL default 1; 2 makes clipping engage),
  AdamW, grad clip 1.0. Reference logprobs computed per iteration by swapping a
  frozen snapshot of the trainable tensors in/out (dict-based model, no second copy).

### Evolutionary fine-tuning (ES) attempt

SOTA reference found first: **Evolution Strategies at Scale** (Qiu et al., ICML 2026,
arXiv:2509.24372; code github.com/VsonicV/es-at-scale): vanilla ES — eps~N(0,I),
R(theta+sigma*eps), z-score rewards, theta += alpha*(1/N)*sum Rhat*eps; fixed
hypers N=30, sigma=0.001, alpha=5e-4; deliberately NO Adam/rank-shaping/mirroring/
weight-decay. ES matched/beat GRPO on Countdown/math/conciseness across model sizes
but with hundreds of iterations and ~30 parallel workers each rolling out sampled
completions over large prompt batches. Follow-ups: DART-ES (arXiv:2610.06993,
difficulty-aware reweighting), ES-vs-GRPO geometry comparison (arXiv:2604.01499,
ES updates are much larger and differently directed), "dimension is free, horizon
is not" (arXiv:2611.29795), Reward-Aware Population Scaling (OpenReview QCApKBAFo7:
small-population failure in binary-reward ES).

Attempted on needle3-cuda, same prompts/eval as GRPO (base 3/16). Three variants,
all flat on held-out greedy exact (3/16):

1. Greedy-reward fitness, absolute sigma=0.001 then 0.01 (Qiu values): **zero
   signal** — all population fitnesses identical, update = 0. Root cause found by
   probe: this port's dequantized weights are huge (w_qkv std 0.63, head std 24.9),
   so absolute sigma 0.01 is a 0.04-1.6% nudge that flips no argmax. Qiu sigma is
   ~5% of conventional LLM weight std (~0.02).
2. Per-tensor relative perturbations (sigma = 5% of tensor std) + sampled-rollout
   fitness (temp 1.0, Qiu-style; common seeds across population): fitness variance
   existed (std 0.013-0.047) but was **sampling-noise-dominated**; antithetic pairs
   + alpha_rel 0.12 (2.8%/gen updates) still 3/16 at gen 2-6. ES gradient SNR with
   N=32 in 42M dims at ~70 s/generation (sequential eager generation) is far below
   Qiu's regime (30 parallel workers, hundreds of problems/iteration, 100s of iters).
3. Smooth deterministic surrogate fitness (teacher-forced gold-completion logprob,
   forward-only 0.5 s/eval, N=48 antithetic, sigma_rel 3%, alpha_rel 3%): ES learns
   the surrogate steadily (mean logprob -1.959 -> -1.734 over 25 gens, +0.009/gen,
   zero sampling noise) but held-out greedy exact stayed 3/16 at every eval —
   zeroth-order SFT-rate progress does not flip held-out argmaxes in this budget,
   vs GRPO reaching 9/16 in 40 iterations (~7 s each).

Conclusion: ES is not a free lunch at single-GPU sequential-eval scale. It needs
either (a) Qiu-scale parallelism (population evaluated concurrently, many problems
per fitness, hundreds of generations), or (b) a smooth fitness (logprob/reward-model)
with ~100x more generations. The weight-scale discovery (head std ~25 in this port)
also matters for any future perturbation/quantization work. Script: sources/evo_es.py

---

## 12. Can GRPO train maze navigation on Needle3? (tested 2026-12-13)

Same validated TRL-GRPO loop as section 11, maze task with simulator reward
(ASCII grid in prompt, path/next-move out via move tool). Three formulations:

1. **Full path, pure GRPO cold start (7x7): fails at exploration.** Base model
   copies maze characters into the path field ("####..."), reward ~0.003,
   advantages = pure noise. GRPO cannot bootstrap format + task simultaneously.
2. **Full path, SFT warmup then GRPO (5x5, fresh mazes every epoch/iter):**
   SFT fits train mazes (loss 0.59/tok) but held-out greedy reached 0/16
   (memorization is not algorithm; free-running divergence). GRPO sampled-reached
   crawled 0% -> 2-3% over 18 iters, greedy held-out stayed 0/16.
3. **Next-move decomposition (7x7, SFT then GRPO, fresh positions incl.
   off-path recovery):** SFT step-accuracy 5/16 held-out (~chance 4/16; the
   printed loss/token ~0.09 was misleading — 13 of 14 completion tokens are
   JSON boilerplate, only the move letter carries information). GRPO sampled
   accuracy 27% -> 34% over 13 iters, greedy step-acc fell to 2/16,
   batched greedy rollout navigation 0/16 throughout.

Verdict: GRPO mechanics are fine (identical code: 3/16 -> 9/16 on tool calls,
KL/clip/reward all behave), but maze *solving* needs internal search (BFS) in a
single forward pass with no chain-of-thought, from a 121M tool-call specialist.
Data scale here (thousands of mazes) is orders of magnitude below what learning
the algorithm from scratch takes. What would plausibly work: (a) CoT scratchpad
(step-by-step coordinates, revisits allowed — the standard trick that makes
mazes learnable for transformers), (b) multi-turn sequential GRPO (environment
steps the model, episode-level reward — proper RL framing, local policy +
recovery learning), (c) curriculum 3x3 -> 9x9 with 100x fresh generated data
(the generator is free/infinite), (d) a larger model. Maze remains an ideal
GRPO *benchmark* in principle: infinite verifiable tasks, dense shaped reward,
no reward model needed. Scripts: sources/rl_maze2.py (full-path SFT+GRPO),
sources/rl_maze4.py (next-move).

## 13. Maze navigation SOLVED (2026-12-13, addendum to section 12)

Outcome after 5 more iterations: Needle3 reliably navigates held-out perfect
mazes end-to-end. Final recipe (rl_maze10.py): perfect mazes (recursive
backtracker, 4x4 cells train), wall-following (right-hand rule) policy,
egocentric sensor observation only (Right/Ahead/Left/Behind cell chars, G/S
normalized to .), relative actions (tool path = right/forward/left/back;
environment converts via heading state), SFT on fresh RH traces + uniform
synthetic coverage of all 15 sensor patterns (lr 5e-4, 40 epochs), then GRPO
(validation loop, reward = RH-correct) which saturated immediately.

Results (held-out seeds): SFT stage step-acc 32/32, greedy rollout reached
16/16 (avg 31 steps) on 4x4-cell mazes; after GRPO identical 16/16; on
never-trained 6x6-cell mazes rollout reached 16/16 (avg 76 steps).
GRPO sampled-correct was 98-100% from iter 1 (KL ~0): at the solution GRPO
had nothing left to optimize; its earlier weak-policy runs did lift rollout
2/16 -> 5/16 (maze8). Pure cold-start GRPO still fails (section 12).

What made it learn (each was a measured blocker):
- Tokenization: compact ASCII grids merge cells (.. ....) into chunk tokens;
  space-separated or sensor-line cells are 1 token each.
- Global-search formulations (full path, distance-gradient next move) need
  internal BFS in one forward pass: flat (0/16) at this scale/data.
- Local rule (wall following) + closed loop: self-correcting, transfers
  across maze sizes because the observation is size-invariant.
- Absolute U/D/L/R actions failed via a heading-copy shortcut (model copies
  the facing letter into the path slot; deterministic 100% failures on
  specific heading x pattern combos). Relative-word actions remove it.
- Coverage: trajectory data rarely visits dead-end (only-behind-free) and
  goal-adjacent (G flag) states, which failed 100%; uniform synthetic
  patterns fixed the tail. lr 5e-4 (vs 2e-4) also mattered with the huge
  pretrained head scale (head std ~25).

Limits: perfect (tree) mazes only — right-hand rule can loop forever around
wall islands in loopy random-wall mazes; observation is environment-provided
egocentric sensors (standard for RL agents, but the model does the policy,
not the sensing); GRPO's role at the solution was nil (SFT reached ceiling),
earlier GRPO evidence: tool task 3/16 -> 9/16 (sec 11), maze8 rollout 2 -> 5.
Scripts: sources/rl_maze10.py (solved recipe), sources/rl_maze8.py (absolute
actions, 5/16), sources/rl_maze9.py (combo coverage, absolute).

## 14. Huge loopy mazes (up to 1000x1000) SOLVED (2026-12-13)

Requirement added: mazes up to 1000x1000 that are NOT perfect. Wall following
fails there (loops around wall islands can orbit forever; the tree guarantee
is void), so the policy class changed to depth-first search with robot
sensors, all relative and 1 token per value (semicolon format):

- Neighbour cells (right/ahead/left/behind): # wall, . free unvisited,
  o free visited, * DFS-tree parent (trail back), G goal.
- Goal bearing: signs of the forward/right components to the goal
  (e.g. "ahead and right"), computed from odometry.
- Relative actions as in sec 13. Rule tiers: G first; else unvisited
  goal-aligned neighbours in fixed order right>forward>left>back; else any
  unvisited; else parent *. This is textbook DFS on the grid graph:
  guaranteed to reach the goal in ANY connected maze, perfect or loopy.
  Visited+parent sensors make wrong branch choices non-fatal (the walk still
  explores systematically); only wall bumps are fatal, and none occurred.

Training (rl_maze11.py, SFT only): synthetic local contexts uniform over the
factorized state space (parent/goal placement, wall/free/visited weights,
all bearing sign combos, special-case oversampling) mixed with fresh loopy
trajectories (random-wall grids and cell mazes with 0-25% loop walls,
oracle walks with 12% random branch perturbations). lr 6e-4, checkpoint at
epoch 30 used. Held-out synthetic contexts: 1024/1024 correct, 0 wall
choices, 0 visited-choice errors.

Results (one-forward-pass decisions, ~7.5 ms/step):
- Moderate mixed suite (random-wall 31/51, cell mazes 20/40 with loops,
  16 instances): 15/16 reached; the remaining instance was proven
  disconnected by BFS (generator forced the goal cell free without
  connecting it), so all solvable instances were reached.
- Random-wall 1000x1000 grid, wall p=0.22 (seed 123): reached 3122 steps.
- Random-wall 1000x1000 grid, wall p=0.30 (seed 123): reached 7760 steps.
- Cell maze 1000x1000 cells (2001x2001 grid), 10% loop walls (seed 99):
  reached 25660 steps, 177 s, 0 bumps.
- Cell maze 500x500 cells (1001x1001 grid), 10% loop walls (seed 99):
  reached 80084 steps, 0 bumps, 43k cells visited.
Step counts on all three huge instances exactly match the oracle DFS
simulation (model never deviated from the rule there).

Honest limits: visited marks, parent trail marker and goal bearing are
environment sensors (odometry + breadcrumbs + compass); the learned policy
executes the search rule on them — with an 8192-token context no pixel map
of a 1000x1000 maze is possible, so some external state is unavoidable.
Worst-case step count is O(edges) (~2M steps at 1000x1000 = hours); measured
random instances needed 3k-80k steps. No GRPO stage was needed (SFT reached
the ceiling). Scripts: sources/rl_maze11.py, sources/eval_huge.py,
sources/oracle_huge.py.
(current smooth-fitness version; earlier variants in /tmp/bottest git-less history).

### Setup

- Prompts: programmatic hard cases (distractor entities, negation, enum plurals,
  dual calls, coordinate teleport) over 4 tools; 32 train / 16 held-out eval with
  disjoint item vocabularies. Base model greedy exact on held-out: 3/16.
- Rollouts: G=16 samples/prompt at temp 1.0 via cache step(), forced prefix
  think/tool_call tokens as context (completion = sampled tokens only).
- Reward (verifiable): exact JSON match = 1.0; else 0.15 parse bonus + partial
  credit for matched calls (0.5/n) and same-name arg overlap (0.3/n), capped 0.9.
  Shaping mattered: exact-only reward is ~0 for distractor cases (pass@8 = 0).
- Trainable: all layers w_qkv/w_gate/out_proj + tied head (same set as §8).
- Script: sources/rl_grpo.py (args: lr, iters). ~7 s/iter (128 rollouts + 2 epochs),
  plus ~2 min compile once.

### Results

| Run | LR | Held-out greedy exact (n=16) | Notes |
|---|---|---|---|
| base | — | 3/16 | |
| GRPO 25 iters | 5e-6 | 3/16 (flat) | KL ~0.0000: policy barely moves |
| GRPO 40 iters | 5e-5 | 3/16 (flat to iter25) | KL ~0.0003-5: still too weak |
| GRPO 40 iters, fixed prompt blocks | 2e-4 | **9/16** | see progression below |

Progression (run 3): base 3/16, it5 3/16, it10 6/16, it15 7/16, it20 7/16,
it25-35 7/16, it40 **9/16**. Train-block reward climbed within each fixed block
(e.g. block 1: 0.31 to 0.45, sampled-exact 9% to 22%); KL grew to ~0.02-0.09
nats/token (clip fraction stayed ~0.001-0.005: with mu=2 and these LRs the ratio
rarely leaves [0.8, 1.2] — clipping is implemented but was mostly inactive).
Lesson: at this scale LR 5e-6/5e-5 through Adam moves 121M weights negligibly in
tens of steps; 2e-4 was needed. Random-prompt-per-iter batches also washed out the
signal — fixed prompt blocks (same 8 prompts x 10 iters) made reward comparable
across iterations and concentrated the updates.

Caveats: single run, eval n=16 (9/16 vs 3/16 is suggestive, not tight);
forced tool_call prefix (format partly given); shaped reward (not pure exact);
trained weights saved to /tmp/bottest/rl_trained.pt (ephemeral) but **export to
.cact still unbuilt** (§8), so RL'd weights cannot ship yet. SFT on gold answers
for the same prompts would likely learn faster — GRPO here is the honest-RL
demonstration (reward-only signal, no gold completions in the loss).

## 15. Reward-only navigation: does it emerge without a gold policy?

Question (from reviewer pushback on section 14): the huge-maze result
distilled one specific DFS policy. In a real game, situations are
unpredictable and a fixed hand-designed policy cannot be expected to cover
them. So: can navigation behavior emerge from environment reward alone,
in procedurally randomized mazes, with no gold actions anywhere?

Setup (sources/rl_game1.py): random-wall grids, randomized mechanics per
episode (key+locked door, portal pair, hazards that reset to start,
visited-cell marks o, goal-bearing signs), egocentric relative actions
(right/forward/left/back). No DFS parent trail. Reward is computed only
from environment outcomes: BFS-potential progress (+/-0.3 per step of
true distance-to-goal change; BFS distance is environment state, used for
shaping), key pickup +0.6, portal +0.15, hazard fall -1.0, wall bump
-0.05, goal +2.0. Stage A grounds output format only: SFT where the
completion word is a uniformly random action regardless of correctness
(loss 0.61 to 0.085). No correct-move label is ever used in any variant.

Variants tried (all TRL-style group advantages, KL to stage-A reference):

1. One-step counterfactual GRPO (rl_game1.py): 48-72 visited states per
   iter, G=16 counterfactual actions per state cloned through the env,
   group-normalized advantages. LR swept 1e-4 / 3e-4 / 5e-4, beta
   0.01 / 0.002, about 21 cumulative iterations. Mean sampled reward
   drifted -0.06 to about -0.02 (noisy). At LR 5e-4 KL reached ~2 nats
   while reward fell back to random level (thrashing). Held-out greedy
   eval 0/48 at every checkpoint (plain/key/portal/hazard 21x21, mixed
   25x25, plain13; random-policy baseline also ~0-1 per suite).
2. Trajectory GRPO (sources/rl_game2.py): episode return = sum of shaped
   rewards over the sampled rollout (cap 220 steps), per-episode
   group-normalized advantage applied to every step of that episode;
   sizes 9-15, 15 iterations at LR 3e-4. Training return mean improved
   noisily (-5.8 to roughly -1..-3). Greedy eval still 0/48. Diagnostic
   rollouts on the final checkpoint (sources/diag_game2.py): success
   0/16 greedy AND sampled on plain11, plain13, plain21, key13, portal13,
   hazard13. Only blip: sampled key13 grabbed 3 keys in total, 0 goals.
3. Tiny-maze curriculum (sources/rl_game3.py): 5x5-9x9 plain-heavy for
   the first 40 iterations (key/portal prob 0.15, hazards rare), cap 140
   steps, 18 iterations. Training rollouts reached goals sporadically on
   tiny mazes (luck-level rates, no upward trend). Diagnostic on final
   checkpoint: plain5 greedy 0/16, sampled 2/16; plain7 0/16 both modes.
   A random walk on 5x5 does better than this policy.

Stability findings along the way: (a) with MU=2 the second epoch explodes
(the min(ratio*A, clip*A) branch passes unclipped gradient for negative
advantages when the ratio jumps; here one Adam step moves bf16 logits by
~1 nat because candidate logits are large-magnitude). MU=1 with old
logprobs taken from the same forward pass (ratio exactly 1) plus a
NaN-guard weight restore is stable. (b) The k3 KL estimator needs its
log-ratio clamped to +/-3 or its gradient explodes on tokens improbable
under the current policy but probable under the reference. (c) The
compiled training-mode forward produced NaN logits after the first
optimizer step when interleaved with weight-swap (copy_) calls and
no-grad compiled calls; using the eager forward for GRPO microsteps
eliminated it. Rollout/eval forwards stayed compiled without issue.

Conclusion: at this scale and budget (about 25 reward-only iterations,
at most ~50k sampled transitions, 121M model), navigation does NOT emerge
from reward alone in this MDP - not greedy, not sampled, not at 5x5, not
with a tiny-maze curriculum. Training-return wiggles did not correspond
to held-out competence. Contrast section 14: dense gold-action
supervision reached oracle-exact behavior on 1000x1000 mazes. Format
capacity was never the bottleneck (stage A grounded it immediately);
the bottleneck is credit-assignment density over 100+ step episodes from
scalar returns. Plausible next levers, still with no gold actions:
self-distillation on the model's own successful trajectories
(reward-weighted regression / rejection fine-tuning), orders of
magnitude more rollouts, or per-step counterfactuals at much larger
state batch on tiny mazes only. This is a negative result at this
budget, not a proof that reward-only emergence is impossible. Scripts:
sources/rl_game1.py, sources/rl_game2.py, sources/rl_game3.py,
sources/diag_game2.py.

## 16. Reward-only learning that works: counterfactual reward distillation (game9)

Motivation: section 15 was a clean negative result for reward-only GRPO.
The follow-up instruction was to keep exploring until something works.
This section records four more failed variants and the fifth one that
works. Environment, prompt (legend + goal-bearing signs), relative
actions, mechanics (key+door, paired portals, hazards, visited marks)
and held-out suites are unchanged from section 15. One reward fix,
introduced in game5 and kept everywhere after: bump penalty -0.05 to
-0.4 and step penalty to -0.02. The original bump value was a perverse
incentive: bumping (-0.05) beat backtracking (-0.02-0.3 progress loss).

Failed variants, in order:

- game4, ReST self-distillation: sample 96 episodes, keep top-48 by
  return, SFT on own actions. Successful random-walk trajectories give
  contradictory labels per context (SFT loss ~1.03/char, near uniform).
  A context-majority filter fits (CE ~0.11) but collapses: greedy stays
  0/16 and sampled success falls 77/96 to 5/96 in one round. Majority
  of random successes is a degenerate looping policy.
- game5, counterfactual bandit GRPO with the corrected reward: sampled
  return rises for 3 iters then decays, greedy 0/16. Full diagnosis
  (diag_game5/5b/5c/6): no bug exists. On the trial ctx (right/forward
  free, left/back walls) stageA already puts 0.596 on back; training
  amplifies it to 0.986 although true counterfactual rewards there are
  right +0.28, forward +0.28, left/back -0.42. Eager and compiled
  forward agree; a single-step gradient test on that ctx moves probs
  correctly; and the exact stage-B loop improves mean expected reward
  on 96 validation states (-0.098 to -0.078) while that ctx anti-learns
  (0.596 to 0.970 on back). Conclusion: per-context interference plus
  instability at lr 3e-4 and sampled-advantage noise. Updates are
  correct on average and useless per-context.
- game7, exact-enumeration advantages (all 4 actions scored per state):
  gradients too coherent; KL runs away 0.0006 to 2.51 by iter 10,
  greedy 0/16.
- game8, RAFT best-of-K: shortest successful rollout per maze, drop
  context-conflicting samples. Only 33/447 samples are context-
  consistent. Shortest-path labels genuinely conflict per context:
  sensors plus bearing do not determine the BFS-optimal action
  (Markov ambiguity), so imitation targets are inconsistent by
  construction.

What works: game9, counterfactual reward distillation. Each round:
collect a pool of states (sampled-policy, greedy and random rollouts,
deduped per env by position+heading+has_key, cap 800); for every state
compute the exact reward of all 4 actions by cloning the env and
stepping each action through the true reward function (clip to
[-1,1]); soft target q proportional to exp(r/TEMP), TEMP 0.3 then 0.15;
fit by cross-entropy on the 4 candidate logits (ordinary supervised
distillation, AdamW lr 3e-4, grad clip 1.0, NaN snapshot rollback).
No gold actions, no BFS-path labels anywhere; BFS distance appears
only inside the reward shaping, exactly as in every GRPO variant.
The difference-maker is consumption of the reward: dense per-state
supervised regression to counterfactual rewards instead of
high-variance policy gradients through sampled actions.

Ladder results (greedy gate 11/16 at current size to advance):
plain 5x5 first nonzero greedy competence in the whole reward-only
line (8/16 round 1), 7x7 at round 4, 9x9 at round 7; then TEMP 0.15
resume: 11x11 round 3 (15/16), 13x13 plain round 7 (12/16). Key-door
stage plateaued at 2/16 for 5 rounds (keys grabbed, goals unfinished),
so the ladder was jumped manually to the combined key+portal+hazards
stage. Held-out suite totals (48 eps: plain/key/portal/hazard 21x21,
mixed 25x25, plain13) climbed 6/48 to 12/48 to 16/48, peaking at
36/48: plain 6/8, key 4/8, portal 8/8, hazard 7/8 with 0 falls,
mixed 4/8, plain13 7/8. Continuing single-config training past the
peak degraded suites to 20/48 (forgetting: key 4/8 to 0/8, mixed 4/8
to 0/8) — the peak checkpoint was overwritten, an honest operational
loss. One recovery attempt (game9d, rotating two configs per round
from the degraded weights) collapsed suites 20/48 to 8/48 in 3 rounds
at 21x21/25x25 sizes; stopped and restored the preserved weights.

Final verification on the preserved weights (diag_game9, 32 fresh
seeds per suite, greedy): plain5 30/32, plain9 27/32, plain13 26/32,
plain21 14/32, key13 3/32, portal13 23/32, hazard13 25/32 with 0 falls,
mixed25 3/32; greedy total 151/256. Sampled decoding: plain13 30/32,
plain21 30/32 (sampling escapes greedy loops that trap the argmax
policy at 21x21). Baselines: random ~3/48 suites; every GRPO variant
(section 15 plus game5/game7 here) 0/16 greedy everywhere. Weaknesses,
stated plainly: key-door sequencing is the least reliable mechanic
(3/32 key13, 3/32 mixed25 in this diag, though 4/8 on both suites at
the overwritten peak), and greedy looping at 21x21. Scripts:
sources/rl_game5.py, sources/rl_game7.py, sources/rl_game8.py,
sources/rl_game9.py, sources/rl_game9b.py, sources/rl_game9d.py,
sources/diag_game5.py, sources/diag_game5b.py, sources/diag_game5c.py,
sources/diag_game6.py, sources/diag_game9.py, sources/patch_game5.py,
sources/patch_game7.py, sources/game4_stageB.txt, sources/game8_stageB.txt,
sources/game9_stageB.txt, sources/game9d_stageB.txt. Weights:
rl_game9_last.pt (= rl_game9_rnd20.pt, md5 4126d6a4b6937a8b0c845396b2757eca),
stage checkpoints rl_game9_stage1..5.pt in /tmp/bottest.

## 17. Generality test: a novel switch-gate mechanic taught by reward only (game10)

Question posed after section 16: do we now have an algorithm to teach
complex behaviours without gold data? Test: invent a mechanic that
appears nowhere in prior training and teach it by the same recipe,
starting from weights that have only ever trained plain navigation.

New mechanic: switch and gate. A gate cell T blocks the only route to
the goal; a switch cell S elsewhere (reachable without the gate) opens
all gates permanently when stepped on. Sensors T (closed gate) and S
(unpressed switch); prompt gains a Switch yes/no line; reward +0.6 for
pressing, -0.4 for bumping a closed gate; the shaping distance graph
state becomes (position, has_key, switch_on). Env generation guarantees
solvability (200/200 sampled envs verified: gate blocks goal, switch
reachable, press then pass works, clones independent).

Protocol: start from rl_game9_stage5.pt (plain-only graduate; key,
portal, hazard and switch all novel to it), reward distillation only
(TEMP 0.15), ladder plain13 then switch13 then combinations, suites
extended to 64 eps with switch and switchmix suites, and best-checkpoint
saving by suite total (the section-16 peak-loss lesson).

Results. Plain13 refresh under the new prompt: 11/16 in round 1.
Switch stage round 1 (13x13): greedy 6/16 goals, 7 switch presses —
the detour-to-switch behaviour appears immediately from reward alone.
Suites 15/64 to 22/64 by round 3 (best checkpoint preserved). Then the
stability ceiling, three times: continued switch-only rounds degraded
suites 22 to 10 (interference); a jump to combined 15x15 full-mechanic
rounds collapsed suites to 0/64 within 3 rounds; a gentler restart
(13x13 switch+key, lr 2e-4, 3 epochs) held 22/64 at round 3 — including
the first switch-suite successes (switch 1/8, switchmix 2/8: full
switch+key+portal+hazard sequences completed at 25x25) — then collapsed
to 0/64 by round 6. Sustained training on hard configs destroys the
competence it creates; best-checkpoint protection is not optional.

Final diag on the preserved best weights (md5
f56a3fc16fbc41bc3ffa7c28207229e9, 32 fresh seeds, greedy unless noted):
plain13 regression 21/32 (prompt shift cost is small); switch13 novel
mechanic 5/32 goals with 9 presses greedy, but 23/32 goals with 27
presses sampled (sampling escapes greedy loops, as in section 16);
switch21 5/32 goals, 11 presses (size transfer at low level);
switch+key13 combined novel 0/32 goals with keys=2 and switches=10
(both detours engaged in some episodes, full two-detour sequence not
yet completed).

Synthesis: yes, with scope conditions. Counterfactual reward
distillation (exact per-action env rewards as soft supervised targets,
no gold actions) teaches a novel sequenced behaviour — detour to a
switch, then through the opened gate — that the starting weights had
never seen, reaching 23/32 sampled completions at 13x13. Requirements:
a clonable simulator or reward scorer for counterfactual actions; a
small enumerable action set per decision; a shaped reward (potential
plus events); format-only grounding; an easy-to-hard curriculum; and
best-checkpoint protection, because past-competence training collapses
suites to zero. Limits: two-detour composition (switch+key) not yet
completed greedily; greedy decoding loops at larger sizes; instability
under sustained hard-config training. This is a recipe for behaviours
with a simulator/verifier and discrete decisions, not a universal
without-gold-data learner. Scripts: sources/patch_game10.py,
sources/rl_game10.py, sources/test_switch.py, sources/diag_game10.py.
Weights: rl_game10_best.pt (md5 above), rl_game10_rnd3best.pt (same
weights) in /tmp/bottest.
