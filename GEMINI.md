# DroidForge — Project Engineering & Colab Architecture Guide

This document is the permanent source of truth for architectural invariants, clean-slate Data Factory contracts, Hugging Face training rules, Gradle verifier constraints, and release gates in `droidforge-llm-project`.

---

## 1. Mission & Clean-Slate Single-Shot Scope

- **Project:** DroidForge (Apache 2.0) — 100% independent Android & Kotlin Coding + Android Studio Multi-File Agent LLM family (`DroidForge-Mini`, `DroidForge`, `DroidForge-Pro`) built from scratch with zero legacy dataset or external checkpoint dependencies.
- **Hugging Face Namespace:** `celebibasar` (`celebibasar/DroidForge-Mini`, `celebibasar/DroidForge`, `celebibasar/DroidForge-Pro`, `-GGUF` repositories, and open-source dataset `celebibasar/DroidForge-Dataset`).
- **Single-Shot Flagship Philosophy:** Rather than iterating through multi-release `v1 -> v2 -> v3` cycles, all quality engineering (official Apache-2.0 Android OSS repo mining, local Apache-2.0 FP8 teacher synthesis defaulting to `Qwen/Qwen3.6-35B-A3B-FP8`, multi-round JAR-Facts compiler repair, real `AndroidStudioAgentSandbox` multi-file `BUILD SUCCESSFUL` filtering, `hygiene_v3` auditing, and single-run `SFT -> DPO -> GRPO`) runs upfront so each tier reaches flagship quality in one clean run.
- **Single-Click Idempotency:** Default studio parameters are `PIPELINE_MODE = "auto_end_to_end"`, `BASE_MODEL = "AUTO_WINNER"`, `PUSH_TO_HUB = True`, `PUSH_DATASET_TO_HUB = True`, `ENABLE_GRPO = True`. Supported `PIPELINE_MODE` values are `"auto_end_to_end"`, `"build_dataset"`, `"benchmark_only"`, and `"publish_only"`. All datasets, frozen benchmarks, caches, and tier artifacts live strictly under `Drive/DroidForge_Studio/`:
  - `Drive/DroidForge_Studio/shared_cache/`: local Gradle JAR `import_map.json`, `jar_facts_index.json`, warm Gradle cache snapshot, Mod B TR→EN cache.
  - `Drive/DroidForge_Studio/benchmarks/droidforge_bench/`: frozen `compile_eval_300.jsonl` (300) and `agent_eval_50.jsonl` (50).
  - `Drive/DroidForge_Studio/datasets/`: resumable compiler-verified gold corpus (`sft_verified.jsonl` 6,000, `agent_verified.jsonl` 2,500, `dpo_verified.jsonl` 1,500).
  - `Drive/DroidForge_Studio/models/<ACTIVE_TIER>/`: `stage_state.json` (keyed by `RUN_FINGERPRINT` including `DATA_HYGIENE_VERSION = "hygiene_v3"`), `winner.json`, `leakage_audit.json`, `data_audit.json`, `candidate_benchmarks/`, and per-model outputs under `.../<ACTIVE_TIER>/<MODEL_SLUG>/` (`final_eval/`, `eval_summary.json`, Model Cards, `exports_gguf/`).

---

## 2. Stack & Dependency Constraints (Hard Rules)

- **Pure Hugging Face Training Stack:** Use `transformers>=5.27`, `peft`, `trl>=1.20`, `accelerate`, `bitsandbytes`, `datasets`, `huggingface_hub`, `scipy`, `sentencepiece`, `protobuf`, `mistral-common>=1.5.0`, `gguf>=0.14.0`, `xgrammar`, `tiktoken`.
- **Forbidden Frameworks / External APIs:**
  - **NEVER** install or import `unsloth`.
  - **NEVER** use DeepSeek models or paid external APIs. Everything executes locally on the 95 GB Colab GPU.
- **Forbidden Loader / Trainer Arguments (Transformers 5.27+ / TRL 1.20+):**
  - **NEVER** pass deprecated `torch_dtype=` to `from_pretrained`; always pass `dtype=` (e.g., `dtype=torch.bfloat16` or `dtype="auto"`).
  - **NEVER** pass `warmup_ratio` (removed/deprecated in Transformers v5). Always compute integer `warmup_steps`.
  - **NEVER** pass `max_prompt_length` to `DPOConfig` / `GRPOConfig` / `SFTConfig`. Always truncate raw `user` prompts and completions deterministically **before** `apply_chat_template`; append the family turn-closing token explicitly when it differs from `tok.eos_token` (e.g., Gemma 4 `<turn|>`), and verify zero duplicate BOS tokens via `run_dpo_tokenization_sanity_check`.
- **Teacher Guardrail & Zero-Offload Local Serving:**
  - Data Factory teacher is selectable from 5 verified 95 GB GPU-safe Apache-2.0 (`gated=False`) models (`ALLOWED_TEACHER_MODELS`), defaulting to **`Qwen/Qwen3.6-35B-A3B-FP8`** (37.5 GB native FP8, 35B MoE / 3B active, ~55 GB KV cache headroom, zero PLE/remote-code dependencies), with dropdown options `Qwen/Qwen3.8-27B-FP8` (30.9 GB dense), `Qwen/Qwen3-Coder-Next-FP8` (80.4 GB 80B MoE), `Qwen/Qwen4-35B-A3B-FP8` (60.2 GB MoE + PLE), and `google/gemma-4-31B-it` (62.5 GB BF16).
  - **NEVER** download oversized raw BF16 teacher checkpoints (`Qwen/Qwen4-35B-A3B` ~114 GB, `Qwen/Qwen3-Coder-Next` ~159 GB) or DeepSeek models. Enforce via `validate_teacher_model`.
  - **NEVER** allow silent `accelerate` CPU/disk/meta offloading (`device_map="auto"` overestimates FP8 MoE BF16 footprints and spills layers to CPU, collapsing throughput to ~0.1 tok/s). Stage -1 runs `vllm serve <TEACHER_MODEL>` locally inside an isolated virtualenv (`/content/vllm_venv`, leaving main HF training packages untouched) with `FACTORY_CONCURRENCY = 8`, family-matched tool/reasoning parsers, `--language-model-only` (for VL teachers), `--enable-prefix-caching`, and conditional `enable_thinking=False`; HF fallback enforces `device_map={"": 0}` on `>= 72 GB` GPUs + `assert_no_cpu_offload`.

---

## 3. Model Family Registry, 3-Tier Training Profiles & Architecture-Aware LoRA Discovery

All 9 registered base candidates are **Apache 2.0, `gated=False`, and natively Vision-Language (`AutoModelForImageTextToText`)**:

| Tier | Candidates | Architecture Families |
|---|---|---|
| `mini` (`DroidForge-Mini`) | `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it` | `qwen3_5`, `gemma4` |
| `base` (`DroidForge`) | `Qwen/Qwen3.5-9B`, `google/gemma-4-12B-it`, `mistralai/Ministral-3-14B-Instruct-2512-BF16` | `qwen3_5`, `gemma4_unified`, `mistral3` |
| `pro` (`DroidForge-Pro`) | `Qwen/Qwen3.8-27B`, `mistralai/Devstral-Small-2-24B-Instruct-2512`, `google/gemma-4-26B-A4B-it`, *(optional MoE)* `Qwen/Qwen3.6-35B-A3B` | `qwen3_5`, `mistral3` (FP8), `gemma4` (MoE), `qwen3_5_moe` (MoE) |

### 3-Tier Training Profiles (`TIER_TRAINING_PROFILES`)
Hyperparameters adapt per tier while separating standard SFT length from extended multi-file agent trajectory length (`SFT_AGENT_MAX_SEQ_LEN`):

| Tier | `sft_lr` | `sft_lora_r / alpha` | `sft_max_seq_len` | `sft_agent_max_seq_len` | `dpo_lr` | `dpo_lora_r / alpha` |
|---|---:|---:|---:|---:|---:|---:|
| `mini` | `2.0e-4` | `64 / 128` | `4096` | `6144` | `6e-6` | `32 / 64` |
| `base` | `1.5e-4` | `64 / 128` | `4096` | `6144` | `5e-6` | `32 / 64` |
| `pro` | `8e-5` | `64 / 128` | `4096` | `5120` | `3e-6` | `32 / 64` |

### Mandatory Architecture Safety Invariants
1. **Multimodal / Auxiliary Component Freezing:**
   - Freeze `requires_grad = False` and exclude from LoRA all modules matching:
     `visual`, `vision_tower`, `audio_tower`, `embed_vision`, `embed_audio`, `multi_modal_projector`, `merger`, `mtp`, `ple`, `per_layer`, `lm_head`, `embed_tokens`, `conv1d`.
   - On `Mistral3ForConditionalGeneration` (`Ministral-3-14B`, `Devstral-Small-2-24B`), `vision_tower` shares leaf names (`q_proj`, `gate_proj`) with `language_model`. Always discover and pass explicit text-only paths scoped strictly inside `language_model`.
   - On Gemma 4 (`gemma4`, `gemma4_unified`), vision layers use `Gemma4ClippableLinear` which crashes PEFT `"all-linear"`. Restrict LoRA strictly to verified `nn.Linear` / 4-bit linear layers under `language_model`.
2. **MoE Router & 3D Fused Expert Safety (`gemma-4-26B-A4B-it`, `Qwen3.6-35B-A3B`):**
   - Freeze and exclude all MoE routers/gates (`router`, `mlp.gate`, `shared_expert_gate`) and 3D packed expert modules (`.experts.`).
   - Target text `self_attn` projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), Qwen hybrid `linear_attn` projections (`in_proj_qkv`, `in_proj_z`, `out_proj`), and shared dense MLP projections (`mlp.{gate,up,down}_proj` or `mlp.shared_expert.{gate,up,down}_proj`).
3. **FP8 & High-Footprint Loading Strategy (`resolve_load_strategy`):**
   - `mistralai/Devstral-Small-2-24B-Instruct-2512` is stored natively in FP8 on HF (`quant_method: "fp8"`). Dequantize FP8 → BF16 on load (~48 GB) for clean BF16 LoRA on 95 GB GPU (do not stack `BitsAndBytesConfig` directly onto an FP8 checkpoint).
   - When `est_bf16_gb > 0.65 * gpu_vram_gb` (e.g., `Qwen/Qwen3.6-35B-A3B` at ~71.9 GB BF16 on 95 GB GPU), automatically train with **NF4 QLoRA** (`bnb_4bit_compute_dtype=bfloat16`, double quant, skipping vision/router/gate/lm_head) and perform final `merge_and_unload()` onto a **clean BF16 base model** to avoid 4-bit merge degradation.
4. **VRAM & Storage Safety Settings (Every Training Run):**
   - Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before importing `torch`.
   - Set `model.config.use_cache = False` (if present) AND `model.config.text_config.use_cache = False` (if `text_config` exists).
   - Call `model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` and `model.enable_input_require_grads()`.
   - Enforce `per_device_train_batch_size=1`, `per_device_eval_batch_size=1`, `eval_accumulation_steps=1`, `prediction_loss_only=True`, `optim="paged_adamw_8bit"`, `bf16=True`.
   - Before DPO, merge SFT LoRA into an intermediate BF16 checkpoint on fast local SSD (`LOCAL_WORK_DIR = "/content/droidforge_work"`, auto-rematerialized from Drive `sft_lora_adapter` on reconnect and cleaned up after `DPO_MERGED_DIR` persists) so `DPOTrainer(ref_model=None)` uses the true SFT policy as its zero-overhead reference.
   - Single-shot GRPO (`ENABLE_GRPO = True`, `compiler_grpo_reward_fn`) combines Room+Hilt+AndroidX-Hilt KSP Gradle compile rewards with a Mod B English compliance multiplier (`1.0` compliant, `0.25` penalty if non-English).

---

## 4. Clean-Slate Data Factory (`Stage -1`), Hygiene (`hygiene_v3`), Mod B & Loss Masking

- **100% Independent Data Factory (`run_droidforge_data_factory`):**
  - Mines real Apache-2.0 multi-file Android architecture patterns from shallow-cloned official repos (`android/nowinandroid`, `android/architecture-samples`, `android/compose-samples`, `android/snippets`).
  - **Benchmark-First Freeze Order:** Generates and locks `DroidForge-Bench` (`300` teacher-solvability-verified Compile tasks + `50` sandbox-verified Multi-File Agent tasks) and initializes `AntiLeakageFilter` (exact SHA-256 + 5-gram Jaccard `>= 0.85`) **before** any training example is synthesized.
  - **Compiler- & Sandbox-Verified Gold Corpus (Built Once, Shared by `mini`/`base`/`pro`, Resumable Per-Row):**
    - `6,000` SFT & Multi-Turn JAR-Facts Repair examples (`sft_verified.jsonl`) — strictly clean Room+Hilt+AndroidX-Hilt KSP compiles, zero deprecations.
    - `2,500` Multi-File Android Studio Agent trajectories (`agent_verified.jsonl`) — executed inside real `AndroidStudioAgentSandbox` workspaces (`2–6` Kotlin files) ending strictly in `BUILD SUCCESSFUL`.
    - `1,500` Compiler-Verified DPO pairs (`dpo_verified.jsonl`) — harvested automatically from real failed/deprecated first attempts vs clean KSP-verified repairs plus contrastive sampling.
  - Supports multi-session pausing via `DATA_FACTORY_SESSION_BUDGET_MIN` and optional open-source publication to `celebibasar/DroidForge-Dataset`.
- **Data Hygiene Audit Gate (`DATA_HYGIENE_VERSION = "hygiene_v3"` → `data_audit.json`):**
  - Runs `audit_and_clean_sft_corpus` and `audit_and_clean_dpo_corpus` prior to training and persists `Drive/DroidForge_Studio/models/<ACTIVE_TIER>/data_audit.json` + `leakage_audit.json`.
  - **Text Hygiene (`_check_text_target_hygiene`):** Drops empty/short (`< 24` chars), refusal boilerplate, unbalanced markdown code fences, placeholder stubs (`TODO(...)`, `// TODO:`, `// ... rest/omitted`), Mod B non-English targets, and dead legacy Android APIs (`kotlinx.android.synthetic`, `kotlin-android-extensions`, `android.support.v4/v7`, `AsyncTask<`, Room/Hilt `kapt(...)`) unless the prompt explicitly requests a migration.
  - **Agent Trajectory Hygiene:** Drops `final == False`, zero-tool-call, unknown-tool, malformed-argument, path-traversal (`/` or `..`), unresolved `BUILD FAILED` endings, dangling tool calls, missing final responses, and non-English final responses; also enforces Mod B, stub-free, and modern-API checks inside `save_file.content` and `edit_file.replacement` arguments. Repeat weight is capped at `<= 4` across all SFT datasets and expanded strictly on the train split (`dedupe_split_and_expand_weights`, never duplicating validation rows).
- **Mod B Alignment:** Translates strictly the first `user` prompt (`primary_prompt`) of ~4.5% of eligible non-Turkish verified English examples into Turkish using the local GPU model while keeping follow-up turns and verified English targets/trajectories unchanged (zero extra compile cost). Caches resumable `orig_hash`-keyed JSONL (including `_skipped` markers and `DATA_HYGIENE_VERSION`) under `Drive/DroidForge_Studio/shared_cache/`.
- **Canonical 6-Tool Normalization & 3-Family Wire/Stop Contracts:**
  - Maps variant tool names/argument aliases onto the 6 canonical tools in `configs/agent_tools.json`, normalizing `tool_calls[].function.arguments` strictly to Python `dict` objects and tool outputs to `role: "tool"` messages. Machine-readable family contracts (`tool_stop_tokens`, Mistral 3 `tool_call_id_regex` & `[CALL_ID]`/`[ARGS]` tags) live in `configs/agent_tools.json` `family_wire_formats`.
  - **Gemma 4 (`tool_stop_tokens = ("<|tool_response>",)`):** Included in `eos_token_id` during tool-enabled generation, stripped from decoded outputs, and written as `PARAMETER stop "<|tool_response>"` in rendered Ollama `Modelfile`s.
  - **Mistral 3 / Devstral-2 (9-char `tool_call_id` + `[CALL_ID]`):** Enforces `^[A-Za-z0-9]{9}$` IDs (`df0000001` format) across `tool_calls[].id` and `role: "tool"` messages.
  - **Qwen 3.5/3.6/3.8:** Native XML `<tool_call><function=...><parameter=...>` parser preserves exact Kotlin indentation.
- **Dual-Mode Token-Exact Loss Masking:**
  - Coding & multi-turn compiler repair: **`last_assistant_only`** (`SFT_MAX_SEQ_LEN = 4096`) — loss ONLY on the final corrected assistant response and its turn-closing token.
  - Multi-file Android Studio agent trajectories: **`all_assistant_turns`** (`SFT_AGENT_MAX_SEQ_LEN`: `6144` for `mini`/`base`, `5120` for `pro`) — loss on EVERY assistant turn (`<tool_call>` / `<|tool_call>` / `[TOOL_CALLS]` + final response), with a hard `RuntimeError` guard if `0` agent trajectories tokenize. Explicitly masks every tool observation span (`<tool_response>...</tool_response>`, `<|tool_response>...<tool_response|>`, `[TOOL_RESULTS]...[/TOOL_RESULTS]`) and empty thought stubs (`<think></think>`, `<|channel>thought<channel|>`) to `-100`.

---

## 5. Gradle Verifier, Self-Bootstrapped `import_map.json` & Quality-Gated Release

- **SSD-Only Gradle Cache & Self-Bootstrapped Stack Index:** `GRADLE_USER_HOME` MUST be `/content/gradle_home` (local NVMe/SSD), **NEVER** Google Drive FUSE. After one online warmup + offline Compose/Room/Hilt/Test smoke self-test, the studio extracts **both `jar_facts_index.json` AND `import_map.json` locally** from `/content/gradle_home/caches` JARs/AARs and Android SDK `android.jar` (zero external repo fetch). Every eval, Data Factory verification, GRPO reward, and agent `run_gradle` invocation runs with `--offline` and strict `subprocess.TimeoutExpired` handling.
- **KSP & Test-Lib Coverage:** **Room KSP (`2.8.5`)**, **Hilt KSP (`2.60.1`)**, and **AndroidX Hilt KSP (`androidx.hilt:hilt-compiler:1.4.0`)** are active in `:app:compileDebugKotlin`. All unit-test libraries are declared in `implementation(...)` (zero `testImplementation`), while `TemplateApp.kt` stays a plain `Application()` (no `@HiltAndroidApp`).
- **Standardized Eval Suites (see `benchmarks/README.md`):**
  - Frozen `DroidForge-Bench`: `300` Android/Kotlin compile tasks + `50` Multi-File Android Studio Agent tasks (seeded with the 10-task `BUILTIN_ANDROID_STUDIO_AGENT_TASKS` suite), plus `JetBrains/Kotlin_HumanEval` (161 tasks, 25-task built-in fallback `BUILTIN_KOTLIN_HUMANEVAL`) and 10-prompt Mod B Turkish compliance probe.
- **Quality-Gated Release & Resilient HF Publish:**
  - `llama-imatrix` runs with `-c 512 -b 512 -ngl 99 --chunks 64` (auto-retrying `-ngl 48`); Stage 5 writes `Modelfile.<QUANT>` plus a default `Modelfile` (`Q4_K_M`) embedding both family `stop_tokens` and `tool_stop_tokens`.
  - Hugging Face push executes **only** when `QUALITY_GATE_PASSED == True` (all tier thresholds + Mod B compliance + positive gain over the untrained winning base model). Uses `upload_folder_resilient` (`HfApi.upload_large_folder` preferred, 3-attempt backoff retry, ignoring `.cache/**`, `**/.cache/**`, `*.tmp`). Use `PIPELINE_MODE = "publish_only"` to retry publishing after configuring `HF_TOKEN`.
  - On gate failure, upload is strictly blocked and full diagnostics (`eval_summary.json`, `final_eval/*.jsonl`) + `DRAFT_MODEL_CARD.md` are archived to `Drive/DroidForge_Studio/models/<ACTIVE_TIER>/<MODEL_SLUG>/`.

---

## 6. Security & Repository Hygiene

- Never commit secrets, tokens, model weights, GGUF binaries, datasets, or Drive exports.
- Always read `HF_TOKEN` from Colab Secrets (`google.colab.userdata`) or environment variables; verify write scope before Stage 5 publish.
- Run `python3 -m unittest discover -s tests -v` after any change to configs, templates, docs, or the studio notebook.
