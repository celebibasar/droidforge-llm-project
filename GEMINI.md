# DroidForge — Project Engineering & Colab Architecture Guide

This document is the permanent source of truth for architectural invariants, Hugging Face training contracts, Gradle verifier constraints, and release gates in `droidforge-llm-project`.

---

## 1. Mission & Product Scope

- **Project:** DroidForge (Apache 2.0) — Android & Kotlin Coding + Android Studio Multi-File Agent LLM family.
- **Hugging Face Namespace:** `celebibasar` (`celebibasar/DroidForge`, `celebibasar/DroidForge-Mini`, `celebibasar/DroidForge-Pro`, plus `-GGUF` repositories).
- **Single-Notebook Principle:** All stages (`Stage 0 Candidate Benchmark -> SFT -> DPO -> Optional GRPO -> Eval -> Quality Gate -> imatrix GGUF & HF Publish -> Closed-Loop Self-Improvement`) live in `notebooks/DroidForge_Studio_Colab.ipynb` and execute unattended via `Runtime -> Run all`.
- **Single-Click Idempotency:** Default studio parameters are `PIPELINE_MODE = "auto_end_to_end"`, `BASE_MODEL = "AUTO_WINNER"`, `PUSH_TO_HUB = True`, `ENABLE_GRPO = False`. Every stage persists atomic completion/checkpoint markers under `Drive/DroidForge_Studio/runs/<RELEASE_VERSION>/<ACTIVE_TIER>/` so disconnected Colab sessions resume cleanly on re-run.

---

## 2. Stack & Dependency Constraints (Hard Rules)

- **Pure Hugging Face Only:** Use `transformers>=5.27`, `peft`, `trl>=1.20`, `accelerate`, `bitsandbytes`, `datasets`, `huggingface_hub`, `scipy`.
- **Forbidden Frameworks / External APIs:**
  - **NEVER** install or import `unsloth`.
  - **NEVER** use DeepSeek models or paid external APIs. Everything executes locally on the 95 GB Colab GPU.
- **Forbidden Trainer Arguments (Transformers 5.27+ / TRL 1.20+):**
  - **NEVER** pass `warmup_ratio` (removed/deprecated in Transformers v5). Always compute integer `warmup_steps`.
  - **NEVER** pass `max_prompt_length` to `DPOConfig` / `GRPOConfig` / `SFTConfig`. Always truncate prompts and completions deterministically during dataset preprocessing.
- **Teacher Guardrail:**
  - Optional teacher is strictly **`Qwen/Qwen4-35B-A3B-FP8`** (~63.6 GB VRAM, native FP8, inference-only).
  - **NEVER** download raw BF16 `Qwen/Qwen4-35B-A3B` (~114 GB). Enforce with runtime assertions.

---

## 3. Model Family Registry & Architecture-Aware LoRA Discovery

All 9 registered base candidates are **Apache 2.0, `gated=False`, and natively Vision-Language (`AutoModelForImageTextToText`)**:

| Tier | Candidates | Architecture Families |
|---|---|---|
| `base` (`DroidForge`) | `Qwen/Qwen3.5-9B`, `google/gemma-4-12B-it`, `mistralai/Ministral-3-14B-Instruct-2512-BF16` | `qwen3_5`, `gemma4_unified`, `mistral3` |
| `mini` (`DroidForge-Mini`) | `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it` | `qwen3_5`, `gemma4` |
| `pro` (`DroidForge-Pro`) | `Qwen/Qwen3.8-27B`, `mistralai/Devstral-Small-2-24B-Instruct-2512`, `google/gemma-4-26B-A4B-it`, *(optional MoE)* `Qwen/Qwen3.6-35B-A3B` | `qwen3_5`, `mistral3` (FP8), `gemma4` (MoE), `qwen3_5_moe` (MoE) |

### Mandatory Architecture Safety Invariants
1. **Multimodal / Auxiliary Component Freezing:**
   - Freeze `requires_grad = False` and exclude from LoRA all modules matching:
     `visual`, `vision_tower`, `audio_tower`, `embed_vision`, `embed_audio`, `multi_modal_projector`, `merger`, `mtp`, `ple`, `per_layer`, `lm_head`, `embed_tokens`.
   - On `Mistral3ForConditionalGeneration` (`Ministral-3-14B`, `Devstral-Small-2-24B`), `vision_tower` shares leaf names (`q_proj`, `gate_proj`) with `language_model`. Always discover and pass explicit text-only paths scoped strictly inside `language_model`.
   - On Gemma 4 (`gemma4`, `gemma4_unified`), vision layers use `Gemma4ClippableLinear` which crashes PEFT `"all-linear"`. Restrict LoRA strictly to verified `nn.Linear` / 4-bit linear layers under `language_model`.
2. **MoE Router & 3D Fused Expert Safety (`gemma-4-26B-A4B-it`, `Qwen3.6-35B-A3B`):**
   - Freeze and exclude all MoE routers/gates (`router`, `mlp.gate`, `shared_expert_gate`) and 3D packed expert modules (`.experts.`).
   - Target text `self_attn` projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), Qwen hybrid `linear_attn` projections (`in_proj_qkv`, `in_proj_z`, `out_proj`), and shared dense MLP projections (`mlp.{gate,up,down}_proj` or `mlp.shared_expert.{gate,up,down}_proj`).
3. **FP8 & High-Footprint Loading Strategy (`resolve_load_strategy`):**
   - `mistralai/Devstral-Small-2-24B-Instruct-2512` is stored natively in FP8 on HF (`quant_method: "fp8"`). Dequantize FP8 → BF16 on load (~48 GB) for clean BF16 LoRA on 95 GB GPU (do not stack `BitsAndBytesConfig` directly onto an FP8 checkpoint).
   - When `est_bf16_gb > 0.65 * gpu_vram_gb` (e.g., `Qwen/Qwen3.6-35B-A3B` at ~71.9 GB BF16 on 95 GB GPU), automatically train with **NF4 QLoRA** (`bnb_4bit_compute_dtype=bfloat16`, double quant, skipping vision/router/gate/lm_head) and perform final `merge_and_unload()` onto a **clean BF16 base model** to avoid 4-bit merge degradation.
4. **VRAM Safety Settings (Every Training Run):**
   - Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before importing `torch`.
   - Set `model.config.use_cache = False` (if present) AND `model.config.text_config.use_cache = False` (if `text_config` exists).
   - Call `model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` and `model.enable_input_require_grads()`.
   - Enforce `per_device_train_batch_size=1`, `per_device_eval_batch_size=1`, `eval_accumulation_steps=1`, `prediction_loss_only=True`, `optim="paged_adamw_8bit"`, `bf16=True`.
   - Before DPO, merge SFT LoRA into an intermediate BF16 checkpoint so `DPOTrainer(ref_model=None)` uses the true SFT policy as its zero-overhead reference rather than reverting to the raw base model.

---

## 4. Data Hygiene, Mod B & Loss Masking

- **Read-Only Source Root:** `/content/drive/MyDrive/droidsenior_v3/` (never mutate files inside `droidsenior_v3/`).
  - SFT: `r7/sft_dataset.json` (7,614), `r8/sft_dataset.json` (3,666), `r10/agent_dataset.json` (2,349).
  - DPO: `r5/dpo_pairs.json` (575) + `r4/dpo_pairs.json` (693).
  - Held-Out Eval / Exclusion: `r5/teacher_eval.json` (368), `r4/teacher_eval.json`, `r10/agent_v6_holdout_state.json`.
- **Zero-Leakage Filter:** Every SFT, TR→EN, DPO, and Self-Improvement record must pass both exact normalized SHA-256 hash matching and 5-gram Jaccard near-duplicate filtering (`threshold = 0.85`) against all three held-out eval sets. Persist `leakage_audit.json`.
- **Mod B Alignment:** Translate only the `user` prompt(s) of ~4.5% of compiler-verified English examples into Turkish using the local GPU model while keeping the verified English `target` unchanged (zero extra compile cost). Cache under `Drive/DroidForge_Studio/shared_cache/`.
- **Canonical Tool Normalization:** Normalize all `tool_calls[].function.arguments` into Python `dict` objects (required by both Qwen 3.5/3.6/3.8 and Gemma 4 templates; Devstral auto-serializes dicts cleanly) and normalize tool outputs into `role: "tool"` messages.
- **Dual-Mode Token-Exact Loss Masking:**
  - `r7` & `r8` (single-turn & multi-turn compiler repair): **`last_assistant_only`** — compute loss ONLY on the final corrected assistant response and its turn-closing token.
  - `r10` (multi-file Android Studio agent trajectories): **`all_assistant_turns`** — compute loss on EVERY assistant turn (`<tool_call>` / `<|tool_call>` / `[TOOL_CALLS]` + final response).
  - In all 3 template families, explicitly mask every tool observation span (`<tool_response>...</tool_response>`, `<|tool_response>...<tool_response|>`, `[TOOL_RESULTS]...[/TOOL_RESULTS]`) to `-100`.

---

## 5. Gradle Verifier & Closed-Loop Release Discipline

- **SSD-Only Gradle Cache:** `GRADLE_USER_HOME` MUST be `/content/gradle_home` (local NVMe/SSD), **NEVER** Google Drive FUSE. Optional compressed `.tar.zst` snapshots may be archived to/restored from Drive for cold-start speed.
- **Offline + Timeout Discipline:** Run one online warmup build to populate `/content/gradle_home` and extract public library signatures (`jar_facts_index.json`). Every eval, Best-of-N, and agent `run_gradle` invocation runs with `--offline` and strict `subprocess.TimeoutExpired` handling.
- **KSP Coverage:** Both **Room KSP (`2.8.5`)** and **Hilt KSP (`2.60.1`)** are active in `:app:compileDebugKotlin`.
- **Anti-Collapse (`v1 -> v2 -> v3`):**
  - Self-Improvement harvests exclusively from **non-eval** failure buffers via Best-of-8 + JAR-Facts repair.
  - Only clean Room+Hilt KSP compiles passing Mod B checks enter `verified_corpus/`.
  - Every new release (`v2`, `v3`, ...) trains from the **clean unmodified base model**, never stacking weights on a previous fine-tuned release.
- **Quality-Gated Release:** Hugging Face push (`safetensors`, `imatrix` GGUF `Q4_K_M`/`IQ4_XS`/`Q5_K_M`, Ollama `Modelfile`, auto-generated `README.md` Model Card) executes **only** when `QUALITY_GATE_PASSED == True` (all tier thresholds + Mod B compliance + non-regression vs `v(N-1)`). On gate failure, upload is strictly blocked and full diagnostics + draft Model Card are archived to Drive.

---

## 6. Security & Repository Hygiene

- Never commit secrets, tokens, model weights, GGUF binaries, datasets, or Drive exports.
- Always read `HF_TOKEN` from Colab Secrets (`google.colab.userdata`) or environment variables.
- Run `python3 -m unittest discover -s tests -v` after any change to configs, templates, or the studio notebook.
