# DroidForge-Bench & Release Quality Gate Specification

This document defines the clean-slate `DroidForge-Bench` evaluation suites, Stage 0 base-candidate selection, statistical methodology, and Release Quality Gate enforced inside [`notebooks/DroidForge_Studio_Colab.ipynb`](../notebooks/DroidForge_Studio_Colab.ipynb).

---

## 1. Clean-Slate Reference Protocol (`DroidForge-Bench`)

DroidForge is built and evaluated 100% independently — zero legacy datasets or external baseline repositories. Before any training data is generated in Stage -1 (`run_droidforge_data_factory`), the studio locks **`DroidForge-Bench`** under `Drive/DroidForge_Studio/benchmarks/droidforge_bench/`:

- **`compile_eval_300.jsonl` (`TARGET_BENCH_COMPILE = 300`):** 300 diverse senior Android/Kotlin coding & architecture tasks stratified across 15 modern Android domains (`2026-11-08` stack: AGP `9.5.1`, Kotlin `2.4.21`, Gradle `9.9.0`, `compileSdk 37`, Compose BOM `2026.09.00`). Every benchmark task is teacher-solvability-verified against `:app:compileDebugKotlin --offline` with **Room KSP (`2.8.5`) + Hilt KSP (`2.60.1`) + AndroidX Hilt KSP (`1.4.0`)** active.
- **`agent_eval_50.jsonl` (`TARGET_BENCH_AGENT = 50`):** 50 sandbox-verified multi-file Android Studio agent projects (`2–6` Kotlin files each), seeded with the 10 handcrafted `BUILTIN_ANDROID_STUDIO_AGENT_TASKS` plus 40 OSS-derived multi-file engineering tasks.
- **Zero Leakage:** All 350 frozen benchmark prompts immediately lock `AntiLeakageFilter` (exact normalized SHA-256 + 5-gram Jaccard `>= 0.85`) **before** a single SFT, Agent, or DPO training row is synthesized.

---

## 2. Stage 0 — Automatic Tier Candidate Selection (`winner.json`)

Before fine-tuning a tier (`mini`, `base`, `pro`), the studio checks `Drive/DroidForge_Studio/models/<ACTIVE_TIER>/winner.json`. If absent, it automatically benchmarks every Apache 2.0 (`gated=False`) candidate registered for that tier:

- **`mini` (`DroidForge-Mini`):** `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`
- **`base` (`DroidForge`):** `Qwen/Qwen3.5-9B`, `google/gemma-4-12B-it`, `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- **`pro` (`DroidForge-Pro`):** `Qwen/Qwen3.8-27B`, `mistralai/Devstral-Small-2-24B-Instruct-2512`, `google/gemma-4-26B-A4B-it` *(plus optional `Qwen/Qwen3.6-35B-A3B` when `INCLUDE_OPTIONAL_PRO_MOE=True`)*

### Composite Candidate Winner Score (Fast Balanced Subset)
To select `AUTO_WINNER` rapidly without noisy zero-shot missing-import ties, Stage 0 evaluates all candidates in `ACTIVE_TIER` on a **deterministic, domain-balanced 60-question compile subset** (`CANDIDATE_BENCH_COMPILE_LIMIT = 60` from `compile_eval_300.jsonl`, with `+auto_import` and 1 round of JAR-facts compiler repair) plus a balanced 20-task agent subset (`CANDIDATE_BENCH_AGENT_LIMIT = 20`), `JetBrains/Kotlin_HumanEval`, and the Mod B probe using identical Mod B + `EVAL_SUFFIX` prompts, greedy decoding, and the local SSD `--offline` Gradle verifier. Raw `pass@1` is also reported. The **full 300 Compile + 50 Agent `DroidForge-Bench`** runs on the final trained model with ID-matched paired McNemar against the winning zero-shot base.

$$\text{CandidateScore} = 0.40 \cdot \text{pass@1\_auto\_import} + 0.35 \cdot \text{pass\_after\_1\_repair} + 0.25 \cdot \text{KotlinHumanEval}$$

- Ties within `0.5` percentage points break by higher `pass_after_1_repair`, then raw `pass@1`, then higher tokens/sec throughput.
- Pairwise McNemar p-values across all tier candidates (computed on `outcomes_pass_after_1_repair`) are saved inside `winner.json` so subsequent `Runtime → Run all` restarts skip Stage 0 automatically.

---

## 3. Evaluation Suites

### Suite 1 — 300 Held-Out Android/Kotlin Compile Eval (`compile_eval_300.jsonl`)
- **Metrics:**
  - `pass@1`: First greedy answer compiles cleanly with `:app:compileDebugKotlin --offline` (Room KSP + Hilt KSP + AndroidX Hilt KSP, all unit-test libraries in `implementation(...)`, multi-package Kotlin fence splitting).
  - `pass@1_current`: Clean compile with zero deprecation warnings against the pinned `2026-11-08` Gradle stack.
  - `pass@1_auto_import`: Compiles after resolving missing imports via our self-bootstrapped local Gradle JAR `import_map.json`.
  - `pass_after_1_repair` & `pass@1_repair_2r`: Compiles within 1 or up to 2 compiler-feedback + JAR-facts repair rounds.
- **Error Taxonomy:** `unresolved_reference`, `type_mismatch`, `wrong_arguments`, `room_ksp`, `hilt_ksp`, `suspend_context`, `syntax_error`, `no_code`, `timeout`, `other`.

### Suite 2 — 50 Multi-File Android Studio Agent Eval (`agent_eval_50.jsonl`)
- Each task materializes an isolated multi-file Android project under `/content/agent_eval_sandbox/`.
- The model operates exclusively via the 6 canonical tools in [`configs/agent_tools.json`](../configs/agent_tools.json) (`list_files`, `read_file`, `search_code`, `save_file`, `edit_file`, `run_gradle`) using native 3-family wire/stop contracts (`family_wire_formats`) with a max budget of `12` turns.
- **Pass Condition:** Final `run_gradle` succeeds (`BUILD SUCCESSFUL`), at least one file was modified, all `must_contain` assertions pass, zero sandbox escape attempts occur, and any non-empty final reply complies with Mod B English output.
- **Metrics:** `agent_compile_pass`, `tool_call_valid_rate`, `avg_turns`, `zero_sandbox_escape_rate`.

### Suite 3 — `JetBrains/Kotlin_HumanEval` (161 Tasks · General Coding Regression Guard)
- Loads the official public 161-task `JetBrains/Kotlin_HumanEval` dataset (`split="train"`, falling back to `BUILTIN_KOTLIN_HUMANEVAL` 25 tasks only if offline), assembles full or body-only completions with `assemble_kotlin_humaneval_source`, and executes via `kotlinc` + `java`.

### Suite 4 — Mod B Language Alignment Probe
- Evaluates 10 realistic Turkish Android/Kotlin developer prompts (`MOD_B_TURKISH_PROBES`, text/code generation with `tools=None`) and verifies that explanations, Kotlin code, identifiers, and comments remain **100% English** (`mod_b_en_compliance`). Tool-argument Mod B compliance is enforced in `hygiene_v3` `save_file`/`edit_file` checks and Suite 2 agent evaluation.

---

## 4. Statistical Rigor

- **95% Bootstrap Confidence Intervals:** Non-parametric percentile bootstrap (`2,000` resamples, deterministic seed `42`) reported for every binary rate metric.
- **Paired McNemar's Test:** Computed on per-item binary outcomes `(passed_A, passed_B)`:
  - Exact two-sided binomial test when discordant pairs `b + c < 25`.
  - Continuity-corrected chi-squared statistic $\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$ when `b + c >= 25`.
  - Reported against the winning zero-shot base candidate on shared `DroidForge-Bench` question IDs (`outcomes_by_id`) and across Stage 0 tier candidates (`outcomes_pass_after_1_repair`).

---

## 5. Release Quality Gate Thresholds

Hugging Face publication (`safetensors`, `imatrix` GGUF `Q4_K_M`/`IQ4_XS`/`Q5_K_M`, Ollama `Modelfile`s, and auto-generated Model Card) is **strictly blocked** unless ALL gate conditions pass:

| Tier | `pass@1` | `pass@1_current` | `Agent Multi-File` | `Kotlin HumanEval` | `Mod B EN Compliance` | Base Gain Rule |
|---|---:|---:|---:|---:|---:|---|
| **`mini` (`DroidForge-Mini`)** | `>= 58.0%` | `>= 56.0%` | `>= 45.0%` | `>= 60.0%` | `>= 98.0%` | Strictly positive `pass@1` gain over zero-shot winning base |
| **`base` (`DroidForge`)** | `>= 68.0%` | `>= 66.5%` | `>= 55.0%` | `>= 67.0%` | `>= 98.0%` | Strictly positive `pass@1` gain over zero-shot winning base |
| **`pro` (`DroidForge-Pro`)** | `>= 74.0%` | `>= 72.0%` | `>= 65.0%` | `>= 72.0%` | `>= 98.0%` | Strictly positive `pass@1` gain over zero-shot winning base |

On gate failure:
- `PUSH_TO_HUB` is overridden to `False` automatically.
- Full diagnostics (`eval_summary.json`, `final_eval/*.jsonl`, error histogram) and a clearly marked `DRAFT_MODEL_CARD.md` are archived to `Drive/DroidForge_Studio/models/<ACTIVE_TIER>/<MODEL_SLUG>/`.

---

## 6. Model Results Summary (Auto-Populated per Published Tier)

| Tier | Model | Winning Base | `pass@1` (95% CI) | `pass@1_current` | `+2 Repair` | Agent Multi-File (50) | Kotlin HumanEval (161) | Mod B EN | Gate |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `mini` | `DroidForge-Mini` | *Pending Stage 0* | — | — | — | — | — | — | Pending |
| `base` | `DroidForge` | *Pending Stage 0* | — | — | — | — | — | — | Pending |
| `pro` | `DroidForge-Pro` | *Pending Stage 0* | — | — | — | — | — | — | Pending |
