# DroidForge Benchmarks & Release Quality Gate Specification

This document defines the standardized evaluation suites, candidate selection procedure, statistical tests, and Release Quality Gate enforced inside [`notebooks/DroidForge_Studio_Colab.ipynb`](../notebooks/DroidForge_Studio_Colab.ipynb).

---

## 1. Reference Baseline (`DroidSenior-7B` v5)

All `DroidForge` models are benchmarked against the same 368-question held-out Android/Kotlin set (`r5/teacher_eval.json`) and target `2026-11-08` Android stack used by `celebibasar/DroidSenior-7B` v5:

| Reference Model | Base | `pass@1` | `pass@1_current` | `+auto_import` | `+2 repair (JAR-facts)` | Kotlin HumanEval |
|---|---|---:|---:|---:|---:|---:|
| `DroidSenior-7B` v5 (SFT) | `Qwen2.5-Coder-7B` | 64.4% | 62.8% | 69.6% | 79.3% | 67.7% |
| `DroidSenior-7B` v5 (GRPO) | `Qwen2.5-Coder-7B` | **67.9%** | **66.6%** | **72.0%** | **82.3%** *(85.1% w/ JAR facts)* | **67.1%** |

> **Important Verifier Upgrade in DroidForge:** `DroidSenior-7B` compiled with Room KSP only. `DroidForge` activates **both Room KSP (`2.8.5`) and Hilt KSP (`2.60.1`)** in `:app:compileDebugKotlin`, making DroidForge's compiler verification strictly more rigorous while tracking `room_ksp` and `hilt_ksp` error categories separately.

---

## 2. Stage 0 — Automatic Tier Candidate Selection (`winner.json`)

Before fine-tuning a tier (`base`, `mini`, `pro`), the studio checks `Drive/DroidForge_Studio/runs/<RELEASE_VERSION>/<ACTIVE_TIER>/winner.json`. If absent, it automatically benchmarks every Apache 2.0 (`gated=False`) candidate registered for that tier:

- **`base` (`DroidForge`):** `Qwen/Qwen3.5-9B`, `google/gemma-4-12B-it`, `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- **`mini` (`DroidForge-Mini`):** `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`
- **`pro` (`DroidForge-Pro`):** `Qwen/Qwen3.8-27B`, `mistralai/Devstral-Small-2-24B-Instruct-2512`, `google/gemma-4-26B-A4B-it` *(plus optional `Qwen/Qwen3.6-35B-A3B` when `INCLUDE_OPTIONAL_PRO_MOE=True`)*

### Composite Candidate Winner Score (Fast Balanced Subset)
To select `AUTO_WINNER` rapidly before full training without noisy zero-shot missing-import ties (untrained base models often score 2–8% on raw `pass@1` solely due to omitted imports), Stage 0 evaluates all candidates in `ACTIVE_TIER` on a **deterministic, topic-balanced 60-question compile subset** (`CANDIDATE_BENCH_COMPILE_LIMIT = 60`, sampled from the official filtered 368 set, with `+auto_import` and 1 round of JAR-facts compiler repair) plus a balanced 20-task agent subset, Kotlin HumanEval, and Mod B probe using identical Mod B + `EVAL_SUFFIX` prompts, greedy decoding, and the local SSD `--offline` Gradle verifier. Raw `pass@1` is also reported alongside the composite winner score. The **full 368-question held-out benchmark** runs on the final trained `DroidForge` model (with ID-matched paired McNemar against the winning base and comparison vs `DroidSenior-7B`).

$$\text{CandidateScore} = 0.40 \cdot \text{pass@1\_auto\_import} + 0.35 \cdot \text{pass\_after\_1\_repair} + 0.25 \cdot \text{KotlinHumanEval}$$

- Ties within `0.5` percentage points break by higher `pass_after_1_repair`, then raw `pass@1`, then higher tokens/sec throughput.
- Pairwise McNemar p-values across all tier candidates are saved alongside the selected `winner.json` so subsequent `Runtime → Run all` restarts skip Stage 0 automatically.

---

## 3. Evaluation Suites

### Suite 1 — 368 Held-Out Android/Kotlin Compile Eval (`r5/teacher_eval.json`)
- **Official 368 Filter:** Raw `r5/teacher_eval.json` (~1,200 candidate questions) is filtered strictly via `[r for r in raw if any(a.get("ok") for a in r.get("attempts", []))][:400]` to obtain the exact 368 teacher-solvable held-out set (matching `DroidSenior-7B`).
- **Zero Leakage:** All ~1,200 raw questions from `r5/teacher_eval.json`, plus `r4/teacher_eval.json` and `r10/agent_v6_holdout_state.json`, are excluded from SFT, TR→EN, DPO, GRPO, and Self-Improvement via exact normalized SHA-256 + 5-gram Jaccard (`>= 0.85`).
- **Metrics:**
  - `pass@1`: First greedy answer compiles cleanly with `:app:compileDebugKotlin --offline` (Room KSP + Hilt KSP).
  - `pass@1_current`: Clean compile + zero deprecation warnings + no outdated library coordinates.
  - `pass@1_auto_import`: Compiles after resolving missing imports via `import_map.json`.
  - `pass@1_repair_2r`: Compiles within up to 2 compiler-feedback + JAR-facts repair rounds.
- **Error Taxonomy:** `unresolved_reference`, `type_mismatch`, `wrong_arguments`, `room_ksp`, `hilt_ksp`, `suspend_context`, `syntax_error`, `no_code`, `timeout`, `other`.

### Suite 2 — Multi-File Android Studio Agent Eval (`r10/agent_v6_holdout_state.json`)
- Each task materializes an isolated multi-file Android project under `/content/agent_eval_sandbox/`.
- The model operates exclusively via the 6 canonical tools in [`configs/agent_tools.json`](../configs/agent_tools.json) (`list_files`, `read_file`, `search_code`, `save_file`, `edit_file`, `run_gradle`) with a max budget of `12` turns.
- **Metrics:** `agent_compile_pass`, `tool_call_valid_rate`, `avg_turns`, `zero_sandbox_escape_rate`.

### Suite 3 — Kotlin HumanEval (General Coding Regression Guard)
- Evaluates general algorithmic Kotlin correctness (executed via `kotlinc` / JUnit harness) to guard against domain overfitting or catastrophic forgetting.

### Suite 4 — Mod B Language Alignment Probe
- Evaluates a fixed set of Turkish Android/Kotlin developer prompts (plus Turkish-translated smoke probes) and verifies that explanations, Kotlin code, identifiers, comments, and tool-call arguments remain **100% English** (`mod_b_en_compliance`).

---

## 4. Statistical Rigor

- **95% Bootstrap Confidence Intervals:** Non-parametric percentile bootstrap (`2,000` resamples, deterministic seed `42`) reported for every binary rate metric.
- **Paired McNemar's Test:** Computed on per-item binary outcomes `(passed_A, passed_B)`:
  - Exact two-sided binomial test when discordant pairs `b + c < 25`.
  - Continuity-corrected chi-squared statistic $\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$ when `b + c >= 25`.
  - Reported against:
    1. Winning base candidate (zero-shot vs post-trained gain)
    2. `DroidSenior-7B` v5 baseline (per-item paired when baseline predictions exist on Drive; two-proportion z-test fallback otherwise)
    3. Previous release `v(N-1)` for `v2+` closed-loop iterations.

---

## 5. Release Quality Gate Thresholds

Hugging Face publication (`safetensors`, `imatrix` GGUF `Q4_K_M`/`IQ4_XS`/`Q5_K_M`, Ollama `Modelfile`, and auto-generated Model Card) is **strictly blocked** unless ALL gate conditions pass:

| Tier | `pass@1` | `pass@1_current` | `Agent Multi-File` | `Kotlin HumanEval` | `Mod B EN Compliance` | `v2+` Rule |
|---|---:|---:|---:|---:|---:|---|
| **`base` (`DroidForge`)** | `>= 68.0%` | `>= 66.5%` | `>= 50.0%` | `>= 67.0%` | `>= 98.0%` | Non-regression vs `v(N-1)` (`delta >= -0.5%`, no significant McNemar drop `p < 0.05`) |
| **`mini` (`DroidForge-Mini`)** | `>= 58.0%` | `>= 56.0%` | `>= 40.0%` | `>= 60.0%` | `>= 98.0%` | Non-regression vs `v(N-1)` |
| **`pro` (`DroidForge-Pro`)** | `>= 72.0%` | `>= 70.5%` | `>= 60.0%` | `>= 72.0%` | `>= 98.0%` | Non-regression vs `v(N-1)` |

On gate failure:
- `PUSH_TO_HUB` is overridden to `False` automatically.
- Full diagnostics (`eval_summary.json`, per-question `.jsonl`, error histogram) and a clearly marked `DRAFT_MODEL_CARD.md` are saved to `Drive/DroidForge_Studio/runs/<RELEASE_VERSION>/<ACTIVE_TIER>/`.

---

## 6. Release History Log (Auto-Updated per Published Version)

| Release | Tier | Winning Base | `pass@1` (95% CI) | `pass@1_current` | `+2 Repair` | Agent Multi-File | Kotlin HumanEval | Mod B EN | Gate |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `v1` | `base` | *Pending Stage 0* | — | — | — | — | — | — | Pending |
| `v1` | `mini` | *Pending Stage 0* | — | — | — | — | — | — | Pending |
| `v1` | `pro` | *Pending Stage 0* | — | — | — | — | — | — | Pending |
