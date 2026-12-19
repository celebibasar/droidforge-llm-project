# DroidForge

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/celebibasar/droidforge-llm-project/blob/main/notebooks/DroidForge_Studio_Colab.ipynb)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-celebibasar-yellow.svg)](https://huggingface.co/celebibasar)

**DroidForge** is an Apache 2.0 open-source **Android & Kotlin Coding + Android Studio Agent LLM family** and a self-contained, single-notebook training, evaluation, and closed-loop improvement studio designed for a single **Google Colab 95 GB GPU** session (`Runtime → Run all`).

Built with **pure Hugging Face** (`transformers>=5.27`, `peft`, `trl>=1.20`, `accelerate`, `bitsandbytes`, `datasets`) — **no Unsloth, no DeepSeek, and zero external paid API dependencies**.

---

## Model Family (3 Tiers · December 2026 Apache 2.0 Base Candidates)

Every tier uses the exact same data pipeline, compiler sandbox, evaluation suite, and single Colab notebook — switched strictly via `ACTIVE_TIER` and `RELEASE_VERSION`. Before training a tier, the studio automatically benchmarks all registered Apache 2.0 (`gated=False`) candidates, saves the winning base to `winner.json`, and trains from that clean base.

| Tier (`ACTIVE_TIER`) | Target Use Case | Registered Base Candidates (`Apache 2.0`, `gated=False`) | Hugging Face Repos |
|---|---|---|---|
| **`base`** — **DroidForge** | Flagship daily Android/Kotlin coding & agent model | `Qwen/Qwen3.5-9B` · `google/gemma-4-12B-it` · `mistralai/Ministral-3-14B-Instruct-2512-BF16` | [`celebibasar/DroidForge`](https://huggingface.co/celebibasar/DroidForge) · [`-GGUF`](https://huggingface.co/celebibasar/DroidForge-GGUF) |
| **`mini`** — **DroidForge-Mini** | Fast local Android Studio agent on laptops / consumer GPUs | `Qwen/Qwen3.5-4B` · `google/gemma-4-E4B-it` | [`celebibasar/DroidForge-Mini`](https://huggingface.co/celebibasar/DroidForge-Mini) · [`-GGUF`](https://huggingface.co/celebibasar/DroidForge-Mini-GGUF) |
| **`pro`** — **DroidForge-Pro** | Maximum multi-file SWE agent & deep refactoring | `Qwen/Qwen3.8-27B` · `mistralai/Devstral-Small-2-24B-Instruct-2512` · `google/gemma-4-26B-A4B-it` *(optional fast MoE: `Qwen/Qwen3.6-35B-A3B`)* | [`celebibasar/DroidForge-Pro`](https://huggingface.co/celebibasar/DroidForge-Pro) · [`-GGUF`](https://huggingface.co/celebibasar/DroidForge-Pro-GGUF) |

- **Optional Local Teacher (inference-only):** Strictly official `Qwen/Qwen4-35B-A3B-FP8` (~63.6 GB VRAM, native FP8). Downloading raw 114 GB BF16 `Qwen/Qwen4-35B-A3B` is hard-blocked by runtime assertions.

---

## Core Capabilities

### 1. Target Modern Android & Kotlin Stack (`2026-11-08`)
Synchronized with [`configs/versions.json`](configs/versions.json) and `celebibasar/DroidSenior-7B`:
- **AGP `9.5.1`** (built-in Kotlin), **Kotlin `2.4.21`**, **Gradle `9.9.0`**, **`compileSdk 37`**, **Compose BOM `2026.09.00`**
- **KSP `2.3.13`** with **both Room KSP (`2.8.5`) and Hilt KSP (`2.60.1`)** actively compiled in the Gradle verifier
- Navigation 3 (`1.2.1`), Lifecycle (`2.11.0`), Paging (`3.5.3`), WorkManager (`2.12.0`), DataStore (`1.3.0`), CameraX (`1.6.2`), Media3 (`1.11.1`), Retrofit (`3.0.0`), OkHttp (`5.5.1`), Ktor (`3.6.1`), Coil 3 (`3.6.3`), Coroutines (`1.11.0`), Serialization (`1.12.0`).

### 2. Android Studio Multi-File Agent
Trained on multi-file Android Studio trajectories (`r10`) using canonical tool schemas in [`configs/agent_tools.json`](configs/agent_tools.json):
- `list_files` — explore project structure safely within the workspace root
- `read_file` — inspect targeted line ranges of Kotlin, Gradle, XML, and manifest files
- `search_code` — search symbols, annotations, imports, and references across modules
- `save_file` / `edit_file` — create files or apply targeted multi-file diffs
- `run_gradle` — invoke `:app:compileDebugKotlin` (offline after warmup, Room + Hilt KSP active) and self-repair compiler diagnostics

### 3. Language Policy — Mod B (Bilingual Input → 100% English Output)
- **Understands:** Prompts in both **English and Turkish**.
- **Outputs:** **100% English** explanations, Kotlin code, identifiers, comments, and tool-call arguments.
- **Zero-Recompile Alignment:** ~4.5% of compiler-verified English SFT/agent examples have only their `user` prompt translated into natural developer Turkish on the local GPU while keeping the compiler-verified English `target` untouched.

### 4. Single-Click Idempotent Studio (`Runtime → Run all`)
Open [`notebooks/DroidForge_Studio_Colab.ipynb`](notebooks/DroidForge_Studio_Colab.ipynb) in Colab, set `HF_TOKEN` in Colab Secrets, and click **`Runtime → Run all`** with defaults (`PIPELINE_MODE="auto_end_to_end"`, `BASE_MODEL="AUTO_WINNER"`, `PUSH_TO_HUB=True`):

```mermaid
flowchart LR
    A["Stage 0: Tier Candidate<br/>Benchmark -> winner.json"] --> B["Stage 1: Zero-Leakage<br/>Data + Mod B Alignment"]
    B --> C["Stage 2: Clean Base SFT<br/>(VL/PLE/MTP/Router Frozen)"]
    C --> D["Stage 3: Compiler-Verified DPO<br/>(+ Optional GRPO)"]
    D --> E["Stage 4: 368 Compile + Agent<br/>+ Kotlin HumanEval + McNemar"]
    E --> F{"Release Quality<br/>Gate"}
    F -- "PASS" --> G["imatrix GGUF (Q4_K_M/IQ4_XS/Q5_K_M)<br/>+ Modelfile + Auto Model Card -> HF"]
    F -- "FAIL" --> H["Block HF Push;<br/>Save Report + Draft Card to Drive"]
```

Every stage is idempotent and checkpointed under `Drive/DroidForge_Studio/runs/<RELEASE_VERSION>/<ACTIVE_TIER>/`. If a Colab session disconnects, simply run **`Runtime → Run all`** again to resume from the exact last incomplete stage.

### 5. Closed-Loop Self-Improvement (`v1 → v2 → v3`)
- Collects failures strictly from **non-eval** prompts (anti-leakage guaranteed against `r5/teacher_eval.json`, `r4/teacher_eval.json`, and `r10/agent_v6_holdout_state.json`).
- Runs **Best-of-8 + JAR-Facts Compiler Repair** (up to 3 rounds) on the fast local SSD Gradle sandbox.
- Accepts **only** clean Room+Hilt KSP compiles passing Mod B checks into `Drive/DroidForge_Studio/verified_corpus/`.
- Prevents model collapse by training every new release (`v2`, `v3`, ...) from the **clean unmodified base model**, gated by paired McNemar & non-regression checks against `v(N-1)`.

---

## Quick Start: Local Inference with Ollama & Android Studio

### 1. Run with Ollama
Download your preferred `imatrix` GGUF quant from `celebibasar/DroidForge-GGUF` (recommended: `Q4_K_M` for balanced speed/quality, `IQ4_XS` for lower VRAM, `Q5_K_M` for maximum accuracy):

```bash
# Option A: Pull directly once published to Hugging Face
ollama run hf.co/celebibasar/DroidForge-GGUF:Q4_K_M

# Option B: Create a custom local model from the repo template
cp ollama/Modelfile.template Modelfile
# Replace {{GGUF_FILENAME}} with your downloaded .gguf file
ollama create droidforge -f Modelfile
ollama run droidforge "Room 2.8.5 + Hilt KSP ile offline-first NoteRepository yaz."
```

### 2. Connect to Android Studio Agent Plugins
Ollama exposes an OpenAI-compatible endpoint at `http://localhost:11434/v1`. Point any local coding-agent plugin (e.g., Continue, Cline, Roo Code, or custom MCP/IDE agent bridge) at:
- **Base URL:** `http://localhost:11434/v1`
- **Model:** `droidforge` (or `droidforge-mini` / `droidforge-pro`)
- **Context Window:** `16384` (`DroidForge` / `Mini`) or `32768` (`DroidForge-Pro`)
- **Tools:** Enable native function/tool calling using [`configs/agent_tools.json`](configs/agent_tools.json).

---

## Repository Layout

```text
droidforge-llm-project/
├── README.md                              # Project showcase & quickstart
├── GEMINI.md                              # Permanent architectural & Colab engineering rules
├── LICENSE                                # Apache License 2.0
├── .gitignore                             # Strict exclusion of weights, caches, datasets, secrets
├── configs/
│   ├── versions.json                      # Canonical 2026-11-08 Android/Kotlin/KSP stack versions
│   └── agent_tools.json                   # Android Studio Agent JSON tool schemas & family parsers
├── ollama/
│   └── Modelfile.template                 # Parameterized Ollama Modelfile template (Mod B)
├── benchmarks/
│   └── README.md                          # Eval suites, Bootstrap CI, McNemar & Quality Gate spec
├── notebooks/
│   └── DroidForge_Studio_Colab.ipynb      # Single-click end-to-end Colab Studio (v1 -> v2 -> v3)
└── tests/
    └── test_studio_logic.py               # Local syntax, contract lint & core logic test suite
```

---

## Local Verification

Run the offline verification suite to validate configs, notebook cell ASTs, forbidden-API lints, `ModelRegistry` & dynamic LoRA target discovery across all 9 candidates, universal loss masking, anti-leakage hashing, McNemar statistics, and Release Quality Gate logic:

```bash
python3 -m unittest discover -s tests -v
```

---

## License

Released under the [Apache License 2.0](LICENSE). All registered base model candidates and the optional FP8 teacher are Apache 2.0 (`gated=False`).
