# DroidForge

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/celebibasar/droidforge-llm-project/blob/main/notebooks/DroidForge_Studio_Colab.ipynb)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-celebibasar-yellow.svg)](https://huggingface.co/celebibasar)

**DroidForge** is a 100% independent, Apache 2.0 open-source **Android & Kotlin Coding + Android Studio Multi-File Agent LLM family** and a self-contained single-notebook **Data Factory + Training + Evaluation + GGUF Export Studio** built for **Google Colab 95 GB GPU** (`Runtime → Run all`).

Built from scratch with **pure Hugging Face** (`transformers>=5.27`, `peft`, `trl>=1.20`, `accelerate`, `bitsandbytes`, `datasets`) — **no Unsloth, no DeepSeek, zero legacy dataset dependencies, and zero external paid APIs**.

---

## Model Family (3 Tiers · December 2026 Apache 2.0 Base Candidates)

All three flagship tiers share the exact same clean-slate compiler-verified gold corpus (`celebibasar/DroidForge-Dataset`), frozen `DroidForge-Bench`, local SSD Gradle verifier, and single Colab notebook — switched strictly via `ACTIVE_TIER`. Each tier is engineered for **single-shot peak quality** (no `v1 → v2 → v3` churn):

| Tier (`ACTIVE_TIER`) | Target Use Case | Registered Base Candidates (`Apache 2.0`, `gated=False`) | Hugging Face Repos |
|---|---|---|---|
| **`mini`** — **DroidForge-Mini** | Fast local Android Studio agent on laptops / consumer GPUs | `Qwen/Qwen3.5-4B` · `google/gemma-4-E4B-it` | [`celebibasar/DroidForge-Mini`](https://huggingface.co/celebibasar/DroidForge-Mini) · [`-GGUF`](https://huggingface.co/celebibasar/DroidForge-Mini-GGUF) |
| **`base`** — **DroidForge** | Flagship daily Android/Kotlin coding & multi-file agent | `Qwen/Qwen3.5-9B` · `google/gemma-4-12B-it` · `mistralai/Ministral-3-14B-Instruct-2512-BF16` | [`celebibasar/DroidForge`](https://huggingface.co/celebibasar/DroidForge) · [`-GGUF`](https://huggingface.co/celebibasar/DroidForge-GGUF) |
| **`pro`** — **DroidForge-Pro** | Maximum multi-file SWE agent & deep refactoring | `Qwen/Qwen3.8-27B` · `mistralai/Devstral-Small-2-24B-Instruct-2512` · `google/gemma-4-26B-A4B-it` *(optional fast MoE: `Qwen/Qwen3.6-35B-A3B`)* | [`celebibasar/DroidForge-Pro`](https://huggingface.co/celebibasar/DroidForge-Pro) · [`-GGUF`](https://huggingface.co/celebibasar/DroidForge-Pro-GGUF) |

- **Data Factory Teacher (local inference-only, isolated `vLLM` FP8 server):** Defaults to **`Qwen/Qwen3.6-35B-A3B-FP8`** (37.5 GB native FP8, 35B MoE / 3B active, ~55 GB KV headroom on 95 GB GPU, zero remote-code/PLE overhead), with dropdown options for `Qwen/Qwen3.8-27B-FP8` (30.9 GB), `Qwen/Qwen3-Coder-Next-FP8` (80.4 GB), `Qwen/Qwen4-35B-A3B-FP8` (60.2 GB), and `google/gemma-4-31B-it` (62.5 GB BF16). Oversized raw BF16 checkpoints (114 GB `Qwen4-35B-A3B`, 159 GB `Qwen3-Coder-Next`) and silent CPU offloading are hard-blocked by runtime assertions.
- **Open-Source Dataset Repo:** [`celebibasar/DroidForge-Dataset`](https://huggingface.co/datasets/celebibasar/DroidForge-Dataset) (6,000 compiler-verified SFT/Repair + 2,500 sandbox-verified Multi-File Agent + 1,500 compiler-verified DPO + frozen `DroidForge-Bench` 300 Compile / 50 Agent).

---

## Core Capabilities

### 1. Clean-Slate DroidForge Data Factory (`Stage -1`)
- **Official Apache-2.0 OSS Seed Mining:** Shallow-clones `android/nowinandroid`, `android/architecture-samples`, `android/compose-samples`, and `android/snippets` to derive realistic senior Android architecture & multi-file refactoring scenarios.
- **Self-Bootstrapped Local Stack Index:** Extracts both `jar_facts_index.json` and `import_map.json` directly from our own warm SSD Gradle cache (`2026-11-08` JARs/AARs + `android.jar`) — zero external dataset/repo coupling.
- **Benchmark-First Zero Leakage:** Freezes **`DroidForge-Bench`** (`300` teacher-verified Compile + `50` sandbox-verified Multi-File Agent tasks) and locks `AntiLeakageFilter` (SHA-256 + 5-gram Jaccard `>= 0.85`) **before** generating any training example.
- **Compiler- & Sandbox-Verified Gold Corpus:** Every SFT/Repair row compiles cleanly against Room KSP `2.8.5` + Hilt KSP `2.60.1` + AndroidX Hilt KSP `1.4.0` (zero deprecations, Mod B English, `hygiene_v3`); every Agent trajectory runs inside real multi-file workspaces ending in `BUILD SUCCESSFUL`; every DPO pair contrasts a real compiler-failing/deprecated attempt against its KSP-verified fix.

### 2. Target Modern Android & Kotlin Stack (`2026-11-08`)
Configured in [`configs/versions.json`](configs/versions.json):
- **AGP `9.5.1`** (built-in Kotlin), **Kotlin `2.4.21`**, **Gradle `9.9.0`**, **`compileSdk 37`**, **Compose BOM `2026.09.00`**
- **KSP `2.3.13`** with **Room KSP (`2.8.5`)**, **Hilt KSP (`2.60.1`)**, and **AndroidX Hilt KSP (`1.4.0`)** active in `:app:compileDebugKotlin`
- Navigation 3 (`1.2.1`), Lifecycle (`2.11.0`), Paging (`3.5.3`), WorkManager (`2.12.0`), DataStore (`1.3.0`), CameraX (`1.6.2`), Media3 (`1.11.1`), Retrofit (`3.0.0`), OkHttp (`5.5.1`), Ktor (`3.6.1`), Coil 3 (`3.6.3`), Coroutines (`1.11.0`), Serialization (`1.12.0`), plus full testing stack (JUnit 4, `kotlinx-coroutines-test`, Turbine, MockK, Truth, Robolectric).

### 3. Android Studio Multi-File Agent & Mod B Language Policy
- **6 Canonical Tools ([`configs/agent_tools.json`](configs/agent_tools.json)):** `list_files`, `read_file`, `search_code`, `save_file`, `edit_file`, `run_gradle` with native 3-family wire/stop contracts (Qwen 3.5/3.6/3.8 XML, Gemma 4 `<|tool_call>` + `<|tool_response>` stop token, Mistral 3 9-char `tool_call_id` + `[CALL_ID]`/`[ARGS]`).
- **Mod B Bilingual Alignment:** Understands **English and Turkish** prompts; outputs **100% English** explanations, Kotlin code, identifiers, comments, and tool-call arguments (~4.5% verified EN first-user prompts translated to Turkish on local GPU with zero extra compile cost).

### 4. Single-Click Idempotent Studio (`Runtime → Run all`)
Open [`notebooks/DroidForge_Studio_Colab.ipynb`](notebooks/DroidForge_Studio_Colab.ipynb) in Colab, set `HF_TOKEN` in Colab Secrets, and click **`Runtime → Run all`** with defaults (`PIPELINE_MODE="auto_end_to_end"`, `BASE_MODEL="AUTO_WINNER"`, `PUSH_TO_HUB=True`, `ENABLE_GRPO=True`):

```mermaid
flowchart LR
    F["Stage -1: Clean-Slate Data Factory<br/>OSS Repos + Qwen4-FP8 + Gradle/Sandbox<br/>(6k SFT / 2.5k Agent / 1.5k DPO + Bench)"] --> A["Stage 0: Tier Candidate<br/>Benchmark -> winner.json"]
    A --> B["Stage 1: Data Hygiene<br/>(hygiene_v3) + Mod B Alignment"]
    B --> C["Stage 2: Clean-Base SFT<br/>(3-Tier Profile, VL/PLE/Router Frozen)"]
    C --> D["Stage 3: Compiler-Verified DPO<br/>-> Compiler-Reward GRPO"]
    D --> E["Stage 4: DroidForge-Bench (300+50)<br/>+ Kotlin HumanEval (161) + McNemar"]
    E --> G{"Release Quality<br/>Gate"}
    G -- "PASS" --> H["imatrix GGUF (Q4_K_M/IQ4_XS/Q5_K_M)<br/>+ Modelfile + Auto Model Card -> HF"]
    G -- "FAIL" --> I["Block HF Push;<br/>Save Report + Draft Card to Drive"]
```

Every dataset row, benchmark item, and training stage persists atomically under `Drive/DroidForge_Studio/`. If Colab disconnects during multi-session Data Factory synthesis or training, simply run **`Runtime → Run all`** again to resume cleanly. Use `PIPELINE_MODE="build_dataset"` to run only the Data Factory first, or `PIPELINE_MODE="publish_only"` to retry HF upload after setting `HF_TOKEN`.

---

## Quick Start: Local Inference with Ollama & Android Studio

### 1. Run with Ollama
Download your preferred `imatrix` GGUF quant from `celebibasar/DroidForge-GGUF` (recommended: `Q4_K_M` balanced, `IQ4_XS` ultra-compact, `Q5_K_M` desktop high-precision):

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
Point any OpenAI-compatible local IDE agent plugin (Continue, Cline, Roo Code, or custom Android Studio agent bridge) at Ollama (`http://localhost:11434/v1`) with `num_ctx 16384` (`mini`/`base`) or `32768` (`pro`) and [`configs/agent_tools.json`](configs/agent_tools.json).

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
│   └── agent_tools.json                   # Android Studio Agent JSON tool schemas & family wire contracts
├── ollama/
│   └── Modelfile.template                 # Parameterized Ollama Modelfile template (Mod B)
├── benchmarks/
│   └── README.md                          # DroidForge-Bench, Bootstrap CI, McNemar & Quality Gate spec
├── notebooks/
│   └── DroidForge_Studio_Colab.ipynb      # Single-click clean-slate Data Factory & Training Studio
└── tests/
    └── test_studio_logic.py               # Offline syntax, contract lint & core logic test suite
```

---

## Local Verification

```bash
python3 -m unittest discover -s tests -v
```

---

## License

Released under the [Apache License 2.0](LICENSE). All registered base model candidates, the Data Factory FP8 teacher, and all OSS Android seed repositories are Apache 2.0 (`gated=False`).
