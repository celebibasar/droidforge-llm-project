#!/usr/bin/env python3
"""Offline verification suite for DroidForge repository configs, contracts, and Colab Studio logic.

Runs cleanly with standard Python (no GPU, no Colab, no torch/transformers required) by executing
the pure-Python logic cells directly out of notebooks/DroidForge_Studio_Colab.ipynb.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "DroidForge_Studio_Colab.ipynb"
VERSIONS_PATH = REPO_ROOT / "configs" / "versions.json"
TOOLS_PATH = REPO_ROOT / "configs" / "agent_tools.json"
MODELFILE_PATH = REPO_ROOT / "ollama" / "Modelfile.template"
GITIGNORE_PATH = REPO_ROOT / ".gitignore"


def load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def get_code_cells(nb: dict) -> dict[str, str]:
    return {
        c["id"]: "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "code"
    }


def _install_lightweight_stubs() -> dict[str, types.ModuleType]:
    """Provides minimal pure-Python shims only when torch/numpy/scipy/trl/peft are absent locally."""
    originals: dict[str, types.ModuleType | None] = {}

    def _inject(name: str, mod: types.ModuleType) -> None:
        originals[name] = sys.modules.get(name)
        sys.modules[name] = mod

    if "numpy" not in sys.modules:
        try:
            import numpy  # noqa: F401
        except ImportError:
            import random as _rnd

            np_mod = types.ModuleType("numpy")

            class _Arr(list):
                def mean(self, axis=None):
                    if axis == 1:
                        return _Arr([sum(r) / len(r) for r in self])
                    return sum(self) / len(self) if len(self) else 0.0

                def __eq__(self, other):
                    return _Arr([1 if x == other else 0 for x in self])

                def __and__(self, other):
                    return _Arr([1 if (a and b) else 0 for a, b in zip(self, other)])

                def __getitem__(self, idx):
                    if isinstance(idx, list) and idx and isinstance(idx[0], list):
                        return _Arr([[super(_Arr, self).__getitem__(j) for j in row] for row in idx])
                    return super().__getitem__(idx)

            class _Rng:
                def __init__(self, seed=42):
                    self._r = _rnd.Random(seed)

                def integers(self, low, high, size):
                    rows, cols = size
                    return [[self._r.randrange(low, high) for _ in range(cols)] for _ in range(rows)]

                def permutation(self, n):
                    arr = list(range(n))
                    self._r.shuffle(arr)
                    return _Arr(arr)

                def shuffle(self, lst):
                    self._r.shuffle(lst)

            np_mod.float64 = float
            np_mod.asarray = lambda seq, dtype=None: _Arr([dtype(x) if dtype else x for x in seq])
            np_mod.sum = lambda seq: sum(seq)
            np_mod.mean = lambda seq: sum(seq) / len(seq) if len(seq) else 0.0
            np_mod.random = types.SimpleNamespace(
                seed=lambda s: None,
                default_rng=lambda s=42: _Rng(s),
            )

            def _percentile(arr, qs):
                s = sorted(arr)
                out = []
                for q in qs:
                    k = (len(s) - 1) * (q / 100.0)
                    f = math.floor(k)
                    c = math.ceil(k)
                    if f == c:
                        out.append(s[int(k)])
                    else:
                        out.append(s[f] * (c - k) + s[c] * (k - f))
                return out

            np_mod.percentile = _percentile
            _inject("numpy", np_mod)

    if "scipy" not in sys.modules:
        try:
            import scipy.stats  # noqa: F401
        except ImportError:
            scipy_mod = types.ModuleType("scipy")
            stats_mod = types.ModuleType("scipy.stats")

            def _binom_cdf(k: int, n: int, p: float = 0.5) -> float:
                return sum(math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(k + 1))

            def _binomtest(k: int, n: int, p: float = 0.5, alternative: str = "two-sided"):
                pval = min(1.0, 2.0 * _binom_cdf(min(k, n - k), n, p))
                return types.SimpleNamespace(pvalue=pval)

            def _chi2_sf(x: float, df: int = 1) -> float:
                # For df=1, chi2 survival function == erfc(sqrt(x / 2))
                return math.erfc(math.sqrt(max(x, 0.0) / 2.0))

            def _norm_cdf(z: float) -> float:
                return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

            stats_mod.binomtest = _binomtest
            stats_mod.chi2 = types.SimpleNamespace(sf=_chi2_sf)
            stats_mod.norm = types.SimpleNamespace(cdf=_norm_cdf)
            scipy_mod.stats = stats_mod
            _inject("scipy", scipy_mod)
            _inject("scipy.stats", stats_mod)

    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            torch_mod = types.ModuleType("torch")
            torch_mod.__version__ = "2.6.0-stub"
            torch_mod.long = int
            torch_mod.bfloat16 = "bfloat16"
            torch_mod.Tensor = type("Tensor", (), {})
            torch_mod.tensor = lambda data, dtype=None: data
            torch_mod.manual_seed = lambda s: None
            torch_mod.inference_mode = lambda: (lambda fn: fn)
            torch_mod.cuda = types.SimpleNamespace(
                is_available=lambda: False,
                empty_cache=lambda: None,
                ipc_collect=lambda: None,
            )
            torch_mod.nn = types.SimpleNamespace(Linear=type("Linear", (), {}))
            _inject("torch", torch_mod)

    for pkg_name, ver in [("transformers", "5.27.0"), ("peft", "0.15.0"), ("trl", "1.20.0")]:
        if pkg_name not in sys.modules:
            try:
                __import__(pkg_name)
            except ImportError:
                m = types.ModuleType(pkg_name)
                m.__version__ = ver
                if pkg_name == "transformers":
                    m.Trainer = object
                    m.TrainingArguments = object
                elif pkg_name == "peft":
                    m.LoraConfig = object
                    m.get_peft_model = lambda model, cfg: model
                elif pkg_name == "trl":
                    m.DPOConfig = object
                    m.DPOTrainer = object
                _inject(pkg_name, m)

    if "huggingface_hub" not in sys.modules:
        try:
            import huggingface_hub  # noqa: F401
        except ImportError:
            hf_mod = types.ModuleType("huggingface_hub")
            hf_mod.HfApi = object
            hf_mod.hf_hub_download = lambda *a, **k: ""
            hf_mod.login = lambda *a, **k: None
            _inject("huggingface_hub", hf_mod)

    if "datasets" not in sys.modules:
        try:
            import datasets  # noqa: F401
        except ImportError:
            ds_mod = types.ModuleType("datasets")
            ds_mod.Dataset = types.SimpleNamespace(from_list=lambda x: x)
            _inject("datasets", ds_mod)

    return originals


def exec_studio_namespace(tmp_root: Path) -> dict:
    """Executes the notebook's pure-Python definition cells in an isolated namespace."""
    _install_lightweight_stubs()
    nb = load_notebook()
    cells = get_code_cells(nb)

    ns: dict = {}
    # Patch paths to tmp_root so running cell 1 never touches /content or Drive
    os.environ["GRADLE_USER_HOME"] = "/content/gradle_home"
    exec(cells["sec0-control-panel"], ns)

    # Override runtime directories in namespace cleanly before running sec1+
    ns["STUDIO_DRIVE_ROOT"] = str(tmp_root / "DroidForge_Studio")
    ns["LOCAL_GRADLE_HOME"] = str(tmp_root / "gradle_home")
    ns["LOCAL_VERIFIER_DIR"] = str(tmp_root / "android_verifier")
    ns["LOCAL_AGENT_SANDBOX"] = str(tmp_root / "agent_eval_sandbox")
    # Use local repo files cleanly without network calls
    orig_cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        exec(cells["sec1-env-setup"], ns)
        for cid in [
            "sec2-model-registry",
            "sec3-gradle-verifier",
            "sec4-data-leakage",
            "sec5-normalizer-masker",
            "sec6-loader-agent",
            "sec7-eval-stats",
            "sec8-stage0-benchmark",
            "sec9-mod-b-alignment",
            "sec10-sft",
            "sec11-dpo-grpo",
            "sec12-final-eval-card",
            "sec13-export-publish",
            "sec14-self-improvement",
            "sec15-summary",
        ]:
            exec(cells[cid], ns)
    finally:
        os.chdir(orig_cwd)
    return ns


class TestRepoStructureAndConfigs(unittest.TestCase):
    def test_required_files_exist(self):
        required = [
            "README.md",
            "GEMINI.md",
            "LICENSE",
            ".gitignore",
            "configs/versions.json",
            "configs/agent_tools.json",
            "ollama/Modelfile.template",
            "benchmarks/README.md",
            "notebooks/DroidForge_Studio_Colab.ipynb",
        ]
        for rel in required:
            self.assertTrue((REPO_ROOT / rel).is_file(), f"Missing required file: {rel}")

    def test_gitignore_excludes_weights_and_secrets(self):
        gi = GITIGNORE_PATH.read_text(encoding="utf-8")
        for pat in [
            "*.safetensors",
            "*.gguf",
            "*.bin",
            "*.pt",
            "datasets/",
            "checkpoints/",
            "exports/",
            ".env",
            "*token*",
            "*secret*",
        ]:
            self.assertIn(pat, gi, f".gitignore must exclude {pat}")

    def test_versions_json_matches_2026_11_stack_and_ksp(self):
        cfg = json.loads(VERSIONS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(cfg["agp"], "9.5.1")
        self.assertEqual(cfg["kotlin"], "2.4.21")
        self.assertEqual(cfg["gradle"], "9.9.0")
        self.assertEqual(cfg["api"], 37)
        self.assertEqual(cfg["bom"], "2026.09.00")
        self.assertTrue(cfg["room_ksp_enabled"])
        self.assertTrue(cfg["hilt_ksp_enabled"])
        self.assertIn("androidx.room:room-compiler:2.8.5", cfg["ksp_processors"]["room"])
        self.assertIn("com.google.dagger:hilt-android-compiler:2.60.1", cfg["ksp_processors"]["hilt"])
        self.assertGreaterEqual(len(cfg["libs"]), 80)

    def test_agent_tools_json_has_all_six_tools(self):
        cfg = json.loads(TOOLS_PATH.read_text(encoding="utf-8"))
        names = [t["function"]["name"] for t in cfg["tools"]]
        self.assertEqual(
            names,
            ["list_files", "read_file", "search_code", "save_file", "edit_file", "run_gradle"],
        )
        for fam in ("qwen3_5", "qwen3_5_moe", "gemma4", "gemma4_unified", "mistral3"):
            self.assertIn(fam, cfg["family_wire_formats"])
            self.assertEqual(cfg["family_wire_formats"][fam]["arguments_python_type"], "dict")

    def test_readme_contains_open_in_colab_link(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(
            "https://colab.research.google.com/github/celebibasar/droidforge-llm-project/blob/main/notebooks/DroidForge_Studio_Colab.ipynb",
            readme,
        )


class TestNotebookContractsAndSyntax(unittest.TestCase):
    def test_notebook_nbformat_and_ast_parse_all_cells(self):
        nb = load_notebook()
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 20)
        for cid, src in get_code_cells(nb).items():
            ast.parse(src, filename=f"{cid}.py")

    def test_forbidden_apis_and_frameworks_absent(self):
        nb = load_notebook()
        cells = get_code_cells(nb)
        all_code = "\n".join(cells.values())

        # AST-level verification: forbidden keyword args & imports must NEVER appear in code
        forbidden_kwargs = {"warmup_ratio", "max_prompt_length"}
        forbidden_modules = {"unsloth", "deepseek"}
        for cid, src in cells.items():
            tree = ast.parse(src, filename=f"{cid}.py")
            for node in ast.walk(tree):
                if isinstance(node, ast.keyword) and node.arg in forbidden_kwargs:
                    self.fail(f"Forbidden keyword argument '{node.arg}' found in cell '{cid}'")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0].lower(), forbidden_modules)
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0].lower(), forbidden_modules)

        # Raw BF16 Qwen4-35B-A3B (without -FP8) must never appear
        raw_bf16_matches = re.findall(r"Qwen/Qwen4-35B-A3B(?!-FP8)", all_code)
        self.assertEqual(raw_bf16_matches, [], f"Forbidden raw BF16 Qwen4 reference found: {raw_bf16_matches}")
        self.assertNotIn("deepseek", all_code.lower())

        # Mandatory VRAM & Gradle settings present
        self.assertIn('os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"', all_code)
        self.assertIn('os.environ["GRADLE_USER_HOME"] = "/content/gradle_home"', all_code)
        self.assertIn("per_device_train_batch_size=1", all_code)
        self.assertIn("per_device_eval_batch_size=1", all_code)
        self.assertIn("eval_accumulation_steps=1", all_code)
        self.assertIn("prediction_loss_only=True", all_code)
        self.assertIn('optim="paged_adamw_8bit"', all_code)
        self.assertIn("model.config.text_config.use_cache", all_code)
        self.assertIn("enable_input_require_grads", all_code)
        self.assertIn("--offline", all_code)
        self.assertIn("TimeoutExpired", all_code)

    def test_single_click_defaults(self):
        nb = load_notebook()
        panel = get_code_cells(nb)["sec0-control-panel"]
        self.assertIn('PIPELINE_MODE = "auto_end_to_end"', panel)
        self.assertIn('BASE_MODEL = "AUTO_WINNER"', panel)
        self.assertIn("PUSH_TO_HUB = True", panel)
        self.assertIn('TEACHER_MODEL = "Qwen/Qwen4-35B-A3B-FP8"', panel)


class TestStudioCoreAlgorithms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.ns = exec_studio_namespace(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_teacher_guardrail_blocks_raw_bf16(self):
        validate = self.ns["validate_teacher_model"]
        self.assertEqual(validate("Qwen/Qwen4-35B-A3B-FP8"), "Qwen/Qwen4-35B-A3B-FP8")
        with self.assertRaises(ValueError):
            validate("Qwen/" + "Qwen4-35B-A3B")
        with self.assertRaises(ValueError):
            validate("deepseek-ai/DeepSeek-R1")

    def test_model_registry_covers_all_9_candidates_plus_teacher(self):
        reg = self.ns["MODEL_REGISTRY"]
        get_cands = self.ns["get_tier_candidates"]
        self.assertEqual(
            [s.model_id for s in get_cands("base")],
            [
                "Qwen/Qwen3.5-9B",
                "google/gemma-4-12B-it",
                "mistralai/Ministral-3-14B-Instruct-2512-BF16",
            ],
        )
        self.assertEqual(
            [s.model_id for s in get_cands("mini")],
            ["Qwen/Qwen3.5-4B", "google/gemma-4-E4B-it"],
        )
        self.assertEqual(
            [s.model_id for s in get_cands("pro", include_optional=False)],
            [
                "Qwen/Qwen3.8-27B",
                "mistralai/Devstral-Small-2-24B-Instruct-2512",
                "google/gemma-4-26B-A4B-it",
            ],
        )
        self.assertEqual(
            [s.model_id for s in get_cands("pro", include_optional=True)],
            [
                "Qwen/Qwen3.8-27B",
                "mistralai/Devstral-Small-2-24B-Instruct-2512",
                "google/gemma-4-26B-A4B-it",
                "Qwen/Qwen3.6-35B-A3B",
            ],
        )
        self.assertIn("Qwen/Qwen4-35B-A3B-FP8", reg)

    def test_load_strategy_resolver_on_95gb_gpu(self):
        reg = self.ns["MODEL_REGISTRY"]
        resolve = self.ns["resolve_load_strategy"]
        self.assertEqual(resolve(reg["Qwen/Qwen3.5-9B"], 95.0, True), "bf16_lora")
        self.assertEqual(resolve(reg["google/gemma-4-12B-it"], 95.0, True), "bf16_lora")
        self.assertEqual(resolve(reg["mistralai/Ministral-3-14B-Instruct-2512-BF16"], 95.0, True), "bf16_lora")
        self.assertEqual(resolve(reg["Qwen/Qwen3.8-27B"], 95.0, True), "bf16_lora")
        self.assertEqual(resolve(reg["google/gemma-4-26B-A4B-it"], 95.0, True), "bf16_lora")
        self.assertEqual(resolve(reg["mistralai/Devstral-Small-2-24B-Instruct-2512"], 95.0, True), "fp8_dequant_to_bf16")
        # 71.9 GB BF16 > 65% of 95 GB -> auto NF4 QLoRA
        self.assertEqual(resolve(reg["Qwen/Qwen3.6-35B-A3B"], 95.0, True), "qlora_nf4")
        self.assertEqual(resolve(reg["Qwen/Qwen4-35B-A3B-FP8"], 95.0, True), "native_fp8_inference")

    def test_dynamic_lora_discovery_protects_vision_ple_mtp_router_experts_and_clippable(self):
        reg = self.ns["MODEL_REGISTRY"]
        discover = self.ns["discover_lora_targets"]

        class FakeLinear:
            pass

        class Gemma4ClippableLinear:
            pass

        # 1. Mistral3 collision test: vision_tower also has q_proj/gate_proj!
        mistral_modules = [
            ("language_model.model.layers.0.self_attn.q_proj", FakeLinear()),
            ("language_model.model.layers.0.mlp.gate_proj", FakeLinear()),
            ("vision_tower.transformer.layers.0.attention.q_proj", FakeLinear()),
            ("vision_tower.transformer.layers.0.feed_forward.gate_proj", FakeLinear()),
            ("multi_modal_projector.linear_1", FakeLinear()),
            ("language_model.lm_head", FakeLinear()),
        ]
        m_targets = discover(mistral_modules, reg["mistralai/Ministral-3-14B-Instruct-2512-BF16"], (FakeLinear,))
        self.assertEqual(
            m_targets,
            [
                "language_model.model.layers.0.mlp.gate_proj",
                "language_model.model.layers.0.self_attn.q_proj",
            ],
        )

        # 2. Gemma 4 26B-A4B MoE test: router, experts, PLE, vision ClippableLinear all excluded; dense mlp.gate_proj kept
        gemma_moe_modules = [
            ("model.language_model.layers.0.self_attn.q_proj", FakeLinear()),
            ("model.language_model.layers.0.mlp.gate_proj", FakeLinear()),
            ("model.language_model.layers.0.mlp.down_proj", FakeLinear()),
            ("model.language_model.layers.0.router.proj", FakeLinear()),
            ("model.language_model.layers.0.experts.down_proj", FakeLinear()),
            ("model.language_model.layers.0.per_layer_model_projection.q_proj", FakeLinear()),
            ("model.vision_tower.encoder.layers.0.self_attn.q_proj", Gemma4ClippableLinear()),
            ("model.audio_tower.layers.0.self_attn.q_proj", FakeLinear()),
        ]
        g_targets = discover(gemma_moe_modules, reg["google/gemma-4-26B-A4B-it"], (FakeLinear,))
        self.assertEqual(
            g_targets,
            [
                "model.language_model.layers.0.mlp.down_proj",
                "model.language_model.layers.0.mlp.gate_proj",
                "model.language_model.layers.0.self_attn.q_proj",
            ],
        )

        # 3. Qwen 3.6 35B-A3B MoE test: mlp.gate & shared_expert_gate & experts & mtp & visual excluded;
        #    self_attn, linear_attn, and shared_expert.gate_proj KEPT!
        qwen_moe_modules = [
            ("model.language_model.layers.0.self_attn.q_proj", FakeLinear()),
            ("model.language_model.layers.0.linear_attn.in_proj_qkv", FakeLinear()),
            ("model.language_model.layers.0.linear_attn.out_proj", FakeLinear()),
            ("model.language_model.layers.0.mlp.shared_expert.gate_proj", FakeLinear()),
            ("model.language_model.layers.0.mlp.gate", FakeLinear()),
            ("model.language_model.layers.0.mlp.shared_expert_gate", FakeLinear()),
            ("model.language_model.layers.0.mlp.experts.down_proj", FakeLinear()),
            ("model.visual.blocks.0.attn.qkv", FakeLinear()),
            ("mtp.layers.0.self_attn.q_proj", FakeLinear()),
        ]
        q_targets = discover(qwen_moe_modules, reg["Qwen/Qwen3.6-35B-A3B"], (FakeLinear,))
        self.assertEqual(
            q_targets,
            [
                "model.language_model.layers.0.linear_attn.in_proj_qkv",
                "model.language_model.layers.0.linear_attn.out_proj",
                "model.language_model.layers.0.mlp.shared_expert.gate_proj",
                "model.language_model.layers.0.self_attn.q_proj",
            ],
        )

    def test_anti_leakage_exact_and_near_duplicate_detection(self):
        flt = self.ns["AntiLeakageFilter"](
            [
                "Build a Jetpack Compose LazyColumn with Room 2.8.5 PagingSource and Hilt ViewModel",
                "Migrate legacy Accompanist permissions to modern ActivityResultContracts in Compose",
            ],
            jaccard_threshold=0.80,
            ngram_n=5,
        )
        leaked_exact, r1 = flt.is_leaked("  build a jetpack compose lazycolumn with room 2.8.5 pagingsource and hilt viewmodel! ")
        self.assertTrue(leaked_exact)
        self.assertEqual(r1, "exact_sha256")

        leaked_near, r2 = flt.is_leaked("Build a Jetpack Compose LazyColumn with Room 2.8.5 PagingSource and Hilt ViewModel please")
        self.assertTrue(leaked_near)
        self.assertTrue(r2.startswith("jaccard_5gram"))

        clean, _ = flt.is_leaked("Write a Ktor 3.6.1 client using kotlinx.serialization for GitHub issues API")
        self.assertFalse(clean)

    def test_canonical_tool_normalizer_and_three_family_parsers(self):
        norm = self.ns["normalize_agent_messages"]
        parse = self.ns["parse_model_tool_calls"]

        raw_r10 = [
            {"role": "user", "content": "Fix the build error in MainViewModel.kt"},
            {"role": "assistant", "content": '<tool_call>{"name": "read_file", "arguments": "{\\"path\\": \\"app/MainViewModel.kt\\"}"}</tool_call>'},
            {"role": "user", "content": "<tool_response>1: class MainViewModel</tool_response>"},
            {"role": "assistant", "content": "Done."},
        ]
        out = norm(raw_r10)
        self.assertEqual(out[0]["role"], "system")
        self.assertEqual(out[2]["role"], "assistant")
        self.assertIsInstance(out[2]["tool_calls"][0]["function"]["arguments"], dict)
        self.assertEqual(out[2]["tool_calls"][0]["function"]["arguments"]["path"], "app/MainViewModel.kt")
        self.assertEqual(out[3]["role"], "tool")
        self.assertEqual(out[3]["name"], "read_file")

        # Qwen3.5 XML format
        q_calls = parse(
            "<tool_call>\n<function=edit_file>\n<parameter=path>\napp/Foo.kt\n</parameter>\n<parameter=target>\nval x = 1\n</parameter>\n<parameter=replacement>\nval x = 2\n</parameter>\n</function>\n</tool_call>",
            "qwen3_5",
        )
        self.assertEqual(q_calls[0]["name"], "edit_file")
        self.assertEqual(q_calls[0]["arguments"]["path"], "app/Foo.kt")

        # Gemma 4 native format
        g_calls = parse('<|tool_call>call:read_file{path:<|"|>app/App.kt<|"|>,start_line:10}<tool_call|>', "gemma4")
        self.assertEqual(g_calls[0]["name"], "read_file")
        self.assertEqual(g_calls[0]["arguments"]["path"], "app/App.kt")
        self.assertEqual(g_calls[0]["arguments"]["start_line"], 10)

        # Mistral 3 / Devstral-2 native format
        m_calls = parse('[TOOL_CALLS]run_gradle[ARGS]{"task": ":app:compileDebugKotlin", "offline": true}</s>', "mistral3")
        self.assertEqual(m_calls[0]["name"], "run_gradle")
        self.assertEqual(m_calls[0]["arguments"]["task"], ":app:compileDebugKotlin")
        self.assertTrue(m_calls[0]["arguments"]["offline"])

    def test_universal_loss_masking_for_repair_and_gemma4_agent_trajectories(self):
        compute_spans = self.ns["compute_supervised_char_spans"]

        # 1. Multi-turn repair (r7/r8): ONLY final corrected assistant response supervised!
        def render_qwen(msgs):
            parts = []
            for m in msgs:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            return "".join(parts)

        repair_msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Write Room DAO"},
            {"role": "assistant", "content": "BROKEN_FIRST_ATTEMPT"},
            {"role": "user", "content": "Checking your answer found error X"},
            {"role": "assistant", "content": "FIXED_FINAL_CODE"},
        ]
        full_r, spans_r = compute_spans(repair_msgs, render_qwen, mask_mode="last_assistant_only")
        supervised_r = "".join(full_r[s:e] for s, e in spans_r)
        self.assertIn("FIXED_FINAL_CODE", supervised_r)
        self.assertNotIn("BROKEN_FIRST_ATTEMPT", supervised_r)
        self.assertNotIn("Checking your answer", supervised_r)

        # 2. Multi-turn Gemma 4 Agent trajectory (r10): ALL assistant + tool_call turns supervised,
        #    while embedded <|tool_response>...<tool_response|> MUST be masked out!
        def render_gemma4(msgs):
            out = []
            i = 0
            while i < len(msgs):
                m = msgs[i]
                if m["role"] == "system":
                    out.append(f"<|turn>system\n{m['content']}<turn|>\n")
                elif m["role"] == "user":
                    out.append(f"<|turn>user\n{m['content']}<turn|>\n")
                elif m["role"] == "assistant":
                    chunk = "<|turn>model\n"
                    if m.get("tool_calls"):
                        for tc in m["tool_calls"]:
                            chunk += f"<|tool_call>call:{tc['function']['name']}{{}}<tool_call|>"
                        # Forward-embed following tool messages just like Gemma 4 canonical jinja!
                        j = i + 1
                        while j < len(msgs) and msgs[j]["role"] == "tool":
                            chunk += f"<|tool_response>response:{msgs[j]['name']}{{{msgs[j]['content']}}}<tool_response|>"
                            j += 1
                        i = j - 1
                    chunk += m.get("content", "") + "<turn|>\n"
                    out.append(chunk)
                i += 1
            return "".join(out)

        agent_msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Fix Foo.kt"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "SECRET_TOOL_OUTPUT_MASK_ME"},
            {"role": "assistant", "content": "ALL_FIXED_NOW"},
        ]
        full_a, spans_a = compute_spans(agent_msgs, render_gemma4, mask_mode="all_assistant_turns")
        supervised_a = "".join(full_a[s:e] for s, e in spans_a)
        self.assertIn("<|tool_call>call:read_file{}<tool_call|>", supervised_a)
        self.assertIn("ALL_FIXED_NOW", supervised_a)
        self.assertNotIn("SECRET_TOOL_OUTPUT_MASK_ME", supervised_a)
        self.assertNotIn("<|tool_response>", supervised_a)
        self.assertNotIn("Fix Foo.kt", supervised_a)

    def test_mod_b_english_compliance_detector(self):
        chk = self.ns["check_mod_b_english_compliance"]
        en_reply = (
            "Here is the offline-first Room 2.8.5 repository.\n"
            "```kotlin\n"
            "@Dao interface NoteDao { @Query(\"SELECT * FROM notes\") fun observeAll(): Flow<List<NoteEntity>> }\n"
            "// UI label inside string literal is allowed: \"Notlarım\"\n"
            "```"
        )
        self.assertTrue(chk(en_reply)["compliant"])

        tr_reply = "Aşağıdaki örnekte Room 2.8.5 kullanarak veritabanı sınıfı oluşturuyoruz."
        self.assertFalse(chk(tr_reply)["compliant"])

    def test_gradle_error_classifier_and_auto_imports(self):
        classify = self.ns["classify_gradle_output"]
        auto_imp = self.ns["apply_auto_imports"]

        self.assertEqual(classify("e: [ksp] [Dagger/MissingBinding] Foo cannot be provided")["category"], "hilt_ksp")
        self.assertEqual(classify("e: [ksp] androidx.room.Dao: Not sure how to convert cursor")["category"], "room_ksp")
        self.assertEqual(classify("e: file:///Candidate.kt:4:10 Unresolved reference 'StateFlow'")["category"], "unresolved_reference")
        self.assertEqual(classify("timeout", timed_out=True)["category"], "timeout")

        patched, added = auto_imp(
            "package com.example\n\nclass Vm { val s: StateFlow<Int>? = null }",
            ["e: Unresolved reference 'StateFlow'"],
            {"StateFlow": "kotlinx.coroutines.flow.StateFlow"},
        )
        self.assertEqual(added, ["kotlinx.coroutines.flow.StateFlow"])
        self.assertIn("import kotlinx.coroutines.flow.StateFlow", patched)

    def test_agent_sandbox_path_traversal_and_edits(self):
        Sandbox = self.ns["AndroidStudioAgentSandbox"]
        with tempfile.TemporaryDirectory() as td:
            sb = Sandbox(Path(td))
            self.assertTrue(sb.execute_tool("save_file", {"path": "app/Main.kt", "content": "val x = 1\n"}).startswith("OK:"))
            self.assertIn("app/Main.kt", sb.execute_tool("list_files", {}))
            self.assertIn("1: val x = 1", sb.execute_tool("read_file", {"path": "app/Main.kt"}))
            self.assertIn("app/Main.kt:1:", sb.execute_tool("search_code", {"query": "val x"}))
            self.assertTrue(sb.execute_tool("edit_file", {"path": "app/Main.kt", "target": "val x = 1", "replacement": "val x = 2"}).startswith("OK:"))
            self.assertIn("val x = 2", sb.execute_tool("read_file", {"path": "app/Main.kt"}))
            # Path traversal MUST be blocked
            err = sb.execute_tool("read_file", {"path": "../../etc/passwd"})
            self.assertTrue(err.startswith("ERROR:"))
            self.assertEqual(sb.escape_attempts, 1)

    def test_bootstrap_mcnemar_winner_selection_and_quality_gate(self):
        bci = self.ns["bootstrap_ci"]
        mcnemar = self.ns["paired_mcnemar_test"]
        select_winner = self.ns["select_tier_winner"]
        gate = self.ns["evaluate_release_quality_gate"]

        ci = bci([1] * 70 + [0] * 30, n_resamples=500, seed=42)
        self.assertAlmostEqual(ci["mean"], 0.70, places=4)
        self.assertLess(ci["ci_low"], ci["mean"])
        self.assertGreater(ci["ci_high"], ci["mean"])

        # Significant gain: 15 gains, 1 regression -> p < 0.001
        a = [1] * 50 + [0] * 50
        b = [1] * 49 + [0] + [1] * 15 + [0] * 35
        mc = mcnemar(a, b)
        self.assertEqual(mc["gains_b_only"], 15)
        self.assertEqual(mc["regressions_a_only"], 1)
        self.assertEqual(mc["method"], "exact_binomial")
        self.assertTrue(mc["significant_005"])

        # Winner selection using new Stage 0 formula: 0.40*auto_import + 0.35*pass_after_1_repair + 0.25*kotlin_humaneval
        score_fn = self.ns["compute_candidate_composite_score"]
        s_qwen = score_fn({"pass_at_1": 0.04, "pass_at_1_auto_import": 0.30, "pass_after_1_repair": 0.50, "kotlin_humaneval": 0.80})
        self.assertAlmostEqual(s_qwen, 0.40 * 0.30 + 0.35 * 0.50 + 0.25 * 0.80, places=6)

        w = select_winner([
            {"model_id": "Qwen/Qwen3.5-9B", "metrics": {"pass_at_1": 0.05, "pass_at_1_auto_import": 0.28, "pass_after_1_repair": 0.46, "kotlin_humaneval": 0.72, "tokens_per_sec": 30.0}},
            {"model_id": "google/gemma-4-12B-it", "metrics": {"pass_at_1": 0.04, "pass_at_1_auto_import": 0.34, "pass_after_1_repair": 0.54, "kotlin_humaneval": 0.76, "tokens_per_sec": 24.0}},
        ])
        self.assertEqual(w["winner_model_id"], "google/gemma-4-12B-it")

        # Quality Gate PASS and FAIL + v2 regression block
        good = {"pass_at_1": 0.71, "pass_at_1_current": 0.69, "agent_compile_pass": 0.55, "kotlin_humaneval": 0.70, "mod_b_en_compliance": 1.0}
        passed, _, _ = gate(good, "base")
        self.assertTrue(passed)

        bad_modb = {**good, "mod_b_en_compliance": 0.90}
        passed2, _, msg2 = gate(bad_modb, "base")
        self.assertFalse(passed2)
        self.assertIn("mod_b_en_compliance", msg2)

        # v2 regression vs v1 must FAIL gate even if above v1 floor
        prev = {**good, "pass_at_1": 0.75}
        passed3, _, msg3 = gate(good, "base", prev_metrics=prev)
        self.assertFalse(passed3)
        self.assertIn("non_regression_vs_prev_release", msg3)

    def test_modelfile_and_model_card_render(self):
        render_mf = self.ns["render_modelfile"]
        render_card = self.ns["render_hf_model_card"]
        spec = self.ns["MODEL_REGISTRY"]["Qwen/Qwen3.5-9B"]

        mf = render_mf(MODELFILE_PATH.read_text(encoding="utf-8"), "DroidForge-v1-Q4_K_M-imat.gguf", spec, "base", "v1")
        self.assertNotIn("{{", mf)
        self.assertIn("FROM ./DroidForge-v1-Q4_K_M-imat.gguf", mf)
        self.assertIn('PARAMETER stop "<|im_end|>"', mf)

        fake_eval = {
            "grpo_enabled": False,
            "final_eval": {
                "metrics": {"pass_at_1": 0.72},
                "eval_368": {
                    "pass_at_1": {"mean": 0.72, "ci_low": 0.67, "ci_high": 0.76},
                    "pass_at_1_current": {"mean": 0.70, "ci_low": 0.65, "ci_high": 0.75},
                    "pass_at_1_auto_import": {"mean": 0.76, "ci_low": 0.71, "ci_high": 0.80},
                    "pass_at_1_repair_2r": {"mean": 0.86, "ci_low": 0.82, "ci_high": 0.90},
                    "error_histogram": {"unresolved_reference": 18, "hilt_ksp": 4},
                },
                "eval_agent": {"agent_compile_pass": {"mean": 0.58, "ci_low": 0.50, "ci_high": 0.66}, "tool_call_valid_rate": 0.96},
                "eval_humaneval": {"kotlin_humaneval": {"mean": 0.73, "ci_low": 0.66, "ci_high": 0.80}},
                "eval_mod_b": {"mod_b_en_compliance": {"mean": 1.0, "ci_low": 1.0, "ci_high": 1.0}},
            },
            "quality_gate_checks": [{"check": "pass_at_1", "actual": 0.72, "threshold": 0.68, "passed": True}],
            "comparisons": {},
        }
        card_pass = render_card(fake_eval, spec, "base", "v1", gate_passed=True)
        self.assertIn("base_model: Qwen/Qwen3.5-9B", card_pass)
        self.assertNotIn("DRAFT MODEL CARD", card_pass)

        card_draft = render_card(fake_eval, spec, "base", "v1", gate_passed=False)
        self.assertIn("DRAFT MODEL CARD", card_draft)

    def test_stage_manager_idempotency_and_template_project_ksp(self):
        StageManager = self.ns["StageManager"]
        GradleVerifier = self.ns["GradleVerifier"]
        dedupe_expand = self.ns["dedupe_split_and_expand_weights"]
        versions_cfg = self.ns["VERSIONS_CFG"]

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. StageManager reload persistence across Colab reconnects
            sm1 = StageManager(td_path / "stage_state.json")
            self.assertFalse(sm1.is_done("sft_merged", "fp_abc"))
            sm1.mark_done("sft_merged", "fp_abc", {"epochs": 2})
            sm2 = StageManager(td_path / "stage_state.json")
            self.assertTrue(sm2.is_done("sft_merged", "fp_abc"))
            self.assertFalse(sm2.is_done("sft_merged", "fp_different"))

            # 2. Gradle template project includes Room KSP + Hilt KSP + test libs + 2026-11 versions
            gv = GradleVerifier(td_path / "verifier", versions_cfg, timeout_sec=60)
            gv._write_template_project()
            app_gradle = (td_path / "verifier" / "app" / "build.gradle.kts").read_text(encoding="utf-8")
            self.assertIn("compileSdk = 37", app_gradle)
            self.assertIn('buildToolsVersion = "37.0.0"', app_gradle)
            self.assertIn('ksp("androidx.room:room-compiler:2.8.5")', app_gradle)
            self.assertIn('ksp("com.google.dagger:hilt-android-compiler:2.60.1")', app_gradle)
            self.assertIn('id("com.google.dagger.hilt.android")', app_gradle)
            # ALL test libs must be in implementation(...) (zero testImplementation) so :app:compileDebugKotlin compiles test answers
            self.assertNotIn("testImplementation", app_gradle)
            for req_dep in [
                'implementation("junit:junit:4.13.2")',
                'implementation("org.jetbrains.kotlin:kotlin-test:2.4.21")',
                'implementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.11.0")',
                'implementation("androidx.test:core-ktx:1.7.0")',
                'implementation("androidx.test:runner:1.7.0")',
                'implementation("androidx.test:rules:1.7.0")',
                'implementation("androidx.test.ext:junit-ktx:1.3.0")',
                'implementation("androidx.room:room-testing:2.8.5")',
                'implementation("androidx.work:work-testing:2.12.0")',
                'implementation("androidx.navigation:navigation-testing:2.10.2")',
                'implementation("androidx.paging:paging-testing:3.5.3")',
                'implementation("com.google.dagger:hilt-android-testing:2.60.1")',
                'implementation("io.mockk:mockk:1.14.12")',
                'implementation("app.cash.turbine:turbine:1.2.1")',
                'implementation("org.robolectric:robolectric:4.17")',
                'implementation("com.google.truth:truth:1.4.5")',
            ]:
                self.assertIn(req_dep, app_gradle, f"Missing implementation test dep: {req_dep}")
            # TemplateApp stays plain Application() so Hilt KSP validates annotations without false MissingBinding fails
            tmpl_app = (td_path / "verifier" / "app" / "src" / "main" / "java" / "com" / "droidforge" / "eval" / "TemplateApp.kt").read_text(encoding="utf-8")
            self.assertNotIn("@HiltAndroidApp", tmpl_app)
            self.assertTrue(hasattr(gv, "run_smoke_self_test"))

            # 3. Weighted oversampling happens ONLY on train split, never duplicating val
            rows = [
                {
                    "primary_prompt": f"Android question {i}",
                    "messages": [{"role": "user", "content": f"Android question {i}"}, {"role": "assistant", "content": f"Answer {i}"}],
                    "weight": 3 if i % 5 == 0 else 1,
                }
                for i in range(50)
            ]
            # Add duplicate row that must be deduplicated first
            rows.append(dict(rows[0]))
            train_r, val_r = dedupe_expand(rows, val_fraction=0.10, seed=42)
            self.assertEqual(len(val_r), 5)
            self.assertGreater(len(train_r), 45)
            val_prompts = {r["primary_prompt"] for r in val_r}
            train_prompts = {r["primary_prompt"] for r in train_r}
            self.assertTrue(val_prompts.isdisjoint(train_prompts))

    def test_r5_eval_368_filter_balanced_subset_and_multifile_kotlin_extractor(self):
        filter_368 = self.ns["filter_r5_teacher_eval_368"]
        select_subset = self.ns["select_balanced_eval_subset"]
        extract_files = self.ns["extract_kotlin_files"]
        fmt_fail = self.ns["format_failure_diagnostic"]

        # 1. Simulate 1200 raw r5/teacher_eval.json records where exactly 368 have an ok attempt
        raw_1200 = [
            {
                "id": f"r5_{i:04d}",
                "prompt": f"Android question {i}",
                "category": ["compose", "room", "hilt", "coroutines"][i % 4],
                "attempts": [{"ok": True}] if i < 368 else [{"ok": False}],
            }
            for i in range(1200)
        ]
        filtered = filter_368(raw_1200, max_items=400)
        self.assertEqual(len(filtered), 368)

        # 2. Balanced Stage 0 subset (60 questions) preserves proportional category coverage deterministically
        sub_a = select_subset(filtered, limit=60, seed=42)
        sub_b = select_subset(filtered, limit=60, seed=42)
        self.assertEqual(len(sub_a), 60)
        self.assertEqual([r["id"] for r in sub_a], [r["id"] for r in sub_b])
        cats = {r["category"] for r in sub_a}
        self.assertEqual(cats, {"compose", "room", "hilt", "coroutines"})

        # 3. Multi-block Kotlin extractor skips Gradle DSL blocks & separates multi-file imports cleanly
        llm_reply = (
            "Add dependencies first:\n"
            "```kotlin\n"
            "dependencies {\n"
            "    implementation(\"androidx.room:room-ktx:2.8.5\")\n"
            "}\n"
            "```\n"
            "Entity file:\n"
            "```kotlin\n"
            "package com.example.notes\n"
            "import androidx.room.Entity\n"
            "@Entity data class Note(val id: Long)\n"
            "```\n"
            "DAO file:\n"
            "```kotlin\n"
            "import androidx.room.Dao\n"
            "@Dao interface NoteDao\n"
            "```\n"
        )
        kt_files = extract_files(llm_reply)
        self.assertEqual(len(kt_files), 2)
        self.assertEqual(kt_files[0][0], "Candidate_0.kt")
        self.assertEqual(kt_files[1][0], "Candidate_1.kt")
        self.assertNotIn("dependencies {", kt_files[0][1])
        # Second block inherits primary package com.example.notes cleanly
        self.assertTrue(kt_files[1][1].startswith("package com.example.notes"))

        # 4. EVAL_SUFFIX & failure diagnostic formatting verified
        self.assertIn("```kotlin", self.ns["EVAL_SUFFIX"])
        diag_str = fmt_fail(
            1, "r5_0001", "Write Room DAO", kt_files,
            {"category": "unresolved_reference", "error_lines": ["e: Unresolved reference 'Flow'"]},
            llm_reply,
        )
        self.assertIn("[Eval Failure #1]", diag_str)
        self.assertIn("Unresolved reference 'Flow'", diag_str)


if __name__ == "__main__":
    unittest.main()
