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

                def choice(self, n, size=1, replace=False):
                    pop = list(range(n)) if isinstance(n, int) else list(n)
                    if replace:
                        return [self._r.choice(pop) for _ in range(size)]
                    return self._r.sample(pop, k=size)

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
            "sec7b-data-factory",
            "sec8-stage0-benchmark",
            "sec9-mod-b-alignment",
            "sec10-sft",
            "sec11-dpo-grpo",
            "sec12-final-eval-card",
            "sec13-export-publish",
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
            fmt = cfg["family_wire_formats"][fam]
            self.assertEqual(fmt["arguments_python_type"], "dict")
            self.assertIn("tool_stop_tokens", fmt)
        for gfam in ("gemma4", "gemma4_unified"):
            self.assertIn("<|tool_response>", cfg["family_wire_formats"][gfam]["tool_stop_tokens"])
        mfmt = cfg["family_wire_formats"]["mistral3"]
        self.assertEqual(mfmt["tool_call_id_regex"], r"^[A-Za-z0-9]{9}$")
        self.assertEqual(mfmt["call_id_tag"], "[CALL_ID]")
        self.assertEqual(mfmt["args_tag"], "[ARGS]")

    def test_markdown_docs_structure_links_and_tables(self):
        for rel in ("README.md", "GEMINI.md", "benchmarks/README.md"):
            doc_path = REPO_ROOT / rel
            txt = doc_path.read_text(encoding="utf-8")
            lines = txt.splitlines()

            # Balanced code fences
            fences = re.findall(r"^[ \t]*```", txt, flags=re.MULTILINE)
            self.assertEqual(len(fences) % 2, 0, f"Unbalanced code fences in {rel}")

            # Balanced inline backticks outside fences, zero trailing whitespace, consistent table columns
            in_fence = False
            in_table = False
            expected_cols = 0
            for ln_no, ln in enumerate(lines, 1):
                self.assertFalse(ln.endswith((" ", "\t")), f"Trailing whitespace at {rel}:{ln_no}")
                if re.match(r"^[ \t]*```", ln):
                    in_fence = not in_fence
                    in_table = False
                    continue
                if in_fence:
                    continue
                self.assertEqual(ln.count("`") % 2, 0, f"Unbalanced backticks at {rel}:{ln_no}: {ln}")
                stripped = ln.strip()
                if stripped.startswith("|") and stripped.endswith("|"):
                    cols = len(stripped.split("|")[1:-1])
                    if not in_table:
                        in_table = True
                        expected_cols = cols
                    else:
                        self.assertEqual(cols, expected_cols, f"Table column mismatch at {rel}:{ln_no}")
                else:
                    in_table = False
                    expected_cols = 0

            # Relative markdown link targets exist
            for label, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", txt):
                if target.startswith(("http://", "https://", "#")):
                    continue
                target_path = target.split("#", 1)[0]
                resolved = (doc_path.parent / target_path).resolve()
                self.assertTrue(resolved.exists(), f"Broken relative link [{label}]({target}) in {rel}")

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
        self.assertIn('TEACHER_MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"', panel)
        self.assertIn('TEACHER_INFERENCE_ENGINE = "vllm_local"', panel)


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
        for ok_teacher in (
            "Qwen/Qwen3.6-35B-A3B-FP8",
            "Qwen/Qwen3.8-27B-FP8",
            "Qwen/Qwen3-Coder-Next-FP8",
            "Qwen/Qwen4-35B-A3B-FP8",
            "google/gemma-4-31B-it",
        ):
            self.assertEqual(validate(ok_teacher), ok_teacher)
        for bad_teacher in (
            "Qwen/" + "Qwen4-35B-A3B",
            "Qwen/" + "Qwen3-Coder-Next",
            "deepseek-ai/DeepSeek-R1",
            "meta-llama/Llama-3-70B",
        ):
            with self.assertRaises(ValueError):
                validate(bad_teacher)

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
        for t_id in self.ns["ALLOWED_TEACHER_MODELS"]:
            self.assertIn(t_id, reg)
            self.assertTrue(reg[t_id].inference_only)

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
        self.assertEqual(resolve(reg["Qwen/Qwen3.6-35B-A3B-FP8"], 95.0, True), "native_fp8_inference")
        self.assertEqual(resolve(reg["Qwen/Qwen3.8-27B-FP8"], 95.0, True), "native_fp8_inference")
        self.assertEqual(resolve(reg["Qwen/Qwen3-Coder-Next-FP8"], 95.0, True), "native_fp8_inference")
        self.assertEqual(resolve(reg["Qwen/Qwen4-35B-A3B-FP8"], 95.0, True), "native_fp8_inference")
        self.assertEqual(resolve(reg["google/gemma-4-31B-it"], 95.0, True), "bf16_inference")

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

        # Quality Gate PASS and FAIL + zero-shot base gain requirement
        good = {"pass_at_1": 0.71, "pass_at_1_current": 0.69, "agent_compile_pass": 0.58, "kotlin_humaneval": 0.70, "mod_b_en_compliance": 1.0}
        passed, _, _ = gate(good, "base")
        self.assertTrue(passed)

        bad_modb = {**good, "mod_b_en_compliance": 0.90}
        passed2, _, msg2 = gate(bad_modb, "base")
        self.assertFalse(passed2)
        self.assertIn("mod_b_en_compliance", msg2)

        # No gain over zero-shot winning base MUST fail gate
        stronger_base = {**good, "pass_at_1": 0.75}
        passed3, _, msg3 = gate(good, "base", base_metrics=stronger_base)
        self.assertFalse(passed3)
        self.assertIn("gain_over_zero_shot_base", msg3)

        # Clear positive gain over zero-shot winning base MUST pass gate
        weaker_base = {**good, "pass_at_1": 0.15}
        passed4, _, _ = gate(good, "base", base_metrics=weaker_base)
        self.assertTrue(passed4)

    def test_modelfile_and_model_card_render(self):
        render_mf = self.ns["render_modelfile"]
        render_card = self.ns["render_hf_model_card"]
        spec = self.ns["MODEL_REGISTRY"]["Qwen/Qwen3.5-9B"]

        mf = render_mf(MODELFILE_PATH.read_text(encoding="utf-8"), "DroidForge-Q4_K_M-imat.gguf", spec, "base")
        self.assertNotIn("{{", mf)
        self.assertIn("FROM ./DroidForge-Q4_K_M-imat.gguf", mf)
        self.assertIn('PARAMETER stop "<|im_end|>"', mf)

        fake_eval = {
            "grpo_enabled": True,
            "final_eval": {
                "metrics": {"pass_at_1": 0.72},
                "eval_368": {
                    "n": 300,
                    "pass_at_1": {"mean": 0.72, "ci_low": 0.67, "ci_high": 0.76},
                    "pass_at_1_current": {"mean": 0.70, "ci_low": 0.65, "ci_high": 0.75},
                    "pass_at_1_auto_import": {"mean": 0.76, "ci_low": 0.71, "ci_high": 0.80},
                    "pass_at_1_repair_2r": {"mean": 0.86, "ci_low": 0.82, "ci_high": 0.90},
                    "error_histogram": {"unresolved_reference": 18, "hilt_ksp": 4},
                },
                "eval_agent": {"n": 50, "agent_compile_pass": {"mean": 0.62, "ci_low": 0.50, "ci_high": 0.72}, "tool_call_valid_rate": 0.96},
                "eval_humaneval": {"n": 161, "kotlin_humaneval": {"mean": 0.73, "ci_low": 0.66, "ci_high": 0.80}},
                "eval_mod_b": {"mod_b_en_compliance": {"mean": 1.0, "ci_low": 1.0, "ci_high": 1.0}},
            },
            "quality_gate_checks": [{"check": "pass_at_1", "actual": 0.72, "threshold": 0.68, "passed": True}],
            "comparisons": {},
        }
        card_pass = render_card(fake_eval, spec, "base", gate_passed=True)
        self.assertIn("base_model: Qwen/Qwen3.5-9B", card_pass)
        self.assertIn("celebibasar/DroidForge-Dataset", card_pass)
        self.assertNotIn("DRAFT MODEL CARD", card_pass)

        card_draft = render_card(fake_eval, spec, "base", gate_passed=False)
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

    def test_balanced_subset_and_multifile_kotlin_extractor(self):
        select_subset = self.ns["select_balanced_eval_subset"]
        extract_files = self.ns["extract_kotlin_files"]
        fmt_fail = self.ns["format_failure_diagnostic"]

        # 1. Balanced Stage 0 subset (60 questions) from 300-task DroidForge-Bench preserves domain coverage deterministically
        bench_300 = [
            {
                "id": f"df_compile_{i:04d}",
                "prompt": f"Android question {i}",
                "domain": ["compose", "room", "hilt", "coroutines"][i % 4],
            }
            for i in range(300)
        ]
        sub_a = select_subset(bench_300, limit=60, seed=42)
        sub_b = select_subset(bench_300, limit=60, seed=42)
        self.assertEqual(len(sub_a), 60)
        self.assertEqual([r["id"] for r in sub_a], [r["id"] for r in sub_b])
        cats = {r["domain"] for r in sub_a}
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

    def test_data_hygiene_audit_cleans_sft_agent_and_dpo(self):
        clean_sft = self.ns["audit_and_clean_sft_corpus"]
        clean_dpo = self.ns["audit_and_clean_dpo_corpus"]

        def _sft_row(prompt: str, target: str, src: str = "r7:ok"):
            return {
                "messages": [
                    {"role": "system", "content": self.ns["SYSTEM_PROMPT_MOD_B"]},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": target},
                ],
                "tools": None,
                "source": src,
                "weight": 1,
                "mask_mode": "last_assistant_only",
                "primary_prompt": prompt,
            }

        good_todo_entity = (
            "As ChatGPT, here is a clean Room Todo entity:\n"
            "```kotlin\n"
            "package com.chatgpt.demo\n"
            "import androidx.room.Entity\n"
            "import androidx.room.PrimaryKey\n"
            "@Entity(tableName = \"todos\")\n"
            "data class TodoItem(@PrimaryKey val id: Long, val title: String)\n"
            "```"
        )
        good_migration = (
            "Replace `kapt(\"androidx.room:room-compiler:2.8.5\")` with `ksp(\"androidx.room:room-compiler:2.8.5\")`."
        )
        sft_records = [
            _sft_row("Write a Room TodoItem entity", good_todo_entity, "r7:clean"),
            _sft_row("Migrate from kapt to KSP for Room", good_migration, "r7:migration"),
            _sft_row("Short", "tiny", "r7:short"),
            _sft_row("Refuse", "I apologize, but I cannot assist with this Android request today.", "r7:refusal"),
            _sft_row("Truncated", "Here is code:\n```kotlin\nclass Foo {\n    val x = 1\n", "r7:trunc"),
            _sft_row("Stub", "```kotlin\nfun save() { TODO(\"implement later\") }\n```", "r7:todo"),
            _sft_row("Turkish", "Aşağıdaki örnekte Room kullanarak veritabanı sınıfı oluşturuyoruz.", "r7:tr"),
            _sft_row("Write a background loader", "```kotlin\nclass MyTask : AsyncTask<String, Int, Unit>() {}\n```", "r8:legacy"),
            # Valid r10 agent trajectory with legacy aliases that MUST be canonicalized
            {
                "messages": [
                    {"role": "user", "content": "Fix NoteEntity.kt"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "replace_in_file", "arguments": '{"file_path": "app/NoteEntity.kt", "old_text": "val id: Long", "new_text": "@PrimaryKey val id: Long"}'}},
                            {"id": "c2", "type": "function", "function": {"name": "gradle_build", "arguments": {"gradle_task": ":app:compileDebugKotlin"}}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "name": "replace_in_file", "content": "OK: Edited app/NoteEntity.kt"},
                    {"role": "tool", "tool_call_id": "c2", "name": "gradle_build", "content": "BUILD SUCCESSFUL"},
                    {"role": "assistant", "content": "Added @PrimaryKey and verified :app:compileDebugKotlin passes."},
                ],
                "tools": [{"type": "function", "function": {"name": "replace_in_file"}}],
                "source": "r10:agent",
                "weight": 1,
                "final": True,
                "mask_mode": "all_assistant_turns",
                "primary_prompt": "Fix NoteEntity.kt",
            },
            # Failed r10 trajectory (final=False) -> MUST drop
            {
                "messages": [
                    {"role": "user", "content": "Fix broken"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a.kt"}}}]},
                    {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "1: class A"},
                    {"role": "assistant", "content": "Still broken."},
                ],
                "source": "r10:agent",
                "weight": 1,
                "final": False,
                "mask_mode": "all_assistant_turns",
                "primary_prompt": "Fix broken",
            },
            # r10 trajectory with unknown tool -> MUST drop & log unknown_tools_seen
            {
                "messages": [
                    {"role": "user", "content": "Run bash"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_shell", "arguments": {"cmd": "rm -rf ."}}}]},
                    {"role": "tool", "tool_call_id": "c1", "name": "run_shell", "content": "ok"},
                    {"role": "assistant", "content": "Done running shell command cleanly."},
                ],
                "source": "r10:agent",
                "weight": 1,
                "mask_mode": "all_assistant_turns",
                "primary_prompt": "Run bash",
            },
            # r10 trajectory ending on unrecovered BUILD FAILED -> MUST drop
            {
                "messages": [
                    {"role": "user", "content": "Compile project"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_gradle", "arguments": {"task": ":app:compileDebugKotlin"}}}]},
                    {"role": "tool", "tool_call_id": "c1", "name": "run_gradle", "content": "BUILD FAILED\ne: Unresolved reference"},
                    {"role": "assistant", "content": "Build failed with unresolved reference."},
                ],
                "source": "r10:agent",
                "weight": 1,
                "mask_mode": "all_assistant_turns",
                "primary_prompt": "Compile project",
            },
        ]

        kept, report = clean_sft(sft_records)
        self.assertEqual(len(kept), 3)
        self.assertEqual(report["total_dropped"], 9)
        self.assertIn("run_shell", report["unknown_tools_seen"])
        self.assertEqual(report["drop_reasons"]["agent_not_final"], 1)
        self.assertEqual(report["drop_reasons"]["agent_ends_on_failed_build"], 1)
        self.assertEqual(report["drop_reasons"]["deprecated_legacy_api"], 1)

        # Brand sanitized in prose, preserved in package line
        sanitized_reply = kept[0]["messages"][-1]["content"]
        self.assertIn("As DroidForge", sanitized_reply)
        self.assertIn("package com.chatgpt.demo", sanitized_reply)

        # Canonicalized r10 agent record uses canonical 6-tool names & args + canonical tool definitions
        agent_rec = kept[2]
        tcs = agent_rec["messages"][2]["tool_calls"]
        self.assertEqual(tcs[0]["function"]["name"], "edit_file")
        self.assertEqual(tcs[0]["function"]["arguments"]["path"], "app/NoteEntity.kt")
        self.assertEqual(tcs[0]["function"]["arguments"]["target"], "val id: Long")
        self.assertEqual(tcs[0]["function"]["arguments"]["replacement"], "@PrimaryKey val id: Long")
        self.assertEqual(tcs[1]["function"]["name"], "run_gradle")
        self.assertEqual(tcs[1]["function"]["arguments"]["task"], ":app:compileDebugKotlin")
        self.assertEqual([t["function"]["name"] for t in agent_rec["tools"]], ["list_files", "read_file", "search_code", "save_file", "edit_file", "run_gradle"])

        # DPO cleaning
        dpo_in = [
            {"prompt": "Write Room DAO", "chosen": "Here is ChatGPT verified Kotlin code:\n```kotlin\n@Dao interface NoteDao\n```", "rejected": "broken"},
            {"prompt": "Same pair", "chosen": "```kotlin\nval x = 1\n``` // complete code here", "rejected": "```kotlin\nval x = 1\n``` // complete code here"},
            {"prompt": "Turkish chosen", "chosen": "Aşağıdaki örnekte Room sınıfı oluşturuyoruz.", "rejected": "broken"},
        ]
        dpo_kept, dpo_rep = clean_dpo(dpo_in)
        self.assertEqual(len(dpo_kept), 1)
        self.assertIn("DroidForge", dpo_kept[0]["chosen"])
        self.assertEqual(dpo_rep["drop_reasons"]["identical_pair"], 1)
        self.assertEqual(dpo_rep["drop_reasons"]["chosen_mod_b_non_english"], 1)

    def test_lossless_three_family_tool_parsers_with_kotlin_code(self):
        parse = self.ns["parse_model_tool_calls"]
        has_unparsed = self.ns["has_unparsed_tool_call_attempt"]

        # 1. Gemma 4 with multiline Kotlin containing double quotes, colons & braces inside <|"|>...<|"|>
        kotlin_src = (
            'package com.example.notes\n\n'
            'data class Note(val id: Long, val label: String = "Hello: {world}") {\n'
            '    fun render(): String = "Note($id: $label)"\n'
            '}'
        )
        gemma_raw = f'<|tool_call>call:save_file{{content:<|"|>{kotlin_src}<|"|>,path:<|"|>app/Note.kt<|"|>}}<tool_call|>'
        g_calls = parse(gemma_raw, "gemma4")
        self.assertEqual(len(g_calls), 1)
        self.assertEqual(g_calls[0]["name"], "save_file")
        self.assertEqual(g_calls[0]["arguments"]["path"], "app/Note.kt")
        self.assertEqual(g_calls[0]["arguments"]["content"], kotlin_src)

        # 2. Mistral 3 Tekken format with nested braces & quotes in Kotlin content
        mistral_tekken = '[TOOL_CALLS]save_file[ARGS]{"path": "app/Note.kt", "content": "class Note { fun greet() = \\"hi {there}\\" }"}</s>'
        mt_calls = parse(mistral_tekken, "mistral3")
        self.assertEqual(len(mt_calls), 1)
        self.assertEqual(mt_calls[0]["name"], "save_file")
        self.assertIn('fun greet() = "hi {there}"', mt_calls[0]["arguments"]["content"])

        # 3. Mistral 3 JSON array format + legacy tool/arg alias canonicalization
        mistral_arr = '[TOOL_CALLS] [{"name": "replace_in_file", "arguments": {"file_path": "app/A.kt", "old_text": "val a = 1", "new_text": "val a = 2"}}]'
        ma_calls = parse(mistral_arr, "mistral3")
        self.assertEqual(len(ma_calls), 1)
        self.assertEqual(ma_calls[0]["name"], "edit_file")
        self.assertEqual(ma_calls[0]["arguments"], {"path": "app/A.kt", "target": "val a = 1", "replacement": "val a = 2"})

        # 4. Qwen 3.5 XML preserves leading indentation and does NOT coerce string target="true" or "{}"
        qwen_xml = (
            "<tool_call>\n<function=edit_file>\n"
            "<parameter=path>\napp/Vm.kt\n</parameter>\n"
            "<parameter=target>\n    val enabled = true\n</parameter>\n"
            "<parameter=replacement>\n    val enabled = false\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        qx_calls = parse(qwen_xml, "qwen3_5")
        self.assertEqual(qx_calls[0]["arguments"]["target"], "    val enabled = true")
        self.assertEqual(qx_calls[0]["arguments"]["replacement"], "    val enabled = false")

        qwen_bool_str = (
            "<tool_call>\n<function=edit_file>\n"
            "<parameter=path>app/A.kt</parameter>\n"
            "<parameter=target>true</parameter>\n"
            "<parameter=replacement>{}</parameter>\n"
            "</function>\n</tool_call>"
        )
        qb_calls = parse(qwen_bool_str, "qwen3_5")
        self.assertIs(type(qb_calls[0]["arguments"]["target"]), str)
        self.assertEqual(qb_calls[0]["arguments"]["target"], "true")
        self.assertEqual(qb_calls[0]["arguments"]["replacement"], "{}")

        # 5. Malformed truncated tool call detection
        self.assertEqual(parse("<tool_call><function=save_file><parameter=path>trunc", "qwen3_5"), [])
        self.assertTrue(has_unparsed("<tool_call><function=save_file><parameter=path>trunc"))
        self.assertFalse(has_unparsed("Regular final explanation without tool tags."))

    def test_universal_loss_masking_qwen35_think_asymmetry_gemma4_and_mistral3(self):
        compute_spans = self.ns["compute_supervised_char_spans"]

        # 1. Qwen 3.5 real chat-template asymmetry: `<think>\n\n</think>\n\n` emitted ONLY on final turn!
        def render_qwen35_real(msgs):
            last_asst = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            parts = []
            for i, m in enumerate(msgs):
                if m["role"] == "tool":
                    parts.append(f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n")
                elif m["role"] == "assistant":
                    body = ""
                    if i == last_asst:
                        body += "<think>\n\n</think>\n\n"
                    if m.get("tool_calls"):
                        body += "<tool_call>\n<function=read_file>\n<parameter=path>\napp/Foo.kt\n</parameter>\n</function>\n</tool_call>"
                    body += m.get("content", "")
                    parts.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            return "".join(parts)

        q_agent_msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Inspect Foo.kt"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "app/Foo.kt"}}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "SECRET_FILE_CONTENT"},
            {"role": "assistant", "content": "FIXED_QWEN_RESULT"},
        ]
        full_q, spans_q = compute_spans(q_agent_msgs, render_qwen35_real, mask_mode="all_assistant_turns")
        sup_q = "".join(full_q[s:e] for s, e in spans_q)
        # Earlier tool-call turn MUST be supervised even though final turn has <think> asymmetry!
        self.assertIn("<function=read_file>", sup_q)
        self.assertIn("FIXED_QWEN_RESULT", sup_q)
        self.assertNotIn("SECRET_FILE_CONTENT", sup_q)
        self.assertNotIn("<think>", sup_q)
        self.assertNotIn("Inspect Foo.kt", sup_q)

        # 2. Mistral 3 multi-turn tool calls & repair
        def render_mistral3(msgs):
            out = "<s>"
            for m in msgs:
                if m["role"] == "user":
                    out += f"[INST]{m['content']}[/INST]"
                elif m["role"] == "assistant":
                    if m.get("tool_calls"):
                        out += '[TOOL_CALLS]read_file[ARGS]{"path":"Foo.kt"}</s>'
                    else:
                        out += f"{m['content']}</s>"
                elif m["role"] == "tool":
                    out += f"[TOOL_RESULTS]{m['content']}[/TOOL_RESULTS]"
            return out

        full_m, spans_m = compute_spans(q_agent_msgs, render_mistral3, mask_mode="all_assistant_turns")
        sup_m = "".join(full_m[s:e] for s, e in spans_m)
        self.assertIn('[TOOL_CALLS]read_file[ARGS]{"path":"Foo.kt"}</s>', sup_m)
        self.assertIn("FIXED_QWEN_RESULT</s>", sup_m)
        self.assertNotIn("SECRET_FILE_CONTENT", sup_m)
        self.assertNotIn("[TOOL_RESULTS]", sup_m)
        self.assertNotIn("Inspect Foo.kt", sup_m)

        # Mistral 3 last_assistant_only repair masks earlier broken assistant turn
        m_repair = [
            {"role": "user", "content": "Write DAO"},
            {"role": "assistant", "content": "BROKEN_MISTRAL"},
            {"role": "user", "content": "Error X"},
            {"role": "assistant", "content": "FIXED_MISTRAL"},
        ]
        full_mr, spans_mr = compute_spans(m_repair, render_mistral3, mask_mode="last_assistant_only")
        sup_mr = "".join(full_mr[s:e] for s, e in spans_mr)
        self.assertEqual(sup_mr, "FIXED_MISTRAL</s>")

    def test_agent_sandbox_depth_truncation_modified_tracking_and_path_remapping(self):
        Sandbox = self.ns["AndroidStudioAgentSandbox"]

        class FakeVerifier:
            def __init__(self):
                self.last_files = None

            def compile_files(self, kt_files, offline=True):
                self.last_files = kt_files
                return {
                    "compiled": False,
                    "category": "unresolved_reference",
                    "error_lines": [
                        "e: file:///content/android_verifier/app/src/main/java/com/droidforge/eval/Candidate_0.kt:3:12 Unresolved reference 'Flow'"
                    ],
                }

        with tempfile.TemporaryDirectory() as td:
            fv = FakeVerifier()
            sb = Sandbox(Path(td), verifier=fv)
            self.assertEqual(sb.modified_files, set())

            deep_path = "app/src/main/java/com/example/notes/NoteDao.kt"
            self.assertTrue(sb.execute_tool("save_file", {"path": deep_path, "content": "package com.example.notes\ninterface NoteDao\n"}).startswith("OK:"))
            # Also create a build/ generated file that MUST be ignored by run_gradle
            atomic_w = self.ns["atomic_write_text"]
            atomic_w(Path(td) / "build" / "generated" / "Ignored.kt", "class Ignored")
            self.assertIn(deep_path, sb.modified_files)

            # list_files max_depth MUST be relative to `path`, NOT root!
            listed = sb.execute_tool("list_files", {"path": "app/src/main/java/com/example", "max_depth": 2})
            self.assertIn(deep_path, listed)

            # read_file respects max_read_bytes truncation
            sb.max_read_bytes = 32
            trunc_out = sb.execute_tool("read_file", {"path": deep_path})
            self.assertIn("truncated at 32 bytes", trunc_out)

            # run_gradle blocks invalid flag injection in task name
            self.assertTrue(sb.execute_tool("run_gradle", {"task": ":app:compileDebugKotlin --stacktrace"}).startswith("ERROR:"))

            # run_gradle ignores build/ files and remaps Candidate_0.kt back to workspace relative path!
            g_out = sb.execute_tool("run_gradle", {"task": ":app:compileDebugKotlin"})
            self.assertEqual(len(fv.last_files), 1)
            self.assertIn(deep_path + ":3:12", g_out)
            self.assertNotIn("Candidate_0.kt", g_out)

    def test_multifile_single_fence_package_split_and_humaneval_assembly(self):
        extract_files = self.ns["extract_kotlin_files"]
        assemble_he = self.ns["assemble_kotlin_humaneval_source"]
        extract_init = self.ns["extract_agent_initial_files"]

        # 1. Single ```kotlin fence containing TWO separate package files splits cleanly
        single_fence_multi_pkg = (
            "```kotlin\n"
            "package com.example.data\n"
            "import androidx.room.Entity\n"
            "@Entity data class Note(val id: Long)\n\n"
            "package com.example.ui\n"
            "import androidx.lifecycle.ViewModel\n"
            "class NoteViewModel : ViewModel()\n"
            "```"
        )
        split_files = extract_files(single_fence_multi_pkg)
        self.assertEqual(len(split_files), 2)
        self.assertTrue(split_files[0][1].startswith("package com.example.data"))
        self.assertTrue(split_files[1][1].startswith("package com.example.ui"))

        # 2. HumanEval assembly strips package, strips demo fun main() (even with quotes/comments), hoists imports
        sol = (
            "package com.droidforge.eval\n"
            "import kotlin.math.abs\n\n"
            "fun hasCloseElements(numbers: List<Double>, threshold: Double): Boolean = false\n\n"
            "fun main() {\n"
            '    val s = "tricky } \\"} quote"\n'
            '    val raw = """}"""\n'
            "    // }\n"
            "    println(s + raw)\n"
            "}\n"
        )
        tst = (
            "import kotlin.math.abs\n"
            "import kotlin.math.max\n"
            'fun main() { check(!hasCloseElements(emptyList(), 0.1)); println("OK") }'
        )
        assembled = assemble_he(sol, tst)
        self.assertNotIn("package ", assembled)
        self.assertEqual(assembled.count("fun main("), 1)
        self.assertEqual(assembled.count("import kotlin.math.abs"), 1)
        self.assertTrue(assembled.startswith("import kotlin.math.abs\nimport kotlin.math.max\n"))
        self.assertIn("fun hasCloseElements", assembled)
        self.assertNotIn("tricky", assembled)

        # 3. Built-in suites & initial_files normalizer
        self.assertGreaterEqual(len(self.ns["BUILTIN_KOTLIN_HUMANEVAL"]), 25)
        self.assertGreaterEqual(len(self.ns["BUILTIN_ANDROID_STUDIO_AGENT_TASKS"]), 10)
        for task in self.ns["BUILTIN_ANDROID_STUDIO_AGENT_TASKS"]:
            files = extract_init(task)
            self.assertGreaterEqual(len(files), 1)
        list_schema = extract_init({"workspace_files": [{"path": "app/A.kt", "content": "class A"}]})
        self.assertEqual(list_schema, {"app/A.kt": "class A"})

    def test_tier_profiles_dpo_pretruncation_grpo_reward_and_v5_contracts(self):
        profiles = self.ns["TIER_TRAINING_PROFILES"]
        self.assertEqual(set(profiles.keys()), {"mini", "base", "pro"})
        self.assertLess(profiles["pro"]["sft_lr"], profiles["base"]["sft_lr"])
        self.assertGreater(profiles["mini"]["sft_lr"], profiles["base"]["sft_lr"])

        # DPO pre-truncation preserves chat template headers intact
        class FakeTok:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
                s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
                return s + ("<|im_start|>assistant\n" if add_generation_prompt else "")

            def encode(self, txt, add_special_tokens=False):
                return txt.split(" ")

            def decode(self, ids, skip_special_tokens=False):
                return " ".join(ids)

        prep_dpo = self.ns["prepare_pretruncated_dpo_dataset"]
        long_prompt = " ".join(f"tok{i}" for i in range(600))
        dpo_out = prep_dpo(
            [{"prompt": long_prompt, "chosen": "good kotlin answer", "rejected": "bad answer"}],
            FakeTok(),
            self.ns["MODEL_REGISTRY"]["Qwen/Qwen3.5-9B"],
            max_prompt_toks=220,
            max_completion_toks=50,
        )
        self.assertEqual(len(dpo_out), 1)
        self.assertTrue(dpo_out[0]["prompt"].startswith("<|im_start|>system\n"))
        self.assertTrue(dpo_out[0]["prompt"].endswith("<|im_start|>assistant\n"))

        # GRPO reward handles conversational list[dict] and applies Mod B penalty
        extract_comp = self.ns["_extract_completion_text"]
        self.assertEqual(extract_comp([{"role": "assistant", "content": "hello"}]), "hello")
        self.assertEqual(extract_comp("plain"), "plain")

        # Resilient HF uploader retries transient errors cleanly
        upload_res = self.ns["upload_folder_resilient"]
        attempts = {"n": 0}

        class FlakyApi:
            def create_repo(self, **kwargs):
                pass

            def upload_folder(self, **kwargs):
                attempts["n"] += 1
                if attempts["n"] < 2:
                    raise ConnectionError("transient 503")

        orig_sleep = self.ns["time"].sleep
        self.ns["time"].sleep = lambda _: None
        try:
            upload_res(FlakyApi(), Path("."), "celebibasar/DroidForge", "test", max_retries=3)
        finally:
            self.ns["time"].sleep = orig_sleep
        self.assertEqual(attempts["n"], 2)

        # Transformers v5 dtype= & llama-imatrix -c 512 contract checks
        cells = get_code_cells(load_notebook())
        self.assertNotIn("torch_dtype", cells["sec6-loader-agent"])
        self.assertIn('load_kwargs["dtype"]', cells["sec6-loader-agent"])
        self.assertIn('"-c", "512"', cells["sec13-export-publish"])
        self.assertIn("publish_only", cells["sec0-control-panel"])

    def test_slow_tokenizer_fallback_grpo_reward_and_resumable_mod_b_cache(self):
        tok_with_offsets = self.ns["_tokenize_with_offsets"]
        tokenize_corpus = self.ns["tokenize_and_mask_corpus"]
        grpo_reward = self.ns["compiler_grpo_reward_fn"]
        build_tr = self.ns["build_tr_en_alignment_slice"]
        sha_norm = self.ns["sha256_normalized"]

        # 1. Slow tokenizer fallback (raises NotImplementedError when return_offsets_mapping=True)
        class SlowWordTokenizer:
            def __init__(self):
                self._vocab: dict[str, int] = {}
                self._inv: dict[int, str] = {}
                self.pad_token_id = 0

            def _id_for(self, piece: str) -> int:
                if piece not in self._vocab:
                    tid = len(self._vocab) + 1
                    self._vocab[piece] = tid
                    self._inv[tid] = piece
                return self._vocab[piece]

            def __call__(self, text, truncation=True, max_length=4096, return_offsets_mapping=False, add_special_tokens=False):
                if return_offsets_mapping:
                    raise NotImplementedError("slow python tokenizer")
                pieces = re.findall(r"\S+\s*", text)[:max_length]
                ids = [self._id_for(p) for p in pieces]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self._inv[i] for i in ids)

            def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
                return "".join(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n" for m in msgs)

        slow_tok = SlowWordTokenizer()
        enc = tok_with_offsets(slow_tok, "hello world test", max_length=10)
        self.assertEqual(len(enc["input_ids"]), len(enc["offset_mapping"]))
        self.assertEqual(enc["offset_mapping"][0], (0, 6))

        recs = [
            {
                "messages": [
                    {"role": "system", "content": "SYS"},
                    {"role": "user", "content": "Question"},
                    {"role": "assistant", "content": "ANSWER_TOKEN"},
                ],
                "mask_mode": "last_assistant_only",
                "source": "r7:test",
            }
        ]
        tok_out = tokenize_corpus(recs, slow_tok, self.ns["MODEL_REGISTRY"]["Qwen/Qwen3.5-9B"])
        self.assertEqual(len(tok_out), 1)
        unmasked_txt = slow_tok.decode([i for i, l in zip(tok_out[0]["input_ids"], tok_out[0]["labels"]) if l != -100])
        self.assertIn("ANSWER_TOKEN", unmasked_txt)
        self.assertNotIn("Question", unmasked_txt)

        # 2. GRPO compiler reward end-to-end (clean EN, deprecation, Turkish Mod B penalty, no-code)
        class StubVerifier:
            def compile_files(self, kt_files, offline=True):
                src = kt_files[0][1]
                if "DEPREC" in src:
                    return {"compiled": True, "has_deprecation": True, "error_lines": []}
                if "OK_CODE" in src:
                    return {"compiled": True, "has_deprecation": False, "error_lines": []}
                return {"compiled": False, "has_deprecation": False, "error_lines": ["e: broken"]}

        orig_verifier = self.ns["VERIFIER"]
        self.ns["VERIFIER"] = StubVerifier()
        try:
            rewards = grpo_reward([
                "Here is clean Kotlin:\n```kotlin\nclass OK_CODE\n```",
                [{"role": "assistant", "content": "Clean:\n```kotlin\nclass DEPREC\n```"}],
                "Aşağıdaki örnekte sınıf oluşturuyoruz:\n```kotlin\nclass OK_CODE\n```",
                "No code at all here.",
            ])
        finally:
            self.ns["VERIFIER"] = orig_verifier
        self.assertAlmostEqual(rewards[0], 1.0)
        self.assertAlmostEqual(rewards[1], 0.75)
        self.assertAlmostEqual(rewards[2], 0.25)
        self.assertAlmostEqual(rewards[3], 0.0)

        # 3. Resumable Mod B TR->EN cache skips already translated orig_hash rows without re-loading GPU
        with tempfile.TemporaryDirectory() as td:
            cache_p = Path(td) / "tr_cache.jsonl"
            corpus = [
                {
                    "primary_prompt": f"Build Compose screen {i}",
                    "messages": [{"role": "user", "content": f"Build Compose screen {i}"}, {"role": "assistant", "content": "OK"}],
                    "source": "r7:test",
                }
                for i in range(2)
            ]
            # Pre-seed BOTH hashes in cache -> build_tr MUST return cached rows without touching load_model_and_processor
            for rec in corpus:
                self.ns["_append_jsonl"](cache_p, {**rec, "primary_prompt": "TR " + rec["primary_prompt"], "orig_hash": sha_norm(rec["primary_prompt"])})

            orig_loader = self.ns["load_model_and_processor"]
            self.ns["load_model_and_processor"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("Should not load model when cache is complete!"))
            try:
                loaded = build_tr(corpus, self.ns["MODEL_REGISTRY"]["Qwen/Qwen3.5-9B"], cache_p, ratio=1.0, seed=42)
            finally:
                self.ns["load_model_and_processor"] = orig_loader
            self.assertEqual(len(loaded), 2)

    def test_gemma4_tool_stop_token_mistral_call_id_and_parser_edge_cases(self):
        reg = self.ns["MODEL_REGISTRY"]
        norm = self.ns["normalize_agent_messages"]
        parse = self.ns["parse_model_tool_calls"]
        gen_reply = self.ns["generate_reply"]
        render_mf = self.ns["render_modelfile"]

        # 1. All 3 Gemma 4 specs declare <|tool_response> tool stop token & Modelfile renders it
        for gid in ("google/gemma-4-E4B-it", "google/gemma-4-12B-it", "google/gemma-4-26B-A4B-it"):
            self.assertIn("<|tool_response>", reg[gid].tool_stop_tokens)
        g_mf = render_mf(MODELFILE_PATH.read_text(encoding="utf-8"), "DroidForge-v1-Q4_K_M-imat.gguf", reg["google/gemma-4-12B-it"], "base", "v1")
        self.assertIn('PARAMETER stop "<|tool_response>"', g_mf)

        # 2. generate_reply preserves model.generation_config.eos_token_id, adds <|tool_response> when tools given,
        #    clears sampling kwargs on greedy decoding, and multi-pass strips trailing stop tokens + whitespace
        captured_kwargs = {}

        class _FakeParam:
            device = "cpu"

        class _FakeTensor:
            def __init__(self, data):
                self._data = data
                self.shape = (1, len(data))

            def to(self, dev):
                return self

            def __getitem__(self, idx):
                return self._data

        class _FakeModel:
            generation_config = types.SimpleNamespace(eos_token_id=[1, 106, 50], do_sample=True)

            def parameters(self):
                return iter([_FakeParam()])

            def generate(self, **kwargs):
                captured_kwargs.update(kwargs)
                return [[10, 11, 20, 21, 50]]

        class _FakeGemmaTok:
            eos_token_id = 1
            pad_token_id = 0
            unk_token_id = 3

            def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=True, **kwargs):
                return "<bos><|turn>user\nFix<turn|>\n<|turn>model\n"

            def __call__(self, prompt, return_tensors="pt", add_special_tokens=False):
                return {"input_ids": _FakeTensor([10, 11])}

            def convert_tokens_to_ids(self, tok_str):
                return {"<eos>": 1, "<turn|>": 106, "<|tool_response>": 50}.get(tok_str, 3)

            def decode(self, ids, skip_special_tokens=False):
                return '<|tool_call>call:read_file{path:<|"|>App.kt<|"|>}<tool_call|><|tool_response>\n'

        decoded, n_toks, _ = gen_reply(
            _FakeModel(),
            _FakeGemmaTok(),
            reg["google/gemma-4-12B-it"],
            [{"role": "user", "content": "Fix"}],
            tools=[{"type": "function", "function": {"name": "read_file"}}],
            temperature=0.0,
        )
        self.assertIn(50, captured_kwargs["eos_token_id"])
        self.assertIn(106, captured_kwargs["eos_token_id"])
        self.assertFalse(captured_kwargs["do_sample"])
        self.assertIsNone(captured_kwargs["temperature"])
        self.assertEqual(decoded, '<|tool_call>call:read_file{path:<|"|>App.kt<|"|>}<tool_call|>')
        self.assertEqual(n_toks, 3)

        # 3. Mistral-safe 9-char alphanumeric tool_call_id preserved and echoed cleanly
        out_msgs = norm([
            {"role": "user", "content": "Inspect App.kt"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_long_invalid_id", "type": "function", "function": {"name": "read_file", "arguments": {"path": "App.kt"}}}]},
            {"role": "tool", "tool_call_id": "call_long_invalid_id", "name": "read_file", "content": "1: class App"},
            {"role": "assistant", "content": "Done."},
        ])
        tc_id = out_msgs[2]["tool_calls"][0]["id"]
        self.assertRegex(tc_id, r"^[A-Za-z0-9]{9}$")
        self.assertEqual(out_msgs[3]["tool_call_id"], tc_id)

        # 4. Mistral 3 parser handles optional whitespace & [CALL_ID] token before [ARGS]
        m_callid = parse('[TOOL_CALLS] read_file[CALL_ID]abc123456[ARGS]{"path": "app/App.kt"}</s>', "mistral3")
        self.assertEqual(len(m_callid), 1)
        self.assertEqual(m_callid[0], {"name": "read_file", "arguments": {"path": "app/App.kt"}})

        # 5. Qwen XML parser resolves aliases BEFORE coercion so new_text="true" stays str (not bool)
        q_alias = parse(
            "<tool_call>\n<function=replace_in_file>\n<parameter=file_path>app/A.kt</parameter>\n"
            "<parameter=old_text>false</parameter>\n<parameter=new_text>true</parameter>\n</function>\n</tool_call>",
            "qwen3_5",
        )
        self.assertEqual(q_alias[0]["name"], "edit_file")
        self.assertIs(type(q_alias[0]["arguments"]["target"]), str)
        self.assertIs(type(q_alias[0]["arguments"]["replacement"]), str)
        self.assertEqual(q_alias[0]["arguments"]["replacement"], "true")

    def test_agent_hygiene_blocks_unverified_edit_dangling_call_and_tool_arg_violations(self):
        clean_sft = self.ns["audit_and_clean_sft_corpus"]

        def _agent_row(msgs, prompt="Fix Android code"):
            return {
                "messages": msgs,
                "source": "r10:agent",
                "weight": 1,
                "final": True,
                "mask_mode": "all_assistant_turns",
                "primary_prompt": prompt,
            }

        # 1. BUILD FAILED -> edit_file -> NO passing run_gradle -> MUST drop!
        unverified_after_fail = _agent_row([
            {"role": "user", "content": "Fix Note.kt"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_gradle", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "run_gradle", "content": "BUILD FAILED\ne: syntax error"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "edit_file", "arguments": {"path": "Note.kt", "target": "a", "replacement": "b"}}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "edit_file", "content": "OK: Edited Note.kt"},
            {"role": "assistant", "content": "I edited Note.kt, should compile now."},
        ])

        # 2. Dangling tool call at end (has content AND tool_calls, no final answer) -> MUST drop!
        dangling_call = _agent_row([
            {"role": "user", "content": "Fix Note.kt"},
            {"role": "assistant", "content": "Let me inspect Note.kt first.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "Note.kt"}}}]},
        ])

        # 3. Turkish comments inside save_file content -> MUST drop (Mod B on tool args)!
        turkish_arg = _agent_row([
            {"role": "user", "content": "Create Note.kt"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "save_file", "arguments": {"path": "Note.kt", "content": "// Aşağıdaki sınıf veritabanı için oluşturulmuştur\nclass Note"}}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "save_file", "content": "OK"},
            {"role": "assistant", "content": "Created Note.kt cleanly."},
        ])

        # 4. TODO() stub inside edit_file replacement -> MUST drop!
        stub_arg = _agent_row([
            {"role": "user", "content": "Implement save"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": {"path": "Repo.kt", "target": "fun save()", "replacement": "fun save() { TODO(\"implement\") }"}}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": "OK"},
            {"role": "assistant", "content": "Updated Repo.kt."},
        ])

        # 5. Legacy AsyncTask inside save_file content -> MUST drop!
        legacy_arg = _agent_row([
            {"role": "user", "content": "Add loader"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "save_file", "arguments": {"path": "Loader.kt", "content": "class Loader : AsyncTask<String, Int, Unit>() {}"}}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "save_file", "content": "OK"},
            {"role": "assistant", "content": "Added Loader.kt."},
        ])

        # 6. Clean recovered trajectory (BUILD FAILED -> edit_file -> BUILD SUCCESSFUL -> EN final) -> MUST keep + brand-sanitize!
        valid_recovered = _agent_row([
            {"role": "user", "content": "Fix Note.kt"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_gradle", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "run_gradle", "content": "BUILD FAILED\ne: missing PrimaryKey"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "save_file", "arguments": {"path": "Note.kt", "content": "package com.chatgpt.app\n// Fixed by ChatGPT\ndata class Note(val id: Long)"}}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "save_file", "content": "OK"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "run_gradle", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c3", "name": "run_gradle", "content": "BUILD SUCCESSFUL"},
            {"role": "assistant", "content": "Fixed Note.kt and verified BUILD SUCCESSFUL."},
        ])

        kept, rep = clean_sft([unverified_after_fail, dangling_call, turkish_arg, stub_arg, legacy_arg, valid_recovered])
        self.assertEqual(len(kept), 1)
        self.assertEqual(rep["drop_reasons"]["agent_ends_on_failed_build"], 1)
        self.assertEqual(rep["drop_reasons"]["agent_dangling_tool_call"], 1)
        self.assertEqual(rep["drop_reasons"]["agent_tool_arg_mod_b_non_english"], 1)
        self.assertEqual(rep["drop_reasons"]["agent_tool_arg_placeholder_stub"], 1)
        self.assertEqual(rep["drop_reasons"]["agent_tool_arg_deprecated_legacy_api"], 1)
        saved_content = kept[0]["messages"][4]["tool_calls"][0]["function"]["arguments"]["content"]
        self.assertIn("package com.chatgpt.app", saved_content)
        self.assertIn("// Fixed by DroidForge", saved_content)

    def test_sandbox_read_slice_single_file_search_build_root_and_empty_edit(self):
        Sandbox = self.ns["AndroidStudioAgentSandbox"]
        with tempfile.TemporaryDirectory() as td:
            # Parent path literally contains 'build' — workspace-relative checks MUST still find files!
            ws = Path(td) / "build" / "sandbox_proj"
            sb = Sandbox(ws)
            big_lines = "\n".join(f"val line_{i:02d} = {i}" for i in range(1, 41)) + "\n"
            self.assertTrue(sb.execute_tool("save_file", {"path": "app/Big.kt", "content": big_lines}).startswith("OK:"))
            self.assertTrue(sb.execute_tool("save_file", {"path": "app/Empty.kt", "content": ""}).startswith("OK:"))

            # list_files inside a parent directory named 'build' finds app/Big.kt, and glob filters out directories
            listed = sb.execute_tool("list_files", {"glob": "*.kt"})
            listed_lines = listed.splitlines()
            self.assertIn("app/Big.kt", listed_lines)
            self.assertNotIn("app/", listed_lines)

            # read_file slices requested lines BEFORE enforcing max_read_bytes so start_line/end_line works on large files
            sb.max_read_bytes = 96
            sliced = sb.execute_tool("read_file", {"path": "app/Big.kt", "start_line": 35, "end_line": 37})
            self.assertIn("35: val line_35 = 35", sliced)
            self.assertIn("37: val line_37 = 37", sliced)
            self.assertNotIn("truncated", sliced)

            # search_code works when `path` points to a single file (not just a directory)
            found = sb.execute_tool("search_code", {"query": "line_36", "path": "app/Big.kt"})
            self.assertIn("app/Big.kt:36: val line_36 = 36", found)

            # edit_file rejects empty target string even on an empty file
            err_empty = sb.execute_tool("edit_file", {"path": "app/Empty.kt", "target": "", "replacement": "hack"})
            self.assertTrue(err_empty.startswith("ERROR:"))

    def test_humaneval_jetbrains_loader_body_completion_stray_brace_and_nested_agent_files(self):
        assemble_he = self.ns["assemble_kotlin_humaneval_source"]
        extract_init = self.ns["extract_agent_initial_files"]
        cells = get_code_cells(load_notebook())

        # Verified public JetBrains/Kotlin_HumanEval replaces dead 404/401 datasets
        self.assertIn("JetBrains/Kotlin_HumanEval", cells["sec7-eval-stats"])
        self.assertNotIn("humaneval-kt", cells["sec7-eval-stats"])
        self.assertNotIn("mxeval/multi-humaneval", cells["sec7-eval-stats"])

        # Body-only completion spliced with raw_prompt & balanced closing brace + stray leading '}' stripped from test
        raw_p = "fun sortThird(l: List<Int>): List<Int> {\n"
        body_only = "    return l\n"
        stray_brace_test = '}\nfun main() { check(sortThird(listOf(1)) == listOf(1)) }'
        assembled = assemble_he(body_only, stray_brace_test, raw_prompt=raw_p, entry_point="sortThird")
        self.assertIn("fun sortThird(l: List<Int>): List<Int> {", assembled)
        self.assertEqual(assembled.count("{"), assembled.count("}"))
        self.assertNotIn("}\n\n}", assembled)

        # Nested holdout file extraction (state/task wrappers)
        nested1 = extract_init({"state": {"workspace_files": [{"path": "app/A.kt", "content": "class A"}]}})
        self.assertEqual(nested1, {"app/A.kt": "class A"})
        nested2 = extract_init({"task": {"code_files": {"app/B.kt": "class B"}}})
        self.assertEqual(nested2, {"app/B.kt": "class B"})

    def test_dpo_gemma4_turn_close_sanity_check_slow_tok_utf8_modb_skip_card_sign_and_upload_ignore(self):
        prep_dpo = self.ns["prepare_pretruncated_dpo_dataset"]
        dpo_sanity = self.ns["run_dpo_tokenization_sanity_check"]
        tok_with_offsets = self.ns["_tokenize_with_offsets"]
        tokenize_corpus = self.ns["tokenize_and_mask_corpus"]
        build_tr = self.ns["build_tr_en_alignment_slice"]
        render_card = self.ns["render_hf_model_card"]
        build_calib = self.ns["build_domain_imatrix_calibration"]
        upload_res = self.ns["upload_folder_resilient"]
        reg = self.ns["MODEL_REGISTRY"]

        # 1. Gemma 4 DPO appends <turn|> (since eos_token is <eos>), while Qwen 3.5 does not double <|im_end|>
        class _GemmaFakeTok:
            eos_token = "<eos>"
            bos_token_id = 2

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
                return "<bos><|turn>user\n" + msgs[-1]["content"] + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"

            def encode(self, txt, add_special_tokens=False):
                return txt.split(" ")

            def decode(self, ids, skip_special_tokens=False):
                if ids and isinstance(ids[0], int):
                    inv = {2: "<bos>", 10: "ok", 106: "<turn|>", 1: "<eos>"}
                    return "".join(inv.get(i, "x") for i in ids)
                return " ".join(ids)

        g_dpo = prep_dpo(
            [{"prompt": "Write Room DAO", "chosen": "clean kotlin", "rejected": "broken kotlin"}],
            _GemmaFakeTok(),
            reg["google/gemma-4-12B-it"],
            max_prompt_toks=200,
            max_completion_toks=50,
        )
        self.assertTrue(g_dpo[0]["chosen"].endswith("<turn|>"))
        self.assertTrue(g_dpo[0]["rejected"].endswith("<turn|>"))

        # DPO sanity check passes clean row, fails duplicate BOS and missing <turn|>
        ok_trainer = types.SimpleNamespace(train_dataset=[{"prompt_input_ids": [2, 10], "chosen_input_ids": [10, 106, 1]}])
        dpo_sanity(ok_trainer, _GemmaFakeTok(), reg["google/gemma-4-12B-it"])
        dup_bos_trainer = types.SimpleNamespace(train_dataset=[{"prompt_input_ids": [2, 2, 10], "chosen_input_ids": [10, 106, 1]}])
        with self.assertRaises(AssertionError):
            dpo_sanity(dup_bos_trainer, _GemmaFakeTok(), reg["google/gemma-4-12B-it"])
        no_turn_trainer = types.SimpleNamespace(train_dataset=[{"prompt_input_ids": [2, 10], "chosen_input_ids": [10, 1]}])
        with self.assertRaises(AssertionError):
            dpo_sanity(no_turn_trainer, _GemmaFakeTok(), reg["google/gemma-4-12B-it"])

        # 2. Slow tokenizer ValueError fallback + UTF-8 multi-byte split + bounded search prevents cross-turn jump
        class _ByteSplitTokenizer:
            def __call__(self, text, truncation=True, max_length=4096, return_offsets_mapping=False, add_special_tokens=False):
                if return_offsets_mapping:
                    raise ValueError("offsets not supported by backend")
                raw_bytes = list(text.encode("utf-8"))[:max_length]
                return {"input_ids": raw_bytes, "attention_mask": [1] * len(raw_bytes)}

            def decode(self, ids, skip_special_tokens=False):
                return bytes(ids).decode("utf-8", errors="replace")

        tr_text = "Türkçe şğüöç user prompt " + ("x" * 120) + " ANSWER"
        btok = _ByteSplitTokenizer()
        b_enc = tok_with_offsets(btok, tr_text, max_length=512)
        self.assertEqual(len(b_enc["input_ids"]), len(b_enc["offset_mapping"]))
        # Last token offset must land cleanly at end of tr_text without drifting or jumping
        self.assertEqual(b_enc["offset_mapping"][-1][1], len(tr_text))

        # 3. tokenize_and_mask_corpus raises RuntimeError if 100% of r10 agent trajectories fail
        class _BrokenAgentTok:
            def apply_chat_template(self, msgs, tools=None, **kwargs):
                raise ValueError("simulated template error on agent tools")

        with self.assertRaises(RuntimeError):
            tokenize_corpus(
                [{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Ok"}], "mask_mode": "all_assistant_turns", "source": "r10:a"}],
                _BrokenAgentTok(),
                reg["Qwen/Qwen3.5-9B"],
            )

        # 4. Mod B cache persists _skipped markers so GPU is NOT reloaded on resume
        with tempfile.TemporaryDirectory() as td:
            cache_p = Path(td) / "tr_skip_cache.jsonl"
            corpus = [
                {"primary_prompt": "Keep prompt", "messages": [{"role": "user", "content": "Keep prompt"}, {"role": "assistant", "content": "OK"}], "source": "r7:ok"},
                {"primary_prompt": "Skip prompt", "messages": [{"role": "user", "content": "Skip prompt"}, {"role": "assistant", "content": "OK"}], "source": "r7:ok"},
            ]
            sha_norm = self.ns["sha256_normalized"]
            self.ns["_append_jsonl"](cache_p, {**corpus[0], "primary_prompt": "TR Keep", "orig_hash": sha_norm("Keep prompt")})
            self.ns["_append_jsonl"](cache_p, {"orig_hash": sha_norm("Skip prompt"), "_skipped": True})
            orig_loader = self.ns["load_model_and_processor"]
            self.ns["load_model_and_processor"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("GPU reloaded despite _skipped marker!"))
            try:
                res_tr = build_tr(corpus, reg["Qwen/Qwen3.5-9B"], cache_p, ratio=1.0, seed=42)
            finally:
                self.ns["load_model_and_processor"] = orig_loader
            self.assertEqual(len(res_tr), 1)
            self.assertEqual(res_tr[0]["primary_prompt"], "TR Keep")

            # Empty corpus calibration fallback writes non-empty file
            cal_p = build_calib([], Path(td) / "cal.txt")
            self.assertGreater(len(cal_p.read_text(encoding="utf-8")), 100)

        # 5. Model card negative McNemar delta formats as "-2.5 pp", never "+-2.5 pp"
        fake_eval = {
            "grpo_enabled": False,
            "final_eval": {
                "metrics": {"pass_at_1": 0.65},
                "eval_368": {
                    "pass_at_1": {"mean": 0.65, "ci_low": 0.60, "ci_high": 0.70},
                    "pass_at_1_current": {"mean": 0.64, "ci_low": 0.59, "ci_high": 0.69},
                    "pass_at_1_auto_import": {"mean": 0.70, "ci_low": 0.65, "ci_high": 0.75},
                    "pass_at_1_repair_2r": {"mean": 0.80, "ci_low": 0.75, "ci_high": 0.85},
                    "error_histogram": {},
                },
                "eval_agent": {"agent_compile_pass": {"mean": 0.50, "ci_low": 0.40, "ci_high": 0.60}, "tool_call_valid_rate": 0.90},
                "eval_humaneval": {"kotlin_humaneval": {"mean": 0.68, "ci_low": 0.60, "ci_high": 0.76}},
                "eval_mod_b": {"mod_b_en_compliance": {"mean": 1.0, "ci_low": 1.0, "ci_high": 1.0}},
            },
            "quality_gate_checks": [],
            "comparisons": {
                "vs_winning_base_mcnemar": {"delta": -0.025, "gains_b_only": 2, "regressions_a_only": 4, "p_value": 0.5},
            },
        }
        card_neg = render_card(fake_eval, reg["Qwen/Qwen3.5-9B"], "base", gate_passed=False)
        self.assertIn("-2.5 pp", card_neg)
        self.assertNotIn("+-2.5 pp", card_neg)

        # 6. upload_folder_resilient always excludes .cache/** & *.tmp and GGUF export uses prefer_large_folder=True
        seen_ignore = []

        class _CaptureApi:
            def create_repo(self, **kwargs):
                pass

            def upload_large_folder(self, **kwargs):
                seen_ignore.extend(kwargs.get("ignore_patterns") or [])

        upload_res(_CaptureApi(), Path("."), "celebibasar/DroidForge-GGUF", "rel", ignore_patterns=["calib.txt"], prefer_large_folder=True)
        self.assertIn(".cache/**", seen_ignore)
        self.assertIn("*.tmp", seen_ignore)
        self.assertIn("calib.txt", seen_ignore)
        cells = get_code_cells(load_notebook())
        self.assertNotIn("prefer_large_folder=False", cells["sec13-export-publish"])

    def test_docs_and_configs_match_live_notebook_invariants(self):
        gemini = (REPO_ROOT / "GEMINI.md").read_text(encoding="utf-8")
        bench = (REPO_ROOT / "benchmarks" / "README.md").read_text(encoding="utf-8")
        tools_cfg = json.loads(TOOLS_PATH.read_text(encoding="utf-8"))

        # 1. Core invariants & symbols synced in GEMINI.md and benchmarks/README.md
        hygiene_ver = self.ns["DATA_HYGIENE_VERSION"]
        self.assertIn(hygiene_ver, gemini)
        self.assertIn(hygiene_ver, bench)
        for token in (
            "data_audit.json",
            "publish_only",
            "build_dataset",
            "<|tool_response>",
            "JetBrains/Kotlin_HumanEval",
            "BUILTIN_ANDROID_STUDIO_AGENT_TASKS",
            "BUILTIN_KOTLIN_HUMANEVAL",
            "DroidForge-Bench",
            "<MODEL_SLUG>",
        ):
            self.assertIn(token, gemini, f"GEMINI.md missing invariant '{token}'")
            if token not in ("data_audit.json", "publish_only", "build_dataset", "<|tool_response>"):
                self.assertIn(token, bench, f"benchmarks/README.md missing invariant '{token}'")

        self.assertIn("torch_dtype=", gemini)
        self.assertIn("dtype=", gemini)
        self.assertIn("androidx.hilt:hilt-compiler:1.4.0", gemini)
        self.assertIn("upload_folder_resilient", gemini)
        self.assertIn("-c 512 -b 512 -ngl 99 --chunks 64", gemini)
        self.assertIn(r"^[A-Za-z0-9]{9}$", gemini)
        self.assertIn("[CALL_ID]", gemini)

        # 2. Exact TIER_TRAINING_PROFILES table values in GEMINI.md match notebook
        profiles = self.ns["TIER_TRAINING_PROFILES"]
        for tier, prof in profiles.items():
            m = re.search(
                rf"^\|\s*`{tier}`\s*\|\s*`([^`]+)`\s*\|\s*`(\d+)\s*/\s*(\d+)`\s*\|\s*`(\d+)`\s*\|\s*`(\d+)`\s*\|\s*`([^`]+)`\s*\|\s*`(\d+)\s*/\s*(\d+)`\s*\|$",
                gemini,
                flags=re.MULTILINE,
            )
            self.assertIsNotNone(m, f"GEMINI.md missing TIER_TRAINING_PROFILES row for '{tier}'")
            self.assertAlmostEqual(float(m.group(1)), prof["sft_lr"], places=10)
            self.assertEqual(int(m.group(2)), prof["sft_lora_r"])
            self.assertEqual(int(m.group(3)), prof["sft_lora_alpha"])
            self.assertEqual(int(m.group(4)), prof["sft_max_seq_len"])
            self.assertEqual(int(m.group(5)), prof["sft_agent_max_seq_len"])
            self.assertAlmostEqual(float(m.group(6)), prof["dpo_lr"], places=10)
            self.assertEqual(int(m.group(7)), prof["dpo_lora_r"])
            self.assertEqual(int(m.group(8)), prof["dpo_lora_alpha"])

        # 3. Exact QUALITY_GATES table values in benchmarks/README.md match notebook
        gates = self.ns["QUALITY_GATES"]
        for tier, thr in gates.items():
            m = re.search(
                rf"^\|\s*\*\*`{tier}`[^|]*\|\s*`>=\s*([0-9.]+)%`\s*\|\s*`>=\s*([0-9.]+)%`\s*\|\s*`>=\s*([0-9.]+)%`\s*\|\s*`>=\s*([0-9.]+)%`\s*\|\s*`>=\s*([0-9.]+)%`\s*\|",
                bench,
                flags=re.MULTILINE,
            )
            self.assertIsNotNone(m, f"benchmarks/README.md missing QUALITY_GATES row for '{tier}'")
            self.assertAlmostEqual(float(m.group(1)) / 100.0, thr["pass_at_1"], places=6)
            self.assertAlmostEqual(float(m.group(2)) / 100.0, thr["pass_at_1_current"], places=6)
            self.assertAlmostEqual(float(m.group(3)) / 100.0, thr["agent_compile_pass"], places=6)
            self.assertAlmostEqual(float(m.group(4)) / 100.0, thr["kotlin_humaneval"], places=6)
            self.assertAlmostEqual(float(m.group(5)) / 100.0, thr["mod_b_en_compliance"], places=6)

        # 4. Built-in fallback suite counts match docs & configs/agent_tools.json matches ModelRegistry
        self.assertEqual(len(self.ns["BUILTIN_ANDROID_STUDIO_AGENT_TASKS"]), 10)
        self.assertEqual(len(self.ns["BUILTIN_KOTLIN_HUMANEVAL"]), 25)
        self.assertEqual(len(self.ns["MOD_B_TURKISH_PROBES"]), 10)
        self.assertIn("BUILTIN_ANDROID_STUDIO_AGENT_TASKS", gemini)
        self.assertIn("25-task built-in fallback", gemini)
        self.assertIn("BUILTIN_ANDROID_STUDIO_AGENT_TASKS", bench)
        self.assertIn("BUILTIN_KOTLIN_HUMANEVAL` 25 tasks", bench)

        for spec in self.ns["MODEL_REGISTRY"].values():
            if spec.family in tools_cfg["family_wire_formats"]:
                self.assertEqual(
                    list(spec.tool_stop_tokens),
                    tools_cfg["family_wire_formats"][spec.family]["tool_stop_tokens"],
                    f"tool_stop_tokens mismatch between ModelSpec({spec.model_id}) and configs/agent_tools.json",
                )
        self.assertEqual(
            self.ns["MISTRAL_CALL_ID_RE"].pattern,
            tools_cfg["family_wire_formats"]["mistral3"]["tool_call_id_regex"],
        )

    def test_zero_legacy_coupling_local_import_map_and_clean_slate_data_factory(self):
        import zipfile

        # 1. Zero legacy droidsenior_v3 / DroidSenior-7B coupling in repo docs, configs, and notebook
        for rel in (
            "notebooks/DroidForge_Studio_Colab.ipynb",
            "configs/versions.json",
            "GEMINI.md",
            "README.md",
            "benchmarks/README.md",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for forbidden in ("droidsenior_v3", "DroidSenior-7B", "DRIVE_SOURCE_ROOT", "r5/teacher_eval", "r7/sft_dataset", "r10/agent_dataset"):
                self.assertNotIn(forbidden, txt, f"Legacy reference '{forbidden}' found in {rel}")

        # 2. Clean-slate single-shot targets & defaults verified
        self.assertEqual(self.ns["TARGET_BENCH_COMPILE"], 300)
        self.assertEqual(self.ns["TARGET_BENCH_AGENT"], 50)
        self.assertEqual(self.ns["TARGET_SFT_VERIFIED"], 6000)
        self.assertEqual(self.ns["TARGET_AGENT_VERIFIED"], 2500)
        self.assertEqual(self.ns["TARGET_DPO_VERIFIED"], 1500)
        self.assertTrue(self.ns["ENABLE_GRPO"])
        self.assertEqual(len(self.ns["ANDROID_DOMAIN_TAXONOMY"]), 15)

        # 3. Local Gradle JAR/AAR import_map extractor skips internal/Kt/$ and respects package priority
        extract_imp = self.ns["extract_import_map_from_gradle_cache"]
        with tempfile.TemporaryDirectory() as td:
            gh = Path(td) / "gradle_home"
            mod_dir = gh / "caches" / "modules-2" / "files-2.1" / "pkg" / "1.0"
            mod_dir.mkdir(parents=True, exist_ok=True)
            jar1 = mod_dir / "sample.jar"
            with zipfile.ZipFile(jar1, "w") as zf:
                zf.writestr("androidx/compose/material/Text.class", b"")
                zf.writestr("androidx/compose/material3/Text.class", b"")
                zf.writestr("java/util/concurrent/Flow.class", b"")
                zf.writestr("kotlinx/coroutines/flow/Flow.class", b"")
                zf.writestr("androidx/room/internal/InternalDao.class", b"")
                zf.writestr("androidx/room/Room$Companion.class", b"")
                zf.writestr("androidx/room/RoomKt.class", b"")
            aar1 = mod_dir / "room.aar"
            import io
            inner = io.BytesIO()
            with zipfile.ZipFile(inner, "w") as izf:
                izf.writestr("androidx/room/Entity.class", b"")
            with zipfile.ZipFile(aar1, "w") as azf:
                azf.writestr("classes.jar", inner.getvalue())

            imp = extract_imp(
                gh, None, Path(td) / "import_map.json",
                jar_facts_index={"rememberSaveable": ["androidx.compose.runtime.saveable.fun rememberSaveable()"]},
            )
            self.assertEqual(imp["Text"], "androidx.compose.material3.Text")
            self.assertEqual(imp["Flow"], "kotlinx.coroutines.flow.Flow")
            self.assertEqual(imp["Entity"], "androidx.room.Entity")
            self.assertEqual(imp["rememberSaveable"], "androidx.compose.runtime.saveable.rememberSaveable")
            self.assertNotIn("InternalDao", imp)
            self.assertNotIn("RoomKt", imp)

            # 4. OSS Android context miner extracts multi-file feature slices while skipping build/ and .git/
            oss = Path(td) / "oss_repos"
            good_dir = oss / "nowinandroid" / "feature" / "notes"
            bad_dir = oss / "nowinandroid" / "build" / "generated"
            good_dir.mkdir(parents=True)
            bad_dir.mkdir(parents=True)
            (good_dir / "NoteViewModel.kt").write_text(
                "package com.example.notes\nimport androidx.lifecycle.ViewModel\nimport kotlinx.coroutines.flow.StateFlow\n"
                "@HiltViewModel\nclass NoteViewModel : ViewModel() {\n" + ("    val x = 1\n" * 15) + "}\n",
                encoding="utf-8",
            )
            (bad_dir / "Gen.kt").write_text("class IgnoredBuildFile {\n" + ("    val y = 2\n" * 20) + "}\n", encoding="utf-8")
            ctxs = self.ns["mine_oss_android_contexts"](oss)
            self.assertEqual(len(ctxs), 1)
            self.assertEqual(ctxs[0]["repo"], "nowinandroid")
            self.assertIn("NoteViewModel.kt", [f["name"] for f in ctxs[0]["files"]])

        # 5. JSON payload extraction & multi-file agent task spec validation
        ext_json = self.ns["_extract_json_payload"]
        is_valid_spec = self.ns["_is_valid_agent_task_spec"]
        self.assertEqual(ext_json('```json\n["Prompt A", "Prompt B"]\n```'), ["Prompt A", "Prompt B"])
        good_spec = {
            "prompt": "Fix the Room DAO and Hilt ViewModel across two Kotlin files and verify with run_gradle.",
            "files": {
                "app/src/main/java/com/droidforge/notes/NoteDao.kt": "package com.droidforge.notes\n@Dao interface NoteDao { fun all(): List<String> }",
                "app/src/main/java/com/droidforge/notes/NoteVm.kt": "package com.droidforge.notes\nclass NoteVm(private val dao: NoteDao)",
            },
        }
        self.assertTrue(is_valid_spec(good_spec))
        bad_traversal = {
            "prompt": good_spec["prompt"],
            "files": {"../escape.kt": "class A\n" * 10, "app/B.kt": "class B\n" * 10},
        }
        self.assertFalse(is_valid_spec(bad_traversal))
        self.assertFalse(is_valid_spec({"prompt": good_spec["prompt"], "files": {"app/OnlyOne.kt": "class A\n" * 10}}))

    def test_zero_offload_guard_vllm_client_and_concurrent_compile_batch(self):
        # 1. Native FP8 inference on >=72 GB GPUs MUST force single-GPU device_map={"": 0} (never "auto")
        resolve_dm = self.ns["resolve_device_map_for_strategy"]
        self.assertEqual(resolve_dm("native_fp8_inference", 95.0), {"": 0})
        self.assertEqual(resolve_dm("native_fp8_inference", 80.0), {"": 0})
        self.assertEqual(resolve_dm("native_fp8_inference", 48.0), "auto")
        self.assertEqual(resolve_dm("bf16_lora", 95.0), "auto")

        # 2. assert_no_cpu_offload fails fast on CUDA when accelerate spills any module/tensor to CPU/meta
        assert_no_offload = self.ns["assert_no_cpu_offload"]
        torch_mod = self.ns["torch"]
        orig_is_avail = torch_mod.cuda.is_available
        try:
            torch_mod.cuda.is_available = lambda: True

            class _FakeParam:
                def __init__(self, dev: str):
                    self.device = dev

            class _OffloadedModel:
                hf_device_map = {"model.layers.0": 0, "model.layers.35": "cpu"}
                def named_parameters(self):
                    return [("layers.0.w", _FakeParam("cuda:0")), ("layers.35.w", _FakeParam("meta"))]

            with self.assertRaises(RuntimeError):
                assert_no_offload(_OffloadedModel(), "Qwen/Qwen4-35B-A3B-FP8")

            class _GpuOnlyModel:
                hf_device_map = {"": 0}
                def named_parameters(self):
                    return [("layers.0.w", _FakeParam("cuda:0")), ("layers.35.w", _FakeParam("cuda:0"))]

            stats = assert_no_offload(_GpuOnlyModel(), "Qwen/Qwen4-35B-A3B-FP8")
            self.assertEqual(stats["offloaded_param_tensors"], 0)
            self.assertEqual(stats["offloaded_map_entries"], 0)
        finally:
            torch_mod.cuda.is_available = orig_is_avail

        # 3. LocalVLLMTeacherClient payload, family-aware launch flags, env isolation, tool parsing & think stripping
        spec_q36 = self.ns["MODEL_REGISTRY"]["Qwen/Qwen3.6-35B-A3B-FP8"]
        client = self.ns["LocalVLLMTeacherClient"]("Qwen/Qwen3.6-35B-A3B-FP8", spec_q36)
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", client._child_env())
        q36_cmds = dict(client._build_launch_cmds("/content/vllm_venv/bin/vllm"))
        self.assertIn("--language-model-only", q36_cmds["optimized_qwen3_5_moe"])
        self.assertIn("qwen3_xml", q36_cmds["optimized_qwen3_5_moe"])
        self.assertIn("qwen3", q36_cmds["optimized_qwen3_5_moe"])

        # Text-only Qwen3-Coder-Next-FP8 must NOT pass --language-model-only or enable_thinking
        spec_coder = self.ns["MODEL_REGISTRY"]["Qwen/Qwen3-Coder-Next-FP8"]
        coder_client = self.ns["LocalVLLMTeacherClient"]("Qwen/Qwen3-Coder-Next-FP8", spec_coder)
        coder_cmds = dict(coder_client._build_launch_cmds("/content/vllm_venv/bin/vllm"))
        self.assertNotIn("--language-model-only", coder_cmds["optimized_qwen3_coder_next"])
        self.assertIn("qwen3_coder", coder_cmds["optimized_qwen3_coder_next"])
        self.assertNotIn("--reasoning-parser", coder_cmds["optimized_qwen3_coder_next"])
        self.assertNotIn("chat_template_kwargs", coder_client.build_chat_payload([{"role": "user", "content": "Hi"}]))

        payload = client.build_chat_payload(
            messages=[{"role": "user", "content": "Hello"}],
            tools=[{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
            max_new_tokens=512,
            temperature=0.3,
        )
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["tool_choice"], "auto")

        # Structured OpenAI tool_calls response -> canonical dict args + think block stripped
        txt, calls, ntok = client.parse_chat_response(
            {
                "choices": [{
                    "message": {
                        "content": "<think>internal reasoning</think>Inspecting file now.",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "open_file", "arguments": '{"file_path": "app/Main.kt"}'},
                        }],
                    }
                }],
                "usage": {"completion_tokens": 42},
            },
            has_tools=True,
        )
        self.assertEqual(txt, "Inspecting file now.")
        self.assertEqual(ntok, 42)
        self.assertEqual(calls, [{"name": "read_file", "arguments": {"path": "app/Main.kt"}}])

        # Fallback XML <tool_call> parsing when server omits structured tool_calls
        _, xml_calls, _ = client.parse_chat_response(
            {
                "choices": [{
                    "message": {
                        "content": (
                            "<tool_call>\n<function=edit_file>\n"
                            "<parameter=path>\napp/Main.kt\n</parameter>\n"
                            "<parameter=target>\nval x = 1\n</parameter>\n"
                            "<parameter=replacement>\nval x = 2\n</parameter>\n"
                            "</function>\n</tool_call>"
                        )
                    }
                }]
            },
            has_tools=True,
        )
        self.assertEqual(len(xml_calls), 1)
        self.assertEqual(xml_calls[0]["name"], "edit_file")
        self.assertEqual(xml_calls[0]["arguments"]["replacement"], "val x = 2")

        # 4. GradleVerifier thread lock + _solve_and_verify_compile_batch 1st-attempt & JAR-Facts repair
        with tempfile.TemporaryDirectory() as td:
            v = self.ns["GradleVerifier"](Path(td), self.ns["VERSIONS_CFG"])
            self.assertTrue(hasattr(v, "_compile_lock"))

        class _MockTeacher:
            backend_name = "vllm_local"
            def __init__(self):
                self.calls = 0
            def chat_batch(self, reqs, max_workers=8):
                self.calls += 1
                if self.calls == 1:
                    # Prompt 0 compiles clean, Prompt 1 fails attempt 1
                    return [
                        ("Here is the implementation:\n```kotlin\npackage com.droidforge.eval\nclass GoodOk { fun ok() = 1 }\n```", [], 50, 0.1),
                        ("Here is attempt one:\n```kotlin\npackage com.droidforge.eval\nclass BrokenFirst { fun x() = MissingSymbol() }\n```", [], 50, 0.1),
                    ]
                # Repair round fixes Prompt 1
                return [
                    ("Fixed with clean Kotlin:\n```kotlin\npackage com.droidforge.eval\nclass FixedSecond { fun x() = 42 }\n```", [], 55, 0.1),
                ]

        class _MockVerifier:
            def compile_files(self, files, offline=True):
                code = "\n".join(c for _, c in files)
                if "MissingSymbol" in code:
                    return {
                        "compiled": False,
                        "category": "unresolved_reference",
                        "error_lines": ["Unresolved reference 'MissingSymbol'"],
                        "warning_lines": [],
                        "has_deprecation": False,
                        "timed_out": False,
                        "raw_output": "",
                    }
                return {
                    "compiled": True,
                    "category": "none",
                    "error_lines": [],
                    "warning_lines": [],
                    "has_deprecation": False,
                    "timed_out": False,
                    "raw_output": "",
                }

        orig_verifier = self.ns["VERIFIER"]
        try:
            self.ns["VERIFIER"] = _MockVerifier()
            results, tot_toks, _ = self.ns["_solve_and_verify_compile_batch"](
                _MockTeacher(),
                ["Write GoodOk class in Kotlin.", "Write FixedSecond class in Kotlin."],
                max_repair_rounds=2,
            )
            self.assertEqual(len(results), 2)
            self.assertTrue(results[0]["ok"] and not results[0]["repaired"])
            self.assertTrue(results[1]["ok"] and results[1]["repaired"])
            self.assertIn("FixedSecond", results[1]["chosen"])
            self.assertIn("BrokenFirst", results[1]["rejected"])
            self.assertEqual(tot_toks, 155)
        finally:
            self.ns["VERIFIER"] = orig_verifier

    def test_parallel_gradle_pool_json_recovery_import_and_optin_hints(self):
        # 1. Resilient JSON array recovery for truncated arrays & wrapped objects
        ext_json = self.ns["_extract_json_payload"]
        truncated = (
            '[\n'
            '  "Implement a Room 2.8.5 DAO with Flow query and upsert transaction in Kotlin.",\n'
            '  "Build a Material 3 PullToRefreshBox screen with immutable UiState and HiltViewModel.",\n'
            '  "This third prompt got cut off mid-sentence before closing quote'
        )
        recovered = ext_json(truncated, expect_list=True)
        self.assertEqual(len(recovered), 2)
        self.assertIn("Room 2.8.5", recovered[0])
        self.assertIn("PullToRefreshBox", recovered[1])
        self.assertEqual(
            ext_json('{"prompts": ["Prompt one with enough length here.", "Prompt two with enough length here."]}', expect_list=True),
            ["Prompt one with enough length here.", "Prompt two with enough length here."],
        )

        # 2. lookup_import_hints & build_repair_prompt @OptIn / R.* hints
        lookup_imp = self.ns["lookup_import_hints"]
        build_rep = self.ns["build_repair_prompt"]
        errs = [
            "e: Candidate_0.kt:12:5 Unresolved reference 'PullToRefreshBox'",
            "e: Candidate_0.kt:42:13 This material API is experimental and is likely to change or to be removed in the future.",
            "e: Candidate_0.kt:55:21 Unresolved reference 'R'",
        ]
        hints = lookup_imp(errs, {"PullToRefreshBox": "androidx.compose.material3.pulltorefresh.PullToRefreshBox"})
        self.assertEqual(hints, ["import androidx.compose.material3.pulltorefresh.PullToRefreshBox"])
        rep_prompt = build_rep(errs, ["androidx.compose.material3.pulltorefresh.fun PullToRefreshBox(...)"], import_hints=hints)
        self.assertIn("import androidx.compose.material3.pulltorefresh.PullToRefreshBox", rep_prompt)
        self.assertIn("@OptIn(ExperimentalMaterial3Api::class)", rep_prompt)
        self.assertIn("R.string/R.drawable/R.id", rep_prompt)

        # 3. build_seed_prompt_request filters uninstalled OSS packages (e.g. androidx.tracing)
        seed_req = self.ns["build_seed_prompt_request"](
            {"domain": "compose_material3_state", "focus": "Compose Material3"},
            "greenfield_implementation",
            "senior",
            oss_ctx={
                "libraries": ["androidx.tracing", "com.google.samples.apps", "androidx.compose.material3", "androidx.room"],
                "files": [{"name": "FeedScreen.kt", "decls": ["@Composable fun FeedScreen()"]}],
            },
            batch_size=8,
            for_benchmark=True,
        )
        self.assertIn("androidx.compose.material3", seed_req)
        self.assertIn("androidx.room", seed_req)
        self.assertNotIn("androidx.tracing", seed_req)
        self.assertNotIn("com.google.samples", seed_req)

        # 4. GradleVerifierPool.compile_batch executes across multiple workers and preserves order
        class _FakeWorker:
            def __init__(self, wid: int):
                self.wid = wid
                self.project_dir = Path(f"/tmp/w{wid}")
                self.versions_cfg = {}
                self.timeout_sec = 30
            def _gradle_cmd(self):
                return ["gradle"]
            def compile_files(self, kf, offline=True):
                return {"compiled": True, "tag": kf[0][0], "worker": self.wid}

        pool = self.ns["GradleVerifierPool"](_FakeWorker(0), num_workers=1)
        w1 = _FakeWorker(1)
        pool.workers.append(w1)
        pool._pool.put(w1)
        batch_out = pool.compile_batch(
            [[("A.kt", "class A")], [("B.kt", "class B")], [("C.kt", "class C")]],
            offline=True,
        )
        self.assertEqual([r["tag"] for r in batch_out], ["A.kt", "B.kt", "C.kt"])

        # 5. OpenAI/vLLM HTTP 400 regression guard: tool_calls[].function.arguments serialized to JSON str
        #    without mutating caller dict messages, plus max_tokens clamping & resilient rollout error handling
        spec_q36 = self.ns["MODEL_REGISTRY"]["Qwen/Qwen3.6-35B-A3B-FP8"]
        vclient = self.ns["LocalVLLMTeacherClient"]("Qwen/Qwen3.6-35B-A3B-FP8", spec_q36, max_model_len=2048)
        raw_msgs = [
            {"role": "system", "content": "You are DroidForge."},
            {"role": "user", "content": "Fix Main.kt"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "df0000001",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": "app/Main.kt", "start_line": 1}},
                }],
            },
            {"role": "tool", "tool_call_id": "df0000001", "name": "read_file", "content": "package com.demo\nclass A"},
        ]
        pl = vclient.build_chat_payload(raw_msgs, max_new_tokens=1024)
        wire_args = pl["messages"][2]["tool_calls"][0]["function"]["arguments"]
        self.assertIsInstance(wire_args, str)
        self.assertEqual(json.loads(wire_args), {"path": "app/Main.kt", "start_line": 1})
        # Caller's dict-typed training messages MUST remain unmutated
        self.assertIsInstance(raw_msgs[2]["tool_calls"][0]["function"]["arguments"], dict)

        # Clamps max_tokens when prompt is large so vLLM never returns HTTP 400 max_model_len overflow
        huge_pl = vclient.build_chat_payload([{"role": "user", "content": "x" * 5000}], max_new_tokens=2048)
        self.assertLessEqual(huge_pl["max_tokens"], 512)
        self.assertGreaterEqual(huge_pl["max_tokens"], 256)

        # _synthesize_verified_agent_trajectory returns None cleanly instead of crashing if teacher.chat raises
        class _FailingTeacher:
            def chat(self, **kwargs):
                raise RuntimeError("vLLM HTTP 400: simulated bad request")

        spec_task = {
            "prompt": "Fix the bug in Main.kt and verify via Gradle.",
            "files": {
                "app/src/main/java/com/demo/A.kt": "package com.demo\nclass A { fun ok() = 1 }\n",
                "app/src/main/java/com/demo/B.kt": "package com.demo\nclass B { fun ok() = 2 }\n",
            },
        }
        trace, _, _ = self.ns["_synthesize_verified_agent_trajectory"](_FailingTeacher(), spec_task, "test_err")
        self.assertIsNone(trace)


if __name__ == "__main__":
    unittest.main()
