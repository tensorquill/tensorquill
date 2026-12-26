"""Keep library interpretation in integrations and readers. Check reviewed operations exactly."""

import ast
from collections import Counter
from io import StringIO
import os
from pathlib import Path
import re
import subprocess
import sys
import tokenize

import pytest

from _framework_sites import ALLOWED, CONVENTIONS

SDK = Path(__file__).resolve().parents[1]
PACKAGE = SDK / "src/tensorquill"


def test_allowances_match_exactly_once_at_their_declared_places(tmp_path):
    file = tmp_path / "core.py"
    read = 'return getattr(value, "main_grad")'
    file.write_text("def watch(value):\n    # moved\n    " + read + "\n")
    entry = ("core.py", "watch", read, 1)
    reviewed = [("Read the specific slot here.", [entry])]
    check(tmp_path, reviewed)
    for bad in (reviewed * 2, [("", [entry])], [("reason", [entry, entry])],
                [("reason", [("core.py", "*", read, 1)])], [("reason", [(*entry[:3], 2)])],
                [("reason", [("core.py", "watch", "getattr", 1)])]):
        with pytest.raises(ValueError):
            check(tmp_path, bad)
    file.write_text("def watch(value):\n    if ok:\n        " + read + "\n")
    guarded = [("Only after the check.", [(*entry, "ok")])]
    check(tmp_path, guarded)
    file.write_text(file.read_text().replace("if ok:", "if other:"))
    with pytest.raises(ValueError, match="core.py"):
        check(tmp_path, guarded)
    file.write_text("def watch(value):\n    " + read + "\n")
    original = file.read_text()
    plain = "return model.module"
    file.write_text(original.replace(read, plain) + "\ndef other(model):\n    " + plain + "\n")
    with pytest.raises(ValueError, match="unapproved"):
        check(tmp_path, [("Use the inner object only in watch.", [("core.py", "watch", plain, 1)])])
    for changed in (original * 2, original + "\ndef watch(value): pass\n", original.replace("watch", "other"),
                    original.replace("value", "obj"), original.replace(read, "pass"),
                    original + "\ndef other(value):\n    " + read + "\n"):
        file.write_text(changed)
        with pytest.raises(ValueError, match="core.py"):
            check(tmp_path, reviewed)


def _statements(text):
    """Logical statements retain the operation (assignment, test, import, decorator, etc.)."""
    parts = []
    first = None
    for token in tokenize.generate_tokens(StringIO(text).readline):
        if token.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.NL, tokenize.COMMENT, tokenize.ENDMARKER):
            continue
        if token.type == tokenize.NEWLINE:
            if parts:
                yield first, token.start[0], tuple(parts)
                parts = []
        else:
            if not parts:
                first = token.start[0]
            parts.append(token.string)


def _owners(tree, path, reviewed):
    owners = {}
    definitions = set()

    def visit(node, owner):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = ".".join(filter(None, (owner, node.name)))
            if owner in definitions and owner in reviewed:
                raise ValueError(f"{path}:{node.lineno} duplicate owner {owner}")
            definitions.add(owner)
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            for line in range(start, node.end_lineno + 1):
                owners[line] = owner
        elif not owner and isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name):
                if target.id in definitions and target.id in reviewed:
                    raise ValueError(f"{path}:{node.lineno} duplicate binding {target.id}")
                definitions.add(target.id)
                owners[node.lineno] = target.id
        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(tree, "")
    return owners


def _guards(tree):
    """The nearest branch distinguishes repeated operations in the same function."""
    guards = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            for item in node.body:
                for line in range(item.lineno, item.end_lineno + 1):
                    guards[line] = node.test
    return guards


def _expected(reviewed):
    expected = {}
    guarded = set()
    for reason, sites in reviewed:
        if not reason.strip() or not sites:
            raise ValueError("missing reason or sites")
        for path, owner, text, count, *guard in sites:
            if (not re.fullmatch(r"(?:\w+/)*\w+\.py", path)
                    or not re.fullmatch(r"(?:\w+\.)*\w+|<module>", owner)
                    or type(count) is not int or count <= 0):
                raise ValueError(f"invalid site {path} {owner} {count}")
            [(_, _, tokens)] = _statements(text)
            key = path, owner, tokens
            if guard:
                [condition] = guard
                guarded.add(key)
                key = (*key, condition)
            if key in expected:
                raise ValueError(f"duplicate site {path} {owner}: {text}")
            expected[key] = count
    if guarded.intersection(expected):
        raise ValueError("ambiguous guarded site")
    return expected, guarded


# This vocabulary stays even if a reviewed operation is removed. Plain tensor
# arithmetic and ordinary public torch imports are part of the SDK's platform.
_EXTERNAL = set("torch numpy pyarrow mcp mcp_types anyio tensorquill".split())
_FAMILY = re.compile(
    r"(?<![a-z0-9])(?:lightning|pytorch[-_]lightning|transformers|hugging[ _-]?face|accelerate|"
    r"olmo[-_]core|megatron|peft|datasets(?=\.)|torchdata|flash[-_]?(?:attn|attention)\w*|deepspeed\w*|"
    r"torchao\w*|axolotl\w*|liger\w*|cut[-_]?cross[-_]?entropy\w*|"
    r"bitsandbytes|transformer_engine|xformers|trl|torchtitan|fairseq|horovod|wandb|mlflow|"
    r"mixtral\w*|olmoe\w*|qwen[23][_-]?moe\w*|deepseek\w*|granite\w*|gpt[-_]?2\w*|llama\w*|"
    r"pynvml|nvml(?:Device|Event|Init|Shutdown|Error|_CLOCK|_TEMPERATURE|_MEMORY|_VOLATILE)\w*|\.safetensors|violations_summary\.json)(?![a-z0-9])", re.I)
_MARKS = set("""
Trainer TrainerCallback Accelerator AcceleratedOptimizer LightningModule DataLoaderShard SkipStepAdamW
AttentionBackend TorchAttentionBackend TEAttentionBackend main_grad main_param_sharded ddp_config
use_distributed_optimizer _attn_implementation sub_configs _flash_fn _flash_varlen_fn _flash_with_kvcache_fn
decoder_sparse_step mlp_only_layers num_hidden_layers first_k_dense_replace num_experts_per_tok n_routed_experts
num_local_experts peft_config peft_type active_adapter active_adapters adapter_config.json
modules_to_save lora_magnitude_vector lora_alpha alpha_pattern rank_pattern layers_to_transform target_modules
base_model_name_or_path use_dora use_rslora task_type builder_name config_name _sampler_iter_yielded _num_yielded
set_stance stepfix cp_enabled sync_gradients gradient_accumulation_steps current_gradient_accumulation_steps
sanity_checking handles_gradient_accumulation precision_plugin is_main_process on_before_optimizer_step
save_to_json _get_output_dir _save_checkpoint should_evaluate cu_doc_lens cu_doc_lens_k cu_doc_lens_q
q_descale k_descale v_descale kv_cache_manager attention_chunk alibi_slopes softmax_scale
torch.distributed torch.optim. torch.distributed.optim.named_optimizer torch.distributed.checkpoint.state_dict
torch.distributed.algorithms._checkpoint torch.distributed.fsdp torch.__version__
Adam AdamW RAdam NAdam SparseAdam Optimizer register_optimizer_step_pre_hook register_optimizer_step_post_hook
foreach_optimizer_step _dynamo _C _is_compiling _get_name _wrapped_module _saved_tensors_hooks_disable
_growth_tracker _optimizer_step_post_hooks _get_fsdp_state _checkpoint_hook _fsdp_state _init_optim_state
get_num_threads untyped_storage register_load_state_dict_pre_hook get_device_properties get_device_name
exp_avg exp_avg_sq max_exp_avg_sq initial_lr momentum_buffer amsgrad maximize
DistributedDataParallel DTensor FSDP FSDPModule FullyShardedDataParallel _BaseDataLoaderIter
_autograd _current_graph_task_id _get_backend _get_default_store _get_fsdp_state _get_nvml_device_index
_per_optimizer_states _rank_not_in_group _state_ctx _training_state _unsafe_set_version_counter
_cast_forward_inputs _cast_output_dtype _checkpoint_wrapped_module _extra_state _fsdp_flattened
_fsdp_param_group _fsdp_param_groups _fsdp_wrapped_module _global_optimizer_pre_hooks _growth_tracker
_init_group _init_optim_state _is_flat_param _is_fsdp_managed_module _last_lr _non_persistent_buffers_set
_optimizer_step_pre_hooks _orig_mod _step_count mark_static_address profile_hook_step allow_in_graph
clip_grad_norm_ distributed_c10d is_dynamo_compiling is_compiling get_current_meta register_forward_hook
register_forward_pre_hook register_load_state_dict_post_hook scaled_dot_product_attention unshard reshard
is_partial is_replicate is_shard get_coordinate memory_stats_as_nested_dict recommended_max_memory
found_inf_per_device log_metric log_metrics active_run weight_map __metadata__ collective_seq_id pg_config
get_output_embeddings apply_chat_template convert_ids_to_tokens assistant_masks tensorquill_updates
train/loss global_step global_steps
buffer_start _version _modules _scale to_local _DTensor device_mesh placements _foreach_norm
CUBLAS_WORKSPACE_CONFIG CUDA_DEVICE_MAX_CONNECTIONS GROUP_WORLD_SIZE LOCAL_RANK RANK WORLD_SIZE
Float8Linear WeightWithDynamicFloat8CastTensor _linear_mm_config single_partition_of_fp32_groups bit16_groups_flat
find_spec
""".split())
_ENV = re.compile(r"^(?:HF|TRANSFORMERS|ACCELERATE|WANDB|MLFLOW|PL|MEGATRON|OLMO|DEEPSPEED|"
                  r"SLURM|OMPI|PMI|TORCHELASTIC|CUDA|CUBLAS)_")
_FILE = re.compile(r"(?:^|/)(?:trainer_state\.json|(?:rng_state|random_states|dl_state_dict)"
                   r"|(?:adapter_model|pytorch_model|model|optimizer|scheduler|scaler|sampler)[_.\d-].*"
                   r"(?:bin|safetensors|pt|pth|pkl|json)$)")
_NATIVE = re.compile(r"\btorch(?:\.\w+)*\.(?:_\w+|compiler|distributed\.fsdp|optim\.optimizer)\b")


def _known(text):
    return (text in _MARKS or re.fullmatch(
        r"(?:HuggingFace|OlmoCore|Lightning|Accelerate|Peft|Megatron|TorchData|FlashAttention|SkipStepAdamW)\w*Reader", text)
            or re.search(r"(?:^|\.)readers\.(?!_routers\b)\w+", text) or _FAMILY.search(text) or _ENV.match(text) or _FILE.search(text)
            or _NATIVE.search(text) or text.startswith("_foreach_")
            or re.search(r"\blayers\.\{i\}\.", text))


def _literal(expr, constants):
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.Name):
        return constants.get(expr.id)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _literal(expr.left, constants)
        right = _literal(expr.right, constants)
        if left is not None and right is not None:
            return left + right
    return None


# The arguments in which each call names a package, by place or by keyword. A relative name is sought in `package`.
_DISCOVERY = {"__import__": ["name"], "import_module": ["name", "package"],
              "version": ["distribution_name"], "distribution": ["distribution_name"]}


def _sought(node, constants, aliases):
    """The package looked up by name: an import by string, an installed version or an entry of sys.modules."""
    if isinstance(node, ast.Call):
        func = ast.unparse(node.func)
        func = aliases.get(func, func)
        names = ["key"] if func.endswith("sys.modules.get") else _DISCOVERY.get(func.split(".")[-1], [])
        given = dict(zip(names, node.args)) | {option.arg: option.value for option in node.keywords}
        found = [_literal(given[name], constants) for name in names if name in given]
        if found and found[0] and found[0].lstrip(".").removeprefix("tensorquill.").split(".")[0] == "integrations":
            return "integrations"
        return next((name for name in found if name and not name.startswith(".")), None)
    elif isinstance(node, ast.Subscript) and ast.unparse(node.value).endswith("sys.modules"):
        return _literal(node.slice, constants)
    elif isinstance(node, ast.Compare) and ast.unparse(node.comparators[-1]).endswith("sys.modules"):
        return _literal(node.left, constants)
    return None


_BATCH_KEYS = {"input_ids", "attention_mask", "position_ids", "loss_mask", "shift_labels"}
_SCHEMAS = {"distinct_invariants_violated", "first_violation_step", "collective_seq_id",
            "dumped_ranks", "newest_dump_time", "adapter_config"}
_LOOKUPS = {"getattr", "getattr_static", "hasattr", "setattr", "delattr"}


def _labels(node, parents):
    """Descriptions in a warning or help text. Never exclude a call or a formatted value."""
    parent = parents[node]
    if isinstance(parent, ast.Dict):
        if isinstance(parents[parent], ast.Assign) and ast.unparse(parents[parent].targets[0]) == "_RUN_ID_SOURCES":
            return node.value in {"MLFLOW_RUN_ID", "mlflow", "the MLflow run", "wandb"}
        if isinstance(parents[parent], ast.Assign) and ast.unparse(parents[parent].targets[0]) == "_CLEANER_RULES":
            return True  # the words of the shared cleaner's rules, said in a refusal or a warning of a run ID
        if isinstance(parents[parent], ast.Subscript):
            return ast.unparse(parent) == "{'mlflow': 'MLflow', 'wandb': 'W&B'}"
    if not re.search(r"\w+ \w+", node.value):
        return False
    if isinstance(parent, ast.keyword):
        return parent.arg == "help"
    if isinstance(parent, ast.JoinedStr):
        return node.value.startswith((" optimizer steps ran,", "no FSDP wrapper", "nvmlInit failed",
                                      " DeepSpeed ZeRO is not seen", "pynvml is not installed"))
    if isinstance(parent, ast.Tuple):
        return node.value.startswith(("Again on an A100 at ", "seeded_failures.py exits 1 unless "))
    if isinstance(parent, ast.Assign):
        return ast.unparse(parent.targets[0]) == "_NO_OPTIMIZER_WHY"
    return isinstance(parent, ast.Call) and ast.unparse(parent.func) == "parts.append" and (
        node.value.startswith("holds none of the model's parameters:"))


def _reader_key(node, parents):
    """Distinguish a framework lookup from the SDK's own step and metric keys."""
    key = node.value
    parent = parents[node]
    if key in {"_fingerprint", ".bin"}:
        return True
    if key == "loops":
        return not (isinstance(parent, ast.Subscript) and isinstance(parent.ctx, ast.Store))
    if key in {"tokens", "labels"}:
        if isinstance(parent, ast.Subscript):
            return ast.unparse(parent.value).split(".")[-1] == "batch"
        if isinstance(parent, ast.Call):
            return ast.unparse(parent.func).split(".")[-2:] in (["batch", "get"], ["batch", "pop"])
    if key in {"dataset_name", "split"} and isinstance(parent, ast.Call):
        return ast.unparse(parent.func) == "_dataset_attr"
    if key == "datasets":
        return isinstance(parent, ast.Subscript) and ast.unparse(parent.value) == "sys.modules"
    return False


def _marks(tree):
    docstrings = {node.body[0].value for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and ast.get_docstring(node, clean=False) is not None}
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    constants = {}
    lists = {}
    aliases = {}
    for binding in ast.walk(tree):
        if isinstance(binding, ast.ImportFrom) and binding.module in {"importlib", "importlib.metadata", "builtins"}:
            aliases.update({part.asname: part.name for part in binding.names if part.asname and part.name in _DISCOVERY})
        if isinstance(binding, ast.Assign) and isinstance(binding.targets[0], ast.Name):
            if isinstance(binding.value, (ast.Tuple, ast.List, ast.Set)):
                lists[binding.targets[0].id] = binding.value
    allowed = sys.stdlib_module_names | _EXTERNAL
    torch_names = {"torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            constants[node.targets[0].id] = _literal(node.value, constants)
        elif (isinstance(node, ast.Assign) and isinstance(node.targets[0], (ast.Tuple, ast.List))
              and isinstance(node.value, (ast.Tuple, ast.List)) and len(node.targets[0].elts) == len(node.value.elts)):
            for target, value in zip(node.targets[0].elts, node.value.elts):
                if isinstance(target, ast.Name):
                    constants[target.id] = _literal(value, constants)
        if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.target, ast.Name):
            items = lists.get(node.iter.id) if isinstance(node.iter, ast.Name) else node.iter
            if isinstance(items, (ast.List, ast.Tuple, ast.Set)):
                for expr in items.elts:
                    key = _literal(expr, constants)
                    if key in {"_fingerprint", "step_skipped", "dataset_name"}:
                        yield expr.lineno
                    if key and key.split(".")[0] not in allowed:
                        body = parents[node] if isinstance(node, ast.comprehension) else node
                        values = {**constants, node.target.id: key}
                        if any(_sought(part, values, aliases) == key for part in ast.walk(body)):
                            yield expr.lineno
        sought = _sought(node, constants, aliases)
        if sought and sought.split(".")[0] not in allowed:
            yield node.lineno
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for part in node.names:
                module = node.module if isinstance(node, ast.ImportFrom) else part.name
                if not getattr(node, "level", 0) and module.split(".")[0] not in sys.stdlib_module_names | _EXTERNAL:
                    yield node.lineno
                if module and module.removeprefix("tensorquill.").split(".")[0] == "integrations":
                    yield node.lineno
                if module and module.removeprefix("tensorquill.").startswith("readers.") and (
                    module.removeprefix("tensorquill.") != "readers._routers"
                ):
                    yield node.lineno
                if module and module.split(".")[0] == "torch":
                    torch_names.add(part.asname or part.name.split(".")[0])
                    if isinstance(node, ast.ImportFrom) and part.name.startswith("_"):
                        yield node.lineno
                if (isinstance(node, ast.ImportFrom) and node.level and (module, part.name) in {
                    ("distributed", "DTensor"), ("capture_stats", "_DTensor"), ("capture_stats", "_foreach_norm")
                }):
                    continue
                if (isinstance(node, ast.Import) and module == "torch.distributed"
                        and part.asname in ("dist", None)):
                    continue
                if any(_known(word) for word in (module or "", part.name, part.asname or "")):
                    yield node.lineno
        elif isinstance(node, ast.Attribute):
            if node.attr == "split" and ast.unparse(node.value).split(".")[-1] in {"info", "dataset"}:
                yield node.lineno
            if node.attr == "decode" and ast.unparse(node.value).split(".")[-1] == "tokenizer":
                yield node.lineno
            if (_known(node.attr) or node.attr in _BATCH_KEYS or node.attr in {"step_skipped", "_fingerprint", "dataset_name"}
                    or node.attr.startswith("_") and ast.unparse(node).split(".")[0] in torch_names):
                yield node.lineno
        elif isinstance(node, ast.Name):
            if node.id not in {"wandb", "mlflow", "pynvml", "_foreach_norm", "weight_map", "placements", "_import_pynvml"} and (
                isinstance(node.ctx, ast.Load) and _known(node.id)
            ):
                yield node.lineno
        elif isinstance(node, ast.keyword) and node.arg and _known(node.arg):
            yield node.lineno
        elif isinstance(node, (ast.Constant, ast.BinOp)) and node not in docstrings:
            word = _literal(node, constants)
            if word and isinstance(node, ast.Constant) and _reader_key(node, parents):
                yield node.lineno
            if word in {"_fingerprint", "step_skipped"} and isinstance(parents[node], ast.Subscript):
                if isinstance(parents[node].value, ast.Call) and ast.unparse(parents[node].value.func) == "vars":
                    yield node.lineno
            if word and (_known(word) or word in _BATCH_KEYS):
                if word == "Optimizer" and isinstance(parents[node], ast.keyword) and parents[node].arg == "name":
                    continue
                if word in {"Adam", "AdamW"} and isinstance(parents[node], ast.Tuple):
                    comparison = parents.get(parents[node])
                    if isinstance(comparison, ast.Compare) and ast.unparse(comparison) == "name in ('Adam', 'AdamW')":
                        branch = parents[comparison]
                        if isinstance(branch, ast.If) and all(
                            isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "shown"
                            for stmt in branch.body + branch.orelse
                        ):
                            continue
                if isinstance(parents[node], ast.Tuple) and word in {"global_step", "get_output_embeddings"}:
                    if ast.unparse(parents[node]) in {"(value, 'global_step', None)", "(name, 'get_output_embeddings', None)"}:
                        continue
                parent = parents[node]
                if isinstance(node, ast.Constant) and _labels(node, parents):
                    continue
                if word == "collective_seq_id" and isinstance(parent, ast.Subscript) and ast.unparse(parent.value) == "incident":
                    continue
                yield node.lineno
        elif isinstance(node, ast.Call):
            func = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if func in _LOOKUPS and len(node.args) >= 2:
                key = _literal(node.args[1], constants)
                if key in {"sampler", "batch_sampler"} or ast.unparse(node.args[0]) in {"wandb", "mlflow"}:
                    yield node.lineno
                if key in _BATCH_KEYS or key in {"step_skipped", "_fingerprint", "dataset_name"} or key and (
                    _known(key) or key.startswith("_") and ast.unparse(node.args[0]) in torch_names
                ):
                    yield node.lineno
            if node.args and func in {"__import__", "import_module", "startswith", "endswith", "get"}:
                key = _literal(node.args[0], constants)
                if func in {"__import__", "import_module"} and key and key.split(".")[0] == "datasets":
                    yield node.lineno
                if func == "startswith" and key in {"optimizer", "scheduler", "scaler", "sampler"}:
                    yield node.lineno
                if func == "get" and key in _SCHEMAS and ast.unparse(node.func) != "tensors.get":
                    yield node.lineno


def check(package, reviewed):
    expected, guarded = _expected(reviewed)
    expressions = {key[2] for key in expected}
    found = Counter()
    errors = []
    files = sorted(path for path in package.rglob("*.py")
                   if path.relative_to(package).parts[0] not in ("integrations", "readers"))
    if not files:
        raise ValueError(f"no core Python files in {package}")
    for file in files:
        path = file.relative_to(package).as_posix()
        text = file.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=path)
        reviewed_owners = {".".join(name.split(".")[:i + 1]) for file_name, name, *_ in expected
                           if file_name == path for i in range(len(name.split(".")))}
        owners = _owners(tree, path, reviewed_owners)
        guards = _guards(tree)
        marks = set(_marks(tree))
        for start, end, tokens in _statements(text):
            owner = owners.get(start, "<module>")
            key = path, owner, tokens
            if key in guarded:
                key = (*key, ast.unparse(guards[start]) if start in guards else "")
            if key in expected:
                found[key] += 1
            elif tokens in expressions or not marks.isdisjoint(range(start, end + 1)):
                errors.append(f"{path}:{start} {owner} unapproved: {' '.join(tokens)}")
    for key, count in expected.items():
        if found[key] != count:
            path, owner, tokens, *guard = key
            errors.append(f"{path} {owner} expected {count}, found {found[key]}: {' '.join(tokens)}")
    if errors:
        raise ValueError("\n".join(errors))


def test_core_framework_names_have_only_the_reviewed_uses(tmp_path):
    nested = tmp_path / "core/readers"
    nested.mkdir(parents=True)
    file = nested / "extra.py"
    file.write_text('"""Trainer"""\n# lightning\nvalue = data.get("step")\n')
    for folder in ("readers", "integrations"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "new.py").write_text("import transformers")
    check(tmp_path, [])
    for line in (
        "from .integrations.accelerator import Watch", 'run = getattr(wandb, "run", None)',
        'set_stance = getattr(torch.compiler, "set_stance", None)', 'vars(dataset).get("_fingerprint")',
        'keys = ("bias", "step_skipped")\nvalues = tuple(getattr(model, key) for key in keys)',
        'for key in ("step_skipped", "name"):\n    hasattr(obj, key)',
        'sys.modules["datasets"]', '_revision(dataset, "dataset_revision", "_fingerprint", "revision")',
        '_dataset_text(_dataset_attr(dataset, "split"))', 'dataset.split == "train"',
        'name.endswith(".bin") and "model" in name', "import lightning as library", "from torch._dynamo import config as settings",
        "import another_training_library", "from .readers.peft import PeftCheckpointReader",
        "cls = library.Trainer", "x = model.main_grad", "getattr(model, 'main_' + 'grad')",
        "hasattr(obj, '_attn_implementation')", "d['num_experts_per_tok']", "p / 'trainer_state.json'",
        "os.getenv('HF_HOME')", "kind = 'flash_attention_2'", "module = 'transformers.models'",
        "import torch as t\nx = t._C", "from .readers.new import ConcreteReader",
        "hasattr(obj, 'main_' + 'grad')", "d = vars(obj)['_fingerprint']",
        "name = 'dataloaders'\nif name.startswith('sampler'): pass",
        "if name.endswith(('.safetensors', '.bin')) and 'model' in name: pass",
        "isinstance(optimizer, torch.optim.AdamW)", "dist = sys.modules.get('torch.distributed')",
        "step = opt._step_count", "from torch import _dynamo as d", "a = os.getenv('LOCAL_RANK')",
        "model.register_forward_pre_hook(h)", "data['pytorch-lightning_version']",
        "value = state.get('found_inf_per_device')", "obj = getattr(model, '_orig_mod')",
        "if state.step_skipped: pass", "isinstance(obj, trainer.TrainerCallback)",
        "if object.info.split: pass", "value = library.HuggingFaceCheckpointReader",
        "importlib.import_module('datasets')", "p = 'optimizer.bin'", "p = 'model.safetensors'",
        "if args._attn_implementation: pass", "value = getattr(obj, 'mlp_only_layers')",
        "if kind == 'peft_config': pass", "from torch.distributed import _functional_collectives",
        "lookup('OLMoE')", "def helper(x): return x.sync_gradients", "warning(f'{obj.main_grad}')",
        "a = 'peft_'\nb = 'config'\ngetattr(obj, a + b)", "key = f'rng_state_{rank}.pth'",
        "key, other = 'step_skipped', 'name'\nhasattr(obj, key)", "(key, size) = ('sampler', 1)\ngetattr(loader, key)",
        "[name, other] = ['another_training_library', 'x']\nimportlib.import_module(name)",
    ):
        file.write_text(line + "\n")
        with pytest.raises(ValueError, match="core/readers/extra.py"):
            check(tmp_path, [])
    check(PACKAGE, ALLOWED + CONVENTIONS)


def test_core_refuses_backend_types_attributes_and_package_discovery(tmp_path):
    """The types and attributes are TorchAO 0.18.0's and DeepSpeed's. PyTorch's own FP8 dtypes stay allowed, as do
    lookups of the SDK's dependencies and of its own modules other than the integrations."""
    file = tmp_path / "core.py"
    file.write_text("value = tensor.to(torch.float8_e4m3fn)\nimportlib.import_module('.data', __name__)\n"
                    "importlib.import_module(name='.data', package=__name__)\n"
                    "importlib.metadata.version('mcp')\nfound = 'torch' in sys.modules, sys.modules.get('numpy')\n"
                    "from importlib.metadata import version as installed\ninstalled('mcp')\n"
                    "for name in ('torch', 'numpy'):\n    sys.modules.get(name)\n"
                    "any(name in sys.modules for name in ('torch', 'numpy'))\n")
    check(tmp_path, [])
    missed = []
    for line in (
        "if type(module).__name__ == 'Float8Linear': pass", "isinstance(optimizer, engine.DeepSpeedZeroOptimizer)",
        "flat = optimizer.single_partition_of_fp32_groups", "getattr(weight, '_linear_mm_config', None)",
        "found = importlib.util.find_spec(name)", "importlib.import_module('torchao')",
        "importlib.metadata.version('axolotl')", "'liger_kernel' in sys.modules",
        "sys.modules.get('cut_cross_entropy')", "isinstance(weight, WeightWithDynamicFloat8CastTensor)",
        "flat = optimizer.bit16_groups_flat", "type(module).__module__.startswith('torchao.float8')",
        "importlib.import_module('another_training_library')", "sys.modules['another_training_library']",
        "importlib.metadata.version('another_training_library')", "'another_training_library' in sys.modules",
        "sys.modules.get('another_training_library')",
        "importlib.metadata.version(distribution_name='triton')", "importlib.import_module(name='triton')",
        "for name in ('another_training_library',):\n    sys.modules.get(name)",
        "any(name in sys.modules for name in ('another_training_library',))",
        "from importlib.metadata import version as installed\ninstalled('another_training_library')",
        "importlib.import_module('.integrations.accelerator', __package__)",
    ):
        file.write_text(line + "\n")
        try:
            check(tmp_path, [])
        except ValueError:
            continue
        missed.append(line)
    assert missed == []


def test_conventions_are_limited_to_their_documented_reads(tmp_path):
    readme = (SDK / "README.md").read_text(encoding="utf-8")
    check_conventions(readme)
    with pytest.raises(ValueError, match="Checkpoint mapping"):
        check_conventions(readme.replace("| Checkpoint mapping |", "| Missing |"))
    source = tmp_path / "reader_helpers.py"
    source.write_text('"""Trainer"""\n# inputs["input_ids"]\nstep = state.get("step")\n')
    check(tmp_path, [])
    with pytest.raises(ValueError, match="Checkpoint mapping"):
        row = next(line for line in readme.splitlines() if line.startswith("| Checkpoint mapping |"))
        check_conventions(readme.replace(row, "<!--\n" + row + "\n-->"))
    for expr in ('batch.get("tokens")', 'batch.get("labels")', 'tokenizer.decode([int(token_id)])',
                 'getattr(loader, "sampler", None)', 'batch["input_ids"]', 'tokenizer.apply_chat_template()', 'checkpoint.get("global_step")',
                 'getattr(obj, "_fingerprint")', 'getattr(model, "get_output_embeddings")'):
        source.write_text(f"def new(): return {expr}\n")
        with pytest.raises(ValueError, match="reader_helpers.py"):
            check(tmp_path, [])


def check_conventions(readme):
    from test_capability_table import _visible

    lines = list(_visible(readme))
    for label, _ in CONVENTIONS:
        rows = [line for line in lines if line.startswith(f"| {label} |")]
        if len(rows) != 1 or rows[0].count("|") != 5 or not all(part.strip() for part in rows[0].split("|")[2:-1]):
            raise ValueError(f"README.md missing object convention: {label}")


def test_the_enforcement_checks_run_without_optional_imports():
    run_isolated_checks()


def run_isolated_checks():
    """Block SDK and optional dependencies before collecting the enforcement files."""
    program = """
import sys
import pytest

attempted = set()


class Plain:
    def find_spec(self, fullname, path=None, target=None):
        name = fullname.split('.')[0]
        if name in sys.stdlib_module_names or name in {
            'pytest', '_pytest', 'pluggy', 'pygments', 'packaging', 'iniconfig', 'colorama',
            'test_framework_names', '_framework_sites', 'test_capability_table', '_public_api',
            'test_example_boundaries'
        }:
            return None
        attempted.add(fullname)
        raise ImportError('unexpected import during enforcement: ' + fullname)


sys.meta_path.insert(0, Plain())
result = pytest.main(sys.argv[1:])
assert not attempted, sorted(attempted)
raise SystemExit(result)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", program, "--noconftest", "-p", "no:cacheprovider", "-q", "-ra",
         "--deselect=tests/test_framework_names.py::test_the_enforcement_checks_run_without_optional_imports",
         "tests/test_capability_table.py", "tests/test_framework_names.py", "tests/test_example_boundaries.py"],
        cwd=SDK, text=True, capture_output=True,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""},
    )
    assert result.returncode == 0, result.stdout + result.stderr
