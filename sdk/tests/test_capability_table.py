"""The inventory of public names, read from the Python sources (including those of uninstalled extras), and the
names it finds."""

import ast
from pathlib import Path
import shutil

import pytest

SDK = Path(__file__).resolve().parents[1]
PACKAGE = SDK / "src/tensorquill"


def copy_package(tmp_path):
    return shutil.copytree(PACKAGE, tmp_path / "tensorquill", ignore=shutil.ignore_patterns("__pycache__"))


def change(path, before, after):
    source = path.read_text()
    assert before in source
    path.write_text(source.replace(before, after, 1))


def test_session_members_are_discovered_on_both_paths(tmp_path):
    from _public_api import session_api

    package = copy_package(tmp_path)
    for file, cls in (("capture.py", "Session"), ("disabled.py", "DisabledSession")):
        change(package / file, f"class {cls}:", f"""
class Base:
    def inherited(self): pass

class {cls}(Base):
    size = 1
    __slots__ = ("slot",)

    @property
    def available(self): return True

    def observe(self):
        here = self
        here.history: list = []
        self.first, self.second = (1, 2)
        setattr(self, 'status', True)
        setattr(self, 'new' + '_name', 1)
        self.__dict__.update(published=True)
        vars(self)['visible'] = True
        here = other
        here.unrelated = 0
        class Inner:
            def work(self): self.unrelated = 0
""")
    names = session_api(package)
    for name in ("inherited", "size", "slot", "available", "observe", "history", "first", "second",
                 "status", "new_name", "published", "visible", "manifest", "next_step", "record_microbatches"):
        assert f"s.{name}" in names
    assert not names.keys() & {"s._closed", "s.unrelated", "s.new"}
    change(package / "disabled.py", "size = 1", "disabled_only = size = 1")
    with pytest.raises(ValueError, match="disabled_only"):
        session_api(package)
    change(package / "disabled.py", "disabled_only = size = 1", "size = 1")
    change(package / "capture.py", "setattr(self, 'status'", "setattr(self, unknown")
    with pytest.raises(ValueError, match="setattr"):
        session_api(package)
    change(package / "capture.py", "setattr(self, unknown", "setattr(self, 'status'")
    path = package / "capture.py"
    change(path, "    size = 1", "    locals()['fresh'] = 1")
    with pytest.raises(ValueError, match="namespace"):
        session_api(package)
    change(path, "    locals()['fresh'] = 1", "    size = 1")
    path.write_text(path.read_text() + "\nOther = Session\nOther.observe_more = helper\n")
    with pytest.raises(ValueError, match="observe_more"):
        session_api(package)


def test_init_and_reader_options_are_discovered_from_definitions(tmp_path):
    from _public_api import options

    package = copy_package(tmp_path)
    change(package / "capture.py", "def init(\n    model: nn.Module,",
           "def init(\n    model: nn.Module, extra=None,")
    change(package / "capture.py", "    project: str | None = None,\n    name:",
           "    switch=True, project: str | None = None,\n    name:")
    change(package / "preflight.py", "def scan(", "def scan(extra_readers, ")
    change(package / "preflight.py", "*, routers:", "*, extra_check=None, routers:")
    change(package / "readers/_routers.py", "    path: str", "    extra: int\n    path: str")
    change(package / "data.py", "def sampler_info(loader: Any)", "def sampler_info(loader: Any, *, extra_readers)")
    change(package / "router_registry.py", "def register(entry: Entry, *,", "def register(entry: Entry, *, priority=0,")
    names = options(package)
    assert "tq.scan.extra_check" in names
    assert {"tq.init.model", "tq.init.extra", "tq.init.switch", "tq.scan.extra_readers",
            "rr.Layout.extra", "tq.Session.gradient_readers", "rr.register.entries", "tq.sampler_info.extra_readers", "rr.register.priority"} <= names.keys()
    change(package / "capture.py", "    switch=True,", "    ")
    assert "tq.init.switch" not in options(package)
    change(package / "capture.py", ") -> Session | DisabledSession:",
           "    **kwargs,\n) -> Session | DisabledSession:")
    with pytest.raises(ValueError, match="variadic"):
        options(package)


def test_reader_and_integration_additions_need_rows(tmp_path):
    from _public_api import interfaces

    package = copy_package(tmp_path)
    (package / "readers/new.py").write_text("""
class Reader:
    def __init__(self, model, *, mode): pass

def select(*, how):
    class Local: pass
""")
    nested = package / "integrations/more"
    nested.mkdir()
    (nested / "new.py").write_text("""
if available:
    class TensorQuillCallback: pass
""")
    (nested / "__init__.py").write_text("from .new import TensorQuillCallback as Callback")
    (package / "integrations/__init__.py").write_text(
        "from tensorquill.integrations.lightning import TensorQuillCallback as WatchLightning")
    change(package / "capture_updates.py", "class SGDReader(UpdateReader):",
           "class SGDReader(UpdateReader):\n    def __init__(self, *, mode=True): pass")
    names = interfaces(package)
    assert {"i.WatchLightning", "tq.capture_updates.SGDReader.mode", "r.new.Reader", "r.new.Reader.mode", "r.new.select", "r.new.select.how",
            "i.more.new.TensorQuillCallback", "i.more.Callback", "i.huggingface.TensorQuillCallback",
            "rr.Entry", "rr.LINEAR", "rr.register", "tq.probe.AttentionReader"} <= names.keys()
    assert not any(name.endswith(".Local") for name in names)


def test_eager_lazy_and_typing_exports_agree_with_the_table(tmp_path):
    from _public_api import exports

    package = copy_package(tmp_path)
    root = package / "__init__.py"
    root.write_text(root.read_text() + "\ndef eager(): pass\n")
    with pytest.raises(ValueError, match="eager"):
        exports(package)
    change(root, "__all__ = [", '__all__ = ["eager",')
    assert "tq.eager" in exports(package)
    change(root, "_LAZY = {", '_LAZY = {"extra": ".data",')
    with pytest.raises(ValueError, match="extra"):
        exports(package)
    change(root, "import batch_hash,", "import extra, batch_hash,")
    change(root, "__all__ = [", '__all__ = ["extra",')
    with pytest.raises(ValueError, match="extra"):
        exports(package)
    data = package / "data.py"
    data.write_text(data.read_text() + "\ndef extra(): pass\n")
    assert "tq.extra" in exports(package)
    valid = root.read_text()
    for before, after, error in (
        ("import extra,", "import missing,", "typing"),
        ('"extra": ".data",', '"extra": ".data", "extra": ".data",', "duplicate"),
        ('["extra",', '["extra","extra",', "duplicate"),
        ("if name in _LAZY:", "if name == 'other': return 1\n    if name in _LAZY:", "__getattr__"),
    ):
        change(root, before, after)
        with pytest.raises(ValueError, match=error):
            exports(package)
        root.write_text(valid)
    for dynamic in ('_LAZY["later"] = ".data"', 'globals()["unlisted"] = object()'):
        root.write_text(valid + "\n" + dynamic)
        with pytest.raises(ValueError, match="dynamic"):
            exports(package)


# Every public name the inventory finds: a name added, renamed or gone changes this list.
PUBLIC_NAMES = [
    "i.accelerator.Watch", "i.accelerator.load_accelerator_state", "i.accelerator.watch_accelerator",
    "i.huggingface.TensorQuillCallback", "i.huggingface.TrainEndNotReached", "i.huggingface.trainer_config",
    "i.lightning.TensorQuillCallback", "i.olmo_core.TensorQuillCallback", "i.torchtitan.build_trainer",
    "i.unsloth.monitor",
    "r.accelerate.AccelerateCheckpointReader", "r.adam.arithmetic",
    "r.adam.arithmetic.group",
    "r.adam.arithmetic.optimizer",
    "r.adam.rate",
    "r.adam.rate.group",
    "r.adam.rate.optimizer",
    "r.flash_attn.FlashAttentionReader",
    "r.flex_attention.FlexAttentionReader",
    "r.huggingface.HuggingFaceAttentionReader", "r.huggingface.HuggingFaceCheckpointReader",
    "r.huggingface.HuggingFaceDatasetReader", "r.huggingface.MixtralRouterReader",
    "r.huggingface.MixtralRouterReader.record", "r.inkling.has_router",
    "r.inspect_ai.read_score",
    "r.inspect_ai.read_score.data",
    "r.inspect_ai.read_score.dataset",
    "r.inspect_ai.read_score.direction",
    "r.inspect_ai.read_score.domain",
    "r.inspect_ai.read_score.evaluator",
    "r.inspect_ai.read_score.filter",
    "r.inspect_ai.read_score.key",
    "r.inspect_ai.read_score.name",
    "r.inspect_ai.read_score.observation",
    "r.inspect_ai.read_score.population",
    "r.inspect_ai.read_score.reduction",
    "r.inspect_ai.read_score.revision",
    "r.inspect_ai.read_score.scorer",
    "r.inspect_ai.read_score.settings",
    "r.inspect_ai.read_score.split",
    "r.inspect_ai.read_score.unit",
    "r.lightning.LightningCheckpointReader",
    "r.lm_eval.read_score",
    "r.lm_eval.read_score.count",
    "r.lm_eval.read_score.data",
    "r.lm_eval.read_score.dataset",
    "r.lm_eval.read_score.direction",
    "r.lm_eval.read_score.domain",
    "r.lm_eval.read_score.evaluator",
    "r.lm_eval.read_score.key",
    "r.lm_eval.read_score.observation",
    "r.lm_eval.read_score.planned",
    "r.lm_eval.read_score.population",
    "r.lm_eval.read_score.reduction",
    "r.lm_eval.read_score.revision",
    "r.lm_eval.read_score.settings",
    "r.lm_eval.read_score.split",
    "r.lm_eval.read_score.task",
    "r.lm_eval.read_score.unit",
    "r.megatron.MegatronGradientReader", "r.olmo_core.OlmoCoreAttentionReader", "r.olmo_core.SkipStepAdamWReader",
    "r.optimizer.OptimizerReplay", "r.optimizer.OptimizerReplay.after", "r.optimizer.OptimizerReplay.before",
    "r.optimizer.OptimizerReplay.entity", "r.optimizer.OptimizerReplay.name", "r.optimizer.OptimizerReplay.optimizers",
    "r.optimizer.OptimizerReplay.record_measurement", "r.optimizer.OptimizerReplay.roots",
    "r.optimizer.OptimizerReplay.samples",
    "r.peft.PeftCheckpointReader", "r.torchdata.TorchDataCheckpointReader",
    "r.transformer_engine_attention.TransformerEngineAttentionReader", "r.unsloth.observations",
    "r.unsloth.observations.trainer",
    "r.unsloth.training_batch",
    "r.unsloth.training_batch.inputs",
    "r.unsloth.training_batch.stats",
    "r.unsloth.training_batch.trainer",
    "rr.ENTRIES", "rr.Entry",
    "rr.Entry.family", "rr.Entry.heads", "rr.Entry.layers", "rr.Entry.layers_from", "rr.Entry.layouts",
    "rr.Entry.n_experts", "rr.Entry.scoring", "rr.Entry.source", "rr.Entry.top_k", "rr.INDICES", "rr.LINEAR",
    "rr.LOGITS", "rr.Layout", "rr.Layout.checked", "rr.Layout.form", "rr.Layout.indices", "rr.Layout.logits",
    "rr.Layout.owner", "rr.Layout.path", "rr.Layout.router", "rr.REGISTRY", "rr.Resolution", "rr.chosen_line",
    "rr.is_registered", "rr.is_registered.router_readers", "rr.lookup", "rr.lookup.router_readers", "rr.qualified",
    "rr.register", "rr.register.entries", "rr.resolve", "rr.resolve.router_readers", "s.attempt", "s.auto_step",
    "s.before_clip", "s.checkpoint", "s.checkpoint_files", "s.checkpoint_manifest", "s.clip_parameters", "s.close", "s.closed",
    "s.current_phase", "s.data", "s.device", "s.every", "s.flush", "s.frozen_change", "s.grad_every",
    "s.is_follower", "s.launch", "s.launch_read_seconds", "s.layer_names", "s.loader_pass", "s.log",
    "s.log_after_step", "s.manifest", "s.next_step", "s.not_a_step", "s.param_names", "s.phase", "s.pinned_flush",
    "s.probe_every", "s.rebaseline_frozen", "s.record_adam",
    "s.record_batch_rows", "s.record_clip_call", "s.record_evaluation",
    "s.record_grad_norm", "s.record_grads",
    "s.record_measurement", "s.record_microbatches", "s.record_probe_attention",
    "s.record_replica_spread", "s.record_schedule",
    "s.record_step", "s.record_training_loss",
    "s.record_updates", "s.replica_every", "s.replica_names", "s.run", "s.set_phase", "s.state_dict", "s.step",
    "s.stop", "s.tick", "s.time_data", "s.training_forward",
    "s.unwatch_loaders", "s.updates", "s.watch_loader", "s.watch_loaders",
    "s.weight_every", "s.weights", "s.writer_error", "tq.DEAD_COLOR", "tq.DisabledSession", "tq.ExpertParameter",
    "tq.IDLE_COLOR",
    "tq.JsonlSink", "tq.MISSING_COLOR", "tq.MemorySink", "tq.Passes",
    "tq.RestoredProgress", "tq.Router",
    "tq.Router.bias_attr", "tq.Router.counts", "tq.Router.indices",
    "tq.Router.logits", "tq.Router.n_experts", "tq.Router.n_groups", "tq.Router.point",
    "tq.Router.scoring", "tq.Router.top_k", "tq.Router.topk_group", "tq.RunInfo",
    "tq.STARVED_COLOR", "tq.Session", "tq.Session.attention_readers", "tq.Session.checkpoint_readers",
    "tq.Session.dataset_readers", "tq.Session.gradient_readers", "tq.Session.router_readers",
    "tq.Session.tensor_readers", "tq.Session.update_readers", "tq.Sink", "tq.TensorReader",
    "tq.TensorReader.matches", "tq.TensorReader.to_plain_float", "tq.UpdateRounding", "tq.UpdateRounding.after",
    "tq.UpdateRounding.before", "tq.UpdateRounding.report", "tq.batch_hash", "tq.brief_error", "tq.build_evidence",
    "tq.capture_continuity.CheckpointRecorder", "tq.capture_continuity.CheckpointRecorder.load",
    "tq.capture_continuity.CheckpointRecorder.observe", "tq.capture_continuity.CheckpointRecorder.receipt",
    "tq.capture_continuity.CheckpointRecorder.save",
    "tq.capture_host.DeviceTicks", "tq.capture_host.Filesystem", "tq.capture_host.HostMonitor",
    "tq.capture_host.HostMonitor.close", "tq.capture_host.HostMonitor.subscribe", "tq.capture_host.HostSubscription",
    "tq.capture_host.HostSubscription.close", "tq.capture_host.HostTicks", "tq.capture_host.LinuxHostSource",
    "tq.capture_host.LinuxHostSource.device", "tq.capture_host.LinuxHostSource.filesystem",
    "tq.capture_host.LinuxHostSource.host", "tq.capture_host.LinuxHostSource.process", "tq.capture_host.ProcessTicks",
    "tq.capture_inputs.TrainingInputs", "tq.capture_inputs.TrainingInputs.coverage",
    "tq.capture_inputs.TrainingInputs.microbatch", "tq.capture_inputs.TrainingInputs.update",
    "tq.capture_optimizer.OptimizerInputs", "tq.capture_optimizer.OptimizerInputs.increment",
    "tq.capture_optimizer.OptimizerInputs.parameter",
    "tq.capture_phases.PhaseRecorder", "tq.capture_phases.PhaseRecorder.loader",
    "tq.capture_phases.PhaseRecorder.record", "tq.capture_phases.PhaseRecorder.span",
    "tq.capture_probes.ProbeInputs", "tq.capture_probes.ProbeInputs.omit",
    "tq.capture_probes.ProbeInputs.sample", "tq.capture_probes.ProbeInputs.summary",
    "tq.capture_routing.RouterInputs", "tq.capture_routing.RouterInputs.choices",
    "tq.capture_routing.RouterInputs.record",
    "tq.capture_updates.SGDReader", "tq.capture_updates.UpdateReader", "tq.checkpoint_manifest",
    "tq.checkpoint_manifest.checkpoint_readers", "tq.compare_compiled", "tq.compare_runs", "tq.data.dataset_info",
    "tq.data.dataset_info.dataset_readers", "tq.data.dataset_info.session", "tq.detect_activation_anomalies",
    "tq.detect_duplicate_batches", "tq.detect_grad_spikes", "tq.detect_memory_imbalance", "tq.detect_replica_drift",
    "tq.detect_stalled_weights", "tq.detect_starved_experts", "tq.detect_update_spikes",
    "tq.effective_overload_threshold", "tq.evaluation.envelope",
    "tq.evaluation.read_evaluations",
    "tq.evaluation.score",
    "tq.evidence_continuity.CheckpointEvent",
    "tq.evidence_continuity.Continuity", "tq.evidence_continuity.Restoration",
    "tq.evidence_continuity.read_continuity", "tq.evidence_host.read_host",
    "tq.evidence_inputs.InputEvidence", "tq.evidence_inputs.read_training_inputs",
    "tq.evidence_integrity.integrity",
    "tq.evidence_optimizer.OptimizerEvidence", "tq.evidence_optimizer.read_optimizer_inputs",
    "tq.evidence_phases.PhaseEvidence", "tq.evidence_phases.PhaseEvidence.timing",
    "tq.evidence_phases.read_phases", "tq.evidence_probes.ProbeEvidence", "tq.evidence_probes.ProbeObservation",
    "tq.evidence_probes.ProbeObservation.comparable", "tq.evidence_probes.ProbeOmission",
    "tq.evidence_probes.read_probe_inputs", "tq.evidence_routing.RouterEvidence",
    "tq.evidence_routing.read_router_inputs", "tq.expert_load_table", "tq.expert_parameters",
    "tq.first_incident", "tq.head_logit_trends",
    "tq.incident_summary", "tq.init", "tq.init.attention_readers", "tq.init.auto_step", "tq.init.batch_plan",
    "tq.init.capture", "tq.init.checkpoint_readers", "tq.init.clip_details", "tq.init.clip_norm", "tq.init.completed_updates",
    "tq.init.compress", "tq.init.config", "tq.init.data_wait", "tq.init.dataset_readers", "tq.init.diagnostics",
    "tq.init.enabled",
    "tq.init.endpoint", "tq.init.ends_step", "tq.init.every", "tq.init.expert_parameters",
    "tq.init.frozen_check", "tq.init.frozen_samples",
    "tq.init.gradient_readers", "tq.init.grads", "tq.init.group", "tq.init.heartbeat_seconds", "tq.init.layers",
    "tq.init.min_free_bytes", "tq.init.mirror_scalars", "tq.init.model", "tq.init.name", "tq.init.optimizers",
    "tq.init.passes",
    "tq.init.pinned_flush", "tq.init.probe", "tq.init.probe_every", "tq.init.probe_head", "tq.init.project",
    "tq.init.provenance",
    "tq.init.quiet", "tq.init.replica_every", "tq.init.replica_group", "tq.init.replica_params",
    "tq.init.replica_probe", "tq.init.replica_projection", "tq.init.resume_state", "tq.init.role",
    "tq.init.router_readers", "tq.init.routers", "tq.init.run_id", "tq.init.scaler", "tq.init.sink",
    "tq.init.stack_seconds", "tq.init.start_step", "tq.init.system", "tq.init.tags", "tq.init.tensor_readers",
    "tq.init.token_entropy",
    "tq.init.update_readers", "tq.init.updates", "tq.init.weights", "tq.latest_memory", "tq.list_runs",
    "tq.load_manifest", "tq.load_manifest.checkpoint_readers", "tq.load_records", "tq.manifest.sanitize_text",
    "tq.manifest.sanitize_url", "tq.measurements.read_measurements",
    "tq.offline.FileOrigin", "tq.offline.Occurrence", "tq.offline.RankWindow", "tq.offline.export_summary", "tq.offline.rank_report", "tq.offline.read_summary",
    "tq.offline.scope_summary", "tq.offline_devices.export_devices", "tq.offline_devices.read_devices",
    "tq.offline_devices.scope_devices", "tq.offline_operations.export_operations", "tq.offline_operations.read_operations",
    "tq.offline_operations.scope_operations", "tq.offline_research.export_research", "tq.offline_research.read_research",
    "tq.offline_research.scope_research", "tq.offline_traces.export_traces", "tq.offline_traces.read_traces",
    "tq.offline_traces.scope_traces", "tq.parameter_fingerprints", "tq.pass_diagnostics",
    "tq.probe.AttentionReader", "tq.replica_spread",
    "tq.reply_endings.reply_endings_for", "tq.resolve_run", "tq.resume_config.build_config", "tq.resume_position",
    "tq.routing_colors", "tq.sampler_info", "tq.scalar_context", "tq.scan", "tq.scan.frozen_check",
    "tq.scan.parameter_intent", "tq.scan.reply_endings", "tq.scan.router_readers", "tq.scan.routers",
    "tq.scan.tensor_readers", "tq.scan.tokenizer", "tq.scan.update_readers", "tq.scan.weight_ties", "tq.spread_from_fingerprints",
    "tq.tap_sampler", "tq.training_config", "tq.training_loss", "tq.trigger.DeliveryHistory",
    "tq.trigger.Trigger", "tq.trigger.Trigger.close", "tq.trigger.Trigger.confirm_receipt",
    "tq.trigger.Trigger.deliveries", "tq.trigger.Trigger.history_bytes", "tq.trigger.Trigger.look",
    "tq.trigger.Trigger.tick", "tq.warn_safely", "tq.weight_norm_trends",
]


def test_the_inventory_finds_these_public_names():
    from _public_api import inventory

    assert sorted(inventory(PACKAGE)) == PUBLIC_NAMES


def test_the_project_has_one_required_dependency_and_its_wheel_ships_the_server_program():
    import tomllib

    project = tomllib.loads((SDK / "pyproject.toml").read_text())["project"]
    assert len(project["dependencies"]) == 1, project["dependencies"]
    hook = ast.parse((SDK / "hatch_build.py").read_bytes())
    initialize = next(n for n in ast.walk(hook) if isinstance(n, ast.FunctionDef) and n.name == "initialize")
    assert any(isinstance(n, ast.Assign) and ast.unparse(n) == "build_data['shared_scripts'][str(program)] = PROGRAM"
               for n in initialize.body)
    assert any(isinstance(n, ast.Assign) and ast.unparse(n) == "PROGRAM = 'tensorquill-server'" for n in hook.body)
