"""TensorQuill's OLMo-core callback on a tiny OLMo-core trainer built on the CPU from a config written here.

The data are token ids this file writes to a temporary folder; nothing is downloaded. The model is a two-block
Llama-like transformer of width 16; each update covers two microbatches of two sequences of 16 tokens, and the clip
threshold, 1e-3, is far under the total gradient norm, so clipping changes every gradient. OLMo-core compiles a model
only when CUDA is present, so nothing here is compiled, and nothing here has run on a GPU.

The deliberate breaks, each made in `olmo_core.py` and taken out again (Dec 16, 2026, macOS, CPU, Python 3.12,
PyTorch 2.11.0, OLMo-core 2.6.0; 33 tests here, 34 with the last row added after them):

- steps numbered by the callback's own counter from 0: 9 fail (the numbering, gradient, resume, once-per-trainer
  and skipped-step tests);
- the gradient read moved from `pre_optim_step` to `post_train_batch`, after clipping (where OLMo-core has already
  cleared the gradients): the two gradient tests fail;
- capture started in `post_attach`: 6 fail, among them the fit that fails at its checkpoint load, which then
  leaves a session open (on the CPU the records of a resume are the same from either seam);
- `post_train_batch` letting its error through: 5 fail (`record_grad_norm`, `step` and the missing trainer
  attribute);
- a `.item()` of the total norm in the callback: the host-read test fails;
- `step` outside OLMo-core's `cuda_sync_debug_mode(0)`: the sync-debug test fails;
- `on_error` closing the session without the exception: the three error tests and the sync-debug test fail;
- the once-per-trainer guard taken out: the two duplicate tests fail;
- the check of OLMo-core's `Callback` methods taken out: the missing-method test fails;
- `close` skipped once capture has stopped: 7 fail, the session then left for the interpreter's exit to close, with
  no stop notice beside the records when `fit` returns;
- `Session.stop` made to do nothing: 9 fail here (and 2 in the plain loop's file);
- `post_train_batch` returning at once once the callback has stopped capture, so no later update is ended on the
  stopped session: the three rows of the test that each update is still ended fail.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import warnings
from pathlib import Path

import pytest

pytest.importorskip("olmo_core", reason="needs OLMo-core (pip install ai2-olmo-core)")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from olmo_core.data import NumpyDataLoaderConfig, NumpyFSLDatasetConfig, TokenizerConfig  # noqa: E402
from olmo_core.nn.transformer import TransformerConfig  # noqa: E402
from olmo_core.optim import AdamWConfig, SkipStepAdamWConfig, SkipStepLionConfig  # noqa: E402
from olmo_core.train import Duration, LoadStrategy, TrainerConfig  # noqa: E402
from olmo_core.train.callbacks import Callback, CheckpointerCallback, EvaluatorCallback  # noqa: E402
from olmo_core.train.train_module import TransformerTrainModuleConfig  # noqa: E402
from olmo_core.utils import seed_all  # noqa: E402

import tensorquill  # noqa: E402
from tensorquill.integrations.olmo_core import TensorQuillCallback  # noqa: E402

from _olmo_plan import Bypass, Cut, Fail, Own, Phases, Planted, Twice, WholeBatch, Witness, melt, planned  # noqa: E402
from test_batch_plan import KIND, codes, found, states  # noqa: E402
from test_integration_twins import assert_same_records, assert_saved_metadata  # noqa: E402

RUN = "olmo-tiny"
SEQ, VOCAB = 16, 32
STEPS = 24
LR = 1e-3


def _configs(tmp_path, *, optim="adamw", steps=STEPS, save_interval=1000, max_grad_norm=1e-3, **skip):
    tokens = np.random.default_rng(7).integers(2, VOCAB, size=SEQ * 4 * (max(steps, STEPS) + 8), dtype=np.uint8)
    data = tmp_path / "tokens.npy"
    if not data.exists():
        tmp_path.mkdir(parents=True, exist_ok=True)
        tokens.tofile(data)
    optimizer = {"adamw": AdamWConfig, "skip_step_adamw": SkipStepAdamWConfig,
                 "skip_step_lion": SkipStepLionConfig}[optim](lr=LR, **skip)
    return {
        "model": TransformerConfig.llama_like(d_model=16, vocab_size=VOCAB, n_layers=2, n_heads=2,
                                              hidden_size_multiple_of=16),
        "train_module": TransformerTrainModuleConfig(rank_microbatch_size=2 * SEQ, max_sequence_length=SEQ,
                                                     optim=optimizer, max_grad_norm=max_grad_norm),
        "dataset": NumpyFSLDatasetConfig(paths=[str(data)], sequence_length=SEQ, work_dir=str(tmp_path / "work"),
                                         tokenizer=TokenizerConfig(vocab_size=VOCAB, eos_token_id=1, pad_token_id=0)),
        "data_loader": NumpyDataLoaderConfig(global_batch_size=4 * SEQ, seed=0, num_workers=0),
        "trainer": TrainerConfig(save_folder=str(tmp_path / "save"), save_overwrite=True, device="cpu",
                                 max_duration=Duration.steps(steps), metrics_collect_interval=1,
                                 async_bookkeeping=False,
                                 callbacks={}),
    }


def _build(configs, save_interval=1000):
    seed_all(0)
    model = configs["model"].build(init_device="meta")
    module = configs["train_module"].build(model, device=torch.device("cpu"))
    loader = configs["data_loader"].build(configs["dataset"].build())
    trainer = configs["trainer"].build(module, loader)
    trainer.callbacks["checkpointer"].save_interval = save_interval
    return trainer


def _rows(folder):
    path = folder / f"{RUN}.rank0.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _records(folder):
    return [r for r in _rows(folder) if "step" in r and r.get("seq") is None]


def _findings(evidence, kind="resume_incomplete"):
    return [i for i in evidence["incidents"] if i["kind"] == kind]


@pytest.fixture
def out(tmp_path, monkeypatch):
    folder = tmp_path / "records"
    monkeypatch.setenv("TENSORQUILL_DIR", str(folder))
    monkeypatch.setenv("TENSORQUILL_QUIET", "1")
    return folder


class _GradSpy(Callback):
    """Reads every parameter's gradient norm where OLMo-core's gradients are whole and not yet clipped."""

    priority = 0

    def __init__(self) -> None:
        self.norms: dict[int, dict[str, float]] = {}

    def pre_optim_step(self) -> None:
        model = self.trainer.train_module.model
        self.norms[self.trainer.global_step] = {
            name: torch.linalg.vector_norm(p.grad.detach().double()).item()
            for name, p in model.named_parameters() if p.grad is not None
        }


def test_one_record_per_update_numbered_with_olmo_cores_steps_with_every_groups_rate(tmp_path, out):
    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    records = _records(out)
    assert [r["step"] for r in records] == list(range(1, STEPS + 1))
    assert all(r["lr"] == [LR] for r in records)


@pytest.mark.parametrize("optim", ["adamw", "skip_step_adamw"])
def test_each_gradient_norm_and_the_total_are_read_before_clipping_also_on_checkpoint_steps(tmp_path, out, optim):
    """The threshold, 1e-3, is far under the total (about 0.7), so the clipped gradients differ from those read."""
    trainer = _build(_configs(tmp_path, optim=optim), save_interval=5)
    spy = _GradSpy()
    trainer.add_callback("spy", spy)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    records = _records(out)
    assert [r["step"] for r in records] == list(range(1, STEPS + 1))
    for record in records:
        expected = spy.norms[record["step"]]
        assert record["grad_norms"].keys() == expected.keys() and len(expected) > 0
        for name, norm in expected.items():
            assert record["grad_norms"][name] == pytest.approx(norm, rel=1e-5)
        total = sum(n * n for n in expected.values()) ** 0.5
        assert total > 100 * 1e-3
        assert record["clip_grad_norm"] == pytest.approx(total, rel=1e-5)
        # The trainer's total is reduced across ranks before the callback reads it: the job's value, not a slice's.
        assert record["clip_grad_norm_whole"] is True


@pytest.mark.parametrize("first, second", [(True, True), (False, True), (True, False)],
                         ids=["both", "second-only", "first-only"])
def test_a_resumed_attempt_continues_olmo_cores_numbering_and_records_nothing_for_the_restore(tmp_path, out,
                                                                                              first, second):
    """The first attempt trains 12 steps and saves at 6 and 12; the second loads step 12 from the same save folder
    and trains to 24. OLMo-core refuses neither attempt with or without the callback, and the records start where
    the callback was present."""
    for attempt, steps in ((first, 12), (second, STEPS)):
        trainer = _build(_configs(tmp_path, steps=steps), save_interval=6)
        if attempt:
            trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
        trainer.fit()
        assert trainer.global_step == steps
    expected = [*(range(1, 13) if first else ()), *(range(13, STEPS + 1) if second else ())]
    assert [r["step"] for r in _records(out)] == expected
    if second:
        resumed = next(r for r in _records(out) if r["step"] == 13)
        assert resumed["resume_position"]["source"] == ("tensorquill" if first else "trainer")
        assert resumed["resume_position"]["next_step"] == 13
        assert [r["step"] for r in _records(out) if "load" in r.get("checkpoint", {})] == [13]
    evidence = tensorquill.build_evidence(_rows(out))
    assert _findings(evidence) == []
    assert "resume_lr" not in [n.get("check") for n in evidence.get("not_checked", [])]


def test_a_fit_that_fails_at_its_checkpoint_load_opens_no_session(tmp_path, out):
    """OLMo-core loads before `pre_train` and outside the part of `fit` that calls `on_error` and `close`, so
    capture that started earlier (at `post_attach`, say) would be left open with nothing to close it."""
    configs = _configs(tmp_path)
    configs["trainer"].load_strategy = LoadStrategy.always
    trainer = _build(configs)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    with pytest.raises(FileNotFoundError):
        trainer.fit()
    assert not out.exists() or list(out.iterdir()) == []


def _parameters(trainer):
    return {name: p.detach().clone() for name, p in trainer.train_module.model.named_parameters()}


@pytest.mark.parametrize("optim", ["adamw", "skip_step_adamw", "skip_step_adamw-updates"])
def test_the_run_is_bit_for_bit_the_same_with_and_without_the_callback(tmp_path, out, optim):
    """`-updates`: with update sizes read, from a step post-hook on the optimizer."""
    optim, _, updates = optim.partition("-")
    ends = []
    for with_callback in (False, True):
        trainer = _build(_configs(tmp_path / str(with_callback), optim=optim), save_interval=5)
        if with_callback:
            trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, every=1, updates=bool(updates)))
        trainer.fit()
        ends.append(_parameters(trainer))
    assert ends[0].keys() == ends[1].keys()
    for name in ends[0]:
        assert torch.equal(ends[0][name], ends[1][name]), name
    assert len(_records(out)) == STEPS


def test_the_callback_is_added_to_the_built_trainer_and_leaves_its_config_as_it_was(tmp_path, out, capsys):
    from test_manifest_startup import measure_clean_config

    plain, added = _configs(tmp_path / "plain"), _configs(tmp_path / "added")
    _build(plain).fit()
    trainer = _build(added)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    assert added["trainer"].callbacks == {}
    without_paths = [{k: v for k, v in c["trainer"].as_config_dict().items() if k not in ("save_folder",)}
                     for c in (plain, added)]
    assert without_paths[0] == without_paths[1]
    cleaned = measure_clean_config(capsys, "olmo-core", added["trainer"].as_config_dict())
    assert cleaned["device"] == "cpu" and cleaned["metrics_collect_interval"] == 1
    assert len(_records(out)) == STEPS


class _HooksSeen(Callback):
    """At an evaluator's priority: whether TensorQuill's hooks are on the blocks when this callback's `pre_train`
    runs, as an evaluator's `eval_on_startup` forward would run there."""

    priority = EvaluatorCallback.priority

    def pre_train(self) -> None:
        blocks = self.trainer.train_module.model.blocks.values()
        self.hooked = [len(block._forward_hooks) > 0 for block in blocks]


def test_capture_starts_in_pre_train_before_any_evaluator_and_the_checkpointer(tmp_path, out):
    trainer = _build(_configs(tmp_path, steps=2))
    seen = _HooksSeen()
    trainer.add_callback("seen", seen)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    names = list(trainer.callbacks)
    assert names.index("tensorquill") < names.index("checkpointer") < names.index("seen")
    assert TensorQuillCallback.priority > max(EvaluatorCallback.priority, CheckpointerCallback.priority)
    trainer.fit()
    assert seen.hooked == [True, True]


def _end(folder):
    path = folder / f"{RUN}.rank0.end.json"
    return json.loads(path.read_text()) if path.exists() else None


class _Planted(RuntimeError):
    pass


def _raise_at(trainer, call, after=None):
    """Make the train module's `train_batch` raise at its `call`-th call; the first is OLMo-core's dry run. With
    `after`, an event, the call waits for it before it raises."""
    real, calls = trainer.train_module.train_batch, [0]

    def train_batch(*args, **kwargs):
        calls[0] += 1
        if calls[0] == call:
            if after is not None:
                assert after.wait(30)
            raise _Planted("planted")
        return real(*args, **kwargs)

    trainer.train_module.train_batch = train_batch


class _SaveReported(Callback):
    """Says when OLMo-core has reported a completed save to the callbacks; below the TensorQuill callback's priority,
    so after that callback has heard it."""

    priority = -10

    def __init__(self) -> None:
        self.reported = threading.Event()

    def post_checkpoint_saved(self, path) -> None:
        self.reported.set()


def _held(trainer, release):
    """OLMo-core's asynchronous saves complete only once `release` is set."""
    from concurrent.futures import Future

    save_async = trainer.checkpointer.save_async

    def held(*args, **kwargs):
        inner, outer = save_async(*args, **kwargs), Future()

        def finish():
            try:
                inner.result()
                release.wait(30)
                outer.set_result(None)
            except BaseException as error:  # noqa: BLE001
                outer.set_exception(error)

        threading.Thread(target=finish).start()
        return outer

    trainer.checkpointer.save_async = held


def test_a_clean_end_writes_the_end_file(tmp_path, out):
    trainer = _build(_configs(tmp_path, steps=3))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    assert _end(out)["outcome"] == "closed"


@pytest.mark.parametrize("save", ["before-the-error", "after-the-close"])
@pytest.mark.parametrize("call, recorded", [(1, 0), (2, 0), (6, 4)], ids=["dry-run", "first-step", "fifth-step"])
def test_an_error_in_training_closes_the_session_with_the_outcome_on_the_record(tmp_path, out, monkeypatch, call,
                                                                               recorded, save):
    """OLMo-core saves step 0 before training, asynchronously on one process, and reports the save to the callbacks
    from the thread that completes it, so whether that comes before the error depends on the machine (on Linux in CI
    the save of a fit failing at its first step has come after). Each row makes the order certain.
    `before-the-error`: the failing call waits until the save is reported. A fit that fails in its dry run or at its
    first step then has no step in memory to carry the save: it is left out, said once, as a save is that no step
    follows (the kept decision of saves placed on a step's record); failing at the fifth, it is on a record.
    `after-the-close`: the save completes only once the fit has raised. The callback, closing on the error, waits for
    OLMo-core's report of it up to its bound (set to 0.2 s here), says that it waited and that the save is not on the
    records, and closes the session; the report that comes after is refused by the closed session, which says so too.
    The save is on no record, whatever step the error came at."""
    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    spy, release = _SaveReported(), threading.Event()
    trainer.add_callback("reported", spy)
    if save == "after-the-close":
        monkeypatch.setattr("tensorquill.integrations.olmo_core._REPORT_SECONDS", 0.2)
        _held(trainer, release)
        _raise_at(trainer, call)
    else:
        _raise_at(trainer, call, after=spy.reported)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(_Planted):
            trainer.fit()
        release.set()
        assert spy.reported.wait(30)
    said = [str(w.message) for w in caught if "TensorQuill" in str(w.message)]
    if save == "after-the-close":
        assert said == [
            "TensorQuill's OLMo-core callback waited 0.2 s at the end of training for OLMo-core to report its "
            "asynchronous checkpoint save of step 0; it is not on the records.",
            "TensorQuill: a checkpoint save after step 0 was handed over from another thread after close() began, so "
            "it is not on the records."]
    else:
        assert said == ([
            "TensorQuill: checkpoint saves recorded after the last step (after steps 0) were left out of the "
            "records: no step in memory to carry them"] if not recorded else [])
    assert len(_records(out)) == recorded
    saves = [r["checkpoint"]["save"]["after_step"] for r in _records(out) if "save" in r.get("checkpoint", {})]
    assert saves == ([0] if save == "before-the-error" and recorded else [])
    assert {k: _end(out)[k] for k in ("outcome", "exception")} == {"outcome": "raised", "exception": "_Planted"}


CORE_CALLS = ["init", "record_grads", "record_grad_norm", "step", "close", "record_updates"]


def _break(monkeypatch, call):
    import tensorquill.integrations.olmo_core as integration

    def raises(*args, **kwargs):
        raise _Planted(f"{call} planted")

    if call == "init":
        monkeypatch.setattr(integration, "init", raises)
    else:
        monkeypatch.setattr(tensorquill.Session, call, raises)


def _said(caught, records):
    return [str(w.message) for w in caught if "TensorQuill" in str(w.message)] + [
        r.getMessage() for r in records if r.name == "tensorquill" and r.levelname == "WARNING"]


@pytest.mark.parametrize("as_errors", [False, True], ids=["warnings", "warnings-as-errors"])
@pytest.mark.parametrize("call", CORE_CALLS)
def test_a_core_call_that_raises_stops_capture_with_one_warning_and_training_finishes(tmp_path, out, monkeypatch,
                                                                                       caplog, call, as_errors):
    """Under `as_errors` TensorQuill's warnings are errors, as under `python -W error` (only TensorQuill's, since
    PyTorch's own checkpoint warns on one process): the warning is then logged instead."""
    reference = _build(_configs(tmp_path / "reference"))
    reference.fit()
    trainer = _build(_configs(tmp_path / "broken"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=call == "record_updates"))
    _break(monkeypatch, call)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if as_errors:
            warnings.filterwarnings("error", message="TensorQuill")
        trainer.fit()
    assert trainer.global_step == STEPS
    for name, value in _parameters(reference).items():
        assert torch.equal(value, _parameters(trainer)[name]), name
    said = _said(caught, caplog.records)
    assert len(said) == 1, said
    assert f"{call} planted" in said[0]
    assert _end(out) is None
    if call in ("record_grads", "record_grad_norm", "step", "record_updates"):
        assert (out / f"{RUN}.rank0.stop.json").exists()


@pytest.mark.parametrize("call", ["record_grads", "record_grad_norm", "get_metric", "record_updates"])
def test_after_an_error_of_its_own_the_callback_still_ends_every_update_on_the_stopped_session(tmp_path, out,
                                                                                               monkeypatch, call):
    """Each core call the callback makes before ending an update, or the trainer's metric it reads, raises from the
    third update on: capture stops there, and the update it happened in and every one after are still ended with
    `session.step`, as a plain loop goes on calling it after `stop`. A stopped session's step ends are what keep a
    rank's probe at the same steps as its peers' on a model sharded across ranks."""
    from olmo_core.train import Trainer

    ended = []
    step = tensorquill.Session.step

    def counted(self, *args, **kwargs):
        ended.append(kwargs.get("step"))
        return step(self, *args, **kwargs)

    monkeypatch.setattr(tensorquill.Session, "step", counted)
    owner = Trainer if call == "get_metric" else tensorquill.Session
    original = getattr(owner, call)
    trainer = _build(_configs(tmp_path))

    def raises(self, *args, **kwargs):
        if trainer.global_step >= 3:
            raise _Planted(f"{call} planted")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(owner, call, raises)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=call == "record_updates"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    assert trainer.global_step == STEPS
    assert ended == list(range(1, STEPS + 1))
    said = _said(caught, [])
    assert len(said) == 1 and f"{call} planted" in said[0], said
    assert (out / f"{RUN}.rank0.stop.json").exists()


def test_a_callback_method_missing_from_another_olmo_core_leaves_capture_off_with_one_warning(tmp_path, out,
                                                                                               monkeypatch):
    """The callback's view of OLMo-core's `Callback` is replaced by a class without `pre_optim_step`, as an OLMo-core
    without it would have; OLMo-core's own callbacks keep theirs, so the trainer runs as before."""
    reference = _build(_configs(tmp_path / "reference"))
    reference.fit()
    import tensorquill.integrations.olmo_core as integration

    older = type("Callback", (), {name: getattr(Callback, name) for name in
                                  ("post_attach", "pre_train", "post_train_batch", "post_step", "on_error", "close")})
    monkeypatch.setattr(integration, "Callback", older)
    trainer = _build(_configs(tmp_path / "older"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    said = _said(caught, [])
    assert len(said) == 1 and "pre_optim_step" in said[0] and "2.6.0" in said[0], said
    assert not out.exists()
    for name, value in _parameters(reference).items():
        assert torch.equal(value, _parameters(trainer)[name]), name


def test_a_trainer_attribute_missing_from_another_olmo_core_stops_capture_with_one_warning(tmp_path, out,
                                                                                           monkeypatch):
    from olmo_core.train import Trainer

    monkeypatch.delattr(Trainer, "get_metric")
    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    said = _said(caught, [])
    assert len(said) == 1 and "get_metric" in said[0], said
    assert trainer.global_step == STEPS
    assert _end(out) is None
    assert (out / f"{RUN}.rank0.stop.json").exists()


@pytest.mark.parametrize("twice", ["two-callbacks", "one-callback-under-two-names"])
def test_one_session_per_trainer_however_many_times_the_callback_is_added(tmp_path, out, twice):
    trainer = _build(_configs(tmp_path))
    first = TensorQuillCallback(run_id=RUN)
    trainer.add_callback("tensorquill", first)
    trainer.add_callback("again", first if twice == "one-callback-under-two-names" else TensorQuillCallback(run_id=RUN))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    said = _said(caught, [])
    assert len(said) == 1 and "more than one" in said[0], said
    assert [r["step"] for r in _records(out)] == list(range(1, STEPS + 1))
    rows = _rows(out)
    assert [r["checkpoint"]["save"]["after_step"] for r in rows if "save" in r.get("checkpoint", {})] == [0, STEPS]
    forwarded = [(r["step"], tuple(sorted(r["scalars"])), r.get("whole")) for r in rows if r.get("seq") is not None]
    assert forwarded and len(forwarded) == len(set(forwarded))
    assert sorted(p.name for p in out.glob("*.jsonl")) == [f"{RUN}.rank0.jsonl"]
    assert _end(out)["outcome"] == "closed"


def test_a_step_olmo_core_skips_on_purpose_has_no_record(tmp_path, out):
    from olmo_core.train.common import StepSkipRange

    configs = _configs(tmp_path)
    configs["trainer"].steps_to_skip = [StepSkipRange(start=5, stop=7)]
    trainer = _build(configs)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    assert [r["step"] for r in _records(out)] == [s for s in range(1, STEPS + 1) if s not in (5, 6)]

    for trusted in (True, False):
        fit = _build(_configs(tmp_path, steps=501))
        fit.global_step = 500
        fit.load_trainer_state = trusted
        sink = tensorquill.MemorySink()
        callback = TensorQuillCallback(run_id=RUN, sink=sink, updates=True)
        fit.add_callback("tensorquill", callback)
        callback.post_checkpoint_loaded("step500")
        module = fit.train_module
        train = module.train_batch
        try:
            callback.pre_train()
            if trusted:
                assert callback.session.next_step == 501
                fit.global_step = 501
                assert callback.state_dict() == {}
            else:
                assert callback.session.next_step is None and module.train_batch == train
        finally:
            callback.close()


HOST_READS = ("item", "cpu", "tolist", "numpy", "__bool__", "__float__", "__int__", "__index__")


def test_the_callback_makes_no_host_read_of_a_tensor_on_the_training_thread(tmp_path, out, monkeypatch):
    """Every way a tensor's value reaches the host is watched while the run trains, and a call made by the
    callback's own code on the training thread is kept. TensorQuill's flush, inside `Session.step`, is the core's
    and is not counted here; on a GPU its sync is OLMo-core's sync-debug matter, held by the test below."""
    import tensorquill.integrations.olmo_core as integration

    made = []
    training = threading.current_thread()
    for name in HOST_READS:
        real = getattr(torch.Tensor, name)

        def spy(self, *args, _real=real, _name=name, **kwargs):
            caller = sys._getframe(1).f_code.co_filename
            if caller == integration.__file__ and threading.current_thread() is training:
                made.append(_name)
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, spy)
    trainer = _build(_configs(tmp_path), save_interval=5)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, every=1))
    trainer.fit()
    assert len(_records(out)) == STEPS and all("clip_grad_norm" in r for r in _records(out))
    assert made == []


def test_the_calls_that_can_flush_run_inside_olmo_cores_sync_debug_mode_0(tmp_path, out, monkeypatch):
    """On the CPU OLMo-core's `cuda_sync_debug_mode` sets nothing, so it is watched here: every `step` and the
    closing call run inside it with mode 0, and nothing else of the session does."""
    import contextlib

    import tensorquill.integrations.olmo_core as integration

    inside, calls = [], []

    @contextlib.contextmanager
    def watched(mode):
        inside.append(mode)
        try:
            yield
        finally:
            inside.pop()

    def seen(name):
        real = getattr(tensorquill.Session, name)

        def call(self, *args, **kwargs):
            calls.append((name, list(inside)))
            return real(self, *args, **kwargs)

        monkeypatch.setattr(tensorquill.Session, name, call)

    for name in ("step", "close", "__exit__", "record_grads", "record_grad_norm"):
        seen(name)
    monkeypatch.setattr(integration, "cuda_sync_debug_mode", watched)
    trainer = _build(_configs(tmp_path, steps=3))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    assert [c for c in calls if c[0] in ("step", "close")] == [("step", [0])] * 3 + [("close", [0])]
    assert all(modes == [] for name, modes in calls if name in ("record_grads", "record_grad_norm"))

    calls.clear()
    failing = _build(_configs(tmp_path / "failing"))
    failing.add_callback("tensorquill", TensorQuillCallback(run_id="failing"))
    _raise_at(failing, 3)
    with pytest.raises(_Planted):
        failing.fit()
    assert ("__exit__", [0]) in calls


def test_the_records_have_the_keys_of_the_plain_loop_that_makes_the_same_calls(tmp_path, out):
    from test_plain_loop_makes_the_olmo_core_callbacks_calls import plain_loop, records

    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    (tmp_path / "plain").mkdir()
    plain_loop(tmp_path / "plain")
    olmo_keys = {frozenset(r) - {"system", "checkpoint"} for r in _records(out)}
    plain_keys = {frozenset(r) for r in records(tmp_path / "plain")}
    assert olmo_keys == plain_keys and len(olmo_keys) == 1, (olmo_keys, plain_keys)


def test_without_clipping_there_is_no_total_and_each_gradient_is_still_read(tmp_path, out):
    trainer = _build(_configs(tmp_path, max_grad_norm=None))
    spy = _GradSpy()
    trainer.add_callback("spy", spy)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    records = _records(out)
    assert [r["step"] for r in records] == list(range(1, STEPS + 1))
    assert all("clip_grad_norm" not in r for r in records)
    for record in records:
        for name, norm in spy.norms[record["step"]].items():
            assert record["grad_norms"][name] == pytest.approx(norm, rel=1e-5)


SPIKE_AT = 68


class _SkipSpy(Callback):
    """Plants a loss spike for SkipStepAdamW at update `SPIKE_AT` (its loss for that update, set by OLMo-core's train
    module before `pre_optim_step`, is made a thousand times larger before the optimizer decides), and reads
    OLMo-core's own metric "optim/step skipped" of every update in `post_train_batch`, after TensorQuill's callback and
    before the checkpointer clears the metrics."""

    priority = 50

    def __init__(self, at: int = SPIKE_AT) -> None:
        self.skipped: dict[int, float] = {}
        self.at = at

    def pre_optim_step(self) -> None:
        if self.trainer.global_step == self.at:
            optim = self.trainer.train_module.optim
            optim._losses[-1] = optim._losses[-1] * 1000

    def post_train_batch(self) -> None:
        self.skipped[self.trainer.global_step] = self.trainer.get_metric("optim/step skipped").item()


def test_skip_step_adamws_own_skip_is_on_the_record_of_that_step_and_agrees_with_olmo_cores_metric(tmp_path, out):
    """SkipStepAdamW decides on the device, from the last 128 losses, whether to skip, and never skips before it holds
    64. Over 72 updates with a loss spike planted at update 68, the update it skipped reads skipped by the optimizer and
    every other update applied, as OLMo-core's own "optim/step skipped" says of each; the spike is planted once, since
    the spiked loss stays in the optimizer's history and widens its spread for the updates after it. Each verdict is
    the optimizer's alone (`step_skipped_from`), so with no loss scaler `loss_scale_trouble` reads not configured."""
    steps = 72
    trainer = _build(_configs(tmp_path, optim="skip_step_adamw", steps=steps))
    spy = _SkipSpy()
    trainer.add_callback("spy", spy)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    records = _records(out)
    assert [r["step"] for r in records] == list(range(1, steps + 1)) == sorted(spy.skipped)
    assert [s for s, v in spy.skipped.items() if v] == [SPIKE_AT]
    for record in records:
        assert record["step_skipped"] is (spy.skipped[record["step"]] == 1.0)
        assert record.get("step_skipped_by") == ("optimizer" if record["step_skipped"] else None)
        assert record["step_skipped_from"] == "optimizer"
    evidence = tensorquill.build_evidence(_rows(out))
    assert evidence["skipped_updates"] == {"caller": 0, "scaler": 0, "both": 0, "optimizer": 1}
    assert evidence["kind_checks"]["loss_scale_trouble"]["value"] == "not_configured"


@pytest.mark.parametrize("updates", [False, True], ids=["no-updates", "updates"])
def test_a_skip_flag_that_is_not_0_d_is_listed_as_not_read_and_capture_goes_on(tmp_path, out, caplog, updates):
    """A SkipStepAdamW whose `step_skipped` is a tensor of shape (1,) instead of 0-d: the step call takes only a 0-d
    flag, so the callback gives it none and says why instead (`skip_flag_not_read`). Each update then reads skipped
    by the optimizer with that reason, as a flag that cannot be read at the flush does, the evidence lists the steps
    under `not_checked` (`skip_flag`), and capture goes on to the end with nothing said; the records have the keys of
    the plain loop that does the same. Before, the step call's TypeError stopped capture for the rest of the run."""
    from test_plain_loop_makes_the_olmo_core_callbacks_calls import WIDE_FLAG_WHY, plain_loop
    from test_plain_loop_makes_the_olmo_core_callbacks_calls import records as plain_records

    trainer = _build(_configs(tmp_path, optim="skip_step_adamw", steps=3))
    optim = trainer.train_module.optim
    optim.__class__ = type("WideFlagAdamW", (type(optim),), {"step_skipped": property(lambda self: torch.zeros(1))})
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=updates))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.fit()
    assert _said(caught, caplog.records) == []
    assert _end(out)["outcome"] == "closed" and not (out / f"{RUN}.rank0.stop.json").exists()
    records = _records(out)
    assert [r["step"] for r in records] == [1, 2, 3]
    for record in records:
        assert [record.get(k) for k in ("step_skipped", "step_skipped_by", "step_skipped_not_read")] == [
            True, "optimizer", WIDE_FLAG_WHY]
        assert "update_rms" not in record
    if updates:
        assert records[0]["update_not_read"]["WideFlagAdamW"].endswith("this one has no 0-d step_skipped tensor")
    evidence = tensorquill.build_evidence(_rows(out))
    assert [c for c in evidence["not_checked"] if c.get("check") == "skip_flag"] == [
        {"check": "skip_flag", "kinds": ["grad_spike"], "steps": 3, "first_step": 1, "reason": WIDE_FLAG_WHY}]
    if not updates:
        (tmp_path / "plain").mkdir()
        plain_loop(tmp_path / "plain", steps=3, skip_at=set(), wide_flag=True)
        olmo_keys = {frozenset(r) - {"system", "checkpoint"} for r in records}
        assert olmo_keys == {frozenset(r) for r in plain_records(tmp_path / "plain")} and len(olmo_keys) == 1


def test_with_an_optimizer_that_does_not_skip_no_record_says_anything_of_skipping(tmp_path, out):
    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    assert all("step_skipped" not in r for r in _records(out))


def test_with_skip_step_adamw_the_records_have_the_keys_of_the_plain_loop_with_its_skipping_optimizer(tmp_path, out):
    from test_plain_loop_makes_the_olmo_core_callbacks_calls import plain_loop, records

    trainer = _build(_configs(tmp_path, optim="skip_step_adamw"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    trainer.fit()
    (tmp_path / "plain").mkdir()
    plain_loop(tmp_path / "plain", skip_at=set())
    olmo_keys = {frozenset(r) - {"system", "checkpoint"} for r in _records(out)}
    plain_keys = {frozenset(r) for r in records(tmp_path / "plain")}
    assert olmo_keys == plain_keys and len(olmo_keys) == 1 and "step_skipped" in next(iter(olmo_keys))


class _UpdateSpy(_SkipSpy):
    """As `_SkipSpy`, and keeps each parameter's change over each update as an RMS (`sizes`), from the weights before
    the optimizer's step (`pre_optim_step`) and after it (`post_train_batch`)."""

    def __init__(self, at: int) -> None:
        super().__init__(at)
        self.sizes: dict[int, dict[str, float]] = {}

    def pre_optim_step(self) -> None:
        super().pre_optim_step()
        self.before = {n: p.detach().double().clone() for n, p in self.trainer.train_module.model.named_parameters()}

    def post_train_batch(self) -> None:
        if self.trainer.get_metric("optim/step skipped") is not None:
            super().post_train_batch()
        self.sizes[self.trainer.global_step] = {
            n: ((p.detach().double() - self.before[n]).norm() / p.numel() ** 0.5).item()
            for n, p in self.trainer.train_module.model.named_parameters()}


UPDATE_SPIKE_AT = 10


@pytest.mark.parametrize("foreach", [True, False], ids=["foreach", "for-loop"])
@pytest.mark.parametrize("stepfix", [True, False], ids=["stepfix", "no-stepfix"])
def test_skip_step_adamws_update_sizes_are_the_weights_change_and_a_skipped_update_has_none(tmp_path, out, foreach,
                                                                                            stepfix):
    """With `updates=True` the callback registers `SkipStepAdamWReader` for SkipStepAdamW and reads the sizes after each
    step. With a rolling window of 8 losses SkipStepAdamW decides from update 5 on, and skips the update with the loss
    spike planted at update 10: that record has no size and nothing is said; every other update's size is the
    weights' change (weight decay 0), after the skip as before it, when the optimizer's step count is behind the
    trainer's numbering (with its step increment fix) or never moves (without it). The tolerance, a relative 5e-4,
    covers the rounding of the float32 weights the change is taken from (at most 6.9e-5 measured on Dec 16, 2026);
    reading by the trainer's numbering instead is off by 5% or more after the skip."""
    trainer = _build(_configs(tmp_path, optim="skip_step_adamw", weight_decay=0.0, rolling_interval_length=8,
                              foreach=foreach, step_increment_bugfix=stepfix))
    spy = _UpdateSpy(UPDATE_SPIKE_AT)
    trainer.add_callback("spy", spy)
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True))
    trainer.fit()
    records = _records(out)
    assert [s for s, v in spy.skipped.items() if v] == [UPDATE_SPIKE_AT]
    assert [r["step"] for r in records if "update_rms" not in r] == [UPDATE_SPIKE_AT]
    for record in records:
        if record["step"] != UPDATE_SPIKE_AT:
            assert record["update_rms"] == pytest.approx(spy.sizes[record["step"]], rel=5e-4), record["step"]
    assert all("update_not_read" not in r for r in records)


@pytest.mark.parametrize("auto", [False, True], ids=["flag-given", "hooks"])
@pytest.mark.parametrize("foreach", [True, False], ids=["foreach", "for-loop"])
def test_a_plain_loop_on_skip_step_adamw_registers_the_reader_with_one_call(foreach, auto):
    """SkipStepAdamW itself in a plain loop, without OLMo-core's trainer: the loop gives it each loss, a spike is planted
    at update 10, and the reader is registered in the `init` call. Every applied update's size is the weights' change
    (float64, weight decay 0) and the skipped one has none, and reads skipped by the optimizer: with the flag given to
    `step`, and with the optimizer hooks ending the steps, where the reader hands the flag over. Nothing is said."""
    from olmo_core.optim import SkipStepAdamW

    from tensorquill.readers.olmo_core import SkipStepAdamWReader

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3)).double()
    optim = SkipStepAdamW(model.parameters(), lr=1e-2, weight_decay=0.0, rolling_interval_length=8, foreach=foreach)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, capture="full", every=4, auto_step=auto, updates=True,
                               update_readers={SkipStepAdamW: SkipStepAdamWReader()}, run_id=RUN)
    sizes, skipped = [], []
    for update in range(1, 17):
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        loss = model(torch.randn(5, 4, dtype=torch.float64)).square().mean()
        loss.backward()
        optim.latest_loss = loss.detach() * (1000 if update == UPDATE_SPIKE_AT else 1)
        optim.step()
        if not auto:
            session.record_updates(optim)
        optim.zero_grad()
        if not auto:
            session.step(skipped=optim.step_skipped)
        skipped.append(optim.step_skipped.item() == 1.0)
        sizes.append({n: ((p.detach() - before[n]).norm() / p.numel() ** 0.5).item() for n, p in model.named_parameters()})
    session.close()
    records = sink.records
    assert [i + 1 for i, s in enumerate(skipped) if s] == [UPDATE_SPIKE_AT]
    assert len(records) == 16 and [i + 1 for i, r in enumerate(records) if "update_rms" not in r] == [UPDATE_SPIKE_AT]
    for i, record in enumerate(records):
        if not skipped[i]:
            assert record["update_rms"] == pytest.approx(sizes[i], rel=1e-6), record["step"]
    assert [i + 1 for i, r in enumerate(records) if r["step_skipped"]] == [UPDATE_SPIKE_AT]
    assert records[UPDATE_SPIKE_AT - 1]["step_skipped_by"] == "optimizer"
    assert [r["update_not_read"] for r in records if "update_not_read" in r] == []


def test_with_updates_a_reader_given_for_skip_step_adamw_wins_over_the_callbacks(tmp_path, out):
    from olmo_core.optim import SkipStepAdamW

    from tensorquill.capture_updates import UpdateReader

    class Refuses(UpdateReader):
        def after(self, optimizer, before):
            return {p: "the caller's own reader" for g in optimizer.param_groups for p in g["params"]}

    trainer = _build(_configs(tmp_path, optim="skip_step_adamw"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True,
                                                            update_readers={SkipStepAdamW: Refuses()}))
    trainer.fit()
    records = _records(out)
    assert all("update_rms" not in r for r in records)
    said = [r["update_not_read"] for r in records if "update_not_read" in r]
    assert len(said) == 1 and said[0]["SkipStepAdamW"] == "the caller's own reader"


def test_with_updates_adamw_is_read_after_each_step(tmp_path, out):
    trainer = _build(_configs(tmp_path))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True))
    trainer.fit()
    records = _records(out)
    assert len(records) == STEPS
    assert all(r["update_rms"].keys() == {n for n, _ in trainer.train_module.model.named_parameters()}
               for r in records)
    assert all("update_not_read" not in r for r in records)


def test_with_updates_skip_step_lion_is_named_as_not_read(tmp_path, out):
    trainer = _build(_configs(tmp_path, optim="skip_step_lion"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True))
    trainer.fit()
    records = _records(out)
    assert len(records) == STEPS and all("update_rms" not in r for r in records)
    said = [r["update_not_read"] for r in records if "update_not_read" in r]
    assert len(said) == 1 and list(said[0]) == ["SkipStepLion"]
    assert said[0]["SkipStepLion"].startswith("SkipStepLion is not Adam or AdamW")


class _ReadsTheOptimizerStateFirst(Callback):
    """Reads the optimizer's state through `torch.distributed.checkpoint` once before the first update, after capture
    has started, as a checkpoint save there would: PyTorch steps the optimizer at a rate of 0 to create its state."""

    priority = 50

    def pre_train(self) -> None:
        from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

        train_module = self.trainer.train_module
        get_optimizer_state_dict(train_module.model, train_module.optim)


@pytest.mark.parametrize("optim", ["adamw", "skip_step_adamw"])
def test_with_updates_pytorchs_step_that_creates_the_optimizer_state_is_no_update_read(tmp_path, out, optim):
    """The step post-hook also runs at that step and reads it; the first update's read replaces it before the update
    is ended, so every record's sizes are its own update's (SkipStepAdamW's count of steps then starts at 1, and its
    reader reads by that count)."""
    trainer = _build(_configs(tmp_path, optim=optim, weight_decay=0.0))
    spy = _UpdateSpy(at=0)
    trainer.add_callback("spy", spy)
    trainer.add_callback("state", _ReadsTheOptimizerStateFirst())
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True))
    trainer.fit()
    records = _records(out)
    assert [r["step"] for r in records] == list(range(1, STEPS + 1))
    for record in records:
        assert record["update_rms"] == pytest.approx(spy.sizes[record["step"]], rel=5e-4), record["step"]
    assert all("update_not_read" not in r for r in records)


def test_reading_skip_step_adamws_update_sizes_adds_no_host_read(tmp_path, monkeypatch):
    """Every read of a tensor's value on the host while the trainer runs, OLMo-core's own and the flush at the end
    included, is counted; the count is the same with update sizes on as off (402 each on Dec 16, 2026)."""
    from test_optimizer_skip_flag import _Syncs

    monkeypatch.setenv("TENSORQUILL_QUIET", "1")
    counts = {}
    for updates in (False, True):
        monkeypatch.setenv("TENSORQUILL_DIR", str(tmp_path / f"records-{updates}"))
        trainer = _build(_configs(tmp_path / str(updates), optim="skip_step_adamw", rolling_interval_length=8))
        trainer.add_callback("spy", _SkipSpy(UPDATE_SPIKE_AT))
        trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=updates, every=64))
        with _Syncs() as syncs:
            trainer.fit()
        counts[updates] = syncs.count
    assert counts[True] == counts[False] > 0


def test_with_update_sizes_the_records_have_the_keys_of_the_plain_loop_reading_them(tmp_path, out):
    from test_plain_loop_makes_the_olmo_core_callbacks_calls import plain_loop, records

    trainer = _build(_configs(tmp_path, optim="skip_step_adamw"))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, updates=True))
    trainer.fit()
    (tmp_path / "plain").mkdir()
    plain_loop(tmp_path / "plain", skip_at=set(), updates=True)
    olmo_keys = {frozenset(r) - {"system", "checkpoint"} for r in _records(out)}
    plain_keys = {frozenset(r) for r in records(tmp_path / "plain")}
    assert olmo_keys == plain_keys and len(olmo_keys) == 1 and "update_rms" in next(iter(olmo_keys))


WALL_CLOCK = ("ts", "attempt", "data_wait", "step_time", "system")


def _without_wall_clock(records):
    return [{k: v for k, v in r.items() if k not in WALL_CLOCK} for r in records]


def _fit_with_large_dry_run(trainer):
    """Make a leaked dry run dominate the first update's largest activation."""
    dry_runs = []
    real = trainer._dry_run_batch
    embeddings = trainer.train_module.model.embeddings.weight

    def dry_run_batch():
        dry_runs.append(True)
        kept = embeddings.detach().clone()
        with torch.no_grad():
            embeddings.mul_(100.0)
        try:
            return real()
        finally:
            with torch.no_grad():
                embeddings.copy_(kept)

    trainer._dry_run_batch = dry_run_batch
    trainer.fit()
    assert dry_runs[0] is True and dry_runs.count(True) == 1


@pytest.mark.parametrize("marked", [True, False], ids=["marked", "not-marked"])
def test_the_dry_run_batch_is_left_out_of_the_first_record(tmp_path, out, monkeypatch, marked):
    """Every record, the first included, equals that of a reference run in which the test replaces OLMo-core's dry run
    with nothing and the marker with one that marks nothing (its mock batch is drawn from a generator of its own, so the
    global stream is the same either way). The test runs the dry run with the embeddings scaled by 100 and puts them back exactly after it, so the dry run's
    activations are larger than any step's and its largest magnitude would be kept as the first step's.
    `not-marked`: with `Session.not_a_step` made to mark nothing, the first record differs, so the test can fail.
    The checkpoint saves are left out of the comparison: the two runs save into folders of their own."""
    if not marked:
        from tensorquill.capture import Session
        from tensorquill.capture_step import NotAStep

        monkeypatch.setattr(Session, "not_a_step", lambda self: NotAStep())
    trainer = _build(_configs(tmp_path / "run", steps=6))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    _fit_with_large_dry_run(trainer)
    reference_out = tmp_path / "reference-records"
    with pytest.MonkeyPatch.context() as patch:
        from tensorquill.capture import Session
        from tensorquill.capture_step import NotAStep

        patch.setenv("TENSORQUILL_DIR", str(reference_out))
        patch.setattr(Session, "not_a_step", lambda self: NotAStep())
        reference = _build(_configs(tmp_path / "reference", steps=6))
        reference.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
        reference._dry_run_batch = lambda: None
        reference.fit()
    got, expected = (_without_wall_clock([{k: v for k, v in r.items() if k != "checkpoint"} for r in _records(folder)])
                     for folder in (out, reference_out))
    assert [r["step"] for r in got] == list(range(1, 7))
    if marked:
        assert got == expected
    else:
        assert got[0]["layers"] != expected[0]["layers"] and got[1:] == expected[1:]


def test_a_fit_with_nothing_left_to_train_ends_the_marker_at_its_close(tmp_path, out):
    """A second attempt that loads the last step runs no dry run and no epoch: the marker opened in `pre_train` is
    ended by the session's close, which writes the end file, and the attempt records nothing. Its load and the save
    OLMo-core makes of step 3 again have no step in memory to carry them: each is left out, said once (the kept
    decision of saves and loads placed on a step's record)."""
    said = []
    for steps in (3, 3):
        trainer = _build(_configs(tmp_path, steps=steps), save_interval=3)
        trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer.fit()
        said.append([str(w.message).split(":")[1].strip() for w in caught if "TensorQuill" in str(w.message)])
        assert trainer.global_step == 3
    assert said == [[], ["checkpoint saves recorded after the last step (after steps 3) were left out of the records",
                         "a checkpoint load recorded after the last step was left out of the records"]]
    assert [r["step"] for r in _records(out)] == [1, 2, 3]
    assert _end(out)["outcome"] == "closed"


class _Microbatch(Callback):
    """Sets the train module's microbatch size, in tokens, at the first epoch, after OLMo-core's `pre_train` has
    checked it divides the batch, so the batch splits unevenly."""

    priority = 0

    def __init__(self, tokens: int) -> None:
        self.tokens = tokens

    def pre_epoch(self) -> None:
        self.trainer.train_module.rank_microbatch_size = self.tokens


@pytest.mark.parametrize("instances", [2, 3, 1], ids=["even", "uneven", "one-each"])
def test_each_record_says_how_many_microbatches_olmo_core_split_its_batch_into(tmp_path, out, instances):
    """Each update's count equals the training forwards the test counts on the model between OLMo-core's steps,
    and the test's own arithmetic: a batch of 4 sequences in microbatches of `instances` sequences is
    ceil(4 / instances) of them (2, then 2 of 3 and 1 sequences, then 4). The dry run's forwards, at step 0, and
    nothing else, are left out."""
    trainer = _build(_configs(tmp_path, steps=6))
    trainer.add_callback("tensorquill", TensorQuillCallback(run_id=RUN))
    if instances != 2:
        trainer.add_callback("microbatch", _Microbatch(instances * SEQ))
    forwards: dict[int, int] = {}

    def count(module, args):
        if module.training and torch.is_grad_enabled():
            forwards[trainer.global_step] = forwards.get(trainer.global_step, 0) + 1

    trainer.train_module.model.register_forward_pre_hook(count)
    trainer.fit()
    worked_out = -(-4 // instances)
    assert forwards.pop(0) == 2  # the dry run, split by the configured size
    assert forwards == dict.fromkeys(range(1, 7), worked_out)
    assert [(r["step"], r["microbatches"]) for r in _records(out)] == list(forwards.items())
    assert not any("microbatches_noted" in r for r in _records(out))


def test_the_callback_refuses_the_old_name_update_adapters_when_made_as_an_invented_option():
    """The callback checks its keywords against `init`'s options when it is made: `update_adapters=` is none of them
    and is refused there with the same exception and message as a made-up name, never passed on or translated."""
    said = {}
    for name in ("update_adapters", "made_up_option"):
        with pytest.raises(TypeError) as raised:
            TensorQuillCallback(run_id=RUN, updates=True, **{name: {}})
        said[name] = (type(raised.value), str(raised.value).replace(name, "<name>"))
        assert name in str(raised.value)
    assert said["update_adapters"] == said["made_up_option"]


@pytest.fixture
def olmo_twin_paths(tmp_path):
    """Restore the random generators seeded by the CPU trainer."""
    import random

    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            yield tmp_path / "integration" / "twins.rank0.jsonl", tmp_path / "plain" / "twins.rank0.jsonl"
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def test_olmo_core_records_match_the_plain_loop(tmp_path, olmo_twin_paths):
    _olmo_pair(tmp_path, olmo_twin_paths, "opt-in")


def test_olmo_core_keeps_checkpoint_folders_private_like_the_plain_loop(tmp_path, olmo_twin_paths):
    _olmo_pair(tmp_path, olmo_twin_paths, "default")


def _olmo_pair(tmp_path, olmo_twin_paths, mode):
    """Run the pair without precision or compiler state from earlier tests."""
    worker = Path(__file__).resolve()
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL_")}
    env.update(PYTHONPATH=str(worker.parents[1] / "src"), PYTHONOPTIMIZE="0",
               CUDA_VISIBLE_DEVICES="", TORCHINDUCTOR_CACHE_DIR=str(tmp_path / "inductor"),
               TRITON_CACHE_DIR=str(tmp_path / "triton"), CUDA_CACHE_PATH=str(tmp_path / "cuda"))
    subprocess.run([sys.executable, worker, *olmo_twin_paths, mode], cwd=tmp_path, env=env, check=True, timeout=120)


def _run_olmo_twin(tmp_path, actual, plain, mode):
    """Integration parity on CPU (Dec 2026). The plain loop starts directly at the first update, so the
    trainer's large dry run must leave no trace. Compare the reduced scalar rows and final save too."""
    from copy import deepcopy
    from itertools import islice

    from _extra_weight_checks import check_refused_weight
    from _integration_training import capture, run_metadata

    folders = {"record_folder": True} if mode == "opt-in" else {}
    configs = _configs(tmp_path, steps=3)
    trainer = _build(configs)
    trainer.callbacks["checkpointer"].pre_train_checkpoint = False
    trainer.callbacks["checkpointer"].save_async = False
    model = deepcopy(trainer.train_module.model)
    metric = "optim/total grad norm"
    options = capture(actual, metadata=run_metadata())
    trainer.add_callback("tensorquill", TensorQuillCallback(metrics=[metric], **folders, **options))
    _fit_with_large_dry_run(trainer)

    loader = configs["data_loader"].build(configs["dataset"].build())
    loader.reshuffle(1)
    optim = torch.optim.AdamW(model.parameters(), lr=LR)
    batches = iter(loader)

    def update(session, step, batch):
        for tokens in batch["input_ids"].chunk(2):
            labels = torch.nn.functional.pad(tokens[:, 1:], (0, 1), value=-100)
            output = model(tokens, labels=labels, loss_reduction="sum", loss_div_factor=4 * (SEQ - 1),
                           return_logits=False)
            output.loss.backward()
            session.record_training_loss(output.loss)
        session.record_grads()
        norm = torch.nn.utils.get_total_norm([p.grad for p in model.parameters()])
        torch.nn.utils.clip_grads_with_norm_(model.parameters(), 1e-3, norm)
        optim.step()
        optim.zero_grad()
        session.record_grad_norm(norm, whole=True)
        session.step(step=step, lr=[LR], microbatches=2)
        session.log({metric: norm}, step=step, whole=True)

    options = capture(plain, metadata=run_metadata())
    with tensorquill.init(model, auto_step=False, mirror_scalars=False, **options) as session:
        for step, batch in enumerate(islice(batches, 3), 1):
            update(session, step, batch)
        session.checkpoint_files(tmp_path / "save" / "step3", event="save", after_step=3, **folders)

    assert_saved_metadata(actual)
    assert_saved_metadata(plain)
    rows = assert_same_records(actual, plain)
    steps = [row for row in rows if row.get("seq") is None]
    metrics = [row for row in rows if row.get("seq") is not None]
    assert [row["step"] for row in steps] == [1, 2, 3]
    assert [row["training_loss"]["contributions"] for row in steps] == [2, 2, 2]
    assert [row["step"] for row in metrics] == [1, 2, 3]
    for row in steps:
        assert row["grad_norms"] and row["layers"] and row["clip_grad_norm_whole"] is True
        assert row["microbatches"] == 2 and row["lr"] == [LR]
    for row in metrics:
        assert row["whole"] is True and row["scalars"][metric] > 0
    assert steps[-1]["checkpoint"]["save"]["after_step"] == 3

    actual, plain = actual.with_name("again.jsonl"), plain.with_name("again.jsonl")
    restored = _build(_configs(tmp_path, steps=4))
    restored.callbacks["checkpointer"].save_async = False
    restored.add_callback("tensorquill", TensorQuillCallback(metrics=[metric], **folders, **capture(actual)))
    restored.fit()
    state = {"version": 1, "run_id": "twins", "next_step": 4}
    with tensorquill.init(model, auto_step=False, mirror_scalars=False, **capture(plain),
                          resume_state=tensorquill.RestoredProgress(state, trainer_next_step=4)) as session:
        session.checkpoint_files(tmp_path / "save" / "step3", event="load", after_step=3, **folders)
        update(session, 4, next(batches))
        session.checkpoint_files(tmp_path / "save" / "step4", event="save", after_step=4, **folders)
    again = assert_same_records(actual, plain)
    assert again[0]["step"] == 4 and again[0]["resume_position"]["source"] == "tensorquill"

    for event, step in ((steps[-1]["checkpoint"]["save"], 3), (again[0]["checkpoint"]["load"], 3),
                        (again[0]["checkpoint"]["save"], 4)):
        if folders:
            assert event["folder"] == str(tmp_path / "save" / f"step{step}")
        else:
            assert "folder" not in event and "folder_removed" not in event

    override = _build(_configs(tmp_path, steps=5))
    sink = tensorquill.MemorySink()
    override.add_callback("tensorquill", TensorQuillCallback(run_id="twins", sink=sink, start_step=17))
    override.fit()
    assert sink.records[0]["step"] == 17
    assert sink.records[0]["checkpoint"]["load"]["saved_after_step"] == 4

    def refused_run(side, path, plant):
        """The same pair without checkpoints, so that every run starts from the same weights."""
        nonlocal model, optim
        fit = _build(_configs(tmp_path / "weights", steps=3))
        fit.no_checkpoints = True
        model = fit.train_module.model
        plant(model.embeddings.weight)
        options = capture(path, weights=1, updates=True)
        if side == "integration":
            fit.add_callback("tensorquill", TensorQuillCallback(metrics=[metric], **options))
            fit.fit()
            return model
        optim = torch.optim.AdamW(model.parameters(), lr=LR)
        fit.data_loader.reshuffle(1)
        with tensorquill.init(model, auto_step=False, mirror_scalars=False, **options) as session:
            optim.register_step_post_hook(lambda optimizer, *_: session.record_updates(optimizer))
            for step, batch in enumerate(islice(fit.data_loader, 3), 1):
                update(session, step, batch)
        return model

    check_refused_weight(tmp_path / "weights", "embeddings.weight", refused_run)


def test_second_olmo_fit_reports_closed_capture(tmp_path, out, caplog):
    trainer = _build(_configs(tmp_path, steps=4))
    callback = TensorQuillCallback(run_id=RUN)
    trainer.add_callback("tensorquill", callback)
    trainer.fit()
    first = _rows(out)
    assert [r["step"] for r in _records(out)] == [1, 2, 3, 4]
    trainer.max_duration = Duration.steps(7)
    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings("error", message="TensorQuill")
        trainer.fit()
    assert trainer.global_step == 7 and first == _rows(out)
    assert len([m for m in _said(caught, caplog.records) if "another fit" in m]) == 1


@pytest.mark.parametrize("ended", ["closed", "raised"])
@pytest.mark.parametrize("own, count", [(None, 3), ("before", None), ("after", None)],
                         ids=["stock", "own-before", "own-after"])
def test_a_new_callback_records_the_next_fit_of_the_same_trainer(tmp_path, ended, own, count):
    """When its fit ends, closed or raised, a callback takes off what it put on the train module, the optimizer and the
    evaluators. A new callback's records of the next fit then have their splits and losses, that fit's evaluations are
    in the new session's phase, and the first file is not written again. A user's own `train_batch` and `eval_batch`,
    there before the first callback started or put over its own, stay: what they train has no known split."""
    from _integration_training import capture

    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    trainer, evaluator = _build(_five_rows(tmp_path, 3), save_interval=2), Phases()
    module, users = trainer.train_module, [Own(own)] if own else []
    failing = [Fail(3, "fails")] if ended == "raised" else []
    seen = planned(trainer, first, {**PLAN, "updates": 3}, Cut(), evaluator, *users, *failing, updates=True)
    hooks = len(module.optim._optimizer_step_post_hooks)

    def put_on():
        names = ("train_batch", "eval_batch", "model_forward", "perform_eval")
        return ({name: held for thing in (module, evaluator) for name, held in vars(thing).items() if name in names},
                len(module.optim._optimizer_step_post_hooks))

    if failing:
        with pytest.raises(Planted):
            trainer.fit()
        trainer._error, module.rank_microbatch_size = None, SEQ  # OLMo-core keeps both as the failed step left them
    else:
        trainer.fit()
    after_first, written = put_on(), first.read_bytes()
    done = 2 if failing else 3  # the last step saved, where the next fit starts
    trainer.callbacks.pop("tensorquill")
    trainer.add_callback("tensorquill", TensorQuillCallback(batch_plan={**PLAN, "updates": 5}, completed_updates=done,
                                                            **capture(second)))
    trainer.max_duration = Duration.steps(5)
    trainer.fit()

    records, steps = _step_records(second), list(range(done + 1, 6))
    assert [(r["step"], r.get("microbatches")) for r in records] == [(step, count) for step in steps]
    assert [r.get("training_loss", {}).get("contributions") for r in records] == [count] * len(steps)
    assert seen.attempts == [1, 2, 3, 4, 5] and seen.rows[4] == seen.rows[5] == [2, 2, 1]
    assert [evaluator.phases.get(step) for step in steps] == ["eval"] * len(steps)
    assert after_first == put_on() == (users[0].put if users else {}, hooks)
    assert first.read_bytes() == written
    evidence = tensorquill.build_evidence(second)
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"]) == (done, 5) and found(evidence) == {}
    assert [states(evidence)[category] for category in ("grouping", "units")] == [
        "matched" if count else "unavailable"] * 2


@pytest.mark.parametrize("loss_name", ["train/loss", None], ids=["loss", "no-loss"])
@pytest.mark.parametrize("fault, forwards, held, count", [
    (lambda: Fail(2, "retried"), [2, 2, 2, 2, 1], 3, 3),
    (lambda: Fail(2, "kept"), [2, 2, 2, 2, 1], 4, None),
    (lambda: Twice(2), [2, 2, 1, 2, 2, 1], 6, None),
], ids=["cleared", "kept", "twice"])
def test_olmo_plan_has_no_split_for_an_update_that_holds_two_calls(tmp_path, fault, forwards, held, count, loss_name):
    """Two calls of `train_batch` train the batch of step 2: the first fails at its second forward, or returns. `held`
    is how many backward passes made the gradients the update was given, as the test counts them. Cleared between the
    calls, they are the second call's, and so is the split. Otherwise neither call's split is the update's: its record
    has no count, rows or loss, and the plan is neither met nor broken by it. It is one attempt either way."""
    trainer, path = _build(_five_rows(tmp_path, 3)), tmp_path / "plan.jsonl"
    seen = planned(trainer, path, {**PLAN, "updates": 3}, Cut(), fault(), loss_name=loss_name)
    trainer.fit()
    assert (seen.attempts, seen.rows[2], seen.held) == ([1, 2, 3], forwards, [3, held, 3])
    records, counts = _step_records(path), [3, count, 3]
    assert [(r["step"], r.get("microbatches")) for r in records] == list(enumerate(counts, 1))
    assert [r.get("training_loss", {}).get("contributions") for r in records] == (counts if loss_name else [None] * 3)
    evidence = tensorquill.build_evidence(path)
    judged = "matched" if count else "unavailable"
    assert found(evidence) == {} and states(evidence) == {
        "grouping": judged, "units": judged, "plan_inconsistent": "matched", "total_updates": "matched"}


def test_the_backward_total_includes_z_loss_and_can_be_omitted(tmp_path, monkeypatch):
    real = torch.Tensor.backward
    observed = []

    def backward(loss, *args, **kwargs):
        result = real(loss, *args, **kwargs)
        observed.append(loss.detach().clone())
        return result

    monkeypatch.setattr(torch.Tensor, "backward", backward)
    for name in ("objective", None):
        config = _configs(tmp_path / str(name), steps=3)
        config["train_module"].z_loss_multiplier = .01
        fit = _build(config)
        sink = tensorquill.MemorySink()
        method = fit.train_module.model_forward
        fit.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, sink=sink, loss_name=name))
        fit.fit()
        assert fit.train_module.model_forward == method
        steps = [r for r in sink.records if "seq" not in r]
        assert len(steps) == 3
        if name is None:
            assert all("training_loss" not in r for r in steps)
            continue
        totals = [float(a + b) for a, b in zip(observed[-6::2], observed[-5::2])]
        assert [tensorquill.training_loss(r) for r in steps] == [
            {"name": name, "contributions": 2, "value": t} for t in totals]
        ce = [r["scalars"]["train/CE loss"] for r in sink.records if "train/CE loss" in r.get("scalars", {})]
        assert len(ce) == 3 and all(a > b for a, b in zip(totals, ce))

    custom = _build(_configs(tmp_path / "custom", steps=2))
    original = custom.train_module.train_batch

    def augmented(batch, dry_run=False):
        original(batch, dry_run)
        if not dry_run:
            next(custom.train_module.model.parameters()).sum().backward()

    custom.train_module.train_batch = augmented
    sink = tensorquill.MemorySink()
    custom.add_callback("tensorquill", TensorQuillCallback(run_id=RUN, sink=sink))
    custom.fit()
    assert not any("training_loss" in row for row in sink.records)


PLAN = {"microbatches": 3, "tail": "flush", "rows": 5}


def _five_rows(tmp_path, steps):
    """Five rows an update, one row a microbatch until a later callback changes the batch or the token budget."""
    configs = _configs(tmp_path, steps=steps)
    configs["data_loader"].global_batch_size = 5 * SEQ
    configs["train_module"].rank_microbatch_size = SEQ
    return configs


def _step_records(path):
    return [r for r in map(json.loads, path.read_text().splitlines()) if r.get("seq") is None]


def _total_is_unknown(evidence):
    """The plan's total is not checked, with the reason named, and no number of updates is given for the time before the
    session or in all, not even 0: OLMo-core's counter does not say in how many of its steps the optimizer was called."""
    assert found(evidence) == {}
    assert states(evidence)["total_updates"] == "unavailable"
    assert codes(evidence) == {("total_updates", "batch_plan_steps_missing")}
    counts = evidence["batch_plan"]["updates"]
    assert (counts["before_session"], counts["attempted"]) == (None, None)
    assert evidence["kind_checks"][KIND]["value"] == "unavailable" and evidence["run_state"]["state"] != "healthy"


@pytest.mark.parametrize("loss_name", ["train/loss", None], ids=["loss", "no-loss"])
@pytest.mark.parametrize("later, splits, plan, faults", [
    (Cut, [[2, 2, 1]] * 4, {**PLAN, "updates": 4}, {}),
    (lambda: Cut(5), [[5]] * 4, {"microbatches": 1, "rows": 5, "updates": 4}, {}),
    (melt, [[16, 4], [4, 4, 2], [4, 4, 2], [1] * 5], {"rows": 5, "updates": 4}, {("units", 1): (5, 20)}),
    (Cut, [[2, 2, 1]] * 4, None, {}),
], ids=["cut", "whole", "melted", "no-plan"])
def test_olmo_plan_uses_post_transform_splits(tmp_path, later, splits, plan, faults, loss_name):
    """OLMo-core's sequence-length scheduler changes the batch and the token budget after TensorQuill's `pre_step`. Each
    record has the split and the physical rows the model was then given, as the test's own forward hook counts them,
    with the loss recorded or not. The dry run's five microbatches are in no count. `melted`: rows the scheduler made
    are rows, so a plan of five a step is not met. Examples, sample indices and the end of a pass are never said."""
    trainer = _build(_five_rows(tmp_path, 4))
    path = tmp_path / "plan.jsonl"
    seen = planned(trainer, path, plan, later(), loss_name=loss_name)
    trainer.fit()
    assert seen.rows == {0: [1] * 5, **dict(enumerate(splits, 1))}
    records, counts = _step_records(path), [len(split) for split in splits]
    assert [(r["step"], r.get("microbatches")) for r in records] == list(enumerate(counts, 1))
    assert [r.get("training_loss", {}).get("contributions") for r in records] == (counts if loss_name else [None] * 4)
    evidence = tensorquill.build_evidence(path)
    assert found(evidence) == faults
    if plan is None:
        assert "batch_plan" not in evidence
        assert not any("batch_plan" in r or "batch_units" in r for r in records)
        return
    assert states(evidence) == {
        "grouping": "matched" if "microbatches" in plan else "not_declared", "units": "mismatch" if faults else "matched",
        "total_updates": "matched", "plan_inconsistent": "matched"}
    block = evidence["batch_plan"]
    assert {unit: block["observed"][unit] for unit in ("microbatches", "rows", "examples", "indices")} == {
        "microbatches": sum(counts), "rows": sum(map(sum, splits)), "examples": None, "indices": None}
    assert block["tails"] == {"legitimate": 0, "unresolved": 0}


@pytest.mark.parametrize("prefix, start_step, trained, updates, faults", [
    ("fresh", None, 1, 1, {}),
    ("fresh", None, 2, 1, {("total_updates", 2): (1, 2)}),
    ("fresh", None, 1, 2, {("total_updates", 1): (2, 1)}),
    ("saved", None, 2, 5, {}),
    ("saved", None, 2, 6, {("total_updates", 5): (6, 5)}),
    ("counter", None, 2, 5, {}),
    ("fresh", 17, 2, 2, {}),
    ("saved", 17, 2, 5, {}),
    ("saved", 0, 2, 5, {}),
    ("saved", 1, 2, 5, {}),
], ids=["fresh", "one-too-many", "one-too-few", "saved", "saved-one-too-few", "counter", "offset", "saved-offset",
        "saved-from-0", "saved-from-1"])
def test_olmo_plan_counts_attempts_from_completed_prefix(tmp_path, prefix, start_step, trained, updates, faults):
    """The updates done before the session and attempted in all are the optimizer calls the test counts itself: from
    none, and after a restore of three updates with TensorQuill's saved state (`saved`). With OLMo-core's counter alone
    (`counter`) the total is unknown. The records keep OLMo-core's numbers, or those `start_step=` moves them to, which
    changes no count."""
    done = 0
    if prefix != "fresh":
        first = _build(_configs(tmp_path, steps=3))
        before = planned(first, tmp_path / "first.jsonl", {"updates": 3}) if prefix == "saved" else Witness(first)
        first.fit()
        done = len(before.attempts)
    trainer = _build(_configs(tmp_path, steps=done + trained))
    path = tmp_path / "plan.jsonl"
    seen = planned(trainer, path, {"updates": updates}, **({} if start_step is None else {"start_step": start_step}))
    trainer.fit()
    assert seen.attempts == list(range(done + 1, done + trained + 1))
    label = done + 1 if start_step is None else start_step
    assert [r["step"] for r in _step_records(path)] == list(range(label, label + trained))
    evidence = tensorquill.build_evidence(path)
    if prefix == "counter":
        _total_is_unknown(evidence)
        return
    counts = evidence["batch_plan"]["updates"]
    assert (counts["before_session"], counts["attempted"]) == (done, done + trained)
    assert found(evidence) == faults
    if start_step is None and not faults:
        assert states(evidence)["total_updates"] == "matched"


@pytest.mark.parametrize("prefix", ["saved", "counter"])
def test_olmo_plan_never_counts_a_step_skipped_on_purpose(tmp_path, prefix):
    """OLMo-core numbers steps 2 and 5 but calls no optimizer in them, before and after a restore at step 3: the two steps
    have no record, and with the count TensorQuill saved (`saved`) the plan's four updates are met. With OLMo-core's
    counter alone (`counter`) the total is unknown, also where the trainer that resumes names step 2 itself."""
    from olmo_core.train.common import StepSkipRange

    attempts = []
    for steps in (3, 6):
        configs = _five_rows(tmp_path, steps)
        configs["trainer"].steps_to_skip = [StepSkipRange(start=2, stop=3), StepSkipRange(start=5, stop=6)]
        trainer = _build(configs)
        path = tmp_path / f"to-step-{steps}.jsonl"
        seen = (Witness(trainer) if steps == 3 and prefix == "counter"
                else planned(trainer, path, {**PLAN, "updates": 4}, Cut()))
        trainer.fit()
        attempts.append(seen.attempts)
    assert attempts == [[1, 3], [4, 6]]
    assert [(r["step"], r.get("microbatches")) for r in _step_records(path)] == [(4, 3), (6, 3)]
    evidence = tensorquill.build_evidence(path)
    if prefix == "counter":
        _total_is_unknown(evidence)
        return
    assert found(evidence) == {}
    counts = evidence["batch_plan"]["updates"]
    assert (counts["before_session"], counts["attempted"]) == (2, 4)


def _skipping(tmp_path, steps, skipped):
    """Five rows an update, the `skipped` steps skipped on purpose, and a checkpoint saved in the last step."""
    from olmo_core.train.common import StepSkipRange

    configs = _five_rows(tmp_path, steps)
    configs["trainer"].steps_to_skip = [StepSkipRange(start=step, stop=step + 1) for step in skipped] or None
    return _build(configs, save_interval=steps)


@pytest.mark.parametrize("fits", [
    [(3, [], [1, 2, 3]), (5, [], [4, 5])],
    [(3, [2], [1, 3]), (6, [5], [4, 6])],
    [(2, [2], [1]), (4, [], [3, 4])],
    [(2, [2], [1]), (4, [4], [3]), (5, [], [5])],
], ids=["no-skip", "saved-after-the-skip", "saved-at-the-skip", "resumed-twice"])
def test_olmo_plan_counts_a_run_resumed_in_its_own_file(tmp_path, fits):
    """One run in one records file, each fit given as its last step, the steps it skips on purpose and those it trains.
    No trainer names a step an earlier fit skipped, so only the count in the checkpoint says it, one saved in a skipped
    step too. After each fit, the updates before the session and in all are the optimizer calls the test counts."""
    path, trained, done = tmp_path / "plan.jsonl", [], 0
    plan = {**PLAN, "updates": sum(len(steps) for _, _, steps in fits)}
    for last, skipped, steps in fits:
        trainer = _skipping(tmp_path, last, skipped)
        seen = planned(trainer, path, plan, Cut())
        trainer.fit()
        assert seen.attempts == steps and not set(skipped) & set(seen.rows)
        trained += [(step, len(seen.rows[step])) for step in steps]
        records = _step_records(path)
        assert [(r["step"], r.get("microbatches")) for r in records] == trained
        assert [r["batch_plan"]["completed"] for r in records if "batch_plan" in r][-1] == done
        evidence = tensorquill.build_evidence(path)
        counts = evidence["batch_plan"]["updates"]
        assert (counts["before_session"], counts["attempted"]) == (done, done + len(steps))
        done += len(steps)
    assert found(evidence) == {}
    if skipped:  # nothing recorded tells the last fit's skipped step from one whose record was lost
        assert codes(evidence) == {("total_updates", "batch_plan_steps_missing")}


def test_olmo_plan_takes_a_stated_count_where_the_checkpoint_has_none(tmp_path):
    """The fit that skipped step 2 ran without TensorQuill's callback, and the trainer that resumes it does not name the
    step. OLMo-core's trainer state counts the step like a trained one, so `completed_updates=` has to say it, and wins
    over that counter."""
    first = _skipping(tmp_path, 2, [2])
    before = Witness(first)
    first.fit()
    trainer, path = _skipping(tmp_path, 4, []), tmp_path / "plan.jsonl"
    seen = planned(trainer, path, {**PLAN, "updates": 3}, Cut(), completed_updates=1)
    trainer.fit()
    assert (before.attempts, seen.attempts) == ([1], [3, 4])
    assert [(r["step"], r.get("microbatches")) for r in _step_records(path)] == [(3, 3), (4, 3)]
    evidence = tensorquill.build_evidence(path)
    counts = evidence["batch_plan"]["updates"]
    assert (counts["before_session"], counts["attempted"]) == (1, 3)
    assert found(evidence) == {}


@pytest.mark.parametrize("past, now, saved, updates", [
    ([2], [], None, 3),
    ([2], [], None, 4),
    ([], [2], None, 4),
    ([], [], "2", 4),
    ([], [], True, 4),
    ([], [], -1, 4),
], ids=["past-skip", "past-skip-one-more", "later-skip", "text", "bool", "negative"])
def test_olmo_plan_leaves_the_total_unknown_when_nothing_counted_the_attempts(tmp_path, past, now, saved, updates):
    """OLMo-core saves its counter, which a step skipped on purpose moves too, but not the schedule that skipped it. With
    no `completed_updates=` and no count from TensorQuill in the checkpoint, or a value there that is no count (`saved`),
    neither that counter nor the resuming trainer's own schedule (`now`) says how many updates were attempted: the plan's
    total is neither met nor exceeded. Each update's split and rows are still judged. The checkpoint this fit saves does
    not make the count known to the next one."""
    first = _skipping(tmp_path, 2, past)
    if saved is None:
        before = Witness(first)
    else:
        before = planned(first, tmp_path / "to-step-2.jsonl", {"updates": 2})
        callback = first.callbacks["tensorquill"]
        state = callback.state_dict
        callback.state_dict = lambda: {**state(), "completed_updates": saved}
    first.fit()
    assert before.attempts == ([1] if past else [1, 2])
    for last, steps in ((4, [3, 4]), (5, [5])):
        trainer, path = _skipping(tmp_path, last, now), tmp_path / f"to-step-{last}.jsonl"
        seen = planned(trainer, path, {**PLAN, "updates": updates}, Cut())
        trainer.fit()
        assert seen.attempts == steps
        assert [(r["step"], r.get("microbatches")) for r in _step_records(path)] == [(step, 3) for step in steps]
        evidence = tensorquill.build_evidence(path)
        assert [states(evidence)[category] for category in ("grouping", "units")] == ["matched", "matched"]
        _total_is_unknown(evidence)


def _saves(trainer):
    """The state TensorQuill's callback gives to each checkpoint the trainer saves, as it was given."""
    callback, saved = trainer.callbacks["tensorquill"], []
    state_dict = callback.state_dict

    def taken():
        state = state_dict()
        saved.append(dict(state))
        return state

    callback.state_dict = taken
    return saved


def _only_the_total_is_unknown(path, trained, passed=None):
    """The newest plan says that the count before it is not known, and each of the `trained` updates under a plan is still
    counted and judged. Where the records alone hold more updates than the plan, `passed` is the one fault found: the
    number of updates before the session and in all is not given there either."""
    evidence = tensorquill.build_evidence(path)
    if passed:
        assert found(evidence) == passed and states(evidence)["total_updates"] == "mismatch"
        counts = evidence["batch_plan"]["updates"]
        assert (counts["before_session"], counts["attempted"]) == (None, None)
        assert evidence["run_state"]["state"] == "unhealthy"
    else:
        _total_is_unknown(evidence)
    assert [states(evidence)[category] for category in ("grouping", "units")] == ["matched", "matched"]
    block = evidence["batch_plan"]
    assert (block["updates"]["recorded"], block["observed"]["microbatches"], block["observed"]["rows"]) == (
        trained, 3 * trained, 5 * trained)
    note = [r["batch_plan"] for r in _step_records(path) if "batch_plan" in r][-1]
    assert note["completed"] == 0 and note.get("completed_known") is False


@pytest.mark.parametrize("earlier, start_step, updates", [
    ("no-callback", 0, 2),
    ("no-callback", 1, 5),
    ("no-plan", 0, 5),
    ("no-plan", 1, 2),
], ids=["no-callback-from-0", "no-callback-from-1", "no-plan-from-0", "no-plan-from-1"])
def test_olmo_plan_takes_no_count_from_a_first_step_numbered_0_or_1(tmp_path, earlier, start_step, updates):
    """Steps 1 to 3 are trained without TensorQuill's callback or without a plan, so their checkpoint holds no count. The
    trainer that resumes names step 2 in `steps_to_skip`, though it was trained, and `start_step=` gives its first record
    the number of a run that starts there. Neither is a count: a plan of the two updates recorded is not said to be met,
    nor one of all five to be short. The records keep the numbers given, and the next checkpoint holds no count."""
    first, path = _skipping(tmp_path, 3, []), tmp_path / "plan.jsonl"
    before = Witness(first) if earlier == "no-callback" else planned(first, tmp_path / "first.jsonl", None)
    first.fit()
    trainer = _skipping(tmp_path, 5, [2])
    seen = planned(trainer, path, {**PLAN, "updates": updates}, Cut(), start_step=start_step)
    saved = _saves(trainer)
    trainer.fit()
    assert (before.attempts, seen.attempts) == ([1, 2, 3], [4, 5])
    assert [(r["step"], r.get("microbatches")) for r in _step_records(path)] == [(start_step, 3), (start_step + 1, 3)]
    assert saved[-1] == {"version": 1, "run_id": "twins", "next_step": start_step + 2}
    _only_the_total_is_unknown(path, 2)


@pytest.mark.parametrize("updates, passed", [(5, {("total_updates", 6): (5, 6)}), (6, None), (7, None)],
                         ids=["five", "six", "seven"])
def test_olmo_plan_takes_no_count_from_earlier_records_without_a_plan(tmp_path, updates, passed):
    """One run in one records file, each fit from the checkpoint of the one before: steps 1 to 3 without a plan, then 4 and
    5 with one, then 6. The numbers go on without a gap, but nothing says that steps 1 to 3 were every update attempted,
    so a plan of no fewer updates than are recorded is neither met nor short, in the first planned fit or in the next.
    Each record is an update attempted, though: six of them are too many for a plan of five. The fit without a plan
    saves the state it always did, and the planned ones save no more than that."""
    path, plan, steps = tmp_path / "plan.jsonl", {**PLAN, "updates": updates}, []
    for given, skipped, attempts in ((None, [], [1, 2, 3]), (plan, [2], [4, 5]), (plan, [2], [6])):
        trainer = _skipping(tmp_path, attempts[-1], skipped)
        seen = planned(trainer, path, given, Cut())
        saved = _saves(trainer)
        trainer.fit()
        assert seen.attempts == attempts
        steps += attempts
        records = _step_records(path)
        assert [(r["step"], r.get("microbatches")) for r in records] == [(step, 3) for step in steps]
        assert saved[-1] == {"version": 1, "run_id": "twins", "next_step": steps[-1] + 1}
        if given is None:
            assert not any("batch_plan" in r or "batch_units" in r for r in records)
        else:
            _only_the_total_is_unknown(path, len(steps) - 3, passed if len(steps) == 6 else None)


def test_olmo_plan_counts_on_from_a_number_stated_after_a_fit_without_a_plan(tmp_path):
    """The control of the two tests above: the same checkpoint and file, with `completed_updates=3` given. The plan of six
    is one short after step 5. It is met after step 6, by a fit told nothing: the checkpoint of step 5 holds the count."""
    path = tmp_path / "plan.jsonl"
    first = _skipping(tmp_path, 3, [])
    planned(first, path, None, Cut())
    first.fit()
    for last, options, before, faults in (
            (5, {"completed_updates": 3}, 3, {("total_updates", 5): (6, 5)}), (6, {}, 5, {})):
        trainer = _skipping(tmp_path, last, [2])
        planned(trainer, path, {**PLAN, "updates": 6}, Cut(), **options)
        saved = _saves(trainer)
        trainer.fit()
        records, evidence = _step_records(path), tensorquill.build_evidence(path)
        assert [r["step"] for r in records] == list(range(1, last + 1))
        counts = evidence["batch_plan"]["updates"]
        assert (counts["before_session"], counts["attempted"]) == (before, last)
        assert found(evidence) == faults
        assert saved[-1] == {"version": 1, "run_id": "twins", "next_step": last + 1, "completed_updates": last}
        note = [r["batch_plan"] for r in records if "batch_plan" in r][-1]
        assert note["completed"] == before and note.get("completed_known") is True
    assert set(states(evidence).values()) == {"matched"} and evidence["kind_checks"][KIND]["value"] == "checked"


def test_olmo_plan_counts_an_update_the_optimizer_skipped(tmp_path):
    """SkipStepAdamW is called at update 10 and leaves the weights as they were: an attempt like the others, with its
    split and rows."""
    trainer = _build(_configs(tmp_path, optim="skip_step_adamw", steps=12, weight_decay=0.0, rolling_interval_length=8))
    path, spy = tmp_path / "plan.jsonl", _SkipSpy(UPDATE_SPIKE_AT)
    seen = planned(trainer, path, {"microbatches": 2, "tail": "flush", "rows": 4, "updates": 12}, spy)
    trainer.fit()
    assert [step for step, skipped in spy.skipped.items() if skipped] == [UPDATE_SPIKE_AT]
    assert seen.attempts == list(range(1, 13)) and seen.rows == dict.fromkeys(range(13), [2, 2])
    evidence = tensorquill.build_evidence(path)
    counts = evidence["batch_plan"]["updates"]
    assert [counts[key] for key in ("attempted", "applied", "skipped", "unknown")] == [12, 11, 1, 0]
    assert found(evidence) == {} and set(states(evidence).values()) == {"matched"}


@pytest.mark.parametrize("loss_name", ["train/loss", None], ids=["loss", "no-loss"])
@pytest.mark.parametrize("fault, at, forwards, counts", [
    ("fails", 2, [2, 2], [3]),
    ("retried", 2, [2, 2, 2, 2, 1], [3, 3, 3]),
    ("given-up", 2, [2, 2], [3, None, 3]),
    ("bypassed", 2, [2, 2, 1], [3, None, 3]),
    ("bypassed", 1, [2, 2, 1], [None, 3, 3]),
    ("own-split", 2, [5], [None, None, None]),
    ("added-twice", 2, [2, 2, 1], [3, 3, 3]),
], ids=["fails", "retried", "given-up", "bypassed", "bypassed-first", "own-split", "added-twice"])
def test_olmo_plan_publishes_only_a_split_it_confirmed(tmp_path, fault, at, forwards, counts, loss_name):
    """A record has a split only when OLMo-core's own `train_batch` returned from it: a call that raised gives none, and
    one trained again gives the second call's alone. A step whose split was not seen, or that a train module splits
    its own way, is said to be unknown: never the count of another step or of the dry run, never zero, no mismatch.
    Its optimizer call is still an attempt."""
    trainer = _build(_five_rows(tmp_path, 3))
    if fault == "own-split":
        trainer.train_module.__class__ = WholeBatch
    later = [Bypass(at)] if fault == "bypassed" else [Fail(at, fault)] if fault in ("fails", "retried", "given-up") else []
    path = tmp_path / "plan.jsonl"
    seen = planned(trainer, path, {**PLAN, "updates": 3}, Cut(), *later, loss_name=loss_name)
    if fault == "added-twice":
        trainer.add_callback("again", trainer.callbacks["tensorquill"])
    if fault == "fails":
        with pytest.raises(Planted):
            trainer.fit()
    else:
        trainer.fit()
    assert seen.rows[at] == forwards
    records = _step_records(path)
    assert [r["step"] for r in records] == seen.attempts == list(range(1, len(counts) + 1))
    assert [r.get("microbatches") for r in records] == counts
    assert [r.get("training_loss", {}).get("contributions") for r in records] == (
        counts if loss_name else [None] * len(counts))

    evidence = tensorquill.build_evidence(path)
    assert found(evidence) == {}
    unknown = [step for step, count in enumerate(counts, 1) if count is None]
    assert [(gap["category"], gap["step"], gap["records"]) for gap in evidence.get("not_checked", ())
            if gap.get("category") in ("grouping", "units")] == [
        (category, unknown[0], len(unknown)) for category in ("grouping", "units") if unknown]
    judged = "unavailable" if unknown else "matched"
    assert states(evidence) == {"grouping": judged, "units": judged, "plan_inconsistent": "matched",
                                "total_updates": "unavailable" if fault == "fails" else "matched"}
    observed = evidence["batch_plan"]["observed"]
    assert (observed["microbatches"], observed["rows"]) == (
        (None, None) if unknown else (3 * len(counts), 5 * len(counts)))


def test_olmo_plan_records_match_the_plain_loop(tmp_path, olmo_twin_paths, counted=True):
    """A plain PyTorch loop that cuts and splits its batches as OLMo-core's scheduler and train module do, and tells the
    session so with public calls, writes the callback's records, field for field and in their order, from a fresh start
    and after a restore. The fresh start has a plan where `counted`, so that its checkpoint holds the count."""
    from copy import deepcopy

    from _integration_training import capture

    actual, plain = olmo_twin_paths
    configs = _five_rows(tmp_path, 3)
    trainer = _build(configs)
    model = deepcopy(trainer.train_module.model)
    metric = "optim/total grad norm"
    plan = {**PLAN, "updates": 3} if counted else None
    seen = planned(trainer, actual, plan, Cut(), metrics=[metric], record_folder=True)
    _fit_with_large_dry_run(trainer)

    loader = configs["data_loader"].build(configs["dataset"].build())
    loader.reshuffle(1)
    batches = iter(loader)
    optim = torch.optim.AdamW(model.parameters(), lr=LR)
    trained = {}

    def update(session, step):
        length = 4 * min(step, 4)
        trained[step] = []
        for tokens in next(batches)["input_ids"][:, :length].split(2):
            labels = torch.nn.functional.pad(tokens[:, 1:], (0, 1), value=-100)
            output = model(tokens, labels=labels, loss_reduction="sum", loss_div_factor=5 * (length - 1),
                           return_logits=False)
            output.loss.backward()
            session.record_training_loss(output.loss)
            session.record_batch_rows(rows=len(tokens))
            trained[step].append(len(tokens))
        session.record_grads()
        norm = torch.nn.utils.get_total_norm([p.grad for p in model.parameters()])
        torch.nn.utils.clip_grads_with_norm_(model.parameters(), 1e-3, norm)
        optim.step()
        optim.zero_grad()
        session.record_grad_norm(norm, whole=True)
        session.step(step=step, lr=[LR], microbatches=len(trained[step]))
        session.log({metric: norm}, step=step, whole=True)

    with tensorquill.init(model, auto_step=False, mirror_scalars=False, start_step=1, completed_updates=0,
                          batch_plan=plan, **capture(plain)) as session:
        for step in (1, 2, 3):
            update(session, step)
        session.checkpoint_files(tmp_path / "save" / "step3", event="save", after_step=3, record_folder=True)
    assert_same_records(actual, plain)

    again, plain = actual.with_name("again.jsonl"), plain.with_name("again.jsonl")
    restored = _build(_five_rows(tmp_path, 4))
    seen_again = planned(restored, again, {**PLAN, "updates": 4}, Cut(), metrics=[metric], record_folder=True)
    restored.fit()
    state = {"version": 1, "run_id": "twins", "next_step": 4}
    with tensorquill.init(model, auto_step=False, mirror_scalars=False, completed_updates=3 if counted else "unknown",
                          batch_plan={**PLAN, "updates": 4}, **capture(plain),
                          resume_state=tensorquill.RestoredProgress(state, trainer_next_step=4)) as session:
        session.checkpoint_files(tmp_path / "save" / "step3", event="load", after_step=3, record_folder=True)
        update(session, 4)
        session.checkpoint_files(tmp_path / "save" / "step4", event="save", after_step=4, record_folder=True)
    assert_same_records(again, plain)

    assert trained == dict.fromkeys((1, 2, 3, 4), [2, 2, 1])
    for path, witness, before, steps in ((actual, seen, 0, [1, 2, 3]), (again, seen_again, 3, [4])):
        assert witness.attempts == steps and [witness.rows[step] for step in steps] == [trained[step] for step in steps]
        if counted:
            evidence = tensorquill.build_evidence(path)
            assert evidence["batch_plan"]["updates"]["before_session"] == before
            assert found(evidence) == {} and set(states(evidence).values()) == {"matched"}
    if not counted:
        _only_the_total_is_unknown(again, 1)


def test_olmo_plan_records_match_the_plain_loop_that_says_the_count_is_unknown(tmp_path, olmo_twin_paths):
    """The same loops with no plan before the restore, so that the checkpoint holds no count. What the callback finds, the
    plain loop states with a public option: `completed_updates="unknown"`."""
    test_olmo_plan_records_match_the_plain_loop(tmp_path, olmo_twin_paths, counted=False)


if __name__ == "__main__":
    _run_olmo_twin(Path.cwd(), Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
