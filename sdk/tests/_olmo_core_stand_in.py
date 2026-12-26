"""A stand-in for OLMo-core 2.6.0's trainer at the end of a fit with an asynchronous save, for tests that run where
OLMo-core is not installed. Run as a script in its own interpreter (`python _olmo_core_stand_in.py MODE FOLDER`): it
puts a module named `olmo_core` in `sys.modules`, which no other test may see.

What is real: TensorQuill's OLMo-core callback, its session, and the executor and future of the save
(`concurrent.futures.ThreadPoolExecutor(max_workers=1)`, as torch's thread-based executor of `dist_cp.async_save` makes
it). What stands in, in the order OLMo-core 2.6.0 makes its calls: `Trainer.save_checkpoint_async` (its done callback
reports the save to every callback with `post_checkpoint_saved`), `Checkpointer.save_async` (its done callback, added
first, writes `.metadata.json`), `CheckpointerCallback` (a save at every `save_interval`-th update; `post_train`
waits for the last with `fut.result()` and makes no new save when the last update was saved), and the end of `fit`
(every callback's `post_train`, then every callback's `close()`; on an error, `on_error`, then `close()`). The save's
write starts only once `save_checkpoint_async` has returned to `CheckpointerCallback`, as one that takes longer than
the call does, so every done callback is added before it completes and the report runs on the executor's thread.
`post_train` returns once the save is complete and every done callback added before the trainer's own has run, as
rank 0's wait for `.metadata.json` does in OLMo-core, so the end of the fit is ordered after them. Nothing is ordered
by a sleep: a report is held by an event.

Modes:
  until-wait  the report of the save of the last update is held until TensorQuill's callback waits for it at close();
              where the callback has no such wait, until the fit has ended
  late        the report is held until the fit has ended, with the callback's bound set to 0.2 s
  late-two    as late, with the report of the save of update 4 held too, so two saves are outstanding at the bound
  after       a callback after TensorQuill's in OLMo-core's order holds its report of the save of the last update
              until the fit has ended, which ends only once the report has reached it; the bound is set to 0.2 s
  after-wait  as after, with the report held before TensorQuill's callback until it waits at close(), as until-wait
  fails       the write of the save of update 4 fails; the checkpointer raises at its next save, at update 8
  sync        synchronous saves only (reported on the training thread); counts the callback's waits
  sync-base   as sync, with the callback's watch of asynchronous saves and its wait taken off (what the callback did
              before it had them); with sync, the clock is fixed, so the two records files can be compared byte for
              byte
  no-future   save_checkpoint_async returns its path and no future
  raises      save_checkpoint_async raises

Prints one JSON line: the step records' steps and saves, what was said (recorded, but under `python -W error`, where
warnings are left as errors), what is left in the session's queue of hand-overs, how often the callback waited, and
what was raised on either thread."""
import contextlib
import json
import sys
import threading
import types
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODE, FOLDER = sys.argv[1], Path(sys.argv[2])
STEPS, EVERY, SAVE_INTERVAL = 8, 4, 4

if MODE in ("sync", "sync-base"):
    import time

    time.time = lambda: 1_000_000.0
    time.time_ns = lambda: 1_000_000_000_000_000


class Callback:
    priority = 0
    trainer = None

    def pre_train(self): pass
    def pre_epoch(self): pass
    def pre_step(self, batch): pass
    def pre_optim_step(self): pass
    def post_train_batch(self): pass
    def post_train(self): pass
    def post_checkpoint_saved(self, path): pass
    def post_checkpoint_loaded(self, path): pass
    def on_error(self, exc): pass
    def close(self): pass


class EvaluatorCallback(Callback):
    def perform_eval(self): pass


callbacks = types.ModuleType("olmo_core.train.callbacks")
callbacks.Callback, callbacks.EvaluatorCallback = Callback, EvaluatorCallback
sys.modules.update({"olmo_core": types.ModuleType("olmo_core"), "olmo_core.train": types.ModuleType("olmo_core.train"),
                    "olmo_core.train.callbacks": callbacks})

import torch  # noqa: E402

import tensorquill  # noqa: E402
from tensorquill.integrations import olmo_core as integration  # noqa: E402


class Checkpointer:
    """`save_async` returns the future of the write, with the done callback that writes `.metadata.json` added, as
    OLMo-core's does over torch's `async_save` (whose own done callback shuts its executor down)."""
    CHECKPOINT_DIR = "step{step}"

    def save_async(self, path, go):
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="AsyncCheckpointExecutor")

        def write():
            go.wait()
            if MODE == "fails" and path.name == f"step{SAVE_INTERVAL}":
                raise OSError("the write failed")
            path.mkdir(parents=True)

        future = executor.submit(write)
        future.add_done_callback(lambda _: executor.shutdown(wait=False))
        future.add_done_callback(lambda done: done.exception() or (path / ".metadata.json").write_text("{}"))
        return future


class TrainModule:
    def __init__(self, model, optim):
        self.model, self.optim = model, optim

    def train_batch(self, batch):
        self.model(batch).pow(2).mean().backward()

    def eval_batch(self, batch):
        return None


class Trainer:
    def __init__(self, model, optim):
        self.checkpointer, self.callbacks, self.global_step = Checkpointer(), {}, 0
        self.train_module = TrainModule(model, optim)
        self.release, self.reported, self.ended = threading.Event(), threading.Event(), threading.Event()
        self.raised, self.writing, self.before_report = [], {}, {}

    def get_metric(self, name):
        return None

    def _report(self, path):
        for callback in self.callbacks.values():
            callback.post_checkpoint_saved(path)

    def save_checkpoint(self):
        path = FOLDER / "ckpt" / f"step{self.global_step}"
        path.mkdir(parents=True)
        self._report(path)
        return path

    def save_checkpoint_async(self):
        if MODE == "raises":
            raise OSError("the save failed")
        step = self.global_step
        path = FOLDER / "ckpt" / f"step{step}"
        if MODE == "no-future":
            path.mkdir(parents=True)
            self._report(path)
            return path
        go, before = threading.Event(), threading.Event()
        future = self.checkpointer.save_async(path, go)
        future.add_done_callback(lambda _: before.set())
        self.writing[step], self.before_report[step] = go, before

        def callback(done):
            try:
                done.result()
                if (step == STEPS and MODE in ("until-wait", "late", "after-wait")) or MODE == "late-two":
                    self.release.wait()
                self._report(path)
            except BaseException as error:  # noqa: BLE001
                self.raised.append(repr(error))
            finally:
                if step == STEPS or MODE == "fails":
                    self.reported.set()

        future.add_done_callback(callback)
        return path, future


class Slow(Callback):
    """After TensorQuill's callback in OLMo-core's order (a notifier's network call, an upload): its report of the save
    of the last update takes until the fit has ended; in after mode its `post_train` waits until that report has
    reached it."""
    priority = -20

    def __init__(self, trainer):
        self.trainer, self.reached = trainer, threading.Event()

    def post_checkpoint_saved(self, path):
        if path.name == f"step{STEPS}":
            self.reached.set()
            self.trainer.ended.wait()

    def post_train(self):
        if MODE == "after":
            self.reached.wait()


class CheckpointerCallback(Callback):
    priority = 1

    def __init__(self, trainer, save_async):
        self.trainer, self.save_async, self._future, self._latest = trainer, save_async, None, 0

    def post_train_batch(self):
        if self.trainer.global_step % SAVE_INTERVAL:
            return
        if self._future is not None:
            self._future.result()
        if self.save_async:
            given = self.trainer.save_checkpoint_async()
            self._future = given[1] if isinstance(given, tuple) else None
            if self._future is not None:
                self.trainer.writing[self.trainer.global_step].set()
        else:
            self.trainer.save_checkpoint()
        self._latest = self.trainer.global_step

    def post_train(self):
        if self.trainer.global_step > self._latest:
            self.trainer.save_checkpoint()
        if self._future is not None:
            self._future.result()
            self.trainer.before_report[self._latest].wait()
            self._future = None


def main():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = Trainer(model, optim)
    ours = integration.TensorQuillCallback(
        run_id="stand-in", sink=tensorquill.JsonlSink(str(FOLDER / "stand-in.rank0.jsonl")), every=EVERY,
        heartbeat_seconds=None, quiet=True, system=False, metrics=False, loss_name=None,
        record_folder=MODE not in ("sync", "sync-base"))
    ours.trainer = trainer
    callbacks = {"checkpointer": CheckpointerCallback(trainer, MODE not in ("sync", "sync-base")), "tensorquill": ours}
    if MODE in ("after", "after-wait"):
        callbacks["slow"] = Slow(trainer)
    trainer.callbacks = dict(sorted(callbacks.items(), key=lambda item: -item[1].priority))  # as OLMo-core orders them
    waits = []
    wait = getattr(ours, "_await_reports", None)
    if MODE == "sync-base":
        if hasattr(ours, "_watch_async_saves"):
            ours._watch_async_saves = lambda: None
        if wait is not None:
            ours._await_reports = lambda *args: None
    elif wait is not None:
        def waiting(*args):
            waits.append(len(args))
            if MODE in ("until-wait", "after-wait"):
                trainer.release.set()
            return wait(*args)

        ours._await_reports = waiting
    if MODE in ("late", "late-two", "after") and hasattr(integration, "_REPORT_SECONDS"):
        integration._REPORT_SECONDS = 0.2
    raised_here, recording = [], "error" not in sys.warnoptions  # under -W error, warnings stay errors
    with warnings.catch_warnings(record=True) if recording else contextlib.nullcontext([]) as seen:
        if recording:
            warnings.simplefilter("always")
        for callback in trainer.callbacks.values():
            callback.pre_train()
        for callback in trainer.callbacks.values():
            callback.pre_epoch()
        try:
            for step in range(1, STEPS + 1):
                trainer.global_step = step
                batch = torch.randn(2, 4)
                for callback in trainer.callbacks.values():
                    callback.pre_step(batch)
                trainer.train_module.train_batch(batch)
                for callback in trainer.callbacks.values():
                    callback.pre_optim_step()
                optim.step()
                optim.zero_grad()
                for callback in trainer.callbacks.values():
                    callback.post_train_batch()
            for callback in trainer.callbacks.values():
                callback.post_train()
            for callback in trainer.callbacks.values():
                callback.close()
        except BaseException as error:  # noqa: BLE001  OLMo-core's error path: on_error, then close() ungracefully
            raised_here.append(repr(error))
            for callback in trainer.callbacks.values():
                callback.on_error(error)
            for callback in trainer.callbacks.values():
                callback.close()
        trainer.release.set()
        trainer.ended.set()
        if MODE in ("until-wait", "late", "late-two", "after", "after-wait", "fails"):
            trainer.reported.wait()
        for thread in threading.enumerate() if MODE == "late-two" else ():
            if thread.name.startswith("AsyncCheckpointExecutor"):
                thread.join(60)
    rows = [json.loads(line) for line in (FOLDER / "stand-in.rank0.jsonl").read_text().splitlines()]
    steps = [r for r in rows if "step" in r and r.get("seq") is None]
    print(json.dumps({
        "steps": [r["step"] for r in steps],
        "saves": [(r["step"], save["after_step"]) for r in steps for save in
                  [r.get("checkpoint", {}).get("save"), *r.get("checkpoint", {}).get("more_saves", [])] if save],
        "said": [str(w.message) for w in seen if "TensorQuill" in str(w.message)],
        "queued": len(ours.session._handed_checkpoints) if ours.session is not None else None,
        "waits": waits, "reports": len(getattr(ours, "_reports", [])),
        "raised": raised_here + trainer.raised,
    }))


main()
