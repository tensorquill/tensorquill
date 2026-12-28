"""An interrupted handoff keeps scalar reports that arrived while the writer block was prepared."""

import threading

import pytest
import torch

import tensorquill as tq
from tensorquill import capture
from test_pinned_flush import FakeCopies


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("prefix,training", [(False, True), (True, False), (True, True)])
def test_an_interrupted_offer_restores_the_prefix_before_concurrent_scalar_reports(
    monkeypatch, pinned, prefix, training,
):
    monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies())
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, layers=(), grads=False,
                 weights=False, pinned_flush=pinned, heartbeat_seconds=None, stack_seconds=None) as run:
        if training:
            run.step()
        if prefix:
            run.log({"score": 0}, step=9)
        for value in (1, 2):
            def interrupted(item, timeout):
                thread = threading.Thread(target=lambda: run.log({"score": value}, step=9))
                thread.start()
                thread.join(10)
                assert not thread.is_alive()
                raise KeyboardInterrupt

            with monkeypatch.context() as patch:
                patch.setattr(run._queue, "offer", interrupted)
                with pytest.raises(KeyboardInterrupt):
                    run.flush()
        run.flush()
        run.flush()
    assert run.writer_error is None
    assert [r["step"] for r in sink.records if "seq" not in r] == ([0] if training else [])
    assert [(r["seq"], r["scalars"]["score"]) for r in sink.records if "seq" in r] == list(
        enumerate([0, 1, 2] if prefix else [1, 2])
    )
