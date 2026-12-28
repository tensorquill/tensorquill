"""An error's text that a record keeps cut, made once a session at `init`, off the training step's path: cleaned
before its cut.

The places: the frozen-parameter check turned off at `init` (planning, registering its load hooks); a rank that could
not compare its probe options at `init`; whether this PyTorch's FSDP2 lets the probe hold a model's units, asked at
`init`. Each text is cleaned whole by the shared cleaner (`manifest.sanitize_text`) and then cut as before, so a private
path or a credential that the old cut would have split is not kept in part, and a clean text reads as it did, byte for
byte: the base's cuts are restated here and compared. An error raised in a hook or on the step's path keeps its type's
name alone (`test_an_error_raised_while_training_keeps_its_type_alone.py`).
"""

import json
import warnings
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import tensorquill as tq
from test_reader_evidence import _PLANTED

# A private path far longer than any cut: no bound is set before the cleaner, which reads it whole and replaces it.
_ACROSS = "cannot open /gpfs/alice-private/" + "x" * 5000 + "/home/shard.bin " + "word " * 10
_TEXTS = {**_PLANTED, "across": (_ACROSS, "<redacted:private_path>")}


def _base_short(error):
    text = " ".join(f"{type(error).__name__}: {error}".split()).replace("; ", ", ")
    return text if len(text) <= 200 else text[:199] + "…"


def _base_short_error(error):
    text = " ".join(f"{type(error).__name__}: {error}".split())
    return text if len(text) <= 200 else text[:199] + "…"


_KEPT = {
    "short": "the shard;  is\non another host, see data/train.jsonl",
    "long": "cannot open data/train.jsonl " + "word " * 60,
}


def _raises(text):
    def raising(*args, **kwargs):
        raise ValueError(text)

    return raising


def _holds(kept, said, planted):
    """`kept` is the planted text's replacement in its sentence (`said`)."""
    assert kept == said(_TEXTS[planted][1])


@pytest.fixture
def group_of_one(tmp_path):
    dist = torch.distributed
    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed and no process group")
    from datetime import timedelta

    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store1"), 1), rank=0, world_size=1,
                            timeout=timedelta(seconds=15))
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def _frozen_off(where, text, monkeypatch, sink):
    from tensorquill import capture_frozen

    monkeypatch.setattr(capture_frozen.FrozenWatch, {"planning": "_plan", "hooks": "hook_modules"}[where],
                        _raises(text))
    model = nn.Linear(2, 1)
    model.bias.requires_grad_(False)
    with tq.init(model, run_id="said", sink=sink, every=1, weights=1, auto_step=False, heartbeat_seconds=None,
                 frozen_check=True) as session:
        session.step()
    [kept] = [row["frozen_weights"]["unavailable"] for row in sink.records if "frozen_weights" in row]
    return kept


def _probe_options_off(text, monkeypatch, sink):
    from tensorquill import capture

    model = nn.Linear(2, 1)
    with tq.init(model, run_id="said", sink=sink, every=1, auto_step=False, heartbeat_seconds=None,
                 probe=torch.ones(1, 2), probe_every=1) as session:
        monkeypatch.setattr(capture._probe_ranks, "compare", _raises(text))
        session._compare_probe_options(model, SimpleNamespace(scaler=None, resumed=False), auto_step=False,
                                       ends_step=None, start_step=0)
        session.step()
    [kept] = [row["probe"]["not_run"] for row in sink.records if "probe" in row]
    return kept


_AT_INIT = {
    "frozen-planning": (lambda text, mp, sink: _frozen_off("planning", text, mp, sink),
                        lambda said: f"planning it raised {said}",
                        lambda text: f"ValueError: {text[:200]}"),
    "frozen-hooks": (lambda text, mp, sink: _frozen_off("hooks", text, mp, sink),
                     lambda said: f"registering its load_state_dict hooks raised {said}",
                     lambda text: f"ValueError: {text[:200]}"),
    "probe-options": (_probe_options_off,
                      lambda said: f"this rank could not compare its probe options ({said})",
                      lambda text: _base_short(ValueError(text))),
}


@pytest.mark.parametrize("planted", sorted(_TEXTS))
@pytest.mark.parametrize("where", sorted(_AT_INIT))
def test_an_error_made_once_a_session_is_cleaned_before_its_cut(monkeypatch, where, planted):
    make, said, _ = _AT_INIT[where]
    sink = tq.MemorySink()
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        kept = make(_TEXTS[planted][0], monkeypatch, sink)
    _holds(kept, said, planted)
    built = tq.build_evidence(sink.records)
    for blob in (json.dumps(sink.records), json.dumps(built), " ".join(str(w.message) for w in shown)):
        assert "alice-private" not in blob and "planted-value" not in blob, blob


@pytest.mark.parametrize("kept", sorted(_KEPT))
@pytest.mark.parametrize("where", sorted(_AT_INIT))
def test_an_error_made_once_a_session_the_cleaner_keeps_reads_as_before(monkeypatch, where, kept):
    make, said, base = _AT_INIT[where]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert make(_KEPT[kept], monkeypatch, tq.MemorySink()) == said(base(_KEPT[kept]))


def _observed(group, plant, sink):
    """Two steps of a model observed and probed for the replica comparison on each, across a group of one rank, with
    `plant()` called after `init`, so the manifest's own reads at `init` are left as they are."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    session = tq.init(model, run_id="said", sink=sink, every=1, replica_group=group, replica_every=1,
                      probe=torch.ones(3, 4), probe_every=1, replica_probe=True, heartbeat_seconds=None,
                      stack_seconds=None)
    try:
        plant()
        for _ in range(2):
            model(torch.ones(6, 4)).pow(2).mean().backward()
            optimizer.step()
            optimizer.zero_grad()
    finally:
        session.close()


def _fsdp2_why(text, monkeypatch):
    """Whether this PyTorch's FSDP2 lets the probe hold the units, asked at `init`, when reading them raises `text`."""
    from tensorquill import probe

    monkeypatch.setattr(probe, "_training_states", _raises(text))
    return probe.held_gathered_why(nn.Sequential(nn.Linear(2, 2)))


@pytest.mark.parametrize("planted", sorted(_TEXTS))
def test_an_error_of_the_probes_fsdp2_units_at_init_is_cleaned_before_its_cut(monkeypatch, planted):
    _holds(_fsdp2_why(_TEXTS[planted][0], monkeypatch), lambda said: f"reading its FSDP2 units raised {said}", planted)


@pytest.mark.parametrize("kept", sorted(_KEPT))
def test_an_error_of_the_probes_fsdp2_units_at_init_the_cleaner_keeps_reads_as_before(monkeypatch, kept):
    said = _base_short_error(ValueError(_KEPT[kept]))
    assert _fsdp2_why(_KEPT[kept], monkeypatch) == f"reading its FSDP2 units raised {said}"


@pytest.mark.parametrize("where", sorted(_AT_INIT))
def test_an_unprintable_setup_error_disables_only_the_failed_check(monkeypatch, where):
    class Unprintable:
        def __str__(self):
            raise TypeError("no text")

    make, said, _ = _AT_INIT[where]
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert make(Unprintable(), monkeypatch, sink) == said("ValueError")
    assert [row["step"] for row in sink.records] == [0]


def test_a_pinned_backend_error_without_text_keeps_the_blocking_copy(monkeypatch):
    from tensorquill import capture

    class BackendError(RuntimeError):
        def __str__(self):
            raise TypeError("no text")

    def fail(device):
        raise BackendError

    monkeypatch.setattr(capture, "_pinned_backend", fail)
    sink = tq.MemorySink()
    with pytest.warns(RuntimeWarning, match="BackendError") as shown:
        with tq.init(nn.Linear(2, 1), sink=sink, auto_step=False, pinned_flush=True) as session:
            session.step()
    assert len(shown) == 1 and not session.pinned_flush
    assert [row["step"] for row in sink.records] == [0]


def test_a_pinned_backend_error_keeps_its_formatted_message(monkeypatch):
    from tensorquill import capture

    class BackendError(RuntimeError):
        def __format__(self, spec):
            return "formatted detail"

    def fail(device):
        raise BackendError("unformatted")

    monkeypatch.setattr(capture, "_pinned_backend", fail)
    with pytest.warns(RuntimeWarning, match="formatted detail"):
        with tq.init(nn.Linear(2, 1), sink=tq.MemorySink(), pinned_flush=True):
            pass
