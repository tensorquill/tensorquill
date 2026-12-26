"""An error's text that a record keeps cut, made outside every hook: cleaned before its cut.

The places: the frozen-parameter check turned off at `init` (planning, registering its load hooks) or at the step end
whose check raised; a rank that could not compare its probe options at `init`; the observation's device name, read
once; the numerical settings an observation reads; a parameter an observation or its signature could not read; the
replica probe's input signature and its result; the probe's FSDP2 units (whether they can be held, gathering,
holding, sharding again). Each text is cleaned whole (`probe._bounded_clean`, which first cuts a text longer than
4096 characters back to a space) and then cut as before, so a private path or a credential that the old cut would have
split is not kept in part, and a clean text under the bound reads as it did, byte for byte: the base's cuts are
restated here and compared. The reshard error of a sharded unit is held on FSDP2 in a process of one rank, beside its
neighbours (`test_probe_on_a_model_sharded_on_one_rank.py`); the other FSDP2 texts by asking their functions, as no
test reaches them on the CPU in one process.
"""

import json
import warnings
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import tensorquill as tq
from tensorquill import manifest
from test_reader_evidence import _PLANTED

# A private path that runs across the bound: cut back to a space before it, so none of it is kept.
_ACROSS = "cannot open /gpfs/alice-private/" + "x" * 5000 + "/home/shard.bin " + "word " * 10
_TEXTS = {**_PLANTED, "across": (_ACROSS, None)}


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
    """`kept` is the planted text's replacement in its sentence (`said`), or, for the path across the bound, holds
    none of it."""
    text, replacement = _TEXTS[planted]
    if replacement is None:
        assert "alice-private" not in str(kept) and "cannot open …" in str(kept), kept
    else:
        assert kept == said(replacement)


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

    if where == "check":
        monkeypatch.setattr(capture_frozen.FrozenWatch, "_check", _raises(text))
    else:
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
    "frozen-check": (lambda text, mp, sink: _frozen_off("check", text, mp, sink),
                     lambda said: f"the check raised {said}",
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


def _plant(module, name):
    def plant(text, monkeypatch):
        import importlib

        monkeypatch.setattr(importlib.import_module(module), name, _raises(text))

    return plant


_DET = "torch.are_deterministic_algorithms_enabled()"
_OBSERVED = {
    "device-name": (_plant("platform", "machine"), "replica", lambda row: row["replica"]["settings"]["device_name"],
                    lambda said: {"not_read": f"reading it raised ValueError: {said}"},
                    lambda text: _base_short(ValueError(text))),
    "setting": (_plant("tensorquill.manifest", "_setting_value"), "replica",
                lambda row: row["replica"]["settings"][_DET],
                lambda said: {"not_read": said},
                lambda text: manifest._cut(f"reading it raised ValueError: {text}", manifest._ERROR_TEXT_MAX)),
    "settings": (_plant("tensorquill.manifest", "_read_numerical_settings"), "replica",
                 lambda row: row["replica"]["settings"],
                 lambda said: {"not_read": {"not_read": said}},
                 lambda text: manifest._cut(f"reading them raised ValueError: {text}", manifest._ERROR_TEXT_MAX)),
    "unread-fingerprint": (_plant("tensorquill.distributed", "_rows"), "replica",
                           lambda row: row["replica"]["unread"]["0.weight"],
                           lambda said: f"reading it raised {said}",
                           lambda text: _base_short_error(ValueError(text))),
    "unread-signature": (_plant("tensorquill.distributed", "fold64_sum"), "replica",
                         lambda row: row["replica"]["unread"]["0.weight"],
                         lambda said: f"reading it raised {said}",
                         lambda text: _base_short_error(ValueError(text))),
    "probe-input": (_plant("tensorquill.probe", "_tensor_signature"), "replica_probe",
                    lambda row: row["replica_probe"]["input"],
                    lambda said: {"not_read": f"reading it raised {said}"},
                    lambda text: _base_short_error(ValueError(text))),
    "replica-probe": (_plant("tensorquill.probe", "_replica_probe_result"), "probe",
                      lambda row: row["probe"]["replica_probe_error"],
                      lambda said: said,
                      lambda text: _base_short_error(ValueError(text))),
}


def _kept_observed(where, text, group, monkeypatch, sink):
    plant, key, read, _, _ = _OBSERVED[where]
    _observed(group, lambda: plant(text, monkeypatch), sink)
    kept = [read(row) for row in sink.records if key in row]
    assert kept and all(value == kept[0] for value in kept), kept
    return kept[0]


@pytest.mark.parametrize("planted", sorted(_TEXTS))
@pytest.mark.parametrize("where", sorted(_OBSERVED))
def test_an_error_made_at_an_observation_or_the_probes_start_is_cleaned_before_its_cut(group_of_one, monkeypatch,
                                                                                         where, planted):
    sink = tq.MemorySink()
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        kept = _kept_observed(where, _TEXTS[planted][0], group_of_one, monkeypatch, sink)
    _holds(kept, _OBSERVED[where][3], planted)
    built = tq.build_evidence(sink.records)
    for blob in (json.dumps(sink.records), json.dumps(built), " ".join(str(w.message) for w in shown)):
        assert "alice-private" not in blob and "planted-value" not in blob, blob


@pytest.mark.parametrize("kept", sorted(_KEPT))
@pytest.mark.parametrize("where", sorted(_OBSERVED))
def test_an_error_made_at_an_observation_or_the_probes_start_the_cleaner_keeps_reads_as_before(
        group_of_one, monkeypatch, where, kept):
    _, _, _, said, base = _OBSERVED[where]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = _kept_observed(where, _KEPT[kept], group_of_one, monkeypatch, tq.MemorySink())
    assert found == said(base(_KEPT[kept]))


def _fsdp2_why(where, text, monkeypatch):
    """What the probe's FSDP2 code says when `where` raises `text`, asked of its function directly."""
    from tensorquill import probe

    model = nn.Sequential(nn.Linear(2, 2))
    if where == "hold-problem":
        monkeypatch.setattr(probe, "_training_states", _raises(text))
        return probe.held_gathered_why(model)
    if where == "units":
        monkeypatch.setattr(probe, "fsdp_units", _raises(text))
    elif where == "unshard":
        model[0].unshard = _raises(text)
        monkeypatch.setattr(probe, "fsdp_units", lambda model: [model[0]])
    else:
        monkeypatch.setattr(probe, "fsdp_units", lambda model: [])
        monkeypatch.setattr(probe, "_hold", _raises(text))
    with probe._units_held_gathered(model) as why:
        return why


_FSDP2 = {
    "hold-problem": lambda said: f"reading its FSDP2 units raised {said}",
    "units": lambda said: f"gathering the FSDP2 unit (the model's units) raised {said}",
    "unshard": lambda said: f"gathering the FSDP2 unit 0 raised {said}",
    "hold": lambda said: f"holding the gathered FSDP2 units raised {said}",
}


@pytest.mark.parametrize("planted", sorted(_TEXTS))
@pytest.mark.parametrize("where", sorted(_FSDP2))
def test_an_error_of_the_probes_fsdp2_units_is_cleaned_before_its_cut(monkeypatch, where, planted):
    _holds(_fsdp2_why(where, _TEXTS[planted][0], monkeypatch), _FSDP2[where], planted)


@pytest.mark.parametrize("kept", sorted(_KEPT))
@pytest.mark.parametrize("where", sorted(_FSDP2))
def test_an_error_of_the_probes_fsdp2_units_the_cleaner_keeps_reads_as_before(monkeypatch, where, kept):
    said = _base_short_error(ValueError(_KEPT[kept]))
    assert _fsdp2_why(where, _KEPT[kept], monkeypatch) == _FSDP2[where](said)


@pytest.fixture
def handed(monkeypatch):
    """The length of every text handed to the shared cleaner through `probe._bounded_clean`."""
    from tensorquill import probe

    lengths: list[int] = []
    real = probe.sanitize_text

    def counted(text):
        lengths.append(len(text))
        return real(text)

    monkeypatch.setattr(probe, "sanitize_text", counted)
    return lengths


_MILLION = "cannot open data/train.jsonl " + "word " * 200_000


@pytest.mark.parametrize("where", sorted(_AT_INIT) + sorted(_OBSERVED) + sorted(_FSDP2))
def test_the_cleaner_is_handed_at_most_4098_characters_of_a_long_error(request, monkeypatch, handed, where):
    """A text of a million characters is cut back to its last space at or before the 4096th before it is cleaned
    (with " …", 4098 at most), and what is kept reads as the base's cut of it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if where in _AT_INIT:
            make, said, base = _AT_INIT[where]
            kept = make(_MILLION, monkeypatch, tq.MemorySink())
        elif where in _OBSERVED:
            group = request.getfixturevalue("group_of_one")
            _, _, _, said, base = _OBSERVED[where]
            kept = _kept_observed(where, _MILLION, group, monkeypatch, tq.MemorySink())
        else:
            said, base = _FSDP2[where], lambda text: _base_short_error(ValueError(text))
            kept = _fsdp2_why(where, _MILLION, monkeypatch)
    assert kept == said(base(_MILLION))
    assert handed and 4000 < max(handed) <= 4098, sorted(set(handed))[-3:]


def _observer_probe(monkeypatch, name, how):
    """The probe record of one probe with a binding attention observer (a subclass of the shipped FlashAttention
    reader, renamed by the script) that sees no call, refuses its call, or reads a call whose numbers the writer then
    cannot read."""
    from tensorquill import probe as probe_module
    from tensorquill.readers.flash_attn import FlashAttentionReader
    from test_attention_reader import Toy
    from test_flash_attention_reader import _dense, _package

    mod = _package(monkeypatch)
    mod.flash_attn_func = _dense
    mod.flash_attn_varlen_func = lambda *args: args[0]
    q = torch.randn(2, 4, 3, 8)
    calls = {"none": lambda: None, "refused": lambda: mod.flash_attn_varlen_func(q),
             "unread": lambda: mod.flash_attn_func(q, q, q)}[how]
    if how == "unread":
        monkeypatch.setattr(probe_module, "_materialize", _raises("the numbers are gone"))
    renamed = type("Renamed", (FlashAttentionReader,), {"name": name})
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tq.init(Toy(), sink=sink, auto_step=False, probe=lambda model: calls(), probe_every=1,
                     attention_readers=[renamed()], heartbeat_seconds=None) as session:
            session.step()
    return sink, [row["probe"] for row in sink.records if "probe" in row][0]["attention_not_read"]


_OBSERVER_SAID = {
    "none": lambda name: {name: f"{name}: no call seen through a supported function"},
    "refused": lambda name: {"attention": f"{name} flash_attn_varlen_func: "
                                          "ValueError: document boundaries require reading cumulative lengths"},
    "unread": lambda name: {"attention": f"{name} flash_attn_func: ValueError: the numbers are gone"},
}


@pytest.mark.parametrize("how", sorted(_OBSERVER_SAID))
@pytest.mark.parametrize("planted", ["path", "credential", "plain"])
def test_a_renamed_attention_observers_name_is_cleaned_where_its_label_is_made(monkeypatch, planted, how):
    """A shipped observer's name is clean; a script's subclass can rename it. The name is cleaned where each label
    of `attention_not_read` is made, in the probe pass; an ordinary name reads as it did."""
    name, shown = {"path": ("flash /Users/alice-private/reader", "<redacted:private_path>"),
                   "credential": ("flash api_key=planted-value-123", "<redacted:credential>"),
                   "plain": ("flash_renamed", "flash_renamed")}[planted]
    sink, said = _observer_probe(monkeypatch, name, how)
    assert said == _OBSERVER_SAID[how](shown)
    for blob in (json.dumps(sink.records), json.dumps(tq.build_evidence(sink.records))):
        assert "alice-private" not in blob and "planted-value" not in blob, blob


# A URL whose credential a space splits is judged by what follows it (`manifest._urls_in_text`): a cut at that space
# must not keep its first half, also where the cleaner shortens what is before it so that half lands inside the cut.
_URL_HEAD = "https://" + "u" * 3960 + ":pw@example.com/x "
_URL_SPLITS = {"port": ("https://alice:4321 @example.com/x", "4321"), "user": ("https://alice :4321@example.com/x", "alice"),
               "colon": ("https://alice :4321", "alice"),
               "amp": ("https://alice:4321 &host=example.com", "4321"),
               "query": ("https://alice:4321 ?query=example-value", "4321"),
               "fragment": ("https://alice:4321 #fragment-of-page", "4321"),
               "semicolon": ("https://alice:4321 ;param=example-value", "4321")}


@pytest.mark.parametrize("split", sorted(_URL_SPLITS))
def test_a_url_split_by_a_space_at_the_bound_keeps_none_of_it(split):
    from tensorquill import capture_frozen, capture_stats, probe

    text, secret = _URL_SPLITS[split]
    for pad in range(30, 130):
        error = ValueError(_URL_HEAD + "w" * pad + " " + text + " tail" * 20)
        for kept in (probe._bounded_clean(str(error)), probe._short_error_cleaned(error),
                     capture_stats._short_cleaned(error), capture_frozen._said(error),
                     manifest._cut(probe._bounded_clean(f"reading it raised ValueError: {error}"),
                                   manifest._ERROR_TEXT_MAX)):
            assert secret not in kept, (pad, kept)


@pytest.mark.parametrize("split", sorted(_URL_SPLITS))
def test_a_url_split_at_the_bound_is_kept_by_no_record(monkeypatch, split):
    text, secret = _URL_SPLITS[split]
    for pad in (65, 80):
        sink = tq.MemorySink()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _frozen_off("planning", _URL_HEAD + "w" * pad + " " + text + " tail" * 20, monkeypatch, sink)
        assert secret not in json.dumps(sink.records) + json.dumps(tq.build_evidence(sink.records)), pad


def test_the_mark_the_bound_hands_the_cleaner_is_never_kept():
    from tensorquill import probe

    assert probe._bounded_clean("a few words then " + "x" * 5000 + " me@example.com") == "a few words then …"


@pytest.mark.parametrize("where", ["unread-fingerprint", "unread-signature"])
def test_one_error_text_of_every_parameter_is_cleaned_once_for_each_table(group_of_one, monkeypatch, where):
    """While a read raises, the observation's table is made on the training thread at every observation. A text that
    every parameter's read raises is cleaned once for the table, not once for each parameter."""
    from tensorquill import probe

    text = "cannot read the shard of this parameter"
    cleaned: list[str] = []
    real = probe.sanitize_text

    def counted(handed):
        cleaned.append(handed)
        return real(handed)

    monkeypatch.setattr(probe, "sanitize_text", counted)
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _kept_observed(where, text, group_of_one, monkeypatch, sink)
    tables = [row["replica"]["unread"] for row in sink.records if "replica" in row]
    assert tables and all(len(unread) == 4 and set(unread.values()) == {f"reading it raised ValueError: {text}"}
                          for unread in tables), tables
    assert cleaned.count(f"ValueError: {text}") == len(tables)


@pytest.mark.parametrize("where", ["unread-fingerprint", "unread-signature"])
def test_two_error_types_with_one_text_each_keep_their_own_type_in_one_table(group_of_one, monkeypatch, where):
    """One table cleans a text once, but an error of another type with the same text is its own reason."""
    import importlib
    import itertools

    calls = itertools.count()

    def raising(*args, **kwargs):
        raise (ValueError if next(calls) % 2 else TypeError)("one text for two types")

    plant = {"unread-fingerprint": "_rows", "unread-signature": "fold64_sum"}[where]
    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _observed(group_of_one, lambda: monkeypatch.setattr(importlib.import_module("tensorquill.distributed"), plant,
                                                            raising), sink)
    tables = [row["replica"]["unread"] for row in sink.records if "replica" in row]
    assert tables and all(set(unread.values()) == {f"reading it raised {kind}: one text for two types"
                                                   for kind in ("ValueError", "TypeError")} for unread in tables), tables
