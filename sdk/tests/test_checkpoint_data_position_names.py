"""Which checkpoint entries count as the data position by their names (bug hunt of Dec 20, 2026, DR-2)."""

import copy
import time

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence
from tensorquill.sink import MemorySink


def _keys(state, **options):
    note = tensorquill.checkpoint_manifest(state, **options)
    return {kind: found["keys"] for kind, found in note["components"].items()}, note.get("other")


def _module_state():
    return nn.Sequential(nn.Conv2d(3, 12, 3), nn.PixelShuffle(2)).state_dict()


@pytest.mark.parametrize("key", ["upsampler", "resampler", "perceiver_resampler", "downsampler", "training.upsampler"])
def test_a_module_whose_name_only_holds_a_data_word_is_not_the_data_position(key):
    net = nn.Linear(4, 4)
    optimizer = torch.optim.Adam(net.parameters())
    top, _, last = key.rpartition(".")
    entry = {last: _module_state()}
    state = {"net": net.state_dict(), **({top: entry} if top else entry), "optimizer": optimizer.state_dict()}
    assert _keys(state) == ({"model": ["net", key], "optimizer": ["optimizer"]}, None)


@pytest.mark.parametrize("key", ["dataset_proj", "dataset_embedding", "sampler_head", "sampler",
                                 "training.dataset_proj"])
def test_a_modules_state_dict_under_a_data_word_is_the_model_not_the_data_position(key):
    net = nn.Linear(4, 4)
    top, _, last = key.rpartition(".")
    entry = {last: _module_state()}
    state = {"net": net.state_dict(), **({top: entry} if top else entry)}
    assert _keys(state) == ({"model": ["net", key]}, None)
    assert _keys(state, checkpoint_readers=[]) == ({"model": ["net", key]}, None)


@pytest.mark.parametrize("state, other", [
    ({"upsampler": {"scale": 2}}, ["upsampler.scale"]),
    ({"upsampler": 3}, ["upsampler"]),
    ({"metadata_state": {"version": 1}}, ["metadata_state.version"]),
    ({"outer": {"resampler": 1}}, ["outer.resampler"]),
])
def test_a_data_word_inside_a_longer_word_names_no_data_position_whatever_it_holds(state, other):
    assert _keys(state) == ({}, other)
    assert _keys(state, checkpoint_readers=[]) == ({}, other)


@pytest.mark.parametrize("key, value", [
    ("sampler", {"epoch": 3, "seed": 0}),
    ("sampler", {"indices": torch.arange(4), "generator": torch.get_rng_state()}),
    ("sampler", torch.arange(4)),
    ("batch_sampler", {"position": 4}),
    ("train_sampler_state", {"epoch": 1}),
    ("sampler_state_dict", {"epoch": 1}),
    ("samplers", [{"epoch": 1}, {"epoch": 1}]),
    ("sampler_epoch", 3),
    ("dataloader", {"position": 3}),
    ("train_dataloader", {"position": 3}),
    ("dataloader_state_dict", {"position": 3}),
    ("data_loader", {"position": 3}),
    ("dataset", {"offset": 9}),
    ("dataset_state", {"offset": 9}),
    ("data_state", {"offset": 9}),
    ("data_position", 7),
    ("training.sampler", {"epoch": 2}),
])
def test_a_data_position_under_its_own_word_is_still_recognised(key, value):
    top, _, last = key.rpartition(".")
    state = {top: {last: value}} if top else {last: value}
    assert _keys(state) == ({"data": [key]}, None)
    assert _keys(state, checkpoint_readers=[]) == ({"data": [key]}, None)


class _Claims:
    name = "claims"

    @staticmethod
    def data_key(key):
        return True if key in ("upsampler", "dataset_proj") else None


def test_a_reader_still_says_which_entries_are_the_data_position_and_leaving_it_out_still_says_none():
    for key, value in (("upsampler", {"scale": 2}), ("dataset_proj", _module_state())):
        assert _keys({key: value}, checkpoint_readers=[_Claims]) == ({"data": [key]}, None)
    loader = {"upsampler": {"_num_yielded": 3}}
    assert _keys(loader) == ({"data": ["upsampler"]}, None)
    assert _keys(loader, checkpoint_readers=[]) == ({}, ["upsampler._num_yielded"])
    assert _keys({"upsampler": {"samples_seen": 5}}, checkpoint_readers=[]) == ({"data": ["upsampler"]}, None)


class _TwoParts(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 8)
        self.upsampler = nn.Linear(8, 2)

    def forward(self, x):
        return self.upsampler(self.body(x))


def _train(model, optimizer, steps):
    for _ in range(steps):
        optimizer.zero_grad()
        model(torch.randn(8, 4)).pow(2).mean().backward()
        optimizer.step()


def _resume_findings(key, extra):
    """A save after ten steps and a resume from it in a second attempt, the second module saved under `key`."""
    torch.manual_seed(0)
    model = _TwoParts()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = MemorySink()
    session = tensorquill.init(model, run_id="names", sink=first, heartbeat_seconds=None)
    _train(model, optimizer, 10)
    state = {"body": copy.deepcopy(model.body.state_dict()), key: copy.deepcopy(model.upsampler.state_dict()),
             "optimizer": copy.deepcopy(optimizer.state_dict()), **extra}
    session.checkpoint(state, event="save")
    session.close()
    time.sleep(0.01)
    resumed = _TwoParts()
    optimizer = torch.optim.Adam(resumed.parameters(), lr=1e-3)
    second = MemorySink()
    session = tensorquill.init(resumed, run_id="names", sink=second, heartbeat_seconds=None, start_step=10)
    session.checkpoint(state, event="load")
    resumed.body.load_state_dict(state["body"])
    resumed.upsampler.load_state_dict(state[key])
    optimizer.load_state_dict(state["optimizer"])
    _train(resumed, optimizer, 3)
    session.close()
    report = evidence.build_evidence(first.records + second.records)
    [incident] = [i for i in report["incidents"] if i["kind"] == "resume_incomplete"]
    [change] = incident["changes"]
    return [(found["component"], found["finding"]) for found in change["findings"]]


@pytest.mark.parametrize("key", ["head", "upsampler", "perceiver_resampler", "dataset_proj"])
def test_a_resume_whose_checkpoint_holds_a_module_named_like_data_still_reports_the_data_position_missing(key):
    assert _resume_findings(key, {}) == [("rng", "missing"), ("data", "missing")]


def test_a_resume_whose_checkpoint_holds_a_sampler_state_beside_that_module_reports_no_data_position_missing():
    assert _resume_findings("upsampler", {"sampler": {"epoch": 0, "seed": 0}}) == [("rng", "missing")]
