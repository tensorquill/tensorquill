"""A resume whose saved and current configuration share no field was not compared (bug hunt of Dec 20, 2026, DR-4)."""

import copy
import time

import torch
from torch import nn

import tensorquill
from tensorquill.sink import MemorySink

KIND = "resume_config_mismatch"


def _train(model, optimizer, steps):
    for _ in range(steps):
        optimizer.zero_grad()
        model(torch.randn(8, 4)).pow(2).mean().backward()
        optimizer.step()


def _resumed(tmp_path, saved, current, *, with_optimizer=True):
    """Ten steps and a save with `saved` as its `resume_config`, then a second attempt that loads it with `current`."""
    path = tmp_path / "ckpt.pt"
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = MemorySink()
    session = tensorquill.init(model, run_id="fields", sink=first, heartbeat_seconds=None)
    _train(model, optimizer, 10)
    state = {"model": copy.deepcopy(model.state_dict())}
    if with_optimizer:
        state["optimizer"] = copy.deepcopy(optimizer.state_dict())
    session.checkpoint(state, event="save", path=path, resume_config=saved)
    session.close()
    time.sleep(0.01)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    second = MemorySink()
    session = tensorquill.init(model, run_id="fields", sink=second, heartbeat_seconds=None, start_step=10)
    session.checkpoint(state, event="load", path=path, model_state=state["model"], resume_config=current)
    model.load_state_dict(state["model"])
    if with_optimizer:
        optimizer.load_state_dict(state["optimizer"])
    _train(model, optimizer, 2)
    session.close()
    return first.records + second.records


def _not_compared(report):
    return [entry for entry in report.get("not_checked", []) if entry.get("check") == "resume_config"]


def _assert_not_compared(report, *, saved, current):
    block = report["resume_config"]
    [load] = block["loads"]
    assert (load["state"], load.get("why"), load["fields_compared"]) == ("unavailable", "no_shared_field", 0)
    assert (load["only_saved"], load["only_current"]) == (saved, current)
    assert (block["loads_compared"], block["loads_unavailable"]) == (0, 1)
    check = report["kind_checks"][KIND]
    assert (check["value"], check["check"]) == ("unavailable", "resume_config")
    [entry] = _not_compared(report)
    assert entry["step"] == 10 and entry["reason"] == check["reason"]
    assert "no field in common" in entry["reason"]
    assert not [incident for incident in report["incidents"] if incident["kind"] == KIND]
    return entry["reason"]


def test_a_resume_config_whose_keys_are_no_fields_is_not_compared_and_never_reads_matched(tmp_path):
    records = _resumed(tmp_path, {"lr": 1e-3, "batch_size": 32}, {"lr": 1e-4, "batch_size": 8})
    reason = _assert_not_compared(tensorquill.build_evidence(records), saved=[], current=[])
    assert "(saved fields: 0, current fields: 0; keys given at the load that are no fields: 2)" in reason


def test_two_configurations_of_different_fields_are_not_compared(tmp_path):
    records = _resumed(tmp_path, {"learning_rate": 1e-3}, {"weight_decay": 0.1})
    report = tensorquill.build_evidence(records)
    reason = _assert_not_compared(report, saved=["learning_rate"], current=["weight_decay"])
    assert reason.endswith("(saved fields: 1, current fields: 1)")


def test_a_weights_only_load_with_no_shared_field_is_not_compared_either(tmp_path):
    records = _resumed(tmp_path, {"lr": 1e-3}, {"lr": 1e-4}, with_optimizer=False)
    _assert_not_compared(tensorquill.build_evidence(records), saved=[], current=[])


def test_one_shared_field_is_enough_to_compare_and_the_rest_are_listed(tmp_path):
    records = _resumed(tmp_path, {"learning_rate": 1e-3, "grad_accum": 4}, {"learning_rate": 1e-3, "weight_decay": 0.1})
    report = tensorquill.build_evidence(records)
    [load] = report["resume_config"]["loads"]
    assert (load["state"], load["fields_compared"]) == ("matched", 1)
    assert (load["only_saved"], load["only_current"]) == (["grad_accum"], ["weight_decay"])
    assert report["kind_checks"][KIND]["value"] == "checked" and not _not_compared(report)
    assert report["resume_config"]["loads_compared"] == 1


def test_one_shared_field_that_differs_is_still_the_observation(tmp_path):
    records = _resumed(tmp_path, {"learning_rate": 1e-3, "lr": 1}, {"learning_rate": 1e-4, "lr": 2})
    report = tensorquill.build_evidence(records)
    [incident] = [incident for incident in report["incidents"] if incident["kind"] == KIND]
    assert [d["field"] for d in incident["changes"][0]["differences"]] == ["learning_rate"]
    assert report["kind_checks"][KIND]["value"] == "checked" and not _not_compared(report)


def test_a_load_with_no_shared_field_reads_the_same_fed_in_pieces(tmp_path):
    from test_rank_judge import _hold_the_prefix_rule

    records = _resumed(tmp_path, {"lr": 1e-3}, {"lr": 1e-4})
    assert _hold_the_prefix_rule("no shared field", records) > 0
