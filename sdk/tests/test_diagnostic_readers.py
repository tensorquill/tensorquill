"""One effective optimizer timeline for integrity and numerical diagnostics."""

import json

import pytest
import torch

import tensorquill as tq


def _capture():
    model = torch.nn.Sequential(torch.nn.Linear(2, 1))
    sink = tq.MemorySink()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, foreach=False)
    with tq.init(model, run_id="diagnostics", sink=sink, layers=["0"], weights=1, grads=True,
                 diagnostics={"integrity": True, "numerical_health": {"loss_window": 3}}) as session:
        for index, target in enumerate((1., 2., 3., 3., 4., 5.)):
            optimizer.zero_grad(set_to_none=True)
            model.train(index != 2)
            width = 5 if index == 2 else 4
            with session.training_forward(limit=("document", "model_input", 4),
                                          lengths=("document", "model_input", [width]),
                                          padding=[True, False], attention=("binary", [int(index == 2), 1])):
                value = model(torch.ones(1, 2))
            loss = value.sum() * 0 + target
            loss.backward()
            session.record_training_loss(loss)
            session.record_schedule(index, [0.02 if index == 2 else 0.01], atol=0.)
            optimizer.step()
    return sink.records


def test_one_step_can_explain_multiple_deviations_without_altering_training_judgments(tmp_path):
    from tensorquill import evidence_report, offline
    from tensorquill.evidence import watch
    from tensorquill.mcp_source import Source
    from test_mcp_outputs import listed, read, selection

    rows = _capture()
    view = tq.build_evidence(rows)
    absent = tq.build_evidence([{k: v for k, v in r.items() if k not in {"integrity", "numerical_context"}}
                                for r in rows])
    assert {k: v for k, v in view.items() if k not in {"integrity", "numerical_health"}} == absent
    partial = tq.build_evidence([dict(r, integrity=dict(r["integrity"], adam=[], not_checked={"adam": "unsupported"}))
                                 for r in rows])
    assert partial["integrity"]["not_checked"] == {"adam": len(rows)}
    assert partial["run_state"] == absent["run_state"]
    assert partial["kind_checks"] == absent["kind_checks"]
    integrity = view["integrity"]["rows"][2]["value"]
    assert integrity["mode"]["unexpected"] == integrity["padding"][0]["visible"] == 1
    assert integrity["sequence"][0]["over"] == 1 and integrity["schedule"][0]["mismatch"]
    assert view["numerical_health"]["loss"]["change"] == 2
    assert view["numerical_health"]["loss"]["ratio"] == 2
    path = tmp_path / "diagnostics.rank0.jsonl"
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    updates = []
    watch(path, polls=1, interval=0.01, on_update=lambda current, _: updates.append(current))
    report, _ = evidence_report._rank_file_report(path, generated_at_utc="2027-01-01T00:00:00Z")
    selected = offline.Occurrence("diagnostics", report["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch", rows[0]["attempt"], 0, 5, "parts"),))
    data = offline.export_summary(json.dumps(report).encode(), occurrence=selected)
    merged, = offline.read_summary(data, selected=selected)["payload"]["capture"]
    source = Source(path)
    for key in ("integrity", "numerical_health"):
        assert updates[0][key] == merged[key] == view[key]
        output = read(source, selection(listed(source, q=key), key))
        expected = ([r["value"] for r in view[key]["rows"]] if key == "integrity" else [view[key]])
        assert [item["payload"] for item in output["items"]] == expected
    unsafe = json.loads(data)
    unsafe["payload"]["capture"][0]["numerical_health"]["loss"]["objective"] = "/tmp/private/path"
    with pytest.raises(ValueError):
        offline.read_summary(json.dumps(unsafe).encode(), selected=selected)


def test_a_later_match_does_not_hide_the_affected_group_or_allow_out_of_window_claims(tmp_path):
    from tensorquill import evidence_report, offline
    from tensorquill.evidence_diagnostics import lines

    rows = _capture()
    path = tmp_path / "diagnostics.rank0.jsonl"
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    report, _ = evidence_report._rank_file_report(path, generated_at_utc="2027-01-01T00:00:00Z")
    selected = offline.Occurrence("diagnostics", report["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch", rows[0]["attempt"], 0, 5, "parts"),))
    data = json.loads(offline.export_summary(json.dumps(report).encode(), occurrence=selected))
    group, = data["payload"]["capture"]
    assert any("step 2, group 0" in line and "mismatch" in line for line in lines(group))
    history = group["integrity"]["rows"]
    history[2]["attempt"] = str(int(history[2]["attempt"]) + 1)
    with pytest.raises(ValueError):
        offline.read_summary(json.dumps(data).encode(), selected=selected)
