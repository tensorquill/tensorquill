"""Late evaluation summaries are separate observations, never training steps."""

import json

import pytest


def lm_summary(value=1.7, split="test"):
    return json.dumps({
        "results": {"papers": {"loss,none": value, "loss_stderr,none": "N/A", "acc,strict": 0.8}},
        "n-samples": {"papers": {"original": 50, "effective": 10}},
        "higher_is_better": {"papers": {"loss": False}},
        "configs": {"papers": {"dataset_path": "research", "test_split": split,
                              "dataset_kwargs": {"revision": "r1"}, "doc_to_text": "private prompt"}},
        "config": {"model_args": "password=credentials"}, "task_hashes": {"papers": "a" * 64},
    }).encode()


def inspect_summary(value=77, status="success", samples=None):
    return json.dumps({
        "version": 2, "status": status,
        "eval": {"task": "quiz", "dataset": {"name": "math", "sample_ids": samples or ["private id", 2]},
                 "model_args": {"api_key": "credentials"}, "task_args": {"prompt": "private prompt"}},
        "results": {"total_samples": 2, "completed_samples": 2, "scores": [
            {"scorer": "match", "name": "answer", "scored_samples": 2, "unscored_samples": 0,
             "metrics": {"accuracy": {"name": "accuracy", "value": 1},
                         "accuracy2": {"name": "accuracy", "value": value, "params": {"k": 2}}}}
        ]}, "samples": [{"input": "private prompt", "output": "private response"}],
    }).encode()


def lm(data, observation="papers", **changes):
    from tensorquill.readers.lm_eval import read_score

    options = dict(task="papers", key="loss,none", observation=observation, domain="research",
                   evaluator="v1", settings="s1", reduction="mean", unit="nats", count=10, planned=10,
                   population="papers-set")
    return read_score(data, **(options | changes))


def inspect(data, observation="quiz", **changes):
    from tensorquill.readers.inspect_ai import read_score

    options = dict(scorer="match", name="answer", key="accuracy2", observation=observation, domain="math",
                   evaluator="v2", settings="s1", reduction="mean", filter="none", revision="r1", split="test",
                   unit="percent", direction="higher")
    return read_score(data, **(options | changes))


def test_lm_eval_leaf_does_not_inherit_population_from_the_best_covered_metric():
    complete = lm(lm_summary())
    assert (complete["value"], complete["direction"], complete["count"], complete["planned"],
            complete["status"]) == (1.7, "lower", 10, 10, "complete")
    missing = lm(lm_summary(), count=None)
    assert (missing["count"], missing["reported"], missing["status"]) == (None, 10, "unknown")
    assert lm(lm_summary(), count=5)["status"] == "partial"
    with pytest.raises(ValueError):
        lm(lm_summary(), key="loss_stderr,none")


def test_inspect_header_keeps_duplicate_metric_suffix_and_cancelled_scores(tmp_path):
    path = tmp_path / "header.json"
    path.write_bytes(inspect_summary(status="cancelled"))
    partial = inspect(path)
    assert (partial["value"], partial["status"], partial["source_status"]) == (77, "partial", "cancelled")
    assert inspect(inspect_summary(status="error"))["status"] == "failed"
    assert inspect(inspect_summary())["status"] == "complete"
    for saved in partial, lm(lm_summary()):
        encoded = json.dumps(saved)
        assert "private" not in encoded and "credentials" not in encoded


def save(attempt, step=500, ordinal=1):
    return dict(attempt=attempt, event_id=7, rank=0, ordinal=ordinal, after_step=step)


FIRST = save(2**60 + 3)
SECOND = save(2**60 + 4)


def receipt(ref, success=True):
    submitted = dict(event_id=ref["event_id"], ordinal=ref["ordinal"], group=0, after_step=ref["after_step"])
    events = [("save", submitted), ("receipt", dict(event_id=ref["event_id"], success=success))]
    entries = [dict(source="continuity", kind="calls", name=k, version=1, value=[v]) for k, v in events]
    return dict(run_id="run", rank=ref["rank"], attempt=ref["attempt"], step=501,
                measurements=dict(version=1, entries=entries, overflow=0, omissions=[]))


def delivery(item, ref=SECOND, baseline=None, seq=0, ts=1000):
    from tensorquill.evaluation import envelope

    return dict(schema_version=2, record="scalars", seq=seq, ts=ts, scalars={}, step=500,
                run_id="run", rank=0, attempt=SECOND["attempt"],
                evaluation=envelope(item, step=500, checkpoint=ref, baseline=baseline))


def test_late_summary_resolves_only_its_own_verified_save_and_survives_flight_replay():
    from tensorquill.evaluation import _Evaluations, read_evaluations
    from tensorquill.flight_rows import record_to_row, row_to_record

    old = lm(lm_summary())
    other = inspect(inspect_summary())
    rows = [receipt(FIRST), receipt(SECOND), delivery(old, FIRST), delivery(other, None, seq=1)]
    result = read_evaluations(rows)
    assert result["omissions"] == []
    by_domain = {x["score"]["domain"]: x for x in result["observations"]}
    assert by_domain["research"]["linked"]
    assert by_domain["research"]["checkpoint"]["attempt"] == str(FIRST["attempt"])
    assert by_domain["math"]["reason"] == "unmatched_checkpoint"
    assert not by_domain["math"]["linked"]
    assert read_evaluations(map(row_to_record, map(record_to_row, rows))) == result
    live = _Evaluations()
    for row in reversed(rows):
        live.feed(row)
    assert live.result() == result
    live.feed(delivery(other, FIRST, seq=2, ts=1001))
    mapped = live.result()["observations"]
    assert len(mapped) == 2
    for row in mapped:
        assert row["linked"] and row["checkpoint"]["attempt"] == str(FIRST["attempt"])
        assert (row["step"], row["arrived_at"]) == ("500", 1000)


def test_two_verified_pairs_use_only_the_selected_baseline_and_show_opposite_implications():
    from tensorquill.evaluation import read_evaluations

    baseline = [lm(lm_summary(2), "early"), inspect(inspect_summary(80), "early-math")]
    current = [lm(lm_summary()), inspect(inspect_summary())]
    rows = [receipt(FIRST), receipt(SECOND),
            *(delivery(item, FIRST, seq=i) for i, item in enumerate(baseline)),
            *(delivery(item, SECOND, FIRST, seq=i) for i, item in enumerate(current, 2))]
    result = read_evaluations(rows)
    compared = {r["score"]["domain"]: r for r in result["observations"] if r["baseline"]}
    research = compared["research"]
    assert research["delta"] == pytest.approx(-0.3)
    assert (research["delta_unit"], research["favorable"], research["baseline_score"]["value"],
            research["score"]["value"]) == ("nats", True, 2, 1.7)
    math = compared["math"]
    assert (math["delta"], math["delta_unit"], math["favorable"], math["baseline_score"]["count"],
            math["score"]["count"]) == (-3, "percentage_points", False, 2, 2)
    absent = read_evaluations(rows, baseline=save(99))["observations"]
    assert len(absent) == 4
    for row in absent:
        assert row["reason"] == "unverified_baseline" and row["delta"] is None


@pytest.mark.parametrize("changes,reason", [
    ({"split": "validation"}, "changed_split"),
    ({"samples": [2, 3]}, "changed_population"),
    ({"status": "cancelled"}, "partial"),
    ({"settings": "changed-prompt"}, "changed_settings"),
    ({"filter": "strict"}, "changed_filter"),
    ({"unit": "points"}, "changed_unit"),
    ({"settings": None}, "unknown_settings"),
])
def test_unavailable_domain_changes_keep_both_observations(changes, reason):
    from tensorquill.evaluation import read_evaluations

    header = {k: v for k, v in changes.items() if k in ("samples", "status")}
    current = inspect(inspect_summary(**header), **{k: v for k, v in changes.items() if k not in header})
    rows = [receipt(FIRST), receipt(SECOND), delivery(inspect(inspect_summary(80), "base"), FIRST),
            delivery(current, SECOND, FIRST, seq=1)]
    results = read_evaluations(rows)["observations"]
    assert len(results) == 2
    compared, = (x for x in results if x["baseline"])
    assert (compared["reason"], compared["delta"], compared["favorable"]) == (reason, None, None)
    assert (compared["score"]["value"], compared["baseline_score"]["value"]) == (77, 80)


def test_duplicate_corrections_never_choose_a_score_or_save_by_arrival():
    from tensorquill.evaluation import read_evaluations

    item = inspect(inspect_summary())
    rows = [receipt(FIRST), receipt(SECOND), delivery(item), delivery(item, seq=1)]
    only, = read_evaluations(rows)["observations"]
    assert only["linked"] and not only["conflict"] and only["reason"] == "missing_baseline"
    for variant in delivery(item, FIRST), delivery(inspect(inspect_summary(78))):
        corrected = [*rows, variant | {"seq": 2}]
        result = read_evaluations(corrected)
        assert result == read_evaluations(reversed(corrected))
        assert len(result["observations"]) == 2
        for row in result["observations"]:
            assert row["conflict"] and not row["linked"] and row["reason"] == "conflict"
            assert row["delta"] is None


def test_published_projection_rejects_untrusted_metadata_or_changed_results():
    from copy import deepcopy

    from tensorquill.evaluation import _checked_evaluations, read_evaluations

    base = delivery(lm(lm_summary(2), "baseline"), FIRST)
    now = delivery(lm(lm_summary()), SECOND, FIRST, seq=1)
    block = read_evaluations([receipt(FIRST), receipt(SECOND), base, now])
    assert _checked_evaluations(block) == block
    for changes in [dict(delta=12), dict(favorable=1), dict(reason="private"), dict(extra="private"),
                    dict(score={"message": "private"}), dict(linked=False), dict(conflict=True),
                    dict(baseline_score=lm(lm_summary(20))), dict(phase="private")]:
        changed = deepcopy(block)
        current, = (row for row in changed["observations"] if row["baseline"])
        current.update(changes)
        assert _checked_evaluations(changed) is None
    assert _checked_evaluations(block | {"omissions": ["private"]}) is None


def test_unsupported_oversized_and_malformed_files_refuse_without_disclosing_input(tmp_path):
    large = tmp_path / "private.json"
    with large.open("wb") as out:
        out.truncate(8 * 1024 * 1024 + 1)
    for reader, data in [(lm, large), (inspect, b"PK"), (lm, b'{"private":0,"private":1}'),
                         (inspect, inspect_summary().replace(b'"version": 2', b'"version": 32')),
                         (lm, lm_summary(float("inf"))), (inspect, inspect_summary(True)),
                         (lm, lm_summary().replace(b'"results"', b'"groups"'))]:
        with pytest.raises(ValueError, match="^invalid_evaluation$"):
            reader(data)


def test_incomplete_evidence_cannot_verify_a_link_and_readers_have_a_bounded_history():
    from tensorquill.evaluation import read_evaluations
    from tensorquill.flight_rows import ColumnsNotRead

    row = delivery(inspect(inspect_summary()), SECOND, FIRST)
    absent = read_evaluations([row, receipt(SECOND, False)])
    assert absent["observations"][0]["reason"] == "checkpoint_failed"
    malformed = row | {"evaluation": row["evaluation"] | {"prompt": "private"}}
    assert read_evaluations([malformed]) == dict(observations=[], omissions=["unreadable"])
    bad = dict(columns_not_read=ColumnsNotRead(extra_json="damaged"))
    uncertain = read_evaluations([receipt(SECOND), row, bad])
    assert "incomplete_history" in uncertain["omissions"]
    assert not uncertain["observations"][0]["linked"]
    rows = (delivery(inspect(inspect_summary(), str(i))) for i in range(129))
    assert read_evaluations(rows) == dict(observations=[], omissions=["limit"])
    old = {k: v for k, v in row.items() if k != "evaluation"}
    assert read_evaluations([old | {"scalars": {"accuracy": 50}}]) == dict(observations=[], omissions=[])


def test_plain_loop_and_imported_scores_have_the_same_meaning():
    from tensorquill.evaluation import read_evaluations, score

    data = {"results": {"papers": {"loss,none": 1.7}}}
    imported = lm(json.dumps(data).encode(), population="set1", dataset="papers",
                  revision="r1", split="test", direction="lower")
    plain = score(source="lm_eval", task="papers", key="loss,none", value=1.7,
                  direction="lower", population="set1", dataset="papers", revision="r1", split="test",
                  observation="papers", domain="research", evaluator="v1", settings="s1", reduction="mean",
                  unit="nats", count=10, planned=10, status="complete", scorer="loss", filter="none")
    assert imported == plain
    assert read_evaluations([receipt(SECOND), delivery(imported)]) == read_evaluations(
        [receipt(SECOND), delivery(plain)])


def test_real_rollback_reuses_the_step_but_only_the_receipted_save_owns_a_late_result():
    import torch

    import tensorquill as tq
    from tensorquill.capture_continuity import CheckpointRecorder
    from tensorquill.evaluation import _checked_evaluations, read_evaluations

    rows, attempts = [], []
    for _ in range(2):
        sink = tq.MemorySink()
        with tq.init(torch.nn.Linear(1, 1), run_id="run", layers=(), sink=sink,
                     auto_step=False, start_step=500) as session:
            attempts.append(session.attempt)
            session.step()
            recorder = CheckpointRecorder(session)
            recorder.save(7, ordinal=1, group=0, after_step=500)
            recorder.receipt(7, success=True)
            session.step()
        rows.extend(sink.records)
    first, second = map(save, attempts)
    assert first != second and [r["step"] for r in rows] == [500, 501, 500, 501]
    rows.append(delivery(inspect(inspect_summary()), second) | {"attempt": attempts[1]})
    rows.append(delivery(inspect(inspect_summary(80), "old"), first, seq=1) | {"attempt": attempts[1]})
    result = read_evaluations(rows, baseline=first)
    assert _checked_evaluations(json.loads(json.dumps(result))) == result
    by_attempt = {r["checkpoint"]["attempt"]: r for r in result["observations"]}
    old, new = (by_attempt[str(a)] for a in attempts)
    assert old["linked"] and old["reason"] == "selected_baseline" and old["delta"] is None
    assert new["linked"] and new["delta"] == -3


def test_source_specific_changes_require_a_new_comparison_basis():
    from tensorquill.evaluation import read_evaluations

    raw = json.loads(inspect_summary())
    raw["results"]["scores"][0]["scorer"] = "alternative"
    changed = inspect(json.dumps(raw).encode(), scorer="alternative")
    prompt = inspect(inspect_summary().replace(b"private prompt", b"another prompt"))
    for item, reason in [(changed, "changed_scorer"), (prompt, "changed_settings")]:
        rows = [receipt(FIRST), receipt(SECOND), delivery(inspect(inspect_summary(80), "base"), FIRST),
                delivery(item, SECOND, FIRST, seq=1)]
        compared, = (r for r in read_evaluations(rows)["observations"] if r["baseline"])
        assert compared["reason"] == reason and compared["delta"] is None


def test_inspect_success_with_unscored_or_abandoned_samples_is_partial():
    header = json.loads(inspect_summary())
    header["results"]["scores"][0].update(scored_samples=1, unscored_samples=1)
    partial = inspect(json.dumps(header).encode())
    assert (partial["status"], partial["count"], partial["unscored"]) == ("partial", 1, 1)
    abandoned = inspect(inspect_summary().replace(b'"completed_samples": 2', b'"completed_samples": 1'))
    assert abandoned["status"] == "partial"
    failed = inspect(b'{"status":"error","eval":{"task":"quiz"},"results":null}')
    assert failed["status"] == "failed" and failed["value"] is None


def test_measured_metric_subset_requires_its_own_population():
    # A task-wide fingerprint covers all ten documents, not a selected subset of five.
    subset = lm(lm_summary(), count=5, planned=5, population=None)
    assert subset["status"] == "complete" and subset["population"] is None
    assert subset["samples"] is not None
    declared = lm(lm_summary(), count=5, planned=5, population="chosen-five")
    assert declared["population"] is not None


def test_validation_rejects_inconsistent_source_claims_and_unsafe_labels():
    from tensorquill.evaluation import envelope

    item = inspect(inspect_summary())
    for bad in [dict(source_status="error"), dict(unscored=None), dict(completed=None),
                dict(domain="hf_" + "a" * 23), dict(count=True), dict(settings="private"),
                dict(unit="private"), dict(confidential="secret")]:
        with pytest.raises(ValueError, match="^invalid_evaluation$"):
            envelope(item | bad, step=500)
    with pytest.raises(ValueError):
        inspect(inspect_summary().replace(b'"version": 2', b'"version": 2,"invalidated":0'))


def test_disputed_baselines_survive_report_validation_without_claiming_a_comparison():
    from tensorquill.evaluation import _checked_evaluations, read_evaluations

    base = delivery(inspect(inspect_summary(80), "base"), FIRST)
    later = delivery(inspect(inspect_summary(77)), SECOND, FIRST, seq=2)
    for correction, expected in [(delivery(inspect(inspect_summary(81), "base"), FIRST, seq=1),
                                  "ambiguous_baseline"),
                                 (delivery(inspect(inspect_summary(80), "base"), SECOND, seq=1),
                                  "baseline_conflict")]:
        rows = [receipt(SECOND), base, later, correction]
        for history, reason in [(rows, "unverified_baseline"), ([receipt(FIRST), *rows], expected)]:
            block = read_evaluations(history)
            current, = (r for r in block["observations"] if r["baseline"])
            assert current["linked"] and current["reason"] == reason and current["delta"] is None
            disputed = [r for r in block["observations"] if r["conflict"]]
            assert len(disputed) == 2 and all(not r["linked"] for r in disputed)
            assert _checked_evaluations(json.loads(json.dumps(block))) == block


def test_inspect_reduced_population_is_separate_from_completed_executions():
    from tensorquill.evaluation import _checked_evaluations, read_evaluations

    def imported(value, observation):
        doc = json.loads(inspect_summary(value))
        doc["eval"]["config"] = {"epochs": 2}
        doc["results"].update(total_samples=4, completed_samples=4, logged_samples=4)
        return inspect(json.dumps(doc).encode(), observation)

    base, now = imported(80, "base"), imported(77, "now")
    assert (now["status"], now["count"], now["planned"]) == ("complete", 2, 2)
    assert (now["reported"], now["completed"], now["logged"]) == (4, 4, 4)
    block = read_evaluations([receipt(FIRST), receipt(SECOND), delivery(base, FIRST),
                              delivery(now, SECOND, FIRST, seq=1)])
    compared, = (r for r in block["observations"] if r["baseline"])
    assert compared["delta"] == -3 and compared["favorable"] is False
    assert _checked_evaluations(block) == block
    for change in [dict(reported=3, completed=3, logged=3), dict(reduction=None),
                   dict(configuration=None), dict(reported=None), dict(completed=2)]:
        forged = delivery(now, SECOND, FIRST)
        forged["evaluation"]["score"].update(change)
        assert read_evaluations([forged]) == {"observations": [], "omissions": ["unreadable"]}


def test_inspect_requires_actual_reduction_and_both_complete_populations():
    doc = json.loads(inspect_summary())
    config = doc["eval"]["config"] = {"epochs": 2, "epochs_reducer": ["mean"]}
    result = doc["results"]
    result.update(total_samples=4, completed_samples=4)
    selected = result["scores"][0]
    selected["reducer"] = "mean"

    def read():
        return inspect(json.dumps(doc).encode())

    assert read()["status"] == "complete"
    for field, bad in [(selected, {"scored_samples": 1}), (selected, {"unscored_samples": 1}),
                       (result, {"logged_samples": 3}), (result, {"completed_samples": 3}),
                       (doc["eval"]["dataset"], {"sample_ids": [1, "1"]}),
                       (doc["eval"]["dataset"], {"sample_ids": ["only-one"]})]:
        original = field.copy()
        field.update(bad)
        assert read()["status"] == "partial"
        field.clear()
        field.update(original)
    ids = doc["eval"]["dataset"].pop("sample_ids")
    missing = read()
    assert (missing["status"], missing["planned"], missing["reported"]) == ("partial", None, 4)
    doc["eval"]["dataset"]["sample_ids"] = ids
    selected.pop("reducer")
    config["epochs_reducer"] = []
    assert read()["status"] == "partial"
    selected["scored_samples"] = 4
    assert read()["status"] == "complete" and read()["planned"] == 4
    config.pop("epochs_reducer")
    selected["metrics"] = {"accuracy2": {"name": "C", "group": "frequency", "value": 0.5}}
    assert read()["status"] == "complete" and read()["planned"] == 4
    selected["scored_samples"] = 2
    assert read()["status"] == "partial"
    selected["scored_samples"] = 4
    result["scores"].append(dict(selected, reducer="mean", scored_samples=2,
                                 metrics={"average": {"name": "accuracy", "value": 0.75}}))
    assert read()["planned"] == 4
    reduced = inspect(json.dumps(doc).encode(), key="average")
    assert reduced["status"] == "complete" and reduced["planned"] == 2


def test_numeric_retries_collapse_but_adjacent_scores_still_conflict():
    import math

    from tensorquill.evaluation import _checked_evaluations, read_evaluations

    def saved(raw, seq, ts):
        row = delivery(inspect(inspect_summary()), SECOND, FIRST, seq=seq, ts=ts)
        row["evaluation"]["score"]["value"] = raw
        return row

    base = delivery(inspect(inspect_summary(80), "base"), FIRST)
    for value, repeat in [(77, 77.0), (0.0, -0.0), (0, -0.0)]:
        rows = [receipt(FIRST), receipt(SECOND), base, saved(value, 1, 0.0), saved(repeat, 2, -0.0)]
        block = read_evaluations(rows)
        assert len(block["observations"]) == 2
        assert json.dumps(block) == json.dumps(read_evaluations(reversed(rows)))
        current, = (r for r in block["observations"] if r["baseline"])
        assert current["linked"] and not current["conflict"] and current["delta"] == value - 80
        assert _checked_evaluations(json.loads(json.dumps(block))) == block
        adjacent = math.nextafter(value, math.inf)
        corrected = read_evaluations([*rows, saved(adjacent, 3, 1001)])
        disputed = [r for r in corrected["observations"] if r["baseline"]]
        assert [r["score"]["value"] for r in disputed] == [value, adjacent]
        assert all(r["conflict"] and not r["linked"] and r["delta"] is None for r in disputed)
        assert _checked_evaluations(corrected) == corrected

    half = 2**52
    largest = float.fromhex("0x1.fffffffffffffp+1023")
    for earlier, value, expected in [
        (-float(half), float(half), float(2**53)),
        (half, -float(half), -float(2**53)),
        (-half, half + 1, float(2**53)),
        (-0.0, 0.0, 0),
        (-largest, largest, None),
    ]:
        base = delivery(inspect(inspect_summary(earlier), "base"), FIRST)
        block = read_evaluations([receipt(FIRST), receipt(SECOND), base, saved(value, 1, 1)])
        current, = (r for r in block["observations"] if r["baseline"])
        assert current["delta"] == expected
        assert current["reason"] == ("difference_out_of_range" if expected is None else None)
        assert current["favorable"] is (None if expected is None else expected > 0)
        assert _checked_evaluations(json.loads(json.dumps(block, allow_nan=False))) == block
        if expected is not None:
            current["delta"] = int(expected)
            assert _checked_evaluations(block) == block
            current["delta"] += 1
            assert _checked_evaluations(block) is None
