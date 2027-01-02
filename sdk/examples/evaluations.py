"""Import aggregate scores after a rollback. No evaluator, training or model download required."""

import json

from tensorquill.evaluation import envelope, read_evaluations
from tensorquill.readers import inspect_ai, lm_eval


def results(attempt, loss, accuracy):
    """Tiny local exports for an illustrative run. Accuracy here is recorded in percent."""
    papers = {"results": {"papers": {"loss,none": loss}},
              "higher_is_better": {"papers": {"loss": False}},
              "configs": {"papers": {"dataset_path": "papers", "test_split": "test",
                                      "dataset_kwargs": {"revision": "r1"}}}}
    quiz = {"version": 2, "status": "success", "eval": {"task": "quiz", "dataset": {"name": "math"}},
            "results": {"completed_samples": 100, "total_samples": 100, "scores": [
                {"name": "answer", "scorer": "match", "scored_samples": 100, "unscored_samples": 0,
                 "metrics": {"accuracy": {"name": "accuracy", "value": accuracy}}}]}}
    yield lm_eval.read_score(
        json.dumps(papers).encode(), observation=f"papers-{attempt}", domain="research",
        task="papers", key="loss,none", evaluator="v1", settings="lm-v1", reduction="mean",
        population="papers-heldout-v1", count=100, planned=100, unit="nats",
    )
    yield inspect_ai.read_score(
        json.dumps(quiz).encode(), observation=f"quiz-{attempt}", domain="math",
        scorer="match", name="answer", key="accuracy", evaluator="v2", settings="quiz-v1",
        reduction="mean", filter="none", revision="r1", split="test", population="quiz-heldout-v1",
        unit="percent", direction="higher",
    )


def main():
    # Stand-ins for saved training rows containing CheckpointRecorder events.
    rows = []
    for attempt in (1, 2):
        events = [("save", dict(event_id=1, ordinal=1, group=0, after_step=500)),
                  ("receipt", dict(event_id=1, success=True))]
        entries = [dict(name=name, source="continuity", version=1, kind="calls", value=[fields])
                   for name, fields in events]
        rows.append(dict(run_id="demo", rank=0, attempt=attempt, step=501,
                         measurements=dict(version=1, entries=entries, omissions=[], overflow=0)))

    baseline = dict(attempt=1, rank=0, event_id=1, ordinal=1, after_step=500)
    for attempt, loss, accuracy in [(2, 1.7, 77), (1, 2.0, 80)]:
        for item in results(attempt, loss, accuracy):
            # For a running job use session.record_evaluation(item, step=500, checkpoint=point).
            point = dict(baseline, attempt=attempt)
            rows.append(dict(run_id="demo", rank=0, attempt=2, step=500, schema_version=2,
                             record="scalars", seq=len(rows), ts=1000 + len(rows), scalars={},
                             evaluation=envelope(item, step=500, checkpoint=point)))
    report = read_evaluations(rows, baseline=baseline)
    assert not report["omissions"] and len(report["observations"]) == 4
    for row in report["observations"]:
        if row["reason"] == "selected_baseline":
            continue
        score = row["score"]
        assert row["reason"] is None
        print(score["domain"], row["baseline_score"]["value"], "→", score["value"],
              f'({row["delta"]:+g} {row["delta_unit"]})', "improved" if row["favorable"] else "declined")


if __name__ == "__main__":
    main()
