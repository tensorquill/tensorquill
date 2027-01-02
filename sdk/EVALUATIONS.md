# Compare a held-out score with a checkpoint

Choose the same metric and population at two saves in one run. Run
`python examples/evaluations.py` from the SDK directory for a local example.
It uses saved-format JSON and two small checkpoint records. Neither evaluator
nor PyTorch needs to be installed for this example.

| Domain | Baseline | Later save | Change | Direction |
| --- | ---: | ---: | ---: | --- |
| Research text | 2.0 nats | 1.7 nats | −0.3 nats | Lower is better |
| Math | 80% | 77% | −3 percentage points | Higher is better |

## Record a score from a plain loop

Use a distinct, stable `observation` for each metric occurrence. Reuse it for
retries and corrections, even if the file name changes. Use a short, public
`domain` label. Other identifiers become opaque digests. Supply only known
values. Never put credentials, raw prompts, responses or sample IDs in labels.

```python
from tensorquill.evaluation import score

math = score(
    source="plain", observation="math-eval-2", domain="math",
    task="quiz", key="accuracy", value=77, unit="percent", direction="higher",
    dataset="quiz", revision="r1", split="test", population="held-out-100-v1",
    scorer="match", filter="none", reduction="mean", evaluator="v2",
    settings="quiz-prompt-and-decoding-v1", count=100, planned=100,
    status="complete",
)
```

Use immutable revision and population identifiers. Include prompting, seeds,
generation settings and scoring choices in the settings identifier. These are
your assertions. A pair of matching counts cannot identify the sampled items.
Specify the actual stored unit. A fraction such as 0.77 stays a fraction.
Supply finite scores. Integer inputs must lie between −9,007,199,254,740,991
and 9,007,199,254,740,991 inclusive. Differences use double-precision
floating-point subtraction and can exceed that range. Overflow leaves the
difference unavailable and preserves both scores.

When your job saves a checkpoint, use
`tensorquill.capture_continuity.CheckpointRecorder(session)` to record
`save(event_id, ordinal=ordinal, group=group, after_step=step)`. Call
`receipt(event_id, success=True)` only after the save succeeds. The events
need a subsequent training row to carry them. Give each save a distinct ID
and increasing ordinal within its rank and attempt.

Keep a mapping for each save, such as
`point = dict(rank=0, attempt=session.attempt, event_id=7, ordinal=1, after_step=500)`.
With a verified mapping from your evaluation to that save, call
`session.record_evaluation(math, step=500, checkpoint=point, baseline=earlier_point)`.
Both points belong to this run and rank. The recorded receipt establishes
that the declared save completed. You supply the association to the model
that the evaluator used. The score has its own sequenced row and arrival time.
It never advances training or triggers a detector.

## Read a saved summary

Parse files outside training. Pass a local `pathlib.Path` or UTF-8 bytes.
Select one score per call. The returned dictionary can go directly to
`record_evaluation`. See the [executable example](examples/evaluations.py)
for both calls.

- `tensorquill.readers.lm_eval.read_score` takes a task and its complete
  `metric,filter` key from aggregate JSON. Supply the intended `planned` size,
  the metric's actual `count` and its `population`. The task's effective count
  is the largest contribution count across metrics. A task hash can cover
  other metrics too. Group aggregates and standard errors are excluded.
- `tensorquill.readers.inspect_ai.read_score` takes a scorer, score name and
  exact metric dictionary key, including any suffix, from a version 2 JSON
  log or an extracted `header.json`. Extract that file separately for a
  `.eval` archive. Sample IDs, when present, contribute a digest. Cancellation,
  failure, unscored samples, early stops and incomplete counts prevent a
  comparison even if a value survived. For a metric reduced across epochs,
  `count` and `planned` count samples, while `completed`, `logged` and
  `reported` count finished, logged and planned executions. For example,
  two samples run twice can produce two scores from four executions.
  The reader requires distinct sample IDs and a recorded reducer or a known
  built-in metric with Inspect's default mean. An unreduced metric such as
  frequency counts each execution separately.

Provide missing units, direction, evaluator version, settings, reduction,
filter and dataset information when known. Selected source settings and
sample fingerprints remain separate checks. Inputs are limited to 8 MiB,
16 nested containers, 10,000 members and elements, and 4,096 UTF-8 bytes per
decoded string. Unsupported, oversized or invalid input raises
`ValueError("invalid_evaluation")`. The reader keeps no raw samples.

## Read the comparison

Pass all original training and scalar rows, including displaced attempts, to
`tensorquill.evaluation.read_evaluations(records, baseline=earlier_point)`.
Omit the argument to use stored selections. Check `omissions` and each
observation's `reason`. The projection holds up to 128 distinct deliveries and
2,048 checkpoint events and receipts. Overflow withholds the projection.

A score named only by step stays unlinked. Submit the same score with its
exact mapping to resolve it. Matching deliveries collapse. Conflicting scores
or mappings stay visible with comparisons withheld. A selected baseline has
no self-comparison. Each comparable domain shows the current value minus its
baseline and whether the change is favorable. A changed split or interrupted
evaluation leaves the difference unavailable. A decline alone cannot
establish forgetting. Existing logged scalars remain independent.
