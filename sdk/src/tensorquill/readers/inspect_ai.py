"""Read one aggregate from an Inspect AI JSON log or extracted header.json."""

from pathlib import Path

from ..evaluation import score
from ._evaluation import count, obj, reference, require, summary


# Only these built-in metrics establish Inspect's implicit mean. A custom
# metric can request unreduced scores even when no reducer appears in the log.
_AUTO = {"accuracy", "mean", "bootstrap_stderr", "stderr", "ci", "ci_wilson", "std", "var",
         "krippendorff_alpha", "grouped", "aggregate", "perplexity_per_token", "perplexity_per_seq"}


def read_score(data: bytes | Path, *, scorer, name, key, observation, domain, evaluator=None,
               settings=None, population=None, dataset=None, revision=None, split=None, filter=None,
               unit=None, direction=None, reduction=None) -> dict:
    """Select a unique score by scorer and name, then the exact metric dictionary key.

    Success alone does not establish full coverage. Interrupted runs can retain
    numeric observations, even when no comparison is justified. A reduced
    metric counts distinct samples. In that case reported holds the planned
    executions across epochs, independently of the metric's planned count.
    """
    doc = summary(data)
    require(type(doc.get("version", 2)) is int and doc.get("version", 2) == 2)
    require(type(doc.get("invalidated", False)) is bool)
    state = doc.get("status")
    require(state in ("success", "started", "cancelled", "error"))
    spec = obj(doc, "eval")
    result = obj(doc, "results")
    scores = result.get("scores", [])
    require(type(scores) is list and all(type(s) is dict for s in scores))
    require(type(key) is str and type(name) is str and type(scorer) is str)
    views = [s for s in scores if s.get("name") == name and s.get("scorer") == scorer]
    matches = [s for s in views if key in obj(s, "metrics")]
    require(len(matches) == 1 or not scores and state != "success")
    selected = matches[0] if matches else {}
    metric = obj(obj(selected, "metrics"), key)
    require(not matches or metric.get("value") is not None and type(metric.get("name")) is str)
    executions = count(result.get("total_samples"))
    completed = count(result.get("completed_samples"))
    logged = count(result.get("logged_samples"))
    scored = count(selected.get("scored_samples"))
    unscored = count(selected.get("unscored_samples"))
    original = count(doc.get("total_samples"))
    source = obj(spec, "dataset")
    samples = source.get("sample_ids")
    require(samples is None or type(samples) is list and
            all(type(item) in (int, str) for item in samples))
    sample_set = reference(samples) if samples else None
    config = obj(spec, "config")
    epochs = count(config.get("epochs"))
    require(epochs != 0)
    epochs = epochs or 1
    reducers = config.get("epochs_reducer")
    require(reducers is None or type(reducers) is list and all(type(r) is str and r for r in reducers))
    reducer = selected.get("reducer")
    require(reducer is None or type(reducer) is str and reducer)
    method = metric.get("group") or metric.get("name")
    require(method is None or type(method) is str)
    if epochs > 1 and reducers is None and reducer is None and len(views) == 1 and method in _AUTO:
        reducer = "mean"
    intact = (samples is not None and len(samples) * epochs == executions
              and len(set(map(str, samples))) == len(samples))
    reduced = epochs > 1 and reducer is not None
    planned, reported = executions, None
    if reduced:
        planned, reported = len(samples) if intact else None, executions
    if state == "error" or doc.get("error") is not None:
        status = "failed"
    elif (state != "success" or doc.get("invalidated") or result.get("early_stopping") is not None
          or doc.get("config_updates") or unscored or original not in (None, executions)
          or logged not in (None, executions) or completed not in (None, executions)
          or scored not in (None, planned) or (samples is not None or reduced) and not intact
          or reducer and reducers is not None and reducer not in reducers):
        status = "partial"
    elif None in (planned, completed, scored, unscored):
        status = "unknown"
    else:
        status = "complete"
    identity = {k: spec.get(k) for k in ("task_version", "task_args", "solver", "solver_args",
                                         "model_generate_config", "packages", "revision")}
    configuration = reference([identity, config, doc.get("plan"), name, selected.get("params"),
                               selected.get("reducer"), metric.get("group"), metric.get("name"),
                               metric.get("params")])
    return score(source="inspect_ai", observation=observation, domain=domain, task=spec.get("task"),
                 key=key, value=metric.get("value"), evaluator=evaluator, settings=settings,
                 unit=unit, direction=direction, dataset=source.get("name") or dataset,
                 revision=revision, split=split, scorer=scorer, filter=filter,
                 reduction=reduction or reducer, population=population or sample_set,
                 configuration=configuration, samples=sample_set, origin=spec.get("eval_id") or None,
                 count=scored, planned=planned, reported=reported, completed=completed, unscored=unscored, logged=logged,
                 status=status, source_status=state)
