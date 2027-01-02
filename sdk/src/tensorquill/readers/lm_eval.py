"""Read one aggregate from a saved lm-evaluation-harness results JSON file."""

from pathlib import Path

from ..evaluation import score
from ._evaluation import count as _count, obj, reference, require, summary


def read_score(data: bytes | Path, *, task, key, observation, domain, evaluator=None, settings=None,
               population=None, revision=None, dataset=None, split=None, unit=None, direction=None,
               reduction=None, count=None, planned=None) -> dict:
    """Select a leaf by task and full metric,filter key.

    Declare population and count for this exact metric, and planned for
    the intended subset. A task hash alone cannot identify that subset.
    The task's effective count is only the largest contribution count. Neither
    that count nor the original dataset length establishes metric coverage.
    """
    doc = summary(data)
    require(type(task) is str and type(key) is str)
    metric, _, filter_name = key.partition(",")
    require(metric and filter_name and not metric.endswith("_stderr")
            and task not in obj(doc, "groups") and task not in obj(doc, "group_subtasks"))
    leaf = obj(obj(doc, "results"), task)
    require(key in leaf and leaf[key] is not None)
    config = obj(obj(doc, "configs"), task)
    options = obj(doc, "config")
    observed = obj(obj(doc, "higher_is_better"), task).get(metric)
    if observed is not None:
        require(type(observed) is bool)
        actual = "higher" if observed else "lower"
        require(direction in (None, actual))
        direction = actual
    metrics = config.get("metric_list", [])
    require(type(metrics) is list and all(type(m) is dict for m in metrics))
    for m in metrics:
        if m.get("metric") == metric and m.get("aggregation") is not None:
            require(reduction in (None, m["aggregation"]))
            reduction = m["aggregation"]
    reported = _count(obj(obj(doc, "n-samples"), task).get("effective"))
    _count(count)
    _count(planned)
    require(count is None or reported is None or count <= reported)
    status = "unknown" if None in (count, planned) else "complete" if count == planned else "partial"
    samples = obj(doc, "task_hashes").get(task)
    require(samples is None or type(samples) is str and len(samples) == 64 and
            all(c in "0123456789abcdef" for c in samples))
    selected = {k: options[k] for k in ("limit", "gen_kwargs", "random_seed", "numpy_seed",
                                        "torch_seed", "fewshot_seed") if k in options}
    prompt = {k: doc[k] for k in ("chat_template_sha", "system_instruction_sha", "chat_template",
                                   "system_instruction", "fewshot_as_multiturn") if k in doc}
    observed_config = [config or None, selected or None, prompt or None, obj(doc, "versions").get(task),
                       obj(doc, "n-shot").get(task)]
    configuration = reference(observed_config) if any(x is not None for x in observed_config) else None
    return score(source="lm_eval", observation=observation, domain=domain, task=task, key=key,
                 value=leaf[key], evaluator=evaluator, settings=settings, unit=unit, direction=direction,
                 dataset=config.get("dataset_path", dataset), revision=obj(config, "dataset_kwargs").get(
                     "revision", revision), split=config.get("test_split", config.get("validation_split", split)),
                 scorer=metric, filter=filter_name, reduction=reduction, population=population,
                 samples=samples, configuration=configuration, count=count, planned=planned,
                 reported=reported, status=status)
