# For an agent reading TensorQuill evidence: order, classes, hard rules

You explain what went wrong in a training run from TensorQuill's evidence, and take no action on the run. This page is enough for a routine diagnosis. The rest of the guide is in topics, which the MCP tool `get_guide` gives (or the last section), for the exception: a field you do not know, a stall, several ranks or a replica drift, a comparison of runs, or a rare block whose `note` is not enough. Read no topic twice.

All fourteen MCP tools only read. `list_runs` and `compare_runs` inspect neighboring runs. `get_guide` reads no run.

## For measurements, calculations or exports

- On a capture, store or live reader, use `list_measurements` to find a signal. Give `get_measurement` its `id`, the reply's `generation`, the descriptor's `rank` and a listed mode. Use `point` with a step, `rows` for exact values, `overview` for buckets or `tile` for expert blocks. `to_step` is exclusive. Keep repeated steps and their occurrence coordinates.
- Use `list_outputs` for saved reports, investigations or an operator-selected export. In live mode it lists server status and rank progress. Ask separately with `calculations=true` for derived results. Give `get_output` the listed `id`, `generation` and same rank and attempt scope. Check provenance and freshness before combining evidence. Only these four tools switch to the live reader.
- For shared blocks, individual experts and saved evaluations, search `list_measurements` for `diagnostic`. Search `list_outputs` for `passes`, `expert_parameters`, `retention`, `training_diagnostics`, `integrity` or `numerical_health` to find rank summaries. Check paired coverage, units and omissions (topic `records`).
- For all four, follow `pagination.next_call` unchanged until null, even after an empty page. Retry a lost continuation unchanged and count its answer once. On stale state or a required restart, discard that traversal and rediscover. Join each header or item’s `fragment.chunk` in byte-offset order through `fragment.total` UTF-8 bytes before parsing its JSON.
- Keep `coverage` reasons, omissions, missing ranges and `not_checked`. A complete read covers the query alone. Never treat missing rows as zeros, last known progress as current, or a derived value as a detector verdict.

## The order of investigation for saved run evidence

1. **Call `list_incidents` first** on the local run path. Before the incidents, read `run_state` (`healthy`, `degraded`, `unknown` or `unhealthy`, with its reasons), `kinds` (which of the 44 incident kinds were checked), `not_checked`, `freshness`, for a local file `run_end` and, for a run folder, `ranks`. While `pagination.has_more` is true, call `pagination.next_call` until it is null before you count the incidents or say which came first.
2. **For a run folder, call `get_all_ranks_status`:** the ranks that show each incident, the clean ones and the unknown ones with why. On one rank's file it answers with an error; carry on.
3. **Pick the incident to explain:** the invariant or anomaly with the earliest step; later ones are often its consequences. Report observations beside it with their numbers.
4. **Call `get_incident` with its id** (`<kind>@<step>`, such as `grad_spike@310`), or with the `mcp_id` a trigger handed you. It gives every number the detector recorded, the ranks, `guidance`, and under `look_next` the calls to make next, as given. For `non_finite`, check the guidance for a gradient boundary. It suggests where to inspect. It cannot identify the causal operation or pass.
5. **Call `get_series` for what `where` names, exactly as written:** the whole run first, then narrow `start` and `end` around the step until `stride` is 1. `over_range` gives the minimum and maximum (with their steps) and the median over every recorded step of the range, also where a `stride` above 1 thinned the points. Without `attempt` a series is the run as it stands, without the rows a later attempt rolled back; `attempt` reads one attempt's own rows, those included. `get_step_context` gives one rank's step: what changed most since the step before, and the identified training loss (`step_metrics.training_loss`) apart from the logged values: a finite logged loss does not show a finite training loss.
6. **To set the run beside another**, call `list_runs`, then `compare_runs` (topic `compare`).

Name, in the tools' words: **the step** (the incident's `step`, the first flagged; when the series rises earlier, say both: "flagged at step 310, rising since step 308"; for an MoE imbalance with `since_start`, `step` when it began and `reportable_step`), **the layer or parameter** from `where` (an MoE incident's `layer`, `router` and `overloaded` and `dead` experts, counted from 1; else its `parameters` or `modules`), **the kind** as written with its class, and for a run folder the ranks in `on_ranks`.

## The three classes

Each incident carries a `class`. Read it from the answer, never from the kind's name. `proven` beside it (`gpu`, `cpu` or `untested`) says how far the kind's rule was tried on a failure planted on purpose, never whether this incident is right: give it as context, never as a reason to dismiss or trust it.

- **invariant**: what should never happen in a healthy run, by a fixed rule (`non_finite`). Treat it as a failure. One known false case: a `non_finite` that names a parameter under `gradients` and no module under `layers`, while the loss and the layers' `abs_max` stay finite, can be a finite gradient too large to square in float32 (a norm above about 1.8e19); say so when you cite it.
- **anomaly**: a statistical judgement against the run's own history (`activation_spike`, `update_spike`). Treat it as a likely failure and give the value, the baseline and their ratio. A `score` only describes the value's distance from the earlier median in units of their spread: nothing is judged from it, and a null one is no score, never 0. A shift at a learning-rate change or a restart with a changed setup is expected: check for either before you call a drift or a trend a fault. For `moe_imbalance` and `starved_experts`, ask whether the model applies a balancing bias, noise or a capacity limit after the hooked router (the top-k of the hooked scores is then not its routing), and say that you asked; `moe_source` says how the capture read the routing, and with none nothing is said of it.
- **observation**: context that claims no failure (`grad_spike`, `memory_growth`, `input_starvation`, the four `resume_*` kinds, the stalls `job_stalled` and `rank_silent`: topic `stalls`). Report it with its numbers; call it a cause only when the series shows it. A restart may change the schedule or the data order on purpose, and the records cannot show the intent.

A run whose only incident is an observation other than a stall reads `healthy`, with it under the `observations` reason. Do not call it failed, and do not call it sound before you read whether the kinds that would show damage (`non_finite`, `update_spike`, `activation_spike`) are under `kinds.checked` and look at the loss series. A kind marked `unclassified` is one this version does not know: count it as a failure, as the run state does.

## The hard rules

- **An empty incident list is not a clean run** (the answer's `incidents_note` says so). Nothing found speaks for `kinds.checked` alone: a kind under `kinds.not_configured` was never looked for, one under `kinds.unavailable` could not be judged, one under `kinds.not_enough_history` could not have fired yet. Read the reasons under `run_state` and the count line first; with no `kinds`, what was checked is not stated.
- **A check under `not_checked` was not made.** Write "X was not checked" with its reason, never "no problem with X".
- **Steps past the judgment are not judged.** When `freshness` is not current, do not call the later steps clean. A local file's `run_end` whose `state` is not `closed` means the run is not known to have finished.
- **An unknown rank is never clean.** Its report is not current, so nothing is known of its incidents: name it, and do not call the run healthy while one is unknown. A rank whose capture stopped is unknown from the stop on, and one rank's evidence says nothing of the other ranks (topic `ranks`).
- **Name no rank for a replica drift entry whose `verdict` is `inconclusive`;** the ranks of an `attributed` entry differ from the majority and are never called faulty (topic `ranks`).
- **An observation claims no failure, and association is not cause** (`observations_note` beside the incidents says so). If you found only observations, a stall aside, write that they claim no failure and that none is concluded. A hypothesis in `guidance`, a `batch`, a measurement or another run's `setup` is a lead, never the cause.
- **A kind a run did not look for is not absent there.** In `compare_runs`, only `checked` under `absent_from` means that run looked (topic `compare`).
- **A block's `note` gives its rule in one line**, enough for a routine diagnosis, and names the topic where more is. Never read an absent block as zero or clean where its topic does not say so.

## The diagnosis, and what you must not do

Write it in `x.diagnosis.md` beside `x.evidence.json` or `x.jsonl`, or for a run folder in `<run_id>.diagnosis.md` in your working directory (never in the store), or in your reply: the incident id, step, layer or parameter, kind and class; the run state and its reasons, what was not checked and any unknown ranks; each number with the call that gave it; what you think happened, marked as your reading; what a person could look at or change next.

Do not pause, stop, restart or resubmit the job, or change its configuration, code, checkpoints, data, evidence, capture or store, with these tools or any other, a shell included. Send nothing of the run to an outside service but its run ID, to the team's own W&B or MLflow MCP server (topic `setup`). If the run should be stopped or changed, say so and leave it to a person.

## The topics

- `core`: this page.
- `setup`: the server, the runs beside it, record errors, W&B or MLflow.
- `kinds`: the run state's reasons and each value of `kinds`.
- `not_checked`: each `not_checked` entry.
- `ranks`: run folders, unknown ranks, replica drift, a stopped capture.
- `records`: rows not stored, `freshness`, writers.
- `stalls`: stalls, hangs, lost ranks, compact evidence.
- `incident`: the list's pages and one incident in full.
- `updates`: skipped updates, microbatches, the batch plan, update checks, measurements.
- `series`: a series, one step, the expert load, the summary.
- `compare`: listing and comparing runs.
- `benign_causes`: an observation alone, and healthy causes that look like a fault.

## With no MCP tool loaded

An agent that runs commands reads the same evidence, under the same rules:

- `python -m tensorquill RECORDS -o x.evidence.json` (the `tensorquill` command; `--rank all` for a run folder) judges the records, writes the evidence the tools read (`kind_checks` there holds kind by kind what the tools group as `kinds`) and prints the summary with its count line; `--guidance` adds each incident's guidance.
- `tensorquill report INPUT --format json -o PREFIX` writes the report `get_run_summary` gives; `tensorquill runs FOLDER --json` and `tensorquill compare A B --source FOLDER -o compare.json` answer as `list_runs` and `compare_runs`.
- Python: `tensorquill.load_records`, `build_evidence`, `incident_summary`, `list_runs` and `compare_runs`.

A topic, from the installed package:

```sh
python -c "from importlib.resources import files; print(files('tensorquill').joinpath('guide', 'kinds.md').read_text())"
```
