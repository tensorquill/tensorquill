# Listing and comparing runs: list_runs rows, setup, checked, incidents, divergence

Compare when a person asks for it, or when the run you are explaining has a partner: the same job before a change, or a run of the same project that did not fail.

## The runs beside this one: `list_runs`

`list_runs` lists the runs kept beside this one by project, each with its name, run ID, run state, rank count, last step, incidents by class, first incident (kind and step), how many of the kinds were checked, and start time. The run ID is the identity. A name is a label and may repeat, so use the ID when two runs share a name. A run with `has_manifest` false was recorded before runs had a project, and is listed under `uncategorized` with its run ID as its name.

It reads each run's manifest, its small evidence or report files and the ends of its .jsonl files (one over a megabyte is scanned for the attempts its lines name), and runs no detector. A run of several ranks is listed as a whole, by the all-ranks rules: the incidents of every judged rank (`ranks_with_incidents` names them), and a kind counts as checked only when every judged rank checked it. A rank without a current report or evidence file is unknown (`evidence.unknown_ranks`), never clean; `kinds_not_stated` says why there is no count. A `rank_count` of null means the listing could not count the ranks without reading every record (`rank_count_not_known` says why); `ranks` are the ranks it saw, not all of them. A row's `freshness`, `dropped_rows`, `refused_batches` and `rows_not_newer` are in topic `records`.

A row's `evidence.state`:

- `missing`, with `run_state` null: a local run whose evidence file was never written. Nobody has judged it yet; it is not a clean run.
- `several_run_ids`: one of its .jsonl files holds, for a rank, the records of more than one run ID (`evidence.run_ids`, and `evidence.files` with each file's ranks and IDs). Its rows are not one run's, so the row gives no run state, last step or incident, whatever evidence file lies beside it, and `compare_runs` on another of those IDs names the file. Name the IDs and say so.
- `several_writers`: a rank was written by two processes at once, each in a file of its own (`evidence.writers`, each rank's files). The row gives no run state, last step or incident, and `compare_runs` refuses that rank.
- `refused`: a .jsonl file of a local run holds a record whose identity is not valid (such as a step past Int64), which `compare_runs` refuses, and no evidence file was read: the run is listed with its last step as written and no run state or incident. Any run with such a file has `refused`: the file (`path`) and `reason`, the words `compare_runs` refuses it with, cut to 300 characters. Only the lines the listing reads are looked at (a file's first line, its last megabyte and a last line with no newline): such a record in the middle of a file over a megabyte is not seen by `list_runs`, and `compare_runs` still refuses that run.

## Comparing: `compare_runs`

Call it with two or more run IDs or names, as `list_runs` gives them; the first is called A, the second B. A name that fits several runs is refused with their IDs, and a path is never taken. Local files are judged here. A run in a server's store is read from the server's reports and no part is opened; a rank whose report is not current is unknown, and when no rank's is, the tool says so and compares nothing. Read its four parts in order:

- `setup`: what differs between the runs' manifests: the project, group, world size, versions and `config` keys. A run listed under `no_manifest` was recorded before runs had a project, and its setup is not known. `not_comparable` names, for each field, the runs where it could not be compared and why (a redacted path or credential, a manifest that predates the field, a value cut at the size limit): such a field is neither the same nor different. `provenance` holds each run's recorded facts with their state (`observed`, `declared`, `unavailable`, `redacted`).
- `checked`: the kinds one run checked and another did not configure, could not judge, or has not had enough history for. Read this before the incidents. For a run of several ranks, `checked` means every judged rank checked the kind with enough history; when the ranks differ, the entry in `checked.differs` lists them under `ranks`.
- `incidents`: each entry, by kind and what the incident names, says which runs show it (`in`), each run's `first_step`, and what it names in each run (`where`). For a run of several ranks, `ranks` names the ranks that show it.
- `divergence`: where two runs part, for two paired runs (the same job twice, or before and after one change). `state` is `diverged` with the first step and the layer or parameter, `no_divergence`, or `no_answer` with the reason in `detail`; other states say why it was not asked, such as a run in a server's store, or `ranks_differ` for runs with different ranks. Runs that never agreed early get `no_answer`, which is a correct result. Do not supply a step yourself when it gives none. For runs of several ranks each rank is compared with the same rank of the other run: `rank` says on which rank the earliest divergence is, and `by_rank` gives every rank's answer. Name the rank when you report the step. `provenance_differs` says the two runs differ in how their records were observed, under `layers_not_read` (modules not read), `moe_source` (how the routing was read) or `weights_not_read` (weights whose norm was not read), each `{"a", "b"}`, null for a side whose records never said it: say beside the divergence that the runs were not observed alike.

## An incident in one run only: `absent_from`

Read `absent_from` before you call it a difference. It gives one word for each run that does not show the incident:

- `checked`: that run looked, with enough history, and found none. Only this is a real difference between the runs.
- `not_configured` or `unavailable`: that run never looked. Write "B was not checked for it", never "B does not have it".
- `not_enough_history`: that run's rule had too few records to fire.
- `ended_before_step`: that run stopped before the step where the other first shows it.
- `not_said`: that run's evidence does not say what was checked.
- `history_not_stated`: a run of several ranks checked the kind on every rank, but some rank does not say whether its rule had enough history. Treat it as not enough history.

## Which ranks were read

Every rank of each run is compared, unless `rank` was given; each run's `read_from` says which (`rank` for one, `judged_ranks` for all). When `incidents.other_ranks_not_compared` lists ranks, say that incidents on those ranks were not compared: they were not read, or had no current report, and are unknown, not clean.

A difference in `setup` beside a difference in `incidents` is a lead, not a cause. Say that the runs differ in both, and leave the conclusion to the series and to a person.
