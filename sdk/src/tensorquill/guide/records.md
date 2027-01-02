# What the server did not store, how far the judgment reaches, how a run's records end

## How far the judgment reaches: `freshness`

**In `list_incidents` and `get_all_ranks_status`**, `freshness` gives how far the judgment reaches, as `tensorquill report` says it, on every page. When `current` is not true, the incidents cover only up to `judged_to_step`, or to each rank's `judged_place`: steps stored after it are not judged, and nothing is said of them. For a run folder in a store each rank's row is `current` only when its report was judged through its newest stored attempt and step under the thresholds of the other current ranks, and otherwise says `why` (`thresholds_changed`, `earlier_attempt`, `nothing_judged`, `records_newer`; on a records file with no training row, `why` is a sentence that says so). `list_incidents` lists at most 16 rows, those not current first, with `ranks_omitted` counting the rest and `ranks_not_current` counting every rank that is not current, and `get_all_ranks_status` gives each rank's row in its entry. A rank that is not current gives no incident as the run's: an empty list there says nothing of that rank.

**On a row of `list_runs`**, `freshness` is present only when a local run's evidence files do not cover the newest step its records reach: `current` false, `judged_to_step` (the step the evidence says it judged to, null when the file does not name one, as a file the command line writes does not), `records_to_step` and `why`. With `why` `records_newer` the row's state and incidents are the evidence's, as of that judgment, and say nothing of the later steps. With `nothing_judged` (the evidence judged no step) or `thresholds_changed` no earlier result is shown and the state is unknown. No key means the evidence covers the newest step. A store's row never has it: there a rank whose report is behind its stored parts is unknown.

## Rows the server did not store

For a run in a server's store, nothing in these counts was stored or judged. When either of the first two is present, say that some of the run's steps may be missing from the evidence, and which ranks. A local file has none of them, so their absence there says nothing; on a store run, no key means the server reported none.

- **`dropped_rows`** counts rows the server dropped because a key of theirs was null or their schema version is one it does not support: how many in all, by key (`unsupported_schema_version` for the version) and by rank. It is an upper bound: a batch sent again after a lost acknowledgement is counted again.
- **`refused_batches`** counts whole batches the server refused because a key column was missing or of another type (no row of them stored): how many batches in all, by key column and by rank. It is a count of batches, not rows, and is never added to `dropped_rows`; the same batch sent again is not counted again.
- Where they stand: in `list_incidents` under `rank` (that rank's), in `get_all_ranks_status` for the run, by rank in `per_rank[]` and in the `rank` entry, on a store run's row of `list_runs`, under `runs[]` of `compare_runs` (with `rank`, that rank's; the ranks listed up to 64, `ranks_omitted` counting the rest), and in `get_run_summary` under `performance_and_system.carried.watchdog`. Each carries its `note`.

## Rows that were not newer

`rows_not_newer` (in the same places as `dropped_rows`; in `get_all_ranks_status` also by rank in `ranks`, `per_rank[].rows_not_newer` and `per_rank[].late_steps_confirmed`) is present only when the server received rows and did not store them because their step was not above a step it had already kept for their attempt. `rows` is how many such rows. A row sent again after the server acknowledged it (or after a restart) is counted again, so it is not a number of steps lost; one sent again before that is not.

`late_steps_confirmed`, beside it only when above zero, counts distinct steps among them confirmed to have arrived out of order inside one stored part, and not stored. It is a lower bound: a late step that crosses a part boundary is not in it, so the same rows can give another count when the parts are cut elsewhere. With no `late_steps_confirmed`, none is confirmed as a step that arrived out of order, and the other rows are not told apart from rows sent again. Neither count is added to `dropped_rows`. Carry both as written, with the `note` the tool gives.

## Lines and scalar-only records the server did not store

For a run in a server's store the `watchdog` block of `get_all_ranks_status` may hold `lines_skipped` and `lines_left_out` (lines of a records folder that the server could not take) and `scalars_not_newer` (scalar-only records whose `seq` was not above one already kept; one sent again can be counted again, so it is not a number of records lost), each with its `note`, and the `summary` has a line beginning "Not stored:" for each. When either count of lines is present, say that some of the run's steps may be missing from the evidence, and which ranks.

## Writers

`writers` in `list_incidents`, only when another process wrote the same run ID and rank at once in a file of its own beside this one (`<run_id>.rank<N>.<pid>.jsonl`), names those files: this file is one of the rank's writers, not the rank's whole, whatever its run state says.

## How a run's records end

- For a local `.jsonl` file, `run_end` says whether its session closed it: any state but `closed` means the run is not known to have finished (still running, killed or never closed look the same).
- **A session closed by an exception.** `closed_by_exception` in the `watchdog` block of `get_all_ranks_status` (`sessions`, `exceptions`, `rank_ranges`), and the summary's line on the run's end, name ranks whose training raised. Such a rank reads `finished` and its run can read `healthy`: say that the run ended on that exception, never that it finished cleanly.
- `lines_left_out` in a series counts lines of the capture that were not whole JSON records, torn by a killed process or still being written. The steps after them were read; the step on a torn line was not.

## Passes, expert parameters and evaluations

For exact recorded values use `list_measurements` with `q="diagnostic"` and the listed `get_measurement` call. A `passes` row retains original training forwards, a rank's `expert_parameters` row keeps local slice ownership, and an `evaluation` row has its own sequence. Preserve occurrence coordinates when a step repeats. A score never establishes that training reached its evaluated step.

Use `list_outputs` and follow a listed `get_output` call for the rank's derived detail. Pass and expert histories keep at most 16 recent rows and 1 MiB each. Gaps can precede the visible rows. Compare only identified passes and matched populations. Routing distance describes changes in load shares. It cannot tell which tokens switched experts. Parameter IDs start at zero. Starvation flags start at one. Confirm optimizer timing and actual update coverage before interpreting zero movement.

In `retention`, give the selected save and baseline, direction and unit. Keep unlinked, conflicting or incomplete scores separate. A change alone cannot establish forgetting. In `training_diagnostics`, report the comparison group and peer median, uninterrupted eligible flags and the observed interval. An unknown gap cannot show recovery. Keep skipped attempts and clipping denominators separate. These measurements add no incident kinds.

For `integrity`, identify the rank, attempt, step and microbatch or optimizer group. Compare only the declared sequence unit and stage, verified padding and mask convention, intended training mode, scheduler advances and observed Adam coefficients. Look at earlier rows even when the latest check agrees. History retains at most 16 rows or 1 MiB per rank.

For `numerical_health`, check the gradient timing, comparable tensor count, expert population, peak dtype and disjoint loss intervals. Equal norms do not prove unchanged weights. A peak at a dtype limit does not establish clipping. Read `not_checked` and omissions before comparing. The underlying `numerical_context` measurements record declarations and observed coverage.
