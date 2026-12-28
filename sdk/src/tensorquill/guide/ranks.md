# Run folders: judged, unknown and clean ranks, kinds over ranks, replica drift, a stopped capture

## Judged, unknown and clean ranks

`get_all_ranks_status` answers for a run folder in a tensorquill-server store, or an all-ranks evidence file: the run state, how many ranks are judged, unknown, clean and with incidents, each report state with its reason, the incidents grouped across ranks and those of the run as a whole (a stall, a silent rank), and the server's progress status. `rank` selects one rank's entry. On one rank's capture or evidence file it answers with an error that says so.

When the incidents span several replies, follow `pagination.next_call` until it is null. The cursor keeps your rank selection. Each list present has its own `offset`, `returned`, `total` and `remaining` in `pagination`, under `incidents`, `rank.incidents` or `rank.last_report.incidents`. A list may be empty on a page while another continues. Keep the last report separate from current incidents. If the source or incidents change, start again without the cursor.

A rank whose report is not current is unknown. Say which ranks are unknown, with the reason each report state gives.

In `list_incidents` on a run folder, the incidents are grouped across ranks, and `rank` keeps one rank's. Ranks are put in one group when their incidents have the same kind, step and names; a group does not mean their numbers agree. When `numbers_differ` is true, the numbers shown are one rank's, and the answer says which.

## What was checked over the ranks

For a run folder, `kinds` (in `get_all_ranks_status` and `list_incidents`) is about the whole run, and is read like this:

- It counts judged ranks only. `kinds.judged_ranks` names them, and `kinds.ranks_not_counted` names the ranks that are not judged. Nothing in `kinds` says anything about those: never write that a kind was checked on a rank listed there.
- A kind takes the value of its worst judged rank. So `kinds.checked` lists the kinds that every judged rank checked with enough history, and only for those does "nothing found" cover every judged rank.
- A kind under `kinds.not_configured` or `kinds.unavailable` may still be checked on some ranks. `kinds.differs_by_rank` names each such kind's ranks by value, for example `"stalled_weights": {"checked": "0", "not_configured": "1"}`. Say it that way: "stalled weights were checked on rank 0 only". When the entry also has `not_enough_history` (or `history_not_stated`), the ranks named there checked the kind but its rule is still warming up on them, so nothing found is not a verdict there either: say "checked on ranks 1-2, without enough history yet". An incident of such a kind stands for the ranks that show it.
- A kind under `kinds.not_enough_history` is short of history on at least one judged rank. `records` is the fewest any judged rank has, and `ranks` names the ranks that are short when not all are.
- One unavailable rank makes the kind unavailable for the run, and the run `degraded`, as for one rank.
- The summary's count line names the same things: "6 of 44 kinds checked on the 3 judged ranks of 4 (rank 3 not judged, so not counted), 1 of them without enough history yet (grad_spike 5 of 13 records on rank 2), 38 not configured, 1 of them checked on some ranks only (stalled_weights on rank 0)".
- When there is no `kinds`, `kinds_not_stated` gives the reason: no rank is judged, or a judged rank's report was written by a server that does not say what it checked. Then nothing is counted for the run, and the summary says "What was checked is not stated". Say so, and do not infer it.
- `per_rank[].kinds` counts each rank's own kinds, those read from its steps.
- The invariant `duplicate_batches` is compared by the judge, and the server's status lists the ranks it compared as `ranks_compared`, whether or not it found a duplicate, so `checked` means every judged rank was compared. A judged rank the judge did not compare, for example right after a server restart, or one whose batches carry no batch hash, makes it `not_configured` and is named under `not_compared_ranks`: do not read that rank as free of duplicates. A status from an older server does not list the ranks compared and its entry has a `note` saying so; then read `checked` as "every judged rank recorded its batches and a status was read", not as proof that every rank was compared. A rank is listed as compared only when it was compared with at least one other, so a run with one rank of batch hashes reads `not_configured`, with the note "one rank observed, zero peers compared": nothing was compared, so never call it free of duplicates.

## Each rank's own lists

- **Each rank's `not_checked`** in a run folder's answers is listed with its ranks, as one rank's is; for a run read from local files it comes from `not_checked_by_rank`. A check not made on one rank is not made for the run on that rank: name the ranks.
- **`modules_not_judged_by_rank`, `starting_state_by_rank` and `parameters_not_judged_by_rank`**, under a kind's entry in `kind_checks` for a run folder, give each rank's list where the ranks differ. The run's own `modules_not_judged` is the union of the ranks' lists, and its `starting_state` gives each router once with the fewest samples any rank gives it.
- **The `_by_rank` blocks** (`skipped_updates_by_rank`, `checkpoint_tensors_by_rank`, `microbatches_by_rank`, `batch_plan_by_rank`, `gradient_trend_by_rank`, `attention_trends_by_rank`, `update_trends_by_rank`, `weight_jumps_by_rank`, `moe_source_by_rank`): one entry `{"rank", <block>}` for each judged rank whose report has the block, unchanged and not added up, listed up to 64 (`<key>_omitted` counts the rest), and with `rank`, that rank's entry only. A rank with no entry has no such block, and a rank that is not judged is in none of them. Each block is read as its own topic says.

## Which rank a drift is attributed to

A replica-drift incident says that the copies of a parameter held by data-parallel ranks differ. It is an invariant. Its `attribution` entries say, for each parameter on its own, which ranks stand apart. Read each entry's `verdict`:

- `attributed`: `outliers` lists the ranks that stand apart from a strict majority. Call them the ranks that differ from the majority. Never call them the faulty ranks: a fault shared by every other rank would name the healthy one.
- `inconclusive`: `why` says why no rank can be named. `two_ranks`: two ranks that differ show a divergence and cannot say which is wrong. `no_outlier`: the ranks spread over the tolerance, but none is far from the median. `no_majority`: no strict majority. Name no rank. Do not pick one yourself, from the numbers, from rank 0, or from another parameter's entry. The drift is still an invariant: an inconclusive verdict is not a clean result.

One step can name different ranks for different parameters. An entry with `by` set to `signatures` is evidence only and raised nothing. A step on which a rank's observation is missing has no attribution at all. A group of one rank is never said to agree: it reads "one rank observed, zero peers compared".

Compact evidence (the file a trigger hands you; the full evidence keeps everything) leaves out the routine entries of `replica.steps` (every rank observed and nothing differing, or a group of one rank), and `compact.replica_steps` counts them: `total`, `kept`, `omitted`, `not_routine`, `around`, `kept_steps`, `observed_steps`. When every gap in the replica kind's `coverage.not_compared` is a group of one rank, it keeps the latest gap of each launch, group and reason, and `not_compared_omitted` counts the rest; `compact.replica_not_compared` gives `listed`, `kept`, `removed` and the full file's `not_compared_omitted`. So a missing step entry or gap in a compact file is not a missing observation: say how many were left out, and read the full evidence if a step that was left out matters. The summary's replica line reads the same from both files.

## A capture that stopped

A rank whose state is `capture_stopped` was not judged after its capture stopped: training went on, the records did not. It is judged on its stored steps and keeps its incidents. Treat the run as `unknown`, never as healthy, and give the reason it carries (`sink_error`, `writer_behind`, `close_timeout`).

- **`capture_stopped.step`** (`get_all_ranks_status`, in `per_rank[]` and in the `rank` entry): the last step of the last write the rank's sink had completed when its capture's stop was told, beside `reason`. It can lag a write that was under way, and a completed write is not one synced to disk or acknowledged by a remote store: never report it as the last step stored or acknowledged. `step` 0 is step 0. `step` null means no write had completed. No `step` key means the sender is older than the key and the step is not known. Keep the three apart.
