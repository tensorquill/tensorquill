# not_checked entries: what each leaves unjudged, and what kind_checks adds to kinds

Each entry gives the reason its check was not made. An entry this topic does not name is read by its `check`, `reason` and any `kinds` alone. A note `not_checked: 10 of 128 items shown` means the answer's list of checks not made held 128 and 10 of them are listed, never fewer than eight; where `get_series` had cut that list already, `not_checked_omitted` counts every entry left out, those it cut and the 118 the note leaves out. The entries of a batch plan and of the update checks (`clip_groups`, `update_pairs`, `zero_lr`) are in topic `updates`; each rank's entries of a run folder in topic `ranks`.

## Gradients that were not read

A `not_checked` entry with `check` set to `gradients` names parameters whose gradient could not be read. The run is `degraded`, and each kind reads by what it is judged from:

- Only `grad_spike`, an observation, is unavailable for it, because the total gradient norm leaves those parameters out. A spike it reports in the total as read still stands.
- The stalled-weights kind stays as it was for the parameters that were read, and the file's `kind_checks` names the others under `parameters_not_judged`. Never write that those weights were moving, or that they were not.
- The NaN-or-Inf check stays checked for everything that was read.

## Weights whose norm was not read

A `not_checked` entry with `check` set to `weight_norms` names in `parameters` the weights whose norm could not be read at some weight check, with the first `reason` given for each and the `step` of the first such check. The records say so at each such check under `weights_not_read`, an optional map from the weight to the reason, and leave that weight out of `weight_norms`; the norms that were read stay. The reason is `weight norm reduction raised <error type>` or `weight norm reduction would require a host wait`. A capture written before the key existed does not say. The run is `degraded`:

- The invariant `stalled_weights` is unavailable. An incident it reports still stands.
- A weight named there starts its stall count again at the next check that reads it, and `weight_jumps` compares nothing across the refusal. Never write that such a weight was moving, or that it was not.

## Modules the capture could not read

The capture names such a module once in its records (`layers_not_read`). A tool shows this as a `not_checked` entry with `check` `layers`, the `modules` and the `reason`. With `coverage` `partial` the activation kinds are checked on the other modules, and `kind_checks.<kind>.modules_not_judged` names the modules they did not judge. With `coverage` `none` those kinds are unavailable. Never write that a module named there looked fine. A module whose output holds no floating-point tensor (an integer, bool or complex tensor, or `None`) is named there too, with that reason, and the activation kinds were not checked on it. An expert given no tokens on a step is not named there: that step simply has no reading of it.

## Checks that could not look, named since Dec 12, 2026

- A module given by name in `layers=` that no record carried (never called) is named in the same `layers` entry, with a reason that says so.
- A `not_checked` entry with `check` `data_hash` (coverage `partial`) says no record carried a batch hash: `data_stalled` (an invariant) still judged steps that drew no batch, and `kind_checks.data_stalled.reasons_not_judged` is `["same_batch"]`, so never write that the same batch was not drawn again.
- A `not_checked` entry with `check` `starve_traffic` names the `routers` whose every window expected too few tokens an expert to judge starvation: with coverage `none` `starved_experts` (an anomaly) is unavailable, with `partial` it is checked on the other routers and `kind_checks.starved_experts.routers_not_judged` names these. Never write that such a router has no starved expert.
- A `not_checked` entry with `check` `imbalance_traffic` (since Dec 13, 2026) names the top-1 or top-2 `routers` with steps that routed so few assignments (under `9 x (experts - 1)`) that uniform routing would cross the share threshold more often than its three standard deviations claim, with how many such steps in `steps_not_judged` and the fewest and most assignments among them in `assignments`: `moe_imbalance` (an anomaly) did not judge those steps; with coverage `none` it is unavailable, with `partial` it is checked on the other steps and `kind_checks.moe_imbalance.routers_not_judged` names these routers. Never write that such a router was balanced on those steps.

## Routing that was not read

A `not_checked` entry with `check` `moe_routing` names routers the capture recorded with no tokens on every step: their routing was not read. Its `kinds` are the two MoE kinds. While no router was read both are `unavailable` and the run reads `degraded`; with some read they are judged on those. Never write that the experts of a router named there were balanced, or that they were not: say the routing was not read. `moe_unassigned` and `moe_left_out` are 0 (or all zeros) when the check ran and found nothing; when they are absent, the check did not run or the record is older than the fields: that is unknown, not zero.

## Attention that was not read

A check named `attention_not_read` under `not_checked` names attention modules (`modules`, by block, as the attention series names them) whose attention the probe did not read at one probe or more, and attention readers that could not list their modules (`readers`), with why in `reason` and the first such probe's `step`: a reader could not switch the module to PyTorch's call, the module computed a call with its own kernel, a restore raised and the module may still hold what the reader put there, or a reader's `modules` raised. While the entry names no `kinds` the three attention kinds stay checked and list these modules under `modules_not_judged`: what the probe read of a listed module at the other probes is still judged, so an attention incident on a listed module stands as one on any other module does; report it, and say beside it that the module was not read at one probe or more. When the entry names `kinds` the three kinds read unavailable: with `coverage` `none` no module was read; with `readers` a reader could not list its modules, so which modules went unread is not known. An incident raised before stands. Never write that attention in the listed modules was healthy: say it was not read at one probe or more and why.

## What `kind_checks` adds to `kinds`

In `list_incidents`, `get_all_ranks_status` and `get_incident`, `kind_checks` is given only for kinds whose entry has one of these, and says what `kinds` leaves out:

- `stalled_weights.parameters_not_judged`: the parameters whose gradient could not be read, so no stall was looked for on them (the kind is still checked on the rest).
- `<kind>.modules_not_judged`, `starved_experts.routers_not_judged`, `moe_imbalance.routers_not_judged`, `data_stalled.reasons_not_judged` and `moe_imbalance.starting_state`, as above and in topic `incident`.
- `replica_drift.coverage`: how many of the ranks' replica step entries compared fingerprints (`steps`, `compared`), the ranks missing from any (`missing_ranks`), and the latest steps not compared with why (`not_compared`, `not_compared_omitted` the rest).
- `replica_activation_mismatch.coverage`: how many of the ranks' probe steps were compared (`steps`, `compared`, and `evidence_only` for those that could not raise, on a GPU or with a probe batch not read) and the latest not compared with why.
- `note` "one rank observed, zero peers compared" on a cross-rank kind (`duplicate_batches`, `replica_drift`, `replica_activation_mismatch`) that saw one rank and had no other to compare it with, which is why it reads not_configured.

With no `kind_checks`, no kind's entry has any of these. A kind's other notes under `kind_checks` are in the evidence file and in no tool's answer; read them from the file when there is one.
