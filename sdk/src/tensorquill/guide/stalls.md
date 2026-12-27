# Stalls and hangs: what wakes you, compact evidence, lost ranks, odd groups, a victim rank

## What wakes you

You are woken because an evidence file lists a new incident, or because a person asks about a run. A person or the team's own script may start you, or TensorQuill's trigger (`--watch --on-incident` or `--webhook`), which starts you once for each new incident.

The trigger wakes you for an invariant, and for a stall once the server calls it critical: a `job_stalled` or `rank_silent` incident, each an observation, whose `severity` is `critical`. Anomalies and the other observations wake you only if the team asked for them.

When a trigger woke you, pass `get_incident` the `mcp_id` it gave you (`TENSORQUILL_INCIDENT_MCP_ID`, or `mcp_id` in the document on standard input; it looks like `my-run/rank0/grad_spike@310`). It names its run and ranks, so it needs no `rank` and finds the same incident whatever path the server was started on. Do not pass `TENSORQUILL_INCIDENT_ID`: that is the delivery's id, and `get_incident` refuses it. For a stall the server must have been started on the evidence file in `TENSORQUILL_EVIDENCE`. If the answer has `"result": "original_incident_no_longer_identifiable"`, the stall you were woken for is over or cannot be told from a later one: say so, and do not report `current_stall` as the incident that woke you. You may look `current_stall` up under its own id as a separate incident.

## Compact evidence

The file a trigger hands you is the compact evidence. A router's series read from it says so under `compact`. With the file alone it covers only the steps the file keeps, around each MoE incident, not the run. With the step records beside it, every step's routing is there, and only the flags (`overloaded`, `dead`, `first_flagged_step`) are limited to the kept steps.
Its replica lists are in topic `ranks`.

## Reconnecting and lost ranks

A rank whose `state` is `reconnecting` has lost its connection in the last few minutes. With no `severity` it was healthy when the connection dropped: do not call it stopped, and do not call it healthy either. With a `severity` and `stopped_as` it had already stopped before the connection dropped, most likely a hung process that was then killed: it is still part of the stall.

A sender that went away without closing anything (a host cut off from the network or powered off, a process stopped whole) also reads `reconnecting`, and then `lost`: the server closes a connection whose sender stops answering its keepalive pings, about 50 s after the sender last sent anything at the server's defaults. A stream that ended while the server's answer to it was dropped before its end counts as such a drop, never as a clean finish, unless the rank had already sent its end. Never read such a rank as finished. The evidence cannot tell a host that was cut off or lost power from a process stopped whole: name the ones that fit.

## A critical stall

When a critical stall woke you, it is still an observation and not a verdict. The server saw no new step for a long time; it cannot tell a hang from a long pause or a dead sender. It can tell a rank whose connection dropped and did not come back: then `assessment` is `lost_connection` (also in `TENSORQUILL_INCIDENT_ASSESSMENT`, with the lost ranks in `lost_ranks`), which means the process was most likely killed or crashed, an out-of-memory kill among them, or the network failed, or its host was cut off or lost power. Do not call that a hang; the ranks still connected are most likely waiting for the lost one.

You are woken once for a stall episode, whatever kind it becomes later; a job that steps past the stall, or is started again, and then stalls again wakes you again (a job started again that hangs before it stores a step does too, once its start window has passed; the status then marks its rank `attempt_without_steps`, and the step shown is the earlier attempt's), and the file you are handed is the compact evidence. Read the incident's `assessment`, its `stuck_at` (where each stopped rank's main thread was, and for how long it had not moved) and how long each rank has been quiet, say which of those explanations the evidence supports and which it cannot rule out, and take no action on the job.

## Odd groups

While ranks are stopped, `get_all_ranks_status` may give `stopped_stacks`: the ranks that sent a stack, grouped by where their main thread was, with an odd group named only when one is clearly apart (`verdict` `odd_group`). Report it as where those ranks were, never as the cause (see its `caveats`), and name no rank when its `verdict` is not `odd_group`. The ranks with no stack are listed, not compared.

## A stall from a stopped capture

A stall can come from a rank whose capture had already stopped while training went on. The incident then carries `capture_stopped` (the reason, such as `sink_error`, and how long ago) and `capture_last_step`, the last step that rank's current attempt stored. Say first that its records end there, for that reason, and that the evidence cannot tell whether training itself stalled after that. When `capture_last_step` is null, the current attempt stored no step: name no step, and never an earlier attempt's last one.

## Before you call it a hang

- **The rank that reports a collective timeout is often a victim.** PyTorch's Flight Recorder post, from Meta's fleet, says the first rank to raise the timeout is rarely the cause and almost all timeouts there came from ranks falling out of step.
- **What a stuck collective's record says, by the same post:** a missing rank or a state mismatch points to a CPU-side stall or a code path that differs across ranks (data loading, checkpointing, compilation, an `except` that swallows an error, one rank running out of data early), or a hung GPU kernel; a size or dtype mismatch to wrong arguments; a different collective type or call stack to code paths that differ; all ranks started and none finished to the network. TensorQuill labels a collective with a missing rank a hang, where the post counts it as a desync. Give these as candidates from one company's experience. Do not name the rank that caused a hang from them.
- **A stall's stacks do not include worker processes.** The stacks are the Python threads of the rank's own process. A data-loader worker or a checkpoint writer is a process of its own, so a stall caused there shows only as the main thread waiting.
