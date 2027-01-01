# Setup: starting the server, the runs beside it, errors about a record, W&B or MLflow beside it

## Starting the server

Start the server on one run's evidence. It speaks MCP over stdio and needs the SDK's `mcp` extra (`pip install 'tensorquill[mcp]'`):

```sh
python -m tensorquill.mcp_server PATH
```

`PATH` is one of:

- an `evidence.json` that `python -m tensorquill` wrote;
- a `.jsonl` or `.jsonl.gz` capture that `tensorquill.init` wrote;
- a run folder in a `tensorquill-server` store, `runs/<run_id>`, for a job with several ranks.

Most agent hosts take an entry like this one:

```json
{"mcpServers": {"tensorquill": {"command": "python", "args": ["-m", "tensorquill.mcp_server", "PATH"]}}}
```

Saved reads are offline by default. Measurement queries use the packaged Rust reader. Replies are bounded at 50,000 bytes. For measurement and output calls follow `pagination.next_call` through the final part, as described in `core`.

**Live reads.** Add `--live-port PORT` for a TensorQuill HTTP reader on loopback. Use a `runs/ID` path or specify `--live-run ID`. Only `list_measurements`, `get_measurement`, `list_outputs` and `get_output` switch sources. Other run tools still need local files. Check `live_progress` for omitted ranks and last known values. A new connection tells you nothing about when a rank last advanced.

**Offline exports.** Start `tensorquill-mcp EXPORT --selection FILE` with independent JSON supplied by the operator. Use `list_outputs` then `get_output`. The selection specifies `family` (summary, operations, research, traces or devices), `selected` (run ID, revision and rank windows) and optionally `earlier` occurrences. Never infer these from the export. Restart to change selection. Omit live flags, `--records` and `--runs`.

The server sends its tools' descriptions and a short paragraph of its own. Its `get_guide` tool gives the core page and these topics, with no argument the list of topics; it reads no run, so its answer carries no run state, `freshness` or `not_checked`. Put the core page (`AGENT_INSTRUCTIONS.md`, the same text as the topic `core`) in the agent's instructions too.

"Beside it" is the folder `PATH` is in, or for a run folder the store's `runs/` folder. Add `--runs FOLDER` to the command to name another folder of local files or another store. The two tools take run IDs and names found there, never a path.

## What the tools pass on

Each key is in an answer only where the evidence has it, and a rare block that a topic explains carries a `note` that names that topic. Each router's expert load (`expert_load`, and `expert_load_by_rank` for a run folder) is in the evidence file that `python -m tensorquill` writes for a capture or run folder (with `--rank all` for a run folder's group and its ranks), and `get_expert_load` gives that block. Reading it is not changing it.

`<redacted:private_path>` or `<redacted:credential>` in an answer or an error stands where the run recorded a private path or a secret, `<redacted:unparseable_uri>` where it recorded a URL that cannot be read as one, and a URL is shown without its credentials and query. Everything after a private path in the same text goes with it, the sentences after it too, a path of the server's own there too, and a query goes without a mark. The server shows no more of it, and a series whose name was replaced cannot be asked for by the mark.

## When a tool answers with an error about a record

Every record needs a `step`. It and any `rank` or `attempt` given must be nonnegative integers within their column bounds (at most `2**63 - 1` for `step` and `attempt`, `2**31 - 1` for `rank`). Training steps use `schema_version` 0 or 1 or omit it. Version 2 is reserved for scalar-only records. It requires `"record": "scalars"` and a nonnegative signed 64-bit integer `seq` (0 through `2**63 - 1`). These points stay with their attempt and never advance the training step watermark.

If a record breaks these rules, a tool that reads records answers with an error that names the field, the value and the place, such as `attempt is 1.0 at run.rank0.jsonl, line 4: tensorquill reads an integer of 0 or more` (for a value past its column's bound the reason ends "that Int64 holds", or "that Int32 holds" for `rank`). Nothing of that input is judged. Report the error as written. You have no health verdict for the run. Do not try to read the rest of the file yourself, and do not change the file. `list_runs` still lists such a run, with no evidence.

## With a W&B or MLflow MCP server beside TensorQuill

Your host may also connect the team's own W&B or MLflow MCP server. The two hold different things: TensorQuill has the step, the layer or parameter and the incident; the tracker has the run's full curves, its hyperparameters and its sweeps. They are joined by the run ID and by nothing else. TensorQuill shares no credentials with the tracker and makes no call to a tracker: when the job starts, it reads the ID of the tracker run its own process has open, once, and writes its records under that ID.

1. **Find the incident in TensorQuill first**, in the order of investigation of the core page: the step, the layer or parameter, the kind and its class come from `list_incidents` and `get_incident`, never from the tracker.
2. **Read the scalars recorded on the incident's step.** `get_incident` gives them under `incident.scalars`: each value the job logged to TensorQuill at that step, with `median_before`, the median of the earlier values. `get_series` with a scalar's name gives its curve as TensorQuill recorded it. An incident with no `scalars` had none logged to TensorQuill at its step: that says nothing about the loss.
3. **Only then, and only if you need more, ask the tracker.** Full validation or benchmark curves, the hyperparameters, or a comparison across a sweep are the tracker's. Query its MCP server by the exact run ID, and only when the run ID came from that tracker (below).

**Where the run ID is.** In the tools' answers: `source.run_id` in `list_incidents`, `get_incident` and `get_all_ranks_status`, and `run_id` in each row of `list_runs` and each run of `compare_runs`; `get_series` does not carry it. In the evidence file and the compact evidence: `run_id`, and `run.run_id` beside the run's `project` and `name`. From the trigger: `TENSORQUILL_RUN_ID` in the command's environment, and `run_id` in the document on its standard input.

**Where it came from.** Only the run manifest says: `run_id_source` in `<run_id>.run.json`, the file beside the capture and its evidence files, or in `runs/<run_id>/run.json` in a server's store. No tool answers with it and no evidence file holds it, so read that file (and do not change it). The `source` in a tool's answer is something else: where the evidence was read. So is a run's `source` in `list_runs`: where the run is kept, `local` or `store`. Neither says where the run ID came from. `run_id_source` is one of these words:

- `wandb`: the ID of the W&B run the job's process had open (`wandb.run.id`). Query the W&B MCP server by it. W&B finds a run by its entity, project and ID, and an ID is unique only within one project. TensorQuill records no entity, and the run's `project` is the W&B project only when the job gave `tensorquill.init` none. Take the entity and project from a person or from the W&B server's own setup; if you cannot tell which project, or the ID is in more than one, say so.
- `mlflow`: the ID of the MLflow run active in the job's process. Query the MLflow MCP server by it.
- `env`: the MLflow run ID in the job's `MLFLOW_RUN_ID` environment variable. Query the MLflow MCP server by it.
- `explicit`: the job's code gave the run ID to `tensorquill.init`. It is a tracker's ID only if that code gave one (as with `run_id=wandb.run.id`). You may look it up by that exact run ID, scoped as above; if the tracker has no run with it, the run has no tracker run you can name, and a run found with it is that run only as far as the job's code says so.
- `launcher`: torchrun's rendezvous ID (`run-<TORCHELASTIC_RUN_ID>`) or SLURM's job ID (`run-slurm<job>`, with `.<step>` when the job has a step ID). It will not match a tracker run.
- `generated`: made by TensorQuill when nothing else named the run, `run-<UTC time>-<6 hex digits>`. It will not match a tracker run.

A job of several ranks under `torch.distributed` writes every rank under rank 0's run ID and source, unless a rank could not get them from rank 0; that rank warned and wrote under an ID of its own.

When the source is `launcher` or `generated`, when there is no manifest or you cannot read it, or when the tracker has no run with the exact run ID, say in the diagnosis that which tracker run this job was is not known from the evidence, and do not guess: do not pick a tracker run by the run's `name`, its start time or an ID that looks close, and do not work out the source from the ID's shape. The `name` and `project` are TensorQuill's labels; they may be the tracker's or what the job gave `tensorquill.init`, and a name may repeat. A project only narrows where to look; only the exact run ID is matched.

When you read the tracker:

- Only read from the tracker. Do not log to it, tag, note or change its runs, or make a report or anything else in it.
- Send it the run ID alone. TensorQuill's numbers, layer and parameter names and evidence stay with you.
- A TensorQuill `step` is TensorQuill's own step number, not the tracker's step. Do not assume the two axes agree; say which axis each number you cite is on.
- In the diagnosis, mark each number from the tracker as the tracker's, with the call that gave it.
