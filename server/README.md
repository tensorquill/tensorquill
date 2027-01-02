# tensorquill-server

The ingest server for TensorQuill (the `tensorquill` package), a debugger for PyTorch training runs.
It takes a run's readings over Arrow Flight, or reads the SDK's records folder itself, and writes
partitioned Parquet to local disk. It watches each rank's progress, takes each rank's
report from the Python judge, and serves what it stored over a read-only HTTP API and a web page.
`python -m tensorquill serve` starts it with the judge beside it.

```
pip install tensorquill
tensorquill-server --help
```

The program is no package of its own: the `tensorquill` wheel for each platform below carries it,
and pip puts it in the environment's scripts directory (`bin/` in a virtual environment):

| Platform | Wheel |
|---|---|
| Linux x86_64, glibc 2.17 or newer | `manylinux_2_17_x86_64` |
| Linux arm64, glibc 2.17 or newer | `manylinux_2_17_aarch64` |
| macOS arm64 | `macosx_11_0_arm64` |

On every other platform (Windows, Intel macOS, Alpine and other musl Linux) pip installs the
`py3-none-any` wheel, which holds the Python package alone: the install succeeds and there is no
`tensorquill-server` command. The package still reads records files with its own detectors;
`python -m tensorquill serve` needs the program and says how to build it from the source:
`cargo build --release` in the `server` directory, with `TENSORQUILL_SERVER_BIN` set to it.

**Protocol.** The `tensorquill` package and this program must speak the same protocol number
(`tensorquill-server protocol` prints it; 8 in this version). `python -m tensorquill serve` refuses
a program with another number and says to reinstall `tensorquill`. Streaming works only between equals: a
sender of another protocol is refused with `INVALID_ARGUMENT`, nothing of its batch is stored, and
the sender does not fall back to an older version.

**No detectors in the server.** The detectors run in Python only, in the judge that
`python -m tensorquill serve` runs beside this server: it reads the stored parts, judges each rank,
and hands the server each rank's report and the run's cross-rank object over the judge's intake
("The judge's intake"). A server started without the judge's token stores, watches liveness and
serves, and its run state reads every rank `unknown`, the reason saying that no judge has reported
for it and naming `python -m tensorquill serve`.

## The store

Each attempt's folder holds its training steps as Parquet parts (`part-*.parquet`) and its
scalar-only records as `scalars-*.parquet` objects of their own, which are never read as training
steps. Each rank's folder also holds `incidents.json` (the rank's report from the judge) and
`attempts.json` (the order of attempts that decides which one owns the rank after a restart).
The run's `watchdog.json` says whether each rank is making progress ("Rank states").

Protocol 8 carries optional [pass detail](../sdk/SHARED_PASSES.md) and
[expert slices](../sdk/EXPERT_PARAMETERS.md) in the training row's `extra_json`.
Keep the rank and attempt with each step. A [saved evaluation](../sdk/EVALUATIONS.md)
has its own sequenced scalar row, even when its scalar map is empty. Preserve these
rows and earlier attempts on replay. A late score can change a checkpoint comparison
without changing the training watermark. A repeated step alone cannot identify a save.

The run's `run.json` is the manifest rank 0 sent, merged across restarts and run folders
([how](../sdk/README.md#projects-run-names-and-comparing-runs)). A run folder marks its numerical
settings with a random token and the number of its start (`origin`, `origin_start`). The server
counts each folder's starts once: in `origin_starts` it keeps, for at most 16 folders, the token,
the highest start number counted (`origin_start`) and a short hash of the settings block counted at
that number (`history`). While the stored settings are one folder's own block, the two keys in it
are that record and no `origin_starts` is written. Only the server writes `origin_starts`: one that
arrives in a manifest is dropped, and no size limit removes it. The count of starts is exact when
every folder of the run has had its own token since its first recorded start and the run has at
most 16 folders. A manifest at or below the number counted for its token changes nothing in
`run.json`, whatever else it says, so a copy of a folder that shares its token is counted only
above that number. A number below the starts its own block shows, plus one for each group the
block left out, changes nothing either; as a run's first manifest it is stored, and its folder is
counted as far as the block shows. A manifest without a settings block changes neither the stored
settings nor anything counted. A manifest
without the two keys and one of a seventeenth folder are counted by the time their settings were
read: the server keeps the newest such reading it has counted in `unidentified_read_at_utc`, which
only it writes, settings read later than that add one start, and settings read at that time or
earlier change nothing. The store can then show fewer starts than happened, and with the manifests
the SDK writes never more; the SDK's page says where.

The server records live attempts as it first sees them. For a records file read from a folder or
sent later, the first accepted rows of each session give their order. Known sessions keep their
relative order. To place a new prefix before a known session, the folder reader or SDK may scan
ahead through the rest of the file. On resume, either reader may also check the bytes before the
saved offset in bounded batches. The server checks earlier sessions against ledger receipts so a
replaced file can keep its first line without inheriting a removed session's place.

Upgrade the server first, then the SDK. Use [matching releases](../sdk/README.md#sending-a-run-later)
before uploading history alongside a live trainer. Protocol 8 allows optional `file_replay`,
`file_before`, `file_prefix` and `file_end_attempt` fields to distinguish uploads from live claims,
place sessions and identify the session that ended. A store query can return `prefix_attempts`
to help the sender stop checking the prefix early. Older senders can claim a live rank during
replay. Older servers can accept an upload but misorder sessions after a clock rollback or a
file replacement.

At the store root the server keeps `store.json`, which names the store with a random ID written
once, by the first server to find none. Every acknowledgement carries it, so a sender can tell a
store wiped and made again behind the same address from the one its saved offset belongs to. Do not
copy `store.json` from one store to another. The server creates `store.json` only if it does not already exist.
Beside it, `last-start.json` holds a random ID that every ingest server writes when it starts, which
tells a server whether another has been started on the store since its catalog was last used
("The catalog").

Beside `store.json`, a local store's root holds `ingest.lock`, the lock of its one ingest server
("Starting the server"), and a store fed from a records folder holds `folder/`, the reader's
offsets, and in a default store `source.json`, which names the records folder ("Following a records
folder").

A run has at most 100,000 ranks. A stream, a batch or a heartbeat past that is refused with
`INVALID_ARGUMENT` and nothing of it is stored; the SDK checks the same limit before it streams. A
status names at most the lowest 1,000 missing ranks in `missing_ranks` and counts the others in
`missing_ranks_omitted`. The newest job's declared world size determines which ranks must return.
An earlier job's clean close cannot finish a missing rank. A smaller job can still show an incident
from a rank it no longer needs if that rank's stored report is current.

When the files of both jobs are read from one records folder, or sent from it, after the smaller
job began, the larger job's ranks say the smaller job's size too, from the folder's one run
manifest. They are told by their attempt numbers, the times their sessions began: a rank whose
number is nearer to a session the smaller job replaced than to every session of the smaller job is
left out. The server's clock is never compared with those numbers, so a training host whose clock is
ahead of the server's, or behind it, changes nothing (until Dec 25, 2026 a clock ahead could make a
finished run read stalled). Where the numbers cannot tell, the rank is watched, which is a false
alarm and never a rank of the running job left out: numbers given by hand that do not follow the
sessions' starts, and a killed rank whose host's clock ran ahead of the restarted ranks' by about
half the time between the two jobs or more, still make a finished run read stalled. This was run on
Dec 25, 2026 with a debug build of the server on macOS, on folders read with `--records` and sent
with `python -m tensorquill send`, with training clocks from a day behind the server's to a day
ahead of it.

A run ID started again on more ranks is not told apart in this way. When a new rank's first records
reach the server before those of a rank that was started again, the new rank is taken for a rank of
the earlier job: the run then reads `degraded`, with one or more of the new ranks left out of
`ranks` and named in `missing_ranks`, and a `rank_silent` incident that says they never connected,
also after every rank closed cleanly. That is a false alarm; the stored records and each rank's own
evidence are complete, and the status never reads healthier than the run. It was seen on Dec 25,
2026 with a debug build of the server on macOS: with live senders, with a records folder the server
followed while the job wrote, with `python -m tensorquill send` after the earlier job had been sent,
and with a folder written while the server was down. Starting the larger job under a run ID of its
own avoids it.

Each `restart` entry in `watchdog.json` can include `declared_size` for a size reported before the
first step and `previous_job` for a rank retained from the previous job. A heartbeat can announce a
new attempt before it sends a batch. When needed, `member_attempt` records which attempt joined
the job by sending a batch for that rank. It is `null` if none has joined yet.
An optional `unsized_change` flag remembers an owner change until the new owner reports
a shared world size. A restart during that wait must still account for the other ranks.

The server starts a new job when it observes a separate retry. Older records lack a shared job ID,
so several sessions in one uninterrupted archive cannot show which other ranks joined each session.
The server treats that archive as one upload and may still watch those other ranks.
Processes that share no process group each report a world of one. Beside one of them, a rank whose
new attempt has only sent heartbeats, and which the server first saw no later than that process's
attempt, is watched until its heartbeat goes stale and is then left out; one the server first saw
later stays watched. A one-rank process that dies before its first step leaves the same files as a
larger job retried on one rank, so the two cannot be told apart.

**Durability on local disk.** An acknowledgement follows the part that holds its rows. On a local
store the server syncs every object it writes, and the folder that holds it, to the disk before the
write returns. `--no-fsync` turns that off, which is faster and can lose acknowledged rows at a
power loss.

## The ledger

For each run, rank and attempt the server keeps a numbered record of what it stored and what it
found, `runs/<run_id>/rank=<r>/attempt=<a>/ledger/<n:020>.json`, `n` from 1. Each entry is created
once, never rewritten or deleted, and written before the acknowledgement of the rows it records. An
entry holds the files stored (`files`: each object's name, kind, first and last step or `seq`, rows
and bytes), the byte ranges of each source file received (`receipts`, by `source_id`), the
`findings`, and its `writer`. Most entries are a delta, holding only what they add; a checkpoint
(entry 1, and then at least one in 256 entries) holds the receipts whole, `totals` and `prev`, the
previous checkpoint. A batch that records nothing new writes no entry. The files the ledger names
are the truth about what an attempt holds.

A **finding** is a record the store does not hold as it was sent:

| Finding | Meaning |
|---|---|
| `conflict` | its key is stored with another hash, place or value |
| `gap` | not stored, though its place lies inside a range received |
| `late` | not stored, at or below the stored steps and outside every range received |
| `unproven` | it cannot be compared with what is stored, or a stored object cannot be read |
| `dropped` | a row of a batch that could not be stored, with the key it lacked |
| `refused` | a row of a batch refused for its rows, which its sender will not send again |

Every record of an acknowledgement is counted in its `verdicts` under `stored`, `replayed` or one
of the first five findings, with `ledger`, the entry written (null when none was). The SDK's README
says what a sender does with them.

Parts written by a sender of protocol 8 and by the folder route carry five more columns:
`record_sha256` (the SHA-256 of the record's line without its newline) and the record's place in
its file (`source_start`, `source_end`, `source_line`, `source_lines`). A replay is compared row by
row with the stored row, value by value. An attempt stored before the ledger is taken as it is: its
first entry lists its parts as `adopted`, with no check of their hashes.

Limits:

- A stored object that cannot be opened makes the rows compared with it `unproven`. It is held so
  until the server is started again or lets the run go.
- A part the ledger names that is deleted from the store is not stored again: a replay of its rows
  is told `gap`, and the sender's `close()` returns False. Nothing of the server's deletes a part.
- A ledger folder that lists its entries but does not let them be read (mode 644, say) when the
  server takes the rank up is taken as empty, and stops that rank until the server is started again.
  One that cannot be listed stops the rank only until it can be. Nothing is acknowledged meanwhile and
  no row is lost.
- Any other error of the store is `UNAVAILABLE`, and nothing is acknowledged on the strength of it.
- Comparing every replayed row costs CPU on a whole-file resend, and each part a batch meets is read
  whole.

## Rank states

The run's `watchdog.json` says, for each rank, whether it is making progress:

| State | Meaning |
|---|---|
| `starting` | no batch stored and no training step shown yet |
| `active` | storing new steps |
| `paused` | it declared a phase other than `train` (from `session.phase`) and its heartbeats go on |
| `silent` | no new stored step for `--silent-seconds`, or its own longer threshold |
| `unresponsive` | its heartbeats stopped while its stream stayed open, as a frozen process's do |
| `reconnecting` | its stream dropped without ending, for up to `--silent-seconds` |
| `lost` | still gone after that |
| `finished` | capture ended. Check `ended.outcome` to see whether the session reported an exception |
| `capture_stopped` | capture stopped while training went on: neither a hang nor finished |

**Severity.** A rank that is `silent`, `unresponsive` or `lost` has a `severity`: `warning`, and
`critical` once it has been quiet for longer than `--critical-seconds`, or than three times its own
silence threshold if that is longer. Before its first training step, a rank that turns `silent` or
`unresponsive`, or has not reconnected since a restart, is `critical` `--critical-seconds` after
`--start-seconds` instead. The status's `critical_seconds` is the value of the flag.

**Pauses.** A paused rank reads `paused` up to `--pause-seconds`, or for as long as its work counter
moves. When the pause ends its silence clock starts again. A pause that hangs is a `warning` first
and `critical` as long after that as a hung training step (10 minutes with the default flags).

**Dropped streams.** A stream drops when its sender closes or resets its connection (a killed
process), and when the sender went away and closed nothing (a host cut off or powered off): the
server sends an HTTP/2 PING on a connection that has had nothing from its sender for
`--keepalive-seconds` (30 by default) and closes it when the PING is not answered within
`--keepalive-timeout-seconds` (20), so such a rank reads `reconnecting` about 50 s after the last
thing its sender sent. A quiet, paused or slow sender answers and keeps its stream.
`--keepalive-seconds 0` turns this off. A rank that was healthy at the drop has no severity for that
time; one that was already `silent` or `unresponsive` keeps its severity, and its entry says what it
was in `stopped_as`. A new step recovers the rank, and a newer attempt that takes the rank starts it
afresh. After a restart of the server every unfinished rank gets a fresh window.

**The end of a rank.** At its own close a sender sends the rank's end on an empty last batch. The
end counts once the stream has ended without error and its rows are stored, and the server writes it
in the rank's entry as `ended`, which the read API gives as JSON text in the rank's `end_state`. A
closed end reads `finished` even when training raised an exception. In the rank's status, look at
`ended.outcome`. A value of `raised` means an exception closed the session. Its type, when recorded,
is in `ended.exception`. A value of `closed` means the session closed without reporting an exception.
If the outcome is `unknown` or absent, you cannot tell how training ended. The run's health verdict
is separate and can be `healthy` even when the outcome is `raised`.
A stopped capture reads `capture_stopped` with its reason and step.
Either end can carry `pinned_flush_fallback: true` when that rank reported falling back from
pinned transfers during that attempt. An absent field leaves the runtime transfer mode unknown.
A stream that declared `end_version` but closed without a readable end counts as dropped
(`reconnecting`, then `lost`). A clean close without that declaration still counts as finished.
`ended` is cleared when a stream of the rank opens again or a newer attempt owns the
rank, is put back when that stream turns out to be an earlier attempt's, and is kept over a restart.
When a rank gives its end, the server starts writing the status before answering the sender.
It waits up to one second. A slower write continues in the background. If the write fails, the
next status pass (`--watchdog-seconds`) can still save the end.

With `--watchdog-seconds 0` the server writes no `watchdog.json`. It saves a clean close in the
optional `end` field of the rank's existing `attempts.json`. The server can also save an end
there during shutdown. On restart, the close counts only if it still matches the owner and the
latest stored step. A newer status takes precedence. Two optional fields help recover a close.
`end.job` records which job the rank joined. `end.after_status_ms` identifies the preceding status
so a server clock change cannot make that status appear newer than the close.

When a run with an existing status reopens while status writes are off, the server leaves an empty
`watchdog-recheck/<run_id>` marker at the store root. At each start the ingest server checks the
marked run's attempt order and latest stored steps, even if its old status says it finished or
was abandoned. The server clears the marker after writing a new status. If removal fails, it
checks the run again at the next start.

**A rank read from a records folder.** With `--records` a rank has no stream: its liveness is its
beat file, judged by this server's own clock. Once no beat has been seen for three of the file's
intervals, and at least 30 s, the rank reads `reconnecting`, and `lost` after `--silent-seconds`. A
killed job therefore reads `lost`, never `finished`. The end marker and the stop notice beside the
records file give the rank's end as a stream's end does. A rank with no beat file, or one the server
cannot read, and every rank of a folder on a network filesystem, has a liveness the server does not
judge: it reads `finished` or `capture_stopped` when the folder says so and `active` otherwise.
Until it ends, its entry says `liveness: "not_checked"` with `liveness_reason`, and the run state
is `degraded` with the reason `liveness_not_checked`.

**Runs let go of.** A run that is finished or abandoned is let go of from the server's memory an
hour after its last status is written; its files stay. News brings the run back with every rank it
named: new rows, a stream, a heartbeat, a withdrawn end marker or a new session's beat file. A run
that comes back reads `run_state` `unknown` until the judge reports on it again, unless the judge's
intake is on: then its current stored reports are taken up again.

**Refused batches.** A batch refused because its key column is missing or of another type is
counted in the rank's `refused_batches` and `refused_batch_keys`. The same bytes sent again are not
counted again for the 16 places a rank remembers; past them the count can be over, never under.

## Starting the server

**Which server ingests.** A server given `--listen`, one given `--records`, and one given neither
`--listen` nor `--http-listen` (the bare `tensorquill-server --store S`, on 127.0.0.1:50051) ingest.
A server given `--http-listen` without `--listen` or `--records` is a viewer: it serves the read API
from the store, binds no Flight port, takes no ingest lock and never writes to the store. A viewer
refuses at start the flags only an ingest server reads, and its catalog is off.

**One ingest server a store.** An ingest server takes an advisory lock on `ingest.lock` at a local
store's root and holds it for its life; a server killed by SIGKILL leaves no lock held. A server
started on a store whose lock another server holds waits up to 10 s for it, so a restart with the
same flags becomes the ingest server while the old process stops. If the lock is still held then,
the server serves the read API read-only when given `--http-listen`, and otherwise stops with one
line saying another server holds the store. A server whose `ingest.lock` is removed or replaced
exits with code 1 within about 12 s; the rows not stored stay with their senders and in the records
files.

The server warns at startup when it cannot enforce the lock. On a filesystem without locks
or across machines on a network filesystem, run only one ingest server per store.

On a store that folds case, run IDs such as `Run` and `run` share a folder, so only one spelling
can write to it. If the server cannot determine whether the store folds case, startup fails.
Retry once the store is readable.

**Rechecking a reopened run.** A `cannot recheck` error stops the ingest server at startup, even
with `--watchdog-seconds 0`. Serving the old status could show an earlier job's finish for a retry.
The server preserves the marker and previous status. Restore access to the named run's files or
repair the damaged file, then rerun the same server command. Enable status writes to refresh the
status and clear the marker.

An unreadable status on an unmarked run still allows startup. With status writes off, an upload
to that run gets `UNAVAILABLE` without an acknowledged offset until the status can be read.

A write to a local store goes into a staging file beside the object (`<object name>#<n>`) and is
renamed into place. A server killed in the middle of one leaves the staging file, which nothing
lists or reads; the next ingest server removes them at start and says how many.

**Ports.** A port in use stops the server at once with one line that names it and the flag that
takes a free port (`127.0.0.1:0`), before anything of the store is made or touched. One port given
to both `--listen` and `--http-listen` is refused at the start.

**Start lines.** A start that fails names the flag and the path it is about and writes nothing on
standard output. The start lines, on standard output, are written once the server serves:
`tensorquill-server listening on ADDR` for Flight, then, with `--http-listen`,
`tensorquill-server http on ADDR` and the read API's URL, and under SSH the tunnel command to run on
your own machine. A port given as 0 is shown as the port taken. Everything else goes to standard
error. Read both streams or send them to a file: a pipe that is open and that nobody reads fills,
and the server's work waits with it.

**What senders' connections may hold.**

- At most `--max-connections` Flight connections are open at once. The server raises its soft limit
  on open descriptors to its hard limit at start and says the cap on standard error. A rank of the
  SDK holds two connections, its stream and its heartbeat, so the cap serves half as many ranks.
  One connection past it is closed as soon as it is accepted and its sender tries again at its
  backoff.
- A connection that has not started HTTP/2 within `--handshake-seconds` (10) is closed.
- A connection has at most 100 streams.
- A message of 16 KiB or more is read only once its whole length fits in one budget across every
  stream, `--receive-mib` (128). Past the budget a new message waits, and one that has waited 10 s
  is refused with `RESOURCE_EXHAUSTED`, which the SDK's sender retries from its offset. A message
  that has its room and then brings less than a 64th of it in 20 s is refused in the same way, so a
  sender that stops in the middle of a message does not hold the budget.
- Once 1,024 acknowledgements wait for a sender to read them, the server reads nothing more of its
  stream until it reads one, and ends the stream with `RESOURCE_EXHAUSTED` when it reads none for 10
  s. The SDK reads them on a thread of its own.

The quota of the rows waiting to be stored (`--quota-mib`, 128) is apart from that budget. It
counts the memory their batches keep, about 2 KB for a batch of one row (some 22 KB when the row
is a line read from a records folder). When the server reads ahead during a store write, the quota
also covers the data and metadata still held. Each unacknowledged row takes another 89 bytes to
recognise it on a retry. When a batch needs the room, the server can forget those rows for a
disconnected sender. A row sent again after that is counted in `rows_not_newer` and stored once.

**Stopping with its parent.** `--exit-with-parent` (Unix) makes the server stop as at SIGTERM (its
last flush stored, every status saying it stopped, the store's lock freed) within about a second of
the process that started it ending. `python -m tensorquill serve` gives it with its own pid, so a
supervisor killed with SIGKILL leaves no server running. A read that never returns, as on a network
mount that stopped answering, keeps the process a few seconds more, however it was stopped.

## Following a records folder

`tensorquill-server --records DIR` reads a folder of the SDK's rank files
(`<run_id>.rank<N>.jsonl`, which the SDK writes to `tensorquill-out/` by default) and stores what a
streaming sender would send for them, so the training job needs no `endpoint=`, and a machine that
only views needs no Python. The folder is never written into. It is listed every second, so a rank
that starts later is taken up. `--records` has no Flight listener and is refused with `--listen`: a
job that streams live and a folder read cannot feed one store. Give `--http-listen` to read what it
stores through the read API.

**The gzip form.** A rank's file in the gzip form, `<run_id>.rank<N>.jsonl.gz` (the SDK's
`compress="gzip"`), is read a member at a time and gives the same lines, rows and counts as the
plain form. A member not yet complete is waited on, as a last line with no newline is; one still not
complete when the rank's end marker or stop notice is there was cut short or damaged, and counts as
one skipped line (`lines_skipped`).

**Two files of one rank.** When two files name one rank, the server reads the one named as the SDK
writes it, the plain form before the gzip one, and lists the other with the reason; the two are
never merged. The followed file stays the rank's until the server stops.

**Files not read.** A file whose name ends in `.jsonl` or `.jsonl.gz` and that is not read is
listed with why: one that names no rank, such as a rank's second session given a file of its own
(`sink=tensorquill.JsonlSink("tensorquill-out/again-0.jsonl")`), which `tensorquill <folder>` and
`tensorquill report <folder>` read; the other of two files that name one rank; a second writer's
`<run_id>.rank<N>.<pid>.jsonl`; a rank of 100,000 or more; and a rank's file whose run ID holds a
character other than letters, digits, `-`, `_` and `.`. A hidden name or a folder that names no
rank is not listed, nor is a file of another ending (the end marker, beat file, manifest, notes).
A listed name is given as the shared cleaner gives it: one that holds a credential or a private
path reads `<redacted:credential>` or `<redacted:private_path>`, and two files whose names read
alike are still two entries. `python -m tensorquill serve` says each listed file once on its own
output (a new file whose name reads like one that has gone is not said again), its name so cleaned
and quoted on one line.

**The store.** Without `--store` the parts go to a store of the folder's own in your cache folder,
`$XDG_CACHE_HOME/tensorquill/stores/<folder name>-<key>`, or
`~/Library/Caches/tensorquill/stores/...` on macOS and `~/.cache/tensorquill/stores/...` elsewhere,
named on standard error at start. The store's `source.json` names the records folder. A store or a
`--catalog` inside the records folder is refused, and so is a records folder inside the store. A
folder that holds only some of a job's ranks (each node wrote to a disk of its own, say) reads
`degraded` and names the others in `missing_ranks` when the run manifest that rank 0 writes
(`<run_id>.run.json`) is among its files, since that gives the job's world size; without it only the
ranks below the highest one found are named.

**Offsets.** Each records file is read from an offset kept in the store,
`folder/<records file name>.json`. The offset moves only once the rows before it are stored, so a
restart resumes each file from its saved offset and stores no step twice. A file whose bytes before
the offset changed (deleted and written again, rewritten in place, cut shorter) is read again from
its start.

**Lines.** Each complete line is converted the way the Python sender converts it, so a folder read
and a file sent with `send_file` give the same store. A line that is not JSON, not an object, or of
another run is skipped and counted (`lines_skipped`). A record whose rank, attempt or step cannot be
stored, a line naming another rank than its file's, and a line longer than 64 MiB are left out and
counted (`lines_left_out`). A last line with no newline waits until its newline is written.

**When ingest refuses.** A line whose rows ingest refuses for their content is left out and
counted. Any other refusal (a busy or failing ingest, a store that does not answer) leaves nothing
out, however long it lasts: the rank waits, says so once on standard error, and tries again after
1 s, doubling to 30 s.

**Progress.** With `--http-listen`, the read API's `/v1/status` shows the reader's progress as
`records`: its ranks and how many have caught up, the bytes present, read and stored, the lines
skipped and left out, the first 50 ranks behind, and the files listed and not read: how many
(`listed`), and the first 50 by name with why (`listed_first`).

**Liveness and ends.** Beside each records file the SDK keeps a beat file
(`<run_id>.rank<N>.beat.json`), and at its close an end marker (`.end.json`) or a stop notice
(`.stop.json`). How the server reads them is in "Rank states" above.

## The read API

`--http-listen ADDR` serves a read-only JSON API over HTTP/1.1 beside Flight, from a store on local
disk. It listens on loopback only (127.0.0.0/8 or ::1); from another machine, reach it over an SSH
tunnel, whose command the server prints when it runs under SSH. `127.0.0.1:0` takes a free port.
Requests must name an allowed host (`localhost`, `127.0.0.1`, `[::1]`, and each `--allow-host NAME`,
such as the name a proxy or a tunnel sends) and carry no foreign `Origin`; every answer refuses to
be framed, and none carries a CORS header. Every path takes `GET` (and `HEAD`), but the judge's
intake:

| Path | Returns |
|---|---|
| `/healthz` | health; `503 store_unavailable` when the store does not answer or its `store.json` is gone |
| `/v1/status` | the server's version, its protocol, the store's ID, the catalog's state, whether the judge's intake is on, and with `--records` the folder reader's progress |
| `/v1/runs` | the runs (`project`, `state`, `limit` from 1 to 1,000, `page_token`) |
| `/v1/runs/{run_id}` | one run. For each listed rank with a report, `report.threshold_group` is the lowest listed rank with matching thresholds, or `null` if the thresholds cannot be used. Compare groups within this response only. |
| `/v1/runs/{run_id}/ranks` | its ranks (`limit` from 1 to 10,000, `page_token`) |
| `/v1/runs/{run_id}/incidents` | the first incident of each kind and category on each rank |
| `/v1/runs/{run_id}/status` | the run's `watchdog.json` |
| `/v1/runs/{run_id}/ranks/{rank}/report` | the rank's `incidents.json`, which holds every incident |
| `/v1/runs/{run_id}/ranks/{rank}/series` | one series (`kind`, `name`, `from_step`, `to_step`, `points` from 5 to 10,000, `attempts`) |
| `/v1/runs/{run_id}/ranks/{rank}/rows` | stored rows (`columns`, `from_step`, `to_step`, `page_size` from 1 to 10,000, `page_token`, `attempts`) |
| `/v1/runs/{run_id}/ranks/{rank}/router` | one router's tokens per expert over steps (`name`, required; `from_step`, `to_step`, `points` from 5 to 2,000) |

A run's `state` is the `summary` of its status, except that an `active` one is given as `unknown`
once its status is older than twice its `refresh_seconds`: its server was killed, or came back and
has not heard of the run, and nothing watches the run for stalls. `/status` gives the status as it
is stored.

`restart[].superseded_rows` in a run's status counts rows by when the server takes them, not by when
they were written: a folder read after a restart places both sessions before any row is kept, so
every row of the older one in that batch is counted; the same run streamed counts none, and it is
not the report's rows rolled back.

**What a read returns.** A series is read whole and returned as at most `points` points (the
buckets' lowest, highest and first non-finite values, with the first and last), `of` counting every
point in range. A page of rows is cut at `page_size` rows or 16 MiB and continues with
`page_token`; it reads only the columns asked for. A run's status and a rank's report are sent as
the store holds them.

**Series of the records' own fields.** Beside the numbers that have a column of their own, a
series' `kind` takes `attention` (`name` `<module>.entropy_share` or `<module>.max_logit`, on probe
steps only), `memory` and `gpu` (`name` a number of the `system` reading's `cuda` or `nvml` part,
such as `allocated`) and `token_entropy` (`name` a router: its mean token entropy over the step).

**A router's counts.** `.../router` cuts the steps in range into columns of whole steps, as few as
fit in `points`. Each column gives each expert's `tokens` and `low` and `high`, the lowest and the
highest share of one step's tokens the expert took there, so an expert starved on one step of a wide
column still shows. A step whose counts are all 0 is counted in `no_tokens` and gives no share. A
column with no step of the router is null, never zeros. A router of more than 4,096 experts is
`422 too_many_experts`.

**Memory and busy answers.** Every read but a summary reserves its estimate from a 64 MiB budget
before it decodes. A request that cannot have a read permit or its share of the budget waits, and is
then `503 busy` with a `Retry-After`. The API serves at most 128 connections; one more is answered
`503 busy` at once (`/healthz` as health) and closed. A client that takes nothing of an answer for
30 s is closed. A connection must send a request's head within 10 s of starting it, and one idle for
5 s between requests is closed.

**Errors.** What the store holds for the path asked and cannot be read is `503 store_unavailable`,
never 500: a run's status, a rank's report, the parts of a series or of a page of rows. The answers that
sum such documents up (the lists of runs, ranks and incidents, and a run's own) take one that is not JSON
as absent and answer `200`, and the server's log names the file; so it does an `attempts.json` that
cannot be read, whose attempts are then taken in numeric order. A listing leaves out a run whose files the
store refuses to give, and is `503` when it is refused every run.

## The page

`--ui` serves a read-only web page from the read API's listener: `http://<ADDR>/`, printed after the
start lines, and by `python -m tensorquill serve --ui` once its judge runs. With no `--http-listen`
it turns on `127.0.0.1:50052`. `--ui` alone is a viewer of the store.

### Investigate an update

Start in **Runs**. Choose the run and check the date of the evidence. A finished capture means recording ended. Check [rank states](#rank-states) for a reported exception or a capture that stopped while training continued. Check the training job's own outcome separately. Compare the steps observed, stored and judged before interpreting a quiet run. A writer may have dropped rows or the judge may still be catching up.

| Where to look | What to check |
| --- | --- |
| Overview & Report | Read the first finding, affected ranks and coverage. Check setup for the launch and attempt. Follow the report's next checks. |
| Curves & Evals | Search the metric catalog by name and check its source, scope and units. Use the layer metrics if setup shows only a preview. Keep the backward objective separate from a logged loss or a later evaluation of an earlier checkpoint. |
| Incidents | Search the detector register. A kind can have a finding and gaps in coverage at the same time. Open the group, then choose a specific occurrence. |
| Model & Internals | Inspect a parameter, a probe or a router. Check the sampling interval and the number of observations behind a distribution. Zero assignments and missing traffic mean different things. |
| Data & Checkpoints | Match the consumed batches, save and restore to the attempt. A save at the same step may be a different checkpoint. Check which components and next positions were verified. |
| Distributed & Performance | Compare rank progress, resource use and timing. Check which process or device was sampled, when and for how long. A host wait cannot tell you how long a GPU was idle. |

For example, open a gradient spike and check the selected rank and attempt. Hover on the incident plot to preview a step. Click to pin it or enter the step in **Step** and choose **Pin**. With the plot focused, use the left and right arrows to move between updates and Enter to pin. Check the value beside the plot and the corresponding row. Zoom changes the displayed range. **Live** resumes following the current attempt when available.

A shared cursor aligns compatible steps. Each trace keeps its own scale. A missing point is a gap, even when another trace has a value there. Compare the norm with loss on that update, then check the next occurrence before deciding whether the spike repeated. A count of detector kinds, a count of incidents and a count of individual occurrences answer different questions.

### When evidence is incomplete

- **No finding.** Check which kinds actually ran and over which ranks and steps. Open the reason for an unavailable check. A disabled collector, an unsupported device, a model with no routers and a missed sample call for different responses.
- **Pending or stale.** Check when the last verified reading arrived. Reconnect the tunnel or restart the service against the same store if necessary. A late training part can invalidate an older judgment even at the same last step. A scalar-only row cannot advance training.
- **An occurrence is unavailable.** Return to current evidence and choose the rank, attempt and occurrence again. A repeated step after a restart does not establish identity.
- **Older recording.** Open the original records with the current SDK and a fresh store. A missing per-call clipping history cannot be recovered from one aggregate norm. A missing device reading cannot establish zero activity. Keep the earlier files. Store layouts and SDK-to-server protocols have separate compatibility limits.

### Keep the investigation local

Use [Local evidence](../sdk/RUN_ON_YOUR_JOB.md#open-the-dashboard) to examine a supplied summary alongside the run. It stays separate from live judgments. Review the aggregate preview before copying. A shared view can identify a run and occurrence. Use **Share this view** when available. Its link omits imported data and free-text searches. Treat even an opaque locator as private. Keep raw records, configuration, sample identifiers, stack traces, dump files and full reports on trusted machines. Hidden or redacted fields cannot establish a match.

The page starts dark by default. The theme button saves the choice in this browser for this origin when storage is available. Changing the theme keeps the current selection.

The page files are compiled into the binary and served at `/` and `/ui/<name>`. Every
request passes the `Host` and `Origin` checks of the read API and is answered with a
Content-Security-Policy that allows nothing but this server. The page asks for every file and every
read relative to its own address, so it works under a proxy's path prefix, and it loads nothing
from the network: its type family (Recursive, SIL Open Font License) and its chart library (uPlot,
MIT) are served from the binary with their licences. Text from a run is put in the page as text
only, never parsed as markup.

## The judge's intake

The detectors run in Python, in a judge outside the server, and the store keeps one writer, this
server. The judge reads the stored parts, judges them, and hands the server what it found over the
read API's listener:

- `PUT /v1/judge/runs/{run_id}/ranks/{rank}/report`: a rank's report, one JSON object in the shape
  of `incidents.json` (`schema_version` 1, `source`, `run_id` and `rank` as in the path, `attempt`,
  `last_step`, `incidents`, `not_checked`, `kind_checks`). It is stored as the rank's
  `incidents.json`, so the catalog, `GET .../report` and `/incidents` read it, and the run state in
  `watchdog.json` judges the rank by it. Keys the intake does not read are kept as given.
  Each incident of a rank's report, served by `GET .../report` and `/incidents`, and each incident of the cross-rank
  object's `replica.batch_plan` and `replica.loss_weighting`, served by the run's `/status`, carries `guidance` where
  the judge can make it: the guidance every reader of the store gives for that incident (the command's `--guidance`,
  `tensorquill report`, MCP's `get_incident`; a reading of every rank words a kind's check as the run's reading), for
  a cross-rank finding made on the judge's own all-ranks view at the time of the report. A rank incident whose kind
  names no attempt is scoped to the attempt the judge found it in, which the readers of the store take back from the
  report for what they make of the incident and nowhere else; the command's reading of a records file, which no
  judge has read, says such an incident names no attempt (`tensorquill report` dates it by the judge's own rule).
  The guidance has `report_freshness` `static_snapshot` and every string of
  the run passed through the shared sanitizer; readers of the evidence leave it out, and a report or object over the
  intake's limit sheds it before anything else; `duplicate_batches`, `replica.replica_drift` and `replica.probe`
  carry none, and a reader makes theirs when it reads.

  For a `non_finite` incident, the Python judge can use a [declared block layout](../sdk/README.md#locate-a-non-finite-gradient-boundary)
  to locate a transition in measured gradient norms. If the layout changes or disappears before the judge
  refreshes the report, both HTTP reads return `null` for that incident's guidance. The same applies when
  a boundary lacks its supporting proof or more than one incident could own it. The rank report also
  returns `null` for a withheld `gradient_boundary`. The incident, severity and unrelated guidance stay available.
- `PUT /v1/judge/runs/{run_id}/cross-rank`: `{"duplicate_batches", "ranks_compared", "replica"}`,
  written into every status of the run, the first of them before the answer. The intake keeps
  unknown keys as given, with one exception. If a comparison uses `$serde_json::private::RawValue`
  as an object key, even in a nested object, the server returns `400` and keeps the last accepted
  comparison. The same text is allowed as a string value.

Each answers `204` when taken, `400` naming the key that is wrong, or the stored run whose folder it
is when the run ID differs from that run's only in the case of a letter on a disk that folds case,
`404` for a run or rank with no stored part, `409` for a report before the one held or ahead of the
store, `413` past 64 MiB and `503` when the store refuses the write. A report must be JSON every
reader of the server reads (valid UTF-8, no lone surrogate escape, no number a double does not hold,
nesting no deeper than 127). One body is handled at a time: another call waits 2 s for it, then `503
busy`.

If a comparison write fails, the server returns `503` and keeps the last accepted comparison in
memory. A disk sync can fail after the new file becomes visible. The server tries to restore the
accepted comparison before replying and retries on the next status pass if needed. Readers can
see the refused comparison until the repair succeeds, and a crash can leave it on disk.

Resubmit a refused comparison after the store recovers. The Python judge retries at the next
judge interval, including after `503 watchdog_disabled`. With `--watchdog-seconds 0`, rank reports
still work, but a comparison cannot be saved until status writes are enabled.

When the intake is on, it loads current stored reports at startup and when a run returns. A run
judged before a restart can still read as judged while the judge is down. If a rank report
cannot be read, the server still updates liveness. It records `reports_unavailable`
and keeps known incidents visible or reports health as `unknown` until the read succeeds. If the
intake cannot load the previous status, the server leaves it untouched to protect the stored
comparison.

**Off by default.** The intake is on only when `TENSORQUILL_JUDGE_TOKEN` holds a token of at least
32 printable characters at the start, and then the server must ingest with `--http-listen`. Every
call needs `Authorization: Bearer <token>` (`401` otherwise; compared in constant time, never
logged) besides the read API's host and origin rules. Without the token a `PUT` on either path is
`404` and nothing else changes.

## The catalog

The read API answers what it can from the catalog, a small SQLite index of the store on this
machine's own disk: `catalog-<store_id>-v6.sqlite3` in the state folder,
`$XDG_STATE_HOME/tensorquill/` or `~/.local/state/tensorquill/`. If that folder is on a network
filesystem, the file goes in `$TMPDIR/tensorquill-<uid>/` instead; if neither is on a local disk,
the server runs without the catalog and says so in one line at start. `--catalog PATH` names the
file yourself, and `--catalog off` turns it off: the read API then answers from the store with the
same bodies.

The catalog is only an index: deleting it loses nothing, also while the server runs (what it can no
longer read there it answers from the store), and the server rebuilds it from the store at the next
start. Version 6 preserves large integers in run manifests, including 128-bit seeds. On the first
start after an upgrade, the server builds a new v6 catalog from the store by default and keeps
the older files for older servers.
If you specify an older catalog with `--catalog PATH`, the server rebuilds it in place.

A stored `watchdog.json` larger than 128 MiB leaves the catalog stale during a build or resync.
The API then reads from the store until a resync succeeds, which can make reads slower.

After a clean stop the next server normally opens the catalog as the last one left it and
does not read the store again, unless another ingest server was started on the store in between, with
`--catalog off`, another state folder or on another machine: it then reads every run again. A store
changed by hand while no server ran is listed as it was. Delete the catalog file, which the start line
names, and the next start rebuilds it.

## License

TensorQuill is licensed under the [MIT License](LICENSE-MIT).
