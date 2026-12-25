//! A watchdog that does not depend on the training process: it notices that a rank stopped
//! making progress from what the server itself receives.
//!
//! Progress is a batch that carries a step above the last one kept for the rank. A resend
//! of old rows is not progress, so a sender stuck resending looks silent. Each rank is in
//! one of five states:
//!
//! - `active`: progress within its threshold. The threshold is the larger of a floor and a
//!   multiple of the rank's own recent time between batches, because a batch holds `every`
//!   steps and slow steps make batches far apart.
//! - `silent`: the stream is open but no progress for longer than the threshold. A hung
//!   process keeps its connection open, so this is what a hang looks like.
//! - `reconnecting`: the stream dropped without ending (a crash, or a network failure) a
//!   short while ago; the sender reconnects within seconds when its process is alive. It says
//!   what the connection is doing, not that the rank is well: see "A stopped rank whose stream
//!   drops" below.
//! - `lost`: it dropped and did not come back for longer than the floor.
//! - `finished`: the stream ended cleanly, as `close()` does.
//!
//! Before a rank's first batch is stored there is no step to count from, and the capture holds
//! `every` steps before it writes any, so a job can hang with nothing stored. Such a rank is
//! `starting`, and that is bounded two ways. Once its heartbeats' work counter has risen while
//! it said `train`, it has taken a training step and the counter is its progress: it is
//! `silent` when the counter has stood still for longer than its threshold. Until then (it is
//! compiling, loading data, in its first collective, or it sends no heartbeat) it is `starting`
//! for `--start-seconds` since its last sign of work, then `silent`, and critical
//! `--critical-seconds` after that. A slow first batch is therefore never a stop while its
//! steps are seen, and a slow first step gets a warning first.
//!
//! The run's summary is `stalled` when no rank is active and some are silent or lost,
//! `degraded` when some are silent, lost or never connected while another is active,
//! `finished` when every rank finished and every rank expected has been seen (inside the grace a
//! rank not seen yet is not called missing, and the run is `active` while it waits for it), and
//! `active` otherwise. The server writes it to
//! `runs/<run_id>/watchdog.json` every few seconds, using its own clock, so a reader sees
//! the verdict as of `written_at_ms` whenever it reads. It can only see ranks that
//! connected since the server started (or, after a restart, were in the status of a run that was
//! not finished or abandoned: see below), plus the missing ranks implied by `world_size`
//! (sent by the SDK) or by gaps below the highest rank seen. A run ID outlives its jobs: the
//! world size is the one the newest attempt says, by when the server first saw it, and the ranks
//! of an earlier, larger job past it are neither listed nor waited for (since Dec 22, 2026; until
//! then the largest size any rank last said stood, and a job started again with fewer ranks read
//! degraded, and stalled at its end, for the ranks it no longer had). A rank of the larger job whose
//! rows were read beside the newer job's run manifest says the newer size too; it is told by attempt
//! numbers alone, as one whose number is nearer to an attempt the newer job replaced than to every
//! attempt of the newer job, and never by this server's clock (since Dec 25, 2026; until then the
//! server's first sight of it was compared with the newest attempt's number, and senders' clocks
//! ahead of the server's kept such ranks in the smaller job, which read stalled). Where the numbers
//! cannot tell, the rank is judged: a false alarm, never a rank of the running job left out. Two
//! such false alarms stay: numbers given by hand one per rank, and a killed rank whose clock ran
//! ahead of the restarted ranks' by about half the time between the jobs or more. Run on Dec 25,
//! 2026 with a debug build on macOS, records folders read and sent, senders' clocks from a day
//! behind the server's to a day ahead (`status.rs`, `left_behind`, has the cases). Where the newest
//! attempt says none, the largest stands. The size a status gives stands for every attempt first seen before
//! it was written: a run taken up from it (a restart, or a run let go of that comes back) is not
//! judged by a rank of the larger job that sends its last rows or a beat only then. The thresholds are not
//! calibrated: set `--silent-seconds` above the longest evaluation or checkpoint pause.
//!
//! # The limit of ranks a run
//!
//! A run has at most [`MAX_RANKS`] (100,000) ranks, numbered 0 to 99,999: the one limit of the
//! server, and the SDK's `MAX_EXPECTED_RANKS`. `ingest` refuses a stream or a heartbeat of a rank at
//! or over it and a batch that names a world size over it, with `INVALID_ARGUMENT` (lane AR-4; until
//! Nov 27, 2026 they were taken, and a world size of 2,147,483,647 made every status of its run walk
//! two thousand million ranks and build a list of about 8 GB). The watchdog holds to the same limit
//! whatever it is given, for a status a store already holds and for any caller: a world size over it
//! is not taken (the status writes none, as for a rank that sent none), and a rank at or over it
//! names no rank below it as expected. A status lists at most [`LISTED_RANKS`] (1,000) missing
//! ranks, the lowest, and counts the others in `missing_ranks_omitted`, a key written only when some
//! are left out; the verdict counts them all. The run state's `ranks_unknown` is listed and counted
//! the same way (`ranks_omitted`).
//!
//! # A stopped rank whose stream drops
//!
//! A rank that reads `silent` or `unresponsive` when its stream drops was already stopped, and a
//! hung process that is then killed is the usual way such a stall ends (wave AH, P1-1, decided
//! Nov 22, 2026; until then it read `reconnecting` with no severity for the whole floor, and a
//! run whose one critical rank had just been killed read `active` with no incident). The stall is
//! kept with the rank (`held`): what it read at the drop, and the start of its quiet clock.
//!
//! - While its stream is dropped the rank reads `reconnecting`, and after the floor `lost`, as any
//!   dropped stream does. Its entry carries `stopped_as` (`silent` or `unresponsive`), and its
//!   `severity` is counted on the clock it had: it does not start again at the drop, so a warning
//!   becomes critical on time and a critical rank is never back at warning.
//! - A `reconnecting` rank with a severity is a stopped rank to every reader ([`is_stopped`]): it
//!   is not counted active in the summary, and the run's `rank_silent` or `job_stalled` incident
//!   goes on listing it. The assessment stays what it was until the rank reads `lost`.
//! - A rank that was not stopped at the drop is `reconnecting` with no severity for the floor, as
//!   before. It is judged as it read at the drop, never by how old its last batch is later.
//! - A stream that opens again changes nothing by itself: the rank is judged by its own clocks,
//!   which only a new step moves (or, before its first batch, its work counter), so it reads
//!   `silent` again at once. A new step recovers it as it recovers any silent rank.
//! - A newer attempt that takes the rank clears it ([`Progress::take_attempt`]).
//! - A server restart does not carry it: every rank that was not finished gets a fresh window
//!   (below), as decided Nov 17, 2026.
//!
//! # A restart does not forget what the server saw
//!
//! Every status also carries `restart`, the clocks a restarted server needs for each rank
//! that the rank list itself leaves out (the recent gaps between batches, which give a slow
//! rank its threshold; the work counter; when the stream last changed; the pauses measured).
//! All times in the file are seconds before `written_at_ms`, so the file says how long
//! something had lasted and not when, and a restart on another host or after a long outage
//! needs no wall clock. At startup [`Watchdog::restore`] reads the file of every run that
//! was not finished or abandoned and takes its ranks up under these rules:
//!
//! - Time the server was not running does not count against a rank. It could not have
//!   delivered anything, and a rank that was active when the server stopped must not look
//!   stalled for the few seconds its sender takes to reconnect. Each clock carries on from
//!   what it read when the file was written (after a SIGKILL that is at most `status_refresh`
//!   before the death, which is forgotten; after SIGTERM it is the moment of the stop).
//! - A rank's stream is gone with the process: every rank that was not finished is restored
//!   as `dropped`, and `reconnecting` for the usual time while its sender comes back.
//! - Every rank that was not finished gets a fresh window from the restart (decided Nov 17,
//!   2026; until then a stopped rank kept the quiet time it had, and the warning's clock with
//!   it, so it could come back `critical` in the first file and fire a trigger before its
//!   sender had a chance to reconnect). No verdict clock starts before the restart: a rank that
//!   has shown no training step has `--start-seconds`, as a new rank has, and one that has
//!   stepped has its own silence threshold (`--silent-seconds`, or its slower cadence), since
//!   its process went on and has only to reconnect and send its next batch. Inside the window
//!   a rank whose sender has not come back is `reconnecting`. After it, it is `lost`, or
//!   `unresponsive` if it was that (its heartbeats had stopped: a frozen process cannot
//!   reconnect, and is not a lost connection), also when the server is restarted again inside
//!   the window; a rank that never stepped is critical
//!   `--critical-seconds` after the window, as one called silent before its first step is. A
//!   sender that comes back is judged from the restart: `active` or `starting` until its window
//!   has passed with no progress, then `silent`, and critical as any rank is. The clocks the
//!   status shows (`seconds_since_progress`, `phase_seconds`, the pauses measured) are kept.
//!   The cost: a hang or a killed job that spans a restart is called later by the time it had
//!   already been quiet, and a stalled run reads healthy for the window.
//! - A run is abandoned when it has no open stream and every rank has been disconnected or
//!   finished for `abandon` (a rank only heartbeats told of: not heard of for as long): it is not
//!   restored and its status is no longer refreshed.
//! - A rank first seen after the last status was written (the server was killed before the next)
//!   is in no status, and its folder is in the store: it is taken up from its order of attempts
//!   and its newest part ([`Watchdog::take_up_stored`]), with its last stored step, as a rank whose
//!   stream went with the process and with a fresh window as every other. So is a run that has no
//!   status at all, unless its newest attempt was first seen `abandon` ago or longer: a run that
//!   old, as one kept by a server with the status file off, is left alone.
//!
//! A status without `restart` (an older server's) is not restored, and the run is watched
//! afresh when a rank connects.
//!
//! The same holds for a server that was stopped and let go on, as a paused container or virtual machine
//! or a process sent SIGSTOP is: what its senders sent meanwhile waits in the sockets, and the first look
//! after it comes before that is read. A server says every second that it runs ([`Watchdog::running`]); once
//! nothing said so for more than [`NOT_RUNNING`], the time since is left out of every clock of every rank, the
//! ones the status shows too, before the next event or look is taken (since Dec 22, 2026; until then the first
//! status called every healthy rank stopped, and critical after a long stop). A rank that was silent stays so,
//! as long as it had been.
//!
//! # A job started again: which attempt owns a rank
//!
//! Each heartbeat names the session's attempt (from Nov 17, 2026; `attempt_seen`), and each
//! stream's batches name the attempt of the process that sends them (`sender_attempt`, from
//! Nov 19, 2026). Both are claims. A rank's attempts have one order, oldest first, kept in the
//! store's `runs/<run_id>/rank=<rank>/attempts.json` and read back at a restart (contract 1,
//! decided Nov 19, 2026; until then attempts were ordered by number, and a late row of an earlier
//! process took the rank back: RS05). An attempt first met in a claim goes after every attempt
//! known; one first met only in rows goes just before the attempt that sent them. The newest owns
//! the rank. Attempt numbers order nothing: a replacement given a lower number by a host whose
//! clock is behind owns the rank because it was claimed later.
//!
//! A new owner is the job started again, seen before the new attempt stores a step: the status
//! shows the attempt at once with `last_step` null and `attempt_without_steps`, its
//! `seconds_since_progress` counted from that beat, and the rank is
//! judged as one before its first step, from that beat (`starting` for `--start-seconds`, then
//! `silent`, critical `--critical-seconds` later; `reconnecting` for that window while its stream
//! is not open), not from the earlier attempt's last batch. The attempt's first batch ends that,
//! and its first gap is measured from the beat; from then on `last_step` is its own, also below
//! the steps the earlier attempt reached. A beat of the owner (a reconnect) changes nothing. A
//! beat of an earlier attempt (a process still alive) is not taken, and its rows are stored,
//! counted as `superseded_rows`, and never progress. A beat that names no attempt (an older
//! sender) is taken as before, and that sender's attempts are known from their rows, in the order
//! they arrive.
//!
//! A new owner on a rank whose stream had finished is the job started again after a clean end:
//! the rank is no longer finished, but a stream not open yet, `reconnecting` for the start window
//! from that beat and then `lost`, until the new attempt opens its stream (decided Nov 19, 2026).
//! A stream counts for the rank until its first batch names an attempt that does not own it, or
//! until a newer attempt is claimed while it is open; from then its end, clean or not, changes
//! nothing, and its opening is undone: a rank that had finished is finished
//! (`stream_superseded`). On a settled run the server had let go of, the opening brings the run
//! back as a job started again, and that is undone as well once every stream opened on it since
//! has named an earlier attempt: the run is as it settled (`take_up_settled`; until Dec 23, 2026
//! a run given up for good stayed active). A stream that ends before sending any batch names no attempt,
//! and its clean end finishes the rank, as before: the server cannot tell it from the new
//! attempt's own (a sender that waited longer than its hold opens its stream before its first beat).
//!
//! # Capture stopped
//!
//! A heartbeat of the owner attempt that carries `capture_stopped` (contract 3, decided Nov 19,
//! 2026) says the session stopped capturing while training may go on: its work counter stands
//! still from then on. The rank reads `capture_stopped`, with no severity and no progress
//! incident, while its beats are fresh or after its stream closed cleanly; it is never `finished`.
//! Beats that stop with the stream open are `unresponsive`, and a dropped stream with no beat since
//! is `reconnecting`, then `lost`, as for any rank; a stream that opens again after a restart waits
//! for its beats from the restart. The stop and its reason are in the rank's entry
//! in every state, survive a restart, and go only when a newer attempt owns the rank. A run whose
//! ranks are all stopped or finished reads `capture_stopped`; with another rank active, `degraded`.
//!
//! The beat also says the step of the last write to the sink the session knew had completed when it
//! noticed the stop (`capture_stopped_step`, `DETECTOR_RULES_CONTRACT.md` part 7): the entry's
//! `capture_stopped` holds it as `step`, beside `reason`, kept with the reason and over a restart. It is
//! not the last step trained, and can lag by a block whose write was in flight at the notice. Step 0 and
//! null (no completed write known) are different values, and a beat from a sender older than the key
//! gives no `step` key at all, which says nothing of the step.
//!
//! # Dropped rows
//!
//! Rows the ingest drops because a key of theirs is null (RS10) are counted per rank in the rank's
//! entry of its own run's status, once there is one: `dropped_rows`, the total, and
//! `dropped_row_keys`, by the first null key of each row, with the rows whose `schema_version` is
//! not one the server reads under `unsupported_schema_version` (from Nov 20, 2026), and the rows of
//! a version 2 record (`record_version` 2) with no `seq` under `seq` (from wave AO). Batches refused
//! whole, because a key column was missing or of another type, are counted beside them:
//! `refused_batches`, the total, and `refused_batch_keys`, by the column; a refused batch that begins (the lowest
//! place of its rows) at or before the furthest one refused for the same column of its source is the same bytes sent again
//! and is not counted again, also after a restart or once its run was let go of and remembered (by column and source,
//! that place is
//! carried in `restart` as `refused_at`, since Dec 6, 2026; until then only the rank's last refusal, its column and
//! claimed end, was, and two different refused batches sent again in turn after a restart were each counted again:
//! 2, 4, 6 after three restarts, in the review of Nov 29). At most `REFUSALS_KEPT` places a rank: a refusal past them
//! is counted and not remembered, so the count can be over, never under. A rank that dropped or refused none has none
//! of these keys, so its entry is as before. The counts survive a restart (in `restart`). They are a count only:
//! no state, severity, incident or run state comes of them. A row dropped and sent again before the
//! server acknowledged it is not counted again; one sent again after (an acknowledgement lost on the
//! way, a restart) is, so the count can be over, never under (decided Nov 20, 2026; until then the
//! count reached only stderr; rows sent again told by the upload proof since Dec 7, 2026,
//! `ingest/proving.rs`).
//!
//! # Rows not stored because their step was not newer (L30, wave AE)
//!
//! A row whose step is not above the highest step kept for its attempt is not stored (the rule
//! that drops a replayed row). Two counts say so, each on the rank's entry and in `restart` only
//! when above zero, so a status that counted none is byte for byte as before (contract section 6):
//! `rows_not_newer`, every such row, counted on arrival, but for a row the server received and has
//! not acknowledged sent again (the same line at the same place, told by the upload proof,
//! `ingest/proving.rs`, since Dec 7, 2026); a row sent again after its acknowledgement or a restart is
//! counted again, and a step that arrived late is not told from it; and `late_steps_confirmed`, the distinct steps
//! among them that the server can prove arrived out of order inside one part: above the highest
//! step kept when that part began, not kept, and not counted before in the part, each counted
//! once, when the part is stored. It is a lower bound: a late step that crosses a part's edge is
//! not in it. The rest of `rows_not_newer` is not classified. No such row is stored.
//!
//! # Scalar-only rows not stored because their `seq` was not newer (wave AL, section 4.5)
//!
//! A scalar-only row (one whose `seq` is not null) is deduplicated by `(run_id, rank, attempt, seq)`:
//! one at or below the highest `seq` kept for its attempt is not stored. `scalars_not_newer` counts
//! them, on the rank's entry and in `restart` only when above zero, as `rows_not_newer` is counted:
//! on arrival, a row sent again after its acknowledgement counted again. Such a row is never progress and never in
//! `rows_not_newer`, which counts step rows only.
//!
//! # A rank's end on its stream (the folder route's page, section 9)
//!
//! A sender of the end message says `end_version` on every batch of its stream and, at its own close,
//! sends the rank's end as `rank_end` on the metadata of an empty last batch ([`RankEnd`]): closed, closed
//! by an exception (with the exception's type), or capture stopped (with the reason and the last step
//! committed, or null). The end counts only once the stream's input has ended without error and what it
//! held is stored; it is written in the rank's entry as `ended`. A closed end reads `finished`; a
//! capture stopped reads `capture_stopped` with its reason and step, as a stop beat says it, also when
//! every beat that said so was lost. A stream that declared the version and closed cleanly with no end
//! (or with one that cannot be read) is a dropped stream, `reconnecting` and then `lost`, with `ended`
//! `{"state": "without_notice", "seen": "clean_close_without_end"}`. A clean close from a sender older
//! than the end message (no `end_version`) reads `finished` with no `ended`, as before, and a stream that
//! ends in an error is no end, as before. An end that came on a stream whose input ended without error is
//! the rank's at once, even while an older connection of the rank is still counted, and that connection's
//! later end, in an error or not, does not unsay it. `ended` is cleared when a stream of the rank opens
//! again or a newer attempt owns the rank, and is kept over a restart. A rank that never had one has no
//! key.
//!
//! Every way a newer attempt comes to own a rank (its claim in a beat or a stream's first batch, a folder's end
//! or the store's order at a restart, or its rows arriving first) goes through one place,
//! `Progress::leave_earlier_attempt`: the earlier attempt's capture stop, stall and end go, and a rank that had
//! finished is open again.
//!
//! # A rank read from a records folder (the folder route's page, sections 2.2, 5.3, 5.4 and 6)
//!
//! A rank whose rows come from a folder (`--records`) has no stream: its liveness is its beat file. The
//! folder reader hands the watchdog each look at it ([`Watchdog::folder_beat`]). A beat is a change of
//! the file's `(attempt, beat)` seen at a look, timed by this server's own monotonic clock; the first
//! look at a rank the server holds nothing of counts as one (a rank taken up from a status, at a restart
//! or when its let-go run comes back, has the pair it last saw, timed from then), and no time inside the
//! file or of the file is ever read. A beat is
//! a heartbeat (its phase, work counter, attempt as a claim and capture stop are taken as a heartbeat's
//! are), and the rank is judged as a rank with an open stream. Once no beat has been seen for the
//! heartbeat's window (three of the file's intervals, and at least 30 s, or half the floor if that is
//! shorter: `stale_after`), the beat is stale: the rank is a stream that dropped at that moment,
//! `reconnecting` and, after the floor, `lost` (a killed job reads `lost` within the floor plus that
//! window after its last beat, never `finished`). A beat seen again opens it again. The folder's end
//! (an end marker, a stop notice) is given as the stream's is ([`Watchdog::folder_end`]), and withdrawn
//! when the reader finds it no longer matches the file, which starts every clock of the rank at the
//! withdrawal, as a restart does; a beat of the same attempt seen after it leaves the rank ended. A rank whose liveness cannot be judged (no beat file, or a records folder on a network
//! filesystem: [`Watchdog::folder_liveness`]) reads `finished` or `capture_stopped` when the folder says
//! so and `active` otherwise, never `silent`, `reconnecting` or `lost`, its stream shown `open` and its
//! reason kept in `restart` over a restart; until the folder says it ended,
//! its entry says `liveness: "not_checked"` with `liveness_reason`, and the run state has a `degraded` reason,
//! `liveness_not_checked`, naming `rank_silent` and `job_stalled`. The lines the reader skipped and
//! left out are on the entry as `lines_skipped` and `lines_left_out`, totals as the reader keeps them,
//! only when not zero. None of these keys is written for a rank whose rows come over a stream.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(test)]
use serde_json::json;
use serde_json::Value;

use crate::lock::locked;
use crate::storage::AttemptOrder;

mod progress;
use progress::{ago, later, pauses_of};

pub use progress::{liveness_reason, FolderBeat, Pauses, RankEnd, RankState, StoppedAt, Stream, StreamClose};

mod let_go;
pub use let_go::{let_go_ranks, LetGo};

mod status;
pub use status::{run_status, status_key};

mod run_state;
pub use run_state::{
    incident_class, incidents, is_stopped, run_state, run_state_with_intake, with_classes, RankReport,
};

/// The most ranks a run has that this server takes: ranks 0 to 99,999, and a world size of at most
/// 100,000 (see the module notes). The SDK's `MAX_EXPECTED_RANKS` is the same number.
pub const MAX_RANKS: i32 = 100_000;
/// The most rank numbers a status lists in `missing_ranks`, and the run state in `ranks_unknown`:
/// the lowest; the others are counted (`missing_ranks_omitted`, `ranks_omitted`).
pub const LISTED_RANKS: usize = 1_000;

/// A world size this server takes from a sender: at most [`MAX_RANKS`]. A batch that names a larger one is
/// refused; one that names a world size below 1 is stored, and the watchdog uses that world size for nothing
/// ([`world_size_used`]).
pub fn world_size_taken(world_size: i64) -> bool {
    world_size <= i64::from(MAX_RANKS)
}

/// A world size the watchdog counts ranks by and writes in a status: 1 to [`MAX_RANKS`]. Any other (over the
/// limit, zero or negative, from a sender or from a status a store already holds) is read as none: the status
/// writes none, as for a rank that sent none.
pub fn world_size_used(world_size: i64) -> bool {
    (1..=i64::from(MAX_RANKS)).contains(&world_size)
}

/// A rank this server takes: 0 to [`MAX_RANKS`] - 1.
pub fn rank_taken(rank: i64) -> bool {
    (0..i64::from(MAX_RANKS)).contains(&rank)
}

pub const DEFAULT_SILENT_FLOOR: Duration = Duration::from_secs(300);
pub const DEFAULT_SILENT_FACTOR: f64 = 5.0;
pub const DEFAULT_CRITICAL: Duration = Duration::from_secs(900);
pub const DEFAULT_PAUSE_LIMIT: Duration = Duration::from_secs(1800);
/// How long a rank that has shown no training step may stay `starting` (see `WatchdogConfig::start_limit`).
pub const DEFAULT_START_LIMIT: Duration = Duration::from_secs(1800);
/// A run with no stream open and nothing heard for this long is given up (see `WatchdogConfig::abandon`).
pub const DEFAULT_ABANDON: Duration = Duration::from_secs(72 * 3600);
/// A rank is critical after this many times its own silence threshold, if that is longer than
/// the configured critical time, so a slow rank still gets a warning first.
const CRITICAL_THRESHOLDS: f64 = 3.0;
pub const DEFAULT_WATCHDOG_INTERVAL: Duration = Duration::from_secs(10);
/// How often a server says that it runs ([`Watchdog::running`]).
pub const RUNNING_EVERY: Duration = Duration::from_secs(1);
/// A server that has not said that it runs for longer than this was not running. Well over [`RUNNING_EVERY`], so that a
/// busy machine's late timer is not taken for a stop.
pub const NOT_RUNNING: Duration = Duration::from_secs(5);
/// The phase a rank is in until it says otherwise.
pub const TRAIN: &str = "train";
/// A heartbeat is stale after this many of its own intervals, and never sooner than `HEARTBEAT_MIN_STALE`.
const HEARTBEAT_STALE_INTERVALS: f64 = 3.0;
const HEARTBEAT_MIN_STALE: f64 = 30.0;
const GAPS_KEPT: usize = 8;

/// The most places a rank remembers of the batches it refused, by column and source (`Progress::refused_at`).
pub const REFUSALS_KEPT: usize = 16;

/// The most phases a rank's pauses, and the run's, are kept under their own names: a sender names its phase, and
/// a sender that names a new one at every beat would otherwise grow the status without bound. The pauses of any
/// further phase are added under [`OTHER_PHASES`].
pub const PHASES_KEPT: usize = 16;

/// The name the pauses of the phases past [`PHASES_KEPT`] are added under, counted, summed and the longest kept
/// as for any phase. A phase a sender names so is added to them.
pub const OTHER_PHASES: &str = "(other phases)";
/// The longest reason a capture-stopped heartbeat keeps, as `phase`.
const CAPTURE_REASON_CHARS: usize = 40;

/// This host's clock in Unix milliseconds, for `first_seen_ms` (read by people, and to tell how old a run with no
/// status is, whether a rank was first seen since a status was written, and which of a run's jobs is its newest; the
/// attempts of a rank are never ordered by it).
fn epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as i64)
}
/// The most a restored phase age and a restored counter age can differ by when they were one
/// instant: half a tenth (the phase's rounding) and half a thousandth (the counter's).
const PHASE_ROUNDING: f64 = 0.051;

/// A silence factor the watchdog can use (`--silent-factor`): 0, which leaves the floor alone, or a
/// finite number above 1. At 1 or below, a rank whose floor is shorter than its own usual time
/// between batches is called silent before its usual next batch, at every batch; a negative
/// number or NaN leaves the floor alone, as 0 does, without saying so; and `inf` makes every rank
/// with a cadence never silent and never critical. Until Nov 19, 2026 any number was taken (RS15's
/// open part).
pub fn check_silent_factor(factor: f64) -> Result<f64, String> {
    if factor == 0.0 || (factor.is_finite() && factor > 1.0) {
        return Ok(factor);
    }
    Err(format!(
        "{factor} cannot be used: give 0 (the silence floor alone) or a finite number above 1 \
         (at 1 or below, a rank would be called silent before its own usual time between batches)"
    ))
}

#[derive(Clone, Copy, Debug)]
pub struct WatchdogConfig {
    pub silent_floor: Duration,
    /// 0, or a finite number above 1: see [`check_silent_factor`], which the binary applies.
    pub silent_factor: f64,
    /// A stopped rank quiet for longer than this, or than `CRITICAL_THRESHOLDS` of its own thresholds if that is
    /// longer, is `critical`; until then it is a `warning`. The status gives it as set, in `critical_seconds`.
    pub critical: Duration,
    /// A pause (a phase other than training) with no sign of work counts as a suspected hang
    /// after this long. A pause whose work counter moves is not limited.
    pub pause_limit: Duration,
    /// Before its first stored batch, a rank whose work counter has shown no training step (it
    /// is compiling, loading data, in its first collective, or sends no heartbeat) is `starting`
    /// for at most this long since its last sign of work, then `silent`: a warning, and
    /// critical `critical` later. A rank whose counter shows steps is judged by the counter.
    pub start_limit: Duration,
    /// A run with no stream open, whose ranks have all been disconnected or finished for this
    /// long, is abandoned. Zero never gives a run up.
    pub abandon: Duration,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        Self {
            silent_floor: DEFAULT_SILENT_FLOOR,
            silent_factor: DEFAULT_SILENT_FACTOR,
            critical: DEFAULT_CRITICAL,
            pause_limit: DEFAULT_PAUSE_LIMIT,
            start_limit: DEFAULT_START_LIMIT,
            abandon: DEFAULT_ABANDON,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Progress {
    phase: String,
    phase_since: Instant,
    last_heartbeat: Option<Instant>,
    heartbeat_interval: f64,
    /// The work counter the rank last reported (steps committed plus evaluation batches), and
    /// when it last moved.
    work: Option<i64>,
    work_moved: Instant,
    /// The counter rose while the rank said it was training: it has taken a training step.
    /// Until its first batch is stored, the counter is then its progress.
    stepped: bool,
    /// Seconds per unit of work at the counter's last few rises in training, before the first
    /// stored batch: the time since the counter last moved (the first time, since the rank was
    /// first seen) over how far it rose. All there is to judge a slow job by until a batch arrives.
    step_seconds: VecDeque<f64>,
    /// Where the process's threads were at its last heartbeat, when its work had stood still
    /// long enough for it to say (see `Heartbeat` in the SDK). Kept after the heartbeats stop.
    stack: Option<Value>,
    pauses: BTreeMap<String, Pauses>,
    created: Instant,
    attempt: i64,
    last_step: Option<i64>,
    /// `last_step` was read from the store (`Watchdog::stored_step`), not taken from a batch this server
    /// stored: the rank has made no progress here yet, and is judged as a rank with no batch (`no_batch`)
    /// until a batch of its own brings a new step.
    stored_only: bool,
    last_progress: Instant,
    last_change: Instant,
    gaps: VecDeque<f64>,
    open_streams: usize,
    stream: Stream,
    /// The world size last said by a batch of an attempt that owned the rank then, and that attempt.
    world_size: Option<i32>,
    sized_by: Option<i64>,
    /// The owner observed sending a batch and the retry it joined. An order can name many
    /// historical attempts without the server having watched any of them participate.
    member: Option<i64>,
    joined: u64,
    /// The owner replaced a member of the current job with a batch that said no size: whether
    /// that started a retry is known only when a later batch of the same owner says one.
    unsized_change: bool,
    /// The owner this server itself saw take the rank from an owner it knew: one no status
    /// written before could have left out, whatever the clocks say.
    returned: Option<i64>,
    /// When the status this server took the rank up from was written (its `written_at_ms`, this host's clock), 0 for a
    /// rank taken up from none.
    status_ms: i64,
    /// After a restart, when the server took the rank up. No verdict clock starts before it (see
    /// `from`): the rank has a fresh window, as a rank seen for the first time has. The clocks the
    /// status shows (`seconds_since_progress`, `phase_seconds`, ...) are kept as they were.
    restarted: Option<Instant>,
    /// After a restart, until the rank's stream opens again: when its fresh window ends, and the
    /// verdict it had then. Inside the window a rank with no stream is `reconnecting`; after it,
    /// one that was `unresponsive` stays so (a frozen process cannot reconnect, and is not a lost
    /// connection), and any other is judged as a dropped stream is. Its entry reads `reconnecting` until then, so the
    /// carry says it for a server restarted again inside the window (`before_restart`).
    fresh: Option<(Instant, RankState)>,
    /// A new attempt of the job, seen in the process's heartbeats, that has stored no batch yet:
    /// since when. Until its first batch the rank is judged as one before its first step (the
    /// start window), not from the earlier attempt's last batch.
    attempt_since: Option<Instant>,
    /// The order of the rank's attempts, oldest first (contract 1): the newest owns the rank. Set
    /// by `Ingest` from the store's `attempts.json` (`load_order`, `set_order`) before it hands
    /// the watchdog a beat or batch that places a new attempt; an attempt the watchdog meets
    /// without it is placed by the same rule.
    order: AttemptOrder,
    /// `order` has been read from the store since this server took the rank up.
    order_loaded: bool,
    /// Rows of an attempt that does not own the rank, received since the server took it up.
    superseded_rows: u64,
    /// Rows dropped for a null key (RS10), by the first null key of each row, and for a version
    /// not read (`unsupported_schema_version`).
    dropped_rows: BTreeMap<String, u64>,
    /// Batches refused because a key column was missing or of another type (RS10), by the column.
    refused_batches: BTreeMap<String, u64>,
    /// By the column refused, then per source (`source_id`, or the empty key for a batch that names none the proof can
    /// read: absent, or not 64 lowercase hex digits), where the furthest batch of the rank refused for that column
    /// begins: the lowest place (start, line) of its rows. At most [`REFUSALS_KEPT`] places, over every column and
    /// source (since Dec 6, 2026: a sender that named a new made-up source in each refused batch grew this, the
    /// status's carry and the let-go copy without bound); a refusal of a column and source not among them is counted
    /// and not remembered, so past the bound the count can be over, never under. Two batches with unreadable sources
    /// share the empty key: the later one at or before the furthest place of the earlier is not counted. A refused
    /// batch that begins at or before it, of the same column and source, is those bytes sent
    /// again (a sender, or a folder's reader, that starts again from an offset before it; the folder reader's put of
    /// a line alone after its batch was refused, from the same first line) and is not counted again, also after a
    /// restart or a letting go, which read it back from the status's `restart` carry (round 7 of lane FR-4;
    /// DETECTOR_RULES part 8, "a batch refused for good is counted once"). Until Dec 6, 2026 only the rank's last
    /// refusal was kept, by its column and end offset: a reader that sent two refused batches again in turn counted
    /// both again, and the folder reader's lines put alone each claimed the end of their gzip member.
    refused_at: BTreeMap<String, BTreeMap<String, [i64; 2]>>,
    /// Rows received with their keys readable and not stored because their step was not above the
    /// highest step kept for their attempt (L30, wave AE): replays and late steps alike, a row sent
    /// again before its acknowledgement not counted again (`ingest/proving.rs`), one sent after it counted again.
    rows_not_newer: u64,
    /// Distinct steps confirmed to have arrived out of order inside one stored part and not stored
    /// (L30, wave AE): a lower bound on the late steps, counted when their part is stored.
    late_steps_confirmed: u64,
    /// Scalar-only rows received with their keys readable and not stored because their `seq` was not
    /// above the highest `seq` kept for their attempt (`WAVE_AL_CONTRACT.md` section 4.5): a replay,
    /// a row sent again after its acknowledgement counted again.
    scalars_not_newer: u64,
    /// The owner attempt's capture stopped (contract 3), its reason, since when the server saw
    /// it, and the step of the last completed sink write it knew of then, as the beat said it ([`StoppedAt`]).
    /// Kept whatever state the rank reads, until a newer attempt owns the rank.
    capture_stopped: Option<(String, Instant, StoppedAt)>,
    /// The stall the rank was in when its stream dropped (wave AH, P1-1): the state it read then
    /// (`Silent` or `Unresponsive`) and the start of its quiet clock. Kept while the stream is
    /// dropped, so the rank's severity and the run's incident outlast the drop; gone when the
    /// stream opens again (the rank's own clocks say the same), at a new step, and when a newer
    /// attempt takes the rank. Not carried over a server restart.
    held: Option<(RankState, Instant)>,
    /// The rank's end (section 9 of the folder route's page), from its stream's end batch or the
    /// folder's end marker or stop notice, or a declared end that did not come. Cleared when a stream
    /// of the rank opens again and when a newer attempt owns it; kept over a restart, from the entry.
    ended: Option<RankEnd>,
    /// A rank read from a records folder: the last beat seen in its beat file (sections 5.3 and 6).
    /// None for a rank whose rows come over a stream, and for a folder's rank before its first look.
    beat_file: Option<BeatClock>,
    /// A rank read from a records folder whose liveness cannot be judged (section 5.4): why.
    liveness_not_checked: Option<String>,
    /// The lines of the rank's records file the folder reader skipped and left out (section 2.2), as
    /// totals.
    lines_skipped: u64,
    lines_left_out: u64,
    /// A stream of the rank was opened on this server (`Watchdog::open_with_no_stream`). Not carried.
    stream_seen: bool,
    /// How many of `open_streams` have named the attempt that owns the rank (`Watchdog::owner_streams`). Not carried.
    owner_streams: usize,
    /// What a stream's opening changed on a rank that was finished, or dropped with no stream open, put back when every
    /// stream opened since turns out to be an earlier attempt's (`Watchdog::stream_superseded`). Gone once a stream
    /// opened since ends or a newer attempt owns the rank. Not carried.
    before_open: Option<BeforeOpen>,
}

/// A rank's stream as it was before one opened ([`Progress::before_open`]).
#[derive(Clone, Debug)]
struct BeforeOpen {
    stream: Stream,
    last_change: Instant,
    fresh: Option<(Instant, RankState)>,
    held: Option<(RankState, Instant)>,
    ended: Option<RankEnd>,
    /// The owner's streams still counted that were open then: connections of a finished rank whose end came on another
    /// one (half open after an outage, until the server finds them dead). One that had named no attempt is not among
    /// them: it can be an earlier attempt's.
    owner_streams: usize,
}

/// The last beat seen in a rank's beat file, and when, by this server's clock.
#[derive(Clone, Copy, Debug)]
struct BeatClock {
    /// `(attempt, beat)` of the last look: a look with another pair is a beat.
    last: (i64, i64),
    seen_at: Instant,
}

type Key = (String, i32);

/// What the store holds of a rank no status names ([`Watchdog::take_up_stored`]).
#[derive(Clone, Debug)]
pub struct StoredRank {
    pub rank: i32,
    pub order: AttemptOrder,
    /// The attempt of its newest part and the last step the part's name gives, none with no part stored.
    pub newest: Option<(i64, Option<i64>)>,
}

#[derive(Default)]
struct Job {
    // Count observed replacements, so separately stored ends can name the same job.
    retry: u64,
    changed_at: Option<Instant>,
    restored_ms: i64,
}

struct PendingOrder {
    order: AttemptOrder,
    // A heartbeat can place a new claim before the first event creates the rank.
    prior_owner: Option<i64>,
}

/// Progress of every rank that has connected, shared by the stream tasks and the writer.
pub struct Watchdog {
    config: WatchdogConfig,
    ranks: Mutex<HashMap<Key, Progress>>,
    /// Locked after ranks, only on restore, owner changes and eviction.
    jobs: Mutex<HashMap<String, Job>>,
    /// Orders read from the store for ranks not held yet: taken up when the rank is (a beat that
    /// was refused, or a read before the rank's first event, leaves no rank behind). Locked after
    /// `ranks`, never before.
    ///
    /// Both are taken whether a panic poisoned them or not (lane AR-4): a stream's clean-up after a
    /// panic tells the watchdog the stream ended, and a poisoned lock would end every status pass of
    /// every run. A panic inside an event leaves at most that rank's record half changed, until its
    /// next event changes it again; the status is written from it again at every pass.
    pending_orders: Mutex<HashMap<Key, PendingOrder>>,
    status_turns: Mutex<HashMap<String, StatusTurn>>,
    /// When the server last said that it runs ([`Watchdog::running`]), none until it first does. Locked after `ranks`,
    /// never before.
    ran: Mutex<Option<Instant>>,
}

/// Whose turn it is to write a run's status ([`Watchdog::status_turn`]), and when the one written last was made. Held
/// over the write: a status is written by the timed pass and before a caller is told that what it gave is kept, and
/// two writes of one file land in no order of their own, so without it an older status could end up over a newer one.
pub type StatusTurn = Arc<tokio::sync::Mutex<Option<Instant>>>;

impl Watchdog {
    pub fn new(config: WatchdogConfig) -> Self {
        Self {
            config,
            ranks: Mutex::new(HashMap::new()),
            jobs: Mutex::new(HashMap::new()),
            pending_orders: Mutex::new(HashMap::new()),
            status_turns: Mutex::new(HashMap::new()),
            ran: Mutex::new(None),
        }
    }

    /// The server runs at `now`: said every [`RUNNING_EVERY`] by a task that does nothing else
    /// (`Ingest::spawn_watchdog`), so that a longer time without it is one the server was stopped for.
    pub fn running(&self, now: Instant) {
        let _ranks = self.ranks_at(now);
        let mut ran = locked(&self.ran);
        *ran = (*ran).max(Some(now));
    }

    /// The table of ranks for an event or a look at `now`: the time the server was not running until then, if it was
    /// not, is left out of every clock first (see the module notes on a restart).
    fn ranks_at(&self, now: Instant) -> MutexGuard<'_, HashMap<Key, Progress>> {
        let mut ranks = locked(&self.ranks);
        let mut ran = locked(&self.ran);
        if let Some(last) = *ran {
            let stopped = now.saturating_duration_since(last);
            if stopped > NOT_RUNNING {
                for progress in ranks.values_mut() {
                    progress.leave_out(stopped, now);
                }
                *ran = Some(now);
            }
        }
        drop(ran);
        ranks
    }

    /// The run's turn to be written, kept until the run is let go of.
    pub fn status_turn(&self, run_id: &str) -> StatusTurn {
        locked(&self.status_turns)
            .entry(run_id.to_string())
            .or_default()
            .clone()
    }

    /// Takes up the ranks of `run_id` from a status this server (or an earlier one) wrote, as
    /// described in the module notes. `Ok(true)` when the run was taken up, `Ok(false)` when
    /// there was nothing to take: a finished or abandoned run, a status without `restart`, or one
    /// whose every rank is over the limit. All of a run's ranks within the limit are taken up or
    /// none; a rank at or over it is one this server refuses (module notes), and is left out. A
    /// world size over the limit is not taken. A rank that has already connected is left alone.
    pub fn restore(&self, run_id: &str, status: &Value, now: Instant) -> Result<bool, String> {
        self.restore_status(run_id, status, now, false)
    }

    pub(crate) fn restore_status(
        &self,
        run_id: &str,
        status: &Value,
        now: Instant,
        recheck: bool,
    ) -> Result<bool, String> {
        if status["run_id"] != run_id || status["schema_version"] != 1 {
            return Err("not a version 1 status of this run".to_string());
        }
        if !recheck && (status["summary"] == "finished" || status["abandoned"] == true) {
            return Ok(false);
        }
        let (Some(entries), Some(carried)) = (status["ranks"].as_array(), status["restart"].as_array()) else {
            return Ok(false);
        };
        if entries.is_empty() {
            return Ok(false);
        }
        let world_size = status["world_size"]
            .as_i64()
            .filter(|size| world_size_used(*size))
            .and_then(|size| i32::try_from(size).ok());
        let written_at_ms = status["written_at_ms"].as_i64().unwrap_or(0);
        let mut carries: HashMap<i64, &Value> = HashMap::new();
        for carry in carried {
            if let Some(rank) = carry["rank"].as_i64() {
                carries.entry(rank).or_insert(carry);
            }
        }
        let mut restored = Vec::new();
        for entry in entries {
            let bad = || format!("the entry of rank {} cannot be read", entry["rank"]);
            let rank = entry["rank"].as_i64().ok_or_else(bad)?;
            if rank >= i64::from(MAX_RANKS) {
                continue;
            }
            let rank = i32::try_from(rank).ok().filter(|rank| *rank >= 0).ok_or_else(bad)?;
            let carry = carries.get(&i64::from(rank)).copied();
            let progress = carry
                .and_then(|carry| {
                    Progress::restored(run_id, entry, carry, world_size, written_at_ms, now, &self.config)
                })
                .ok_or_else(bad)?;
            restored.push(((run_id.to_string(), rank), progress));
        }
        if restored.is_empty() {
            return Ok(false);
        }
        let mut ranks = self.ranks_at(now);
        locked(&self.jobs).insert(
            run_id.to_string(),
            Job {
                retry: 1,
                changed_at: Some(now),
                restored_ms: written_at_ms,
            },
        );
        for (key, progress) in restored {
            ranks.entry(key).or_insert(progress);
        }
        Ok(true)
    }

    /// How long ago the newest attempt of a run's `stored` ranks was first seen, when that is `abandon` or longer:
    /// a run nobody would be watching any more. Ranks stored before the order of attempts was kept say no time, and
    /// are taken as that old.
    pub fn given_up(&self, stored: &[StoredRank]) -> Option<Duration> {
        let newest = stored
            .iter()
            .flat_map(|rank| &rank.order.entries)
            .map(|entry| entry.first_seen_ms)
            .max()
            .filter(|seen| *seen > 0);
        let age = newest.map_or(self.config.abandon, |seen| {
            Duration::from_millis(u64::try_from(epoch_ms().saturating_sub(seen)).unwrap_or(0))
        });
        (!self.config.abandon.is_zero() && age >= self.config.abandon).then_some(age)
    }

    /// Takes up ranks of `run_id` no status names from what is stored of them (see the module notes on a restart).
    /// `quiet` is how long they have been gone: zero for a server that starts again, which gives them the fresh
    /// window of a restart from `now`. A rank that has already connected is left alone.
    pub fn take_up_stored(&self, run_id: &str, stored: Vec<StoredRank>, quiet: Duration, now: Instant) {
        let since = ago(now, quiet.as_secs_f64());
        let mut ranks = self.ranks_at(now);
        if stored.is_empty() {
            return;
        }
        let mut jobs = locked(&self.jobs);
        let job = jobs.entry(run_id.to_string()).or_default();
        for rank in stored {
            ranks.entry((run_id.to_string(), rank.rank)).or_insert_with(|| {
                let mut p = Progress::stored(rank, since, &self.config);
                if p.omitted_at(job.restored_ms) {
                    // A status groups its current members together again at 1.
                    // An end omitted from it belongs before them, whatever its old number.
                    p.joined = 0;
                } else {
                    job.retry = job.retry.max(p.joined);
                }
                p
            });
        }
    }

    fn with<R>(&self, key: &Key, now: Instant, f: impl FnOnce(&mut Progress) -> R) -> R {
        let mut ranks = self.ranks_at(now);
        f(ranks.entry(key.clone()).or_insert_with(|| {
            let mut progress = Progress::new(now);
            if let Some(PendingOrder { order, prior_owner }) = locked(&self.pending_orders).remove(key) {
                progress.attempt = order.newest().unwrap_or(0);
                progress.order = order;
                progress.order_loaded = true;
                progress.previous_member(prior_owner);
                progress.owner_was(prior_owner);
            }
            progress
        }))
    }

    /// The end of this owner and the stored step it ends. Kept separately only with the status file off.
    pub(crate) fn rank_end(&self, key: &Key) -> Option<Value> {
        let ranks = locked(&self.ranks);
        let p = ranks.get(key)?;
        if p.stream != Stream::Finished || p.owner() != p.attempt {
            return None;
        }
        let mut end = serde_json::json!({"attempt": p.attempt, "last_step": p.last_step,
            "world_size": p.declared_size().flatten(), "ended": p.ended.as_ref().map(RankEnd::to_json)});
        if p.member == Some(p.attempt) {
            end["job"] = serde_json::json!(p.joined);
        }
        if p.status_ms > 0 {
            end["after_status_ms"] = serde_json::json!(p.status_ms);
        }
        Some(end)
    }

    /// A new stream named the owner again after its clean end with the status file off.
    pub(crate) fn has_stored_end(&self, key: &Key, attempt: i64) -> bool {
        locked(&self.ranks)
            .get(key)
            .is_some_and(|p| p.owner() == attempt && p.order.end.is_some())
    }

    /// How many of the rank's counted streams have named the attempt that owns it, told before any other news of the
    /// rank: a stream that opens on a finished rank tells the owner's older connections from streams that have named
    /// nobody by it. A rank not held is left alone.
    pub fn owner_streams(&self, key: &Key, streams: usize) {
        if let Some(p) = locked(&self.ranks).get_mut(key) {
            p.owner_streams = streams;
        }
    }

    /// A stream of the rank opened. The clocks of one that had finished start at the opening, as at the withdrawal of a
    /// folder's end (`folder_end`): the time it had been finished is not time without progress (until Dec 22, 2026 a
    /// finished run whose file was sent again read stalled, and critical, until the stream ended).
    pub fn stream_opened(&self, key: &Key, now: Instant) {
        self.with(key, now, |p| {
            if p.open_streams == 0 || p.stream == Stream::Finished {
                p.before_open = (p.stream != Stream::Open).then(|| BeforeOpen {
                    stream: p.stream,
                    last_change: p.last_change,
                    fresh: p.fresh,
                    held: p.held,
                    ended: p.ended.clone(),
                    owner_streams: p.owner_streams,
                });
            }
            if p.stream == Stream::Finished {
                p.restarted = Some(now);
            }
            p.open_streams += 1;
            p.stream_seen = true;
            p.stream = Stream::Open;
            p.last_change = now;
            p.fresh = None;
            p.held = None;
            p.ended = None;
        });
    }

    pub(crate) fn forget_unused(&self, key: &Key) {
        let mut ranks = locked(&self.ranks);
        if ranks
            .get(key)
            .is_some_and(|rank| rank.open_streams == 0 && !rank.order.on_disk)
        {
            ranks.remove(key);
        }
    }

    /// `clean` is true when the sender ended the stream itself, as `close()` does: a stream from a sender
    /// older than the end message ([`StreamClose::Clean`] with no end), or one that ended in an error
    /// ([`StreamClose::Dropped`]).
    pub fn stream_ended(&self, key: &Key, clean: bool, now: Instant) {
        self.stream_closed(
            key,
            if clean {
                StreamClose::Clean(None)
            } else {
                StreamClose::Dropped
            },
            now,
        );
    }

    /// A counted stream of the rank ended, as `close` says (section 9 of the folder route's page). A stream
    /// that closed cleanly with its end gives the rank that end at once (`ended`, the stream `finished`; a
    /// stopped capture's end is the owner attempt's stop, as a stop beat's is, the first reason seen kept),
    /// whether or not another connection of the rank is still counted; such an end stays until a stream of
    /// the rank opens again or a newer attempt owns it, and the later end of an older connection, in an error
    /// or not, changes nothing. Otherwise, when it was the rank's last open stream, the rank's stream is
    /// finished (a clean close from a sender older than the end message) or dropped (an error, or a declared
    /// end that did not come, `ended` `without_notice`). All in one change of the rank, so no status reads
    /// the stream finished without its end. While connections of the owner older than the rank's end are counted, a
    /// stream that ends without one is taken as one of them, and what the rank was is still kept (`before_open`).
    pub fn stream_closed(&self, key: &Key, close: StreamClose, now: Instant) {
        let config = &self.config;
        self.with(key, now, |p| {
            match &mut p.before_open {
                Some(before) if before.owner_streams > 0 && !matches!(close, StreamClose::Clean(Some(_))) => {
                    before.owner_streams -= 1;
                }
                _ => p.before_open = None,
            }
            let clean = matches!(close, StreamClose::Clean(_));
            let before = p.state(now, config);
            let was_open = p.stream == Stream::Open;
            if let StreamClose::Clean(Some(end)) = &close {
                if let RankEnd::CaptureStopped { reason, step, .. } = end {
                    p.stop_capture(reason, *step, now);
                }
                p.ended = Some(end.clone());
                p.stream = Stream::Finished;
                p.last_change = now;
                p.held = None;
                p.fresh = None;
            }
            p.open_streams = p.open_streams.saturating_sub(1);
            let ended = matches!(p.ended, Some(RankEnd::Closed { .. } | RankEnd::CaptureStopped { .. }));
            if p.open_streams == 0 && !ended {
                if clean {
                    p.held = None;
                } else if was_open {
                    p.held = matches!(before, RankState::Silent | RankState::Unresponsive)
                        .then(|| (before, ago(now, p.quiet_seconds(before, now, config))));
                }
                p.stream = if clean { Stream::Finished } else { Stream::Dropped };
                p.last_change = now;
                match close {
                    StreamClose::Clean(end) => p.ended = end,
                    StreamClose::DeclaredWithoutEnd => p.ended = Some(RankEnd::WithoutNotice),
                    StreamClose::Dropped => {}
                }
            }
        });
    }

    /// The attempt a heartbeat names (a sender from before Nov 17, 2026 names none), or a stream's first
    /// batch (`sender_attempt`): a claim, under contract 1 (decided Nov 19, 2026). An attempt not known yet is placed after every attempt
    /// known and owns the rank from now (`take_attempt`): the status shows it at once with no step,
    /// and the rank gets the start window of a new rank (`start_limit`, then a warning, critical
    /// `critical` later) until the attempt stores a batch, instead of reading silent and critical
    /// from the earlier attempt's last batch. The owner's own attempt is a beat as any other,
    /// whatever the stream did (a reconnect is not a new attempt). An attempt placed before the
    /// owner is a process of an earlier attempt still alive: false, and the beat is not taken,
    /// whatever its number (until Nov 19, 2026 a lower number was ignored only until the new
    /// attempt's first batch, and a higher one always took the rank: RS05).
    pub fn attempt_seen(&self, key: &Key, attempt: i64, now: Instant) -> bool {
        self.attempt_after_prefix(key, attempt, None, now)
    }

    pub(crate) fn attempt_after_prefix(&self, key: &Key, attempt: i64, prefix: Option<i64>, now: Instant) -> bool {
        let window = self.config.start_limit;
        self.with(key, now, |p| {
            p.order.place_claim(attempt, epoch_ms());
            if attempt != p.owner() {
                return false;
            }
            if attempt != p.attempt {
                // Splitting a single upload between sessions does not start a retry.
                if p.member == prefix && p.stream == Stream::Open {
                    p.member = None;
                }
                p.take_attempt(attempt, now, window);
            }
            true
        })
    }

    /// Whether the rank's order has been read from the store since this server took it up.
    pub fn order_loaded(&self, key: &Key) -> bool {
        let ranks = locked(&self.ranks);
        match ranks.get(key) {
            Some(p) => p.order_loaded,
            None => locked(&self.pending_orders).contains_key(key),
        }
    }

    /// The rank's order of attempts, as the watchdog holds it (empty for a rank it does not hold).
    pub fn order(&self, key: &Key) -> AttemptOrder {
        let ranks = locked(&self.ranks);
        match ranks.get(key) {
            Some(p) => p.order.clone(),
            None => locked(&self.pending_orders)
                .get(key)
                .map(|pending| pending.order.clone())
                .unwrap_or_default(),
        }
    }

    /// The attempt a held rank shows, when it has shown one (to read a store kept before contract 1).
    pub fn shown_attempt(&self, key: &Key) -> Option<i64> {
        locked(&self.ranks)
            .get(key)
            .filter(|p| p.attempt != 0 || p.last_step.is_some() || p.attempt_since.is_some())
            .map(|p| p.attempt)
    }

    /// The attempt that owns the rank, none for a rank not held or with no attempt known.
    pub fn owner(&self, key: &Key) -> Option<i64> {
        locked(&self.ranks).get(key).and_then(|p| {
            p.order
                .newest()
                .or((p.attempt != 0 || p.last_step.is_some()).then_some(p.attempt))
        })
    }

    /// The order the store holds for the rank, read since this server took it up (at a restart, or
    /// at the rank's first heartbeat or batch). Its newest attempt owns the rank, whatever the
    /// status this server restored said: a claim the store kept, and a status written before it,
    /// is the new attempt's (the store is written before the claim is acknowledged; the status
    /// every few seconds).
    pub fn load_order(&self, key: &Key, order: AttemptOrder, now: Instant) {
        let window = self.config.start_limit;
        let mut ranks = self.ranks_at(now);
        let Some(p) = ranks.get_mut(key) else {
            let prior_owner = order.newest();
            locked(&self.pending_orders).insert(key.clone(), PendingOrder { order, prior_owner });
            return;
        };
        {
            p.order = order;
            p.order_loaded = true;
            if let Some(newest) = p.order.newest() {
                if newest != p.attempt && (p.order.on_disk || p.attempt == 0) {
                    p.take_attempt(newest, now, window);
                }
            }
            p.previous_member(p.order.newest());
        }
    }

    /// A rank in an older status may have closed while status recording was off.
    pub(crate) fn restore_end(&self, key: &Key, newest: Option<(i64, i64)>, now: Instant) {
        if let Some(p) = locked(&self.ranks).get_mut(key) {
            let last = newest
                .filter(|(attempt, _)| *attempt == p.attempt)
                .map(|(_, step)| step);
            if p.restore_end(now, last) {
                let mut jobs = locked(&self.jobs);
                let job = jobs.entry(key.0.clone()).or_default();
                job.retry = job.retry.max(p.joined);
            } else if let Some(step) = last.filter(|&step| step != i64::MAX && p.last_step.is_none_or(|old| step > old))
            {
                // The owner stored another step before the server died, without a matching close.
                if p.stream == Stream::Finished {
                    p.leave_earlier_attempt(now, self.config.start_limit);
                }
                p.last_step = Some(step);
                p.attempt_since = None;
                p.stored_only = true;
                p.stepped = true;
            }
        }
    }

    /// The rank's order after `Ingest` stored it with a new attempt placed. Who owns the rank
    /// changes at the claim (`attempt_seen`) or the owner's rows (`batch`), not here.
    pub fn set_order(&self, key: &Key, order: AttemptOrder, _now: Instant) {
        let mut ranks = locked(&self.ranks);
        match ranks.get_mut(key) {
            Some(p) => {
                let before = p.order.newest();
                p.order = order;
                p.order_loaded = true;
                p.owner_was(before);
            }
            None => {
                let mut pending = locked(&self.pending_orders);
                let prior_owner = pending.get(key).and_then(|saved| saved.prior_owner);
                pending.insert(key.clone(), PendingOrder { order, prior_owner });
            }
        }
    }

    /// `rows` rows of an attempt that does not own the rank were kept: stored, and counted.
    pub fn superseded(&self, key: &Key, rows: u64, now: Instant) {
        if rows > 0 {
            self.with(key, now, |p| p.superseded_rows = p.superseded_rows.saturating_add(rows));
        }
    }

    /// Rows of a batch of the rank were dropped for a null key (RS10): `(key, rows)`, counted.
    pub fn dropped(&self, key: &Key, rows: &[(&str, u64)], now: Instant) {
        if rows.iter().all(|(_, rows)| *rows == 0) {
            return;
        }
        self.with(key, now, |p| {
            for (column, rows) in rows {
                let held = p.dropped_rows.entry(column.to_string()).or_default();
                *held = held.saturating_add(*rows);
            }
        });
    }

    /// Rows of the rank were not stored because their step was not above the highest step kept for
    /// their attempt (L30): counted in `rows_not_newer`, whatever they were.
    pub fn not_newer(&self, key: &Key, rows: u64, now: Instant) {
        if rows > 0 {
            self.with(key, now, |p| p.rows_not_newer = p.rows_not_newer.saturating_add(rows));
        }
    }

    /// Scalar-only rows of the rank were not stored because their `seq` was not above the highest
    /// `seq` kept for their attempt (section 4.5): counted in `scalars_not_newer`.
    pub fn scalars_not_newer(&self, key: &Key, rows: u64, now: Instant) {
        if rows > 0 {
            self.with(key, now, |p| {
                p.scalars_not_newer = p.scalars_not_newer.saturating_add(rows)
            });
        }
    }

    /// A part of the rank was stored, with `steps` distinct steps confirmed to have arrived out of
    /// order inside it and not stored (L30): counted in `late_steps_confirmed`.
    pub fn late_confirmed(&self, key: &Key, steps: u64, now: Instant) {
        if steps > 0 {
            self.with(key, now, |p| {
                p.late_steps_confirmed = p.late_steps_confirmed.saturating_add(steps)
            });
        }
    }

    /// A batch of the rank none of whose rows could be read was refused (RS10), for its key `column`.
    ///
    /// `at` is where the batch begins in its `source`, the lowest place (start, line) of its rows: a batch that begins
    /// at or before the furthest one refused for `column` of that source is the same bytes sent again, and is not
    /// counted (`Progress::refused_at`, at most [`REFUSALS_KEPT`] places; past them a refusal is counted and not
    /// remembered). Returns whether it was.
    pub fn refused(&self, key: &Key, column: &str, source: &str, at: [i64; 2], now: Instant) -> bool {
        self.with(key, now, |p| {
            let kept: usize = p.refused_at.values().map(BTreeMap::len).sum();
            match p.refused_at.get_mut(column).and_then(|sources| sources.get_mut(source)) {
                Some(furthest) if at <= *furthest => return false,
                Some(furthest) => *furthest = at,
                None if kept >= REFUSALS_KEPT => {}
                None => {
                    p.refused_at
                        .entry(column.to_string())
                        .or_default()
                        .insert(source.to_string(), at);
                }
            }
            let held = p.refused_batches.entry(column.to_string()).or_default();
            *held = held.saturating_add(1);
            true
        })
    }

    /// A stream counted as the rank's turned out to belong to an attempt that does not own the rank
    /// (its first batch named it, or a newer attempt was claimed while it was open): it no longer
    /// counts. Its open is undone: when no other stream is counted but the owner's from before, a rank that
    /// was finished or dropped when it opened is that again, with its end and its clocks as they were
    /// (`before_open`; until Dec 22, 2026 a finished rank read `reconnecting` and then `lost` for
    /// good). Any other rank is a stream not open yet: `reconnecting` and then `lost` as a drop is,
    /// and while the owner has stored nothing, under the start window from now (RS01's open case;
    /// until Nov 19, 2026 the earlier attempt's clean close finished the rank).
    pub fn stream_superseded(&self, key: &Key, now: Instant) {
        let window = self.config.start_limit;
        self.with(key, now, |p| {
            p.open_streams = p.open_streams.saturating_sub(1);
            let open_before = p.before_open.as_ref().map_or(0, |before| before.owner_streams);
            if p.open_streams > open_before || p.stream != Stream::Open {
                return;
            }
            if let Some(before) = p.before_open.take() {
                p.stream = before.stream;
                p.last_change = before.last_change;
                p.fresh = before.fresh;
                p.held = before.held;
                p.ended = before.ended;
            } else {
                p.stream = Stream::Dropped;
                p.last_change = now;
                if p.attempt_since.is_some() {
                    p.fresh = Some((later(now, window), RankState::Lost));
                }
            }
        });
    }

    /// A heartbeat of the owner attempt says its capture stopped (contract 3), for `reason`. The
    /// first reason seen is kept, and the stop stays with the attempt: a session never resumes
    /// capture. The stack it kept is dropped: once capture stops, a work counter that stands still
    /// says nothing of where training is.
    pub fn capture_stopped(&self, key: &Key, reason: &str, now: Instant) {
        self.capture_stopped_at(key, reason, None, now);
    }

    /// [`capture_stopped`](Self::capture_stopped) with the step the beat said capture stopped at
    /// ([`StoppedAt`]), kept with the first reason: the last completed sink write a session knew of
    /// when it noticed the stop does not change once it has stopped.
    pub fn capture_stopped_at(&self, key: &Key, reason: &str, step: StoppedAt, now: Instant) {
        self.with(key, now, |p| p.stop_capture(reason, step, now));
    }

    /// One look at a folder's rank's beat file (sections 5.3 and 6 of the folder route's page). Its
    /// attempt is a claim, as a heartbeat's ([`Watchdog::attempt_seen`]): a beat of an attempt placed
    /// before the owner (a process of an earlier attempt still alive) is not taken. Otherwise, a look
    /// whose `(attempt, beat)` differs from the last look's, or the first look since this server took
    /// the rank up, is a beat, timed by this server's clock at `now`: it is the rank's heartbeat (phase,
    /// interval, work counter, capture stop, no stack), and a rank whose beat had gone stale opens again,
    /// as a stream that opens again does. A look with the same pair changes nothing: its freshness is
    /// judged from the last beat seen, by `stale_after`, at every look and every status. Returns whether
    /// the look was a beat. The rank's end, given by the folder, is left as it is: the last beat a
    /// session writes at its close is seen after its end marker as often as before it.
    pub fn folder_beat(&self, key: &Key, beat: &FolderBeat, now: Instant) -> bool {
        if let Some(attempt) = beat.attempt {
            if !self.attempt_seen(key, attempt, now) {
                return false;
            }
        }
        let config = &self.config;
        self.with(key, now, |p| {
            p.settle(now, config);
            if beat.attempt.is_none() && p.ended.is_some() {
                return false;
            }
            let seen = (beat.attempt.unwrap_or(0), beat.beat);
            if p.beat_file.is_some_and(|clock| clock.last == seen) {
                return false;
            }
            p.beat_file = Some(BeatClock {
                last: seen,
                seen_at: now,
            });
            if let Some(reason) = &beat.capture_stopped {
                p.stop_capture(reason, beat.capture_stopped_step, now);
            }
            let phase: String = beat.phase.chars().take(40).collect();
            p.heartbeat(&phase, beat.interval_seconds, beat.work, None, now);
            if p.stream == Stream::Dropped {
                p.stream = Stream::Open;
                p.last_change = now;
                p.fresh = None;
                p.held = None;
            }
            true
        })
    }

    /// The folder's end of a rank (sections 5.1 and 9 of the folder route's page): `Some` from an end
    /// marker or a stop notice that matches the records file's size, as a stream's end batch is read
    /// (a closed end reads `finished`, a stopped capture `capture_stopped` with its reason and step, the
    /// stop taken as the owner attempt's, its first reason kept); `None` when the reader no longer finds
    /// one (a marker removed by a session that opened the file again, or one the file has grown past),
    /// which withdraws an end it gave: the rank is judged as an open stream again, by its beat file, every
    /// clock of it started at the withdrawal (a fresh window, as at a restart).
    ///
    /// `attempt` is the attempt the marker or notice names, a claim as a beat's is: the rank takes it
    /// first ([`Watchdog::attempt_seen`]), so a beat or rows of the same session seen after the end leave
    /// it ended, in whichever order the reader found them; an end of an attempt placed before the owner
    /// is not taken. Returns whether the end was taken.
    pub fn folder_end(&self, key: &Key, end: Option<RankEnd>, attempt: Option<i64>, now: Instant) -> bool {
        if let (Some(_), Some(attempt)) = (&end, attempt) {
            if !self.attempt_seen(key, attempt, now) {
                return false;
            }
        }
        self.with(key, now, |p| match end {
            Some(end) => {
                if let RankEnd::CaptureStopped { reason, step, .. } = &end {
                    p.stop_capture(reason, *step, now);
                }
                if p.stream != Stream::Finished {
                    p.stream = Stream::Finished;
                    p.last_change = now;
                }
                p.held = None;
                p.fresh = None;
                p.ended = Some(end);
            }
            None => {
                if p.ended.take().is_some() && p.stream == Stream::Finished {
                    p.stream = Stream::Open;
                    p.last_change = now;
                    p.restarted = Some(now);
                    p.held = None;
                    p.fresh = None;
                    if let Some(clock) = &mut p.beat_file {
                        clock.seen_at = now;
                    }
                }
            }
        });
        true
    }

    /// Whether a folder's rank's liveness can be judged (section 5.4 of the folder route's page):
    /// `Some(reason)` when it cannot (no beat file, or a records folder on a network filesystem), `None`
    /// when it can, by its beat file. Bounded to 200 characters.
    pub fn folder_liveness(&self, key: &Key, not_checked: Option<&str>, now: Instant) {
        self.with(key, now, |p| {
            p.liveness_not_checked = not_checked.map(liveness_reason);
            if p.liveness_not_checked.is_some() && p.stream == Stream::Dropped {
                p.stream = Stream::Open;
                p.last_change = now;
                p.fresh = None;
                p.held = None;
            }
        });
    }

    /// The lines of a folder's rank's records file its reader skipped and left out (section 2.2 of the
    /// folder route's page): the totals it keeps, which replace the ones held.
    pub fn folder_lines(&self, key: &Key, lines_skipped: u64, lines_left_out: u64, now: Instant) {
        self.with(key, now, |p| {
            p.lines_skipped = lines_skipped;
            p.lines_left_out = lines_left_out;
        });
    }

    /// The ranks of `run_id` held.
    pub fn rank_keys(&self, run_id: &str) -> Vec<Key> {
        locked(&self.ranks)
            .keys()
            .filter(|(run, _)| run == run_id)
            .cloned()
            .collect()
    }

    /// A heartbeat from the rank's own process: it is alive, in `phase`. Leaving a phase other
    /// than training records how long it lasted.
    pub fn heartbeat(
        &self,
        key: &Key,
        phase: &str,
        interval_seconds: f64,
        work: Option<i64>,
        stack: Option<Value>,
        now: Instant,
    ) {
        self.with(key, now, |p| p.heartbeat(phase, interval_seconds, work, stack, now));
    }

    /// A batch arrived. `new_last` is the highest step among the rows of `attempt` kept, `None`
    /// when every row was one the server already had. A batch that holds the end of one attempt
    /// and the start of the next is one call, for the later attempt: one gap, as any batch.
    ///
    /// `world_size` is what the batch says of its sender's job, and is the rank's when the sender owns the rank (none
    /// from a sender that names another attempt, `Ingest::accept`). Rows of an earlier attempt can come as the owner's,
    /// with no `new_last` (`Taken::attempt`), only beside rows of the owner or from a sender that names it (others are
    /// not told, `Taken::of_owner`), so a batch with none says the size only while no batch of the owner has said one. A size that covers the rank is not taken back by one that does not: a session's
    /// world size stands while it lasts, and its last rows, read once the job was started again with fewer ranks, come
    /// with the size the newer job's run manifest names.
    pub fn batch(&self, key: &Key, attempt: i64, new_last: Option<i64>, world_size: Option<i32>, now: Instant) {
        let window = self.config.start_limit;
        self.with(key, now, |p| {
            if new_last.is_some() {
                p.order.place_rows(attempt, None, epoch_ms());
            }
            if attempt != p.owner() {
                return;
            }
            let size = world_size.filter(|size| world_size_used(i64::from(*size)));
            let covers = |size: Option<i32>| size.is_some_and(|size| key.1 < size);
            let replacing = p.member.is_some_and(|member| member != attempt);
            let shared = size.is_some_and(|size| size > 1 && key.1 < size);
            // A store query or a skipped prefix can arrive before any attempt owns this rank.
            if p.member != Some(attempt) && p.order.newest().is_some() {
                let mut jobs = locked(&self.jobs);
                let job = jobs.entry(key.0.clone()).or_default();
                // A late batch of a rank left out of the status does not join it to this job.
                if !p.omitted_at(job.restored_ms) {
                    job.retry = job.retry.max(p.joined);
                    // A member of this job changed owners. A rank still on an earlier job
                    // is catching up instead, even if the first to return already closed.
                    let changed = replacing && p.joined == job.retry;
                    if shared && changed && job.changed_at != Some(now) {
                        job.retry = job.retry.saturating_add(1);
                        job.changed_at = Some(now);
                    }
                    p.unsized_change = changed && size.is_none();
                    p.member = Some(attempt);
                    p.joined = job.retry;
                }
            } else if p.unsized_change && shared && p.member == Some(attempt) {
                // The size came after the owner's first batch: the change it made counts now,
                // unless another rank of the same retry has counted it since.
                p.unsized_change = false;
                let mut jobs = locked(&self.jobs);
                let job = jobs.entry(key.0.clone()).or_default();
                job.retry = job.retry.max(p.joined);
                if p.joined == job.retry && job.changed_at != Some(now) {
                    job.retry = job.retry.saturating_add(1);
                    job.changed_at = Some(now);
                }
                p.joined = job.retry;
                p.created = p.attempt_since.unwrap_or(now);
            }
            let taken_back = p.sized_by == Some(attempt) && covers(p.world_size) && !covers(size);
            if size.is_some() && !taken_back && (new_last.is_some() || p.sized_by != Some(attempt)) {
                if replacing || p.sized_by.is_some_and(|previous| previous != attempt) {
                    p.created = p.attempt_since.unwrap_or(now);
                }
                p.world_size = size;
                p.sized_by = Some(attempt);
            }
            if let Some(step) = new_last {
                let from = if let Some(since) = p.attempt_since {
                    since
                } else if p.last_step.is_some() {
                    p.last_progress
                } else {
                    p.created
                };
                let new_attempt = attempt != p.attempt || p.attempt_since.is_some();
                if attempt != p.attempt {
                    if p.attempt != 0 || p.last_step.is_some() {
                        p.leave_earlier_attempt(now, window);
                    } else {
                        p.capture_stopped = None;
                    }
                }
                p.attempt_since = None;
                let gap = now.saturating_duration_since(from).as_secs_f64();
                p.gaps.push_back(gap);
                if p.gaps.len() > GAPS_KEPT {
                    p.gaps.pop_front();
                }
                p.attempt = attempt;
                p.last_step = Some(match p.last_step {
                    Some(last) if !new_attempt => last.max(step),
                    _ => step,
                });
                p.stored_only = false;
                p.last_progress = now;
                p.held = None;
            }
        });
    }

    /// The highest step the store holds for `attempt`, read when the rank's step watermark is first read from the
    /// store (at a restart, or when a run the server let go of comes back). For the owner attempt it is the rank's
    /// `last_step` where that is null or lower, so a stream that only sends rows the store holds (a replay after a
    /// lost acknowledgement) or scalar-only rows shows the step stored, not none. No clock moves and nothing counts
    /// as progress: a `last_step` filled here is judged as no batch (`no_batch`) until a batch brings a new step.
    /// A rank this watchdog does not hold is left alone (a folder's rows of a run let go of tell it nothing), and so
    /// is a newer attempt that has stored no batch (`attempt_without_steps`).
    pub fn stored_step(&self, key: &Key, attempt: i64, step: i64) {
        let mut ranks = locked(&self.ranks);
        let Some(p) = ranks.get_mut(key) else {
            return;
        };
        if attempt != p.owner() || p.attempt_since.is_some() {
            return;
        }
        if p.attempt != attempt {
            if p.attempt != 0 || p.last_step.is_some() {
                return;
            }
            p.attempt = attempt;
        }
        match p.last_step {
            None => {
                p.last_step = Some(step);
                p.stored_only = true;
            }
            Some(last) if last < step => p.last_step = Some(step),
            Some(_) => {}
        }
    }

    /// Lets go of every rank of `run_id` if the run is settled as of `now`: no stream of it open,
    /// and its status reads finished or abandoned (see `Ingest::evict_settled`). Decided under the
    /// lock a stream takes to open, so a rank that comes back meanwhile keeps the run. True when
    /// it was let go of, or nothing of it was held.
    pub fn evict(&self, run_id: &str, now: Instant) -> bool {
        let runs = std::collections::HashSet::from([run_id.to_string()]);
        self.evict_many(&runs, now, None).contains_key(run_id)
    }

    /// [`Watchdog::evict`] for a set of runs in one sweep over the ranks (round 5 of lane FR-4: one call a
    /// run walked every rank, so letting go of thousands of runs in one pass was quadratic): the runs let
    /// go of, each with the status it was let go of with, none when nothing of it was held. Holds the ranks
    /// lock for the sweep: every beat, batch and stream's opening or end waits for it.
    ///
    /// `as_written`, when given, is what of each run's status was last written (its [`status_key`]): a run
    /// held is then let go of only when its status as of `now` has that key, decided under the ranks lock, so
    /// news told after the status was made (while it was being written) keeps the run for the next pass, which
    /// writes it (round 6 of lane FR-4). A run it does not name is kept. `None` with no status file written.
    pub fn evict_many(
        &self,
        runs: &std::collections::HashSet<String>,
        now: Instant,
        as_written: Option<&HashMap<String, String>>,
    ) -> HashMap<String, Option<Value>> {
        let mut ranks = self.ranks_at(now);
        for ((run, _), progress) in ranks.iter_mut() {
            if runs.contains(run) {
                progress.settle(now, &self.config);
            }
        }
        let mut members: HashMap<&str, Vec<(i32, &Progress)>> = HashMap::new();
        for ((run, rank), progress) in ranks.iter() {
            if runs.contains(run) {
                members.entry(run.as_str()).or_default().push((*rank, progress));
            }
        }
        let mut evicted: HashMap<String, Option<Value>> = HashMap::new();
        for run_id in runs {
            match members.get_mut(run_id.as_str()) {
                None => {
                    evicted.insert(run_id.clone(), None);
                }
                Some(held) => {
                    if !held.iter().all(|(_, progress)| progress.open_streams == 0) {
                        continue;
                    }
                    held.sort_by_key(|(rank, _)| *rank);
                    let status = run_status(run_id, held, now, epoch_ms(), &self.config, true);
                    let written = as_written.is_none_or(|keys| keys.get(run_id) == Some(&status_key(&status)));
                    if written && (status["summary"] == "finished" || status["abandoned"] == true) {
                        evicted.insert(run_id.clone(), Some(status));
                    }
                }
            }
        }
        drop(members);
        if !evicted.is_empty() {
            ranks.retain(|(run, _), _| !evicted.contains_key(run));
            locked(&self.jobs).retain(|run, _| !evicted.contains_key(run));
            locked(&self.pending_orders).retain(|(run, _), _| !evicted.contains_key(run));
            locked(&self.status_turns).retain(|run, _| !evicted.contains_key(run));
        }
        evicted
    }

    /// Takes up again a run this server let go of (settled, and its status written), from that status
    /// (`status`, the store's `watchdog.json`), so that its status goes on naming every rank it named and,
    /// when it settles again, it is let go of remembering them all: every rank the status names that the
    /// watchdog does not hold, read from its entry and its `restart` carry as a restart of the server reads
    /// it ([`Progress::restored`]), and given the order of attempts the store gave the watchdog for it, if
    /// any, as [`Watchdog::load_order`] gives it. Called before the news that brings the run back is applied
    /// to its rank.
    ///
    /// `resume`: the news is of a newer attempt than the one the rank last showed (or of none known, as a
    /// stream that opens): the job was started again, and every rank that had not finished gets what a rank
    /// gets at a restart of the server, a fresh window from now (its start window when it had shown no
    /// training step), not the `lost` it last read. Otherwise the news is of the same attempt, and every
    /// rank keeps its settled state: no fresh window and no clock started again, the server having run all
    /// along. A finished rank reads `finished` either way, with its end. A rank whose entry cannot be read
    /// is left out, as a restart leaves out what it cannot read. `resumed`, on a resume, is the rank whose news
    /// brings the run back: it is taken up as the others are, with its end, its last step and its counts, and its
    /// clocks start at that news, whatever the time since the run was let go of. What the news then says of it is
    /// applied as to a rank held all along (until Dec 22, 2026 it was watched afresh: a finished rank read
    /// `starting` with no last step until a row of its own came, also after news of an earlier attempt). Nothing
    /// here is awaited: `Ingest::come_back` calls it under its memory's lock.
    pub fn take_up(&self, run_id: &str, status: &Value, resume: bool, resumed: Option<i32>, now: Instant) {
        self.take_up_over(run_id, status, resume, resumed, false, now);
    }

    /// Puts a run that a stream's opening alone brought back as a resume ([`Watchdog::take_up`]) back as it settled, once
    /// every stream opened on it since has named an earlier attempt (`Ingest::stream_named`): the ranks held of it go,
    /// and the run is taken up from `status` as by news of the same attempt, every rank in its settled state, with the
    /// order of attempts each rank had read from the store. One change of the ranks, so no status reads the run with
    /// none.
    pub fn take_up_settled(&self, run_id: &str, status: &Value, now: Instant) {
        self.take_up_over(run_id, status, false, None, true, now);
    }

    /// [`Watchdog::take_up`], the ranks held of the run dropped first when `again`
    /// ([`Watchdog::take_up_settled`]).
    fn take_up_over(
        &self,
        run_id: &str,
        status: &Value,
        resume: bool,
        resumed: Option<i32>,
        again: bool,
        now: Instant,
    ) {
        let world_size = status["world_size"]
            .as_i64()
            .filter(|size| world_size_used(*size))
            .and_then(|size| i32::try_from(size).ok());
        let written_at_ms = status["written_at_ms"].as_i64().unwrap_or(0);
        let mut carries: HashMap<i64, &Value> = HashMap::new();
        for carry in status["restart"].as_array().map_or(&[][..], Vec::as_slice) {
            if let Some(rank) = carry["rank"].as_i64() {
                carries.entry(rank).or_insert(carry);
            }
        }
        let window = self.config.start_limit;
        let mut held = self.ranks_at(now);
        if again {
            let mut pending = locked(&self.pending_orders);
            held.retain(|key, progress| {
                if key.0 == run_id && progress.order_loaded {
                    let order = progress.order.clone();
                    let prior_owner = order.newest();
                    pending.insert(key.clone(), PendingOrder { order, prior_owner });
                }
                key.0 != run_id
            });
        }
        locked(&self.jobs).insert(
            run_id.to_string(),
            Job {
                retry: 1,
                changed_at: Some(now),
                restored_ms: written_at_ms,
            },
        );
        for entry in status["ranks"].as_array().map_or(&[][..], Vec::as_slice) {
            let Some(rank) = entry["rank"].as_i64().and_then(|rank| i32::try_from(rank).ok()) else {
                continue;
            };
            let key = (run_id.to_string(), rank);
            if held.contains_key(&key) {
                continue;
            }
            let Some(carry) = carries.get(&i64::from(rank)) else {
                continue;
            };
            let Some(mut progress) =
                Progress::restored(&key.0, entry, carry, world_size, written_at_ms, now, &self.config)
            else {
                continue;
            };
            if !resume {
                progress.restarted = None;
                progress.fresh = None;
            } else if resumed == Some(rank) {
                progress.restarted = Some(now);
                if progress.stream == Stream::Dropped {
                    progress.last_change = now;
                }
            }
            if let Some(PendingOrder { order, .. }) = locked(&self.pending_orders).remove(&key) {
                progress.order = order;
                progress.order_loaded = true;
                if let Some(newest) = progress.order.newest() {
                    if newest != progress.attempt && progress.order.on_disk {
                        progress.take_attempt(newest, now, window);
                    }
                }
            }
            held.insert(key, progress);
        }
    }

    /// The ranks that read an open stream with no stream of theirs open and no folder's claim on their
    /// liveness (no beat file seen, liveness not marked not judged), though a stream of theirs was opened on
    /// this server: none, ever (an invariant of the end message's handling, round 4 of lane FR-4). A rank a
    /// heartbeat made before its first stream opened is not one: it has had no stream yet. For tests and
    /// diagnosis.
    pub fn open_with_no_stream(&self) -> Vec<Key> {
        locked(&self.ranks)
            .iter()
            .filter(|(_, p)| {
                p.stream_seen
                    && p.stream == Stream::Open
                    && p.open_streams == 0
                    && p.beat_file.is_none()
                    && p.liveness_not_checked.is_none()
            })
            .map(|(key, _)| key.clone())
            .collect()
    }

    /// Whether the watchdog holds the rank: false for one it never saw since it started and for one of
    /// a run it let go of.
    pub fn holds(&self, key: &Key) -> bool {
        locked(&self.ranks).contains_key(key)
    }

    /// The runs any rank is held for.
    pub fn run_ids(&self) -> std::collections::BTreeSet<String> {
        locked(&self.ranks).keys().map(|(run_id, _)| run_id.clone()).collect()
    }

    /// One status document per run, as of `now`. `running` is false for the last write at
    /// shutdown, which says the server stopped: the verdicts it holds would otherwise stay on
    /// disk as if they were current.
    pub fn statuses(&self, now: Instant, running: bool) -> BTreeMap<String, Value> {
        let written_at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as i64);
        let held = self.snapshot(now, None);
        self.statuses_of(&held, now, written_at_ms, running)
    }

    /// The live status of one run by its run ID, none when no rank of it is held.
    pub fn status_of(&self, run_id: &str, now: Instant) -> Option<(String, Value)> {
        let held = self.snapshot(now, Some(run_id));
        self.statuses_of(&held, now, epoch_ms(), true).pop_first()
    }

    /// The live statuses and the stopped ones (`running` false) of the same look at the ranks, for the last
    /// write before the server stops (round 7 of lane FR-4): every run is in both, so none taken between two
    /// looks is in the one and not the other (until then two looks were taken, and the live view, indexed by the
    /// stopped one's keys, panicked the stop for a run whose first rank came between them).
    pub fn statuses_live_and_stopped(&self, now: Instant) -> (BTreeMap<String, Value>, BTreeMap<String, Value>) {
        let written_at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as i64);
        let held = self.snapshot(now, None);
        (
            self.statuses_of(&held, now, written_at_ms, true),
            self.statuses_of(&held, now, written_at_ms, false),
        )
    }

    /// One status document per run of `held`, as of `now`.
    fn statuses_of(
        &self,
        held: &[(Key, Progress)],
        now: Instant,
        written_at_ms: i64,
        running: bool,
    ) -> BTreeMap<String, Value> {
        let mut runs: BTreeMap<&str, Vec<(i32, &Progress)>> = BTreeMap::new();
        for ((run_id, rank), progress) in held {
            runs.entry(run_id.as_str()).or_default().push((*rank, progress));
        }
        runs.into_iter()
            .map(|(run_id, mut members)| {
                members.sort_by_key(|(rank, _)| *rank);
                (
                    run_id.to_string(),
                    run_status(run_id, &members, now, written_at_ms, &self.config, running),
                )
            })
            .collect()
    }

    /// Every rank held, or every one of one run, copied under the progress lock: all a status pass does while it
    /// holds it, with a folder's rank whose beat went stale by `now` dropped first (`Progress::settle`).
    fn snapshot(&self, now: Instant, of: Option<&str>) -> Vec<(Key, Progress)> {
        self.ranks_at(now)
            .iter_mut()
            .filter(|((run_id, _), _)| of.is_none_or(|of| of == run_id))
            .map(|(key, progress)| {
                progress.settle(now, &self.config);
                (key.clone(), progress.clone())
            })
            .collect()
    }
}

/// What each incident kind claims, as `INCIDENT_CLASSES` in `evidence.py` (the reference, and
/// `test_incident_classes.py` holds the two identical; it reads this file as text): `invariant` (should never happen, by a
/// fixed rule), `anomaly` (judged against the run's own baseline) or `observation` (context that
/// claims no failure). Every kind either language reports, the server's or not, is here.
/// Here since Nov 30, 2026 (one-engine contract I9): the run state and the status's incidents read it, and the
/// Python judge's reports are classed by it; until then it was in `detect.rs`, with the server's own detectors.
pub const INCIDENT_CLASSES: [(&str, &str); 44] = [
    ("moe_imbalance", "anomaly"),
    ("starved_experts", "anomaly"),
    ("grad_spike", "observation"),
    ("update_spike", "anomaly"),
    ("stalled_weights", "invariant"),
    ("repeated_steps", "invariant"),
    ("loss_scale_trouble", "invariant"),
    ("resume_lr_change", "observation"),
    ("resume_data_mismatch", "observation"),
    ("resume_incomplete", "observation"),
    ("data_stalled", "invariant"),
    ("epoch_order_repeated", "invariant"),
    ("loss_mask_empty", "invariant"),
    ("resume_config_mismatch", "observation"),
    ("frozen_weights_changed", "invariant"),
    ("packed_position_mismatch", "invariant"),
    ("packed_first_token_supervised", "invariant"),
    ("packed_padding_supervised", "invariant"),
    ("reply_terminator_masked", "invariant"),
    ("duplicate_batches", "invariant"),
    ("activation_spike", "anomaly"),
    ("activation_drift", "anomaly"),
    ("dead_activations", "anomaly"),
    ("attention_collapse", "anomaly"),
    ("attention_uniform", "anomaly"),
    ("attention_logit_growth", "anomaly"),
    ("non_finite", "invariant"),
    ("loss_weighting_mismatch", "invariant"),
    ("batch_plan_mismatch", "invariant"),
    ("replica_drift", "invariant"),
    ("memory_growth", "observation"),
    ("memory_pressure", "observation"),
    ("allocator_retries", "observation"),
    ("hardware_errors", "invariant"),
    ("gpu_throttled", "observation"),
    ("input_starvation", "observation"),
    ("memory_imbalance", "observation"),
    ("job_stalled", "observation"),
    ("rank_silent", "observation"),
    ("collective_hang", "invariant"),
    ("collective_desync", "invariant"),
    ("traincheck_violation", "invariant"),
    ("routing_entropy_collapse", "anomaly"),
    ("replica_activation_mismatch", "invariant"),
];

/// Why a rank has no current report, in the detail of the run state's `ranks_unknown` reason, on a server without the
/// judge's intake (no `TENSORQUILL_JUDGE_TOKEN`): no judge can report to it, so the words name the command that runs
/// one (since Nov 30, 2026, when the server's own detectors were taken out). The detectors
/// run in the Python judge, which `python -m tensorquill serve` starts beside this server, and a rank is judged only
/// by the report the judge gives for it. The words hold no `--no-detect`, which Python's `_status_says_no_detect`
/// looks for (and which changes nothing since that date); Python's readers know the sentence by "the judge", which
/// both this and [`JUDGE_PENDING`] hold.
pub const NO_JUDGE: &str = " (its reports come from the judge, and no judge has reported a current one for them: \
python -m tensorquill serve starts this server with its judge)";

/// [`NO_JUDGE`]'s counterpart on a server with the judge's intake on (a judge is attached, as under
/// `python -m tensorquill serve`): the judge has simply not reported a current one for the rank yet, so the words do
/// not send the user to start one (Nov 30, 2026).
pub const JUDGE_PENDING: &str = " (its reports come from the judge, which has not yet reported a current one for them)";

#[cfg(test)]
mod capture_stopped_tests;
#[cfg(test)]
mod earlier_attempt_tests;
#[cfg(test)]
mod far_window_tests;
#[cfg(test)]
mod frozen_server_tests;
#[cfg(test)]
mod missing_rank_lookup_tests;
#[cfg(test)]
mod ranks_unknown_tests;
#[cfg(test)]
mod reconnecting_tests;
#[cfg(test)]
mod test_support;

/// Lane AN-T (SV10 a, the lock rule of `WAVE_AN_CONTRACT.md` section 11): a panic while either of
/// the watchdog's mutexes is held poisons it, and every call after it is still answered. The mutex is
/// poisoned by the test (a thread that holds it panics); no input reaches a panic under it. On the
/// base (`ddcb0a0`), `order` of a rank not held took `pending_orders` with `.lock().unwrap()`, and
/// the `pending_orders` test failed there; the `ranks` test passed and is held so that it stays so.
#[cfg(test)]
mod lane_an_t_tests;

#[cfg(test)]
mod tests;
