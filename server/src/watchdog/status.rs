//! The status document of one run ([`run_status`]), built from the progress of its ranks at one instant, and what of a
//! status a pass compares with what it wrote last ([`status_key`]). Pure: it takes the ranks and the clock it is given,
//! so tests can give it any clock. It may use the parent's limits and configuration, the words and helpers of
//! [`progress`](super::progress) and the status's incidents ([`run_state`](super::run_state)); the table of ranks ([`Watchdog`](super::Watchdog)) calls it and nothing here calls back.

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Value};

use super::{
    incidents, pauses_of, rank_taken, world_size_used, Pauses, Progress, RankState, Stream, WatchdogConfig,
    LISTED_RANKS,
};

/// What of a run's status the watchdog makes that a status pass compares with what it wrote last (the clock
/// fields, which change at every pass, are not in it): the summary, the missing ranks, the pauses, whether it
/// was abandoned, and each rank's state, stream, last step, phase, severity, stack, attempt, counts, end,
/// liveness and lines. Part of `Ingest`'s signature of a written status; a run is let go of only when its
/// status has the key of the one last written ([`Watchdog::evict_many`]).
pub fn status_key(status: &Value) -> String {
    json!({
        "summary": status["summary"],
        "running": status["server_running"],
        "world_size": status["world_size"],
        "members": status["restart"].as_array().map(|ranks| ranks.iter().filter_map(|r| r.get("member_attempt").map(|attempt| (&r["rank"], attempt))).collect::<Vec<_>>()),
        "previous": status["restart"].as_array().map(|ranks| ranks.iter().filter(|r| r["previous_job"] == true).map(|r| &r["rank"]).collect::<Vec<_>>()),
        "declared": status["restart"].as_array().map(|ranks| ranks.iter().filter_map(|r| r.get("declared_size").map(|size| (&r["rank"], size))).collect::<Vec<_>>()),
        "missing": status["missing_ranks"],
        "missing_omitted": status["missing_ranks_omitted"],
        "pauses": status["pauses"],
        "abandoned": status["abandoned"],
        "ranks": status["ranks"].as_array().map(|ranks| {
            ranks.iter().map(|r| (r["rank"].clone(), r["state"].clone(), r["stream"].clone(), r["last_step"].clone(), r["phase"].clone(), r["severity"].clone(), r["stack"].is_object(), (r["attempt"].clone(), r["attempt_without_steps"].clone(), r["superseded_rows"].clone(), r["capture_stopped"]["reason"].clone()), r["dropped_row_keys"].clone(), (r["refused_batch_keys"].clone(), r["rows_not_newer"].clone(), r["late_steps_confirmed"].clone(), r["scalars_not_newer"].clone()), (r["ended"].clone(), r["liveness"].clone(), r["lines_skipped"].clone(), r["lines_left_out"].clone()))).collect::<Vec<_>>()
        }),
    })
    .to_string()
}

/// The world size a run is judged by, and those of its ranks it is judged on. A run ID outlives its jobs, so both are
/// the newest job's: of the ranks whose owner has sent a batch, the one whose owner the server first saw last says how
/// many ranks there are, and a rank past them of an earlier, larger job, which nothing waits for, is left out. A rank
/// past them is one of an earlier job when its own owner said a size that covers it, or by [`left_behind`]. Any other
/// is judged, whatever size it says: processes that share no process group each say a world of one. One that said no
/// size that covers it is also left out on a run taken up from a status that did not name it, though its owner had been
/// seen by then and before the newest: that status left it out (one beat of a killed, larger job after a restart of the
/// server). Where the newest says no size, or one that does not cover its own rank, the size is the largest any rank
/// last said and every rank is judged, as for every run until Dec 22, 2026. Beside a newest that says a world of one, a
/// rank whose new owner has only beaten, and whose owner the server first saw no later than the newest's, is left out as
/// one of the earlier job only once its beat is stale: it may be another process of one that has not stepped yet. One
/// whose owner the server first saw later is judged.
fn judged<'a>(
    members: &[(i32, &'a Progress)],
    latest: u64,
    now: Instant,
    config: &WatchdogConfig,
) -> (Option<i32>, Vec<(i32, &'a Progress)>) {
    let job = started_again(members);
    // A clean end of the job that was replaced cannot finish even an in-range rank of this one.
    // After a restart an omitted rank can come back from its stored parts or beat file, without its close.
    let written = members.iter().map(|(_, p)| p.status_ms).max().unwrap_or(0);
    let prior_close = |p: &Progress| {
        (p.stream == Stream::Finished && p.previous_job(latest)) || (p.omitted_at(written) && !job.is_empty())
    };
    let newest = members
        .iter()
        .filter(|(_, p)| !prior_close(p))
        .filter(|(_, p)| !left_behind(p, &job))
        .filter_map(|(rank, p)| Some(((p.owner_first_seen_ms(), p.declared_size()?, *rank), p)))
        .max_by_key(|(key, _)| *key);
    if let Some(((seen, Some(size), rank), declaring)) = newest {
        if rank < size {
            let before = written.min(seen);
            let earlier = |rank: i32, p: &Progress| {
                // A member of a larger job can change owners by heartbeat alone before
                // the resize. A world of one may be independent, so keep a matching claim, and one that still beats.
                let previous_beat = p.declared_size().is_none()
                    && p.member.is_some()
                    && p.open_streams == 0
                    && p.world_size.is_some_and(|own| rank < own)
                    && p.owner_first_seen_ms() <= seen
                    && (p.previous_job(latest)
                        || size == 1
                            && p.owner() != declaring.owner()
                            && declaring.order.entries.len() > 1
                            && !p.beat_fresh(now, config));
                let left = left_behind(p, &job);
                previous_beat
                    || p.declared_size().flatten().is_some_and(|own| rank < own || left)
                    || p.status_ms == 0 && (left || (1..before).contains(&p.owner_first_seen_ms()))
            };
            let kept = members
                .iter()
                .filter(|(rank, p)| !prior_close(p) && (*rank < size || !earlier(*rank, p)));
            return (Some(size), kept.copied().collect());
        }
    }
    let largest = members.iter().filter_map(|(_, p)| p.world_size);
    (
        largest.filter(|size| world_size_used(i64::from(*size))).max(),
        members.to_vec(),
    )
}

/// The job the run was started again as, in attempt numbers: for every rank its own size covers, a size over one, whose
/// order holds an attempt before the one that owns it, the attempt that owns it and the one it replaced, whichever of
/// those ranks the server saw first or last. A world of one does not count: processes that share no process group each
/// say it, and one of them started again alone leaves the same files as a larger job started again on one rank. The
/// others may be training, so they are judged. Empty when no rank was started again.
fn started_again(members: &[(i32, &Progress)]) -> Vec<(i64, i64)> {
    members
        .iter()
        .filter(|(rank, p)| p.declared_size().flatten().is_some_and(|own| own > 1 && *rank < own))
        .filter_map(|(_, p)| match p.order.entries.as_slice() {
            [.., replaced, newest] => Some((newest.attempt, replaced.attempt)),
            _ => None,
        })
        .collect()
}

/// Whether a rank is one of the job before the run was started again (`job`, [`started_again`]), read only after that:
/// the files of both jobs come from one folder then, whose one run manifest is the newer job's, so the rank's batches
/// say the newer job's size and not its own. An attempt's number is the time its session began, in Unix milliseconds by
/// its sender's clock, and the ranks of one job begin together: the rank is one of the earlier job when the attempt
/// that owns it is nearer to one of the attempts the newer job replaced than to every attempt of the newer job. Attempt
/// numbers are compared only with attempt numbers, and no time of the server's is: until Dec 25, 2026 the server's
/// first sight of the rank was compared with the newest attempt's number, so on senders' clocks ahead of the server's
/// by more than the time from the newer job's start to that first sight the killed job's ranks were judged with it (a
/// finished run read stalled), and which restarted rank the server saw last could decide it. Where the numbers cannot
/// tell (as near to both, or nearer the newer job's), the rank is judged: the mistake made there is a false alarm, not
/// a rank of the running job left out. It is made for numbers given by hand that do not follow the sessions' starts
/// (the killed job's sessions numbered 1 to 4 by rank and the newer job's 5 and 6: rank 3's 4 is nearer 5 than 2), and
/// for a killed rank whose sender's clock ran ahead of the restarted ranks' by about half the time between the two jobs
/// or more. Run on Dec 25, 2026 with a debug build of this server on macOS, reading records folders: senders' clocks 1
/// s, 60 s, an hour and a day ahead of the server's and behind it, senders of one job as far apart, a job of two grown
/// to four, a server that watched the earlier job live and one started again between the jobs; and sending the folder
/// with `python -m tensorquill send`, at 1 s, 60 s and an hour ahead and 60 s and a day behind.
fn left_behind(p: &Progress, job: &[(i64, i64)]) -> bool {
    let Some(own) = p.order.entries.last() else {
        return false;
    };
    let replaced = job.iter().map(|(_, replaced)| own.attempt.abs_diff(*replaced)).min();
    let newest = job.iter().map(|(newest, _)| own.attempt.abs_diff(*newest)).min();
    replaced.zip(newest).is_some_and(|(replaced, newest)| replaced < newest)
}

/// The status document of one run. Pure, so tests can give it any clock.
/// Its `critical_seconds` is the time as set; a rank turns critical by `Progress::critical_after`, which can be later.
pub fn run_status(
    run_id: &str,
    members: &[(i32, &Progress)],
    now: Instant,
    written_at_ms: i64,
    config: &WatchdogConfig,
    running: bool,
) -> Value {
    let latest = members.iter().map(|(_, p)| p.joined).max().unwrap_or_default();
    let (world_size, members) = judged(members, latest, now, config);
    let highest = members
        .iter()
        .map(|(rank, _)| *rank)
        .filter(|rank| rank_taken(i64::from(*rank)))
        .max()
        .unwrap_or(-1);
    let expected = world_size.map_or(highest + 1, |size| size.max(highest + 1));
    let seen: std::collections::HashSet<i32> = members.iter().map(|(rank, _)| *rank).collect();
    let first_seen = members.iter().map(|(_, p)| p.created).min();
    let settled = first_seen.is_some_and(|first| now.saturating_duration_since(first) > config.silent_floor);
    let unseen_count = usize::try_from(expected.max(0)).unwrap_or(0)
        - seen.iter().filter(|rank| (0..expected).contains(*rank)).count();
    let missing: Vec<i32> = if settled {
        (0..expected)
            .filter(|rank| !seen.contains(rank))
            .take(LISTED_RANKS)
            .collect()
    } else {
        Vec::new()
    };
    let missing_count = if settled { unseen_count } else { 0 };
    let states: Vec<RankState> = members.iter().map(|(_, p)| p.state(now, config)).collect();
    let count = |wanted: &[RankState]| states.iter().filter(|state| wanted.contains(state)).count();
    let held = members
        .iter()
        .zip(&states)
        .filter(|((_, p), state)| **state == RankState::Reconnecting && p.held_as(**state).is_some())
        .count();
    let active = count(&[
        RankState::Active,
        RankState::Reconnecting,
        RankState::Paused,
        RankState::Starting,
    ]) - held;
    let stopped = count(&[RankState::Silent, RankState::Lost, RankState::Unresponsive]) + held;
    let all_finished = !members.is_empty() && count(&[RankState::Finished]) == members.len();
    let capture_stopped = count(&[RankState::CaptureStopped]);
    let summary = if !running {
        "server_stopped"
    } else if all_finished && unseen_count == 0 {
        "finished"
    } else if all_finished && missing_count > 0 {
        "degraded"
    } else if all_finished {
        "active"
    } else if active == 0 && stopped > 0 {
        "stalled"
    } else if stopped > 0 || missing_count > 0 || (capture_stopped > 0 && active > 0) {
        "degraded"
    } else if active == 0 && capture_stopped > 0 {
        "capture_stopped"
    } else {
        "active"
    };
    let ranks: Vec<Value> = members
        .iter()
        .zip(&states)
        .map(|((rank, p), state)| {
            let held = p.held_as(*state);
            let quiet = p.quiet_seconds(*state, now, config);
            let critical = p.critical_after(held.unwrap_or(*state), config);
            let severity = match state {
                RankState::Silent | RankState::Lost | RankState::Unresponsive => {
                    Some(if quiet > critical { "critical" } else { "warning" })
                }
                RankState::Reconnecting if held.is_some() => Some(if quiet > critical { "critical" } else { "warning" }),
                _ => None,
            };
            let mut entry = json!({
                "rank": rank,
                "phase": p.phase,
                "silence_threshold_seconds": p.threshold(config),
                "critical_after_seconds": critical,
                "phase_seconds": (now.saturating_duration_since(p.phase_since).as_secs_f64() * 10.0).round() / 10.0,
                "heartbeat_age_seconds": p.heartbeat_age(now).map(|age| (age * 10.0).round() / 10.0),
                "severity": severity,
                "attempt": p.attempt,
                "last_step": p.last_step,
                "work": p.work,
                "seconds_since_progress": (now.saturating_duration_since(p.last_progress).as_secs_f64() * 10.0).round() / 10.0,
                "stream": match p.stream {
                    Stream::Open => "open",
                    Stream::Finished => "finished",
                    Stream::Dropped => "dropped",
                },
                "state": state.as_str(),
            });
            if let Some(was) = held {
                entry["stopped_as"] = json!(was.as_str());
            }
            if p.attempt_since.is_some() {
                entry["attempt_without_steps"] = json!(true);
            }
            if p.superseded_rows > 0 {
                entry["superseded_rows"] = json!(p.superseded_rows);
            }
            if !p.dropped_rows.is_empty() {
                entry["dropped_rows"] = json!(p.dropped_rows.values().fold(0u64, |sum, rows| sum.saturating_add(*rows)));
                entry["dropped_row_keys"] = json!(p.dropped_rows);
            }
            if !p.refused_batches.is_empty() {
                entry["refused_batches"] =
                    json!(p.refused_batches.values().fold(0u64, |sum, batches| sum.saturating_add(*batches)));
                entry["refused_batch_keys"] = json!(p.refused_batches);
            }
            if p.rows_not_newer > 0 {
                entry["rows_not_newer"] = json!(p.rows_not_newer);
            }
            if p.late_steps_confirmed > 0 {
                entry["late_steps_confirmed"] = json!(p.late_steps_confirmed);
            }
            if p.scalars_not_newer > 0 {
                entry["scalars_not_newer"] = json!(p.scalars_not_newer);
            }
            if let Some((reason, since, step)) = &p.capture_stopped {
                entry["capture_stopped"] = json!({
                    "reason": reason,
                    "seconds": (now.saturating_duration_since(*since).as_secs_f64() * 10.0).round() / 10.0,
                });
                if let Some(step) = step {
                    entry["capture_stopped"]["step"] = json!(step);
                }
            }
            if let Some(stack) = &p.stack {
                entry["stack"] = stack.clone();
            }
            if let Some(end) = &p.ended {
                entry["ended"] = end.to_json();
            }
            if let (Some(why), None) = (&p.liveness_not_checked, &p.ended) {
                entry["liveness"] = json!("not_checked");
                entry["liveness_reason"] = json!(why);
            }
            if p.lines_skipped > 0 {
                entry["lines_skipped"] = json!(p.lines_skipped);
            }
            if p.lines_left_out > 0 {
                entry["lines_left_out"] = json!(p.lines_left_out);
            }
            entry
        })
        .collect();
    let mut pauses: BTreeMap<String, Pauses> = BTreeMap::new();
    for (_, p) in &members {
        for (phase, stats) in &p.pauses {
            pauses_of(&mut pauses, phase).add(stats);
        }
    }
    let longest = pauses.values().map(|stats| stats.max).fold(0.0_f64, f64::max);
    let recommended = (longest > 0.0).then(|| (longest * 2.0).ceil().max(config.silent_floor.as_secs_f64()));
    let mut status = json!({
        "schema_version": 1,
        "run_id": run_id,
        "written_at_ms": written_at_ms,
        "server_running": running,
        "silent_floor_seconds": config.silent_floor.as_secs_f64(),
        "silent_factor": config.silent_factor,
        "critical_seconds": config.critical.as_secs_f64(),
        "start_seconds": config.start_limit.as_secs_f64(),
        "pause_seconds": config.pause_limit.as_secs_f64(),
        "pauses": pauses.iter().map(|(phase, stats)| (phase.to_string(), json!({
            "count": stats.count,
            "total_seconds": (stats.total * 10.0).round() / 10.0,
            "max_seconds": (stats.max * 10.0).round() / 10.0,
            "last_seconds": (stats.last * 10.0).round() / 10.0,
        }))).collect::<serde_json::Map<String, Value>>(),
        "recommended_silent_seconds": recommended,
        "world_size": world_size,
        "missing_ranks": missing,
        "summary": summary,
        "ranks": null,
    });
    status["ranks"] = Value::Array(ranks);
    if missing_count > missing.len() {
        status["missing_ranks_omitted"] = json!(missing_count - missing.len());
    }
    status["incidents"] = Value::Array(incidents(&status));
    status["abandoned"] = json!(
        !config.abandon.is_zero()
            && !members.is_empty()
            && members.iter().all(|(_, p)| p
                .disconnected_seconds(now)
                .is_some_and(|idle| idle >= config.abandon.as_secs_f64()))
    );
    // A lost member remains visible for liveness. A later return still belongs
    // to the retry already in progress, even across another server restart.
    status["restart"] = Value::Array(members.iter().map(|(rank, p)| p.carry(*rank, now, latest)).collect());
    status
}
