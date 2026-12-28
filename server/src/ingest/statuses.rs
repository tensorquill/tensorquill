//! The watchdog's statuses as ingest writes them: every run's status as the server sees it now with its cross-rank data
//! ([`Ingest::watchdog_statuses`]), the runs a stopped server left unfinished taken up again at a start
//! ([`Ingest::restore_watchdog`]), each changed status written to the store ([`Ingest::write_watchdog`], rewritten when
//! older than `status_refresh`, [`status_refresh_due`]) by a timed task ([`Ingest::spawn_watchdog`]), one run's status
//! written before a caller is told that what it gave is kept (`Ingest::status_written`), and the last write before the
//! server stops ([`Ingest::write_watchdog_stopped`]). It may use the parent's types and methods, the memory of the runs
//! let go of ([`let_go`](super::let_go)) and the watchdog's.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;

#[cfg(test)]
use super::injected;
use super::{behind, judge_intake::Comparison, reported, Ingest, Key, Remembered, RESTORE_CONCURRENCY};
use crate::lock::locked;
use crate::storage::AttemptEntry;
use crate::watchdog::{rank_taken, RankReport, StoredRank, DEFAULT_WATCHDOG_INTERVAL, RUNNING_EVERY};

impl Ingest {
    /// The progress status of every run, as the server sees it now.
    pub fn watchdog_statuses(&self) -> std::collections::BTreeMap<String, serde_json::Value> {
        let mut statuses = self.watchdog.statuses(Instant::now(), true);
        for (run_id, status) in &mut statuses {
            self.cross_rank_into(run_id, status, None);
            if let Some(status) = status.as_object_mut() {
                status.remove("replica_version");
            }
        }
        statuses
    }

    /// A status that cannot be decoded may still name the members of a previous job.
    pub(super) async fn prior_status(&self, run_id: &str) -> Result<Option<serde_json::Value>, crate::storage::Error> {
        if !self.config.watchdog_interval.is_zero() && !locked(&self.recheck).contains(run_id) {
            return self.storage.read_status(run_id).await;
        }
        let text = self.storage.read_status_text(run_id).await?;
        Ok(text.map(|bytes| serde_json::from_slice(&bytes)).transpose()?)
    }

    /// Takes up the watching of every run a stopped server left unfinished, from the
    /// `watchdog.json` it wrote last, before this server serves any stream (see `watchdog`
    /// for what is carried and the rules). One listing of `runs/` and one small read per run,
    /// 32 at a time. One listing of watchdog-recheck/ identifies finished or abandoned runs
    /// reopened with recording off. Settled runs with unreadable judge reports also get
    /// another pass when recording and intake are on. A run whose status
    /// cannot be used is logged and watched afresh when its ranks connect. What a server killed
    /// before its next status had not written is read from the store too: the ranks of an unfinished
    /// run its status does not name, and every rank of a run with no status (with the status file
    /// on), one listing of each such run and two reads a rank. A rank past the `world_size` of the
    /// status is taken up only when the store first saw an attempt of it since that status was
    /// written, as when the job was started again with more ranks; an older one is of a larger job
    /// before this one, and is left alone. Returns the number of runs taken up from a status; an
    /// error means the store could not be listed or a reopened job could not be verified.
    pub async fn restore_watchdog(&self) -> Result<usize, crate::storage::Error> {
        let runs = self.storage.list_runs().await?;
        let marked = self.storage.statuses_to_recheck().await?;
        locked(&self.recheck).extend(marked);
        let documents: Vec<_> = futures::stream::iter(runs)
            .map(|run_id| async move {
                let status = self.prior_status(&run_id).await;
                (run_id, status)
            })
            .buffer_unordered(RESTORE_CONCURRENCY)
            .collect()
            .await;
        let now = Instant::now();
        let mut restored = 0;
        let mut taken_up = Vec::new();
        let mut settled = Vec::new();
        let mut unseen = Vec::new();
        let mut last = HashMap::new();
        for (run_id, status) in documents {
            // Only a confirmed absence rules out a finished status predating a later retry.
            if matches!(status, Ok(Some(_))) || (self.config.watchdog_interval.is_zero() && status.is_err()) {
                locked(&self.statused).insert(run_id.clone());
            }
            let recheck = locked(&self.recheck).contains(&run_id);
            match status {
                Ok(Some(status)) => match self.watchdog.restore_status(&run_id, &status, now, recheck) {
                    Ok(true) => {
                        restored += 1;
                        taken_up.extend(self.watchdog.rank_keys(&run_id));
                        let world_size = status["world_size"].as_i64().unwrap_or(i64::MAX);
                        let written_at = status["written_at_ms"].as_i64().unwrap_or(0);
                        last.insert(run_id.clone(), (world_size, written_at));
                        unseen.push(run_id);
                    }
                    Ok(false) => {
                        if let Some(remembered) = Remembered::of(&status) {
                            if self.config.judge_intake
                                && !self.config.watchdog_interval.is_zero()
                                && status["run_state"]["reasons"].as_array().is_some_and(|reasons| {
                                    reasons.iter().any(|reason| reason["code"] == "reports_unavailable")
                                })
                            {
                                self.watchdog.take_up(&run_id, &status, false, None, now);
                                taken_up.extend(self.watchdog.rank_keys(&run_id));
                                restored += 1;
                                continue;
                            }
                            settled.push((
                                status["written_at_ms"].as_i64().unwrap_or(0),
                                run_id.clone(),
                                remembered,
                            ));
                        }
                    }
                    Err(reason) if recheck => return Err(format!("cannot recheck {run_id}: {reason}").into()),
                    Err(reason) => {
                        crate::say_err!("tensorquill-server: not resuming the watchdog of {run_id}: {reason}")
                    }
                },
                Ok(None) if self.config.watchdog_interval.is_zero() => {}
                Ok(None) => unseen.push(run_id),
                Err(error) if recheck => return Err(format!("cannot recheck {run_id}: {error}").into()),
                Err(error) => {
                    crate::say_err!("tensorquill-server: cannot read the watchdog status of {run_id}: {error}")
                }
            }
        }
        settled.sort_by_key(|(written_at, _, _)| *written_at);
        {
            let mut let_go = locked(&self.let_go);
            for (_, run_id, remembered) in settled {
                let_go.insert(run_id, Some(remembered));
            }
        }
        let read: Vec<_> = futures::stream::iter(taken_up)
            .map(|key| async move { (self.restore_order(&key, now).await, key) })
            .buffer_unordered(RESTORE_CONCURRENCY)
            .collect()
            .await;
        for (result, key) in read {
            match result {
                Ok(()) => {}
                Err(error) if locked(&self.recheck).contains(&key.0) => {
                    return Err(format!("cannot recheck {} rank {}: {error}", key.0, key.1).into());
                }
                Err(error) => crate::say_err!(
                    "tensorquill-server: the attempt order of {} rank {} is read later: {error}",
                    key.0,
                    key.1
                ),
            }
        }
        for (run_id, ranks) in self.stored_ranks(unseen).await {
            let mut ranks = match ranks {
                Ok(ranks) => ranks,
                Err(error) if locked(&self.recheck).contains(&run_id) => {
                    return Err(format!("cannot recheck {run_id}: {error}").into());
                }
                Err(error) => {
                    crate::say_err!("tensorquill-server: not resuming the watchdog of {run_id}: {error}");
                    continue;
                }
            };
            if let Some((world_size, written_at)) = last.get(&run_id) {
                let since = |entry: &AttemptEntry| entry.first_seen_ms >= *written_at;
                ranks.retain(|rank| i64::from(rank.rank) < *world_size || rank.order.entries.iter().any(since));
            } else if self.watchdog.given_up(&ranks).is_some() {
                continue;
            }
            self.watchdog
                .take_up_stored(&run_id, ranks, Duration::ZERO, Instant::now());
        }
        Ok(restored)
    }

    async fn restore_order(&self, key: &Key, now: Instant) -> Result<(), crate::storage::Error> {
        let order = self.storage.read_attempts(&key.0, key.1).await?;
        self.check_reopened_order(key, order.is_some()).await?;
        if let Some(order) = order {
            let has_end = order.end.is_some();
            self.watchdog.load_order(key, order, now);
            if has_end || locked(&self.recheck).contains(&key.0) {
                let parts = self.storage.newest_part(&key.0, key.1).await?;
                if parts.as_ref().is_some_and(|parts| !parts.order.on_disk) && locked(&self.recheck).contains(&key.0) {
                    return Err("attempt order changed during recheck".into());
                }
                self.watchdog.restore_end(key, parts.map(|parts| parts.newest), now);
            }
        }
        Ok(())
    }

    /// Numeric order is a fallback for older stores. It cannot verify a newer close in a
    /// temporarily unreadable order. Leave the marker and old status intact for a fresh start.
    async fn check_reopened_order(&self, key: &Key, read: bool) -> Result<(), crate::storage::Error> {
        if !read && locked(&self.recheck).contains(&key.0) && !self.storage.attempts_absent(&key.0, key.1).await {
            return Err(format!("cannot read attempts.json of {} rank {}", key.0, key.1).into());
        }
        Ok(())
    }

    /// Takes up a run this server neither holds nor remembers from what is stored of its ranks, for a status to be
    /// written of it: as at a start, but a run given up by its age ([`Watchdog::given_up`]) is taken up too, gone for
    /// as long, so that it reads abandoned and is let go of again. Nothing with the status file off.
    ///
    /// [`Watchdog::given_up`]: crate::watchdog::Watchdog::given_up
    pub(super) async fn take_up_unwatched(&self, run_id: &str) -> Result<(), crate::storage::Error> {
        if self.config.watchdog_interval.is_zero() {
            return Ok(());
        }
        for (run_id, ranks) in self.stored_ranks(vec![run_id.to_string()]).await {
            let ranks = ranks?;
            let quiet = self.watchdog.given_up(&ranks).unwrap_or_default();
            self.watchdog.take_up_stored(&run_id, ranks, quiet, Instant::now());
        }
        Ok(())
    }

    /// What the store holds of each rank of `runs` the watchdog does not hold: its order of attempts and its newest
    /// part, 32 reads at a time. A run is an error when a read of it failed.
    async fn stored_ranks(
        &self,
        runs: Vec<String>,
    ) -> BTreeMap<String, Result<Vec<StoredRank>, crate::storage::Error>> {
        let listed: Vec<_> = futures::stream::iter(runs)
            .map(|run_id| async move { (self.storage.list_ranks(&run_id).await, run_id) })
            .buffer_unordered(RESTORE_CONCURRENCY)
            .collect()
            .await;
        let mut found = BTreeMap::new();
        let mut unseen: Vec<Key> = Vec::new();
        for (ranks, run_id) in listed {
            let ranks = ranks.map(|ranks| {
                let keys = ranks.into_iter().map(|rank| (run_id.clone(), rank));
                unseen.extend(keys.filter(|key| rank_taken(i64::from(key.1)) && !self.watchdog.holds(key)));
                Vec::new()
            });
            found.insert(run_id, ranks);
        }
        let read: Vec<_> = futures::stream::iter(unseen)
            .map(|key| async move { (self.stored_rank(&key).await, key.0) })
            .buffer_unordered(RESTORE_CONCURRENCY)
            .collect()
            .await;
        for (rank, run_id) in read {
            match (rank, found.get_mut(&run_id)) {
                (Ok(Some(rank)), Some(Ok(ranks))) => ranks.push(rank),
                (Err(error), _) => {
                    found.insert(run_id, Err(error));
                }
                _ => {}
            }
        }
        found
    }

    /// What the store holds of one rank, none for a folder with no part and no order of attempts.
    async fn stored_rank(&self, key: &Key) -> Result<Option<StoredRank>, crate::storage::Error> {
        if let Some(parts) = self.storage.newest_part(&key.0, key.1).await? {
            self.check_reopened_order(key, parts.order.on_disk).await?;
            let (attempt, last_step) = parts.newest;
            return Ok(Some(StoredRank {
                rank: key.1,
                order: parts.order,
                newest: Some((attempt, (last_step != i64::MAX).then_some(last_step))),
            }));
        }
        let order = self.storage.read_attempts(&key.0, key.1).await?;
        self.check_reopened_order(key, order.is_some()).await?;
        Ok(order.map(|order| StoredRank {
            rank: key.1,
            order,
            newest: None,
        }))
    }

    /// Writes `runs/<run_id>/watchdog.json` for each run whose status changed since it was last
    /// written: its summary, a rank's state, stream or last step, its counts of rows dropped, batches
    /// refused, rows not newer and steps confirmed late (the last three since wave AF; until then a
    /// status that only gained one of them waited for the periodic write), the ranks missing or compared. The
    /// clock fields change every time, so they do not count. An unchanged status is still
    /// written again once `status_refresh` has passed, unless the run finished: a reader has
    /// only this file to tell that the server is still watching a run in which nothing moves.
    pub async fn write_watchdog(&self) {
        if self.config.judge_intake {
            for run in locked(&self.intake).values_mut() {
                run.given = false;
            }
        }
        let made = Instant::now();
        let statuses = self.watchdog.statuses(made, true);
        let idle = self.idle_runs(&statuses);
        let written = self.write_statuses(statuses, &idle, made).await;
        self.evict_settled(Some(&written));
    }

    /// The last write before the server stops. A finished run keeps its verdict, which does not
    /// depend on the server; every other run's status says the server stopped.
    pub async fn write_watchdog_stopped(&self) {
        self.write_watchdog().await;
        let now = Instant::now();
        let (live, mut stopped) = self.watchdog.statuses_live_and_stopped(now);
        #[cfg(test)]
        if let Some(run) = injected::run_between_views(self as *const Self as usize) {
            self.watchdog.stream_opened(&(run, 0), now);
        }
        stopped.retain(|run_id, _| live.get(run_id).is_none_or(|status| status["summary"] != "finished"));
        self.write_statuses(stopped, &std::collections::HashSet::new(), now)
            .await;
    }

    /// Keep the owner's clean end in the attempt order when the status file is off or a live
    /// status could land after the last, stopped one. The sender's wait stays bounded either way.
    pub(super) async fn end_written(&self, key: &Key) {
        if !self.config.watchdog_interval.is_zero()
            && (self.status_written(&key.0, None).await || !*self.stopping.borrow())
        {
            return;
        }
        if let Err(error) = self.store_end(key).await {
            crate::say_err!(
                "tensorquill-server: cannot store the end of {} rank {}: {error}",
                key.0,
                key.1
            );
        }
    }

    /// Serialize the end and any withdrawal with placements of this rank. Never overwrite
    /// a newer order or create one for an unplaced attempt.
    pub(super) async fn store_end(&self, key: &Key) -> Result<(), crate::storage::Error> {
        // Keep eviction from dropping this rank's order lock during the write.
        let _buffer = self.buffer(key);
        let lock = locked(&self.order_locks).entry(key.clone()).or_default().clone();
        let _held = lock.lock().await;
        let mut order = self.watchdog.order(key);
        if !order.on_disk {
            return Ok(());
        }
        let end = self.watchdog.rank_end(key);
        if end.is_none() && order.end.is_none() {
            return Ok(());
        }
        order.end = end.map(|mut end| {
            end["written_at_ms"] = serde_json::json!(std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis());
            end
        });
        self.storage.write_attempts(&key.0, key.1, &order).await?;
        self.watchdog.set_order(key, order, Instant::now());
        Ok(())
    }

    /// Returns once the run's status on the store has everything told of the run before this call: written now, not
    /// at the next pass, so that what a caller is then told is kept outlives a server that is killed. Callers that
    /// come together share a write. Nothing to wait for with the status file off, for a run no rank of which is held
    /// (its last status has been written). Stop waits for the current judge request before writing final statuses,
    /// so a comparison in progress must finish its write even during shutdown.
    pub(super) async fn status_written(&self, run_id: &str, candidate: Option<Comparison>) -> bool {
        if self.config.watchdog_interval.is_zero() || self.watchdog.rank_keys(run_id).is_empty() {
            return candidate.is_none();
        }
        let told = Instant::now();
        let turn = self.watchdog.status_turn(run_id);
        let mut last = turn.lock().await;
        if candidate.is_none() && last.is_some_and(|made| made > told) {
            return true;
        }
        if self.config.judge_intake && !self.intake_loaded(run_id).await {
            return false;
        }
        let made = Instant::now();
        let Some((_, status)) = self.watchdog.status_of(run_id, made) else {
            return candidate.is_none();
        };
        if candidate.is_none() && *self.stopping.borrow() {
            return false;
        }
        if let Err(error) = self.write_status_made(run_id, status, made, candidate.as_ref()).await {
            crate::say_err!("tensorquill-server: cannot write the watchdog status of {run_id}: {error}");
            if candidate.is_some() {
                // A failed directory sync can leave the new file visible. Repair it in this turn,
                // with the last accepted comparison. On a continuing outage the next pass must write.
                locked(&self.written).remove(run_id);
                let now = Instant::now();
                if let Some((_, status)) = self.watchdog.status_of(run_id, now) {
                    match self.write_status_made(run_id, status, now, None).await {
                        Ok(_) => *last = Some(now),
                        Err(error) => crate::say_err!(
                            "tensorquill-server: cannot restore the accepted comparison of {run_id}: {error}"
                        ),
                    }
                }
            }
            return false;
        }
        if let Some(candidate) = candidate {
            let mut intake = locked(&self.intake);
            let run = intake.entry(run_id.to_string()).or_default();
            run.cross_rank = Some(candidate);
            run.given = true;
        }
        *last = Some(made);
        true
    }

    /// Writes each status that changed (`write_watchdog`), as it was at `made`, each in its run's turn
    /// ([`crate::watchdog::StatusTurn`]): one made before the status the store has by then is left out. Returns, for
    /// the runs of `idle` whose status is now on the store as given (written, or unchanged since it was), what of it
    /// the watchdog made ([`crate::watchdog::status_key`]): what letting the run go is decided against.
    async fn write_statuses(
        &self,
        statuses: std::collections::BTreeMap<String, serde_json::Value>,
        idle: &std::collections::HashSet<String>,
        made: Instant,
    ) -> HashMap<String, String> {
        let mut as_written = HashMap::new();
        for (run_id, status) in statuses {
            let turn = self.watchdog.status_turn(&run_id);
            let mut last = turn.lock().await;
            if last.is_some_and(|last| last > made) {
                continue;
            }
            if self.config.judge_intake && !self.intake_loaded(&run_id).await {
                continue;
            }
            match self.write_status_made(&run_id, status, made, None).await {
                Ok(watched) => {
                    *last = Some(made);
                    if idle.contains(&run_id)
                        && locked(&self.intake).get(&run_id).is_none_or(|run| run.reports_loaded())
                    {
                        as_written.insert(run_id, watched);
                    }
                }
                Err(error) => {
                    crate::say_err!("tensorquill-server: cannot write the watchdog status of {run_id}: {error}")
                }
            }
        }
        as_written
    }

    /// Writes one run's status, made at `made`, unless what the store has says the same and is not due to be
    /// refreshed. Returns what of it the watchdog made ([`crate::watchdog::status_key`]). The caller holds the run's
    /// turn.
    async fn write_status_made(
        &self,
        run_id: &str,
        mut status: serde_json::Value,
        made: Instant,
        candidate: Option<&Comparison>,
    ) -> Result<String, crate::storage::Error> {
        // A comparison can be accepted or refused while this status is waiting for its turn.
        let original = self.cross_rank_into(run_id, &mut status, candidate);
        let replica_version = status
            .as_object_mut()
            .and_then(|status| status.remove("replica_version"))
            .unwrap_or_default();
        status["refresh_seconds"] = serde_json::json!(self.config.status_refresh.as_secs_f64());
        let mut reports: BTreeMap<i32, RankReport> = locked(&self.reports)
            .iter()
            .filter(|((run, _), _)| run == run_id)
            .map(|((_, rank), report)| (*rank, report.clone()))
            .collect();
        for (rank, report) in &mut reports {
            let key = (run_id.to_string(), *rank);
            let Some(stored) = locked(&self.stored).get(&key).copied() else {
                continue;
            };
            let at = reported(report);
            if stored.newest.is_some_and(|newest| behind(at, newest)) {
                report.behind |= stored
                    .behind_since
                    .is_none_or(|since| made.saturating_duration_since(since) >= self.config.report_grace);
            }
            if let Some(count) = report.training_parts.filter(|_| !report.behind) {
                // Ordinarily the intake listing suffices. Recheck only an earlier attempt's
                // publication or its race with intake, never by incrementing a replayed create.
                let listed = match stored.training_parts {
                    Some((through, n)) if through == at => Some(n),
                    _ => {
                        let n = self
                            .storage
                            .report_parts(run_id, *rank, Some(at))
                            .await
                            .ok()
                            .flatten()
                            .map(|parts| parts.training_parts);
                        if let (Some(entry), Some(n)) = (locked(&self.stored).get_mut(&key), n) {
                            entry.listed(stored.history_version, at, n);
                        }
                        n
                    }
                };
                report.behind |= listed != Some(count);
            }
        }
        status["run_state"] = crate::watchdog::run_state_with_intake(&status, &reports, self.config.judge_intake);
        if let Some(run) = locked(&self.intake).get(run_id) {
            run.note_unavailable(&mut status["run_state"]);
        }
        let watched = crate::watchdog::status_key(&status);
        let signature = serde_json::json!({
            "watched": watched,
            "duplicates": status["duplicate_batches"],
            "compared": status["ranks_compared"],
            "replica": replica_version,
            "run_state": status["run_state"],
        })
        .to_string();
        let fresh = locked(&self.written).get(run_id).is_some_and(|(written, at)| {
            *written == signature
                && (status["summary"] == "finished"
                    || status["abandoned"] == true
                    || !status_refresh_due(made.saturating_duration_since(*at), self.config.status_refresh))
        });
        if fresh {
            self.note_settled(run_id, &status, made);
            return Ok(watched);
        }
        let started = Instant::now();
        if let Some(original) = original {
            self.storage
                .write_status_document(run_id, &original.status(&status))
                .await?;
        } else {
            self.storage.write_status(run_id, &status).await?;
        }
        if locked(&self.recheck).remove(run_id) {
            if let Err(error) = self.storage.status_rechecked(run_id).await {
                crate::say_err!("tensorquill-server: rechecking {run_id} at the next start: {error}");
            }
        }
        self.note_settled(run_id, &status, started);
        locked(&self.written).insert(run_id.to_string(), (signature, started));
        Ok(watched)
    }

    /// Runs `write_watchdog` every `watchdog_interval` until `stop`, which lets a write in
    /// progress finish, so no live status can land after the stopped one. With an interval of
    /// zero no file is written: every `DEFAULT_WATCHDOG_INTERVAL` the runs settled in memory are
    /// let go of (`evict_settled`), and nothing else. Beside it, for as long as the ingest is held, a task of its own
    /// tells the watchdog that the server runs ([`Watchdog::running`]).
    ///
    /// [`Watchdog::running`]: crate::watchdog::Watchdog::running
    pub fn spawn_watchdog(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let running = Arc::downgrade(self);
        tokio::spawn(async move {
            while let Some(ingest) = running.upgrade() {
                ingest.watchdog.running(Instant::now());
                drop(ingest);
                tokio::time::sleep(RUNNING_EVERY).await;
            }
        });
        let ingest = self.clone();
        let mut stopping = self.stopping.subscribe();
        tokio::spawn(async move {
            let period = ingest.config.watchdog_interval;
            let mut ticker = tokio::time::interval(if period.is_zero() {
                DEFAULT_WATCHDOG_INTERVAL
            } else {
                period
            });
            loop {
                tokio::select! {
                    biased;
                    _ = stopping.wait_for(|stop| *stop) => return,
                    _ = ticker.tick() => {}
                }
                if period.is_zero() {
                    let now = Instant::now();
                    for (run_id, status) in ingest.watchdog.statuses(now, true) {
                        ingest.note_settled(&run_id, &status, now);
                    }
                    ingest.evict_settled(None);
                } else {
                    ingest.write_watchdog().await;
                }
            }
        })
    }
}

/// Returns whether a cached watchdog status older than `elapsed` should be rewritten.
///
/// Subtracts a small fraction of `status_refresh` (capped at 500 ms) so sub-second timer and
/// write-latency jitter on discrete watchdog ticks does not defer a 30 s refresh to 40 s.
pub(super) fn status_refresh_due(elapsed: Duration, status_refresh: Duration) -> bool {
    let margin = (status_refresh / 10).min(Duration::from_millis(500));
    elapsed >= status_refresh.saturating_sub(margin)
}
