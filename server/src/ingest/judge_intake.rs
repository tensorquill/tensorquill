//! The ingest's side of the judge's intake (one-engine contract section 3; the HTTP side and the checks of
//! what is given are in `judge.rs`): a rank's report stored as its `incidents.json` and held for the run
//! state (I3 to I5, I7), a run's cross-rank object held and written into its statuses (I6), and, at a start
//! or when a run comes back, the reports and the cross-rank object stored before taken up (I8).
//!
//! **One at a time.** Every intake call holds `intake_lock` from its first look at what is held to its
//! last change, so two reports of a rank are compared, written and held in the order they came, and the
//! server's stop waits for the one in progress before its last statuses (`Ingest::stop`); a call that
//! comes once the server is stopping is `503`.
//!
//! **What is looked at.** A report's rank is looked up in the store, not in memory: one listing of the
//! rank's folder and one read of its `attempts.json` a call ([`Storage::newest_part`]), so a rank with no
//! part is `404` and a report is dated against what is stored also after a restart. What the server holds
//! of a rank is the last report taken (`reports`), or, with none held, the rank's stored `incidents.json`
//! (one read more); one before it in the rank's order of attempts, or of the same attempt with a lower
//! `last_step`, is `409 report_before_held`; the same `(attempt, last_step)` again replaces it. A report ahead of
//! the store (I5b, the coordinator's rule of Nov 30, 2026: its attempt has no part stored for the rank, or it stops
//! after the last step stored for its attempt) is `409 report_ahead_of_store`, and nothing is held or written; a
//! report whose `last_step` is null judged no step, so it is never ahead (it is taken, and reads behind). A stored
//! report ahead of the store (written before I5b) is not compared with and not taken up.
//!
//! **Taken up again.** A stored report is taken up at a start, or when its run comes back, when it is of the
//! attempt of the rank's newest part and stops at that part's last step (neither behind nor, since I5b, ahead):
//! a marked report must also cover every training part. This does not check the report's `checked` kinds or `thresholds` as
//! `read_server_report` in `evidence.py` looks at them. The run's cross-rank fields are taken from its status at the
//! first status pass that holds the run (`intake_loaded`), at a start as when a run comes back.
//!
//! **Runs the server does not watch.** A report of a rank of a run let go of (finished, and settled past
//! `evict_after`, or found finished at a start) is stored, and brings the run back as news of it does
//! (`recall`, `told`), so its status is written again with the new report (a finished run let go of keeps
//! its finished state). A report of a run with no status this server knows of (the status file off) is stored and
//! not held: nothing would read it. A cross-rank object is kept in no other file, so a run this server holds nothing
//! of is taken up from what is stored of it and its status written with the object; with the status file off the
//! object is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use futures::future::BoxFuture;
use futures::StreamExt;
use serde_json::value::RawValue;
use serde_json::{json, Value};

use super::{behind, folder_key, locked, reported, Comeback, Ingest, Key, RESTORE_CONCURRENCY};
use crate::judge::{
    check_cross_rank, read_report, with_attempt_order, JudgeIntake, Refusal, ReportFacts, CROSS_RANK_KEYS,
};
use crate::storage::StoredParts;
use crate::watchdog::{rank_taken, RankReport};

/// What the intake holds of a run the watchdog holds: the last cross-rank object, by its version (a count
/// of the objects taken, so a new one rewrites the status), and whether its stored reports have been read.
/// A run is here once the cross-rank fields of its status written before (if any) have been taken up.
#[derive(Default)]
pub(super) struct IntakeRun {
    pub(super) cross_rank: Option<Comparison>,
    /// None before listing, then only the ranks whose reports could not be read.
    reports_left: Option<Vec<i32>>,
    last_incidents: BTreeSet<String>,
    /// The judge gave a report or a cross-rank object of the run since the last status pass began: the statuses
    /// that pass writes may be from before it, so the pass does not let the run go (`Ingest::evict_runs`).
    pub(super) given: bool,
}

impl IntakeRun {
    pub(super) fn reports_loaded(&self) -> bool {
        self.reports_left.as_ref().is_some_and(Vec::is_empty)
    }

    /// A lost read must not clear a previously reported incident, even if the rank belongs
    /// to an earlier job and therefore does not appear among the current ranks.
    pub(super) fn note_unavailable(&self, state: &mut Value) {
        if self.reports_loaded() {
            return;
        }
        let mut detail = "Some stored reports from the judge could not be read.".to_string();
        let severity = if self.last_incidents.is_empty() {
            "unknown"
        } else {
            detail.push_str(" The last status listed incidents: ");
            detail.push_str(&self.last_incidents.iter().cloned().collect::<Vec<_>>().join(", "));
            "unhealthy"
        };
        if state["state"] != "unhealthy" {
            state["state"] = json!(severity);
        }
        if let Some(reasons) = state["reasons"].as_array_mut() {
            reasons.push(
                json!({"state":severity, "code":"reports_unavailable", "kinds":self.last_incidents, "detail":detail}),
            );
        }
    }
}

/// Where a status holds the keys of the cross-rank object that the server does not read, as they were given: under
/// one key of their own, since a status has keys of its own that one of them could name.
const UNREAD: &str = "cross_rank_unread";

pub(super) struct Comparison {
    version: u64,
    object: Value,
    original: Option<Arc<OriginalFields>>,
}

/// The ordinary parser checks depth and numeric range but represents integers wider than
/// i64/u64 as floats. Keep just the affected fields as JSON too. This leaves numeric checks
/// and the meaning of keys such as serde_json's special number key alone.
pub(super) struct OriginalFields(BTreeMap<&'static str, BTreeMap<String, Box<RawValue>>>);

impl OriginalFields {
    fn read(object: &Value, text: &[u8], from_status: bool) -> Option<Arc<Self>> {
        fn may_round(value: &Value) -> bool {
            match value {
                Value::Number(number) => {
                    number.is_f64() && number.as_f64().is_some_and(|n| n.abs() >= -(i64::MIN as f64))
                }
                Value::Array(items) => items.iter().any(may_round),
                Value::Object(items) => items.values().any(may_round),
                _ => false,
            }
        }
        if !may_round(object) {
            return None;
        }
        let fields: BTreeMap<String, &RawValue> = serde_json::from_slice(text).ok()?;
        let mut kept = BTreeMap::new();
        for section in ["replica", "duplicate_batches", UNREAD] {
            let unread = section == UNREAD;
            let values = if unread { object } else { &object[section] };
            let needed = |key: &str| (!unread || !CROSS_RANK_KEYS.contains(&key)) && may_round(&values[key]);
            if !values
                .as_object()
                .is_some_and(|members| members.keys().any(|key| needed(key)))
            {
                continue;
            }
            let nested: BTreeMap<String, &RawValue>;
            let source = if unread && !from_status {
                &fields
            } else {
                nested = serde_json::from_str(fields.get(section)?.get()).ok()?;
                &nested
            };
            let originals = source
                .iter()
                .filter(|(key, _)| needed(key))
                .map(|(key, raw)| (key.clone(), (*raw).to_owned()))
                .collect();
            kept.insert(section, originals);
        }
        Some(Arc::new(Self(kept)))
    }

    /// Use the original values wherever the status repeats a comparison field, including
    /// the duplicate-batches incident. Keep the incident's own kind and class.
    pub(super) fn status<'a>(&'a self, status: &'a Value) -> impl serde::Serialize + 'a {
        #[derive(serde::Serialize)]
        #[serde(untagged)]
        enum Field<'a> {
            Parsed(&'a Value),
            Original(&'a RawValue),
            Object(BTreeMap<&'a str, Field<'a>>),
            Array(Vec<Field<'a>>),
        }
        let fields = |section: &str, object: &'a Value, incident: bool| {
            let mut result = BTreeMap::new();
            for (key, value) in object.as_object().into_iter().flatten() {
                let raw = self.0.get(section).and_then(|entries| entries.get(key));
                let field = match raw {
                    Some(raw) if !incident || !matches!(key.as_str(), "kind" | "class") => Field::Original(raw),
                    _ => Field::Parsed(value),
                };
                result.insert(key.as_str(), field);
            }
            Field::Object(result)
        };
        let mut document = BTreeMap::new();
        for (key, value) in status.as_object().into_iter().flatten() {
            let field = if self.0.contains_key(key.as_str()) {
                fields(key, value, false)
            } else if key == "incidents" && self.0.contains_key("duplicate_batches") {
                Field::Array(
                    value
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|incident| {
                            if incident["kind"] == "duplicate_batches" {
                                fields("duplicate_batches", incident, true)
                            } else {
                                Field::Parsed(incident)
                            }
                        })
                        .collect(),
                )
            } else {
                Field::Parsed(value)
            };
            document.insert(key.as_str(), field);
        }
        document
    }
}

/// The cross-rank fields of a status written before, as the judge gives them, the keys the server does not read
/// among them: none when it has none of them, or when they are not in the shapes the judge's object must have.
fn cross_rank_of_status(status: &Value) -> Option<Value> {
    let fields = ["duplicate_batches", "ranks_compared", "replica"];
    if !fields.iter().any(|key| status.get(key).is_some()) {
        return None;
    }
    let mut object = json!({
        "duplicate_batches": status.get("duplicate_batches").cloned().unwrap_or(Value::Null),
        "ranks_compared": status.get("ranks_compared").cloned().unwrap_or_else(|| json!([])),
        "replica": status.get("replica").cloned().unwrap_or(Value::Null),
    });
    for (key, value) in status.get(UNREAD).and_then(Value::as_object).into_iter().flatten() {
        if !CROSS_RANK_KEYS.contains(&key.as_str()) {
            object[key] = value.clone();
        }
    }
    check_cross_rank(&object).is_ok().then_some(object)
}

/// I5b: why a report at `(attempt, last_step)` is ahead of the rank's stored parts, if it is: its attempt has no
/// part stored for the rank, or it stops after the last step stored for that attempt.
fn ahead_of_store(attempt: i64, last_step: Option<i64>, parts: &StoredParts) -> Option<Refusal> {
    let ahead = |why: String| {
        Some(Refusal::new(
            409,
            "report_ahead_of_store",
            format!("the report is ahead of the store: {why}"),
        ))
    };
    let Some(stored) = parts.last_steps.get(&attempt) else {
        return ahead(format!("attempt {attempt} has no part stored for the rank"));
    };
    match last_step {
        Some(step) if step > *stored => ahead(format!(
            "it stops at step {step} of attempt {attempt}, and the newest part stored for that attempt ends at step {stored}"
        )),
        _ => None,
    }
}

fn store_refusal(error: impl std::fmt::Display) -> Refusal {
    crate::say_err!("tensorquill-server: the judge's intake cannot use the store: {error}");
    store_unavailable()
}

fn store_unavailable() -> Refusal {
    Refusal::new(
        503,
        "store_unavailable",
        "the store refused the request; the server's log has the cause",
    )
}

fn rank_report(facts: ReportFacts, parts: &StoredParts) -> RankReport {
    let mut report = RankReport::of_names(facts.attempt, facts.last_step, facts.kinds, facts.checks);
    report.training_parts = facts.training_parts.count();
    report.behind = facts.training_parts.behind(parts.training_parts);
    report
}

impl Ingest {
    fn history_version(&self, key: &Key) -> u64 {
        locked(&self.stored).get(key).map_or(0, |stored| stored.history_version)
    }

    fn intake_refusal(&self) -> Option<Refusal> {
        if !self.config.judge_intake {
            return Some(Refusal::not_found("this server takes no reports from a judge"));
        }
        if *self.stopping.borrow() {
            return Some(Refusal::new(503, "stopping", "the server is stopping"));
        }
        None
    }

    fn next_intake_version(&self) -> u64 {
        self.intake_version.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Refuses a run whose stored parts are another run's, whose ID differs only in the case of a letter, as its rows
    /// are refused ([`crate::storage::Storage::own_folder`]). Asked only of a run with a part stored: asked of any
    /// other it would make the folder this run's.
    fn stored_as_named(&self, run_id: &str) -> Result<(), Refusal> {
        self.storage
            .own_folder(run_id)
            .map_err(|taken| Refusal::bad(taken.to_string()))
    }

    /// I3 to I5, I7: `report`, the judge's text, read and checked, stored as the rank's `incidents.json` with
    /// `attempt_order` added, and held for the run state when the watchdog holds the run. A run ID no run can
    /// have (`read::possible_run_id`, the rule a stream's run ID is taken by: its characters, and no longer
    /// than a folder's name) is `404` before the store is asked.
    async fn take_report(&self, run_id: &str, rank: i32, report: Vec<u8>) -> Result<(), Refusal> {
        if let Some(refusal) = self.intake_refusal() {
            return Err(refusal);
        }
        let facts = read_report(&report, run_id, rank)?;
        let no_part = || Refusal::not_found(format!("no part is stored for run {run_id:?} rank {rank}"));
        if !crate::read::possible_run_id(run_id) {
            return Err(no_part());
        }
        let key = folder_key(run_id, rank).map_err(|_| no_part())?;
        let _one = self.intake_lock.lock().await;
        if *self.stopping.borrow() {
            return Err(Refusal::new(503, "stopping", "the server is stopping"));
        }
        let _pinned = self.pinned(&key.0);
        let version = self.history_version(&key);
        let parts = self
            .storage
            .report_parts(&key.0, key.1, facts.last_step.map(|step| (facts.attempt, step)))
            .await
            .map_err(store_refusal)?
            .ok_or_else(no_part)?;
        self.stored_as_named(&key.0)?;
        let (listed, order) = (parts.newest, &parts.order);
        let (attempt, last_step) = (facts.attempt, facts.last_step);
        if let Some(refusal) = ahead_of_store(attempt, last_step, &parts) {
            return Err(refusal);
        }
        let taken = rank_report(facts, &parts);
        let place = |at: (i64, i64)| (order.position(at.0), at.1);
        let in_memory = locked(&self.reports).get(&key).map(reported);
        let held = match in_memory {
            Some(held) => Some(held),
            None => self.stored_report_at(&key, &parts).await.map_err(store_refusal)?,
        };
        if let Some(held) = held {
            if place(reported(&taken)) < place(held) {
                return Err(Refusal::new(
                    409,
                    "report_before_held",
                    format!(
                        "the report stops at step {} of attempt {attempt}, before the one held (step {} of attempt {}) in the rank's order of attempts",
                        last_step.map_or_else(|| "none".to_string(), |step| step.to_string()),
                        if held.1 == i64::MIN { "none".to_string() } else { held.1.to_string() },
                        held.0
                    ),
                ));
            }
        }
        let text = bytes::Bytes::from(with_attempt_order(report, order.kind()));
        self.storage
            .write_incidents_text(&key.0, key.1, text)
            .await
            .map_err(store_refusal)?;
        if let Err(error) = self.recall(&key).await {
            crate::say_err!(
                "tensorquill-server: the judge's report of {} rank {} is stored; the run's status is not read: {}",
                key.0,
                key.1,
                error.message()
            );
            return Ok(());
        }
        self.told(&key, Comeback::Same, || {
            if !self.watchdog.holds(&key) && self.watchdog.rank_keys(run_id).is_empty() {
                return;
            }
            let at = reported(&taken);
            locked(&self.reports).insert(key.clone(), taken);
            if let Some(run) = locked(&self.intake).get_mut(&key.0) {
                run.given = true;
            }
            let mut stored = locked(&self.stored);
            let entry = stored.entry(key.clone()).or_default();
            entry.listed(version, at, parts.training_parts);
            if !behind(at, *entry.newest.get_or_insert(listed)) {
                entry.behind_since = None;
            }
        });
        Ok(())
    }

    /// Where the rank's stored `incidents.json` stops, when it is a report (the keys the intake checks): what a
    /// report given while nothing is held is compared with (I5).
    /// A stored report ahead of the store (one written before I5b) is not one: nothing is compared with it.
    async fn stored_report_at(
        &self,
        key: &Key,
        parts: &StoredParts,
    ) -> Result<Option<(i64, i64)>, crate::storage::Error> {
        let Some(text) = self.storage.read_incidents_text(&key.0, key.1).await? else {
            return Ok(None);
        };
        Ok(read_report(&text, &key.0, key.1)
            .ok()
            .filter(|facts| ahead_of_store(facts.attempt, facts.last_step, parts).is_none())
            .map(|facts| (facts.attempt, facts.last_step.unwrap_or(i64::MIN))))
    }

    /// I6: the run's cross-rank object (checked), held and written into every status of the run, the first of them
    /// before this returns: no other file holds the object. A status that cannot be written is `503`; the judge
    /// must give the object again. A run with no part stored is `404`.
    async fn take_cross_rank(&self, run_id: &str, object: Value, text: Option<Vec<u8>>) -> Result<(), Refusal> {
        if let Some(refusal) = self.intake_refusal() {
            return Err(refusal);
        }
        check_cross_rank(&object)?;
        // `read_cross_rank` refuses the key in a text, also where the object read of the text would not show it.
        if text.is_none() {
            crate::judge::check_reserved_key(&object)?;
        }
        let original = text
            .as_deref()
            .and_then(|text| OriginalFields::read(&object, text, false));
        drop(text);
        if let Some(fields) = &original {
            for (key, raw) in fields.0.get(UNREAD).into_iter().flatten() {
                crate::judge::check_retained_depth(key, raw, false)?;
            }
            if let Some(duplicates) = fields.0.get("duplicate_batches") {
                for (key, raw) in duplicates {
                    if !matches!(key.as_str(), "kind" | "class") {
                        crate::judge::check_retained_depth("duplicate_batches", raw, true)?;
                    }
                }
            }
        }
        let no_part = || Refusal::not_found(format!("no part is stored for run {run_id:?}"));
        if !crate::read::possible_run_id(run_id) {
            return Err(no_part());
        }
        folder_key(run_id, 0).map_err(|_| no_part())?;
        let _one = self.intake_lock.lock().await;
        if *self.stopping.borrow() {
            return Err(Refusal::new(503, "stopping", "the server is stopping"));
        }
        let _pinned = self.pinned(run_id);
        let mut with_part = None;
        for rank in self.storage.list_ranks(run_id).await.map_err(store_refusal)? {
            if self
                .storage
                .newest_part(run_id, rank)
                .await
                .map_err(store_refusal)?
                .is_some()
            {
                with_part = Some(rank);
                break;
            }
        }
        let rank = with_part.ok_or_else(no_part)?;
        self.stored_as_named(run_id)?;
        if self.config.watchdog_interval.is_zero() {
            return Err(Refusal::new(
                503,
                "watchdog_disabled",
                "the server cannot store a comparison with watchdog.json turned off",
            ));
        }
        let key = folder_key(run_id, rank).map_err(|_| no_part())?;
        if let Err(error) = self.recall(&key).await {
            crate::say_err!(
                "tensorquill-server: the judge's cross-rank object of {run_id} is not held: the run's status is not read: {}",
                error.message()
            );
            return Err(store_unavailable());
        }
        if self.watchdog.rank_keys(run_id).is_empty() && !self.remembered_let_go(&key) {
            self.take_up_unwatched(run_id).await.map_err(store_refusal)?;
        }
        // Keep the run and its status turn from being evicted during the write.
        let _buffer = self.buffer(&key);
        self.told(&key, Comeback::Same, || ());
        let candidate = Comparison {
            version: self.next_intake_version(),
            object,
            original,
        };
        if !self.status_written(run_id, Some(candidate)).await {
            return Err(store_unavailable());
        }
        Ok(())
    }

    /// I8: the run's status written before, read at the first status pass that holds the run (`intake_loaded`, at a
    /// start as when the run comes back), gives the intake its cross-rank object. (Until lane 2S's third round
    /// `restore_watchdog` also called this with the status it had read: the same status, read once more here.)
    fn seed_intake(&self, run_id: &str, text: Option<&[u8]>) {
        let mut last_incidents = BTreeSet::new();
        let cross_rank = text.and_then(|text| {
            let status: Value = serde_json::from_slice(text).ok()?;
            if let Some(reasons) = status["run_state"]["reasons"].as_array() {
                for reason in reasons.iter().filter(|reason| reason["state"] == "unhealthy") {
                    if let Some(kinds) = reason["kinds"].as_array() {
                        last_incidents.extend(kinds.iter().filter_map(Value::as_str).map(String::from));
                    }
                }
            }
            let object = cross_rank_of_status(&status)?;
            let original = OriginalFields::read(&object, text, true);
            Some(Comparison {
                version: self.next_intake_version(),
                object,
                original,
            })
        });
        locked(&self.intake)
            .entry(run_id.to_string())
            .or_insert_with(|| IntakeRun {
                cross_rank,
                reports_left: None,
                last_incidents,
                given: false,
            });
    }

    /// In the run's status turn, protect a previous comparison until the status itself can be read.
    /// Missing report reads leave health uncertain but do not prevent liveness or comparison writes.
    pub(super) async fn intake_loaded(&self, run_id: &str) -> bool {
        if !locked(&self.intake).contains_key(run_id) {
            match self.storage.read_status_text(run_id).await {
                Ok(status) => self.seed_intake(run_id, status.as_deref()),
                Err(error) => {
                    crate::say_err!(
                        "tensorquill-server: cannot read the status of {run_id} to take up the judge's cross-rank object: {error}"
                    );
                    return false;
                }
            }
        }
        let retry = {
            let intake = locked(&self.intake);
            let Some(run) = intake.get(run_id) else { return false };
            if run.reports_loaded() {
                return true;
            }
            run.reports_left.clone()
        };
        let ranks = match retry {
            Some(ranks) => ranks,
            None => match self.storage.list_ranks(run_id).await {
                Ok(ranks) => ranks,
                Err(error) => {
                    crate::say_err!("tensorquill-server: cannot list the stored reports of {run_id}: {error}");
                    return true;
                }
            },
        };
        let pending = futures::stream::iter(ranks.into_iter().filter(|rank| rank_taken(i64::from(*rank))))
            .map(|rank| async move {
                let result = self.load_stored_report(&(run_id.to_string(), rank)).await;
                if let Err(error) = result {
                    crate::say_err!(
                        "tensorquill-server: cannot read the stored report of {run_id} rank {rank}: {error}"
                    );
                    return Some(rank);
                }
                None
            })
            .buffer_unordered(RESTORE_CONCURRENCY)
            .filter_map(futures::future::ready)
            .collect::<Vec<_>>()
            .await;
        if let Some(run) = locked(&self.intake).get_mut(run_id) {
            if pending.is_empty() {
                run.last_incidents.clear();
            }
            run.reports_left = Some(pending);
            return true;
        }
        false
    }

    /// I8: the rank's stored `incidents.json` held for the run state when it has none, if it is a report (the
    /// keys the intake checks), of the attempt of the rank's newest part, and stops at that part's last step
    /// (neither before nor after). Marked reports must also cover all training parts to judge
    /// the rank. Unlike `read_server_report` in
    /// `evidence.py`, it does not ask that the report's `checked` cover the server's kinds or that its
    /// `thresholds` be this version's.
    async fn load_stored_report(&self, key: &Key) -> Result<(), crate::storage::Error> {
        if locked(&self.reports).contains_key(key) {
            return Ok(());
        }
        let Some(text) = self.storage.read_incidents_text(&key.0, key.1).await? else {
            return Ok(());
        };
        let facts = read_report(&text, &key.0, key.1).map_err(|refusal| refusal.message)?;
        if facts.predates_loss_verdict {
            // A pre-verdict report has only the last loss. Leave it pending for a full replay.
            return Ok(());
        }
        drop(text);
        let version = self.history_version(key);
        let Some(parts) = self.storage.newest_part(&key.0, key.1).await? else {
            return Ok(());
        };
        let newest = parts.newest;
        let report = rank_report(facts, &parts);
        if reported(&report) != newest {
            return Ok(());
        }
        let _telling = self.telling.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        if locked(&self.intake).contains_key(&key.0) {
            locked(&self.reports).entry(key.clone()).or_insert_with(|| {
                let mut stored = locked(&self.stored);
                let entry = stored.entry(key.clone()).or_default();
                entry.newest.get_or_insert(newest);
                entry.listed(version, newest, parts.training_parts);
                report
            });
        }
        Ok(())
    }

    /// The run's cross-rank object from the judge, written into `status` in the shapes a status carries them:
    /// `ranks_compared` always, `replica` and `duplicate_batches` when they are objects (omitted when null, as
    /// a status with no cross-rank object omits them), and the status's `incidents` again when
    /// `duplicate_batches` is one; the keys the server does not read, when there are any, together under
    /// `cross_rank_unread`; `replica_version` is the object's version, for the status's signature.
    /// Only the judge's own write can see a comparison before it is accepted.
    pub(super) fn cross_rank_into(
        &self,
        run_id: &str,
        status: &mut Value,
        candidate: Option<&Comparison>,
    ) -> Option<Arc<OriginalFields>> {
        let intake = locked(&self.intake);
        let Some(Comparison {
            version,
            object,
            original,
        }) = candidate.or_else(|| intake.get(run_id)?.cross_rank.as_ref())
        else {
            status["ranks_compared"] = json!([]);
            return None;
        };
        if object["replica"].is_object() {
            status["replica"] = object["replica"].clone();
        }
        status["replica_version"] = json!(version);
        status["ranks_compared"] = object["ranks_compared"].clone();
        if object["duplicate_batches"].is_object() {
            status["duplicate_batches"] = object["duplicate_batches"].clone();
            status["incidents"] = json!(crate::watchdog::incidents(status));
        }
        let unread: serde_json::Map<String, Value> = object
            .as_object()
            .into_iter()
            .flatten()
            .filter(|(key, _)| !CROSS_RANK_KEYS.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        if !unread.is_empty() {
            status[UNREAD] = Value::Object(unread);
        }
        original.clone()
    }
}

impl JudgeIntake for Ingest {
    fn put_report<'a>(&'a self, run_id: &'a str, rank: i32, report: Vec<u8>) -> BoxFuture<'a, Result<(), Refusal>> {
        Box::pin(self.take_report(run_id, rank, report))
    }

    fn put_cross_rank<'a>(&'a self, run_id: &'a str, object: Value) -> BoxFuture<'a, Result<(), Refusal>> {
        Box::pin(self.take_cross_rank(run_id, object, None))
    }

    fn put_cross_rank_text<'a>(&'a self, run_id: &'a str, text: Vec<u8>) -> BoxFuture<'a, Result<(), Refusal>> {
        Box::pin(async move {
            let object = crate::judge::read_cross_rank(&text)?;
            self.take_cross_rank(run_id, object, Some(text)).await
        })
    }
}
