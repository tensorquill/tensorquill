//! The runs as the store path lists them: `GET /v1/runs`, a run's detail, its ranks and their incidents read from the
//! store alone, and the summaries they are made of, derived from the stored documents as the catalog derives its
//! `runs` row and its counts (`run_summary`, `rank_summary`, `report_summary`, `incident_rows`).
//!
//! It uses the parent's `StoreReader`, the digests of its sibling `digest`, the bodies of `bodies`, and the
//! catalog's read types for the rows it fills.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use futures::{StreamExt, TryStreamExt};

use crate::catalog::events::now_ms;
use crate::catalog::read::{
    FirstIncident, RankIncident, RankSummary, RanksPage, ReportSummary, RunDetail, RunSummary, RunsCursor,
};
use crate::storage::{attempt_of, name_seqs, name_steps, SCALARS_PREFIX};
use crate::watchdog::MAX_RANKS;

use super::bodies::run_json;
use super::digest::{needs_layout, stale_layout, training_parts, DIGESTS_AT_ONCE};
use super::error::ReadError;
use super::json::Json;
use super::query::possible_run_id;
use super::seams::{Page, RunsQuery};
use super::{StoreReader, FAN_OUT, LISTED_RANKS};

/// Each rank's entry of a status's `ranks`, by rank. An entry of a rank no run can have is passed over, as its folder is
/// (`StoreReader::run_folders`).
fn status_ranks(status: Option<&Json>) -> BTreeMap<i32, &Json> {
    status
        .and_then(|status| status.get("ranks"))
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|entry| Some((i32::try_from(strict_integer(entry.get("rank")?)?).ok()?, entry)))
        .filter(|(rank, _)| (0..MAX_RANKS).contains(rank))
        .collect()
}

fn string_of(document: Option<&Json>, key: &str) -> Option<String> {
    document?.get(key)?.as_str().map(str::to_string)
}

/// An integer the document holds as an integer: a number written with a fraction or an exponent (`9.0`,
/// `1E5`) is none, as the catalog reads it (`serde_json`'s `as_i64`).
pub(super) fn integer_of(document: Option<&Json>, key: &str) -> Option<i64> {
    strict_integer(document?.get(key)?)
}

fn strict_integer(value: &Json) -> Option<i64> {
    match value {
        Json::Int(value) => Some(*value),
        Json::UInt(value) => i64::try_from(*value).ok(),
        _ => None,
    }
}

/// The catalog's `as_text`: a string as it is, anything else but null as JSON text.
fn text_of(document: Option<&Json>, key: &str) -> Option<String> {
    match document?.get(key)? {
        Json::Null => None,
        Json::Str(text) => Some(text.clone()),
        other => Some(other.text()),
    }
}

/// An entry's `category`, empty when it names none: with its kind, what the catalog keys a rank's incidents by.
pub(super) fn category_of(entry: &Json) -> &str {
    entry.get("category").and_then(Json::as_str).unwrap_or_default()
}

/// The digest kept the first entry per kind and category in report order.
fn incident_rows(report: &Json) -> &[Json] {
    report.get("incidents").and_then(Json::as_array).unwrap_or(&[])
}

fn incident_order(rank: i32, entry: &Json) -> (bool, i64, i32, &str, &str) {
    let step = integer_of(Some(entry), "step");
    let kind = entry.get("kind").and_then(Json::as_str).unwrap_or_default();
    (step.is_none(), step.unwrap_or(0), rank, kind, category_of(entry))
}

fn report_summary(report: &Json) -> ReportSummary {
    let mark = training_parts(report);
    ReportSummary {
        training_parts: mark.count(),
        behind: mark == crate::judge::TrainingParts::Invalid,
        history_changed: false,
        attempt: integer_of(Some(report), "attempt"),
        last_step: integer_of(Some(report), "last_step"),
        steps: integer_of(Some(report), "steps"),
        rebuilds: integer_of(Some(report), "rebuilds"),
        written_ms: None,
        incidents: incident_rows(report).len() as u64,
    }
}

fn rank_summary(rank: i32, entry: Option<&Json>, report: Option<&Json>) -> RankSummary {
    RankSummary {
        rank,
        state: string_of(entry, "state"),
        severity: string_of(entry, "severity"),
        owner_attempt: integer_of(entry, "attempt"),
        last_step: integer_of(entry, "last_step"),
        end_state: text_of(entry, "ended"),
        host: string_of(entry, "host"),
        report: report.map(report_summary),
    }
}

/// The time from which a status that says `active` no longer says it of now, when nothing has written it again: twice
/// the time in which its server rewrites it (`refresh_seconds`), as Python's reader counts it
/// (`evidence_status._status_age`). None for any other status, and for one whose server gave no such period or a time
/// before 2000. Until Dec 22, 2026 the read API gave the runs of a killed server as `active` for as long as their
/// statuses lay in the store.
pub(crate) fn active_until_ms(status: &Json) -> Option<i64> {
    let refresh = status.get("refresh_seconds")?.as_f64()?;
    let written = strict_integer(status.get("written_at_ms")?)?;
    let watched = status.get("server_running")?.as_bool()? && status.get("summary")?.as_str()? == "active";
    (watched && refresh.is_finite() && refresh > 0.0 && written >= YEAR_2000_MS)
        .then(|| written.saturating_add((2000.0 * refresh) as i64))
}

/// 2000-01-01 in Unix milliseconds: an earlier time is no time of a status, as Python's readers take it.
const YEAR_2000_MS: i64 = 946_684_800_000;

/// The state given for a run whose status says `active` and is past that time.
pub(crate) const NOT_WRITTEN: &str = "unknown";

/// What a run's summary takes of its status: its state, its time, the highest last step of its ranks and the ranks it
/// names, held as the ranges they make. A listing keeps one of these for each run of the store until it cuts to its
/// page, so nothing here grows with a run's ranks. Until Dec 22, 2026 it kept every rank's whole entry: 102 MiB for a
/// page of one run, over 200 runs of 512 ranks.
struct StatusLine {
    state: Option<String>,
    written_ms: Option<i64>,
    last_step: Option<i64>,
    ranks: Vec<(i32, i32)>,
}

impl StatusLine {
    fn of(status: Option<&Json>) -> Self {
        let entries = status_ranks(status);
        let mut ranks: Vec<(i32, i32)> = Vec::new();
        for rank in entries.keys() {
            match ranks.last_mut() {
                Some((_, last)) if *last + 1 == *rank => *last = *rank,
                _ => ranks.push((*rank, *rank)),
            }
        }
        let old = status.and_then(active_until_ms).is_some_and(|until| until < now_ms());
        Self {
            state: if old {
                Some(NOT_WRITTEN.to_string())
            } else {
                string_of(status, "summary")
            },
            written_ms: integer_of(status, "written_at_ms"),
            last_step: entries
                .values()
                .filter_map(|entry| integer_of(Some(entry), "last_step"))
                .max(),
            ranks,
        }
    }

    fn ranks(&self) -> BTreeSet<i32> {
        self.ranks.iter().flat_map(|(first, last)| *first..=*last).collect()
    }
}

/// A run's summary from its stored documents, as the catalog derives its `runs` row and its counts.
fn run_summary(
    run_id: &str,
    manifest: Option<&Json>,
    status: StatusLine,
    ranks: usize,
    reports: &[(i32, Json)],
) -> RunSummary {
    let mut incidents_by_class: BTreeMap<String, u64> = BTreeMap::new();
    let mut kind_checks: BTreeMap<String, u64> = BTreeMap::new();
    let mut first: Option<(i32, &Json)> = None;
    for (rank, report) in reports {
        for entry in incident_rows(report) {
            *incidents_by_class
                .entry(string_of(Some(entry), "class").unwrap_or_default())
                .or_default() += 1;
            if first.is_none_or(|(other, known)| incident_order(*rank, entry) < incident_order(other, known)) {
                first = Some((*rank, entry));
            }
        }
        if let Some(Json::Obj(checks)) = report.get("kind_checks") {
            for (_, check) in checks {
                *kind_checks
                    .entry(string_of(Some(check), "value").unwrap_or_default())
                    .or_default() += 1;
            }
        }
    }
    RunSummary {
        run_id: run_id.to_string(),
        project: string_of(manifest, "project"),
        name: string_of(manifest, "name"),
        state: status.state,
        last_step: status.last_step,
        ranks: ranks as u64,
        status_written_ms: status.written_ms,
        incidents_by_class,
        first_incident: first.map(|(rank, entry)| FirstIncident {
            rank,
            entry_json: entry.text(),
        }),
        kind_checks,
    }
}

/// A run as a listing reads it: its ID, what it keeps of its status, and its manifest's digest.
type ListedRun = (String, StatusLine, Option<Json>);

/// The runs a listing read, those the store refused to give left out (each cause logged, the first kept in
/// `refused`), as the catalog leaves out a run its build could not read.
fn left_out_if_refused<T>(
    read: Vec<Result<T, ReadError>>,
    refused: &mut Option<ReadError>,
) -> Result<Vec<T>, ReadError> {
    let mut kept = Vec::with_capacity(read.len());
    for one in read {
        match one {
            Ok(one) => kept.push(one),
            Err(error) if error.code == "store_unavailable" => {
                crate::say_err!("tensorquill-server: the read API leaves a run out of a listing: {error}");
                refused.get_or_insert(error);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(kept)
}

/// A run's place in the listing: newest status first, a run with no status after every run with one, then
/// by run ID. Compared as it is, with no arithmetic on the stored or given time.
pub(super) fn listing_key(written: Option<i64>, run_id: &str) -> (bool, Reverse<i64>, String) {
    (written.is_none(), Reverse(written.unwrap_or(0)), run_id.to_string())
}

#[derive(Clone, Copy)]
enum ReportFields {
    Summary,
    Detail,
    Incidents,
}

impl StoreReader {
    /// The run IDs under `runs/`: one delimited listing.
    pub async fn run_ids(&self) -> Result<Vec<String>, ReadError> {
        let listing = self.list_dir(&self.runs_dir()).await?;
        Ok(listing
            .common_prefixes
            .iter()
            .filter_map(|prefix| prefix.filename().map(String::from))
            .filter(|run_id| possible_run_id(run_id))
            .collect())
    }

    /// Whether the store holds anything under `runs/<run_id>/`, and the ranks its folders name.
    pub async fn run_folders(&self, run_id: &str) -> Result<Option<BTreeSet<i32>>, ReadError> {
        if !possible_run_id(run_id) {
            return Ok(None);
        }
        let listing = self.list_dir(&self.run_dir(run_id)).await?;
        if listing.objects.is_empty() && listing.common_prefixes.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            listing
                .common_prefixes
                .iter()
                .filter_map(|prefix| prefix.filename()?.strip_prefix("rank=")?.parse::<i32>().ok())
                .filter(|rank| (0..MAX_RANKS).contains(rank))
                .collect(),
        ))
    }

    /// A run's ranks, as the catalog counts them (its `ranks`, `reports` and `files`): those its status
    /// lists, and those whose folder holds an `incidents.json`, a part or a `scalars-*` object. A folder
    /// holding only `attempts.json` (or nothing the catalog keeps) is not a rank of the run.
    async fn ranks_of(&self, run_id: &str, status: &StatusLine) -> Result<Option<BTreeSet<i32>>, ReadError> {
        let Some(folders) = self.run_folders(run_id).await? else {
            return Ok(None);
        };
        let mut ranks = status.ranks();
        let unlisted: Vec<i32> = folders.into_iter().filter(|rank| !ranks.contains(rank)).collect();
        let held: Vec<(i32, bool)> = futures::stream::iter(unlisted)
            .map(|rank| async move {
                let dir = self.rank_dir(run_id, rank);
                let objects = self.list_rank(&dir).await?;
                let files = objects.iter().any(|object| {
                    let name = object.location.filename().unwrap_or_default();
                    (name.starts_with("part-") && name_steps(&object.location).is_some())
                        || (name.starts_with(SCALARS_PREFIX) && name_seqs(&object.location).is_some())
                });
                let report = objects.iter().any(|object| {
                    let depth = object.location.prefix_match(&dir).map_or(0, |below| below.count());
                    depth == 1 && object.location.filename() == Some("incidents.json")
                });
                let kept = files || (report && self.rank_report(run_id, rank).await?.is_some());
                Ok::<_, ReadError>((rank, kept))
            })
            .buffered(FAN_OUT)
            .try_collect()
            .await?;
        ranks.extend(held.into_iter().filter(|(_, kept)| *kept).map(|(rank, _)| rank));
        Ok(Some(ranks))
    }

    /// Whether `rank` is one of the run's (a folder, or an entry of its status). A read of one rank asks this first:
    /// `run_folders` lists an entry for every rank of the run, which only a rank that is not there needs, to tell
    /// whether the run is.
    pub async fn has_rank(&self, run_id: &str, rank: i32) -> Result<bool, ReadError> {
        let listing = self.list_dir(&self.rank_dir(run_id, rank)).await?;
        if !listing.objects.is_empty() || !listing.common_prefixes.is_empty() {
            return Ok(true);
        }
        Ok(status_ranks(self.status(run_id).await?.as_ref()).contains_key(&rank))
    }

    /// Every rank's report of a run, for the ranks given.
    async fn reports(
        &self,
        run_id: &str,
        ranks: impl IntoIterator<Item = i32>,
        fields: ReportFields,
    ) -> Result<Vec<(i32, Json)>, ReadError> {
        let found: Vec<(i32, Option<Json>)> = futures::stream::iter(ranks)
            .enumerate()
            .map(|(index, rank)| async move {
                let report = match fields {
                    ReportFields::Detail if index < LISTED_RANKS => self.detail_report(run_id, rank).await,
                    ReportFields::Incidents => self.incident_report(run_id, rank).await,
                    _ => self.rank_report(run_id, rank).await,
                };
                report.map(|report| (rank, report))
            })
            .buffered(DIGESTS_AT_ONCE)
            .try_collect()
            .await?;
        Ok(found
            .into_iter()
            .filter_map(|(rank, report)| Some((rank, report?)))
            .collect())
    }

    /// `GET /v1/runs` from the store: one delimited listing of `runs/` and every run's `watchdog.json`
    /// (its `run.json` when it has no status or a project is asked for); then, for the page's runs, a
    /// delimited listing of the run's folder and each rank's `incidents.json`. Every run folder is listed,
    /// as the catalog lists every run it holds an object of. A run the store refuses to give is left out and
    /// the page filled from the runs after it; when it refuses every run of the listing, that is its error, so
    /// that it is not read as a store with none. A page after another is never that: a page that names a next one
    /// gave a run.
    pub async fn runs_page(&self, query: &RunsQuery) -> Result<Page, ReadError> {
        let after = query.cursor()?;
        let ids = self.run_ids().await?;
        let read: Vec<Result<ListedRun, ReadError>> = futures::stream::iter(ids)
            .map(|run_id| async move {
                let status = self.status(&run_id).await?;
                let manifest = if status.is_none() || query.project.is_some() {
                    self.manifest_digest(&run_id).await?
                } else {
                    None
                };
                Ok::<_, ReadError>((run_id, StatusLine::of(status.as_ref()), manifest))
            })
            .buffer_unordered(DIGESTS_AT_ONCE)
            .collect()
            .await;
        let mut refused: Option<ReadError> = None;
        let mut runs = left_out_if_refused(read, &mut refused)?;
        if let (true, Some(error)) = (runs.is_empty(), refused.take()) {
            return Err(error);
        }
        runs.retain(|(_, status, manifest)| {
            query
                .state
                .as_deref()
                .is_none_or(|wanted| status.state.as_deref() == Some(wanted))
                && query.project.as_deref().is_none_or(|wanted| {
                    string_of(manifest.as_ref(), "project")
                        .is_some_and(|value| crate::manifest::label("project", &value) == wanted)
                })
        });
        let key = |(run_id, status, _): &ListedRun| listing_key(status.written_ms, run_id);
        runs.sort_by_cached_key(key);
        if let Some(after) = &after {
            let after = listing_key(after.status_written_ms, &after.run_id);
            runs.retain(|run| key(run) > after);
        }
        let mut runs = runs.into_iter();
        let mut items: Vec<Json> = Vec::new();
        let mut next_page_token = None;
        while items.len() < query.limit && runs.len() > 0 {
            let some: Vec<ListedRun> = runs.by_ref().take(query.limit - items.len()).collect();
            let last = some.last().filter(|_| runs.len() > 0);
            next_page_token = last.map(|(run_id, status, _)| {
                query.token(&RunsCursor {
                    status_written_ms: status.written_ms,
                    run_id: run_id.clone(),
                })
            });
            let read: Vec<Result<Json, ReadError>> = futures::stream::iter(some)
                .map(|(run_id, status, manifest)| async move {
                    let manifest = match manifest {
                        Some(manifest) => Some(manifest),
                        None => self.manifest_digest(&run_id).await?,
                    };
                    let ranks = self.ranks_of(&run_id, &status).await?.unwrap_or_default();
                    let reports = self
                        .reports(&run_id, ranks.iter().copied(), ReportFields::Summary)
                        .await?;
                    Ok::<_, ReadError>(run_json(&run_summary(
                        &run_id,
                        manifest.as_ref(),
                        status,
                        ranks.len(),
                        &reports,
                    )))
                })
                .buffered(DIGESTS_AT_ONCE)
                .collect()
                .await;
            items.extend(left_out_if_refused(read, &mut refused)?);
        }
        match refused {
            Some(error) if items.is_empty() && after.is_none() => Err(error),
            _ => Ok(Page { items, next_page_token }),
        }
    }

    /// Count immutable training names only for the marked summaries being returned.
    /// This follows the report read so a late part cannot hide under an unchanged tip.
    async fn date_reports(&self, run_id: &str, ranks: &mut [RankSummary]) -> Result<(), ReadError> {
        let marked: Vec<_> = ranks
            .iter()
            .enumerate()
            .filter_map(|(at, rank)| {
                let report = rank.report.as_ref()?;
                (report.training_parts.is_some() || report.behind).then_some((
                    at,
                    rank.rank,
                    report.attempt.zip(report.last_step),
                ))
            })
            .collect();
        let dated: Vec<_> = futures::stream::iter(marked)
            .map(|(at, rank, through)| async move {
                let dir = self.rank_dir(run_id, rank);
                let objects = self.list_rank(&dir).await?;
                let (mut total, mut newer) = (0, 0);
                for object in objects {
                    let Some((_, last)) = name_steps(&object.location) else {
                        continue;
                    };
                    total += 1;
                    if through
                        .is_some_and(|(attempt, step)| last > step && attempt == attempt_of(&dir, &object.location))
                    {
                        newer += 1;
                    }
                }
                Ok::<_, ReadError>((at, total, newer))
            })
            .buffered(DIGESTS_AT_ONCE)
            .try_collect()
            .await?;
        for (at, total, newer) in dated {
            let rank = &mut ranks[at];
            if let Some(report) = &mut rank.report {
                report.date_parts(total, newer, rank.owner_attempt, rank.last_step);
            }
        }
        Ok(())
    }

    /// `GET /v1/runs/{run_id}` from the store; none for a run the store does not hold.
    pub async fn run_detail(&self, run_id: &str) -> Result<Option<RunDetail>, ReadError> {
        let status = self.status(run_id).await?;
        let line = StatusLine::of(status.as_ref());
        let Some(ranks) = self.ranks_of(run_id, &line).await? else {
            return Ok(None);
        };
        let manifest = self.manifest(run_id).await?;
        let reports = self
            .reports(run_id, ranks.iter().copied(), ReportFields::Detail)
            .await?;
        let entries = status_ranks(status.as_ref());
        let by_rank: BTreeMap<i32, &Json> = reports.iter().map(|(rank, report)| (*rank, report)).collect();
        let mut listed: Vec<RankSummary> = ranks
            .iter()
            .take(LISTED_RANKS)
            .map(|rank| rank_summary(*rank, entries.get(rank).copied(), by_rank.get(rank).copied()))
            .collect();
        self.date_reports(run_id, &mut listed).await?;
        let omitted = ranks.len().saturating_sub(listed.len());
        let mut groups = BTreeMap::new();
        let mut threshold_groups = BTreeMap::new();
        for (rank, report) in &reports {
            if let Some(key) = report.get("thresholds").and_then(Json::as_str) {
                threshold_groups.insert(*rank, *groups.entry(key).or_insert(*rank));
            }
        }
        Ok(Some(RunDetail {
            threshold_groups,
            summary: run_summary(run_id, manifest.as_ref(), line, ranks.len(), &reports),
            run_id_source: string_of(manifest.as_ref(), "run_id_source"),
            world_size: integer_of(status.as_ref(), "world_size")
                .or_else(|| integer_of(manifest.as_ref(), "world_size")),
            manifest_json: manifest.as_ref().map(Json::text),
            ranks: listed,
            ranks_omitted: (omitted > 0).then_some(omitted as u64),
        }))
    }

    /// `GET /v1/runs/{run_id}/ranks` from the store; none for a run the store does not hold.
    pub async fn ranks_page(
        &self,
        run_id: &str,
        limit: usize,
        after: Option<i32>,
    ) -> Result<Option<RanksPage>, ReadError> {
        let status = self.status(run_id).await?;
        let line = StatusLine::of(status.as_ref());
        let Some(ranks) = self.ranks_of(run_id, &line).await? else {
            return Ok(None);
        };
        let entries = status_ranks(status.as_ref());
        let mut left: Vec<i32> = ranks
            .into_iter()
            .filter(|rank| after.is_none_or(|after| *rank > after))
            .collect();
        let more = left.len() > limit;
        left.truncate(limit);
        let reports = self
            .reports(run_id, left.iter().copied(), ReportFields::Summary)
            .await?;
        let by_rank: BTreeMap<i32, &Json> = reports.iter().map(|(rank, report)| (*rank, report)).collect();
        let mut summaries: Vec<RankSummary> = left
            .iter()
            .map(|rank| rank_summary(*rank, entries.get(rank).copied(), by_rank.get(rank).copied()))
            .collect();
        self.date_reports(run_id, &mut summaries).await?;
        let next = if more { left.last().copied() } else { None };
        Ok(Some(RanksPage { ranks: summaries, next }))
    }

    /// `GET .../incidents` from the store; none for a run the store does not hold.
    pub async fn rank_incidents(&self, run_id: &str) -> Result<Option<Vec<RankIncident>>, ReadError> {
        let status = StatusLine::of(self.status(run_id).await?.as_ref());
        let Some(ranks) = self.ranks_of(run_id, &status).await? else {
            return Ok(None);
        };
        let reports = self.reports(run_id, ranks, ReportFields::Incidents).await?;
        let layout = if reports.iter().any(|(_, report)| needs_layout(report)) {
            self.gradient_layout(run_id).await?
        } else {
            None
        };
        let mut entries: Vec<_> = reports
            .iter()
            .flat_map(|(rank, report)| {
                let stale = stale_layout(report, layout.as_deref(), run_id, *rank);
                incident_rows(report).iter().map(move |entry| (*rank, entry, stale))
            })
            .collect();
        entries.sort_by_key(|&(rank, entry, _)| (rank, incident_order(rank, entry)));
        Ok(Some(
            entries
                .into_iter()
                .map(|(rank, entry, stale)| RankIncident {
                    rank,
                    kind: string_of(Some(entry), "kind").unwrap_or_default(),
                    class: string_of(Some(entry), "class"),
                    step: integer_of(Some(entry), "step"),
                    entry_json: if stale && entry.get("kind").and_then(Json::as_str) == Some("non_finite") {
                        let mut filtered = entry.clone();
                        if let Json::Obj(fields) = &mut filtered {
                            if let Some((_, value)) = fields.iter_mut().find(|(key, _)| key == "guidance") {
                                *value = Json::Null;
                            }
                        }
                        filtered.text()
                    } else {
                        entry.text()
                    },
                })
                .collect(),
        ))
    }
}
