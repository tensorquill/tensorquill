//! The bodies of the read API's listings, from the catalog's types: a run of `GET /v1/runs` (`run_json`), a run's
//! detail, its ranks and their incidents (`detail_json`, `ranks_json`, `rank_json`, `incidents_json`), the counts by
//! class and kind, and the ranks page token's `after` (`ranks_after`). The store path writes the same bodies from
//! the same types (`StoreReader::run_json` and its neighbours).
//!
//! It uses the catalog's read types and `Json` of its sibling `json`, and nothing of the store.

use std::collections::BTreeMap;

use crate::catalog::read::{FirstIncident, RankIncident, RankSummary, RanksPage, ReportSummary, RunDetail, RunSummary};
use crate::manifest;

use super::error::ReadError;
use super::json::Json;
use super::query::{token_from, token_of, token_query};

/// A count's key: the catalog keeps a missing class or `kind_checks` value as the empty string.
fn count_key(key: &str) -> String {
    if key.is_empty() {
        "unknown".to_string()
    } else {
        key.to_string()
    }
}

fn counts(map: &BTreeMap<String, u64>) -> Json {
    let mut merged: BTreeMap<String, u64> = BTreeMap::new();
    for (key, n) in map {
        *merged.entry(count_key(key)).or_default() += n;
    }
    Json::Obj(merged.into_iter().map(|(key, n)| (key, Json::UInt(n))).collect())
}

/// A JSON document kept as text (the catalog's `*_json` columns), or null.
fn document(text: Option<&str>) -> Json {
    text.and_then(|text| Json::parse(text.as_bytes())).unwrap_or(Json::Null)
}

fn first_incident(first: &FirstIncident) -> Json {
    let entry = document(Some(&first.entry_json));
    let field = |key: &str| entry.get(key).cloned().unwrap_or(Json::Null);
    Json::obj()
        .with("rank", first.rank)
        .with("kind", field("kind"))
        .with("class", field("class"))
        .with("step", field("step"))
}

/// One run of `GET /v1/runs` (section 2.2): the catalog's `runs` row (section 1.3) with the incidents by
/// class, the first incident and the `kind_checks` values of its ranks' reports.
pub fn run_json(summary: &RunSummary) -> Json {
    Json::obj()
        .with("run_id", summary.run_id.as_str())
        .with(
            "project",
            summary.project.as_deref().map(|s| manifest::label("project", s)),
        )
        .with("name", summary.name.as_deref().map(|s| manifest::label("name", s)))
        .with("state", summary.state.clone())
        .with("last_step", summary.last_step)
        .with("ranks", summary.ranks)
        .with("status_written_ms", summary.status_written_ms)
        .with("incidents", counts(&summary.incidents_by_class))
        .with(
            "first_incident",
            summary.first_incident.as_ref().map_or(Json::Null, first_incident),
        )
        .with("kind_checks", counts(&summary.kind_checks))
}

fn report_summary_json(report: &ReportSummary) -> Json {
    let mut summary = Json::obj()
        .with("attempt", report.attempt)
        .with("last_step", report.last_step)
        .with("steps", report.steps)
        .with("rebuilds", report.rebuilds)
        .with("incidents", report.incidents);
    if let Some(count) = report.training_parts {
        summary.push("training_parts", count);
    }
    if report.behind {
        summary.push("behind", true);
    }
    if report.history_changed {
        summary.push("history_changed", true);
    }
    summary
}

/// A rank's state, from its entry of the run's status, and its report in brief: `incidents` counts the
/// kinds with an incident (one a kind, as the catalog keeps them).
pub fn rank_json(rank: &RankSummary) -> Json {
    rank_body(rank, None)
}

fn rank_body(rank: &RankSummary, groups: Option<&BTreeMap<i32, i32>>) -> Json {
    let mut report = rank.report.as_ref().map_or(Json::Null, report_summary_json);
    if let Some(groups) = groups {
        report.push("threshold_group", groups.get(&rank.rank).copied());
    }
    Json::obj()
        .with("rank", rank.rank)
        .with("state", rank.state.clone())
        .with("severity", rank.severity.clone())
        .with("attempt", rank.owner_attempt)
        .with("last_step", rank.last_step)
        .with("end_state", rank.end_state.clone())
        .with("host", rank.host.clone())
        .with("report", report)
}

/// `GET /v1/runs/{run_id}`: the run as listed, `run.json`, and its lowest ranks.
pub fn detail_json(detail: &RunDetail) -> Json {
    let Json::Obj(mut members) = run_json(&detail.summary) else {
        unreachable!("an object")
    };
    members.retain(|(key, _)| key != "ranks");
    let mut run = Json::Obj(members);
    run.push(
        "run_id_source",
        detail
            .run_id_source
            .as_deref()
            .map(|s| manifest::label("run_id_source", s)),
    );
    run.push("world_size", detail.world_size);
    let clean = detail.manifest_json.as_deref().and_then(manifest::sanitize);
    run.push(
        "manifest",
        clean.and_then(|text| Json::parse_manifest(text.as_bytes()).ok()),
    );
    let ranks = detail
        .ranks
        .iter()
        .map(|rank| rank_body(rank, Some(&detail.threshold_groups)));
    run.push("ranks", Json::Arr(ranks.collect()));
    if let Some(omitted) = detail.ranks_omitted {
        run.push("ranks_omitted", Json::UInt(omitted));
    }
    run
}

pub(super) fn ranks_json(run_id: &str, page: &RanksPage) -> Json {
    let mut body = Json::obj()
        .with("run_id", run_id)
        .with("ranks", Json::Arr(page.ranks.iter().map(rank_json).collect()));
    if let Some(after) = page.next {
        body.push(
            "next_page_token",
            token_of(
                &Json::obj()
                    .with("v", 1i64)
                    .with("q", format!("ranks|{run_id}"))
                    .with("r", after),
            ),
        );
    }
    body
}

/// `GET .../incidents`: each rank's incidents, one a kind (the first of the report's entries for it), by
/// rank, then step (none last), then kind; each with its rank.
pub fn incidents_json(run_id: &str, incidents: &[RankIncident]) -> Json {
    let entries = incidents
        .iter()
        .map(|incident| {
            let mut members = vec![("rank".to_string(), Json::Int(incident.rank.into()))];
            if let Json::Obj(entry) = document(Some(&incident.entry_json)) {
                members.extend(entry.into_iter().filter(|(key, _)| key != "rank"));
            }
            Json::Obj(members)
        })
        .collect();
    Json::obj().with("run_id", run_id).with("incidents", Json::Arr(entries))
}

/// The ranks page token's `after`: the last rank of the page before.
pub(super) fn ranks_after(run_id: &str, token: Option<&str>) -> Result<Option<i32>, ReadError> {
    let Some(token) = token else { return Ok(None) };
    let document = token_from(token)?;
    token_query(&document, &format!("ranks|{run_id}"))?;
    document
        .get("r")
        .and_then(Json::as_i64)
        .and_then(|rank| i32::try_from(rank).ok())
        .map(Some)
        .ok_or_else(|| ReadError::bad_parameter("page_token", "not a token this server gave"))
}
