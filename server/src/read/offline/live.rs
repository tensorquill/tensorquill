//! A live operation owns one verified HTTP/1 connection. Dropping its future
//! cancels the socket as well as the read. Never repeat an uncertain GET.
use super::{receive, send, Request, REQUEST_BYTES, RESPONSE_BYTES};
use crate::read::{parse_rank, possible_run_id, Query, LISTED_RANKS, READ_API};
use crate::storage::Error;
use crate::watchdog::{rank_taken, MAX_RANKS};
use bytes::Bytes;
use http_body_util::{BodyExt, Empty, Limited};
use hyper::{client::conn::http1, header};
use hyper_util::rt::TokioIo;
use serde::{de, Deserialize};
use serde_json::{json, Value};
use std::{
    io,
    net::{Ipv4Addr, SocketAddrV4},
    time::Duration,
};
use tokio::{net::TcpStream, sync::mpsc, time::timeout};

const INVALID: &str = "invalid_selection";
const UNAVAILABLE: &str = "unavailable";
const LARGE: &str = "reply_too_large";
const CHANGED: &str = "store_changed";
const STALE: &str = "stale_selection";
const BODY: usize = 2 * 1024 * 1024;
type Reply = Result<Value, &'static str>;

enum Operation {
    Status,
    Progress(Option<i32>),
    Measurements(Query, bool),
    Cancel,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scope {
    rank: Option<i32>,
}

fn operation(request: &Request, size: usize) -> Option<Operation> {
    if !request.unknown.is_empty() {
        return None;
    }
    let raw = request.selectors?.get();
    match request.op.as_str()? {
        "live_status" | "cancel" => {
            if serde_json::from_str::<Value>(raw).ok()? != json!({}) {
                return None;
            }
            Some(if request.op == "cancel" {
                Operation::Cancel
            } else {
                Operation::Status
            })
        }
        "live_progress" => {
            let Scope { rank } = serde_json::from_str(raw).ok()?;
            if !raw.starts_with('{')
                || rank.is_none() && serde_json::from_str::<Value>(raw).ok()? != json!({})
                || rank.is_some_and(|n| !rank_taken(i64::from(n)))
            {
                return None;
            }
            Some(Operation::Progress(rank))
        }
        _ => {
            let (query, project) = request.query(None, size)?;
            Some(Operation::Measurements(query, project))
        }
    }
}

// The dashboard's identity and routing fields must not depend on which
// occurrence of a repeated JSON member a decoder happens to keep.
struct Unique(Value);

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: de::Deserializer<'de>>(decoder: D) -> Result<Self, D::Error> {
        struct Json;
        impl<'de> de::Visitor<'de> for Json {
            type Value = Unique;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("JSON with unique object members")
            }
            fn visit_bool<E>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(Value::Bool(v)))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_str<E>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_unit<E>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Unique, A::Error> {
                let mut items = Vec::new();
                while let Some(Unique(value)) = seq.next_element()? {
                    items.push(value);
                }
                Ok(Unique(Value::Array(items)))
            }
            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Unique, A::Error> {
                let mut fields = serde_json::Map::new();
                while let Some((key, Unique(value))) = map.next_entry()? {
                    if fields.insert(key, value).is_some() {
                        return Err(de::Error::custom("duplicate JSON member"));
                    }
                }
                Ok(Unique(Value::Object(fields)))
            }
        }
        decoder.deserialize_any(Json)
    }
}

struct Connection {
    tx: http1::SendRequest<Empty<Bytes>>,
    host: SocketAddrV4,
}
impl Connection {
    async fn get(&mut self, path: &str) -> Reply {
        let request = hyper::Request::get(path)
            .header(header::HOST, self.host.to_string())
            .body(Empty::new())
            .map_err(|_| INVALID)?;
        self.tx.ready().await.map_err(|_| UNAVAILABLE)?;
        let response = self.tx.send_request(request).await.map_err(|_| UNAVAILABLE)?;
        let status = response.status().as_u16();
        if !matches!(status, 200 | 400 | 404 | 409) {
            return Err(UNAVAILABLE);
        }
        let headers = response.headers();
        if headers.contains_key(header::CONTENT_ENCODING)
            || !headers
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.split(';').next())
                .is_some_and(|t| t.trim().eq_ignore_ascii_case("application/json"))
        {
            return Err(UNAVAILABLE);
        }
        if headers
            .get(header::CONTENT_LENGTH)
            .and_then(|n| n.to_str().ok()?.parse::<u64>().ok())
            .is_some_and(|n| n > BODY as u64)
        {
            return Err(LARGE);
        }
        let response = Limited::new(response.into_body(), BODY)
            .collect()
            .await
            .map_err(|e| {
                if e.is::<http_body_util::LengthLimitError>() {
                    LARGE
                } else {
                    UNAVAILABLE
                }
            })?
            .to_bytes();
        let Unique(data) = serde_json::from_slice(&response).map_err(|_| UNAVAILABLE)?;
        match (status, data["error"]["code"].as_str()) {
            (200, None) if data.is_object() && !data.as_object().unwrap().contains_key("error") => Ok(data),
            (404, Some("not_found" | "run_not_found")) if path.ends_with("/status") && path != "/v1/status" => {
                Ok(Value::Null)
            }
            (400, Some("bad_parameter")) | (404, Some("rank_not_found")) => Err(INVALID),
            (409, Some("view_changed")) => Err(STALE),
            _ => Err(UNAVAILABLE),
        }
    }
    async fn run(&mut self, id: &str, suffix: &str) -> Reply {
        let data = self.get(&format!("/v1/runs/{id}{suffix}")).await?;
        if data["run_id"] != id || !data["ranks"].is_array() {
            return Err(UNAVAILABLE);
        }
        Ok(data)
    }

    async fn measurements(&mut self, id: &str, query: &Query, project: bool) -> Reply {
        let encoded = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(&query.pairs)
            .finish();
        let mut path = format!("/v1/runs/{id}/measurements");
        if project {
            path.push_str("/read")
        }
        if !encoded.is_empty() {
            path.push('?');
            path.push_str(&encoded)
        }
        let data = self.get(&path).await?;
        let generation = data["generation"].as_str().filter(|g| identity(g)).ok_or(UNAVAILABLE)?;
        if project && query.get("generation") != Some(generation) {
            return Err(STALE);
        }
        if data.get("run_id").is_some_and(|v| v != id) {
            return Err(UNAVAILABLE);
        }
        if query.get("fragment_token").is_some() {
            return data["fragment"].is_object().then_some(data).ok_or(UNAVAILABLE);
        }
        if !data["items"].is_array()
            || !data["missing_ranges"].is_array()
            || data["missing_omitted"].as_u64().is_none()
            || !matches!(data.get("next_page_token"), Some(Value::Null | Value::String(_)))
        {
            return Err(UNAVAILABLE);
        }
        if project {
            let rank = query.get("rank").map(parse_rank).transpose().map_err(|_| INVALID)?;
            if !data["complete"].is_boolean() || data["status"].as_str().is_none() || data["rank"] != json!(rank) {
                return Err(UNAVAILABLE);
            }
            if let Some(family) = query.get("calculation") {
                if data["calculation"] != family || data["attempt"].as_str() != query.get("attempt") {
                    return Err(UNAVAILABLE);
                }
            } else {
                let descriptor = &data["descriptor"];
                let resolution = query.get("resolution").unwrap_or("exact");
                let valid_id = match resolution {
                    "exact" => descriptor["id"] == data["id"],
                    // A merge keeps the requested id on the page but identifies
                    // the scalar that won the step on its descriptor.
                    "latest_scalar" => {
                        data["mode"] == "point"
                            && descriptor["family"] == "scalar"
                            && descriptor["id"]
                                .as_str()
                                .is_some_and(|id| id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()))
                    }
                    _ => false,
                };
                if !valid_id
                    || data["mode"].as_str() != query.get("mode")
                    || data["id"].as_str() != query.get("id")
                    || data["resolution"] != resolution
                    || descriptor["rank"] != data["rank"]
                    || query.get("attempt").is_some_and(|a| descriptor["attempt"] != a)
                {
                    return Err(UNAVAILABLE);
                }
            }
        } else if !data["scan_complete"].is_boolean()
            || !data["scan_in_progress"].is_boolean()
            || (query.get("calculations").is_some() != (data["calculations"] == true))
        {
            return Err(UNAVAILABLE);
        }
        Ok(data)
    }

    async fn progress(&mut self, id: &str, status: Value, wanted: Option<i32>) -> Reply {
        let mut after = None;
        let mut suffix = String::new();
        for _ in 0..=(MAX_RANKS as usize).div_ceil(LISTED_RANKS) {
            let page = self.run(id, &suffix).await?;
            let items = page["ranks"].as_array().unwrap();
            let omitted = page
                .get("ranks_omitted")
                .map_or(Some(0), Value::as_u64)
                .ok_or(UNAVAILABLE)?;
            if items.len() > LISTED_RANKS
                || omitted > MAX_RANKS as u64 - items.len() as u64
                || omitted > 0 && items.is_empty()
            {
                return Err(UNAVAILABLE);
            }
            let mut ranks = Vec::new();
            for item in items {
                let projected = project_rank(item, &mut after)?;
                if wanted.is_none() || after == wanted {
                    ranks.push(projected);
                }
            }
            if wanted.is_none() || !ranks.is_empty() {
                let run_state = page["state"].as_str().filter(|s| {
                    matches!(
                        *s,
                        "active"
                            | "server_stopped"
                            | "unknown"
                            | "finished"
                            | "degraded"
                            | "stalled"
                            | "capture_stopped"
                    )
                });
                let mut sample = json!({"status":status,"ranks":ranks,"omitted":if wanted.is_some(){0}else{omitted},
                    "run_state":run_state,"status_written_ms":page["status_written_ms"].as_i64()});
                if sample["status_written_ms"].is_i64() {
                    match self.get(&format!("/v1/runs/{id}/status")).await {
                        Ok(Value::Null) => (),
                        Ok(watch) if watch["run_id"] != id => return Err(UNAVAILABLE),
                        Ok(watch) => {
                            if attach_watchdog(&mut sample, &watch, wanted.is_none()) == Err(STALE) {
                                sample["watchdog_gap"] = json!("watchdog_changed");
                            }
                        }
                        Err(LARGE) => sample["watchdog_gap"] = json!("watchdog_too_large"),
                        Err(error) => return Err(error),
                    }
                }
                return Ok(sample);
            }
            if after > wanted {
                return Err(INVALID);
            }
            if suffix.is_empty() {
                if omitted == 0 {
                    return Err(INVALID);
                }
                // A requested rank beyond the bounded detail prefix requires
                // a fresh rank page. Never reuse the detail's state or time.
                after = None;
                suffix = format!("/ranks?limit={LISTED_RANKS}");
                continue;
            }
            let Some(token) = page.get("next_page_token").filter(|v| !v.is_null()) else {
                return Err(INVALID);
            };
            let token = token
                .as_str()
                .filter(|s| !s.is_empty() && s.len() <= 2048 && s.bytes().all(|c| c.is_ascii_hexdigit()))
                .ok_or(UNAVAILABLE)?;
            if items.is_empty() {
                return Err(UNAVAILABLE);
            }
            suffix = format!("/ranks?limit={LISTED_RANKS}&page_token={token}");
        }
        Err(UNAVAILABLE)
    }
}

fn identity(text: &str) -> bool {
    text.len() == 32 && text.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

fn project_status(source: &Value) -> Reply {
    if source["read_api"] != READ_API || !source["protocol"].is_u64() || !source["judge_intake"].is_boolean() {
        return Err(UNAVAILABLE);
    }
    let mut result = json!({"read_api":READ_API,"protocol":source["protocol"],"judge_intake":source["judge_intake"]});
    let catalog = &source["catalog"];
    if matches!(catalog["state"].as_str(), Some("ready" | "building" | "off"))
        && catalog["stale"].is_u64()
        && (catalog["built_at_ms"].is_null() || catalog["built_at_ms"].is_u64())
    {
        result["catalog"] =
            json!({"state":catalog["state"], "stale":catalog["stale"], "built_at_ms":catalog["built_at_ms"]});
    }
    if let Some(records) = source.get("records") {
        if !records.is_object() {
            return Err(UNAVAILABLE);
        }
        for key in [
            "listings",
            "ranks",
            "caught_up",
            "bytes_present",
            "bytes_read",
            "bytes_stored",
            "lines_skipped",
            "lines_left_out",
            "behind_more",
            "listed",
        ] {
            if let Some(n) = records.get(key) {
                result["records"][key] = json!(n.as_u64().ok_or(UNAVAILABLE)?);
            }
        }
    }
    Ok(result)
}

fn project_rank(source: &Value, after: &mut Option<i32>) -> Reply {
    let rank = source["rank"].as_i64().filter(|n| rank_taken(*n)).ok_or(UNAVAILABLE)? as i32;
    if after.is_some_and(|n| n >= rank) {
        return Err(UNAVAILABLE);
    }
    *after = Some(rank);
    let state = source["state"].as_str().filter(|s| {
        matches!(
            *s,
            "active"
                | "starting"
                | "paused"
                | "silent"
                | "unresponsive"
                | "reconnecting"
                | "lost"
                | "finished"
                | "capture_stopped"
        )
    });
    let severity = source["severity"]
        .as_str()
        .filter(|s| matches!(*s, "warning" | "critical"));
    let raw = source["end_state"].as_str();
    let end = raw.and_then(|v| serde_json::from_str::<Unique>(v).ok());
    let end_state = end
        .as_ref()
        .and_then(|v| v.0["state"].as_str())
        .or(raw)
        .filter(|s| matches!(*s, "closed" | "capture_stopped" | "without_notice"));
    Ok(
        json!({"rank":rank,"state":state,"severity":severity,"attempt":source["attempt"].as_i64(),
        "last_step":source["last_step"].as_i64(),"end_state":end_state}),
    )
}

fn phase(name: &str) -> &str {
    match name {
        "train" | "eval" | "checkpoint" | "probe" | "not_a_step" => name,
        _ => "other",
    }
}

fn durations(source: &Value, result: &mut Value, keys: &[&str]) {
    for &key in keys {
        if source[key].as_f64().is_some_and(|n| n >= 0.0) {
            result[key] = source[key].clone();
        }
    }
}

fn observation(entry: &Value, rank: &Value) -> Value {
    let mut result = json!({});
    if let Some(name) = entry["phase"].as_str() {
        result["phase"] = json!(phase(name));
    }
    if matches!(entry["stream"].as_str(), Some("open" | "finished" | "dropped")) {
        result["stream"] = entry["stream"].clone();
    }
    match entry.get("liveness") {
        Some(value) if value == "not_checked" => result["liveness"] = json!("not_checked"),
        None if !matches!(rank["state"].as_str(), Some("finished" | "capture_stopped")) => {
            result["liveness"] = rank["state"].clone();
        }
        _ => (),
    }
    if entry["attempt_without_steps"] == true {
        result["attempt_without_steps"] = json!(true);
    }
    if entry["capture_stopped"].is_object() || rank["state"] == "capture_stopped" {
        result["capture_stopped"] = json!(true);
        if let Some(step) = entry["capture_stopped"]["step"].as_u64() {
            result["stop_step"] = json!(step);
        }
    }
    if entry["ended"]["state"] == "closed" && matches!(entry["ended"]["outcome"].as_str(), Some("closed" | "raised")) {
        result["outcome"] = entry["ended"]["outcome"].clone();
    }
    durations(
        entry,
        &mut result,
        &[
            "phase_seconds",
            "heartbeat_age_seconds",
            "seconds_since_progress",
            "silence_threshold_seconds",
            "critical_after_seconds",
        ],
    );
    for key in [
        "refused_batches",
        "dropped_rows",
        "rows_not_newer",
        "scalars_not_newer",
        "late_steps_confirmed",
        "superseded_rows",
        "lines_skipped",
        "lines_left_out",
    ] {
        if let Some(n) = entry[key].as_u64() {
            result[key] = json!(n);
        }
    }
    result
}

fn pauses(source: &Value) -> Option<Vec<Value>> {
    let pauses = source.as_object()?;
    if pauses.len() > crate::watchdog::PHASES_KEPT + 1 {
        return None;
    }
    pauses
        .iter()
        .map(|(name, entry)| {
            let mut result = json!({"phase":phase(name),"count":entry["count"].as_u64()?});
            durations(entry, &mut result, &["total_seconds", "max_seconds", "last_seconds"]);
            (result.as_object()?.len() == 5).then_some(result)
        })
        .collect()
}

// The catalog can lag the stored watchdog. Check the whole selection before attaching
// anything from a second document, including on an attempt change within one millisecond.
fn attach_watchdog(sample: &mut Value, source: &Value, all_ranks: bool) -> Result<(), &'static str> {
    if source["schema_version"] != 1 {
        return Err(UNAVAILABLE);
    }
    if source["written_at_ms"] != sample["status_written_ms"]
        || source["summary"] != sample["run_state"] && sample["run_state"] != "unknown"
    {
        return Err(STALE);
    }
    let mut entries = std::collections::BTreeMap::new();
    for entry in source["ranks"].as_array().ok_or(UNAVAILABLE)? {
        let rank = entry["rank"].as_i64().filter(|n| rank_taken(*n)).ok_or(UNAVAILABLE)?;
        if entries.insert(rank, entry).is_some() {
            return Err(UNAVAILABLE);
        }
    }
    let mut previous = std::collections::BTreeSet::new();
    if let Some(restart) = source.get("restart") {
        for entry in restart.as_array().ok_or(UNAVAILABLE)? {
            if let Some(marker) = entry.get("previous_job") {
                if marker.as_bool().ok_or(UNAVAILABLE)? {
                    previous.insert(entry["rank"].as_i64().filter(|n| rank_taken(*n)).ok_or(UNAVAILABLE)?);
                }
            }
        }
    }
    let rows = sample["ranks"].as_array_mut().unwrap();
    for row in rows.iter() {
        if let Some(entry) = entries.get(&row["rank"].as_i64().unwrap()) {
            if ["attempt", "last_step", "state"].iter().any(|&k| row[k] != entry[k]) {
                return Err(STALE);
            }
        }
    }
    for row in rows {
        let rank = row["rank"].as_i64().unwrap();
        if previous.contains(&rank) {
            row["watchdog"] = json!({"previous_job":true});
        } else if let Some(entry) = entries.get(&rank) {
            row["watchdog"] = observation(entry, row);
        }
    }
    let comparison = if source.get("cross_rank_unread").is_some() {
        "cross_rank_unread"
    } else if source.get("replica").is_some()
        || source.get("duplicate_batches").is_some()
        || source["ranks_compared"]
            .as_array()
            .is_some_and(|ranks| !ranks.is_empty())
    {
        "unverified"
    } else {
        "absent"
    };
    let mut watch = json!({"comparison":comparison});
    if let Some(running) = source["server_running"].as_bool() {
        watch["server_running"] = json!(running);
    }
    durations(
        source,
        &mut watch,
        &[
            "refresh_seconds",
            "silent_floor_seconds",
            "silent_factor",
            "critical_seconds",
            "start_seconds",
            "pause_seconds",
            "recommended_silent_seconds",
        ],
    );
    if let Some(pauses) = pauses(&source["pauses"]) {
        watch["pauses"] = json!(pauses);
    }
    if all_ranks {
        if let Some(size) = source["world_size"]
            .as_i64()
            .filter(|n| crate::watchdog::world_size_used(*n))
        {
            watch["world_size"] = json!(size);
        }
        if let Some(missing) = source["missing_ranks"].as_array() {
            let omitted = source.get("missing_ranks_omitted").map_or(Some(0), Value::as_u64);
            if missing.len() <= LISTED_RANKS
                && missing.iter().all(|n| {
                    n.as_i64().is_some_and(|rank| {
                        rank_taken(rank) && (!entries.contains_key(&rank) || previous.contains(&rank))
                    })
                })
                && missing.windows(2).all(|pair| pair[0].as_i64() < pair[1].as_i64())
                && omitted.is_some_and(|n| n <= MAX_RANKS as u64 - missing.len() as u64)
            {
                watch["missing_ranks"] = source["missing_ranks"].clone();
                if source.get("missing_ranks_omitted").is_some() {
                    watch["missing_ranks_omitted"] = source["missing_ranks_omitted"].clone();
                }
            }
        }
    }
    sample["watchdog"] = watch;
    Ok(())
}

struct Session<'a> {
    address: SocketAddrV4,
    run: &'a str,
    store: Option<String>,
    changed: bool,
}

impl Session<'_> {
    async fn verified(&mut self, mut conn: Connection, op: Operation) -> Reply {
        let status = conn.get("/v1/status").await?;
        let id = status["store_id"].as_str().filter(|s| identity(s)).ok_or(UNAVAILABLE)?;
        if self.store.as_deref().is_some_and(|current| current != id) {
            self.changed = true;
            return Err(CHANGED);
        }
        let projected = project_status(&status)?;
        self.store = Some(id.to_owned());
        if let Operation::Progress(rank) = op {
            return conn.progress(self.run, projected, rank).await;
        }
        conn.run(self.run, "/ranks?limit=1").await?;
        match op {
            Operation::Status => Ok(projected),
            Operation::Measurements(query, project) => conn.measurements(self.run, &query, project).await,
            _ => Err(INVALID),
        }
    }
    async fn execute(&mut self, op: Operation) -> Reply {
        if self.changed {
            return Err(CHANGED);
        }
        let host = self.address;
        let stream = timeout(Duration::from_secs(2), TcpStream::connect(host))
            .await
            .map_err(|_| UNAVAILABLE)?
            .map_err(|_| UNAVAILABLE)?;
        let (tx, connection) = http1::Builder::new()
            .max_header_size(32 * 1024)
            .handshake(TokioIo::new(stream))
            .await
            .map_err(|_| UNAVAILABLE)?;
        let answer = self.verified(Connection { tx, host }, op);
        tokio::pin!(answer);
        tokio::select! {
            response = &mut answer => response,
            _ = connection => answer.await,
        }
    }
}

/// One bounded channel allows cancel or EOF during a read. Closing the pending
/// future drops its connection even if the peer never sends another byte.
pub async fn live_measurements(run: &str, port: u16) -> Result<(), Error> {
    if !possible_run_id(run) || port == 0 {
        return Err("invalid live reader selection".into());
    }
    let mut session = Session {
        address: SocketAddrV4::new(Ipv4Addr::LOCALHOST, port),
        run,
        store: None,
        changed: false,
    };
    let (mut output, (tx, mut frames)) = (io::stdout().lock(), mpsc::channel(1));
    send(&mut output, r#"{"reader":1}"#)?;
    std::thread::spawn(move || {
        let mut input = io::stdin().lock();
        loop {
            let frame = match receive(&mut input, REQUEST_BYTES) {
                Ok(Some(frame)) => Ok(frame),
                Ok(None) => break,
                Err(error) => Err(error),
            };
            let broken = frame.is_err();
            if tx.blocking_send(frame).is_err() || broken {
                break;
            }
        }
    });
    while let Some(frame) = frames.recv().await {
        let raw = frame?;
        let request: Request = serde_json::from_slice(&raw)?;
        let id = request.request_id;
        let result = match operation(&request, raw.len()) {
            Some(Operation::Cancel) => continue,
            None => Err(INVALID),
            Some(op) => {
                let active = timeout(Duration::from_secs(10), session.execute(op));
                tokio::pin!(active);
                loop {
                    tokio::select! {
                        result = &mut active => break result.unwrap_or(Err(UNAVAILABLE)),
                        next = frames.recv() => {
                            let Some(control) = next else { return Ok(()) };
                            let body = control?;
                            let cancel: Request = serde_json::from_slice(&body)?;
                            if !matches!(operation(&cancel, body.len()), Some(Operation::Cancel)) {
                                return Err("expected a cancellation frame".into())
                            }
                            if cancel.request_id == id { break Err(UNAVAILABLE) }
                        }
                    }
                }
            }
        };
        let answer = match result {
            Ok(value) => json!({"request_id":id,"result":value}).to_string(),
            Err(reason) => json!({"request_id":id,"error":reason}).to_string(),
        };
        if answer.len() > RESPONSE_BYTES {
            send(&mut output, &json!({"request_id":id,"error":LARGE}).to_string())?;
        } else {
            send(&mut output, &answer)?
        }
    }
    Ok(())
}
