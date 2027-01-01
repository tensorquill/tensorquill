//! Calculations consume exactly the public row projections of one discovery generation.
//! No report, user-provided facts or mutable status can enter an aggregate.
use super::super::{hmac, Scope, Search};
use super::{changed, extract, invalid, inventory, records, Key, Query, ReadError, Run, Selection, StoreReader, BODY};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::Read;
use std::sync::Arc;

mod device;
mod host;
mod model;
mod outcomes;
mod recovery;
mod work;
pub(super) use outcomes::annotation;

const FAMILIES: [(&str, &str); 12] = [
    ("host", "host_cpu process device_io filesystem step_time data_wait"),
    ("phases", "phase loader wait"),
    (
        "device",
        "device_snapshot cuda nvml gpu_busy_pct memory_activity_pct memory",
    ),
    (
        "batches",
        "microbatch tokens coverage unique examples source mix drift lengths packed occupancy",
    ),
    ("optimizer", "step_skipped update"),
    ("clipping", "calls factor"),
    ("work_rates", "throughput step_time phase microbatch"),
    ("model", "layer parameter grad_norms weight_norms update_rms optimizer"),
    ("probes", "probe head attention map activation histogram distribution"),
    ("experts", "router counts routing assignments moe heatmap"),
    ("replicas", "replica spread fingerprint cross_rank"),
    ("recovery", "checkpoint restore continuity rng cursor component"),
];

fn family(key: &Key) -> Option<&'static str> {
    if key.attachment != Some("training") {
        return None;
    }
    Some(match (key.family, key.source.as_str(), key.name.as_str()) {
        ("training", "record", "step_time" | "data_wait")
        | ("measurement", "host", "host_cpu" | "process" | "device_io" | "filesystem") => "host",
        ("training", "record", "step_skipped") => "optimizer",
        ("training", "record", "boundary") => "work_rates",
        ("measurement", "training", "microbatch") => "batches",
        ("measurement", "training", "coverage") => "coverage",
        ("measurement", "record", "coverage") if key.kind == "omission" => "coverage",
        ("measurement", "training", "update") => "update",
        ("measurement", "phases", "phase" | "loader") => "phases",
        ("system", "record", "device_snapshot") => "device",
        ("measurement", "continuity", name)
            if key.kind == "omission" || key.kind == "calls" && super::super::recovery::checkpoint_name(name) =>
        {
            "recovery"
        }
        ("clipping", _, _) => "clipping",
        ("measurement", "record", "measurements") | ("column", "record", "extra_json") => "gap",
        ("measurement", "record", "phase" | "loader") if key.kind == "omission" => "phases",
        ("measurement", "record", "host_cpu" | "process" | "device_io" | "filesystem") if key.kind == "omission" => {
            "host"
        }
        ("measurement", "record", "microbatch") if key.kind == "omission" => "batches",
        ("measurement", "record", "update") if key.kind == "omission" => "update",
        _ => return model::family(key),
    })
}

pub(in crate::read::discovery) fn catalog(run: &Run, search: &Search) -> Vec<Value> {
    let available = run
        .sorted
        .iter()
        .filter_map(|(k, v)| {
            let scope = k.scope?;
            let family = family(k)?;
            let present = if family == "recovery" {
                v.all.count
            } else {
                v.resolved.count
            };
            (search.rank.is_none_or(|r| r == scope.rank) && search.attempt.map_or(present > 0, |a| a == scope.attempt))
                .then_some(family)
        })
        .collect::<BTreeSet<_>>();
    FAMILIES
        .into_iter()
        .filter(|(id, keywords)| id.contains(&search.q) || keywords.contains(&search.q))
        .map(|(id, _)| {
            let ok = available.contains(id)
                || id == "batches" && available.contains("coverage")
                || id == "optimizer" && (available.contains("update") || available.contains("work_rates"))
                || id == "replicas" && available.contains("work_rates");
            json!({
                "id":id,"kind":"derived",
                "status":if ok{"available"}else{"unavailable"},
                "reason":(!ok).then_some("missing_input"),
                "complete":ok&&run.gaps.is_empty()
            })
        })
        .collect()
}

#[derive(Serialize)]
struct Request<'a> {
    family: &'a str,
    generation: &'a str,
    rank: Option<i32>,
    attempt: Option<i64>,
    from: Option<i64>,
    to: Option<i64>,
    limit: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    forecast: Option<(&'a str, i64)>,
}
impl<'a> Request<'a> {
    fn parse(query: &'a Query) -> Result<Self, ReadError> {
        query
            .only(&[
                "calculation",
                "generation",
                "rank",
                "attempt",
                "from_step",
                "to_step",
                "limit",
                "page_token",
                "fragments",
                "work_unit",
                "remaining",
                "assume_stable",
            ])
            .map_err(|_| invalid())?;
        let rank = query
            .get("rank")
            .map(crate::read::parse_rank)
            .transpose()
            .map_err(|_| invalid())?;
        let attempt = query.int("attempt", None, i64::MIN, i64::MAX).map_err(|_| invalid())?;
        if rank.is_none() && attempt.is_some() {
            return Err(invalid());
        }
        let family = query
            .get("calculation")
            .filter(|name| FAMILIES.iter().any(|(id, _)| id == name))
            .ok_or_else(invalid)?;
        let generation = query
            .get("generation")
            .filter(|g| g.len() == 32 && g.bytes().all(|c| c.is_ascii_hexdigit()))
            .ok_or_else(invalid)?;
        let (from, to) = query.steps().map_err(|_| invalid())?;
        let forecast = match (
            query.get("work_unit"),
            query.get("remaining"),
            query.get("assume_stable"),
        ) {
            (None, None, None) => None,
            (Some(unit), Some(text), Some("true")) if family == "work_rates" && work::UNITS.contains(&unit) => {
                let n = text
                    .parse::<i64>()
                    .ok()
                    .filter(|n| *n >= 0 && n.to_string() == text)
                    .ok_or_else(invalid)?;
                Some((unit, n))
            }
            _ => return Err(invalid()),
        };
        Ok(Self {
            family,
            forecast,
            generation,
            rank,
            attempt,
            from,
            to,
            limit: query.int("limit", Some(256), 1, 256).map_err(|_| invalid())?.unwrap() as usize,
        })
    }
    fn contains(&self, step: i64) -> bool {
        self.from.is_none_or(|n| step >= n) && self.to.is_none_or(|n| step < n)
    }
    fn includes(&self, scope: Scope) -> bool {
        self.rank.is_none_or(|r| r == scope.rank) && self.attempt.is_none_or(|a| a == scope.attempt)
    }
    fn selects(&self, key: &Key) -> bool {
        if self.family == "optimizer"
            && key.attachment == Some("training")
            && key.family == "training"
            && key.source == "record"
            && key.name == "lr"
        {
            return true;
        }
        if matches!(self.family, "model" | "probes" | "experts" | "replicas") {
            return key.attachment == Some("training") && model::selects(self.family, key);
        }
        let Some(name) = family(key) else { return false };
        name == self.family
            || match self.family {
                "work_rates" => {
                    matches!(name, "phases" | "gap" | "batches" | "update" | "optimizer")
                        || name == "host" && key.name == "step_time"
                }
                "batches" => matches!(name, "gap" | "work_rates" | "coverage"),
                "optimizer" => matches!(name, "work_rates" | "batches" | "update" | "gap"),
                "host" | "phases" | "recovery" => name == "gap",
                _ => false,
            }
    }
}

struct Observation {
    launch: Option<[u8; 32]>,
    scope: Scope,
    step: i64,
    descriptor: Arc<Value>,
    item: Value,
}
impl Observation {
    fn name(&self) -> &str {
        self.descriptor["name"].as_str().unwrap_or("")
    }
    fn value(&self) -> &Value {
        &self.item["value"]
    }
    fn usable(&self) -> bool {
        self.item["status"] == "available"
            && self.item["projection_omitted"] != true
            && self.item["training_invalid"] != true
            && self.item.get("metadata").is_none()
            && self.descriptor["label_omitted"] != true
            && self.descriptor["version"] == 1
            && ["entity", "dimensions", "units", "population", "reduction", "cadence"]
                .iter()
                .all(|k| self.descriptor[k].is_null())
    }
    fn reference(&self) -> Value {
        json!({"id":self.descriptor["id"],"rank":self.scope.rank,"attempt":self.scope.attempt.to_string(),"step":self.step.to_string(),"ordinal":self.item["ordinal"],"seq":self.item["seq"]})
    }
    fn result(&self, kind: &str, value: Value, units: Value, reason: Option<&str>) -> Value {
        let reason = reason
            .or(self.item["reason"].as_str())
            .or(self.descriptor["reason"].as_str());
        let status = if value.is_null() {
            "unavailable"
        } else if reason.is_some() {
            "partial"
        } else {
            "available"
        };
        json!({"kind":"derived","type":kind,"rank":self.scope.rank,"attempt":self.scope.attempt.to_string(),
            "step":self.step.to_string(),"ordinal":self.item["ordinal"],"inputs":[self.reference()],"status":status,
            "reason":reason,"units":units,"value":value})
    }
}

// Captures stamp the launch once. Only a verified occurrence in the same
// attempt may supply an otherwise unstamped row, never an adjacent restart.
fn launches<'a>(rows: &'a [Observation], run: &Run) -> BTreeMap<Scope, (&'a str, usize)> {
    let order = run.training_attempts();
    let mut valid = BTreeMap::new();
    let mut conflicts = BTreeSet::new();
    for r in rows
        .iter()
        .filter(|r| r.name() == "boundary" && r.descriptor["family"] == "training")
    {
        let units = &r.value()["batch_units"];
        if units["invalid"] == true {
            conflicts.insert(r.scope);
        }
        if let Some(stamp) = units["launch_ref"].as_str().zip(order.get(&r.scope).and_then(|v| v.1)) {
            if valid.insert(r.scope, stamp).is_some_and(|old| old != stamp) {
                conflicts.insert(r.scope);
            }
        }
    }
    valid.retain(|scope, _| !conflicts.contains(scope));
    valid
}

// Envelopes repeat totals on every retained entry. Only the missing
// occurrence owns its count, including across page boundaries.
fn attach_losses(rows: &[Observation], results: &mut Vec<Value>, q: &Request) {
    let mut losses = BTreeMap::<String, VecDeque<&Observation>>::new();
    for r in rows
        .iter()
        .filter(|r| q.includes(r.scope) && q.contains(r.step) && r.item.get("source_omitted").is_some())
    {
        losses.entry(r.reference().to_string()).or_default().push_back(r);
    }
    if losses.is_empty() {
        return;
    }
    let loss = |r: &Observation| json!({"id":r.descriptor["id"],"rank":r.scope.rank,"attempt":r.scope.attempt.to_string(),"step":r.step.to_string(),"reason":r.item["reason"],"count":r.item["source_omitted"]});
    for result in results.iter_mut() {
        let omitted = result["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|input| losses.get_mut(&input.to_string())?.pop_front().map(loss))
            .collect::<Vec<_>>();
        if !omitted.is_empty() {
            if result["status"] == "available" {
                result["status"] = json!("partial");
                result["reason"] = omitted[0]["reason"].clone();
            }
            result["source_omissions"] = Value::Array(omitted);
        }
    }
    for r in losses.into_values().flatten() {
        let mut gap = r.result("gap", Value::Null, json!({}), None);
        gap["source_omissions"] = json!([loss(r)]);
        results.push(gap);
    }
}

// Charge parsed facts while a scan is pending and compact results while delivering.
// Bound orphaned continuations independently of the catalog and ordinary point scans.
const MAX_BYTES: usize = 16 * 1024 * 1024;
#[derive(Default)]
struct Scan {
    part: usize,
    rows: Vec<u8>,
    descriptors: BTreeMap<Key, usize>,
    shared: Vec<(Scope, Option<[u8; 32]>, Arc<Value>)>,
    descriptor_bytes: usize,
    count: usize,
    ready: VecDeque<Vec<u8>>,
    partial: bool,
    done: bool,
    limited: bool,
}
#[derive(Default)]
pub(super) struct Pending {
    serial: u64,
    scans: VecDeque<(String, Scan)>,
}
fn token(run: &Run, q: &Request, serial: u64) -> String {
    let message = serde_json::to_vec(&(q, serial)).unwrap();
    format!(
        "{serial:016x}{}",
        hex::encode(hmac::sign(&run.signing, &message).as_ref())
    )
}

impl Scan {
    fn collect(
        &mut self,
        run: &Run,
        q: &Request,
        part: &inventory::Part,
        body: bytes::Bytes,
        cancel: &tokio::sync::watch::Sender<()>,
    ) -> Result<(), ReadError> {
        let selection = Selection {
            run: &run.name,
            id: "",
            generation: &run.generation,
            rank: part.scope.rank,
            attempt: q.attempt,
            mode: "rows",
            buckets: 0,
            limit: 256,
            latest: false,
            derived: false,
            field: None,
            index: None,
            ordinal: None,
            seq: None,
            open_from: true,
            open_to: true,
            from: i128::MIN,
            to: i128::MAX,
        };
        records::scan(
            body,
            run,
            part,
            None,
            |p| {
                if cancel.is_closed() {
                    return Err("canceled");
                }
                Ok(p.seq.is_none()
                    && (q.family == "recovery" || q.attempt.is_some() || part.cut.is_none_or(|c| p.step < c)))
            },
            |mut k, p, facts, _| {
                k.attachment = Some("training");
                if !q.selects(&k) {
                    return Ok(true);
                }
                let index = if let Some(i) = self.descriptors.get(&k) {
                    *i
                } else {
                    let descriptor = k.item(&run.name, &Default::default());
                    let i = self.shared.len();
                    self.descriptor_bytes += descriptor.to_string().len() + k.semantics.len();
                    self.shared.push((part.scope, k.launch, Arc::new(descriptor)));
                    self.descriptors.insert(k.clone(), i);
                    i
                };
                let mut item = extract::item(&k, p, facts, &selection, run);
                if k.kind == "omission" {
                    item["source_omitted"] = json!(1)
                } else if p.omitted > 0 {
                    item["source_omitted"] = json!(p.omitted)
                } else if matches!(k.family, "clipping" | "measurement")
                    && item["status"] != "available"
                    && item["omitted"].is_null()
                {
                    item["source_omitted"] = Value::Null
                }
                // Scope and identity come from the interned descriptor, time
                // endpoints from the projected value itself.
                let fields = item.as_object_mut().unwrap();
                for field in [
                    "attempt",
                    "seq",
                    "step",
                    "precision",
                    "start_ns",
                    "end_ns",
                    "at_ns",
                    "observed_ns",
                ] {
                    fields.remove(field);
                }
                extract::precise(&mut item);
                serde_json::to_writer(&mut self.rows, &(index, p.step, item)).map_err(|_| "invalid")?;
                self.count += 1;
                if self.rows.len() + self.descriptor_bytes > MAX_BYTES || self.count > MAX_BYTES / 128 {
                    self.limited = true;
                    return Ok(false);
                }
                Ok(true)
            },
        )
        .map_err(ReadError::store)
    }
    fn finish(&mut self, run: &Run, q: &Request, page_bytes: usize) {
        self.done = true;
        if self.limited {
            return;
        }
        let rows = serde_json::Deserializer::from_slice(&self.rows)
            .into_iter::<(usize, i64, Value)>()
            .map(|row| {
                row.map(|(index, step, item)| {
                    let (scope, launch, descriptor) = &self.shared[index];
                    Observation {
                        scope: *scope,
                        launch: *launch,
                        descriptor: descriptor.clone(),
                        step,
                        item,
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .expect("internally projected observations");
        self.rows = Vec::new();
        self.descriptors.clear();
        self.shared.clear();
        let mut results = match q.family {
            "host" | "phases" => {
                let Some(results) = host::read(&rows, run, q) else {
                    self.limited = true;
                    return;
                };
                results
            }
            "optimizer" | "batches" | "work_rates" => work::read(&rows, run, q),
            "device" => device::read(&rows, run, q),
            "clipping" => outcomes::read(&rows, q),
            "recovery" => recovery::read(&rows, run, q),
            _ => {
                let Some(results) = model::read(&rows, run, q) else {
                    self.limited = true;
                    return;
                };
                results
            }
        };
        attach_losses(&rows, &mut results, q);
        drop(rows);
        // Preflight every result before returning a prefix. Store complete
        // bounded pages so repeated input references do not exhaust the scan.
        let mut bytes = 0;
        let mut page = Vec::new();
        let mut size = 0;
        for mut row in results {
            extract::precise(&mut row);
            self.partial |= row["status"] != "available";
            let raw = serde_json::value::to_raw_value(&row).unwrap();
            let len = raw.get().len() + 1;
            if len > page_bytes {
                self.limited = true;
                break;
            }
            if page.len() == q.limit || size + len > page_bytes {
                bytes += self.save_page(&page);
                if bytes > MAX_BYTES {
                    self.limited = true;
                    break;
                }
                page.clear();
                size = 0;
            }
            size += len;
            page.push(raw);
        }
        if !page.is_empty() && !self.limited {
            self.limited = bytes + self.save_page(&page) > MAX_BYTES;
        }
        if self.limited {
            self.ready.clear();
        }
    }
    fn save_page(&mut self, page: &[Box<serde_json::value::RawValue>]) -> usize {
        let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
        serde_json::to_writer(&mut encoder, page).unwrap();
        let compressed = encoder.finish().unwrap();
        let size = compressed.len();
        self.ready.push_back(compressed);
        size
    }
}

pub(super) async fn read(
    reader: Option<&StoreReader>,
    run: &Run,
    query: &Query,
    pending: &mut Pending,
    cancel: &tokio::sync::watch::Sender<()>,
) -> Result<String, ReadError> {
    let q = Request::parse(query)?;
    if run.scanning()
        || q.generation != run.generation
        || inventory::listing(reader, &run.name).await? != run.inventory.listing
    {
        return Err(changed());
    }
    let mut scan = if let Some(cursor) = query.get("page_token") {
        let serial = cursor
            .get(..16)
            .and_then(|s| u64::from_str_radix(s, 16).ok())
            .ok_or_else(changed)?;
        if cursor != token(run, &q, serial) {
            return Err(changed());
        }
        let at = pending
            .scans
            .iter()
            .position(|(s, _)| s == cursor)
            .ok_or_else(changed)?;
        pending.scans.remove(at).unwrap().1
    } else {
        Scan::default()
    };
    let mut reply = json!({"calculation":q.family,"generation":q.generation,"rank":q.rank,"attempt":q.attempt.map(|n|n.to_string()),
        "history":if q.family == "recovery" || q.attempt.is_some(){"historical"}else{"resolved"},"missing_ranges":run.gaps,
        "missing_omitted":run.missing.saturating_sub(run.gaps.len())});
    if !scan.done {
        let mut bytes = 0;
        let mut n = 0;
        for (path, (_, saved)) in run.parts.iter().skip(scan.part) {
            let part = &run.inventory.parts[path];
            if saved.is_ok() && !part.scalar && (q.family == "recovery" || q.includes(part.scope)) {
                bytes += part.size;
                n += 1;
                if n > crate::read::PARTS_AT_ONCE || bytes > super::super::index::MAX_PART_BYTES {
                    break;
                }
                let body = run.inventory.body(reader, path, part.size).await?;
                scan.collect(run, &q, part, body, cancel)?;
                if scan.limited {
                    break;
                }
            }
            scan.part += 1;
        }
        if scan.part == run.parts.len() || scan.limited {
            scan.finish(run, &q, BODY.saturating_sub(reply.to_string().len() + 512))
        }
    }
    if cancel.is_closed() || inventory::listing(reader, &run.name).await? != run.inventory.listing {
        return Err(changed());
    }
    let items = if let Some(page) = scan.ready.pop_front() {
        let mut raw = String::new();
        flate2::read::DeflateDecoder::new(page.as_slice())
            .read_to_string(&mut raw)
            .unwrap();
        Some(serde_json::value::RawValue::from_string(raw).unwrap())
    } else {
        None
    };
    let more = !scan.done || !scan.ready.is_empty();
    let unavailable = scan.limited || !more && items.is_none() && !run.gaps.is_empty();
    reply["status"] = json!(if unavailable {
        "unavailable"
    } else if !scan.done {
        "scanning"
    } else if items.is_none() {
        "no_sample"
    } else {
        "available"
    });
    reply["reason"] = json!(if scan.limited {
        Some("limit")
    } else if unavailable {
        Some("unreadable")
    } else if !more && items.is_none() {
        Some("missing_input")
    } else {
        None
    });
    reply["complete"] = json!(!more && !scan.limited && !scan.partial && run.gaps.is_empty());
    reply["next_page_token"] = Value::Null;
    if more {
        pending.serial = pending.serial.wrapping_add(1);
        let cursor = token(run, &q, pending.serial);
        reply["next_page_token"] = json!(cursor);
        pending.scans.truncate(3);
        pending.scans.push_front((cursor, scan));
    }
    #[derive(Serialize)]
    struct Reply {
        #[serde(flatten)]
        header: Value,
        items: Box<serde_json::value::RawValue>,
    }
    let text = serde_json::to_string(&Reply {
        header: reply,
        items: items.unwrap_or_else(|| serde_json::value::RawValue::from_string("[]".to_string()).unwrap()),
    })
    .map_err(ReadError::internal)?;
    if text.len() > BODY {
        return Err(ReadError::too_large("calculation response", text.len() as u64, BODY));
    }
    Ok(text)
}

fn number(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_str()?.parse().ok())
}
fn decimal(v: &Value) -> Value {
    json!(number(v).map(|n| n.to_string()))
}
fn gaps(run: &Run, scope: Scope) -> bool {
    run.missing > run.gaps.len()
        || run.gaps.iter().any(|g| {
            !matches!(g["domain"].as_str(), Some("seq" | "manifest"))
                && g["rank"].as_i64().is_none_or(|r| r == scope.rank as i64)
                && number(&g["attempt"]).is_none_or(|a| a == scope.attempt as u64)
        })
}
