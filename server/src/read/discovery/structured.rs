//! The optional measurements object. Keep valid siblings when a producer supplies
//! an unsupported version, a malformed shape or a refusal.
use super::{records::Facts, Key, Position, Scope, Time};
use serde_json::{json, Map, Value};

/// Only the extension is restricted to signed 64-bit integers. Reject a wide
/// integer before serde_json can round it to a double, retaining adjacent entries.
pub(super) fn parse(raw: &str) -> Option<Value> {
    use super::super::Json;
    use serde_json::value::RawValue;
    fn wide(value: &Json) -> bool {
        match value {
            Json::WideInt(_) | Json::UInt(_) => true,
            Json::Arr(v) => v.iter().any(wide),
            Json::Obj(v) => v.iter().any(|(_, v)| wide(v)),
            _ => false,
        }
    }
    let fields = serde_json::from_str::<std::collections::BTreeMap<String, &RawValue>>(raw).ok()?;
    let mut data = Map::new();
    for (key, value) in fields {
        let v = if key == "entries" {
            let rows = serde_json::from_str::<Vec<&RawValue>>(value.get()).ok()?;
            Value::Array(
                rows.into_iter()
                    .map(|row| match Json::parse_manifest(row.get().as_bytes()) {
                        Ok(item) if !wide(&item) => serde_json::to_value(item).unwrap_or_default(),
                        _ => Value::Null,
                    })
                    .collect(),
            )
        } else {
            serde_json::from_str(value.get()).ok()?
        };
        data.insert(key, v);
    }
    Some(Value::Object(data))
}

pub(super) fn label(text: &str) -> Option<&str> {
    checked_label(text, false)
}

fn checked_label(text: &str, path: bool) -> Option<&str> {
    (text.chars().count() <= 64
        && super::alphabet(text)
        && !text.contains('.')
        && (path || !text.contains('/'))
        && text.split('/').all(|part| !part.is_empty() && !part.starts_with('-'))
        && super::safe(text))
    .then_some(text)
}

pub(super) fn number(value: &Value) -> bool {
    value.is_i64() || value.is_f64() || matches!(value.as_str(), Some("nan" | "inf" | "-inf"))
}

fn facts(value: &Value, rank: i32, metadata: bool) -> bool {
    value.as_object().is_some_and(|m| {
        m.len() <= if metadata { 16 } else { 64 }
            && m.iter().all(|(k, v)| {
                if label(k).is_none() {
                    return false;
                }
                match k.as_str() {
                    "step" | "seq" | "run_id" | "attempt" | "attempt_id" => false,
                    "rank" => v.as_i64() == Some(i64::from(rank)),
                    _ if metadata => v.is_i64() || v.is_f64(),
                    "phase" => matches!(
                        v.as_str(),
                        Some(
                            "step"
                                | "pause"
                                | "wait"
                                | "forward"
                                | "backward"
                                | "optimizer"
                                | "evaluation"
                                | "save_submit"
                                | "save_complete"
                        )
                    ),
                    "action" => matches!(v.as_str(), Some("start" | "ready" | "consume" | "discard")),
                    "purpose" => matches!(v.as_str(), Some("training" | "evaluation" | "warmup" | "probe")),
                    "origin" => matches!(v.as_str(), Some("linux" | "supplied")),
                    _ if k == "reason" || k.ends_with("_reason") => matches!(
                        v.as_str(),
                        Some(
                            "baseline"
                                | "reset"
                                | "replaced"
                                | "unavailable"
                                | "unsupported"
                                | "denied"
                                | "invalid"
                                | "late"
                                | "stalled"
                                | "limit"
                        )
                    ),
                    _ if k.ends_with("_ns") || k.ends_with("_id") => v.as_i64().is_some_and(|n| n >= 0),
                    _ => v.is_i64() || v.is_f64() || v.is_boolean(),
                }
            })
    })
}

fn shape(item: &Value, n: usize) -> Option<()> {
    let shape = item["shape"].as_array()?;
    let axes = item["axes"].as_array()?;
    let values = item["value"].as_array()?;
    let mask = item["mask"].as_array()?;
    let size = shape.iter().try_fold(1u64, |size, d| size.checked_mul(d.as_u64()?))?;
    let valid = shape.len() == n
        && axes.len() == n
        && (1..=4096).contains(&size)
        && values.len() == size as usize
        && mask.len() == values.len()
        && axes.iter().all(|a| a.as_str().and_then(label).is_some())
        && (n == 1 || axes[0] != axes[1])
        && item["dtype"].as_str().and_then(label).is_some()
        && item["population"].is_string()
        && values.iter().zip(mask).all(|(v, m)| match m.as_bool() {
            Some(true) => number(v),
            Some(false) => v.is_null(),
            None => false,
        });
    valid.then_some(())
}

pub(super) fn increasing(left: &Value, right: &Value) -> bool {
    fn compare(n: i64, f: f64) -> std::cmp::Ordering {
        i128::from(n)
            .cmp(&(f as i128))
            .then_with(|| 0.0f64.partial_cmp(&f.fract()).unwrap())
    }
    match (left.as_i64(), right.as_i64()) {
        (Some(a), Some(b)) => a < b,
        (Some(a), None) if right.is_f64() => compare(a, right.as_f64().unwrap()).is_lt(),
        (None, Some(b)) if left.is_f64() => compare(b, left.as_f64().unwrap()).is_gt(),
        _ => left.is_f64() && right.is_f64() && left.as_f64() < right.as_f64(),
    }
}

fn distribution(v: &Value) -> Option<()> {
    let edges = v["edges"].as_array()?;
    let counts = v["counts"].as_array()?;
    if v.as_object()?.len() != 8
        || !(1..=128).contains(&counts.len())
        || edges.len() != counts.len() + 1
        || !edges.windows(2).all(|p| increasing(&p[0], &p[1]))
    {
        return None;
    }
    let total = counts
        .iter()
        .chain([&v["underflow"], &v["overflow"]])
        .try_fold(0u64, |sum, x| sum.checked_add(x.as_u64()?))?;
    for name in ["nan", "posinf", "neginf", "finite"] {
        v[name].as_i64().filter(|x| *x >= 0)?;
    }
    (Some(total) == v["finite"].as_u64()).then_some(())
}

fn same_number(a: &Value, b: &Value) -> bool {
    fn same_integer(n: &Value, f: &Value) -> bool {
        f.is_f64()
            && n.as_i64()
                .zip(f.as_f64())
                .is_some_and(|(n, f)| f.fract() == 0. && i128::from(n) == f as i128)
    }
    a == b || same_integer(a, b) || same_integer(b, a)
}

// The page cannot distinguish 4.0 from 4 after parsing JSON. Keep the
// producer's integer requirement for identity, dimensions and population.
fn probe_integers(item: &Value) -> bool {
    let valid = |fields: &Value, all: bool| {
        fields.as_object().is_none_or(|m| {
            m.iter().all(|(k, v)| {
                let integer = all
                    || matches!(
                        k.as_str(),
                        "observed_step"
                            | "order"
                            | "fingerprint"
                            | "mask_id"
                            | "mask_digest"
                            | "cohort"
                            | "sampled"
                            | "masked"
                            | "input_dtype"
                            | "zeros"
                            | "finite"
                            | "nan"
                            | "posinf"
                            | "neginf"
                            | "head"
                            | "rows"
                            | "query_len"
                            | "key_len"
                            | "valid_rows"
                            | "rich_rows"
                            | "masked_rows"
                            | "invalid_rows"
                            | "q_stage"
                            | "k_stage"
                            | "head_dim"
                            | "vocab"
                            | "positions"
                            | "overflow_positions"
                            | "nonfinite_positions"
                            | "calls"
                            | "reference"
                            | "outcome"
                            | "cause"
                    );
                !integer || v.is_i64()
            })
        })
    };
    valid(&item["dimensions"], true)
        && valid(&item["metadata"], false)
        && item["value"]
            .as_array()
            .is_none_or(|calls| calls.iter().all(|v| valid(v, false)))
}

// Validate integer-only routing fields before JSON decoding in the browser.
// Weighted losses, score sums and logit statistics can have fractional values.
fn routing_integers(item: &Value) -> bool {
    let dims = &item["dimensions"];
    let width = item["shape"][1].as_u64().unwrap() as usize;
    let excluded = dims["has_exclusions"] == 1;
    let counts = dims.get("loss_id").is_some() && dims["loss_reduction"] != 2;
    dims.as_object()
        .is_some_and(|fields| fields.values().all(Value::is_i64))
        && item["metadata"].as_object().is_some_and(|fields| {
            fields.iter().all(|(k, v)| {
                v.is_i64()
                    || matches!(
                        k.as_str(),
                        "entropy_sum" | "max_abs_logit" | "z_loss_sum" | "auxiliary_sum"
                    )
                    || k == "auxiliary_support" && dims["auxiliary_reduction"] == 2
            })
        })
        && item["value"].as_array().unwrap().iter().enumerate().all(|(i, value)| {
            let field = i % width;
            let integer = field == 0 || field == 1 && excluded || field + 1 == width && counts;
            !integer || value.is_null() || value.is_i64()
        })
}

// An integer-valued float loses its type in the browser. Refuse only the
// named source record, keeping a trusted phase clock as in read_phases.
fn host_record(item: &Value, scope: Scope, key: Option<Key>) -> Option<Key> {
    let (Some(source), Some(name)) = (item["source"].as_str(), item["name"].as_str()) else {
        return key;
    };
    if !matches!(
        (source, name),
        ("phases", "phase" | "loader") | ("host", "host_cpu" | "process" | "device_io" | "filesystem")
    ) {
        return key;
    }
    let fields = item["value"].as_object();
    let known = item.as_object()?.len() == 5 && item["version"].as_i64() == Some(1) && item["kind"].is_string();
    if known
        && key.is_some()
        && fields.is_some_and(|fields| {
            fields.iter().all(|(field, v)| {
                !v.is_f64()
                    || source == "host"
                        && matches!(
                            field.as_str(),
                            "cpu_percent" | "busy_fraction" | "read_bytes_per_second" | "write_bytes_per_second"
                        )
            })
        })
    {
        return key;
    }
    if item["version"].as_i64().is_some_and(|v| v != 1) {
        return key;
    }
    let mut refused = Key::new(scope, "measurement", name).refused("invalid");
    refused.source = source.into();
    refused.version = item["version"].as_i64();
    refused.kind = match item["kind"].as_str() {
        Some("span") => "span",
        Some("event") => "event",
        _ => "sample",
    };
    if known
        && name == "phase"
        && fields.is_some_and(|f| f.len() <= 10)
        && item["value"]["rank"].as_i64() == Some(i64::from(scope.rank))
    {
        if let Some(clock) = item["value"]["process"].as_u64() {
            let process = if clock > 9_007_199_254_740_991 {
                json!(clock.to_string())
            } else {
                json!(clock)
            };
            refused.semantics = json!({"process":process}).to_string();
        }
    }
    Some(refused)
}

fn read(item: &Value, scope: Scope, scalar: bool, scalars: &Map<String, Value>) -> Option<Key> {
    let name = checked_label(item["name"].as_str()?, true)?;
    let source = item["source"].as_str().and_then(label)?;
    let mut key = Key::new(scope, "measurement", name);
    key.source = source.into();
    key.version = Some(item["version"].as_i64()?);
    let checkpoint = source == "continuity" && item["kind"] == "calls" && super::recovery::checkpoint_name(name);
    if checkpoint {
        key.kind = "calls";
    }
    if key.version != Some(1) {
        return Some(key.refused("unsupported_version"));
    }
    if checkpoint && !super::recovery::continuity(name, item) {
        return Some(key.refused("invalid"));
    }
    let value = &item["value"];
    key.kind = match item["kind"].as_str()? {
        "scalar"
            if number(value)
                && (!scalar || (scalars.len() == 1 && scalars.get(name).is_some_and(|v| same_number(v, value)))) =>
        {
            "scalar"
        }
        _ if scalar => return None,
        "vector" => {
            shape(item, 1)?;
            "vector"
        }
        "matrix" => {
            shape(item, 2)?;
            "matrix"
        }
        "distribution" => {
            distribution(value)?;
            "distribution"
        }
        "calls"
            if value
                .as_array()
                .is_some_and(|calls| calls.len() <= 32 && calls.iter().all(|v| facts(v, scope.rank, false))) =>
        {
            "calls"
        }
        "event" | "sample"
            if facts(value, scope.rank, false)
                && ["start_ns", "end_ns", "at_ns", "observed_ns"]
                    .iter()
                    .any(|k| value.get(k).is_some()) =>
        {
            if item["kind"] == "event" {
                "event"
            } else {
                "sample"
            }
        }
        "span" if facts(value, scope.rank, false) && value["start_ns"].as_i64()? <= value["end_ns"].as_i64()? => "span",
        _ => return None,
    };
    let mut properties = Map::new();
    for (k, v) in item.as_object()? {
        match k.as_str() {
            "name" | "source" | "kind" | "version" | "value" => continue,
            "entity" => {
                key.entity = Some(v.as_str().and_then(label)?.to_owned());
                continue;
            }
            "metadata" if facts(v, scope.rank, true) => continue,
            "dimensions" if facts(v, scope.rank, true) => (),
            "units" if v == "%" => (),
            "units" | "population" | "reduction" | "cadence" if checked_label(v.as_str()?, k == "units").is_some() => {}
            "dtype" | "axes" | "shape" if matches!(key.kind, "matrix" | "vector") => (),
            "mask" if matches!(key.kind, "matrix" | "vector") => continue,
            _ => return None,
        }
        properties.insert(k.clone(), v.clone());
    }
    if key.kind == "distribution" {
        properties.insert("edges".into(), value["edges"].clone());
    }
    for field in [
        "host_id",
        "process_id",
        "device_id",
        "mount_id",
        "mount_slot",
        "phase",
        "process",
        "origin",
    ] {
        if let Some(val) = value.get(field) {
            properties.insert(field.into(), val.clone());
        }
    }
    if source == "routing"
        && key.kind == "matrix"
        && item["axes"] == json!(["expert", "field"])
        && !routing_integers(item)
    {
        return Some(key.refused("invalid"));
    }
    if source == "probe" && matches!(key.kind, "calls" | "distribution") && !probe_integers(item) {
        return Some(key.refused("invalid"));
    }
    key.semantics = Value::Object(properties).to_string();
    Some(key)
}

fn omission(item: &Value, scope: Scope) -> Option<Key> {
    let reason = [
        "invalid",
        "pending",
        "inapplicable",
        "disabled",
        "denied",
        "stale",
        "unsupported",
        "unavailable",
        "array_limit",
        "call_limit",
        "bin_limit",
        "byte_limit",
        "buffer_limit",
        "unsafe_name",
        "invalid_step",
        "unsupported_version",
    ]
    .into_iter()
    .find(|reason| item["reason"] == *reason)?;
    let mut key = if reason == "unsafe_name" {
        if item.as_object()?.len() != 1 {
            return None;
        }
        Key::new(scope, "measurement", "measurements")
    } else {
        if !item
            .as_object()?
            .keys()
            .all(|k| matches!(k.as_str(), "name" | "source" | "reason"))
        {
            return None;
        }
        let mut k = Key::new(scope, "measurement", checked_label(item["name"].as_str()?, true)?);
        if let Some(source) = item.get("source") {
            k.source = label(source.as_str()?)?.into();
        }
        k
    };
    key.kind = "omission";
    Some(key.refused(reason))
}

// The producer charges compact ASCII-escaped JSON, including the outer keys.
fn encoded(v: &Value) -> usize {
    v.to_string()
        .chars()
        .map(|c| {
            if c.is_ascii() && c != '\u{7f}' {
                1
            } else {
                6 * c.len_utf16()
            }
        })
        .sum()
}

fn remaining(row: &Value, overflow: u64) -> usize {
    let mut envelope = json!({"measurements":{"version":1,"entries":[],"omissions":[],"overflow":overflow}});
    if let Some(value) = row.get("clipping") {
        envelope["clipping"] = value.clone();
    }
    let system = &row["system"];
    if let Some(value) = system.get("activity_version") {
        envelope["system"]["activity_version"] = value.clone();
    }
    for (source, keys) in [
        ("nvml", ["activity", "metric_unavailable"]),
        ("cuda", ["allocator_backend", "inactive_split_bytes"]),
    ] {
        for k in keys {
            if let Some(value) = system[source].get(k) {
                envelope["system"][source][k] = value.clone();
            }
        }
    }
    65536usize.saturating_sub(encoded(&envelope))
}

/// A physical sequence restores the scalar marker. The layout version does
/// not describe the record. An absent record version is legacy training.
fn attached(row: &Value, scope: Scope, pos: Position) -> bool {
    if scope.rank < 0 || scope.attempt < 0 || pos.step < 0 {
        return false;
    }
    let version = row.get("record_version").map_or(Some(0), Value::as_i64);
    match (version, pos.seq) {
        (Some(0 | 1), None) => row.get("seq").is_none(),
        (Some(2), Some(seq)) => seq >= 0,
        _ => false,
    }
}

/// A scalar-only observation also has a backing scalars map. Suppress that copy
/// only when the typed entry matches it and the reader actually accepts it.
pub(super) fn collect(
    row: &Value,
    scope: Scope,
    pos: Position,
    scalars: &Map<String, Value>,
    out: &mut impl FnMut(Key, Position, Facts),
) -> bool {
    let data = &row["measurements"];
    let mut add = |key, ordinal, time| out(key, Position { ordinal, time, ..pos }, Facts::new(&Value::Null));
    let invalid = |why| Key::new(scope, "measurement", "measurements").refused(why);
    if !attached(row, scope, pos) {
        add(invalid("invalid"), None, None);
        return false;
    }
    if data["version"] != 1 {
        add(invalid("unsupported_version"), None, None);
        return false;
    }
    let (Some(entries), Some(omissions), Some(overflow)) = (
        data["entries"].as_array(),
        data["omissions"].as_array(),
        data["overflow"].as_u64().filter(|n| *n <= i64::MAX as u64),
    ) else {
        add(invalid("invalid"), None, None);
        return false;
    };
    if data.as_object().is_none_or(|v| v.len() != 4)
        || entries.len() + omissions.len() > if pos.seq.is_some() { 1 } else { 512 }
        || (entries.is_empty() && omissions.is_empty() && overflow == 0)
        || (pos.seq.is_some() && entries.is_empty() && !scalars.is_empty())
    {
        add(invalid("invalid"), None, None);
        return false;
    }
    let omitted = Some(overflow + omissions.len() as u64);
    let mut add = |key, ordinal, time, entry: &Value| {
        out(
            key,
            Position { ordinal, time, ..pos },
            Facts {
                omitted,
                ..Facts::new(entry)
            },
        )
    };
    let mut mirrored = false;
    let mut left = remaining(row, overflow);
    let mut separator = 0;
    for (i, entry) in entries.iter().enumerate() {
        let key = read(entry, scope, pos.seq.is_some(), scalars);
        let key = if pos.seq.is_some() {
            key
        } else {
            host_record(entry, scope, key)
        };
        let Some(key) = key else {
            add(invalid("invalid"), Some(i as u64), None, &Value::Null);
            continue;
        };
        let size = encoded(entry) + separator;
        if size > left {
            add(invalid("byte_limit"), Some(i as u64), None, &Value::Null);
            continue;
        }
        separator = 1;
        left -= size;
        let value = &entry["value"];
        let time = match (value["start_ns"].as_i64(), value["end_ns"].as_i64()) {
            (Some(a), Some(b)) => Some(Time::Span(a, b)),
            _ => ["observed_ns", "at_ns", "start_ns", "end_ns"]
                .into_iter()
                .find_map(|k| Some(Time::Ns(k, value[k].as_i64()?))),
        };
        mirrored = pos.seq.is_some() && key.status == "available";
        add(key, Some(i as u64), time, entry);
    }
    separator = 0;
    for (i, omitted) in omissions.iter().enumerate() {
        let size = encoded(omitted) + separator;
        if size > left {
            add(invalid("byte_limit"), Some(i as u64), None, &Value::Null);
            continue;
        }
        separator = 1;
        left -= size;
        add(
            omission(omitted, scope).unwrap_or_else(|| invalid("invalid")),
            Some(i as u64),
            None,
            &Value::Null,
        );
    }
    if overflow > 0 {
        out(
            invalid("omitted"),
            Position {
                omitted: overflow,
                ..pos
            },
            Facts {
                omitted,
                ..Facts::new(&Value::Null)
            },
        );
    }
    mirrored
}
