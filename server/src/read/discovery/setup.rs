//! Only the closed setup vocabulary from the stored manifest belongs in recovery.
//! Never fall back to the reader's versions, a general config or a path from an omission.
mod legacy;
use serde::Deserialize;
use serde_json::{json, value::RawValue, Value};

pub(super) fn hex(s: &str, min: usize, max: usize) -> bool {
    (min..=max).contains(&s.len()) && s.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

fn alias(s: &str, limit: usize) -> bool {
    s.len() <= limit
        && s.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
        && s.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        && !matches!(
            s.to_ascii_lowercase().as_str(),
            "redacted" | "unknown" | "unavailable" | "withheld" | "omitted" | "truncated"
        )
        && super::safe(s)
}

fn kind(name: &str) -> Option<&str> {
    if matches!(
        name,
        "source_revision" | "dirty" | "packages" | "lockfile" | "model_config" | "tokenizer" | "architecture"
    ) {
        return Some(name);
    }
    let (family, field) = name.split_once('.')?;
    match (family, field) {
        ("seed" | "tie" | "alias" | "intent" | "adapter" | "embedding" | "preflight", key) if alias(key, 62) => {
            Some(family)
        }
        ("reader", "gradient" | "router" | "attention" | "dataset" | "checkpoint" | "update" | "tensor") => {
            Some("reader")
        }
        (
            "requested" | "effective",
            "batch_size" | "every" | "grads" | "weights" | "precision" | "attention" | "experts" | "sharding"
            | "reader" | "probe" | "probe_every" | "replica_every" | "pinned_flush",
        ) => Some(field),
        ("capture_requested", "mode" | "grads" | "weights" | "pinned_flush")
        | ("capture_effective", "mode" | "grads" | "weights" | "every" | "probe_every" | "replica_every")
        | ("capture_resolved", "pinned_flush")
        | ("capture_refused", "gradient" | "attention" | "router") => Some(name),
        _ => None,
    }
}

fn valid(kind: &str, v: &Value) -> bool {
    match kind {
        "packages" | "lockfile" | "model_config" => {
            let n = match v["algorithm"].as_str() {
                Some("sha256" | "sha3_256") => 64,
                Some("sha512") => 128,
                _ => return false,
            };
            v.as_object().is_some_and(|m| m.len() == 3)
                && v["scope"].as_str().is_some_and(|s| alias(s, 62))
                && v["digest"].as_str().is_some_and(|s| hex(s, n, n))
        }
        "source_revision" => v.as_str().is_some_and(|s| hex(s, 7, 64)),
        "seed" => v.is_i64() || v.is_u64(),
        "dirty" | "pinned_flush" | "probe" => v.is_boolean(),
        "grads" | "weights" if v.is_boolean() => true,
        "batch_size" | "grads" | "weights" | "every" | "replica_every" | "probe_every" => {
            v.as_i64().is_some_and(|n| n > 0)
        }
        "intent" => matches!(v.as_str(), Some("trainable" | "frozen")),
        "preflight" => matches!(v.as_str(), Some("ok" | "found" | "not_checked")),
        _ => v
            .as_str()
            .is_some_and(|s| alias(s, if kind == "reader" { 62 } else { 190 })),
    }
}

fn field(kind: &str, item: &Value) -> bool {
    if let Some((family, setting)) = kind.split_once('.') {
        if family == "capture_requested" && item == "default" {
            return true;
        }
        return match (family, setting) {
            ("capture_refused", _) => item
                .as_array()
                .is_some_and(|a| a.len() <= 16 && a.iter().all(|v| v.as_str().is_some_and(|s| alias(s, 62)))),
            (_, "mode") => matches!(item.as_str(), Some("full" | "routers")),
            (_, "grads" | "weights") => {
                item.as_i64().is_some_and(|n| n >= 0) || family == "capture_requested" && item.is_boolean()
            }
            _ => valid(setting, item),
        };
    }
    match item.as_object().map(|m| m.len()) {
        Some(1)
            if matches!(
                item["state"].as_str(),
                Some("refused" | "redacted" | "withheld" | "unavailable")
            ) =>
        {
            true
        }
        Some(2) if item["state"] == "redacted" && item["reason"] == "unsafe" => true,
        Some(2) if item["basis"].as_str().is_some_and(|s| alias(s, 62)) => valid(kind, &item["inferred"]),
        _ => valid(kind, item),
    }
}

fn origin(v: &Value, out: &mut Value) {
    if v["origin"].as_str().is_some_and(|s| hex(s, 32, 32)) && v["origin_start"].as_u64().is_some_and(|n| n > 0) {
        out["origin"] = v["origin"].clone();
        out["origin_start"] = v["origin_start"].clone();
    }
}

fn snapshot(v: &Value) -> Option<Value> {
    let attempt = v["attempt"].as_i64().filter(|n| *n >= 0)?;
    let mut out = json!({"attempt":attempt,"fields":{}});
    origin(v, &mut out);
    for key in ["limit", "invalid", "redacted"] {
        if let Some(n) = v["omitted"][key].as_i64().filter(|n| *n > 0) {
            out["omitted"][key] = json!(n);
        }
    }
    for (name, item) in v["fields"].as_object()? {
        let kind = kind(name);
        if kind.is_some_and(|k| field(k, item)) {
            out["fields"][name] = item.clone();
            continue;
        }
        let reason = if kind.is_some() && item.is_string() {
            out["fields"][name] = json!({"state":"redacted","reason":"unsafe"});
            "redacted"
        } else {
            "invalid"
        };
        out["omitted"][reason] = json!(out["omitted"][reason].as_i64().unwrap_or(0).checked_add(1)?);
    }
    Some(out)
}

fn entries(v: &Value) -> usize {
    match v {
        Value::Array(a) => a.len() + a.iter().map(entries).sum::<usize>(),
        Value::Object(m) => m.len() + m.values().map(entries).sum::<usize>(),
        _ => 0,
    }
}

fn provenance(v: &Value) -> Option<Value> {
    if v["v"].as_i64()? != 1 {
        return Some(json!({"v":1,"error":"unsupported_version"}));
    }
    if let Some(error) = v.get("error") {
        return matches!(
            error.as_str(),
            Some("unsupported_version" | "field_truncated_size_limit" | "read_error")
        )
        .then(|| json!({"v":1,"error":error}));
    }
    let mut block = json!({"v":1});
    if let Some(current) = v.get("current") {
        block["current"] = snapshot(current)?;
    }
    if v["earlier_incomplete"] == true {
        block["earlier_incomplete"] = json!(true);
    }
    let mut left = match v.get("earlier_left_out") {
        None => 0,
        Some(n) => n.as_i64().filter(|n| *n >= 0).unwrap_or_else(|| {
            block["earlier_incomplete"] = json!(true);
            0
        }),
    };
    if let Some(history) = v.get("earlier") {
        if let Some(a) = history.as_array() {
            let prior: Vec<_> = a.iter().skip(a.len().saturating_sub(8)).filter_map(snapshot).collect();
            if prior.len() != a.len() {
                block["earlier_incomplete"] = json!(true);
            }
            left = left.checked_add((a.len() - prior.len()) as i64)?;
            block["earlier"] = Value::Array(prior);
        } else {
            block["earlier_incomplete"] = json!(true);
        }
    }
    if left > 0 {
        block["earlier_left_out"] = json!(left);
    }
    if entries(&block) >= 128 || block.to_string().len() + 21 > 16384 {
        return Some(json!({"v":1,"error":"field_truncated_size_limit"}));
    }
    (block.as_object()?.len() > 1).then_some(block)
}

fn settings(v: &Value) -> Value {
    let mut out = legacy::settings(v);
    if v["earlier_starts_not_recorded"] == true {
        out["earlier_starts_not_recorded"] = json!(true);
    }
    let mut reliable = true;
    if let Some(left) = v.get("earlier_starts_left_out") {
        reliable &= left.is_u64();
        if reliable {
            out["earlier_starts_left_out"] = left.clone();
        }
    }
    let starts = |group: &Value| {
        group.as_object()?;
        match group.get("starts") {
            None => Some(1),
            Some(n) => n.as_u64().filter(|n| *n > 0),
        }
    };
    if let Some(groups) = v.get("earlier_starts") {
        if let Some(a) = groups.as_array().filter(|a| a.len() <= 8) {
            let mut earlier = Vec::new();
            for group in a {
                let n = starts(group);
                reliable &= n.is_some();
                let mut start = legacy::settings(group);
                start["starts"] = json!(n);
                earlier.push(start);
            }
            out["earlier_starts"] = Value::Array(earlier);
        } else {
            reliable = false;
        }
    }
    if let Some(n) = starts(v).filter(|_| {
        ["starts", "settings", "not_read", "read_at_utc"]
            .iter()
            .any(|k| v.get(*k).is_some())
    }) {
        out["starts"] = json!(n);
        if reliable {
            origin(v, &mut out);
        }
    }
    out
}

#[derive(Deserialize)]
struct Manifest<'a> {
    run_id: Option<String>,
    schema_version: Option<i64>,
    #[serde(borrow)]
    setup_provenance: Option<&'a RawValue>,
    #[serde(borrow)]
    numerical_settings: Option<&'a RawValue>,
    #[serde(borrow)]
    omissions_and_redactions: Option<&'a RawValue>,
}

pub(super) fn read(text: &str, run: &str) -> Option<Value> {
    let manifest: Manifest = serde_json::from_str(text).ok()?;
    if manifest.run_id.as_deref().is_some_and(|s| s != run) || manifest.schema_version.is_some_and(|n| n != 1) {
        return None;
    }
    let decode = |v: &RawValue| -> Option<Value> {
        if v.get().len() > 65536 {
            return None;
        }
        serde_json::from_str(v.get()).ok()
    };
    let mut setup = if text.len() <= 4 * crate::ingest::MANIFEST_MAX_BYTES {
        let raw: std::collections::BTreeMap<String, &RawValue> = serde_json::from_str(text).ok()?;
        let mut legacy_fields = json!({});
        for key in [
            "created_at",
            "sdk_version",
            "python_version",
            "torch_version",
            "run_id_source",
            "pinned_flush",
            "world_size",
            "hardware",
            "versions",
            "capture",
            "readers",
            "distributed",
            "git",
            "earlier_attempts",
            "earlier_attempts_left_out",
        ] {
            if let Some(field) = raw.get(key).and_then(|v| decode(v)) {
                legacy_fields[key] = field;
            }
        }
        legacy::project(&legacy_fields)
    } else {
        json!({})
    };
    if manifest.run_id.is_some() {
        setup["run_id"] = json!(run);
    }
    if manifest.schema_version.is_some() {
        setup["schema_version"] = json!(1);
    }
    if let Some(block) = manifest.setup_provenance {
        setup["setup_provenance"] = decode(block)
            .and_then(|v| provenance(&v))
            .unwrap_or_else(|| json!({"v":1,"error":"read_error"}));
    }
    if let Some(numerical) = manifest.numerical_settings {
        setup["numerical_settings"] = settings(&decode(numerical)?);
    }
    if let Some(ledger) = manifest.omissions_and_redactions {
        if let Some(n) = decode(ledger)?["counts"]["setup_fields_omitted"].as_u64() {
            setup["omissions_and_redactions"]["counts"]["setup_fields_omitted"] = json!(n);
        }
    }
    super::projection::precise(&mut setup);
    Some(setup)
}
