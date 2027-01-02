//! A selector may expose typed facts, never a complete record or arbitrary extra fields.
use super::super::{display_property, structured};
use super::{Key, Position, Selection};
use serde_json::{json, Value};

pub(in crate::read::discovery) fn precise(v: &mut Value) {
    match v {
        Value::Number(n) if !n.is_f64() && (n.as_i64().is_none_or(|i| i.unsigned_abs() > 9_007_199_254_740_991)) => {
            *v = json!(n.to_string())
        }
        Value::Object(m) => m.values_mut().for_each(precise),
        Value::Array(a) => a.iter_mut().for_each(precise),
        _ => {}
    }
}

fn precision(value: &Value) -> &'static str {
    match value {
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float64",
        Value::Number(_) => "int",
        Value::String(_) if structured::number(value) => "float64",
        Value::String(_) => "int",
        _ => "json",
    }
}

pub(super) fn item(key: &Key, pos: Position, facts: super::records::Facts, q: &Selection, run: &super::Run) -> Value {
    let mut out = pos.json();
    out["attempt"] = json!(key.scope.unwrap().attempt.to_string());
    out["ordinal"] = json!(pos.ordinal.map(|n| n.to_string()));
    let row = facts.value;
    let mut status = key.status;
    if matches!(key.family, "measurement" | "clipping") {
        out["omitted"] = json!(facts.omitted);
        if key.kind == "omission" || (key.status != "available" && key.reason == Some("omitted")) {
            status = "omitted";
        }
    }
    if key.family == "system" && key.version == Some(1) && key.name != "device_snapshot" {
        let activity =
            matches!(key.name.as_str(), "gpu_busy_pct" | "memory_activity_pct") && matches!(q.mode, "point" | "rows");
        if activity {
            if let Some(ts) = row["ts"].as_f64().filter(|n| n.is_finite()) {
                out["step_ts"] = json!(ts);
            }
        }
        if status == "available" || activity && key.entity.is_some() {
            let poll = &row["system"]["nvml"]["activity"]["sample_id"];
            let identity = serde_json::to_vec(&(q.run, key.scope, &key.entity, poll)).unwrap();
            out["sample_ref"] = json!(crate::proof::hex(&crate::proof::sha256(&identity)));
            out["window"] = Value::Null;
        }
    }
    if status != "available" {
        out["status"] = json!(status);
        out["reason"] = json!(key.reason);
        return out;
    }
    let name = &key.name;
    let entity = key.entity.as_deref().unwrap_or_default();
    let mut value = match key.family {
        "measurement"
            if key.source == "continuity" && key.kind == "calls" && super::super::recovery::checkpoint_name(name) =>
        {
            super::super::recovery::public_calls(row["value"].clone())
        }
        "training" if matches!(name.as_str(), "checkpoint" | "resume_position") => {
            let Some(facts) = super::super::recovery::project(name, &row[name], &mut out) else {
                out["status"] = json!("unreadable");
                return out;
            };
            facts
        }
        "measurement" => {
            let entry = row;
            if key.source == "optimizer"
                && key.kind == "calls"
                && matches!(name.as_str(), "parameter" | "increment")
                && !optimizer_indices(&entry["value"][0])
            {
                out["status"] = json!("unreadable");
                return out;
            }
            if matches!(q.mode, "point" | "rows")
                && key.source == "training"
                && key.kind == "calls"
                && matches!(name.as_str(), "update" | "microbatch" | "coverage")
                && super::training::invalid(entry)
            {
                out["training_invalid"] = json!(true);
            }
            for field in ["mask", "metadata", "dtype"] {
                if let Some(value) = entry.get(field) {
                    out[field] = value.clone();
                }
            }
            entry["value"].clone()
        }
        "scalar" | "layer" | "router" | "parameter" | "diagnostic" => row.clone(),
        "training" if name == "step_skipped" => {
            if matches!(q.mode, "point" | "rows") {
                out["update"] = update(row).unwrap_or_else(|| json!({"unreadable": true}));
            }
            json!(facts.skipped)
        }
        "training" if key.kind == "scalar" => row.clone(),
        "training" if name == "boundary" => super::training::boundary(row, &mut out, &run.signing),
        "training" if name == "weight_dtypes" => {
            if !weight_dtypes(&row[name]) {
                out["status"] = json!("unreadable");
                return out;
            }
            row[name].clone()
        }
        "training" if name == "weights_unchanged" => {
            let mut v = row[name].clone();
            if v.as_array().is_none_or(|a| !a.iter().all(Value::is_string)) {
                out["status"] = json!("unreadable");
                return out;
            }
            let mut hidden = false;
            if let Some(counts) = row.get("weight_dtypes") {
                if weight_dtypes(counts) {
                    out["weight_dtypes"] = counts.clone();
                } else {
                    hidden = true;
                }
            }
            if let Some(low) = row.get("weights_unchanged_16bit") {
                if let Some(names) = checked_subset(&v, low) {
                    out["weights_unchanged_16bit"] = names;
                    display_property(&mut out["weights_unchanged_16bit"], &mut hidden);
                } else {
                    hidden = true;
                }
            }
            display_property(&mut v, &mut hidden);
            if hidden {
                out["projection_omitted"] = json!(true);
            }
            v
        }
        "training" if name == "step_skipped_part" => fields(&row[name], &mut out, |k, _| matches!(k, "skipped" | "of")),
        "training" if name == "frozen_check" => frozen(&row["frozen_weights"], &mut out),
        "training" => {
            let v = &row[name];
            fields(v, &mut out, |k, val| {
                matches!(
                    k,
                    "tokens"
                        | "examples"
                        | "samples"
                        | "batches"
                        | "count"
                        | "step"
                        | "duration"
                        | "bytes"
                        | "watched"
                        | "compared"
                        | "baselined"
                        | "every"
                        | "refused_count"
                        | "total"
                        | "loss_tokens"
                        | "batch_size"
                        | "sequence_length"
                        | "weight"
                        | "denominator"
                        | "world_size"
                        | "rank"
                ) && (val.is_number() || val.is_boolean())
            })
        }
        "backward" => {
            out["contributions"] = row["contributions"].clone();
            row["value"].clone()
        }
        "replica" if name != "replica" => row.clone(),
        "replica" => row["replica"]["params"][entity]["fp"].clone(),
        "probe" if matches!(name.as_str(), "head" | "attention") => {
            let summary = if name == "head" {
                &row["probe"]["head"]
            } else {
                &row["probe"]["attention"][entity]
            };
            let Some(value) = super::records::probe_summary(summary, name == "head") else {
                out["status"] = json!("unreadable");
                return out;
            };
            value
        }
        "probe" if name == "histogram" => {
            let h = row["probe"].get("histograms").unwrap_or(&row["probe_histograms"]);
            fields(&h[entity], &mut out, |k, v| {
                k == "counts" || matches!(k, "lo" | "hi" | "finite" | "nonfinite") && structured::number(v)
            })
        }
        "probe" if name == "map" && row["probe_maps"].get(entity).is_some() => {
            out["dtype"] = json!("float32");
            row["probe_maps"][entity].clone()
        }
        "probe" if key.entity.is_some() => row["probe"]["attention"][entity][name].clone(),
        "clipping" if name == "no_call" => row.clone(),
        "clipping" => {
            if let Some(skipped) = facts.skipped {
                out["step_skipped"] = json!(skipped);
            }
            let mut withheld = false;
            let mut invalid_factor = false;
            let call = fields(row, &mut out, |name, v| {
                let allowed = super::super::clip_field(name, v, key.comparison);
                withheld |= q.field == Some(name) && allowed == Some(false);
                invalid_factor |= allowed == Some(false)
                    && matches!(
                        name,
                        "norm" | "limit" | "norm_type" | "source_version" | "unscale" | "coefficient" | "dtype"
                    );
                allowed == Some(true)
            });
            if out["projection_omitted"] == true && matches!(q.mode, "point" | "rows") && q.field.is_none() {
                out["factor_inputs_invalid"] = json!(invalid_factor);
            }
            if withheld {
                out["status"] = json!("unsupported");
                return out;
            }
            if q.field == Some("changed") {
                if let Some(comparison) = key.comparison {
                    out["comparison"] = json!(comparison);
                }
            }
            if q.field == Some("norm") && call.get("dtype").is_some() {
                out["dtype"] = call["dtype"].clone();
            }
            call
        }
        "system" if name == "device_snapshot" => super::snapshot::snapshot(row, run, key.scope.unwrap()),
        "system" if key.version == Some(1) => {
            let activity = &row["system"]["nvml"]["activity"];
            let counters = &activity["counters"];
            if matches!(name.as_str(), "gpu_busy_pct" | "memory_activity_pct") {
                activity[name].clone()
            } else {
                if let Some(poll) = counters["poll_id"].as_u64() {
                    out["poll_id"] = json!(poll.to_string());
                }
                if let Some(field) = name.strip_prefix("throttle_ns.") {
                    if let Some(t) = counters["throttle_at_us"][field].as_u64() {
                        out["throttle_at_us"] = json!(t.to_string());
                    }
                    counters["throttle_ns"][field].clone()
                } else {
                    counters[name].clone()
                }
            }
        }
        "system" => {
            let v = &row["system"][&key.source][name];
            if v.as_array().is_some_and(|values| {
                !values.iter().all(|v| match name.as_str() {
                    "xid" => v.is_u64(),
                    "throttle" => v.as_str().is_some_and(throttle),
                    _ => false,
                })
            }) {
                out["status"] = json!("unsupported");
                return out;
            }
            v.clone()
        }
        _ => {
            out["status"] = json!("unsupported");
            return out;
        }
    };
    let mut hidden = false;
    if key.family == "measurement" {
        display_property(&mut value, &mut hidden);
        for field in ["metadata", "dtype"] {
            if let Some(v) = out.get_mut(field) {
                display_property(v, &mut hidden);
            }
        }
    }
    if hidden {
        out["projection_omitted"] = json!(true);
    }
    if value.as_object().is_some_and(|v| v.is_empty()) && out["projection_omitted"] == true {
        out["status"] = json!("unsupported");
        return out;
    }
    if let Some(field) = q.field {
        match value.get(field) {
            Some(n) if structured::number(n) || n.is_boolean() => {
                if key.family == "training" && name == "step_skipped_part" {
                    out["step_skipped_part"] = value.clone();
                }
                value = n.clone();
            }
            Some(_) => {
                out["status"] = json!("unsupported");
                return out;
            }
            None => {
                let reason = (key.family == "measurement")
                    .then(|| missing_reason(&value, field))
                    .flatten();
                if let Some(why) = reason {
                    out["reason"] = json!(why);
                    out["status"] = json!("unavailable");
                } else {
                    out["status"] = json!("no_sample");
                }
                return out;
            }
        }
    }
    if let Some(index) = q.index {
        let cell = if key.family == "probe" && name == "map" {
            value
                .as_array()
                .and_then(|a| a.iter().filter_map(Value::as_array).flatten().nth(index))
        } else {
            value.get(index)
        };
        if let Some(n) = cell {
            value = n.clone();
            if let Some(mask) = out.get_mut("mask") {
                *mask = mask[index].clone();
            }
        } else {
            out["status"] = json!("no_sample");
            return out;
        }
    }
    out["precision"] = out.get("dtype").cloned().unwrap_or_else(|| json!(precision(&value)));
    out["value"] = value;
    out["status"] = json!("available");
    out
}

fn update(row: &Value) -> Option<Value> {
    let fields = row.as_object()?;
    let mut out = json!({});
    if let Some(by) = fields.get("step_skipped_by") {
        if !matches!(by.as_str(), Some("caller" | "scaler" | "both" | "optimizer")) {
            return None;
        }
        out["step_skipped_by"] = by.clone();
    }
    if let Some(source) = fields.get("step_skipped_from") {
        if source != "optimizer" {
            return None;
        }
        out["step_skipped_from"] = source.clone();
    }
    if let Some(part) = fields.get("step_skipped_part") {
        let skipped = part["skipped"].as_i64()?;
        let of = part["of"].as_i64()?;
        if skipped <= 0 || skipped >= of {
            return None;
        }
        out["step_skipped_part"] = json!({"skipped":skipped, "of":of});
    }
    for name in ["step_skipped_not_read", "scaler_applied"] {
        if fields.contains_key(name) {
            out[name] = json!(true);
        }
    }
    Some(out)
}

// JSON decoders can flatten 1.0 to an integer. The structured reader already
// checks *_id fields. Validate the other optimizer indices before projection.
fn optimizer_indices(header: &Value) -> bool {
    [
        "observed_step",
        "group",
        "revision",
        "shard",
        "dtype",
        "count",
        "size",
        "optimizer",
        "state_step",
        "moment_dtype",
        "compared",
        "changed",
        "mb",
    ]
    .iter()
    .all(|key| header.get(*key).is_none_or(|v| v.as_i64().is_some_and(|n| n >= 0)))
}

fn weight_dtypes(value: &Value) -> bool {
    value.as_object().is_some_and(|m| {
        !m.is_empty()
            && m.iter().all(|(name, count)| {
                matches!(name.as_str(), "float16" | "bfloat16" | "float32" | "float64")
                    && count.as_i64().is_some_and(|n| n > 0)
            })
    })
}

fn checked_subset(unchanged: &Value, low: &Value) -> Option<Value> {
    let names = unchanged.as_array()?;
    let values = low.as_array()?;
    if names.len() > 4096 || values.len() > names.len() {
        return None;
    }
    let mut remaining = names
        .iter()
        .filter_map(Value::as_str)
        .collect::<std::collections::HashSet<_>>();
    for value in values {
        if !remaining.remove(value.as_str()?) {
            return None;
        }
    }
    Some(low.clone())
}

fn frozen(data: &Value, out: &mut Value) -> Value {
    let mut summary = fields(data, out, |key, v| {
        matches!(
            key,
            "watched"
                | "compared"
                | "baselined"
                | "every"
                | "samples"
                | "refused_count"
                | "positions"
                | "elements"
                | "changed"
        ) && v.is_u64()
    });
    if let Some(entries) = data["parameters"].as_object() {
        let mut parameters = serde_json::Map::new();
        for (name, entry) in entries.iter().take(8) {
            if super::super::label(name).is_none() {
                continue;
            }
            let shown = fields(entry, out, |key, v| match key {
                "since" | "positions_changed" | "positions_compared" | "first_position" => v.is_u64(),
                "norm_changed" => v.is_boolean(),
                "max_abs_diff" => v.as_f64().is_some_and(|n| n >= 0.),
                _ => false,
            });
            parameters.insert(name.clone(), shown);
        }
        summary["parameters"] = Value::Object(parameters);
    }
    summary
}

fn fields(value: &Value, out: &mut Value, mut accept: impl FnMut(&str, &Value) -> bool) -> Value {
    let mut kept = serde_json::Map::new();
    if let Some(fields) = value.as_object() {
        for (name, v) in fields {
            if accept(name, v) {
                kept.insert(name.clone(), v.clone());
            } else {
                out["projection_omitted"] = json!(true);
            }
        }
    }
    if kept.is_empty() {
        out["projection_omitted"] = json!(true);
    }
    Value::Object(kept)
}

pub(super) fn throttle(flag: &str) -> bool {
    if let Some(hex) = flag.strip_prefix("0x") {
        return u64::from_str_radix(hex, 16)
            .is_ok_and(|mask| mask != 0 && mask & 0x1ff == 0 && format!("{mask:#x}") == flag);
    }
    matches!(
        flag,
        "applications_clocks"
            | "sw_power_cap"
            | "hw_slowdown"
            | "sync_boost"
            | "sw_thermal"
            | "hw_thermal"
            | "hw_power_brake"
            | "display_clocks"
    )
}

/// Only reason strings checked by the structured reader can reach this branch.
fn missing_reason<'a>(value: &'a Value, field: &str) -> Option<&'a str> {
    let reason = match field {
        "cpu_percent" => "cpu_reason",
        "rss_bytes" => "rss_reason",
        "read_bytes_per_second" => "read_reason",
        "write_bytes_per_second" => "write_reason",
        "available_bytes" => "available_reason",
        "free_bytes" => "free_reason",
        "device_id" => "device_reason",
        _ => "reason",
    };
    value[reason].as_str().or_else(|| value["reason"].as_str())
}
