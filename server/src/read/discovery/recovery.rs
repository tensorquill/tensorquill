//! Public checkpoint observations. Do not project paths, component keys, tensor names or arbitrary configuration.
use serde_json::{json, Value};

fn count(v: &Value) -> bool {
    v.as_i64().is_some_and(|n| n >= 0)
}

fn state(key: &str) -> bool {
    matches!(
        key,
        "declared" | "present" | "inspected" | "loaded" | "missing" | "refused" | "redacted" | "unavailable"
    )
}

pub(super) fn component(name: &str) -> Option<&'static str> {
    Some(match name {
        "model" | "trainable" | "scheduler" | "scaler" => {
            "name_id shape_id dtype_id shard_id algorithm_id fingerprint_id"
        }
        "optimizer" => "name_id shape_id dtype_id shard_id algorithm_id group_id fingerprint_id",
        "rng" => "stream_id algorithm_id fingerprint_id",
        "cursor" => "dataset_id sampler_id epoch partition_id unit_id next_position",
        "counter" => "name_id unit_id value",
        "rate" => "group_id value",
        "loss_scale" | "next_step" => "value",
        "settings" => "name_id algorithm_id fingerprint_id",
        _ => return None,
    })
}

pub(super) fn checkpoint_name(name: &str) -> bool {
    matches!(name, "save" | "load" | "receipt") || component(name).is_some()
}

fn valid_facts(name: &str, numbers: &str, v: &Value) -> bool {
    let Some(fields) = v.as_object() else { return false };
    if fields.is_empty() || fields.len() > 32 {
        return false;
    }
    if v["inferred"] == true {
        if !fields.contains_key("basis_id") || v["observed"] == true {
            return false;
        }
    } else if fields.contains_key("basis_id") {
        return false;
    }
    fields.iter().all(|(k, value)| match k.as_str() {
        "observed" | "before_use" | "inferred" => value.is_boolean(),
        key if state(key) => value.is_boolean(),
        "basis_id" | "source_id" | "boundary_id" => count(value),
        "value" if matches!(name, "rate" | "loss_scale") => value.as_f64().is_some_and(|n| n >= 0.0),
        key => numbers.split_ascii_whitespace().any(|n| n == key) && count(value),
    })
}

fn position(name: &str, v: &Value) -> bool {
    let Some(fields) = v.as_object() else { return false };
    if !count(&v["event_id"]) {
        return false;
    }
    if name == "receipt" {
        return fields.len() == 2 && v["success"].is_boolean();
    }
    let mut size = 4;
    if !count(&v["ordinal"]) || !count(&v["group"]) || !(v["before_first"] == true || count(&v["after_step"])) {
        return false;
    }
    if name == "load" {
        if !v["saved_before_first"].is_boolean() || !v["remapped"].is_boolean() {
            return false;
        }
        size += 2;
        if fields.contains_key("saved_after_step") {
            if v["saved_before_first"] == true || !count(&v["saved_after_step"]) {
                return false;
            }
            size += 1;
        }
        if fields.contains_key("parent_id") || v["remapped"] == true {
            if !count(&v["parent_id"])
                || !count(&v["parent_attempt"])
                || !v["parent_rank"].as_u64().is_some_and(|n| n <= i32::MAX as u64)
            {
                return false;
            }
            size += 3;
        }
    }
    fields.len() == size
}

/// Validate the identity and the reading separately, before projecting either one.
pub(super) fn continuity(name: &str, entry: &Value) -> bool {
    let Some(calls) = entry["value"].as_array() else {
        return false;
    };
    if entry.as_object().is_none_or(|m| m.len() != 5) {
        return false;
    }
    let Some(numbers) = component(name) else {
        return calls.len() == 1 && position(name, &calls[0]);
    };
    if calls.len() != 2 {
        return false;
    }
    let id = &calls[0];
    id.as_object().is_some_and(|m| m.len() == 3)
        && count(&id["event_id"])
        && count(&id["slot"])
        && id["post_load"].is_boolean()
        && valid_facts(name, numbers, &calls[1])
}

pub(super) fn public_calls(mut calls: Value) -> Value {
    if let Some(facts) = calls.get_mut(1).and_then(Value::as_object_mut) {
        if facts.get("redacted").and_then(Value::as_bool) == Some(true) {
            facts.retain(|k, _| state(k));
        }
    }
    calls
}

fn resume(position: &Value) -> Option<Value> {
    let source = position["source"].as_str()?;
    let agreed = match source {
        "start_step" => "next_step",
        "tensorquill" => "saved_next_step",
        "trainer" => "trainer_next_step",
        "checkpoint" => "checkpoint_next_step",
        _ => return None,
    };
    if !count(&position["next_step"]) || position["next_step"] != position[agreed] {
        return None;
    }
    let mut out = json!({"source":source});
    for (key, v) in position.as_object()? {
        match key.as_str() {
            "next_step" | "saved_next_step" | "trainer_next_step" | "checkpoint_next_step" if count(v) => {
                out[key] = v.clone()
            }
            "source" | "reason" if v.is_string() => (),
            _ => return None,
        }
    }
    Some(out)
}

fn numbers(v: &Value, keys: &str) -> Value {
    let mut out = json!({});
    for key in keys.split_ascii_whitespace() {
        let value = &v[key];
        if value.is_i64() || matches!(key, "step" | "scale" | "step_after") && value.is_f64() {
            out[key] = value.clone();
        }
    }
    out
}

fn optimizer(v: &Value) -> Value {
    numbers(v, "entries_before entries_after step_after")
}

fn coverage(v: &Value, tensors: bool) -> Value {
    let mut out = json!({});
    if tensors {
        out = numbers(v, "model trainable matched checkpoint");
        if matches!(
            v["refused"].as_str(),
            Some(
                "unreadable"
                    | "short_file"
                    | "header_too_large"
                    | "header_past_end"
                    | "not_utf8"
                    | "not_json"
                    | "not_an_object"
                    | "bad_entry"
                    | "bad_index"
                    | "shard_absent"
                    | "duplicate_tensor"
                    | "too_many_files"
                    | "too_many_header_bytes"
                    | "no_tensors"
            )
        ) {
            out["refused"] = v["refused"].clone();
        }
    }
    if matches!(v["state"].as_str(), Some("compared" | "unavailable")) {
        out["state"] = v["state"].clone();
        if matches!(
            v["why"].as_str(),
            Some(
                "remote"
                    | "missing"
                    | "unreadable"
                    | "layout"
                    | "folder"
                    | "error"
                    | "model_not_readable"
                    | "ambiguous"
                    | "weak_match"
                    | "not_identified"
                    | "names_differ"
            )
        ) {
            out["why"] = v["why"].clone();
        }
    }
    out
}

fn note(v: &Value, load: bool) -> Value {
    if !v.is_object() {
        return Value::Null;
    }
    let mut out = json!({});
    for key in ["after_step", "saved_after_step"] {
        if let Some(step) = v.get(key).filter(|_| load || key == "after_step") {
            out[key] = if step.is_null() || count(step) {
                step.clone()
            } else {
                json!("invalid")
            };
        }
    }
    if !load && v["after_load"].is_boolean() {
        out["after_load"] = v["after_load"].clone();
    }
    if v["folder"].is_string() {
        out["folder_recorded"] = json!(true);
    }
    if v["counters"].is_object() {
        out["counters"] = numbers(&v["counters"], "global_step step iteration steps global_steps epoch");
    }
    for (key, keys) in [
        ("model", "tensors"),
        ("optimizer", "step entries param_groups params"),
        ("scheduler", "last_epoch step_count"),
        ("scaler", "scale growth_tracker"),
        ("data", ""),
        ("rng", ""),
    ] {
        if v["components"][key].is_object() {
            out["components"][key] = numbers(&v["components"][key], keys);
        }
    }
    for key in ["contents", "tensors"] {
        if v[key].is_object() {
            out[key] = coverage(&v[key], key == "tensors");
        }
    }
    let saved = if load {
        &v["resume_config"]["checkpoint"]
    } else {
        &v["resume_config"]
    };
    if saved.is_object() {
        let mut mark = if load {
            numbers(saved, "after_step attempt rank world_size")
        } else {
            json!({})
        };
        if let Some(id) = saved["id"].as_str().filter(|id| super::setup::hex(id, 16, 16)) {
            mark["id"] = json!(id);
        }
        if load {
            out["resume_config"]["checkpoint"] = mark;
        } else {
            out["resume_config"] = mark;
        }
    }
    out
}

pub(super) fn project(name: &str, v: &Value, meta: &mut Value) -> Option<Value> {
    if name == "resume_position" {
        return resume(v);
    }
    let mut out = json!({});
    for key in ["load", "save", "optimizer"] {
        if let Some(value) = v.get(key) {
            out[key] = if key == "optimizer" {
                optimizer(value)
            } else {
                note(value, key == "load")
            };
            if !value.is_object() {
                meta["projection_omitted"] = json!(true);
            }
        }
    }
    for key in ["more_saves", "optimizers"] {
        if let Some(value) = v.get(key) {
            let Some(items) = value.as_array() else {
                meta["projection_omitted"] = json!(true);
                continue;
            };
            if items.len() > 256 || items.iter().any(|v| !v.is_object()) {
                meta["projection_omitted"] = json!(true);
            }
            out[key] = Value::Array(
                items
                    .iter()
                    .take(256)
                    .map(|v| {
                        if key == "more_saves" {
                            note(v, false)
                        } else {
                            optimizer(v)
                        }
                    })
                    .collect(),
            );
        }
    }
    (!out.as_object()?.is_empty()).then_some(out)
}
