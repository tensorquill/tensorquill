//! A drawer reads current and earlier origin facts from the same manifest as its history.
use serde_json::{json, Value};

const READERS: &str = "gradient router dataset checkpoint attention update tensor";
const SETTINGS: &[&str] = &[
    "torch.are_deterministic_algorithms_enabled()",
    "torch.is_deterministic_algorithms_warn_only_enabled()",
    "torch.backends.cudnn.deterministic",
    "torch.backends.cudnn.benchmark",
    "torch.backends.cuda.matmul.allow_tf32",
    "torch.utils.deterministic.fill_uninitialized_memory",
    "torch.backends.cuda.matmul.fp32_precision",
    "torch.backends.cudnn.allow_tf32",
];

fn label(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 160
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-.+ ".contains(&c))
        && super::super::safe(s)
}

fn version(value: &Value) -> bool {
    value
        .as_str()
        .is_some_and(|s| label(s) && s.as_bytes()[0].is_ascii_digit() && !s.contains(' '))
}

fn names(value: &Value) -> bool {
    value
        .as_array()
        .is_some_and(|a| a.len() <= 64 && a.iter().all(|v| v.as_str().is_some_and(label)))
}

fn fields(input: &Value, keys: &str) -> Value {
    let mut out = json!({});
    for k in keys.split_ascii_whitespace() {
        let Some(v) = input.get(k) else { continue };
        let text = v.as_str();
        let valid = match k {
            "read_at" => v == "init",
            "created_at" | "read_at_utc" => {
                text.is_some_and(|s| s.len() <= 40 && chrono::DateTime::parse_from_rfc3339(s).is_ok())
            }
            "sdk_version" | "python_version" | "torch_version" | "sdk" | "python" | "torch" => version(v),
            "run_id_source" => matches!(
                text,
                Some("explicit" | "env" | "mlflow" | "wandb" | "launcher" | "generated" | "logger" | "saved")
            ),
            "mode" => matches!(text, Some("full" | "routers")),
            "probe_status" => v == "awaiting_rank_agreement",
            "backend" => text.is_some_and(|s| super::alias(s, 62)),
            "layers" => text.is_some_and(label) || names(v),
            "reader_overrides" | "gradient" | "router" | "dataset" | "checkpoint" | "attention" | "update"
            | "tensor" => names(v),
            "commit" => text.is_some_and(|s| super::hex(s, 6, 64)),
            "remote" => matches!(
                text,
                Some("<redacted:credential>" | "<redacted:private_path>" | "<redacted:unparseable_uri>")
            ),
            "pinned_flush_requested" => v == "default" || v.is_boolean(),
            "probe" => v.is_boolean() || v.is_null(),
            "dirty"
            | "pinned_flush"
            | "pinned_flush_resolved"
            | "probe_requested"
            | "clip_details"
            | "updates"
            | "system"
            | "data_wait"
            | "auto_step"
            | "replica"
            | "token_entropy"
            | "frozen_check" => v.is_boolean(),
            "attempt" | "world_size" | "rank" | "local_rank" | "every" | "grads" | "weights" | "probe_every"
            | "replica_every" => v.is_u64(),
            "source" => matches!(
                text,
                Some(
                    "os.cpu_count()"
                        | "platform.machine()"
                        | "platform.system(), platform.release()"
                        | "torch.cuda.device_count()"
                        | "torch.cuda.get_device_properties(i).total_memory"
                        | "torch.version.hip"
                        | "torch.version.cuda"
                        | "torch.backends.mps.get_name()"
                        | "torch.mps.device_count()"
                        | "torch.mps.recommended_max_memory()"
                        | "platform.mac_ver()"
                )
            ),
            "not_read" => matches!(
                text,
                Some(
                    "the model is on cpu, and accelerators are read only for the device the model is on"
                        | "torch is not imported"
                        | "the model's device was not given"
                )
            ),
            _ => false,
        };
        if valid {
            out[k] = v.clone();
        } else if k == "not_read" {
            out[k] = json!("unavailable");
        } else if matches!(
            text,
            Some("<redacted:credential>" | "<redacted:private_path>" | "<redacted:unparseable_uri>")
        ) {
            out[k] = v.clone();
        }
    }
    out
}

pub(super) fn settings(group: &Value) -> Value {
    let mut out = fields(group, "read_at read_at_utc not_read");
    for &key in SETTINGS {
        let fact = &group["settings"][key];
        if !fact.is_object() {
            continue;
        }
        let mut entry = fields(fact, "not_read");
        let v = &fact["value"];
        if fact.get("cut_from_length").is_none()
            && (v.is_boolean()
                || key.ends_with("fp32_precision") && matches!(v.as_str(), Some("tf32" | "ieee" | "none")))
        {
            entry["value"] = v.clone();
        } else if fact.get("value").is_some() {
            entry["not_read"] = json!("unavailable");
        }
        out["settings"][key] = entry;
    }
    out
}

/// PyTorch DeviceIndex is signed 8-bit. Keep only the writer's decimal spelling.
fn accelerator_source(source: &str) -> bool {
    source
        .strip_prefix("torch.cuda.get_device_properties(")
        .and_then(|s| s.strip_suffix(").name"))
        .is_some_and(|s| s.len() <= 3 && s.parse::<i8>().is_ok_and(|n| n >= 0 && n.to_string() == s))
}

fn hardware(input: &Value) -> Value {
    let mut out = fields(input, "read_at not_read");
    for k in [
        "cpu_count",
        "platform",
        "machine",
        "accelerator",
        "device_count",
        "device_type",
        "runtime_version",
        "memory_per_device_bytes",
    ] {
        let Some(fact) = input.get(k).filter(|v| v.is_object()) else {
            continue;
        };
        let mut entry = fields(fact, "source not_read");
        if k == "accelerator" && fact["source"].as_str().is_some_and(accelerator_source) {
            entry["source"] = fact["source"].clone();
        }
        let value = &fact["value"];
        let valid = match k {
            "memory_per_device_bytes" => {
                if let Some(n) = fact["devices_left_out"]
                    .as_u64()
                    .filter(|n| (1..=9_007_199_254_740_991).contains(n))
                {
                    entry["devices_left_out"] = json!(n);
                }
                (fact.get("devices_left_out").is_none() || entry.get("devices_left_out").is_some())
                    && value
                        .as_array()
                        .is_some_and(|a| a.len() <= 64 && a.iter().all(Value::is_u64))
            }
            "cpu_count" | "device_count" => value.is_u64(),
            _ => value.as_str().is_some_and(label),
        };
        if valid && fact.get("cut_from_length").is_none() {
            entry["value"] = value.clone();
        } else if fact.get("value").is_some() {
            entry["value"] = json!("<redacted:withheld>");
        }
        out[k] = entry;
    }
    out
}

fn attempt(raw: &Value) -> Value {
    let mut out = fields(
        raw,
        "attempt created_at sdk_version python_version torch_version world_size pinned_flush",
    );
    if raw["hardware"].is_object() {
        out["hardware"] = hardware(&raw["hardware"]);
    }
    out
}

pub(super) fn project(v: &Value) -> Value {
    let mut out = attempt(v);
    for (k,keys) in [
        ("readers",READERS),
        ("git","commit dirty remote"),
        ("distributed","rank world_size backend local_rank"),
        ("versions","sdk_version python_version torch_version sdk python torch"),
        ("capture","mode every layers grads weights updates system data_wait auto_step probe probe_every replica replica_every token_entropy frozen_check pinned_flush_requested pinned_flush_resolved clip_details probe_requested probe_status reader_overrides"),
    ]{
        if v[k].is_object(){out[k]=fields(&v[k],keys);}
    }
    if v["capture"]["reader_matches"].is_object() {
        out["capture"]["reader_matches"] = fields(&v["capture"]["reader_matches"], READERS);
    }
    if let Some(source) = fields(v, "run_id_source").get("run_id_source") {
        out["run_id_source"] = source.clone();
    }
    let mut left = v["earlier_attempts_left_out"].as_u64().unwrap_or_default();
    if let Some(a) = v["earlier_attempts"].as_array() {
        let earlier: Vec<_> = a
            .iter()
            .skip(a.len().saturating_sub(8))
            .filter(|e| e.is_object())
            .map(attempt)
            .collect();
        left = left.saturating_add((a.len() - earlier.len()) as u64);
        out["earlier_attempts"] = Value::Array(earlier);
    }
    if left != 0 {
        out["earlier_attempts_left_out"] = json!(left);
    }
    out
}
