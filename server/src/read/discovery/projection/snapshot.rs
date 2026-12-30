//! A flush can carry several independently dated observations.
use super::super::{device::failure, Run, Scope};
use serde_json::{json, Value};

fn refused(row: &Value, name: &str) -> Option<&'static str> {
    row["metric_unavailable"]
        .get(name)
        .or_else(|| row["unavailable"].get(name))
        .map(failure)
}

fn fields(row: &Value, names: &str) -> Value {
    let mut value = json!({});
    if !row.is_object() {
        return json!({"status":"invalid"});
    }
    if let Some(reason) = row.get("unavailable").filter(|v| !v.is_object()) {
        let status = if reason.as_str().is_some_and(|s| s.ends_with("not a CUDA device")) {
            "inapplicable"
        } else {
            failure(reason)
        };
        value["status"] = json!(status);
    }
    for name in names.split_ascii_whitespace() {
        if let Some(reason) = refused(row, name) {
            value["unavailable"][name] = json!(reason);
        } else if let Some(v) = row.get(name) {
            let valid = match name {
                "temperature_c" | "read_at" | "power_w" | "power_limit_w" | "observed_at" => v.is_number(),
                "throttle" => v.as_array().is_some_and(|a| {
                    a.len() <= 64 && a.iter().all(|v| v.as_str().is_some_and(super::extract::throttle))
                }),
                "xid" => v
                    .as_array()
                    .is_some_and(|a| a.len() <= 64 && a.iter().all(Value::is_u64)),
                "gpu_busy_pct" | "memory_activity_pct" => v.as_u64().is_some_and(|n| n <= 100),
                _ => v.is_u64(),
            };
            if valid {
                value[name] = v.clone();
            } else {
                value["unavailable"][name] = json!("invalid");
            }
        }
    }
    value
}

fn counters(row: &Value) -> Value {
    if row["version"] != 1 {
        return json!({"status":"unsupported_version"});
    }
    let mut value = fields(row, "poll_id lifetime observed_at energy_mj memory_clock_mhz");
    if value.get("status").is_none() {
        for name in [
            "sw_power_cap",
            "sync_boost",
            "sw_thermal",
            "hw_thermal",
            "hw_power_brake",
        ] {
            let field = format!("throttle_ns.{name}");
            if let Some(reason) = refused(row, "throttle_ns").or_else(|| refused(row, &field)) {
                value["unavailable"][field] = json!(reason);
            } else {
                for key in ["throttle_ns", "throttle_at_us"] {
                    if let Some(total) = row[key][name].as_u64() {
                        value[key][name] = json!(total);
                    }
                }
            }
        }
    }
    value
}

fn activity(row: &Value, run: &Run, scope: Scope) -> Value {
    if row["version"] != 1 {
        return json!({"status":"unsupported_version"});
    }
    if row["source"] != "nvml" || row["scope"] != "shared" || row["clock"] != "unix_seconds" {
        return json!({"status":"invalid"});
    }
    let mut value = fields(row, "observed_at gpu_busy_pct memory_activity_pct");
    if let Some(reason) = refused(row, "coordination") {
        value["unavailable"]["coordination"] = json!(reason);
    }
    if let Some(device) = row["device"]
        .as_str()
        .filter(|s| s.len() == 24 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
    {
        value["device"] = json!(device);
    }
    if let Some(order) = row["sample_id"].as_i64().and_then(|id| run.sample_order(scope, id)) {
        value["order"] = json!(order.to_string());
    }
    if let Some(c) = row.get("counters") {
        value["counters"] = counters(c);
    }
    value
}

pub(super) fn snapshot(row: &Value, run: &Run, scope: Scope) -> Value {
    let system = &row["system"];
    let mut value = json!({});
    if row["ts"].is_number() {
        value["step_ts"] = row["ts"].clone();
    }
    if let Some(cuda) = system.get("cuda") {
        let mut data = fields(
            cuda,
            "device allocated reserved peak_allocated total alloc_retries ooms inactive_split_bytes",
        );
        if matches!(cuda["allocator_backend"].as_str(), Some("native" | "cudaMallocAsync")) {
            data["backend"] = cuda["allocator_backend"].clone();
        }
        value["cuda"] = data;
    }
    if let Some(nvml) = system.get("nvml") {
        let data = fields(
            nvml,
            "read_at temperature_c sm_clock_mhz power_w power_limit_w ecc_corrected ecc_uncorrected throttle xid",
        );
        if data != json!({}) {
            value["nvml"] = data;
        }
    }
    if system.get("activity_version").is_some_and(|v| v != 1) {
        value["activity"] = json!({"status":"unsupported_version"});
    } else if let Some(sample) = system["nvml"].get("activity") {
        value["activity"] = activity(sample, run, scope);
    } else if system["activity_version"] == 1 && value["nvml"]["status"].is_null() {
        value["activity"] = json!({"status":"no_sample"});
    }
    value
}
