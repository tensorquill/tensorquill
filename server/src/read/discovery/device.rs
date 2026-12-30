//! A system sample describes an observation at the producer, which can precede attachment.
use super::{Key, Position, Scope, Time};
use serde_json::{json, Value};

pub(super) fn failure(v: &Value) -> &'static str {
    [
        "unavailable",
        "unsupported",
        "denied",
        "timeout",
        "driver_error",
        "stale",
        "pending",
        "inapplicable",
    ]
    .into_iter()
    .find(|reason| v == reason)
    .unwrap_or("unavailable")
}

pub(super) fn collect(system: &Value, scope: Scope, pos: Position, mut add: impl FnMut(Key, Position)) {
    if ["cuda", "nvml", "activity_version"]
        .iter()
        .any(|field| system.get(*field).is_some())
    {
        let mut key = Key::new(scope, "system", "device_snapshot");
        key.kind = "summary";
        key.version = Some(1);
        add(key, pos);
    }
    for source in ["cuda", "nvml"] {
        let data = &system[source];
        if data.is_null() {
            continue;
        }
        let key = |name: &str, units: &str| {
            let mut k = Key::new(scope, "system", name);
            k.source = source.into();
            k.kind = "sample";
            k.semantics =
                json!({"units":units,"cadence":"flush","population":match (source,name){("cuda","total")=>"device",("cuda",_)=>"process",_=>"shared"}})
                    .to_string();
            k
        };
        if let Some(reason) = data["unavailable"].as_str() {
            let reason = if reason.ends_with("not a CUDA device") {
                "inapplicable"
            } else {
                "unavailable"
            };
            add(key(source, "").refused(reason), pos);
        }
        let time = data["read_at"].as_f64().map(|v| Time::Seconds(v.to_bits()));
        let fields: &[(&str, &str)] = if source == "cuda" {
            &[
                ("allocated", "B"),
                ("reserved", "B"),
                ("peak_allocated", "B"),
                ("inactive_split_bytes", "B"),
                ("total", "B"),
                ("ooms", "count"),
                ("alloc_retries", "count"),
            ]
        } else {
            &[
                ("temperature_c", "C"),
                ("sm_clock_mhz", "MHz"),
                ("power_w", "W"),
                ("power_limit_w", "W"),
                ("ecc_uncorrected", "count"),
                ("ecc_corrected", "count"),
                ("throttle", "flags"),
                ("xid", "events"),
            ]
        };
        for &(name, units) in fields {
            let unavailable = data["metric_unavailable"]
                .get(name)
                .or_else(|| data["unavailable"].get(name));
            if let Some(why) = unavailable {
                add(key(name, units).refused(failure(why)), Position { time, ..pos });
            } else if let Some(v) = data.get(name) {
                let mut k = key(name, units);
                if !(v.is_number() || (matches!(name, "throttle" | "xid") && v.is_array())) {
                    k = k.refused("invalid")
                }
                add(k, Position { time, ..pos });
            }
        }
    }
    let Some(sample) = system["nvml"].get("activity") else {
        if system["activity_version"] == 1 && system["nvml"]["unavailable"].is_null() {
            add(Key::new(scope, "system", "activity").refused("pending"), pos);
        }
        return;
    };
    let mut key = Key::new(scope, "system", "activity");
    key.kind = "sample";
    key.source = "nvml".into();
    key.version = sample["version"].as_i64();
    if key.version != Some(1) || system.get("activity_version").is_some_and(|v| v != 1) {
        add(key.refused("unsupported_version"), pos);
        return;
    }
    if sample["scope"] != "shared"
        || sample["source"] != "nvml"
        || sample["clock"] != "unix_seconds"
        || !sample["observed_at"].is_number()
        || sample["sample_id"].as_u64().is_none()
    {
        add(key.refused("invalid"), pos);
        return;
    }
    key.entity = sample["device"]
        .as_str()
        .filter(|s| s.len() == 24 && s.bytes().all(|c| c.is_ascii_hexdigit()))
        .map(str::to_owned);
    let mut field = |data: &Value, name: &str, units: &str, value: Option<&Value>| {
        let mut k = key.clone();
        k.name = name.into();
        k.semantics = json!({"units":units,"population":"shared","clock":"unix_seconds",
            "cadence":"poll","lifetime":data["lifetime"].as_u64()})
        .to_string();
        let time = data["observed_at"].as_f64().map(|v| Time::Seconds(v.to_bits()));
        if let Some(why) = data["unavailable"].get(name) {
            k = k.refused(failure(why));
        } else if let Some(v) = value {
            if (units == "%" && !v.as_u64().is_some_and(|n| n <= 100))
                || v.as_u64().is_none()
                || time.is_none()
                || k.entity.is_none()
            {
                k = k.refused("invalid")
            }
        } else {
            return;
        }
        add(k, Position { time, ..pos });
    };
    for name in ["gpu_busy_pct", "memory_activity_pct"] {
        field(sample, name, "%", sample.get(name));
    }
    if let Some(c) = sample.get("counters") {
        if c["version"] != 1 {
            key.name = "counters".into();
            add(key.refused("unsupported_version"), pos);
            return;
        }
        field(c, "energy_mj", "mJ", c.get("energy_mj"));
        field(c, "memory_clock_mhz", "MHz", c.get("memory_clock_mhz"));
        for reason in [
            "sw_power_cap",
            "sync_boost",
            "sw_thermal",
            "hw_thermal",
            "hw_power_brake",
        ] {
            field(c, &format!("throttle_ns.{reason}"), "ns", c["throttle_ns"].get(reason));
        }
    }
}
