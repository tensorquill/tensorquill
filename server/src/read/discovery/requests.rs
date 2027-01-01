//! The stored manifest describes run setup. It has no attempt identity.
use super::{index::Register, Key};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;

#[derive(Deserialize)]
pub(super) struct Requests {
    run_id: Option<String>,
    schema_version: Option<i64>,
    #[serde(default)]
    capture: Value,
    #[serde(default)]
    readers: Value,
}

fn observed(key: &Key) -> Option<&'static str> {
    match (key.family, key.name.as_str()) {
        ("layer", _) => Some("layers"),
        ("parameter", "grad_norms") => Some("grads"),
        ("parameter", "weight_norms") => Some("weights"),
        ("parameter", "update_rms") => Some("updates"),
        ("training", "data_wait") => Some("data_wait"),
        ("system", _) => Some("system"),
        ("probe", _) => Some("probe"),
        ("replica", "replica") => Some("replica"),
        ("training", "frozen_check") => Some("frozen_check"),
        ("router", "token_entropy") => Some("token_entropy"),
        ("clipping", "calls") => Some("clip_details"),
        _ => None,
    }
}

impl Requests {
    pub(super) fn add(&self, run: &str, entries: &mut Register, complete: bool, charged: &mut usize) -> bool {
        let mut full = false;
        let capture = &self.capture;
        let mut items = Vec::new();
        let mut add = |name: &str, entity: Option<&str>, reason: Option<&'static str>, properties: Value| {
            let mut key = Key::new(super::Scope { rank: 0, attempt: 0 }, "request", name);
            key.scope = None;
            key.entity = entity.map(str::to_owned);
            key.kind = "request";
            key.source = "manifest".into();
            key.version = self.schema_version;
            key.semantics = properties.to_string();
            if let Some(why) = reason {
                key = key.refused(why)
            }
            let cost = key.cost();
            if full || *charged + cost > super::index::CACHE_BYTES {
                full = true;
                return false;
            }
            *charged += cost;
            items.push(key);
            true
        };
        if self.run_id.as_deref().is_some_and(|id| id != run) || self.schema_version.is_some_and(|v| v != 1) {
            add("capture", None, Some("unreadable"), json!({}));
        } else {
            let seen = entries
                .iter()
                .filter(|(k, v)| k.status == "available" && v.resolved.count > 0)
                .filter_map(|(k, _)| Some((observed(k)?, k.entity.as_deref())))
                .collect::<BTreeSet<_>>();
            let mut request = |name: &str, entity: Option<&str>, enabled: bool, cadence: Option<u64>| {
                let present = if entity.is_some() {
                    seen.contains(&(name, entity))
                } else {
                    seen.iter().any(|(n, _)| name == *n)
                };
                let reason = if !enabled {
                    Some("disabled")
                } else if present {
                    None
                } else if !complete {
                    Some("incomplete_scan")
                } else {
                    Some("pending")
                };
                add(
                    name,
                    entity,
                    reason,
                    json!({"requested":enabled,"observed_in_run":present,"cadence":cadence}),
                )
            };
            for name in [
                "system",
                "data_wait",
                "updates",
                "probe",
                "replica",
                "token_entropy",
                "frozen_check",
                "clip_details",
            ] {
                let enabled = capture[name].as_bool().or_else(|| {
                    (name == "probe")
                        .then(|| capture["probe_requested"].as_bool())
                        .flatten()
                });
                if let Some(enabled) = enabled {
                    let cadence = match name {
                        "probe" => "probe_every",
                        "replica" => "replica_every",
                        "system" => "every",
                        _ => "",
                    };
                    request(name, None, enabled, capture[cadence].as_u64());
                }
            }
            for name in ["grads", "weights"] {
                if let Some(n) = capture[name].as_u64() {
                    request(name, None, n != 0, Some(n));
                }
            }
            match &capture["layers"] {
                Value::Array(names) if !names.is_empty() => {
                    for name in names.iter().filter_map(Value::as_str) {
                        if !request("layers", Some(name), true, None) {
                            break;
                        }
                    }
                }
                Value::Array(_) => {
                    request("layers", None, false, None);
                }
                Value::String(_) => {
                    request("layers", None, true, None);
                }
                _ => (),
            }
            for family in [
                "gradient",
                "router",
                "dataset",
                "checkpoint",
                "attention",
                "update",
                "tensor",
            ] {
                if let Some(readers) = self.readers.get(family) {
                    let reason = match readers.as_array() {
                        Some(v) if v.is_empty() => Some("missing_reader"),
                        Some(v) if v.iter().all(Value::is_string) => None,
                        _ => Some("unreadable"),
                    };
                    let matched = capture["reader_matches"][family]
                        .as_array()
                        .is_some_and(|a| !a.is_empty());
                    let overridden = capture["reader_overrides"]
                        .as_array()
                        .is_some_and(|a| a.iter().any(|s| s == family));
                    add(
                        family,
                        None,
                        reason,
                        json!({"kind":"reader","matched":matched,"overridden":overridden}),
                    );
                }
            }
        }
        for mut key in items {
            if full && key.reason == Some("pending") {
                key = key.refused("incomplete_scan");
            }
            entries.entry(key.into()).or_default();
        }
        !full
    }
}
