//! Only the typed, public fields of a diagnostic may leave the store.
//! The SDK owns all pass pairing, slice interpretation and save matching.

use super::label;
use serde_json::Value;

fn includes(v: &Value, names: &[&str]) -> bool {
    names.iter().all(|name| v.get(name).is_some())
}

fn fields(v: &Value, check: impl Fn(&str, &Value) -> bool) -> bool {
    v.as_object().is_some_and(|o| o.iter().all(|(k, v)| check(k, v)))
}

fn list(v: &Value, max: usize, check: impl Fn(&Value) -> bool) -> bool {
    v.as_array().is_some_and(|vs| vs.len() <= max && vs.iter().all(check))
}

fn public(v: &Value) -> bool {
    v.as_str().and_then(label).is_some()
}

fn positive(v: &Value, max: u64) -> bool {
    v.as_u64().is_some_and(|n| n > 0 && n <= max)
}

fn count(v: &Value) -> bool {
    v.as_u64().is_some_and(|n| n < 1 << 53)
}

fn call(v: &Value, routing: bool) -> bool {
    if !includes(v, &["forward", "ordinal"]) {
        return false;
    }
    let measured = if routing {
        includes(v, &["counts", "tokens", "point", "form"])
    } else {
        includes(v, &["mean", "std", "amax", "zero_fraction", "l2", "elements"])
    };
    let expected = if measured {
        if routing {
            6
        } else {
            8
        }
    } else {
        3
    };
    if measured == v.get("reason").is_some()
        || v.as_object()
            .is_none_or(|o| o.len() != expected + usize::from(v.get("invocation").is_some()))
        || v.get("invocation").is_some_and(|x| !positive(x, 8))
        || routing && v["form"] == "scores" && v["point"] == "dispatched"
        || measured
            && !routing
            && (!positive(&v["elements"], i64::MAX as u64)
                || v["zero_fraction"].as_f64().is_none_or(|x| !(0.0..=1.0).contains(&x))
                || ["amax", "std", "l2"]
                    .iter()
                    .any(|key| v[key].as_f64().is_none_or(|n| n < 0.0)))
    {
        return false;
    }
    fields(v, |k, x| match k {
        "forward" | "ordinal" | "invocation" | "elements" => x.is_u64(),
        "mean" | "std" | "amax" | "zero_fraction" | "l2" => x
            .as_f64()
            .is_some_and(|n| n.abs() <= 3.403e38 && (k != "l2" || n == 0.0 || n >= 1e-45)),
        "counts" => list(x, 256, Value::is_u64),
        "tokens" => x.is_null() || x.is_u64(),
        "point" => matches!(x.as_str(), Some("requested" | "dispatched" | "unknown")),
        "form" => matches!(x.as_str(), Some("scores" | "indices" | "map" | "counts")),
        "reason" => matches!(x.as_str(), Some("bypassed" | "unreadable")),
        _ => false,
    })
}

fn target(v: &Value, forwards: &Value) -> bool {
    let routing = v["kind"] == "routing";
    if !includes(v, &["kind", "calls", "name"]) || routing && !includes(v, &["experts", "top_k"]) {
        return false;
    }
    let Some(lengths) = forwards.as_array() else {
        return false;
    };
    let experts = v["experts"].as_u64().unwrap_or_default();
    if routing && (!positive(&v["experts"], 256) || !positive(&v["top_k"], experts))
        || !routing && (v.get("experts").is_some() || v.get("top_k").is_some())
    {
        return false;
    }
    let mut previous = (0, 0);
    let mut invocation = None;
    let Some(calls) = v["calls"].as_array() else {
        return false;
    };
    for c in calls {
        let f = c["forward"].as_u64().unwrap_or_default();
        let p = c["ordinal"].as_u64().unwrap_or_default();
        let current = c["invocation"].as_u64();
        if !positive(&c["forward"], lengths.len() as u64)
            || !positive(&c["ordinal"], lengths[f as usize - 1].as_u64().unwrap_or_default())
            || (f, p) < previous
            || (f, p) == previous && (invocation.is_none() || current != invocation.map(|n| n + 1))
            || (f, p) != previous && (invocation == Some(1) || current.unwrap_or(1) != 1)
            || routing
                && c.get("reason").is_none()
                && c["counts"].as_array().is_none_or(|xs| xs.len() as u64 != experts)
            || !call(c, routing)
        {
            return false;
        }
        previous = (f, p);
        invocation = current;
    }
    invocation != Some(1)
        && fields(v, |k, x| match k {
            "name" => public(x),
            "kind" => matches!(x.as_str(), Some("activation" | "routing")),
            "experts" | "top_k" => x.is_u64(),
            "calls" => calls.len() <= 4096,
            _ => false,
        })
}

fn parameter(v: &Value) -> bool {
    if v.get("reason").is_some() {
        return v.as_object().is_some_and(|o| o.len() == 1)
            && matches!(v["reason"].as_str(), Some("unsupported" | "unreadable"));
    }
    if !includes(
        v,
        &[
            "source",
            "layout",
            "n_experts",
            "elements",
            "expert_ids",
            "missing",
            "grad_l2",
            "weight_l2",
            "update_rms",
        ],
    ) {
        return false;
    }
    let Some(ids) = v["expert_ids"].as_array() else {
        return false;
    };
    let total = v["n_experts"].as_u64().unwrap_or_default();
    let mut seen = std::collections::HashSet::new();
    if ids.is_empty()
        || ids.len() > 1024
        || total > i32::MAX as u64
        || !positive(&v["elements"], 1 << 24)
        || !ids.iter().enumerate().all(|(i, id)| {
            id.as_u64().is_some_and(|n| {
                n < total && seen.insert(n) && (v["source"] == "explicit" || n == i as u64 && ids.len() as u64 == total)
            })
        })
        || v["source"] == "inkling2" && v["layout"] != "stacked"
        || v["source"] == "peft" && !matches!(v["layout"].as_str(), Some("lora_a" | "lora_b"))
    {
        return false;
    }
    for metric in ["grad_l2", "weight_l2", "update_rms"] {
        let Some(values) = v[metric].as_array() else {
            return false;
        };
        let missing = values.iter().filter(|x| x.is_null()).count();
        let reason = v["missing"].get(metric);
        if values.len() != ids.len()
            || (missing > 0) != reason.is_some()
            || values
                .iter()
                .any(|n| !n.is_null() && n.as_f64().is_none_or(|x| x < 0.0))
            || missing > 0 && (missing < ids.len() || metric == "weight_l2") && v["missing"][metric] != "nonfinite"
            || metric == "grad_l2" && v["missing"][metric] == "skipped"
            || metric == "update_rms"
                && matches!(v["missing"][metric].as_str(), Some("unsupported" | "missing_gradient"))
        {
            return false;
        }
    }
    fields(v, |k, x| match k {
        "source" => matches!(x.as_str(), Some("inkling2" | "peft" | "explicit")),
        "layout" => matches!(x.as_str(), Some("stacked" | "lora_a" | "lora_b" | "lora_b_grouped")),
        "n_experts" | "elements" => x.is_u64(),
        "expert_ids" => list(x, 1024, Value::is_u64),
        "grad_l2" | "weight_l2" | "update_rms" => list(x, 1024, |n| n.is_null() || n.is_number()),
        "missing" => fields(x, |key, reason| {
            matches!(key, "grad_l2" | "weight_l2" | "update_rms")
                && matches!(
                    reason.as_str(),
                    Some(
                        "frozen"
                            | "missing_gradient"
                            | "optimizer_not_observed"
                            | "skipped"
                            | "nonfinite"
                            | "unsupported"
                    )
                )
        }),
        _ => false,
    })
}

fn coverage(v: &Value) -> bool {
    if !v["value"].is_null() && (v["count"] == 0 || v["status"] == "unscored")
        || matches!((v["count"].as_u64(),v["reported"].as_u64()),(Some(n),Some(total)) if n>total)
    {
        return false;
    }
    if v["status"] != "complete" {
        return true;
    }
    let mut executions = v["planned"].as_u64().unwrap_or_default();
    if executions == 0 || v["count"] != executions || v["value"].is_null() {
        return false;
    }
    let sourced = !v["source_status"].is_null();
    if let (Some("inspect_ai"), Some(reported)) = (v["source"].as_str(), v["reported"].as_u64()) {
        if !sourced
            || reported <= executions
            || !reported.is_multiple_of(executions)
            || v["reduction"].is_null()
            || v["configuration"].is_null()
        {
            return false;
        }
        executions = reported;
    }
    (!sourced || v["source_status"] == "success")
        && (v["completed"] == executions || !sourced && v["completed"].is_null())
        && (v["unscored"] == 0 || !sourced && v["unscored"].is_null())
        && (v["logged"].is_null() || v["logged"] == executions)
}

fn score(v: &Value) -> bool {
    if !exact(
        v,
        &[
            "completed",
            "configuration",
            "count",
            "dataset",
            "direction",
            "domain",
            "evaluator",
            "filter",
            "key",
            "logged",
            "observation",
            "origin",
            "planned",
            "population",
            "reduction",
            "reported",
            "revision",
            "samples",
            "scorer",
            "settings",
            "source",
            "source_status",
            "split",
            "status",
            "task",
            "unit",
            "unscored",
            "value",
        ],
    ) || !coverage(v)
        || !["task", "key", "observation"].iter().all(|k| v[*k].is_string())
    {
        return false;
    }
    fields(v, |k, x| match k {
        "domain" => public(x),
        "source" => matches!(x.as_str(), Some("plain" | "lm_eval" | "inspect_ai")),
        "status" => matches!(
            x.as_str(),
            Some("complete" | "partial" | "failed" | "unscored" | "unknown")
        ),
        "source_status" => x.is_null() || matches!(x.as_str(), Some("success" | "error" | "cancelled" | "started")),
        "unit" => {
            x.is_null()
                || matches!(
                    x.as_str(),
                    Some("nats" | "points" | "fraction" | "percent" | "seconds" | "count")
                )
        }
        "direction" => x.is_null() || matches!(x.as_str(), Some("higher" | "lower")),
        "value" => x.is_null() || x.is_number(),
        "count" | "planned" | "completed" | "reported" | "unscored" | "logged" => x.is_null() || count(x),
        "task" | "dataset" | "revision" | "split" | "population" | "scorer" | "filter" | "key" | "reduction"
        | "evaluator" | "settings" | "observation" | "configuration" | "samples" | "origin" => {
            x.is_null()
                || x.as_str().is_some_and(|s| {
                    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                })
        }
        _ => false,
    })
}

fn exact(v: &Value, keys: &[&str]) -> bool {
    v.as_object().is_some_and(|o| o.len() == keys.len()) && includes(v, keys)
}

fn valid_mode(mode: &Value) -> bool {
    let (Some(n), Some(bad)) = (mode["eligible"].as_u64(), mode["unexpected"].as_u64()) else {
        return false;
    };
    (1..=32).contains(&n)
        && bad <= n
        && if bad == 0 {
            mode["first"].is_null()
        } else {
            mode["first"].as_u64().is_some_and(|k| k <= n - bad)
        }
}

fn integrity_indices(v: &Value) -> bool {
    let mode = &v["mode"];
    let gaps = &v["not_checked"];
    if mode.is_null() && gaps.get("mode").is_none() || !mode.is_null() && !valid_mode(mode) {
        return false;
    }
    for key in ["sequence", "padding", "adam", "schedule"] {
        let Some(rows) = v[key].as_array() else { return false };
        let forward = matches!(key, "sequence" | "padding");
        let max = if forward && !mode.is_null() {
            mode["eligible"].as_u64().unwrap_or_default()
        } else {
            32
        };
        let gap = gaps.get(key);
        if rows.len() > 32
            || rows.is_empty() && gap.is_none()
            || !rows.is_empty()
                && (matches!(gaps[key].as_str(), Some("skipped" | "unknown_outcome"))
                    || key == "schedule" && gap.is_some())
            || forward && !mode.is_null() && gap.is_none() && rows.len() as u64 != max
        {
            return false;
        }
        let mut next = 0;
        for row in rows {
            let Some(i) = row[if forward { "microbatch" } else { "group" }].as_u64() else {
                return false;
            };
            if i >= max || i < next || !forward && gap.is_none() && i != next {
                return false;
            }
            next = i + 1;
            if key == "schedule"
                && (row["advances"] != rows[0]["advances"] || row["atol"].as_f64() != rows[0]["atol"].as_f64())
            {
                return false;
            }
        }
    }
    true
}

fn nonnegative(v: &Value) -> bool {
    v.as_f64().is_some_and(|n| n >= 0.0) && (v.is_f64() || count(v))
}

// Cross-check recorded coefficients in their stated arithmetic. The SDK
// supplies both coefficients and the origin of the independently formed addend.
fn valid_adam(row: &Value) -> bool {
    let precision = row["arithmetic"].as_str();
    let rounded = |x: f64| match precision {
        Some("fp64") => x,
        Some("bf16") => {
            let bits = (x as f32).to_bits();
            f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000) as f64
        }
        _ => x as f32 as f64,
    };
    let Some(configured) = row["configured"].as_f64().filter(|v| (0.0..1.0).contains(v)) else {
        return false;
    };
    let effective = rounded(configured);
    let base = if row["complement_from"] == "effective" {
        effective
    } else {
        configured
    };
    (row["source"] != "optimizer" || precision != Some("bf16") && row["complement_from"] == "configured")
        && row["effective"].as_f64() == Some(effective)
        && row["complement"].as_f64() == Some(rounded(1.0 - base))
        && row["rounded"].as_bool() == Some(effective == 1.0)
}

fn valid_sequence(item: &Value) -> bool {
    let (Some(over), Some(n), Some(maximum), Some(limit)) = (
        item["over"].as_u64(),
        item["count"].as_u64(),
        item["maximum"].as_u64(),
        item["limit"].as_u64(),
    ) else {
        return false;
    };
    limit > 0 && (1..=4096).contains(&n) && over <= n && (over > 0) == (maximum > limit)
}

fn integrity(v: &Value) -> bool {
    let checks = ["sequence", "padding", "mode", "schedule", "adam"];
    includes(v, &checks)
        && integrity_indices(v)
        && v.get("not_checked").is_some()
        && fields(v, |name, data| match name {
            "sequence" => list(data, 32, |item| {
                valid_sequence(item)
                    && exact(
                        item,
                        &["microbatch", "unit", "stage", "count", "limit", "maximum", "over"],
                    )
                    && fields(item, |key, x| match key {
                        "unit" => matches!(x.as_str(), Some("packed_row" | "document" | "prompt")),
                        "stage" => matches!(
                            x.as_str(),
                            Some("before_truncation" | "after_truncation" | "model_input")
                        ),
                        _ => count(x),
                    })
            }),
            "padding" => list(data, 32, |item| {
                matches!((item["visible"].as_u64(),item["padded"].as_u64()),(Some(a),Some(b)) if a<=b && b<=65536)
                    && exact(item, &["microbatch", "convention", "padded", "visible"])
                    && fields(item, |key, x| match key {
                        "convention" => matches!(x.as_str(), Some("additive" | "binary")),
                        _ => count(x),
                    })
            }),
            "mode" => {
                data.is_null()
                    || exact(data, &["eligible", "unexpected", "first"])
                        && fields(data, |key, x| x.is_u64() || key == "first" && x.is_null())
            }
            "schedule" => list(data, 32, |item| {
                let (Some(rate), Some(target), Some(atol)) = (
                    item["observed"].as_f64(),
                    item["expected"].as_f64(),
                    item["atol"].as_f64(),
                ) else {
                    return false;
                };
                item["mismatch"].as_bool() == Some((rate - target).abs() > atol)
                    && exact(item, &["group", "advances", "observed", "expected", "atol", "mismatch"])
                    && fields(item, |key, x| match key {
                        "group" | "advances" => count(x),
                        "mismatch" => x.is_boolean(),
                        _ => nonnegative(x),
                    })
            }),
            "adam" => list(data, 32, |item| {
                valid_adam(item)
                    && exact(
                        item,
                        &[
                            "group",
                            "configured",
                            "effective",
                            "source",
                            "arithmetic",
                            "complement",
                            "complement_from",
                            "rounded",
                        ],
                    )
                    && fields(item, |key, x| match key {
                        "group" => x.is_u64(),
                        "source" => matches!(x.as_str(), Some("declared" | "optimizer")),
                        "arithmetic" => matches!(x.as_str(), Some("bf16" | "fp32" | "fp64")),
                        "complement_from" => matches!(x.as_str(), Some("effective" | "configured")),
                        "rounded" => x.is_boolean(),
                        _ => nonnegative(x),
                    })
            }),
            "not_checked" => fields(data, |key, reason| {
                checks.contains(&key)
                    && matches!(
                        reason.as_str(),
                        Some(
                            "missing"
                                | "incompatible"
                                | "unsupported"
                                | "capture_limit"
                                | "skipped"
                                | "unknown_outcome"
                                | "invalid"
                                | "conflict"
                        )
                    )
            }),
            _ => false,
        })
}

fn numerical_context(v: &Value) -> bool {
    (exact(v, &["v", "loss_window", "output_weights", "dtypes", "weights"])
        || exact(
            v,
            &[
                "v",
                "loss_window",
                "output_weights",
                "dtypes",
                "weights",
                "pre_complete",
                "post_complete",
            ],
        ) && v["pre_complete"].is_boolean()
            && v["post_complete"].is_boolean())
        && v["v"] == 1
        && matches!(v["loss_window"].as_u64(), Some(3..=128))
        && list(&v["output_weights"], 32, public)
        && v["dtypes"].as_object().is_some_and(|o| o.len() <= 128)
        && fields(&v["dtypes"], |k, x| {
            label(k).is_some() && matches!(x.as_str(), Some("float16" | "bfloat16" | "float32"))
        })
        && (v["weights"].is_null()
            || exact(&v["weights"], &["unchanged", "comparable", "excluded", "unreadable"])
                && fields(&v["weights"], |_, n| count(n))
                && v["weights"]["unchanged"].as_u64() <= v["weights"]["comparable"].as_u64())
}

fn pass_ownership(v: &Value) -> bool {
    let Some(targets) = v["targets"].as_array() else {
        return false;
    };
    if targets.len() > 32 || targets.is_empty() {
        return false;
    }
    let mut seen = std::collections::HashSet::new();
    for target in targets {
        let Some(name) = target["name"].as_str() else {
            return false;
        };
        if !seen.insert((name, target["kind"].as_str())) {
            return false;
        }
        let Some(calls) = target["calls"].as_array() else {
            return false;
        };
        if calls.iter().any(|c| {
            c["reason"] == "bypassed" && v["bypasses"].get(name).is_none()
                || c.get("invocation").is_some() && (c["reason"] == "bypassed" || name == v["block"])
        }) {
            return false;
        }
    }
    fields(&v["bypasses"], |key, proof| {
        key != v["block"] && key != proof && targets.iter().any(|t| t["name"] == key)
    })
}

fn expert_ownership(value: &Value, row: &Value) -> bool {
    let Some(params) = value["parameters"].as_object() else {
        return false;
    };
    if params.len() > 32 || !positive(&value["omitted"], i32::MAX as u64) && value["omitted"] != 0 {
        return false;
    }
    if params.is_empty() && value["omitted"] == 0 {
        return value["reason"] == "unsupported";
    }
    if value.get("reason").is_some() || row.get("step_skipped").is_some_and(|v| !v.is_boolean()) {
        return false;
    }
    let gap = if row.get("step_skipped_part").is_some() || row.get("step_skipped_not_read").is_some() {
        Some("optimizer_not_observed")
    } else if row["step_skipped"] == true {
        Some("skipped")
    } else {
        None
    };
    let mut total = 0;
    let mut elements = 0;
    for param in params.values() {
        if !parameter(param) {
            return false;
        }
        if param.get("reason").is_some() {
            continue;
        }
        let missing = &param["missing"];
        let update = missing["update_rms"].as_str();
        if let Some(gap) = gap {
            if update != Some(gap) {
                return false;
            }
        } else if update == Some("skipped") || (update == Some("frozen")) != (missing["grad_l2"] == "frozen") {
            return false;
        }
        let count = param["expert_ids"].as_array().map_or(0, Vec::len);
        total += count;
        elements += count as u64 * param["elements"].as_u64().unwrap_or_default();
    }
    total <= 1024 && elements <= 1 << 24
}

pub(super) fn readable(name: &str, value: &Value, row: &Value) -> bool {
    match name {
        "integrity" => integrity(value),
        "numerical_context" => numerical_context(value),
        "passes" => {
            (value == &serde_json::json!({"not_checked":["capture_limit"]})
                || pass_ownership(value)
                    && includes(
                        value,
                        &[
                            "block",
                            "expected",
                            "forwards",
                            "same_population",
                            "bypasses",
                            "targets",
                            "not_checked",
                        ],
                    ))
                && fields(value, |k, v| match k {
                    "block" => public(v),
                    "bypasses" => fields(v, |target, witness| label(target).is_some() && public(witness)),
                    "expected" => v.is_null() || v.as_u64().is_some_and(|n| n <= 8),
                    "same_population" => v.is_boolean(),
                    "forwards" => list(v, 64, |x| x.as_u64().is_some_and(|n| n <= 8)),
                    "targets" => {
                        v.as_array().is_some_and(|rows| !rows.is_empty())
                            && list(v, 32, |t| target(t, &value["forwards"]))
                    }
                    "not_checked" => list(v, 2, |x| {
                        matches!(x.as_str(), Some("capture_limit" | "ambiguous_boundary"))
                    }),
                    _ => false,
                })
        }
        "expert_parameters" => {
            includes(value, &["v", "scope", "parameters", "omitted"])
                && expert_ownership(value, row)
                && fields(value, |k, v| match k {
                    "v" => v == 1,
                    "scope" => v == "rank",
                    "omitted" => v.is_u64(),
                    "reason" => v == "unsupported",
                    "parameters" => {
                        v.as_object().is_some_and(|o| o.len() <= 32) && fields(v, |name, _| label(name).is_some())
                    }
                    _ => false,
                })
        }
        "evaluation" => {
            includes(value, &["version", "score", "checkpoint", "baseline"])
                && fields(value, |k, v| match k {
                    "version" => v == 1,
                    "score" => score(v),
                    "checkpoint" | "baseline" => {
                        v.is_null()
                            || includes(v, &["rank", "attempt", "event_id", "ordinal", "after_step"])
                                && fields(v, |field, x| match field {
                                    "rank" => x.as_u64().is_some_and(|n| n < 1 << 31),
                                    "attempt" | "event_id" | "ordinal" | "after_step" => x
                                        .as_str()
                                        .is_some_and(|s| s.parse::<i64>().is_ok_and(|n| n >= 0 && n.to_string() == s)),
                                    _ => false,
                                })
                    }
                    _ => false,
                })
        }
        _ => false,
    }
}
