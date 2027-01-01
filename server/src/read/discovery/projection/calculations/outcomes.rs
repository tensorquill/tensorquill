use super::*;

fn optimizer(item: &Value) -> Value {
    let unknown = json!({"application":"unknown"});
    let u = &item["update"];
    let Some(skipped) = item["value"]
        .as_bool()
        .filter(|_| u.is_object() && u["unreadable"] != true)
    else {
        return unknown;
    };
    let from = u["step_skipped_from"].as_str();
    let by = u["step_skipped_by"].as_str();
    let applied = u["scaler_applied"] == true;
    let missing = u["step_skipped_not_read"] == true;
    let part = u.get("step_skipped_part");
    if !skipped {
        if by.is_some() || applied || part.is_some() || missing {
            return unknown;
        }
        let mut result = json!({"application":"applied"});
        if let Some(source) = from {
            result["reporter"] = json!(source)
        }
        return result;
    }
    let reporter = by.unwrap_or("scaler");
    if from.is_some() && reporter != "optimizer" || applied && matches!(reporter, "scaler" | "both") {
        return unknown;
    }
    let mut result = json!({"application":"unknown","reporter":reporter});
    if let Some(part) = part {
        if reporter == "caller" || !part["of"].as_u64().is_some_and(|n| n <= 9007199254740991) {
            return result;
        }
        result["of"] = part["of"].clone();
        if !missing {
            result["skipped"] = part["skipped"].clone();
            result["application"] = json!("partial");
        }
    } else if !missing {
        result["application"] = json!("skipped")
    }
    result
}

// The recorded source version does not identify the arithmetic backend.
// Accept a calculated factor only when every compatible rounding agrees.
fn factor(call: &Value, withheld: bool) -> Result<(f64, &'static str), &'static str> {
    let algorithm = call["algorithm"].as_str();
    if algorithm == Some("value") {
        return Err("value");
    }
    if call["norm"].is_string() || call["limit"].is_string() {
        return Err("nonfinite");
    }
    if withheld
        || !matches!(algorithm, Some("norm" | "custom"))
        || call["norm_type"] == "nan"
        || ["norm", "limit", "coefficient"]
            .iter()
            .any(|k| call.get(*k).is_some_and(|v| v.as_f64().is_none_or(|n| n < 0.)))
    {
        return Err("invalid");
    }
    let observed = call["coefficient"].as_f64().map(|n| (n, "observed"));
    if observed.is_some_and(|(n, _)| n > 1.) {
        return Err("invalid");
    }
    let known = matches!(
        call["source_version"].as_str(),
        Some(
            "2.6.0"
                | "2.7.0"
                | "2.7.1"
                | "2.8.0"
                | "2.9.0"
                | "2.9.1"
                | "2.10.0"
                | "2.11.0"
                | "2.12.0"
                | "2.12.1"
                | "2.13.0"
                | "2.14.0"
                | "2.14.1"
                | "2.15.0"
                | "2.16.0"
        )
    );
    let (Some(norm), Some(limit), Some(dtype)) =
        (call["norm"].as_f64(), call["limit"].as_f64(), call["dtype"].as_str())
    else {
        return observed.ok_or("unsupported");
    };
    if call["source"] != "torch" || algorithm != Some("norm") || !known || call["norm_type"].is_null() {
        return observed.ok_or("unsupported");
    }
    let narrow = |n: f64| n as f32 as f64;
    let cast = |n: f64| match dtype {
        "float64" => n,
        "float32" => narrow(n),
        "float16" => {
            <arrow::datatypes::Float16Type as arrow::datatypes::ArrowPrimitiveType>::Native::from_f32(n as f32).to_f64()
        }
        _ => {
            let bits = (n as f32).to_bits();
            f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000) as f64
        }
    };
    if cast(norm) != norm {
        return Err("inputs");
    }
    let small = if dtype == "float64" {
        f64::MIN_POSITIVE
    } else {
        f32::MIN_POSITIVE as f64
    };
    let mut values = Vec::new();
    for eps in [cast(1e-6), narrow(1e-6)]
        .into_iter()
        .take(if matches!(dtype, "float16" | "bfloat16") { 2 } else { 1 })
    {
        let reciprocal = 1. / cast(norm + eps);
        let product = cast(reciprocal) * if dtype == "float64" { limit } else { narrow(limit) };
        if [limit, reciprocal, product].iter().any(|&n| n > 0. && n < small) {
            return observed.ok_or("inputs");
        }
        if product.is_nan() {
            return Err("nonfinite");
        }
        values.push(cast(product).min(1.));
    }
    if let Some((n, source)) = observed {
        return values.contains(&n).then_some((n, source)).ok_or("conflict");
    }
    (values.first() == values.last())
        .then_some((values[0], "calculated"))
        .ok_or("inputs")
}

fn clipping(item: &Value) -> Value {
    let c = &item["value"];
    let mut out = c.clone();
    let scope = matches!(c["scope"].as_str(), Some("rank" | "whole"));
    let threshold = match (c["norm"].as_f64(), c["limit"].as_f64()) {
        (Some(n), Some(l)) if c["algorithm"] == "norm" && scope && n >= 0. && l >= 0. => Some(if n > l {
            "above"
        } else if n < l {
            "below"
        } else {
            "equal"
        }),
        _ => None,
    };
    out["threshold"] = json!(threshold);
    out["factor"] = Value::Null;
    out["changed"] = c["changed"].clone();
    let calculated = if c["outcome"] != "completed" {
        Err(c["outcome"].as_str().unwrap_or("invalid"))
    } else if !scope {
        Err("scope")
    } else if c["gradients"] != "present" {
        Err("gradients")
    } else if !matches!(
        c["source"].as_str(),
        Some("torch" | "explicit" | "custom" | "accelerate")
    ) || c["parameters"].as_array().is_some_and(Vec::is_empty)
    {
        Err("invalid")
    } else {
        factor(c, item["factor_inputs_invalid"] == true)
    };
    match calculated {
        Ok((value, origin)) => {
            out["factor"] = json!(value);
            out["origin"] = json!(origin)
        }
        Err(reason) => out["reason"] = json!(reason),
    }
    out
}
pub(in crate::read::discovery::projection) fn annotation(k: &Key, item: &Value, run: &Run) -> Option<Value> {
    match (k.family, k.name.as_str()) {
        ("training", "step_skipped") => {
            let native = optimizer(item);
            // A point scan cannot resolve delayed claims on other parts.
            let grouped = run
                .sorted
                .keys()
                .any(|other| other.scope == k.scope && matches!(family(other), Some("update" | "gap")));
            if grouped || k.scope.is_some_and(|scope| gaps(run, scope)) {
                Some(json!({"application":"unknown","native":native,"reason":"needs_groups"}))
            } else {
                Some(native)
            }
        }
        ("clipping", "calls") if item["value"].is_object() => Some(clipping(item)),
        _ => None,
    }
}
pub(super) fn decision(row: &Observation) -> Value {
    optimizer(&row.item)
}
pub(super) fn read(rows: &[Observation], q: &Request) -> Vec<Value> {
    rows.iter()
        .filter(|row| q.contains(row.step))
        .map(|row| {
            let value = if row.value().is_object() {
                clipping(&row.item)
            } else if row.name() == "no_call" {
                json!({"result":"no_call"})
            } else {
                Value::Null
            };
            let reason = value["reason"].as_str().map(str::to_owned);
            row.result("clipping", value, json!({"factor":"ratio"}), reason.as_deref())
        })
        .collect()
}
