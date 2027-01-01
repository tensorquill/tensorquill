//! Counts describe one draw, one source window, or one authorized namespace.
//! In particular, unique counts from separate shards cannot be added.
use super::*;
use arrow::datatypes::i256;

fn percent(n: Option<u64>, d: Option<u64>) -> Option<f64> {
    let d = u128::from(d?);
    let n = u128::from(n?);
    (d > 0).then(|| ((n * 10000 + d / 2) / d) as f64 / 100.)
}

fn coverage(r: &Observation) -> Option<&Value> {
    let [f] = r.value().as_array()?.as_slice() else {
        return None;
    };
    let counts = "dataset revision split window examples unique partition shard equivalence_id universe algorithm_id uncertainty";
    if !r.usable()
        || r.descriptor["kind"] != "calls"
        || !numeric(f, counts, "authorized stable")
        || f["authorized"] != true
        || f["stable"] != true
        || ["dataset", "split", "revision", "window"]
            .iter()
            .any(|k| f[*k].is_null())
        || f["shard"].is_null() == f["equivalence_id"].is_null()
        || f["algorithm_id"].is_null() != f["uncertainty"].is_null()
        || f["uncertainty"].as_f64().is_some_and(|v| v < 0.)
    {
        return None;
    }
    let (seen, n) = (number(&f["examples"])?, number(&f["unique"])?);
    if n > seen
        || seen > 0 && n == 0 && f["algorithm_id"].is_null()
        || number(&f["universe"]).is_some_and(|d| n > d || d == 0 && seen > 0)
    {
        return None;
    }
    Some(f)
}

fn unique(rows: &[Observation], q: &Request, out: &mut Vec<Value>) {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for r in rows.iter().filter(|r| r.name() == "coverage" && q.contains(r.step)) {
        let Some(f) = coverage(r) else {
            out.push(r.result(
                "gap",
                Value::Null,
                json!({}),
                Some(r.item["reason"].as_str().unwrap_or("invalid")),
            ));
            continue;
        };
        let id = [
            "dataset",
            "split",
            "revision",
            "partition",
            "shard",
            "window",
            "equivalence_id",
            "algorithm_id",
        ]
        .map(|k| number(&f[k]));
        groups.entry((r.scope, id)).or_default().push((r, f));
    }
    for claims in groups.into_values() {
        let (r, f) = claims[0];
        let mut item = if claims.iter().any(|(_, other)| *other != f) {
            r.result("gap", Value::Null, json!({}), Some("conflict"))
        } else {
            let universe = number(&f["universe"]);
            let mut value =
                json!({"uncertainty":f["uncertainty"],"unique_share":percent(number(&f["unique"]),universe)});
            for name in [
                "dataset",
                "split",
                "revision",
                "partition",
                "shard",
                "window",
                "equivalence_id",
                "algorithm_id",
                "examples",
                "unique",
                "universe",
            ] {
                value[name] = decimal(&f[name]);
            }
            let reason = match universe {
                None => Some("missing_universe"),
                Some(0) => Some("empty_universe"),
                _ => None,
            };
            r.result("unique_examples",value,json!({"examples":"examples","unique":"examples","universe":"examples","uncertainty":"examples","unique_share":"%"}),reason)
        };
        item["inputs"] = Value::Array(claims.iter().map(|(r, _)| r.reference()).collect());
        parts(item, out)
    }
}

// The same aggregate can reference thousands of observations. Keep its
// scalar fields on each part and slice all arrays in order below the wire cap.
fn parts(mut item: Value, out: &mut Vec<Value>) {
    let fields = ["/inputs", "/value/source_mix", "/value/reference_mix"];
    let n = fields
        .iter()
        .filter_map(|k| item.pointer(k)?.as_array())
        .map(Vec::len)
        .max()
        .unwrap()
        .div_ceil(2048);
    if n <= 1 {
        out.push(item);
        return;
    }
    let data = fields.map(|k| item.pointer_mut(k).and_then(Value::as_array_mut).map(std::mem::take));
    for i in 0..n {
        let mut part = item.clone();
        part["part"] = json!(i + 1);
        part["parts"] = json!(n);
        for (name, values) in fields.into_iter().zip(&data) {
            if let Some(a) = values {
                let range = i * a.len() / n..(i + 1) * a.len() / n;
                *part.pointer_mut(name).unwrap() = Value::Array(a[range].to_vec());
            }
        }
        out.push(part)
    }
}

#[derive(Default)]
struct Window<'a> {
    first: i64,
    last: i64,
    total: u128,
    unknown: u128,
    incomplete: bool,
    inputs: Vec<&'a Observation>,
    mix: BTreeMap<u64, u128>,
    order: Vec<u64>,
}

impl Window<'_> {
    fn counts(&self) -> Value {
        Value::Array(
            self.order
                .iter()
                .map(|k| json!({"source_id":k.to_string(),"non_padding":self.mix[k].to_string()}))
                .collect(),
        )
    }

    fn variation(&self, b: &Self) -> Result<f64, &'static str> {
        if self.last >= b.first {
            return Err("overlap");
        }
        if self.incomplete || b.incomplete {
            return Err("incomplete");
        }
        if self.unknown + b.unknown > 0 {
            return Err("unknown_source");
        }
        if self.total == 0 || b.total == 0 {
            return Err("empty_window");
        }
        if self.inputs.len() != b.inputs.len() || !self.mix.keys().eq(b.mix.keys()) {
            return Err("incomparable");
        }
        // A scan holds at most 2^17 i64 counts. Cross products need more than 128 bits.
        let left = i256::from(self.total as i128);
        let right = i256::from(b.total as i128);
        let mut delta = i256::ZERO;
        for (id, n) in &self.mix {
            let diff = i256::from(*n as i128) * right - i256::from(b.mix[id] as i128) * left;
            delta += if diff < i256::ZERO { -diff } else { diff };
        }
        let float = |n: i256| n.to_string().parse::<f64>().unwrap();
        Ok(float(delta) / float(left * right * i256::from(2)))
    }
}

fn distribution(r: &Observation, f: &Value, details: &[Value], supported: bool) -> Value {
    let mut bins = BTreeMap::new();
    let mut sources = vec![];
    let tokens = number(&f["non_padding"]);
    let unknown = number(&f["unknown_source"]).or(tokens);
    for d in details {
        if let Some(length) = number(&d["length"]) {
            bins.insert(length, number(&d["sequences"]).unwrap());
        } else {
            sources.push(
                json!({"source_id":decimal(&d["source_id"]),"non_padding":decimal(&d["non_padding"]),
                "share_percent":percent(number(&d["non_padding"]),tokens)}),
            );
        }
    }
    let quantile = |p: u128| {
        let n = number(&f["sequences"]).filter(|n| *n > 0)?;
        let mut sum = 0u128;
        bins.iter().find_map(|(size, count)| {
            sum += u128::from(*count);
            (100 * sum >= u128::from(n) * p).then(|| size.to_string())
        })
    };
    let shifted = targets(f);
    let supervised = number(&f["supervised"]).filter(|_| shifted);
    let packed = f["packed"] == true;
    let slots = number(&f["slots"]).filter(|_| packed);
    let mut value = json!({
        "packed":f["packed"],"packed_rows":if packed{decimal(&f["rows"])}else{Value::Null},
        "packed_percent":percent(tokens,slots),
        "packing_efficiency":tokens.zip(slots).filter(|(_,d)|*d>0).map(|(n,d)|n as f64/d as f64),
        "supervised_percent":percent(supervised,number(&f["eligible"])),
        "supervised_valid_percent":percent(supervised,tokens),
        "target_policy_known":shifted,
        "non_padding_derived":r.value()[0]["non_padding"].is_null()&&tokens.is_some(),
        "unknown_source":unknown.map(|n|n.to_string()),"unknown_percent":percent(unknown,tokens),
        "source_counts":sources,
        "length_histogram":bins.iter().map(|(l,n)|json!({"length":l.to_string(),"sequences":n.to_string()})).collect::<Vec<_>>(),
        "median_length":quantile(50),"p95_length":quantile(95)
    });
    for k in [
        "group",
        "mb",
        "dataset",
        "split",
        "revision",
        "partition",
        "shard",
        "plan",
        "window",
        "rows",
        "slots",
        "padding",
        "non_padding",
        "eligible",
        "supervised",
        "masked",
        "sequences",
    ] {
        value[k] = decimal(&f[k]);
    }
    let reason = if !supported {
        Some("incomplete")
    } else if unknown.is_some_and(|n| n > 0) {
        Some("unknown_source")
    } else if packed && value["packed_percent"].is_null() || f.get("supervised").is_some() && !shifted {
        Some("missing_input")
    } else {
        None
    };
    r.result("batch_distribution",value,json!({"packed_percent":"%","packing_efficiency":"fraction","supervised_percent":"%","supervised_valid_percent":"%","share_percent":"%","unknown_percent":"%","median_length":"tokens","p95_length":"tokens","unknown_source":"tokens","non_padding":"tokens"}),reason)
}

pub(super) fn append(rows: &[Observation], map: &BTreeMap<Target, Update>, q: &Request, out: &mut Vec<Value>) {
    let mut outside = BTreeSet::new();
    let mut by_scope = BTreeMap::<_, BTreeMap<u64, Window>>::new();
    for (&(scope, step), u) in map {
        let supported = u.supported();
        for (r, f) in u.batches.values() {
            let details = &r.value().as_array().unwrap()[1..];
            if q.contains(step)
                && (!details.is_empty() || f["packed"] == true || !f["unknown_source"].is_null() || targets(f))
            {
                let mut item = distribution(r, f, details, supported);
                item["step"] = json!(step.to_string());
                item["inputs"] = json!([r.reference(), u.boundary.reference()]);
                out.push(item)
            }
            let id = ["dataset", "split", "revision", "partition", "shard", "plan"].map(|k| number(&f[k]));
            let Some(window) = number(&f["window"]).filter(|_| id[..3].iter().all(Option::is_some)) else {
                continue;
            };
            if !q.contains(step) {
                outside.insert(((scope, id), window));
                continue;
            }
            let w = by_scope
                .entry((scope, id))
                .or_default()
                .entry(window)
                .or_insert_with(|| Window {
                    first: step,
                    ..Window::default()
                });
            w.last = step;
            w.inputs.push(r);
            let n = number(&f["non_padding"]);
            w.total += u128::from(n.unwrap_or(0));
            w.unknown += u128::from(number(&f["unknown_source"]).or(n).unwrap_or(0));
            w.incomplete |= !supported || n.is_none() || id[3].is_none();
            for d in details {
                if let Some(k) = number(&d["source_id"]) {
                    if !w.mix.contains_key(&k) {
                        w.order.push(k)
                    }
                    *w.mix.entry(k).or_default() += u128::from(number(&d["non_padding"]).unwrap());
                }
            }
        }
    }
    for (key, mut windows) in by_scope {
        let scope = key.1;
        for (window, w) in &mut windows {
            w.incomplete |= outside.contains(&(key, *window));
        }
        let mut ordered = windows.into_iter().collect::<Vec<_>>();
        ordered.sort_by_key(|(_, w)| w.first);
        for pair in ordered.windows(2) {
            let (a, left) = &pair[0];
            let (b, right) = &pair[1];
            let variation = left.variation(right);
            let mut value = json!({"baseline_window":a.to_string(),"window":b.to_string(),
                "reference_mix":left.counts(),"source_mix":right.counts(),"total_variation":variation.ok(),
                "baseline_unknown":left.unknown.to_string(),"unknown_source":right.unknown.to_string(),
                "baseline_batches":left.inputs.len(),"batches":right.inputs.len()});
            for (k, n) in ["dataset", "split", "revision", "partition", "shard", "plan"]
                .into_iter()
                .zip(scope)
            {
                value[k] = json!(n.map(|n| n.to_string()));
            }
            let mut item = right.inputs[0].result(
                "source_drift",
                value,
                json!({"total_variation":"fraction","non_padding":"tokens"}),
                variation.err(),
            );
            item["step"] = json!(right.first.to_string());
            item["inputs"] = Value::Array(left.inputs.iter().chain(&right.inputs).map(|r| r.reference()).collect());
            parts(item, out)
        }
    }
    unique(rows, q, out)
}
