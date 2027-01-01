use super::*;

const THROTTLES: [&str; 5] = [
    "sw_power_cap",
    "sync_boost",
    "sw_thermal",
    "hw_thermal",
    "hw_power_brake",
];

// Round the ratio once, including when either operand exceeds the safe JS range.
fn quotient(n: u64, d: u64) -> f64 {
    if n == 0 {
        return 0.;
    }
    let mut shift = 52 + n.leading_zeros() as i32 - d.leading_zeros() as i32;
    let mut a = (n as u128) << shift.max(0);
    let b = (d as u128) << (-shift).max(0);
    if a < b << 52 {
        a *= 2;
        shift += 1
    }
    let q = a / b;
    let twice = (a % b) * 2;
    let up = twice > b || twice == b && q % 2 == 1;
    (q + u128::from(up)) as f64 * 2f64.powi(-shift)
}

fn time(v: &Value) -> Option<f64> {
    v.as_f64().filter(|t| *t > 0. && *t < 9223372036854775808.)
}
fn positive(v: &Value) -> Option<u64> {
    number(v).filter(|t| *t > 0 && *t <= i64::MAX as u64)
}
fn count(v: &Value) -> Option<u64> {
    number(v).filter(|n| *n <= 9007199254740991)
}
fn total(v: &Value) -> Option<u64> {
    number(v).filter(|n| *n < u64::MAX)
}
fn base(r: &Observation, group: &str, device: Value, observed: Option<f64>, input: &Value) -> Value {
    let age = time(&r.value()["step_ts"]).zip(observed).map(|(t, s)| t - s);
    let allocator = group == "allocator";
    json!({"rank":r.scope.rank,"attempt":r.scope.attempt.to_string(),"step":r.step.to_string(),
        "device":device,"group":group,"source":if allocator{"cuda"}else{"nvml"},"scope":if allocator{"process"}else{"shared"},
        "observed":observed,"age":age,"stale":age.is_some_and(|age|age>=2.),"status":input["status"],
        "values":{},"reasons":input.get("unavailable").cloned().unwrap_or_else(||json!({})),
        "flags":null,"xid":null,"backend":null,"start":null})
}
fn allocator(r: &Observation, c: &Value) -> Value {
    let mut out = base(
        r,
        "allocator",
        json!(count(&c["device"]).map(|n| n.to_string())),
        None,
        c,
    );
    out["backend"] = c["backend"].clone();
    if !out["status"].is_null() {
        return out;
    }
    let allocated = number(&c["allocated"]);
    let reserved = number(&c["reserved"]);
    let total = number(&c["total"]);
    let split =
        number(&c["inactive_split_bytes"]).filter(|s| c["backend"] == "native" && reserved.is_some_and(|r| *s <= r));
    let gib = |n: Option<u64>| n.map(|v| v as f64 / 1073741824.);
    let share = |n: Option<u64>, d: Option<u64>| n.zip(d).filter(|(_, d)| *d > 0).map(|(n, d)| quotient(n, d) * 100.);
    out["values"] = json!({"allocated":gib(allocated),"reserved":gib(reserved),"total":gib(total),
        "peak_allocated":gib(number(&c["peak_allocated"])),"slack":gib(reserved.zip(allocated).and_then(|(r,a)|r.checked_sub(a))),
        "inactive_split_bytes":gib(split),"allocated_pct":share(allocated,total),"reserved_pct":share(reserved,total),
        "split_pct":share(split,reserved),"alloc_retries":count(&c["alloc_retries"]),"ooms":count(&c["ooms"])});
    if c["backend"] != "native" {
        out["reasons"]["split_pct"] = json!("unsupported");
        out["reasons"]["inactive_split_bytes"] = json!("unsupported")
    }
    out
}

fn health(r: &Observation, n: &Value) -> Value {
    let mut out = base(r, "health", Value::Null, time(&n["read_at"]), n);
    let watts = n["power_w"].as_f64().filter(|n| *n >= 0.);
    let limit = n["power_limit_w"].as_f64().filter(|n| *n >= 0.);
    let valid = watts.zip(limit).filter(|(_, l)| *l > 0.);
    out["values"] = json!({"temperature_c":n["temperature_c"],"sm_clock_mhz":count(&n["sm_clock_mhz"]),
        "power_w":watts,"power_limit_w":limit,"power_pct":valid.map(|(w,l)|w/l*100.),"headroom_w":valid.map(|(w,l)|l-w),
        "ecc_corrected":count(&n["ecc_corrected"]),"ecc_uncorrected":count(&n["ecc_uncorrected"]),
        "xid_count":n["xid"].as_array().map(Vec::len),"throttle_count":n["throttle"].as_array().map(Vec::len)});
    out["flags"] = n["throttle"].clone();
    out["xid"] = json!(n["xid"].as_array().map(|a| a.iter().map(decimal).collect::<Vec<_>>()));
    for name in ["xid", "throttle"] {
        if let Some(why) = n["unavailable"].get(name) {
            out["reasons"][format!("{name}_count")] = why.clone()
        }
    }
    if !out["status"].is_null() {
        if measured(&out) {
            out["reasons"]["worker"] = out["status"].clone();
            out["status"] = json!("partial")
        } else {
            out["values"] = json!({})
        }
    }
    out
}

fn measured(value: &Value) -> bool {
    value["values"]
        .as_object()
        .is_some_and(|m| m.values().any(|v| !v.is_null()))
}

struct Poll<'a> {
    row: &'a Observation,
    at: f64,
    order: Option<u64>,
    id: Option<u64>,
    lifetime: Option<u64>,
    energy: Option<u64>,
    valid: bool,
    durations: BTreeMap<&'static str, (u64, u64)>,
    device: &'a str,
    idx: usize,
    disputed: bool,
}

fn poll<'a>(r: &'a Observation, values: &mut Vec<(&'a Observation, Value)>, complete: bool) -> Option<Poll<'a>> {
    let sample = &r.value()["activity"];
    let device = sample["device"].as_str();
    let order = positive(&sample["order"]);
    let observed = time(&sample["observed_at"]);
    let mut activity = base(r, "activity", json!(device), observed, sample);
    // NVML reports percentages without the duration of its preceding sample window.
    activity["window"] = Value::Null;
    activity["window_reason"] = json!("driver_window_unknown");
    if matches!(activity["status"].as_str(), Some("pending" | "no_sample")) {
        values.push((r, activity));
        return None;
    }
    let valid = device.is_some()
        && observed.is_some()
        && order.is_some()
        && r.scope.attempt > 0
        && activity["status"].is_null();
    if !valid && activity["status"].is_null() {
        activity["status"] = json!("unavailable")
    }
    for field in ["gpu_busy_pct", "memory_activity_pct"] {
        activity["values"][field] = json!(count(&sample[field]).filter(|n| valid && *n <= 100));
    }
    let busy = &activity["reasons"]["gpu_busy_pct"];
    let memory = &activity["reasons"]["memory_activity_pct"];
    if busy.is_string() && busy == memory {
        activity["status"] = busy.clone()
    } else if valid && !measured(&activity) && busy.is_null() && memory.is_null() {
        activity["status"] = json!("no_sample");
        activity["observed"] = Value::Null;
        activity["age"] = Value::Null;
        activity["stale"] = json!(false)
    }
    values.push((r, activity));
    let c = &sample["counters"];
    let at = time(&c["observed_at"]);
    let mut counters = base(r, "counters", json!(device), at, c);
    if (!valid || c.is_null()) && counters["status"].is_null() {
        counters["status"] = json!("unavailable")
    }
    let ok = counters["status"].is_null() && at.is_some();
    counters["values"]["memory_clock_mhz"] = json!(count(&c["memory_clock_mhz"]).filter(|_| ok));
    let fallback = counters["status"]
        .as_str()
        .unwrap_or(if complete { "no_interval" } else { "partial" })
        .to_owned();
    counters["values"]["energy_j"] = Value::Null;
    counters["reasons"]["energy_j"] = json!(c["unavailable"]["energy_mj"].as_str().unwrap_or(&fallback));
    let mut durations = BTreeMap::new();
    for key in THROTTLES {
        let reason = c["unavailable"][format!("throttle_ns.{key}")]
            .as_str()
            .or(c["unavailable"]["throttle_ns"].as_str());
        counters["values"][format!("{key}_ms")] = Value::Null;
        counters["reasons"][format!("{key}_ms")] = json!(reason.unwrap_or(&fallback));
        if let (None, Some(stamp), Some(ns), Some(t)) = (
            reason,
            positive(&c["throttle_at_us"][key]),
            total(&c["throttle_ns"][key]),
            at,
        ) {
            if (0.0..=2.).contains(&(t - stamp as f64 / 1e6)) {
                durations.insert(key, (stamp, ns));
            }
        }
    }
    let idx = values.len();
    values.push((r, counters));
    let id = positive(&c["poll_id"]);
    let lifetime = positive(&c["lifetime"]).filter(|_| ok && id.is_some());
    Some(Poll {
        row: r,
        order,
        id,
        lifetime,
        at: if lifetime.is_some() {
            at.unwrap()
        } else {
            observed.unwrap_or(0.)
        },
        energy: total(&c["energy_mj"]),
        device: device.unwrap_or(""),
        idx,
        valid,
        durations,
        disputed: false,
    })
}

fn interval(a: &Poll, b: &Poll, out: &mut Value) -> bool {
    if a.lifetime.is_none()
        || a.lifetime != b.lifetime
        || a.row.scope != b.row.scope
        || a.device != b.device
        || a.order >= b.order
        || a.id.map(|id| id + 1) != b.id
        || b.at <= a.at
        || b.at - a.at > 2.
    {
        return false;
    }
    let mut put = |field: &str, n: u64, base: u64| {
        out["values"][field] = json!(quotient(n, base));
        out["reasons"].as_object_mut().unwrap().remove(field);
        out["start"] = json!(a.at);
    };
    if let Some(n) = b.energy.zip(a.energy).and_then(|(end, start)| end.checked_sub(start)) {
        put("energy_j", n, 1000)
    }
    for (k, (stamp, ns)) in &b.durations {
        if let Some((prior, start)) = a.durations.get(k) {
            if stamp > prior && stamp - prior <= 2_000_000 && ns >= start {
                put(&format!("{k}_ms"), ns - start, 1_000_000)
            }
        }
    }
    out["start"].is_number()
}

fn intervals(polls: &mut [Poll], values: &mut [(&Observation, Value)], refs: &mut BTreeMap<usize, Value>) {
    let mut histories = BTreeMap::<Scope, Vec<usize>>::new();
    for (i, p) in polls.iter().enumerate() {
        histories.entry(p.row.scope).or_default().push(i)
    }
    let mut ordered = Vec::new();
    for (scope, history) in &mut histories {
        history.sort_by_key(|i| polls[*i].order);
        let missing = history.iter().any(|&i| polls[i].order.is_none());
        let (mut disputed, mut clock) = (0f64, 0f64);
        for copies in history.chunk_by(|i, j| polls[*i].order == polls[*j].order) {
            let conflict = copies.len() > 1
                && copies
                    .iter()
                    .any(|&i| !polls[i].valid || polls[i].at != polls[copies[0]].at);
            ordered.push((clock, *scope, copies.to_vec(), missing, conflict, disputed));
            for &i in copies {
                if conflict {
                    disputed = disputed.max(polls[i].at)
                } else {
                    clock = clock.max(polls[i].at)
                }
            }
        }
    }
    let mut sequence = Vec::new();
    for (mut clock, scope, indices, missing, conflict, mut disputed) in ordered {
        for i in indices {
            let p = &mut polls[i];
            if conflict {
                p.disputed = true;
                values[p.idx].1["status"] = json!("conflict");
                disputed = disputed.max(p.at)
            } else {
                clock = clock.max(p.at)
            }
            if missing || p.at <= disputed {
                p.lifetime = None
            }
            sequence.push((clock, scope.rank, i))
        }
    }
    sequence.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut writers = BTreeMap::<i32, (i64, u64, u64, usize)>::new();
    let mut owners = BTreeMap::<&str, usize>::new();
    let mut edges = Vec::new();
    for (_, rank, i) in sequence {
        let (previous, tail) = polls.split_at_mut(i);
        let (p, after) = tail.split_first_mut().unwrap();
        if !p.valid {
            if let Some(w) = writers.get_mut(&rank) {
                w.3 = i
            }
            continue;
        }
        let prev = writers.get(&rank).copied().filter(|w| w.0 == p.row.scope.attempt);
        let (_, order, id, _) = prev.unwrap_or_default();
        let advances = p.order.unwrap() > order && p.id.is_none_or(|n| n > id);
        let mut latest = (
            p.row.scope.attempt,
            order.max(p.order.unwrap()),
            id.max(p.id.unwrap_or_default()),
            i,
        );
        if let Some((_, _, _, j)) = prev {
            let prior = if j < i { &mut previous[j] } else { &mut after[j - i - 1] };
            if !prior.disputed
                && (prior.at == p.at || prior.order == p.order && (prior.lifetime.is_none() || p.lifetime.is_none()))
            {
                if prior.order != p.order
                    || prior.id != p.id
                    || prior.lifetime != p.lifetime
                    || prior.device != p.device
                {
                    prior.lifetime = None;
                    values[prior.idx].1["status"] = json!("conflict");
                } else {
                    if prior.energy != p.energy {
                        prior.energy = None;
                        values[prior.idx].1["reasons"]["energy_j"] = json!("conflict")
                    }
                    prior.durations.retain(|key, v| p.durations.get(key) == Some(v));
                }
                latest.3 = j;
                values[p.idx].1["status"] = json!("conflict");
                writers.insert(rank, latest);
                continue;
            }
        }
        writers.insert(rank, latest);
        if p.disputed {
            continue;
        }
        let owner = owners.get(p.device).copied();
        let prior = owner.map(|j| if j < i { &previous[j] } else { &after[j - i - 1] });
        if !advances || prior.is_some_and(|old| old.row.scope == p.row.scope && old.at >= p.at) {
            values[p.idx].1["status"] = json!("invalid_order");
            p.lifetime = None;
            continue;
        }
        if prior.is_some_and(|old| old.row.scope.rank != rank && (p.lifetime.is_none() || p.at - old.at <= 2.)) {
            values[p.idx].1["reasons"]["energy_j"] = json!("other_observer");
            continue;
        }
        if let Some(j) = owner.filter(|j| prev.is_some_and(|w| w.3 == *j)) {
            edges.push((j, i))
        }
        owners.insert(p.device, i);
    }
    for (a, b) in edges {
        let idx = polls[b].idx;
        if interval(&polls[a], &polls[b], &mut values[idx].1) {
            refs.insert(idx, polls[a].row.reference());
        }
    }
}

fn units(group: &Value) -> Value {
    match group.as_str() {
        Some("allocator") => {
            json!({"allocated":"GiB","reserved":"GiB","total":"GiB","peak_allocated":"GiB","inactive_split_bytes":"GiB","slack":"GiB","allocated_pct":"%","reserved_pct":"%","split_pct":"%","alloc_retries":"count","ooms":"count"})
        }
        Some("activity") => json!({"gpu_busy_pct":"%","memory_activity_pct":"%"}),
        Some("health") => {
            json!({"temperature_c":"°C","power_w":"W","power_limit_w":"W","headroom_w":"W","power_pct":"%","sm_clock_mhz":"MHz","ecc_corrected":"count","ecc_uncorrected":"count","throttle_count":"count","xid_count":"count"})
        }
        _ => {
            json!({"memory_clock_mhz":"MHz","energy_j":"J","sw_power_cap_ms":"ms","sync_boost_ms":"ms","sw_thermal_ms":"ms","hw_thermal_ms":"ms","hw_power_brake_ms":"ms"})
        }
    }
}

// A flush while the sampler is waiting dates the last poll. The marker
// itself has no reading and cannot clear a terminal permission refusal.
fn waits(polls: &[Poll], markers: &[usize], values: &mut [(&Observation, Value)], complete: bool) {
    let mut writers = BTreeMap::<Scope, Vec<_>>::new();
    let terminal = |v: &Value| matches!(v["status"].as_str(), Some("unsupported" | "denied"));
    for p in polls {
        writers.entry(p.row.scope).or_default().push(p)
    }
    for history in writers.values_mut() {
        history.sort_by_key(|p| p.order);
        for pair in history.windows(2) {
            let (before, after) = (pair[0], pair[1]);
            let prev = &values[before.idx - 1].1;
            if before.device == after.device && terminal(prev) && values[after.idx - 1].1["status"] == "no_sample" {
                values[after.idx - 1].1["status"] = prev["status"].clone()
            }
        }
    }
    for &i in markers {
        let (r, _) = values[i];
        let history = writers.get(&r.scope);
        let at = time(&r.value()["step_ts"]);
        let prior = at
            .zip(history)
            .and_then(|(at, list)| list.iter().rfind(|p| p.at > 0. && p.at <= at).map(|p| (at, p)));
        if let Some((at, p)) = prior {
            let activity = &values[p.idx - 1].1;
            if values[i].1["status"] == "no_sample" && terminal(activity) {
                values[i].1["status"] = activity["status"].clone()
            }
            for (_, v) in &mut values[p.idx - 1..=p.idx] {
                if time(&v["observed"]).is_some_and(|observed| at - observed >= 2.) {
                    v["stale"] = json!(true)
                }
            }
        } else if complete && history.is_none_or(|h| at.is_some_and(|t| h.iter().all(|p| p.at > t))) {
            values[i].1["status"] = json!("pending")
        }
    }
}

pub(super) fn read(rows: &[Observation], run: &Run, q: &Request) -> Vec<Value> {
    let complete = run.gaps.is_empty();
    let mut ordered: Vec<_> = rows.iter().collect();
    ordered.sort_by_key(|r| (r.step, r.scope.rank));
    let (mut values, mut polls, mut seen) = (vec![], vec![], BTreeSet::new());
    let mut markers = vec![];
    for r in ordered {
        let data = r.value();
        if let Some(cuda) = data.get("cuda") {
            values.push((r, allocator(r, cuda)))
        }
        if let Some(n) = data.get("nvml") {
            values.push((r, health(r, n)))
        }
        if let Some(a) = data.get("activity") {
            if a.get("order").is_some() && !seen.insert((r.scope, a.to_string())) {
                continue;
            }
            if let Some(p) = poll(r, &mut values, complete) {
                polls.push(p)
            } else {
                markers.push(values.len() - 1)
            }
        }
    }
    let mut refs = BTreeMap::new();
    if complete {
        intervals(&mut polls, &mut values, &mut refs)
    }
    waits(&polls, &markers, &mut values, complete);
    let mut latest = BTreeMap::<_, usize>::new();
    for i in 0..values.len() {
        let (r, v) = &values[i];
        let key = (r.scope, v["group"].to_string(), v["device"].to_string());
        let observed = v["observed"].is_number();
        if let Some(&prev) = latest.get(&key) {
            if !v["status"].is_null() && !matches!(v["status"].as_str(), Some("pending" | "no_sample"))
                || v["reasons"]
                    .as_object()
                    .unwrap()
                    .keys()
                    .any(|k| !values[prev].1["values"][k].is_null() && v["reasons"][k] != "no_interval")
            {
                values[prev].1["stale"] = json!(true);
            }
        }
        if observed {
            latest.insert(key, i);
        }
    }
    values
        .into_iter()
        .enumerate()
        .filter(|(_, (r, _))| q.contains(r.step))
        .map(|(i, (r, mut value))| {
            let reason = value["reasons"]
                .as_object()
                .unwrap()
                .values()
                .filter_map(Value::as_str)
                .find(|s| !matches!(*s, "no_interval" | "other_observer" | "conflict"))
                .map(str::to_owned);
            if value["status"].is_null() {
                if !measured(&value) {
                    value["status"] = json!(reason
                        .as_deref()
                        .or(value["reasons"]["energy_j"].as_str())
                        .unwrap_or("unavailable"))
                } else if reason.is_some() || !complete {
                    value["status"] = json!("partial")
                }
            }
            let mut result = r.result(
                "device",
                value.clone(),
                units(&value["group"]),
                value["status"].as_str(),
            );
            if let Some(prior) = refs.remove(&i) {
                result["inputs"].as_array_mut().unwrap().insert(0, prior)
            }
            result
        })
        .collect()
}
