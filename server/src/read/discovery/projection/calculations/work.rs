//! Resolve delayed training calls against their own boundary before choosing the
//! most recent comparable suffix. Counts use distinct data partitions, times
//! use one monotonic process, never a sum of peer clocks.
use super::*;
use host::Span;

mod populations;

pub(super) const UNITS: [&str; 9] = [
    "non_padding",
    "slots",
    "padding",
    "supervised",
    "rows",
    "examples",
    "attempted_updates",
    "applied_updates",
    "applied_valid_tokens",
];
const FIELDS: [&str; 7] = [
    "non_padding",
    "slots",
    "padding",
    "supervised",
    "rows",
    "examples",
    "eligible",
];
type Target = (Scope, i64);
type Counts = BTreeMap<&'static str, u128>;
type Batch<'a> = (&'a Observation, Value);

struct Update<'a> {
    boundary: &'a Observation,
    duplicate: bool,
    batches: BTreeMap<(u64, u64), Batch<'a>>,
    reports: BTreeMap<u64, &'a Observation>,
    skip: Vec<&'a Observation>,
    native: Vec<&'a Observation>,
    batch_gap: bool,
    report_gap: bool,
}
impl<'a> Update<'a> {
    fn new(boundary: &'a Observation) -> Self {
        Self {
            boundary,
            duplicate: false,
            batches: BTreeMap::new(),
            reports: BTreeMap::new(),
            skip: vec![],
            native: vec![],
            batch_gap: false,
            report_gap: false,
        }
    }
    fn supported(&self) -> bool {
        let n = self.batches.len() as u64;
        !self.duplicate
            && !self.batch_gap
            && n > 0
            && number(&self.boundary.value()["microbatches"]) == Some(n)
            && self
                .batches
                .keys()
                .map(|&(_, mb)| mb)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .eq(0..n)
    }
    fn groups(&self) -> Option<(bool, u64, u64)> {
        if self.duplicate || self.skip.len() > 1 || self.report_gap {
            return None;
        }
        let mut outcomes = BTreeMap::new();
        let mut complete = self.supported()
            && !self.reports.is_empty()
            && self.batches.keys().all(|(group, _)| self.reports.contains_key(group));
        for (group, report) in &self.reports {
            complete &= self.batches.keys().any(|(g, _)| g == group);
            let group = group_outcomes(report)?;
            complete &= group.complete;
            for (id, skip) in group.outcomes {
                if outcomes.insert(id, skip).is_some_and(|old| old != skip) {
                    return None;
                }
            }
        }
        let skipped = outcomes.values().filter(|v| **v).count() as u64;
        let total = outcomes.len() as u64;
        Some((complete, skipped, total))
    }

    fn outcome(&self) -> Result<Value, &'static str> {
        let (complete, skipped, total) = self.groups().ok_or("conflict")?;
        if !self.reports.is_empty() && !complete {
            return Err("incomplete");
        }
        if let Some(native) = self.skip.first() {
            let d = outcomes::decision(native);
            match d["application"].as_str() {
                Some("applied") if skipped == 0 => (),
                Some("skipped") if skipped == total => (),
                Some("partial")
                    if total == 0 || number(&d["of"]) == Some(total) && number(&d["skipped"]) == Some(skipped) => {}
                Some("unknown") => return Err("unknown"),
                _ => return Err("conflict"),
            }
            return Ok(d);
        }
        if !complete {
            return Err("incomplete");
        }
        Ok(if skipped == total {
            json!({"application":"skipped","reporter":"optimizer"})
        } else if skipped == 0 {
            json!({"application":"applied","reporter":"optimizer"})
        } else {
            json!({"application":"partial","reporter":"optimizer","skipped":skipped,"of":total})
        })
    }

    fn decision(&self) -> Option<bool> {
        Some(self.outcome().ok()?["application"] == "applied")
    }
    fn references(&self) -> Vec<Value> {
        std::iter::once(self.boundary)
            .chain(self.skip.iter().copied())
            .chain(self.batches.values().map(|(r, _)| *r))
            .chain(self.reports.values().copied())
            .map(Observation::reference)
            .collect()
    }
    fn native_ms(&self) -> Option<f64> {
        let [r] = self.native.as_slice() else { return None };
        r.value()
            .as_f64()
            .map(|s| s * 1000.)
            .filter(|n| *n > 0. && n.is_finite())
    }
}

struct Group {
    complete: bool,
    outcomes: BTreeMap<u64, bool>,
    owners: BTreeSet<u64>,
    rates: BTreeMap<u64, (u64, u64)>,
}

fn group_outcomes(report: &Observation) -> Option<Group> {
    let (header, rows) = report.value().as_array()?.split_first()?;
    let mut outcomes = BTreeMap::new();
    let mut reported = BTreeSet::new();
    let mut indices = BTreeMap::new();
    let mut rates = BTreeSet::new();
    for row in rows {
        let id = number(&row["optimizer"])?;
        if let Some(index) = row.get("rate_index") {
            let pair = (id, number(&row["group_id"])?);
            if row.as_object()?.len() != 3 || indices.insert(number(index)?, pair).is_some() || !rates.insert(pair) {
                return None;
            }
            continue;
        }
        if !indices.is_empty()
            || row.get("group_id").is_some()
            || !reported.insert(id)
            || number(&row["reporter"]).is_some_and(|n| n > 2)
            || row.get("cause_id").is_some() && row["skipped"] != true
        {
            return None;
        }
        if let Some(skip) = row["skipped"].as_bool() {
            outcomes.insert(id, skip);
        }
    }
    let expected = number(&header["expected_optimizers"]);
    let mut owners = reported;
    owners.extend(rates.iter().map(|(id, _)| *id));
    if expected.is_some_and(|n| n < owners.len() as u64) {
        return None;
    }

    Some(Group {
        complete: !outcomes.is_empty() && expected == Some(outcomes.len() as u64),
        outcomes,
        owners,
        rates: indices,
    })
}

fn numeric(header: &Value, counts: &str, flags: &str) -> bool {
    header.as_object().is_some_and(|m| {
        m.iter().all(|(k, v)| {
            if flags.split_ascii_whitespace().any(|s| s == k) {
                v.is_boolean()
            } else if k == "ignore_index" && counts.contains("ignore_index") {
                v.as_i64().is_some() || v.as_str().is_some_and(|s| s.parse::<i64>().is_ok())
            } else if matches!(k.as_str(), "weight" | "uncertainty") && counts.contains(k.as_str()) {
                v.is_number() || number(v).is_some()
            } else {
                counts.split_ascii_whitespace().any(|s| s == k) && number(v).is_some()
            }
        })
    })
}

fn batch(header: &Value, details: &[Value]) -> Option<Value> {
    if header["consumed"]!=true||header["dropped"]==true||header["pending"]==true||
        !numeric(header,"observed_step group mb loader batch origin_pass dataset split revision window data_mb epoch plan partition shard rows examples sequences slots padding non_padding eligible supervised masked unknown_source ignore_index weight",
            "consumed carried dropped pending packed boundaries shifted caller_shifted loss_mask"){return None}
    let get = |k: &str| number(&header[k]);
    if header["carried"] == true && draw(header).is_none() {
        return None;
    }
    let slots = get("slots");
    let pad = get("padding");
    let mut capacity = slots.unwrap_or(i64::MAX as u64).checked_sub(pad.unwrap_or(0))?;
    let mut out = header.clone();
    let tokens = get("non_padding");
    if let Some(n) = tokens {
        if n > capacity || slots.is_some() && pad.is_some() && n != capacity {
            return None;
        }
        capacity = n;
    } else if slots.is_some() && pad.is_some() {
        out["non_padding"] = json!(capacity)
    }
    let seq = get("sequences");
    if get("rows") == Some(0) {
        if [slots, pad, tokens, seq].into_iter().flatten().any(|n| n > 0) {
            return None;
        }
        capacity = 0
    }
    if header["boundaries"] == true {
        if seq == Some(0) {
            if tokens.is_some_and(|n| n > 0) || slots.is_some() && pad.is_some() && capacity > 0 {
                return None;
            }
            capacity = 0
        }
        if seq.is_some_and(|n| n > capacity) {
            return None;
        }
        if header["shifted"] == true && capacity > 0 {
            capacity = capacity.checked_sub(seq.unwrap_or(1))?
        }
    }
    let (train, masked, eligible) = (get("supervised"), get("masked"), get("eligible"));
    let counted = train.unwrap_or(0) + masked.unwrap_or(0);
    if counted > eligible.unwrap_or(counted)
        || eligible.unwrap_or(counted) > capacity
        || train.is_some() && masked.is_some() && eligible.is_some_and(|n| n != counted)
        || header.get("caller_shifted").is_some() && header["shifted"] != true
    {
        return None;
    }
    let (mut sources, mut lengths) = (BTreeSet::new(), BTreeSet::new());
    let (mut mass, mut sequences, mut size) = (0u64, 0u64, 0u64);
    for d in details {
        if let Some(source) = number(&d["source_id"]) {
            if !numeric(d, "source_id non_padding", "") || !sources.insert(source) {
                return None;
            }
            mass = mass.checked_add(number(&d["non_padding"])?)?;
        } else {
            let length = number(&d["length"])?;
            if length == 0 || !numeric(d, "length sequences", "") || !lengths.insert(length) {
                return None;
            }
            let n = number(&d["sequences"])?;
            sequences = sequences.checked_add(n)?;
            size = size.checked_add(length.checked_mul(n)?)?;
        }
    }
    if (!sources.is_empty() || get("unknown_source").is_some())
        && Some(mass.checked_add(get("unknown_source")?)?) != tokens
        || !lengths.is_empty() && (header["boundaries"] != true || seq != Some(sequences) || tokens != Some(size))
    {
        return None;
    }
    Some(out)
}

fn same_batch(a: &Value, b: &Value) -> bool {
    let (a, b) = (a.as_array().unwrap(), b.as_array().unwrap());
    a.len() == b.len() && a[0] == b[0] && a[1..].iter().all(|d| b[1..].contains(d))
}

fn draw(f: &Value) -> Option<(u64, u64, u64)> {
    Some((number(&f["loader"])?, number(&f["batch"])?, number(&f["origin_pass"])?))
}

fn updates<'a>(
    rows: &'a [Observation],
    run: &Run,
    rejected: &mut Vec<(&'a Observation, i64, &'static str)>,
) -> BTreeMap<Target, Update<'a>> {
    let mut map = BTreeMap::new();
    for r in rows.iter().filter(|r| r.name() == "boundary") {
        map.entry((r.scope, r.step))
            .and_modify(|u: &mut Update| u.duplicate = true)
            .or_insert_with(|| Update::new(r));
    }
    let (mut lost, mut reports) = (BTreeSet::new(), BTreeSet::new());
    let mut disputed = BTreeSet::new();
    let mut conflicting_groups = BTreeSet::new();
    let mut draws = BTreeMap::<_, Vec<&Value>>::new();
    for r in rows {
        let v = r.value();
        match r.name() {
            "step_skipped" | "step_time" => {
                if let Some(u) = map.get_mut(&(r.scope, r.step)) {
                    if r.name() == "step_skipped" {
                        u.skip.push(r)
                    } else {
                        u.native.push(r)
                    }
                }
            }
            "measurements" | "extra_json" => {
                lost.insert(r.scope);
                reports.insert(r.scope);
            }
            "microbatch" | "update" => {
                let work = r.name() == "microbatch";
                let missing = if work { &mut lost } else { &mut reports };
                let Some((f, details)) = v
                    .as_array()
                    .filter(|a| a.len() <= 32 && r.usable() && r.descriptor["kind"] == "calls")
                    .and_then(|a| a.split_first())
                else {
                    missing.insert(r.scope);
                    rejected.push((r, r.step, "invalid"));
                    continue;
                };
                if work {
                    if let Some(id) = draw(f) {
                        draws.entry((r.scope, id)).or_default().push(f)
                    }
                    if f["consumed"] == false
                        && draw(f).is_some()
                        && details.is_empty()
                        && !(f["pending"] == true && f["dropped"] == true)
                    {
                        continue;
                    }
                }
                let (Some(step), Some(group)) = (number(&f["observed_step"]), number(&f["group"])) else {
                    missing.insert(r.scope);
                    rejected.push((r, r.step, "invalid"));
                    continue;
                };
                let Some(u) = map.get_mut(&(r.scope, step as i64)) else {
                    missing.insert(r.scope);
                    rejected.push((r, step as i64, "missing_boundary"));
                    continue;
                };
                if work {
                    let (Some(mb), Some(data)) = (number(&f["mb"]), batch(f, details)) else {
                        u.batch_gap = true;
                        rejected.push((r, step as i64, "invalid"));
                        continue;
                    };
                    let id = (r.scope, step, group, mb);
                    if disputed.contains(&id) {
                        rejected.push((r, step as i64, "conflict"));
                    } else if let Some((prev, _)) = u.batches.get(&(group, mb)) {
                        if !same_batch(prev.value(), v) {
                            u.batch_gap = true;
                            disputed.insert(id);
                            rejected.push((prev, step as i64, "conflict"));
                            rejected.push((r, step as i64, "conflict"));
                            u.batches.remove(&(group, mb));
                        }
                    } else {
                        u.batches.insert((group, mb), (r, data));
                    }
                } else if !numeric(
                    f,
                    "observed_step group expected_contributions expected_optimizers",
                    "scale_before flushed",
                ) || details
                    .iter()
                    .any(|d| !numeric(d, "optimizer reporter cause_id rate_index group_id", "skipped"))
                {
                    u.report_gap = true;
                    rejected.push((r, step as i64, "invalid"));
                } else if conflicting_groups.contains(&(r.scope, step, group))
                    || u.reports.insert(group, r).is_some_and(|prev| prev.value() != v)
                {
                    conflicting_groups.insert((r.scope, step, group));
                    u.reports.remove(&group);
                    u.report_gap = true;
                    rejected.push((r, step as i64, "conflict"));
                }
            }
            _ => (),
        }
    }
    for ((scope, _), claims) in draws {
        if claims.iter().any(|f| f["carried"] == true || f["dropped"] == true) {
            for f in &claims {
                if f["consumed"] != true {
                    continue;
                }
                let Some(step) = number(&f["observed_step"]) else {
                    continue;
                };
                let conflict = claims.iter().any(|g| {
                    let overlap = ["dataset", "revision", "split", "partition", "shard"]
                        .iter()
                        .all(|k| f[k].is_null() || g[k].is_null() || f[k] == g[k]);
                    overlap
                        && (g["dropped"] == true
                            || g["consumed"] == true
                                && (g["carried"] == true || f["carried"] == true)
                                && (f["observed_step"] != g["observed_step"] || f["group"] != g["group"]))
                });
                if conflict {
                    if let Some(u) = map.get_mut(&(scope, step as i64)) {
                        u.batch_gap = true
                    }
                }
            }
        }
    }
    for ((scope, _), u) in &mut map {
        u.batch_gap |= lost.contains(scope) || gaps(run, *scope);
        u.report_gap |= reports.contains(scope) || gaps(run, *scope);
    }
    map
}

fn sum(members: &[&Value], field: &str) -> Option<u128> {
    if members.is_empty() {
        return None;
    }
    members.iter().map(|f| number(&f[field]).map(u128::from)).sum()
}

fn targets(f: &Value) -> bool {
    f["shifted"].is_boolean()
        && (f["loss_mask"] == true || f.get("ignore_index").is_some())
        && (f["packed"] == false || f["boundaries"] == true)
}

fn batch_totals(map: &BTreeMap<Target, Update>, q: &Request) -> Vec<Value> {
    let mut result = vec![];
    for ((_, step), u) in map.iter().filter(|((_, step), _)| q.contains(*step)) {
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for ((group, _), (r, f)) in &u.batches {
            groups.entry(group).or_default().push((*r, f))
        }
        for (group, members) in groups {
            let fields = members.iter().map(|(_, v)| *v).collect::<Vec<_>>();
            let mut out = json!({"group":group.to_string(),"microbatches":members.len().to_string(),"observed":{}});
            let mut incomplete = !u.supported();
            for k in FIELDS {
                let values = fields.iter().filter_map(|f| number(&f[k])).collect::<Vec<_>>();
                out[k] = json!(sum(&fields, k).map(|n| n.to_string()));
                if !values.is_empty() && values.len() < members.len() {
                    out["observed"][k] = json!({"total":values.iter().copied().map(u128::from).sum::<u128>().to_string(),"count":values.len()});
                    incomplete = true;
                }
                if k == "supervised" {
                    out["min_supervised"] = json!(values.iter().min().map(|n| n.to_string()));
                    out["max_supervised"] = json!(values.iter().max().map(|n| n.to_string()));
                }
            }
            let policy = fields.iter().all(|f| {
                targets(f)
                    && [
                        "ignore_index",
                        "loss_mask",
                        "shifted",
                        "caller_shifted",
                        "boundaries",
                        "packed",
                    ]
                    .iter()
                    .all(|k| f[k] == fields[0][k])
            });
            out["supervised_percent"] = json!(sum(&fields, "supervised")
                .zip(sum(&fields, "eligible"))
                .filter(|(_, d)| *d > 0 && policy && u.supported())
                .map(|(n, d)| ((n * 10000 + d / 2) / d) as f64 / 100.));
            let mut item=members[0].0.result("batch_total",out,json!({"slots":"tokens","non_padding":"tokens","padding":"tokens","eligible":"tokens","supervised":"tokens","rows":"rows","examples":"examples","supervised_percent":"%"}),incomplete.then_some("incomplete"));
            item["step"] = json!(step.to_string());
            item["inputs"] = Value::Array(
                std::iter::once(u.boundary.reference())
                    .chain(members.iter().map(|(r, _)| r.reference()))
                    .collect(),
            );
            result.push(item)
        }
    }
    result.sort_by_key(|v| number(&v["step"]));
    result
}

fn signature(v: &Value, fields: &str) -> String {
    Value::Array(fields.split_ascii_whitespace().map(|k| v[k].clone()).collect()).to_string()
}

fn consumption(peers: &[&Update], world: usize) -> (Counts, BTreeSet<String>) {
    let mut counts = Counts::new();
    let mut regime = BTreeSet::new();
    if !peers.iter().all(|u| u.supported()) {
        return (counts, regime);
    }
    let mut seen = BTreeMap::new();
    let mut uncertain = BTreeSet::new();
    let mut scope = None;
    let mut members = vec![];
    for u in peers {
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for (_, f) in u.batches.values() {
            if world > 1 {
                if [
                    "dataset",
                    "split",
                    "revision",
                    "window",
                    "partition",
                    "loader",
                    "batch",
                    "origin_pass",
                ]
                .iter()
                .any(|k| number(&f[k]).is_none())
                {
                    return (counts, BTreeSet::new());
                }
                let key = signature(f, "dataset split revision window");
                if scope.replace(key.clone()).is_some_and(|old| old != key) {
                    return (counts, BTreeSet::new());
                }
            }
            groups.entry(number(&f["partition"])).or_default().push(f);
        }
        for (id, rows) in groups {
            if world > 1 {
                let digest=rows.iter().map(|f|signature(f,"loader batch origin_pass group mb slots padding non_padding eligible supervised masked boundaries shifted caller_shifted packed shard ignore_index loss_mask plan")).collect::<Vec<_>>();
                let values = |name: &str| rows.iter().map(|f| number(&f[name])).collect::<Vec<_>>();
                let current = (digest, values("rows"), values("examples"));
                if let Some(prior) = seen.insert(id, current.clone()) {
                    if prior.0 != current.0 {
                        return (counts, BTreeSet::new());
                    }
                    if prior.1 != current.1 {
                        uncertain.insert("rows");
                    }
                    if prior.2 != current.2 {
                        uncertain.insert("examples");
                    }
                    continue;
                }
            }
            for f in rows {
                regime.insert(signature(f, "dataset revision split partition plan"));
                members.push(f)
            }
        }
    }
    for k in &UNITS[..6] {
        if !uncertain.contains(k) {
            if let Some(n) = sum(&members, k) {
                counts.insert(*k, n);
            }
        }
    }
    (counts, regime)
}

struct Step {
    step: i64,
    start: u64,
    end: u64,
    counts: Counts,
    entry: Value,
}
fn timing(mut values: Vec<f64>, source: &str) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    json!({"source":source,"count":n,"p50_ms":values[n.div_ceil(2)-1],"p95_ms":values[(n*95).div_ceil(100)-1]})
}

type Times<'a> = BTreeMap<Target, Vec<&'a Span<'a>>>;
fn span<'a>(u: &Update, times: &Times<'a>) -> Option<&'a Span<'a>> {
    let [s] = times.get(&(u.boundary.scope, u.boundary.step))?.as_slice() else {
        return None;
    };
    (s.reason.is_none() && s.interval().is_some_and(|(a, b)| a < b)).then_some(*s)
}

fn spread(
    peers: &[&Update],
    times: &Times,
    launches: &BTreeMap<Scope, (&str, usize)>,
    world: usize,
    fallback: Option<Scope>,
    refs: &mut Vec<Value>,
) -> Value {
    let launch = launches.get(&peers[0].boundary.scope);
    let mut explicit = vec![];
    let mut recorded = vec![];
    for u in peers {
        let rank = u.boundary.scope.rank;
        if rank as usize >= world || launch.is_none() || launch != launches.get(&u.boundary.scope) {
            continue;
        }
        if let Some(clock) = span(u, times) {
            let (a, b) = clock.interval().unwrap();
            explicit.push((rank, (b - a) as f64 / 1e6, clock.rows.as_slice()))
        }
        if let Some(ms) = u.native_ms() {
            recorded.push((rank, ms, u.native.as_slice()))
        }
    }
    let (source, chosen) = if explicit.len() >= 2 || explicit.len() == 1 && recorded.len() < 2 {
        ("span", explicit)
    } else {
        ("step_time", recorded)
    };
    // Work steps already link peer spans. Without a window the local
    // timing fallback links both the native reading and any local span.
    if source == "step_time" || fallback.is_some() {
        refs.extend(
            chosen
                .iter()
                .flat_map(|t| t.2.iter())
                .filter(|r| Some(r.scope) != fallback)
                .map(|r| r.reference()),
        );
    }
    let low = chosen.iter().map(|t| t.1).min_by(f64::total_cmp);
    let high = chosen.iter().map(|t| t.1).max_by(f64::total_cmp);
    json!({"step":peers[0].boundary.step.to_string(),"source":source,"ranks":chosen.iter().map(|t|t.0).collect::<Vec<_>>(),
        "min_ms":low,"max_ms":high,"percent":low.zip(high).filter(|_|chosen.len()>=2).map(|(l,h)|100.*(h-l)/h)})
}

// Both halves use the elapsed clock, including any gap immediately
// before the midpoint in the first half.
fn forecast_rates(steps: &[Step], unit: &str, total: Option<u128>) -> Result<[f64; 2], &'static str> {
    if steps.len() < 10 {
        return Err("insufficient_history");
    }
    let n = total.ok_or("missing_input")?;
    if n == 0 {
        return Err("zero_rate");
    }
    let mid = steps.len() / 2;
    let split = steps[mid].start;
    let first = steps[..mid].iter().map(|s| s.counts[unit]).sum::<u128>();
    Ok([
        first as f64 * 1e9 / (split - steps[0].start) as f64,
        (n - first) as f64 * 1e9 / (steps.last().unwrap().end - split) as f64,
    ])
}

fn rates(rows: &[Observation], run: &Run, q: &Request, map: &BTreeMap<Target, Update>) -> Vec<Value> {
    let (spans, _, _) = host::spans(rows, run);
    let mut times = Times::new();
    for s in spans.iter().filter(|s| s.phase == "step") {
        if let Some(step) = s.step {
            times.entry((s.scope.unwrap(), step as i64)).or_default().push(s)
        }
    }
    let order = run.training_attempts();
    let mut latest = BTreeMap::<i32, (usize, Scope)>::new();
    for (scope, _) in map.keys().filter(|(_, step)| q.contains(*step)) {
        let pos = order.get(scope).map_or(0, |t| t.0);
        let current = latest.entry(scope.rank).or_insert((pos, *scope));
        if pos > current.0 {
            *current = (pos, *scope)
        }
    }
    let reference = q.rank.unwrap_or(0);
    let Some((_, basis)) = latest.get(&reference).or_else(|| latest.values().next()) else {
        return vec![];
    };
    let mut by_step = BTreeMap::<_, Vec<_>>::new();
    let mut sizes = BTreeSet::new();
    let launches = launches(rows, run);
    let mut invalid = false;
    for ((scope, step), u) in map {
        if latest.get(&scope.rank).is_none_or(|t| t.1 != *scope) {
            continue;
        }
        let v = u.boundary.value();
        invalid |= u.duplicate || v.get("phase").is_some_and(|p| p != "train") || gaps(run, *scope);
        if let Some(size) = number(&v["batch_plan"]["world_size"]) {
            sizes.insert(size as usize);
        }
        if q.contains(*step) {
            by_step.entry(*step).or_default().push(u)
        }
    }
    let declared = sizes.first().copied();
    let local = q.rank.is_some() || declared.is_none();
    let world = if q.rank.is_some() { 1 } else { declared.unwrap_or(1) };
    let current = !invalid
        && sizes.len() <= 1
        && latest.len() == world
        && world > 0
        && (q.rank.is_some() || latest.keys().copied().eq(0..world as i32));
    let mut steps = Vec::<Step>::new();
    let mut clock = None;
    let mut layout = None;
    let mut untimed = None;
    let strings = |counts: &Counts| {
        counts
            .iter()
            .map(|(k, n)| (*k, n.to_string()))
            .collect::<BTreeMap<_, _>>()
    };
    for (&step, peers) in by_step.iter().rev().take(100) {
        if !current || peers.len() != world {
            break;
        }
        let first = peers[0];
        let launch = launches.get(&first.boundary.scope);
        if world > 1 && (launch.is_none() || peers.iter().any(|u| launches.get(&u.boundary.scope) != launch)) {
            break;
        }
        let (mut counts, regime) = consumption(peers, world);
        let Some(s) = span(first, &times) else {
            if steps.is_empty() && !counts.is_empty() {
                untimed = Some(strings(&counts))
            }
            break;
        };
        let (start, end) = s.interval().unwrap();
        if *clock.get_or_insert(s.process) != s.process
            || steps
                .last()
                .is_some_and(|next| end > next.start || step.checked_add(1) != Some(next.step))
            || layout.replace(regime.clone()).is_some_and(|prev| prev != regime)
        {
            break;
        }
        counts.insert("attempted_updates", 1);
        if let Some(applied) = first
            .decision()
            .filter(|n| peers.iter().all(|u| u.decision() == Some(*n)))
        {
            counts.insert("applied_updates", applied as u128);
            if let Some(&tokens) = counts.get("non_padding") {
                counts.insert("applied_valid_tokens", if applied { tokens } else { 0 });
            }
        }
        let mut entry=first.boundary.result("work_step",json!({"start_ns":start.to_string(),"end_ns":end.to_string(),"counts":strings(&counts)}),
            json!({"start_ns":"ns","end_ns":"ns","non_padding":"tokens","applied_valid_tokens":"tokens","attempted_updates":"updates","applied_updates":"updates"}),
            (counts.len()!=UNITS.len()).then_some("missing_totals"));
        entry["inputs"] = Value::Array(
            peers
                .iter()
                .flat_map(|u| u.references())
                .chain(
                    peers
                        .iter()
                        .filter_map(|u| span(u, &times))
                        .flat_map(|s| s.rows.iter().map(|r| r.reference())),
                )
                .collect(),
        );
        steps.push(Step {
            step,
            start,
            end,
            counts,
            entry,
        });
    }
    steps.reverse();
    let mut recent: Vec<_> = by_step
        .values()
        .rev()
        .filter_map(|peers| peers.iter().find(|u| u.boundary.scope == *basis))
        .take(100)
        .copied()
        .collect();
    let last = recent[0].boundary;
    recent.reverse();
    let timing = if !steps.is_empty() {
        timing(steps.iter().map(|s| (s.end - s.start) as f64 / 1e6).collect(), "span")
    } else {
        let explicit = recent.iter().rev().filter_map(|u| span(u, &times)).collect::<Vec<_>>();
        if let Some(s) = explicit.first() {
            timing(
                explicit
                    .iter()
                    .take_while(|other| other.process == s.process)
                    .filter_map(|s| s.interval().map(|(a, b)| (b - a) as f64 / 1e6))
                    .collect(),
                "span",
            )
        } else {
            timing(recent.iter().filter_map(|u| u.native_ms()).collect(), "step_time")
        }
    };
    let mut spread_rows = vec![];
    let mut refs = vec![];
    if world > 1 {
        for (&step, peers) in by_step.iter().rev().take(100) {
            if steps.is_empty() || steps.first().is_some_and(|s| s.step <= step) {
                spread_rows.push(spread(
                    peers,
                    &times,
                    &launches,
                    world,
                    steps.is_empty().then_some(*basis),
                    &mut refs,
                ))
            }
        }
        spread_rows.reverse();
    }
    let mut out = json!({"scope":if local{"rank"}else{"job"},"world_size":declared,"attempts":latest.values().map(|(_,s)|json!({"rank":s.rank,"attempt":s.attempt.to_string()})).collect::<Vec<_>>(),
        "process":clock.map(|n|n.to_string()),"first_step":steps.first().map(|s|s.step.to_string()),"last_step":steps.last().map(|s|s.step.to_string()),"count":steps.len(),
        "timing":timing,"spread":spread_rows,"rates":[],"elapsed_ns":null,"timed_ns":null,"between_ns":null,"untimed_counts":untimed,
        "if_pauses_confirmed":{"status":"unavailable","reason":"missing_interval","active_ns":null,"paused_ns":null}});
    let missing = if current {
        "missing_interval"
    } else {
        "incomplete_scope"
    };
    let mut reason = Some(missing);
    let mut selected = (None, Err(missing));
    if let Some((first, end)) = steps.first().zip(steps.last()) {
        let elapsed = end.end - first.start;
        let timed = steps.iter().map(|s| s.end - s.start).sum::<u64>();
        let mut pauses = vec![];
        let mut known = true;
        for s in spans.iter().filter(|s| {
            s.scope == Some(*basis) && Some(s.process) == clock && matches!(s.phase, "pause" | "evaluation")
        }) {
            if s.start.is_some_and(|a| a >= end.end) || s.end.is_some_and(|b| b <= first.start) {
                continue;
            }
            refs.extend(s.rows.iter().map(|r| r.reference()));
            if let Some(pair) = s.interval() {
                pauses.push(pair)
            } else {
                known = false
            }
        }
        let excluded = host::union(pauses.clone());
        pauses.extend(steps.iter().map(|s| (s.start, s.end)));
        let active = host::union(pauses) - excluded;
        out["elapsed_ns"] = json!(elapsed.to_string());
        out["timed_ns"] = json!(timed.to_string());
        out["between_ns"] = json!((elapsed - timed).to_string());
        out["if_pauses_confirmed"] = json!({"status":if !known||active==0{"unavailable"}else{"available"},"reason":if !known{Some("unknown_pauses")}else if active==0{Some("no_active_time")}else{None},
            "paused_ns":known.then(||(timed-active).to_string()),"active_ns":known.then(||active.to_string())});
        let mut totals = vec![];
        for unit in UNITS {
            let n = steps.iter().map(|s| s.counts.get(unit).copied()).sum::<Option<u128>>();
            let rate = n.map(|n| n as f64 * 1e9 / elapsed as f64);
            let halves = forecast_rates(&steps, unit, n);
            if q.forecast.is_some_and(|(requested, _)| requested == unit) {
                selected = (rate, halves);
            }
            totals.push(json!({"unit":unit,"total":n.map(|n|n.to_string()),"elapsed_per_second":rate,
                "half_rates":halves.ok(),"forecast_reason":halves.err(),
                "active_per_second_if_confirmed":n.filter(|_|known&&active>0).map(|n|n as f64*1e9/active as f64),"reason":n.is_none().then_some("missing_input")}));
        }
        reason = if !known {
            Some("unknown_pauses")
        } else if totals.iter().any(|v| v["total"].is_null()) {
            Some("missing_totals")
        } else {
            None
        };
        out["rates"] = Value::Array(totals);
    } else {
        for u in recent {
            refs.extend(u.references());
            refs.extend(u.native.iter().map(|r| r.reference()));
            if let Some(s) = span(u, &times) {
                refs.extend(s.rows.iter().map(|r| r.reference()))
            }
        }
    }
    let mut units = json!({"elapsed_ns":"ns","timed_ns":"ns","between_ns":"ns","active_ns":"ns","paused_ns":"ns","timing":"ms","spread":"%","rates":"units/s","half_rates":"units/s"});
    if let Some((unit, remaining)) = q.forecast {
        let (rate, halves) = selected;
        let seconds = halves.ok().and(rate).map(|v| remaining as f64 / v);
        reason = halves.err().or(reason);
        units["remaining"] = json!(match unit {
            "attempted_updates" | "applied_updates" => "updates",
            "rows" | "examples" => unit,
            _ => "tokens",
        });
        units["seconds"] = json!("s");
        out["forecast"] = json!({"work_unit":unit,"remaining":remaining.to_string(),"assume_stable":true,
            "status":if seconds.is_some(){"conditional"}else{"unavailable"},"reason":halves.err(),
            "seconds":seconds,"elapsed_per_second":rate,"half_rates":halves.ok()});
    }
    let mut summary = last.result("work_rates", out, units, reason);
    summary["inputs"] = Value::Array(refs);
    steps
        .into_iter()
        .map(|s| s.entry)
        .chain(std::iter::once(summary))
        .collect()
}

fn optimizer(rows: &[Observation], map: &BTreeMap<Target, Update>, q: &Request) -> Vec<Value> {
    let mut results = Vec::new();
    let mut positions = BTreeMap::new();
    for row in rows
        .iter()
        .filter(|r| q.contains(r.step) && matches!(r.name(), "step_skipped" | "boundary"))
    {
        let Some(u) = map.get(&(row.scope, row.step)) else {
            continue;
        };
        let native = row.name() == "step_skipped";
        if !native && (!u.skip.is_empty() || u.reports.is_empty() || !std::ptr::eq(row, u.boundary)) {
            continue;
        }
        let (value, reason) = match u.outcome() {
            Ok(out) => (out, None),
            Err(reason) => {
                let mut out = json!({"application":"unknown"});
                if native {
                    out["native"] = outcomes::decision(row)
                }
                (out, Some(reason))
            }
        };
        let mut result = row.result(
            "optimizer",
            value,
            json!({"skipped":"optimizers","of":"optimizers"}),
            reason,
        );
        if !u.reports.is_empty() {
            result["inputs"] = Value::Array(u.references())
        }
        positions.insert((row.scope, row.step), results.len());
        results.push(result)
    }
    summarize(rows, map, q, &positions, &mut results);
    results
}

#[derive(Default)]
struct CountsByOutcome {
    applied: usize,
    skipped: usize,
    partial: usize,
    unknown: usize,
}
impl CountsByOutcome {
    fn total(&self) -> usize {
        self.applied + self.skipped + self.partial + self.unknown
    }
}

fn scaler(u: &Update, value: &mut Value, streak: &mut usize) {
    if value["application"] == "unknown" {
        *streak = 0;
        return;
    }
    let [reading] = u.skip.as_slice() else { return };
    let metadata = &reading.item["update"];
    if metadata["step_skipped_from"] == "optimizer" {
        return;
    }
    let other = matches!(metadata["step_skipped_by"].as_str(), Some("caller" | "optimizer"));
    if other && metadata["scaler_applied"] != true {
        return;
    }
    let application = if other {
        "applied"
    } else {
        value["application"].as_str().unwrap()
    };
    *streak = if application == "skipped" { *streak + 1 } else { 0 };
    value["scaler"] = json!({"application":application,"consecutive_skips":*streak});
}

type Pair = (u64, u64);

#[derive(Default)]
struct Mappings<'a> {
    by_index: BTreeMap<u64, Option<(Pair, &'a Observation)>>,
    by_group: BTreeMap<Pair, u64>,
}
impl<'a> Mappings<'a> {
    fn add(&mut self, index: u64, pair: Pair, report: &'a Observation) {
        if let Some(other) = self.by_group.insert(pair, index).filter(|i| *i != index) {
            self.by_index.insert(other, None);
            self.by_index.insert(index, None);
        } else {
            let claim = self.by_index.entry(index).or_insert(Some((pair, report)));
            if claim.is_some_and(|(prior, _)| prior != pair) {
                *claim = None;
            }
        }
    }
    fn resolve(&self, r: &Observation, invalid: bool) -> Value {
        let claim = number(&r.descriptor["entity"]).and_then(|n| self.by_index.get(&n));
        if r.item["status"] != "available" {
            return rate_group(r, None, "unreadable");
        }
        if invalid || matches!(claim, Some(None)) {
            return rate_group(r, None, "conflict");
        }
        rate_group(r, claim.copied().flatten(), "missing_input")
    }
}

fn rate_group(r: &Observation, claim: Option<(Pair, &Observation)>, reason: &str) -> Value {
    let value = json!({"rate_index":r.descriptor["entity"],"group_support":if claim.is_some(){"assigned"}else{"unassigned"},
        "optimizer":claim.map(|((id,_),_)|id.to_string()),"group_id":claim.map(|((_,id),_)|id.to_string())});
    let mut result = r.result("rate_group", value, json!({}), claim.is_none().then_some(reason));
    if let Some((_, report)) = claim {
        result["inputs"] = json!([r.reference(), report.reference()]);
    }
    result
}

// Each unambiguous boundary contributes once. Group reports describe their
// own members, independently of whether the update was verified.
fn summarize(
    rows: &[Observation],
    map: &BTreeMap<Target, Update>,
    q: &Request,
    positions: &BTreeMap<Target, usize>,
    results: &mut Vec<Value>,
) {
    let mut rates = BTreeMap::<_, Vec<_>>::new();
    for r in rows.iter().filter(|r| r.name() == "lr" && q.contains(r.step)) {
        rates.entry((r.scope, r.step)).or_default().push(r);
    }
    let mut scopes = BTreeMap::<_, Vec<_>>::new();
    for (&(scope, step), u) in map {
        if q.contains(step) {
            scopes.entry(scope).or_default().push((step, u));
        }
    }
    for (scope, rows) in scopes {
        let mut updates = CountsByOutcome::default();
        let mut groups = CountsByOutcome::default();
        let mut owner = None;
        let mut incomplete = false;
        let mut ambiguous = 0;
        let mut streak = 0;
        let mut members = BTreeMap::<u64, (usize, usize)>::new();
        for &(step, u) in &rows {
            let measured = rates.remove(&(scope, step)).unwrap_or_default();
            if u.duplicate {
                ambiguous += 1;
                streak = 0;
                for r in measured {
                    results.push(rate_group(r, None, "conflict"));
                }
                continue;
            }
            let known_update = if let Some(&at) = positions.get(&(scope, step)) {
                owner = Some(at);
                match results[at]["value"]["application"].as_str() {
                    Some("applied") => updates.applied += 1,
                    Some("skipped") => updates.skipped += 1,
                    Some("partial") => updates.partial += 1,
                    _ => updates.unknown += 1,
                }
                let value = &mut results[at]["value"];
                scaler(u, value, &mut streak);
                value["application"] != "unknown"
            } else {
                updates.unknown += 1;
                streak = 0;
                false
            };
            let mut invalid = u.report_gap;
            let mut decisions = BTreeMap::new();
            let mut mappings = Mappings::default();
            for &report in u.reports.values() {
                let Some(group) = group_outcomes(report) else {
                    invalid = true;
                    continue;
                };
                if !group.complete {
                    groups.unknown += 1
                } else if group.outcomes.values().all(|s| *s) {
                    groups.skipped += 1
                } else if group.outcomes.values().any(|s| *s) {
                    groups.partial += 1
                } else {
                    groups.applied += 1
                }
                for id in group.owners {
                    members.entry(id).or_default();
                }
                if known_update {
                    decisions.extend(group.outcomes);
                }
                for (index, pair) in group.rates {
                    mappings.add(index, pair, report);
                }
            }
            incomplete |= invalid;
            for (id, skipped) in decisions {
                let stats = members.get_mut(&id).unwrap();
                stats.0 += 1;
                stats.1 += usize::from(skipped);
            }
            for r in measured {
                results.push(mappings.resolve(r, invalid));
            }
        }
        let &(last, u) = rows.last().unwrap();
        incomplete |= updates.unknown > 0 || groups.unknown > 0 || ambiguous > 0;
        let reason = if ambiguous > 0 { "ambiguous" } else { "incomplete" };
        let fractions = members
            .into_iter()
            .map(|(optimizer, (known, skipped))| {
                let share = (known > 0).then(|| 100. * skipped as f64 / known as f64);
                json!({"optimizer":optimizer.to_string(),"known":known,"skipped":skipped,
                "excluded":updates.total()-known,"share_percent":share})
            })
            .collect::<Vec<_>>();
        let mut window = json!({"first_step":rows[0].0.to_string(),"last_step":last.to_string(),"ambiguous":ambiguous,
            "attempted":updates.total(),"applied":updates.applied,"skipped":updates.skipped,"partial":updates.partial,"unknown":updates.unknown,
            "status":if incomplete{"partial"}else{"available"},"reason":incomplete.then_some(reason),
            "reported_groups":{"groups":groups.total(),"none_skipped":groups.applied,"all_skipped":groups.skipped,
                "some_skipped":groups.partial,"unknown":groups.unknown}});
        let item = match owner {
            Some(at) => &mut results[at],
            None => {
                results.push(u.boundary.result(
                    "optimizer_window",
                    json!({}),
                    json!({}),
                    Some(if ambiguous > 0 { reason } else { "missing_input" }),
                ));
                results.last_mut().unwrap()
            }
        };
        item["units"]["window"] = json!({"attempted":"updates","reported_groups":"groups","share_percent":"%"});
        let parts = fractions.len().div_ceil(2048);
        window["optimizer_rates"] = json!(&fractions[..fractions.len().min(2048)]);
        if parts > 1 {
            window["parts"] = json!(parts);
            window["part"] = json!(1);
        }
        item["value"]["window"] = window;
        if incomplete && item["status"] == "available" {
            item["status"] = json!("partial");
            item["reason"] = json!(reason);
        }
        for (i, chunk) in fractions.chunks(2048).enumerate().skip(1) {
            results.push(u.boundary.result(
                "optimizer_rates",
                json!({"part":i+1,"parts":parts,"optimizer_rates":chunk}),
                json!({"share_percent":"%"}),
                None,
            ))
        }
    }
}

pub(super) fn read(rows: &[Observation], run: &Run, q: &Request) -> Vec<Value> {
    let mut rejected = vec![];
    let map = updates(rows, run, &mut rejected);
    let (source, mut results) = match q.family {
        "optimizer" => ("update", optimizer(rows, &map, q)),
        "batches" => {
            let mut results = batch_totals(&map, q);
            populations::append(rows, &map, q, &mut results);
            ("microbatch", results)
        }
        _ => return rates(rows, run, q, &map),
    };
    for (r, step, reason) in rejected {
        if r.name() == source && q.contains(step) {
            let mut gap = r.result(
                "gap",
                Value::Null,
                json!({}),
                Some(r.item["reason"].as_str().unwrap_or(reason)),
            );
            gap["step"] = json!(step.to_string());
            results.push(gap)
        }
    }
    results
}
