//! Resolve delayed training calls against their own boundary before choosing the
//! most recent comparable suffix. Counts use distinct data partitions, times
//! use one monotonic process, never a sum of peer clocks.
use super::*;
use host::Span;

const UNITS: [&str; 9] = [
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
            let (header, rows) = report.value().as_array()?.split_first()?;
            let mut reported = BTreeSet::new();
            let mut indices = BTreeSet::new();
            let mut rates = BTreeSet::new();
            for row in rows {
                let id = number(&row["optimizer"])?;
                if let Some(index) = row.get("rate_index") {
                    if row.as_object()?.len() != 3
                        || !indices.insert(number(index)?)
                        || !rates.insert((id, number(&row["group_id"])?))
                    {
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
                    if outcomes.insert(id, skip).is_some_and(|old| old != skip) {
                        return None;
                    }
                } else {
                    complete = false
                }
            }
            let expected = number(&header["expected_optimizers"]);
            let mut owners = reported.clone();
            owners.extend(rates.iter().map(|(id, _)| *id));
            if expected.is_some_and(|n| n < owners.len() as u64) {
                return None;
            }
            complete &= !reported.is_empty() && expected == Some(reported.len() as u64);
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

fn numeric(header: &Value, counts: &str, flags: &str) -> bool {
    header.as_object().is_some_and(|m| {
        m.iter().all(|(k, v)| {
            if flags.split_ascii_whitespace().any(|s| s == k) {
                v.is_boolean()
            } else if k == "ignore_index" && counts.contains("ignore_index") {
                v.as_i64().is_some() || v.as_str().is_some_and(|s| s.parse::<i64>().is_ok())
            } else if k == "weight" && counts.contains("weight") {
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
                    if u.batches
                        .insert((group, mb), (r, data))
                        .is_some_and(|(prev, _)| prev.value() != v)
                    {
                        u.batch_gap = true;
                        u.batches.remove(&(group, mb));
                        rejected.push((r, step as i64, "conflict"));
                    }
                } else if !numeric(
                    f,
                    "observed_step group expected_contributions expected_optimizers",
                    "scale_before flushed",
                ) || details
                    .iter()
                    .any(|d| !numeric(d, "optimizer reporter cause_id rate_index group_id", "skipped"))
                    || u.reports.insert(group, r).is_some_and(|prev| prev.value() != v)
                {
                    u.report_gap = true;
                    rejected.push((r, step as i64, "invalid"));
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
                f["shifted"].is_boolean()
                    && (f["loss_mask"] == true || f.get("ignore_index").is_some())
                    && (f["packed"] == false || f["boundaries"] == true)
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
    let mut reason = if !current {
        Some("incomplete_scope")
    } else {
        Some("missing_interval")
    };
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
            totals.push(json!({"unit":unit,"total":n.map(|n|n.to_string()),"elapsed_per_second":n.map(|n|n as f64*1e9/elapsed as f64),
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
    let mut summary=last.result("work_rates",out,json!({"elapsed_ns":"ns","timed_ns":"ns","between_ns":"ns","active_ns":"ns","paused_ns":"ns","timing":"ms","spread":"%","rates":"units/s"}),reason);
    summary["inputs"] = Value::Array(refs);
    steps
        .into_iter()
        .map(|s| s.entry)
        .chain(std::iter::once(summary))
        .collect()
}

fn optimizer(rows: &[Observation], map: &BTreeMap<Target, Update>, q: &Request) -> Vec<Value> {
    let mut results = Vec::new();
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
        results.push(result)
    }
    results
}

pub(super) fn read(rows: &[Observation], run: &Run, q: &Request) -> Vec<Value> {
    let mut rejected = vec![];
    let map = updates(rows, run, &mut rejected);
    let (source, mut results) = match q.family {
        "optimizer" => ("update", optimizer(rows, &map, q)),
        "batches" => ("microbatch", batch_totals(&map, q)),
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
