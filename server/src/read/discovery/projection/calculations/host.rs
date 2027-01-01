use super::*;

type Aliases = BTreeMap<(Scope, String, u64, &'static str, u64), usize>;

fn sample(r: &Observation, aliases: &mut Aliases) -> Option<Value> {
    let v = r.value();
    let name = r.name();
    let mut size = v.as_object()?.len().checked_sub(3)?;
    let observed = number(&v["observed_ns"])?;
    let host = number(&v["host_id"])?;
    let origin = v["origin"].as_str()?;
    let mut alias = |kind, id: u64| {
        let n = aliases.len() + 1;
        (id > 0).then(|| {
            aliases
                .entry((r.scope, origin.into(), host, kind, id))
                .or_insert(n)
                .to_string()
        })
    };
    let mut out = json!({"rank":r.scope.rank,"attempt":r.scope.attempt.to_string(),"attachments":[r.step.to_string()],
        "origin":origin,"host":alias("host",host)?,"name":name,"observed_ns":observed.to_string(),"dropped":"0"});
    if let Some(d) = v.get("dropped") {
        out["dropped"] = json!(number(d).filter(|n| *n > 0)?.to_string());
        size = size.checked_sub(1)?;
    }
    if name == "filesystem" {
        out["mount_slot"] = json!(number(&v["mount_slot"]).filter(|n| (1..=4).contains(n))?.to_string());
        size = size.checked_sub(1)?;
        if let Some(remote) = v.get("remote") {
            out["remote"] = json!(remote.as_bool()?);
            size = size.checked_sub(1)?
        }
    }
    if let Some(why) = v.get("reason") {
        out["reason"] = why.clone();
        if name == "device_io" && v.get("device_id").is_some() {
            out["device"] = json!(alias("device", number(&v["device_id"])?)?);
            size = size.checked_sub(1)?;
        }
        return (size == 1).then_some(out);
    }
    let timed = v.get("elapsed_ns").is_some();
    if timed {
        let min = if name == "device_io" {
            5_000_000_000
        } else {
            1_000_000_000
        };
        out["elapsed_ns"] = json!(number(&v["elapsed_ns"])
            .filter(|n| *n >= min && *n <= observed)?
            .to_string());
        size = size.checked_sub(1)?;
    }
    let rate = |n: &Value| {
        (n.as_f64().is_some_and(|n| (0.0..9223372036854775808.).contains(&n)) || number(n).is_some()).then(|| n.clone())
    };
    match name {
        "host_cpu" if timed && size == 1 => {
            let busy = v["busy_fraction"].as_f64().filter(|n| (0.0..=1.).contains(n))?;
            out["cpu_percent"] = json!(100. * busy);
        }
        "process" if size == 3 => {
            out["process"] = json!(alias("process", number(&v["process_id"])?)?);
            if timed {
                out["cpu_percent"] = rate(&v["cpu_percent"])?
            } else {
                out["cpu_reason"] = v.get("cpu_reason")?.clone()
            }
            if let Some(n) = v.get("rss_bytes") {
                out["rss_bytes"] = json!(number(n)?.to_string())
            } else {
                out["rss_reason"] = v.get("rss_reason")?.clone()
            }
        }
        "device_io" if size == 3 => {
            out["device"] = json!(alias("device", number(&v["device_id"])?)?);
            let mut measured = false;
            for (field, reason) in [
                ("read_bytes_per_second", "read_reason"),
                ("write_bytes_per_second", "write_reason"),
            ] {
                if let Some(n) = v.get(field) {
                    out[field] = rate(n)?;
                    measured = true
                } else {
                    out[reason] = v.get(reason)?.clone()
                }
            }
            if measured != timed {
                return None;
            }
        }
        "filesystem" if size == 4 && !timed => {
            out["mount"] = json!(alias("mount", number(&v["mount_id"])?)?);
            for (field, reason) in [("free_bytes", "free_reason"), ("available_bytes", "available_reason")] {
                if let Some(n) = v.get(field) {
                    out[field] = json!(number(n)?.to_string())
                } else {
                    out[reason] = v.get(reason)?.clone()
                }
            }
            if number(&out["free_bytes"])
                .zip(number(&out["available_bytes"]))
                .is_some_and(|(f, a)| a > f)
            {
                return None;
            }
            if let Some(id) = v.get("device_id") {
                if out["remote"] != false {
                    return None;
                }
                out["device"] = json!(alias("device", number(id)?)?)
            } else {
                out["device_reason"] = v.get("device_reason")?.clone()
            }
        }
        _ => return None,
    }
    Some(out)
}

fn host(rows: &[Observation], q: &Request) -> Vec<Value> {
    let mut aliases = Aliases::new();
    let mut results = vec![];
    for r in rows {
        let duration = matches!(r.name(), "step_time" | "data_wait");
        let v = if duration {
            r.value().as_f64().map(|s|s*1000.).filter(|ms|*ms>=0.&&ms.is_finite()&&r.descriptor["units"]=="s").map(|ms|json!({
                "rank":r.scope.rank,"attempt":r.scope.attempt.to_string(),"attachments":[r.step.to_string()],"name":r.name(),"step":r.step.to_string(),"ms":ms}))
        } else if r.usable() && r.descriptor["kind"] == "sample" {
            sample(r, &mut aliases)
        } else {
            None
        };
        if !q.contains(r.step) {
            continue;
        }
        let units = if duration {
            json!({"ms":"ms"})
        } else {
            json!({"cpu_percent":"%","rss_bytes":"bytes","elapsed_ns":"ns","observed_ns":"ns","free_bytes":"bytes","available_bytes":"bytes","read_bytes_per_second":"bytes/s","write_bytes_per_second":"bytes/s"})
        };
        let reason = match &v {
            None => Some(r.item["reason"].as_str().unwrap_or("invalid")),
            Some(out) => out
                .as_object()
                .unwrap()
                .iter()
                .find_map(|(k, v)| (k == "reason" || k.ends_with("_reason")).then(|| v.as_str()).flatten()),
        };
        results.push(r.result(
            if v.is_none() {
                "gap"
            } else if duration {
                "duration"
            } else {
                "sample"
            },
            v.clone().unwrap_or_default(),
            units,
            reason,
        ))
    }
    results
}

#[derive(Default)]
pub(super) struct Span<'a> {
    pub scope: Option<Scope>,
    pub process: u64,
    pub phase: &'a str,
    pub step: Option<u64>,
    pub start: Option<u64>,
    pub end: Option<u64>,
    pub reason: Option<&'static str>,
    pub rows: Vec<&'a Observation>,
}
impl Span<'_> {
    pub fn interval(&self) -> Option<(u64, u64)> {
        self.start.zip(self.end)
    }
}
type Clock = (Scope, u64);

fn checked(r: &Observation) -> bool {
    let v = r.value();
    if !r.usable() || v["rank"] != r.scope.rank || number(&v["process"]).is_none() || number(&v["operation"]).is_none()
    {
        return false;
    }
    let Some(fields) = v.as_object() else { return false };
    if r.name() == "loader" {
        return r.descriptor["kind"] == "event"
            && ["batch", "origin_pass", "at_ns"]
                .iter()
                .all(|k| number(&v[k]).is_some())
            && fields.iter().all(|(k, n)| {
                matches!(k.as_str(), "purpose" | "action")
                    || matches!(
                        k.as_str(),
                        "rank" | "process" | "batch" | "operation" | "origin_pass" | "at_ns" | "group"
                    ) && number(n).is_some()
            })
            && match v["action"].as_str() {
                Some("consume") => {
                    v.get("purpose").is_some() && (v["purpose"] != "training" || v.get("group").is_some())
                }
                Some("start" | "ready" | "discard") => v.get("purpose").is_none() && v.get("group").is_none(),
                _ => false,
            };
    }
    let checkpoint = v.get("checkpoint").is_some();
    let Some(phase) = v["phase"].as_str() else { return false };
    checkpoint != v.get("batch").is_some()
        && (phase == "evaluation" || checkpoint == phase.starts_with("save_"))
        && fields.iter().all(|(k, n)| {
            k == "phase"
                || matches!(
                    k.as_str(),
                    "rank" | "process" | "operation" | "batch" | "checkpoint" | "observed_step" | "start_ns" | "end_ns"
                ) && number(n).is_some()
        })
        && match (number(&v["start_ns"]), number(&v["end_ns"])) {
            (Some(a), Some(b)) => r.descriptor["kind"] == "span" && a <= b,
            (None, None) => false,
            _ => r.descriptor["kind"] == "event",
        }
}

const PHASE_LIMIT: usize = 4096;

pub(super) fn spans<'a>(
    rows: &'a [Observation],
    run: &Run,
) -> (
    Vec<Span<'a>>,
    Vec<&'a Observation>,
    BTreeMap<Scope, Vec<&'a Observation>>,
) {
    let mut groups = BTreeMap::new();
    let mut invalid = vec![];
    let mut missing = BTreeSet::new();
    let mut limited = BTreeMap::<Scope, Vec<_>>::new();
    for r in rows.iter().filter(|r| matches!(r.name(), "phase" | "loader")) {
        limited.entry(r.scope).or_default().push(r);
    }
    limited.retain(|_, v| v.len() > PHASE_LIMIT);
    for r in rows
        .iter()
        .filter(|r| matches!(r.name(), "phase" | "loader" | "extra_json" | "measurements"))
    {
        let f = r.value();
        if limited.contains_key(&r.scope) {
            continue;
        }
        if !checked(r) {
            if r.name() != "loader" {
                missing.insert((r.scope, number(&r.descriptor["process"])));
            }
            invalid.push(r);
            continue;
        }
        if r.name() == "loader" {
            continue;
        }
        let process = number(&f["process"]).unwrap();
        let phase = f["phase"].as_str().unwrap();
        let key = (
            r.scope,
            process,
            phase,
            number(&f["operation"]),
            number(&f["batch"]),
            number(&f["checkpoint"]),
        );
        let span = groups.entry(key).or_insert_with(|| Span {
            scope: Some(r.scope),
            process,
            phase,
            ..Span::default()
        });
        span.rows.push(r);
        for (target, k) in [(&mut span.start, "start_ns"), (&mut span.end, "end_ns")] {
            if let Some(n) = number(&f[k]) {
                if target.replace(n).is_some_and(|old| old != n) {
                    span.reason = Some("conflict")
                }
            }
        }
    }
    let mut all: Vec<_> = groups.into_values().collect();
    for span in &mut all {
        let scope = span.scope.unwrap();
        span.rows.sort_by_key(|r| (r.step, number(&r.item["ordinal"])));
        let mut observed = span.rows.iter().filter_map(|r| number(&r.value()["observed_step"]));
        span.step = observed.next();
        if observed.any(|step| Some(step) != span.step) {
            span.step = None;
            span.reason = Some("conflict");
        }
        if span.reason.is_some() || span.interval().is_some_and(|(a, b)| a > b) {
            span.reason = Some("conflict")
        } else if span.interval().is_none() {
            span.reason = Some("incomplete");
            continue;
        } else if span.phase == "step"
            && (gaps(run, scope) || missing.contains(&(scope, None)) || missing.contains(&(scope, Some(span.process))))
        {
            span.reason = Some("unreadable");
            continue;
        } else {
            continue;
        }
        span.start = None;
        span.end = None;
    }
    all.sort_by_key(|s| (s.scope, s.process, s.start.or(s.end), s.phase != "step"));
    (all, invalid, limited)
}

pub(super) fn union(mut ranges: Vec<(u64, u64)>) -> u64 {
    ranges.sort_unstable();
    let (mut total, mut end) = (0, 0);
    for (a, b) in ranges {
        if b > end {
            total += b - a.max(end);
            end = b
        }
    }
    total
}
fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

fn timing(span: &Span, all: &[&Span], out: &mut Value, refs: &mut Vec<Value>) {
    let Some((left, right)) = span.interval() else { return };
    let mut waits = vec![];
    let mut work = vec![];
    let mut pauses = vec![];
    let (mut unknown, mut incomplete) = (false, false);
    for other in all.iter().filter(|s| s.phase != "step") {
        if other.start.is_some_and(|n| n >= right)
            || other
                .end
                .is_some_and(|n| n < left || n == left && other.start != Some(left))
        {
            continue;
        }
        refs.extend(other.rows.iter().map(|r| r.reference()));
        let Some((a, b)) = other.interval() else {
            unknown |= other.phase == "pause";
            incomplete |= other.phase == "wait";
            continue;
        };
        let group = match other.phase {
            "pause" => &mut pauses,
            "wait" => &mut waits,
            _ => &mut work,
        };
        group.push((a.max(left), b.min(right)))
    }
    if !work.is_empty() {
        out["covered_ms"] = json!(ms(union(work)))
    }
    out["reason"] = json!("unknown_pauses");
    let paused = union(pauses.clone());
    let active = right - left - paused;
    let reason = if unknown {
        Some("unknown_pauses")
    } else if active == 0 {
        Some("no_active_time")
    } else if incomplete {
        Some("incomplete")
    } else if waits.is_empty() {
        Some("missing_wait")
    } else {
        None
    };
    let wait = (!unknown && !incomplete && !waits.is_empty()).then(|| {
        pauses.extend(waits);
        union(pauses) - paused
    });
    out["if_pauses_confirmed"] = json!({"status":if unknown{"unavailable"}else if reason.is_some(){"partial"}else{"available"},
        "reason":reason,"active_ms":(!unknown).then(||ms(active)),"wait_ms":wait.map(ms),
        "wait_percent":wait.filter(|_|active>0).map(|n|n as f64/active as f64*100.)});
}

fn joined(rows: &[&Observation], kind: &str, mut out: Value) -> Value {
    let steps = rows.iter().map(|r| r.step).collect::<BTreeSet<_>>();
    out["attachments"] = json!(steps.iter().map(|n| n.to_string()).collect::<Vec<_>>());
    let mut entry=rows[0].result(kind,out.clone(),json!({"elapsed_ms":"ms","active_ms":"ms","wait_ms":"ms","covered_ms":"ms","wait_percent":"%","worker_ms":"ms","start_ns":"ns","end_ns":"ns"}),out["reason"].as_str());
    entry["inputs"] = Value::Array(rows.iter().map(|r| r.reference()).collect());
    if !out["observed_step"].is_null() {
        entry["step"] = out["observed_step"].clone()
    }
    entry
}

fn loader(rows: &[&Observation]) -> Value {
    let r = rows[0];
    let f = r.value();
    let mut out = json!({"rank":r.scope.rank,"attempt":r.scope.attempt.to_string(),"operation":decimal(&f["operation"]),
        "batch":decimal(&f["batch"]),"origin_pass":decimal(&f["origin_pass"]),"worker_process":null,"start_ns":null,"ready_ns":null,"worker_ms":null,"process":null,"action":null,"at_ns":null,"purpose":null,"group":null,"reason":null});
    let mut conflict = false;
    for row in rows {
        let v = row.value();
        let process = decimal(&v["process"]);
        let at = decimal(&v["at_ns"]);
        if matches!(v["action"].as_str(), Some("start" | "ready")) {
            let key = if v["action"] == "start" { "start_ns" } else { "ready_ns" };
            conflict |= !out["worker_process"].is_null() && out["worker_process"] != process
                || !out[key].is_null() && out[key] != at;
            out["worker_process"] = process;
            out[key] = at
        } else {
            for (k, n) in [
                ("process", process),
                ("at_ns", at),
                ("purpose", v["purpose"].clone()),
                ("group", decimal(&v["group"])),
                ("action", v["action"].clone()),
            ] {
                conflict |= !out["action"].is_null() && out[k] != n;
                out[k] = n;
            }
        }
    }
    let pair = number(&out["start_ns"]).zip(number(&out["ready_ns"]));
    if conflict
        || pair.is_some_and(|(a, b)| a > b)
        || out["action"] == "consume"
            && out["process"] == out["worker_process"]
            && ["start_ns", "ready_ns"]
                .iter()
                .any(|k| number(&out[k]) > number(&out["at_ns"]))
    {
        out["reason"] = json!("conflict");
        for k in [
            "worker_process",
            "start_ns",
            "ready_ns",
            "process",
            "action",
            "at_ns",
            "purpose",
            "group",
        ] {
            out[k] = Value::Null
        }
    } else {
        out["worker_ms"] = json!(pair.map(|(a, b)| ms(b - a)));
        if out["action"].is_null() {
            out["reason"] = json!("incomplete")
        } else if pair.is_none() {
            out["reason"] = json!("missing_worker")
        }
    }
    joined(rows, "loader", out)
}

pub(super) fn read(rows: &[Observation], run: &Run, q: &Request) -> Option<Vec<Value>> {
    if q.family == "host" {
        return Some(host(rows, q));
    }
    let (all, bad, limited) = spans(rows, run);
    let mut results = vec![];
    let mut clocks = BTreeMap::<Clock, Vec<_>>::new();
    for span in all.iter().filter(|s| s.phase != "step") {
        clocks
            .entry((span.scope.unwrap(), span.process))
            .or_default()
            .push(span)
    }
    let mut inputs = 0;
    for s in &all {
        let r = s.rows[0];
        if !q.contains(s.step.map_or(r.step, |n| n as i64)) {
            continue;
        }
        let f = r.value();
        let mut value = json!({"rank":r.scope.rank,"attempt":r.scope.attempt.to_string(),"phase":s.phase,"process":s.process.to_string(),"operation":decimal(&f["operation"]),"batch":decimal(&f["batch"]),"checkpoint":decimal(&f["checkpoint"]),
            "start_ns":s.start.map(|n|n.to_string()),"end_ns":s.end.map(|n|n.to_string()),"observed_step":s.step.map(|n|n.to_string()),
            "elapsed_ms":s.interval().map(|(a,b)|ms(b-a)),"active_ms":null,"wait_ms":null,"wait_percent":null,"covered_ms":null,"reason":s.reason});
        let mut refs = Vec::new();
        if s.phase == "step" && s.reason.is_none() {
            timing(
                s,
                clocks.get(&(r.scope, s.process)).map_or(&[], Vec::as_slice),
                &mut value,
                &mut refs,
            );
        }
        inputs += refs.len();
        if inputs > MAX_BYTES / 192 {
            return None;
        }
        let mut result = joined(&s.rows, "span", value);
        result["inputs"].as_array_mut().unwrap().extend(refs);
        results.push(result)
    }
    let mut draws = BTreeMap::<_, Vec<_>>::new();
    for r in rows
        .iter()
        .filter(|r| r.name() == "loader" && !limited.contains_key(&r.scope) && checked(r))
    {
        let f = r.value();
        draws
            .entry((
                r.scope,
                number(&f["operation"]),
                number(&f["batch"]),
                number(&f["origin_pass"]),
            ))
            .or_default()
            .push(r)
    }
    for draw in draws.values().filter(|d| q.contains(d[0].step)) {
        results.push(loader(draw))
    }
    for r in bad.into_iter().filter(|r| q.contains(r.step)) {
        results.push(r.result(
            "gap",
            Value::Null,
            json!({}),
            Some(r.item["reason"].as_str().unwrap_or("invalid")),
        ))
    }
    for scope in limited.values() {
        if let Some(r) = scope.iter().find(|r| q.contains(r.step)) {
            let mut gap = r.result("gap", Value::Null, json!({}), Some("limit"));
            // The first excess entry proves refusal. An arbitrarily long
            // rejected scope must not crowd other scopes out of the page.
            gap["inputs"] = Value::Array(
                std::iter::once(r)
                    .chain(scope.iter().filter(|other| !std::ptr::eq(**other, *r)))
                    .take(PHASE_LIMIT + 1)
                    .map(|r| r.reference())
                    .collect(),
            );
            results.push(gap);
        }
    }
    Some(results)
}
