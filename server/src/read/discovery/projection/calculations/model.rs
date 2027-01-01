//! Model views use public, generation-bound observations. Delayed observations
//! are selected by their measured step and retain their attachment in inputs.
use super::{gaps, number, Key, Observation, Request, Run, Scope};
use arrow::datatypes::i256;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn family(k: &Key) -> Option<&'static str> {
    if k.kind == "omission" && k.source == "record" {
        return match k.name.split('/').next()? {
            "parameter" | "increment" => Some("model"),
            "attention"
            | "activation"
            | "head"
            | "gradient_before_clip"
            | "gradient_after_clip"
            | "normalization"
            | "residual"
            | "logits"
            | "supervised_loss" => Some("probes"),
            "assignments" | "routing" => Some("experts"),
            _ => None,
        };
    }
    Some(match (k.family, k.source.as_str(), k.name.as_str()) {
        ("layer" | "parameter", "record", _)
        | ("training", "record", "grad_norm" | "clip_grad_norm" | "weight_norm" | "lr" | "grad_scale")
        | ("measurement", "optimizer", "parameter" | "increment") => "model",
        ("probe", "record", "head" | "attention" | "histogram" | "map" | "probe") | ("measurement", "probe", _) => {
            "probes"
        }
        (
            "router",
            "record",
            "counts" | "moe_left_out" | "moe_unassigned" | "token_entropy" | "tokens" | "max_abs_logit" | "z_loss",
        )
        | ("measurement", "routing", _) => "experts",
        ("replica", "record", _) => "replicas",
        _ => return None,
    })
}

pub(super) fn selects(name: &str, key: &Key) -> bool {
    matches!(name, "model" | "probes" | "experts" | "replicas")
        && (family(key) == Some(name)
            || matches!(super::family(key), Some("gap"))
            || matches!(name, "experts" | "replicas") && key.family == "training" && key.name == "boundary")
}

fn verified(r: &Observation) -> bool {
    r.item["status"] == "available" && r.item["projection_omitted"] != true && r.descriptor["label_omitted"] != true
}

fn real(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| Some(v.as_str()?.parse::<i64>().ok()? as f64))
}
fn fraction(x: f64, y: f64) -> Option<f64> {
    let n = x / y;
    (n.is_finite() && (n != 0. || x == 0.)).then_some(n)
}
fn observed(r: &Observation) -> Option<i64> {
    if r.descriptor["family"] != "measurement" {
        return Some(r.step);
    }
    let step = if r.descriptor["source"] == "optimizer" {
        &r.value()[0]["observed_step"]
    } else {
        &r.item["metadata"]["observed_step"]
    };
    i64::try_from(number(step)?).ok()
}
fn output(rows: &[&Observation], step: i64, kind: &str, value: Value, units: Value, reason: Option<&str>) -> Value {
    let mut result = rows[0].result(kind, value, units, reason);
    result["step"] = json!(step.to_string());
    result["inputs"] = Value::Array(rows.iter().map(|v| v.reference()).collect());
    result
}
fn unavailable(rows: &[&Observation], step: i64, kind: &str, reason: &str) -> Value {
    output(rows, step, kind, Value::Null, json!({}), Some(reason))
}

pub(super) fn read(rows: &[Observation], run: &Run, q: &Request) -> Option<Vec<Value>> {
    let mut results = vec![];
    let mut selected = vec![];
    for r in rows {
        let step = observed(r).unwrap_or(r.step);
        if !q.contains(step) {
            continue;
        }
        let idle = r.descriptor["family"] == "router"
            && r.name() == "token_entropy"
            && r.descriptor["label_omitted"] != true
            && matches!(r.item["reason"].as_str(), Some("held" | "no_tokens"));
        if !idle && (!verified(r) || observed(r).is_none()) {
            results.push(unavailable(
                &[r],
                step,
                "missing_input",
                r.item["reason"].as_str().unwrap_or("unavailable"),
            ));
        } else {
            selected.push(r)
        }
    }
    match q.family {
        "experts" | "replicas" => {
            let coverage = Members::new(rows, run, q);
            if q.family == "experts" {
                experts(&selected, &coverage, run, q, &mut results)?
            } else {
                replicas(&selected, &coverage, run, q, &mut results)
            }
        }
        _ => individual(&selected, q, &mut results),
    }
    Some(results)
}

fn individual(rows: &[&Observation], q: &Request, out: &mut Vec<Value>) {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for &r in rows {
        let d = &r.descriptor;
        let step = observed(r).unwrap();
        let identity = if d["family"] == "layer" {
            json!(["layer", d["entity"], d["version"]])
        } else if d["source"] == "optimizer" {
            let h = &r.value()[0];
            json!(["optimizer", h["group"], h["shard"], h["mb"]])
        } else if d["source"] == "probe" {
            json!(["probe", r.item["metadata"]["order"]])
        } else {
            d["id"].clone()
        };
        groups.entry((r.scope, step, identity.to_string())).or_default().push(r);
    }
    for ((_, step, _), members) in groups {
        let r = members[0];
        let d = &r.descriptor;
        if d["source"] == "optimizer" {
            parameter_group(&members, step, out);
            continue;
        }
        let mut units = json!({});
        let (kind, value) = if d["family"] == "layer" {
            let mut stats = json!({"entity":d["entity"]});
            let valid = members.iter().all(|m| {
                if !matches!(m.name(), "mean" | "std" | "abs_max" | "zero_frac") || stats.get(m.name()).is_some() {
                    return false;
                }
                stats[m.name()] = m.value().clone();
                true
            });
            ("layer", valid.then_some(stats))
        } else if members.iter().skip(1).any(|other| {
            d["source"] == "record"
                || other.descriptor["id"] != d["id"]
                || other.value() != r.value()
                || other.item["metadata"] != r.item["metadata"]
        }) {
            out.push(unavailable(&members, step, "conflict", "ambiguous"));
            continue;
        } else if q.family == "probes" {
            let kind = match r.name() {
                "attention" | "map" | "head" | "histogram" | "residual" | "normalization" => r.name(),
                _ if d["kind"] == "distribution" => "distribution",
                _ => "probe",
            };
            (kind, probe(r))
        } else {
            let v = r.value();
            let valid = real(v).is_some_and(|n| n >= 0.) || matches!(v.as_str(), Some("nan" | "inf" | "-inf"));
            let unit = match r.name() {
                "update_rms" => "RMS",
                "grad_scale" | "lr" => "factor",
                _ => "L2",
            };
            units = json!({"reading":unit});
            (
                "parameter",
                valid.then(|| json!({"name":r.name(),"entity":d["entity"],"reading":v,"population":d["population"]})),
            )
        };
        out.push(match value {
            Some(mut v) => {
                v["entity"] = d["entity"].clone();
                let partial = members.iter().any(|x| x.item.get("omitted").is_some_and(|n| n != 0));
                output(&members, step, kind, v, units, partial.then_some("omitted"))
            }
            None => unavailable(&members, step, kind, "invalid_input"),
        });
    }
}

// Independent parameters share a group. Only an entity or alias can
// establish duplicate ownership within the group, shard and microbatch.
fn parameter_group(rows: &[&Observation], step: i64, out: &mut Vec<Value>) {
    let mut owners = BTreeMap::new();
    let mut claims = Vec::<(Value, Vec<&Observation>)>::new();
    let mut identities = BTreeMap::<String, usize>::new();
    let mut disputed = BTreeSet::new();
    for &r in rows {
        let Some(mut v) = optimizer(r) else {
            out.push(unavailable(&[r], step, "optimizer_parameter", "invalid_input"));
            continue;
        };
        v["entity"] = r.descriptor["entity"].clone();
        let identity = v.to_string();
        let index = claims.len();
        if let Some(&duplicate) = identities.get(&identity) {
            claims[duplicate].1.push(r);
            continue;
        }
        for alias in std::iter::once(&v["entity"]).chain(v["aliases"].as_array().unwrap()) {
            if let Some(other) = owners.insert(alias.to_string(), index) {
                disputed.extend([other, index]);
            }
        }
        identities.insert(identity, index);
        claims.push((v, vec![r]));
    }
    let mut conflicts = vec![];
    for (index, (v, refs)) in claims.into_iter().enumerate() {
        if disputed.contains(&index) {
            conflicts.extend(refs);
            continue;
        }
        let units = json!({"pre_l2":"L2","post_l2":"L2","displacement_rms":"RMS","ratio":"fraction"});
        let partial = refs.iter().any(|r| r.item.get("omitted").is_some_and(|n| n != 0));
        out.push(output(
            &refs,
            step,
            "optimizer_parameter",
            v,
            units,
            partial.then_some("omitted"),
        ));
    }
    if !conflicts.is_empty() {
        out.push(unavailable(&conflicts, step, "conflict", "ambiguous"))
    }
}

fn optimizer(row: &Observation) -> Option<Value> {
    let (h, aliases) = row.value().as_array()?.split_first()?;
    let ids = aliases
        .iter()
        .map(|a| number(&a["alias_id"]))
        .collect::<Option<BTreeSet<_>>>()?;
    let count = number(&h["count"])?;
    let size = number(&h["size"])?;
    let dtype = number(&h["dtype"])?;
    let floor = match dtype {
        16 => 2f64.powi(-14),
        17 | 32 => 2f64.powi(-126),
        64 => f64::MIN_POSITIVE,
        _ => return None,
    };
    if row.descriptor["version"] != 1
        || row.descriptor["kind"] != "calls"
        || row.item.get("metadata").is_some()
        || !(1..=31).contains(&ids.len())
        || ids.len() != aliases.len()
        || aliases.iter().any(|a| a.as_object().is_none_or(|m| m.len() != 1))
        || !row.descriptor["entity"].is_string()
        || ["population", "units", "reduction", "cadence", "dimensions"]
            .iter()
            .any(|k| !row.descriptor[*k].is_null())
        || !(1..=4096).contains(&count)
        || size < count
        || size != count && number(&h["positions_id"]).is_none()
        || !h["trainable"].is_boolean()
        || ["group", "revision", "shard"].iter().any(|k| number(&h[*k]).is_none())
    {
        return None;
    }
    let mut v = json!({"name":row.name(),"aliases":ids,"ratio":null});
    for (key, n) in h.as_object()? {
        let valid = match key.as_str() {
            "trainable" | "pre_clip" | "applied" | "replay" | "grad_unavailable" | "moment_supported"
            | "decomposed" => n.is_boolean(),
            "observed_step" | "group" | "revision" | "shard" | "dtype" | "count" | "size" | "optimizer"
            | "group_id" | "positions_id" | "compared" | "changed" | "mb" | "reduction_id" | "state_step"
            | "moment_dtype" => number(n).is_some(),
            "increment_mean" => real(n).is_some(),
            "scale"
            | "grad_l2"
            | "pre_l2"
            | "post_l2"
            | "predicted_rms"
            | "displacement_rms"
            | "scaled_pre_l2"
            | "scaled_post_l2"
            | "scaled_displacement_rms"
            | "increment_rms"
            | "first_rms"
            | "second_rms"
            | "bias1"
            | "bias2" => real(n).is_some_and(|x| x >= 0.),
            _ => false,
        };
        if !valid {
            return None;
        }
        v[key] = n.clone()
    }
    if row.name() == "increment" {
        return (h["decomposed"] == true
            && h["pre_clip"] == true
            && number(&h["mb"])? > 0
            && real(&h["increment_mean"])?.abs() <= real(&h["increment_rms"])?)
        .then_some(v);
    }
    if (h.get("applied").is_some() || h.get("predicted_rms").is_some())
        && (number(&h["optimizer"]).is_none() || number(&h["group_id"]).is_none())
    {
        return None;
    }
    let scaled = ["scaled_pre_l2", "scaled_post_l2", "scaled_displacement_rms"]
        .iter()
        .any(|key| h.get(*key).is_some());
    if h.get("compared").is_some() != h.get("changed").is_some()
        || h.get("changed").is_some() && (number(&h["compared"])? != count || number(&h["changed"])? > count)
    {
        return None;
    }
    if h.get("displacement_rms").is_none() && !scaled {
        return Some(v);
    }
    let mut a = real(&h["pre_l2"])?;
    let mut b = real(&h["post_l2"]);
    let mut rms = real(&h["displacement_rms"]).unwrap_or(0.);
    if h["applied"] != true {
        return None;
    }
    let rounded = count > 1 && (rms != 0. || scaled) && (a > 0. && a < floor || rms < floor);
    if scaled {
        let (x, y, z) = (
            real(&h["scaled_pre_l2"])?,
            real(&h["scaled_post_l2"])?,
            real(&h["scaled_displacement_rms"])?,
        );
        let scale = 2f64.powi(-64);
        if !rounded
            || h["replay"] != true
            || x * scale != a
            || y * scale != b?
            || z * scale != rms
            || x < 0.
            || y < 0.
            || z < 0.
        {
            return None;
        }
        (a, b, rms) = (x, Some(y), z)
    }
    if let Some(n) = number(&h["changed"]) {
        if n > count || number(&h["compared"])? != count || (n == 0) != (rms == 0.) {
            return None;
        }
    }
    let root = (count as f64).sqrt();
    if let Some(b) = b {
        let unit = a.max(b).max(rms);
        if unit > 0. {
            let distance = rms / unit * root;
            let low = (a - b).abs() / unit;
            let high = a / unit + b / unit;
            let eps = match (h["replay"] == true, dtype) {
                (false, 16) => 2f64.powi(-10),
                (false, 17) => 2f64.powi(-7),
                (false, 32) => f32::EPSILON as f64,
                _ => f64::EPSILON,
            };
            let tolerance = (eps + 2. * f64::EPSILON) * (high + distance);
            if distance + tolerance < low
                || distance > high + tolerance
                || count == 1 && (distance - low).abs().min((distance - high).abs()) > tolerance
            {
                return None;
            }
        }
    }
    if a > 0. && (!rounded || scaled) {
        let ratio = if (rms * root).is_finite() && rms >= f64::MIN_POSITIVE {
            rms * root / a
        } else {
            rms / a * root
        };
        if ratio.is_finite() && (ratio != 0. || rms == 0.) {
            v["ratio"] = json!(ratio)
        }
    }
    Some(v)
}

fn support(v: &Value) -> Option<u64> {
    ["finite", "nan", "posinf", "neginf"]
        .iter()
        .try_fold(0u64, |s, k| s.checked_add(number(&v[*k])?))
}
fn fields(v: &Value, names: &str) -> bool {
    v.as_object()
        .is_some_and(|obj| obj.keys().all(|k| names.split_ascii_whitespace().any(|name| k == name)))
}
fn probe_shape(d: &Value, m: &Value) -> Option<Vec<u64>> {
    let dims = &d["dimensions"];
    let mut shape = vec![];
    for i in 0..6 {
        let Some(x) = dims.get(format!("d{i}")) else { break };
        shape.push(number(x)?)
    }
    let size = shape.iter().try_fold(1u64, |s, n| s.checked_mul(*n))?;
    let replay = number(&dims["reader"])? == 0;
    if size > i64::MAX as u64
        || dims.as_object()?.len() != shape.len() + 9
        || if shape.is_empty() {
            dims["axis"] != -1
        } else {
            number(&dims["axis"])? >= shape.len() as u64
        }
        || number(&dims["dtype"])? > 3
        || number(&dims["device"])? > 2
        || number(&dims["mode"])? > 1
        || number(&dims["reader_version"])? == 0
        || number(&dims["replay"])? > 1
        || ["mapping", "sampling"].iter().any(|k| number(&dims[*k]).is_none())
        || m.get("cohort").is_some_and(|v| number(v).is_none())
        || ["observed_step", "order", "fingerprint", "mask_id"]
            .iter()
            .any(|k| number(&m[*k]).is_none())
        || !matches!(
            d["reduction"].as_str(),
            Some("float16" | "bfloat16" | "float32" | "float64")
        )
        || replay
            && (dims["reader_version"] != 1
                || dims["replay"] != 1
                || dims["device"] != 0
                || dims["sampling"] != 0
                || d["reduction"] != "float64")
    {
        return None;
    }
    if let Some(n) = m.get("sampled") {
        let n = number(n)?;
        if n > size.min(4096) || replay && (n != size.min(4096) || number(&m["mask_digest"]).is_none()) {
            return None;
        }
    }
    Some(shape)
}
// Keep the exponent separate until the final product. Each binary64
// significand has at most 53 bits, so all four fit in one i256.
fn attention_scale(operands: [f64; 4]) -> Option<f64> {
    let mut product = i256::ONE;
    let mut exponent = 0i32;
    for x in operands {
        if x == 0. {
            return Some(0.);
        }
        let bits = x.abs().to_bits();
        let e = (bits >> 52) as i32;
        let unit = 1u64 << 52;
        let mantissa = (bits & (unit - 1)) | if e > 0 { unit } else { 0 };
        product *= i256::from(mantissa as i64);
        exponent += e.max(1) - 1075;
    }
    let mut n = product.to_string().parse::<f64>().ok()?;
    // Limit each binary scaling to a normal power of two.
    if !(-1286..=1023).contains(&exponent) {
        return None;
    }
    if exponent < -1022 {
        n *= 2f64.powi(exponent + 1022);
        exponent = -1022;
    }
    n *= 2f64.powi(exponent);
    (n.is_finite() && n > 0.).then(|| n.copysign(operands[0]))
}
fn precision(dtype: &Value) -> Option<(i32, i32)> {
    Some(match dtype.as_str()? {
        "float16" => (10, -24),
        "bfloat16" => (7, -133),
        "float32" => (23, -149),
        "float64" => (52, -1074),
        _ => return None,
    })
}
// Preserve the exact order of integer edges beyond the binary64 mantissa.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
struct Point(f64, i128);
impl Point {
    fn read(v: &Value) -> Option<Self> {
        let x = real(v)?;
        let integer = v.as_i64().or_else(|| v.as_str()?.parse::<i64>().ok());
        Some(Self(x, integer.map_or(0, |i| i128::from(i) - x as i128)))
    }
    fn negative(self) -> Self {
        Self(-self.0, -self.1)
    }
}
type Interval = (Point, Point);
fn clip((a, b): Interval, (lo, hi): Interval) -> Option<Interval> {
    (a <= hi && b >= lo).then_some((if a < lo { lo } else { a }, if b > hi { hi } else { b }))
}
fn power(e: i32) -> f64 {
    match e {
        ..=-1075 => 0.,
        -1074..=-1023 => f64::from_bits(1u64 << (e + 1074)),
        _ => 2f64.powi(e),
    }
}
fn rounding((bits, smallest): (i32, i32), scale: f64, n: u64) -> f64 {
    scale * (4. * power(-bits) + n as f64 * power(-bits.max(23))) + 4. * power(smallest)
}
struct ProbeCell {
    count: u64,
    ranges: Vec<Interval>,
}

// Round each edge into the bin. Only the final ordinary bin includes its upper edge.
fn bin_bounds(edges: &[Point], i: usize) -> Option<Interval> {
    let Point(mut lo, left) = edges[..i].last().copied().unwrap_or(Point(f64::NEG_INFINITY, 0));
    let Point(mut hi, right) = edges.get(i).copied().unwrap_or(Point(f64::INFINITY, 0));
    if left > 0 || left == 0 && i == edges.len() {
        lo = lo.next_up();
    }
    if right < 0 || right == 0 && i + 1 < edges.len() {
        hi = hi.next_down();
    }
    (lo <= hi).then_some((Point(lo, 0), Point(hi, 0)))
}

fn cells(n: u64, zeros: u64, dtype: u64, bins: Option<&Value>, powers: bool) -> Option<Vec<ProbeCell>> {
    let (bits, smallest, largest) = match dtype {
        0 => (10, -24, 15),
        1 => (7, -133, 127),
        2 => (23, -149, 127),
        3 => (52, -1074, 1023),
        _ => return None,
    };
    let peak = (2. - power(-bits)) * power(largest);
    let signed = |a: f64, b: f64| [(Point(-b, 0), Point(-a, 0)), (Point(a, 0), Point(b, 0))];
    let support = signed(power(smallest), peak);
    let mut result = vec![];
    let zero = Point(0., 0);
    if zeros > 0 {
        result.push(ProbeCell {
            count: zeros,
            ranges: vec![(zero, zero)],
        });
    }
    let Some(data) = bins else {
        if n > zeros {
            result.push(ProbeCell {
                count: n - zeros,
                ranges: support.to_vec(),
            });
        }
        return Some(result);
    };
    let edges = data["edges"]
        .as_array()?
        .iter()
        .map(Point::read)
        .collect::<Option<Vec<_>>>()?;
    let mut mass = vec![number(&data["underflow"])?];
    for count in data["counts"].as_array()? {
        mass.push(number(count)?);
    }
    mass.push(number(&data["overflow"])?);
    if !powers {
        let slot = if *edges.last()? == zero {
            edges.len() - 1
        } else {
            edges.partition_point(|&x| x <= zero)
        };
        mass[slot] = mass[slot].checked_sub(zeros)?;
    }
    for (i, count) in mass.into_iter().enumerate() {
        if count == 0 {
            continue;
        }
        let (lo, hi) = bin_bounds(&edges, i)?;
        let ranges = if powers {
            let low = lo.0.max(smallest as f64).ceil();
            let high = hi.0.min(largest as f64).floor();
            if low > high {
                return None;
            }
            let upper = if high as i32 == largest {
                peak
            } else {
                power(high as i32 + 1).next_down()
            };
            signed(power(low as i32), upper).to_vec()
        } else {
            support.iter().filter_map(|&range| clip(range, (lo, hi))).collect()
        };
        if ranges.is_empty() {
            return None;
        }
        result.push(ProbeCell { count, ranges });
    }
    Some(result)
}

struct Moments {
    peak: Point,
    mean: f64,
    rms: f64,
    tolerance: f64,
}
impl Moments {
    fn read(stats: &Value, n: u64, zeros: u64, reduction: &Value) -> Option<Self> {
        let peak = Point::read(&stats["abs_max"])?;
        let (mean, std, rms) = (real(&stats["mean"])?, real(&stats["std"])?, real(&stats["rms"])?);
        let scale = peak.0;
        let largest = mean.abs().max(std).max(rms);
        if scale < 0. || std < 0. || rms < 0. || (scale == 0.) != (zeros == n) || n == 1 && std != 0. {
            return None;
        }
        if scale == 0. {
            return (largest == 0.).then_some(Self {
                peak,
                mean,
                rms,
                tolerance: 0.,
            });
        }
        let dtype = precision(reduction)?;
        let allowance = rounding(dtype, scale, n);
        let root = (n as f64).sqrt();
        if largest - scale > allowance || rms == 0. && scale / root > power(dtype.1 - 1) {
            return None;
        }
        let tolerance = allowance / scale;
        let (mean, std, rms) = (mean / scale, std / scale, rms / scale);
        let share = ((n - zeros) as f64 / n as f64).sqrt();
        if (mean.hypot(std) - rms).abs() > tolerance
            || rms < 1. / root - tolerance
            || rms > share + tolerance
            || mean.abs() > rms * share + tolerance
            || mean.abs() + ((n - 1) as f64).sqrt() * std + tolerance < 1.
        {
            return None;
        }
        Some(Self {
            peak,
            mean,
            rms,
            tolerance,
        })
    }
    fn within<'a>(&self, n: u64, groups: impl Iterator<Item = &'a ProbeCell>) -> bool {
        let (mut low, mut high, mut low_sq, mut high_sq) = (0., 0., 0., 0.);
        for group in groups {
            let (mut a, mut b, mut near) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY);
            for &(left, right) in &group.ranges {
                a = a.min(left.0);
                b = b.max(right.0);
                near = near.min(left.0.max(-right.0).max(0.));
            }
            let (a, b, near) = (a / self.peak.0, b / self.peak.0, near / self.peak.0);
            let count = group.count as f64;
            low += count * a;
            high += count * b;
            low_sq += count * near.powi(2);
            high_sq += count * a.abs().max(b.abs()).powi(2);
        }
        let n = n as f64;
        low / n - self.tolerance <= self.mean
            && self.mean <= high / n + self.tolerance
            && (low_sq / n).sqrt() - self.tolerance <= self.rms
            && self.rms <= (high_sq / n).sqrt() + self.tolerance
    }
}

// Reserve each fixed order statistic once, then allocate the remaining observations
// to gaps. A group of gaps cannot accept more forced points than its combined capacity.
fn fits(n: u64, points: &BTreeMap<u64, Point>, cells: &[ProbeCell], moments: Option<&Moments>) -> bool {
    let peak = moments.map_or(Point(f64::INFINITY, 0), |m| m.peak);
    let mut remaining: Vec<_> = cells.iter().map(|c| c.count).collect();
    let (mut gaps, mut exact) = (vec![], vec![]);
    let (mut start, mut low) = (0, peak.negative());
    for (&rank, &value) in points {
        if value < low || value > peak {
            return false;
        }
        let Some(i) = cells
            .iter()
            .enumerate()
            .position(|(i, c)| remaining[i] > 0 && c.ranges.iter().any(|&(a, b)| a <= value && value <= b))
        else {
            return false;
        };
        remaining[i] -= 1;
        exact.push(ProbeCell {
            count: 1,
            ranges: vec![(value, value)],
        });
        if rank > start {
            gaps.push((rank - start, (low, value)));
        }
        (start, low) = (rank + 1, value);
    }
    if n > start {
        gaps.push((n - start, (low, peak)));
    }
    let mut balance = vec![0i64; 1 << gaps.len()];
    let mut by_gap = vec![];
    let mut by_cell = vec![];
    for (j, &(count, _)) in gaps.iter().enumerate() {
        balance[1 << j] -= count as i64;
        by_gap.push(ProbeCell { count, ranges: vec![] });
    }
    for (count, cell) in remaining.into_iter().zip(cells) {
        if count == 0 {
            continue;
        }
        let mut choices = 0;
        let mut ranges = vec![];
        for (j, &(_, gap)) in gaps.iter().enumerate() {
            for &range in &cell.ranges {
                if let Some(part) = clip(range, gap) {
                    choices |= 1 << j;
                    ranges.push(part);
                    by_gap[j].ranges.push(part);
                }
            }
        }
        balance[choices] += count as i64;
        by_cell.push(ProbeCell { count, ranges });
    }
    // At most five gaps, hence 32 subsets.
    for j in 0..gaps.len() {
        let bit = 1 << j;
        for subset in 0..balance.len() {
            if subset & bit != 0 {
                balance[subset] += balance[subset ^ bit];
            }
        }
    }
    if balance.iter().any(|&x| x > 0) {
        return false;
    }
    moments.is_none_or(|m| {
        m.peak.0 == 0. || m.within(n, exact.iter().chain(&by_cell)) && m.within(n, exact.iter().chain(&by_gap))
    })
}

fn checked_support(d: &Value, stats: &Value, measured: u64, dtype: u64, bins: Option<&Value>) -> Option<Value> {
    let counts = bins.unwrap_or(stats);
    let powers = d["units"] == "exponent";
    let zeros = number(&stats["zeros"])?;
    let extra = if powers { zeros } else { 0 };
    let n = number(&counts["finite"])?.checked_add(extra)?;
    if support(counts)?.checked_add(extra)? != measured || zeros > n {
        return None;
    }
    let replay = d["dimensions"]["reader"] == 0;
    let any = |keys: &[&str]| keys.iter().any(|k| stats.get(*k).is_some());
    let has_moments = any(&["std", "mean", "abs_max", "rms"]);
    let has_points = any(&["p01", "p50", "p99"]);
    if n == 0 {
        return (!has_moments && !has_points).then_some(Value::Null);
    }
    let moments = if replay || has_moments || bins.is_none() {
        Some(Moments::read(stats, n, zeros, &d["reduction"])?)
    } else {
        None
    };
    let mut points = BTreeMap::new();
    if replay || has_points {
        for (key, p) in [("p01", 1), ("p50", 50), ("p99", 99)] {
            let rank = (n * p - 1) / 100;
            let value = Point::read(&stats[key])?;
            if points.insert(rank, value).is_some_and(|old| old != value) {
                return None;
            }
        }
    }
    let cells = cells(n, zeros, dtype, bins, powers)?;
    let fits = |points: &BTreeMap<u64, Point>| fits(n, points, &cells, moments.as_ref());
    let valid = if let Some(peak) = moments.as_ref().map(|m| m.peak).filter(|p| p.0 > 0.) {
        [(0, peak.negative()), (n - 1, peak)].into_iter().any(|(rank, value)| {
            let mut fixed = points.clone();
            *fixed.entry(rank).or_insert(value) == value && fits(&fixed)
        })
    } else {
        fits(&points)
    };
    valid.then(|| json!(zeros as f64 / n as f64))
}

fn attention(mut h: Value, shape: &[u64], dtype: &Value) -> Option<Value> {
    if !fields(&h,"head rows query_len key_len masked_rows invalid_rows valid_rows rich_rows entropy entropy_share max_logit q_rms k_rms q_stage k_stage scale head_dim")
        ||shape.len()<2||number(&h["query_len"])?!=shape[shape.len()-2]||number(&h["key_len"])?!=*shape.last()?{return None}
    number(&h["head"])?;
    let rows = number(&h["rows"])?;
    let valid = rows
        .checked_sub(number(&h["masked_rows"])?)?
        .checked_sub(number(&h["invalid_rows"])?)?;
    let rich = number(&h["rich_rows"])?;
    let keys = number(&h["key_len"])?;
    if rows
        > shape[..shape.len() - 1]
            .iter()
            .try_fold(1u64, |s, n| s.checked_mul(*n))?
            .min(4096)
        || number(&h["valid_rows"])? != valid
        || rich > valid
        || valid > 0 && keys == 0
        || rich > 0 && keys <= 1
        || (valid > 0) != h.get("entropy").is_some()
        || (rich > 0) != h.get("entropy_share").is_some()
        || valid == 0 && h.get("max_logit").is_some()
    {
        return None;
    }
    let entropy = real(&h["entropy"]).unwrap_or(0.);
    if entropy < 0. || rich == 0 && entropy != 0. {
        return None;
    }
    if rich > 0 {
        let share = real(&h["entropy_share"])?;
        let format = precision(dtype)?;
        let rounding = |x, n| rounding(format, x, n);
        let limit = (keys as f64).ln() * rich as f64 / valid as f64;
        if share < 0. || share > 1. + rounding(1., rich) || entropy > limit + rounding(limit, valid) {
            return None;
        }
        let tolerance = rounding(entropy, valid) + limit * rounding(share, rich);
        if entropy < std::f64::consts::LN_2 * rich as f64 / valid as f64 * share - tolerance
            || entropy > limit * share + tolerance
        {
            return None;
        }
    }
    if ["scale", "q_stage", "k_stage", "head_dim", "q_rms", "k_rms"]
        .iter()
        .any(|k| h.get(*k).is_some())
    {
        let alpha = real(&h["scale"])?;
        number(&h["q_stage"])?;
        number(&h["k_stage"])?;
        let dimension = number(&h["head_dim"])?;
        if dimension == 0 || h.get("q_rms").is_some() != h.get("k_rms").is_some() {
            return None;
        }
        if h.get("q_rms").is_some() {
            let (q, k) = (real(&h["q_rms"])?, real(&h["k_rms"])?);
            if q < 0. || k < 0. {
                return None;
            }
            h["estimated_scale"] = json!(attention_scale([alpha, q, k, (dimension as f64).sqrt()]));
        }
    }
    Some(h)
}
fn probe(r: &Observation) -> Option<Value> {
    let d = &r.descriptor;
    let m = &r.item["metadata"];
    let v = r.value();
    if d["source"] == "record" {
        return match r.name() {
            "map" => {
                let mut matrix = v.as_array()?.clone();
                for line in &mut matrix {
                    let cells = line.as_array_mut()?;
                    if cells.iter().all(|x| x.as_f64() == Some(0.)) {
                        cells.fill(Value::Null)
                    }
                }
                Some(json!({"matrix":matrix}))
            }
            "attention" => {
                let mut summary = v.clone();
                if let (Some(total), Some(masked), Some(invalid)) = (
                    number(&v["rows"]),
                    number(&v["masked_rows"]),
                    number(&v["invalid_rows"]),
                ) {
                    summary["valid_rows"] = json!(total.checked_sub(masked)?.checked_sub(invalid)?);
                }
                Some(summary)
            }
            "head" if v["not_read"] != true => Some(v.clone()),
            "histogram" => {
                let mut bins = v.clone();
                let mass = v["counts"]
                    .as_array()?
                    .iter()
                    .try_fold(0u64, |s, n| s.checked_add(number(n)?))?;
                bins["finite"] = json!(mass);
                Some(bins)
            }
            _ => None,
        };
    }
    let shape = probe_shape(d, m)?;
    let dtype = number(&d["dimensions"]["dtype"])?;
    let replay = d["dimensions"]["reader"] == 0;
    if d["version"] != 1
        || !d["entity"].is_string()
        || !d["population"].is_null()
        || !d["cadence"].is_null()
        || replay != m.get("mask_digest").is_some()
    {
        return None;
    }
    if d["kind"] == "distribution" {
        if !matches!(
            r.name(),
            "activation" | "gradient_before_clip" | "gradient_after_clip" | "logits" | "supervised_loss"
        ) || !matches!(d["units"].as_str(), Some("value" | "exponent"))
        {
            return None;
        }
        if !fields(m,"observed_step order fingerprint mask_id cohort sampled masked mask_digest zeros mean std rms abs_max p01 p50 p99"){return None;}
        let (n, masked) = (number(&m["sampled"])?, number(&m["masked"])?);
        let fraction = checked_support(d, m, n.checked_sub(masked)?, dtype, Some(v))?;
        let mut summary = json!({"name":r.name(),"distribution":v,"sampled":n,"masked":masked,"zeros":m["zeros"],"zero_fraction":fraction});
        for k in ["mean", "std", "abs_max", "rms", "p01", "p50", "p99"] {
            if let Some(val) = m.get(k) {
                summary[k] = val.clone();
            }
        }
        return Some(summary);
    }
    if d["kind"] != "calls" || !d["units"].is_null() {
        return None;
    }
    let calls = v.as_array()?;
    let mut h = calls.first()?.clone();
    if calls.iter().any(|call| {
        call.as_object()
            .is_none_or(|obj| obj.values().any(|x| real(x).is_none()))
    }) {
        return None;
    }
    let single = calls.len() == 1 && !replay && fields(m, "observed_step order fingerprint mask_id cohort");
    match r.name() {
        "attention" if single => attention(h, &shape, &d["reduction"]),
        "head" if single => {
            if !matches!((number(&h["reference"])?, dtype), (3, 0..=2) | (2, 0..=1)) {
                return None;
            }
            let positions = number(&h["positions"])?;
            let total = positions
                .checked_add(number(&h["overflow_positions"])?)?
                .checked_add(number(&h["nonfinite_positions"])?)?;
            if !fields(&h,"calls vocab positions overflow_positions nonfinite_positions norm mean log_z gap reference_rms reference")
                || number(&h["calls"])?==0 ||number(&h["vocab"])?!=*shape.last()?||h["vocab"]==0
                ||total>shape[..shape.len()-1].iter().try_fold(1u64,|s,n|s.checked_mul(*n))?.min(4096)
                ||["norm","mean","log_z","gap","reference_rms"].iter().any(|k|(positions>0)!=h.get(*k).is_some())
                ||["norm","gap","reference_rms"].iter().any(|k|real(&h[*k]).is_some_and(|n|n<0.)){return None}
            if let Some(reference) = h.get("reference_rms") {
                h["gap_relative"] = json!(fraction(real(&h["gap"])?, real(reference)?))
            }
            Some(h)
        }
        "residual" | "normalization" if calls.len() == 2 => {
            let (n, masked) = (number(&m["sampled"])?, number(&m["masked"])?);
            let measured = n.checked_sub(masked)?;
            let input = number(&m["input_dtype"])?;
            if input > 3
                || !fields(
                    m,
                    "observed_step order fingerprint mask_id cohort sampled masked mask_digest input_dtype epsilon",
                )
                || (r.name() == "normalization") != m.get("epsilon").is_some()
                || r.name() == "normalization" && real(&m["epsilon"])? < 0.
            {
                return None;
            }
            let (bits, smallest) = precision(&d["reduction"])?;
            let normal = power(bits + smallest);
            let mut branches = calls.clone();
            for (b, storage) in branches.iter_mut().zip([input, dtype]) {
                if !fields(b, "finite nan posinf neginf zeros mean std rms abs_max p01 p50 p99") {
                    return None;
                }
                b["zero_fraction"] = checked_support(d, b, measured, storage, None)?;
            }
            let a = &branches[0];
            let b = &branches[1];
            let mut result = json!({"sampled":n,"masked":masked,"input":a,"output":b});
            if r.name() == "residual" {
                let ratio = if measured > 0
                    && number(&a["finite"])? == measured
                    && number(&b["finite"])? == measured
                    && real(&a["rms"])? > 0.
                {
                    if number(&b["zeros"])? == measured {
                        Some(0.)
                    } else {
                        let before = real(&a["rms"])?;
                        let after = real(&b["rms"])?;
                        if after == 0. || measured > 1 && before.min(after) < normal {
                            None
                        } else {
                            fraction(after, before)
                        }
                    }
                } else {
                    None
                };
                result["rms_ratio"] = json!(ratio)
            }
            Some(result)
        }
        _ => None,
    }
}

// A declared membership is evidence only with a single launch round and
// exactly one attempt per rank. Never fill in missing ranks from a query.
struct Members<'a> {
    steps: BTreeMap<Scope, BTreeMap<i64, &'a Observation>>,
    world: Option<usize>,
    complete: bool,
}
impl<'a> Members<'a> {
    fn new(rows: &'a [Observation], run: &Run, q: &Request) -> Self {
        let order = run.training_attempts();
        let launches = super::launches(rows, run);
        let mut current = BTreeMap::new();
        for r in rows
            .iter()
            .filter(|r| r.descriptor["family"] == "training" && q.contains(r.step))
        {
            if let Some(&(index, _)) = order.get(&r.scope) {
                let slot = current.entry(r.scope.rank).or_insert((index, r.scope));
                if index > slot.0 {
                    *slot = (index, r.scope)
                }
            }
        }
        let mut steps = BTreeMap::<_, BTreeMap<_, _>>::new();
        let mut rounds = BTreeSet::new();
        let mut sizes = BTreeSet::new();
        let mut complete = q.rank.is_none();
        for r in rows.iter().filter(|r| r.descriptor["family"] == "training") {
            // A delayed routing call can refer to a step before its attachment.
            if current.get(&r.scope.rank).is_some_and(|(_, s)| r.scope != *s) {
                continue;
            }
            let value = r.value();
            if let Some(size) = number(&value["batch_plan"]["world_size"]) {
                sizes.insert(size as usize);
            }
            if let Some(stamp) = launches.get(&r.scope) {
                rounds.insert(*stamp);
            } else {
                complete = false
            }
            let local = steps.entry(r.scope).or_default();
            if q.contains(r.step) {
                complete &=
                    verified(r) && local.insert(r.step, r).is_none() && value.get("phase").is_none_or(|p| p == "train");
            }
        }
        let world = sizes.first().copied();
        complete &= rounds.len() == 1
            && sizes.len() == 1
            && world == Some(steps.len())
            && steps.len() > 1
            && steps
                .keys()
                .enumerate()
                .all(|(rank, s)| s.rank == rank as i32 && !gaps(run, *s));
        Self { steps, world, complete }
    }
}

fn replicas(rows: &[&Observation], coverage: &Members<'_>, run: &Run, q: &Request, out: &mut Vec<Value>) {
    let tips = coverage
        .steps
        .values()
        .filter_map(|s| s.last_key_value().map(|(_, r)| *r))
        .collect::<Vec<_>>();
    if !tips.is_empty() && q.rank.is_none() {
        let latest = tips.iter().map(|r| r.step).max().unwrap();
        if coverage.complete && tips.len() == coverage.steps.len() {
            let members=tips.iter().map(|r|json!({"rank":r.scope.rank,"attempt":r.scope.attempt.to_string(),"step":r.step.to_string(),"lag":(i128::from(latest)-i128::from(r.step)).to_string()})).collect::<Vec<_>>();
            out.push(output(
                &tips,
                tips[0].step,
                "rank_progress",
                json!({"members":members}),
                json!({"lag":"steps"}),
                None,
            ))
        } else {
            out.push(unavailable(
                &tips,
                tips[0].step,
                "rank_progress",
                "incomplete_membership",
            ))
        }
    }
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for &r in rows.iter().filter(|r| r.descriptor["family"] == "replica") {
        let d = &r.descriptor;
        groups
            .entry((r.step, r.name(), d["entity"].as_str(), d["group"].to_string()))
            .or_default()
            .push(r);
    }
    for ((step, name, entity, _), mut group) in groups {
        group.sort_by_key(|r| r.scope);
        let first = group[0];
        let d = &first.descriptor;
        let ids = &d["group"];
        let valid = q.rank.is_none()
            && group.len() >= 2
            && first.launch.is_some()
            && (name != "replica" || d["launch_state"] == "known")
            && ids.as_array().is_some_and(|xs| {
                xs.len() == group.len()
                    && xs
                        .iter()
                        .map(Value::as_i64)
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .eq(group.iter().map(|r| Some(i64::from(r.scope.rank))))
            })
            && group.iter().all(|r| {
                r.launch == first.launch
                    && !gaps(run, r.scope)
                    && ["version", "parameter_shape", "dtype", "shape"]
                        .iter()
                        .all(|k| r.descriptor[*k] == d[*k])
            });
        let ranges = first.value().as_array().and_then(|values| {
            (0..values.len())
                .map(|i| {
                    let x = real(&values[i])?;
                    group.iter().try_fold([x, x], |[lo, hi], r| {
                        let y = real(&r.value()[i])?;
                        Some([lo.min(y), hi.max(y)])
                    })
                })
                .collect::<Option<Vec<_>>>()
        });
        if let Some(ranges) = ranges.filter(|_| valid) {
            out.push(output(
                &group,
                step,
                "replica_comparison",
                json!({"name":name,"entity":entity,"group":ids,"ranges":ranges}),
                json!({}),
                None,
            ))
        } else {
            out.push(unavailable(&group, step, "replica_comparison", "incompatible_members"))
        }
    }
}

#[derive(Clone, Default)]
struct Cell {
    count: Option<u128>,
    excluded: bool,
    score: Option<f64>,
    loss: Option<Loss>,
    left_out: Option<u128>,
}
// Preserve integer totals through the entire window. A measured
// fraction, or the final division, is the first floating-point operation.
#[derive(Clone, Copy)]
enum Amount {
    Whole(i128),
    Fraction(f64),
}
impl Amount {
    fn read(v: &Value) -> Option<Self> {
        if let Some(n) = v.as_i64().or_else(|| v.as_str()?.parse::<i64>().ok()) {
            return Some(Self::Whole(i128::from(n)));
        }
        let n = v.as_f64()?;
        Some(if n.fract() == 0. && n.abs() < 2f64.powi(63) {
            Self::Whole(n as i128)
        } else {
            Self::Fraction(n)
        })
    }
    fn text(self) -> String {
        match self {
            Self::Whole(n) => n.to_string(),
            Self::Fraction(n) => n.to_string(),
        }
    }
    fn number(self) -> f64 {
        match self {
            Self::Whole(n) => n as f64,
            Self::Fraction(n) => n,
        }
    }
    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Whole(a), Self::Whole(b)) => Self::Whole(a + b),
            _ => Self::Fraction(self.number() + other.number()),
        }
    }
}
#[derive(Clone)]
struct Loss {
    id: u64,
    reduction: u64,
    sum: Amount,
    support: Amount,
}
impl Loss {
    fn read(id: &Value, kind: &Value, x: &Value, n: &Value) -> Option<Self> {
        let reduction = number(kind)?;
        let (sum, support) = (Amount::read(x)?, Amount::read(n)?);
        if reduction > 2
            || support.number() < 0.
            || reduction != 2 && number(n).is_none()
            || support.number() == 0. && sum.number() != 0.
        {
            return None;
        }
        Some(Self {
            id: number(id)?,
            reduction,
            sum,
            support,
        })
    }
    fn value(&self) -> Value {
        let reduction = ["sum", "count mean", "weighted mean"][self.reduction as usize];
        json!({"id":self.id.to_string(),"reduction":reduction,"sum":self.sum.text(),"support":self.support.text(),"mean":fraction(self.sum.number(),self.support.number())})
    }
    fn add(a: &mut Option<Self>, b: &Option<Self>) {
        if let (Some(x), Some(y)) = (&mut *a, b) {
            if x.id == y.id && x.reduction == y.reduction {
                x.sum = x.sum.add(y.sum);
                x.support = x.support.add(y.support);
                if x.sum.number().is_finite() && x.support.number().is_finite() {
                    return;
                }
            }
        }
        *a = None
    }
}

#[derive(Default, Clone)]
struct Load {
    cells: Vec<Cell>,
    eligible: Option<u128>,
    entropy_support: Option<u128>,
    entropy_sum: Option<f64>,
    max_logit: Option<f64>,
    z_sum: Option<f64>,
    masked: Option<u128>,
    auxiliary: Option<Loss>,
    counters: [Option<u128>; 5],
}
fn count(v: &Value) -> Option<u128> {
    number(v).map(u128::from)
}
fn decimal(x: Option<u128>) -> Option<String> {
    x.map(|n| n.to_string())
}
const COUNTERS: [&str; 5] = ["excluded", "dropped", "unassigned", "unrouted", "left_out"];
impl Load {
    fn add(&mut self, b: &Self) {
        for (x, y) in self.cells.iter_mut().zip(&b.cells) {
            x.count = x.count.zip(y.count).map(|(a, b)| a + b);
            x.score = x.score.zip(y.score).map(|(a, b)| a + b);
            x.left_out = x.left_out.zip(y.left_out).map(|(a, b)| a + b);
            Loss::add(&mut x.loss, &y.loss)
        }
        Loss::add(&mut self.auxiliary, &b.auxiliary);
        for (x, y) in self.counters.iter_mut().zip(b.counters) {
            *x = x.zip(y).map(|(a, b)| a + b)
        }
        let no_tokens = self.entropy_support == Some(0) || self.eligible == Some(0) && self.entropy_support.is_none();
        if b.eligible != Some(0) || b.entropy_support.is_some() {
            if self.eligible == Some(0) && self.entropy_support.is_none() {
                self.entropy_support = b.entropy_support;
                self.masked = b.masked;
            } else {
                self.entropy_support = self.entropy_support.zip(b.entropy_support).map(|(a, b)| a + b);
                self.masked = self.masked.zip(b.masked).map(|(a, b)| a + b);
            }
            if no_tokens {
                self.entropy_sum = b.entropy_sum;
                self.z_sum = b.z_sum;
                self.max_logit = b.max_logit;
            } else if b.entropy_support != Some(0) {
                self.entropy_sum = self.entropy_sum.zip(b.entropy_sum).map(|(a, b)| a + b);
                self.z_sum = self.z_sum.zip(b.z_sum).map(|(a, b)| a + b);
                self.max_logit = self.max_logit.zip(b.max_logit).map(|(a, b)| a.max(b));
            }
        }
        self.eligible = self.eligible.zip(b.eligible).map(|(a, b)| a + b);
    }
    fn summary(&self) -> Value {
        let mut counts = vec![];
        let mut missing = false;
        for c in self.cells.iter().filter(|c| !c.excluded) {
            if let Some(x) = c.count {
                counts.push(x)
            } else {
                missing = true
            }
        }
        counts.sort_unstable();
        let n = counts.len();
        let total = (!missing).then(|| counts.iter().sum::<u128>());
        let positive = total.filter(|&t| t > 0);
        let peak = positive.map(|t| (counts[n - 1] * n as u128) as f64 / t as f64);
        let mut entropy = 0.;
        let cells=self.cells.iter().enumerate().map(|(i,c)|{
            let share=c.count.zip(positive).map(|(x,t)|x as f64/t as f64);
            if let Some(x)=share.filter(|&x|x>0.){entropy-=x*x.ln()}
            let heat=share.map(|x|((x*n as f64).log2()/3.).clamp(-1.,1.));
            json!({"expert":i+1,"count":decimal(c.count),"excluded":c.excluded,"share":share,"heat":heat,"score":c.score,"loss":c.loss.as_ref().map(Loss::value),"left_out":decimal(c.left_out)})
        }).collect::<Vec<_>>();
        let mut counters = json!({});
        for (key, x) in COUNTERS.into_iter().zip(self.counters) {
            counters[key] = json!(decimal(x))
        }
        let support = self.entropy_support.filter(|&s| s > 0).map(|s| s as f64);
        let mean = |v: Option<f64>| fraction(v?, support?);
        json!({"cells":cells,"assignments":decimal(total),"peak":peak,"max_vio":peak.map(|x|x-1.),
            "min":positive.map(|_|counts[0].to_string()),"max":positive.map(|_|counts[n-1].to_string()),
            "min_over_median":positive.and_then(|_|fraction((2*counts[0]) as f64,(counts[n/2]+counts[n-1-n/2]) as f64)),
            "largest_share":positive.map(|t|counts[n-1] as f64/t as f64),
            "dead":total.map(|t|if t==0{0}else{counts.iter().take_while(|&&x|x==0).count()}),
            "load_entropy":positive.map(|_|entropy),"diversity":positive.map(|_|entropy.exp()/n as f64),
            "eligible":decimal(self.eligible),"entropy_support":decimal(self.entropy_support),"masked_logits":decimal(self.masked),"token_entropy":mean(self.entropy_sum),"z_loss":mean(self.z_sum),
            "max_abs_logit":support.and(self.max_logit),"auxiliary":self.auxiliary.as_ref().map(Loss::value),"counters":counters})
    }
}

// Use 64 fractional bits, including the rounding interval of a repeated
// weight. There are at most 4096 i64 counts, so all products fit in i256.
fn weight_bounds(measured: &[(u128, Amount)], active: u128, tolerance: f64) -> (u128, u128) {
    let scale = 1i128 << 64;
    let unit = i256::from(((1. + tolerance) * scale as f64) as i128 + 2048);
    let least = i256::from(((1. - tolerance) * scale as f64) as i128 - 1024);
    let one = i256::from(scale);
    let mut lower = i256::ZERO;
    let mut upper = i256::ZERO;
    let mut starts = vec![0u128; active as usize];
    let mut repeated = vec![];
    for &(count, score) in measured {
        let (a, b) = match score {
            Amount::Whole(n) => (i256::from(n) * one, i256::from(n) * one),
            Amount::Fraction(x) => {
                let margin = if count > 1 {
                    1i128 << (((x.to_bits() >> 52) as i32 - 1023 + 11).max(0))
                } else {
                    0
                };
                let weight = x * scale as f64;
                (
                    i256::from(((weight.floor() as i128) - margin).max(0)),
                    i256::from(weight.ceil() as i128) + i256::from(margin),
                )
            }
        };
        lower += a;
        upper += b;
        let bound = i256::from(count as i128) * unit;
        if a > one {
            repeated.push((bound, a))
        } else if a > i256::ZERO {
            let first = bound / a;
            if first < i256::from(active as i128) {
                starts[first.as_i128() as usize] += 1
            }
        }
    }
    let ceil = |a: i256, b: i256| ((a + b - i256::ONE) / b).as_i128() as u128;
    let mut rows = ceil(lower, unit);
    let mut singles = 0;
    for (i, &begin) in starts.iter().enumerate().skip(1) {
        if rows * i as u128 >= (lower / one).as_i128() as u128 + measured.len() as u128 {
            break;
        }
        singles += begin;
        let mut forced = singles;
        let k = i256::from(i as i128 + 1);
        for &(bound, mass) in &repeated {
            let excess = k * mass - bound;
            if excess > i256::ZERO {
                forced += ceil(excess, k * one - unit)
            }
        }
        rows = rows.max(forced.div_ceil(i as u128));
    }
    (
        rows.max(u128::from(upper > i256::ZERO)),
        (upper / least).as_i128() as u128,
    )
}

// At most two determined weights can occupy one normalized pair. Match
// complementary extrema without expanding a count into individual tokens.
fn paired(mut groups: Vec<(f64, u128)>, tolerance: f64) -> u128 {
    let mut rows = groups.iter().map(|x| x.1).sum::<u128>();
    let (mut lo, mut hi) = (0, groups.len().saturating_sub(1));
    while lo < hi {
        let sum = groups[lo].0 + groups[hi].0;
        if sum / (1. - tolerance) < 1. {
            lo += 1
        } else if sum / (1. + tolerance) > 1. {
            hi -= 1
        } else {
            let used = groups[lo].1.min(groups[hi].1);
            rows -= used;
            groups[lo].1 -= used;
            groups[hi].1 -= used;
            lo += usize::from(groups[lo].1 == 0);
            hi -= usize::from(groups[hi].1 == 0)
        }
    }
    rows
}
struct Slots {
    active: u128,
    retained: u128,
    capacity: u128,
    selected: u128,
    visible: u128,
    low: u128,
    high: u128,
}
impl Slots {
    fn supports(mut self, load: &Load, measured: &[(u128, Amount)], bits: u64) -> Option<()> {
        let tolerance = match bits {
            8 => 2f64.powi(-7),
            11 => 2f64.powi(-10),
            24 => 1e-6,
            53 => 1e-12,
            _ => return None,
        };
        let mut known = vec![];
        let (mut slots, mut whole, mut positive) = (0, 0, 0);
        for &(count, weight) in measured {
            let (floor, ceil) = match weight {
                Amount::Whole(n) => (n as u128, n as u128),
                Amount::Fraction(x) => (x.floor() as u128, x.ceil() as u128),
            };
            if ceil > count || self.active <= 1 && floor != count {
                return None;
            }
            slots += count;
            whole += floor;
            positive += ceil;
            if self.active == 2 && count > 0 && (count == 1 || ceil == 0 || floor == count) {
                known.push((weight.number() / count as f64, count));
            }
        }
        known.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (minimum, maximum) = weight_bounds(measured, self.active, tolerance);
        self.low = self.low.max(minimum).max(paired(known.clone(), tolerance));
        let rows = if self.active > 0 {
            self.selected.div_ceil(self.active)
        } else {
            0
        };
        let mut pools = vec![(self.capacity, slots, false)];
        if load.masked.is_some() {
            let support = load.entropy_support?;
            if rows > support {
                return None;
            }
            self.high = self.high.min(support);
            pools.push((self.visible, positive, true));
            if self.active == 2 {
                let hidden = u128::from(minimum > maximum);
                let fractions = positive - whole + hidden;
                for c in &load.cells {
                    if let Some(n) = c.count.filter(|&n| n > 0) {
                        let own = c.score.map_or(hidden, |s| u128::from(s.fract() != 0.));
                        if n + fractions > self.visible + own {
                            return None;
                        }
                    }
                }
            }
        }
        for (room, observed, visible) in pools {
            let fractional = known
                .iter()
                .copied()
                .filter(|&(v, _)| v < 1. && (!visible || v > 0.))
                .collect();
            let split = observed - whole;
            let extra = observed
                .saturating_sub(maximum)
                .max(minimum.saturating_sub(whole))
                .max(split.div_ceil(2))
                .max(paired(fractional, tolerance));
            if rows + extra > room {
                return None;
            }
            if self.active > 1 {
                self.low = self.low.max(extra.div_ceil(self.active - 1))
            }
            self.high = self
                .high
                .min(room - extra)
                .min((room + self.retained).checked_sub(split)? / 2);
        }
        (self.low <= self.high).then_some(())
    }
}

fn routing(r: &Observation) -> Option<Load> {
    let desc = &r.descriptor;
    let d = &desc["dimensions"];
    let m = &r.item["metadata"];
    let values = r.value().as_array()?;
    let n = number(&d["experts"])? as usize;
    let k = count(&d["top_k"])?;
    let eligible = count(&m["eligible"])?;
    let flag = |name: &str| match d.get(name) {
        None => Some(0),
        Some(v) => number(v).filter(|&x| x <= 1).map(|x| x as usize),
    };
    let mark = flag("has_exclusions")?;
    let score = flag("has_scores")?;
    let loss = d.get("loss_id").is_some();
    let width = 1 + mark + score + 2 * usize::from(loss);
    if !fields(d,"router_id expert_set config_id mask_id experts top_k stage scoring shard_id replica_id has_scores has_exclusions loss_id loss_reduction auxiliary_id auxiliary_reduction")
        ||!fields(m,"observed_step call eligible excluded dropped unassigned unrouted invalid_counters score_bits entropy_support entropy_sum max_abs_logit masked_logits z_loss_sum auxiliary_sum auxiliary_support")
        ||["units","reduction","cadence"].iter().any(|k|!desc[*k].is_null())
        ||d.as_object()?.values().any(|n|number(n).is_none())
        ||loss!=d.get("loss_reduction").is_some()
        ||loss&&number(&d["loss_reduction"])? > 2
        || d.get("auxiliary_id").is_some()!=d.get("auxiliary_reduction").is_some()
        || d.get("auxiliary_id").is_some()!=m.get("auxiliary_support").is_some()
        || d.get("auxiliary_id").is_some()!=m.get("auxiliary_sum").is_some()
        || ["entropy_support","masked_logits"].iter().any(|k|m.get(*k).is_some_and(|v|number(v).is_none()))
        || m.get("score_bits").is_some()&&(score==0||!matches!(number(&m["score_bits"]),Some(8|11|24|53)))
        ||desc["version"] != 1
        || desc["population"] != "assignments"
        || desc["dtype"] != "number"
        || desc["axes"] != json!(["expert", "field"])
        || desc["shape"] != json!([n, width])
        || n.checked_mul(width)? != values.len()
        || k == 0
        || k > n as u128
        || !desc["entity"].is_null()
        || number(&d["stage"])? > 1
        || number(&d["scoring"])? > 1
        || (r.name() != "assignments" && r.name() != format!("assignments/{}", number(&d["router_id"])?))
        || ["router_id", "mask_id", "config_id", "expert_set"]
            .iter()
            .any(|k| number(&d[*k]).is_none())
        || number(&m["call"]).is_none()
    {
        return None;
    }
    let mut load = Load {
        eligible: Some(eligible),
        entropy_support: count(&m["entropy_support"]),
        masked: count(&m["masked_logits"]),
        ..Default::default()
    };
    let mut total = 0;
    let mut missing = 0u128;
    let mut active = 0u128;
    let mut largest = 0;
    let mut measured = vec![];
    for row in values.chunks_exact(width) {
        let excluded = mark == 1 && number(&row[1])? == 1;
        let c = count(&row[0]);
        if mark == 1 && number(&row[1])? > 1 || !row[0].is_null() && c.is_none() || excluded && c.is_some() {
            return None;
        }
        let mut cell = Cell {
            count: c,
            excluded,
            ..Default::default()
        };
        if !excluded {
            active += 1;
            if let Some(count) = c {
                total += count;
                largest = largest.max(count)
            } else {
                missing += 1
            }
        }
        if score == 1 && !row[1 + mark].is_null() {
            let v = Amount::read(&row[1 + mark])?;
            if !(0.0..=c? as f64).contains(&v.number()) {
                return None;
            }
            measured.push((c?, v));
            cell.score = Some(v.number())
        }
        if loss && (!row[width - 2].is_null() || !row[width - 1].is_null()) {
            let v = Loss::read(&d["loss_id"], &d["loss_reduction"], &row[width - 2], &row[width - 1])?;
            if c? == 0 && v.support.number() != 0. {
                return None;
            }
            cell.loss = Some(v)
        }
        load.cells.push(cell)
    }
    let invalid = match m.get("invalid_counters") {
        Some(v) => number(v).filter(|&n| n < 16)?,
        None => 0,
    };
    for (i, k) in COUNTERS[..4].iter().enumerate() {
        if let Some(x) = m.get(*k) {
            if invalid & (1 << i) != 0 {
                return None;
            }
            load.counters[i] = Some(count(x)?)
        }
    }
    let selected = d["stage"] == 0;
    let dropped = load.counters[1];
    if selected && dropped.unwrap_or(0) > 0 {
        return None;
    }
    let unused = (k - k.min(active)) * eligible;
    let unassigned = load.counters[2].unwrap_or(unused);
    let available = (eligible * k)
        .checked_sub(dropped.unwrap_or(0))?
        .checked_sub(unassigned)?;
    let required = if (selected || dropped.is_some()) && load.counters[2].is_some() {
        available
    } else {
        total
    };
    if unassigned < unused || total > available {
        return None;
    }
    let choices = k.min(active);
    let mut low = largest;
    let mut high = eligible.min(available);
    if let Some(unrouted) = load.counters[3] {
        let routed = eligible.checked_sub(unrouted)?;
        low = low.max(routed);
        high = high.min(routed);
    }
    if choices > 0 {
        low = low.max(required.div_ceil(choices))
    }
    if missing > 0 {
        low = low.max((required - total).div_ceil(missing))
    } else {
        if total != required {
            return None;
        }
        high = high.min(total);
    }
    if low > high {
        return None;
    }
    if d.get("auxiliary_id").is_some() || m.get("auxiliary_sum").is_some() {
        load.auxiliary = Some(Loss::read(
            &d["auxiliary_id"],
            &d["auxiliary_reduction"],
            &m["auxiliary_sum"],
            &m["auxiliary_support"],
        )?);
    }
    let support = load.entropy_support.unwrap_or(0);
    let visible = match load.masked {
        Some(masked) => (eligible * active).checked_sub(masked)?,
        None => support * active,
    };
    if support > eligible || visible < support || visible > support * active {
        return None;
    }
    if let Some(whole) = visible.checked_div(support) {
        let sum = real(&m["entropy_sum"])?;
        let max = real(&m["max_abs_logit"])?;
        let extra = visible % support;
        let limit = (support - extra) as f64 * (whole as f64).ln() + extra as f64 * ((whole + 1) as f64).ln();
        if sum < 0. || max < 0. || sum > limit * (1. + 1e-6) {
            return None;
        }
        load.entropy_sum = Some(sum);
        load.max_logit = Some(max);
        if let Some(z) = m.get("z_loss_sum") {
            if d["scoring"] != 0 || real(z)? < 0. {
                return None;
            }
            load.z_sum = real(z)
        }
    } else if load.entropy_support.is_some() != load.masked.is_some()
        || ["entropy_sum", "max_abs_logit", "z_loss_sum"]
            .iter()
            .any(|k| m.get(*k).is_some())
    {
        return None;
    }
    if score == 1 {
        let retained = if missing > 0 { available } else { total };
        let dropped = if selected { Some(0) } else { dropped };
        let capacity = dropped.map_or(available, |lost| retained + lost);
        let chosen = if load.counters[2].is_some() {
            capacity
        } else {
            total + dropped.unwrap_or(0)
        };
        Slots {
            active: choices,
            retained,
            capacity,
            selected: chosen,
            visible,
            low,
            high,
        }
        .supports(&load, &measured, number(&m["score_bits"]).unwrap_or(24))?;
    }
    Some(load)
}

struct Column<'a> {
    row: &'a Observation,
    step: i64,
    inputs: Vec<&'a Observation>,
    load: Load,
}
fn legacy(r: &Observation, inputs: &[&Observation]) -> Option<Load> {
    let mut load = Load::default();
    for x in r.value().as_array()? {
        load.cells.push(Cell {
            count: Some(count(x)?),
            ..Default::default()
        });
    }
    let find = |key: &str| inputs.iter().find(|x| x.name() == key);
    if let Some(n) = find("moe_unassigned") {
        load.counters[2] = count(n.value())
    }
    if let Some(left) = find("moe_left_out") {
        let data = left.value().as_array()?;
        if data.len() != load.cells.len() {
            return None;
        }
        for (x, n) in load.cells.iter_mut().zip(data) {
            x.left_out = count(n)
        }
        load.counters[4] = load.cells.iter().map(|c| c.left_out).sum();
    }
    if find("tokens").is_some_and(|x| count(x.value()) == Some(0))
        || find("token_entropy").is_some_and(|x| matches!(x.item["reason"].as_str(), Some("held" | "no_tokens")))
    {
        load.entropy_support = Some(0);
    } else if let Some(e) = find("token_entropy") {
        let scoring = &e.descriptor["scoring"];
        let compatible = |k: &str| find(k).filter(|x| x.descriptor["scoring"] == *scoring);
        if let Some(n) = compatible("tokens").and_then(|x| count(x.value())) {
            load.entropy_support = Some(n);
            if n > 0 {
                let metric = |k: &str| real(compatible(k)?.value()).filter(|&x| x >= 0.);
                load.entropy_sum = real(e.value())
                    .filter(|&x| x >= 0. && x <= (load.cells.len() as f64).ln() * (1. + 1e-6))
                    .map(|x| x * n as f64);
                load.max_logit = metric("max_abs_logit");
                if scoring == "softmax" {
                    load.z_sum = metric("z_loss").map(|x| x * n as f64)
                }
            }
        }
    }
    Some(load)
}

fn aggregate(columns: &[&Column], kind: &str, reason: Option<&str>) -> Value {
    let first = columns[0];
    let mut load = first.load.clone();
    let mut seen = BTreeSet::new();
    for c in columns {
        let shard = number(&c.row.descriptor["dimensions"]["shard_id"]);
        if kind.starts_with("pooled_") && shard.is_some() && !seen.insert((c.step, shard)) {
            continue;
        }
        if !std::ptr::eq(*c, first) {
            load.add(&c.load)
        }
    }
    let mut v = load.summary();
    let reason = reason.or_else(|| v["assignments"].is_null().then_some("missing_counts"));
    v["entity"] = first.row.descriptor["entity"].clone();
    v["members"]=Value::Array(columns.iter().map(|c|{
        let mut member=json!({"rank":c.row.scope.rank,"attempt":c.row.scope.attempt.to_string(),"step":c.step.to_string()});
        let d=&c.row.descriptor["dimensions"];
        if d.is_object(){
            for key in ["router_id","shard_id","replica_id","stage","top_k"]{
                if let Some(n)=d.get(key){member[key]=n.clone()}
            }
            member["call"]=c.row.item["metadata"]["call"].clone();
            if c.inputs.len()>1{member["input_count"]=json!(c.inputs.len());}
        }
        member
    }).collect());
    let inputs = columns
        .iter()
        .flat_map(|c| c.inputs.iter().copied())
        .collect::<Vec<_>>();
    output(
        &inputs,
        columns.last().unwrap().step,
        kind,
        v,
        json!({"assignments":"count","token_entropy":"nats","heat":"scaled_log2_share"}),
        reason,
    )
}

// Compare validated routing facts after applying the same defaults that
// the named reader uses. Optional all-zero exclusion masks do not change
// ownership. Never compare rounded aggregate loads to identify a copy.
fn same_claim(a: &Observation, b: &Observation) -> bool {
    fn normalized(r: &Observation) -> Value {
        let d = &r.descriptor["dimensions"];
        let mut meta = r.item["metadata"].clone();
        let m = meta.as_object_mut().unwrap();
        m.entry("invalid_counters").or_insert(json!(0));
        if d["has_scores"] == 1 {
            m.entry("score_bits").or_insert(json!(24));
        }
        let marked = d["has_exclusions"] == 1;
        let width = number(&r.descriptor["shape"][1]).unwrap() as usize;
        let data = r
            .value()
            .as_array()
            .unwrap()
            .chunks_exact(width)
            .map(|row| {
                let fields = &row[1 + usize::from(marked)..];
                json!([row[0], marked && row[1] == 1, fields])
            })
            .collect::<Vec<_>>();
        json!([
            d["router_id"],
            d["config_id"],
            d["mask_id"],
            d["expert_set"],
            d["top_k"],
            d["stage"],
            d["scoring"],
            d["loss_id"],
            d["loss_reduction"],
            d["auxiliary_id"],
            d["auxiliary_reduction"],
            meta,
            data
        ])
    }
    normalized(a) == normalized(b)
}

impl Column<'_> {
    fn scoring(&self) -> Option<&str> {
        self.inputs.iter().find_map(|r| r.descriptor["scoring"].as_str())
    }
    fn same_population(&self, other: &Self) -> bool {
        let (a, b) = (&self.row.descriptor, &other.row.descriptor);
        a["top_k"] == b["top_k"]
            && ["top_k", "config_id", "expert_set", "mask_id", "scoring"]
                .iter()
                .all(|k| a["dimensions"][*k] == b["dimensions"][*k])
            && self
                .load
                .cells
                .iter()
                .map(|x| x.excluded)
                .eq(other.load.cells.iter().map(|x| x.excluded))
    }
    fn matches_copy(&self, other: &Self) -> bool {
        let (a, b) = (&self.row.descriptor["dimensions"], &other.row.descriptor["dimensions"]);
        number(&a["replica_id"]).is_some() && number(&b["replica_id"]).is_some() && same_claim(self.row, other.row)
    }
}

type StreamKey = (Scope, Option<u64>, Option<u64>);
type Streams<'a> = BTreeMap<StreamKey, Vec<Column<'a>>>;

// Compare entire ordered streams, not just their endpoints or a matching
// subrange of compatible visits. Copies remain contributors but count once.
fn aligned(streams: &Streams<'_>, coverage: &Members<'_>) -> bool {
    let first = streams.first_key_value().unwrap().1;
    let scopes = streams.keys().map(|k| k.0).collect::<BTreeSet<_>>();
    if !coverage.complete || !scopes.into_iter().eq(coverage.steps.keys().copied()) {
        return false;
    }
    let mut shards = BTreeMap::new();
    let mut modes = vec![None; first.len()];
    for (&(scope, shard, _), stream) in streams {
        let copy = match shard {
            Some(id) => shards.insert(id, stream),
            None if stream[0].row.descriptor["family"] == "router" => {
                if !stream.iter().map(|c| c.step).eq(coverage.steps[&scope].keys().copied()) {
                    return false;
                }
                None
            }
            None => return false,
        };
        if stream.len() != first.len() {
            return false;
        }
        for (i, c) in stream.iter().enumerate() {
            let d = &c.row.descriptor;
            if first[i].step != c.step
                || !first[i].same_population(c)
                || c.load.cells.iter().any(|x| !x.excluded && x.count.is_none())
                || d["family"] == "router"
                    && number(&d["top_k"]).is_none_or(|k| k == 0 || k > c.load.cells.len() as u64)
                || copy.is_some_and(|other| !c.matches_copy(&other[i]))
            {
                return false;
            }
            if let Some(mode) = c.scoring() {
                if modes[i].replace(mode).is_some_and(|old| old != mode) {
                    return false;
                }
            }
        }
    }
    true
}

fn experts(rows: &[&Observation], coverage: &Members<'_>, run: &Run, q: &Request, out: &mut Vec<Value>) -> Option<()> {
    let mut sources = BTreeMap::<_, Vec<_>>::new();
    let mut room = 131072usize;
    for &r in rows.iter().filter(|r| r.descriptor["family"] != "training") {
        let d = &r.descriptor;
        let settings = &d["dimensions"];
        let router = if d["family"] == "router" {
            json!(["record", d["entity"]])
        } else {
            json!([
                "routing",
                settings["router_id"],
                settings["stage"],
                r.item["metadata"]["call"]
            ])
        };
        let stream = (r.scope, number(&settings["shard_id"]), number(&settings["replica_id"]));
        sources
            .entry((router.to_string(), stream, observed(r)?))
            .or_default()
            .push(r);
    }
    let mut groups = BTreeMap::<_, Streams<'_>>::new();
    let mut complete = out.is_empty();
    for ((key, stream, step), mut inputs) in sources {
        inputs.sort_by_key(|r| r.name() != "counts");
        let r = inputs[0];
        let d = &r.descriptor;
        let mut names = BTreeSet::new();
        let data = if d["source"] == "routing" {
            routing(r).filter(|_| {
                inputs[1..]
                    .iter()
                    .all(|other| routing(other).is_some() && same_claim(r, other))
            })
        } else if r.name() == "counts" && inputs.iter().all(|x| names.insert(x.name())) {
            legacy(r, &inputs)
        } else {
            None
        };
        let Some(load) = data else {
            out.push(unavailable(&inputs, step, "expert_column", "invalid_input"));
            complete = false;
            continue;
        };
        room = room.checked_sub(load.cells.len())?;
        let col = Column {
            row: r,
            step,
            inputs,
            load,
        };
        out.push(aggregate(&[&col], "expert_column", None));
        groups.entry(key).or_default().entry(stream).or_default().push(col);
    }
    // A count vector can already represent every rank. Read the declaration
    // from the entire generation, even if this window excludes its first row.
    let mut declarations = BTreeMap::new();
    for k in run
        .sorted
        .keys()
        .filter(|k| k.family == "router" && k.name == "moe_source")
    {
        let (Some(scope), Some(entity)) = (k.scope, k.entity.as_deref()) else {
            continue;
        };
        let claim = serde_json::from_str::<Value>(&k.semantics)
            .ok()
            .filter(|v| v["routing_form"].is_string());
        declarations
            .entry((scope, entity))
            .and_modify(|v| {
                if v != &claim {
                    *v = None
                }
            })
            .or_insert(claim);
    }
    let declaration = |row: &Observation| {
        if row.descriptor["family"] != "router" {
            return Some(Value::Null);
        }
        let entity = row.descriptor["entity"].as_str()?;
        declarations
            .get(&(row.scope, entity))
            .cloned()
            .unwrap_or(Some(Value::Null))
    };
    for streams in groups.values() {
        let mut agrees = complete && aligned(streams, coverage);
        if streams.len() > 1 {
            let mut claims = streams.values().map(|stream| declaration(stream[0].row));
            if let Some(first) = claims.next() {
                agrees &= first.as_ref().is_some_and(|v| {
                    v.is_null()
                        || matches!(v["routing_form"].as_str(), Some("scores" | "indices" | "map"))
                            && matches!(v["routing_point"].as_str(), Some("requested" | "unknown"))
                }) && claims.all(|other| other == first);
            }
        }
        let mut visits = vec![];
        for (&(scope, _, _), stream) in streams {
            if declaration(stream[0].row).is_none() {
                let inputs = stream.iter().flat_map(|c| c.inputs.iter().copied()).collect::<Vec<_>>();
                out.push(unavailable(
                    &inputs,
                    stream.last()?.step,
                    "expert_window",
                    "invalid_input",
                ));
                agrees = false;
                continue;
            }
            let modes = stream.iter().filter_map(Column::scoring).collect::<BTreeSet<_>>();
            let segments = stream
                .chunk_by(|a, b| a.same_population(b) && (modes.len() <= 1 || a.scoring() == b.scoring()))
                .collect::<Vec<_>>();
            let partial =
                gaps(run, scope) || !complete || q.rank.is_none() && coverage.world.is_some_and(|n| n > 1) && !agrees;
            for segment in &segments {
                out.push(aggregate(
                    &segment.iter().collect::<Vec<_>>(),
                    "expert_window",
                    partial.then_some("incomplete_support"),
                ))
            }
            visits.push(segments);
        }
        agrees &= visits
            .iter()
            .all(|stream| stream.iter().map(|x| x.len()).eq(visits[0].iter().map(|x| x.len())));
        if agrees {
            for (i, visit) in visits[0].iter().enumerate() {
                let mut pooled = vec![];
                for j in 0..visit.len() {
                    let members = visits.iter().map(|stream| &stream[i][j]).collect::<Vec<_>>();
                    out.push(aggregate(&members, "pooled_column", None));
                    pooled.extend(members)
                }
                out.push(aggregate(&pooled, "pooled_window", None))
            }
        }
    }
    Some(())
}
