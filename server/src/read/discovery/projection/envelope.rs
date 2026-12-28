//! Fixed step-domain buckets. Encounter order within and between parts is immaterial.
use super::super::structured::increasing;
use super::{extent, extract, Position, Selection};
use serde_json::{json, Value};
use std::cmp::Ordering;

#[derive(Clone)]
struct Extremum {
    pos: Position,
    value: Value,
    precision: Value,
    displaced: bool,
    skipped: Option<(i64, i64)>,
    comparison: Option<Value>,
}

impl Extremum {
    fn json(&self) -> Value {
        let mut at = self.pos.json();
        at["ordinal"] = json!(self.pos.ordinal.map(|n| n.to_string()));
        at["value"] = self.value.clone();
        at["precision"] = self.precision.clone();
        at["displaced"] = json!(self.displaced);
        if let Some(comparison) = &self.comparison {
            at["comparison"] = comparison.clone();
        }
        if let Some((skipped, of)) = self.skipped {
            at["step_skipped_part"] = json!({"skipped":skipped,"of":of});
        }
        at
    }
}

#[derive(Default)]
struct Bucket {
    min: Option<Extremum>,
    max: Option<Extremum>,
    count: u64,
    nan: u64,
    posinf: u64,
    neginf: u64,
    masked: u64,
    lo: i64,
    hi: i64,
}

/// Outside signed i64 compare the original decimal digits to the exact
/// integer part of the other number. A float's fraction breaks an integer tie.
fn compare(left: &Value, right: &Value) -> Ordering {
    fn decimal(v: &Value) -> (String, f64) {
        if let Some(digits) = v.as_str() {
            return (digits.to_owned(), 0.0);
        }
        if v.is_f64() {
            let f = v.as_f64().unwrap();
            let n = if f.abs() < 1.0 {
                "0".to_owned()
            } else {
                format!("{:.0}", f.trunc())
            };
            return (n, f.fract());
        }
        (v.to_string(), 0.0)
    }
    if let (Some(a), Some(b)) = (left.as_bool(), right.as_bool()) {
        return a.cmp(&b);
    }
    if left.is_boolean() {
        return compare(&json!(i64::from(left == true)), right);
    }
    if right.is_boolean() {
        return compare(left, &json!(i64::from(right == true)));
    }
    if [left, right].iter().all(|v| v.is_i64() || v.is_f64()) {
        return if increasing(left, right) {
            Ordering::Less
        } else if increasing(right, left) {
            Ordering::Greater
        } else {
            Ordering::Equal
        };
    }
    let (a, af) = decimal(left);
    let (b, bf) = decimal(right);
    let negative = a.starts_with('-');
    let magnitude = a.len().cmp(&b.len()).then_with(|| a.cmp(&b));
    b.starts_with('-')
        .cmp(&negative)
        .then(if negative { magnitude.reverse() } else { magnitude })
        .then_with(|| af.partial_cmp(&bf).unwrap())
}

impl Bucket {
    fn digits(&self) -> usize {
        [&self.min, &self.max]
            .into_iter()
            .flatten()
            .filter_map(|v| v.value.as_str())
            .map(str::len)
            .sum()
    }

    fn include(&mut self, x: Extremum) {
        let earlier = |old: &Extremum, direction| {
            let order = compare(&x.value, &old.value);
            order == direction || (order == Ordering::Equal && x.pos < old.pos)
        };
        let low = self.min.as_ref().is_none_or(|m| earlier(m, Ordering::Less));
        let high = self.max.as_ref().is_none_or(|m| earlier(m, Ordering::Greater));
        if low {
            self.min = Some(x.clone());
        }
        if high {
            self.max = Some(x);
        }
    }

    fn merge(&mut self, b: Self) {
        if self.count == 0 {
            *self = b;
            return;
        }
        self.count += b.count;
        self.nan += b.nan;
        self.posinf += b.posinf;
        self.neginf += b.neginf;
        self.masked += b.masked;
        self.lo = self.lo.min(b.lo);
        self.hi = self.hi.max(b.hi);
        for extreme in [b.min, b.max].into_iter().flatten() {
            self.include(extreme);
        }
    }
}

#[derive(Default)]
pub(super) struct Envelope {
    bins: std::collections::BTreeMap<i128, Bucket>,
    shift: u32,
    digits: usize,
}

impl Envelope {
    /// Only ordinary scalar integers can use 4,300 digits. Reserve the other
    /// MiB for the bounded keys, coordinates, support and envelope metadata.
    fn bound(&mut self) {
        while self.digits > 1024 * 1024 {
            for (i, b) in std::mem::take(&mut self.bins) {
                self.bins.entry(i / 2).or_default().merge(b);
            }
            self.shift += 1;
            self.digits = self.bins.values().map(Bucket::digits).sum();
        }
    }

    pub(super) fn add(&mut self, item: &Value, p: Position, q: &Selection) -> bool {
        let v = &item["value"];
        let masked = item["mask"] == false;
        if !(masked
            || v.is_number()
            || v.is_boolean()
            || super::super::structured::number(v)
            || v.is_string() && item["precision"] == "int")
        {
            return false;
        }
        let i = (i128::from(p.step) - q.from) * q.buckets / (q.to - q.from);
        let b = self.bins.entry(i >> self.shift).or_default();
        self.digits -= b.digits();
        if b.count == 0 {
            b.lo = p.step;
            b.hi = p.step;
        }
        b.lo = b.lo.min(p.step);
        b.hi = b.hi.max(p.step);
        b.count += 1;
        match v.as_str() {
            Some("nan") => b.nan += 1,
            Some("inf") => b.posinf += 1,
            Some("-inf") => b.neginf += 1,
            _ if masked => b.masked += 1,
            _ => {
                let pair = &item["step_skipped_part"];
                b.include(Extremum {
                    pos: p,
                    value: v.clone(),
                    precision: item["precision"].clone(),
                    comparison: item.get("comparison").cloned(),
                    displaced: item["displaced"] == true,
                    skipped: pair["skipped"].as_i64().zip(pair["of"].as_i64()),
                });
            }
        }
        self.digits += b.digits();
        self.bound();
        true
    }

    pub(super) fn finish(self, q: &Selection, page: &mut super::Page, reply: &mut Value) {
        let width = 1i128 << self.shift;
        reply["effective_buckets"] = json!((q.buckets + width - 1) / width);
        reply["thinned"] = json!(self.shift != 0);
        let boundary = |i: i128| q.from + ((i * width).min(q.buckets) * (q.to - q.from) + q.buckets - 1) / q.buckets;
        for (i, b) in self.bins {
            let mut item = json!({"range":extent(boundary(i),boundary(i+1)),"actual":extent(i128::from(b.lo),i128::from(b.hi)+1),
                "count":b.count,"nan":b.nan,"posinf":b.posinf,"neginf":b.neginf,"masked":b.masked,
                "min":b.min.as_ref().map(Extremum::json),"max":b.max.as_ref().map(Extremum::json)});
            extract::precise(&mut item);
            if b.count > 1 {
                reply["thinned"] = json!(true);
            }
            page.items.push(serde_json::value::to_raw_value(&item).unwrap());
        }
    }
}
