//! Match historical checkpoint observations by producer identity, never by proximity to a step.
use super::super::super::recovery::component;
use super::{number, Observation, Request, Run, Scope};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

type Event = (Scope, u64);

#[derive(Default)]
struct Unique<'a> {
    first: Option<&'a Observation>,
    conflict: bool,
}

impl<'a> Unique<'a> {
    fn add(&mut self, item: &'a Observation) {
        let prior = self.first.get_or_insert(item);
        self.conflict |= prior.name() != item.name() || !same_observation(prior.value(), item.value());
    }

    fn get(&self) -> Option<&'a Observation> {
        self.first.filter(|_| !self.conflict)
    }
}

fn parent(fields: &Value) -> Option<Event> {
    Some((
        Scope {
            rank: number(&fields["parent_rank"])? as i32,
            attempt: number(&fields["parent_attempt"])? as i64,
        },
        number(&fields["parent_id"])?,
    ))
}

fn matches_save(load: &Observation, save: &Observation) -> bool {
    let a = &load.value()[0];
    let b = &save.value()[0];
    save.name() == "save"
        && (save.scope != load.scope || number(&b["ordinal"]) < number(&a["ordinal"]))
        && (a["saved_before_first"] != true || b["before_first"] == true)
        && (a.get("saved_after_step").is_none() || a["saved_after_step"] == b["after_step"])
}

// Public projections widen large integers to strings. Never round them to the nearest float.
fn equal(a: &Value, b: &Value) -> bool {
    let same = |n: &Value, f: &Value| {
        f.is_f64()
            && number(n)
                .zip(f.as_f64())
                .is_some_and(|(n, f)| f.fract() == 0. && i128::from(n) == f as i128)
    };
    a == b || same(a, b) || same(b, a)
}

fn same_observation(a: &Value, b: &Value) -> bool {
    a == b
        || a[0] == b[0]
            && a[1].as_object().zip(b[1].as_object()).is_some_and(|(x, y)| {
                x.len() == y.len() && x.iter().all(|(key, v)| y.get(key).is_some_and(|other| equal(v, other)))
            })
}

fn compare(selectors: &str, reading: &str, saved: &Value, loaded: &Value, post: &Value) -> &'static str {
    if loaded["loaded"] != true || loaded["inferred"] == true || loaded["observed"] == false || post["loaded"] == false
    {
        return "unverified";
    }
    for v in [saved, loaded, post] {
        if ["missing", "refused", "redacted", "unavailable"]
            .iter()
            .any(|&k| v[k] == true)
            || v["present"] == false
            || v["inspected"] == false
        {
            return "unverified";
        }
    }
    let mut scope = ["source_id", "boundary_id"]
        .into_iter()
        .chain(selectors.split_ascii_whitespace());
    for v in [saved, post] {
        if v["observed"] != true
            || v["before_use"] != true
            || v.get(reading).is_none()
            || scope.clone().any(|k| v.get(k).is_none())
        {
            return "unverified";
        }
    }
    if scope.any(|k| saved[k] != post[k] || loaded.get(k).is_some_and(|v| *v != saved[k]))
        || loaded.get(reading).is_some_and(|v| !equal(v, &saved[reading]))
    {
        return "incompatible";
    }
    if equal(&saved[reading], &post[reading]) {
        "verified"
    } else {
        "mismatch"
    }
}

pub(super) fn read(rows: &[Observation], run: &Run, q: &Request) -> Vec<Value> {
    let mut events = BTreeMap::<Event, Unique>::new();
    let mut ordinals = BTreeMap::new();
    let mut conflicts = BTreeSet::new();
    let mut receipts = BTreeMap::<Event, Unique>::new();
    let mut parts = BTreeMap::<_, [Unique; 2]>::new();
    let mut results = vec![];
    let selected = |r: &Observation| q.includes(r.scope) && q.contains(r.step);
    for r in rows {
        if !r.usable() || r.descriptor["source"] != "continuity" {
            if selected(r) && r.item.get("source_omitted").is_none() {
                results.push(r.result(
                    "gap",
                    Value::Null,
                    json!({}),
                    r.item["reason"].as_str().or(Some("unreadable")),
                ));
            }
            continue;
        }
        // The continuity projection validates each identity and strips redacted fields.
        let fields = &r.value()[0];
        let key = (r.scope, number(&fields["event_id"]).unwrap());
        match r.name() {
            "receipt" => receipts.entry(key).or_default().add(r),
            "save" | "load" => {
                let owner = (r.scope, number(&fields["ordinal"]).unwrap());
                if let Some(prior) = ordinals.insert(owner, key).filter(|&k| k != key) {
                    conflicts.extend([prior, key]);
                }
                events.entry(key).or_default().add(r);
            }
            name => {
                let id = (key, name, number(&fields["slot"]).unwrap());
                parts.entry(id).or_default()[usize::from(fields["post_load"] == true)].add(r);
            }
        }
    }
    let event = |k: &Event| events.get(k)?.get().filter(|_| !conflicts.contains(k));
    let partial =
        run.incomplete_history || run.missing > run.gaps.len() || run.gaps.iter().any(|g| g["domain"] == "step");
    for (&(key, name, slot), [facts, after]) in &parts {
        let Some(row) = event(&key) else {
            if let Some(r) = facts.first.or(after.first).filter(|r| selected(r)) {
                let reason = if events.contains_key(&key) {
                    "conflict"
                } else {
                    "orphan"
                };
                results.push(r.result("gap", Value::Null, json!({}), Some(reason)));
            }
            continue;
        };
        if !selected(row) {
            continue;
        }
        let load = row.name() == "load";
        let fields = &row.value()[0];
        let key_before = parent(fields);
        let save = key_before.and_then(|k| event(&k)).filter(|s| matches_save(row, s));
        let receipt = key_before.and_then(|k| receipts.get(&k));
        let before = key_before.and_then(|k| parts.get(&(k, name, slot))).map(|p| &p[0]);
        let saved = if load {
            before.filter(|_| save.is_some()).and_then(Unique::get)
        } else {
            facts.get()
        };
        let loaded = facts.get().filter(|_| load);
        let post = after.get().filter(|_| load);
        let conflict = facts.conflict
            || after.conflict
            || before.is_some_and(|v| v.conflict)
            || receipt.is_some_and(|v| v.conflict)
            || key_before.is_some_and(|k| events.contains_key(&k) && save.is_none());
        let reason = if conflict {
            Some("conflict")
        } else if partial {
            Some("incomplete_history")
        } else if !load {
            after.first.is_some().then_some("unexpected_post_load")
        } else if let Some(s) = save {
            if receipt.and_then(Unique::get).is_none() {
                Some("pending")
            } else if receipt.and_then(Unique::get).unwrap().value()[0]["success"] != true {
                Some("failed")
            } else if fields["remapped"] != true
                && (row.scope.rank != s.scope.rank || fields["group"] != s.value()[0]["group"])
            {
                Some("remap_required")
            } else {
                None
            }
        } else {
            Some("missing_parent")
        };
        let spec = component(name).unwrap();
        let (selectors, reading) = spec.rsplit_once(' ').unwrap_or(("", spec));
        let observation = |r: &Observation| r.value()[1].clone();
        let a = saved.map_or(Value::Null, observation);
        let b = loaded.map_or(Value::Null, observation);
        let c = post.map_or(Value::Null, observation);
        let result = load.then(|| {
            if reason.is_some() {
                "unverified"
            } else {
                compare(selectors, reading, &a, &b, &c)
            }
        });
        let reason = reason.or((result == Some("unverified")).then_some("unverified"));
        let step = |r: &Observation| r.step.to_string();
        let value = json!({"event_id":key.1.to_string(),"kind":row.name(),"name":name,"slot":slot.to_string(),
            "parent":key_before.map(|(s,id)| json!({"rank":s.rank,"attempt":s.attempt.to_string(),"event_id":id.to_string()})),
            "reading":reading,"saved":a,"loaded":b,"post":c,"result":result,
            "attached_steps":{"saved":saved.map(step),"loaded":loaded.map(step),"post":post.map(step)}});
        let mut item = row.result("recovery_component", value, json!({}), reason);
        item["inputs"] = [Some(row), save, receipt.and_then(Unique::get), saved, loaded, post]
            .into_iter()
            .flatten()
            .map(Observation::reference)
            .collect();
        results.push(item);
    }
    results
}
