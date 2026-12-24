//! Join rank zero's previous and current setup, retaining the sender's number tokens.
use std::collections::BTreeMap;

use chrono::{DateTime, FixedOffset};
use serde_json::value::{to_raw_value, RawValue};

use crate::ingest::MANIFEST_MAX_BYTES;
use crate::read::Json;

type Fields = BTreeMap<String, Box<RawValue>>;

fn instant(raw: &RawValue) -> Option<DateTime<FixedOffset>> {
    let text = serde_json::from_str::<String>(raw.get()).ok()?;
    DateTime::parse_from_rfc3339(&text)
        .or_else(|_| DateTime::parse_from_str(&text, "%Y-%m-%dT%H:%M:%S%.f%z"))
        .ok()
}

fn creation(fields: &Fields) -> Option<DateTime<FixedOffset>> {
    instant(fields.get("created_at")?)
}

// The preceding publisher may still establish a distinct reading after the
// server coalesces starts. A local count alone cannot prove a lineage.
#[derive(Clone, Copy)]
pub(crate) struct LocalGroup {
    first: DateTime<FixedOffset>,
}

impl LocalGroup {
    pub(crate) fn read(text: &str) -> Option<Self> {
        let fields: BTreeMap<String, &RawValue> = serde_json::from_str(text).ok()?;
        let block: Fields = serde_json::from_str(fields.get("numerical_settings")?.get()).ok()?;
        Some(Self {
            first: read_at(&block)?,
        })
    }
}

fn attempt(fields: &Fields) -> Fields {
    fields
        .iter()
        .filter(|(key, raw)| match key.as_str() {
            "sdk_version" | "torch_version" | "python_version" => raw.get().starts_with('"'),
            "hardware" => raw.get().starts_with('{'),
            "world_size" => raw
                .get()
                .parse::<i32>()
                .is_ok_and(|n| (1..=crate::watchdog::MAX_RANKS).contains(&n)),
            "pinned_flush" => matches!(raw.get(), "true" | "false"),
            _ => false,
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

// As in the SDK, share the array between the first and last snapshots when both cannot
// fit. Prefer version and device readings to the annotations on how they were obtained.
fn compact_endpoint(entry: &mut Fields) -> Option<()> {
    let Some(raw) = entry.remove("hardware") else {
        return Some(());
    };
    let mut facts: Fields = serde_json::from_str(raw.get()).ok()?;
    let mut kept = Fields::new();
    for key in [
        "accelerator",
        "runtime_version",
        "device_type",
        "device_count",
        "platform",
        "machine",
        "cpu_count",
        "memory_per_device_bytes",
    ] {
        let Some(mut value) = facts.remove(key) else { continue };
        if let Ok(mut reading) = serde_json::from_str::<Fields>(value.get()) {
            reading.remove("source");
            reading.remove("note");
            value = to_raw_value(&Object(&reading)).ok()?;
        }
        kept.insert(key.into(), value);
        entry.insert("hardware".into(), to_raw_value(&kept).ok()?);
        if compact_len(&serde_json::to_string(entry).ok()?)? > (6_144 - 3) / 2 {
            kept.remove(key);
        }
    }
    entry.insert("hardware".into(), to_raw_value(&kept).ok()?);
    Some(())
}

// Either writer can have had to shorten the endpoints. Compare each projection
// with the opposite original so different full readings still count separately.
fn same_attempt(old: &Fields, new: &Fields) -> bool {
    fn shortened(full: &Fields, other: &Fields) -> bool {
        let mut copy = full.clone();
        compact_endpoint(&mut copy).is_some() && same(&copy, other)
    }
    same(old, new) || shortened(new, old) || shortened(old, new)
}

fn block(fields: &Fields) -> Option<Fields> {
    serde_json::from_str(fields.get("numerical_settings")?.get()).ok()
}

fn count(fields: &Fields, key: &str) -> u64 {
    fields.get(key).and_then(|raw| raw.get().parse().ok()).unwrap_or(0)
}

fn start(block: &Fields) -> Fields {
    block
        .iter()
        .filter(|(key, _)| matches!(key.as_str(), "read_at_utc" | "starts" | "settings" | "not_read"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

// Keep JSON types and integer digits, ignoring whitespace, escaping and member order.
fn equivalent(a: &str, b: &str) -> bool {
    fn order(value: &mut Json) {
        match value {
            Json::Obj(fields) => {
                fields.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                fields.iter_mut().for_each(|(_, v)| order(v));
            }
            Json::Arr(items) => items.iter_mut().for_each(order),
            _ => {}
        }
    }
    if a == b {
        return true;
    }
    let (Ok(mut a), Ok(mut b)) = (Json::parse_manifest(a.as_bytes()), Json::parse_manifest(b.as_bytes())) else {
        return false;
    };
    order(&mut a);
    order(&mut b);
    a == b
}

fn same(a: &Fields, b: &Fields) -> bool {
    a.len() == b.len()
        && a.iter()
            .all(|(k, v)| b.get(k).is_some_and(|other| equivalent(v.get(), other.get())))
}

// The SDK coalesces consecutive equal settings. A different warning is not a change.
fn settings(block: &Fields) -> Fields {
    let mut values: Fields = block
        .get("settings")
        .and_then(|v| serde_json::from_str(v.get()).ok())
        .unwrap_or_default();
    values.retain(|_, raw| {
        let Ok(mut entry) = serde_json::from_str::<Fields>(raw.get()) else {
            return false;
        };
        entry.retain(|key, _| matches!(key.as_str(), "value" | "not_read" | "cut_from_length"));
        *raw = to_raw_value(&entry).expect("JSON fields serialize");
        true
    });
    values
}

fn same_settings(a: &Fields, b: &Fields) -> bool {
    let reason = |v: &Fields| {
        v.get("not_read")
            .and_then(|v| Json::parse_manifest(v.get().as_bytes()).ok())
    };
    reason(a) == reason(b) && same(&settings(a), &settings(b))
}

fn read_at(group: &Fields) -> Option<DateTime<FixedOffset>> {
    instant(group.get("read_at_utc")?)
}

fn start_count(group: &Fields) -> u64 {
    count(group, "starts").max(1)
}

fn set_starts(group: &mut Fields, n: u64) {
    if start_count(group) != n {
        group.insert("starts".into(), to_raw_value(&n).expect("a count serializes"));
    }
}

fn distinct_readings(a: &Fields, b: &Fields) -> bool {
    read_at(a).zip(read_at(b)).is_some_and(|(a, b)| a != b)
}

// A return can include observations that predate the current group.
fn merged_count(held: &Fields, sent: &Fields, covered: u64, local: Option<LocalGroup>, fresh: bool) -> u64 {
    let now = start_count(sent).saturating_sub(covered).max(1);
    let mut minimum = start_count(held).saturating_add(u64::from(fresh)).max(now);
    let cached_difference = read_at(sent).zip(local).is_some_and(|(time, g)| time != g.first);
    if covered == 0 && (distinct_readings(held, sent) || cached_difference) {
        minimum = minimum.max(now.saturating_add(1));
        if distinct_readings(held, sent) && cached_difference && local.is_some_and(|g| Some(g.first) != read_at(held)) {
            minimum = minimum.max(3);
        }
    }
    minimum
}

// Compare whole ordered alignments. A known first reading takes precedence
// over hiding the same observation inside an unrelated cumulative group.
// When the same number of starts can be shared, prefer complete groups.
#[derive(Clone, Copy, Default, Eq, Ord, PartialEq, PartialOrd)]
struct Score {
    anchors: usize,
    shared: u128,
    visits: usize,
    complete: u128,
    visible: usize,
}

#[derive(Clone, Copy)]
enum Step {
    Keep,
    Insert,
    Share { through: usize, extra: u64 },
}

#[derive(Clone, Copy, PartialEq)]
enum Position {
    Held(usize),
    Gap,
    New,
}

struct History {
    entries: Vec<Fields>,
    omitted: u64,
    // The last entry is the current observation, added for the alignment.
    current: bool,
}

// A writer coalesces equal neighbours, so an omitted group differs from the
// visible group on either side of it. `end` follows the last slot.
fn beside<'a>(
    slots: &[Position],
    at: usize,
    entries: &'a [Fields],
    end: Option<&'a Fields>,
) -> [Option<&'a Fields>; 2] {
    let visible = |slot: Option<&Position>| match slot {
        Some(&Position::Held(index)) => Some(&entries[index]),
        _ => None,
    };
    let before = at.checked_sub(1).and_then(|index| visible(slots.get(index)));
    let after = if at + 1 == slots.len() {
        end
    } else {
        visible(slots.get(at + 1))
    };
    [before, after]
}

fn differs(group: &Fields, beside: [Option<&Fields>; 2]) -> bool {
    !beside.into_iter().flatten().any(|other| same_settings(group, other))
}

impl History {
    fn read(fields: &Fields, key: &str) -> Self {
        let mut entries: Vec<Fields> = fields
            .get(key)
            .and_then(|raw| serde_json::from_str(raw.get()).ok())
            .unwrap_or_default();
        let mut omitted = count(fields, &format!("{key}_left_out"));
        if entries.len() > 8 {
            omitted = omitted.saturating_add((entries.len() - 8) as u64);
            entries.drain(1..entries.len() - 7);
        }
        Self {
            entries,
            omitted,
            current: false,
        }
    }

    // Only a bounded number of omitted positions can be recovered from
    // the opposite list. Keep a shared surplus as a count, never allocate
    // in proportion to an untrusted omission counter. The omissions follow
    // the first earlier observation. With none left they precede the current one.
    fn slots(&self, common: u64) -> Vec<Position> {
        let mut slots: Vec<_> = (0..self.entries.len()).map(Position::Held).collect();
        let at = (slots.len() - usize::from(self.current)).min(1);
        let gap = (self.omitted - common).min(18);
        slots.splice(at..at, vec![Position::Gap; gap as usize]);
        slots
    }

    // Ordered alignment of at most eight earlier observations and a current
    // one on each side. Prefer identified shared anchors, then resolve as
    // much as possible of the two intervals after their first observations.
    fn align(&self, other: &History, moved: bool) -> (Vec<Position>, u64) {
        let common = self.omitted.min(other.omitted).saturating_sub(9);
        let held = self.slots(common);
        let sent = other.slots(common);
        let (n, m) = (held.len(), sent.len());
        let matches = same_attempt;
        // If the only known boundary is our latest and their first, the
        // omissions lie on opposite sides of that shared observation.
        if moved && other.omitted != 0 {
            if let (Some((latest, past)), Some(first)) = (self.entries.split_last(), other.entries.first()) {
                if matches(latest, first)
                    && !past
                        .iter()
                        .any(|x| matches(x, first) || (self.omitted > 0 && other.entries.iter().any(|y| matches(x, y))))
                {
                    let mut positions = vec![Position::New; other.entries.len()];
                    positions[0] = Position::Held(past.len());
                    return (positions, other.omitted);
                }
            }
        }
        // Once the entire visible sequence is present, a replay must
        // not recover another copy from the combined omission counter.
        let mut known = self.entries.iter();
        let replay =
            !moved && other.omitted > 0 && other.entries.iter().all(|entry| known.any(|old| matches(old, entry)));
        let mut scores = vec![vec![(0, 0, 0); m + 1]; n + 1];
        let mut matched = vec![vec![false; m]; n];
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                let mut best = scores[i + 1][j].max(scores[i][j + 1]);
                let (_, total, mut visible) = scores[i + 1][j + 1];
                let pair = match (held[i], sent[j]) {
                    (Position::Held(0), _) if i == 0 && j > 0 => false,
                    (Position::Held(a), Position::Held(b)) => {
                        visible += 1;
                        matches(&self.entries[a], &other.entries[b])
                    }
                    _ => true,
                };
                let score = (if replay { visible } else { 0 }, total + 1, visible);
                if pair && score >= best {
                    best = score;
                    matched[i][j] = true;
                }
                scores[i][j] = best;
            }
        }
        let mut positions = vec![Position::New; other.entries.len()];
        let mut missing = other.omitted;
        let mut unused = self.omitted;
        let mut surplus = common;
        let (mut i, mut j) = (0, 0);
        while i < n && j < m {
            if matched[i][j] {
                if held[i] == Position::Gap {
                    unused -= 1;
                }
                if let Position::Held(k) = sent[j] {
                    positions[k] = held[i];
                } else {
                    missing -= 1;
                    if held[i] == Position::Gap {
                        unused -= surplus;
                        missing -= std::mem::take(&mut surplus);
                    }
                }
                i += 1;
                j += 1;
            } else if scores[i + 1][j] == scores[i][j] {
                i += 1;
            } else {
                j += 1;
            }
        }
        // Serialization folds all unknown intervals into one counter. A
        // replay ending at the same setup can repeat one of those intervals
        // after a later anchor than the server's first preserved entry.
        if !moved && !positions.contains(&Position::New) {
            missing = missing.saturating_sub(unused);
        }
        (positions, missing)
    }

    // Retain both ordered subsequences and charge the uncovered positions.
    fn include(&mut self, other: History, positions: &[Position], missing: u64) {
        // A recovered observation follows the first one, unless that is the current one.
        let leading = self.entries.len() <= usize::from(self.current);
        self.current = false;
        let mut result = Vec::new();
        let mut old = std::mem::take(&mut self.entries).into_iter();
        let mut pending = Vec::new();
        let mut at = 0;
        for (entry, &position) in other.entries.into_iter().zip(positions) {
            match position {
                Position::Held(index) => {
                    result.extend(old.by_ref().take(index - at));
                    result.append(&mut pending);
                    result.push(old.next().expect("aligned observation"));
                    at = index + 1;
                }
                Position::Gap => {
                    if at == 0 && !leading {
                        result.push(old.next().expect("first observation"));
                        at = 1;
                    }
                    result.append(&mut pending);
                    result.push(entry);
                    self.omitted = self.omitted.saturating_sub(1);
                }
                Position::New => pending.push(entry),
            }
        }
        self.omitted = self.omitted.saturating_add(missing);
        result.extend(old);
        result.append(&mut pending);
        self.entries = result;
    }

    // Each local group may span several visits in the store. Give it one
    // interval and leave only the suffix for subsequent groups. There are at
    // most nine visible groups on either side, regardless of their counts.
    fn reconcile(
        &mut self,
        recent: History,
        before: Fields,
        latest: &mut Fields,
        local: Option<LocalGroup>,
        fresh: bool,
    ) {
        self.current = !before.is_empty();
        if self.current {
            self.entries.push(before);
        }
        let common = self.omitted.min(recent.omitted).saturating_sub(9);
        let held = self.slots(common);
        let sent = recent.slots(common);
        let (n, m) = (held.len(), sent.len());
        // The current observation keeps its role wherever the omissions lie.
        let current = held
            .iter()
            .rposition(|slot| self.current && matches!(slot, Position::Held(_)));
        let last = Some(&*latest).filter(|latest| !start(latest).is_empty());
        // With nothing left out of the store's own history, the group an
        // omission of the sender stands for is one of the visible ones.
        let disclosed = self.omitted == 0;
        let mut scores = vec![vec![Score::default(); m + 1]; n + 1];
        let mut steps = vec![vec![Step::Insert; m]; n + 1];

        // Reserve the last incoming start. Only a continuation of the
        // current visit may share it, and a new publisher never shares it.
        let joins = current.is_some() && last.is_some() && same_settings(self.entries.last().unwrap(), latest);
        let mut tails = vec![start_count(latest); n + 1];
        let mut available = 0_u64;
        let mut covered = 0;
        let mut anchor = joins && !fresh && !distinct_readings(self.entries.last().unwrap(), latest);
        let required = start_count(latest) - 1;
        // The only omission before the current group is next to it, so it
        // holds none of the same settings.
        let alone = joins && self.entries.len() == 1 && self.omitted == 1;
        for i in (0..n).rev() {
            if !joins || Some(i) != current {
                match held[i] {
                    Position::Gap if !alone => {
                        available = required;
                        covered = required;
                    }
                    Position::Held(a) if same_settings(&self.entries[a], latest) => {
                        let old = &self.entries[a];
                        let different = distinct_readings(old, latest);
                        // Only the first shared start needs a compatible
                        // time. A later visit can supply undated starts.
                        let first = start_count(old) - u64::from(different);
                        if first > 0 {
                            covered = first.saturating_add(available).min(required);
                        }
                        available = available.saturating_add(start_count(old));
                        anchor |= required > 0 && !different;
                    }
                    _ => {}
                }
            }
            let mut shared = u128::from(covered);
            if joins {
                let old = self.entries.last().unwrap();
                tails[i] = merged_count(old, latest, covered, local, fresh);
                shared = (u128::from(start_count(latest)) + u128::from(start_count(old)))
                    .saturating_sub(u128::from(tails[i]));
            } else {
                tails[i] -= covered;
            }
            scores[i][m] = Score {
                anchors: usize::from(anchor),
                shared,
                ..Score::default()
            };
        }

        for j in (0..m).rev() {
            scores[n][j] = scores[n][j + 1];
            let group = match sent[j] {
                Position::Held(b) => Some(&recent.entries[b]),
                _ => None,
            };
            let count = group.map_or(1, start_count);
            let matches: Vec<_> = self
                .entries
                .iter()
                .map(|old| group.is_some_and(|g| same_settings(old, g)))
                .collect();
            for i in (0..n).rev() {
                let mut best = scores[i + 1][j];
                let mut step = Step::Keep;
                // An inserted group is stored after the omissions, wherever it came. An
                // omission of the sender that stays unknown is passed over first.
                let passed = group.is_none() && scores[i][j + 1] == best;
                if i != 0 && (group.is_none() || held[i] != Position::Gap) && (scores[i][j + 1] > best || passed) {
                    best = scores[i][j + 1];
                    step = Step::Insert;
                }
                let mut share = |through: usize, shared: u64, visits: usize, visible: bool| {
                    let mut score = scores[through + 1][j + 1];
                    score.anchors += usize::from(visits != 0);
                    score.visits += visits;
                    score.shared += u128::from(shared);
                    if shared == count {
                        score.complete += u128::from(count);
                    }
                    score.visible += usize::from(visible);
                    if score > best {
                        best = score;
                        step = Step::Share {
                            through,
                            extra: count - shared,
                        };
                    }
                };
                if let Some(group) = group {
                    let (mut shared, mut visits) = match held[i] {
                        Position::Gap if differs(group, beside(&held, i, &self.entries, None)) => (count, 0),
                        Position::Held(a) if matches[a] => {
                            let old = &self.entries[a];
                            // A cached reading that an earlier group with these settings shows
                            // is that group's, and says nothing about the current one.
                            let known = |g: &LocalGroup| {
                                self.entries[..a]
                                    .iter()
                                    .any(|e| same_settings(e, old) && read_at(e) == Some(g.first))
                            };
                            let previous = local.filter(|g| Some(i) == current && !known(g));
                            let needed = merged_count(old, group, 0, previous, false);
                            let extra = needed.saturating_sub(start_count(old));
                            (count.saturating_sub(extra), usize::from(!distinct_readings(old, group)))
                        }
                        _ => (0, 0),
                    };
                    if shared > 0 {
                        share(i, shared, visits, held[i] != Position::Gap);
                    }
                    if shared > 0 && count > 1 {
                        // A return can carry the original local reading.
                        // A gap may conceal either visit. Unless the entire
                        // group fills a single gap, leave its contents unknown.
                        for (k, &slot) in held.iter().enumerate().skip(i + 1) {
                            match slot {
                                Position::Gap if k > i + 1 && shared < count => {
                                    share(k, count, visits, true);
                                }
                                Position::Held(a) if matches[a] => {
                                    let next = &self.entries[a];
                                    shared = shared.saturating_add(start_count(next)).min(count);
                                    if (visits as u64) < shared && !distinct_readings(next, group) {
                                        visits += 1;
                                    }
                                    share(k, shared, visits, true);
                                }
                                _ => {}
                            }
                        }
                    }
                } else if match held[i] {
                    Position::Held(a) if disclosed || Some(i) == current => {
                        differs(&self.entries[a], beside(&sent, j, &recent.entries, last))
                    }
                    _ => true,
                } {
                    share(i, count, 0, false);
                }
                scores[i][j] = best;
                steps[i][j] = step;
            }
        }

        let (mut i, mut j) = (0, 0);
        let mut entries = Vec::new();
        let mut missing = recent.omitted;
        let mut unused = self.omitted;
        let mut surplus = common;
        let mut inserted = false;
        // The sender's omission lies between its own groups. An observation
        // kept from the store since the last of them is not known to precede it.
        let mut between = false;
        // Omissions of the sender passed over before the current observation.
        // One the store already counts can be the same one.
        let mut spare = 0;
        while j < m {
            match steps[i][j] {
                Step::Keep => {
                    if let Position::Held(a) = held[i] {
                        entries.push((self.entries[a].clone(), false));
                        between = true;
                    }
                    i += 1;
                }
                Step::Insert => {
                    if let Position::Held(b) = sent[j] {
                        entries.push((
                            recent.entries[b].clone(),
                            between || j == 0 || sent[j - 1] != Position::Gap,
                        ));
                        inserted = true;
                        between = false;
                    } else if current.is_some_and(|at| i <= at) {
                        spare += 1;
                    }
                    j += 1;
                }
                Step::Share { through, extra } => {
                    if held[i] == Position::Gap && through == i {
                        unused -= 1;
                        if let Position::Held(b) = sent[j] {
                            self.omitted -= 1;
                            entries.push((recent.entries[b].clone(), false));
                        } else {
                            unused -= surplus;
                            missing -= std::mem::take(&mut surplus);
                        }
                    }
                    if sent[j] == Position::Gap {
                        missing -= 1;
                    }
                    for &slot in &held[i..=through] {
                        if let Position::Held(a) = slot {
                            let mut old = self.entries[a].clone();
                            if extra > 0 && slot == held[through] {
                                let total = start_count(&old).saturating_add(extra);
                                set_starts(&mut old, total);
                            }
                            entries.push((old, false));
                        }
                    }
                    between &= sent[j] == Position::Gap && held[i] == Position::Gap;
                    i = through + 1;
                    j += 1;
                }
            }
        }
        let continuous = joins && current.is_some_and(|at| i <= at);
        missing = missing.saturating_sub(if continuous && !inserted {
            unused
        } else {
            unused.min(spare)
        });
        if continuous {
            if let Some(when) = self.entries.last().unwrap().get("read_at_utc") {
                latest.insert("read_at_utc".into(), when.clone());
            }
        }
        if !start(latest).is_empty() {
            set_starts(latest, tails[i]);
        }
        for (at, &slot) in held.iter().enumerate().skip(i) {
            if let Position::Held(a) = slot {
                if !continuous || Some(at) != current {
                    entries.push((self.entries[a].clone(), false));
                }
            }
        }
        self.omitted = self.omitted.saturating_add(missing);
        self.entries.clear();
        self.current = false;
        // Unmatched observations at a known boundary are additional
        // starts, even if the same settings were just seen. A recovery
        // inside a remaining gap does not establish adjacency.
        for (entry, adjacent) in entries {
            if adjacent || self.omitted == 0 {
                if let Some(last) = self.entries.last_mut().filter(|last| same_settings(last, &entry)) {
                    set_starts(last, start_count(last).saturating_add(start_count(&entry)));
                    continue;
                }
            }
            self.entries.push(entry);
        }
    }

    fn trim(&mut self) {
        self.entries.remove(if self.entries.len() > 1 { 1 } else { 0 });
        self.omitted = self.omitted.saturating_add(1);
    }

    fn write(&self, fields: &mut Fields, key: &str) -> Option<()> {
        if self.entries.is_empty() {
            fields.remove(key);
        } else {
            let entries: Vec<_> = self.entries.iter().map(Object).collect();
            fields.insert(key.into(), to_raw_value(&entries).ok()?);
        }
        let counter = format!("{key}_left_out");
        if self.omitted > 0 {
            fields.insert(counter, to_raw_value(&self.omitted).ok()?);
        } else {
            fields.remove(&counter);
        }
        Some(())
    }
}

/// Whether two documents hold the same numerical settings history, as JSON facts: the current
/// group, its reading and its starts, the earlier groups and the count of those left out.
pub(crate) fn same_starts(previous: &[u8], next: &str) -> bool {
    let block = |text: &str| {
        let fields: Fields = serde_json::from_str(text).ok()?;
        Some(fields.get("numerical_settings").map(|raw| raw.get().to_owned()))
    };
    let previous = std::str::from_utf8(previous).ok().and_then(block);
    match (previous, block(next)) {
        (Some(Some(old)), Some(Some(new))) => equivalent(&old, &new),
        (Some(None), Some(None)) => true,
        _ => false,
    }
}

// The Value size check alone may count a shorter floating-point spelling in place
// of a large integer. Whitespace between tokens does not consume the compact budget.
pub(crate) fn fits(text: &str) -> bool {
    compact_len(text).is_some_and(|len| len <= MANIFEST_MAX_BYTES)
}

fn compact_len(text: &str) -> Option<usize> {
    Some(Json::parse_manifest(text.as_bytes()).ok()?.text().len())
}

// serde_json treats this name as a token only in first position. Deleting an
// omission count or sorting keys must not make an accepted extension first.
struct Object<'a>(&'a Fields);

impl serde::Serialize for Object<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        const TOKEN: &str = "$serde_json::private::RawValue";
        serializer.collect_map(
            self.0
                .iter()
                .filter(|(key, _)| *key != TOKEN)
                .chain(self.0.get_key_value(TOKEN)),
        )
    }
}

pub(crate) fn merge(
    run_id: &str,
    previous: &[u8],
    incoming: &str,
    changed_sender: Option<bool>,
    local: Option<LocalGroup>,
) -> Option<String> {
    let previous = std::str::from_utf8(previous).ok()?;
    if previous == incoming && changed_sender != Some(true) {
        return Some(incoming.to_owned());
    }
    let checked: serde_json::Value = serde_json::from_str(previous).ok()?;
    if checked.to_string().len() > MANIFEST_MAX_BYTES || !fits(previous) {
        return None;
    }
    let prior = super::sanitize(previous)?;
    let old: Fields = serde_json::from_str(&prior).ok()?;
    let mut new: Fields = serde_json::from_str(incoming).ok()?;
    if !checked["run_id"].is_null() && checked["run_id"].as_str() != Some(run_id) {
        return None;
    }
    // A metadata-only update with no attempt or setup is not a restart.
    if changed_sender.is_none()
        && !new.contains_key("created_at")
        && !new.contains_key("numerical_settings")
        && attempt(&new).is_empty()
    {
        return Some(incoming.to_owned());
    }
    if creation(&old).is_some_and(|first| creation(&new).is_none_or(|current| first < current)) {
        new.insert("created_at".into(), old["created_at"].clone());
    }
    let prior = attempt(&old);
    let current = attempt(&new);
    let changed_machine = !same(&prior, &current);
    let mut attempts = History::read(&old, "earlier_attempts");
    let moved = !prior.is_empty() && changed_machine;
    if moved {
        attempts.entries.push(prior);
        attempts.current = true;
    }
    let history = History::read(&new, "earlier_attempts");
    let (mut positions, mut missing) = attempts.align(&history, moved);
    if !moved
        && !current.is_empty()
        && (positions.contains(&Position::New) || missing > 0)
        && history.entries.iter().any(|entry| same_attempt(entry, &current))
    {
        attempts.entries.push(current.clone());
        attempts.current = true;
        let candidate = attempts.align(&history, true);
        if candidate.0.contains(&Position::Held(attempts.entries.len() - 1)) {
            (positions, missing) = candidate;
        } else {
            attempts.entries.pop();
            attempts.current = false;
        }
    }
    attempts.include(history, &positions, missing);
    while attempts.entries.len() > 8 || compact_len(&serde_json::to_string(&attempts.entries).ok()?)? > 6_144 {
        if attempts.entries.len() <= 2 {
            for entry in &mut attempts.entries {
                compact_endpoint(entry)?;
            }
            if compact_len(&serde_json::to_string(&attempts.entries).ok()?)? <= 6_144 {
                break;
            }
        }
        attempts.trim();
    }
    // A sender without settings can still carry forward the previous observations as history.
    let earlier = block(&old);
    let mut latest = block(&new).or_else(|| earlier.as_ref().map(|_| Fields::new()));
    let mut starts = History::read(latest.as_ref().unwrap_or(&Fields::new()), "earlier_starts");
    if let Some(latest) = &mut latest {
        if let Some(earlier) = earlier {
            let recent = starts;
            starts = History::read(&earlier, "earlier_starts");
            let mut before = start(&earlier);
            let gap = before.is_empty();
            if gap
                && starts.entries.last().is_some_and(|last| {
                    read_at(last).is_some_and(|when| read_at(latest) == Some(when)) && same_settings(last, latest)
                })
            {
                before = starts.entries.pop()?;
            }

            let fresh = changed_sender == Some(true) || (moved && !current.is_empty());
            starts.reconcile(recent, before, latest, local, fresh);
            if gap
                || earlier
                    .get("earlier_starts_not_recorded")
                    .is_some_and(|v| v.get() == "true")
            {
                latest.insert("earlier_starts_not_recorded".into(), to_raw_value(&true).ok()?);
            }
        } else if creation(&old).is_some() || changed_sender.is_some() {
            latest.insert("earlier_starts_not_recorded".into(), to_raw_value(&true).ok()?);
        }
    }
    let mut shed_config = false;
    loop {
        attempts.write(&mut new, "earlier_attempts")?;
        if let Some(latest) = &mut latest {
            starts.write(latest, "earlier_starts")?;
            let settings = to_raw_value(&Object(latest)).ok()?;
            if starts.entries.len() > 8 || compact_len(settings.get())? > 16_384 {
                if starts.entries.is_empty() {
                    return None;
                }
                starts.trim();
                continue;
            }
            new.insert("numerical_settings".into(), settings);
        }
        let text = serde_json::to_string(&Object(&new)).ok()?;
        if text.len() <= MANIFEST_MAX_BYTES * 4 && fits(&text) {
            let result: serde_json::Value = serde_json::from_str(&text).ok()?;
            if result.to_string().len() <= MANIFEST_MAX_BYTES {
                // Nothing new is known: keep the stored bytes, whatever spelling brought the same facts.
                if equivalent(&text, previous) {
                    return Some(previous.to_owned());
                }
                // A local writer may already have done this merge. Keep its exact text.
                if equivalent(&text, incoming) {
                    return Some(incoming.to_owned());
                }
                return Some(text);
            }
        }
        if !shed_config && new.contains_key("config") {
            new.insert("config".into(), serde_json::from_str("{}").ok()?);
            new.insert("config_left_out".into(), to_raw_value(&true).ok()?);
            shed_config = true;
        } else if attempts.entries.len() > 2 {
            attempts.trim();
        } else if starts.entries.len() > 2 {
            starts.trim();
        } else if !attempts.entries.is_empty() {
            attempts.trim();
        } else if !starts.entries.is_empty() {
            starts.trim();
        } else {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::merge;
    use serde_json::{json, Value};

    #[test]
    fn distinct_local_readings_confirm_starts_without_a_live_claim() {
        let snapshot = |day, starts| {
            json!({"run_id":"run-a","numerical_settings":{
            "read_at_utc":format!("2026-01-{day:02}T00:00:00Z"), "starts":starts,
            "settings":{"mode":{"value":"same"}}}})
            .to_string()
        };
        let held = snapshot(1, 2);
        let cached = super::LocalGroup::read(&snapshot(2, 1));
        for (day, last, expected) in [(3, cached, 3), (3, None, 2), (2, cached, 2), (1, cached, 2)] {
            let incoming = snapshot(day, 1);
            let merged = merge("run-a", held.as_bytes(), &incoming, Some(false), last).unwrap();
            assert_eq!(merged, snapshot(1, expected));
            assert_eq!(
                merge("run-a", merged.as_bytes(), &incoming, Some(false), None).unwrap(),
                merged
            );
        }
        // A file can report a pair whose second, undated start was already published.
        assert_eq!(
            merge("run-a", held.as_bytes(), &snapshot(3, 2), Some(false), cached).unwrap(),
            snapshot(1, 3)
        );
        // Moving the observation into history must keep the same three known instants.
        let past = |day, count| {
            let mut latest: Value = serde_json::from_str(&snapshot(4, 1)).unwrap();
            latest["numerical_settings"]["settings"]["mode"]["value"] = json!("other");
            let prior: Value = serde_json::from_str(&snapshot(day, count)).unwrap();
            latest["numerical_settings"]["earlier_starts"] = json!([prior["numerical_settings"]]);
            latest.to_string()
        };
        let sent = past(3, 1);
        let result = merge("run-a", held.as_bytes(), &sent, Some(true), cached).unwrap();
        assert_eq!(result, past(1, 3));
        assert_eq!(
            merge("run-a", result.as_bytes(), &sent, Some(false), None).unwrap(),
            result
        );
        let on = |doc: &str, device| {
            let mut value: Value = serde_json::from_str(doc).unwrap();
            value["hardware"] = json!({"accelerator":{"value":device}});
            value.to_string()
        };
        let old = on(&held, "A");
        let new = on(&snapshot(3, 1), "B");
        let merged = merge("run-a", old.as_bytes(), &new, Some(false), None).unwrap();
        let value: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(value["numerical_settings"]["starts"], 3);
        assert_eq!(
            merge("run-a", merged.as_bytes(), &new, Some(false), None).unwrap(),
            merged
        );
        let local = snapshot(1, 3);
        assert_eq!(
            merge("run-a", held.as_bytes(), &local, Some(true), cached).unwrap(),
            snapshot(1, 4)
        );
        assert_eq!(
            merge("run-a", held.as_bytes(), &local, Some(true), None).unwrap(),
            local
        );

        let mut changed = json!({"run_id":"run-a","numerical_settings":{"read_at_utc":"2026-01-04T00:00:00Z","starts":1,
            "settings":{"mode":{"value":"other"}}}});
        let mut first: Value = serde_json::from_str(&local).unwrap();
        changed["numerical_settings"]["earlier_starts"] = json!([first["numerical_settings"]]);
        let input = changed.to_string();
        first["numerical_settings"]["starts"] = json!(4);
        changed["numerical_settings"]["earlier_starts"] = json!([first["numerical_settings"]]);
        let merged = merge("run-a", held.as_bytes(), &input, Some(true), cached).unwrap();
        assert_eq!(merged, changed.to_string());
        assert_eq!(
            merge("run-a", merged.as_bytes(), &input, Some(false), None).unwrap(),
            merged
        );
    }

    #[test]
    fn interleaved_directories_preserve_the_observed_starts() {
        // Each directory coalesces only the starts it sees. The store sees all of them.
        let doc = |groups: &[(u8, &str, u64)]| {
            let mut readings: Vec<_> = groups.iter().map(|(day, mode, n)| json!({
                "read_at_utc":format!("2026-01-{day:02}T00:00:00Z"), "starts":n, "settings":{"mode":{"value":mode}}
            })).collect();
            let mut current = readings.pop().unwrap();
            if !readings.is_empty() {
                current["earlier_starts"] = json!(readings);
            }
            json!({"run_id":"run-a","numerical_settings":current}).to_string()
        };
        let check = |held: &[_], sent: &[_], expected: &[_]| {
            let (old, incoming) = (doc(held), doc(sent));
            let merged = merge("run-a", old.as_bytes(), &incoming, Some(true), None).unwrap();
            assert_eq!(merged, doc(expected));
            for cached in [None, super::LocalGroup::read(&incoming)] {
                assert_eq!(
                    merge("run-a", merged.as_bytes(), &incoming, Some(false), cached).unwrap(),
                    merged
                );
            }
        };
        let (x, y, z) = ((1, "X", 1), (2, "Y", 1), (5, "Z", 1));
        let (xx, yy) = ((1, "X", 2), (2, "Y", 2));
        check(&[x, y], &[xx], &[x, y, x]);
        check(&[x, y, x], &[yy], &[x, y, x, y]);
        check(&[x, y, x, y], &[xx, z], &[x, y, x, y, z]);
        check(&[x, y, (3, "X", 1)], &[xx], &[x, y, (3, "X", 2)]);

        // A cumulative local group can cover several visits. Its successor
        // must follow the last visit it used, even if an earlier group has room.
        let (x4, y5, x6, y6, z7) = ((4, "X", 1), (5, "Y", 1), (6, "X", 1), (6, "Y", 1), (7, "Z", 1));
        check(&[x, yy, x4], &[xx, y6, z7], &[x, yy, x4, y6, z7]);
        check(&[x, y, x4, z], &[(1, "X", 3)], &[x, y, x4, z, x]);
        check(&[x, yy, x4], &[x4, y5, x6], &[x, yy, x4, y5, x6]);
        check(&[x, yy, x], &[xx, y5, x6], &[x, yy, x, y5, x6]);
        let (x3, y4, x5, x55) = ((3, "X", 1), (4, "Y", 1), (5, "X", 1), (5, "X", 2));
        check(
            &[x3, y4, x55],
            &[(8, "Y", 1), x, y, (7, "X", 1)],
            &[x3, (4, "Y", 2), x55, y, (7, "X", 1)],
        );
        check(&[x, y, x55, y4], &[y4, x5, y6], &[x, y, x55, y4, x5, y6]);
        // With equally many shared starts, use both identified X visits.
        let y44 = (4, "Y", 2);
        check(&[x, yy, x, y4], &[xx, y44, x6], &[x, yy, x, y44, x6]);
        let (first, last) = ((1, "X", 4), (4, "X", 2));
        let (y9, x10) = ((9, "Y", 1), (10, "X", 2));
        check(&[first, yy, last], &[(4, "X", 3), y9, x10], &[first, yy, last, y9, x10]);

        // A later delivery can be the first evidence of an offline continuation.
        check(&[x], &[xx, z], &[xx, z]);
        // Only an observed return can prove that X was interrupted locally.
        check(&[x, y], &[xx, z], &[xx, y, z]);
        check(&[x, y, x], &[xx, z], &[x, y, x, z]);
        check(&[x, y, x], &[(1, "X", 3), z], &[x, y, xx, z]);

        // A smaller local group can be part of an earlier coalesced group.
        let cy = (3, "Y", 1);
        let ys = (3, "Y", 2);
        let bx = (2, "X", 1);
        check(&[xx, cy, bx], &[(2, "X", 2), z], &[xx, cy, bx, z]);
        // The second X group contains this sender's X, after both Y visits.
        let y1 = (1, "Y", 1);
        let x2 = (2, "X", 2);
        let y7 = (7, "Y", 1);
        check(&[xx, cy, xx], &[bx, ys], &[xx, cy, xx, cy]);
        let repeated = [
            (1, "X", 2),
            (3, "Y", 2),
            (6, "X", 2),
            (8, "Y", 2),
            (10, "X", 1),
            (11, "Y", 1),
            (10, "X", 1),
            (11, "Y", 1),
            (14, "X", 1),
        ];
        let mut continued = repeated;
        continued[8].2 = 2;
        check(&repeated, &[(6, "X", 2), (11, "Y", 2), (14, "X", 2)], &continued);
        let third_x = (1, "X", 3);
        let final_y = (7, "Y", 3);
        check(
            &[x, yy, third_x, (7, "Y", 2)],
            &[(1, "X", 4), final_y],
            &[x, yy, third_x, final_y],
        );
        let middle = (4, "X", 6);
        let last_y = (10, "Y", 2);
        let returning = (12, "X", 2);
        check(
            &[x, yy, middle, last_y, (12, "X", 1)],
            &[xx, (11, "Y", 1), returning],
            &[x, yy, middle, last_y, returning],
        );
        check(
            &[y1, x2, y1, x2],
            &[(1, "Y", 2), (6, "X", 1), y7],
            &[y1, x2, y1, x2, y7],
        );

        // A retry can carry an older visit whose intervening changes no
        // longer fit. A later group with a different first reading need
        // not have contributed to this directory at all.
        let with_gap = |groups: &[_], omitted| {
            let mut value: Value = serde_json::from_str(&doc(groups)).unwrap();
            value["numerical_settings"]["earlier_starts_left_out"] = json!(omitted);
            value.to_string()
        };
        let old = with_gap(
            &[
                (1, "Z", 1),
                (5, "X", 1),
                (6, "Y", 4),
                (10, "Z", 1),
                (11, "Y", 1),
                (12, "Z", 3),
                (4, "Y", 1),
                (18, "X", 1),
                (19, "Y", 1),
            ],
            3,
        );
        let sent = doc(&[
            (1, "Z", 1),
            (2, "Y", 1),
            (3, "Z", 1),
            (4, "Y", 3),
            (18, "X", 1),
            (19, "Y", 1),
        ]);
        assert_eq!(merge("run-a", old.as_bytes(), &sent, Some(false), None).unwrap(), old);
        let previous = with_gap(
            &[
                (1, "Z", 1),
                (3, "X", 1),
                (6, "Z", 5),
                (7, "Y", 2),
                (6, "Z", 1),
                (7, "Y", 1),
            ],
            3,
        );
        let resumed = doc(&[(2, "Y", 1), (6, "Z", 3), (8, "Y", 1)]);
        let actual = merge("run-a", previous.as_bytes(), &resumed, Some(true), None).unwrap();
        let expected = with_gap(
            &[
                (1, "Z", 1),
                (2, "Y", 1),
                (3, "X", 1),
                (6, "Z", 5),
                (7, "Y", 2),
                (6, "Z", 1),
                (7, "Y", 2),
            ],
            2,
        );
        assert_eq!(actual, expected);
        assert_eq!(
            merge("run-a", actual.as_bytes(), &resumed, Some(false), None).unwrap(),
            actual
        );
        let large = |doc: String| {
            let mut value: Value = serde_json::from_str(&doc).unwrap();
            let block = &mut value["numerical_settings"];
            let pad = |entry: &mut Value| {
                for i in 0..9 {
                    entry["settings"][format!("v{i}")] = json!({"value":"a".repeat(190),"warning":"b".repeat(190)});
                }
            };
            pad(block);
            block["earlier_starts"].as_array_mut().unwrap().iter_mut().for_each(pad);
            assert!(block.to_string().len() <= 16_384);
            value.to_string()
        };
        let prior = large(with_gap(&[(1, "Z", 2), (6, "X", 1), (7, "Y", 2), (6, "X", 1)], 3));
        let recent = large(with_gap(&[(2, "Z", 1), (4, "Z", 1), (5, "Y", 1), (6, "X", 2)], 1));
        assert_eq!(
            merge("run-a", prior.as_bytes(), &recent, Some(false), None).unwrap(),
            prior
        );
        // A gap before two shared anchors does not separate their
        // successor from another reading of those same settings.
        let before = with_gap(&[z, y, x], 2);
        let sent = with_gap(&[z, y, x4, z], 2);
        let joined = merge("run-a", before.as_bytes(), &sent, Some(true), None).unwrap();
        assert_eq!(joined, with_gap(&[z, y, xx, z], 2));
        assert_eq!(
            merge("run-a", joined.as_bytes(), &sent, Some(false), None).unwrap(),
            joined
        );
        // A trim can hide the return after its original first reading.
        let compact = with_gap(&[x, y, z], 2);
        let sent = doc(&[xx, y, z]);
        assert_eq!(
            merge("run-a", compact.as_bytes(), &sent, Some(false), None).unwrap(),
            compact
        );
        // The first X of the local pair can already be in the omitted
        // middle. Its visible return, followed by Y, does not grow.
        let before = with_gap(&[z, (3, "Z", 1), x, y], 1);
        let sent = doc(&[xx, y, z]);
        let joined = merge("run-a", before.as_bytes(), &sent, Some(true), None).unwrap();
        assert_eq!(joined, with_gap(&[z, (3, "Z", 1), x, y, z], 1));
        assert_eq!(
            merge("run-a", joined.as_bytes(), &sent, Some(false), None).unwrap(),
            joined
        );
        let prior = with_gap(&[(1, "Z", 1), (5, "Z", 1), (3, "X", 3), (9, "Z", 4)], 1);
        let recent = doc(&[(1, "Z", 1), (2, "X", 2), (5, "Z", 1), (8, "X", 2)]);
        let expected = doc(&[
            (1, "Z", 1),
            (2, "X", 2),
            (5, "Z", 1),
            (3, "X", 3),
            (9, "Z", 4),
            (8, "X", 1),
        ]);
        assert_eq!(
            merge("run-a", prior.as_bytes(), &recent, Some(true), None).unwrap(),
            expected
        );
        check(&[xx, cy], &[x, (4, "Y", 1)], &[xx, ys]);
        for local in [x, (2, "X", 1)] {
            check(&[xx, ys], &[local, cy, z], &[xx, ys, z]);
            check(&[xx, cy, (4, "X", 1)], &[local, z], &[xx, cy, (4, "X", 1), z]);
        }
    }

    #[test]
    fn coalesced_settings_keep_their_first_observation() {
        let setting = |day, value, starts| json!({"read_at_utc":format!("2026-01-{day:02}T00:00:00Z"), "starts":starts, "settings":{"mode":{"value":value}}});
        let a = json!({"run_id":"run-a","numerical_settings":setting(1,1,1)}).to_string();
        let b = json!({"run_id":"run-a","numerical_settings":setting(2,1,1)}).to_string();
        let ab = merge("run-a", a.as_bytes(), &b, Some(true), None).unwrap();
        // The second directory sees B again, while the server already counts it with A.
        for changed in [true, false] {
            let mut local = setting(2, 1, 2);
            let mut expected = setting(1, 1, 3);
            if changed {
                local = setting(3, 2, 1);
                local["earlier_starts"] = json!([setting(2, 1, 1)]);
                expected = setting(3, 2, 1);
                expected["earlier_starts"] = json!([setting(1, 1, 2)]);
            }
            let c = json!({"run_id":"run-a","numerical_settings":local}).to_string();
            let abc = merge("run-a", ab.as_bytes(), &c, Some(true), super::LocalGroup::read(&b)).unwrap();
            let result: Value = serde_json::from_str(&abc).unwrap();
            assert_eq!(result["numerical_settings"], expected);
            assert_eq!(merge("run-a", abc.as_bytes(), &c, Some(false), None).unwrap(), abc);
        }
        // Without a cache after restart or a refused PUT, the local starts may overlap.
        let bc = json!({"run_id":"run-a","numerical_settings":setting(2,1,2)}).to_string();
        let cold = merge("run-a", ab.as_bytes(), &bc, Some(false), None).unwrap();
        assert_eq!(merge("run-a", cold.as_bytes(), &bc, Some(false), None).unwrap(), cold);
        assert_eq!(
            merge("run-a", cold.as_bytes(), &bc, Some(false), super::LocalGroup::read(&bc)).unwrap(),
            cold
        );
        let cold: Value = serde_json::from_str(&cold).unwrap();
        assert_eq!(cold["numerical_settings"]["starts"], 3);
        let undated =
            json!({"run_id":"run-a","numerical_settings":{"settings":{"mode":{"value":1}},"starts":2}}).to_string();
        assert_eq!(merge("run-a", ab.as_bytes(), &undated, Some(false), None).unwrap(), ab);

        // The local suffix B stays in the earlier group when D follows C.
        let mut local = setting(3, 2, 1);
        local["earlier_starts"] = json!([setting(2, 1, 1)]);
        let c = json!({"run_id":"run-a","numerical_settings":local}).to_string();
        let abc = merge("run-a", ab.as_bytes(), &c, Some(true), super::LocalGroup::read(&b)).unwrap();
        local["starts"] = json!(2);
        let d = json!({"run_id":"run-a","numerical_settings":local}).to_string();
        let abcd = merge("run-a", abc.as_bytes(), &d, Some(true), super::LocalGroup::read(&c)).unwrap();
        assert_eq!(merge("run-a", abcd.as_bytes(), &d, Some(false), None).unwrap(), abcd);
        let continued: Value = serde_json::from_str(&abcd).unwrap();
        assert_eq!(continued["numerical_settings"]["starts"], 2);
        assert_eq!(
            continued["numerical_settings"]["earlier_starts"],
            json!([setting(1, 1, 2)])
        );
        // The same suffix is still covered when the shared group moves into history.
        let mut last = setting(5, 3, 1);
        last["earlier_starts"] = json!([setting(2, 1, 1), setting(3, 2, 2)]);
        let e = json!({"run_id":"run-a","numerical_settings":last}).to_string();
        let abcde = merge("run-a", abcd.as_bytes(), &e, Some(true), super::LocalGroup::read(&d)).unwrap();
        let result: Value = serde_json::from_str(&abcde).unwrap();
        assert_eq!(
            result["numerical_settings"]["earlier_starts"],
            json!([setting(1, 1, 2), setting(3, 2, 2)])
        );
        assert_eq!(merge("run-a", abcde.as_bytes(), &e, Some(false), None).unwrap(), abcde);

        // After a server restart B still belongs to the group that began with A.
        let restarted = merge("run-a", ab.as_bytes(), &c, Some(false), None).unwrap();
        let continued = merge(
            "run-a",
            restarted.as_bytes(),
            &d,
            Some(true),
            super::LocalGroup::read(&c),
        )
        .unwrap();
        assert_eq!(restarted, abc);
        assert_eq!(continued, abcd);

        // An intervening sender displaces the local count. The next sender proves one more start.
        let ac = json!({"run_id":"run-a","numerical_settings":setting(1,1,2)}).to_string();
        let third = merge("run-a", ab.as_bytes(), &ac, Some(true), super::LocalGroup::read(&b)).unwrap();
        let fourth = merge("run-a", third.as_bytes(), &bc, Some(true), super::LocalGroup::read(&ac)).unwrap();
        let observed = |text: &str| serde_json::from_str::<Value>(text).unwrap()["numerical_settings"].clone();
        assert_eq!(observed(&fourth), setting(1, 1, 4));
        assert_eq!(
            merge("run-a", fourth.as_bytes(), &bc, Some(false), None).unwrap(),
            fourth
        );

        // The sender returning from A's directory includes A, even after B and C were coalesced.
        let legacy = r#"{"run_id":"run-a","name":"legacy"}"#;
        for (old, count) in [(&ab, 3), (&third, 4)] {
            let gap = merge("run-a", old.as_bytes(), legacy, Some(true), None).unwrap();
            let after = merge("run-a", gap.as_bytes(), &ac, Some(true), None).unwrap();
            let mut expected = setting(1, 1, count);
            expected["earlier_starts_not_recorded"] = json!(true);
            assert_eq!(observed(&after), expected);
            assert_eq!(merge("run-a", after.as_bytes(), &ac, Some(false), None).unwrap(), after);
        }

        let gap = merge("run-a", a.as_bytes(), legacy, Some(true), None).unwrap();
        let restored = merge("run-a", gap.as_bytes(), &b, Some(true), None).unwrap();
        let result: Value = serde_json::from_str(&restored).unwrap();
        assert_eq!(result["numerical_settings"]["earlier_starts_not_recorded"], true);
        assert_eq!(
            result["numerical_settings"]["earlier_starts"],
            json!([setting(1, 1, 1)])
        );
        let after = merge("run-a", gap.as_bytes(), &ac, Some(true), None).unwrap();
        let after: Value = serde_json::from_str(&after).unwrap();
        let mut resumed_settings = setting(1, 1, 2);
        resumed_settings["earlier_starts_not_recorded"] = json!(true);
        assert_eq!(after["numerical_settings"], resumed_settings);

        // A sender can return to an older directory, or bring previously unseen starts.
        let history = |prior: &[Value], current: Value, local: &[Value], day| {
            let mut old = current;
            old["earlier_starts"] = json!(prior);
            let mut new = setting(day, 4, 1);
            new["earlier_starts"] = json!(local);
            let stored = json!({"run_id":"run-a","numerical_settings":old}).to_string();
            let next = json!({"run_id":"run-a","numerical_settings":new}).to_string();
            let text = merge(
                "run-a",
                stored.as_bytes(),
                &next,
                Some(true),
                super::LocalGroup::read(&stored),
            )
            .unwrap();
            assert_eq!(merge("run-a", text.as_bytes(), &next, Some(false), None).unwrap(), text);
            observed(&text)["earlier_starts"].clone()
        };
        let returning = history(
            &[setting(1, 1, 1), setting(2, 2, 1)],
            setting(3, 1, 1),
            &[setting(1, 1, 1)],
            4,
        );
        let unseen = history(
            &[setting(1, 2, 1)],
            setting(2, 1, 1),
            &[setting(3, 3, 1), setting(4, 1, 1)],
            5,
        );
        assert_eq!(
            (returning, unseen),
            (
                json!([setting(1, 1, 1), setting(2, 2, 1), setting(3, 1, 1)]),
                json!([setting(1, 2, 1), setting(2, 1, 1), setting(3, 3, 1), setting(4, 1, 1)])
            )
        );
    }

    #[test]
    fn setup_history_compares_json_facts_and_survives_compaction() {
        let devices = |earlier: &[u64], current, omitted| {
            let mut doc = json!({"run_id":"run-a","world_size":current,"earlier_attempts":
                earlier.iter().map(|v| json!({"world_size":v})).collect::<Vec<_>>()});
            if omitted > 0 {
                doc["earlier_attempts_left_out"] = json!(omitted);
            }
            doc.to_string()
        };
        // A later common suffix cannot put another directory's first
        // device ahead of the one the run was observed to start on.
        let held = devices(&[3, 1, 3, 2, 3], 1, 0);
        let resumed = devices(&[2, 3, 1, 3], 1, 0);
        let joined = merge("run-a", held.as_bytes(), &resumed, Some(true), None).unwrap();
        assert_eq!(joined, devices(&[3, 1, 3, 2, 3, 1, 3], 1, 0));
        assert_eq!(
            merge("run-a", joined.as_bytes(), &resumed, Some(false), None).unwrap(),
            joined
        );
        let previous = devices(&[1, 3, 4], 5, 1);
        let incoming = devices(&[2, 4, 5], 6, 1);
        let recovered = merge("run-a", previous.as_bytes(), &incoming, Some(true), None).unwrap();
        assert_eq!(recovered, devices(&[1, 2, 3, 4, 5], 6, 0));
        assert_eq!(
            merge("run-a", recovered.as_bytes(), &incoming, Some(false), None).unwrap(),
            recovered
        );
        let previous = devices(&[1, 1, 3], 2, 1);
        let incoming = devices(&[1, 2, 3], 2, 3);
        assert_eq!(
            merge("run-a", previous.as_bytes(), &incoming, Some(true), None).unwrap(),
            devices(&[1, 1, 3, 2, 3], 2, 1)
        );

        for (held, incoming) in [
            (devices(&[9, 7], 2, 2), devices(&[2], 2, 2)),
            (devices(&[9, 7, 8], 2, 0), devices(&[2, 9], 2, 2)),
        ] {
            let first = merge("run-a", held.as_bytes(), &incoming, Some(true), None).unwrap();
            assert_eq!(
                merge("run-a", first.as_bytes(), &incoming, Some(false), None).unwrap(),
                first
            );
        }

        // Keep the recoverable prefix in the gap, without displacing later visits.
        for (old, incoming, expected) in [
            (
                devices(&[1, 2, 3], 1, 2),
                devices(&[2, 1, 3], 1, 0),
                devices(&[1, 2, 1, 2, 3], 1, 0),
            ),
            (
                devices(&[3, 1, 2], 1, 2),
                devices(&[3, 1, 2], 4, 4),
                devices(&[3, 1, 2, 1, 2], 4, 2),
            ),
            (
                devices(&[1, 2, 3], 4, 3),
                devices(&[1, 2, 3], 4, 5),
                devices(&[1, 2, 3], 4, 5),
            ),
        ] {
            let merged = merge("run-a", old.as_bytes(), &incoming, Some(true), None).unwrap();
            assert_eq!(merged, expected);
            assert_eq!(
                merge("run-a", merged.as_bytes(), &incoming, Some(false), None).unwrap(),
                merged
            );
        }
        let a = r#"{"run_id":"run-a","created_at":"2026-01-01T10:00:00+0400","hardware":{"model":"A","count":1}}"#;
        let b = r#"{"run_id":"run-a","created_at":"2026-01-01T07:00:00Z","hardware":{"count":1,"model":"\u0041"}}"#;
        let merged = merge("run-a", a.as_bytes(), b, Some(true), None).unwrap();
        let parsed: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(parsed["created_at"], "2026-01-01T10:00:00+0400");
        assert!(parsed.get("earlier_attempts").is_none());
        let device = |id| json!({"hardware":{"accelerator":{"value":id,"source":"x".repeat(3000)}},"world_size":1,"python_version":"3.11"});
        let first = device("A").to_string();
        let second = device("B").to_string();
        let mut third = device("C");
        third["earlier_attempts"] = json!([device("B")]);
        let stored = merge("run-a", first.as_bytes(), &second, Some(true), None).unwrap();
        let next = merge("run-a", stored.as_bytes(), &third.to_string(), Some(true), None).unwrap();
        assert_eq!(
            merge("run-a", next.as_bytes(), &third.to_string(), Some(false), None).unwrap(),
            next
        );

        // The local writer might have shortened the two snapshots before sending
        // them, while the server still has A and B in full.
        let brief = |id| json!({"hardware":{"accelerator":{"value":id}},"world_size":1,"python_version":"3.11"});
        third["earlier_attempts"] = json!([brief("A"), brief("B")]);
        let local = third.to_string();
        assert_eq!(
            merge("run-a", stored.as_bytes(), &local, Some(true), None).unwrap(),
            local
        );

        let settings = |n| json!({"settings":{"mode":{"value":n}}});
        let old = json!({"world_size":3,"earlier_attempts":[{"world_size":1},{"world_size":2}],
            "numerical_settings":{"settings":{"mode":{"value":3}},"earlier_starts":[settings(1),settings(2)]}});
        let local = json!({"world_size":4,"earlier_attempts":[{"world_size":1},{"world_size":3}],"earlier_attempts_left_out":1,
            "numerical_settings":{"settings":{"mode":{"value":4}},"earlier_starts":[settings(1),settings(3)],"earlier_starts_left_out":1}});
        let all = merge(
            "run-a",
            old.to_string().as_bytes(),
            &local.to_string(),
            Some(true),
            None,
        )
        .unwrap();
        let all: Value = serde_json::from_str(&all).unwrap();
        assert_eq!(
            all["earlier_attempts"],
            json!([{"world_size":1},{"world_size":2},{"world_size":3}])
        );
        assert_eq!(
            all["numerical_settings"]["earlier_starts"],
            json!([settings(1), settings(2), settings(3)])
        );
        assert!(all.get("earlier_attempts_left_out").is_none());
        assert!(all["numerical_settings"].get("earlier_starts_left_out").is_none());
        // The same current setup can still supply the missing B.
        assert_eq!(
            merge(
                "run-a",
                local.to_string().as_bytes(),
                &all.to_string(),
                Some(false),
                None
            )
            .unwrap(),
            all.to_string()
        );
        // A predates the first shared snapshot B. It cannot fill the missing C between B and D.
        let machine = |n| {
            let reading = json!({"value":"a".repeat(190),"source":"b".repeat(190)});
            json!({"world_size":n,"hardware":{"accelerator":reading,"runtime_version":reading,"platform":reading,"machine":reading,"memory_per_device_bytes":vec![80_000_000_000_u64;64]}})
        };
        let large = |n| {
            let mut s = settings(n);
            for i in 0..10 {
                s["settings"][format!("mode.{i}")] = json!({"value":"a".repeat(190),"warning":"b".repeat(190)});
            }
            s
        };
        assert!(json!([machine(2), machine(3), machine(4)]).to_string().len() > 6144);
        assert!(json!([large(2), large(3), large(4), large(5)]).to_string().len() > 16384);
        let mut previous = machine(2);
        previous["earlier_attempts"] = json!([{"world_size":1}]);
        previous["numerical_settings"] = large(2);
        previous["numerical_settings"]["earlier_starts"] = json!([settings(1)]);
        let mut local = machine(5);
        local["earlier_attempts"] = json!([machine(2), machine(4)]);
        local["earlier_attempts_left_out"] = json!(1);
        local["numerical_settings"] = large(5);
        local["numerical_settings"]["earlier_starts"] = json!([large(2), large(4)]);
        local["numerical_settings"]["earlier_starts_left_out"] = json!(1);
        let next = merge(
            "run-a",
            previous.to_string().as_bytes(),
            &local.to_string(),
            Some(true),
            None,
        )
        .unwrap();
        let result: Value = serde_json::from_str(&next).unwrap();
        assert_eq!(result["earlier_attempts"].as_array().unwrap().len(), 3);
        assert_eq!(
            result["numerical_settings"]["earlier_starts"].as_array().unwrap().len(),
            3
        );
        assert_eq!(
            (
                &result["earlier_attempts_left_out"],
                &result["numerical_settings"]["earlier_starts_left_out"]
            ),
            (&json!(1), &json!(1))
        );
        assert_eq!(
            merge("run-a", next.as_bytes(), &local.to_string(), Some(false), None).unwrap(),
            next
        );

        // P, [X], A, B on the server and B, [C], D, E at the sender.
        // The gaps are on opposite sides of B. Trimming A and B leaves four omissions.
        previous["earlier_attempts"] = json!([machine(9), machine(1)]);
        previous["earlier_attempts_left_out"] = json!(1);
        previous["numerical_settings"]["earlier_starts"] = json!([large(9), large(1)]);
        previous["numerical_settings"]["earlier_starts_left_out"] = json!(1);
        let next = merge(
            "run-a",
            previous.to_string().as_bytes(),
            &local.to_string(),
            Some(true),
            None,
        )
        .unwrap();
        let result: Value = serde_json::from_str(&next).unwrap();
        assert_eq!(result["earlier_attempts"], json!([machine(9), machine(4)]));
        assert_eq!(
            result["numerical_settings"]["earlier_starts"],
            json!([large(9), large(4)])
        );
        assert_eq!(
            (
                &result["earlier_attempts_left_out"],
                &result["numerical_settings"]["earlier_starts_left_out"]
            ),
            (&json!(4), &json!(4))
        );
        assert_eq!(
            merge("run-a", next.as_bytes(), &local.to_string(), Some(false), None).unwrap(),
            next
        );

        // The same device B can occur on both sides of a dropped middle C.
        local["earlier_attempts"] = json!([machine(2), machine(2)]);
        let sized = |day, n| {
            let mut block = settings(day);
            block["read_at_utc"] = json!(format!("2026-01-{day:02}T00:00:00Z"));
            for i in 0..n {
                block["settings"][format!("mode.{i}")] = json!({"value":"a".repeat(190),"warning":"b".repeat(190)});
            }
            assert!(block.to_string().len() <= 6144);
            block
        };
        for (p, b, keeps_d) in [(5, 13, false), (14, 12, true)] {
            let first = sized(1, p);
            let a = sized(3, 7);
            let anchor = sized(4, b);
            let d = sized(6, 13);
            let e = sized(7, 13);
            let old = &mut previous["numerical_settings"];
            *old = anchor.clone();
            old["earlier_starts"] = json!([first, a]);
            old["earlier_starts_left_out"] = json!(1);
            let incoming = &mut local["numerical_settings"];
            *incoming = e;
            incoming["earlier_starts"] = json!([anchor, d]);
            incoming["earlier_starts_left_out"] = json!(1);
            assert_eq!(incoming.to_string().len() <= 16384, keeps_d);
            if !keeps_d {
                incoming["earlier_starts"] = json!([anchor]);
                incoming["earlier_starts_left_out"] = json!(2);
            }
            assert!(old.to_string().len() <= 16384 && incoming.to_string().len() <= 16384);
            let next = merge(
                "run-a",
                previous.to_string().as_bytes(),
                &local.to_string(),
                Some(true),
                None,
            )
            .unwrap();
            let retry = merge("run-a", next.as_bytes(), &local.to_string(), Some(false), None).unwrap();
            let result: Value = serde_json::from_str(&next).unwrap();
            assert_eq!(result["earlier_attempts"], json!([machine(9), machine(2)]));
            assert_eq!(
                result["numerical_settings"]["earlier_starts"],
                if keeps_d {
                    json!([first])
                } else {
                    json!([first, a, anchor])
                }
            );
            assert_eq!(result["earlier_attempts_left_out"], 4);
            assert_eq!(
                result["numerical_settings"]["earlier_starts_left_out"],
                if keeps_d { 5 } else { 3 }
            );
            assert_eq!(retry, next);
            let warm = merge(
                "run-a",
                next.as_bytes(),
                &local.to_string(),
                Some(false),
                super::LocalGroup::read(&local.to_string()),
            )
            .unwrap();
            assert_eq!(warm, next);
        }
    }

    #[test]
    fn replay_preserves_omissions_after_a_shared_boundary() {
        let doc = |past: &[u8], omitted: u64, current: u8| {
            let reading = |n| {
                json!({"read_at_utc": format!("2026-01-{n:02}T00:00:00Z"),
                "starts": 1, "settings": {"mode": {"value": n}}})
            };
            let mut value = json!({"run_id":"run-a", "world_size":current,
                "earlier_attempts":past.iter().map(|n| json!({"world_size":n})).collect::<Vec<_>>(),
                "numerical_settings":reading(current)});
            let block = &mut value["numerical_settings"];
            block["earlier_starts"] = json!(past.iter().copied().map(reading).collect::<Vec<_>>());
            if omitted != 0 {
                block["earlier_starts_left_out"] = json!(omitted);
                value["earlier_attempts_left_out"] = json!(omitted);
            }
            value.to_string()
        };
        for (held, incoming, expected) in [
            (doc(&[9], 0, 2), doc(&[2, 4], 1, 5), doc(&[9, 2, 4], 1, 5)),
            (doc(&[9, 1], 1, 2), doc(&[2], 1, 5), doc(&[9, 1, 2], 2, 5)),
        ] {
            let merged = merge("run-a", held.as_bytes(), &incoming, Some(true), None).unwrap();
            assert_eq!(merged, expected);
            for local in [None, super::LocalGroup::read(&incoming)] {
                assert_eq!(
                    merge("run-a", merged.as_bytes(), &incoming, Some(false), local).unwrap(),
                    merged
                );
            }
        }
    }

    #[test]
    fn an_omitted_group_differs_from_the_groups_beside_it() {
        // The last group is the current one. A writer folds equal neighbours into one
        // group, so what it left out differs from the group on either side.
        let doc = |groups: &[(u8, u8, u64)], omitted: u64| {
            let mut readings: Vec<_> = groups
                .iter()
                .map(|(day, mode, starts)| {
                    json!({"read_at_utc":format!("2026-01-{day:02}T00:00:00Z"), "starts":starts,
                    "settings":{"mode":{"value":mode}}})
                })
                .collect();
            let mut current = readings.pop().unwrap();
            current["earlier_starts"] = json!(readings);
            if omitted != 0 {
                current["earlier_starts_left_out"] = json!(omitted);
            }
            json!({"run_id":"run-a","numerical_settings":current}).to_string()
        };
        // The modes in order, the starts of each mode and the omissions.
        let facts = |text: &str| {
            let value: Value = serde_json::from_str(text).unwrap();
            let block = &value["numerical_settings"];
            let mut groups = block["earlier_starts"].as_array().unwrap().clone();
            groups.push(block.clone());
            let mode = |group: &Value| group["settings"]["mode"]["value"].as_u64().unwrap();
            let starts = |wanted| {
                let same = groups.iter().filter(|group| mode(group) == wanted);
                same.map(|group| group["starts"].as_u64().unwrap()).sum::<u64>()
            };
            let order: Vec<_> = groups.iter().map(mode).collect();
            let omitted = block.get("earlier_starts_left_out").map_or(0, |n| n.as_u64().unwrap());
            (order, [2, 4].map(starts), omitted)
        };
        let replays = |merged: &str, incoming: &str| {
            for (changed, local) in [
                (Some(false), super::LocalGroup::read(incoming)),
                (Some(false), None),
                (None, None),
            ] {
                assert_eq!(
                    merge("run-a", merged.as_bytes(), incoming, changed, local).unwrap(),
                    merged
                );
            }
        };

        // The sender left one group out between its 2 and its 4, so that group is not
        // the store's 4. Both readings of 4 are kept and the omission is counted once.
        let held = doc(&[(1, 9, 1), (2, 2, 1), (3, 4, 1)], 0);
        let incoming = doc(&[(2, 2, 1), (5, 4, 1), (6, 5, 1)], 1);
        for (changed, local) in [
            (Some(true), super::LocalGroup::read(&held)),
            (Some(true), None),
            (Some(false), None),
            (None, None),
        ] {
            let merged = merge("run-a", held.as_bytes(), &incoming, changed, local).unwrap();
            let (order, [twos, fours], omitted) = facts(&merged);
            assert_eq!((omitted, twos, fours), (1, 1, 2), "{merged}");
            assert_eq!((order[0], order[order.len() - 1]), (9, 5), "{merged}");
            assert_eq!(order.iter().filter(|mode| **mode == 2).count(), 1, "{merged}");
            replays(&merged, &incoming);
        }

        // The same holds for an omission of the store beside its own 4.
        let held = doc(&[(1, 9, 1), (5, 4, 1), (6, 5, 1)], 1);
        let incoming = doc(&[(1, 9, 1), (3, 4, 1), (7, 6, 1)], 0);
        let merged = merge("run-a", held.as_bytes(), &incoming, Some(true), None).unwrap();
        let (order, [_, fours], omitted) = facts(&merged);
        assert_eq!((omitted, fours), (1, 2), "{merged}");
        assert_eq!((order[0], order[order.len() - 1]), (9, 6), "{merged}");
        replays(&merged, &incoming);

        // A middle that the other side shows in full is still recovered, from either side.
        let whole = doc(&[(1, 9, 1), (2, 2, 1), (4, 3, 1), (5, 4, 1), (6, 5, 1)], 0);
        let held = doc(&[(1, 9, 1), (2, 2, 1), (4, 3, 1), (5, 4, 1)], 0);
        let incoming = doc(&[(2, 2, 1), (5, 4, 1), (6, 5, 1)], 1);
        let merged = merge("run-a", held.as_bytes(), &incoming, Some(true), None).unwrap();
        assert_eq!(merged, whole);
        replays(&merged, &incoming);
        let held = doc(&[(1, 9, 1), (5, 4, 1), (6, 5, 1)], 1);
        let incoming = doc(&[(1, 9, 1), (2, 2, 1), (4, 3, 1), (5, 4, 1), (6, 5, 1)], 0);
        let merged = merge("run-a", held.as_bytes(), &incoming, Some(false), None).unwrap();
        assert_eq!(merged, whole);
        replays(&merged, &incoming);
    }

    #[test]
    fn each_start_is_counted_once_where_an_omission_meets_other_evidence() {
        // The last group is the current one.
        let doc = |groups: &[(u8, &str, u64)], omitted: u64| {
            let mut readings: Vec<_> = groups
                .iter()
                .map(|(day, mode, starts)| {
                    json!({"read_at_utc":format!("2026-01-{day:02}T00:00:00Z"), "starts":starts,
                    "settings":{"mode":{"value":mode}}})
                })
                .collect();
            let mut current = readings.pop().unwrap();
            if !readings.is_empty() {
                current["earlier_starts"] = json!(readings);
            }
            if omitted != 0 {
                current["earlier_starts_left_out"] = json!(omitted);
            }
            json!({"run_id":"run-a","numerical_settings":current}).to_string()
        };
        let facts = |text: &str, wanted: &str| {
            let value: Value = serde_json::from_str(text).unwrap();
            let block = &value["numerical_settings"];
            let mut groups = block
                .get("earlier_starts")
                .map_or(Vec::new(), |list| list.as_array().unwrap().clone());
            groups.push(block.clone());
            let same = groups
                .iter()
                .filter(|group| group["settings"]["mode"]["value"] == wanted);
            let starts: u64 = same.map(|group| group["starts"].as_u64().unwrap()).sum();
            (
                starts,
                block.get("earlier_starts_left_out").map_or(0, |n| n.as_u64().unwrap()),
            )
        };
        let (x, y, z) = ("X", "Y", "Z");
        // What the store holds, what arrives, whether its sender is new, what the last sender showed,
        // and then the starts of one mode and the omissions.
        let cases = [
            (
                "the only omission is beside the current group, so it holds none of its starts",
                doc(&[(3, y, 1)], 1),
                doc(&[(2, y, 2)], 0),
                false,
                None,
                (y, 3, 1),
            ),
            (
                "a cumulative group still holds the start the store shows",
                doc(&[(2, x, 1), (3, z, 1)], 1),
                doc(&[(2, x, 2)], 1),
                true,
                Some(doc(&[(3, z, 1)], 0)),
                (x, 2, 1),
            ),
            (
                "what the sender left out before its current group is not that group",
                doc(&[(1, x, 1), (2, y, 1), (5, y, 1)], 1),
                doc(&[(2, y, 1), (5, y, 2)], 1),
                true,
                Some(doc(&[(2, y, 1), (5, y, 1)], 1)),
                (y, 3, 1),
            ),
            (
                "omissions that the store's own groups can be are not added",
                doc(&[(2, x, 1), (1, y, 1), (5, x, 1), (6, z, 1), (7, y, 1)], 2),
                doc(&[(1, y, 1), (8, y, 1)], 3),
                true,
                Some(doc(&[(2, x, 1), (7, y, 1)], 1)),
                (y, 3, 2),
            ),
            (
                "the sender's current group keeps its own count",
                doc(&[(2, x, 1), (5, y, 1), (7, y, 1)], 1),
                doc(&[(3, y, 1), (4, x, 2)], 0),
                true,
                Some(doc(&[(2, x, 1), (7, y, 1)], 2)),
                (x, 3, 1),
            ),
            (
                "a group the sender has shed since is still shown by the store",
                doc(&[(1, y, 1), (2, x, 1), (4, y, 1)], 1),
                doc(&[(2, x, 1), (5, x, 1)], 2),
                true,
                Some(doc(&[(2, x, 1), (4, y, 1)], 1)),
                (y, 2, 1),
            ),
        ];
        for (rule, held, incoming, fresh, last, (mode, starts, omitted)) in cases {
            let local = last.and_then(|text| super::LocalGroup::read(&text));
            let merged = merge("run-a", held.as_bytes(), &incoming, Some(fresh), local).unwrap();
            assert_eq!(facts(&merged, mode), (starts, omitted), "{rule}: {merged}");
            for (changed, local) in [
                (Some(false), super::LocalGroup::read(&incoming)),
                (Some(false), None),
                (None, None),
            ] {
                assert_eq!(
                    merge("run-a", merged.as_bytes(), &incoming, changed, local).unwrap(),
                    merged,
                    "{rule}"
                );
            }
        }
    }

    #[test]
    fn a_bare_omission_count_precedes_the_only_visible_observation() {
        // A writer under its byte budget can keep the current group and a count alone.
        let doc = |day: u8, starts: u64, omitted: u64| {
            let mut block = json!({"read_at_utc":format!("2026-01-{day:02}T00:00:00Z"), "starts":starts,
                "settings":{"mode":{"value":"Y"}}});
            if omitted != 0 {
                block["earlier_starts_left_out"] = json!(omitted);
            }
            json!({"run_id":"run-a","numerical_settings":block}).to_string()
        };
        let held = doc(2, 1, 1);
        let cached = super::LocalGroup::read(&held);
        // An equal start from another folder at the same instant, the same folder's
        // cumulative group, and another folder that read later.
        for incoming in [doc(2, 1, 0), doc(2, 2, 1), doc(3, 1, 0)] {
            for local in [cached, None] {
                let merged = merge("run-a", held.as_bytes(), &incoming, Some(true), local).unwrap();
                assert_eq!(merged, doc(2, 2, 1));
                for (changed, last) in [
                    (Some(false), super::LocalGroup::read(&incoming)),
                    (Some(false), None),
                    (None, None),
                ] {
                    assert_eq!(
                        merge("run-a", merged.as_bytes(), &incoming, changed, last).unwrap(),
                        merged
                    );
                }
                // The next live sender is one more start of the same group.
                assert_eq!(
                    merge(
                        "run-a",
                        merged.as_bytes(),
                        &doc(2, 1, 0),
                        Some(true),
                        super::LocalGroup::read(&incoming)
                    )
                    .unwrap(),
                    doc(2, 3, 1)
                );
            }
        }
        // A repeated delivery with no new sender and no new reading proves no start.
        for changed in [Some(false), None] {
            assert_eq!(
                merge("run-a", held.as_bytes(), &doc(2, 1, 0), changed, cached).unwrap(),
                held
            );
        }
        // The current group can hold several starts.
        let several = doc(2, 3, 1);
        for incoming in [doc(2, 1, 0), doc(2, 4, 1)] {
            let merged = merge(
                "run-a",
                several.as_bytes(),
                &incoming,
                Some(true),
                super::LocalGroup::read(&several),
            )
            .unwrap();
            assert_eq!(merged, doc(2, 4, 1));
            assert_eq!(
                merge("run-a", merged.as_bytes(), &incoming, Some(false), None).unwrap(),
                merged
            );
        }

        // The setup history has the same shape: one setup left out before the only one shown.
        let setups = |earlier: &[u64], current: u64, omitted: u64| {
            let mut value = json!({"run_id":"run-a","world_size":current});
            if !earlier.is_empty() {
                value["earlier_attempts"] = earlier.iter().map(|n| json!({"world_size":n})).collect();
            }
            if omitted != 0 {
                value["earlier_attempts_left_out"] = json!(omitted);
            }
            value.to_string()
        };
        let held = setups(&[], 2, 1);
        for (incoming, expected) in [
            (setups(&[1, 2], 3, 0), setups(&[1, 2], 3, 0)),
            (setups(&[1], 2, 0), setups(&[1], 2, 0)),
            (setups(&[], 2, 0), setups(&[], 2, 1)),
            (setups(&[], 3, 0), setups(&[2], 3, 1)),
        ] {
            for changed in [Some(true), Some(false), None] {
                let merged = merge("run-a", held.as_bytes(), &incoming, changed, None).unwrap();
                let (merged, expected): (Value, Value) = (
                    serde_json::from_str(&merged).unwrap(),
                    serde_json::from_str(&expected).unwrap(),
                );
                assert_eq!(merged, expected, "{incoming}");
            }
        }
    }

    #[test]
    fn a_merge_that_changes_no_fact_returns_the_stored_bytes() {
        // A replay can spell the same document with its members in another order.
        let held = r#"{"run_id":"run-a","name":"probe","numerical_settings":{"read_at_utc":"2026-01-01T00:00:00Z","starts":2,"settings":{"precision":{"value":"high"},"use_tf32":{"value":false}}}}"#;
        let reordered = r#"{"run_id":"run-a","name":"probe","numerical_settings":{"read_at_utc":"2026-01-01T00:00:00Z","starts":1,"settings":{"use_tf32":{"value":false},"precision":{"value":"high"}}}}"#;
        let spaced = r#"{"name": "probe", "run_id": "run-a", "numerical_settings": {"starts": 2, "read_at_utc": "2026-01-01T00:00:00Z", "settings": {"use_tf32": {"value": false}, "precision": {"value": "high"}}}}"#;
        for incoming in [reordered, spaced] {
            for changed in [Some(false), None] {
                assert_eq!(merge("run-a", held.as_bytes(), incoming, changed, None).unwrap(), held);
            }
        }
        // A changed fact is still written, and a new live sender is still one more start.
        let renamed = reordered.replace("probe", "changed");
        let merged = merge("run-a", held.as_bytes(), &renamed, None, None).unwrap();
        let value: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(
            (&value["name"], &value["numerical_settings"]["starts"]),
            (&json!("changed"), &json!(2))
        );
        let merged = merge("run-a", held.as_bytes(), reordered, Some(true), None).unwrap();
        let value: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(value["numerical_settings"]["starts"], 3);
    }

    #[test]
    fn a_cached_reading_that_an_earlier_group_shows_proves_no_start_of_the_current_group() {
        let doc = |groups: &[(&str, u8, u64)]| {
            let mut blocks: Vec<Value> = groups
                .iter()
                .map(|&(mode, second, starts)| {
                    json!({"read_at_utc":format!("2026-01-01T00:00:{second:02}Z"), "starts":starts,
                        "settings":{"mode":{"value":mode}}})
                })
                .collect();
            let mut block = blocks.pop().unwrap();
            if !blocks.is_empty() {
                block["earlier_starts"] = json!(blocks);
            }
            json!({"run_id":"run-a","numerical_settings":block}).to_string()
        };
        let facts = |text: &str| serde_json::from_str::<Value>(text).unwrap();
        // Two folders, each start at its own second, nothing left out. The last sender's current
        // group is the earlier X the store shows. The next sender's Y and X are shown as well.
        let held = doc(&[("Y", 1, 1), ("X", 2, 2), ("Y", 3, 1), ("X", 5, 1)]);
        let last = doc(&[("Y", 1, 1), ("X", 2, 3)]);
        let incoming = doc(&[("Y", 3, 1), ("X", 5, 2), ("Z", 8, 1)]);
        let expected = doc(&[("Y", 1, 1), ("X", 2, 2), ("Y", 3, 1), ("X", 5, 2), ("Z", 8, 1)]);
        for cached in [super::LocalGroup::read(&last), None] {
            let merged = merge("run-a", held.as_bytes(), &incoming, Some(true), cached).unwrap();
            assert_eq!(facts(&merged), facts(&expected));
            // The same sender again, with the server's memory of it and after a restart.
            for (changed, local) in [
                (Some(false), super::LocalGroup::read(&incoming)),
                (Some(false), None),
                (None, None),
            ] {
                assert_eq!(
                    merge("run-a", merged.as_bytes(), &incoming, changed, local).unwrap(),
                    merged
                );
            }
        }
        // A cached reading that no earlier group shows is another folder's start of the current group.
        let held = doc(&[("X", 5, 2)]);
        let last = super::LocalGroup::read(&doc(&[("X", 7, 1)]));
        let incoming = doc(&[("X", 5, 2), ("Z", 9, 1)]);
        let merged = merge("run-a", held.as_bytes(), &incoming, Some(true), last).unwrap();
        assert_eq!(facts(&merged), facts(&doc(&[("X", 5, 3), ("Z", 9, 1)])));
    }

    #[test]
    fn the_compact_budget_and_history_keep_exact_number_tokens() {
        let x = "22063635845461458547828473732655931990";
        let y = "22063635845461458547828473732655931991";
        let setting = |n: &str| format!(r#"{{"settings":{{"seed":{{"value":{n}}}}}}}"#);
        let doc = |current, earlier: &[&str], lost| {
            let starts = earlier.iter().map(|n| setting(n)).collect::<Vec<_>>().join(",");
            format!(
                r#"{{"run_id":"run-a","numerical_settings":{{"earlier_starts":[{starts}],"earlier_starts_left_out":{lost},"settings":{{"seed":{{"value":{current}}}}}}}}}"#
            )
        };
        let before = doc("2", &[x], 0);
        let after = doc("9", &[y, "2", "3", "4", "5", "6", "7", "8"], 1);
        let saved = merge("run-a", before.as_bytes(), &after, Some(true), None).unwrap();
        assert!(saved.contains(x) && !saved.contains(y));
        let padded = format!(
            r#"{{"run_id":"run-a","world_size":2,"numerical_settings":{{"settings":{{"seed":{{"value":{}{y}}}}}}}}}"#,
            " ".repeat(17000)
        );
        let merged = merge("run-a", before.as_bytes(), &padded, Some(true), None).unwrap();
        assert!(merged.contains(x) && merged.contains(y));
        let opaque = r#"{"run_id":"run-a","world_size":3,"$serde_json::private::RawValue":"x"}"#;
        let merged = merge("run-a", merged.as_bytes(), opaque, Some(true), None).unwrap();
        assert!(merged.contains(r#""$serde_json::private::RawValue":"x""#));
        assert_eq!(serde_json::from_str::<Value>(&merged).unwrap()["world_size"], 3);
        let prior = br#"{"run_id":"run-a","earlier_attempts":[{"world_size":1},{"world_size":2}],"world_size":3}"#;
        for (input, key) in [
            (
                r#"{"earlier_attempts_left_out":1,"$serde_json::private::RawValue":"x","run_id":"run-a","earlier_attempts":[{"world_size":1},{"world_size":3}],"world_size":4}"#,
                "/$serde_json::private::RawValue",
            ),
            (
                r#"{"run_id":"run-a","world_size":4,"numerical_settings":{"settings":{},"$serde_json::private::RawValue":"x"}}"#,
                "/numerical_settings/$serde_json::private::RawValue",
            ),
        ] {
            assert!(super::fits(input));
            assert_eq!(crate::manifest::sanitize(input).unwrap(), input);
            let admitted: Value = serde_json::from_str(input).unwrap();
            assert_eq!(admitted.pointer(key).unwrap(), "x");
            let text = merge("run-a", prior, input, Some(true), None).expect(key);
            let result: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(result.pointer(key).unwrap(), "x");
            assert!(result.get("earlier_attempts_left_out").is_none());
        }
    }

    #[test]
    fn a_restart_keeps_a_bounded_history() {
        // The local writer has itself dropped the oldest middle item. Do not count it again.
        let local = |last| {
            let attempts = [0]
                .into_iter()
                .chain((last - 7)..last)
                .map(|i| json!({"world_size":i+1}))
                .collect::<Vec<_>>();
            let starts = [0]
                .into_iter()
                .chain((last - 7)..last)
                .map(|i| json!({"settings":{"mode":{"value":i}}}))
                .collect::<Vec<_>>();
            json!({"run_id":"run-a","world_size":last+1,"earlier_attempts":attempts, "earlier_attempts_left_out":last-8,
                "numerical_settings":{"settings":{"mode":{"value":last}},"earlier_starts":starts,"earlier_starts_left_out":last-8}}).to_string()
        };
        assert_eq!(
            merge("run-a", local(9).as_bytes(), &local(10), Some(false), None).unwrap(),
            local(10)
        );
        let remote = json!({"run_id":"run-a","world_size":101}).to_string();
        let incoming = local(10);
        let stored = merge("run-a", remote.as_bytes(), &incoming, Some(false), None).unwrap();
        assert_eq!(
            merge("run-a", stored.as_bytes(), &incoming, Some(false), None).unwrap(),
            stored
        );

        // If two full hardware snapshots cannot fit, both devices and versions still matter.
        let large = |value| {
            json!({"run_id":"run-a","world_size":1,"python_version":"3.11",
            "hardware":{"accelerator":{"value":value, "source":"x".repeat(2990)}}})
            .to_string()
        };
        let first = merge("run-a", large("A").as_bytes(), &large("B"), Some(false), None).unwrap();
        let both = merge("run-a", first.as_bytes(), &large("C"), Some(false), None).unwrap();
        let parsed: Value = serde_json::from_str(&both).unwrap();
        assert!(parsed["earlier_attempts"].to_string().len() <= 6_144);
        assert_eq!(parsed["earlier_attempts"][0]["hardware"]["accelerator"]["value"], "A");
        assert_eq!(parsed["earlier_attempts"][1]["hardware"]["accelerator"]["value"], "B");

        for padding in [0, 1_900] {
            let mut stored = String::new();
            let mut elapsed = std::time::Duration::ZERO;
            let pad = "🙂".repeat(padding / 4);
            for index in 0..=12 {
                let next = json!({
                    "run_id":"run-a", "created_at":format!("2026-01-{:02}T00:00:00Z",index + 1),
                    "hardware":{"device_count":index, "accelerator":pad},
                    "numerical_settings":{"starts":1,"settings":{"mode":{"value":index,"warning":pad}}}
                })
                .to_string();
                if index == 0 {
                    stored = next;
                    continue;
                }
                let start = std::time::Instant::now();
                stored = merge("run-a", stored.as_bytes(), &next, Some(false), None).unwrap();
                elapsed += start.elapsed();
                assert_eq!(
                    merge("run-a", stored.as_bytes(), &next, Some(false), None).unwrap(),
                    stored
                );
            }
            println!(
                "12 manifest merges, {padding} padding bytes per block, {} ns total",
                elapsed.as_nanos()
            );
            let result: Value = serde_json::from_str(&stored).unwrap();
            let settings = &result["numerical_settings"];
            assert!(settings.to_string().len() <= 16_384);
            assert!(result["earlier_attempts"].to_string().len() <= 6_144);
            let attempts = result["earlier_attempts"].as_array().unwrap();
            let starts = settings["earlier_starts"].as_array().unwrap();
            for (items, count) in [
                (starts, &settings["earlier_starts_left_out"]),
                (attempts, &result["earlier_attempts_left_out"]),
            ] {
                if padding == 0 {
                    assert_eq!(items.len(), 8);
                } else {
                    assert!(items.len() < 8);
                }
                assert_eq!(*count, 12 - items.len());
            }
            assert_eq!(attempts[0]["hardware"]["device_count"], 0);
            assert_eq!(attempts.last().unwrap()["hardware"]["device_count"], 11);
            assert_eq!(starts[0]["settings"]["mode"]["value"], 0);
            assert_eq!(starts.last().unwrap()["settings"]["mode"]["value"], 11);
            assert_eq!(result["hardware"]["device_count"], 12);
        }
    }
}
