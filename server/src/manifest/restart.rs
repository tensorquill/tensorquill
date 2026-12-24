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
    /// Whether that publication put its start into the store's current group: it made the group
    /// or added to it. One that left the stored group as it was has not shown that.
    joined: bool,
}

impl LocalGroup {
    pub(crate) fn read(text: &str) -> Option<Self> {
        let fields: BTreeMap<String, &RawValue> = serde_json::from_str(text).ok()?;
        let block: Fields = serde_json::from_str(fields.get("numerical_settings")?.get()).ok()?;
        Some(Self {
            first: read_at(&block)?,
            joined: false,
        })
    }

    /// The reading of a publication whose merge made the store's current group or added to it.
    pub(crate) fn joined(self) -> Self {
        Self { joined: true, ..self }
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

// Keep JSON types and integer digits, ignoring whitespace, escaping and member order.
fn equivalent(a: &str, b: &str) -> bool {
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

/// The most folders whose counted starts a stored manifest records.
const ORIGINS_MAX: usize = 16;

fn lower_hex(text: &str, len: usize) -> bool {
    text.len() == len && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn hex_text(raw: &RawValue, len: usize) -> Option<String> {
    serde_json::from_str::<String>(raw.get())
        .ok()
        .filter(|text| lower_hex(text, len))
}

fn start_number(raw: &RawValue) -> Option<u64> {
    raw.get().parse().ok().filter(|&number| number >= 1)
}

/// The start identity a run folder puts on its numerical settings block: `origin`, the token the
/// folder made at its first recorded start (32 lowercase hexadecimal characters), and
/// `origin_start`, the number of the start that wrote the block (an integer of at least 1).
/// Anything else is no identity.
fn identity(block: &Fields) -> Option<(String, u64)> {
    Some((
        hex_text(block.get("origin")?, 32)?,
        start_number(block.get("origin_start")?)?,
    ))
}

/// The fewest starts a numerical settings block can hold: those its groups show, and one for each
/// group it says it left out. A folder's number below that was not counted from the block's first
/// start, so it cannot say which of the block's starts are new.
fn accounted(block: &Fields) -> u64 {
    let earlier = History::read(block, "earlier_starts");
    let shown = earlier.entries.iter().map(start_count);
    shown
        .fold(start_count(block), u64::saturating_add)
        .saturating_add(earlier.omitted)
}

/// The start identity of a manifest's numerical settings, with the hash and the text of the block,
/// when the block shows a start and its number covers its history.
fn identified(document: &Fields) -> Option<((String, u64), String, String)> {
    let raw = document.get("numerical_settings")?;
    let block: Fields = serde_json::from_str(raw.get()).ok()?;
    let known = identity(&block).filter(|(_, number)| !start(&block).is_empty() && *number >= accounted(&block))?;
    Some((known, history(raw.get())?, raw.get().to_owned()))
}

/// Whether `incoming` is the manifest of a start that the stored manifest has already counted for
/// its folder: an older start, or the same start with the same history. Such a repeat adds no
/// start and says nothing new about who is sending.
pub(crate) fn repeats(previous: &[u8], incoming: &str) -> bool {
    let counted_before = || {
        let prior = super::sanitize(std::str::from_utf8(previous).ok()?)?;
        let old: Fields = serde_json::from_str(&prior).ok()?;
        let new: Fields = serde_json::from_str(incoming).ok()?;
        let ((origin, number), hash, _) = identified(&new)?;
        let folders = counted(&old).0;
        let folder = folders.iter().find(|folder| folder.origin == origin)?;
        let same = number == folder.start && folder.history == hash && old.contains_key("numerical_settings");
        Some(number < folder.start || same)
    };
    counted_before().unwrap_or(false)
}

/// A short hash of a numerical settings block as JSON facts, whatever its spelling.
fn history(block: &str) -> Option<String> {
    let mut value = Json::parse_manifest(block.as_bytes()).ok()?;
    order(&mut value);
    Some(hex::encode(&crate::proof::sha256(value.text().as_bytes())[..8]))
}

/// How far one folder's starts are counted in the store: its token, the highest start number
/// counted and the hash of its block at that number.
#[derive(Clone, PartialEq)]
struct Counted {
    origin: String,
    start: u64,
    history: String,
}

/// The folders a stored manifest has counted, and whether its `origin_starts` table says so.
/// Without a well-formed table, a stored block that still carries a folder's identity is that
/// folder's own block and is the record itself.
fn counted(old: &Fields) -> (Vec<Counted>, bool) {
    let table = old.get("origin_starts").and_then(|raw| {
        let rows: Vec<Fields> = serde_json::from_str(raw.get()).ok()?;
        let rows = rows
            .iter()
            .map(|row| {
                Some(Counted {
                    origin: hex_text(row.get("origin")?, 32)?,
                    start: start_number(row.get("origin_start")?)?,
                    history: hex_text(row.get("history")?, 16).filter(|_| row.len() == 3)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let distinct = (1..rows.len()).all(|i| rows[..i].iter().all(|row| row.origin != rows[i].origin));
        (rows.len() <= ORIGINS_MAX && distinct).then_some(rows)
    });
    if let Some(rows) = table {
        return (rows, true);
    }
    let own = old.get("numerical_settings").and_then(|raw| {
        let (origin, start) = identity(&serde_json::from_str(raw.get()).ok()?)?;
        Some(Counted {
            origin,
            start,
            history: history(raw.get())?,
        })
    });
    (own.into_iter().collect(), false)
}

fn table(rows: &[Counted]) -> Option<Box<RawValue>> {
    let rows: Vec<_> = rows
        .iter()
        .map(|row| serde_json::json!({"origin": row.origin, "origin_start": row.start, "history": row.history}))
        .collect();
    to_raw_value(&rows).ok()
}

/// The manifest without an `origin_starts` member, for one that arrived with it: only the server
/// writes that table. The member is found by its decoded name, however the text spells it. None
/// when there is nothing to remove.
pub(crate) fn without_table(text: &str) -> Option<String> {
    let mut fields: Fields = serde_json::from_str(text).ok()?;
    fields.remove("origin_starts")?;
    serde_json::to_string(&Object(&fields)).ok()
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
                            // is that group's, and says nothing about the current one, unless
                            // its publication put its start into the current one.
                            let known = |g: &LocalGroup| {
                                self.entries[..a]
                                    .iter()
                                    .any(|e| same_settings(e, old) && read_at(e) == Some(g.first))
                            };
                            let previous = local.filter(|g| Some(i) == current && (g.joined || !known(g)));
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
        // One the store already counts can be the same one. A document does not
        // say whether its omissions precede or follow its first earlier observation.
        // Where the store shows its current observation alone, behind a count, and
        // the sender shows that observation first, the sender's count may precede it
        // as well.
        let mut spare = 0;
        let lone = self.current && self.entries.len() == 1;
        let mut first = None;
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
                    } else if current.is_some_and(|at| i <= at || (lone && first == Some(at))) {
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
                    if sent[j] == Position::Held(0) {
                        first = Some(through);
                    }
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

    /// The newest `fresh` starts of an identified folder's history, of `number` in all, are the
    /// only new ones. They follow what the store holds, oldest first: a start with the settings
    /// of the store's current group joins it under that group's first reading, another opens a
    /// group with the first reading of the folder's group it belongs to. Starts in groups the
    /// folder left out add to the count of groups left out: all of the folder's when every one
    /// of its hidden starts is new, else one, also when the document counts no group left out
    /// (a block replaced as too large). The group that follows them stays a group of its own.
    /// A document does not say whether the groups it left out came before or after its first
    /// earlier group, so of that group only the starts that are new in either order are taken.
    fn append(&mut self, recent: History, before: Fields, latest: &mut Fields, fresh: u64, number: u64) {
        let shown = recent.entries.iter().map(start_count);
        let hidden = number.checked_sub(shown.fold(start_count(latest), u64::saturating_add));
        let mut left = fresh;
        let mut gaps = 0;
        let mut pass = |left: &mut u64| match hidden {
            Some(0) => {}
            Some(all) if *left >= all => {
                gaps = recent.omitted;
                *left -= all;
            }
            _ => {
                gaps = 1;
                *left = 0;
            }
        };
        // Newest first: the current group, the earlier ones back to the second, the groups
        // left out, which follow the first, and the first.
        let take = left.min(start_count(latest));
        let mut groups = vec![(start(latest), take)];
        left -= take;
        let mut after = None;
        for (at, entry) in recent.entries.iter().enumerate().rev() {
            if at == 0 && recent.omitted > 0 && left > 0 {
                pass(&mut left);
                after = Some(groups.len() - 1);
            }
            if left == 0 {
                break;
            }
            let take = left.min(start_count(entry));
            groups.push((entry.clone(), take));
            left -= take;
        }
        if recent.entries.is_empty() && recent.omitted > 0 && left > 0 {
            pass(&mut left);
            after = Some(0);
        }
        // New starts that the document neither shows nor counts are in a group it left out.
        if left > 0 && gaps == 0 {
            gaps = 1;
            after = Some(groups.len() - 1);
        }
        if !before.is_empty() {
            self.entries.push(before);
        }
        for (at, (mut group, count)) in groups.into_iter().enumerate().rev() {
            let apart = gaps > 0 && after == Some(at);
            match self
                .entries
                .last_mut()
                .filter(|last| !apart && same_settings(last, &group))
            {
                Some(last) => set_starts(last, start_count(last).saturating_add(count)),
                None => {
                    set_starts(&mut group, count);
                    self.entries.push(group);
                }
            }
        }
        self.omitted = self.omitted.saturating_add(gaps);
        let current = self.entries.pop().expect("the newest start is of the current group");
        set_starts(latest, start_count(&current));
        if let Some(when) = current.get("read_at_utc") {
            latest.insert("read_at_utc".into(), when.clone());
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

/// Whether two documents show the same current group of numerical settings: its settings, its
/// first reading and its starts.
pub(crate) fn same_current(previous: &[u8], next: &str) -> bool {
    let current = |text: &str| block(&serde_json::from_str(text).ok()?);
    let previous = std::str::from_utf8(previous).ok().and_then(current);
    match (previous, current(next)) {
        (Some(old), Some(new)) => {
            same_settings(&old, &new) && read_at(&old) == read_at(&new) && start_count(&old) == start_count(&new)
        }
        (None, None) => true,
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

/// What a delivery is to the store's count of its folder's starts.
#[derive(Clone, Copy, PartialEq)]
enum Delivery {
    /// No identity, a folder past the cap, or another history at a number already counted:
    /// merged by settings, readings and senders.
    Unidentified,
    /// The number and history already counted.
    Repeat,
    /// The newest starts are new: how many, and the folder's number.
    Newer(u64, u64),
    /// A later document of the one folder whose own document the store holds, counted as `Newer`.
    /// When it says that it left groups out, it is that folder's own account of the same starts
    /// and the new ones, and replaces the stored history. One that left nothing out gives the
    /// same history counted as `Newer`, and a block the folder replaced as too large shows no
    /// group, so it replaces nothing.
    Own(u64, u64),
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
    // Only the server writes the table of counted starts. One that arrives is not read.
    let arrived = new.remove("origin_starts").is_some();
    let (mut folders, mut tabled) = counted(&old);
    let sent = identified(&new);
    // An identified folder's document says how many starts it has recorded. What the store has
    // counted of that folder decides what is new, whoever delivers it and whenever. A document
    // whose number does not cover its own history is merged by its settings, and what the store
    // has counted of its token stays as it is.
    let mut delivery = Delivery::Unidentified;
    if let Some(((origin, number), hash, _)) = &sent {
        let room = folders.len() < ORIGINS_MAX;
        let own = !tabled && folders.len() == 1;
        match folders.iter_mut().find(|folder| folder.origin == *origin) {
            // The document of an older start: nothing in it is news.
            Some(folder) if *number < folder.start => return Some(previous.to_owned()),
            Some(folder) if *number == folder.start => {
                if folder.history == *hash && old.contains_key("numerical_settings") {
                    delivery = Delivery::Repeat;
                }
            }
            Some(folder) => {
                delivery = match own {
                    true => Delivery::Own(*number - folder.start, *number),
                    false => Delivery::Newer(*number - folder.start, *number),
                };
                (folder.start, folder.history) = (*number, hash.clone());
            }
            None if room => {
                delivery = Delivery::Newer(*number, *number);
                folders.push(Counted {
                    origin: origin.clone(),
                    start: *number,
                    history: hash.clone(),
                });
            }
            None => {}
        }
    }
    // A metadata-only update with no attempt or setup is not a restart.
    if changed_sender.is_none()
        && !new.contains_key("created_at")
        && !new.contains_key("numerical_settings")
        && attempt(&new).is_empty()
    {
        if !arrived && folders.is_empty() {
            return Some(incoming.to_owned());
        }
        if !folders.is_empty() {
            new.insert("origin_starts".into(), table(&folders)?);
        }
        let text = serde_json::to_string(&Object(&new)).ok()?;
        return fits(&text).then_some(text);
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
    if delivery == Delivery::Repeat {
        // Nothing is counted and the stored history stays as it is. Other facts are stored as ever.
        new.insert("numerical_settings".into(), old.get("numerical_settings")?.clone());
        latest = None;
    }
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

            match delivery {
                Delivery::Own(..) if recent.omitted > 0 && !latest.contains_key("not_read") => starts = recent,
                Delivery::Own(fresh, number) | Delivery::Newer(fresh, number) => {
                    starts.append(recent, before, latest, fresh, number)
                }
                _ => {
                    let fresh = changed_sender == Some(true) || (moved && !current.is_empty());
                    starts.reconcile(recent, before, latest, local, fresh);
                }
            }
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
            let mut settings = to_raw_value(&Object(latest)).ok()?;
            // The start identity takes no room from the settings: the limit counts the block without it.
            let mut size = compact_len(settings.get())?;
            if latest.contains_key("origin") || latest.contains_key("origin_start") {
                let mut bare = latest.clone();
                bare.remove("origin");
                bare.remove("origin_start");
                size = compact_len(to_raw_value(&Object(&bare)).ok()?.get())?;
            }
            if starts.entries.len() > 8 || size > 16_384 {
                if starts.entries.is_empty() {
                    return None;
                }
                starts.trim();
                continue;
            }
            // While the block is one folder's own, and that folder is the only one counted, the
            // block is the record. Otherwise it is the store's, and the table says who is counted.
            let own = sent.as_ref().is_some_and(|((origin, number), hash, block)| {
                let folder = Counted {
                    origin: origin.clone(),
                    start: *number,
                    history: hash.clone(),
                };
                folders == [folder] && equivalent(settings.get(), block)
            });
            if !own && (latest.remove("origin").is_some() | latest.remove("origin_start").is_some()) {
                settings = to_raw_value(&Object(latest)).ok()?;
            }
            tabled = !own;
            new.insert("numerical_settings".into(), settings);
        }
        if tabled && !folders.is_empty() {
            new.insert("origin_starts".into(), table(&folders)?);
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

    /// A run folder as the SDK keeps its numerical settings: its token, its start number and its
    /// groups, of which it shows the first and the newest `keep` earlier ones.
    struct Folder {
        origin: Option<String>,
        number: u64,
        groups: Vec<(&'static str, u8, u64)>,
        omitted: u64,
        keep: usize,
    }

    impl Folder {
        fn new(tag: u8, keep: usize) -> Self {
            Self {
                origin: Some(format!("{tag:032x}")),
                number: 0,
                groups: Vec::new(),
                omitted: 0,
                keep,
            }
        }

        fn start(&mut self, mode: &'static str, second: u8) -> String {
            self.number += 1;
            match self.groups.last_mut() {
                Some(last) if last.0 == mode => last.2 += 1,
                _ => self.groups.push((mode, second, 1)),
            }
            while self.groups.len() > self.keep + 1 {
                self.groups.remove(usize::from(self.groups.len() > 2));
                self.omitted += 1;
            }
            self.document("probe")
        }

        fn document(&self, name: &str) -> String {
            let group = |&(mode, second, starts): &(&str, u8, u64)| {
                json!({"read_at_utc":format!("2026-01-01T00:00:{second:02}Z"), "starts":starts,
                    "settings":{"mode":{"value":mode}}})
            };
            let (current, earlier) = self.groups.split_last().unwrap();
            let mut block = group(current);
            if !earlier.is_empty() {
                block["earlier_starts"] = earlier.iter().map(group).collect();
            }
            if self.omitted != 0 {
                block["earlier_starts_left_out"] = json!(self.omitted);
            }
            if let Some(origin) = &self.origin {
                block["origin"] = json!(origin);
                block["origin_start"] = json!(self.number);
            }
            json!({"run_id":"run-a","name":name,"numerical_settings":block}).to_string()
        }
    }

    /// The document as a build without the start identity writes it.
    fn unidentified(document: &str) -> String {
        let mut value: Value = serde_json::from_str(document).unwrap();
        let block = value["numerical_settings"].as_object_mut().unwrap();
        block.remove("origin");
        block.remove("origin_start");
        value.to_string()
    }

    /// Each group shown as its settings, the second of its reading and its starts, then the count left out.
    fn shown(text: &str) -> (Vec<(String, u64, u64)>, u64) {
        let value: Value = serde_json::from_str(text).unwrap();
        let block = &value["numerical_settings"];
        let mut groups = block["earlier_starts"].as_array().cloned().unwrap_or_default();
        groups.push(block.clone());
        let groups = groups.iter().map(|group| {
            (
                group["settings"]["mode"]["value"].as_str().unwrap().to_owned(),
                group["read_at_utc"].as_str().unwrap()[17..19].parse().unwrap(),
                group["starts"].as_u64().unwrap(),
            )
        });
        (groups.collect(), block["earlier_starts_left_out"].as_u64().unwrap_or(0))
    }

    /// One delivery to the store. For an identified folder the result does not depend on the
    /// sender, on what the server remembers of the last one or on a restart, and the same
    /// document again changes no byte.
    fn deliver(store: &mut Option<String>, document: &str) -> String {
        let Some(held) = store.clone() else {
            *store = Some(super::without_table(document).unwrap_or_else(|| document.to_owned()));
            return store.clone().unwrap();
        };
        let cached = super::LocalGroup::read(&held);
        let merged = merge("run-a", held.as_bytes(), document, Some(true), cached).unwrap();
        for (changed, local) in [
            (Some(true), None),
            (Some(false), cached),
            (Some(false), None),
            (None, None),
        ] {
            let other = merge("run-a", held.as_bytes(), document, changed, local).unwrap();
            assert_eq!(other, merged, "{changed:?}");
            let again = merge("run-a", merged.as_bytes(), document, changed, local).unwrap();
            assert_eq!(again, merged, "again {changed:?}");
        }
        assert_eq!(
            merge("run-a", merged.as_bytes(), document, Some(true), cached).unwrap(),
            merged
        );
        *store = Some(merged.clone());
        merged
    }

    fn group(mode: &str, second: u64, starts: u64) -> (String, u64, u64) {
        (mode.to_owned(), second, starts)
    }

    #[test]
    fn an_identified_folder_s_starts_are_counted_once_whoever_delivers_them() {
        let mut folder = Folder::new(1, 8);
        let mut store = None;
        let first = folder.start("X", 1);
        assert_eq!(deliver(&mut store, &first), first);
        // Two starts never reach the server. The next delivery brings them with its own.
        folder.start("X", 2);
        folder.start("Y", 3);
        let fourth = folder.start("Y", 4);
        let stored = deliver(&mut store, &fourth);
        assert_eq!(shown(&stored), (vec![group("X", 1, 2), group("Y", 3, 2)], 0));
        // The store of one folder is that folder's own document: the block is the record.
        assert_eq!(stored, fourth);
        // The document of an older start changes no byte, from a new live sender or from a file.
        let renamed = first.replace("probe", "older");
        for late in [&first, &renamed] {
            for changed in [Some(true), Some(false), None] {
                assert_eq!(merge("run-a", stored.as_bytes(), late, changed, None).unwrap(), stored);
            }
        }
        // The same start again under another name: the name is stored and nothing is counted.
        let renamed = folder.document("renamed");
        assert_eq!(deliver(&mut store, &renamed), renamed);
        // A start with settings the store shows earlier opens a group of its own.
        let fifth = folder.start("X", 5);
        let stored = deliver(&mut store, &fifth);
        assert_eq!(
            shown(&stored),
            (vec![group("X", 1, 2), group("Y", 3, 2), group("X", 5, 1)], 0)
        );
        assert_eq!(stored, fifth);
    }

    #[test]
    fn two_identified_folders_show_exactly_the_starts_they_delivered() {
        // Each start: its folder, its settings and whether it is delivered.
        let history = [
            (1, "Y", true),
            (1, "X", true),
            (0, "Y", false),
            (1, "X", true),
            (0, "X", true),
            (0, "X", false),
            (1, "X", true),
            (0, "Z", true),
        ];
        let mut folders = [Folder::new(1, 8), Folder::new(2, 8)];
        let mut store = None;
        let mut seen = Vec::new();
        for (second, (folder, mode, delivered)) in (1..).zip(history) {
            let document = folders[folder].start(mode, second);
            if delivered {
                seen.push(shown(&deliver(&mut store, &document)));
            }
        }
        let (y, x) = (group("Y", 1, 1), group("X", 2, 2));
        assert_eq!(
            seen,
            [
                (vec![y.clone()], 0),
                (vec![y.clone(), group("X", 2, 1)], 0),
                (vec![y.clone(), x.clone()], 0),
                (vec![y.clone(), x.clone(), group("Y", 3, 1), group("X", 5, 1)], 0),
                (vec![y.clone(), x.clone(), group("Y", 3, 1), group("X", 5, 2)], 0),
                (vec![y, x, group("Y", 3, 1), group("X", 5, 3), group("Z", 8, 1)], 0),
            ]
        );
        // Two folders are counted: the block is the store's own and the table names both.
        let stored: Value = serde_json::from_str(store.as_deref().unwrap()).unwrap();
        let block = stored["numerical_settings"].as_object().unwrap();
        assert!(!block.contains_key("origin") && !block.contains_key("origin_start"));
        let rows = stored["origin_starts"].as_array().unwrap();
        let named: Vec<_> = rows.iter().map(|row| (&row["origin"], &row["origin_start"])).collect();
        assert_eq!(
            named,
            [
                (&json!(format!("{:032x}", 2)), &json!(4)),
                (&json!(format!("{:032x}", 1)), &json!(4))
            ]
        );
        for row in rows {
            assert!(row.as_object().unwrap().len() == 3 && super::lower_hex(row["history"].as_str().unwrap(), 16));
        }
    }

    #[test]
    fn a_delivery_without_a_usable_identity_is_merged_by_settings_and_loses_no_record() {
        let senders = [(Some(true), None), (Some(false), None), (None, None)];
        // Sixteen folders are counted. The next one is merged as one without an identity, and not recorded.
        let mut store = None;
        for tag in 1..=16 {
            deliver(&mut store, &Folder::new(tag, 8).start("X", tag));
        }
        let held = store.clone().unwrap();
        assert_eq!(shown(&held), (vec![group("X", 1, 16)], 0));
        let late = Folder::new(17, 8).start("X", 17);
        for (changed, local) in senders {
            let merged = merge("run-a", held.as_bytes(), &late, changed, local).unwrap();
            assert_eq!(
                merged,
                merge("run-a", held.as_bytes(), &unidentified(&late), changed, local).unwrap()
            );
            let (before, after): (Value, Value) = (
                serde_json::from_str(&held).unwrap(),
                serde_json::from_str(&merged).unwrap(),
            );
            assert_eq!(before["origin_starts"], after["origin_starts"]);
            assert_eq!(after["origin_starts"].as_array().unwrap().len(), 16);
        }

        // Another history under a number already counted is merged as before, and the record stays.
        let mut folder = Folder::new(1, 8);
        let mut store = None;
        folder.start("X", 1);
        let second = folder.start("Y", 2);
        deliver(&mut store, &second);
        folder.groups.last_mut().unwrap().0 = "Z";
        let other = folder.document("probe");
        let held = store.clone().unwrap();
        let record = |text: &str| serde_json::from_str::<Value>(text).unwrap()["origin_starts"].clone();
        let hash = |text: &str| {
            let fields: super::Fields = serde_json::from_str(text).unwrap();
            super::history(fields["numerical_settings"].get()).unwrap()
        };
        let kept = json!([{"origin": format!("{:032x}", 1), "origin_start": 2, "history": hash(&second)}]);
        for (changed, local) in senders {
            let merged = merge("run-a", held.as_bytes(), &other, changed, local).unwrap();
            assert_eq!(
                merged,
                merge("run-a", held.as_bytes(), &unidentified(&other), changed, local).unwrap()
            );
            assert_eq!(record(&merged), kept);
            assert!(shown(&merged).0.contains(&group("Z", 2, 1)));
        }

        // A pair that is not well formed is no identity: merged as before and never recorded.
        let fresh = Folder::new(9, 8).start("X", 3);
        for (origin, number) in [
            (json!("0123456789ABCDEF0123456789ABCDEF"), json!(1)),
            (json!("0123456789abcdef"), json!(1)),
            (json!(format!("{:032x}", 9)), json!(0)),
            (json!(format!("{:032x}", 9)), json!("1")),
            (json!(format!("{:032x}", 9)), json!(1.5)),
            (json!(7), json!(1)),
        ] {
            let mut value: Value = serde_json::from_str(&fresh).unwrap();
            value["numerical_settings"]["origin"] = origin;
            value["numerical_settings"]["origin_start"] = number;
            let malformed = value.to_string();
            for (changed, local) in senders {
                let merged = merge("run-a", held.as_bytes(), &malformed, changed, local).unwrap();
                assert_eq!(
                    merged,
                    merge("run-a", held.as_bytes(), &unidentified(&malformed), changed, local).unwrap()
                );
                assert_eq!(record(&merged), kept, "{malformed}");
            }
        }

        // A document without an identity, merged into a store that is one folder's own document,
        // moves that folder's record into the table. The folder's next start is one start.
        let plain = unidentified(&Folder::new(5, 8).start("Y", 3));
        let moved = merge("run-a", held.as_bytes(), &plain, Some(true), None).unwrap();
        assert_eq!(record(&moved), kept);
        assert_eq!(shown(&moved), (vec![group("X", 1, 1), group("Y", 2, 2)], 0));
        let mut store = Some(moved);
        folder.groups.last_mut().unwrap().0 = "Y";
        let third = folder.start("Y", 4);
        assert_eq!(
            shown(&deliver(&mut store, &third)),
            (vec![group("X", 1, 1), group("Y", 2, 3)], 0)
        );
        // An update of other facts alone, with no setup in it, keeps the record too.
        let update = r#"{"run_id":"run-a","name":"later"}"#;
        let updated = merge("run-a", held.as_bytes(), update, None, None).unwrap();
        assert_eq!(record(&updated), kept);
        assert_eq!(serde_json::from_str::<Value>(&updated).unwrap()["name"], "later");
        // The counted document again brings the setup back and counts nothing.
        let back = merge("run-a", updated.as_bytes(), &second, Some(true), None).unwrap();
        assert_eq!(record(&back), kept);
        assert_eq!(shown(&back), (vec![group("X", 1, 1), group("Y", 2, 1)], 0));

        // A table that arrives is not the server's: it is removed, at first publication as well.
        let mut forged: Value = serde_json::from_str(&third).unwrap();
        forged["origin_starts"] =
            json!([{"origin": format!("{:032x}", 1), "origin_start": 99, "history": "0123456789abcdef"}]);
        let forged = forged.to_string();
        assert_eq!(super::without_table(&third), None);
        let first: Value = serde_json::from_str(&super::without_table(&forged).unwrap()).unwrap();
        assert_eq!(first, serde_json::from_str::<Value>(&third).unwrap());
        let stored = store.clone().unwrap();
        assert_eq!(
            merge("run-a", stored.as_bytes(), &forged, Some(true), None).unwrap(),
            stored
        );
        let mut alone = Folder::new(6, 8);
        let one = alone.start("X", 1);
        let mut two: Value = serde_json::from_str(&alone.start("X", 2)).unwrap();
        let plain = two.to_string();
        two["origin_starts"] =
            json!([{"origin": format!("{:032x}", 6), "origin_start": 1, "history": "0123456789abcdef"}]);
        let merged = merge("run-a", one.as_bytes(), &two.to_string(), None, None).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&merged).unwrap(),
            serde_json::from_str::<Value>(&plain).unwrap()
        );
        // A stored table that is not well formed is read as absent, and replaced when a folder is counted.
        let mut broken: Value = serde_json::from_str(&stored).unwrap();
        broken["origin_starts"] = json!([{"origin": "short", "origin_start": 3, "history": "0123456789abcdef"}]);
        let mended = merge("run-a", broken.to_string().as_bytes(), &third, Some(true), None).unwrap();
        assert_eq!(
            record(&mended),
            json!([{"origin": format!("{:032x}", 1), "origin_start": 3, "history": hash(&third)}])
        );
    }

    #[test]
    fn a_document_whose_number_does_not_cover_its_history_is_merged_by_its_settings() {
        let document = |origin: Option<u8>, number, groups: &[(&'static str, u8, u64)], omitted| {
            let folder = Folder {
                origin: origin.map(|tag| format!("{tag:032x}")),
                number,
                groups: groups.to_vec(),
                omitted,
                keep: 8,
            };
            folder.document("probe")
        };
        let groups = |list: &[(&str, u8, u64)]| -> Vec<_> {
            list.iter()
                .map(|&(mode, second, starts)| group(mode, second.into(), starts))
                .collect()
        };
        // A folder showed two starts before it had a token, then recorded ten more under one and
        // delivered none. Its number is ten where its document shows ten starts and says that two
        // groups were left out: no start of the group the store shows is new.
        let store = document(None, 0, &[("X", 1, 2)], 0);
        let mut later = vec![("X", 1, 2)];
        later.extend((5..=12).map(|second| (if second % 2 == 1 { "Y" } else { "Z" }, second, 1)));
        let sent = document(Some(1), 10, &later, 2);
        let merged = merge("run-a", store.as_bytes(), &sent, Some(true), None).unwrap();
        assert_eq!(shown(&merged), (groups(&later), 2));
        // It is merged as the same document without an identity, and no start of the token is recorded.
        let plain = merge("run-a", store.as_bytes(), &unidentified(&sent), Some(true), None).unwrap();
        assert_eq!(merged, plain);
        assert!(!merged.contains("origin"));
        assert_eq!(
            merge("run-a", merged.as_bytes(), &sent, Some(false), None).unwrap(),
            merged
        );

        // A folder that keeps one earlier group showed X and Y before its token. Its first start
        // under the token shows two starts and one group left out at number 1.
        let store = document(None, 0, &[("X", 1, 1), ("Y", 2, 1)], 0);
        let third = document(Some(1), 1, &[("X", 1, 1), ("Z", 3, 1)], 1);
        let merged = merge("run-a", store.as_bytes(), &third, Some(true), None).unwrap();
        assert_eq!(shown(&merged), (groups(&[("X", 1, 1), ("Y", 2, 1), ("Z", 3, 1)]), 0));
        // Its third, after one never delivered: one group is left out, and X is shown once.
        let fifth = document(Some(1), 3, &[("X", 1, 1), ("V", 5, 1)], 3);
        let after = merge("run-a", merged.as_bytes(), &fifth, Some(true), None).unwrap();
        assert_eq!(
            shown(&after),
            (groups(&[("X", 1, 1), ("Y", 2, 1), ("Z", 3, 1), ("V", 5, 1)]), 1)
        );
        assert!(!after.contains("origin"));
        // Its second alone, the first never delivered.
        let fourth = document(Some(1), 2, &[("X", 1, 1), ("W", 4, 1)], 2);
        let merged = merge("run-a", store.as_bytes(), &fourth, Some(true), None).unwrap();
        assert_eq!(shown(&merged), (groups(&[("X", 1, 1), ("Y", 2, 1), ("W", 4, 1)]), 1));

        // Beside a folder the store has counted, that folder's record stays as it is.
        let mut counted = Some(Folder::new(4, 8).start("Q", 0));
        deliver(&mut counted, &Folder::new(5, 8).start("R", 1));
        let held = counted.unwrap();
        let table = |text: &str| serde_json::from_str::<Value>(text).unwrap()["origin_starts"].clone();
        let merged = merge("run-a", held.as_bytes(), &third, Some(true), None).unwrap();
        assert_eq!(table(&merged), table(&held));
        assert_eq!(table(&merged).as_array().map(Vec::len), Some(2));
    }

    #[test]
    fn the_manifest_of_a_start_the_store_has_counted_is_a_repeat() {
        let mut one = Folder::new(1, 8);
        let first = one.start("Y", 1);
        let second = one.start("Y", 2);
        let third = one.start("Z", 3);
        // The store holds the folder's second start, alone and then beside another folder's.
        let mut own = Some(first.clone());
        deliver(&mut own, &second);
        let own = own.unwrap();
        let other = unidentified(&Folder::new(2, 8).start("X", 4));
        let shared = merge("run-a", own.as_bytes(), &other, Some(true), None).unwrap();
        assert_eq!(shown(&shared), (vec![group("Y", 1, 2), group("X", 4, 1)], 0));
        for store in [own, shared] {
            let held = store.as_bytes();
            assert!(super::repeats(held, &first), "an older start");
            assert!(super::repeats(held, &second), "the start counted last");
            assert!(!super::repeats(held, &third), "a newer start");
            // The same number with another history is not the start the store counted.
            let mut other = Folder::new(1, 8);
            other.start("Q", 1);
            assert!(!super::repeats(held, &other.start("Q", 2)));
            // Nor is a manifest without the identity, one of a folder never counted, or one whose
            // number does not cover its history.
            assert!(!super::repeats(held, &unidentified(&second)));
            assert!(!super::repeats(held, &Folder::new(3, 8).start("Y", 1)));
            let mut short = Folder::new(1, 8);
            short.start("Y", 1);
            short.start("Y", 2);
            short.number = 0;
            assert!(!super::repeats(held, &short.start("Y", 3)));
            assert!(!super::repeats(held, "not a manifest") && !super::repeats(b"not a manifest", &second));
        }
    }

    #[test]
    fn a_table_of_counted_starts_that_arrives_under_an_escaped_name_is_not_stored() {
        let mut folder = Folder::new(1, 8);
        let first = folder.start("X", 1);
        // The member's name spelled with an escape is the same member, with a number never counted.
        let table = format!(
            "\"origin\\u005fstarts\":[{{\"history\":\"0000000000000000\",\"origin\":\"{:032x}\",\"origin_start\":9}}],",
            1
        );
        let forged = first.replacen("\"run_id\"", &format!("{table}\"run_id\""), 1);
        assert!(!forged.contains("origin_starts") && forged.contains("u005f"));
        let stored = super::without_table(&forged).expect("the table is taken out of a first publication");
        let value: Value = serde_json::from_str(&stored).unwrap();
        assert_eq!(value, serde_json::from_str::<Value>(&first).unwrap());
        // A later start of that folder is counted.
        let mut store = Some(stored);
        let second = folder.start("Y", 2);
        assert_eq!(
            shown(&deliver(&mut store, &second)),
            (vec![group("X", 1, 1), group("Y", 2, 1)], 0)
        );
        // A manifest without the member is stored as it arrived.
        assert!(super::without_table(&first).is_none());
    }

    #[test]
    fn the_start_identity_takes_no_room_from_the_settings_block() {
        let document = |pad: usize, identified: bool| {
            let mut block = json!({"read_at_utc":"2026-01-01T00:00:02Z", "starts":1,
                "settings":{"mode":{"value":"B"}, "pad":{"value":"p".repeat(pad)}},
                "earlier_starts":[{"read_at_utc":"2026-01-01T00:00:01Z", "starts":1, "settings":{"mode":{"value":"A"}}}]});
            if identified {
                block["origin"] = json!(format!("{:032x}", 1));
                block["origin_start"] = json!(2);
            }
            json!({"run_id":"run-a","name":"probe","numerical_settings":block}).to_string()
        };
        let size = |pad| {
            let value: Value = serde_json::from_str(&document(pad, false)).unwrap();
            super::compact_len(&value["numerical_settings"].to_string()).unwrap()
        };
        // Two groups that fill the block's limit to the byte, counted without the pair.
        let pad = 16_384 - size(0);
        assert_eq!(size(pad), 16_384);
        let first = Folder::new(1, 8).start("A", 1);
        for (extra, expected) in [
            (0, (vec![group("A", 1, 1), group("B", 2, 1)], 0)),
            (1, (vec![group("B", 2, 1)], 1)),
        ] {
            for identified in [true, false] {
                let held = if identified {
                    first.clone()
                } else {
                    unidentified(&first)
                };
                let sent = document(pad + extra, identified);
                let merged = merge("run-a", held.as_bytes(), &sent, Some(true), None).unwrap();
                assert_eq!(shown(&merged), expected, "{extra} {identified}");
            }
        }
    }

    #[test]
    fn new_starts_a_document_neither_shows_nor_counts_add_a_group_left_out() {
        let replaced = |number: u64, left_out: Option<u64>| {
            let mut block = json!({"read_at":"init", "not_read":"settings exceeded the manifest size limit",
                "origin":format!("{:032x}", 1), "origin_start":number});
            if let Some(count) = left_out {
                block["earlier_starts_left_out"] = json!(count);
            }
            json!({"run_id":"run-a","name":"probe","numerical_settings":block}).to_string()
        };
        let block = |text: &str| serde_json::from_str::<Value>(text).unwrap()["numerical_settings"].clone();
        // The store holds five starts of the folder, beside another folder's.
        let mut folder = Folder::new(1, 8);
        let mut store = Some(Folder::new(2, 8).start("Q", 0));
        for (mode, second) in [("A", 1), ("A", 2), ("B", 3), ("B", 4), ("B", 5)] {
            let document = folder.start(mode, second);
            deliver(&mut store, &document);
        }
        let held = store.clone().unwrap();
        assert_eq!(
            shown(&held),
            (vec![group("Q", 0, 1), group("A", 1, 2), group("B", 3, 3)], 0)
        );
        // Its document at number 7 shows one start. The sixth is in no group it shows: one group
        // left out, whether the folder counts groups of its own or none. Nothing shown changes.
        let before = block(&held);
        let mut groups = before["earlier_starts"].as_array().unwrap().clone();
        groups.push(
            json!({"read_at_utc":before["read_at_utc"], "settings":before["settings"], "starts":before["starts"]}),
        );
        for count in [None, Some(4)] {
            let mut store = Some(held.clone());
            let after = block(&deliver(&mut store, &replaced(7, count)));
            assert_eq!(after["earlier_starts_left_out"], json!(1), "{count:?}");
            assert_eq!(after["earlier_starts"], json!(groups), "{count:?}");
            assert_eq!(after["not_read"], json!("settings exceeded the manifest size limit"));
        }
        // None of the folder's starts counted yet: its own count when it has one, else one group.
        for (count, added) in [(None, 1), (Some(4), 4)] {
            let mut store = Some(Folder::new(2, 8).start("Q", 0));
            let after = block(&deliver(&mut store, &replaced(7, count)));
            assert_eq!(after["earlier_starts_left_out"], json!(added), "{count:?}");
            assert_eq!(after["earlier_starts"].as_array().map(Vec::len), Some(1));
        }
    }

    #[test]
    fn new_starts_in_groups_a_folder_left_out_add_to_the_count_of_groups_left_out() {
        // A folder that shows its first and its current group alone records four starts.
        let history = [("X", 2), ("Y", 3), ("Z", 4), ("X", 5)];
        // None of them reached the server: both groups it left out are new.
        let mut folder = Folder::new(2, 1);
        let mut store = Some(Folder::new(1, 8).start("Z", 1));
        let mut last = String::new();
        for (mode, second) in history {
            last = folder.start(mode, second);
        }
        assert_eq!(shown(&last), (vec![group("X", 2, 1), group("X", 5, 1)], 2));
        assert_eq!(
            shown(&deliver(&mut store, &last)),
            (vec![group("Z", 1, 1), group("X", 2, 1), group("X", 5, 1)], 2)
        );
        // Two of them reached the server: of the two groups left out, one start is new.
        let mut folder = Folder::new(2, 1);
        let mut store = Some(Folder::new(1, 8).start("Z", 1));
        for (index, (mode, second)) in history.into_iter().enumerate() {
            last = folder.start(mode, second);
            if index < 2 {
                deliver(&mut store, &last);
            }
        }
        assert_eq!(
            shown(store.as_deref().unwrap()),
            (vec![group("Z", 1, 1), group("X", 2, 1), group("Y", 3, 1)], 0)
        );
        assert_eq!(
            shown(&deliver(&mut store, &last)),
            (
                vec![group("Z", 1, 1), group("X", 2, 1), group("Y", 3, 1), group("X", 5, 1)],
                1
            )
        );
    }

    #[test]
    fn starts_left_out_by_a_folder_or_by_the_store_are_never_shown_twice() {
        use std::collections::BTreeMap;
        let mut seed = 7_u64;
        let mut next = |below: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % below
        };
        let modes = ["X", "Y", "Z"];
        let mut exact = 0;
        for round in 0..150 {
            let keep = [1, 2, 8][next(3) as usize];
            let mut folders = [Folder::new(1, keep), Folder::new(2, keep)];
            let mut store = None;
            let mut happened: BTreeMap<&str, u64> = BTreeMap::new();
            let mut pending: [BTreeMap<&str, u64>; 2] = Default::default();
            let mut told: BTreeMap<&str, u64> = BTreeMap::new();
            for second in 1..=4 + next(14) as u8 {
                let (at, mode) = (next(2) as usize, modes[next(3) as usize]);
                let document = folders[at].start(mode, second);
                *happened.entry(mode).or_default() += 1;
                *pending[at].entry(mode).or_default() += 1;
                if next(3) == 0 {
                    continue;
                }
                for (mode, starts) in std::mem::take(&mut pending[at]) {
                    *told.entry(mode).or_default() += starts;
                }
                let (groups, left_out) = shown(&deliver(&mut store, &document));
                let mut seen: BTreeMap<&str, u64> = BTreeMap::new();
                for (mode, _, starts) in &groups {
                    *seen.entry(modes.iter().find(|m| *m == mode).unwrap()).or_default() += starts;
                }
                for (mode, starts) in &seen {
                    assert!(
                        starts <= &told[mode],
                        "round {round} second {second}: {mode} {groups:?}"
                    );
                }
                let all = seen.values().sum::<u64>() + left_out;
                assert!(
                    all <= told.values().sum(),
                    "round {round} second {second}: {groups:?} {left_out}"
                );
                assert!(groups.len() <= 9);
                // With nothing left out anywhere, the store shows every start it was told of.
                if left_out == 0 && folders.iter().all(|folder| folder.omitted == 0) {
                    assert_eq!(seen, told, "round {round} second {second}: {groups:?}");
                    exact += 1;
                }
            }
        }
        assert!(exact > 150, "{exact}");
    }

    #[test]
    fn a_count_before_the_only_start_the_store_shows_is_the_count_after_it_at_the_sender() {
        let folder = |groups: &[(&'static str, u8, u64)], omitted| {
            let folder = Folder {
                origin: None,
                number: 0,
                groups: groups.to_vec(),
                omitted,
                keep: 8,
            };
            folder.document("probe")
        };
        // A folder that cannot keep its first group beside its second shows the second alone
        // behind a count. A start later the second is its only earlier group, beside that count.
        let mut store = folder(&[("Y", 2, 1)], 1);
        for document in [
            folder(&[("Y", 2, 1), ("Z", 3, 1)], 1),
            folder(&[("Y", 2, 1), ("Z", 3, 1), ("W", 4, 1)], 1),
            folder(&[("Y", 2, 1), ("Z", 3, 1), ("W", 4, 2)], 1),
        ] {
            let cached = super::LocalGroup::read(&store);
            for (changed, local) in [
                (Some(true), cached),
                (Some(true), None),
                (Some(false), cached),
                (Some(false), None),
                (None, None),
            ] {
                // The store is the folder's own history, and the same document again changes nothing.
                let merged = merge("run-a", store.as_bytes(), &document, changed, local).unwrap();
                assert_eq!(merged, document, "{changed:?}");
                let own = super::LocalGroup::read(&document);
                for (changed, local) in [(Some(false), own), (Some(false), None), (None, None)] {
                    let again = merge("run-a", merged.as_bytes(), &document, changed, local).unwrap();
                    assert_eq!(again, merged, "again {changed:?}");
                }
            }
            store = document;
        }
        // The sender's list may be longer: a start in between was never delivered.
        let held = folder(&[("Y", 2, 1)], 1);
        let longer = folder(&[("Y", 2, 1), ("Z", 3, 1), ("V", 4, 1), ("W", 5, 2)], 1);
        for (changed, local) in [(Some(true), None), (Some(false), None), (None, None)] {
            assert_eq!(
                merge("run-a", held.as_bytes(), &longer, changed, local).unwrap(),
                longer
            );
        }
        // A sender that left out more than the store counts adds the difference.
        let held = folder(&[("Y", 2, 1)], 1);
        let more = folder(&[("Y", 2, 1), ("Z", 3, 1)], 3);
        let merged = merge("run-a", held.as_bytes(), &more, Some(true), None).unwrap();
        assert_eq!(shown(&merged), (vec![group("Y", 2, 1), group("Z", 3, 1)], 3));
        // A store that shows a list of its own keeps its count where the list says, and the
        // sender's count after the shared start is another one.
        let held = folder(&[("P", 1, 1), ("Y", 2, 1)], 1);
        let next = folder(&[("Y", 2, 1), ("Z", 3, 1)], 1);
        let merged = merge("run-a", held.as_bytes(), &next, Some(true), None).unwrap();
        assert_eq!(
            shown(&merged),
            (vec![group("P", 1, 1), group("Y", 2, 1), group("Z", 3, 1)], 2)
        );
    }

    #[test]
    fn a_reading_whose_publication_joined_the_current_group_proves_its_start_there() {
        let folder = |groups: &[(&'static str, u8, u64)]| {
            let folder = Folder {
                origin: None,
                number: 0,
                groups: groups.to_vec(),
                omitted: 0,
                keep: 8,
            };
            folder.document("probe")
        };
        // One folder opened the current group and another folder's start joined it. The first
        // folder's next document shows two starts of its own there: three in all.
        let before = folder(&[("Y", 1, 1), ("X", 2, 2), ("Y", 3, 1), ("X", 5, 1)]);
        let held = folder(&[("Y", 1, 1), ("X", 2, 2), ("Y", 3, 1), ("X", 5, 2)]);
        let last = super::LocalGroup::read(&folder(&[("Y", 1, 1), ("X", 2, 3)])).unwrap();
        let incoming = folder(&[("Y", 3, 1), ("X", 5, 2), ("Z", 8, 1)]);
        let (y, x) = (group("Y", 1, 1), group("X", 2, 2));
        let merged = merge("run-a", held.as_bytes(), &incoming, Some(true), Some(last.joined())).unwrap();
        assert_eq!(
            shown(&merged),
            (
                vec![
                    y.clone(),
                    x.clone(),
                    group("Y", 3, 1),
                    group("X", 5, 3),
                    group("Z", 8, 1)
                ],
                0
            )
        );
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
        // The same reading from a publication that left the current group as it was says nothing of it.
        let merged = merge("run-a", held.as_bytes(), &incoming, Some(true), Some(last)).unwrap();
        assert_eq!(
            shown(&merged),
            (vec![y, x, group("Y", 3, 1), group("X", 5, 2), group("Z", 8, 1)], 0)
        );
        // A publication joined the current group when that group is not what it was.
        assert!(super::same_current(held.as_bytes(), &held));
        assert!(!super::same_current(before.as_bytes(), &held));
        assert!(!super::same_current(held.as_bytes(), &incoming));
        assert!(!super::same_current(b"{}", &held) && super::same_current(b"{}", "{}"));
    }

    #[test]
    fn a_later_document_of_the_one_folder_the_store_holds_replaces_its_history() {
        let folder = |number, groups: &[(&'static str, u8, u64)], omitted| {
            let folder = Folder {
                origin: Some(format!("{:032x}", 1)),
                number,
                groups: groups.to_vec(),
                omitted,
                keep: 8,
            };
            folder.document("probe")
        };
        // The folder could not keep A beside Y. It shows Y alone behind a count, then as its only
        // earlier group beside that count.
        let first = folder(1, &[("A", 1, 1)], 0);
        let second = folder(2, &[("Y", 2, 1)], 1);
        let third = folder(3, &[("Y", 2, 1), ("Z", 3, 1)], 1);
        // With every start delivered, and with the second one never delivered, the store is the
        // folder's own document: the start in its earlier group is shown, not counted as left out.
        let fifth = folder(5, &[("Y", 2, 1), ("Z", 3, 1), ("W", 4, 2)], 1);
        for path in [
            vec![&first, &second, &third],
            vec![&first, &third],
            vec![&first, &fifth],
        ] {
            let mut store = None;
            for document in path {
                assert_eq!(deliver(&mut store, document), *document);
            }
        }
        // A block the folder replaced as too large shows no group and no count. It does not replace
        // what the store shows of that folder.
        let mut replaced: Value = serde_json::from_str(&third).unwrap();
        replaced["numerical_settings"] = json!({"read_at":"init", "origin":format!("{:032x}", 1), "origin_start":3,
            "not_read":"settings exceeded the manifest size limit"});
        let merged = merge("run-a", first.as_bytes(), &replaced.to_string(), Some(true), None).unwrap();
        let merged: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(
            merged["numerical_settings"]["earlier_starts"][0]["settings"]["mode"]["value"],
            json!("A"),
            "{merged}"
        );
        // So it is when the replaced block still carries the folder's count of groups left out.
        replaced["numerical_settings"]["earlier_starts_left_out"] = json!(1);
        let merged = merge("run-a", first.as_bytes(), &replaced.to_string(), Some(true), None).unwrap();
        let merged: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(
            merged["numerical_settings"]["earlier_starts"][0]["settings"]["mode"]["value"],
            json!("A"),
            "{merged}"
        );
        assert_eq!(merged["numerical_settings"]["earlier_starts_left_out"], json!(1));
        // Beside another folder's start the store's history is not that folder's own. The document
        // does not say whether the group it left out came before its earlier group or after it,
        // so of that group only the starts new in either order are shown, and one group is counted.
        let mut store = Some(Folder::new(2, 8).start("Q", 0));
        deliver(&mut store, &first);
        assert_eq!(
            shown(&deliver(&mut store, &third)),
            (vec![group("Q", 0, 1), group("A", 1, 1), group("Z", 3, 1)], 1)
        );
        // So it is when another folder's start, or a delivery without an identity, came in between:
        // the stored block is the store's from then on, and the later document does not replace it.
        let other = Folder::new(2, 8).start("Q", 2);
        for identified in [true, false] {
            let mut store = None;
            let own = deliver(&mut store, &first);
            let between = match identified {
                true => deliver(&mut store, &other),
                false => merge("run-a", own.as_bytes(), &unidentified(&other), Some(true), None).unwrap(),
            };
            store = Some(between);
            assert_eq!(
                shown(&deliver(&mut store, &third)),
                (vec![group("A", 1, 1), group("Q", 2, 1), group("Z", 3, 1)], 1),
                "{identified}"
            );
        }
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
