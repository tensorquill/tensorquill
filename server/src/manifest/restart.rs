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

pub(crate) fn order(value: &mut Json) {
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
    Some((known, fingerprint(raw.get())?, raw.get().to_owned()))
}

/// A manifest whose numerical settings carry a well-formed pair with a number below the block's own
/// account: the folder, that account and the hash of the block. Such a number cannot say which of
/// the block's starts are new, and a later number of the token that covers its block will count
/// them, so no start is counted from this manifest.
fn short(document: &Fields) -> Option<Counted> {
    let raw = document.get("numerical_settings")?;
    let block: Fields = serde_json::from_str(raw.get()).ok()?;
    let (origin, number) = identity(&block)?;
    let start = accounted(&block);
    (number < start).then_some(())?;
    Some(Counted {
        origin,
        start,
        history: fingerprint(raw.get())?,
    })
}

/// A short hash of a manifest block as JSON facts, whatever its spelling.
pub(crate) fn fingerprint(block: &str) -> Option<String> {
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
            history: fingerprint(raw.get())?,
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

/// The key under which a stored manifest keeps the newest reading time the server has counted from
/// a manifest without a usable start identity. Only the server writes it.
const READING_KEY: &str = "unidentified_read_at_utc";

/// The time a reading names and its text, when the text holds at most 40 bytes and reads as a time.
fn reading(raw: &RawValue) -> Option<(DateTime<FixedOffset>, Box<RawValue>)> {
    let text = serde_json::from_str::<String>(raw.get())
        .ok()
        .filter(|text| text.len() <= 40)?;
    Some((instant(raw)?, to_raw_value(&text).ok()?))
}

/// A run's first manifest as the store keeps it: as it arrived, without the two members only the
/// server writes (`origin_starts` and the newest reading counted), found by their decoded names
/// however the text spells them. Settings without a usable start identity lose what they carry of
/// the pair, so they are no folder's record, and their reading time is kept as the newest one
/// counted. Where the pair is well formed and its number is below the block's own account, no
/// reading is counted: the folder is recorded as counted up to that account, so a later number of
/// its token adds only what lies above the starts this block shows. None when nothing is to change.
fn first(text: &str) -> Option<String> {
    let mut fields: Fields = serde_json::from_str(text).ok()?;
    let mut changed = fields.remove("origin_starts").is_some() | fields.remove(READING_KEY).is_some();
    if identified(&fields).is_none() {
        let below = short(&fields);
        if let Some(mut settings) = block(&fields) {
            if settings.remove("origin").is_some() | settings.remove("origin_start").is_some() {
                fields.insert("numerical_settings".into(), to_raw_value(&Object(&settings)).ok()?);
                changed = true;
            }
            if let Some(folder) = below {
                fields.insert("origin_starts".into(), table(&[folder])?);
            } else if let Some((_, read)) = settings.get("read_at_utc").and_then(|raw| reading(raw)) {
                fields.insert(READING_KEY.into(), read);
                changed = true;
            }
        }
    }
    changed.then(|| serde_json::to_string(&Object(&fields)).ok()).flatten()
}

/// The text under which a run's first manifest is stored: `text` itself, or with what `first`
/// changes. None when that text would pass the limits every stored manifest is held to, which
/// what the server adds can bring about: such a manifest is not stored at all, since one stored
/// without the server's own members would be counted again when it arrives a second time.
pub(crate) fn first_stored(text: &str) -> Option<String> {
    let Some(own) = first(text) else {
        return Some(text.to_owned());
    };
    let compact = serde_json::from_str::<serde_json::Value>(&own).ok()?.to_string().len();
    (own.len() <= MANIFEST_MAX_BYTES * 4 && compact <= MANIFEST_MAX_BYTES && fits(&own)).then_some(own)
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

/// What a manifest adds to the starts the store shows.
#[derive(Clone, Copy, PartialEq)]
enum Delivery {
    /// Settings without a well-formed pair, or of a folder past the cap: the one start that wrote
    /// the manifest, when its settings were read later than every such reading counted.
    Later,
    /// The newest starts are new: how many, and the folder's number.
    Newer(u64, u64),
    /// A later document of the one folder whose own document the store holds, counted as `Newer`.
    /// When it says that it left groups out, it is that folder's own account of the same starts
    /// and the new ones, and replaces the stored history. One that left nothing out gives the
    /// same history counted as `Newer`, and a block the folder replaced as too large shows no
    /// group, so it replaces nothing.
    Own(u64, u64),
}

/// The stored manifest of a run, `previous`, with `incoming` merged into it. Starts are counted from
/// these two texts alone: which sender brought the manifest and what arrived before it are not read.
///
/// An identified folder's manifest says how many starts the folder has recorded. One whose number
/// is at or below what the store has counted of its token is a repeat or an older start's
/// document, and `previous` is returned as it is, whatever else the manifest says. A higher number
/// adds the newest starts of that folder's history.
///
/// A well-formed pair whose number is below the block's own account cannot say which of the
/// block's starts are new, and counts none: where the store holds settings, `previous` is returned
/// as it is, so a later number of that token that covers its block counts each start once. A store
/// without settings takes the block as it arrived and records the folder as counted up to that
/// account.
///
/// Settings without a well-formed pair, and those of a folder past the cap, are counted by the time
/// they were read, `read_at_utc`: the store keeps the newest such reading it has counted, and
/// settings read later than that add one start, the one that wrote the manifest. It joins the
/// store's current group when its settings are the same and otherwise becomes the current group.
/// Settings read at that time or earlier, or without a reading of at most 40 bytes that reads as a
/// time, return `previous` as it is. The earlier starts such a manifest lists are not read, so the
/// store can show fewer starts than happened and never shows more. While the store holds no
/// settings, a block is stored as it arrived.
///
/// A manifest without a settings block never changes the stored block, what it counts, the newest
/// reading counted or the table of counted folders, and the same manifest again changes no byte.
/// Its other facts are merged.
///
/// `named` says whether the delivery names the attempt that sent it. It is read in two places and
/// never for a count. A manifest with no settings, no `created_at` and no attempt facts from a
/// delivery that names no attempt replaces the stored facts other than the settings, where any
/// other manifest is merged with them as a start's. And settings that arrive at a store that holds
/// a manifest without any are marked `earlier_starts_not_recorded` when the delivery names its
/// attempt or the stored manifest has a `created_at`.
pub(crate) fn merge(run_id: &str, previous: &[u8], incoming: &str, named: bool) -> Option<String> {
    let previous = std::str::from_utf8(previous).ok()?;
    if previous == incoming {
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
    // Only the server writes the table of counted starts and the newest reading counted.
    let arrived = new.remove("origin_starts").is_some() | new.remove(READING_KEY).is_some();
    let (mut folders, mut tabled) = counted(&old);
    let mut newest = old.get(READING_KEY).and_then(|raw| reading(raw));
    let sent = identified(&new);
    let mut delivery = Delivery::Later;
    if let Some(((origin, number), hash, _)) = &sent {
        let room = folders.len() < ORIGINS_MAX;
        let own = !tabled && folders.len() == 1 && newest.is_none();
        match folders.iter_mut().find(|folder| folder.origin == *origin) {
            Some(folder) if *number <= folder.start => return Some(previous.to_owned()),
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
    let earlier = block(&old);
    let sent_settings = block(&new);
    let below = short(&new);
    if let Some(sender) = &below {
        // The store's starts stay as they are. A store without settings takes the block as it
        // arrived, and the folder is counted as far as that block shows.
        let room = folders.len() < ORIGINS_MAX;
        match folders.iter_mut().find(|folder| folder.origin == sender.origin) {
            _ if earlier.is_some() => return Some(previous.to_owned()),
            Some(folder) => folder.start = folder.start.max(sender.start),
            None if room => folders.push(sender.clone()),
            None => return Some(previous.to_owned()),
        }
    }
    if let (Delivery::Later, Some(settings), None) = (delivery, &sent_settings, &below) {
        let read = settings.get("read_at_utc").and_then(|raw| reading(raw));
        let later = read
            .as_ref()
            .is_some_and(|(at, _)| newest.as_ref().is_none_or(|(counted, _)| at > counted));
        if later {
            newest = read;
        } else if earlier.is_some() {
            return Some(previous.to_owned());
        }
    }
    let record = |new: &mut Fields, folders: &[Counted], tabled: bool| {
        if tabled && !folders.is_empty() {
            new.insert("origin_starts".into(), table(folders)?);
        }
        if let Some((_, read)) = &newest {
            new.insert(READING_KEY.into(), read.clone());
        }
        Some(())
    };
    // A manifest without settings leaves the stored ones, and what is counted, as they are.
    if sent_settings.is_none() {
        if let Some(kept) = old.get("numerical_settings") {
            new.insert("numerical_settings".into(), kept.clone());
        }
    }
    // A metadata-only update with no attempt or setup is not a restart.
    if !named && !new.contains_key("created_at") && sent_settings.is_none() && attempt(&new).is_empty() {
        if !arrived && folders.is_empty() && newest.is_none() && earlier.is_none() {
            return Some(incoming.to_owned());
        }
        record(&mut new, &folders, tabled)?;
        let text = serde_json::to_string(&Object(&new)).ok()?;
        if equivalent(&text, previous) {
            return Some(previous.to_owned());
        }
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
    let mut latest = sent_settings;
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
                // The one start that wrote the manifest. Its list of earlier starts is not read.
                Delivery::Later => starts.append(History::read(&Fields::new(), ""), before, latest, 1, 1),
            }
            if gap
                || earlier
                    .get("earlier_starts_not_recorded")
                    .is_some_and(|v| v.get() == "true")
            {
                latest.insert("earlier_starts_not_recorded".into(), to_raw_value(&true).ok()?);
            }
        } else if creation(&old).is_some() || named {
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
            let own = newest.is_none()
                && sent.as_ref().is_some_and(|((origin, number), hash, block)| {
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
        record(&mut new, &folders, tabled)?;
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
        let joined = merge("run-a", held.as_bytes(), &resumed, true).unwrap();
        assert_eq!(joined, devices(&[3, 1, 3, 2, 3, 1, 3], 1, 0));
        assert_eq!(merge("run-a", joined.as_bytes(), &resumed, true).unwrap(), joined);
        let previous = devices(&[1, 3, 4], 5, 1);
        let incoming = devices(&[2, 4, 5], 6, 1);
        let recovered = merge("run-a", previous.as_bytes(), &incoming, true).unwrap();
        assert_eq!(recovered, devices(&[1, 2, 3, 4, 5], 6, 0));
        assert_eq!(
            merge("run-a", recovered.as_bytes(), &incoming, true).unwrap(),
            recovered
        );
        let previous = devices(&[1, 1, 3], 2, 1);
        let incoming = devices(&[1, 2, 3], 2, 3);
        assert_eq!(
            merge("run-a", previous.as_bytes(), &incoming, true).unwrap(),
            devices(&[1, 1, 3, 2, 3], 2, 1)
        );

        for (held, incoming) in [
            (devices(&[9, 7], 2, 2), devices(&[2], 2, 2)),
            (devices(&[9, 7, 8], 2, 0), devices(&[2, 9], 2, 2)),
        ] {
            let first = merge("run-a", held.as_bytes(), &incoming, true).unwrap();
            assert_eq!(merge("run-a", first.as_bytes(), &incoming, true).unwrap(), first);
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
            let merged = merge("run-a", old.as_bytes(), &incoming, true).unwrap();
            assert_eq!(merged, expected);
            assert_eq!(merge("run-a", merged.as_bytes(), &incoming, true).unwrap(), merged);
        }
        let a = r#"{"run_id":"run-a","created_at":"2026-01-01T10:00:00+0400","hardware":{"model":"A","count":1}}"#;
        let b = r#"{"run_id":"run-a","created_at":"2026-01-01T07:00:00Z","hardware":{"count":1,"model":"\u0041"}}"#;
        let merged = merge("run-a", a.as_bytes(), b, true).unwrap();
        let parsed: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(parsed["created_at"], "2026-01-01T10:00:00+0400");
        assert!(parsed.get("earlier_attempts").is_none());
        let device = |id| json!({"hardware":{"accelerator":{"value":id,"source":"x".repeat(3000)}},"world_size":1,"python_version":"3.11"});
        let first = device("A").to_string();
        let second = device("B").to_string();
        let mut third = device("C");
        third["earlier_attempts"] = json!([device("B")]);
        let stored = merge("run-a", first.as_bytes(), &second, true).unwrap();
        let next = merge("run-a", stored.as_bytes(), &third.to_string(), true).unwrap();
        assert_eq!(merge("run-a", next.as_bytes(), &third.to_string(), true).unwrap(), next);

        // The local writer might have shortened the two snapshots before sending
        // them, while the server still has A and B in full.
        let brief = |id| json!({"hardware":{"accelerator":{"value":id}},"world_size":1,"python_version":"3.11"});
        third["earlier_attempts"] = json!([brief("A"), brief("B")]);
        let local = third.to_string();
        assert_eq!(merge("run-a", stored.as_bytes(), &local, true).unwrap(), local);

        let old = json!({"world_size":3,"earlier_attempts":[{"world_size":1},{"world_size":2}]});
        let local = json!({"world_size":4,"earlier_attempts":[{"world_size":1},{"world_size":3}],"earlier_attempts_left_out":1});
        let all = merge("run-a", old.to_string().as_bytes(), &local.to_string(), true).unwrap();
        let all: Value = serde_json::from_str(&all).unwrap();
        assert_eq!(
            all["earlier_attempts"],
            json!([{"world_size":1},{"world_size":2},{"world_size":3}])
        );
        assert!(all.get("earlier_attempts_left_out").is_none());
        // The same current setup can still supply the missing B.
        assert_eq!(
            merge("run-a", local.to_string().as_bytes(), &all.to_string(), true).unwrap(),
            all.to_string()
        );
        // A predates the first shared snapshot B. It cannot fill the missing C between B and D.
        let machine = |n| {
            let reading = json!({"value":"a".repeat(190),"source":"b".repeat(190)});
            json!({"world_size":n,"hardware":{"accelerator":reading,"runtime_version":reading,"platform":reading,"machine":reading,"memory_per_device_bytes":vec![80_000_000_000_u64;64]}})
        };
        assert!(json!([machine(2), machine(3), machine(4)]).to_string().len() > 6144);
        let mut previous = machine(2);
        previous["earlier_attempts"] = json!([{"world_size":1}]);
        let mut local = machine(5);
        local["earlier_attempts"] = json!([machine(2), machine(4)]);
        local["earlier_attempts_left_out"] = json!(1);
        let next = merge("run-a", previous.to_string().as_bytes(), &local.to_string(), true).unwrap();
        let result: Value = serde_json::from_str(&next).unwrap();
        assert_eq!(result["earlier_attempts"].as_array().unwrap().len(), 3);
        assert_eq!(result["earlier_attempts_left_out"], 1);
        assert_eq!(merge("run-a", next.as_bytes(), &local.to_string(), true).unwrap(), next);

        // P, [X], A, B on the server and B, [C], D, E at the sender.
        // The gaps are on opposite sides of B. Trimming A and B leaves four omissions.
        previous["earlier_attempts"] = json!([machine(9), machine(1)]);
        previous["earlier_attempts_left_out"] = json!(1);
        let next = merge("run-a", previous.to_string().as_bytes(), &local.to_string(), true).unwrap();
        let result: Value = serde_json::from_str(&next).unwrap();
        assert_eq!(result["earlier_attempts"], json!([machine(9), machine(4)]));
        assert_eq!(result["earlier_attempts_left_out"], 4);
        assert_eq!(merge("run-a", next.as_bytes(), &local.to_string(), true).unwrap(), next);

        // The same device B can occur on both sides of a dropped middle C.
        local["earlier_attempts"] = json!([machine(2), machine(2)]);
        let next = merge("run-a", previous.to_string().as_bytes(), &local.to_string(), true).unwrap();
        let result: Value = serde_json::from_str(&next).unwrap();
        assert_eq!(result["earlier_attempts"], json!([machine(9), machine(2)]));
        assert_eq!(result["earlier_attempts_left_out"], 4);
        assert_eq!(merge("run-a", next.as_bytes(), &local.to_string(), true).unwrap(), next);
    }

    #[test]
    fn a_merge_that_changes_no_fact_returns_the_stored_bytes() {
        // A replay can spell the same document with its members in another order.
        let held = r#"{"run_id":"run-a","name":"probe","numerical_settings":{"read_at_utc":"2026-01-01T00:00:00Z","starts":2,"settings":{"precision":{"value":"high"},"use_tf32":{"value":false}}},"unidentified_read_at_utc":"2026-01-01T00:00:00Z"}"#;
        let reordered = r#"{"run_id":"run-a","name":"probe","numerical_settings":{"read_at_utc":"2026-01-01T00:00:00Z","starts":1,"settings":{"use_tf32":{"value":false},"precision":{"value":"high"}}}}"#;
        let spaced = r#"{"name": "probe", "run_id": "run-a", "numerical_settings": {"starts": 2, "read_at_utc": "2026-01-01T00:00:00Z", "settings": {"use_tf32": {"value": false}, "precision": {"value": "high"}}}}"#;
        for incoming in [reordered, spaced] {
            assert_eq!(merge("run-a", held.as_bytes(), incoming, true).unwrap(), held);
        }
        // Another fact beside settings already counted is not written either.
        let renamed = reordered.replace("probe", "changed");
        assert_eq!(merge("run-a", held.as_bytes(), &renamed, true).unwrap(), held);
        // Read later, the manifest is one more start, and its facts are stored.
        let later = renamed.replace("00:00:00Z", "00:00:01Z");
        let merged = merge("run-a", held.as_bytes(), &later, true).unwrap();
        let value: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(
            (&value["name"], &value["numerical_settings"]["starts"]),
            (&json!("changed"), &json!(3))
        );
        assert_eq!(value["numerical_settings"]["read_at_utc"], "2026-01-01T00:00:00Z");
        assert_eq!(value["unidentified_read_at_utc"], "2026-01-01T00:00:01Z");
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

    /// One delivery to the store, as the server makes it: a run's first manifest, or a merge into
    /// the stored one. The same manifest again changes no byte.
    fn deliver(store: &mut Option<String>, document: &str) -> String {
        let merged = match store.as_deref() {
            None => super::first(document).unwrap_or_else(|| document.to_owned()),
            Some(held) => merge("run-a", held.as_bytes(), document, true).unwrap(),
        };
        if let Some(held) = store.as_deref() {
            assert_eq!(
                merge("run-a", held.as_bytes(), document, false).unwrap(),
                merged,
                "unnamed"
            );
        }
        assert_eq!(
            merge("run-a", merged.as_bytes(), document, true).unwrap(),
            merged,
            "again"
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
        // The document of an older start changes no byte, and neither does the start counted last
        // when it arrives again, under its name or another: a repeat brings no newer fact.
        for late in [
            first.replace("probe", "older"),
            first.clone(),
            folder.document("renamed"),
        ] {
            assert_eq!(merge("run-a", stored.as_bytes(), &late, true).unwrap(), stored);
        }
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

    /// The newest reading the store has counted from a manifest without a usable start identity.
    fn newest(text: &str) -> Value {
        serde_json::from_str::<Value>(text).unwrap()["unidentified_read_at_utc"].clone()
    }

    /// The manifest of a start that keeps no run folder: a fresh block with its own reading, one
    /// start and no start identity.
    fn streamed(mode: &'static str, second: u8) -> String {
        unidentified(&Folder::new(99, 8).start(mode, second))
    }

    fn at(second: u8) -> Value {
        json!(format!("2026-01-01T00:00:{second:02}Z"))
    }

    #[test]
    fn settings_without_an_identity_read_later_add_one_start_each() {
        let mut store = None;
        let first = deliver(&mut store, &streamed("X", 1));
        assert_eq!((shown(&first), newest(&first)), ((vec![group("X", 1, 1)], 0), at(1)));
        // Unchanged settings join the current group under its first reading, and the store keeps
        // the newest reading it has counted.
        let second = deliver(&mut store, &streamed("X", 2));
        assert_eq!((shown(&second), newest(&second)), ((vec![group("X", 1, 2)], 0), at(2)));
        let third = deliver(&mut store, &streamed("Y", 3));
        assert_eq!(
            (shown(&third), newest(&third)),
            ((vec![group("X", 1, 2), group("Y", 3, 1)], 0), at(3))
        );
        // So it is beside an identified folder's starts, and no folder is recorded for it.
        let mut folder = Folder::new(1, 8);
        let mut store = None;
        deliver(&mut store, &folder.start("X", 1));
        let merged = deliver(&mut store, &streamed("X", 2));
        assert_eq!((shown(&merged), newest(&merged)), ((vec![group("X", 1, 2)], 0), at(2)));
        let value: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(value["origin_starts"].as_array().map(Vec::len), Some(1));
        assert!(value["numerical_settings"].get("origin").is_none());
        // The folder's next start is counted by its number, and the reading stays.
        let merged = deliver(&mut store, &folder.start("Y", 3));
        assert_eq!(
            (shown(&merged), newest(&merged)),
            ((vec![group("X", 1, 2), group("Y", 3, 1)], 0), at(2))
        );
        // Readings are compared as times, however they are spelled.
        let east = |second: u8| format!("2026-01-01T03:00:{second:02}+03:00");
        let same = streamed("Z", 9).replace("2026-01-01T00:00:09Z", &east(2));
        assert_eq!(merge("run-a", merged.as_bytes(), &same, true).unwrap(), merged);
        let later = merge("run-a", merged.as_bytes(), &same.replace(&east(2), &east(4)), true).unwrap();
        assert_eq!(newest(&later), json!(east(4)));
        let value: Value = serde_json::from_str(&later).unwrap();
        assert_eq!(value["numerical_settings"]["settings"]["mode"]["value"], "Z");
        assert_eq!(
            value["numerical_settings"]["earlier_starts"].as_array().map(Vec::len),
            Some(2)
        );
    }

    #[test]
    fn settings_read_at_or_before_the_newest_counted_change_no_byte() {
        let mut store = None;
        deliver(&mut store, &streamed("X", 1));
        deliver(&mut store, &streamed("Y", 5));
        let held = deliver(&mut store, &Folder::new(1, 8).start("Z", 6));
        // The reading counted last or an earlier one, with the same settings or others, under the
        // same name or another: nothing of the manifest is stored.
        for (mode, second) in [("Y", 5), ("X", 1), ("W", 5), ("W", 4), ("Y", 2)] {
            let document = streamed(mode, second);
            for late in [document.replace("probe", "renamed"), document] {
                assert_eq!(
                    merge("run-a", held.as_bytes(), &late, true).unwrap(),
                    held,
                    "{mode} {second}"
                );
            }
        }
        // Settings whose reading is no time, or a text of more than 40 bytes, are not counted.
        let long = format!("2026-01-01T00:00:09.{}Z", "0".repeat(21));
        assert!(long.len() == 42 && chrono::DateTime::parse_from_rfc3339(&long).is_ok());
        for reading in [json!(null), json!("soon"), json!(20260101), json!(long)] {
            let mut value: Value = serde_json::from_str(&streamed("W", 9)).unwrap();
            value["numerical_settings"]["read_at_utc"] = reading.clone();
            assert_eq!(
                merge("run-a", held.as_bytes(), &value.to_string(), true).unwrap(),
                held,
                "{reading}"
            );
        }
        let mut value: Value = serde_json::from_str(&streamed("W", 9)).unwrap();
        value["numerical_settings"]
            .as_object_mut()
            .unwrap()
            .remove("read_at_utc");
        assert_eq!(merge("run-a", held.as_bytes(), &value.to_string(), true).unwrap(), held);
        // The same settings read later are one more start.
        let later = merge("run-a", held.as_bytes(), &streamed("W", 9), true).unwrap();
        assert_eq!(
            shown(&later),
            (
                vec![group("X", 1, 1), group("Y", 5, 1), group("Z", 6, 1), group("W", 9, 1)],
                0
            )
        );
    }

    #[test]
    fn the_earlier_starts_of_a_manifest_without_an_identity_are_not_read() {
        // A folder without a token: four starts in three groups, of which it left one out.
        let mut folder = Folder::new(99, 1);
        for (mode, second) in [("A", 1), ("B", 2), ("C", 3)] {
            folder.start(mode, second);
        }
        let document = unidentified(&folder.start("C", 4));
        assert_eq!(shown(&document), (vec![group("A", 1, 1), group("C", 3, 2)], 1));
        // A run's first manifest is stored as it arrived.
        let mut store = None;
        let first = deliver(&mut store, &document);
        assert_eq!((shown(&first), newest(&first)), (shown(&document), at(3)));
        // After another start it adds the one start that wrote it and nothing of its history.
        let mut store = None;
        deliver(&mut store, &streamed("Q", 0));
        assert_eq!(
            shown(&deliver(&mut store, &document)),
            (vec![group("Q", 0, 1), group("C", 3, 1)], 0)
        );
        let mut store = None;
        deliver(&mut store, &streamed("C", 0));
        assert_eq!(shown(&deliver(&mut store, &document)), (vec![group("C", 0, 2)], 0));
    }

    #[test]
    fn a_folder_past_the_cap_is_counted_by_reading_time() {
        let table = |text: &str| serde_json::from_str::<Value>(text).unwrap()["origin_starts"].clone();
        // Sixteen folders are counted. The seventeenth has recorded three starts: its manifest adds
        // the one start that wrote it, as the same manifest without the pair does, and its token
        // is not recorded.
        let mut store = None;
        for tag in 1..=16 {
            deliver(&mut store, &Folder::new(tag, 8).start("X", tag));
        }
        let held = store.clone().unwrap();
        assert_eq!(shown(&held), (vec![group("X", 1, 16)], 0));
        let mut late = Folder::new(17, 8);
        late.start("X", 17);
        let earlier = late.start("X", 18);
        let document = late.start("Y", 19);
        let merged = deliver(&mut store, &document);
        assert_eq!(
            merged,
            merge("run-a", held.as_bytes(), &unidentified(&document), true).unwrap()
        );
        assert_eq!(
            (shown(&merged), newest(&merged)),
            ((vec![group("X", 1, 16), group("Y", 19, 1)], 0), at(19))
        );
        assert_eq!(table(&merged), table(&held));
        assert!(!merged.contains(&format!("{:032x}", 17)));
        // Its older manifest changes nothing, and its next start is one more.
        assert_eq!(merge("run-a", merged.as_bytes(), &earlier, true).unwrap(), merged);
        let merged = deliver(&mut store, &late.start("Z", 20));
        assert_eq!(
            shown(&merged),
            (vec![group("X", 1, 16), group("Y", 19, 1), group("Z", 20, 1)], 0)
        );
        // A counted folder's repeat still changes nothing there.
        assert_eq!(
            merge("run-a", merged.as_bytes(), &Folder::new(3, 8).start("X", 3), true).unwrap(),
            merged
        );
    }

    /// A document of folder 1 as written by hand: its number, the groups it shows and how many it left out.
    fn written(number: u64, groups: &[(&'static str, u8, u64)], omitted: u64) -> String {
        let folder = Folder {
            origin: Some(format!("{:032x}", 1)),
            number,
            groups: groups.to_vec(),
            omitted,
            keep: 8,
        };
        folder.document("probe")
    }

    #[test]
    fn a_number_below_its_own_account_changes_nothing_and_the_next_covering_number_counts_the_rest() {
        // A number that does not cover the starts its block shows and counts as left out cannot say
        // which of them are new. The folder is counted to 3. Its number 4, read later, changes no
        // byte, so the number 5 that covers its block counts both starts and no start twice.
        let mut folder = Folder::new(1, 8);
        let mut store = None;
        deliver(&mut store, &folder.start("X", 1));
        deliver(&mut store, &folder.start("X", 2));
        let held = deliver(&mut store, &folder.start("X", 3));
        assert_eq!(shown(&held), (vec![group("X", 1, 3)], 0));
        let short = written(4, &[("X", 1, 3), ("W", 4, 1), ("Y", 5, 1)], 0);
        for named in [true, false] {
            assert_eq!(merge("run-a", held.as_bytes(), &short, named).unwrap(), held);
        }
        let merged = deliver(&mut store, &written(5, &[("X", 1, 3), ("Y", 5, 2)], 0));
        assert_eq!(shown(&merged), (vec![group("X", 1, 3), group("Y", 5, 2)], 0));
        assert!(newest(&merged).is_null());
    }

    #[test]
    fn a_number_below_its_own_account_of_a_folder_not_seen_changes_nothing() {
        let mut store = None;
        let held = deliver(&mut store, &Folder::new(2, 8).start("X", 2));
        let short = written(1, &[("W", 4, 1), ("Y", 5, 1)], 0);
        for named in [true, false] {
            assert_eq!(merge("run-a", held.as_bytes(), &short, named).unwrap(), held);
        }
        // Nothing of that folder was counted: a number that covers its block counts all of it.
        let merged = deliver(&mut store, &written(3, &[("W", 4, 1), ("Y", 5, 2)], 0));
        assert_eq!(
            shown(&merged),
            (vec![group("X", 2, 1), group("W", 4, 1), group("Y", 5, 2)], 0)
        );
        assert!(newest(&merged).is_null());
    }

    #[test]
    fn a_first_manifest_below_its_own_account_is_stored_and_its_folder_counted_up_to_that_account() {
        let total = |text: &str| {
            let (groups, left_out) = shown(text);
            groups.iter().map(|group| group.2).sum::<u64>() + left_out
        };
        // The run's first manifest shows two starts under the number 1. It is stored with what it
        // shows, without the pair and with no reading counted, and its folder is counted to 2.
        let mut store = None;
        let first = deliver(&mut store, &written(1, &[("W", 0, 1), ("X", 1, 1)], 0));
        assert_eq!(shown(&first), (vec![group("W", 0, 1), group("X", 1, 1)], 0));
        let value: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(value["origin_starts"][0]["origin"], format!("{:032x}", 1));
        assert_eq!(value["origin_starts"][0]["origin_start"], 2);
        assert!(newest(&first).is_null() && value["numerical_settings"]["origin"].is_null());
        // Later numbers below their account, with later readings too, change no byte.
        for short in [
            written(2, &[("W", 0, 1), ("X", 1, 2)], 0),
            written(3, &[("W", 0, 1), ("X", 1, 3)], 0),
            written(4, &[("W", 0, 1), ("X", 1, 3), ("Y", 2, 1)], 0),
            written(6, &[("W", 0, 1), ("X", 1, 3), ("Y", 2, 3)], 0),
        ] {
            assert_eq!(merge("run-a", first.as_bytes(), &short, true).unwrap(), first);
        }
        // The number that covers its block counts what lies above the 2 already shown: 7 in all.
        let merged = deliver(&mut store, &written(7, &[("Y", 2, 4)], 2));
        assert_eq!(total(&merged), 7, "{merged}");
        assert_eq!(
            serde_json::from_str::<Value>(&merged).unwrap()["origin_starts"][0]["origin_start"],
            7
        );
    }

    #[test]
    fn a_number_below_its_own_account_at_a_store_without_settings_records_its_folder_to_that_account() {
        let row = |tag: u8, start: u64| json!({"origin":format!("{tag:032x}"),"origin_start":start,"history":"0123456789abcdef"});
        let store = |rows: Vec<Value>| json!({"run_id":"run-a","name":"held","origin_starts":rows}).to_string();
        let rows = |text: &str| -> Vec<(String, u64)> {
            let value: Value = serde_json::from_str(text).unwrap();
            let rows = value["origin_starts"].as_array().unwrap().iter();
            rows.map(|row| {
                (
                    row["origin"].as_str().unwrap().to_owned(),
                    row["origin_start"].as_u64().unwrap(),
                )
            })
            .collect()
        };
        // Folder 1 shows two starts under the number 1: its account is 2.
        let short = written(1, &[("W", 0, 1), ("X", 1, 1)], 0);
        let token = format!("{:032x}", 1);
        // The stored manifest holds no settings. The block is stored as it arrived, without the pair
        // and with no reading counted, and the folder's record is the higher of its own and the account.
        for (recorded, expected) in [(1, 2), (5, 5)] {
            let merged = merge("run-a", store(vec![row(1, recorded)]).as_bytes(), &short, true).unwrap();
            assert_eq!(shown(&merged), (vec![group("W", 0, 1), group("X", 1, 1)], 0));
            assert_eq!(rows(&merged), vec![(token.clone(), expected)]);
            assert!(
                newest(&merged).is_null()
                    && !merged.contains(r#""origin":"00000000000000000000000000000001","origin_start":1"#)
            );
        }
        // A folder with no record gets one.
        let merged = merge("run-a", store(vec![row(2, 4)]).as_bytes(), &short, true).unwrap();
        assert_eq!(rows(&merged), vec![(format!("{:032x}", 2), 4), (token, 2)]);
        // With no room for its record, nothing is stored.
        let full = store((2..=17).map(|tag| row(tag, 1)).collect());
        assert_eq!(merge("run-a", full.as_bytes(), &short, true).unwrap(), full);
    }

    #[test]
    fn a_manifest_without_settings_changes_no_settings_count_reading_or_table() {
        // The stored settings block, the newest reading counted and the table of counted folders.
        let kept = |text: &str| {
            let value: Value = serde_json::from_str(text).unwrap();
            let members = ["numerical_settings", "unidentified_read_at_utc", "origin_starts"];
            members.map(|member| value[member].clone())
        };
        let name = |text: &str| serde_json::from_str::<Value>(text).unwrap()["name"].clone();
        // With a fact of its attempt, and with none.
        let facts = r#"{"run_id":"run-a","name":"renamed","world_size":2}"#;
        let bare = r#"{"run_id":"run-a","name":"renamed"}"#;
        for (document, named) in [(facts, true), (facts, false), (bare, true), (bare, false)] {
            // After the settings of one start: its other facts are stored, and it again changes no byte.
            let mut store = None;
            let first = deliver(&mut store, &streamed("X", 1));
            let after = merge("run-a", first.as_bytes(), document, named).unwrap();
            assert_eq!(
                (kept(&after), name(&after)),
                (kept(&first), json!("renamed")),
                "{named} {document}"
            );
            assert_eq!(merge("run-a", after.as_bytes(), document, named).unwrap(), after);
            // After a newer start: that start's manifest again, and the first one late, change no byte.
            let second = merge("run-a", after.as_bytes(), &streamed("Y", 2), true).unwrap();
            assert_eq!(
                (shown(&second), newest(&second)),
                ((vec![group("X", 1, 1), group("Y", 2, 1)], 0), at(2))
            );
            let after = merge("run-a", second.as_bytes(), document, named).unwrap();
            assert_eq!((kept(&after), name(&after)), (kept(&second), json!("renamed")));
            for late in [streamed("Y", 2), streamed("X", 1), document.to_owned()] {
                assert_eq!(merge("run-a", after.as_bytes(), &late, named).unwrap(), after);
            }
            // The table of two counted folders stays, and so does the pair in one folder's own block.
            let mut store = None;
            let own = deliver(&mut store, &Folder::new(1, 8).start("X", 1));
            let after = merge("run-a", own.as_bytes(), document, named).unwrap();
            assert_eq!(kept(&after), kept(&own));
            assert_eq!(merge("run-a", after.as_bytes(), document, named).unwrap(), after);
            let both = deliver(&mut store, &Folder::new(2, 8).start("X", 2));
            assert!(kept(&both)[2].is_array());
            let after = merge("run-a", both.as_bytes(), document, named).unwrap();
            assert_eq!(kept(&after), kept(&both));
            assert_eq!(merge("run-a", after.as_bytes(), document, named).unwrap(), after);
        }
        // Settings that arrive at a store that holds none are the run's first settings.
        let stored = merge("run-a", bare.as_bytes(), &streamed("X", 3), true).unwrap();
        assert_eq!((shown(&stored), newest(&stored)), ((vec![group("X", 3, 1)], 0), at(3)));
    }

    #[test]
    fn a_first_manifest_whose_stored_form_would_pass_the_limit_is_refused() {
        // The document with its config padded to `size` compact bytes.
        let sized = |document: &str, size: usize| {
            let mut value: Value = serde_json::from_str(document).unwrap();
            value["config"] = json!({"pad": ""});
            let pad = size - value.to_string().len();
            value["config"]["pad"] = json!("p".repeat(pad));
            assert_eq!(value.to_string().len(), size);
            value.to_string()
        };
        // The reading the server keeps, or the row of a folder counted to its account, is the
        // server's own addition. Where the manifest has no room for it, nothing is to be stored.
        for document in [streamed("X", 1), written(1, &[("W", 0, 1), ("X", 1, 1)], 0)] {
            for short_by in [0, 20] {
                assert!(super::first_stored(&sized(&document, 65_536 - short_by)).is_none());
            }
            let stored = super::first_stored(&sized(&document, 65_536 - 200)).unwrap();
            let value: Value = serde_json::from_str(&stored).unwrap();
            assert!(value.to_string().len() <= 65_536 && super::fits(&stored));
            assert!(value["unidentified_read_at_utc"].is_string() ^ value["origin_starts"].is_array());
        }
        // A folder's own manifest gets nothing added and is stored as it arrived, also at the limit.
        let own = sized(&Folder::new(1, 8).start("X", 1), 65_536);
        assert_eq!(super::first_stored(&own).as_deref(), Some(own.as_str()));
    }

    #[test]
    fn a_number_already_counted_that_arrives_with_another_history_changes_nothing() {
        let mut folder = Folder::new(1, 8);
        folder.start("X", 1);
        let second = folder.start("X", 2);
        // A copy of the folder, made after its first start, went on under the same token.
        let mut copy = Folder::new(1, 8);
        copy.start("X", 1);
        let other = copy.start("Y", 3);
        let third = copy.start("Y", 4);
        for beside in [false, true] {
            let mut store = None;
            let mut held = deliver(&mut store, &second);
            if beside {
                held = deliver(&mut store, &Folder::new(2, 8).start("Q", 5));
            }
            for late in [other.clone(), other.replace("probe", "renamed"), unidentified(&other)] {
                let counted = late.contains("origin");
                assert_eq!(
                    merge("run-a", held.as_bytes(), &late, true).unwrap() == held,
                    counted,
                    "{beside} {late}"
                );
            }
            // Above the counted number the copy is counted by its number, as any identified start.
            let merged = deliver(&mut store, &third);
            let mut expected = vec![group("X", 1, 2)];
            expected.extend(beside.then(|| group("Q", 5, 1)));
            expected.push(group("Y", 3, 1));
            assert_eq!(shown(&merged), (expected, 0), "{beside}");
            assert!(newest(&merged).is_null());
        }
    }

    #[test]
    fn the_newest_reading_counted_is_written_by_the_server_alone() {
        let forged = |document: &str, name: &str| {
            let member = format!("\"{name}\":\"2099-01-01T00:00:00Z\",\"run_id\"");
            document.replacen("\"run_id\"", &member, 1)
        };
        let own = Folder::new(1, 8).start("X", 1);
        // A reading that arrives in a manifest is dropped, under its plain name and an escaped one,
        // from a run's first manifest and from a later one, and is never compared with.
        for name in ["unidentified_read_at_utc", "unidentified\\u005fread_at_utc"] {
            let first = forged(&streamed("X", 1), name);
            assert!(first.contains("2099"));
            let stored = super::first(&first).unwrap();
            assert!(newest(&stored) == at(1) && !stored.contains("2099"));
            let merged = merge("run-a", stored.as_bytes(), &forged(&streamed("Y", 2), name), true).unwrap();
            assert_eq!(
                (shown(&merged), newest(&merged)),
                ((vec![group("X", 1, 1), group("Y", 2, 1)], 0), at(2))
            );
            assert!(!merged.contains("2099"));
            // An identified folder's manifest has none, and the store writes none for it.
            let stored = super::first(&forged(&own, name)).unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(&stored).unwrap(),
                serde_json::from_str::<Value>(&own).unwrap()
            );
            let merged = merge(
                "run-a",
                own.as_bytes(),
                &forged(&Folder::new(2, 8).start("Y", 2), name),
                true,
            )
            .unwrap();
            assert!(newest(&merged).is_null() && !merged.contains("2099"));
        }
        assert!(super::first(&own).is_none());
        // A manifest with no setup from a delivery that names no attempt is no start: it replaces
        // the stored facts, and the settings, the folders counted and the reading stay.
        let mut store = None;
        deliver(&mut store, &own);
        let held = deliver(&mut store, &streamed("Y", 2));
        let merged = merge(
            "run-a",
            held.as_bytes(),
            r#"{"run_id":"run-a","name":"renamed"}"#,
            false,
        )
        .unwrap();
        let (before, after): (Value, Value) = (
            serde_json::from_str(&held).unwrap(),
            serde_json::from_str(&merged).unwrap(),
        );
        assert_eq!(after["name"], "renamed");
        for key in ["numerical_settings", "origin_starts", "unidentified_read_at_utc"] {
            assert!(!before[key].is_null() && before[key] == after[key], "{key}");
        }
        // So settings read at or before that reading still change nothing.
        assert_eq!(
            merge("run-a", merged.as_bytes(), &streamed("Y", 1), true).unwrap(),
            merged
        );
    }

    #[test]
    fn starts_counted_by_reading_time_stay_within_the_limits() {
        for pad in [0, 3_000] {
            let mut store = None;
            let mut stored = String::new();
            for second in 1..=12_u8 {
                let mut value: Value = serde_json::from_str(&streamed("X", second)).unwrap();
                value["numerical_settings"]["settings"]["mode"]["value"] =
                    json!(format!("{second}{}", "v".repeat(pad)));
                stored = deliver(&mut store, &value.to_string());
            }
            let value: Value = serde_json::from_str(&stored).unwrap();
            let block = &value["numerical_settings"];
            let earlier = block["earlier_starts"].as_array().unwrap();
            assert!(super::compact_len(&block.to_string()).unwrap() <= 16_384 && earlier.len() <= 8);
            assert_eq!(earlier.len() == 8, pad == 0);
            // Every group holds one start, so the groups shown and left out are the starts.
            let left_out = block["earlier_starts_left_out"].as_u64().unwrap();
            assert_eq!(earlier.len() as u64 + 1 + left_out, 12, "{pad}");
            assert_eq!(earlier[0]["read_at_utc"], at(1));
            assert_eq!((&block["read_at_utc"], newest(&stored)), (&at(12), at(12)));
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
        let stored = super::first(&forged).expect("the table is taken out of a first publication");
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
        assert!(super::first(&first).is_none());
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
                let merged = merge("run-a", held.as_bytes(), &sent, true).unwrap();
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
        let merged = merge("run-a", first.as_bytes(), &replaced.to_string(), true).unwrap();
        let merged: Value = serde_json::from_str(&merged).unwrap();
        assert_eq!(
            merged["numerical_settings"]["earlier_starts"][0]["settings"]["mode"]["value"],
            json!("A"),
            "{merged}"
        );
        // So it is when the replaced block still carries the folder's count of groups left out.
        replaced["numerical_settings"]["earlier_starts_left_out"] = json!(1);
        let merged = merge("run-a", first.as_bytes(), &replaced.to_string(), true).unwrap();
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
                false => merge("run-a", own.as_bytes(), &unidentified(&other), true).unwrap(),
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
                r#"{{"run_id":"run-a","numerical_settings":{{"read_at_utc":"2026-01-01T00:00:0{current}Z","earlier_starts":[{starts}],"earlier_starts_left_out":{lost},"settings":{{"seed":{{"value":{current}}}}}}}}}"#
            )
        };
        let before = doc("2", &[x], 0);
        let after = doc("9", &[y, "2", "3", "4", "5", "6", "7", "8"], 1);
        let saved = merge("run-a", before.as_bytes(), &after, true).unwrap();
        assert!(saved.contains(x) && !saved.contains(y));
        let padded = format!(
            r#"{{"run_id":"run-a","world_size":2,"numerical_settings":{{"read_at_utc":"2026-01-01T00:00:03Z","settings":{{"seed":{{"value":{}{y}}}}}}}}}"#,
            " ".repeat(17000)
        );
        let merged = merge("run-a", before.as_bytes(), &padded, true).unwrap();
        assert!(merged.contains(x) && merged.contains(y));
        let opaque = r#"{"run_id":"run-a","world_size":3,"$serde_json::private::RawValue":"x"}"#;
        let merged = merge("run-a", merged.as_bytes(), opaque, true).unwrap();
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
            let text = merge("run-a", prior, input, true).expect(key);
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
                .map(|i| json!({"read_at_utc":format!("2026-01-01T00:00:{i:02}Z"),"settings":{"mode":{"value":i}}}))
                .collect::<Vec<_>>();
            json!({"run_id":"run-a","world_size":last+1,"earlier_attempts":attempts, "earlier_attempts_left_out":last-8,
                "numerical_settings":{"read_at_utc":format!("2026-01-01T00:00:{last:02}Z"),"settings":{"mode":{"value":last}},
                    "earlier_starts":starts,"earlier_starts_left_out":last-8}}).to_string()
        };
        // The folder's next start is one more: the store drops its oldest middle group as the folder did.
        let mut next: Value =
            serde_json::from_str(&merge("run-a", local(9).as_bytes(), &local(10), true).unwrap()).unwrap();
        assert_eq!(
            next.as_object_mut().unwrap().remove("unidentified_read_at_utc"),
            Some(json!("2026-01-01T00:00:10Z"))
        );
        assert_eq!(next, serde_json::from_str::<Value>(&local(10)).unwrap());
        let remote = json!({"run_id":"run-a","world_size":101}).to_string();
        let incoming = local(10);
        let stored = merge("run-a", remote.as_bytes(), &incoming, true).unwrap();
        assert_eq!(merge("run-a", stored.as_bytes(), &incoming, true).unwrap(), stored);

        // If two full hardware snapshots cannot fit, both devices and versions still matter.
        let large = |value| {
            json!({"run_id":"run-a","world_size":1,"python_version":"3.11",
            "hardware":{"accelerator":{"value":value, "source":"x".repeat(2990)}}})
            .to_string()
        };
        let first = merge("run-a", large("A").as_bytes(), &large("B"), true).unwrap();
        let both = merge("run-a", first.as_bytes(), &large("C"), true).unwrap();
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
                    "numerical_settings":{"read_at_utc":format!("2026-01-{:02}T00:00:00Z",index + 1),"starts":1,
                        "settings":{"mode":{"value":index,"warning":pad}}}
                })
                .to_string();
                if index == 0 {
                    stored = next;
                    continue;
                }
                let start = std::time::Instant::now();
                stored = merge("run-a", stored.as_bytes(), &next, true).unwrap();
                elapsed += start.elapsed();
                assert_eq!(merge("run-a", stored.as_bytes(), &next, true).unwrap(), stored);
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
