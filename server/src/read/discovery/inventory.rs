//! The files which belong to one scan. A ledger checkpoint repeats the names since the
//! previous checkpoint. Verify the chain, repeated files and cumulative totals.
use std::collections::BTreeMap;

use futures::StreamExt;
use object_store::{path::Path, ObjectMeta, ObjectStoreExt};
use serde_json::{json, Value};

use super::{changed, ReadError, Scope, StoreReader};
use crate::ledger::{entry_number, FileEntry, FileKind, Membership, Totals, LEDGER_FOLDER};
use crate::storage::{name_seqs, name_steps, AttemptOrder, ATTEMPTS_FILE};

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct Part {
    pub scope: Scope,
    pub scalar: bool,
    pub first: i64,
    pub last: i64,
    pub size: u64,
    pub rows: Option<u64>,
    pub cut: Option<i64>,
    pub order: usize,
}

impl Part {
    pub fn missing(&self, reason: &str) -> Value {
        json!({"rank":self.scope.rank,"attempt":self.scope.attempt.to_string(),
               "first":self.first.to_string(),"last":self.last.to_string(),
               "domain":if self.scalar {"seq"}else{"step"},"reason":reason})
    }
}

#[derive(Default)]
struct Prefix<'a> {
    last: u64,
    checkpoint: u64,
    totals: Totals,
    pending: BTreeMap<&'a str, &'a FileEntry>,
}

impl<'a> Prefix<'a> {
    fn extend(&mut self, entry: &'a Membership) -> Option<()> {
        if self.last + 1 != entry.n || entry.base != self.checkpoint {
            return None;
        }
        self.last = entry.n;
        for file in &entry.files {
            if entry.checkpoint.is_some() {
                if let Some(old) = self.pending.remove(file.key.as_str()) {
                    if old != file {
                        return None;
                    }
                    continue;
                }
            } else if self.pending.insert(&file.key, file).is_some() {
                return None;
            }
            let kind = match file.kind {
                FileKind::Part => &mut self.totals.part,
                FileKind::Scalars => &mut self.totals.scalars,
            };
            kind.files += 1;
            kind.rows = kind.rows.checked_add(file.rows)?;
            kind.bytes = kind.bytes.checked_add(file.bytes)?;
            kind.first = Some(kind.first.map_or(file.first, |n| n.min(file.first)));
            kind.last = Some(kind.last.map_or(file.last, |n| n.max(file.last)));
        }
        if let Some(totals) = entry.checkpoint {
            if !self.pending.is_empty() || totals.part != self.totals.part || totals.scalars != self.totals.scalars {
                return None;
            }
            self.checkpoint = entry.n;
        }
        Some(())
    }
}

enum Document {
    Ledger(Membership),
    Order(Option<AttemptOrder>),
    Manifest(Option<String>),
}

fn scope(root: &Path, path: &Path) -> Option<Scope> {
    let mut path = path.prefix_match(root)?;
    let rank = super::super::parse_rank(path.next()?.as_ref().strip_prefix("rank=")?).ok()?;
    let attempt = path
        .next()?
        .as_ref()
        .strip_prefix("attempt=")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    Some(Scope { rank, attempt })
}

fn ledger_number(path: &Path) -> Option<u64> {
    (path.parent()?.filename() == Some(LEDGER_FOLDER)).then(|| entry_number(path.filename()?))?
}

/// Recheck the size before materializing a body. The listing can race a replacement.
pub(super) async fn fetch(reader: &StoreReader, path: &Path, size: u64) -> Result<bytes::Bytes, ReadError> {
    let response = reader.store.get(path).await.map_err(ReadError::store)?;
    if response.meta.size != size || response.range.end > size {
        return Err(changed());
    }
    response.bytes().await.map_err(ReadError::store)
}

pub(super) type Listing = BTreeMap<Path, ObjectMeta>;

pub(super) async fn listing(reader: Option<&StoreReader>, run: &str) -> Result<Listing, ReadError> {
    // A sealed capture's immutable chunks have no external listing to refresh.
    let Some(reader) = reader else {
        return Ok(Listing::new());
    };
    let root = reader.run_dir(run);
    let prefix = match &reader.offline {
        Some(source) => source.checked_prefix()?,
        None => &root,
    };
    let mut objects = reader.store.list(Some(prefix));
    let mut found = false;
    let mut used = 0;
    let mut kept = Listing::new();
    while let Some(item) = objects.next().await {
        let meta = item.map_err(ReadError::store)?;
        found = true;
        let path = &meta.location;
        if matches!(path.filename(), Some("run.json" | ATTEMPTS_FILE))
            || ledger_number(path).is_some()
            || name_steps(path).is_some()
            || name_seqs(path).is_some()
        {
            used += 512
                + 2 * path.as_ref().len()
                + meta.e_tag.as_ref().map_or(0, String::len)
                + meta.version.as_ref().map_or(0, String::len);
            if used > super::index::CACHE_BYTES {
                return Err(ReadError::too_large(
                    "measurement listing",
                    used as u64,
                    super::index::CACHE_BYTES,
                ));
            }
            kept.insert(path.clone(), meta);
        }
    }
    if !found {
        return Err(ReadError::new(404, "run_not_found", "No such run."));
    }
    Ok(kept)
}

#[derive(Default)]
pub(super) struct Inventory {
    pub listing: Listing,
    pub capture: BTreeMap<Path, bytes::Bytes>,
    docs: BTreeMap<Path, Document>,
    document_bytes: usize,
    pub parts: BTreeMap<Path, Part>,
    pub ready: bool,
}

impl Inventory {
    pub async fn body(&self, reader: Option<&StoreReader>, path: &Path, size: u64) -> Result<bytes::Bytes, ReadError> {
        match reader {
            Some(store) => fetch(store, path, size).await,
            None => self.capture.get(path).cloned().ok_or_else(changed),
        }
    }

    /// Include claims without rows. Only the recorded sequence may establish a rollback.
    pub fn recovery(&self, root: &Path, run: &str, page: &mut Value) {
        #[derive(Default)]
        struct Span {
            first: Option<i64>,
            last: Option<i64>,
            scalar: bool,
            order: Option<usize>,
        }
        let mut ranks = BTreeMap::<i32, BTreeMap<i64, Span>>::new();
        let mut states = BTreeMap::new();
        for part in self.parts.values() {
            let span = ranks
                .entry(part.scope.rank)
                .or_default()
                .entry(part.scope.attempt)
                .or_default();
            if !self.capture.is_empty() {
                states.insert(part.scope.rank, "recorded");
                span.order = Some(part.order);
            }
            if part.scalar {
                span.scalar = true;
            } else {
                span.first = Some(span.first.unwrap_or(part.first).min(part.first));
                span.last = Some(span.last.unwrap_or(part.last).max(part.last));
            }
        }
        for (path, doc) in &self.docs {
            let Document::Order(order) = doc else { continue };
            let Some(Scope { rank, .. }) = scope(root, path) else {
                continue;
            };
            if path != &root.clone().join(format!("rank={rank}")).join(ATTEMPTS_FILE) {
                continue;
            }
            let Some(order) = order else {
                states.insert(rank, "read_error");
                continue;
            };
            let attempts = ranks.entry(rank).or_default();
            for (i, entry) in order.entries.iter().enumerate() {
                attempts.entry(entry.attempt).or_default().order = Some(i);
            }
            states.insert(
                rank,
                if attempts.len() != order.entries.len() {
                    "unlisted"
                } else if order.kind() == "first_seen" {
                    "recorded"
                } else {
                    "not_checked"
                },
            );
        }
        let mut spans = Vec::new();
        let mut omitted = 0;
        for (i, (rank, attempts)) in ranks.into_iter().enumerate() {
            if i >= 100 || spans.len() == 1024 {
                omitted += attempts.len();
                continue;
            }
            let state = states.get(&rank).copied().unwrap_or("not_checked");
            let recorded = state == "recorded";
            let mut history: Vec<_> = attempts.into_iter().collect();
            history.sort_unstable_by_key(|(_, span)| span.order);
            let cuts = if recorded {
                let sequence: Vec<_> = history.iter().map(|(a, s)| (*a, s.first)).collect();
                super::super::rank_view::cutoffs(&sequence)
            } else {
                Default::default()
            };
            for (attempt, span) in history {
                if spans.len() == 1024 {
                    omitted += 1;
                    continue;
                }
                spans.push(
                    json!({"rank":rank,"attempt":attempt.to_string(), "order":span.order.filter(|_| recorded),
                    "order_state":state,"first_step":span.first.map(|n| n.to_string()),
                    "last_step":span.last.map(|n| n.to_string()),"scalar":span.scalar,
                    "cutoff":cuts.get(&attempt).copied().flatten().map(|n| n.to_string())}),
                );
            }
        }
        page["spans"] = Value::Array(spans);
        page["spans_omitted"] = json!(omitted);
        let (state, setup) = match self.docs.get(&root.clone().join("run.json")) {
            Some(Document::Manifest(text)) => match text.as_deref().and_then(|raw| super::setup::read(raw, run)) {
                Some(setup) => ("available", setup),
                None => ("read_error", Value::Null),
            },
            _ => ("not_checked", Value::Null),
        };
        page["setup_state"] = json!(state);
        page["setup"] = setup;
    }

    pub fn membership(&self) -> Option<&'static str> {
        if !self.ready {
            return None;
        }
        if !self.capture.is_empty() {
            return Some("capture");
        }
        let ledger = self.docs.values().any(|d| matches!(d, Document::Ledger(_)));
        let listed = self.parts.values().any(|p| p.rows.is_none());
        Some(if !ledger {
            "listed"
        } else if listed {
            "mixed"
        } else {
            "ledger"
        })
    }

    pub fn scanned_docs(&self) -> usize {
        self.docs.len()
    }

    pub fn cost(&self) -> usize {
        self.listing.len() * 768 + self.parts.len() * 512 + self.document_bytes
    }

    pub fn add_requests(
        &self,
        root: &Path,
        run: &str,
        entries: &mut super::index::Register,
        gaps: &mut Vec<Value>,
        missing: &mut usize,
        charged: &mut usize,
    ) {
        let mut requests = None;
        for (path, doc) in &self.docs {
            match doc {
                Document::Manifest(raw) => {
                    requests = raw
                        .as_deref()
                        .and_then(|text| serde_json::from_str::<super::requests::Requests>(text).ok());
                    if requests.is_none() {
                        *missing += 1;
                        if gaps.len() < 100 {
                            gaps.push(json!({"domain":"manifest","reason":"unreadable"}));
                        }
                    }
                }
                Document::Order(None) => {
                    *missing += 1;
                    if gaps.len() < 100 {
                        gaps.push(json!({"domain":"attempts","rank":scope(root,path).map(|s|s.rank),"reason":"unreadable","fallback":"numeric"}))
                    }
                }
                _ => (),
            }
        }
        if let Some(requests) = requests {
            if !requests.add(run, entries, gaps.is_empty(), charged) {
                *missing += 1;
                if gaps.len() < 100 {
                    gaps.push(json!({"domain":"manifest","reason":"limit"}));
                }
            }
        }
    }

    pub fn reset(&mut self, now: Listing) {
        self.docs.retain(|p, _| self.listing.get(p) == now.get(p));
        self.document_bytes = self.docs.keys().map(|path| self.listing[path].size as usize).sum();
        self.listing = now;
        self.ready = false;
    }

    pub async fn prepare(&mut self, reader: &StoreReader, root: &Path) -> Result<(), ReadError> {
        let mut left = 64;
        let mut bytes_left = 8 * 1024 * 1024;
        for path in self.listing.keys() {
            if self.docs.contains_key(path) {
                continue;
            }
            let number = ledger_number(path);
            let manifest = path == &root.clone().join("run.json");
            if number.is_none() && !manifest && path.filename() != Some(ATTEMPTS_FILE) {
                continue;
            }
            let size = self.listing[path].size;
            if size > 8 * 1024 * 1024 || self.document_bytes + size as usize > super::index::CACHE_BYTES {
                return Err(ReadError::too_large("measurement metadata", size, 8 * 1024 * 1024));
            }
            if left == 0 || size > bytes_left {
                return Ok(());
            }
            bytes_left -= size;
            left -= 1;
            let bytes = fetch(reader, path, size).await?;
            let doc = if manifest {
                let safe = std::str::from_utf8(&bytes)
                    .ok()
                    .and_then(crate::manifest::sanitize)
                    .map(|s| s.into_owned());
                if let Some(len) = safe.as_ref().map(String::len).filter(|n| *n > 8 * 1024 * 1024) {
                    return Err(ReadError::too_large(
                        "measurement metadata",
                        len as u64,
                        8 * 1024 * 1024,
                    ));
                }
                Document::Manifest(safe)
            } else if let Some(n) = number {
                let entry = Membership::read(&bytes, n).ok_or_else(|| ReadError::unreadable(path, "invalid ledger"))?;
                Document::Ledger(entry)
            } else {
                let order = serde_json::from_slice(&bytes)
                    .ok()
                    .and_then(|doc| AttemptOrder::from_json(&doc));
                Document::Order(order)
            };
            self.document_bytes += size as usize;
            self.docs.insert(path.clone(), doc);
        }
        self.parts = self.committed(root)?;
        self.ready = true;
        Ok(())
    }

    fn committed(&self, root: &Path) -> Result<BTreeMap<Path, Part>, ReadError> {
        let mut parts = BTreeMap::new();
        let mut ledgers = BTreeMap::new();
        let mut orders = BTreeMap::new();
        for (path, doc) in &self.docs {
            let Some(scope) = scope(root, path) else { continue };
            match doc {
                Document::Manifest(_) => continue,
                Document::Order(None) => continue,
                Document::Order(Some(order)) => {
                    orders.insert(scope.rank, order.clone());
                }
                Document::Ledger(entry) => {
                    let prefix = ledgers.entry(scope).or_insert_with(Prefix::default);
                    let before = prefix.totals.part.files + prefix.totals.scalars.files;
                    prefix
                        .extend(entry)
                        .ok_or_else(|| ReadError::unreadable(path, "inconsistent ledger history"))?;
                    let count_before = parts.len();
                    let dir = path.parent().and_then(|p| p.parent()).ok_or_else(changed)?;
                    for f in &entry.files {
                        let location = dir.clone().join(f.key.as_str());
                        let scalar = f.kind == FileKind::Scalars;
                        let range = if scalar {
                            name_seqs(&location)
                        } else {
                            name_steps(&location)
                        };
                        if f.first > f.last
                            || f.rows == 0
                            || f.bytes == 0
                            || range != Some((f.first, f.last))
                            || location.filename() != Some(f.key.as_str())
                        {
                            return Err(ReadError::unreadable(path, "invalid file identity"));
                        }
                        let part = Part {
                            scope,
                            scalar,
                            first: f.first,
                            last: f.last,
                            size: f.bytes,
                            rows: Some(f.rows),
                            cut: None,
                            order: 0,
                        };
                        if parts.insert(location, part).is_some_and(|old| old != part) {
                            return Err(ReadError::unreadable(path, "conflicting ledger entries"));
                        }
                    }
                    let added = prefix.totals.part.files + prefix.totals.scalars.files - before;
                    if (parts.len() - count_before) as u64 != added {
                        return Err(ReadError::unreadable(path, "duplicate ledger file"));
                    }
                }
            }
        }
        for (path, meta) in &self.listing {
            let Some(scope) = scope(root, path) else { continue };
            if ledgers.contains_key(&scope) {
                continue;
            }
            let Some((first, last)) = name_steps(path).or_else(|| name_seqs(path)) else {
                continue;
            };
            parts.insert(
                path.clone(),
                Part {
                    scope,
                    scalar: name_seqs(path).is_some(),
                    first,
                    last,
                    size: meta.size,
                    rows: None,
                    cut: None,
                    order: 0,
                },
            );
        }
        Self::order(&mut parts, Some(orders));
        Ok(parts)
    }

    /// Stored parts follow the attempt ledger, captures follow the original stream.
    pub fn order(parts: &mut BTreeMap<Path, Part>, mut orders: Option<BTreeMap<i32, AttemptOrder>>) {
        let mut starts = BTreeMap::<i32, BTreeMap<i64, Option<i64>>>::new();
        let mut observed = BTreeMap::<i32, Vec<i64>>::new();
        for part in parts.values() {
            let first = starts
                .entry(part.scope.rank)
                .or_default()
                .entry(part.scope.attempt)
                .or_insert_with(|| {
                    if orders.is_none() {
                        observed.entry(part.scope.rank).or_default().push(part.scope.attempt);
                    }
                    None
                });
            if !part.scalar {
                *first = Some(first.map_or(part.first, |old| old.min(part.first)))
            }
        }
        let mut cuts = BTreeMap::new();
        for (rank, first) in starts {
            let order = if let Some(orders) = &mut orders {
                let stored = first.keys().copied().collect::<Vec<_>>();
                let mut order = orders
                    .remove(&rank)
                    .unwrap_or_else(|| AttemptOrder::legacy(&stored, None));
                order.place_unlisted(&stored);
                order.attempts()
            } else {
                observed.remove(&rank).unwrap()
            };
            let sequence = order
                .into_iter()
                .map(|a| (a, first.get(&a).copied().flatten()))
                .collect::<Vec<_>>();
            let limits = super::super::rank_view::cutoffs(&sequence);
            for (position, (attempt, _)) in sequence.into_iter().enumerate() {
                cuts.insert(Scope { rank, attempt }, (position, limits[&attempt]));
            }
        }
        for part in parts.values_mut() {
            part.order = cuts[&part.scope].0;
            part.cut = cuts[&part.scope].1.filter(|step| part.scalar || *step <= part.last);
        }
    }
}
