//! One bounded summary per immutable part. Many fields on a training part share
//! the same first and last occurrence, so retain those coordinates only once.
use object_store::path::Path;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Arc;

use super::inventory::{listing, Inventory, Listing, Part};
use super::{changed, hmac, records, Entries, Key, ReadError, Samples, Scope, Search, StoreReader, Views};
use crate::storage::new_store_id;

pub(super) const CACHE_BYTES: usize = 32 * 1024 * 1024;
pub(super) const MAX_PART_BYTES: u64 = 64 * 1024 * 1024;

type Summary = BTreeMap<(Samples, Option<Samples>), Vec<Arc<Key>>>;
// Charge the part's observations and the run's sorted lookup, including repeats.
pub(super) const POLL_BYTES: usize = size_of::<i64>() + size_of::<(Scope, i64)>();
type Saved = Result<(Summary, super::Launch, Box<[i64]>), &'static str>;
pub(super) type Register = BTreeMap<Arc<Key>, Views>;

pub(super) struct Run {
    pub(super) name: String,
    pub(super) fragments: bool,
    pub(super) generation: String,
    pub(super) signing: hmac::Key,
    pub(super) parts: BTreeMap<Path, (Part, Saved)>,
    pub(super) sorted: Register,
    pub(super) inventory: Inventory,
    pub(super) gaps: Vec<Value>,
    pub(super) missing: usize,
    pub(super) incomplete_history: bool,
    charged: usize,
    polls: Vec<(Scope, i64)>,
}

impl Samples {
    fn straddles(&self, cut: Option<i64>) -> bool {
        cut.is_some_and(|step| self.first.is_some_and(|p| p.step < step) && self.last.is_some_and(|p| p.step >= step))
    }
}

fn compatible(old: &Part, part: &Part, saved: &Saved) -> bool {
    if (Part {
        cut: part.cut,
        order: part.order,
        ..*old
    }) != *part
    {
        return false;
    }
    saved
        .as_ref()
        .is_ok_and(|(groups, _, _)| part.cut == old.cut || !groups.keys().any(|(all, _)| all.straddles(part.cut)))
}

fn charge(groups: &Summary, register: &Register) -> usize {
    groups
        .values()
        .map(|keys| {
            640 + keys.capacity() * size_of::<Arc<Key>>()
                + keys
                    .iter()
                    .filter(|k| !register.contains_key(*k))
                    .map(|k| k.cost())
                    .sum::<usize>()
        })
        .sum()
}

fn merge(register: &mut Register, groups: &Summary, part: &Part) {
    for ((all, prefix), keys) in groups {
        for key in keys {
            let item = register.entry(key.clone()).or_default();
            item.all.merge(all);
            if part.cut.is_none_or(|step| all.last.is_some_and(|p| p.step < step)) {
                item.resolved.merge(all);
            } else if all.straddles(part.cut) {
                if let Some(prefix) = prefix {
                    item.resolved.merge(prefix);
                }
            }
        }
    }
}

impl Run {
    pub(super) fn new(name: String, fragments: bool) -> Result<Self, ReadError> {
        let secret = new_store_id().map_err(ReadError::internal)?;
        Ok(Self {
            name,
            fragments,
            generation: String::new(),
            signing: hmac::Key::new(hmac::HMAC_SHA256, secret.as_bytes()),
            inventory: Inventory::default(),
            parts: BTreeMap::new(),
            sorted: Register::new(),
            gaps: Vec::new(),
            charged: 0,
            polls: Vec::new(),
            missing: 0,
            incomplete_history: false,
        })
    }

    pub(super) fn cost(&self) -> usize {
        self.charged + self.inventory.cost() + self.parts.len() * 512
    }

    pub(super) fn sample_order(&self, scope: Scope, id: i64) -> Option<usize> {
        let at = self.polls.binary_search(&(scope, id)).ok()?;
        Some(at + 1 - self.polls.partition_point(|(writer, _)| *writer < scope))
    }

    fn reset(&mut self, now: Listing) -> Result<(), ReadError> {
        self.generation = new_store_id().map_err(ReadError::internal)?;
        self.parts
            .retain(|p, (_, read)| read.is_ok() && now.get(p) == self.inventory.listing.get(p));
        self.inventory.reset(now);
        self.sorted.clear();
        self.polls = Vec::new();
        self.gaps.clear();
        self.missing = 0;
        Ok(())
    }

    pub(super) fn scanning(&self) -> bool {
        !self.inventory.ready || self.parts.len() < self.inventory.parts.len()
    }

    pub(super) async fn read(
        &mut self,
        reader: Option<&StoreReader>,
        search: &Search,
        token: Option<&str>,
    ) -> Result<String, ReadError> {
        let now = listing(reader, &self.name).await?;
        let retry = token.is_none()
            && !self.gaps.is_empty()
            && !self.scanning()
            && self
                .parts
                .values()
                .any(|(_, read)| matches!(read, Err("store_unavailable")));
        if self.generation.is_empty() || now != self.inventory.listing || retry {
            self.reset(now)?;
        }
        let mut offset = 0;
        if let Some(token) = token {
            offset = usize::from_str_radix(&token[..8], 16).map_err(|_| changed())?;
            if self.token(search, offset) != token {
                return Err(changed());
            }
            if offset >= super::SCANNING {
                offset = 0
            }
        }
        if self.scanning() {
            self.advance(reader).await?;
            let after = listing(reader, &self.name).await?;
            if after != self.inventory.listing {
                self.reset(after)?;
                return Err(changed());
            }
        }
        if let Some(rank) = search.rank {
            if self.inventory.ready
                && !self.inventory.parts.values().any(|p| p.scope.rank == rank)
                && match reader {
                    Some(store) => !store.has_rank(&self.name, rank).await?,
                    None => true,
                }
            {
                return Err(ReadError::new(404, "rank_not_found", "No measurements for this rank."));
            }
        }
        Ok(self.page(
            search,
            offset,
            &reader.map(|r| r.run_dir(&self.name)).unwrap_or_default(),
        ))
    }

    async fn load(&self, reader: Option<&StoreReader>, path: &Path, part: &Part) -> Saved {
        if reader.is_some() {
            let meta = self.inventory.listing.get(path).ok_or("missing")?;
            if meta.size != part.size {
                return Err("unreadable");
            }
        }
        if part.size > MAX_PART_BYTES {
            return Err("limit");
        }
        let bytes = self
            .inventory
            .body(reader, path, part.size)
            .await
            .map_err(|_| "store_unavailable")?;
        let mut entries = Entries::default();
        let launch = records::read(bytes, self, part, &mut entries)?;
        let mut groups = Summary::new();
        for (key, v) in entries.values {
            let prefix = v.all.straddles(part.cut).then_some(v.resolved);
            let shared = self
                .sorted
                .get_key_value(&key)
                .map_or_else(|| Arc::new(key), |(k, _)| k.clone());
            groups.entry((v.all, prefix)).or_default().push(shared);
        }
        Ok((groups, launch, entries.polls.into_boxed_slice()))
    }

    async fn advance(&mut self, reader: Option<&StoreReader>) -> Result<(), ReadError> {
        if !self.inventory.ready {
            let store = reader.ok_or_else(changed)?;
            self.inventory.prepare(store, &store.run_dir(&self.name)).await?;
            if !self.inventory.ready {
                return Ok(());
            }
            self.charged = 0;
            self.parts.retain(|p, (old, saved)| {
                let Some(part) = self.inventory.parts.get(p) else {
                    return false;
                };
                if !compatible(old, part, saved) {
                    return false;
                }
                if let Ok((groups, _, polls)) = saved {
                    self.charged += charge(groups, &self.sorted) + polls.len() * POLL_BYTES;
                    merge(&mut self.sorted, groups, part);
                }
                true
            });
        }
        let mut left = super::super::PARTS_AT_ONCE;
        let mut bytes = 0;
        for (path, part) in &self.inventory.parts {
            if self.parts.contains_key(path) {
                continue;
            }
            if bytes > 0 && part.size <= MAX_PART_BYTES && bytes + part.size > MAX_PART_BYTES {
                break;
            }
            bytes += part.size.min(MAX_PART_BYTES);
            let mut read = self.load(reader, path, part).await;
            if let Ok((groups, _, polls)) = &read {
                let cost = charge(groups, &self.sorted) + polls.len() * POLL_BYTES;
                if self.charged + cost > CACHE_BYTES {
                    read = Err("limit")
                } else {
                    self.charged += cost;
                    merge(&mut self.sorted, groups, part);
                }
            }
            if let Err(reason) = read {
                self.missing += 1;
                if self.gaps.len() < 100 {
                    self.gaps.push(part.missing(reason));
                }
            }
            self.parts.insert(path.clone(), (*part, read));
            left -= 1;
            if left == 0 {
                break;
            }
        }
        if !self.scanning() {
            let count = self
                .parts
                .values()
                .filter_map(|(_, s)| s.as_ref().ok())
                .map(|(_, _, ids)| ids.len())
                .sum();
            self.polls = Vec::with_capacity(count);
            for (part, read) in self.parts.values() {
                if let Ok((_, _, ids)) = read {
                    self.polls.extend(ids.iter().map(|id| (part.scope, *id)));
                }
                if read
                    .as_ref()
                    .is_ok_and(|(groups, _, _)| groups.values().flatten().any(|k| k.family == "column"))
                {
                    self.missing += 1;
                    if self.gaps.len() < 100 {
                        let mut gap = part.missing("unreadable");
                        gap["indexed_columns"] = Value::Bool(true);
                        self.gaps.push(gap);
                    }
                }
            }
            self.polls.sort_unstable();
            self.polls.dedup();
            self.inventory.add_requests(
                &reader.map(|r| r.run_dir(&self.name)).unwrap_or_default(),
                &self.name,
                &mut self.sorted,
                &mut self.gaps,
                &mut self.missing,
                &mut self.charged,
            );
        }
        Ok(())
    }
}
