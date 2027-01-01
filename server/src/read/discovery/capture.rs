//! A single Python-validated capture stream. Keep compact JSON until the shared
//! discovery or projection scan needs the observations in a chunk.
use super::{
    changed,
    inventory::{Inventory, Part},
    projection, ReadError, Run, Scope, Search,
};
use crate::read::{parse_rank, possible_run_id, Query};
use bytes::Bytes;
use object_store::path::Path;
use serde::Deserialize;
use serde_json::value::RawValue;

pub(in crate::read) const FRAME: usize = 8 * 1024 * 1024;
const INVALID: &str = "invalid_selection";
const LARGE: &str = "reply_too_large";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Begin {
    run_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rows<'a> {
    #[serde(borrow)]
    rows: Vec<&'a RawValue>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct End {
    count: usize,
    #[serde(default)]
    incomplete_history: bool,
}

#[derive(Deserialize)]
pub(super) struct Identity<'a> {
    run_id: String,
    rank: i32,
    attempt: i64,
    pub step: i64,
    pub seq: Option<i64>,
    record: Option<String>,
    pub schema_version: Option<i32>,
    #[serde(borrow)]
    weights_unchanged: Option<&'a RawValue>,
}

struct Upload {
    name: String,
    bytes: usize,
    count: usize,
    chunks: Vec<(Part, Vec<u8>)>,
}

impl Upload {
    fn push(&mut self, row: &RawValue) -> Result<(), &'static str> {
        if !row.get().starts_with('{') {
            return Err(INVALID);
        }
        let id: Identity = serde_json::from_str(row.get()).map_err(|_| INVALID)?;
        if id.run_id != self.name
            || parse_rank(&id.rank.to_string()).is_err()
            || id.step < 0
            || id.attempt < 0
            || !matches!(
                (id.schema_version, id.record.as_deref(), id.seq),
                (Some(2), Some("scalars"), Some(0..)) | (None | Some(0 | 1), None | Some("step"), None)
            )
        {
            return Err(INVALID);
        }
        let list = id
            .weights_unchanged
            .filter(|v| v.get().starts_with('['))
            .map_or(0, |v| v.get().len());
        let size = row.get().len() + 1;
        self.bytes += size;
        if list > 4 * 1024 * 1024 || size - list > 1024 * 1024 || self.bytes > 128 * 1024 * 1024 {
            return Err(LARGE);
        }
        let scope = Scope {
            rank: id.rank,
            attempt: id.attempt,
        };
        let scalar = id.seq.is_some();
        let coordinate = id.seq.unwrap_or(id.step);
        if self.chunks.last().is_none_or(|(part, body)| {
            part.scope != scope || part.scalar != scalar || part.rows == Some(256) || body.len() + size > FRAME
        }) {
            if self.chunks.len() >= 65_536 {
                return Err(LARGE);
            }
            self.chunks.push((
                Part {
                    scope,
                    scalar,
                    first: coordinate,
                    last: coordinate,
                    size: 0,
                    rows: Some(0),
                    cut: None,
                    order: 0,
                },
                Vec::new(),
            ));
        }
        let (part, body) = self.chunks.last_mut().unwrap();
        part.first = part.first.min(coordinate);
        part.last = part.last.max(coordinate);
        *part.rows.as_mut().unwrap() += 1;
        body.extend_from_slice(row.get().as_bytes());
        body.push(b'\n');
        part.size = body.len() as u64;
        self.count += 1;
        Ok(())
    }

    fn finish(self) -> Result<Run, &'static str> {
        let mut run = Run::new(self.name, true).map_err(|_| "unavailable")?;
        for (i, (part, raw)) in self.chunks.into_iter().enumerate() {
            let path = Path::from(format!("{i:05}"));
            run.inventory.parts.insert(path.clone(), part);
            run.inventory.capture.insert(path, Bytes::from(raw.into_boxed_slice()));
        }
        Inventory::order(&mut run.inventory.parts, None);
        run.inventory.ready = true;
        run.generation = crate::storage::new_store_id().map_err(|_| "unavailable")?;
        Ok(run)
    }
}

#[derive(Default)]
pub(in crate::read) struct Capture {
    upload: Option<Upload>,
    ready: Option<(Run, projection::Pending)>,
}

impl Capture {
    pub(in crate::read) fn interrupt(&mut self) {
        self.upload = None;
    }

    /// Taking the old state before validation makes every failed upload terminal.
    pub(in crate::read) fn control(&mut self, op: &str, selectors: &RawValue) -> Result<String, &'static str> {
        let old = self.upload.take();
        self.ready = None;
        if !selectors.get().starts_with('{') {
            return Err(INVALID);
        }
        match op {
            "capture_begin" => {
                let Begin { run_id } = serde_json::from_str(selectors.get()).map_err(|_| INVALID)?;
                if !run_id.is_empty() && !possible_run_id(&run_id) {
                    return Err(INVALID);
                }
                self.upload = Some(Upload {
                    name: run_id,
                    bytes: 0,
                    count: 0,
                    chunks: Vec::new(),
                });
            }
            "capture_rows" => {
                let mut upload = old.ok_or(INVALID)?;
                let Rows { rows } = serde_json::from_str(selectors.get()).map_err(|_| INVALID)?;
                if !(1..=1024).contains(&rows.len()) {
                    return Err(INVALID);
                }
                for row in rows {
                    upload.push(row)?;
                }
                self.upload = Some(upload);
            }
            "capture_end" => {
                let End {
                    count,
                    incomplete_history,
                } = serde_json::from_str(selectors.get()).map_err(|_| INVALID)?;
                let upload = old.filter(|u| count > 0 && u.count == count).ok_or(INVALID)?;
                let mut run = upload.finish()?;
                run.incomplete_history = incomplete_history || run.name.is_empty();
                self.ready = Some((run, projection::Pending::default()));
            }
            _ => return Err(INVALID),
        }
        Ok("{}".into())
    }

    pub(in crate::read) async fn read(&mut self, query: &Query, project: bool) -> Result<String, ReadError> {
        self.upload = None;
        let (run, pending) = self.ready.as_mut().ok_or_else(changed)?;
        if query.get("fragments") != Some("true") {
            return Err(ReadError::bad_parameter("fragments", "expected true"));
        }
        if project {
            let (cancel, _owner) = tokio::sync::watch::channel(());
            projection::read(None, run, query, pending, &cancel).await
        } else {
            run.read(None, &Search::parse(query)?, query.get("page_token")).await
        }
    }
}
