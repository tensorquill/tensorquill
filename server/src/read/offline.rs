//! Private, length-prefixed stdio for one local measurement reader. No server startup.
use super::{parse_rank, possible_run_id, Query, ReadError, StoreReader};
use crate::storage::Error;
use object_store::local::LocalFileSystem;
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

const REQUEST_BYTES: usize = 16 * 1024;
const RESPONSE_BYTES: usize = 2 * 1024 * 1024 + 1024;

fn receive(input: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut length = [0; 4];
    if input.read(&mut length[..1])? == 0 {
        return Ok(None);
    }
    input.read_exact(&mut length[1..])?;
    let n = u32::from_be_bytes(length) as usize;
    if !(1..=REQUEST_BYTES).contains(&n) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut data = vec![0; n];
    input.read_exact(&mut data)?;
    Ok(Some(data))
}

fn send(output: &mut impl Write, text: &str) -> io::Result<()> {
    output.write_all(&(text.len() as u32).to_be_bytes())?;
    output.write_all(text.as_bytes())?;
    output.flush()
}

#[derive(Deserialize)]
struct Request {
    request_id: u64,
    #[serde(flatten)]
    fields: serde_json::Map<String, Value>,
}

impl Request {
    fn query(&self, rank: Option<&str>) -> Option<(Query, bool)> {
        if self.fields.len() != 2 {
            return None;
        }
        let project = match self.fields.get("op")?.as_str()? {
            "list_measurements" => false,
            "get_measurement" => true,
            _ => return None,
        };
        let mut query = Query::default();
        for (name, value) in self.fields.get("selectors")?.as_object()? {
            let text = match (project, name.as_str()) {
                (_, "rank" | "attempt" | "limit")
                | (true, "step" | "seq" | "ordinal" | "index" | "from_step" | "to_step") => value.as_i64()?.to_string(),
                (_, "page_token")
                | (false, "q")
                | (true, "id" | "generation" | "mode" | "field" | "resolution" | "fragment_token") => {
                    value.as_str()?.to_owned()
                }
                (_, "fragments") | (false, "training" | "recovery") if value == true => "true".into(),
                _ => return None,
            };
            query.pairs.push((name.clone(), text));
        }
        if rank.is_some_and(|r| query.get("rank") != Some(r))
            || project && !matches!(query.get("mode"), Some("point" | "rows"))
        {
            return None;
        }
        Some((query, project))
    }
}

// LocalFileSystem follows links outside its prefix. Refuse indirect or special files
// before listing a saved source, including changes since the previous request.
fn check_tree(dir: &Path, depth: usize) -> io::Result<()> {
    if depth == 0 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            check_tree(&entry.path(), depth - 1)?;
        } else if !kind.is_file() {
            return Err(io::ErrorKind::InvalidData.into());
        }
    }
    Ok(())
}

pub(super) struct Source {
    folder: PathBuf,
    original: fs::Metadata,
    prefix: object_store::path::Path,
}

impl Source {
    pub(super) fn checked_prefix(&self) -> Result<&object_store::path::Path, ReadError> {
        let current = self.folder.canonicalize().map_err(ReadError::store)?;
        if current != self.folder {
            return Err(ReadError::view_changed());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let now = current.metadata().map_err(ReadError::store)?;
            if now.dev() != self.original.dev() || now.ino() != self.original.ino() {
                return Err(ReadError::view_changed());
            }
        }
        check_tree(&current, 32).map_err(ReadError::store)?;
        Ok(&self.prefix)
    }
}

/// Serve a single saved run on private pipes until EOF. The dashboard owns the
/// discovery cache, continuation and projection rules for both transports.
pub async fn offline_measurements(folder: &Path, rank: Option<&str>) -> Result<(), Error> {
    let invalid = "invalid saved measurement source";
    let run = folder
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| possible_run_id(s))
        .ok_or(invalid)?;
    if !folder.is_absolute() || folder.is_symlink() {
        return Err(invalid.into());
    }
    let root = folder.canonicalize()?;
    if root.file_name() != folder.file_name() {
        return Err(invalid.into());
    }
    let prefix = match rank {
        Some(r) => format!("rank={}", parse_rank(r).map_err(|_| invalid)?),
        None => String::new(),
    };
    let source = root.join(&prefix);
    let original = fs::symlink_metadata(&source)?;
    if !original.is_dir() {
        return Err(invalid.into());
    }
    let store = LocalFileSystem::new_with_prefix(&root)?;
    let mut reader = StoreReader::new(Arc::new(store), Default::default());
    reader.offline = Some(Arc::new(Source {
        folder: source,
        original,
        prefix: prefix.into(),
    }));
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    send(&mut output, r#"{"reader":1}"#)?;
    while let Some(frame) = receive(&mut input)? {
        let request: Request = serde_json::from_slice(&frame)?;
        let id = request.request_id;
        let answer = match request.query(rank) {
            None => Err("invalid_selection"),
            Some((query, project)) => {
                let page =
                    tokio::time::timeout(Duration::from_secs(10), reader.measurements(run, &query, project)).await?;
                page.map_err(|e| match e.code {
                    "bad_parameter" => "invalid_selection",
                    "view_changed" => "stale_selection",
                    _ => "unavailable",
                })
            }
        };
        let reply = match answer {
            Ok(page) if page.len() + 64 <= RESPONSE_BYTES => format!(r#"{{"request_id":{id},"result":{page}}}"#),
            other => {
                let reason = other.err().unwrap_or("reply_too_large");
                format!(r#"{{"request_id":{id},"error":"{reason}"}}"#)
            }
        };
        send(&mut output, &reply)?;
    }
    Ok(())
}
