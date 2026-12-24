//! The JSON documents of a run and of its ranks: the run's status (`watchdog.json`, [`STATUS_FILE`]) and manifest
//! (`run.json`, [`MANIFEST_FILE`]), and each rank's report (`incidents.json`, [`INCIDENTS_FILE`]), each replaced
//! whole by one put and read back whole.
//!
//! It uses `Storage` (its store and root), `object_store`'s get and put, and serde_json.

use bytes::Bytes;
use object_store::path::Path;
use object_store::{ObjectStoreExt, PutPayload};

use crate::catalog::events::CatalogEvent;

use super::{Error, Storage};

/// The rank's report: `runs/<run_id>/rank=<rank>/incidents.json`, what the judge found (through the judge's
/// intake), or, in a store written before Nov 30, 2026, what the server's own detectors found.
pub const INCIDENTS_FILE: &str = "incidents.json";

/// The run's status, `runs/<run_id>/watchdog.json`, and its manifest, `runs/<run_id>/run.json`.
pub const STATUS_FILE: &str = "watchdog.json";
pub const MANIFEST_FILE: &str = "run.json";

impl Storage {
    /// A finished status is normally skipped at startup. Recheck a run reopened while
    /// recording was off, even if the server never got the new owner's end.
    pub(crate) async fn recheck_status(&self, run_id: &str) -> Result<(), Error> {
        let path = self.root.clone().join("watchdog-recheck").join(run_id);
        self.store.put(&path, PutPayload::new()).await?;
        Ok(())
    }

    pub(crate) async fn statuses_to_recheck(&self) -> Result<std::collections::HashSet<String>, Error> {
        let dir = self.root.clone().join("watchdog-recheck");
        let listed = self.store.list_with_delimiter(Some(&dir)).await?;
        Ok(listed
            .objects
            .into_iter()
            .filter_map(|object| object.location.filename().map(String::from))
            .collect())
    }

    pub(crate) async fn status_rechecked(&self, run_id: &str) -> Result<(), Error> {
        let path = self.root.clone().join("watchdog-recheck").join(run_id);
        self.store.delete(&path).await?;
        Ok(())
    }

    /// Replaces `runs/<run_id>/watchdog.json`, the run's progress status. One `PUT`: a reader
    /// sees the old document or the new one, never a mixture, on local disk (`object_store`
    /// writes a temporary file and renames it), S3 and GCS alike. Never another run's ([`Storage::own_folder`]).
    pub async fn write_status(&self, run_id: &str, document: &serde_json::Value) -> Result<(), Error> {
        self.write_status_document(run_id, document).await
    }

    pub(crate) async fn write_status_document(
        &self,
        run_id: &str,
        document: &impl serde::Serialize,
    ) -> Result<(), Error> {
        self.own_folder(run_id)?;
        let path = self.status_path(run_id);
        let bytes = Bytes::from(serde_json::to_vec_pretty(document)?);
        self.store.put(&path, PutPayload::from(bytes.clone())).await?;
        self.offer(|| CatalogEvent::Status {
            run_id: run_id.to_string(),
            document: bytes,
        });
        Ok(())
    }

    fn status_path(&self, run_id: &str) -> Path {
        self.root.clone().join("runs").join(run_id).join(STATUS_FILE)
    }

    /// `runs/<run_id>/watchdog.json` as it was last written, or none if it was never written or
    /// is not JSON.
    pub async fn read_status(&self, run_id: &str) -> Result<Option<serde_json::Value>, Error> {
        Ok(self
            .read_status_text(run_id)
            .await?
            .and_then(|text| serde_json::from_slice(&text).ok()))
    }

    /// The judge's extension integers can be wider than a `serde_json::Value` represents.
    pub(crate) async fn read_status_text(&self, run_id: &str) -> Result<Option<Bytes>, Error> {
        self.read_document_text(self.status_path(run_id)).await
    }

    /// The rank's `incidents.json` as it was last written, or none if it was never written or is not
    /// JSON. Only tests read it.
    #[cfg(test)]
    pub async fn read_incidents(&self, run_id: &str, rank: i32) -> Result<Option<serde_json::Value>, Error> {
        match self.store.get(&self.rank_dir(run_id, rank).join(INCIDENTS_FILE)).await {
            Ok(response) => Ok(serde_json::from_slice(&response.bytes().await?).ok()),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub(crate) async fn read_manifest_text(&self, run_id: &str, limit: usize) -> Result<Option<Bytes>, Error> {
        self.read_bounded_document(self.manifest_path(run_id), limit as u64)
            .await
    }

    pub(crate) fn pending_manifest<'a>(
        &'a self,
        run_id: &'a str,
    ) -> Option<crate::catalog::events::PendingManifest<'a>> {
        self.events.as_ref().map(|events| events.pending_manifest(run_id))
    }

    /// Replaces `runs/<run_id>/run.json`, the run's manifest: its project, name and setup. `text` is stored as it is,
    /// after the caller sanitizes and merges it (one JSON object), so that a value this server's parser would
    /// change, an integer past 64 bits, is read back as it was sent.
    pub async fn write_manifest_text(&self, run_id: &str, text: Bytes) -> Result<(), Error> {
        let mut reservation = self.reserve_folder(run_id)?;
        let path = self.manifest_path(run_id);
        // Cancellation or a lost reply can leave a manifest behind. Only a definite absence frees the name.
        if let Some(name) = &mut reservation {
            name.keep = true;
        }
        if let Err(error) = self.store.put(&path, PutPayload::from(text.clone())).await {
            if let Some(events) = &self.events {
                events.mark_stale(run_id);
            }
            if let Some(name) = &mut reservation {
                name.keep = !matches!(self.store.head(&path).await, Err(object_store::Error::NotFound { .. }))
                    || !self.run_folder_absent(run_id).await;
            }
            return Err(error.into());
        }
        self.offer_manifest(run_id, text);
        Ok(())
    }

    pub(crate) fn offer_manifest(&self, run_id: &str, text: Bytes) {
        self.offer(|| CatalogEvent::Manifest {
            run_id: run_id.to_string(),
            document: text,
        });
    }

    /// [`Storage::write_manifest_text`] of `document`, written as pretty JSON; for tests and tools.
    pub async fn write_manifest(&self, run_id: &str, document: &serde_json::Value) -> Result<(), Error> {
        self.write_manifest_text(run_id, Bytes::from(serde_json::to_vec_pretty(document)?))
            .await
    }

    fn manifest_path(&self, run_id: &str) -> Path {
        self.root.clone().join("runs").join(run_id).join(MANIFEST_FILE)
    }

    /// The rank's `incidents.json` as the text stored, or none if it was never written. For the judge's intake,
    /// which reads a report without building a tree of it (`judge::read_report`).
    pub async fn read_incidents_text(&self, run_id: &str, rank: i32) -> Result<Option<Bytes>, Error> {
        self.read_document_text(self.rank_dir(run_id, rank).join(INCIDENTS_FILE))
            .await
    }

    pub(super) async fn read_document_text(&self, path: Path) -> Result<Option<Bytes>, Error> {
        self.read_bounded_document(path, u64::MAX).await
    }

    async fn read_bounded_document(&self, path: Path, limit: u64) -> Result<Option<Bytes>, Error> {
        match self.store.get(&path).await {
            Ok(response) if response.meta.size > limit => Err(format!("{path} is too large").into()),
            Ok(response) => Ok(Some(response.bytes().await?)),
            // LocalFileSystem reports an existing directory as a synthetic NotFound.
            // Confirm it by listing its parent, without an extra read on an ordinary ENOENT.
            Err(object_store::Error::NotFound { source, .. })
                if source
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|e| e.raw_os_error().is_none()) =>
            {
                let listed = self.store.list_with_delimiter(path.parent().as_ref()).await?;
                if listed.common_prefixes.contains(&path) {
                    return Err(format!("{path} is a directory").into());
                }
                Ok(None)
            }
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Replaces `runs/<run_id>/rank=<rank>/incidents.json` with `text` as it is (a judge's report, one JSON object
    /// checked by the intake), one `PUT` as [`Storage::write_incidents`], and offers it to the catalog.
    pub async fn write_incidents_text(&self, run_id: &str, rank: i32, text: Bytes) -> Result<(), Error> {
        let path = self.rank_dir(run_id, rank).join(INCIDENTS_FILE);
        self.store.put(&path, PutPayload::from(text.clone())).await?;
        self.offer(|| CatalogEvent::Report {
            run_id: run_id.to_string(),
            rank,
            document: text,
        });
        Ok(())
    }

    /// Replaces `runs/<run_id>/rank=<rank>/incidents.json` with `document`, written as pretty JSON. The judge's
    /// reports are written as their text (`write_incidents_text`); this one is for tests and tools.
    pub async fn write_incidents(&self, run_id: &str, rank: i32, document: &serde_json::Value) -> Result<(), Error> {
        let path = self.rank_dir(run_id, rank).join(INCIDENTS_FILE);
        let bytes = Bytes::from(serde_json::to_vec_pretty(document)?);
        self.store.put(&path, PutPayload::from(bytes.clone())).await?;
        self.offer(|| CatalogEvent::Report {
            run_id: run_id.to_string(),
            rank,
            document: bytes,
        });
        Ok(())
    }
}
