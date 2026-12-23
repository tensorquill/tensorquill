//! Which run a folder `runs/<run_id>` belongs to. A store on a disk that folds case (macOS's by default) has one folder
//! for `Run` and `run`, so two runs whose IDs differ only in the case of a letter would share their parts, their ledger
//! and their status. There the folder is the run's that made it, and another's use of it is refused
//! ([`Storage::own_folder`], [`RunIdTaken`]). A run ID is ASCII (`read::possible_run_id`), so only ASCII letters fold.
//!
//! It uses `Storage` (its store and root, `list_runs`) and `object_store`'s HEAD.

use std::collections::HashMap;
use std::sync::Mutex;

use object_store::ObjectStoreExt;

use super::{Error, Storage, STORE_FILE};
use crate::lock::locked;

/// The run each folder under `runs/` belongs to, by the folder's name in lower case; none for a store that tells cases
/// apart, where each run ID has a folder of its own.
pub(super) type RunNames = Option<Mutex<HashMap<String, RunName>>>;

pub(super) struct RunName {
    run_id: String,
    /// Some while only streams and placements have reserved the name. None once the run owns it.
    pending: Option<usize>,
}

/// Opening a stream reserves a spelling until the last such stream ends or a writer takes ownership.
pub(crate) struct Reservation<'a> {
    names: &'a Mutex<HashMap<String, RunName>>,
    lower: String,
    /// Keep ownership on drop, including cancellation during a write whose outcome is unknown.
    pub(crate) keep: bool,
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        let mut names = locked(self.names);
        let name = names.get_mut(&self.lower).unwrap();
        if self.keep {
            name.pending = None;
        } else if let Some(count) = &mut name.pending {
            *count -= 1;
            if *count == 0 {
                names.remove(&self.lower);
            }
        }
    }
}

/// `runs/<run_id>` is the folder of another run on this store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunIdTaken {
    pub run_id: String,
    /// The run whose folder it is.
    pub by: String,
}

impl std::fmt::Display for RunIdTaken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "run ID {} differs only in the case of its letters from {}, a run of this store, and the store's disk keeps \
             the two in one folder, so nothing of it is taken; give the run another ID",
            self.run_id, self.by
        )
    }
}

impl std::error::Error for RunIdTaken {}

impl Storage {
    /// Refuses `run_id` when its folder is another run's; otherwise the folder is `run_id`'s from now on. Asks nothing
    /// of the store, and refuses nothing before the store's ID was read (`Storage::load_run_names`), which the binary
    /// does before it listens.
    pub fn own_folder(&self, run_id: &str) -> Result<(), RunIdTaken> {
        if let Some(mut reservation) = self.reserve_folder(run_id)? {
            reservation.keep = true;
        }
        Ok(())
    }

    pub(crate) fn reserve_folder(&self, run_id: &str) -> Result<Option<Reservation<'_>>, RunIdTaken> {
        let Some(Some(names)) = self.run_names.get() else {
            return Ok(None);
        };
        let mut held = locked(names);
        let name = held.entry(run_id.to_ascii_lowercase()).or_insert_with(|| RunName {
            run_id: run_id.to_string(),
            pending: Some(0),
        });
        if name.run_id != run_id {
            return Err(RunIdTaken {
                run_id: run_id.to_string(),
                by: name.run_id.clone(),
            });
        }
        Ok(name.pending.as_mut().map(|count| {
            *count += 1;
            Reservation {
                names,
                lower: run_id.to_ascii_lowercase(),
                keep: false,
            }
        }))
    }

    /// A failed staging write can leave an empty folder whose spelling survives restart.
    /// LocalFileSystem returns an OS error for a missing path, but a synthetic NotFound for a directory.
    pub(crate) async fn run_folder_absent(&self, run_id: &str) -> bool {
        let folder = self.root.clone().join("runs").join(run_id);
        matches!(
            self.store.head(&folder).await,
            Err(object_store::Error::NotFound { source, .. })
                if source.downcast_ref::<std::io::Error>().is_none_or(|e| e.raw_os_error().is_some())
        )
    }

    /// Drop an unused stream's progress without racing a heartbeat or another writer of its run.
    pub(crate) fn if_unowned(&self, run_id: &str, forget: impl FnOnce()) {
        if let Some(Some(names)) = self.run_names.get() {
            let names = locked(names);
            if names
                .get(&run_id.to_ascii_lowercase())
                .is_none_or(|name| name.run_id != run_id || name.pending.is_some())
            {
                forget();
            }
        }
    }

    /// Learns once whether the store folds case, by whether it answers for its `store.json` (which must exist) under the
    /// name in capitals, and if it does, the runs it holds.
    pub(super) async fn load_run_names(&self) -> Result<(), Error> {
        let load = || async {
            let capitals = self.root.clone().join(STORE_FILE.to_ascii_uppercase());
            match self.store.head(&capitals).await {
                Ok(_) => {}
                Err(object_store::Error::NotFound { .. }) => return Ok(None),
                Err(error) => return Err(error.into()),
            }
            let runs = self.list_runs().await?;
            let names = runs
                .into_iter()
                .map(|run_id| (run_id.to_ascii_lowercase(), RunName { run_id, pending: None }))
                .collect();
            Ok::<RunNames, Error>(Some(Mutex::new(names)))
        };
        self.run_names.get_or_try_init(load).await.map(|_| ())
    }
}
