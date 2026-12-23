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
pub(super) type RunNames = Option<Mutex<HashMap<String, String>>>;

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
        let Some(Some(names)) = self.run_names.get() else {
            return Ok(());
        };
        let mut names = locked(names);
        let by = names
            .entry(run_id.to_ascii_lowercase())
            .or_insert_with(|| run_id.to_string());
        if by == run_id {
            return Ok(());
        }
        Err(RunIdTaken {
            run_id: run_id.to_string(),
            by: by.clone(),
        })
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
            let names = runs.into_iter().map(|run| (run.to_ascii_lowercase(), run)).collect();
            Ok::<RunNames, Error>(Some(Mutex::new(names)))
        };
        self.run_names.get_or_try_init(load).await.map(|_| ())
    }
}
