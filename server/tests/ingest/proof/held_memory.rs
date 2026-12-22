//! What rows held against rows waiting in the buffer take of memory, against what the quota is charged for them.

use std::sync::Arc;

use tensorquill_server::ingest::Ingest;
use tensorquill_server::storage::Storage;

use super::support::*;
use crate::thread_memory;

/// Each row sent again with another value is held, with a copy to compare with the stored one, until the rows in the
/// buffer are stored. Until Dec 22, 2026 each copy was a batch of its own whose arrays were left out of the charge:
/// 4,000 of them took 13.6 MB and were charged 1.3 MB.
#[tokio::test]
async fn rows_held_against_the_buffer_are_charged_the_memory_they_take() {
    const ROWS: usize = 4000;
    let store = Arc::new(object_store::memory::InMemory::new());
    let ingest = Ingest::new(Storage::new(store, "".into()), held_config());
    // A file of two copies of the same steps, the second with other values.
    let copy = |loss: f64| (0..ROWS as i64).map(move |n| step(n, loss));
    let source = Source::plain(copy(0.5).chain(copy(1.5)).collect());
    let mut folder = ingest.folder_rows(RUN, 0).unwrap();
    folder
        .put(batch(&source.rows(0..ROWS)), source.metadata(0, ROWS, &[]).as_bytes())
        .await
        .unwrap();
    let again = batch(&source.rows(ROWS..2 * ROWS));
    let metadata = source.metadata(ROWS, 2 * ROWS, &[]);
    let (before, charged) = (thread_memory::held(), ingest.buffered_bytes() as isize);
    folder.put(again.clone(), metadata.as_bytes()).await.unwrap();
    let held = thread_memory::held() - before;
    let charged = ingest.buffered_bytes() as isize - charged;
    assert!(held > ROWS as isize * 100, "{held} bytes held: no copy of the rows is");
    assert!(
        charged * 5 / 4 > held,
        "{ROWS} rows held take {held} bytes and are charged {charged}"
    );
    folder.close().await.unwrap();
    assert_eq!(ingest.buffered_bytes(), 0);
}
