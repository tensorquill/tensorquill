//! What the reader takes from the run's manifest (`<run_id>.run.json`) beside the records files, as a sender's batches
//! have it: the job's world size on every batch, and the manifest on rank 0's.

use super::*;

fn write_manifest(folder: &Path, run_id: &str, document: Value) {
    write_beside(&folder.join(format!("{run_id}.run.json")), &document.to_string());
}

fn follower_of<S: FolderSink>(folder: &Path, run_id: &str, rank: i32, sink: Arc<S>) -> Follower<S, Memory> {
    Follower::new(
        RankKey {
            run_id: run_id.into(),
            rank,
        },
        records_name(&format!("{run_id}.rank{rank}.jsonl")).unwrap(),
        folder.to_path_buf(),
        sink,
        Arc::new(Memory::default()),
        shared(),
        read_config(2),
        Progress::default(),
        None,
    )
}

/// Every batch of every rank names the size the manifest names, so any one rank's file is enough for the watchdog to
/// name the others. A size it does not use, or another run's, is not claimed: ingest refuses a batch that claims more
/// than its 100,000 ranks, and the rank's rows would wait for good.
#[tokio::test]
async fn each_batch_names_the_world_size_of_the_run_s_manifest() {
    for (document, want) in [
        (json!({"run_id": "fr-world", "world_size": 4}), json!(4)),
        (json!({"world_size": 100_000}), json!(100_000)),
        (json!({"run_id": "fr-world", "world_size": 100_001}), Value::Null),
        (json!({"run_id": "fr-world", "world_size": 0}), Value::Null),
        (json!({"run_id": "fr-world", "world_size": "4"}), Value::Null),
        (json!({"run_id": "fr-world"}), Value::Null),
        (json!({"run_id": "another", "world_size": 4}), Value::Null),
    ] {
        let dir = tempfile::tempdir().unwrap();
        write_manifest(dir.path(), "fr-world", document.clone());
        for rank in [0, 1] {
            let lines: String = (0..5).map(|step| line_of("fr-world", rank, 1, step)).collect();
            std::fs::write(dir.path().join(format!("fr-world.rank{rank}.jsonl")), lines).unwrap();
            let sink = Arc::new(StandIn::default());
            let mut f = follower_of(dir.path(), "fr-world", rank, sink.clone());
            catch_up(&mut f).await;
            assert_eq!(sink.steps(), vec![0, 1, 2, 3, 4], "{document}");
            let named: Vec<Value> = sink.batches().iter().map(|batch| batch["world_size"].clone()).collect();
            assert_eq!(named, vec![want.clone(); 3], "rank {rank}, {document}");
        }
    }
}
