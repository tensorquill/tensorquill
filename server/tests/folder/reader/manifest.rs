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

/// A killed session leaves the rank's rows open. The manifest its successor writes before its first record goes with
/// that record's batch, once, on rank 0's rows alone; the world size it names is on every rank's from there.
#[tokio::test]
async fn a_manifest_written_again_goes_with_the_next_rows_of_rank_0() {
    let dir = tempfile::tempdir().unwrap();
    let first = json!({"run_id": "fr-again", "world_size": 2, "config": {"lr": 0.1}});
    let second = json!({"run_id": "fr-again", "world_size": 3, "config": {"lr": 0.5}});
    write_manifest(dir.path(), "fr-again", first.clone());
    let mut read = Vec::new();
    for rank in [0, 1] {
        let path = dir.path().join(format!("fr-again.rank{rank}.jsonl"));
        std::fs::write(&path, line_of("fr-again", rank, 1, 0)).unwrap();
        let sink = Arc::new(StandIn::default());
        let mut f = follower_of(dir.path(), "fr-again", rank, sink.clone());
        catch_up(&mut f).await;
        append(&path, &line_of("fr-again", rank, 1, 1));
        catch_up(&mut f).await;
        read.push((rank, path, sink, f));
    }
    write_manifest(dir.path(), "fr-again", second.clone());
    for (rank, path, sink, f) in &mut read {
        for step in 0..2 {
            append(path, &line_of("fr-again", *rank, 2, step));
            catch_up(f).await;
        }
        let of = |key: &str| -> Vec<Value> { sink.batches().iter().map(|batch| batch[key].clone()).collect() };
        let sent = match rank {
            0 => vec![first.clone(), Value::Null, second.clone(), Value::Null],
            _ => vec![Value::Null; 4],
        };
        assert_eq!(of("run_manifest"), sent, "rank {rank}");
        assert_eq!(of("world_size"), [2, 2, 3, 3].map(Value::from), "rank {rank}");
        assert_eq!(sink.events().iter().filter(|e| matches!(e, Event::Open(_))).count(), 1);
    }
}
