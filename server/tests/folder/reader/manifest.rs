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
        (json!({"run_id": "fr-world", "world_size": 4.0}), Value::Null),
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

#[tokio::test]
async fn a_legacy_manifest_is_scrubbed_before_the_folder_reader_sends_it() {
    let dir = tempfile::tempdir().unwrap();
    let run = "fr-legacy";
    let document = json!({
        "run_id": run, "world_size": 2, "project": "ghp_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "name": "--data s3://user:pass@Bucket/train;hidden?X-Amz-Signature=hidden#hidden --epochs 2",
        "group": "/home/private/person", "role": "train",
        "tags": ["debug", "Basic hidden", "https://user:pass word@host", "https://host;hidden/p",
                 "https:/user:pass@host/train?sig=hidden", "https://host/my file?X-Amz-Signature=hidden",
                 "--output file:///Users/Alice Cooper/private", "org/mask-language-modeling-base",
                 "runs/task-abcdefghijklmnopq", "sk-abcdefghijklmnopq",
                 "https:bucket.example/train?sig=hidden", "file:private hidden",
                 "https://host/my file?X-Amz-Signature=hidden&next=https://example.org/x",
                 "https://bucket/train?X-Amz-Signature=\nhidden", "https://host/a https://host/b --epochs 2"],
        "config": {"inner": [{"apiKey": {"hidden": 1}, "path": "file:///tmp/hidden"}],
                   "hf_token": "hidden", "wandb_api_key": "hidden", "myAPIKey": "hidden", "webhookURL": "hidden",
                   "ghp_hidden": "hidden", "ghp_another": 2, "https://host/path?sig=hidden": 12,
                   "max_tokens": 4, "eos_token_id": 2, "model": "org/name", "relative": "data/team/model"}
    });
    write_manifest(dir.path(), run, document.clone());
    std::fs::write(dir.path().join("fr-legacy.rank0.jsonl"), line_of(run, 0, 1, 0)).unwrap();
    let sink = Arc::new(StandIn::default());
    catch_up(&mut follower_of(dir.path(), run, 0, sink.clone())).await;
    let batch = &sink.batches()[0];
    assert_eq!(batch["world_size"], 2);
    let masked = json!({"_tq_redacted": "redacted_credential"});
    assert_eq!(
        batch["run_manifest"],
        json!({
            "run_id": run, "world_size": 2, "project": "redacted",
            "name": "--data s3://Bucket/train --epochs 2",
            "group": "<redacted:private_path>", "role": "train",
            "tags": ["debug", "<redacted:credential>", "<redacted:unparseable_uri>", "<redacted:unparseable_uri>",
                     "<redacted:unparseable_uri>", "<redacted:unparseable_uri>", "<redacted:private_path>",
                     "org/mask-language-modeling-base", "runs/task-abcdefghijklmnopq", "<redacted:credential>",
                     "<redacted:unparseable_uri>", "<redacted:private_path>", "<redacted:unparseable_uri>",
                     "<redacted:unparseable_uri>", "https://host/a https://host/b --epochs 2"],
            "config": {"inner": [{"apiKey": masked, "path": {"_tq_redacted": "redacted_private_path"}}],
                       "hf_token": masked, "wandb_api_key": masked, "myAPIKey": masked, "webhookURL": masked,
                       "<redacted:credential>": masked, "<redacted:credential>#2": masked, "https://host/path": 12,
                       "max_tokens": 4, "eos_token_id": 2, "model": "org/name", "relative": "data/team/model"},
            "omissions_and_redactions": {"counts": {"redacted_credential": 10, "redacted_signed_url": 2,
                                                      "redacted_private_path": 4, "redacted_unparseable_uri": 7}}
        })
    );
    let original = std::fs::read(dir.path().join("fr-legacy.run.json")).unwrap();
    assert_eq!(serde_json::from_slice::<Value>(&original).unwrap(), document);
    write_manifest(dir.path(), run, batch["run_manifest"].clone());
    let again = Arc::new(StandIn::default());
    catch_up(&mut follower_of(dir.path(), run, 0, again.clone())).await;
    assert_eq!(again.batches()[0]["run_manifest"], batch["run_manifest"]);

    // Both keys lose their queries. The first in the file keeps its URL, even if the other sorts first.
    write_beside(
        &dir.path().join("fr-legacy.run.json"),
        r#"{"config":{"https://bucket/x?sig=z":1,"https://bucket/x?sig=a":2}}"#,
    );
    let ordered = Arc::new(StandIn::default());
    catch_up(&mut follower_of(dir.path(), run, 0, ordered.clone())).await;
    assert_eq!(
        ordered.batches()[0]["run_manifest"],
        json!({"config":{"https://bucket/x":1,"<redacted:key>#2":2},
               "omissions_and_redactions":{"counts":{"redacted_signed_url":2}}})
    );

    // Whitespace in a legacy file does not count against the compact send limit.
    let padded = format!(r#"{{"config":{{{}"seed":123}}}}"#, " ".repeat(60_000));
    write_beside(&dir.path().join("fr-legacy.run.json"), &padded);
    let compact = Arc::new(StandIn::default());
    catch_up(&mut follower_of(dir.path(), run, 0, compact.clone())).await;
    assert_eq!(compact.batches()[0]["run_manifest"], json!({"config":{"seed":123}}));

    let fixture: std::collections::BTreeMap<String, &serde_json::value::RawValue> =
        serde_json::from_str(include_str!("../../../../sdk/tests/fixtures/manifest_privacy.json")).unwrap();
    write_beside(&dir.path().join("r.run.json"), fixture["input"].get());
    std::fs::write(dir.path().join("r.rank0.jsonl"), line_of("r", 0, 1, 0)).unwrap();
    let shared = Arc::new(StandIn::default());
    catch_up(&mut follower_of(dir.path(), "r", 0, shared.clone())).await;
    assert_eq!(
        shared.batches()[0]["run_manifest"],
        serde_json::from_str::<Value>(fixture["expected"].get()).unwrap()
    );

    // Redaction can either make a large config fit or expand a small one past the limit.
    for (config, expected) in [
        (
            json!({"password":"x".repeat(61_000),"seed":123}),
            json!({"config":{"password":masked,"seed":123},
                "omissions_and_redactions":{"counts":{"redacted_credential":1}}}),
        ),
        (
            json!({"paths":vec!["/tmp/a"; 2_000]}),
            json!({"config":{},"config_left_out":true,
                "omissions_and_redactions":{"counts":{"redacted_private_path":2_000}}}),
        ),
    ] {
        write_manifest(dir.path(), run, json!({"config":config}));
        let next = Arc::new(StandIn::default());
        catch_up(&mut follower_of(dir.path(), run, 0, next.clone())).await;
        assert_eq!(next.batches()[0]["run_manifest"], expected);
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
