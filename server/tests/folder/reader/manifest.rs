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

#[tokio::test]
async fn the_folder_preserves_neighboring_wide_seeds_across_restarts() {
    let store = tempfile::tempdir().unwrap();
    let sink = Arc::new(Fr4Sink::new(ingest_on(store.path(), 1)));
    let first = "22063635845461458547828473732655931990";
    let second = "22063635845461458547828473732655931991";
    for (attempt, seed) in [(1, first), (2, second)] {
        let folder = tempfile::tempdir().unwrap();
        // Use text on both sides of the reader. Converting either seed to a float gives the same number.
        let manifest = r#"{"run_id":"fr-end","config":{"seed":SEED,"apiKey":"hidden"},
            "numerical_settings":{"read_at_utc":"2026-01-0DAYT00:00:00Z","starts":1,"settings":{"seed":{"value":SEED}}}}"#
            .replace("SEED", seed)
            .replace("DAY", &attempt.to_string());
        write_beside(&folder.path().join("fr-end.run.json"), &manifest);
        session_file(&folder.path().join("fr-end.rank0.jsonl"), attempt, 0..1, 0, true, false);
        let mut f = follower_of(folder.path(), "fr-end", 0, sink.clone());
        assert_eq!(catch_up(&mut f).await, Step::Ended);
    }
    let saved = std::fs::read_to_string(store.path().join("runs/fr-end/run.json")).unwrap();
    assert!(saved.contains(&format!(r#""seed":{second}"#)), "{saved}");
    for seed in [first, second] {
        assert!(saved.contains(&format!(r#""value":{seed}"#)), "{saved}");
    }
    assert!(!saved.contains("hidden"));
    assert!(saved.contains("redacted_credential"));
}

/// One start of the run in `folder`: its sidecar, with settings read on the day of the machine's
/// letter (A on the first, B on the second), and two rows of `attempt`. The attempts' numbers do
/// not follow the order of the starts.
fn record_start(folder: &Path, attempt: i64, machine: &str) {
    let day = machine.as_bytes()[0] - b'A' + 1;
    write_manifest(
        folder,
        "fr-end",
        json!({"run_id":"fr-end","world_size":1,"hardware":{"machine":machine},
               "numerical_settings":{"starts":1,"read_at_utc":format!("2026-01-0{day}T00:00:00Z"),
                                     "settings":{"mode":{"value":machine}}}}),
    );
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(folder.join("fr-end.rank0.jsonl"))
        .unwrap();
    for step in 0..2 {
        file.write_all(records_line("fr-end", attempt, step).as_bytes())
            .unwrap();
    }
}

async fn restart_after_two_starts(folder: &Path, store: &Path, settled: bool) -> Arc<Fr4Sink> {
    let path = folder.join("fr-end.rank0.jsonl");
    {
        let ingest = ingest_on(store, 1);
        let mut f = follower_of(folder, "fr-end", 0, Arc::new(Fr4Sink::new(ingest.clone())));
        record_start(folder, 3, "A");
        catch_up(&mut f).await;
        record_start(folder, 1, "B");
        if settled {
            end_marker(&path, "closed", size(&path));
            assert_eq!(catch_up(&mut f).await, Step::Ended);
        } else {
            catch_up(&mut f).await;
        }
        f.settle(Duration::from_secs(5)).await;
        assert_eq!(f.stored_offset(), Some(size(&path)));
        ingest.write_watchdog().await;
    }
    let restarted = ingest_on(store, 1);
    assert_eq!(restarted.restore_watchdog().await.unwrap(), usize::from(!settled));
    Arc::new(Fr4Sink::new(restarted))
}

#[tokio::test]
async fn reopening_rows_with_the_same_sidecar_does_not_count_a_third_start() {
    let folder = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let sink = Arc::new(Fr4Sink::new(ingest_on(store.path(), 1)));
    let path = folder.path().join("fr-end.rank0.jsonl");
    let saved = store.path().join("runs/fr-end/run.json");
    let starts = || {
        serde_json::from_slice::<Value>(&std::fs::read(&saved).unwrap()).unwrap()["numerical_settings"]["starts"]
            .as_u64()
            .unwrap()
    };
    let mut f = follower_of(folder.path(), "fr-end", 0, sink);
    record_start(folder.path(), 1, "A");
    catch_up(&mut f).await;
    assert_eq!(starts(), 1);
    // The next init updates the sidecar before the reader has drained the last rows of the first attempt.
    // Its settings are the same, read a day later.
    append(&path, &records_line("fr-end", 1, 2));
    end_marker(&path, "closed", size(&path));
    let mut second: Value = serde_json::from_slice(&std::fs::read(&saved).unwrap()).unwrap();
    second["numerical_settings"]["read_at_utc"] = json!("2026-01-02T00:00:00Z");
    write_manifest(folder.path(), "fr-end", second);
    assert_eq!(catch_up(&mut f).await, Step::Ended);
    assert_eq!(starts(), 2);
    append(&path, &records_line("fr-end", 2, 0));
    catch_up(&mut f).await;
    f.settle(Duration::from_secs(5)).await;
    assert_eq!(f.stored_offset(), Some(size(&path)));
    assert!(stored(store.path(), "fr-end").contains(&(2, 0)));
    assert_eq!(starts(), 2);
}

#[tokio::test]
async fn replacing_a_file_preserves_distinct_settings_observations() {
    for readings in [[1, 2, 2], [1, 2, 3]] {
        let folder = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        let sink = Arc::new(Fr4Sink::new(ingest_on(store.path(), 1)));
        let mut f = follower_of(folder.path(), "fr-end", 0, sink);
        let path = folder.path().join("fr-end.rank0.jsonl");
        let saved = store.path().join("runs/fr-end/run.json");
        for (attempt, day) in (1..).zip(readings) {
            // Each replacement carries a singleton snapshot. A new attempt alone cannot
            // distinguish a repeated sidecar from a new observation of the same settings.
            write_manifest(
                folder.path(),
                "fr-end",
                json!({"run_id":"fr-end","name":format!("day-{day}"),
                       "numerical_settings":{"starts":1,"read_at_utc":format!("2026-01-0{day}T00:00:00Z"),
                                             "settings":{"mode":{"value":"same"}}}}),
            );
            write_beside(&path, &records_line("fr-end", attempt, 0));
            catch_up(&mut f).await;
            f.settle(Duration::from_secs(5)).await;
            assert_eq!(f.stored_offset(), Some(size(&path)));
            assert!(stored(store.path(), "fr-end").contains(&(attempt, 0)));
            let doc: Value = serde_json::from_slice(&std::fs::read(&saved).unwrap()).unwrap();
            assert_eq!(doc["name"], format!("day-{day}"));
            assert_eq!(doc["numerical_settings"]["read_at_utc"], "2026-01-01T00:00:00Z");
            assert_eq!(doc["numerical_settings"]["starts"], day);
        }
    }
}

#[tokio::test]
async fn a_skipped_final_batch_can_finish_a_proven_manifest_replay() {
    for changed in [false, true] {
        let folder = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        let sink = restart_after_two_starts(folder.path(), store.path(), false).await;
        record_start(folder.path(), 2, "C");
        let path = folder.path().join("fr-end.rank0.jsonl");
        append(&path, "{broken\n{broken\n");
        let mut f = follower_of(folder.path(), "fr-end", 0, sink);
        // Each of A, B and C fills a batch. The last batch has no readable rows.
        for _ in 0..3 {
            assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
        }
        if changed {
            write_manifest(
                folder.path(),
                "fr-end",
                json!({"run_id":"fr-end","hardware":{"machine":"D"}}),
            );
        }
        catch_up(&mut f).await;
        f.settle(Duration::from_secs(5)).await;
        assert_eq!(f.stored_offset(), Some(size(&path)));
        assert!(stored(store.path(), "fr-end").contains(&(2, 1)));
        let saved: Value =
            serde_json::from_slice(&std::fs::read(store.path().join("runs/fr-end/run.json")).unwrap()).unwrap();
        assert_eq!(saved["hardware"]["machine"], if changed { "B" } else { "C" });
        assert_eq!(saved["numerical_settings"]["starts"], 1);
    }
}

#[tokio::test]
async fn replaying_a_prefix_keeps_the_newest_manifest() {
    let folder = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let sink = restart_after_two_starts(folder.path(), store.path(), false).await;
    record_start(folder.path(), 2, "C");
    let path = store.path().join("runs/fr-end/run.json");
    let saved = || serde_json::from_slice::<Value>(&std::fs::read(&path).unwrap()).unwrap();
    // With no offset, the first full batch replays A while the manifest already describes C.
    let mut f = follower_of(folder.path(), "fr-end", 0, sink);
    for _ in 0..2 {
        assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
        assert_eq!(saved()["hardware"]["machine"], "B");
    }
    catch_up(&mut f).await;
    assert_eq!(saved()["hardware"]["machine"], "C");
    assert_eq!(saved()["earlier_attempts"].as_array().unwrap().len(), 2);
    assert_eq!(saved()["numerical_settings"]["starts"], 1);
    assert_eq!(
        saved()["numerical_settings"]["earlier_starts"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[tokio::test]
async fn replaying_only_an_old_attempt_keeps_the_settled_manifest() {
    let folder = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let sink = restart_after_two_starts(folder.path(), store.path(), true).await;
    let path = store.path().join("runs/fr-end/run.json");
    let before = std::fs::read_to_string(&path).unwrap();
    let old = tempfile::tempdir().unwrap();
    record_start(old.path(), 3, "A");
    catch_up(&mut follower_of(old.path(), "fr-end", 0, sink)).await;
    assert_eq!(std::fs::read_to_string(path).unwrap(), before);
}

#[tokio::test]
async fn replaying_a_torn_tail_requires_a_complete_row_of_the_ended_attempt() {
    for complete in [false, true] {
        let folder = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        let sink = restart_after_two_starts(folder.path(), store.path(), false).await;
        let path = folder.path().join("fr-end.rank0.jsonl");
        let before = size(&path);
        record_start(folder.path(), 2, "C");
        if !complete {
            std::fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(before)
                .unwrap();
        }
        let whole = size(&path);
        append(&path, r#"{"schema_version":1,"attempt":2,"#);
        write_beside(
            &folder.path().join("fr-end.rank0.end.json"),
            &json!({"marker":"tensorquill_run_end","version":1,"run_id":"fr-end","rank":0,
                    "attempt":2,"records_bytes":size(&path),"outcome":"closed"})
            .to_string(),
        );
        let mut f = follower_of(folder.path(), "fr-end", 0, sink);
        assert_eq!(catch_up(&mut f).await, Step::Ended);
        assert_eq!(f.read_to(), whole);
        assert_eq!(f.stored_offset(), Some(whole));
        let rows = stored(store.path(), "fr-end");
        assert_eq!(
            rows.iter().filter(|(attempt, _)| *attempt == 2).count(),
            if complete { 2 } else { 0 }
        );
        let saved: Value =
            serde_json::from_slice(&std::fs::read(store.path().join("runs/fr-end/run.json")).unwrap()).unwrap();
        assert_eq!(saved["hardware"]["machine"], if complete { "C" } else { "B" });
    }
}

#[tokio::test]
async fn replaying_a_cut_gzip_member_requires_rows_of_the_ended_attempt() {
    let member = |attempt, step| {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder
            .write_all(records_line("fr-end", attempt, step).as_bytes())
            .unwrap();
        encoder.finish().unwrap()
    };
    for (complete, changed) in [(false, false), (true, false), (true, true)] {
        let folder = tempfile::tempdir().unwrap();
        let store = tempfile::tempdir().unwrap();
        let sink = Arc::new(Fr4Sink::new(ingest_on(store.path(), 1)));
        let follow = || {
            Follower::new(
                RankKey {
                    run_id: "fr-end".into(),
                    rank: 0,
                },
                records_name("fr-end.rank0.jsonl.gz").unwrap(),
                folder.path().to_path_buf(),
                sink.clone(),
                Arc::new(Memory::default()),
                shared(),
                read_config(1),
                Progress::default(),
                None,
            )
        };
        let path = folder.path().join("fr-end.rank0.jsonl.gz");
        let setup = |machine| write_manifest(folder.path(), "fr-end", json!({"hardware":{"machine":machine}}));
        let mut file = member(3, 0);
        setup("B");
        std::fs::write(&path, &file).unwrap();
        let mut f = follow();
        catch_up(&mut f).await;
        f.settle(Duration::from_secs(5)).await;
        assert_eq!(f.stored_offset(), Some(size(&path)));
        drop(f);

        // Replay from zero with C's end but no beat. Its cut member accounts for
        // the remaining bytes without establishing C as the latest readable attempt.
        setup("C");
        if complete {
            file.extend(member(1, 0));
        }
        file.extend(member(1, 1));
        file.truncate(file.len() - 8);
        std::fs::write(&path, &file).unwrap();
        end_marker(&path, "closed", size(&path));
        let mut f = follow();
        for _ in 0..(1 + usize::from(complete)) {
            assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
        }
        if changed {
            setup("D");
        }
        assert_eq!(catch_up(&mut f).await, Step::Ended);
        assert_eq!(f.stored_offset(), Some(size(&path)));
        let rows = stored(store.path(), "fr-end");
        assert_eq!(rows.contains(&(1, 0)), complete);
        assert_eq!(rows.len(), 1 + usize::from(complete));
        let saved: Value =
            serde_json::from_slice(&std::fs::read(store.path().join("runs/fr-end/run.json")).unwrap()).unwrap();
        assert_eq!(
            saved["hardware"]["machine"],
            if complete && !changed { "C" } else { "B" }
        );
    }
}

#[tokio::test]
async fn conflicting_old_rows_cannot_replace_the_settled_manifest() {
    let folder = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let sink = restart_after_two_starts(folder.path(), store.path(), true).await;
    let path = store.path().join("runs/fr-end/run.json");
    let before = std::fs::read_to_string(&path).unwrap();
    let old = tempfile::tempdir().unwrap();
    record_start(old.path(), 3, "A");
    let records = old.path().join("fr-end.rank0.jsonl");
    let original = std::fs::read_to_string(&records).unwrap();
    let changed = original.replace("0.25", "0.75");
    assert_ne!(changed, original);
    std::fs::write(&records, changed).unwrap();
    let mut f = follower_of(old.path(), "fr-end", 0, sink);
    catch_up(&mut f).await;
    assert_eq!(f.read_to(), size(&records));
    assert_eq!(std::fs::read_to_string(path).unwrap(), before);
}

#[tokio::test]
async fn skipped_batches_keep_the_manifest_for_the_first_valid_rows() {
    let folder = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let run = "fr-skipped";
    let path = folder.path().join("fr-skipped.rank0.jsonl");
    let saved = store.path().join("runs/fr-skipped/run.json");
    let document = json!({"run_id":run,"world_size":2,"name":"new"});
    write_manifest(folder.path(), run, document.clone());
    std::fs::write(&path, "{broken\n".repeat(4)).unwrap();
    let sink = Arc::new(Fr4Sink::new(ingest_on(store.path(), 1)));
    let mut f = follower_of(folder.path(), run, 0, sink);
    catch_up(&mut f).await;
    assert!(!saved.exists());
    append(&path, &records_line(run, 3, 0));
    catch_up(&mut f).await;
    assert_eq!(f.read_to(), size(&path));
    assert!(saved.exists(), "the first valid rows did not carry the manifest");
    assert_eq!(
        serde_json::from_slice::<Value>(&std::fs::read(saved).unwrap()).unwrap(),
        document
    );

    // A typed refusal and an oversized line also produce batches of skips. Every batch still names
    // the world size, and the setup accompanies only the first accepted rows.
    let probe = Arc::new(StandIn::default());
    probe.refuse_steps.lock().unwrap().insert(0);
    let mut f = Follower::new(
        RankKey {
            run_id: run.into(),
            rank: 0,
        },
        records_name("fr-skipped.rank0.jsonl").unwrap(),
        folder.path().to_path_buf(),
        probe.clone(),
        Arc::new(Memory::default()),
        shared(),
        ReadConfig {
            batch_bytes: 256,
            max_line_bytes: 256,
            ..read_config(2)
        },
        Progress::default(),
        None,
    );
    catch_up(&mut f).await;
    append(&path, &format!("{}\n", "x".repeat(300)));
    catch_up(&mut f).await;
    assert_eq!(f.stored_offset(), Some(size(&path)));
    let skipped = probe.batches();
    assert!(!skipped.is_empty());
    assert!(skipped
        .iter()
        .all(|m| m["world_size"] == 2 && m.get("run_manifest").is_none()));
    for step in [1, 2] {
        append(&path, &records_line(run, 3, step));
        catch_up(&mut f).await;
    }
    let batches = probe.batches();
    assert_eq!(batches[skipped.len()]["run_manifest"], document);
    assert_eq!(batches.iter().filter(|m| m.get("run_manifest").is_some()).count(), 1);

    // A changed sidecar must not be attributed to the previous attempt by an empty batch.
    let next = json!({"run_id":run,"world_size":3,"name":"next"});
    write_manifest(folder.path(), run, next.clone());
    append(&path, "{broken\n");
    catch_up(&mut f).await;
    let empty = probe.batches().pop().unwrap();
    assert_eq!(empty["world_size"], 3);
    assert!(empty.get("run_manifest").is_none());
    append(&path, &records_line(run, 1, 3));
    catch_up(&mut f).await;
    assert_eq!(probe.batches().last().unwrap()["run_manifest"], next);
}

#[tokio::test]
async fn a_panicking_manifest_put_at_a_torn_end_still_closes_the_rows() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("fr-end.rank0.jsonl");
    record_start(folder.path(), 1, "A");
    append(&path, "{");
    end_marker(&path, "closed", size(&path));
    let sink = Arc::new(StandIn {
        modes: Arc::new(Modes {
            replay_attempt: Some(1),
            ..Modes::default()
        }),
        ..StandIn::default()
    });
    let mut f = follower_of(folder.path(), "fr-end", 0, sink.clone());
    assert!(matches!(f.pass().await.unwrap(), Step::Read(_)));
    sink.panic_once.store(true, Ordering::SeqCst);
    assert_eq!(catch_up(&mut f).await, Step::Ended);
    assert!(!sink.panic_once.load(Ordering::SeqCst));
    assert_eq!(sink.steps(), [0, 1]);
    assert_eq!(sink.events().iter().filter(|e| matches!(e, Event::Close(_))).count(), 1);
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
