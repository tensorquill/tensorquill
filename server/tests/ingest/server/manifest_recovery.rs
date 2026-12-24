//! A manifest PUT can reach the store even when its reply never reaches the server.

use std::sync::atomic::Ordering::SeqCst;

use serde_json::json;
use tensorquill_server::catalog::{channel, Catalog, CatalogConfig, CatalogSetting, CatalogStart, CatalogState};

use super::*;

#[tokio::test]
async fn a_failed_manifest_put_is_reconciled_on_restart_without_a_retry() {
    for landed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let store = TestStore::new();
        let storage = Storage::new(store.clone(), "".into());
        let settings = CatalogConfig {
            setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
            // Stop before the next periodic resync.
            tick: Duration::from_secs(3600),
            ..CatalogConfig::default()
        };
        let start = async || {
            let (events, inbox) = channel(settings.queue);
            let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", None)
                .await
                .unwrap()
            else {
                panic!("the catalog is off")
            };
            until("catalog ready", || catalog.status().state == CatalogState::Ready).await;
            (catalog, storage.clone().with_events(events))
        };

        let (catalog, writer) = start().await;
        let first = json!({"run_id":RUN,"name":"first"});
        let second = json!({"run_id":RUN,"name":"second"});
        writer.write_manifest(RUN, &first).await.unwrap();
        let reader = catalog.reader();
        until("first setup indexed", || {
            reader.run(RUN).unwrap().and_then(|r| r.manifest_json) == Some(first.to_string())
        })
        .await;

        store.knobs.commit_failed_puts.store(landed, SeqCst);
        store.knobs.fail_puts.store(1, SeqCst);
        assert!(writer.write_manifest(RUN, &second).await.is_err());
        let expected = if landed { second } else { first };
        assert_eq!(json_in(&store, "runs/run-a/run.json").await, expected);
        catalog.stop().await;

        let (reopened, writer) = start().await;
        let detail = reopened.reader().run(RUN).unwrap().unwrap();
        assert_eq!(detail.manifest_json, Some(expected.to_string()), "landed={landed}");

        // A failed first write must not invent a run, even if the store also refuses reads.
        for (name, refused, stamp) in [("new", false, 42), ("uncertain", true, 43)] {
            store.knobs.fail_gets.store(refused, SeqCst);
            store.knobs.fail_puts.store(1, SeqCst);
            let initial = json!({"run_id":name});
            assert!(writer.write_manifest(name, &initial).await.is_err());
            store.knobs.fail_gets.store(false, SeqCst);
            writer.write_status(RUN, &json!({"written_at_ms":stamp})).await.unwrap();
            let reader = reopened.reader();
            until("status applied and catalog resynced", || {
                reader.run(RUN).unwrap().unwrap().summary.status_written_ms == Some(stamp)
                    && reopened.status().stale == 0
            })
            .await;
            let page = reader.runs_page(&Default::default()).unwrap();
            assert_eq!(page.runs.iter().any(|run| run.run_id == name), landed, "{name}");
            assert_eq!(
                reader.run(name).unwrap().and_then(|r| r.manifest_json),
                landed.then(|| initial.to_string())
            );
        }
        reopened.stop().await;
    }
}

#[tokio::test]
async fn a_manifest_committed_during_shutdown_is_read_on_restart() {
    let dir = tempfile::tempdir().unwrap();
    let store = TestStore::new();
    let storage = Storage::new(store.clone(), "".into());
    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let start = async || {
        let (events, inbox) = channel(settings.queue);
        let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", None)
            .await
            .unwrap()
        else {
            panic!("the catalog is off")
        };
        until("catalog ready", || catalog.status().state == CatalogState::Ready).await;
        (catalog, storage.clone().with_events(events))
    };
    let (catalog, writer) = start().await;
    let first = json!({"run_id":RUN,"name":"first"});
    let second = json!({"run_id":RUN,"name":"second"});
    writer.write_manifest(RUN, &first).await.unwrap();
    until("first setup indexed", || {
        catalog.reader().run(RUN).unwrap().and_then(|r| r.manifest_json) == Some(first.to_string())
    })
    .await;
    let config = IngestConfig {
        flush_steps: 1,
        ..manual()
    };
    let server = serve_ingest(Ingest::new(writer, config), None).await;
    store.knobs.hold_manifest_replies.store(true, SeqCst);
    let mut stream = open(&server, 0).await;
    let metadata = json!({"run_id":RUN,"rank":0,"end_byte_offset":1,"run_manifest":second});
    stream.send_with_metadata(batch(0, [0]), metadata.to_string()).await;
    assert_eq!(stream.ack().await, Ok(1));
    tokio::time::timeout(Duration::from_secs(10), async {
        while json_in(&store, "runs/run-a/run.json").await != second {
            tokio::task::yield_now().await;
        }
        server.ingest.stop([]).await.unwrap();
        catalog.stop().await;
    })
    .await
    .expect("stop must not wait for a stalled manifest reply");
    store.knobs.hold_manifest_replies.store(false, SeqCst);
    stream.finish().await;
    let (reopened, _) = start().await;
    let detail = reopened.reader().run(RUN).unwrap().unwrap();
    assert_eq!(detail.manifest_json, Some(second.to_string()));
    reopened.stop().await;
}
