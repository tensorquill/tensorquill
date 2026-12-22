//! Clients that reset their connection while a read works for them. The read's thread cannot be stopped, so what the
//! read was given (its place among `HttpConfig::max_reads`, its share of the bodies' budget) stays with it until it
//! ends. The store here holds every read of a part's rows until the test opens it, so a read stays where it is.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow::array::{Float64Builder, Int64Builder, ListBuilder, MapBuilder, StringBuilder};
use object_store::GetRange;

use super::*;

/// A folder whose reads of a part's rows (every GET of a Parquet object but its footer's) wait while it is `shut`;
/// `reading` counts those waiting now, one given up not counted.
#[derive(Debug)]
struct Gated {
    inner: Arc<dyn ObjectStore>,
    shut: AtomicBool,
    reading: Arc<AtomicUsize>,
}

struct Waiting(Arc<AtomicUsize>);

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl fmt::Display for Gated {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Gated({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for Gated {
    async fn put_opts(&self, at: &Path, body: PutPayload, opts: PutOptions) -> object_store::Result<PutResult> {
        self.inner.put_opts(at, body, opts).await
    }

    async fn put_multipart_opts(
        &self,
        at: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(at, opts).await
    }

    async fn get_opts(&self, at: &Path, opts: GetOptions) -> object_store::Result<GetResult> {
        let rows = at.as_ref().ends_with(".parquet") && !matches!(opts.range, Some(GetRange::Suffix(_)));
        if rows && self.shut.load(Ordering::SeqCst) {
            self.reading.fetch_add(1, Ordering::SeqCst);
            let _waiting = Waiting(self.reading.clone());
            while self.shut.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
        self.inner.get_opts(at, opts).await
    }

    fn delete_stream(
        &self,
        at: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(at)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

/// One training part of 100 rows, too large to be read whole for a page of its rows (`read::SMALL_PART`), with a
/// gradient norm, a router's counts and a text a row, and one object of ten logged scalars.
async fn one_part_of_each(store: &Store) {
    const N: usize = 100;
    let storage = Storage::new(store.store.clone(), "".into());
    let mut counts = MapBuilder::new(None, StringBuilder::new(), ListBuilder::new(Int64Builder::new()));
    let mut state = 1u64;
    let mut texts = Vec::new();
    for _ in 0..N {
        counts.keys().append_value("layer.0");
        counts.values().values().append_slice(&[3, 5]);
        counts.values().append(true);
        counts.append(true).unwrap();
        let mut text = String::new();
        for _ in 0..125 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            text.push_str(&format!("{state:016x}"));
        }
        texts.push(text);
    }
    let counts = counts.finish();
    let identity = |n: usize| -> Vec<Arc<dyn Array>> {
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from_iter_values(0..n as i64)),
        ]
    };
    let batch = |more: Vec<(&str, Arc<dyn Array>)>, n: usize| {
        let names = ["run_id", "rank", "attempt", "step"];
        RecordBatch::try_from_iter(names.into_iter().zip(identity(n)).chain(more)).unwrap()
    };
    let part = batch(
        vec![
            ("grad_norm", Arc::new(Float64Array::from(vec![1.0; N]))),
            ("text", Arc::new(StringArray::from(texts))),
            ("moe_counts", Arc::new(counts)),
        ],
        N,
    );
    let written = storage.write_part(RUN, 0, 1, &[part], 0, N as i64 - 1).await.unwrap();
    let size = std::fs::metadata(store.dir.path().join(written.as_ref()))
        .unwrap()
        .len();
    assert!(size > tensorquill_server::read::SMALL_PART, "{size}");
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for at in 0..10 {
        scalars.keys().append_value("loss");
        scalars.values().append_value(f64::from(at));
        scalars.append(true).unwrap();
    }
    let seqs = Int64Array::from_iter_values(0..10);
    let object = batch(
        vec![("scalars", Arc::new(scalars.finish())), ("seq", Arc::new(seqs))],
        10,
    );
    storage.write_scalars(RUN, 0, 1, &[object], 0, 9).await.unwrap();
}

/// The read API under `max_reads` over such a rank, its gate shut.
async fn gated(max_reads: usize) -> (Store, Arc<Gated>, Arc<Api>, http::HttpServer, SocketAddr) {
    let store = store();
    one_part_of_each(&store).await;
    let gated = Arc::new(Gated {
        inner: store.store.clone(),
        shut: AtomicBool::new(true),
        reading: Arc::default(),
    });
    let config = HttpConfig {
        store_id: Some("0123".into()),
        max_reads,
        busy_after: Duration::from_millis(200),
        ..HttpConfig::default()
    };
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let api = Arc::new(Api::new(config, gated.clone(), "".into()));
    let server = http::start(listener, Arc::clone(&api)).unwrap();
    (store, gated, api, server, address)
}

/// Asks for `path`, waits until its read has reached the store, for at most `patience`, and resets the connection.
/// Whether the read reached it.
async fn ask_and_reset(address: SocketAddr, path: &str, gated: &Gated, patience: Duration) -> bool {
    let before = gated.reading.load(Ordering::SeqCst);
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream.write_all(&get_request(path)).await.unwrap();
    let until = Instant::now() + patience;
    while gated.reading.load(Ordering::SeqCst) <= before && Instant::now() < until {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let reached = gated.reading.load(Ordering::SeqCst) > before;
    #[allow(deprecated)]
    stream.set_linger(Some(Duration::ZERO)).unwrap();
    drop(stream);
    reached
}

/// Every read whose work runs on a thread of the blocking pool, waiting there for the store.
const READS: [&str; 4] = [
    "/v1/runs/an-run/ranks/0/series?kind=grad_norm",
    "/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss",
    "/v1/runs/an-run/ranks/0/router?name=layer.0",
    "/v1/runs/an-run/ranks/0/rows?columns=text",
];

/// However many clients reset, at most `max_reads` reads are in progress, and their shares of the budget are
/// counted until they end; then both are given back and the next client is answered. Until Dec 22, 2026 the permit
/// and the share went back with the request, and each further client started one more read.
#[tokio::test(flavor = "multi_thread")]
async fn no_more_reads_run_than_max_reads_when_clients_reset() {
    let mut wrong = Vec::new();
    for path in READS {
        let (_store, gated, api, server, address) = gated(2).await;
        let mut most = 0;
        for _ in 0..6 {
            let reached = ask_and_reset(address, path, &gated, Duration::from_secs(2)).await;
            most = most.max(gated.reading.load(Ordering::SeqCst));
            if !reached {
                break;
            }
        }
        let held = api.budget_seen().used;
        if most != 2 || held == 0 {
            wrong.push(format!(
                "{path}: {most} reads in progress, {held} bytes of the budget held"
            ));
        }
        gated.shut.store(false, Ordering::SeqCst);
        let until = Instant::now() + Duration::from_secs(20);
        while api.budget_seen().used + api.budget_seen().over > 0 {
            assert!(Instant::now() < until, "{path}: {:?} still held", api.budget_seen());
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let after = get(address, path, Duration::from_secs(20)).await;
        assert_eq!(after.map(|(status, _)| status), Some(200), "{path}");
        server.stop().await;
    }
    assert!(wrong.is_empty(), "under max_reads 2: {wrong:#?}");
}

/// The pool has 9 + 16 threads under `max_reads` 1 (`http::start`): until Dec 22, 2026 the reads of thirty clients
/// that had reset took every one of them, and the store's own file reads, the health probe's among them, never ran.
#[tokio::test(flavor = "multi_thread")]
async fn healthz_answers_after_thirty_clients_reset_their_series_reads() {
    let (_store, gated, _api, server, address) = gated(1).await;
    for _ in 0..30 {
        ask_and_reset(address, READS[0], &gated, Duration::from_millis(500)).await;
    }
    let health = get(address, "/healthz", Duration::from_secs(5)).await;
    let reading = gated.reading.load(Ordering::SeqCst);
    gated.shut.store(false, Ordering::SeqCst);
    server.stop().await;
    assert_eq!(
        health.map(|(status, _)| status),
        Some(200),
        "after 30 resets, {reading} series reads in progress under max_reads 1"
    );
}
