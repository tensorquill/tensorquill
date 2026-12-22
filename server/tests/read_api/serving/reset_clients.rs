//! Clients that reset their connection while a read works for them. The read's thread cannot be stopped, so what the
//! read was given (its place among `HttpConfig::max_reads`, its share of the bodies' budget) stays with it until it
//! ends. The store here holds every read of a part's rows until the test opens it, so a read stays where it is. And a
//! judge whose connection is reset once the intake has its report: the call is carried through. And the reset the
//! server itself would send, by closing on a body it did not read: a refused call's client reads the answer instead.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow::array::{Float64Builder, Int64Builder, ListBuilder, MapBuilder, StringBuilder};
use object_store::GetRange;
use tensorquill_server::judge::{JudgeIntake, JudgeToken, Refusal};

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
        for asked in 0..6 {
            // The first two must reach the store, however slow the machine; a third must not.
            let patience = Duration::from_secs(if asked < 2 { 20 } else { 2 });
            let reached = ask_and_reset(address, path, &gated, patience).await;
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

/// An intake whose calls wait until it is `open`: how many have begun, how many have ended.
#[derive(Default)]
struct Held {
    open: AtomicBool,
    begun: AtomicUsize,
    ended: AtomicUsize,
}

impl Held {
    async fn take(&self) -> Result<(), Refusal> {
        self.begun.fetch_add(1, Ordering::SeqCst);
        while !self.open.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        self.ended.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

impl JudgeIntake for Held {
    fn put_report<'a>(&'a self, _: &'a str, _: i32, _: Vec<u8>) -> BoxFuture<'a, Result<(), Refusal>> {
        Box::pin(self.take())
    }

    fn put_cross_rank<'a>(&'a self, _: &'a str, _: Value) -> BoxFuture<'a, Result<(), Refusal>> {
        Box::pin(self.take())
    }
}

/// A call the intake has begun is carried to its end though its client has reset the connection, and a stop of the
/// read API waits for it: what it stores is then in the store, in the catalog and in the run state, or in none of
/// them. Until Dec 22, 2026 it was dropped wherever it stood, with the connection. One connection is allowed, so the
/// answer to the next one shows that the first is gone.
#[tokio::test(flavor = "multi_thread")]
async fn a_call_of_the_judges_that_has_begun_is_carried_through_when_its_client_resets() {
    const TOKEN: &str = "judge-token-0123456789abcdef0123456789";
    let mut dropped = Vec::new();
    for path in ["/v1/judge/runs/r/ranks/0/report", "/v1/judge/runs/r/cross-rank"] {
        for stopped in [false, true] {
            let store = store();
            let intake = Arc::new(Held::default());
            let config = HttpConfig {
                store_id: Some("0123".into()),
                max_connections: 1,
                shutdown_grace: Duration::from_secs(20),
                ..HttpConfig::default()
            };
            let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
            let address = listener.local_addr().unwrap();
            let token = JudgeToken::new(TOKEN).unwrap();
            let api = Api::new(config, store.store.clone(), "".into()).with_judge(intake.clone(), token);
            let server = http::start(listener, Arc::new(api)).unwrap();
            let mut stream = TcpStream::connect(address).await.unwrap();
            let request = format!(
                "PUT {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {TOKEN}\r\nContent-Length: 2\r\n\r\n{{}}"
            );
            stream.write_all(request.as_bytes()).await.unwrap();
            let until = Instant::now() + Duration::from_secs(20);
            while intake.begun.load(Ordering::SeqCst) == 0 {
                assert!(Instant::now() < until, "{path}: never begun");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            #[allow(deprecated)]
            stream.set_linger(Some(Duration::ZERO)).unwrap();
            drop(stream);
            while get(address, "/v1/status", Duration::from_secs(5))
                .await
                .map(|(status, _)| status)
                != Some(200)
            {
                assert!(Instant::now() < until, "{path}: the reset connection is still open");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            let ended = if stopped {
                let stopping = tokio::spawn(server.stop());
                tokio::time::sleep(Duration::from_millis(100)).await;
                intake.open.store(true, Ordering::SeqCst);
                stopping.await.unwrap() && intake.ended.load(Ordering::SeqCst) == 1
            } else {
                intake.open.store(true, Ordering::SeqCst);
                let until = Instant::now() + Duration::from_secs(5);
                while intake.ended.load(Ordering::SeqCst) == 0 && Instant::now() < until {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                server.stop().await;
                intake.ended.load(Ordering::SeqCst) == 1
            };
            if !ended {
                dropped.push(format!(
                    "{path}, the read API {}",
                    if stopped { "stopping" } else { "running" }
                ));
            }
        }
    }
    assert!(dropped.is_empty(), "begun and never ended: {dropped:#?}");
}

/// A judge's call refused before its body is read is answered to a client that sends the body whole before it reads,
/// whether the body's length is declared or it comes in chunks. Until Dec 22, 2026 only a declared one was read first:
/// a chunked one was left unread, and closing the connection on it reset the client (900 KB with a wrong token:
/// Python's `http.client` met a broken pipe in 150 of 150 tries and never saw the `401`). A client that waits to be
/// told to send its body is not told so, whatever the body's length: it gets the refusal at once.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_call_of_the_judges_is_answered_though_its_body_comes_first() {
    let store = store();
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let token = JudgeToken::new("judge-token-0123456789abcdef0123456789").unwrap();
    let api = Api::new(quick(), store.store.clone(), "".into()).with_judge(Arc::new(Held::default()), token);
    let server = http::start(listener, Arc::new(api)).unwrap();
    let body = vec![b'y'; 900_000];
    let chunks = body.chunks(8192).flat_map(|chunk| {
        let mut sent = format!("{:x}\r\n", chunk.len()).into_bytes();
        sent.extend(chunk);
        sent.extend(b"\r\n");
        sent
    });
    let bodies = [
        (format!("Content-Length: {}", body.len()), body.clone()),
        (
            "Transfer-Encoding: chunked".to_string(),
            chunks.chain(*b"0\r\n\r\n").collect(),
        ),
    ];
    let mut seen = std::collections::BTreeMap::new();
    for (framing, body) in &bodies {
        let mut request = format!(
            "PUT /v1/judge/runs/r/ranks/0/report HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer wrong\r\n{framing}\r\n\r\n"
        )
        .into_bytes();
        request.extend(body);
        for _ in 0..20 {
            let mut stream = TcpStream::connect(address).await.unwrap();
            let outcome = async {
                stream.write_all(&request).await?;
                let mut answer = Vec::new();
                stream.read_to_end(&mut answer).await?;
                Ok::<_, std::io::Error>(
                    String::from_utf8_lossy(&answer)
                        .lines()
                        .next()
                        .unwrap_or("")
                        .to_string(),
                )
            };
            let outcome = match tokio::time::timeout(Duration::from_secs(20), outcome).await {
                Ok(Ok(line)) => line,
                Ok(Err(error)) => error.kind().to_string(),
                Err(_) => "no end within 20 s".to_string(),
            };
            *seen.entry((framing.as_str(), outcome)).or_insert(0) += 1;
        }
    }
    let waits = "PUT /v1/judge/runs/r/ranks/0/report HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer wrong\r\n\
                 Transfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n";
    let (status, _) = raw(address, waits).await;
    server.stop().await;
    assert_eq!(status, 401, "a client that waits before it sends its body");
    let answered = "HTTP/1.1 401 Unauthorized".to_string();
    let expected = bodies
        .iter()
        .map(|(framing, _)| ((framing.as_str(), answered.clone()), 20))
        .collect();
    assert_eq!(seen, expected, "what 20 clients of each kind met");
}
