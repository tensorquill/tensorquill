//! Closed-loop checks for the packaged reader. Only the helper owns the client socket.
use super::*;
use std::io::{BufRead, BufReader};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

const STORE_ID: &str = "0123456789abcdef0123456789abcdef";
const STATUS: &str = "live_status";
const PROGRESS: &str = "live_progress";

fn command(address: SocketAddr) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"));
    c.args([
        "mcp-reader",
        "--live-port",
        &address.port().to_string(),
        "--run-id",
        RUN,
    ])
    .env("HTTP_PROXY", "http://127.0.0.1:1")
    .env("http_proxy", "http://127.0.0.1:1")
    .env("NO_PROXY", "")
    .env("no_proxy", "")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
    c
}

fn live(address: SocketAddr) -> Pipe {
    let mut pipe = Pipe(command(address).spawn().unwrap());
    assert_eq!(pipe.read(), json!({"reader":1}));
    pipe
}

fn write_request(pipe: &mut Pipe, id: u64, op: &str, selectors: Value) {
    let bytes = serde_json::to_vec(&json!({"request_id":id,"op":op,"selectors":selectors})).unwrap();
    let input = pipe.0.stdin.as_mut().unwrap();
    input.write_all(&(bytes.len() as u32).to_be_bytes()).unwrap();
    input.write_all(&bytes).unwrap();
    input.flush().unwrap();
}

fn refuse(pipe: &mut Pipe, op: &str, selectors: Value, expected: &str) {
    assert_eq!(
        pipe.send(json!({"request_id":18,"op":op,"selectors":selectors})),
        json!({"request_id":18,"error":expected})
    );
}

fn listener() -> TcpListener {
    TcpListener::bind(("127.0.0.1", 0)).unwrap()
}

fn accept(l: &TcpListener) -> BufReader<TcpStream> {
    l.set_nonblocking(true).unwrap();
    let until = Instant::now() + Duration::from_secs(4);
    loop {
        match l.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(4))).unwrap();
                return BufReader::new(stream);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < until => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => panic!("waiting for the helper: {e}"),
        }
    }
}

fn get_path(socket: &mut BufReader<TcpStream>, path: &str) {
    let mut first = String::new();
    socket.read_line(&mut first).unwrap();
    assert_eq!(first, format!("GET {path} HTTP/1.1\r\n"));
    let mut host = false;
    loop {
        let mut line = String::new();
        assert!(socket.read_line(&mut line).unwrap() > 0);
        if line == "\r\n" {
            break;
        }
        if line.to_lowercase().starts_with("host:") {
            assert_eq!(
                line.trim().split_once(':').unwrap().1.trim(),
                socket.get_ref().local_addr().unwrap().to_string()
            );
            host = true
        }
    }
    assert!(host)
}

fn respond(socket: &mut BufReader<TcpStream>, data: Value) {
    respond_raw(socket, &data.to_string())
}
fn respond_raw(socket: &mut BufReader<TcpStream>, text: &str) {
    write!(
        socket.get_mut(),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{text}",
        text.len()
    )
    .unwrap()
}
fn status() -> Value {
    json!({"read_api":1,"protocol":8,"judge_intake":false,"store_id":STORE_ID,
        "catalog":{"state":"building","stale":3,"built_at_ms":1700000000000i64,"path":"private"},
        "records":{"listings":42,"ranks":3,"lines_left_out":4,"behind":[{"file":"private"}],"listed_first":[{"reason":"private"}]}})
}
fn public_status() -> Value {
    json!({"read_api":1,"protocol":8,"judge_intake":false,
        "catalog":{"state":"building","stale":3,"built_at_ms":1700000000000i64},"records":{"listings":42,"ranks":3,"lines_left_out":4}})
}
fn checked(l: &TcpListener) -> BufReader<TcpStream> {
    let mut socket = accept(l);
    get_path(&mut socket, "/v1/status");
    respond(&mut socket, status());
    socket
}
fn verify(socket: &mut BufReader<TcpStream>) {
    get_path(socket, &format!("/v1/runs/{RUN}/ranks?limit=1"));
    respond(socket, json!({"run_id":RUN,"ranks":[{"rank":0}]}))
}
fn no_connections(l: &TcpListener) {
    l.set_nonblocking(true).unwrap();
    assert_eq!(l.accept().unwrap_err().kind(), std::io::ErrorKind::WouldBlock)
}

#[tokio::test]
async fn live_results_match_the_same_http_generation_and_refuse_replaced_parts() {
    let store = store();
    let mut train = norm(3, 2.5);
    train.scalars = Some(vec![("loss".into(), 1.)]);
    store.part(7, &[train, norm(4, 1.5)], false).await;
    store.scalars(7, &[logged(3, 4, "loss")]).await;
    let address = listen(Api::new(
        HttpConfig {
            store_id: Some(STORE_ID.into()),
            ..config()
        },
        store.store.clone(),
        "".into(),
    ))
    .await;
    let mut pipe = live(address);
    let status = pipe.call(STATUS, json!({}));
    assert_eq!(
        status,
        json!({"read_api":1,"protocol":5,"judge_intake":false,
        "catalog":{"state":"off","stale":0,"built_at_ms":null}})
    );
    let progress = pipe.call(PROGRESS, json!({}));
    assert_eq!(progress["status"], status);
    assert_eq!(progress["omitted"], 0);
    assert_eq!(progress["ranks"].as_array().unwrap().len(), 1);
    assert_eq!(progress["ranks"][0]["rank"], 0);
    assert_eq!(pipe.call(PROGRESS, json!({"rank":0})), progress);
    refuse(&mut pipe, PROGRESS, json!({"rank":1}), "invalid_selection");
    let page = pipe.call(LIST, json!({"fragments":true,"q":"grad_norm"}));
    assert_eq!(page, request(address, "fragments=true&q=grad_norm", 200).await);
    let mut query = point(&page, "grad_norm", 3);
    query["fragments"] = json!(true);
    let result = pipe.call(GET, query.clone());
    assert_eq!(result["items"][0]["value"], 2.5);
    assert_eq!(
        result,
        read(
            address,
            &format!("{}&step=3&mode=point&fragments=true", selector(&page, "grad_norm")),
            200
        )
        .await
    );
    let losses = pipe.call(LIST, json!({"fragments":true,"q":"loss"}));
    let find = |attachment: &str| {
        losses["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["name"] == "loss" && v["attachment"] == attachment)
            .unwrap()
    };
    let training = find("training");
    let winner = find("scalar");
    let selector = descriptor_selector(&losses, training);
    let merged = pipe.call(
        GET,
        json!({"id":training["id"],"generation":losses["generation"],"rank":0,
        "fragments":true,"mode":"point","step":3,"resolution":"latest_scalar"}),
    );
    assert_eq!(
        merged,
        read(
            address,
            &format!("{selector}&mode=point&step=3&resolution=latest_scalar&fragments=true"),
            200
        )
        .await
    );
    assert_eq!(merged["id"], training["id"]);
    assert_ne!(merged["id"], winner["id"]);
    assert_eq!(merged["descriptor"]["id"], winner["id"]);
    assert_eq!(merged["items"][0]["seq"], "4");
    let catalog = pipe.call(LIST, json!({"calculations":true,"fragments":true,"q":"work_rates"}));
    let generation = catalog["generation"].as_str().unwrap();
    let calculated = pipe.call(
        GET,
        json!({"generation":generation,"calculation":"work_rates","fragments":true}),
    );
    assert_eq!(
        calculated,
        read(
            address,
            &format!("generation={generation}&calculation=work_rates&fragments=true"),
            200
        )
        .await
    );
    let requested = pipe.call(
        GET,
        json!({"generation":generation,"calculation":"work_rates","fragments":true,
        "work_unit":"attempted_updates","remaining":500,"assume_stable":true}),
    );
    let url=format!("generation={generation}&calculation=work_rates&fragments=true&work_unit=attempted_updates&remaining=500&assume_stable=true");
    assert_eq!(requested, read(address, &url, 200).await);
    assert_eq!(requested["items"][0]["value"]["forecast"]["reason"], "missing_interval");
    read(address, &format!("{url}&remaining=1"), 400).await;
    read(address, &url.replace("assume_stable=true", "assume_stable=false"), 400).await;
    store.part(7, &[norm(5, 3.)], false).await;
    refuse(&mut pipe, GET, query, "stale_selection");
    pipe.close(true)
}

#[test]
fn live_operational_outputs_strip_private_text_and_never_merge_rank_pages() {
    let l = listener();
    let mut pipe = live(l.local_addr().unwrap());
    write_request(&mut pipe, 1, PROGRESS, json!({}));
    let mut s = checked(&l);
    get_path(&mut s, &format!("/v1/runs/{RUN}"));
    respond(
        &mut s,
        json!({"run_id":RUN,"state":"server_stopped","status_written_ms":1700000000000i64,
            "manifest":{"name":"private"},"ranks_omitted":2,"ranks":[
            {"rank":0,"state":"active","severity":"warning","attempt":9007199254740993i64,"last_step":0,
             "end_state":"{\"state\":\"closed\",\"exception\":\"private\"}","host":"private","report":{"name":"private"}},
            {"rank":7,"state":"private","severity":"private","end_state":"private"}
        ]}),
    );
    get_path(&mut s, &format!("/v1/runs/{RUN}/status"));
    respond(
        &mut s,
        json!({"run_id":RUN,"schema_version":1,"written_at_ms":1700000000000i64,"server_running":false,
            "summary":"server_stopped","refresh_seconds":5,"world_size":8,"missing_ranks":[1,4],"cross_rank_unread":{"private":22},
            "pauses":{"private":{"count":2,"total_seconds":4.5,"max_seconds":3,"last_seconds":1.5,"path":"private"}},
            "ranks":[{"rank":0,"attempt":9007199254740993i64,"last_step":0,"phase":"private","state":"active",
                "stream":"dropped","heartbeat_age_seconds":0,"liveness":"not_checked","liveness_reason":"private",
                "refused_batches":4,"dropped_rows":17,"lines_left_out":1,"rows_not_newer":2,"scalars_not_newer":0,
                "late_steps_confirmed":3,"superseded_rows":9,"lines_skipped":5,"stack":{"file":"private"},
                "ended":{"state":"closed","outcome":"raised","exception":"private"}}]}),
    );
    assert_eq!(
        pipe.read(),
        json!({"request_id":1,"result":{"watchdog":{"server_running":false,"refresh_seconds":5,"comparison":"cross_rank_unread",
            "world_size":8,"missing_ranks":[1,4],
            "pauses":[{"phase":"other","count":2,"total_seconds":4.5,"max_seconds":3,"last_seconds":1.5}]},"status":public_status(),"run_state":"server_stopped",
            "status_written_ms":1700000000000i64,"omitted":2,"ranks":[
            {"rank":0,"state":"active","severity":"warning","attempt":9007199254740993i64,"last_step":0,"end_state":"closed",
             "watchdog":{"phase":"other","stream":"dropped","heartbeat_age_seconds":0,"liveness":"not_checked",
                "outcome":"raised","refused_batches":4,"dropped_rows":17,"lines_left_out":1,"rows_not_newer":2,
                "scalars_not_newer":0,"late_steps_confirmed":3,"superseded_rows":9,"lines_skipped":5}},
            {"rank":7,"state":null,"severity":null,"end_state":null,"attempt":null,"last_step":null}
        ]}})
    );
    write_request(&mut pipe, 2, PROGRESS, json!({"rank":1500}));
    let mut s = checked(&l);
    get_path(&mut s, &format!("/v1/runs/{RUN}"));
    respond(
        &mut s,
        json!({"run_id":RUN,"state":"active","status_written_ms":42,"ranks":[{"rank":0}],"ranks_omitted":1}),
    );
    get_path(&mut s, &format!("/v1/runs/{RUN}/ranks?limit=1000"));
    respond(
        &mut s,
        json!({"run_id":RUN,"ranks":[{"rank":0}],"next_page_token":"ab12"}),
    );
    get_path(&mut s, &format!("/v1/runs/{RUN}/ranks?limit=1000&page_token=ab12"));
    respond(&mut s, json!({"run_id":RUN,"ranks":[{"rank":1500,"last_step":3}]}));
    assert_eq!(
        pipe.read(),
        json!({"request_id":2,"result":{"status":public_status(),"omitted":0,"run_state":null,"status_written_ms":null,
        "ranks":[{"rank":1500,"state":null,"severity":null,"attempt":null,"last_step":3,"end_state":null}]}})
    );
    for (time, attempt) in [(43, 8), (42, 7)] {
        write_request(&mut pipe, 3, PROGRESS, json!({"rank":0}));
        let mut s = checked(&l);
        get_path(&mut s, &format!("/v1/runs/{RUN}"));
        respond(
            &mut s,
            json!({"run_id":RUN,"state":"active","status_written_ms":42,
            "ranks":[{"rank":0,"attempt":8,"last_step":5}]}),
        );
        get_path(&mut s, &format!("/v1/runs/{RUN}/status"));
        respond(
            &mut s,
            json!({"run_id":RUN,"schema_version":1,"written_at_ms":time,"summary":"active",
            "ranks":[{"rank":0,"attempt":attempt,"last_step":5,"phase":"eval","dropped_rows":6}]}),
        );
        let changed = pipe.read();
        assert_eq!(changed["result"]["watchdog_gap"], "watchdog_changed");
        assert!(changed["result"].get("watchdog").is_none());
        assert!(changed["result"]["ranks"][0].get("watchdog").is_none());
    }
    for scope in [json!({}), json!({"rank":1})] {
        write_request(&mut pipe, 4, PROGRESS, scope.clone());
        let mut s = checked(&l);
        get_path(&mut s, &format!("/v1/runs/{RUN}"));
        let rows = json!([{"rank":0,"state":"active","attempt":8,"last_step":4},
                          {"rank":1,"state":"active","attempt":7,"last_step":9}]);
        respond(
            &mut s,
            json!({"run_id":RUN,"state":"active","status_written_ms":42,"ranks":rows}),
        );
        get_path(&mut s, &format!("/v1/runs/{RUN}/status"));
        respond(
            &mut s,
            json!({"run_id":RUN,"schema_version":1,"written_at_ms":42,"summary":"active",
            "world_size":2,"missing_ranks":[1],"ranks":rows,
            "restart":[{"rank":1,"previous_job":true,"label":"private"}]}),
        );
        let response = pipe.read();
        let sample = &response["result"];
        let ranks = sample["ranks"].as_array().unwrap();
        assert_eq!(ranks.last().unwrap()["watchdog"], json!({"previous_job":true}));
        if scope.get("rank").is_some() {
            assert_eq!(ranks.len(), 1);
            assert!(sample["watchdog"].get("missing_ranks").is_none());
            assert!(sample["watchdog"].get("world_size").is_none());
        } else {
            assert_eq!(sample["watchdog"]["missing_ranks"], json!([1]));
            assert_eq!(ranks[0]["watchdog"]["liveness"], "active");
        }
    }
    pipe.close(true)
}

#[test]
fn live_accepts_only_fixed_destinations_and_typed_requests() {
    let l = listener();
    let address = l.local_addr().unwrap();
    for args in [
        vec!["--capture"],
        vec!["--rank", "0"],
        vec!["--run", "."],
        vec!["--run-id", "other"],
    ] {
        assert_eq!(command(address).args(args).output().unwrap().status.code(), Some(2));
    }
    for id in ["", ".", "..", "a/b", "a?x", "a#b"] {
        let result = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
            .args(["mcp-reader", "--run-id", id, "--live-port", &address.port().to_string()])
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
    }
    let mut pipe = live(address);
    for (op, args) in [
        (LIST, json!({"url":"http://127.0.0.1:1"})),
        (GET, json!({"mode":"point","path":"elsewhere"})),
        (STATUS, json!({"host":"another"})),
        (PROGRESS, json!({"rank":"0"})),
        ("capture_begin", json!({"run_id":"other"})),
        ("connect", json!({"port":1})),
    ] {
        refuse(&mut pipe, op, args, "invalid_selection")
    }
    no_connections(&l);
    write_request(&mut pipe, 11, LIST, json!({"q":"a&rank=2?x#b %"}));
    let mut s = checked(&l);
    verify(&mut s);
    get_path(
        &mut s,
        &format!("/v1/runs/{RUN}/measurements?q=a%26rank%3D2%3Fx%23b+%25"),
    );
    respond(
        &mut s,
        json!({"generation":"b".repeat(32),"items":[],"scan_in_progress":false,"scan_complete":true,"next_page_token":null,"missing_ranges":[],"missing_omitted":0}),
    );
    assert_eq!(pipe.read()["result"]["generation"], "b".repeat(32));
    pipe.close(true)
}

#[test]
fn live_rejects_redirects_wrong_api_and_wrong_run_then_latches_store_change() {
    let l = listener();
    let redirect = listener();
    let mut pipe = live(l.local_addr().unwrap());
    write_request(&mut pipe, 1, STATUS, json!({}));
    let mut s = accept(&l);
    get_path(&mut s, "/v1/status");
    write!(
        s.get_mut(),
        "HTTP/1.1 302 Found\r\nLocation: http://{}/v1/status\r\nContent-Length: 0\r\n\r\n",
        redirect.local_addr().unwrap()
    )
    .unwrap();
    assert_eq!(pipe.read(), json!({"request_id":1,"error":"unavailable"}));
    no_connections(&redirect);
    for (field, v) in [
        ("read_api", json!(2)),
        ("store_id", json!(null)),
        ("store_id", json!("short")),
    ] {
        write_request(&mut pipe, 2, STATUS, json!({}));
        let mut s = accept(&l);
        get_path(&mut s, "/v1/status");
        let mut bad = status();
        bad[field] = v;
        respond(&mut s, bad);
        assert_eq!(s.read(&mut [0]).unwrap(), 0);
        assert_eq!(pipe.read()["error"], "unavailable");
    }
    write_request(&mut pipe, 3, STATUS, json!({}));
    let mut s = checked(&l);
    get_path(&mut s, &format!("/v1/runs/{RUN}/ranks?limit=1"));
    respond(&mut s, json!({"run_id":"other","ranks":[]}));
    assert_eq!(pipe.read()["error"], "unavailable");
    write_request(&mut pipe, 4, STATUS, json!({}));
    verify(&mut checked(&l));
    assert_eq!(pipe.read()["result"], public_status());
    write_request(&mut pipe, 5, STATUS, json!({}));
    let mut s = accept(&l);
    get_path(&mut s, "/v1/status");
    let mut other = status();
    other["store_id"] = json!("b".repeat(32));
    respond(&mut s, other);
    assert_eq!(s.read(&mut [0]).unwrap(), 0);
    assert_eq!(pipe.read(), json!({"request_id":5,"error":"store_changed"}));
    refuse(&mut pipe, LIST, json!({}), "store_changed");
    no_connections(&l);
    pipe.close(true)
}

#[test]
fn live_interrupted_body_is_discarded_and_only_later_calls_reconnect() {
    let l = listener();
    let mut pipe = live(l.local_addr().unwrap());
    for (id, response, expected) in [
        (
            1,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 200\r\n\r\n{\"read_api\":1",
            "unavailable",
        ),
        (
            2,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n[]",
            "unavailable",
        ),
        (
            3,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 9000000\r\n\r\n",
            "reply_too_large",
        ),
    ] {
        write_request(&mut pipe, id, STATUS, json!({}));
        let mut s = accept(&l);
        get_path(&mut s, "/v1/status");
        s.get_mut().write_all(response.as_bytes()).unwrap();
        drop(s);
        assert_eq!(pipe.read(), json!({"request_id":id,"error":expected}));
        no_connections(&l);
    }
    write_request(&mut pipe, 4, STATUS, json!({}));
    let mut s = accept(&l);
    get_path(&mut s, "/v1/status");
    let ambiguous = status()
        .to_string()
        .replacen('{', r#"{"store\u005fid":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","#, 1);
    respond_raw(&mut s, &ambiguous);
    assert_eq!(s.read(&mut [0]).unwrap(), 0);
    assert_eq!(pipe.read(), json!({"request_id":4,"error":"unavailable"}));
    for doc in [
        r#"{"run_id":"other","run_id":"RUN","ranks":[]}"#,
        r#"{"run_id":"RUN","ranks":[{"rank":0,"rank":2}]}"#,
    ] {
        write_request(&mut pipe, 5, PROGRESS, json!({}));
        let mut s = checked(&l);
        get_path(&mut s, &format!("/v1/runs/{RUN}"));
        respond_raw(&mut s, &doc.replace("RUN", RUN));
        assert_eq!(pipe.read(), json!({"request_id":5,"error":"unavailable"}));
    }
    write_request(&mut pipe, 6, STATUS, json!({}));
    verify(&mut checked(&l));
    assert_eq!(pipe.read()["result"], public_status());
    pipe.close(true)
}

#[test]
fn live_cancellation_and_eof_drop_the_active_socket_without_an_extra_frame() {
    let l = listener();
    let mut pipe = live(l.local_addr().unwrap());
    write_request(&mut pipe, 1, LIST, json!({}));
    let mut stalled = checked(&l);
    verify(&mut stalled);
    get_path(&mut stalled, &format!("/v1/runs/{RUN}/measurements"));
    let start = Instant::now();
    write_request(&mut pipe, 1, "cancel", json!({}));
    assert_eq!(pipe.read(), json!({"request_id":1,"error":"unavailable"}));
    assert_eq!(stalled.read(&mut [0]).unwrap(), 0);
    assert!(start.elapsed() < Duration::from_secs(2));
    write_request(&mut pipe, 1, "cancel", json!({}));
    write_request(&mut pipe, 2, STATUS, json!({}));
    let mut s = checked(&l);
    write_request(&mut pipe, 1, "cancel", json!({}));
    verify(&mut s);
    assert_eq!(pipe.read(), json!({"request_id":2,"result":public_status()}));
    write_request(&mut pipe, 3, STATUS, json!({}));
    let mut stalled = accept(&l);
    get_path(&mut stalled, "/v1/status");
    let start = Instant::now();
    pipe.close(true);
    assert_eq!(stalled.read(&mut [0]).unwrap(), 0);
    assert!(start.elapsed() < Duration::from_secs(2));
}

#[test]
fn live_rank_progress_requires_one_unambiguous_page_and_count() {
    let l = listener();
    let mut pipe = live(l.local_addr().unwrap());
    for ranks in [
        json!([{"rank":2,"last_step":3},{"rank":2,"last_step":7}]),
        json!([{"rank":4},{"rank":2}]),
    ] {
        write_request(&mut pipe, 1, PROGRESS, json!({"rank":2}));
        let mut s = checked(&l);
        get_path(&mut s, &format!("/v1/runs/{RUN}"));
        respond(&mut s, json!({"run_id":RUN,"ranks":ranks}));
        assert_eq!(pipe.read(), json!({"request_id":1,"error":"unavailable"}));
    }
    for (state, written, expected_state, expected_time) in [
        (
            "unknown",
            json!(1700000000000i64),
            json!("unknown"),
            json!(1700000000000i64),
        ),
        ("private", json!("private"), Value::Null, Value::Null),
    ] {
        write_request(&mut pipe, 2, PROGRESS, json!({"rank":2}));
        let mut s = checked(&l);
        get_path(&mut s, &format!("/v1/runs/{RUN}"));
        respond(
            &mut s,
            json!({"run_id":RUN,"state":state,"status_written_ms":written,"ranks":[{"rank":1},{"rank":2,"state":"active"}]}),
        );
        if written.is_i64() {
            get_path(&mut s, &format!("/v1/runs/{RUN}/status"));
            let body = r#"{"error":{"code":"run_not_found"}}"#;
            write!(
                s.get_mut(),
                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
        let progress = pipe.read();
        let data = &progress["result"];
        assert_eq!(data["ranks"].as_array().unwrap().len(), 1);
        assert_eq!(data["ranks"][0]["rank"], 2);
        assert_eq!(data["ranks"][0]["state"], "active");
        assert_eq!(data.get("run_state"), Some(&expected_state));
        assert_eq!(data.get("status_written_ms"), Some(&expected_time));
    }
    write_request(&mut pipe, 3, PROGRESS, json!({}));
    let mut s = checked(&l);
    get_path(&mut s, &format!("/v1/runs/{RUN}"));
    respond(&mut s, json!({"run_id":RUN,"ranks":[],"ranks_omitted":2}));
    assert_eq!(pipe.read(), json!({"request_id":3,"error":"unavailable"}));
    pipe.close(true)
}

#[test]
fn live_measurement_reply_must_match_the_requested_generation_and_scope() {
    let l = listener();
    let mut pipe = live(l.local_addr().unwrap());
    let generation = "a".repeat(32);
    let id = "b".repeat(64);
    for (field, value, expected) in [
        ("generation", json!("c".repeat(32)), "stale_selection"),
        ("id", json!("a".repeat(64)), "unavailable"),
        ("rank", json!(1), "unavailable"),
        ("resolution", json!("latest_scalar"), "unavailable"),
        ("descriptor", json!({"rank":0,"id":"c".repeat(64)}), "unavailable"),
    ] {
        write_request(
            &mut pipe,
            1,
            GET,
            json!({"generation":generation,"id":id,"mode":"point","rank":0,"step":7}),
        );
        let mut s = checked(&l);
        verify(&mut s);
        get_path(
            &mut s,
            &format!("/v1/runs/{RUN}/measurements/read?generation={generation}&id={id}&mode=point&rank=0&step=7"),
        );
        let mut reply = json!({"id":id,"generation":generation,"mode":"point","rank":0,"resolution":"exact","history":"resolved","descriptor":{"rank":0,"id":id},
            "status":"available","complete":true,"missing_ranges":[],"missing_omitted":0,
            "items":[{"value":33}],"next_page_token":null});
        reply[field] = value;
        respond(&mut s, reply);
        assert_eq!(pipe.read(), json!({"request_id":1,"error":expected}));
    }
    pipe.close(true)
}

#[test]
fn live_partial_control_or_second_request_releases_socket_and_stops_the_helper() {
    let l = listener();
    for interrupted in [true, false] {
        let mut pipe = live(l.local_addr().unwrap());
        write_request(&mut pipe, 1, STATUS, json!({}));
        let mut stalled = accept(&l);
        get_path(&mut stalled, "/v1/status");
        if interrupted {
            let input = pipe.0.stdin.as_mut().unwrap();
            input.write_all(&20u32.to_be_bytes()).unwrap();
            input.write_all(b"{").unwrap();
        } else {
            write_request(&mut pipe, 2, STATUS, json!({}));
        }
        let start = Instant::now();
        pipe.close(false);
        assert_eq!(stalled.read(&mut [0]).unwrap(), 0);
        assert!(start.elapsed() < Duration::from_secs(2));
        no_connections(&l);
    }
}
