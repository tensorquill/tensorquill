//! `--exit-with-parent` (Nov 30, 2026): a server whose parent ends stops as at SIGTERM,
//! within about a second: its last flush is stored, every status of its runs says it stopped, and the store's lock
//! is free for the next server. A program of its own because, on Linux, it makes itself the subreaper of the
//! orphaned server to read its exit status, which is a setting of the whole process. Beside it, the other ends of the
//! process: SIGHUP, from a terminal that is closed, and a stop while a read never returns.

#![cfg(unix)]

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const RUN: &str = "ewp";
const STEPS: usize = 20;

fn records(folder: &Path) {
    std::fs::create_dir_all(folder).unwrap();
    let mut file = std::fs::File::create(folder.join(format!("{RUN}.rank0.jsonl"))).unwrap();
    for step in 0..STEPS {
        writeln!(
            file,
            r#"{{"schema_version": 1, "run_id": "{RUN}", "rank": 0, "attempt": 1, "step": {step}, "ts": {step}.0, "grad_norm": 1.0}}"#
        )
        .unwrap();
    }
}

/// Stops the server `pid` when dropped if it is still running (SIGKILL), so that a test that fails, or one that only
/// signals it, leaves no server behind: the servers here are orphans of a shell, whose parent is then process 1.
struct Reaped(i32);

impl Drop for Reaped {
    fn drop(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while alive(self.0) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        if alive(self.0) {
            // SAFETY: the pid is the server this test started, still alive.
            unsafe {
                libc::kill(self.0, libc::SIGKILL);
            }
        }
    }
}

fn alive(pid: i32) -> bool {
    // SAFETY: signal 0 checks that the process exists and sends nothing.
    unsafe { libc::kill(pid, 0) == 0 }
}

/// The last step of the parts stored for the run's rank 0, from their names.
fn last_stored(store: &Path) -> Option<i64> {
    let rank = store.join("runs").join(RUN).join("rank=0");
    let mut last = None;
    for attempt in std::fs::read_dir(rank).ok()?.flatten() {
        let Ok(parts) = std::fs::read_dir(attempt.path()) else {
            continue; // the rank's attempts.json
        };
        for part in parts.flatten() {
            let name = part.file_name().to_string_lossy().into_owned();
            if let Some(step) = name.strip_suffix(".parquet").and_then(|n| n.rsplit('-').next()) {
                last = last.max(step.parse::<i64>().ok());
            }
        }
    }
    last
}

#[test]
fn a_server_whose_parent_ends_stops_as_at_sigterm_with_its_last_flush_stored() {
    #[cfg(target_os = "linux")]
    // SAFETY: a flag of this process; the orphaned server is then given to it, so its exit status can be read.
    unsafe {
        libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);
    }
    let dir = tempfile::Builder::new()
        .prefix("ewp-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let folder = dir.path().join("records");
    let store = dir.path().join("store");
    let log = dir.path().join("server.log");
    records(&folder);
    // A shell that starts the server in the background, says its pid and ends 3 s later: the server's parent ends.
    // --flush-seconds 600: no part is written before the stop, so what is stored is the stop's last flush.
    let shell = Command::new("sh")
        .arg("-c")
        .arg(r#""$0" "$@" --exit-with-parent=$$ >"$SERVER_LOG" 2>&1 & echo $!; sleep 3"#)
        .arg(env!("CARGO_BIN_EXE_tensorquill-server"))
        .args(["--records"])
        .arg(&folder)
        .arg("--store")
        .arg(&store)
        .args([
            "--flush-seconds",
            "600",
            "--watchdog-seconds",
            "0.5",
            "--catalog",
            "off",
        ])
        .env("SERVER_LOG", &log)
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_CACHE_HOME", dir.path().join("cache"))
        .env("TMPDIR", dir.path())
        .output()
        .unwrap();
    let pid: i32 = String::from_utf8_lossy(&shell.stdout).trim().parse().unwrap();
    let _reaped = Reaped(pid);
    let ended = Instant::now();
    #[cfg(target_os = "linux")]
    let status = {
        let mut status = 0;
        // SAFETY: waits for the orphaned server, which this process now reaps; `status` outlives the call.
        assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);
        status
    };
    while alive(pid) {
        assert!(
            ended.elapsed() < Duration::from_secs(10),
            "the server outlived its parent by 10 s"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let took = ended.elapsed();
    #[cfg(target_os = "linux")]
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "status {status:#x}"
    );
    let said = std::fs::read_to_string(&log).unwrap();
    assert!(
        said.contains("the process that started it has ended (--exit-with-parent): stopping"),
        "{said}"
    );
    assert!(!said.contains("panicked"), "{said}");
    assert!(took < Duration::from_secs(5), "stopped {took:?} after its parent ended");
    assert_eq!(last_stored(&store), Some(STEPS as i64 - 1), "{said}");
    let status: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(store.join("runs").join(RUN).join("watchdog.json")).unwrap())
            .unwrap();
    assert_eq!(status["server_running"], false, "{status}");
    // The lock is free: the next server on the store starts at once.
    let mut next = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .args(["--listen", "127.0.0.1:0", "--store"])
        .arg(&store)
        .args(["--catalog", "off"])
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_CACHE_HOME", dir.path().join("cache"))
        .env("TMPDIR", dir.path())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(next.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(line.starts_with("tensorquill-server listening on "), "{line:?}");
    next.kill().unwrap();
    next.wait().unwrap();
}

/// A server told a parent that is not its own (the supervisor ended before the server started watching) stops at
/// once, as at SIGTERM, and exits 0.
#[test]
fn a_server_whose_named_parent_is_not_its_parent_stops_at_once() {
    let dir = tempfile::Builder::new()
        .prefix("ewp-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let folder = dir.path().join("records");
    records(&folder);
    let began = Instant::now();
    let done = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .arg("--records")
        .arg(&folder)
        .arg("--store")
        .arg(dir.path().join("store"))
        .args(["--catalog", "off", "--exit-with-parent=1"])
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_CACHE_HOME", dir.path().join("cache"))
        .env("TMPDIR", dir.path())
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&done.stderr);
    assert!(done.status.success(), "{:?} {said}", done.status);
    assert!(said.contains("(--exit-with-parent): stopping"), "{said}");
    assert!(began.elapsed() < Duration::from_secs(10), "{:?}", began.elapsed());
}

#[test]
fn without_the_flag_a_server_outlives_its_parent() {
    let dir = tempfile::Builder::new()
        .prefix("ewp-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let folder = dir.path().join("records");
    records(&folder);
    let shell = Command::new("sh")
        .arg("-c")
        .arg(r#""$0" "$@" >/dev/null 2>&1 & echo $!"#)
        .arg(env!("CARGO_BIN_EXE_tensorquill-server"))
        .arg("--records")
        .arg(&folder)
        .arg("--store")
        .arg(dir.path().join("store"))
        .args(["--catalog", "off"])
        .env("XDG_STATE_HOME", dir.path().join("state"))
        .env("XDG_CACHE_HOME", dir.path().join("cache"))
        .env("TMPDIR", dir.path())
        .output()
        .unwrap();
    let pid: i32 = String::from_utf8_lossy(&shell.stdout).trim().parse().unwrap();
    // Until Dec 5, 2026 the server was sent SIGTERM and not waited for: one still stopping when the test process
    // ended stayed, a child of process 1 (found by the review of lane S2). It is now waited for, and killed past 10 s.
    let _reaped = Reaped(pid);
    std::thread::sleep(Duration::from_secs(2));
    let running = alive(pid);
    // SAFETY: stops the server this test started; the pid is that process's while it is alive.
    unsafe {
        libc::kill(pid, libc::SIGTERM);
    }
    assert!(
        running,
        "a server without --exit-with-parent stopped when its parent ended"
    );
}

/// The server on the records folder `folder` and the store `store`, its other files in `dir`; killed when dropped.
struct Server(std::process::Child, std::path::PathBuf);

impl Server {
    fn start(dir: &Path, flush_seconds: &str, change: impl FnOnce(&mut Command)) -> Self {
        let log = dir.join("server.log");
        let mut command = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"));
        command
            .arg("--records")
            .arg(dir.join("records"))
            .arg("--store")
            .arg(dir.join("store"))
            .args(["--flush-seconds", flush_seconds, "--watchdog-seconds", "0.2"])
            .args(["--catalog", "off"])
            .env("XDG_STATE_HOME", dir.join("state"))
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .env("TMPDIR", dir)
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&log).unwrap());
        change(&mut command);
        Self(command.spawn().unwrap(), log)
    }

    fn signal(&self, signal: i32) {
        // SAFETY: signals the server this test started and has not waited for.
        unsafe {
            libc::kill(self.0.id() as i32, signal);
        }
    }

    /// Its exit status once it has ended, none when it still runs after `within`.
    fn ended(&mut self, within: Duration) -> Option<std::process::ExitStatus> {
        let deadline = Instant::now() + within;
        loop {
            let ended = self.0.try_wait().unwrap();
            if ended.is_some() || Instant::now() > deadline {
                return ended;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn said(&self) -> String {
        std::fs::read_to_string(&self.1).unwrap()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn wait_for(what: &str, server: &Server, mut check: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !check() {
        assert!(Instant::now() < deadline, "never {what}: {}", server.said());
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn status(store: &Path) -> Option<serde_json::Value> {
    serde_json::from_slice(&std::fs::read(store.join("runs").join(RUN).join("watchdog.json")).ok()?).ok()
}

/// A terminal that is closed, or an ssh session that ends, sends SIGHUP: a server started bare in it stops as at
/// SIGTERM. Until Dec 22, 2026 the signal ended the process where it stood, with the rows it held not stored and its
/// runs' statuses left at `active`. The server is given SIGHUP at its default action, as a shell in a terminal starts
/// it, also when the tests themselves run with it ignored, under `nohup` say.
#[test]
fn a_server_whose_terminal_is_closed_stops_as_at_sigterm() {
    use std::os::unix::process::CommandExt;
    for signal in [libc::SIGTERM, libc::SIGHUP] {
        let dir = tempfile::Builder::new()
            .prefix("ewp-")
            .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
            .unwrap();
        records(&dir.path().join("records"));
        let store = dir.path().join("store");
        let mut server = Server::start(dir.path(), "600", |command| {
            // SAFETY: `signal` is async-signal-safe, and the closure does nothing else between the fork and the exec.
            unsafe {
                command.pre_exec(|| {
                    libc::signal(libc::SIGHUP, libc::SIG_DFL);
                    Ok(())
                });
            }
        });
        wait_for("took the rows", &server, || {
            status(&store).is_some_and(|status| status["ranks"][0]["last_step"] == STEPS as i64 - 1)
        });
        assert_eq!(last_stored(&store), None, "a part was written before the stop");
        server.signal(signal);
        let ended = server.ended(Duration::from_secs(30));
        let running = status(&store).map(|status| status["server_running"].clone());
        assert_eq!(
            (ended.and_then(|ended| ended.code()), last_stored(&store), running),
            (Some(0), Some(STEPS as i64 - 1), Some(serde_json::Value::Bool(false))),
            "after signal {signal}, {ended:?}: {}",
            server.said()
        );
    }
}

/// Under `nohup`, which starts a program with SIGHUP ignored so that it outlives its terminal, the server goes on.
#[test]
fn a_server_started_with_sighup_ignored_outlives_its_terminal() {
    use std::os::unix::process::CommandExt;
    let dir = tempfile::Builder::new()
        .prefix("ewp-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let folder = dir.path().join("records");
    let store = dir.path().join("store");
    records(&folder);
    let mut server = Server::start(dir.path(), "0.2", |command| {
        // SAFETY: `signal` is async-signal-safe, and the closure does nothing else between the fork and the exec.
        unsafe {
            command.pre_exec(|| {
                libc::signal(libc::SIGHUP, libc::SIG_IGN);
                Ok(())
            });
        }
    });
    wait_for("stored the rows", &server, || {
        last_stored(&store) == Some(STEPS as i64 - 1)
    });
    server.signal(libc::SIGHUP);
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(folder.join(format!("{RUN}.rank0.jsonl")))
        .unwrap();
    writeln!(
        file,
        r#"{{"schema_version": 1, "run_id": "{RUN}", "rank": 0, "attempt": 1, "step": {STEPS}, "ts": {STEPS}.0, "grad_norm": 1.0}}"#
    )
    .unwrap();
    wait_for("stored the row written after SIGHUP", &server, || {
        last_stored(&store) == Some(STEPS as i64)
    });
    assert_eq!(server.ended(Duration::from_secs(1)), None, "{}", server.said());
    server.signal(libc::SIGTERM);
    let ended = server.ended(Duration::from_secs(30));
    assert!(
        ended.is_some_and(|ended| ended.success()),
        "{ended:?}: {}",
        server.said()
    );
}

/// A stop ends the process though a read it began never returns, as one of a network mount that stopped answering.
/// Here it is the read of a rank's saved offset: a FIFO that nobody writes into, whose opening waits for good. Until
/// Dec 22, 2026 the runtime waited for that read once everything else had stopped, so the process stayed after its
/// statuses said it had stopped and its store's lock was free, also when its supervisor was gone.
#[test]
fn a_stop_ends_the_process_though_a_read_never_returns() {
    let dir = tempfile::Builder::new()
        .prefix("ewp-")
        .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .unwrap();
    let store = dir.path().join("store");
    let offsets = store.join("folder");
    records(&dir.path().join("records"));
    std::fs::write(dir.path().join("records").join("hung.rank0.jsonl"), "").unwrap();
    std::fs::create_dir_all(&offsets).unwrap();
    let fifo = std::ffi::CString::new(offsets.join("hung.rank0.jsonl.json").to_str().unwrap()).unwrap();
    // SAFETY: a path of the test's own folder, NUL-terminated.
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    let mut server = Server::start(dir.path(), "0.2", |_| {});
    wait_for("stored the rows", &server, || {
        last_stored(&store) == Some(STEPS as i64 - 1)
    });
    server.signal(libc::SIGTERM);
    let ended = server.ended(Duration::from_secs(20));
    let said = server.said();
    assert!(said.contains("ranks still busy"), "no read was left hanging: {said}");
    let running = status(&store).map(|status| status["server_running"].clone());
    assert!(
        ended.is_some_and(|ended| ended.success()),
        "20 s after SIGTERM: {ended:?}; its status says server_running {running:?}: {said}"
    );
}
