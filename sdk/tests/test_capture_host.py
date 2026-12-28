"""The callback carries scoped measurements or a reason for each gap."""

import threading
import time

import pytest


def sample(**fields):
    return {"version": 1, "source": "host", "kind": "sample", "value": {
        "host_id": 1, "observed_ns": 7_000_000_000, "origin": "linux", **fields,
    }}


def test_host_reader_distinguishes_a_zero_from_an_omission():
    from tensorquill.evidence_host import read_host

    entry = sample(device_id=2, elapsed_ns=5_000_000_000,
                   read_bytes_per_second=0, write_reason="reset")
    evidence = read_host("device_io", entry)
    assert evidence.read_bytes_per_second == 0
    assert evidence.write_bytes_per_second is None
    assert evidence.write_reason == "reset"
    assert evidence.device_id == 2
    assert evidence.name == "device_io"
    assert read_host("device_io", dict(entry, name="device_io")) == evidence
    assert read_host("device_io", None).reason == "absent"


@pytest.mark.parametrize("entry", [
    sample(busy_fraction=0, elapsed_ns=0),
    sample(busy_fraction=0, elapsed_ns=8_000_000_000),
    sample(busy_fraction=0, elapsed_ns=1_000_000_000, reason="baseline"),
    sample(busy_fraction=True, elapsed_ns=1_000_000_000),
    sample(busy_fraction=float("nan"), elapsed_ns=1_000_000_000),
    sample(busy_fraction=1.01, elapsed_ns=1_000_000_000),
    sample(reason="secret"), sample(reason="baseline", path="/private"),
    sample(reason="baseline", origin="secret"), sample(reason="baseline", host_id=False),
    sample(reason="baseline", observed_ns=2**63), sample(),
    dict(sample(reason="baseline"), source="other"),
    dict(sample(reason="baseline"), name="process"),
    dict(sample(reason="baseline"), kind="scalar"),
    dict(sample(reason="baseline"), version=True),
    dict(sample(reason="baseline"), version=2),
    {"value": {}}, [],
])
def test_host_reader_refuses_unknown_unsafe_or_ambiguous_samples(entry):
    from tensorquill.evidence_host import HostSample, read_host

    assert read_host("host_cpu", entry) == HostSample(reason="invalid")


def test_host_reader_keeps_process_and_mount_scopes_separate():
    from tensorquill.evidence_host import read_host

    process = sample(process_id=3, rss_bytes=0, cpu_reason="baseline")
    assert read_host("process", process).rss_bytes == 0
    assert read_host("filesystem", process).reason == "invalid"
    mount = sample(mount_slot=1, mount_id=4, remote=True, free_bytes=128,
                   available_bytes=0, device_reason="unsupported")
    assert read_host("filesystem", mount).free_bytes == 128
    mount["value"]["device_id"] = 4
    del mount["value"]["device_reason"]
    assert read_host("filesystem", mount).reason == "invalid"
    mount["value"]["remote"] = False
    assert read_host("filesystem", mount).device_id == 4
    mount["value"]["available_bytes"] = 129
    assert read_host("filesystem", mount).reason == "invalid"


SECOND = 10**9


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(.002)


class Output:
    def __init__(self):
        self.entries = []

    def __call__(self, name, measurement):
        self.entries.append((name, measurement))

    def take(self, name, index=0):
        from tensorquill.evidence_host import read_host

        def matches():
            return [read_host(k, v) for k, v in self.entries if k == name]
        wait_for(lambda: len(matches()) > index)
        return matches()[index]


class Source:
    now = 0
    cpu = (1, 2, 3, 4, 5, 6, 7, 8)

    def host(self):
        from tensorquill.capture_host import HostTicks

        self.thread = threading.current_thread()
        return HostTicks(self.now, self.cpu)


@pytest.fixture
def source(monkeypatch):
    import tensorquill.capture_host as host

    source = Source()
    monkeypatch.setattr(host, "monotonic_ns", lambda: source.now)
    return source


def test_host_tick_fractions_use_all_states_except_idle_and_wait(source):
    from tensorquill.capture_host import HostMonitor

    monitor = HostMonitor(source=source)
    output = Output()
    try:
        assert not hasattr(source, "thread")
        monitor.subscribe(output)
        assert output.take("host_cpu").reason == "baseline"
        assert source.thread is not threading.current_thread()
        source.now = SECOND - 1
        time.sleep(.06)
        assert len(output.entries) == 1
        source.cpu = (11, 12, 13, 54, 15, 9, 10, 12)
        source.now = SECOND
        value = output.take("host_cpu", 1)
        assert value.busy_fraction == .4
        assert value.elapsed_ns == SECOND
        assert value.origin == "supplied"
        source.cpu = (11, 12, 13, 60, 15, 9, 10, 12)
        source.now = 7 * SECOND
        assert output.take("host_cpu", 2).busy_fraction == 0
        source.now += SECOND
        assert output.take("host_cpu", 3).reason == "reset"
        source.cpu = (31, 12, 13, 60, 14, 9, 10, 12)
        source.now += SECOND
        assert output.take("host_cpu", 4).reason == "reset"
    finally:
        monitor.close()


def test_pid_lifetime_and_rss_survive_independent_cpu_resets(source):
    from tensorquill.capture_host import HostMonitor, ProcessTicks

    rows = iter([
        (4, 4, 700, 100, 32), (4, 4, 950, 150, 0),
        (4, 4, 800, 500, 8), (5, 5, 900, 520, 40),
        (5, 6, 1000, 640, 80), (6, 6, 1100, 740, None),
        (6, 6, 1100, 740, True), (6, 6, None, 760, 48),
    ])
    source.process = lambda: ProcessTicks(source.now, 123456, *next(rows), hz=100)
    monitor = HostMonitor(source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        first = output.take("process")
        assert first.cpu_reason == "baseline" and first.rss_bytes == 32 * 1024
        assert first.process_id and first.process_id != 123456
        assert all(123456 not in data["value"].values() for _, data in output.entries)
        assert all("123456" not in repr(data["value"].keys()) for _, data in output.entries)
        source.now = 2 * SECOND
        second = output.take("process", 1)
        assert second.rss_bytes == 0 and second.cpu_percent == 150
        assert second.elapsed_ns == 2 * SECOND
        assert second.process_id == first.process_id
        source.now += SECOND
        assert output.take("process", 2).cpu_reason == "reset"
        source.now += SECOND
        other = output.take("process", 3)
        assert other.cpu_reason == "replaced" and other.rss_bytes == 40960
        assert other.process_id != first.process_id
        source.now += SECOND
        torn = output.take("process", 4)
        assert torn.reason == "replaced" and torn.rss_bytes is None
        source.now += SECOND
        fresh = output.take("process", 5)
        assert fresh.cpu_reason == "baseline" and fresh.rss_reason == "unavailable"
        source.now += SECOND
        zero = output.take("process", 6)
        assert zero.cpu_percent == 0 and zero.rss_reason == "invalid"
        source.now += SECOND
        partial = output.take("process", 7)
        assert partial.cpu_reason == "unavailable" and partial.rss_bytes == 49152
    finally:
        monitor.close()


def test_shared_device_has_one_stream_and_uses_elapsed_not_nominal_time(source):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    paths = ("/private/a", "/private/b", "/private/c", "/private/d")
    disk = (8901, 777)
    calls = []
    sectors = [(8, 3), (68, 3), (67, 8), (None, 13)]

    def filesystem(path):
        remote = path == paths[2]
        backing = disk if path != paths[3] else None
        return Filesystem(source.now, paths.index(path), remote, 512, 128, backing)

    def device(identity):
        calls.append(identity)
        return DeviceTicks(source.now, identity, *sectors[len(calls) - 1])

    source.filesystem = filesystem
    source.device = device
    monitor = HostMonitor(paths, source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        first = output.take("device_io")
        mounts = {m.mount_slot: m for m in (output.take("filesystem", i) for i in range(4))}
        assert mounts[1].mount_id != mounts[2].mount_id
        assert mounts[1].device_id == mounts[2].device_id == first.device_id
        assert mounts[3].remote and mounts[3].device_reason == "unsupported"
        assert mounts[4].device_reason == "unavailable" and mounts[4].free_bytes == 512
        assert mounts[4].available_bytes == 128
        assert first.read_reason == first.write_reason == "baseline"
        assert "/private" not in str(output.entries)
        assert all(8901 not in data["value"].values() for _, data in output.entries)
        output.take("host_cpu")
        source.now = 5 * SECOND - 1
        time.sleep(.06)
        assert calls == [disk]
        assert sum(name == "filesystem" for name, _ in output.entries) == 4
        output.take("host_cpu", 1)
        source.now = 6 * SECOND
        second = output.take("device_io", 1)
        output.take("host_cpu", 2)
        output.take("filesystem", 7)
        assert second.elapsed_ns == 6 * SECOND
        assert second.read_bytes_per_second == 5120 and second.write_bytes_per_second == 0
        source.now += 5 * SECOND
        third = output.take("device_io", 2)
        output.take("host_cpu", 3)
        output.take("filesystem", 11)
        assert third.read_reason == "reset" and third.write_bytes_per_second == 512
        source.now += 5 * SECOND
        fourth = output.take("device_io", 3)
        assert fourth.read_reason == "unavailable" and fourth.write_bytes_per_second == 512
        assert calls == [disk] * 4
    finally:
        monitor.close()


def test_failures_are_bounded_categorized_private_and_isolated(source):
    from tensorquill.capture_host import HostMonitor

    calls = []

    def denied(path):
        calls.append(path)
        raise PermissionError("secret")

    source.filesystem = denied
    monitor = HostMonitor(("/private",), source=source)
    output = Output()
    try:
        with pytest.warns(RuntimeWarning) as warnings:
            monitor.subscribe(output)
            for i in range(3):
                source.now = i * 5 * SECOND
                assert output.take("filesystem", i).reason == "denied"
                assert output.take("host_cpu", i).name == "host_cpu"
            source.now += 5 * SECOND
            assert output.take("host_cpu", 3).name == "host_cpu"
            assert len(calls) == 3
        assert len(warnings) == 1
        assert "secret" not in str(output.entries) + str(warnings[0].message)
        assert "/private" not in str(output.entries) + str(warnings[0].message)
    finally:
        monitor.close()


def test_replacement_and_remount_never_join_incompatible_sectors(source):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    rows = iter([(2, 11), (2, 12), (3, 12), (3, 12), (3, 12)])

    def filesystem(path):
        mount, generation = next(rows)
        return Filesystem(source.now, mount, False, 5, None, (31, generation))

    def device(key):
        actual = (31, 13) if source.now == 15 * SECOND else key
        return DeviceTicks(source.now, actual, 10, 40)

    source.filesystem = filesystem
    source.device = device
    output = Output()
    monitor = HostMonitor(("/private",), source=source)
    try:
        monitor.subscribe(output)
        old = output.take("device_io")
        output.take("host_cpu")
        source.now += 5 * SECOND
        new = output.take("device_io", 1)
        output.take("host_cpu", 1)
        assert old.device_id != new.device_id
        assert new.read_reason == "baseline"
        source.now += 5 * SECOND
        again = output.take("device_io", 2)
        output.take("host_cpu", 2)
        assert output.take("filesystem", 1).mount_id != output.take("filesystem", 2).mount_id
        assert again.write_reason == "baseline"
        source.now += 5 * SECOND
        assert output.take("device_io", 3).reason == "replaced"
        output.take("host_cpu", 3)
        source.now += 5 * SECOND
        assert output.take("device_io", 4).read_reason == "baseline"
    finally:
        monitor.close()


@pytest.mark.filterwarnings("error")
def test_staggered_subscribers_close_and_restart_around_blocked_storage(source, caplog):
    from tensorquill.capture_host import Filesystem, HostMonitor

    arrived, release, returned = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def filesystem(path):
        calls.append(source.now)
        if len(calls) == 1:
            arrived.set()
            release.wait(4)
            returned.set()
            return Filesystem(source.now, 1, False, 100, 90, None)
        return Filesystem(source.now, 2, False, 10, 5, None)

    source.filesystem = filesystem
    monitor = HostMonitor(("/private",), source=source)
    a, b, c = Output(), Output(), Output()
    try:
        first = monitor.subscribe(a)
        assert arrived.wait(2)
        a.take("host_cpu")
        second = monitor.subscribe(b)
        source.now = SECOND
        assert b.take("host_cpu").observed_ns == SECOND
        a.take("host_cpu", 1)
        first.close()
        source.now = 11 * SECOND
        assert b.take("host_cpu", 1).observed_ns == 11 * SECOND
        assert b.take("filesystem").reason == "stalled"
        assert len(caplog.records) == 1
        second.close()
        assert not returned.is_set()
        monitor.subscribe(c)
        source.now += SECOND
        assert c.take("host_cpu").reason == "baseline"
        release.set()
        assert returned.wait(2)
        time.sleep(.06)
        assert len(calls) == 1
        assert len(a.entries) == 2 and len(b.entries) == 3
        source.now += 5 * SECOND
        assert c.take("filesystem").free_bytes == 10
        assert calls == [0, 17 * SECOND]
    finally:
        monitor.close()
        release.set()


@pytest.mark.filterwarnings("error")
def test_a_late_or_invalid_poll_never_becomes_a_baseline(source):
    from tensorquill.capture_host import HostMonitor, HostTicks

    def query():
        if source.now == 0:
            source.now = 3 * SECOND
            return HostTicks(source.now, source.cpu)
        if source.now == 4 * SECOND:
            return HostTicks(5 * SECOND, source.cpu)
        return HostTicks(source.now, source.cpu)

    source.host = query
    monitor = HostMonitor(source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        assert output.take("host_cpu").reason == "late"
        source.now += SECOND
        assert output.take("host_cpu", 1).reason == "invalid"
        source.now += SECOND
        assert output.take("host_cpu", 2).reason == "baseline"
    finally:
        monitor.close()


def test_linux_ticks_exclude_guest_and_protect_a_torn_process_read(monkeypatch, tmp_path):
    import io
    import os
    import sys

    from tensorquill.capture_host import LinuxHostSource, ProcessTicks

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    current = 0
    starts = iter([555, 556])
    def opened(path, *args, **kwargs):
        nonlocal current
        if path == "/proc/stat":
            return io.BytesIO(b"cpu  1 2 3 4 5 6 7 8 99 9\ncpu0 1 2 3\n")
        if path == "/proc/self/stat":
            start = next(starts)
            current += 1
            row = f"{os.getpid()} (job (a) b) S " + "0 " * 10 + "20 10 " + "0 " * 6 + f"{start} 0 42\n"
            return io.BytesIO(row.encode())
        if path == "/proc/self/status":
            assert current == 1
            return io.BytesIO(b"Name: job\nVmRSS:\t42 kB\n")
        raise AssertionError(path)

    monkeypatch.setattr("builtins.open", opened)
    native = LinuxHostSource()
    assert native.host().ticks == (1, 2, 3, 4, 5, 6, 7, 8)
    process = native.process()
    assert process == ProcessTicks(process.observed_ns, os.getpid(), 555, 556, 20, 10, 42,
                                   os.sysconf("SC_CLK_TCK"))


def test_linux_maps_fd_to_device_and_uses_fragment_size(monkeypatch, tmp_path):
    import io
    import os
    import sys
    from types import SimpleNamespace

    from tensorquill.capture_host import LinuxHostSource

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    dev = tmp_path.stat().st_dev
    address = f"{os.major(dev)}:{os.minor(dev)}"
    numbers = address.replace(":", " ")
    def opened(path, *args, **kwargs):
        if path.startswith("/proc/self/fdinfo/"):
            return io.BytesIO(b"pos:\t0\nmnt_id:\t77\n")
        if path == "/proc/self/mountinfo":
            return io.BytesIO(f"77 1 {address} / / rw - ext4 /dev/root rw\n".encode())
        if path == f"/sys/dev/block/{address}/diskseq":
            return io.BytesIO(b"11\n")
        if path == "/proc/diskstats":
            return io.BytesIO(f" {numbers} root 99 5 31 7 6 8 47 12 3 4 5\n".encode())
        raise AssertionError(path)

    monkeypatch.setattr("builtins.open", opened)
    monkeypatch.setattr(os, "fstatvfs", lambda fd: SimpleNamespace(
        f_frsize=512, f_bsize=4096, f_bfree=4, f_bavail=1))
    native = LinuxHostSource()
    mount = native.filesystem(str(tmp_path))
    assert mount.mount == 77 and mount.remote is False
    assert (mount.free_bytes, mount.available_bytes) == (2048, 512)
    assert mount.device == (dev, 11)
    ticks = native.device(mount.device)
    assert (ticks.read, ticks.write) == (31, 47)


@pytest.mark.filterwarnings("error")
def test_native_observers_share_cadence_even_after_restart(monkeypatch, tmp_path):
    import io
    import os
    import subprocess
    import sys

    import tensorquill.capture_host as host

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    now = [10 * SECOND]
    monkeypatch.setattr(host, "monotonic_ns", lambda: now[0])
    calls = []
    def opened(path, *args, **kwargs):
        if path == "/proc/stat":
            calls.append(now[0])
            return io.BytesIO(b"cpu 1 2 3 4 5 6 7 8\n")
        raise PermissionError

    monkeypatch.setattr("builtins.open", opened)
    a = host.HostMonitor()
    first = Output()
    try:
        a.subscribe(first)
        assert first.take("host_cpu").origin == "linux"
        assert first.take("process").reason == "denied"
    finally:
        a.close()
    b = host.HostMonitor()
    second = Output()
    try:
        b.subscribe(second)
        assert second.take("host_cpu").reason == "limit"
        assert calls == [10 * SECOND]
        subprocess.run([sys.executable, "-B", "-c", """
import sys, tempfile
from tensorquill import capture_host as host
sys.platform = "linux"
tempfile.tempdir = sys.argv[1]
host.monotonic_ns = lambda: 10_999_999_999
try:
    host.LinuxHostSource().host()
except BlockingIOError:
    pass
else:
    raise AssertionError
""", str(tmp_path)], check=True, timeout=15, env=os.environ.copy())
        now[0] += SECOND
        assert second.take("host_cpu", 1).reason == "baseline"
        assert calls == [10 * SECOND, 11 * SECOND]
    finally:
        b.close()


def test_setup_refusals_start_no_work_and_active_subscriptions_are_bounded(source):
    from tensorquill.capture_host import HostMonitor

    monitors = []
    for invalid, why in [(("/",) * 5, "limit"), ("path", "invalid"), ((object(),), "invalid")]:
        monitor = HostMonitor(invalid, source=source)
        monitors.append(monitor)
        assert monitor.subscribe(Output()).reason == why
    assert not hasattr(source, "thread")
    monitor = HostMonitor(source=source)
    outputs = [Output() for _ in range(8)]
    try:
        assert monitor.subscribe(None).reason == "invalid"
        subs = [monitor.subscribe(output) for output in outputs]
        assert all(sub.reason is None for sub in subs)
        assert monitor.subscribe(Output()).reason == "limit"
        subs[0].close()
        assert monitor.subscribe(Output()).reason is None
    finally:
        monitor.close()
        for old in monitors:
            old.close()


def test_failed_worker_start_does_not_escape_into_training(source, monkeypatch):
    from tensorquill.capture_host import HostMonitor

    def denied(self):
        raise RuntimeError("private")

    monkeypatch.setattr(threading.Thread, "start", denied)
    monitor = HostMonitor(source=source)
    assert monitor.subscribe(Output()).reason == "unavailable"
    monitor.close()
    assert not hasattr(source, "thread")


def test_inherited_monitor_refuses_to_use_parent_samples_or_locks(source, monkeypatch):
    import os

    from tensorquill.capture_host import HostMonitor

    monitor = HostMonitor(source=source)
    output = Output()
    try:
        sub = monitor.subscribe(output)
        output.take("host_cpu")
        current = os.getpid()
        with monkeypatch.context() as child:
            child.setattr(os, "getpid", lambda: current + 1)
            assert monitor.subscribe(Output()).reason == "unavailable"
            sub.close()
            monitor.close()
        source.now += SECOND
        assert output.take("host_cpu", 1).observed_ns == SECOND
    finally:
        monitor.close()


def test_disabled_monitor_never_touches_source_methods():
    from tensorquill.capture_host import HostMonitor
    from tensorquill.disabled import DisabledSession
    from tensorquill.tracker import RunInfo

    class Untouched:
        @property
        def host(self):
            raise AssertionError("unexpected host access")

        @property
        def process(self):
            raise AssertionError("unexpected process access")

    disabled = DisabledSession(run=RunInfo(None, "disabled", 0))
    monitor = HostMonitor(source=Untouched())
    subscription = monitor.subscribe(getattr(disabled, "record_measurement", disabled.log))
    assert subscription.reason == "disabled"
    subscription.close()
    monitor.close()


def test_backpressure_preserves_the_latest_sample_and_counts_each_loss(source):
    from tensorquill.capture_host import HostMonitor

    monitor = HostMonitor(source=source)
    slow, fast = Output(), Output()
    release, blocked = threading.Event(), threading.Event()

    def stall(name, measurement):
        if not slow.entries:
            blocked.set()
            release.wait(4)
        slow(name, measurement)

    try:
        monitor.subscribe(stall)
        assert blocked.wait(2)
        monitor.subscribe(fast)
        for i in range(5):
            source.cpu = (i + 1, 2, 3, 4, 5, 6, 7, 8)
            source.now += SECOND
            assert fast.take("host_cpu", i).observed_ns == source.now
        release.set()
        last = slow.take("host_cpu", 1)
        assert last.observed_ns == 5 * SECOND and last.busy_fraction == 1
        assert last.dropped == 4
        assert fast.take("host_cpu", 4).dropped == 0
    finally:
        release.set()
        monitor.close()


def test_reader_requires_the_full_interval_and_bounded_loss_counts():
    from tensorquill.evidence_host import read_host

    for updates in ({"elapsed_ns": SECOND - 1}, {"dropped": False}, {"dropped": 0},
                    {"dropped": 2**63}):
        entry = sample(elapsed_ns=SECOND, busy_fraction=0)
        entry["value"].update(updates)
        assert read_host("host_cpu", entry).reason == "invalid"
    entry = sample(device_id=1, elapsed_ns=5 * SECOND - 1,
                   read_bytes_per_second=0, write_reason="reset")
    assert read_host("device_io", entry).reason == "invalid"


def test_overflow_and_malformed_input_preserve_independent_values(source):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor, ProcessTicks

    maximum = 2**63 - 1
    source.process = lambda: ProcessTicks(source.now, 512, 12, 12, maximum if source.now else 0,
                                         0, 32, 1)
    source.filesystem = lambda path: Filesystem(source.now, 20, False, "private", 12, (10, 11))
    source.device = lambda key: DeviceTicks(source.now, key, maximum if source.now else 0, 7)
    monitor = HostMonitor(("/a", "/b"), source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        output.take("device_io")
        output.take("process")
        mount = output.take("filesystem")
        assert mount.free_reason == "invalid" and mount.available_bytes == 12
        assert "private" not in str(output.entries)
        assert mount.mount_id == output.take("filesystem", 1).mount_id
        output.take("host_cpu")
        source.now = 5 * SECOND
        io = output.take("device_io", 1)
        assert io.read_reason == "invalid" and io.write_bytes_per_second == 0
        process = output.take("process", 1)
        assert process.cpu_reason == "invalid" and process.rss_bytes == 32 * 1024
    finally:
        monitor.close()


@pytest.mark.filterwarnings("error")
def test_a_new_subscriber_gets_a_gap_after_a_source_failed_closed(source):
    from tensorquill.capture_host import HostMonitor

    denied = True
    calls = []
    def host():
        calls.append(source.now)
        if denied:
            raise PermissionError
        return Source.host(source)
    source.host = host
    monitor = HostMonitor(source=source)
    old, new, resumed = Output(), Output(), Output()
    try:
        monitor.subscribe(old)
        for i in range(3):
            source.now = i * SECOND
            assert old.take("host_cpu", i).reason == "denied"
        monitor.subscribe(new)
        assert new.take("host_cpu").reason == "denied"
        assert len(calls) == 3
        monitor.close()
        denied = False
        source.now += SECOND
        monitor.subscribe(resumed)
        assert resumed.take("host_cpu").reason == "baseline"
    finally:
        monitor.close()


def test_no_interval_crosses_a_subscriber_start_or_a_generation(source):
    from tensorquill.capture_host import HostMonitor

    first, second = Output(), Output()
    monitor = HostMonitor(source=source)
    try:
        monitor.subscribe(first)
        first.take("host_cpu")
        source.now = SECOND // 2
        monitor.subscribe(second)
        source.cpu = (2, 2, 3, 4, 5, 6, 7, 8)
        source.now = SECOND
        assert first.take("host_cpu", 1).busy_fraction == 1
        assert second.take("host_cpu").reason == "baseline"
        source.cpu = (3, 2, 3, 4, 5, 6, 7, 8)
        source.now = 2 * SECOND
        assert second.take("host_cpu", 1).busy_fraction == 1
    finally:
        monitor.close()


def test_native_unknown_mount_and_disk_generation_keep_accessible_space(monkeypatch, tmp_path):
    import io
    import os
    import sys
    import tempfile

    from tensorquill.capture_host import LinuxHostSource

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    dev = tmp_path.stat().st_dev
    address = f"{os.major(dev)}:{os.minor(dev)}"
    mount = 77
    monkeypatch.setattr("tensorquill.capture_host.monotonic_ns", lambda: mount * 5 * SECOND)
    kind = "ext4"
    def opened(path, *args, **kwargs):
        if path.startswith("/proc/self/fdinfo/"):
            return io.BytesIO(f"mnt_id: {mount}\n".encode())
        if path == "/proc/self/mountinfo":
            return io.BytesIO(f"{mount} 1 {address} / / rw - {kind} secret rw\n".encode())
        if path.endswith("/diskseq") or path.endswith("/partition"):
            raise FileNotFoundError
        raise AssertionError(path)

    monkeypatch.setattr("builtins.open", opened)
    native = LinuxHostSource()
    for kind, expected in (("ext4", False), ("nfs4", True), ("overlay", None)):
        mount += 1
        reading = native.filesystem(str(tmp_path))
        assert reading.remote is expected and reading.device is None
        assert reading.free_bytes >= reading.available_bytes >= 0


@pytest.mark.filterwarnings("error")
def test_a_failure_in_another_subscriber_never_stops_training_or_sampling(source, caplog):
    from tensorquill.capture_host import HostMonitor

    output = Output()
    monitor = HostMonitor(source=source)
    calls = []
    def broken(name, measurement):
        calls.append(name)
        measurement["value"]["secret"] = True
        raise RuntimeError("private")

    try:
        monitor.subscribe(broken)
        wait_for(lambda: len(caplog.records) > 0)
        monitor.subscribe(output)
        for i in range(2):
            source.now += SECOND
            assert output.take("host_cpu", i).name == "host_cpu"
            wait_for(lambda: len(calls) == i + 2)
        assert len(caplog.records) == 1 and "private" not in caplog.text
    finally:
        monitor.close()


@pytest.mark.filterwarnings("error")
def test_missing_tick_frequency_preserves_native_resident_memory(monkeypatch, tmp_path):
    import io
    import os
    import sys
    import tempfile

    from tensorquill.capture_host import HostMonitor

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def opened(path, *args, **kwargs):
        if path == "/proc/self/status":
            return io.BytesIO(b"VmRSS: 19 kB\n")
        if path == "/proc/self/stat":
            return io.BytesIO(b"1 (command) S " + b"0 " * 16 + b"1000 0 4\n")
        raise PermissionError

    def missing(key):
        raise ValueError("private")

    monkeypatch.setattr("builtins.open", opened)
    monkeypatch.setattr(os, "sysconf", missing)
    monitor = HostMonitor()
    output = Output()
    try:
        monitor.subscribe(output)
        process = output.take("process")
        assert process.cpu_reason == "unavailable"
        assert process.rss_bytes == 19456
    finally:
        monitor.close()


def test_stale_values_waiting_for_a_callback_do_not_reach_a_later_step(source):
    from tensorquill.capture_host import HostMonitor

    blocked, release, in_flight = threading.Event(), threading.Event(), threading.Event()
    output = Output()

    def slow(name, measurement):
        if not blocked.is_set():
            blocked.set()
            release.wait(4)
        output(name, measurement)

    def host():
        if source.now >= 2 * SECOND:
            in_flight.set()
            finish.wait(4)
        return Source.host(source)

    source.host = host
    finish = threading.Event()
    observer = Output()
    monitor = HostMonitor(source=source)
    try:
        monitor.subscribe(slow)
        assert blocked.wait(2)
        monitor.subscribe(observer)
        source.now = SECOND
        observer.take("host_cpu")
        source.now = 4 * SECOND
        assert in_flight.wait(2)
        with pytest.warns(RuntimeWarning):
            release.set()
            assert output.take("host_cpu", 1).reason == "late"
    finally:
        monitor.close()
        finish.set()
        release.set()


def test_a_malformed_supplier_stays_off_the_shutdown_path(source):
    from tensorquill.capture_host import HostMonitor, ProcessTicks

    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    class Foreign:
        def __del__(self):
            entered.set()
            release.wait(4)
    source.process = lambda: ProcessTicks(source.now, 32, 11, 11, 8, 7, Foreign(), hz=100)

    monitor = HostMonitor(source=source)
    try:
        monitor.subscribe(Output())
        assert entered.wait(2)
        def shutdown():
            monitor.close()
            closed.set()
        thread = threading.Thread(target=shutdown)
        thread.start()
        assert closed.wait(1)
    finally:
        release.set()
        monitor.close()


def test_even_a_failed_directory_open_is_throttled(monkeypatch, tmp_path):
    import sys
    import tempfile

    from tensorquill.capture_host import LinuxHostSource

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    source = LinuxHostSource()
    directory = tmp_path / "gone"
    with pytest.raises(FileNotFoundError):
        source.filesystem(str(directory))
    with pytest.raises(BlockingIOError):
        source.filesystem(str(directory))


def test_callback_disposal_cannot_hold_close(source):
    from tensorquill.capture_host import HostMonitor

    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    class Callback:
        def __call__(self, name, measurement):
            return None

        def __del__(self):
            entered.set()
            release.wait(4)

    reading = threading.Event()
    def wait_for_close():
        reading.set()
        release.wait(4)
        return Source.host(source)

    source.host = wait_for_close
    monitor = HostMonitor(source=source)
    sub = monitor.subscribe(Callback())
    try:
        assert reading.wait(2)
        def shutdown():
            sub.close()
            closed.set()
        thread = threading.Thread(target=shutdown)
        thread.start()
        assert entered.wait(2)
        assert closed.wait(1)
    finally:
        release.set()
        monitor.close()


@pytest.mark.filterwarnings("error")
def test_restarting_during_a_permanent_stall_reports_the_new_gap(source):
    from tensorquill.capture_host import HostMonitor

    entered, release = threading.Event(), threading.Event()
    calls = []
    def blocked():
        calls.append(source.now)
        entered.set()
        release.wait(5)
        return Source.host(source)

    source.host = blocked
    monitor = HostMonitor(source=source)
    first, second = Output(), Output()
    try:
        monitor.subscribe(first)
        assert entered.wait(2)
        source.now = 3 * SECOND
        assert first.take("host_cpu").reason == "stalled"
        monitor.close()
        monitor.subscribe(second)
        source.now += 3 * SECOND
        assert second.take("host_cpu").reason == "stalled"
        assert calls == [0]
    finally:
        monitor.close()
        release.set()


@pytest.mark.parametrize("native", [True, False])
def test_duplicate_paths_never_start_a_second_poll_or_any_worker(source, native):
    from tensorquill.capture_host import HostMonitor

    calls = []
    source.filesystem = calls.append
    monitor = HostMonitor(("same", "same"), source=None if native else source)
    try:
        assert monitor.subscribe(Output()).reason == "invalid"
        assert not hasattr(source, "thread") and calls == []
    finally:
        monitor.close()


@pytest.mark.filterwarnings("error")
def test_callback_mutation_cleanup_never_holds_the_monitor_lock(source):
    from tensorquill.capture_host import HostMonitor

    inserted, entered, release, done = (threading.Event() for _ in range(4))
    monitor = HostMonitor(source=source)

    class Owned:
        def __del__(self):
            entered.set()
            release.wait(5)

    def callback(name, measurement):
        if not inserted.is_set():
            measurement["value"]["custom"] = Owned()
            inserted.set()
            raise ValueError

    def close():
        monitor.close()
        done.set()

    try:
        monitor.subscribe(callback)
        assert inserted.wait(2)
        source.now += SECOND
        assert entered.wait(2)
        thread = threading.Thread(target=close)
        thread.start()
        assert done.wait(1)
    finally:
        release.set()
        monitor.close()


def test_observer_aliases_are_local_to_independent_processes_and_forks():
    import subprocess
    import sys

    program = """
import os, random, threading
from time import monotonic_ns
from tensorquill.capture_host import HostMonitor, HostTicks

class Source:
    def host(self):
        return HostTicks(monotonic_ns(), (0,) * 8)

def run():
    random.seed(21)
    before = random.getstate()
    output = []
    done = threading.Event()
    def record(name, measurement):
        output.append(measurement["value"]["host_id"])
        done.set()
    monitor = HostMonitor(source=Source())
    monitor.subscribe(record)
    assert done.wait(2)
    monitor.close()
    assert before == random.getstate()
    print(output[0], flush=True)

child = os.fork()
run()
if child:
    assert os.waitpid(child, 0)[1] == 0
"""
    ids = [int(identity) for _ in range(2) for identity in subprocess.check_output(
        [sys.executable, "-B", "-c", program], timeout=15).splitlines()]
    assert len(set(ids)) == 4
    assert all(0 < identity < 2**53 for identity in ids)


def test_unavailable_observer_namespace_refuses_setup(source, monkeypatch):
    import secrets

    from tensorquill.capture_host import HostMonitor

    def denied(*args):
        raise OSError("private")

    monkeypatch.setattr(secrets, "randbelow", denied)
    monitor = HostMonitor(source=source)
    try:
        assert monitor.subscribe(Output()).reason == "unavailable"
        assert not hasattr(source, "thread")
    finally:
        monitor.close()


@pytest.mark.parametrize("kind,seconds", [("host", 1), ("device", 5)])
def test_short_completion_write_requires_a_fresh_full_cooldown(monkeypatch, tmp_path, kind, seconds):
    import io
    import os
    import sys
    import tempfile

    from tensorquill import capture_host as host

    now = 0
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(host, "monotonic_ns", lambda: now)
    device = os.makedev(8, 1)

    def opened(path, *args, **kwargs):
        if path == "/proc/stat":
            return io.BytesIO(b"cpu 1 2 3 4 5 6 7 8\n")
        if path == "/proc/diskstats":
            return io.BytesIO(b"8 1 disk 0 0 4 0 0 0 3 0 0 0 0\n")
        if path.endswith("/diskseq"):
            return io.BytesIO(b"22\n")
        raise AssertionError(path)

    monkeypatch.setattr("builtins.open", opened)
    write = os.pwrite
    def short(fd, data, offset):
        return write(fd, data[:7] if data == bytes(8) else data, offset)

    def poll():
        observer = host.LinuxHostSource()
        return observer.host() if kind == "host" else observer.device((device, 22))

    with monkeypatch.context() as broken, pytest.raises(OSError):
        broken.setattr(os, "pwrite", short)
        poll()
    with pytest.raises(BlockingIOError):
        poll()
    now = seconds * SECOND - 1
    with pytest.raises(BlockingIOError):
        poll()
    now += 1
    assert poll().observed_ns == now


@pytest.mark.parametrize("name", ["process", "filesystem", "device_io"])
@pytest.mark.filterwarnings("error")
def test_three_wholly_missing_readings_stop_only_the_affected_channel(source, caplog, name):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor, ProcessTicks

    calls = []
    def reading():
        calls.append(source.now)
        return 1 if len(calls) in (2, 6) else None

    if name == "process":
        source.process = lambda: ProcessTicks(source.now, 43, 2, 2, reading(), 1, None, 100)
    elif name == "filesystem":
        source.filesystem = lambda path: Filesystem(source.now, 1, False, reading(), None, None)
    else:
        source.filesystem = lambda path: Filesystem(source.now, 1, False, None, None, (10, 12))
        source.device = lambda key: DeviceTicks(source.now, key, reading(), None)

    monitor = HostMonitor(() if name == "process" else ("dir",), source=source)
    output, late, resumed = Output(), Output(), Output()
    try:
        monitor.subscribe(output)
        for i in range(5):
            source.now = 5 * SECOND * i
            row = output.take(name, i)
            output.take("host_cpu", i)
            if i == 1:
                if name == "filesystem":
                    assert row.free_bytes == 1
                else:
                    assert (row.cpu_reason or row.read_reason) == "baseline"
        source.now += 5 * SECOND
        output.take("host_cpu", 5)
        if name == "device_io":
            assert output.take("filesystem", 5).device_id is not None
        time.sleep(.08)
        assert len(calls) == 5
        assert len(caplog.records) == 1 and "unavailable" in caplog.text
        monitor.subscribe(late)
        assert late.take(name).reason == "unavailable"
        assert len(caplog.records) == 1
        monitor.close()
        source.now += 5 * SECOND
        monitor.subscribe(resumed)
        row = resumed.take(name)
        assert len(calls) == 6
        assert row.free_bytes == 1 or (row.cpu_reason or row.read_reason) == "baseline"
    finally:
        monitor.close()


def test_retired_device_losses_preserve_identity_and_bound_the_churn(source):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    slow, fast = Output(), Output()
    blocked, release, begin = threading.Event(), threading.Event(), threading.Event()
    def filesystem(path):
        begin.wait(5)
        lifetime = source.now // (10 * SECOND) + 1
        return Filesystem(source.now, lifetime, False, 50, 12, (30, lifetime))

    def stall(name, measurement):
        if not blocked.is_set():
            blocked.set()
            release.wait(5)
        slow(name, measurement)

    source.filesystem = filesystem
    source.device = lambda key: DeviceTicks(source.now, key, 9, 41)
    monitor = HostMonitor(("dir",), source=source)
    try:
        monitor.subscribe(stall)
        assert blocked.wait(2)
        monitor.subscribe(fast)
        begin.set()
        devices = []
        for i in range(13):
            source.now = i * 5 * SECOND
            current = fast.take("device_io", i)
            assert current.dropped == 0 and current.reason is None
            if i:
                fast.take("host_cpu", i - 1)
            if i % 2 == 0:
                devices.append(current.device_id)
            else:
                assert current.device_id == devices[-1] and current.read_bytes_per_second == 0
        release.set()
        wait_for(lambda: any(name == "device_io" for name, _ in slow.entries))
        values = [slow.take("device_io", i) for i in range(6)]
        active = [v for v in values if v.reason is None]
        retired = [v for v in values if v.reason == "replaced"]
        excess = [v for v in values if v.reason == "limit"]
        assert active == [current]
        assert sorted(v.device_id for v in retired) == devices[2:6]
        assert all(v.dropped == 2 for v in retired)
        assert len(excess) == 1 and excess[0].device_id is None and excess[0].dropped == 4
    finally:
        release.set()
        begin.set()
        monitor.close()


@pytest.mark.filterwarnings("error")
def test_remount_during_a_device_stall_reports_each_lifetime_without_reissuing(source):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    release, entered, returned = threading.Event(), threading.Event(), threading.Event()
    calls = []
    def device(key):
        calls.append(source.now)
        if len(calls) == 1:
            entered.set()
            release.wait(6)
            returned.set()
        return DeviceTicks(source.now, key, 8, 9)

    source.device = device
    source.filesystem = lambda path: Filesystem(
        source.now, 1 if source.now < 16 * SECOND else 2, False, 54, 12, (3, 1))
    monitor = HostMonitor(("a",), source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        output.take("host_cpu")
        assert entered.wait(2)
        first = output.take("filesystem")
        source.now = 11 * SECOND
        output.take("host_cpu", 1)
        output.take("filesystem", 1)
        stall = output.take("device_io")
        assert stall.reason == "stalled" and stall.device_id == first.device_id
        source.now = 16 * SECOND
        output.take("host_cpu", 2)
        second = output.take("filesystem", 2)
        assert second.device_id != first.device_id
        time.sleep(.15)
        assert sum(name == "device_io" for name, _ in output.entries) == 1
        source.now = 28 * SECOND
        output.take("host_cpu", 3)
        output.take("filesystem", 3)
        other = output.take("device_io", 1)
        assert other.reason == "stalled" and other.device_id == second.device_id
        assert other.observed_ns == 28 * SECOND
        assert calls == [0]
        release.set()
        assert returned.wait(2)
        time.sleep(.05)
        source.now += 5 * SECOND
        fresh = output.take("device_io", 2)
        assert fresh.device_id == second.device_id and fresh.read_reason == "baseline"
        assert calls == [0, 33 * SECOND]
    finally:
        release.set()
        monitor.close()


@pytest.mark.parametrize("first", ["a", "b"])
@pytest.mark.parametrize("continued", [False, True])
def test_shared_device_requires_a_verified_continuing_mount_in_either_order(source, first, continued):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    entered, release = threading.Event(), threading.Event()
    device_calls = []
    def filesystem(path):
        if source.now and path != first:
            entered.set()
            release.wait(3)
        mount = 1 if not source.now or continued and path == "b" else 2
        return Filesystem(source.now, mount, False, 91, 12, (19, 2))

    def device(key):
        device_calls.append(source.now)
        return DeviceTicks(source.now, key, 2 if source.now else 1, 0)

    source.filesystem, source.device = filesystem, device
    monitor = HostMonitor(("a", "b"), source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        output.take("host_cpu")
        old = output.take("device_io")
        assert output.take("filesystem", 1).device_id == old.device_id
        source.now = 5 * SECOND
        assert entered.wait(2)
        output.take("host_cpu", 1)
        time.sleep(.08)
        if first == "a" or not continued:
            assert device_calls == [0]
        release.set()
        new = output.take("device_io", 1)
        assert output.take("filesystem", 2).device_id == output.take("filesystem", 3).device_id == new.device_id
        if continued:
            assert new.device_id == old.device_id and new.read_bytes_per_second == 102.4
        else:
            assert new.device_id != old.device_id and new.read_reason == "baseline"
        assert device_calls == [0, 5 * SECOND]
    finally:
        release.set()
        monitor.close()


def test_an_unverified_remount_invalidates_the_inflight_delta_even_if_an_alias_stalls(source):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    changed, reading = threading.Event(), threading.Event()
    release_disk, release_alias = threading.Event(), threading.Event()
    calls = []
    def filesystem(path):
        if source.now >= 10 * SECOND:
            if path == "b":
                release_alias.wait(5)
            else:
                changed.set()
        return Filesystem(source.now, 2 if source.now >= 10 * SECOND else 1,
                          False, 10, 9, (1, 2))

    def device(key):
        calls.append(source.now)
        if len(calls) == 2:
            reading.set()
            release_disk.wait(5)
        return DeviceTicks(source.now, key, len(calls), 0)

    source.filesystem, source.device = filesystem, device
    monitor = HostMonitor(("a", "b"), source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        old = output.take("device_io")
        output.take("filesystem", 1)
        output.take("host_cpu")
        source.now = 5 * SECOND
        assert reading.wait(2)
        output.take("filesystem", 3)
        output.take("host_cpu", 1)
        source.now = 10 * SECOND
        assert changed.wait(2)
        output.take("host_cpu", 2)
        time.sleep(.08)
        release_disk.set()
        assert output.take("device_io", 1).reason == "replaced"
        source.now += SECOND
        current = output.take("filesystem", 4)
        assert current.free_bytes == 10 and current.device_id is not None
        assert current.device_id != old.device_id
        assert calls == [0, 5 * SECOND]
        source.now = 15 * SECOND
        assert output.take("device_io", 2).read_reason == "baseline"
    finally:
        release_disk.set()
        release_alias.set()
        monitor.close()


@pytest.mark.parametrize("first", ["a", "b"])
def test_swapping_two_mounts_between_devices_restarts_both_streams(source, first):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    waiting, release = threading.Event(), threading.Event()
    def filesystem(path):
        if source.now and path != first:
            waiting.set()
            release.wait(3)
        device = int(path == "a")
        if source.now:
            device = 1 - device
        return Filesystem(source.now, source.now + device, False, 10, 5, (device, 1))

    source.filesystem = filesystem
    source.device = lambda key: DeviceTicks(source.now, key, source.now // SECOND, 0)
    output = Output()
    monitor = HostMonitor(("a", "b"), source=source)
    try:
        monitor.subscribe(output)
        output.take("host_cpu")
        initial = {output.take("device_io", i).device_id for i in range(2)}
        assert len(initial) == 2
        source.now = 5 * SECOND
        assert waiting.wait(2)
        output.take("host_cpu", 1)
        time.sleep(.08)
        release.set()
        current = [output.take("device_io", i) for i in (2, 3)]
        assert all(x.read_reason == "baseline" for x in current)
        remapped = {x.device_id for x in current}
        assert len(remapped) == 2 and initial.isdisjoint(remapped)
        assert remapped == {output.take("filesystem", i).device_id for i in (2, 3)}
    finally:
        release.set()
        monitor.close()


@pytest.mark.parametrize("first", ["a", "b"])
@pytest.mark.parametrize("remount", [False, True])
def test_staggered_aliases_use_the_mount_that_supported_the_previous_read(source, first, remount):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    release, entered = threading.Event(), threading.Event()
    offset = SECOND // 5 if remount else 5 * SECOND // 2
    calls = []

    def filesystem(path):
        if path != first and not release.is_set():
            entered.set()
            release.wait(5)
        lifetime = 2 if remount and source.now > 5 * SECOND else 1
        return Filesystem(source.now, lifetime, False, 22, 11, (7, 2))

    def device(key):
        calls.append(source.now)
        return DeviceTicks(source.now, key, source.now // SECOND, 0)

    source.filesystem, source.device = filesystem, device
    monitor = HostMonitor(("a", "b"), source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        assert entered.wait(2)
        device_id = None
        for interval in range(4):
            source.now = 5 * SECOND * interval
            first_mount = output.take("filesystem", 2 * interval)
            assert first_mount.observed_ns == source.now
            observation = output.take("device_io", interval)
            assert observation.device_id == first_mount.device_id
            if interval == 0 or remount and interval == 2:
                assert observation.read_reason == "baseline"
                if interval:
                    assert observation.device_id != device_id
                device_id = observation.device_id
            else:
                assert observation.device_id == device_id
                assert observation.read_bytes_per_second == 512
            source.now += offset
            release.set()
            alias = output.take("filesystem", 2 * interval + 1)
            assert alias.observed_ns == source.now and alias.device_id == device_id
        assert calls == [0, 5 * SECOND, 10 * SECOND, 15 * SECOND]
    finally:
        release.set()
        monitor.close()


@pytest.mark.parametrize("arrival", ["before", "after"])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_an_alias_only_supports_a_read_at_or_after_its_own_observation(source, arrival, delta):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    waiting, release = threading.Event(), threading.Event()
    def filesystem(path):
        if not source.now:
            return Filesystem(0, 1, False, 10, 7, (8, 9))
        if source.now == 7 * SECOND and path == "b":
            if arrival == "after":
                waiting.set()
                release.wait(4)
            return Filesystem(6 * SECOND + delta, 2, False, 10, 7, (8, 9))
        lifetime = 1 if source.now == 7 * SECOND else (3 if path == "a" else 2)
        return Filesystem(source.now if lifetime != 1 else 5 * SECOND, lifetime, False, 10, 7, (8, 9))

    def device(key):
        if source.now == 7 * SECOND:
            if arrival == "before":
                waiting.set()
                release.wait(4)
            return DeviceTicks(6 * SECOND, key, 6, 0)
        return DeviceTicks(source.now, key, source.now // SECOND, 0)

    source.filesystem, source.device = filesystem, device
    output = Output()
    monitor = HostMonitor(("a", "b"), source=source)
    try:
        monitor.subscribe(output)
        output.take("host_cpu")
        output.take("filesystem", 1)
        old = output.take("device_io")
        source.now = 7 * SECOND
        assert waiting.wait(2)
        output.take("host_cpu", 1)
        if arrival == "before":
            output.take("filesystem", 3)
        else:
            output.take("device_io", 1)
        release.set()
        output.take("filesystem", 3)
        assert output.take("device_io", 1).read_bytes_per_second == 512
        source.now = 12 * SECOND
        current = output.take("device_io", 2)
        if delta <= 0:
            assert current.device_id == old.device_id and current.read_bytes_per_second == 512
        else:
            assert current.device_id != old.device_id and current.read_reason == "baseline"
    finally:
        release.set()
        monitor.close()


@pytest.mark.filterwarnings("error")
def test_terminal_device_failure_survives_denial_and_churn_until_last_close(source, caplog):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    calls = []
    generation = 1
    def filesystem(path):
        if generation is None:
            raise PermissionError
        return Filesystem(source.now, 9, False, 20, 14, (3, generation))

    def device(key):
        calls.append(key)
        if key == (3, 1):
            raise PermissionError
        return DeviceTicks(source.now, key, 1, 3)

    source.filesystem, source.device = filesystem, device
    output, late, resumed = Output(), Output(), Output()
    monitor = HostMonitor(("a",), source=source)
    try:
        first = monitor.subscribe(output)
        for i in range(3):
            source.now = i * 5 * SECOND
            denied = output.take("device_io", i)
            assert denied.reason == "denied"
            output.take("host_cpu", i)
        generation = None
        source.now += 5 * SECOND
        assert output.take("filesystem", 3).reason == "denied"
        output.take("host_cpu", 3)
        other = monitor.subscribe(late)
        assert late.take("device_io").reason == "denied"
        generation = 1
        source.now += 5 * SECOND
        assert output.take("filesystem", 4).device_id == denied.device_id
        assert output.take("device_io", 3).reason == "denied"
        output.take("host_cpu", 4)
        first.close()
        for generation in range(2, 8):
            source.now += 5 * SECOND
            replacement = late.take("device_io", generation)
            assert replacement.device_id != denied.device_id
            assert replacement.read_reason == "baseline"
            late.take("host_cpu", generation - 1)
        generation = 1
        source.now += 5 * SECOND
        terminal = late.take("device_io", 8)
        assert terminal.device_id == denied.device_id and terminal.reason == "denied"
        assert calls.count((3, 1)) == 3
        assert len(caplog.records) == 2
        other.close()
        source.now += 5 * SECOND
        monitor.subscribe(resumed)
        assert resumed.take("device_io").reason == "denied"
        assert calls.count((3, 1)) == 4
    finally:
        monitor.close()


@pytest.mark.filterwarnings("error")
def test_device_snapshot_before_mapping_confirmation_never_supplies_a_delta(source):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    source.filesystem = lambda path: Filesystem(source.now, 1, False, 20, 19, (4, 1))
    source.device = lambda key: DeviceTicks(
        source.now - 1 if source.now == 7 * SECOND else source.now, key, 2, 3)
    monitor = HostMonitor(("a",), source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        output.take("host_cpu")
        output.take("device_io")
        source.now = 7 * SECOND
        output.take("host_cpu", 1)
        assert output.take("device_io", 1).reason == "invalid"
        source.now += 5 * SECOND
        assert output.take("device_io", 2).read_reason == "baseline"
    finally:
        monitor.close()


def test_pending_remount_keeps_space_even_if_both_followup_reads_block(source):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    release = threading.Event()

    def filesystem(path):
        if source.now and (path == "a" or source.now >= 10 * SECOND):
            release.wait(5)
        return Filesystem(source.now, 1 if not source.now else 2, False, 20, 15, (1, 1))

    source.filesystem = filesystem
    source.device = lambda key: DeviceTicks(source.now, key, 3, 4)
    monitor = HostMonitor(("a", "b"), source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        output.take("host_cpu")
        output.take("filesystem", 1)
        output.take("device_io")
        source.now += 5 * SECOND
        output.take("host_cpu", 1)
        time.sleep(.08)
        source.now += 5 * SECOND
        held = output.take("filesystem", 2)
        assert held.mount_slot == 2 and held.free_bytes == 20 and held.available_bytes == 15
        assert held.observed_ns == 5 * SECOND and held.device_reason == "unavailable"
    finally:
        release.set()
        monitor.close()


@pytest.mark.filterwarnings("error")
def test_terminal_device_budget_refuses_excess_without_reopening_a_failed_key(source, caplog):
    from tensorquill.capture_host import Filesystem, HostMonitor

    calls = []
    generation = 0
    def denied(key):
        calls.append(key)
        raise PermissionError

    source.device = denied
    source.filesystem = lambda path: Filesystem(source.now, generation, False, 5, 2, (1, generation))
    monitor = HostMonitor(("a",), source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        for i in range(96):
            generation = i // 3
            source.now = 5 * SECOND * i
            output.take("host_cpu", i)
            assert output.take("device_io", i).reason == "denied"
        generation = 32
        source.now += 5 * SECOND
        output.take("host_cpu", 96)
        refused = output.take("filesystem", 96)
        assert refused.device_reason == "limit" and refused.free_bytes == 5
        generation = 0
        source.now += 5 * SECOND
        terminal = output.take("device_io", 96)
        assert terminal.device_id == output.take("device_io").device_id
        assert terminal.reason == "denied"
        assert len(calls) == 96 and len(caplog.records) == 1
    finally:
        monitor.close()


def test_delayed_disk_return_cannot_use_an_earlier_confirmation_for_the_next_rate(source):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    calls = []
    reading, waiting, release_disk, release_mount = (threading.Event() for _ in range(4))
    def filesystem(path):
        if source.now >= 15 * SECOND:
            waiting.set()
            release_mount.wait(5)
        return Filesystem(source.now, 1, False, 15, 4, (1, 8))

    def device(key):
        calls.append(source.now)
        if len(calls) == 2:
            reading.set()
            release_disk.wait(5)
        return DeviceTicks(source.now, key, 2, 4)

    source.filesystem, source.device = filesystem, device
    monitor = HostMonitor(("a",), source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        output.take("host_cpu")
        output.take("device_io")
        source.now = 5 * SECOND
        output.take("host_cpu", 1)
        assert reading.wait(2)
        source.now = 10 * SECOND
        output.take("host_cpu", 2)
        output.take("filesystem", 2)
        release_disk.set()
        assert output.take("device_io", 1).elapsed_ns == 10 * SECOND
        source.now = 15 * SECOND
        assert waiting.wait(2)
        time.sleep(.08)
        assert calls == [0, 5 * SECOND]
        release_mount.set()
        assert output.take("device_io", 2).elapsed_ns == 5 * SECOND
        assert calls == [0, 5 * SECOND, 15 * SECOND]
    finally:
        release_mount.set()
        release_disk.set()
        monitor.close()


@pytest.mark.parametrize("same_mount", [False, True])
def test_shared_mount_remains_support_through_the_second_path_alone(source, same_mount):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    gate = threading.Event()
    calls = []
    def filesystem(path):
        if path == "b":
            gate.wait(4)
            return Filesystem(source.now, 1 if same_mount else 2, False, 7, 4, (11, 1))
        return Filesystem(source.now, 3 if source.now else 1, False, 7, 4,
                          (12, 1) if source.now else (11, 1))

    def device(key):
        calls.append((key, source.now))
        return DeviceTicks(source.now, key, source.now * 2 // SECOND, 0)

    source.filesystem, source.device = filesystem, device
    output = Output()
    monitor = HostMonitor(("a", "b"), source=source)
    try:
        monitor.subscribe(output)
        output.take("host_cpu")
        original = output.take("device_io")
        source.now = 5 * SECOND // 2
        gate.set()
        output.take("host_cpu", 1)
        a, b = output.take("filesystem"), output.take("filesystem", 1)
        assert (a.mount_id == b.mount_id) is same_mount
        source.now = 5 * SECOND
        output.take("host_cpu", 2)
        assert output.take("device_io", 1).device_id != original.device_id
        assert calls == [((11, 1), 0), ((12, 1), 5 * SECOND)]
        source.now = 15 * SECOND // 2
        result = output.take("device_io", 2)
        assert calls[-1] == ((11, 1), source.now)
        if same_mount:
            assert result.device_id == original.device_id
            assert result.read_bytes_per_second == 1024 and result.write_bytes_per_second == 0
        else:
            assert result.device_id != original.device_id and result.read_reason == "baseline"
    finally:
        gate.set()
        monitor.close()


@pytest.mark.parametrize("arrival", ["before", "after"])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_delayed_device_cut_keeps_the_continuing_mount_and_observed_replacements(source, arrival, delta):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    held, alias, release_disk, release_alias = (threading.Event() for _ in range(4))
    cut = 10 * SECOND + 1
    calls = []

    def filesystem(path):
        stamp = source.now
        mount = 1
        if stamp == cut + 1:
            if path == "b":
                alias.set()
                if arrival == "after":
                    release_alias.wait(5)
                mount = 2
                stamp = cut + delta
            else:
                stamp = cut
        elif stamp > cut + 1:
            mount = 2 if path == "b" else 3
        return Filesystem(stamp, mount, False, 11, 7, (1, 1))

    def device(key):
        calls.append(source.now)
        if len(calls) == 2:
            held.set()
            release_disk.wait(5)
            return DeviceTicks(cut, key, 20, 0)
        return DeviceTicks(source.now, key, 30 if source.now else 0, 0)

    source.filesystem, source.device = filesystem, device
    output = Output()
    monitor = HostMonitor(("a", "b"), source=source)
    try:
        monitor.subscribe(output)
        first = output.take("device_io")
        output.take("host_cpu")
        output.take("filesystem", 1)
        source.now = 5 * SECOND
        assert held.wait(2)
        output.take("host_cpu", 1)
        output.take("filesystem", 3)
        source.now = cut + 1
        assert alias.wait(2)
        output.take("host_cpu", 2)
        output.take("filesystem", 4)
        time.sleep(.06)
        release_disk.set()
        current = output.take("device_io", 1)
        assert current.device_id == first.device_id and current.elapsed_ns == cut
        assert current.read_bytes_per_second == 20 * 512 * SECOND / cut
        release_alias.set()
        mounts = [output.take("filesystem", i) for i in (4, 5)]
        assert {row.mount_slot for row in mounts} == {1, 2}
        assert all(row.free_bytes == 11 and row.device_id == current.device_id for row in mounts)
        source.now += 5 * SECOND
        last = output.take("device_io", 2)
        assert calls == [0, 5 * SECOND, source.now]
        if delta <= 0:
            assert last.device_id == current.device_id
            assert last.read_bytes_per_second == 10 * 512 * SECOND / (source.now - cut)
        else:
            assert last.device_id != current.device_id and last.read_reason == "baseline"
    finally:
        release_alias.set()
        release_disk.set()
        monitor.close()


@pytest.mark.parametrize("first", ["a", "b"])
@pytest.mark.parametrize("mount, generation, shift", [
    (12, 1, -1), (12, 1, 0), (12, 1, 1), (12, 2, 0), (14, 1, 0),
])
def test_overlapping_path_handover_requires_the_same_lifetime_in_both_orders(
        source, first, mount, generation, shift):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    gates = {name: threading.Event() for name in "ab"}
    waiting = {name: threading.Event() for name in "ab"}
    calls = []
    def filesystem(path):
        if path == "a" and not source.now:
            return Filesystem(0, 12, False, 11, 7, (5, 1))
        waiting[path].set()
        gates[path].wait(5)
        if path == "a":
            return Filesystem(source.now - 1, 13, False, 9, 4, (6, 1))
        return Filesystem(source.now - 1 + shift, mount, False, 7, 4, (5, generation))

    def device(key):
        calls.append((source.now, key))
        return DeviceTicks(source.now, key, source.now, 0)

    source.filesystem, source.device = filesystem, device
    output = Output()
    monitor = HostMonitor(("a", "b"), source=source)
    try:
        monitor.subscribe(output)
        initial = output.take("device_io")
        directory = output.take("filesystem")
        output.take("host_cpu")
        assert waiting["b"].wait(2)
        source.now = 5 * SECOND + 1
        assert waiting["a"].wait(2)
        output.take("host_cpu", 1)
        gates[first].set()
        assert output.take("filesystem", 1).mount_slot == (1 if first == "a" else 2)
        gates["b" if first == "a" else "a"].set()
        paths = {v.mount_slot: v for v in (output.take("filesystem", 1), output.take("filesystem", 2))}
        assert paths[2].free_bytes == 7 and paths[1].free_bytes == 9
        keep = mount == 12 and generation == 1
        assert (paths[2].mount_id == directory.mount_id) == keep
        assert (paths[2].device_id == initial.device_id) == keep
        assert paths[1].device_id != initial.device_id
        delayed = paths[2].device_id is None
        if delayed:
            assert not keep and paths[2].device_reason == "unavailable"
        count = 1 if delayed else 2
        reads = [output.take("device_io", i) for i in range(1, count + 1)]
        for row in reads:
            if row.device_id == initial.device_id:
                assert keep and row.read_bytes_per_second == 512 * SECOND
                assert row.elapsed_ns == source.now
            else:
                assert row.read_reason == "baseline"
        assert {row.device_id for row in reads} == {p.device_id for p in paths.values() if p.device_id}
        source.now += 5 * SECOND
        following = [output.take("device_io", i) for i in (count + 1, count + 2)]
        current = {v.mount_slot: v for v in (output.take("filesystem", 3), output.take("filesystem", 4))}
        assert len({v.device_id for v in following}) == 2
        assert {v.device_id for v in following} == {v.device_id for v in current.values()}
        assert (current[2].device_id == initial.device_id) == keep
        for row in following:
            if delayed and row.device_id == current[2].device_id:
                assert row.read_reason == "baseline"
            else:
                assert row.read_bytes_per_second == 512 * SECOND
        assert len(calls) == count + 3
    finally:
        for gate in gates.values():
            gate.set()
        monitor.close()


@pytest.mark.parametrize("claimed", ["active", "denied", "replaced"])
def test_held_alias_uses_only_the_still_active_claim_after_a_handover(source, claimed):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    gates = {name: threading.Event() for name in "bc"}
    entered = {name: threading.Event() for name in "bc"}
    calls = []

    def filesystem(path):
        if path == "a" and source.now:
            return Filesystem(source.now, 2, False, 9, 4, (2, 1))
        if path in gates:
            entered[path].set()
            gates[path].wait(5)
        if path == "b" and claimed != "active" and source.now == 10 * SECOND:
            if claimed == "denied":
                raise PermissionError
            return Filesystem(source.now, 3, False, 8, 4, (1, 2))
        return Filesystem(source.now, 1, False, 7, 4, (1, 1))

    def device(key):
        calls.append((key, source.now))
        return DeviceTicks(source.now, key, source.now // SECOND, 0)

    source.filesystem, source.device = filesystem, device
    output = Output()
    monitor = HostMonitor(("a", "b", "c"), source=source)
    try:
        monitor.subscribe(output)
        old = output.take("device_io")
        output.take("host_cpu")
        assert all(event.wait(2) for event in entered.values())
        source.now = 5 * SECOND
        assert output.take("device_io", 1).device_id != old.device_id
        gates["b"].set()
        current = output.take("device_io", 2)
        assert current.device_id == old.device_id and current.read_bytes_per_second == 512
        if claimed != "active":
            source.now = 10 * SECOND
            changes = [output.take("filesystem", i) for i in (3, 4)]
            event = next(row for row in changes if row.mount_slot == 2)
            if claimed == "denied":
                assert event.reason == "denied"
            else:
                assert event.device_id != old.device_id
            output.take("device_io", 3 if claimed == "denied" else 4)
        gates["c"].set()
        late = output.take("filesystem", 3 if claimed == "active" else 5)
        assert late.mount_slot == 3 and late.free_bytes == 7
        if claimed == "active":
            assert late.device_id == old.device_id
            source.now = 10 * SECOND
            output.take("filesystem", 6)
            assert output.take("device_io", 4).observed_ns == source.now
        else:
            assert late.device_id != old.device_id
            restart = output.take("device_io", 4 if claimed == "denied" else 5)
            assert restart.device_id == late.device_id and restart.read_reason == "baseline"
        assert [time_ns for key, time_ns in calls if key == (1, 1)] == [0, 5 * SECOND, 10 * SECOND]
    finally:
        for gate in gates.values():
            gate.set()
        monitor.close()


@pytest.mark.parametrize("dispatch_offset", [-1, 0, 1])
def test_a_held_result_must_already_be_outstanding_when_the_last_path_moves(source, dispatch_offset):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    gates = {name: threading.Event() for name in "ab"}
    entered = {name: threading.Event() for name in "ab"}
    cut = 6 * SECOND

    def filesystem(path):
        if path == "a" and not source.now:
            return Filesystem(0, 1, False, 7, 4, (1, 1))
        if path == "b" and source.now < cut - 1:
            entered[path].set()
            gates[path].wait(4)
            raise PermissionError
        if path == "a":
            entered[path].set()
            gates[path].wait(4)
            return Filesystem(cut, 2, False, 7, 4, (2, 1))
        entered[path].set()
        gates[path].wait(4)
        return Filesystem(source.now, 1, False, 7, 4, (1, 1))

    source.filesystem = filesystem
    source.device = lambda key: DeviceTicks(source.now, key, source.now, 0)
    output = Output()
    monitor = HostMonitor(("a", "b"), source=source)
    try:
        monitor.subscribe(output)
        old = output.take("device_io")
        output.take("host_cpu")
        assert entered["b"].wait(2)
        source.now = SECOND + dispatch_offset
        gates["b"].set()
        assert output.take("filesystem", 1).reason == "denied"
        entered["b"].clear()
        gates["b"].clear()
        source.now = 5 * SECOND
        assert entered["a"].wait(2)
        source.now = cut + dispatch_offset
        assert entered["b"].wait(2)
        source.now = cut + 2
        gates["a"].set()
        assert output.take("device_io", 1).device_id != old.device_id
        gates["b"].set()
        row = output.take("device_io", 2)
        assert output.take("filesystem", 3).device_id == row.device_id
        if dispatch_offset <= 0:
            assert row.device_id == old.device_id and row.read_bytes_per_second == 512 * SECOND
        else:
            assert row.device_id != old.device_id and row.read_reason == "baseline"
    finally:
        for gate in gates.values():
            gate.set()
        monitor.close()


def test_two_overlapping_handoffs_keep_four_independent_device_slots(source):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    gates = {name: threading.Event() for name in "abcd"}
    entered = {name: threading.Event() for name in "abcd"}
    calls = []

    def filesystem(path):
        index = "abcd".index(path)
        if index >= 2 or source.now:
            entered[path].set()
            gates[path].wait(5)
            index = (index + 2) % 4
        return Filesystem(source.now, index, False, 100 + index, 7, (index, 1))

    def device(key):
        calls.append((source.now, key))
        return DeviceTicks(source.now, key, source.now * (1 + key[0]), 0)

    source.filesystem, source.device = filesystem, device
    output = Output()
    monitor = HostMonitor(("a", "b", "c", "d"), source=source)
    try:
        monitor.subscribe(output)
        original = {output.take("filesystem", i).mount_slot: output.take("filesystem", i) for i in (0, 1)}
        output.take("device_io", 1)
        output.take("host_cpu")
        assert all(entered[name].wait(2) for name in "cd")
        source.now = 5 * SECOND
        assert all(entered[name].wait(2) for name in "ab")
        current = []
        for i, name in enumerate("abdc", 2):
            gates[name].set()
            row = output.take("filesystem", i)
            disk = output.take("device_io", i)
            assert row.device_id == disk.device_id and row.free_bytes is not None
            current.append(disk.device_id)
            if name in "ab":
                assert disk.read_reason == "baseline"
            else:
                prior = original[row.mount_slot - 2]
                assert row.mount_id == prior.mount_id and row.device_id == prior.device_id
                assert disk.read_bytes_per_second == (row.mount_slot - 2) * 512 * SECOND
        assert len(set(current)) == 4
        source.now += 5 * SECOND
        actual = [output.take("device_io", i) for i in range(6, 10)]
        assert {row.device_id for row in actual} == set(current)
        assert sorted(row.read_bytes_per_second for row in actual) == [i * 512 * SECOND for i in range(1, 5)]
        assert len(calls) == len(set(calls)) == 10
    finally:
        for gate in gates.values():
            gate.set()
        monitor.close()


@pytest.mark.parametrize("superseded", [False, True])
def test_a_different_stalled_mount_keeps_the_slot_but_cannot_confirm_a_handover(source, superseded):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    waiting = {name: threading.Event() for name in "bc"}
    gates = {name: threading.Event() for name in "bc"}
    ready = threading.Event()
    calls = []

    def filesystem(path):
        if path == "a":
            if source.now:
                return Filesystem(source.now, 2, False, 7, 4, (2, 1))
            return Filesystem(0, 1, False, 7, 4, (1, 1))
        if path == "b" or source.now:
            waiting[path].set()
            gates[path].wait(4)
        if path == "c" and source.now == 10 * SECOND:
            raise PermissionError
        return Filesystem(source.now, 1 if path == "b" else 3, False, 7, 4, (1, 1))

    def device(key):
        calls.append((source.now, key))
        ready.wait(5)
        return DeviceTicks(source.now, key, source.now // SECOND, 0)

    source.filesystem, source.device = filesystem, device
    output = Output()
    monitor = HostMonitor(("a", "b", "c"), source=source)
    try:
        monitor.subscribe(output)
        mounts = [output.take("filesystem", i) for i in range(2)]
        original = next(row for row in mounts if row.mount_slot == 1)
        assert waiting["b"].wait(2)
        ready.set()
        before = output.take("device_io")
        source.now = 5 * SECOND
        assert waiting["c"].wait(2)
        assert output.take("device_io", 1).device_id != before.device_id
        assert calls == [(0, (1, 1)), (source.now, (2, 1))]
        if superseded:
            gates["c"].set()
            assert output.take("device_io", 2).read_bytes_per_second == 512
            source.now = 10 * SECOND
            events = [output.take("filesystem", i) for i in (4, 5)]
            assert next(row for row in events if row.mount_slot == 3).reason == "denied"
            assert output.take("device_io", 3).device_id != before.device_id
            gates["b"].set()
            assert output.take("filesystem", 6).mount_id != original.mount_id
            resumed = output.take("device_io", 4)
            assert resumed.device_id != before.device_id and resumed.read_reason == "baseline"
            return
        gates["b"].set()
        new = output.take("filesystem", 3)
        assert new.device_id == before.device_id and new.mount_id == original.mount_id
        assert output.take("device_io", 2).read_bytes_per_second == 512
        gates["c"].set()
        assert output.take("filesystem", 4).device_id == before.device_id
        assert calls.count((source.now, (1, 1))) == 1
    finally:
        ready.set()
        for gate in gates.values():
            gate.set()
        monitor.close()


@pytest.mark.parametrize("partner", [
    "due", "current", "confirmed", "pending", "same", "failed", "recovered", "partial", "reading",
])
@pytest.mark.parametrize("delay", [2, SECOND // 5])
def test_a_device_cooldown_cannot_confirm_an_unresolved_mount(source, partner, delay):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    slots = "abc" if partner in {"confirmed", "pending"} else "ab"
    entered = {slot: threading.Event() for slot in slots}
    release = {slot: threading.Event() for slot in slots}
    reading, finish = threading.Event(), threading.Event()
    calls = []

    def filesystem(slot):
        if slot == "b" and partner == "recovered" and not source.now:
            raise PermissionError
        if slot == "b" or source.now:
            entered[slot].set()
            assert release[slot].wait(5)
        if slot == "a" and source.now:
            return Filesystem(source.now, 3, False, 9, 4, (2, 1))
        if slot == "b":
            available = None if partner == "partial" else 4
            return Filesystem(source.now, 1 if partner == "same" else 2, False, 7, available, (1, 1))
        return Filesystem(source.now, 1, False, 8, 5, (1, 1))

    def device(key):
        stamp = source.now
        calls.append((stamp, key))
        if not stamp:
            reading.set()
            assert finish.wait(5)
            if partner == "failed":
                raise PermissionError
        return DeviceTicks(stamp, key, stamp, 0)

    source.filesystem, source.device = filesystem, device
    output = Output()
    monitor = HostMonitor(tuple(slots), source=source)
    try:
        monitor.subscribe(output)
        assert reading.wait(2)
        if partner != "recovered":
            assert entered["b"].wait(2)
        count = len(slots) - 1 + (partner == "recovered")
        initial = [output.take("filesystem", i) for i in range(count)]
        old = next(row for row in initial if row.mount_slot == 1)
        if partner == "recovered":
            assert next(row for row in initial if row.mount_slot == 2).reason == "denied"
        source.now = delay
        if partner != "reading":
            finish.set()
            disk = output.take("device_io")
            assert disk.device_id == old.device_id
            if partner == "failed":
                assert disk.reason == "denied"
            else:
                assert disk.read_reason == "baseline" and disk.observed_ns == 0
        source.now = 5 * SECOND + (-1 if partner == "current" else 1)
        if partner != "current":
            assert all(event.wait(2) for event in entered.values())
        if partner == "confirmed":
            release["c"].set()
            assert output.take("filesystem", count).device_id == old.device_id
            count += 1
        release["b"].set()
        alias = output.take("filesystem", count)
        assert alias.mount_slot == 2 and alias.free_bytes == 7
        if partner == "partial":
            assert alias.available_reason == "unavailable"
        else:
            assert alias.available_bytes == 4
        assert (alias.mount_id == old.mount_id) == (partner == "same")
        if partner in {"same", "confirmed", "current"}:
            assert alias.device_id == old.device_id and alias.device_reason is None
        else:
            assert alias.device_id is None and alias.device_reason == "unavailable"
        assert calls == [(0, (1, 1))]
    finally:
        monitor.close()
        finish.set()
        for gate in release.values():
            gate.set()


@pytest.mark.parametrize("survives", [True, False])
def test_a_late_device_baseline_cannot_join_two_remounted_paths(source, survives):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    release_disk = threading.Event()
    calls = []

    def filesystem(path):
        mount = 1 if not source.now or survives and path == "a" else 2
        return Filesystem(source.now, mount, False, 11, 7, (4, 1))

    def device(key):
        calls.append(source.now)
        assert release_disk.wait(5)
        return DeviceTicks(source.now, key, source.now, 0)

    source.filesystem, source.device = filesystem, device
    output = Output()
    monitor = HostMonitor(("a", "b"), source=source)
    try:
        monitor.subscribe(output)
        output.take("filesystem", 1)
        wait_for(lambda: len(calls) == 1)
        source.now = 2
        release_disk.set()
        old = output.take("device_io")
        assert old.observed_ns == 2
        source.now = 5 * SECOND + 1
        paths = [output.take("filesystem", i) for i in (2, 3)]
        assert {row.mount_slot for row in paths} == {1, 2}
        assert all(row.available_bytes == 7 for row in paths)
        assert paths[0].device_id == paths[1].device_id
        assert (paths[0].device_id == old.device_id) == survives
        assert calls == [0]
        source.now += 1
        next_read = output.take("device_io", 1)
        assert next_read.device_id == paths[0].device_id and calls == [0, source.now]
        if survives:
            assert next_read.read_bytes_per_second == 512 * SECOND
        else:
            assert next_read.read_reason == "baseline"
    finally:
        monitor.close()
        release_disk.set()


@pytest.mark.parametrize("initial", ["remote", "unknown"])
def test_space_without_a_previous_device_does_not_confirm_a_stalled_competitor(source, initial):
    from tensorquill.capture_host import DeviceTicks, Filesystem, HostMonitor

    held, survey, again, release, resume = (threading.Event() for _ in range(5))
    calls = []

    def filesystem(path):
        if path == "a":
            if source.now:
                held.set()
                assert release.wait(5)
            return Filesystem(source.now, 1, False, 10, 5, (1, 1))
        if not source.now:
            return Filesystem(0, 2, initial == "remote", 9, 4, None)
        stamp = source.now
        if stamp == 5 * SECOND:
            survey.set()
        else:
            again.set()
            assert resume.wait(5)
        return Filesystem(stamp, 3, False, 8, 4, (1, 1))

    def device(key):
        calls.append(source.now)
        return DeviceTicks(source.now, key, source.now, 0)

    source.filesystem, source.device = filesystem, device
    monitor = HostMonitor(("a", "b"), source=source)
    output = Output()
    try:
        monitor.subscribe(output)
        paths = [output.take("filesystem", i) for i in (0, 1)]
        before = next(row for row in paths if row.mount_slot == 2)
        assert before.free_bytes == 9 and before.device_id is None
        assert before.device_reason == ("unsupported" if initial == "remote" else "unavailable")
        old = output.take("device_io")
        output.take("host_cpu")
        source.now = 5 * SECOND
        assert held.wait(2) and survey.wait(2)
        output.take("host_cpu", 1)
        time.sleep(.06)
        source.now += 5 * SECOND
        assert again.wait(2)
        unresolved = output.take("filesystem", 2)
        assert unresolved.observed_ns == 5 * SECOND and unresolved.mount_slot == 2
        assert unresolved.free_bytes == 8 and unresolved.mount_id != before.mount_id
        assert unresolved.device_id is None and unresolved.device_reason == "unavailable"
        assert calls == [0]
        resume.set()
        current = output.take("filesystem", 3)
        latest = output.take("device_io", 1)
        assert current.device_id == latest.device_id != old.device_id
        assert latest.read_reason == "baseline" and calls == [0, source.now]
    finally:
        monitor.close()
        release.set()
        resume.set()
