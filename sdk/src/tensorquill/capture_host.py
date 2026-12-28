"""Optional background host measurements, independent of training and devices."""

import hashlib
import os
import secrets
import stat
import sys
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from inspect import getattr_static
from itertools import count
from time import monotonic_ns
from types import MethodType

from . import evidence_host as _ev_host
from .disabled import DisabledSession
from .manifest import _say

_SECOND = 10**9
_ids = count(1)
_workers = {}


def _spawn(target, *args):
    """Bound detached workers, including blocked calls left by earlier monitors."""
    pid = os.getpid()
    if pid not in _workers:
        _workers.setdefault(pid, threading.BoundedSemaphore(32))
    pool = _workers[pid]
    if not pool.acquire(blocking=False):
        return "limit"

    def run():
        try:
            target(*args)
        finally:
            pool.release()

    try:
        threading.Thread(target=run, daemon=True).start()
    except Exception:
        pool.release()
        return "unavailable"
    return None


@dataclass(frozen=True, slots=True)
class HostTicks:
    """Cumulative user, nice, system, idle, wait, irq, softirq and steal ticks."""

    observed_ns: int
    ticks: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ProcessTicks:
    """Read start ticks on both sides of the resident-memory observation."""

    observed_ns: int
    pid: int
    start: int
    end_start: int
    user: int | None
    system: int | None
    rss_kib: int | None
    hz: int | None


@dataclass(frozen=True, slots=True)
class Filesystem:
    """A mount lifetime, remote status, space in bytes and optional backing device.

    A device key pairs an opaque number with its generation. Both stay local.
    """

    observed_ns: int
    mount: int
    remote: bool | None
    free_bytes: int | None
    available_bytes: int | None
    device: tuple[int, int] | None


@dataclass(frozen=True, slots=True)
class DeviceTicks:
    """Shared cumulative sectors in 512-byte units, independently optional."""

    observed_ns: int
    device: tuple[int, int]
    read: int | None
    write: int | None


@contextmanager
def _lease(kind, identity, seconds):
    """Nonblocking local coordination. Colliding buckets conservatively miss a poll.

    The private directory holds at most 4096 stamps per kind. An incomplete
    stamp costs a fresh cooldown even if its writer exited during the read.
    """
    if sys.platform != "linux":
        raise NotImplementedError
    import fcntl

    directory = os.path.join(tempfile.gettempdir(), f"tensorquill-host-{os.getuid()}")
    os.makedirs(directory, 0o700, exist_ok=True)
    info = os.lstat(directory)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError
    bucket = hashlib.sha256(str(identity).encode()).hexdigest()[:3]
    path = os.path.join(directory, kind + bucket)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise PermissionError
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            def stamp(value):
                if os.pwrite(fd, value.to_bytes(8, "big"), 0) != 8:
                    raise OSError
                os.ftruncate(fd, 8)

            now = monotonic_ns()
            saved = os.read(fd, 9)
            incomplete = 2**64 - 1
            if saved:
                previous = int.from_bytes(saved, "big")
                if len(saved) != 8 or previous == incomplete:
                    os.ftruncate(fd, 9)
                    stamp(now)
                    raise BlockingIOError
                if 0 <= now - previous < seconds * _SECOND:
                    raise BlockingIOError
            # The ninth byte must outlive a short or interrupted timestamp write.
            os.ftruncate(fd, 9)
            try:
                yield
            finally:
                stamp(monotonic_ns())
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _line(path, prefix=b""):
    """Bound procfs scans even on large hosts."""
    if sys.platform != "linux":
        raise NotImplementedError
    with open(path, "rb") as stream:
        for _ in range(4096):
            line = stream.readline(8192)
            if not line or len(line) == 8192:
                break
            if line.startswith(prefix):
                return line
    raise ValueError


def _proc_stat():
    raw = _line("/proc/self/stat")
    fields = raw.rsplit(b")", 1)[1].split()
    return int(fields[19]), int(fields[11]), int(fields[12])


def _address(device):
    return f"{os.major(device)}:{os.minor(device)}"


def _diskseq(dev):
    directory = f"/sys/dev/block/{_address(dev)}"
    try:
        return int(_line(directory + "/diskseq"))
    except FileNotFoundError:
        _line(directory + "/partition")
        return int(_line(directory + "/../diskseq"))


def _backing(mount, dev):
    remote = None
    try:
        mountinfo = _line("/proc/self/mountinfo", f"{mount} ".encode())
        kind = mountinfo.split(b" - ", 1)[1].split()[0]
        if kind in (b"nfs", b"nfs4", b"cifs", b"smb3", b"9p", b"ceph", b"fuse.sshfs"):
            return True, None
        if kind in (b"ext2", b"ext3", b"ext4", b"xfs", b"btrfs", b"f2fs", b"vfat", b"tmpfs"):
            remote = False
        if mountinfo.split()[2] == _address(dev).encode():
            return False, (dev, _diskseq(dev))
    except (OSError, ValueError, IndexError):
        pass
    return remote, None


def _mount_id(fd):
    return int(_line(f"/proc/self/fdinfo/{fd}", b"mnt_id:").split()[1])


class LinuxHostSource:
    """Read through HostMonitor, off the training thread.

    Linux CPU ticks exclude duplicated guest fields. Process RSS from VmRSS
    is approximate and includes shared mappings. Each disk needs a known
    mapping and generation. Older systems may supply only filesystem space.
    The local user and temporary directory define the coordination boundary.
    """

    def host(self) -> HostTicks:
        with _lease("host", 0, 1):
            row = _line("/proc/stat", b"cpu ").split()
            return HostTicks(monotonic_ns(), tuple(map(int, row[1:9])))

    def process(self) -> ProcessTicks:
        with _lease("process", os.getpid(), 1):
            return self._process()

    def _process(self):
        start, user, system = _proc_stat()
        observed = monotonic_ns()
        rss = None
        try:
            _, size, unit = _line("/proc/self/status", b"VmRSS:").split()
            if unit == b"kB":
                rss = int(size)
        except (OSError, ValueError):
            pass
        after, _, _ = _proc_stat()
        try:
            hz = os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError):
            hz = None
        return ProcessTicks(observed, os.getpid(), start, after, user, system, rss, hz)

    def filesystem(self, path: str) -> Filesystem:
        with _lease("path", path, 5):
            return self._directory(path)

    def _directory(self, path):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            mount = _mount_id(fd)
            with _lease("mount", mount, 5):
                return self._space(fd, mount, path)
        finally:
            os.close(fd)

    def _space(self, fd, mount, path):
        dev = os.fstat(fd).st_dev
        remote, key = _backing(mount, dev)
        free = available = None
        try:
            usage = os.fstatvfs(fd)
            free = usage.f_bfree * usage.f_frsize
            available = usage.f_bavail * usage.f_frsize
        except OSError:
            pass
        observed = monotonic_ns()
        check = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            if _mount_id(check) != mount or os.fstat(check).st_dev != dev:
                raise ValueError
        finally:
            os.close(check)
        return Filesystem(observed, mount, remote, free, available, key)

    def device(self, device: tuple[int, int]) -> DeviceTicks:
        with _lease("device", device[0], 5):
            return self._sectors(device)

    def _sectors(self, device):
        dev, sequence = device
        before = _diskseq(dev)
        with open("/proc/diskstats", "rb") as stream:
            for _ in range(4096):
                line = stream.readline(1024)
                if not line or len(line) == 1024:
                    break
                row = line.split()
                if row[:2] == _address(dev).replace(":", " ").encode().split():
                    observed = monotonic_ns()
                    after = _diskseq(dev)
                    key = (dev, before if before != sequence else after)
                    read = int(row[5]) if len(row) > 5 and row[5].isdigit() else None
                    write = int(row[9]) if len(row) > 9 and row[9].isdigit() else None
                    return DeviceTicks(observed, key, read, write)
        raise ValueError


def _bounded(name, sample):
    """Keep only primitive values in baselines, including for partially malformed samples."""
    expected = {"host_cpu": HostTicks, "process": ProcessTicks,
                "filesystem": Filesystem, "device_io": DeviceTicks}
    if type(sample) is not expected[name] or not _ev_host._count(sample.observed_ns):
        raise ValueError

    def number(n):
        return n if n is None or _ev_host._count(n) else -1

    if name == "process":
        return ProcessTicks(sample.observed_ns, number(sample.pid), number(sample.start),
                            number(sample.end_start), number(sample.user), number(sample.system),
                            number(sample.rss_kib), number(sample.hz))
    if name in ("filesystem", "device_io"):
        key = sample.device
        if key is not None and not (type(key) is tuple and len(key) == 2 and all(map(_ev_host._count, key))):
            key = ()
        if name == "filesystem":
            remote = sample.remote if type(sample.remote) is bool else None
            return Filesystem(sample.observed_ns, number(sample.mount), remote,
                              number(sample.free_bytes), number(sample.available_bytes), key)
        return DeviceTicks(sample.observed_ns, key, number(sample.read), number(sample.write))
    ticks = sample.ticks
    if type(ticks) is not tuple or len(ticks) != 8 or not all(map(_ev_host._count, ticks)):
        raise ValueError
    return HostTicks(sample.observed_ns, ticks)


def _device(sample, last, channel):
    value = {"device_id": channel.identity}
    if sample.device != channel.key:
        return {**value, "reason": "replaced"}
    for direction in ("read", "write"):
        current = _number(getattr(sample, direction))
        previous = getattr(last, direction, None)
        if isinstance(current, str):
            reason = current
        elif not _ev_host._count(previous):
            reason = "baseline"
        elif current < previous:
            reason = "reset"
        else:
            elapsed = sample.observed_ns - last.observed_ns
            rate = (current - previous) * 512 * _SECOND / elapsed
            if rate < 2**63:
                value["elapsed_ns"] = elapsed
                value[direction + "_bytes_per_second"] = rate
                continue
            reason = "invalid"
        value[direction + "_reason"] = reason
    return value


def _number(value, scale=1):
    if value is None:
        return "unavailable"
    if not _ev_host._count(value) or value * scale >= 2**63:
        return "invalid"
    return value * scale


def _process(sample, last, channel):
    if not all(map(_ev_host._count, (sample.pid, sample.start, sample.end_start))) or not sample.pid:
        raise ValueError
    if sample.start != sample.end_start:
        return {"reason": "replaced"}
    changed = last is None or (sample.pid, sample.start) != (last.pid, last.start)
    if changed:
        channel.identity = next(_ids)
    value = {"process_id": channel.identity}
    rss = _number(sample.rss_kib, 1024)
    value["rss_reason" if isinstance(rss, str) else "rss_bytes"] = rss
    counters = (_number(sample.user), _number(sample.system), _number(sample.hz))
    reason = next((x for x in counters if isinstance(x, str)), None)
    if reason or not sample.hz:
        value["cpu_reason"] = reason or "invalid"
    elif changed:
        value["cpu_reason"] = "baseline" if last is None else "replaced"
    elif (not _ev_host._count(last.user) or not _ev_host._count(last.system)
          or not _ev_host._count(last.hz) or last.hz != sample.hz):
        value["cpu_reason"] = "baseline"
    elif sample.user < last.user or sample.system < last.system:
        value["cpu_reason"] = "reset"
    else:
        elapsed = sample.observed_ns - last.observed_ns
        ticks = sample.user - last.user + sample.system - last.system
        percent = ticks * 100 * _SECOND / (elapsed * sample.hz)
        if percent < 2**63:
            value.update(elapsed_ns=elapsed, cpu_percent=percent)
        else:
            value["cpu_reason"] = "invalid"
    return value


def _host(sample, last, channel):
    ticks = sample.ticks
    if last is None:
        return {"reason": "baseline"}
    delta = [x - y for x, y in zip(ticks, last.ticks)]
    total = sum(delta)
    if min(delta) < 0 or not total:
        return {"reason": "reset"}
    return {"busy_fraction": (total - delta[3] - delta[4]) / total,
            "elapsed_ns": sample.observed_ns - last.observed_ns}


def _missing(fields):
    """Unusable snapshots count as failures even when the source did not raise."""
    for first, second in (("cpu_reason", "rss_reason"), ("read_reason", "write_reason"),
                          ("free_reason", "available_reason")):
        if first == "free_reason" and "device_id" in fields:
            continue
        if (fields.get(first) in ("unavailable", "invalid")
                and fields.get(second) in ("unavailable", "invalid")):
            return "invalid" if "invalid" in (fields[first], fields[second]) else "unavailable"
    return None


class HostSubscription:
    """Close before closing the recording session. Already admitted calls may finish."""

    def __init__(self, monitor, record):
        self.monitor = monitor
        self.reason = None
        self.record = record
        self.pending = {}
        self.retired = {}
        self.stalled = {}
        self.wake = threading.Event()
        self.joined = monotonic_ns()

    def _offer(self, channel, observed, fields):
        if observed < self.joined:
            return
        value = self.monitor._value(observed, fields)
        if observed - value.get("elapsed_ns", 0) < self.joined:
            del value["elapsed_ns"]
            for rate, reason in (("busy_fraction", "reason"), ("cpu_percent", "cpu_reason"),
                                 ("read_bytes_per_second", "read_reason"),
                                 ("write_bytes_per_second", "write_reason")):
                if rate in value:
                    del value[rate]
                    value[reason] = "baseline"
        if channel in self.pending:
            dropped = self.pending[channel].get("dropped", 0)
            value["dropped"] = min(dropped + 1, 2**63 - 1)
        self.pending[channel] = value
        self.wake.set()

    def _retire(self, device):
        pending = self.pending.pop(device, None)
        if pending is None:
            return
        identity = pending["device_id"]
        self.retired[identity] = min(2**63 - 1, pending.get("dropped", 0) + 1)
        if len(self.retired) > 4 + (None in self.retired):
            oldest = next(key for key in self.retired if key is not None)
            excess = self.retired.pop(oldest) + self.retired.get(None, 0)
            self.retired[None] = min(2**63 - 1, excess)

    def close(self):
        if self.monitor._pid == os.getpid():
            with self.monitor._lock:
                self.monitor._remove(self)

    def _dispatch(self):
        while True:
            self.wake.wait(.1)
            with self.monitor._lock:
                if self not in self.monitor._subscriptions:
                    break
                self.monitor._stalls(self)
                now = monotonic_ns()
                if self.retired:
                    name = "device_io"
                    key = next(iter(self.retired))
                    fields = {"device_id": key, "reason": "replaced"} if key is not None else {"reason": "limit"}
                    value = self.monitor._value(now, {**fields, "dropped": self.retired.pop(key)})
                elif self.pending:
                    channel = next(iter(self.pending))
                    name = channel.name
                    value = self.pending.pop(channel)
                    if now - value["observed_ns"] > 2 * channel.period:
                        dropped = value.get("dropped", 0)
                        value = self.monitor._value(now, channel.omission("late"))
                        if dropped:
                            value["dropped"] = dropped
                else:
                    self.wake.clear()
                    continue
            cause = value.get("reason") or _missing(value)
            if cause in {"denied", "invalid", "unsupported", "unavailable", "stalled", "late"}:
                self.monitor._warn(name, cause)
            with self.monitor._lock:
                if self not in self.monitor._subscriptions:
                    break
            try:
                self.record(name, {"source": "host", "version": 1, "kind": "sample", "value": value})
            except Exception:
                self.monitor._warn(name, "callback")
            finally:
                del value
        self.record = None


class _Channel:
    def __init__(self, name, read, convert, period=_SECOND):
        self.name = name
        self.read = read
        self.convert = convert
        self.period = period
        self.due = 0
        self.last = None
        self.running = False
        self.key = None
        self.identity = None
        self.link = None
        self.started = None
        self.attached = 0
        self.waiting = None
        self.mounts = {}
        self.handoffs = None
        self.requested = None
        self.slot = None
        self.failures = 0

    def supports(self, mount):
        """A mount lifetime can support a sample through any of its paths."""
        return mount in self.mounts and (self.last is None or self.mounts[mount] <= self.last.observed_ns)

    def omission(self, reason):
        fields = {"reason": reason}
        if self.slot is not None:
            fields["mount_slot"] = self.slot
        if self.name == "device_io":
            fields["device_id"] = self.identity
        return fields

    def _run(self, monitor):
        while True:
            with monitor._lock:
                if (not monitor._subscriptions or self.failures >= 3
                        or self.name == "device_io" and self.identity is None):
                    self.running = False
                    return
                started = monotonic_ns()
                generation = monitor._generation
                token = self.identity
                due = started >= self.due and (self.name != "device_io" or self.ready)
                if due:
                    if self.waiting:
                        device, observed, fields = self.waiting
                        self.waiting = None
                        monitor._publish(self, observed, {**fields, "device_reason": "unavailable"})
                        monitor._resolve_mounts(renew=device)
                    request = self.requested
                    self.started = started
                    if self.slot:
                        self.handoffs = {}
                    self.ready = False
            if not due:
                monitor._wake.wait(.02)
                monitor._wake.clear()
                continue
            error = None
            try:
                sample = _bounded(self.name, self.read())
            except BlockingIOError:
                error = "limit"
            except PermissionError:
                error = "denied"
            except NotImplementedError:
                error = "unsupported"
            except (TypeError, ValueError):
                error = "invalid"
            except Exception:
                error = "unavailable"
            with monitor._lock:
                self.started = None
                now = monotonic_ns()
                self.due = now + self.period
                if (generation != monitor._generation
                        or self.name == "device_io" and token != self.identity):
                    continue
                if (self.name == "device_io" and any(c.waiting and c.waiting[0] is self for c in monitor._channels)
                        and not monitor._confirmed_mount(self, after=self.last)):
                    error = "replaced"
                if now - started > 2 * self.period:
                    error = "late"
                if error is None:
                    try:
                        observed = sample.observed_ns
                        if observed > now or request is not None and observed < request:
                            error = "invalid"
                        elif observed < now - 2 * self.period:
                            error = "late"
                        elif self.last is not None and observed - self.last.observed_ns < self.period:
                            error = "invalid"
                        elif request is not None and not any(
                                c.link is self and self.supports(c.identity) and c.last.observed_ns >= request
                                for c in monitor._channels):
                            error = "replaced"
                        else:
                            fields = self.convert(sample, self.last, self)
                    except (ValueError, TypeError, AttributeError):
                        error = "invalid"
                self.handoffs = None
                if error is not None:
                    monitor._detach(self)
                    self.last = None
                    fields = self.omission(error)
                    observed = monotonic_ns()
                else:
                    self.last = None if fields.get("reason") == "replaced" else sample
                self.failure = error or (None if self.waiting else _missing(fields))
                self.failures = self.failures + 1 if self.failure not in (None, "limit") else 0
                if self.waiting is None:
                    monitor._publish(self, observed, fields)
                if self.slot or self.name == "device_io":
                    monitor._resolve_mounts(renew=self if error == "replaced" else None)
                sample = None


class HostMonitor:
    """Subscribe a plain loop's record_measurement callback outside compiled code.

    One monitor represents one observer and supports eight subscribers and
    four directory paths. Default Linux readings cover host and own process.
    For another platform supply a source implementing host(), optionally
    process(), and for selected directories filesystem(path) and device(key).
    Return the corresponding frozen snapshots in local monotonic nanoseconds.
    These methods can run concurrently. Share a monitor for the same source.

    Poll once per second at most, once per five seconds for storage. Keep one
    pending value per subscriber and channel, reporting replacements in
    dropped. Withhold results older than two periods. Three consecutive
    full failures stop that channel until the last subscription closes.
    """

    def __init__(self, mounts=(), *, source=None):
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._refusal = None
        if type(mounts) not in (tuple, list):
            self._refusal = "invalid"
        elif len(mounts) > 4:
            self._refusal = "limit"
        elif any(type(p) is not str or not 0 < len(p) <= 4096 or "\x00" in p for p in mounts):
            self._refusal = "invalid"
        elif len(set(mounts)) != len(mounts):
            self._refusal = "invalid"
        if self._refusal is not None:
            mounts = ()
        self._wake = threading.Event()
        self._subscriptions = set()
        self._warned = set()
        self._generation = 0
        try:
            self._host_id = 1 + secrets.randbelow(2**53 - 1)
        except Exception:
            self._refusal = "unavailable"
        if source is None:
            source = LinuxHostSource()
        self._origin = "linux" if type(source) is LinuxHostSource else "supplied"
        self._source = source
        self._channels = [_Channel("host_cpu", lambda: source.host(), _host)]
        self._devices = {}
        if getattr_static(source, "process", None) is not None:
            self._channels.append(_Channel("process", lambda: source.process(), _process))

        for slot, path in enumerate(mounts, 1):
            channel = _Channel("filesystem", lambda p=path: source.filesystem(p),
                               self._filesystem, 5 * _SECOND)
            channel.slot = slot
            self._channels.append(channel)

    def _detach(self, channel):
        old = channel.link
        channel.link = None
        if old is None:
            return
        if not any(c.link is old and c.identity == channel.identity for c in self._channels):
            old.mounts.pop(channel.identity, None)
        if old.failures < 3 and not any(old.supports(mount) for mount in old.mounts):
            old.identity = old.last = None
            old.failures = 0
            old.requested = None
            old.ready = False
            for sub in self._subscriptions:
                sub._retire(old)
            self._wake.set()

    def _offer_mount(self, channel, sample):
        """Only reads already under way at reassignment can inherit measured support."""
        old = channel.link
        if (old is None or old.last is None or old.failures or old.started is not None
                or not old.supports(channel.identity) or sample.remote is not False or not sample.device
                or sample.device[0] == old.key[0] or sample.mount == channel.last.mount
                or any(c is not channel and c.link is old and c.identity == channel.identity
                       for c in self._channels)):
            return
        now = monotonic_ns()
        for peer in self._channels:
            if (peer is not channel and peer.handoffs is not None and peer.started <= sample.observed_ns
                    and now - peer.started <= 2 * peer.period):
                peer.handoffs[channel.last.mount, old.key] = (
                    channel.identity, old.mounts[channel.identity], old.identity, old.last, old.requested)

    def _adopt_mount(self, channel, sample, device, value):
        """Claim one withdrawn lifetime without rolling back a newer observation."""
        key = (sample.mount, device.key)
        prior = channel.handoffs.get(key)
        if prior is None:
            return
        mount, since, identity, previous, request = prior
        if (sample.observed_ns <= previous.observed_ns
                or device.identity is not None and (device.identity != identity or device.last is not previous)):
            return
        if device.identity is None:
            device.identity, device.last, device.requested = identity, previous, request
            device.attached = monotonic_ns()
        channel.identity = value["mount_id"] = mount
        device.mounts[mount] = since
        for peer in self._channels:
            if peer.handoffs:
                peer.handoffs.pop(key, None)

    def _filesystem(self, sample, last, channel):
        if not _ev_host._count(sample.mount):
            raise ValueError
        if (last is None or sample.mount != last.mount or sample.device != last.device
                or sample.remote != last.remote):
            self._offer_mount(channel, sample)
            self._detach(channel)
            alias = next((c for c in self._channels if c.slot and c.last is not None
                          and c.last.mount == sample.mount and c.last.device == sample.device
                          and c.last.remote == sample.remote), None)
            channel.identity = alias.identity if alias is not None else next(_ids)
        value = {"mount_id": channel.identity, "mount_slot": channel.slot}
        if type(sample.remote) is bool:
            value["remote"] = sample.remote
        free = _number(sample.free_bytes)
        available = _number(sample.available_bytes)
        if type(free) is int and type(available) is int and available > free:
            available = "invalid"
        value["free_reason" if isinstance(free, str) else "free_bytes"] = free
        value["available_reason" if isinstance(available, str) else "available_bytes"] = available
        key = sample.device
        if sample.remote is not False:
            value["device_reason"] = "unsupported"
        elif key is None:
            value["device_reason"] = "unavailable"
        elif not key:
            value["device_reason"] = "invalid"
        else:
            device = self._devices.get(key)
            if device is None:
                for retired, old in tuple(self._devices.items()):
                    if (old.identity is None and old.started is None and old.due <= monotonic_ns()
                            and not any(c.waiting and c.waiting[0] is old for c in self._channels)):
                        del self._devices[retired]
                if len(self._devices) >= 32 or sum(d.failures < 3 for d in self._devices.values()) >= 4:
                    return {**value, "device_reason": "limit"}
                device = _Channel("device_io", lambda: self._source.device(key), _device, 5 * _SECOND)
                device.key = key
                self._devices[key] = device
            self._adopt_mount(channel, sample, device, value)
            if device.failures >= 3:
                if not any(c.link is device for c in self._channels):
                    self._publish(device, sample.observed_ns, device.omission(device.failure))
                channel.link = device
                value["device_id"] = device.identity
            elif self._can_link_mount(channel, device):
                self._link_mount_device(channel, device, sample.observed_ns, value)
            elif last is None:
                value["device_reason"] = "unavailable"
            else:
                channel.waiting = (device, sample.observed_ns, value)
        return value

    def _link_mount_device(self, channel, device, observed, value):
        if device.identity is None:
            device.identity = next(_ids)
            device.attached = monotonic_ns()
        mount = channel.identity
        device.mounts[mount] = min(observed, device.mounts.get(mount, observed))
        channel.link = device
        value["device_id"] = device.identity
        if device.requested is None or (
                device.started is None and device.supports(mount)
                and (observed - device.requested >= device.period
                     or device.last is not None and monotonic_ns() >= device.due)
                and (device.last is None or observed > device.last.observed_ns)):
            for peer in self._channels:
                if peer.handoffs:
                    for key in tuple(peer.handoffs):
                        if key[1][0] == device.key[0]:
                            del peer.handoffs[key]
            device.requested = observed
            device.ready = True
            refused = self._start(device)
            if refused:
                del value["device_id"]
                value["device_reason"] = refused

    def _can_link_mount(self, channel, device):
        """A new mount can share an existing identity only through a current supporting path."""
        return device.identity is None or device.supports(channel.identity) or self._confirmed_mount(device)

    def _confirmed_mount(self, device, *, after=None):
        """A due or outstanding filesystem poll cannot confirm a previous mapping."""
        now = monotonic_ns()
        return any(c.link is device and device.supports(c.identity)
                   and c.started is None and c.due > now
                   and (after is None or c.last.observed_ns > after.observed_ns) for c in self._channels)

    def _resolve_mounts(self, renew=None):
        if renew is not None:
            for alias in self._channels:
                if alias.link is renew:
                    self._detach(alias)
        for channel in self._channels:
            if channel.waiting is None:
                continue
            device, observed, fields = channel.waiting
            if not self._can_link_mount(channel, device):
                continue
            self._link_mount_device(channel, device, observed, fields)
            channel.waiting = None
            self._publish(channel, observed, fields)

    def _start(self, channel):
        if not channel.running and channel.failures < 3:
            refused = _spawn(channel._run, self)
            channel.running = refused is None
            return refused
        return None

    def subscribe(self, record_measurement) -> HostSubscription:
        """Start background polling. Check the returned reason for setup refusal."""
        subscription = HostSubscription(self, record_measurement)
        refused = self._refusal
        if self._pid != os.getpid():
            refused = "unavailable"
        elif type(record_measurement) is MethodType and type(record_measurement.__self__) is DisabledSession:
            refused = "disabled"
        elif not callable(record_measurement):
            refused = "invalid"
        if refused is None:
            with self._lock:
                if len(self._subscriptions) >= 8:
                    refused = "limit"
                else:
                    for channel in self._channels:
                        refused = self._start(channel)
                        if refused:
                            break
                    if not refused:
                        refused = _spawn(subscription._dispatch)
                    if not refused:
                        self._subscriptions.add(subscription)
                        for channel in (*self._channels, *self._devices.values()):
                            if channel.failures >= 3:
                                subscription._offer(channel, monotonic_ns(), channel.omission(channel.failure))
        if refused:
            subscription.record = None
            subscription.reason = refused
        return subscription

    def _warn(self, name, cause):
        with self._lock:
            if (name, cause) in self._warned:
                return
            self._warned.add((name, cause))
        _say(f"TensorQuill host monitoring {name} unavailable ({cause})")

    def _stalls(self, sub):
        now = monotonic_ns()
        active = {}
        for channel in (*self._channels, *self._devices.values()):
            if (channel.started is not None and now - max(sub.joined, channel.started, channel.attached) > 2 * channel.period
                    and (channel.name != "device_io" or channel.identity is not None)):
                channel.handoffs = None
                active[channel] = channel.started, channel.identity
                if sub.stalled.get(channel) != active[channel]:
                    sub._offer(channel, now, channel.omission("stalled"))
        sub.stalled = active

    def _value(self, observed, fields):
        return {"host_id": self._host_id, "origin": self._origin, "observed_ns": observed, **fields}

    def _publish(self, channel, observed, fields):
        for sub in self._subscriptions:
            sub._offer(channel, observed, fields)

    def _remove(self, sub):
        if sub not in self._subscriptions:
            return
        self._subscriptions.remove(sub)
        sub.pending.clear()
        sub.retired.clear()
        sub.stalled.clear()
        sub.wake.set()
        if not self._subscriptions:
            self._generation += 1
            for device in self._devices.values():
                if device.failures >= 3:
                    device.failures = 0
                    device.identity = device.last = device.requested = None
                    device.ready = False
            for channel in self._channels:
                self._detach(channel)
                channel.waiting = None
                channel.handoffs = None
                channel.last = None
                channel.failures = 0
            self._wake.set()

    def close(self):
        """Stop all subscriptions without waiting for I/O."""
        if self._pid == os.getpid():
            with self._lock:
                for sub in tuple(self._subscriptions):
                    self._remove(sub)
