"""Typed host observations. Host and device counters describe shared resources."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HostSample:
    """One sample scoped to its parent rank and attempt. An omitted value has a reason."""

    name: str | None = None
    reason: str | None = None
    origin: str | None = None
    host_id: int | None = None
    observed_ns: int | None = None
    elapsed_ns: int | None = None
    device_id: int | None = None
    read_bytes_per_second: float | None = None
    write_bytes_per_second: float | None = None
    process_id: int | None = None
    mount_id: int | None = None
    mount_slot: int | None = None
    remote: bool | None = None
    rss_bytes: int | None = None
    cpu_percent: float | None = None
    free_bytes: int | None = None
    available_bytes: int | None = None
    cpu_reason: str | None = None
    rss_reason: str | None = None
    free_reason: str | None = None
    available_reason: str | None = None
    device_reason: str | None = None
    read_reason: str | None = None
    write_reason: str | None = None
    busy_fraction: float | None = None
    dropped: int = 0


_REASONS = {"baseline", "reset", "replaced", "unavailable", "unsupported",
            "denied", "invalid", "late", "stalled", "limit"}


def _count(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _valid(name, value):
    if type(value) is not dict or len(value) > 16:
        return False
    for key, item in value.items():
        if type(key) is not str:
            return False
        if key.endswith("reason"):
            if type(item) is not str or item not in _REASONS:
                return False
        elif key == "origin":
            if type(item) is not str or item not in ("linux", "supplied"):
                return False
        elif key == "remote":
            if type(item) is not bool:
                return False
        elif key in ("busy_fraction", "cpu_percent", "read_bytes_per_second", "write_bytes_per_second"):
            if type(item) not in (float, int) or not 0 <= item < 2**63:
                return False
        elif not _count(item) or (key.endswith("_id") and not item):
            return False
    common = {"host_id", "observed_ns", "origin"}
    if not common <= value.keys():
        return False
    fields = value.keys() - common
    if "dropped" in fields:
        if not value["dropped"]:
            return False
        fields.remove("dropped")
    if name == "filesystem":
        if not 1 <= value.get("mount_slot", 0) <= 4:
            return False
        fields.remove("mount_slot")
        if "remote" in fields:
            fields.remove("remote")
        if "device_id" in fields and value.get("remote") is not False:
            return False
        if value.get("available_bytes", 0) > value.get("free_bytes", 2**63):
            return False
        return fields == {"reason"} or (
            len(fields) == 4 and "mount_id" in fields
            and bool(fields & {"free_bytes", "free_reason"})
            and bool(fields & {"available_bytes", "available_reason"})
            and bool(fields & {"device_id", "device_reason"}))
    if fields == {"reason"} or (name == "device_io" and fields == {"device_id", "reason"}):
        return True
    if "elapsed_ns" in fields:
        minimum = 5_000_000_000 if name == "device_io" else 1_000_000_000
        if not minimum <= value["elapsed_ns"] <= value["observed_ns"]:
            return False
        fields.remove("elapsed_ns")
    if name == "host_cpu":
        return fields == {"busy_fraction"} and value["busy_fraction"] <= 1 and "elapsed_ns" in value
    if name == "process":
        return (len(fields) == 3 and "process_id" in fields
                and bool(fields & {"cpu_percent", "cpu_reason"})
                and bool(fields & {"rss_bytes", "rss_reason"})
                and ("elapsed_ns" in value) == ("cpu_percent" in fields))
    return ("device_id" in fields and len(fields) == 3
            and bool(fields & {"read_bytes_per_second", "read_reason"})
            and bool(fields & {"write_bytes_per_second", "write_reason"})
            and ("elapsed_ns" in value) == bool(fields & {"read_bytes_per_second", "write_bytes_per_second"}))


def read_host(name: str, measurement: object) -> HostSample:
    """Read a sample from a recording entry or directly from the producer callback."""
    if measurement is None:
        return HostSample(reason="absent")
    if (type(name) is str and name in ("host_cpu", "device_io", "process", "filesystem")
            and type(measurement) is dict and len(measurement) <= 5
            and all(type(k) is str for k in measurement)
            and type(measurement.get("name", name)) is str and measurement.get("name", name) == name
            and type(measurement.get("version")) is int and measurement["version"] == 1
            and type(measurement.get("source")) is str and measurement["source"] == "host"
            and type(measurement.get("kind")) is str and measurement["kind"] == "sample"
            and measurement.keys() <= {"name", "kind", "source", "version", "value"}
            and _valid(name, measurement.get("value"))):
        return HostSample(name=name, **measurement["value"])
    return HostSample(reason="invalid")
