"""Common limits for an explicit local evaluation import."""

import hashlib
import json
import os
from pathlib import Path
import stat


def require(ok):
    if not ok:
        raise ValueError("invalid_evaluation")


def summary(data):
    from ..offline import _load, _MAX_BYTES

    try:
        if isinstance(data, Path):
            with open(data, "rb", opener=lambda path, flags: os.open(path, flags | os.O_NONBLOCK)) as stream:
                info = os.fstat(stream.fileno())
                require(stat.S_ISREG(info.st_mode) and info.st_size <= _MAX_BYTES)
                data = stream.read(_MAX_BYTES + 1)
        return _load(data, watchdog=True)
    except (OSError, ValueError, TypeError, OverflowError):
        raise ValueError("invalid_evaluation") from None


def reference(value):
    if value is None:
        return None
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def obj(parent, name):
    value = parent.get(name)
    require(value is None or type(value) is dict)
    return value or {}


def count(value):
    require(value is None or type(value) is int and 0 <= value < 2**53)
    return value
