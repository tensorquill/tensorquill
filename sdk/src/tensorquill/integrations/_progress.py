"""Progress alongside a successful local checkpoint. Never follow names read from the companion."""

import json
import os
import stat
import tempfile
from pathlib import Path

from ..tracker import warn_safely

_NAME = "tensorquill-progress.json"
_LIMIT = 65536


def _identity(folder, required):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("not a local checkpoint directory")
    files = {}
    with os.scandir(folder) as entries:
        for i, entry in enumerate(entries):
            if i >= 1024 or entry.is_symlink():
                raise ValueError("unsupported checkpoint layout")
            if entry.name.startswith("tensorquill-") or entry.is_dir(follow_symlinks=False):
                continue
            info = entry.stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("non-regular checkpoint file")
            files[entry.name] = dict(size=info.st_size, mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns,
                                     dev=info.st_dev, ino=info.st_ino)
    if not all(name in files for name in required) or not any(
            name.endswith((".safetensors", ".bin")) and "model" in name for name in files):
        raise ValueError("incomplete training checkpoint")
    return files


def _read(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > _LIMIT:
        raise ValueError("unsupported progress file")
    with open(path, "rb", opener=lambda name, flags: os.open(
            name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))) as source:
        raw = source.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError("oversized progress file")
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {"state", "files"} or not isinstance(value["state"], dict):
        raise ValueError("invalid progress file")
    state, files = value["state"], value["files"]
    if (set(state) != {"version", "run_id", "next_step"} or type(state["version"]) is not int
            or state["version"] != 1 or type(state["run_id"]) is not str or not state["run_id"]
            or type(state["next_step"]) is not int or not 0 <= state["next_step"] < 2**63
            or not isinstance(files, dict) or not files):
        raise ValueError("invalid progress")
    for entry in files.values():
        if (not isinstance(entry, dict) or set(entry) != {"size", "mtime_ns", "ctime_ns", "dev", "ino"}
                or any(type(v) is not int for v in entry.values())):
            raise ValueError("invalid file identity")
    return value


def read_progress(folder, *required):
    try:
        directory = Path(folder)
        if directory.is_symlink() or (directory / (_NAME + ".lock")).exists():
            return None
        value = _read(directory / _NAME)
        if value["files"] == _identity(directory, required):
            return value["state"]
    except FileNotFoundError:
        return None
    except Exception:
        pass
    return None


def save_progress(folder, state, *required):
    """Publish only after a confirmed save, keeping the training program's files untouched."""
    if not state:
        return
    try:
        directory = Path(folder)
        path = directory / _NAME
        files = _identity(directory, required)
        lock = directory / (_NAME + ".lock")
        lock.mkdir(mode=0o700)
        try:
            try:
                previous = _read(path)
            except FileNotFoundError:
                previous = None
            data = json.dumps(dict(state=state, files=files), allow_nan=False).encode()
            if len(data) > _LIMIT:
                raise ValueError("oversized progress")
            with tempfile.NamedTemporaryFile(dir=directory, prefix="tensorquill-", delete=False) as stream:
                temp = Path(stream.name)
                try:
                    stream.write(data)
                    stream.close()
                    if files != _identity(directory, required):
                        raise ValueError("checkpoint changed during save")
                    if previous is None:
                        os.link(temp, path)  # must still be absent
                    elif _read(path) == previous:
                        os.replace(temp, path)
                    else:
                        raise ValueError("progress changed during save")
                finally:
                    temp.unlink(missing_ok=True)
        finally:
            lock.rmdir()
    except Exception:
        warn_safely("TensorQuill could not save checkpoint progress.")
