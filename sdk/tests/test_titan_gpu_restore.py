"""The two-H100 driver's restore copy, ``restore`` in ``_titan_gpu.py``, held on the CPU.

The driver imports TorchTitan at its top and its ``worker`` needs two H100s, so these tests take ``restore`` and
``worker`` out of the driver's source by parsing and need neither TorchTitan nor CUDA nor torch. Each rank of a
launch is a process of its own here, and the copy is slowed so another process can look at it half done.
"""

import ast
import functools
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

DRIVER = Path(__file__).with_name("_titan_gpu.py")
# TorchTitan 0.4.0, torchtitan/components/checkpointer/base.py line 226; base.py line 447 matches it whole
# (re.fullmatch) against each name in the checkpoint folder.
STEP_DIR_PATTERN = r"step-(0|[1-9]\d*)"
LIMIT = 60
STARTED = []


@pytest.fixture(autouse=True)
def _no_process_outlives_its_test():
    yield
    while STARTED:
        process = STARTED.pop()
        if process.poll() is None:
            process.kill()
            process.wait()


def _definition(name):
    tree = ast.parse(DRIVER.read_text(), str(DRIVER))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def _restore(delay, corrupt=None):
    """The driver's ``restore``; its copy slowed by ``delay`` a file, and the last byte of the copied file named
    ``corrupt`` changed after it is written, before the driver compares it."""
    names = {"shutil": shutil}
    if delay or corrupt:
        def copy(src, dst):
            time.sleep(delay)
            copied = Path(shutil.copy2(src, dst))
            if copied.name == corrupt:
                data = bytearray(copied.read_bytes())
                data[-1] ^= 1
                copied.write_bytes(bytes(data))
            return copied

        names["shutil"] = SimpleNamespace(copytree=functools.partial(shutil.copytree, copy_function=copy))
    exec(compile(ast.Module([_definition("restore")], []), str(DRIVER), "exec"), names)
    return names["restore"]


def _files(folder):
    if not folder.is_dir():
        return None
    return sorted([str(p.relative_to(folder)), hashlib.sha256(p.read_bytes()).hexdigest()]
                  for p in folder.rglob("*") if p.is_file())


def _save(tmp_path):
    source = tmp_path / "run-0-0" / "checkpoint" / "step-2"
    source.mkdir(parents=True)
    for i, name in enumerate([".metadata", "__0_0.distcp", "__1_0.distcp", "__2_0.distcp", "__3_0.distcp"]):
        (source / name).write_bytes(bytes([i]) * 4096 + name.encode())
    return source, tmp_path / "run-3-0" / "checkpoint" / "step-2"


def _start(tmp_path, role, source, final, delay=0.0, bound=300.0):
    out = tmp_path / f"{role}.json"
    process = subprocess.Popen([sys.executable, __file__, role, str(source), str(final), str(delay), str(bound),
                                str(out)])
    STARTED.append(process)
    return process, out


def _finish(process, out):
    try:
        process.wait(timeout=LIMIT)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        pytest.fail(f"the {out.stem} did not stop within {LIMIT} s")
    assert process.returncode == 0
    return json.loads(out.read_text())


def _until(condition):
    deadline = time.monotonic() + LIMIT
    while not condition():
        assert time.monotonic() < deadline, f"not within {LIMIT} s"
        time.sleep(0.005)


def _role(role, source, final, delay, bound, out):
    """One rank: the copier is rank 0, its copy slowed by ``delay`` a file; the waiter is rank 1 and calls when
    the file ``go`` beside ``out`` exists, then looks at ``final`` at once."""
    restore = _restore(float(delay))
    out = Path(out)
    if role == "waiter":
        (out.parent / "ready").touch()
        deadline = time.monotonic() + LIMIT
        while not (out.parent / "go").exists():
            if time.monotonic() > deadline:
                raise SystemExit(f"the waiter was not told to go within {LIMIT} s")
            time.sleep(0.005)
    start = time.monotonic()
    try:
        restore(Path(source), Path(final), 0 if role == "copier" else 1, float(bound))
    except Exception as error:
        result = {"error": type(error).__name__, "message": str(error)}
    else:
        result = {"seen": _files(Path(final))}
    result["seconds"] = time.monotonic() - start
    out.write_text(json.dumps(result))


def _watch(tmp_path, source, final):
    """Run the slowed copier alone and look at the checkpoint folder until it stops: each look is the names the
    folder holds and the files under ``final``."""
    copier, out = _start(tmp_path, "copier", source, final, delay=0.4)
    looks = []
    deadline = time.monotonic() + LIMIT
    while copier.poll() is None:
        if time.monotonic() > deadline:
            pytest.fail(f"the copier did not stop within {LIMIT} s")
        names = sorted(p.name for p in final.parent.iterdir()) if final.parent.is_dir() else []
        looks.append((names, _files(final)))
        time.sleep(0.005)
    assert _finish(copier, out)["seen"] == _files(source)
    return looks


@pytest.mark.parametrize("waiter_first", [True, False], ids=["folder missing", "folder half copied"])
def test_the_other_rank_goes_on_only_when_the_copy_is_whole_and_equal(tmp_path, waiter_first):
    source, final = _save(tmp_path)
    waiter, waited = _start(tmp_path, "waiter", source, final)
    _until((tmp_path / "ready").exists)
    if waiter_first:
        (tmp_path / "go").touch()
    copier, copied = _start(tmp_path, "copier", source, final, delay=0.4)
    if not waiter_first:
        _until(lambda: any(p.is_file() for p in final.parent.rglob("*")))
        (tmp_path / "go").touch()
    result = _finish(waiter, waited)
    assert "error" not in result, result
    assert result["seen"] == _files(source), result
    assert "error" not in _finish(copier, copied)


def test_the_final_name_never_holds_a_copy_that_is_not_whole(tmp_path):
    source, final = _save(tmp_path)
    looks = _watch(tmp_path, source, final)
    assert any(names and seen != _files(source) for names, seen in looks)
    assert [seen for names, seen in looks if final.name in names and seen != _files(source)] == []
    assert _files(final) == _files(source)


def test_a_copy_not_yet_whole_has_a_name_torchtitan_never_takes_for_a_step_folder(tmp_path):
    source, final = _save(tmp_path)
    assert re.fullmatch(STEP_DIR_PATTERN, final.name)
    looks = _watch(tmp_path, source, final)
    unfinished = {name for names, seen in looks if seen != _files(source) for name in names}
    assert unfinished
    assert [name for name in unfinished if re.fullmatch(STEP_DIR_PATTERN, name)] == []


def test_the_other_rank_stops_with_an_error_naming_the_folder_and_rank_when_no_copy_comes(tmp_path):
    source, final = _save(tmp_path)
    waiter, out = _start(tmp_path, "waiter", source, final, bound=1.0)
    _until((tmp_path / "ready").exists)
    (tmp_path / "go").touch()
    result = _finish(waiter, out)
    assert result.get("error") == "TimeoutError", result
    assert str(final) in result["message"] and "rank 1" in result["message"]
    assert 1.0 <= result["seconds"] < 10.0
    assert not final.exists()


def test_a_copy_that_differs_by_one_byte_stops_rank_0_is_kept_and_never_lets_the_other_rank_go_on(tmp_path):
    source, final = _save(tmp_path)
    waiter, out = _start(tmp_path, "waiter", source, final, bound=3.0)
    _until((tmp_path / "ready").exists)
    (tmp_path / "go").touch()
    with pytest.raises(AssertionError):
        _restore(0, corrupt="__1_0.distcp")(source, final, 0)
    result = _finish(waiter, out)
    assert result.get("error") == "TimeoutError", result
    assert not final.exists()
    kept = dict(_files(final.with_name(final.name + ".partial")))
    assert kept.keys() == dict(_files(source)).keys()
    assert [name for name, digest in _files(source) if kept[name] != digest] == ["__1_0.distcp"]


@pytest.mark.parametrize("leftover", ["step-2.partial", "step-2"])
def test_a_leftover_of_an_interrupted_launch_stops_the_copy_and_is_kept(tmp_path, leftover):
    source, final = _save(tmp_path)
    (final.parent / leftover).mkdir(parents=True)
    (final.parent / leftover / "kept").write_text("earlier launch")
    with pytest.raises((AssertionError, FileExistsError)):
        _restore(0)(source, final, 0)
    assert sorted(p.name for p in final.parent.iterdir()) == [leftover]
    assert (final.parent / leftover / "kept").read_text() == "earlier launch"


def test_every_rank_of_every_launch_that_restores_calls_restore_before_the_configuration_is_built():
    worker = _definition("worker")
    calls = [n for n in ast.walk(worker) if isinstance(n, ast.Call)]
    assert [ast.unparse(n) for n in calls if ast.unparse(n.func) == "restore"] == [
        "restore(source, target / 'checkpoint' / source.name, rank)"]
    assert not [n for n in calls if ast.unparse(n.func).startswith("shutil.")]
    (guard,) = [n for n in worker.body if isinstance(n, ast.If) and "restore(" in ast.unparse(n)]
    assert ast.unparse(guard.test) == "selector > 0" and not guard.orelse
    after = {ast.unparse(n.func): n.lineno for n in calls}
    assert guard.end_lineno < after["configuration"] < after["train"]
    (default,) = _definition("restore").args.defaults
    assert ast.literal_eval(default) == 300


if __name__ == "__main__":
    _role(*sys.argv[1:])
