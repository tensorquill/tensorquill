"""`tensorquill.warn_safely` and `tensorquill.brief_error`: the public forms of the core's warning that never raises and
of an error cut short (build ticket 13 of the framework-neutral work, Dec 19, 2026). The Lightning and OLMo-core
integrations warn through them. Neither needs torch."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import warnings
from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

import tensorquill

SRC = Path(__file__).resolve().parents[1] / "src"


class _Unprintable(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no text")


def test_brief_error_gives_the_type_and_message_cut_to_200_characters():
    assert tensorquill.brief_error(ValueError("bad shape")) == "ValueError: bad shape"
    assert tensorquill.brief_error(ValueError(5)) == "ValueError: 5"
    assert tensorquill.brief_error(ValueError("axis", 2, 0.5, False, None)) == "ValueError: ('axis', 2, 0.5, False, None)"
    assert tensorquill.brief_error(KeyError("k")) == "KeyError: 'k'"
    assert tensorquill.brief_error(ZoneInfoNotFoundError("missing")) == "ZoneInfoNotFoundError: 'missing'"
    for error in (OSError(28, "No space left on device"), OSError(28, "No space left on device", "/tmp/hidden")):
        assert tensorquill.brief_error(error) == "OSError: [Errno 28] No space left on device"
    assert "hidden" not in tensorquill.brief_error(ValueError("request", '{"api_key":"hidden"}'))
    assert "hidden" not in tensorquill.brief_error(ValueError("api_key", "hidden"))
    for name in ("TokenError", "ServicePollForTokenError", "api_key"):
        error = type(name, (RuntimeError,), {})("hidden")
        assert tensorquill.brief_error(error) == f"{name}: <redacted:credential>"
    long = tensorquill.brief_error(OSError("x" * 500))
    assert long == ("OSError: " + "x" * 500)[:200] and len(long) == 200


def test_brief_error_falls_back_to_the_type_when_the_message_cannot_be_formatted():
    assert tensorquill.brief_error(_Unprintable()) == "_Unprintable"
    encode = UnicodeEncodeError("ascii", "private input", 0, 1, "invalid")
    translate = UnicodeTranslateError("private input", 0, 1, "invalid")
    assert tensorquill.brief_error(encode) == "UnicodeEncodeError"
    assert tensorquill.brief_error(translate) == "UnicodeTranslateError"
    called = []

    class Number(int):
        def __repr__(self):
            called.append(True)
            return "hidden"

        __str__ = __repr__

    assert tensorquill.brief_error(ValueError("axis", Number(1))) == "ValueError"
    assert tensorquill.brief_error(OSError(28, "full", Number(1))) == "OSError: [Errno 28] full"
    assert not called


def _an_integration_warns(message: str, stacklevel: int = 2) -> None:
    tensorquill.warn_safely(message, stacklevel=stacklevel)


def _a_hook_of_the_integration(message: str) -> None:
    _an_integration_warns(message, stacklevel=3)


def test_warn_safely_gives_a_runtime_warning_where_warnings_warn_would_point():
    """`stacklevel` counts as `warnings.warn`'s does from the function that calls `warn_safely`: 1 is that line, the
    default 2 the line that called that function."""
    long = "a long message " + "y" * 600
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        here = sys._getframe().f_lineno + 1
        tensorquill.warn_safely(long, stacklevel=1)
        _an_integration_warns("from a helper")
        _a_hook_of_the_integration("two up")
    assert [(w.category, str(w.message)) for w in caught] == [
        (RuntimeWarning, long), (RuntimeWarning, "from a helper"), (RuntimeWarning, "two up")]
    assert [(w.filename, w.lineno) for w in caught] == [(__file__, here), (__file__, here + 1), (__file__, here + 2)]


class _Broken(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        raise OSError("the log is gone")

    def handleError(self, record: logging.LogRecord) -> None:
        raise OSError("and so is the error report")


def test_under_an_error_filter_warn_safely_logs_and_a_failing_handler_does_not_raise():
    logger = logging.getLogger("tensorquill")
    lines: list[str] = []

    class Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    keep, broken = Keep(), _Broken()
    logger.addHandler(keep)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            before = list(warnings.filters)
            tensorquill.warn_safely("said instead of raised")
            logger.addHandler(broken)
            tensorquill.warn_safely("said to a broken handler")
            assert warnings.filters == before
    finally:
        logger.removeHandler(keep)
        logger.removeHandler(broken)
    assert lines == ["said instead of raised", "said to a broken handler"]


WORKER = r"""
import json, logging, sys, threading, warnings
import tensorquill
lines = []
class Keep(logging.Handler):
    def emit(self, record):
        lines.append(record.getMessage())
logging.getLogger("tensorquill").addHandler(Keep())
before = list(warnings.filters)
tensorquill.warn_safely("from the main thread")
failed = []
def work():
    try:
        tensorquill.warn_safely("from a worker " + "z" * 400)
        tensorquill.warn_safely(tensorquill.brief_error(KeyError("k")))
    except BaseException as error:
        failed.append(repr(error))
thread = threading.Thread(target=work)
thread.start()
thread.join()
print(json.dumps({"lines": lines, "failed": failed, "filters_kept": list(warnings.filters) == before,
                  "torch": sys.modules.get("torch") is not None}))
"""


def _run(code: str, *flags: str) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL")}
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run([sys.executable, *flags, "-c", code], env=env, capture_output=True, text=True, timeout=120)


def test_under_python_w_error_a_warning_from_a_worker_is_logged_and_training_goes_on():
    done = _run(WORKER, "-W", "error")
    assert done.returncode == 0, done.stderr
    said = json.loads(done.stdout.strip().splitlines()[-1])
    assert said == {"lines": ["from the main thread", "from a worker " + "z" * 400, "KeyError: 'k'"], "failed": [],
                    "filters_kept": True, "torch": False}


def test_both_helpers_work_with_torch_blocked():
    done = _run('import sys\nsys.modules["torch"] = None\n' + WORKER, "-W", "error")
    assert done.returncode == 0, done.stderr
    said = json.loads(done.stdout.strip().splitlines()[-1])
    assert said["failed"] == [] and len(said["lines"]) == 3 and said["torch"] is False
