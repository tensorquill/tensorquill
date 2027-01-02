"""Optional host observations for a plain loop. Call outside compiled regions."""

from __future__ import annotations

import signal
import sys
import time
from inspect import CO_VARARGS
from types import FrameType, FunctionType, MethodType
from typing import Callable, Literal

from . import evidence_phases as _ev_phases


class PhaseRecorder:
    """Pass a nonblocking session.record_measurement callback or None to disable.

    Use a new opaque process number for each clock lifetime. Operation and batch
    numbers identify occurrences, never sample IDs or paths. Use a new recorder
    for each session so late callbacks stay with the original attempt.

    record and loader return "invalid" for refused fields or "capture_failed"
    for a callback error. None does not guarantee delivery to the store.

    A job alarm can propagate through these calls when an installed Python
    function or bound method keeps its signal number (int or signal.Signals)
    and interrupted frame in its argument slots. Discarding or replacing
    those values can make an alarm indistinguishable from a capture error.
    """

    def __init__(self, record_measurement: Callable[[str, dict], None] | None, *, rank: int, process: int):
        self._record = record_measurement
        self._rank = rank
        self._process = process

    def _phase_enabled(self) -> tuple[bool, str | None]:
        if self._record is None:
            return False, None
        try:
            return not _compiling(), None
        except Exception as error:
            if _from_signal_handler(error):
                raise
            return False, "capture_failed"

    def record(
        self, phase: str, *, operation: int, batch: int | None = None, checkpoint: int | None = None,
        observed_step: int | None = None, start_ns: int | None = None, end_ns: int | None = None,
    ) -> str | None:
        """Report a pair or one boundary on this process's monotonic clock.

        Use a batch for step, pause, wait, forward, backward and optimizer. Use
        a checkpoint for save_submit and save_complete. Evaluation accepts either.
        Identify the same operation on both ends. Include its step only if known.
        """
        enabled, reason = self._phase_enabled()
        if not enabled:
            return reason
        value = dict(rank=self._rank, process=self._process, phase=phase, operation=operation,
                     batch=batch, checkpoint=checkpoint, observed_step=observed_step,
                     start_ns=start_ns, end_ns=end_ns)
        kind = "span" if start_ns is not None and end_ns is not None else "event"
        return self._send("phase", kind, value)

    def loader(
        self, action: str, *, operation: int, batch: int, origin_pass: int, group: int | None = None,
        purpose: str | None = None, at_ns: int | None = None, process: int | None = None,
    ) -> str | None:
        """Report start, ready, consume or discard for a shared draw identity.

        Keep operation, batch and origin_pass unchanged when carrying a tail.
        For a worker in another process supply both its process number and at_ns.
        Use purpose training, evaluation, warmup or probe on consume. Training
        requires the actual consuming group.
        """
        enabled, reason = self._phase_enabled()
        if not enabled:
            return reason
        if process is None:
            process = self._process
        elif at_ns is None:
            return "invalid"
        if at_ns is None:
            at_ns = _now()
            if at_ns is None:
                return "capture_failed"
        return self._send("loader", "event", dict(
            rank=self._rank, process=process, operation=operation, batch=batch, origin_pass=origin_pass,
            action=action, group=group, purpose=purpose, at_ns=at_ns,
        ))

    def _send(self, name: str, kind: str, value: dict) -> str | None:
        if self._record is None:
            return None
        fields = {k: v for k, v in value.items() if v is not None}
        if not _ev_phases._valid(name, kind, fields):
            return "invalid"
        try:
            self._record(name, {"source": "phases", "version": 1, "kind": kind, "value": fields})
        except Exception as error:
            if _from_signal_handler(error):
                raise
            return "capture_failed"
        return None

    def span(
        self, phase: str, *, operation: int, batch: int | None = None, checkpoint: int | None = None,
        observed_step: int | None = None,
    ) -> _HostSpan:
        """Time a host call, including next(iterator) for a consumer wait.

        Exceptions produce only a start. For asynchronous work use record to
        report each observed boundary without introducing a wait. After exit
        the returned handle's reason reports "invalid" for refused fields,
        "capture_failed" for observation failures, or None otherwise.
        """
        return _HostSpan(self, phase, dict(operation=operation, batch=batch, checkpoint=checkpoint,
                                           observed_step=observed_step))


class _HostSpan:
    def __init__(self, recorder: PhaseRecorder, phase: str, fields: dict):
        self._recorder = recorder
        self._phase_name = phase
        self._fields = fields

    def __enter__(self) -> _HostSpan:
        self._active, self.reason = self._recorder._phase_enabled()
        if self._active:
            self._start_ns = _now()
        return self

    def __exit__(self, exc_type, exc, tb) -> Literal[False]:
        if self._active:
            end = _now() if exc_type is None else None
            self.reason = self._recorder.record(
                self._phase_name, **self._fields, start_ns=self._start_ns, end_ns=end,
            )
            if self._start_ns is None or (exc_type is None and end is None):
                self.reason = "capture_failed"
        return False


def _compiling() -> bool:
    torch = sys.modules.get("torch")
    return torch is not None and hasattr(torch, "compiler") and torch.compiler.is_dynamo_compiling()


def _now() -> int | None:
    try:
        return time.monotonic_ns()
    except Exception as error:
        if _from_signal_handler(error):
            raise
        return None


def _signal_call(frame: FrameType, handler: FunctionType | MethodType, signum: int) -> bool:
    """Check the actual handler arguments. Unrelated decorators can share code."""
    bound = type(handler) is MethodType
    code = frame.f_code
    count = 3 if bound else 2
    names = code.co_varnames
    local = frame.f_locals
    args = tuple(local.get(name) for name in names[:min(count, code.co_argcount)])
    if len(args) < count:
        if not code.co_flags & CO_VARARGS:
            return False
        rest = local.get(names[code.co_argcount + code.co_kwonlyargcount])
        if type(rest) is not tuple or len(args) + len(rest) != count:
            return False
        args += rest
    if bound and args[0] is not handler.__self__:
        return False
    number, interrupted = args[-2:]
    if type(number) is signal.Signals:
        number = int.__int__(number)
    return (type(number) is int and number == signum
            and interrupted is not None and interrupted is frame.f_back)


def _from_signal_handler(error: Exception) -> bool:
    """Recognize installed Python functions and bound methods without loading torch."""
    try:
        handlers = []
        for signum in signal.valid_signals():
            handler = signal.getsignal(signum)
            func = handler.__func__ if type(handler) is MethodType else handler
            if type(func) is FunctionType:
                handlers.append((func.__code__, handler, int(signum)))
        tb = BaseException.__traceback__.__get__(error)
        caller = None
        while tb is not None:
            frame = tb.tb_frame
            if caller is not None and frame.f_back is not caller:
                break  # An exception raised again can carry a previous traceback.
            for code, handler, number in handlers:
                if frame.f_code is code and _signal_call(frame, handler, number):
                    return True
            caller = frame
            tb = tb.tb_next
    except Exception:
        pass
    return False


from_signal_handler = _from_signal_handler
