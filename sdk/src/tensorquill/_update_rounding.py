"""Fixed, paired element samples for the experimental low-precision update measurement."""
from __future__ import annotations

import math
import threading
import weakref

import torch

from .capture_frozen import sample_positions


def _percent(count, n):
    return 100 * count / n if n else None


def _equality(rows, key):
    rows = [r for r in rows if r[key] is not None and r["stored"] is not None]
    count = sum(row[key] == row["stored"] for row in rows)
    return dict(unchanged=count, denominator=len(rows), percent=_percent(count, len(rows)))


def _direct(rows):
    changes = [r for r in rows if r["master_old"] is None and r["outcome"] in ("rounded_away", "changed")]
    distances = [(abs(r["pre_round"] - r["old"]), r["spacing"]) for r in changes]
    lost = sum(r["outcome"] == "rounded_away" for r in changes)
    return dict(denominator=len(changes), below_spacing=sum(d < gap for d, gap in distances),
                below_half=sum(2*d < gap for d, gap in distances), ties=sum(2*d == gap for d, gap in distances),
                rounded_away=lost, percent=_percent(lost, len(changes)))


def _same_layout(value, parameter, dtype):
    return (type(value) in (torch.Tensor, torch.nn.Parameter) and value.dtype == dtype
            and value.device == parameter.device and value.layout == torch.strided and not value.is_nested
            and value.shape == parameter.shape and value.is_contiguous())


def _classify(row, info, problem, expected, copied):
    old, stored, delta, pre = (row[k] for k in ("old", "stored", "delta", "pre_round"))
    master, new = row["master_old"], row["master_new"]
    if info["applied"] is None:
        return "unavailable", "unknown_application"
    if old is None or stored is None or (info["master_policy"] == "fp32_master" and (master is None or new is None)):
        return "unavailable", "nonfinite"
    if master is not None and old != copied:
        return "unavailable", "master_mismatch"
    if not info["applied"]:
        if stored != old or master != new:
            return "unavailable", "inconsistent_application"
        return "skipped", None
    if problem:
        return "unavailable", problem
    if delta is None or pre is None:
        return "unavailable", "nonfinite"
    if row["lower"] is None or row["upper"] is None:
        return "unavailable", "no_finite_spacing"
    if delta and (not row["touched"] or info["lr"] == 0):
        return "unavailable", "inconsistent_intent"
    if master is not None and new != pre:
        return "unavailable", "master_mismatch"
    if stored != expected:
        return "unavailable", "cast_mismatch"
    if not row["touched"]:
        return "untouched", None
    if info["lr"] == 0:
        return "zero_lr", None
    if delta == 0:
        return "zero_intent", None
    if pre == (master if master is not None else old):
        return "unavailable", "fp32_absorbed"
    if stored == old:
        return ("master_only" if master is not None else "rounded_away"), None
    return "changed", None


def _finite(value):
    return value if math.isfinite(value) else None


def _layout(t):
    return (t.untyped_storage().data_ptr(), t.storage_offset(), t.shape, t.stride(), t.dtype, t.device)


def _whole_storage(t):
    return t.untyped_storage().nbytes() == t.numel() * t.element_size()


def _eligible(t):
    return (type(t) in (torch.Tensor, torch.nn.Parameter) and t.layout == torch.strided
            and not t.is_nested and t.device.type in ("cpu", "cuda") and t.is_contiguous()
            and t.numel() and t._base is None and not t.is_inference() and t.storage_offset() == 0
            and _whole_storage(t))


def _unavailable(reason, info=None):
    result = dict(experimental=True, status="unavailable", reason=reason, samples=[], name=None, layer=None,
                  dtype=None, device=None, shape=None, numel=None, requested=None, sampled=None, attempt=None,
                  lr=None, rounding=None, master_policy=None, applied=None, counts=None, percentages=None,
                  previous=None, start=None, direct_nonzero=None)
    if info:
        result.update(info, shape=info["shape"].copy())
    return result


class UpdateRounding:
    """Experimental fixed samples of one BF16 or FP16 parameter, with an optional FP32 master.

    Bind before training. On one thread and stream, bracket one update with before and after,
    outside compiled functions. Create a new sampler after any restore or replacement. Neither
    the supplied arithmetic nor an undisclosed master can be established from the weights alone.
    """

    def __init__(self, name, parameter, *, master, samples=64):
        self._owner = threading.current_thread()
        self._failure = None
        self._info: dict = {}
        if torch.compiler.is_compiling():
            self._failure = "unsupported_execution"
            return
        try:
            self._bind(name, parameter, master, samples)
        except Exception:
            self._failure = "capture_failed"

    def _bind(self, name, p, master, samples):
        if (type(name) is not str or not name or len(name.encode()) > 256
                or type(samples) is not int or not 1 <= samples <= 1024):
            self._failure = "invalid_options"
            return
        if type(p) is not torch.nn.Parameter or not _eligible(p) or p.dtype not in (torch.bfloat16, torch.float16):
            self._failure = "unsupported_parameter"
            return
        if master is not None and (not _eligible(master) or not _same_layout(master, p, torch.float32)
                                   or master.untyped_storage().data_ptr() == p.untyped_storage().data_ptr()):
            self._failure = "unsupported_master"
            return
        self._stream = torch.cuda.current_stream(p.device) if p.is_cuda else None
        self._failure = self._stream_problem()
        if self._failure:
            return
        tensors = [p] if master is None else [p, master]
        self._tensors = [weakref.ref(t) for t in tensors]
        self._layout = [_layout(t) for t in tensors]
        self._versions = [t._version for t in tensors]
        self._master = master is not None
        self._dtype = p.dtype
        self._positions = sample_positions(name, p.numel(), samples)
        positions = torch.tensor(self._positions, device="cpu", pin_memory=p.is_cuda)
        self._indices = positions.to(p.device, non_blocking=True)
        self._info = dict(experimental=True, name=name, layer=name.rpartition(".")[0], numel=p.numel(),
                          shape=list(p.shape), device=str(p.device), dtype=str(p.dtype)[6:],
                          sampled=len(self._positions), requested=samples,
                          master_policy="direct" if master is None else "fp32_master")
        self._phase = "new"
        self._event = torch.cuda.Event() if p.is_cuda else None
        if self._event is not None:
            self._event.record(self._stream)
        self._data = torch.empty((9, len(self._positions)), device=p.device, dtype=torch.float32)
        self._host = torch.empty_like(self._data, device="cpu", pin_memory=True) if p.is_cuda else self._data
        (self._initial, self._old, self._stored, self._delta, self._pre_round,
         self._master_old, self._master_new, self._touched, self._gap) = self._data.unbind()
        self._gap.zero_()
        self._gather(p, self._initial)
        self._stored.copy_(self._initial)
        if master is not None:
            self._gather(master, self._master_new)
        else:
            self._master_new.fill_(math.nan)

    def _gather(self, tensor, destination):
        destination.copy_(tensor.detach().view(-1).index_select(0, self._indices))

    def _check(self, attempt, writes, parameter, master):
        if self._owner is not threading.current_thread():
            return "wrong_owner"
        if type(attempt) is not int or attempt < 0:
            return "invalid_options"
        if attempt != self._info.get("attempt", attempt):
            return "attempt_changed"
        if (master is not None) != self._master:
            return "stale_pair"
        for i, ref in enumerate(self._tensors):
            t = parameter if i == 0 else master
            if t is None or ref() is not t or _layout(t) != self._layout[i]:
                return "stale_pair"
            if t._version != self._versions[i] + writes:
                return "version_changed"
        return self._stream_problem()

    def _stream_problem(self):
        if self._stream is not None:
            with torch.cuda.device(self._stream.device):
                if torch.cuda.current_stream() != self._stream:
                    return "wrong_owner"
                if torch.cuda.is_current_stream_capturing():
                    return "unsupported_execution"
        return None

    def before(self, delta, *, lr, rounding, attempt, touched=None):
        """Snapshot a signed, already scaled FP32 delta for a single FP32 sum and nearest-even cast.

        Supply the current attempt, a host learning rate and optional boolean coverage mask.
        Omit the mask only when all positions are targeted. Use None for unknown intent or mode.
        """
        if torch.compiler.is_compiling():
            self._failure = "unsupported_execution"
            return
        if self._failure:
            return
        try:
            if self._phase == "before":
                self._failure = "unpaired"
                return
            p = self._tensors[0]()
            master = self._tensors[1]() if self._master else None
            self._failure = self._check(attempt, 0, p, master)
            if self._failure:
                return
            if type(lr) not in (float, int) or not math.isfinite(lr) or lr < 0:
                self._failure = "invalid_options"
                return
            self._phase = "before"
            mode = rounding if type(rounding) is str and rounding in ("nearest_even", "unsupported") else None
            self._info.update(lr=lr, rounding=mode, attempt=attempt, applied=None)
            self._gather(p, self._old)
            self._gap.add_(~torch.isclose(self._old, self._stored, rtol=0, atol=0, equal_nan=True))
            if master is not None:
                self._gather(master, self._master_old)
                self._gap.add_(~torch.isclose(self._master_old, self._master_new, rtol=0, atol=0, equal_nan=True))
            else:
                self._master_old.fill_(math.nan)
            self._problem = None
            if touched is None:
                self._touched.fill_(1)
            elif _same_layout(touched, p, torch.bool):
                self._gather(touched, self._touched)
            else:
                self._touched.fill_(math.nan)
                self._problem = "invalid_mask"
            if _same_layout(delta, p, torch.float32):
                self._gather(delta, self._delta)
                torch.add(self._master_old if self._master else self._old, self._delta, out=self._pre_round)
            else:
                self._delta.fill_(math.nan)
                self._pre_round.fill_(math.nan)
                self._problem = "missing_delta" if delta is None else "invalid_delta"
            if mode != "nearest_even":
                self._problem = "unsupported_arithmetic" if mode == "unsupported" else "unknown_rounding"
        except Exception:
            self._failure = "capture_failed"

    def after(self, parameter, *, master, applied, attempt):
        """Pair the actual single write (or a confirmed skip) with the preceding before call."""
        if torch.compiler.is_compiling():
            self._failure = "unsupported_execution"
            return
        if self._failure:
            return
        try:
            if self._phase != "before":
                self._failure = "unpaired"
                return
            applied = applied if type(applied) is bool else None
            self._failure = self._check(attempt, int(applied is not False), parameter, master)
            if self._failure == "version_changed" and applied is not True:
                self._failure = "unknown_application" if applied is None else "inconsistent_application"
            if self._failure:
                return
            self._info.update(applied=applied)
            self._gather(parameter, self._stored)
            if self._master:
                self._gather(master, self._master_new)
            if applied:
                self._versions = [version + 1 for version in self._versions]
            if self._event is not None:
                self._host.copy_(self._data, non_blocking=True)
                self._event.record(self._stream)
            self._phase = "complete"
        except Exception:
            self._failure = "capture_failed"

    def report(self):
        """Read only the latest completed sample. A pending CUDA transfer never waits here."""
        if torch.compiler.is_compiling():
            return _unavailable("unsupported_execution")
        try:
            if self._owner is not threading.current_thread():
                return _unavailable("wrong_owner")
            if self._failure:
                return _unavailable(self._failure)
            problem = self._stream_problem()
            if problem or self._phase != "complete":
                return _unavailable(problem or "unpaired", self._info)
            if self._event is not None and not self._event.query():
                return _unavailable("pending", self._info)
            if self._host[-1].any():
                return _unavailable("history_gap", self._info)
            return self._measure()
        except Exception:
            return _unavailable("capture_failed")

    def _measure(self):
        initial, old, stored, delta, pre, master_old, master_new, touched, _ = self._host
        source = old.to(self._dtype)
        lower = torch.nextafter(source, torch.full_like(source, -torch.inf))
        upper = torch.nextafter(source, torch.full_like(source, torch.inf))
        expected = pre.to(self._dtype)
        copied = master_old.to(self._dtype)
        rows = []
        counts = dict(skipped=0, untouched=0, zero_lr=0, zero_intent=0, rounded_away=0, changed=0,
                      master_only=0, unavailable=0)
        for i, index in enumerate(self._positions):
            before, after, value = float(old[i]), float(stored[i]), float(pre[i])
            lo, hi = float(lower[i]), float(upper[i])
            spacing = hi - before if value > before else before - lo if value < before else math.nan
            row = dict(index=index, initial=_finite(float(initial[i])), old=_finite(before),
                       delta=_finite(float(delta[i])), pre_round=_finite(value), stored=_finite(after),
                       stored_change=_finite(after-before), lower=_finite(lo), upper=_finite(hi),
                       spacing=_finite(spacing), master_old=_finite(float(master_old[i])),
                       master_new=_finite(float(master_new[i])),
                       touched=None if math.isnan(float(touched[i])) else bool(touched[i]))
            outcome, reason = _classify(row, self._info, self._problem, float(expected[i]), float(copied[i]))
            row.update(outcome=outcome, reason=reason)
            counts[outcome] += 1
            rows.append(row)
        missing = counts["unavailable"]
        status = "unavailable" if missing == len(rows) else "partial" if missing else "measured"
        reason = next((row["reason"] for row in rows if row["reason"]), None)
        return dict(self._info, shape=self._info["shape"].copy(), status=status, reason=reason,
                    start=_equality(rows, "initial"),
                    previous=_equality(rows, "old"), samples=rows, counts=counts, direct_nonzero=_direct(rows),
                    percentages={key: _percent(n, len(rows)) for key, n in counts.items()})
