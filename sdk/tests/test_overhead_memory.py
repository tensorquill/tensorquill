"""The overhead harness's memory readings and verdicts (`examples/overhead_memory.py`), on the CPU.

Every allocator is a stand-in whose counters the test plants, so each expected verdict is worked out from what the
case planted: no test here starts a GPU job, and none says anything of a GPU's memory.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
import overhead_memory as om  # noqa: E402

MIB = 2 ** 20
HOST_UNAVAILABLE = "torch.cuda.memory.host_memory_stats unavailable on this PyTorch version"
HOST = {"allocated_bytes.current": 2 * MIB, "allocated_bytes.peak": 2 * MIB, "active_bytes.current": MIB,
        "active_bytes.peak": 2 * MIB, "allocations.current": 2, "allocations.peak": 2, "num_host_alloc": 2,
        "num_host_free": 0, "host_alloc_time.total": 900, "host_alloc_time.max": 500, "host_alloc_time.count": 2,
        "host_free_time.total": 0, "active_requests.current": 1}


def fake_cuda(*, allocated=100, reserved=200, peak_allocated=150, peak_reserved=260, ooms=0, retries=0, host=HOST,
              leave_out=(), host_reset=True):
    """`torch.cuda` as the readings use it, with planted counters; `leave_out` names calls this PyTorch lacks."""
    calls: list[str] = []
    cuda = types.SimpleNamespace(calls=calls)
    planted = {"memory_allocated": lambda: allocated, "memory_reserved": lambda: reserved,
               "max_memory_allocated": lambda: peak_allocated, "max_memory_reserved": lambda: peak_reserved,
               "memory_stats": lambda: {"num_ooms": ooms, "num_alloc_retries": retries},
               "reset_peak_memory_stats": lambda: calls.append("reset_peak_memory_stats")}
    for name, call in planted.items():
        if name not in leave_out:
            setattr(cuda, name, call)
    cuda.memory = types.SimpleNamespace()
    if host is not None:
        cuda.memory.host_memory_stats = lambda: host
    if host_reset:
        cuda.memory.reset_peak_host_memory_stats = lambda: calls.append("reset_peak_host_memory_stats")
    return cuda


# ---- the device allocator's counters ---------------------------------------------------------


def test_the_device_counters_are_the_allocators_own_and_the_peak_is_reset_before_the_window():
    cuda = fake_cuda(ooms=1, retries=2)
    assert om.reset_device_peaks(cuda, "cuda") == {"reset": True}
    assert cuda.calls == ["reset_peak_memory_stats"]
    assert om.device_counters(cuda, "cuda", peaks=True) == {
        "available": True, "allocated_bytes": 100, "reserved_bytes": 200, "allocated_peak_bytes": 150,
        "reserved_peak_bytes": 260, "ooms": 1, "alloc_retries": 2}


def test_a_device_call_this_pytorch_lacks_is_named_and_its_counter_is_none_never_zero():
    cuda = fake_cuda(leave_out=("max_memory_reserved", "reset_peak_memory_stats", "memory_stats"))
    read = om.device_counters(cuda, "cuda", peaks=True)
    assert read["reserved_peak_bytes"] is None and read["ooms"] is None and read["alloc_retries"] is None
    assert read["allocated_peak_bytes"] == 150
    assert read["unavailable"] == {
        "reserved_peak_bytes": "torch.cuda.max_memory_reserved unavailable on this PyTorch version",
        "ooms": "torch.cuda.memory_stats unavailable on this PyTorch version",
        "alloc_retries": "torch.cuda.memory_stats unavailable on this PyTorch version"}
    assert om.reset_device_peaks(cuda, "cuda") == {
        "reset": False, "reason": "torch.cuda.reset_peak_memory_stats unavailable on this PyTorch version"}


@pytest.mark.parametrize("planted", ["3", None, True, -1, 2.5, [1]])
def test_a_counter_of_a_wrong_type_is_none_with_its_reason_and_nothing_raises(planted):
    read = om.device_counters(fake_cuda(ooms=planted, allocated=planted), "cuda")
    assert read["ooms"] is None and read["allocated_bytes"] is None and read["alloc_retries"] == 0
    assert set(read["unavailable"]) == {"ooms", "allocated_bytes"} and repr(planted) in read["unavailable"]["ooms"]


def test_a_device_call_that_raises_is_a_missing_counter_with_the_error_named():
    cuda = fake_cuda()
    cuda.memory_stats = lambda: 1 / 0
    read = om.device_counters(cuda, "cuda")
    assert read["ooms"] is None and "ZeroDivisionError" in read["unavailable"]["ooms"]


def test_off_cuda_the_device_counters_are_unavailable_and_the_device_is_named():
    assert om.device_counters(fake_cuda(), "cpu") == {
        "available": False, "reason": "the device counters are CUDA's allocator's: this arm ran on cpu"}
    assert om.reset_device_peaks(fake_cuda(), "mps")["reset"] is False


# ---- the host allocator's counters -----------------------------------------------------------


def test_the_host_pinned_counters_are_the_approved_eleven_from_host_memory_stats():
    read = om.host_counters(fake_cuda())
    assert read["available"] is True and read["source"] == "torch.cuda.memory.host_memory_stats"
    assert {key: read[key] for key in om.HOST_COUNTERS} == {key: HOST[key] for key in om.HOST_COUNTERS}
    assert len(om.HOST_COUNTERS) == 11 and "host_free_time.total" not in read and "active_requests.current" not in read


def test_without_host_memory_stats_the_reason_is_the_approved_sentence():
    """PyTorch 2.6, the floor, has no `host_memory_stats`."""
    assert om.host_counters(fake_cuda(host=None)) == {
        "available": False, "reason": "torch.cuda.memory.host_memory_stats unavailable on this PyTorch version"}
    assert om.host_counters(types.SimpleNamespace())["available"] is False


def test_an_arm_on_a_pytorch_without_host_memory_stats_says_so_and_still_reads_the_device():
    """A whole arm's readings on a stand-in for PyTorch 2.6's `torch.cuda`: every device counter is read, and the
    host block is the given reason, word for word."""
    watch = om.MemoryWatch(fake_cuda(host=None, host_reset=False, retries=1), "cuda")
    watch.begin()
    for _ in range(3):
        watch.after_window()
    read = watch.end()
    assert read["host_pinned"] == {
        "available": False, "reason": "torch.cuda.memory.host_memory_stats unavailable on this PyTorch version"}
    assert read["device"]["peak_reset"] == {"reset": True} and len(read["device"]["after_each_window"]) == 3
    assert read["device"]["end"] == {"allocated_bytes": 100, "reserved_bytes": 200, "allocated_peak_bytes": 150,
                                     "reserved_peak_bytes": 260, "ooms": 0, "alloc_retries": 1}
    assert (read["device"]["ooms_delta"], read["device"]["alloc_retries_delta"]) == (0, 0)
    assert read["supplementary_process_memory"]["note"] == om.SUPPLEMENTARY_NOTE
    assert om.schema_problems(read) == []


def test_the_host_counters_and_the_host_peak_reset_are_guarded_apart():
    cuda = fake_cuda(host_reset=False)
    assert om.host_counters(cuda)["available"] is True
    assert om.reset_host_peaks(cuda) == {
        "reset": False, "reason": "torch.cuda.memory.reset_peak_host_memory_stats unavailable on this PyTorch version"}
    assert om.reset_host_peaks(fake_cuda()) == {"reset": True}


def test_host_stats_with_no_counters_are_unavailable_never_zero():
    """What PyTorch 2.15.0 returns in a process with no CUDA: an empty dictionary."""
    read = om.host_counters(fake_cuda(host={}))
    assert read["available"] is False and "gave no counters" in read["reason"]


def test_a_host_counter_missing_or_of_a_wrong_type_is_none_with_its_reason():
    read = om.host_counters(fake_cuda(host={**HOST, "allocated_bytes.peak": "big", "num_host_free": None}))
    assert read["available"] is True and read["allocated_bytes.peak"] is None and read["num_host_free"] is None
    assert set(read["unavailable"]) == {"allocated_bytes.peak", "num_host_free"}


# ---- the process's own memory, supplementary -------------------------------------------------

STATUS = "Name:\tpython\nVmPeak:\t  900 kB\nVmLck:\t      12 kB\nVmRSS:\t  2048 kB\nThreads:\t4\n"


def test_vmrss_and_vmlck_are_read_on_linux_under_their_own_note():
    read = om.process_memory(platform="linux", status_text=STATUS)
    assert read == {"available": True, "note": "Supplementary OS process metric; NOT equated with CUDA pinned "
                    "allocator usage", "source": "/proc/self/status", "VmRSS_bytes": 2048 * 1024,
                    "VmLck_bytes": 12 * 1024}


def test_off_linux_the_process_memory_is_unavailable_with_the_platform_named():
    read = om.process_memory(platform="darwin")
    assert read["available"] is False and read["note"] == om.SUPPLEMENTARY_NOTE
    assert read["reason"] == "/proc/self/status is Linux's: this platform is darwin"


def test_a_status_line_that_is_missing_is_none_with_its_reason():
    read = om.process_memory(platform="linux", status_text="VmRSS:\t 10 kB\nVmLck:\t lots\n")
    assert read["VmRSS_bytes"] == 10240 and read["VmLck_bytes"] is None and "VmLck" in read["unavailable"]["VmLck_bytes"]


# ---- memray, supplementary and in a run of its own -------------------------------------------


def test_memray_is_loaded_only_when_asked_for_and_each_way_it_is_missing_has_its_reason(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "memray", None)  # an import of it fails
    assert om.host_heap_tracker(tmp_path / "a.bin", asked=False) == (
        None, "memray was not asked for (--memray): it slows the process it measures, so it has a run of its own")
    assert om.host_heap_tracker(tmp_path / "a.bin", asked=True, platform="win32") == (
        None, "memray runs on Linux and macOS only: this platform is win32")
    tracker, why = om.host_heap_tracker(tmp_path / "a.bin", asked=True, platform="linux")
    assert tracker is None and why == "memray is not installed in this environment"
    assert om.host_heap_unavailable("linux") == "memray is not installed in this environment"
    assert om.host_heap_unavailable("win32") == "memray runs on Linux and macOS only: this platform is win32"


def test_a_memray_reading_is_its_own_block_with_the_tools_peak(monkeypatch, tmp_path):
    seen = []
    metadata = types.SimpleNamespace(peak_memory=5 * MIB, total_allocations=40)

    class Reader:
        def __init__(self, path):
            self.metadata = metadata

    stand_in = types.SimpleNamespace(__version__="9.9", Tracker=lambda path: seen.append(path) or "tracker",
                                     FileReader=Reader)
    monkeypatch.setitem(sys.modules, "memray", stand_in)
    tracker, why = om.host_heap_tracker(tmp_path / "a.bin", asked=True, platform="darwin")
    assert (tracker, why, seen) == ("tracker", None, [str(tmp_path / "a.bin")])
    read = om.host_heap_reading(tmp_path / "a.bin")
    assert read == {"available": True, "tool": "memray", "version": "9.9", "note": om.HOST_HEAP_NOTE,
                    "peak_bytes": 5 * MIB, "allocations": 40}
    metadata.peak_memory = "many"
    assert om.host_heap_reading(tmp_path / "a.bin")["peak_bytes"] is None


# ---- the verdicts ----------------------------------------------------------------------------

OFF, ON = {"name": "off", "init": None, "baseline": None}, {"name": "default", "init": {}, "baseline": "off"}
TWIN = {"name": "off-again", "init": None, "baseline": "off"}
ARMS = [OFF, TWIN, ON]


def block(*, ooms=0, retries=0, allocated=(1000, 1000, 1000, 1000, 1000), peak=5000, host_peak=0, capture=False,
          live=(True, True, True), resolved=True, peak_reset=True, host=True, vmlck=None):
    """One arm's memory in one round: the allocated bytes before the timed steps and after each window."""
    device = {"available": True, "peak_reset": {"reset": True} if peak_reset else {"reset": False, "reason": "planted"},
              "start": {"allocated_bytes": allocated[0], "reserved_bytes": 9000, "ooms": 0, "alloc_retries": 0},
              "after_each_window": [{"allocated_bytes": a, "reserved_bytes": 9000} for a in allocated[1:]],
              "end": {"allocated_bytes": allocated[-1], "reserved_bytes": 9000, "allocated_peak_bytes": peak,
                      "reserved_peak_bytes": 9000, "ooms": ooms, "alloc_retries": retries}}
    pinned = ({"available": True, "source": om.HOST_SOURCE, "peak_reset": {"reset": True},
               "end": {"allocated_bytes.peak": host_peak}} if host else
              {"available": False, "reason": HOST_UNAVAILABLE})
    out = {"device": device, "host_pinned": pinned,
           "supplementary_process_memory": {"available": vmlck is not None, "note": om.SUPPLEMENTARY_NOTE,
                                            "end": {"VmLck_bytes": vmlck, "VmRSS_bytes": vmlck}}}
    if capture:
        out["transfer"] = {"requested": "default", "resolved": resolved, "live_after_init": live[0],
                           "live_after_timed": live[1], "live_after_close": live[2], "fallback": live[2] != resolved}
    return out


def rounds(on, n=2, off=None, twin=None):
    return {r: {"off": off or block(), "off-again": twin or block(), "default": on} for r in range(n)}


def judged(on, n=2, **more):
    flags = {k: more.pop(k) for k in ("max_vram_delta_mib", "max_host_pinned_delta_mib") if k in more}
    return om.judge_memory(rounds(on, n, **more), ARMS, planned_rounds=n, **flags)["default"]


def test_a_clean_capture_arm_meets_the_invariants_and_no_ceiling_is_invented():
    """Planted: no OOM, no retry, allocated bytes level across four windows, the transfer pinned through close."""
    found = judged(block(capture=True))
    assert found["verdict"] == "met" and found["invariants"] == {"ooms": "met", "alloc_retries": "met", "growth": "met"}
    assert found["ceilings"]["vram"] == {"verdict": "reported", "ceiling_mib": None, "worst_delta_mib": 0.0}
    assert found["ceilings"]["host_pinned"]["verdict"] == "reported"
    assert found["ceilings"]["host_pinned"]["ceiling_mib"] is None


def test_one_out_of_memory_error_is_rejected():
    found = judged(block(capture=True, ooms=1))
    assert found["verdict"] == "not met" and found["invariants"]["ooms"] == "not met"
    assert "1 out-of-memory error" in found["why"]


def test_one_retry_more_than_capture_off_is_rejected_and_the_same_count_is_not():
    """Planted: capture off retried twice in each round. Three in the arm is one in excess; two is none."""
    off = block(retries=2)
    assert judged(block(capture=True, retries=2), off=off, twin=off)["verdict"] == "met"
    found = judged(block(capture=True, retries=3), off=off, twin=off)
    assert found["verdict"] == "not met" and found["invariants"]["alloc_retries"] == "not met"
    assert "1 more allocator retry than off" in found["why"]


def test_allocated_bytes_that_rise_after_every_window_are_a_leak_and_one_level_window_is_not():
    leak = judged(block(capture=True, allocated=(1000, 1100, 1200, 1300, 1400)))
    assert leak["verdict"] == "not met" and leak["invariants"]["growth"] == "not met" and "400 bytes" in leak["why"]
    assert judged(block(capture=True, allocated=(1000, 1100, 1100, 1300, 1400)))["invariants"]["growth"] == "met"


def test_growth_the_model_shows_with_capture_off_too_is_not_the_captures_leak():
    """Planted: capture off grows by 400 bytes itself. The arm growing by 400 is level with it, by 401 is over."""
    off = block(allocated=(1000, 1100, 1200, 1300, 1400))
    assert judged(block(capture=True, allocated=(1000, 1100, 1200, 1300, 1400)), off=off, twin=off)["verdict"] == "met"
    assert judged(block(capture=True, allocated=(1000, 1100, 1200, 1300, 1401)), off=off, twin=off)["verdict"] == "not met"


@pytest.mark.parametrize("broken", [
    lambda b: b["device"]["end"].update(ooms=None),
    lambda b: b["device"]["end"].update(alloc_retries=None),
    lambda b: b["device"]["after_each_window"].pop(),          # two windows left: too few to tell growth
    lambda b: b["device"]["after_each_window"][1].update(allocated_bytes=None),
    lambda b: b.update(device={"available": False, "reason": "the device counters are CUDA's allocator's"}),
    lambda b: b.pop("device"),
    lambda b: b.pop("transfer"),
    lambda b: b["device"]["end"].update(ooms="0"),
], ids=["no_ooms", "no_retries", "few_windows", "a_window_unread", "cpu", "no_device", "no_transfer", "text"])
def test_missing_proof_is_cannot_tell_never_met(broken):
    planted = block(capture=True, allocated=(1000, 1000, 1000, 1000))
    broken(planted)
    assert judged(planted)["verdict"] == "cannot tell"


def test_an_arm_missing_from_a_round_or_a_round_not_run_is_cannot_tell():
    """Partial arms: two rounds planned, the arm measured in one."""
    full = rounds(block(capture=True))
    del full[1]["default"]
    assert om.judge_memory(full, ARMS, planned_rounds=2)["default"]["verdict"] == "cannot tell"
    assert om.judge_memory(rounds(block(capture=True), 2), ARMS, planned_rounds=3)["default"]["verdict"] == "cannot tell"
    assert om.judge_memory({}, ARMS, planned_rounds=2)["default"]["verdict"] == "cannot tell"


def test_a_rejection_stands_beside_missing_proof():
    full = rounds(block(capture=True))
    full[0]["default"] = block(capture=True, ooms=2)
    del full[1]["default"]
    assert om.judge_memory(full, ARMS, planned_rounds=2)["default"]["verdict"] == "not met"


def test_a_baseline_that_cannot_be_read_leaves_the_retries_untold():
    off = block()
    off["device"]["end"]["alloc_retries"] = None
    assert judged(block(capture=True), off=off)["invariants"]["alloc_retries"] == "cannot tell"


def test_the_vram_ceiling_is_judged_only_when_given_and_on_both_sides_of_it():
    """Planted: the arm's peak is 3 MiB over capture off's in each round. A 3 MiB ceiling holds it; one byte more
    in the arm does not."""
    at = block(capture=True, peak=5000 + 3 * MIB)
    assert judged(at)["ceilings"]["vram"]["verdict"] == "reported"
    found = judged(at, max_vram_delta_mib=3.0)
    assert found["ceilings"]["vram"] == {"verdict": "met", "ceiling_mib": 3.0, "worst_delta_mib": 3.0}
    over = judged(block(capture=True, peak=5001 + 3 * MIB), max_vram_delta_mib=3.0)
    assert over["ceilings"]["vram"]["verdict"] == "not met" and over["verdict"] == "not met"


@pytest.mark.parametrize("ceiling", [float("nan"), float("inf"), -1.0, "3", True])
def test_a_ceiling_that_is_not_a_size_is_met_by_nothing(ceiling):
    """Planted: a delta of zero, which any real ceiling would hold."""
    found = judged(block(capture=True), max_vram_delta_mib=ceiling)
    assert found["ceilings"]["vram"]["verdict"] == "cannot tell" and found["verdict"] == "cannot tell"


def test_a_ceiling_that_is_not_a_size_says_so_and_a_delta_read_in_one_round_of_two_says_that():
    """Planted: a delta of zero in both rounds against a ceiling of NaN, then a 3 MiB ceiling with the arm's peak
    not reset in the second round. Both cannot be told, each for its own reason."""
    nan = judged(block(capture=True), max_vram_delta_mib=float("nan"))
    assert "the vram ceiling nan is not a size in MiB, so nothing is met against it" in nan["why"]
    assert "not read in every round" not in nan["why"]
    partial = rounds(block(capture=True))
    partial[1]["default"] = block(capture=True, peak_reset=False)
    found = om.judge_memory(partial, ARMS, planned_rounds=2, max_vram_delta_mib=3.0)["default"]
    assert found["why"] == "the vram delta against off was not read in every round, so its ceiling cannot be told"


def test_a_leak_beside_a_baseline_that_grew_but_not_after_every_window_says_so_not_that_it_grew_by_0():
    """Planted: capture off rises by 400 bytes with one level window, which the rule counts as no growth, and the arm
    rises after every window by 400. Beside a capture off that rose after every window by 300, its figure is said."""
    off = block(allocated=(1000, 1100, 1100, 1300, 1400))
    found = judged(block(capture=True, allocated=(1000, 1100, 1200, 1300, 1400)), off=off, twin=off)
    assert found["verdict"] == "not met" and "(off: 0)" not in found["why"]
    assert "by 400 bytes in all (off did not rise after every window, so its growth counts as 0)" in found["why"]
    rising = block(allocated=(1000, 1100, 1200, 1250, 1300))
    found = judged(block(capture=True, allocated=(1000, 1100, 1200, 1300, 1400)), off=rising, twin=rising)
    assert found["verdict"] == "not met" and "by 400 bytes in all (off: 300)" in found["why"]


def test_a_peak_that_was_not_reset_or_not_read_cannot_meet_a_ceiling():
    assert judged(block(capture=True, peak_reset=False), max_vram_delta_mib=64.0)["verdict"] == "cannot tell"
    assert judged(block(capture=True, peak=None), max_vram_delta_mib=64.0)["verdict"] == "cannot tell"
    assert judged(block(capture=True, peak=None))["verdict"] == "met"  # no ceiling given: the peak is only reported


def test_the_host_pinned_ceiling_reads_the_host_allocator_and_never_the_process():
    """Planted: 1 MiB of pinned host bytes over capture off, and 999 MiB locked in the process (VmLck). A 2 MiB
    ceiling is met from the allocator's figure; without the allocator's figure it cannot be told, whatever the
    process shows."""
    found = judged(block(capture=True, host_peak=MIB, vmlck=999 * MIB), max_host_pinned_delta_mib=2.0)
    assert found["ceilings"]["host_pinned"] == {"verdict": "met", "ceiling_mib": 2.0, "worst_delta_mib": 1.0}
    blind = judged(block(capture=True, host=False, vmlck=MIB), max_host_pinned_delta_mib=2.0)
    assert blind["ceilings"]["host_pinned"]["verdict"] == "cannot tell" and blind["verdict"] == "cannot tell"
    assert blind["ceilings"]["host_pinned"]["worst_delta_mib"] is None
    assert judged(block(capture=True, host_peak=3 * MIB), max_host_pinned_delta_mib=2.0)["verdict"] == "not met"


def test_a_block_that_puts_process_memory_under_the_pinned_counters_fails_the_schema_check():
    good = block(capture=True, vmlck=MIB)
    assert om.schema_problems(good) == []
    swapped = block(capture=True, vmlck=MIB)
    swapped["host_pinned"] = {"available": True, "source": "/proc/self/status", "end": {"VmLck_bytes": MIB}}
    assert len(om.schema_problems(swapped)) == 2  # the source, and the process's field among the pinned counters
    renamed = block(capture=True, vmlck=MIB)  # the process's figure under the allocator's own key
    renamed["host_pinned"] = {**renamed["host_pinned"], "source": "/proc/self/status"}
    assert om.schema_problems(renamed) == ["host_pinned is not from torch.cuda.memory.host_memory_stats"]
    relabelled = block(capture=True, vmlck=MIB)  # the allocator named as the source of the process's field
    relabelled["host_pinned"]["end"] = {"VmLck_bytes": MIB}
    assert om.schema_problems(relabelled) == ["host_pinned holds a figure of the process (VmRSS or VmLck)"]
    assert judged(renamed, max_host_pinned_delta_mib=2.0)["verdict"] == "cannot tell"
    unlabelled = block(capture=True, vmlck=MIB)
    del unlabelled["supplementary_process_memory"]["note"]
    assert om.schema_problems(unlabelled) != []
    assert judged(swapped, max_host_pinned_delta_mib=2.0)["verdict"] == "cannot tell"


def test_a_schema_problem_of_the_pinned_counters_is_named_without_a_host_ceiling_and_the_verdict_stays():
    """Planted: the process's locked bytes kept among the host allocator's counters, and no host ceiling given, so
    no host figure is judged: the verdict stays met and the why names the problem."""
    relabelled = block(capture=True, vmlck=MIB)
    relabelled["host_pinned"]["end"] = {"VmLck_bytes": MIB}
    found = judged(relabelled)
    assert found["verdict"] == "met"
    assert found["why"] == "; ".join(f"round {r}: host_pinned holds a figure of the process (VmRSS or VmLck)"
                                     for r in (1, 2))
    assert judged(block(capture=True, vmlck=MIB))["why"] == "no out-of-memory error, no excess retry, no leak"


def test_a_transfer_that_fell_back_before_close_is_not_the_capture_asked_for():
    """Planted: resolved pinned, live pinned after init and the timed steps, blocking at close."""
    found = judged(block(capture=True, live=(True, True, False)))
    assert found["verdict"] == "cannot tell" and "fell back" in found["why"]
    assert found["transfer"] == {"requested": "default", "resolved": True, "live": [True, True, False]}
    blocking = judged(block(capture=True, resolved=False, live=(False, False, False)))
    assert blocking["verdict"] == "met" and blocking["transfer"]["resolved"] is False


def test_an_arm_off_cuda_still_says_its_transfer_modes_and_why_no_counter_was_read():
    planted = block(capture=True, resolved=False, live=(False, False, False))
    planted["device"] = {"available": False, "reason": "the device counters are CUDA's allocator's: this arm ran on cpu"}
    found = judged(planted)
    assert found["verdict"] == "cannot tell"
    assert found["transfer"] == {"requested": "default", "resolved": False, "live": [False, False, False]}
    assert "no device counter was read (the device counters are CUDA's allocator's: this arm ran on cpu)" in found["why"]


def test_the_request_the_resolved_switch_and_each_live_reading_are_kept_apart():
    """Planted: nothing asked for, the manifest resolved pinned, the live session pinned twice and blocking after
    the close."""
    assert om.transfer_modes({}, {"pinned_flush": True}, [True, True, False]) == {
        "requested": "default", "resolved": True, "live_after_init": True, "live_after_timed": True,
        "live_after_close": False, "fallback": True}
    asked_off = om.transfer_modes({"pinned_flush": False}, {"pinned_flush": False}, [False, False, False])
    assert (asked_off["requested"], asked_off["resolved"], asked_off["fallback"]) == (False, False, False)
    assert om.transfer_modes({}, None, [True, True, True])["fallback"] is None  # no manifest: not known, not "none"
    unread = om.transfer_modes({}, {"pinned_flush": "yes"}, [True, None, 1])
    assert (unread["resolved"], unread["live_after_timed"], unread["live_after_close"], unread["fallback"]) == (
        None, None, None, None)


def test_identical_capture_off_arms_that_differ_in_memory_leave_every_arm_untold():
    """A noisy control: off-again retried once more than off."""
    found = om.judge_memory(rounds(block(capture=True), twin=block(retries=1)), ARMS, planned_rounds=2)
    assert found["off-again"]["verdict"] == "not met" and found["default"]["verdict"] == "cannot tell"
    assert "off-again" in found["default"]["why"]
    other = {"name": "sgd-off", "init": None, "baseline": "off"}  # capture off with another optimizer: no twin
    planted = {r: {**arms, "sgd-off": block(retries=1)} for r, arms in rounds(block(capture=True)).items()}
    found = om.judge_memory(planted, [*ARMS, other], planned_rounds=2)
    assert found["sgd-off"]["verdict"] == "not met" and found["default"]["verdict"] == "met"


# ---- the capture's own buffers, by arithmetic ------------------------------------------------


def test_the_buffers_sizes_by_hand_for_a_small_case():
    """3 layers, 4 parameters with gradient norms only, `every=5`, one router of 8 experts, the loss logged as
    float32. A layer's row is 5 float32 (4 statistics and the seen flag), a parameter's 2, the clip row 2, a router's
    2 * 8 + 7 int64.

    Ring: 5 * (3 * 5 + 4 * 2 + 2) * 4 = 500 bytes, and 5 * 23 * 8 = 920 for the router: 1,420.
    Rows of the step in progress: (15 + 8 + 2) * 4 + 23 * 8 = 284.
    Staging, each part up to a multiple of 16: floats 5 * 23 * 4 = 460 -> 464; counts 920 -> 928; the loss 20 -> 32:
    1,424. A kept pinned buffer is the next power of two, never under 4,096: 4,096, and two are kept: 8,192."""
    found = om.capture_buffers(every=5, layers=3, params=4, grad_columns=2, updates=False, count_widths=[23],
                               entropy_routers=0, logged_scalars=1, scalar_bytes=4)
    assert found == {"ring_bytes": 1420, "step_rows_bytes": 284, "staging_bytes": 1424, "pinned_buffer_bytes": 4096,
                     "pinned_buffers_kept": 2, "pinned_kept_bytes": 8192,
                     "device_bytes_at_least": 1420 + 284 + 1424}


def test_a_staging_tensor_over_a_power_of_two_takes_the_next_one_and_a_frozen_model_has_no_parameter_rows():
    """10,000 layers at `every=50`: floats 50 * 10,000 * 5 * 4 = 10,000,000 bytes, already a multiple of 16; the
    next power of two is 16,777,216. No parameter trains (a frozen model): no gradient ring and no parameter part."""
    found = om.capture_buffers(every=50, layers=10_000, params=0, grad_columns=None, updates=False, count_widths=[],
                               entropy_routers=0, logged_scalars=0, scalar_bytes=4)
    assert found["staging_bytes"] == 10_000_000 and found["pinned_buffer_bytes"] == 16_777_216
    assert found["ring_bytes"] == 10_000_000 + 50 * 2 * 4


def _toy_session(tmp_path, monkeypatch, *, frozen=False, routers=False, pinned=True):
    import torch
    from test_pinned_flush import FakeCopies

    import tensorquill
    from tensorquill import capture

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 8), torch.nn.Linear(8, 4))
    if frozen:
        for p in list(model.parameters())[:-2]:
            p.requires_grad_(False)
    copies = FakeCopies("late")
    monkeypatch.setattr(capture, "_pinned_backend", lambda device: copies)
    kwargs = {"routers": {"3": tensorquill.Router(4, top_k=1)}} if routers else {}
    session = tensorquill.init(model, sink=tensorquill.JsonlSink(tmp_path / "r.jsonl"), run_id="sizing", every=5,
                               pinned_flush=pinned, **kwargs)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    return model, session, optimizer


@pytest.mark.parametrize("case", ["dense", "frozen", "routers"])
def test_the_arithmetic_equals_what_a_live_session_allocates_and_what_a_pinned_flush_moves(tmp_path, monkeypatch, case):
    """A CPU session with the tests' stand-in for the CUDA copier: the ring's tensors, the staging tensor of a full
    block and the pool's kept buffers are measured, and equal the sizes worked out from the counts alone."""
    import torch

    from tensorquill import capture

    model, session, optimizer = _toy_session(tmp_path, monkeypatch, frozen=case == "frozen", routers=case == "routers")
    staged: list[int] = []
    launch = capture.Session._launch

    def watched(self, moves):
        transfer = launch(self, moves)
        if transfer.staging is not None:
            staged.append(transfer.staging.numel())
        return transfer

    monkeypatch.setattr(capture.Session, "_launch", watched)
    assert session.pinned_flush is True
    for _ in range(20):
        optimizer.zero_grad()
        loss = model(torch.randn(3, 8)).pow(2).mean()
        loss.backward()
        session.log({"train/loss": loss})
        optimizer.step()
    worked = om.session_buffers(session, logged_scalars=1, scalar_bytes=om.LOGGED_LOSS_BYTES)
    seen = om.observed_buffers(session)
    session.close()
    kept = om.observed_pool(session)
    assert worked["available"] is True, worked
    assert seen["ring_bytes"] == worked["ring_bytes"] and seen["step_rows_bytes"] == worked["step_rows_bytes"]
    assert staged and max(staged) == worked["staging_bytes"], (staged, worked)
    assert kept["buffers"] and len(kept["buffers"]) <= 2 and set(kept["buffers"]) == {worked["pinned_buffer_bytes"]}
    assert om.buffers_agree(worked, seen, kept) == {"agree": True, "why": None}
    assert om.buffers_agree({**worked, "ring_bytes": worked["ring_bytes"] + 4}, seen, kept)["agree"] is False
    assert om.buffers_agree(worked, seen, {"buffers": [worked["pinned_buffer_bytes"]] * 3})["agree"] is False
    assert om.buffers_agree(worked, seen, {"buffers": None, "reason": "no pool"})["agree"] is None
