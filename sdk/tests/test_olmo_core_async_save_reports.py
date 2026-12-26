"""TensorQuill's OLMo-core callback at the end of a fit whose last update was saved asynchronously, against a stand-in
for OLMo-core 2.6.0's trainer (`_olmo_core_stand_in.py`). The stand-in runs in its own interpreter, since it puts a
module named `olmo_core` in `sys.modules`; these tests run where OLMo-core is not installed. With OLMo-core itself,
`test_olmo_core_evaluations_and_checkpoints.py` holds the same."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import tensorquill

STAND_IN = Path(__file__).with_name("_olmo_core_stand_in.py")
W3 = ("TensorQuill's OLMo-core callback waited 0.2 s at the end of training for OLMo-core to report its asynchronous "
      "checkpoint save of step 8; it is not on the records.")
W1 = ("TensorQuill: a checkpoint save after step 8 was handed over from another thread after close() began, so it is "
      "not on the records.")
W3_TWO = ("TensorQuill's OLMo-core callback waited 0.2 s at the end of training for OLMo-core to report its asynchronous "
          "checkpoint saves of steps 4 and 8; they are not on the records.")


def _stand_in(tmp_path, mode, *options):
    source = str(Path(tensorquill.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])])}
    folder = tmp_path / mode
    folder.mkdir()
    done = subprocess.run([sys.executable, *options, str(STAND_IN), mode, str(folder)], env=env, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1]), done.stderr, folder


def test_the_callback_waits_for_the_report_of_an_async_save_of_the_last_update_and_it_is_on_that_record(tmp_path):
    """OLMo-core reports the save of the last update on the executor's thread only once the callback's `close()` is
    waiting for it: the save is on update 8's record, nothing is left in the session's queue, and nothing is said.
    (The save of update 4 is on update 4's record or a later one, as its report comes before or after update 4 is
    written.)"""
    found, _, _ = _stand_in(tmp_path, "until-wait")
    assert found["raised"] == [] and found["said"] == [] and found["queued"] == 0
    assert found["steps"] == list(range(1, 9))
    assert sorted(after for _, after in found["saves"]) == [4, 8] and [8, 8] in found["saves"]
    assert len(found["waits"]) == 1


def test_a_report_that_misses_the_callbacks_bound_is_said_and_refused_when_it_comes(tmp_path):
    """The report of the last save comes only after the fit has ended, past the callback's bound (set to 0.2 s): the
    callback says it waited and the save is not on the records; when the report comes, the callback does not hand it
    to the closed session, so the fact is said once, and nothing raises."""
    found, _, _ = _stand_in(tmp_path, "late")
    assert found["raised"] == [] and found["queued"] == 0
    assert [after for _, after in found["saves"]] == [4]
    assert found["said"] == [W3]


def test_every_save_outstanding_at_the_callbacks_bound_is_named_once_and_none_is_said_again(tmp_path):
    """The reports of the saves of updates 4 and 8 both come only after the fit has ended, past the callback's bound
    (set to 0.2 s): the callback's one sentence names both steps, neither save is on the records, and neither report
    is handed to the closed session when it comes, so nothing more is said and nothing raises."""
    found, _, _ = _stand_in(tmp_path, "late-two")
    assert found["raised"] == [] and found["queued"] == 0
    assert found["saves"] == [] and found["steps"] == list(range(1, 9))
    assert found["said"] == [W3_TWO]


@pytest.mark.parametrize("mode", ["after", "after-wait"])
def test_a_report_held_after_the_callbacks_own_is_not_waited_for_and_nothing_is_said(tmp_path, mode):
    """Another callback, after TensorQuill's in OLMo-core's order, holds its report of the last save until the fit has
    ended (a notifier's network call, an upload). TensorQuill's callback has taken the save before it closes, and
    does not wait (its bound set to 0.2 s), or takes it while it waits at the close: either way the save is on update
    8's record and nothing is said."""
    found, _, _ = _stand_in(tmp_path, mode)
    assert found["raised"] == [] and found["said"] == [] and found["queued"] == 0 and len(found["waits"]) == (mode == "after-wait")
    assert sorted(after for _, after in found["saves"]) == [4, 8] and [8, 8] in found["saves"]


def test_a_save_whose_write_fails_is_not_waited_for_and_nothing_is_said_of_it(tmp_path):
    """The write of the save of update 4 fails: OLMo-core reports no save for it and raises where it next waits for
    it, at update 8. The callback, closing on that error, does not sit out its bound (10 s) for a report that will
    not come; the save is on no record and nothing is said of it."""
    found, _, _ = _stand_in(tmp_path, "fails")
    assert found["said"] == [] and found["queued"] == 0 and found["saves"] == []
    assert found["steps"] == list(range(1, 9)) and found["raised"] == ["OSError('the write failed')"] * 2


def test_a_run_with_no_async_save_never_enters_the_callbacks_wait_and_writes_the_records_it_wrote_before(tmp_path):
    """Synchronous saves only: the callback never waits at `close()`, and with the clock fixed its records file is,
    byte for byte, the one written with the callback's watch of asynchronous saves and its wait taken off."""
    found, _, shipped = _stand_in(tmp_path, "sync")
    before, _, base = _stand_in(tmp_path, "sync-base")
    assert found["waits"] == [] and found["reports"] == 0 and found["said"] == [] and found["raised"] == []
    assert found["saves"] == [[4, 4], [8, 8]] == before["saves"]
    assert (shipped / "stand-in.rank0.jsonl").read_bytes() == (base / "stand-in.rank0.jsonl").read_bytes()


@pytest.mark.parametrize("mode", ["no-future", "raises"])
def test_a_save_checkpoint_async_that_gives_no_future_or_raises_is_passed_through_and_never_waited_for(tmp_path,
                                                                                                    mode):
    """A `save_checkpoint_async` that returns no future (here its path alone, the save reported before it returns) is
    returned as it is and its saves are recorded as reported; one that raises raises the same exception into OLMo-core,
    whose error path then closes the session. Either way the callback has nothing to wait for and does not wait."""
    found, _, _ = _stand_in(tmp_path, mode)
    assert found["waits"] == [] and found["reports"] == 0 and found["said"] == [] and found["queued"] == 0
    if mode == "no-future":
        assert found["raised"] == [] and found["saves"] == [[4, 4], [8, 8]]
    else:
        assert found["raised"] == ["OSError('the save failed')"] and found["saves"] == []


def test_under_python_w_error_the_callbacks_sentence_is_logged_once_and_nothing_raises_on_either_thread(tmp_path):
    """The run of the report that misses the bound under `python -W error`: the callback's sentence (on the training
    thread) is logged once on stderr, the report that comes later (on the executor's thread) is not handed to the
    closed session, and nothing raises on either thread."""
    found, stderr, _ = _stand_in(tmp_path, "late", "-W", "error", "-W", "ignore:Failed to initialize NumPy")
    assert found["raised"] == [] and found["queued"] == 0 and found["said"] == []
    assert [after for _, after in found["saves"]] == [4]
    assert stderr.count(W3) == 1 and stderr.count(W1) == 0, stderr[-3000:]
