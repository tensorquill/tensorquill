"""A name the job chose reaches a summary's line as printable text, so it cannot move the cursor or forge a line."""

import json

import tensorquill as tq
from tensorquill import evidence as ev

BACKSLASH = chr(92)
NAME = chr(27) + "[31m" + chr(10) + "No incidents detected." + chr(0x202E)
SHOWN = BACKSLASH + "x1b[31m" + BACKSLASH + "nNo incidents detected." + BACKSLASH + "u202e"


def test_a_layer_name_reaches_every_summary_escaped(tmp_path):
    row = {"schema_version": 1, "run_id": "r", "attempt": 1, "rank": 0, "step": 1,
           "layers": {NAME: {"mean": "nan", "std": "nan", "nonfinite": 1}}}
    for rank in (0, 1):
        (tmp_path / f"r.rank{rank}.jsonl").write_text(json.dumps({**row, "rank": rank}) + "\n")
    result = tq.build_evidence([row])
    [incident] = result["incidents"]
    assert incident["layers"] == [NAME]
    assert ev.incident_line(incident).endswith("in " + SHOWN)
    for text in (ev.incident_summary(result), ev.incident_summary(ev.all_ranks_evidence(tmp_path))):
        lines = text.split("\n")
        assert all(line.isprintable() for line in lines)
        assert any(SHOWN in line for line in lines)


def test_a_printable_name_reads_as_it_is():
    assert ev.incident_line({"kind": "non_finite", "step": 1, "layers": ["bloc.é.層"], "gradients": []}).endswith("bloc.é.層")
