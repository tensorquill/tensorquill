"""The number of incident kinds the user pages state, and the count lines they quote, against the code.

`sdk/AGENT_INSTRUCTIONS.md` said 39 kinds in four places while the code had 43 and `sdk/README.md` said 43, and both
count lines it quotes added up to 39 (Dec 23, 2026). The number is read from a count line the code renders, and a
quoted line is held to what a rendered one obeys, so a page fails here when a kind is added and it is not updated.
The repository's `README.md` said 39 as well, and `sdk/RUN_ON_YOUR_JOB.md` 35, with 27 for the 35 kinds a judge's
report covers.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev

SDK = Path(__file__).resolve().parents[1]
# The pages that quote a count line, and with them every page that states the number.
QUOTING = ("AGENT_INSTRUCTIONS.md", "README.md")
STATING = (*QUOTING, "RUN_ON_YOUR_JOB.md", "../README.md")

# "the 44 incident kinds", "each of the 44 kinds", "N of 44 kinds checked", "44 kinds of incident"; and, with its
# second group, "the 36 incident kinds read from a rank's steps", the ones a judge's report covers.
STATED = re.compile(r"\b(\d+) (?:incident )?kinds\b( read from)?")
# A count line with its numbers: checked, of, not configured and, when the line has them, unavailable.
COUNT_LINE = re.compile(r"(\d+) of (\d+) kinds checked\b[^\n\"`]*?, (\d+) not configured(?:, (\d+) unavailable)?")
# "grad_spike 3 of 13" inside a count line: a kind, the records it has and the records its rule needs.
WARMING = re.compile(r"\b([a-z_]+) (\d+) of (\d+)\b")


def parts(line: re.Match[str]) -> tuple[int, int]:
    """A count line's total, and the sum of its parts: every kind is checked, not configured or unavailable."""
    checked, of, not_configured, unavailable = line.groups()
    return int(of), int(checked) + int(not_configured) + int(unavailable or 0)


@pytest.fixture(scope="module")
def rendered() -> re.Match[str]:
    """The count line of a capture of three steps, as the summary gives it."""
    torch.manual_seed(0)
    model = nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink):
        for _ in range(3):
            optimizer.zero_grad()
            model(torch.randn(8, 4)).sum().backward()
            optimizer.step()
    line = ev.incident_summary(tensorquill.build_evidence(sink.records)).splitlines()[1]
    found = COUNT_LINE.fullmatch(line)
    assert found, line
    return found


def test_a_rendered_count_line_adds_up_to_every_kind_the_code_has(rendered):
    of, total = parts(rendered)
    assert of == total == len(ev.INCIDENT_CLASSES), rendered[0]
    warming = WARMING.findall(rendered[0])
    assert warming and all(int(needed) == ev.RECORDS_NEEDED[kind] for kind, _, needed in warming), rendered[0]


@pytest.mark.parametrize("page", STATING)
def test_a_page_states_the_number_of_kinds_a_rendered_line_does(page, rendered):
    stated = STATED.findall((SDK / page).read_text(encoding="utf-8"))
    every = {number for number, from_steps in stated if not from_steps}
    from_steps = {number for number, from_steps in stated if from_steps}
    assert every == {rendered[2]} and from_steps <= {str(len(ev.SERVER_KINDS))}, (page, stated)


@pytest.mark.parametrize("page", QUOTING)
def test_a_count_line_a_page_quotes_adds_up_as_a_rendered_one_does(page, rendered):
    quoted = list(COUNT_LINE.finditer((SDK / page).read_text(encoding="utf-8")))
    assert quoted, page
    for line in quoted:
        assert parts(line) == parts(rendered), line[0]
        for kind, seen, needed in WARMING.findall(line[0]):
            if kind in ev.RECORDS_NEEDED:
                assert int(seen) < int(needed) == ev.RECORDS_NEEDED[kind], line[0]
