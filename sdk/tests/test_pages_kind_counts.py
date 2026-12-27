"""A count line the summary renders: its parts add up to every incident kind the code has, and each kind it shows
warming up names the records its rule needs.
"""

from __future__ import annotations

import re

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev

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
