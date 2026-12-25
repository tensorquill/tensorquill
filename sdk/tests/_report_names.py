"""The one rule that ties a report's default name to what the report says of itself, checked over the files a test
wrote: `<run_id>.rank<N>.report.json` exactly where its `scope.single_rank_disclaimer` is said and `scope.rank` is a
number, `<run_id>.report.json` everywhere else."""

from __future__ import annotations

import json
from pathlib import Path


def names(folder: Path) -> list[str]:
    """The reports in `folder`, by name."""
    return sorted(p.name for p in Path(folder).glob("*.report.*"))


def tied(folder: Path) -> list[str]:
    """`names(folder)`, after checking that each JSON report there is named as its own scope says."""
    for name in names(folder):
        if name.endswith(".report.json"):
            scope = json.loads((Path(folder) / name).read_text(encoding="utf-8"))["scope"]
            one = scope["single_rank_disclaimer"] is not None and type(scope["rank"]) is int
            stem = f"{scope['run_id']}.rank{scope['rank']}" if one else scope["run_id"]
            assert name == f"{stem}.report.json", (name, scope["single_rank_disclaimer"])
    return names(folder)
