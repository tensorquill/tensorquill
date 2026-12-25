"""The page's guidance tests read guidance objects from `server/tests/page/guidance-fixtures.json` and
`guidance-catalog.json`; the files must be what the catalog gives now, so that a change of the catalog fails here until the file is made again with
`server/tests/page/make_guidance_fixtures.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

PAGE_TESTS = Path(__file__).resolve().parents[2] / "server" / "tests" / "page"


def test_the_page_s_guidance_fixtures_are_what_the_catalog_gives_now():
    spec = importlib.util.spec_from_file_location("make_guidance_fixtures", PAGE_TESTS / "make_guidance_fixtures.py")
    maker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(maker)
    assert (PAGE_TESTS / "guidance-fixtures.json").read_text(encoding="utf-8") == maker.fixtures()
    assert (PAGE_TESTS / "guidance-catalog.json").read_text(encoding="utf-8") == maker.catalog()
