"""Checks for decoded measurement and output tool replies."""

import json


def read_call(listing, tool, descriptor_id, **selectors):
    descriptor, = (item for item in listing["items"] if item["id"] == descriptor_id)
    assert selectors.keys() <= set(descriptor["selectors"])
    return {"tool": tool, "arguments": {"id": descriptor_id, "generation": listing["generation"], **selectors}}


def check_result(answer, *, source, generation, selectors, items, status, reasons=(), not_checked=(),
                 missing_ranges=(), omissions=()):
    assert answer["source"] == source
    assert answer["generation"] == generation
    assert answer["selectors"] == selectors
    assert answer["freshness"] and answer["provenance"]
    assert answer["coverage"] == {
        "status": status, "reasons": list(reasons), "not_checked": list(not_checked),
        "missing_ranges": list(missing_ranges), "omissions": list(omissions),
    }
    assert answer["fragment"] is None
    assert json.dumps(answer["items"], sort_keys=True, allow_nan=False) == json.dumps(
        items, sort_keys=True, allow_nan=False
    )


def check_next(answer, call):
    following = answer["pagination"]["next_call"]
    assert following["tool"] == call["tool"]
    arguments = following["arguments"].copy()
    cursor = arguments.pop("cursor")
    assert isinstance(cursor, str) and cursor
    expected = {key: value for key, value in call["arguments"].items() if key != "cursor"}
    assert json.dumps(arguments, sort_keys=True) == json.dumps(expected, sort_keys=True)
    return following


def check_replay(first, retry):
    assert json.dumps(first, allow_nan=False) == json.dumps(retry, allow_nan=False)
