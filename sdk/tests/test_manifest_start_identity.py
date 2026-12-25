"""The start identity a run folder puts on its manifest's numerical settings block.

A server that merges the manifests of several folders cannot tell from settings and reading times
alone which starts it has already counted. So each folder marks its starts:

- `origin` is a random token the folder makes at its first recorded start and keeps; settings of the
  run that are already there without a well-formed pair never get one;
- `origin_start` is 1 at that start and one more at every later start the folder records, in step
  with `starts` and the earlier groups, once per start;
- neither is ever trimmed, redacted or copied into `earlier_starts`, and neither goes into another
  rank's settings file;
- a manifest without the block has no identity, and nothing here raises or warns.
"""

from __future__ import annotations

import json
import re
import warnings

import pytest

from tensorquill import manifest as mf

KEY = mf.NUMERICAL_SETTINGS_KEY
TOKEN = re.compile("[0-9a-f]{32}")


def _document(second: int, value: object = "a", run_id: str = "r", size: int = 1, **more) -> dict:
    when = f"2026-01-01T00:00:{second:02d}Z"
    settings = {f"mode.{i}": {"value": str(value) * (190 if size > 1 else 1)} for i in range(size)}
    return {"schema_version": 1, "run_id": run_id, "created_at": when,
            KEY: {"read_at_utc": when, "read_at": "init", "starts": 1, "settings": settings}, **more}


def _start(path, *args, **more) -> dict:
    assert mf.write_manifest(path, _document(*args, **more))
    return json.loads(path.read_text())


def _identity(document: dict) -> tuple:
    return document[KEY].get("origin"), document[KEY].get("origin_start")


def test_each_start_a_folder_records_adds_one_to_its_number_under_one_token(tmp_path, monkeypatch):
    path = tmp_path / "one" / "r.run.json"
    first = _start(path, 1)
    token, number = _identity(first)
    assert TOKEN.fullmatch(token) and number == 1 and type(number) is int
    # The same settings add a count, other settings add a group: one start each, one more each.
    seen = [first]
    for second, value in ((2, "a"), (3, "b"), (4, "b"), (5, "a")):
        seen.append(_start(path, second, value))
        assert _identity(seen[-1]) == (token, len(seen))
        block = seen[-1][KEY]
        assert sum(group["starts"] for group in [*block.get("earlier_starts", []), block]) == len(seen)
        assert all("origin" not in group and "origin_start" not in group for group in block.get("earlier_starts", []))
    assert [group["starts"] for group in seen[-1][KEY]["earlier_starts"]] == [2, 2] and seen[-1][KEY]["starts"] == 1
    # Reading the manifest, or preparing it for a stream, is not a start.
    before = path.read_bytes()
    assert mf.manifest_to_send(mf.read_manifest(path)) == (seen[-1], None)
    assert path.read_bytes() == before
    # The token is random: another folder has its own, from `secrets.token_hex(16)` alone.
    other = _start(tmp_path / "two" / "r.run.json", 1)
    assert TOKEN.fullmatch(other[KEY]["origin"]) and other[KEY]["origin"] != token
    monkeypatch.setattr(mf.secrets, "token_hex", lambda size: {16: "0123456789abcdef" * 2}[size])
    assert _identity(_start(tmp_path / "three" / "r.run.json", 1)) == ("0123456789abcdef" * 2, 1)
    assert _identity(_start(tmp_path / "three" / "r.run.json", 2)) == ("0123456789abcdef" * 2, 2)


@pytest.mark.parametrize("pair", [
    {}, {"origin": "0123456789abcdef" * 2}, {"origin_start": 4}, {"origin": "0123456789ABCDEF" * 2, "origin_start": 4},
    {"origin": "0123456789abcdef", "origin_start": 4}, {"origin": "0123456789abcdef" * 2, "origin_start": 0},
    {"origin": "0123456789abcdef" * 2, "origin_start": True}, {"origin": "0123456789abcdef" * 2, "origin_start": "4"},
    {"origin": 7, "origin_start": 4}, {"origin": "0123456789abcdef" * 2 + "\n", "origin_start": 4},
])
def test_settings_of_the_run_without_a_well_formed_pair_never_get_one(tmp_path, pair):
    """A folder written by a build without the pair, or one whose pair was damaged, keeps its history
    and records its later starts without the pair: a token made now would be younger than the starts
    beside it. What is left of a damaged pair is taken out and stays out."""
    path = tmp_path / "r.run.json"
    older = _document(1)
    older[KEY] = {**older[KEY], "starts": 3, **pair}
    path.write_text(json.dumps(older))
    for second, value, starts in ((2, "a", 4), (3, "a", 5), (4, "b", 1), (5, "b", 2)):
        written = _start(path, second, value)
        assert _identity(written) == (None, None) and "origin_start" not in json.dumps(written)
        assert written[KEY]["starts"] == starts
    assert [group["starts"] for group in written[KEY]["earlier_starts"]] == [5]
    assert mf.manifest_to_send(mf.read_manifest(path)) == (written, None)


def test_a_first_recorded_start_gets_its_token_whatever_cannot_be_read_at_the_path(tmp_path):
    path = tmp_path / "r.run.json"
    path.write_text("{not a manifest")
    first = _start(path, 1)
    token, number = _identity(first)
    assert TOKEN.fullmatch(token) and number == 1 and first[KEY]["starts"] == 1
    assert _identity(_start(path, 2)) == (token, 2)


def test_another_run_s_manifest_at_the_path_gives_no_identity_to_this_one(tmp_path):
    path = tmp_path / "r.run.json"
    first = _start(path, 1)
    other = _start(path, 2, run_id="other")
    assert TOKEN.fullmatch(other[KEY]["origin"]) and other[KEY]["origin"] != first[KEY]["origin"]
    assert other[KEY]["origin_start"] == 1 and other[KEY]["starts"] == 1


def test_the_pair_is_never_trimmed_cut_or_redacted(tmp_path):
    # More groups than the block keeps: the history is trimmed, the pair is not.
    path = tmp_path / "many" / "r.run.json"
    for second in range(1, 31):
        written = _start(path, second, second % 7, size=5)
    token = written[KEY]["origin"]
    assert _identity(written) == (token, 30) and TOKEN.fullmatch(token)
    assert written[KEY]["earlier_starts_left_out"] > 0 and len(written[KEY]["earlier_starts"]) <= mf.EARLIER_STARTS_MAX
    assert len(json.dumps(written[KEY], separators=(",", ":")).encode()) <= mf.NUMERICAL_SETTINGS_MAX_BYTES
    # What a stream carries, what a reader loads and the text filter leave it as it is.
    assert mf.manifest_to_send(written) == (written, None)
    assert _identity(mf.read_manifest(path)) == (token, 30)
    assert _identity(mf._safe_manifest(written)) == (token, 30)
    counts: dict = {}
    assert mf._metadata_text(token, counts) == token and counts == {}
    # A manifest too large for a stream loses its config and history, never the pair.
    config = {f"k{i}": "v" * 400 for i in range(200)}
    sent, said = mf.manifest_to_send({**written, "config": config})
    assert said and sent["config_left_out"] is True and _identity(sent) == (token, 30)
    big = _start(path, 31, 3, size=5, config=config)
    assert big["config_left_out"] is True and _identity(big) == (token, 31)
    # Settings over the block's limit are replaced by a reason. The pair stays, and the count goes on.
    huge = _start(path, 32, 4, size=100)
    assert huge[KEY]["not_read"] == "settings exceeded the manifest size limit" and "settings" not in huge[KEY]
    assert _identity(huge) == (token, 32)
    assert _identity(_start(path, 33, 4)) == (token, 33)
    # Settings that could not be read are a start like any other.
    path = tmp_path / "unread" / "r.run.json"
    unread = _document(1)
    unread[KEY] = {"read_at": "init", "read_at_utc": "2026-01-01T00:00:01Z", "starts": 1, "not_read": "no reason"}
    assert mf.write_manifest(path, unread) and mf.write_manifest(path, unread)
    written = json.loads(path.read_text())
    assert TOKEN.fullmatch(written[KEY]["origin"]) and written[KEY]["origin_start"] == 2 and written[KEY]["starts"] == 2


def _exact(limit: int, pad: int = 0) -> dict:
    """A settings block of `limit + pad` bytes as its limit counts it."""
    block = {"read_at_utc": "2026-01-01T00:00:01Z", "read_at": "init", "starts": 1, "settings": {}}
    while mf._block_bytes(block) < limit - 420:
        block["settings"][f"mode.{len(block['settings'])}"] = {"value": "v" * 190}
    block["settings"].update({"last.0": {"value": ""}, "last.1": {"value": ""}})
    rest = limit + pad - mf._block_bytes(block)
    block["settings"]["last.0"]["value"], block["settings"]["last.1"]["value"] = "p" * min(rest, 190), "p" * max(rest - 190, 0)
    assert mf._block_bytes(block) == limit + pad and 0 < rest <= 380
    return block


def test_the_pair_is_outside_the_size_limit_of_the_settings_block(tmp_path):
    """Settings that fill the block's limit to the byte are kept with the pair beside them, alone and
    with the earlier group they fit beside: the pair takes no room from them."""
    limit = mf.NUMERICAL_SETTINGS_MAX_BYTES
    document = {"schema_version": 1, "run_id": "r", "created_at": "2026-01-01T00:00:01Z", KEY: _exact(limit)}
    path = tmp_path / "alone" / "r.run.json"
    assert mf.write_manifest(path, document)
    written = json.loads(path.read_text())[KEY]
    assert written["settings"] == document[KEY]["settings"] and "not_read" not in written
    assert TOKEN.fullmatch(written["origin"]) and written["origin_start"] == 1
    assert mf._block_bytes(written) > limit
    assert mf._block_bytes({k: v for k, v in written.items() if k not in ("origin", "origin_start")}) == limit
    assert mf.manifest_to_send(mf.read_manifest(path))[0][KEY] == written
    # One byte more is over the limit, as it was.
    over = tmp_path / "over" / "r.run.json"
    assert mf.write_manifest(over, {**document, KEY: _exact(limit, 1)})
    assert json.loads(over.read_text())[KEY]["not_read"] == "settings exceeded the manifest size limit"
    # Two groups that fill the limit together: the earlier one is kept, not counted as left out.
    first = {"read_at_utc": "2026-01-01T00:00:00Z", "read_at": "init", "starts": 1, "settings": {"mode.0": {"value": "a"}}}
    entry = mf._block_bytes({"earlier_starts": [{k: first[k] for k in ("read_at_utc", "starts", "settings")}]}) - 1
    for pad, kept in ((0, 1), (1, 0)):
        path = tmp_path / f"two-{pad}" / "r.run.json"
        assert mf.write_manifest(path, {**document, KEY: first})
        assert mf.write_manifest(path, {**document, KEY: _exact(limit - entry, pad)})
        written = json.loads(path.read_text())[KEY]
        assert len(written.get("earlier_starts", [])) == kept and written.get("earlier_starts_left_out", 0) == 1 - kept
        assert written["origin_start"] == 2 and "not_read" not in written


def test_starts_before_settings_over_the_limit_stay_counted_as_left_out(tmp_path):
    """A start whose settings alone are over the block's limit is written without them and without the
    earlier groups. Those groups stay counted, and the starts after it go on counting: every start the
    folder recorded is shown or is in a group counted as left out."""
    path = tmp_path / "r.run.json"
    token = _start(path, 1, "a")[KEY]["origin"]
    _start(path, 2, "b")
    reason = "settings exceeded the manifest size limit"
    third = _start(path, 3, "c", size=100)
    assert third[KEY] == {"read_at": "init", "not_read": reason, "earlier_starts_left_out": 2,
                          "origin": token, "origin_start": 3}
    fourth = _start(path, 4, "d")
    assert fourth[KEY]["earlier_starts"] == [{"not_read": reason}] and fourth[KEY]["earlier_starts_left_out"] == 2
    assert fourth[KEY]["starts"] == 1 and _identity(fourth) == (token, 4)
    # Again over the limit: the two groups shown since are counted too.
    fifth = _start(path, 5, "e", size=100)
    assert fifth[KEY] == {"read_at": "init", "not_read": reason, "earlier_starts_left_out": 4,
                          "origin": token, "origin_start": 5}
    # A document that reaches the limit check with earlier groups still listed loses none uncounted.
    listed = {"schema_version": 1, "run_id": "r", KEY: {
        **_document(6, "f", size=100)[KEY], "earlier_starts": [{"starts": 1, "settings": {}}] * 2,
        "earlier_starts_left_out": 3}}
    assert mf._bound_setup(listed)[KEY] == {"read_at": "init", "not_read": reason, "earlier_starts_left_out": 5}
    # The first start of a folder has nothing before it to count.
    alone = _start(tmp_path / "alone" / "r.run.json", 1, "a", size=100)
    assert set(alone[KEY]) == {"read_at", "not_read", "origin", "origin_start"}


def test_a_manifest_without_the_block_has_no_identity_and_a_failed_write_gives_none(tmp_path):
    path = tmp_path / "r.run.json"
    plain = {"schema_version": 1, "run_id": "r", "created_at": "2026-01-01T00:00:01Z"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert mf.write_manifest(path, plain) and mf.write_manifest(path, {**plain, KEY: "garbled"})
    assert "origin" not in path.read_text()
    # The block arrives later: its first start with one makes the token.
    assert _identity(_start(path, 2))[1] == 1
    # The manifest a caller hands over is never changed, so one whose write failed is sent without a pair.
    given = _document(3)
    kept = json.loads(json.dumps(given))
    assert mf.write_manifest(path, given) and given == kept
    blocked = tmp_path / "file"
    blocked.write_text("")
    with pytest.warns(Warning):
        assert mf.write_manifest(blocked / "r.run.json", given) is False
    assert given == kept and "origin" not in json.dumps(mf.manifest_to_send(given)[0])


def test_another_rank_s_settings_file_carries_no_identity(tmp_path):
    records = tmp_path / "r.rank1.jsonl"
    for _ in range(3):
        assert mf.write_rank_settings(records, "r", 1, [])
    written = json.loads(mf.rank_settings_path(records, "r", 1).read_text())
    assert written[KEY]["starts"] == 3
    assert "origin" not in json.dumps(written)


def test_init_sends_the_manifest_it_wrote_when_the_file_cannot_be_read_back(toy_moe, tmp_path, monkeypatch):
    """`init` hands its sender the document it wrote to the run folder, with the folder's token and number,
    also when the file cannot be read again after the write. A block sent without the pair would be counted
    by its reading, and the folder's next number would count that start again."""
    import torch

    import tensorquill
    from tensorquill import flight

    handed = []

    def attach(sink, *args, manifest=None, **more):
        handed.append(manifest)
        return sink

    real = mf.read_manifest
    monkeypatch.setattr(flight, "attach", attach)
    # Once the file is there, it cannot be read.
    monkeypatch.setattr(mf, "read_manifest", lambda path: None if path.exists() else real(path))
    records = tmp_path / "r.rank0.jsonl"
    optimizer = torch.optim.SGD(toy_moe.parameters(), lr=0.01)
    with tensorquill.init(toy_moe, run_id="r", routers={"router": 4}, every=1, sink=tensorquill.JsonlSink(records)):
        optimizer.zero_grad()
        toy_moe(torch.randn(16, 8)).sum().backward()
        optimizer.step()
    written = json.loads((tmp_path / "r.run.json").read_text())
    assert TOKEN.fullmatch(written[KEY]["origin"]) and written[KEY]["origin_start"] == 1
    assert handed == [written]
