"""The start identity a run folder puts on its manifest's numerical settings block.

A server that merges the manifests of several folders cannot tell from settings and reading times
alone which starts it has already counted. So each folder marks its starts:

- `origin` is a random token the folder makes at its first recorded start and keeps;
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
def test_a_folder_without_a_well_formed_pair_gets_a_token_at_its_next_start(tmp_path, pair):
    """A folder written by a build without the pair, or one whose pair was damaged, starts again at 1
    and keeps its history."""
    path = tmp_path / "r.run.json"
    older = _document(1)
    older[KEY] = {**older[KEY], "starts": 3, **pair}
    path.write_text(json.dumps(older))
    written = _start(path, 2)
    token, number = _identity(written)
    assert TOKEN.fullmatch(token) and token != pair.get("origin") and number == 1
    assert written[KEY]["starts"] == 4
    assert _identity(_start(path, 3)) == (token, 2)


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
