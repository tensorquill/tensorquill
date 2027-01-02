"""Setup facts describe one rank-zero start even when two starts use the same settings."""

import json

import pytest
import torch

import tensorquill as tq
from tensorquill import manifest
from tensorquill.evidence_provenance import provenance_summary


def start(folder, supplied, *, run="trial", **kwargs):
    path = folder / f"{run}.rank0.jsonl"
    with tq.init(torch.nn.Linear(1, 1), run_id=run, provenance=supplied, sink=tq.JsonlSink(path),
                 auto_step=False, quiet=True, **kwargs) as session:
        session.step()
    doc = json.loads((folder / f"{run}.run.json").read_bytes())
    assert doc == session.manifest
    assert manifest.manifest_to_send(doc) == (doc, None)
    assert tq.load_records(path)[-1]["attempt"] == session.attempt
    return doc, session.attempt


def test_snapshot_preserves_requests_and_effective_settings(tmp_path):
    packages = {"algorithm": "sha256", "scope": "runtime", "digest": "a" * 64}
    supplied = {"source_revision": "ab23def", "dirty": True, "packages": packages,
                "model_config": dict(packages, scope="model"), "lockfile": dict(packages, scope="training"),
                "architecture": "decoder", "tokenizer": "vocab3", "seed.loader": 0,
                "requested.batch_size": 8, "effective.batch_size": 2,
                "requested.attention": "flash", "effective.attention": "eager"}
    doc, attempt = start(tmp_path, supplied)
    assert supplied["requested.batch_size"] == 8
    packages.clear()
    raw = doc["setup_provenance"]
    assert raw["v"] == 1 and raw["current"]["attempt"] == attempt
    facts = provenance_summary(doc)["setup_provenance"]["current"]["fields"]
    assert facts["dirty"]["value"] is True
    assert facts["packages"]["value"] == {"algorithm": "sha256", "scope": "runtime", "digest": "a" * 64}
    for key, value in supplied.items():
        assert facts[key]["state"] == "declared" and facts[key]["attempt"] == attempt
        if key != "packages":
            assert facts[key]["value"] == value
    start(tmp_path, {"requested.batch_size": 8}, run="other")
    compared = tq.compare_runs("trial", "other", source=tmp_path)["setup"]["provenance"]
    assert compared["A"]["setup_provenance"]["current"]["fields"] == facts
    assert "effective.batch_size" not in compared["B"]["setup_provenance"]["current"]["fields"]


def test_privacy_and_states_survive_capture_and_defensive_replay(tmp_path):
    touched = []

    class Hostile:
        def __getattribute__(self, name):
            touched.append(name)
            raise RuntimeError("PRIVATE")

        def __str__(self):
            touched.append("str")
            return "PRIVATE"

        def __eq__(self, other):
            touched.append("eq")
            raise AssertionError("PRIVATE")

        def __hash__(self):
            return hash("scope")

    bad = Hostile()
    supplied = {"dirty": False, "seed.data": True, "seed.model": bad,
                "packages": {"algorithm": "sha256", bad: "PRIVATE", "digest": "b" * 64},
                "lockfile": {"algorithm": "sha256", "scope": "runtime", "digest": "a" * 63},
                "source_revision": "xyz", "tokenizer": "/home/PRIVATE", "architecture": "redacted",
                "requested.reader": "adapter", "reader.gradient": {"state": "refused"},
                "reader.update": {"state": "unavailable"}, "reader.dataset": {"state": "withheld"},
                "intent.output": "frozen", "tie.head": "embedding", "alias.output": "head",
                "adapter.output": "lowrank", "embedding.model": "tied", "preflight.ownership": "found",
                "effective.sharding": {"inferred": "full", "basis": "placements"},
                "requested.precision": {"inferred": "fp16"}, "effective.precision": {"state": "observed"},
                "seed.userPrompt": 10, "seed.host_name": 11, "seed.sampleId": 12,
                "alias.apiKey": "PRIVATE", "seed.\u202ePRIVATE": 2, "url": "https://PRIVATE",
                "unknown": "PRIVATE", bad: "PRIVATE"}
    with pytest.warns(RuntimeWarning, match="setup provenance") as warnings:
        doc, _ = start(tmp_path, supplied)
    assert touched == [] and "PRIVATE" not in repr(doc) + str([w.message for w in warnings])
    current = provenance_summary(doc)["setup_provenance"]["current"]
    fields = current["fields"]
    assert fields["dirty"]["value"] is False
    assert fields["tokenizer"]["state"] == fields["architecture"]["state"] == "redacted"
    assert "value" not in fields["tokenizer"]
    assert fields["reader.gradient"]["state"] == "refused"
    assert fields["reader.update"]["state"] == "unavailable"
    assert fields["reader.dataset"]["state"] == "withheld"
    assert fields["effective.sharding"]["state"] == "inferred"
    assert fields["effective.sharding"]["basis"] == "placements"
    for k in ("intent.output", "tie.head", "alias.output", "adapter.output", "embedding.model",
              "preflight.ownership", "requested.reader"):
        assert fields[k]["value"] == supplied[k]
    assert not any(k.startswith("seed.") or k.endswith(".precision") for k in fields)
    assert all("value" not in fields[k] for k in ("source_revision", "packages", "lockfile"))
    assert sum(current["omitted"].values()) == len(supplied) - 12
    raw = doc["setup_provenance"]["current"]["fields"]
    raw.update({"tokenizer": "https://PRIVATE", "alias.bad": "<b>PRIVATE</b>", "seed.PRIVATE/path": 9,
                "dirty": 1, "packages": {"_tq_redacted": "PRIVATE"}})
    sent, _ = manifest.manifest_to_send(doc)
    assert "PRIVATE" not in repr(sent) + repr(provenance_summary(doc))
    assert "PRIVATE" in repr(raw)


def test_schedule_and_reader_refusals_use_only_startup_evidence(tmp_path):
    class Refused:
        name = "custom"

        def __init__(self, model):
            raise RuntimeError("PRIVATE")

        def read(self, parameter):
            return None

    class Update:
        @property
        def name(self):
            raise AssertionError("a name descriptor ran")

        def after(self, optimizer, before):
            return {}

    with pytest.warns(RuntimeWarning) as messages:
        doc, _ = start(tmp_path, {"capture_effective.every": 1}, gradient_readers=[Refused], updates=True,
                       update_readers={torch.optim.SGD: Update()}, every=7, grads=False, weights=True)
    assert any("gradient" in str(w.message) for w in messages)
    assert "PRIVATE" not in repr(doc)
    result = provenance_summary(doc)
    assert result["capture"]["readers"]["value"]["update"] == ["Update"]
    fields = result["setup_provenance"]["current"]["fields"]
    for name, requested, resolved in (("mode", "default", "full"), ("grads", False, 0),
                                      ("weights", True, 50), ("pinned_flush", "default", False)):
        request = fields["capture_requested." + name]
        actual = fields["capture_resolved.pinned_flush" if name == "pinned_flush" else "capture_effective." + name]
        assert request["state"] == "declared" and request["value"] == requested
        assert actual["state"] == "observed" and actual["value"] == resolved
        assert type(actual["value"]) is type(resolved)
    assert fields["capture_effective.every"]["value"] == 7
    assert fields["capture_effective.replica_every"]["value"] == 50
    assert fields["capture_effective.probe_every"]["value"] == 1000
    assert fields["capture_refused.gradient"]["state"] == "refused"
    assert fields["capture_refused.gradient"]["reason_code"] == "reader_refused"
    assert fields["capture_refused.gradient"]["readers"] == ["custom"]
    assert "capture_refused.update" not in fields


def size(doc):
    return len(json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode())


def entries(obj):
    if isinstance(obj, dict):
        return len(obj) + sum(map(entries, obj.values()))
    if isinstance(obj, list):
        return len(obj) + sum(map(entries, obj))
    return 0


def test_budgets_include_nested_fields_and_the_encoded_envelope():
    def record(facts):
        with tq.init(torch.nn.Linear(1, 1), provenance=facts, sink=tq.MemorySink()) as session:
            doc = session.manifest
        assert manifest.manifest_to_send(doc) == (doc, None)
        return {"setup_provenance": doc["setup_provenance"]}

    exact = {"packages": {"algorithm": "sha256", "scope": "runtime", "digest": "a" * 64},
             **{f"seed.job{i}": i for i in range(108)}}
    full = record(exact)
    assert entries(full) == 128
    assert full["setup_provenance"]["current"]["fields"]["seed.job107"] == 107
    with pytest.warns(RuntimeWarning, match="3 setup provenance fields"):
        over = record(dict(exact, dirty=True))
    assert entries(over) == 128
    current = over["setup_provenance"]["current"]
    assert current["omitted"] == {"limit": 3}
    assert current["fields"]["packages"] == exact["packages"]
    assert "seed.job106" not in current["fields"] and "dirty" not in current["fields"]

    aliases = {f"alias.name{i}": "x" * 190 for i in range(75)}
    raw = record(aliases)
    # A member of an existing object replaces the two braces with one comma.
    free = 16384 - (size(raw) - 1)
    for _ in range(10):
        if free <= 205:
            break
        aliases[f"alias.pad{len(aliases)}"] = "b" * 155
        free = 16384 - (size(record(aliases)) - 1)
    length = free - (size({"alias.end": ""}) - 1)
    assert 0 < length < 190
    aliases["alias.end"] = "z" * length
    assert size(record(aliases)) - 1 == 16384
    aliases["alias.end"] += "z"
    with pytest.warns(RuntimeWarning, match="1 setup provenance field"):
        over = record(aliases)
    assert size(over) - 1 <= 16384
    current = over["setup_provenance"]["current"]
    assert current["omitted"] == {"limit": 1}
    assert "alias.end" not in current["fields"]
    assert current["fields"]["alias.name74"] == "x" * 190
    with pytest.warns(RuntimeWarning, match="setup provenance"):
        large = record({f"seed.job{i}": i for i in range(5000)})
    assert large["setup_provenance"]["current"]["omitted"] == {"limit": 4890}


def test_adjacent_starts_compare_like_facts_with_verified_identity_only(tmp_path):
    from copy import deepcopy

    first = {"dirty": False, "seed.init": 0, "source_revision": "ab23def",
             "tokenizer": {"state": "redacted"}, "requested.grads": True,
             "effective.sharding": {"inferred": "full", "basis": "placement"},
             "packages": {"algorithm": "sha256", "scope": "runtime", "digest": "a" * 64}}
    second = {**first, "dirty": True, "requested.grads": 1,
              "effective.sharding": {"inferred": "full", "basis": "policy"},
              "packages": dict(first["packages"], algorithm="sha3_256")}
    _, a = start(tmp_path, first)
    doc, b = start(tmp_path, second, start_step=1)
    history = provenance_summary(doc)["setup_provenance"]
    previous, = history["earlier"]
    assert previous["attempt"] == a and history["current"]["attempt"] == b
    assert previous["fields"]["dirty"]["value"] is False
    change, = history["comparisons"]
    assert change["before"] == a and change["after"] == b
    assert change["fields"]["dirty"] == change["fields"]["requested.grads"] == "changed"
    assert change["fields"]["source_revision"] == change["fields"]["seed.init"] == "same"
    for key in ("packages", "lockfile", "tokenizer", "effective.sharding"):
        assert change["fields"][key] == "not_comparable"

    third = dict(second, packages=dict(second["packages"], scope="training"))
    doc, c = start(tmp_path, third, start_step=2)
    history = provenance_summary(doc)["setup_provenance"]
    assert [pair["after"] for pair in history["comparisons"]] == [b, c]
    assert history["comparisons"][-1]["fields"]["packages"] == "not_comparable"
    for damage in ("merged", "moved", "skipped", "duplicate", "unreadable"):
        altered = deepcopy(doc)
        earlier = altered["setup_provenance"]["earlier"]
        if damage == "merged":
            altered["numerical_settings"].pop("origin")
        elif damage == "moved":
            altered["numerical_settings"]["origin"] = "a" * 32
        elif damage == "skipped":
            earlier.pop()
        elif damage == "duplicate":
            earlier[1]["attempt"] = a
        elif damage == "unreadable":
            earlier[1] = None
        result = provenance_summary(altered)["setup_provenance"]
        assert result["current"]["attempt"] == c
        assert not result["comparisons"] and result["earlier_incomplete"] is True

    missing, _ = start(tmp_path, None, start_step=3)
    result = provenance_summary(missing)["setup_provenance"]
    assert result["current"]["state"] == "unavailable"
    assert result["earlier"][-1]["attempt"] == c
    resumed, last = start(tmp_path, third, start_step=4)
    result = provenance_summary(resumed)["setup_provenance"]
    assert result["current"]["attempt"] == last and result["earlier_incomplete"] is True
    assert all(pair["after"] != last for pair in result["comparisons"])


def test_history_limits_preserve_current_and_flag_unknown_older_starts(tmp_path):
    ids = []
    for i in range(11):
        if i < 7:
            doc, attempt = start(tmp_path, {"seed.train": i}, start_step=i)
        else:
            with pytest.warns(RuntimeWarning, match="earlier setup"):
                doc, attempt = start(tmp_path, {"seed.train": i}, start_step=i)
        ids.append(attempt)
        block = doc["setup_provenance"]
        assert size({"setup_provenance": block}) - 1 <= 16384
        assert entries({"setup_provenance": block}) <= 128
        earlier = block.get("earlier", [])
        assert size(earlier) <= 6144 and len(earlier) <= 8
        assert [item["attempt"] for item in earlier] == ids[-len(earlier)-1:-1]
        assert block.get("earlier_left_out", 0) + len(earlier) == i
    result = provenance_summary(doc)["setup_provenance"]
    assert result["earlier_incomplete"] and result["current"]["attempt"] == ids[-1]
    assert len(result["comparisons"]) == len(result["earlier"])
    # A full old snapshot goes away whole. A newer, independent observation still fits.
    large = {f"tie.embed{i}": "a" * 190 for i in range(40)}
    wide, _ = start(tmp_path, large, run="wide")
    assert size(wide["setup_provenance"]) > 6144
    with pytest.warns(RuntimeWarning, match="earlier setup"):
        new, _ = start(tmp_path, {"dirty": False}, run="wide", start_step=1)
    history = provenance_summary(new)["setup_provenance"]
    assert history["earlier_left_out"] == 1 and history["earlier"] == []
    assert history["current"]["fields"]["dirty"]["value"] is False


def test_legacy_and_imports_never_gain_viewer_facts_or_escape_an_omission(tmp_path, monkeypatch):
    import platform

    monkeypatch.setattr(platform, "python_version", lambda: "PRIVATE")
    for doc, reason in ((None, "manifest_missing"), ({"config": {"seed": 1}}, "not_recorded_older_sdk"),
                        ({"setup_provenance": {"v": 2}}, "unsupported_version"),
                        ({"setup_provenance": {"v": True}}, "read_error"),
                        ({"setup_provenance": {"v": 1, "current": {"attempt": True}}}, "read_error")):
        summary = provenance_summary(doc)
        assert "PRIVATE" not in repr(summary)
        fact = summary["setup_provenance"]
        assert fact["state"] == "unavailable" and fact["reason_code"] == reason and "value" not in fact

    original, _ = start(tmp_path, {"seed.data": 123})
    original["omissions_and_redactions"] = {"counts": {"setup_fields_omitted": 9}}
    current = original["setup_provenance"]["current"]
    current["fields"].update({f"alias.id{i}": "x" * 190 for i in range(1000)})
    path = tmp_path / "damaged.run.json"
    path.write_text(json.dumps(original))
    doc = manifest.read_manifest(path)
    assert size({"setup_provenance": doc["setup_provenance"]}) - 1 <= 16384
    assert entries({"setup_provenance": doc["setup_provenance"]}) <= 128
    report = provenance_summary(original)
    facts = report["setup_provenance"]["current"]
    assert facts["fields"]["seed.data"]["value"] == 123
    assert len([k for k in facts["fields"] if k.startswith("alias.")]) + facts["omitted"]["limit"] == 1000
    omissions = report["omissions_and_redactions"]
    assert [o["count"] for o in omissions if o.get("category") == "setup_fields_omitted"] == [9]
    assert "omitted" not in report["capture"]["layers"]
    assert any(o.get("category") == "limit" and o.get("count") == facts["omitted"]["limit"] for o in omissions)


def test_concurrent_starts_snapshot_before_training_callbacks_and_keep_their_attempts(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    ready = Barrier(2, timeout=15)

    def capture(letter):
        model = torch.nn.Sequential(torch.nn.Linear(1, 1))
        folder = tmp_path / letter
        folder.mkdir()
        path = folder / "trial.rank0.jsonl"
        fingerprint = {"algorithm": "sha256", "scope": "env", "digest": letter * 64}
        given = {"packages": fingerprint, "seed.train": ord(letter)}

        def choose(name, layer):
            if name == "0":
                ready.wait()
                fingerprint.clear()
                given.clear()
            return True

        with tq.init(model, run_id="trial", provenance=given, sink=tq.JsonlSink(path), layers=choose,
                     auto_step=False, quiet=True) as session:
            session.step()
        assert not given
        doc = json.loads((folder / "trial.run.json").read_bytes())
        assert doc == session.manifest
        raw = doc["setup_provenance"]["current"]
        assert raw["attempt"] == session.attempt == tq.load_records(path)[0]["attempt"]
        assert raw["fields"]["seed.train"] == ord(letter)
        assert raw["fields"]["packages"]["digest"] == letter * 64
        return session.attempt, raw["origin"]

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(capture, "ab")
    assert a[0] != b[0] and a[1] != b[1]


def test_training_and_disabled_capture_ignore_optional_input_failures(monkeypatch):
    import warnings

    class Input(dict):
        def items(self):
            raise AssertionError("a conversion hook ran")

    def train(**options):
        torch.manual_seed(12)
        model = torch.nn.Linear(1, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.25)
        marker = RuntimeError("training")
        with pytest.raises(RuntimeError) as error, warnings.catch_warnings():
            warnings.simplefilter("error")
            with tq.init(model, sink=tq.MemorySink(), auto_step=False, quiet=True, **options) as session:
                loss = model(torch.rand(2, 1)).sum()
                loss.backward()
                grads = [p.grad.clone() for p in model.parameters()]
                opt.step()
                session.step()
                raise marker
        assert error.value is marker
        return session, [loss, *grads, *model.parameters(), torch.get_rng_state()]

    _, expected = train(enabled=False, provenance=Input())
    tensor = torch.tensor(1)

    def unexpected(*args, **kwargs):
        raise AssertionError("a tensor was read as setup metadata")

    for name in ("item", "tolist", "cpu", "numpy", "__str__"):
        monkeypatch.setattr(tensor, name, unexpected)
    for options in ({}, {"provenance": {"seed.train": 5}}, {"provenance": Input()},
                    {"provenance": {"seed.train": tensor, "source_revision": "aa12345"}}):
        session, actual = train(**options)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
        if not options:
            assert "setup_provenance" not in session.manifest
        elif type(options["provenance"]) is Input:
            assert session.manifest["setup_provenance"]["current"]["omitted"] == {"invalid": 1}
        elif "source_revision" in options["provenance"]:
            fields = session.manifest["setup_provenance"]["current"]["fields"]
            assert "seed.train" not in fields and fields["source_revision"] == "aa12345"


def test_failed_start_or_another_writer_cannot_replace_the_published_attempt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "tensorquill-out" / "trial.run.json"
    with tq.init(torch.nn.Linear(1, 1), run_id="trial", provenance={"dirty": True}, quiet=True) as original:
        initial = path.read_bytes()
        with pytest.warns(RuntimeWarning), tq.init(
                torch.nn.Linear(1, 1), run_id="trial", provenance={"dirty": False}, quiet=True) as other:
            assert other.manifest is None
            assert original.attempt != other.attempt
        assert path.read_bytes() == initial

    class Broken(torch.nn.Linear):
        def register_forward_hook(self, *args, **kwargs):
            assert path.read_bytes() != initial
            raise RuntimeError("hook registration failed")

    with pytest.raises(RuntimeError, match="hook registration failed"):
        tq.init(torch.nn.Sequential(Broken(1, 1)), layers=["0"], run_id="trial", provenance={"dirty": False})
    assert path.read_bytes() == initial
    with tq.init(torch.nn.Linear(1, 1), run_id="trial", provenance={"dirty": False}, quiet=True) as resumed:
        before, = resumed.manifest["setup_provenance"]["earlier"]
        assert before["attempt"] == original.attempt
        assert resumed.attempt != original.attempt


def test_omission_accounting_counts_each_redacted_input_once_even_under_pressure(tmp_path):
    with pytest.warns(RuntimeWarning, match="150 setup provenance fields"):
        doc, _ = start(tmp_path, {f"alias.layer{i}": "/home/private" for i in range(150)})
    current = doc["setup_provenance"]["current"]
    assert sum(current["omitted"].values()) == 150
    assert "private" not in repr(current)
    assert current["fields"]["alias.layer0"]["state"] == "redacted"
    assert entries({"setup_provenance": doc["setup_provenance"]}) <= 128
    assert manifest.manifest_to_send(doc) == (doc, None)


def test_full_manifest_retains_previous_setup_and_smaller_siblings(tmp_path, monkeypatch):
    from test_manifest_redaction_and_budget import setup_with_history

    doc = setup_with_history("🙂\0", tmp_path / "bounded.run.json", monkeypatch)
    with tq.init(torch.nn.Linear(1, 1), sink=tq.MemorySink(), provenance={"dirty": False}) as session:
        raw = session.manifest["setup_provenance"]
    doc["setup_provenance"] = raw
    fields = raw["current"]["fields"]
    # Leave exactly enough room for one seed and the counter instead of a larger alias.
    fields["seed.pad"] = 7
    raw["current"]["omitted"] = {"limit": 1}
    doc["padding"] = ""
    doc["padding"] = "p" * (60_000 - size(doc))
    assert size(doc) == 60_000
    del raw["current"]["omitted"], fields["seed.pad"]
    fields.update({"alias.wide": "w" * 190, "seed.pad": 7})
    sent, warning = manifest.manifest_to_send(doc)
    assert warning and "setup provenance" in warning
    assert size(sent) == 60_000
    current = sent["setup_provenance"]["current"]
    assert current["omitted"] == {"limit": 1}
    assert "alias.wide" not in current["fields"] and current["fields"]["seed.pad"] == 7
    for key in ("capture", "readers", "numerical_settings", "earlier_attempts", "hardware",
                "omissions_and_redactions", "config"):
        assert sent[key] == doc[key]
    assert manifest.manifest_to_send(sent) == (sent, None)


def test_unverified_history_and_unchecked_inputs_cannot_confirm_a_match(tmp_path):
    submitted = {"preflight.optimizer": "not_checked", "source_revision": "b5820ef"}
    doc, _ = start(tmp_path, submitted)
    doc["numerical_settings"].pop("origin")
    doc["numerical_settings"].pop("origin_start")
    doc["numerical_settings"]["starts"] = 2
    summary = provenance_summary(doc)["setup_provenance"]
    assert summary["earlier_incomplete"] is True
    assert not summary["comparisons"]

    new, _ = start(tmp_path, submitted, start_step=1)
    summary = provenance_summary(new)["setup_provenance"]
    comparison, = summary["comparisons"]
    assert comparison["fields"]["preflight.optimizer"] == "not_comparable"
    assert summary["current"]["fields"]["preflight.optimizer"]["reason_code"] == "not_checked"
    new["setup_provenance"]["earlier_left_out"] = "PRIVATE"
    history = provenance_summary(new)["setup_provenance"]
    assert history["earlier_incomplete"] is True
    assert "earlier_left_out" not in history and "PRIVATE" not in repr(history)


def test_refusal_names_keep_safe_siblings_when_one_identifier_is_private(tmp_path):
    class Broken:
        def __init__(self, model):
            raise RuntimeError("cannot start")

        def read(self, parameter):
            return None

    readers = [type("Choice", (Broken,), {"name": name}) for name in ("primary", "/home/PRIVATE", "backup")]
    with pytest.warns(RuntimeWarning):
        doc, _ = start(tmp_path, {}, gradient_readers=readers)
    result = provenance_summary(doc)["setup_provenance"]["current"]
    assert "PRIVATE" not in repr(doc)
    assert result["omitted"] == {"redacted": 1}
    fact = result["fields"]["capture_refused.gradient"]
    assert fact["state"] == "refused" and fact["readers"] == ["primary", "backup"]


def test_contradictory_origin_ordinals_invalidate_adjacency(tmp_path):
    from copy import deepcopy

    for i in range(4):
        doc, _ = start(tmp_path, {"dirty": False}, start_step=i)
    for damage in ("duplicate", "out_of_order", "short", "hidden", "moved"):
        snapshot = deepcopy(doc)
        settings = snapshot["numerical_settings"]
        earlier = snapshot["setup_provenance"]["earlier"]
        if damage == "duplicate":
            earlier[2]["origin_start"] = 2
        elif damage == "out_of_order":
            earlier[0], earlier[1] = earlier[1], earlier[0]
        elif damage == "short":
            settings["starts"] = 5
        elif damage == "hidden":
            settings["earlier_starts_left_out"] = 1
        elif damage == "moved":
            settings["origin_start"] = 5
        result = provenance_summary(snapshot)["setup_provenance"]
        assert result["earlier_incomplete"] and not result["comparisons"], damage


def test_a_missed_start_is_neither_current_nor_an_adjacent_comparison(tmp_path, monkeypatch):
    import os

    path = tmp_path / "trial.rank0.jsonl"
    first, a = start(tmp_path, {"dirty": False})
    publish = os.replace

    def deny_setup(source, target):
        if target == tmp_path / "trial.run.json":
            raise PermissionError("no setup")
        return publish(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", deny_setup)
        with pytest.warns(RuntimeWarning, match="run manifest"), tq.init(
                torch.nn.Linear(1, 1), run_id="trial", sink=tq.JsonlSink(path), quiet=True,
                start_step=1, auto_step=False, provenance={"dirty": True}) as missing:
            missing.step()

    rows = tq.load_records(path)
    assert [r["attempt"] for r in rows] == [a, missing.attempt]
    stale = provenance_summary(first, iter(rows))["setup_provenance"]
    assert stale["current"]["state"] == "unavailable" and stale["current"]["reason_code"] == "not_current"
    assert stale["earlier"][-1]["attempt"] == a and stale["earlier_incomplete"] is True

    latest, c = start(tmp_path, {"dirty": False}, start_step=2)
    rows = tq.load_records(path)
    history = provenance_summary(latest, iter(rows))["setup_provenance"]
    assert history["current"]["attempt"] == c and history["earlier_incomplete"] is True
    assert history["comparisons"] == []
    for subset in (rows[-1:], rows[:1], [rows[0], dict(rows[1], rank=1), rows[2]]):
        partial = provenance_summary(latest, iter(subset))["setup_provenance"]
        assert partial["current"]["attempt"] == c
        assert partial["comparisons"][0]["fields"]["dirty"] == "same"

    # A lower timestamp can be the newer start. Record order decides.
    latest["setup_provenance"]["current"]["attempt"] = 10
    earlier = latest["setup_provenance"]["earlier"][0]
    earlier["attempt"] = 50
    reversed_ids = [dict(rows[0], attempt=50), dict(rows[2], attempt=10)]
    known = provenance_summary(latest, reversed_ids)["setup_provenance"]
    assert known["comparisons"][0]["fields"]["dirty"] == "same"
    stale = provenance_summary(latest, reversed(reversed_ids))["setup_provenance"]
    assert stale["comparisons"] == [] and stale["current"]["state"] == "unavailable"


def test_unread_slots_never_become_an_intentionally_omitted_prefix(tmp_path):
    _, a = start(tmp_path, {"dirty": True})
    doc, b = start(tmp_path, {"dirty": True}, start_step=1)
    rows = tq.load_records(tmp_path / "trial.rank0.jsonl")
    # The observed neighbor is unknown, even if the supplied stream starts or ends mid-run.
    gap = dict(rows[0], attempt=b + 1000)
    for subset in ([rows[0], gap], [gap, rows[1]]):
        facts = provenance_summary(doc, iter(subset))["setup_provenance"]
        assert not facts["comparisons"] and facts["earlier_incomplete"] is True
    block = doc["setup_provenance"]
    block["earlier_left_out"] = 1
    assert not provenance_summary(doc)["setup_provenance"]["comparisons"]
    del block["earlier_left_out"]
    block["earlier"].append(None)
    for _ in range(3):
        damaged = provenance_summary(doc)["setup_provenance"]
        assert damaged["current"]["attempt"] == b
        assert damaged["earlier"][0]["attempt"] == a
        assert not damaged["comparisons"] and damaged["earlier_incomplete"]
        doc, _ = manifest.manifest_to_send(doc)


def test_fallback_limits_apply_after_the_existing_manifest_is_bounded():
    import warnings

    facts = {f"alias.name{i}": "x" * 190 for i in range(128)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tq.init(torch.nn.Linear(1, 1), sink=tq.MemorySink(), provenance=facts, config={"n": 10**5000}) as session:
            doc = session.manifest
    assert doc["config_left_out"] is True
    extension = {"setup_provenance": doc["setup_provenance"]}
    assert size(extension) - 1 <= 16384 and entries(extension) <= 128
    current = extension["setup_provenance"]["current"]
    assert len(facts.keys() & current["fields"].keys()) + current["omitted"]["limit"] == 128
    assert manifest.manifest_to_send(doc) == (doc, None)
    for value in (1, "k" * 1024):
        full = {"run_id": "trial", "config": {"kept": value}, "opaque": ""}
        full["opaque"] = "x" * (60_000 - size(full))
        assert size(full) == 60_000
        sent, warning = manifest.manifest_to_send({**full, **extension})
        assert sent == full and warning and "setup provenance" in warning


def test_pinned_switch_resolution_does_not_imply_a_working_transfer(tmp_path):
    with pytest.warns(RuntimeWarning, match="pinned"):
        with tq.init(torch.nn.Linear(1, 1), sink=tq.MemorySink(), provenance={}, pinned_flush=True) as session:
            assert session.pinned_flush is False
            summary = provenance_summary(session.manifest)
    fields = summary["setup_provenance"]["current"]["fields"]
    assert fields["capture_requested.pinned_flush"]["value"] is True
    assert fields["capture_resolved.pinned_flush"]["value"] is True
    assert "capture_effective.pinned_flush" not in fields
    assert summary["capture"]["pinned_flush_fallback"]["state"] == "unavailable"


def test_sparse_inputs_and_oversized_state_values_are_refused_before_iteration_or_hashing(tmp_path):
    sparse = dict.fromkeys(range(50_000))
    for key in range(50_000):
        del sparse[key]
    sparse["dirty"] = True
    assert sparse.__sizeof__() > 1 << 20
    with pytest.warns(RuntimeWarning, match="1 setup provenance field"):
        doc, _ = start(tmp_path, sparse)
    current = doc["setup_provenance"]["current"]
    assert current["omitted"] == {"limit": 1} and "dirty" not in current["fields"]

    del sparse["dirty"]
    sparse["state"] = "refused"
    with pytest.warns(RuntimeWarning, match="2 setup provenance fields"):
        doc, _ = start(tmp_path, {"reader.gradient": sparse, "reader.dataset": {"state": "z" * 1_000_000},
                                  "dirty": False}, run="nested")
    current = doc["setup_provenance"]["current"]
    assert current["omitted"] == {"limit": 2} and current["fields"]["dirty"] is False
    assert not any(name.startswith("reader.") for name in current["fields"])


def test_contending_setup_is_not_reported_as_a_size_failure(tmp_path):
    def session(name):
        return tq.init(torch.nn.Linear(1, 1), run_id="trial", sink=tq.JsonlSink(tmp_path / name),
                       quiet=True, auto_step=False, provenance={"dirty": True})

    with session("left.jsonl") as owner:
        with pytest.warns(RuntimeWarning, match="another writer") as messages:
            with session("right.jsonl") as competitor:
                assert competitor.manifest is None
                competitor.step()
        assert len(messages) == 1
        assert owner.manifest["setup_provenance"]["current"]["attempt"] == owner.attempt


@pytest.mark.parametrize("locking", ["unsupported", "unavailable"])
def test_unavailable_manifest_ownership_explains_omitted_setup_once(tmp_path, monkeypatch, locking):
    import warnings

    from tensorquill import sink

    (tmp_path / ".trial.run.json.lock").touch()
    path = tmp_path / "trial.rank0.jsonl"
    for requested in (False, True):
        records = tq.JsonlSink(path)
        with monkeypatch.context() as patch, warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            if locking == "unsupported":
                patch.setattr(sink, "_fcntl", None)
            else:
                def unavailable(*args):
                    raise OSError("PRIVATE")

                patch.setattr(sink._fcntl, "flock", unavailable)
            with tq.init(torch.nn.Linear(1, 1), sink=records, quiet=True, auto_step=False,
                         run_id="trial", start_step=int(requested), provenance={"dirty": True} if requested else None) as session:
                session.step()
                assert session.manifest is None
        assert len(said) == int(requested)
        if requested:
            assert "could not secure the run manifest" in str(said[0].message)
            assert "PRIVATE" not in str(said[0].message)
        assert tq.load_records(path)[-1]["attempt"] == session.attempt


def test_empty_sparse_setup_omits_nothing(tmp_path):
    import warnings

    sparse = dict.fromkeys(range(50_000))
    for key in range(50_000):
        del sparse[key]
    assert not sparse and sparse.__sizeof__() > 1 << 20
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        doc, attempt = start(tmp_path, sparse)
    assert not said
    current = doc["setup_provenance"]["current"]
    assert current["attempt"] == attempt and not current.get("omitted")


def test_partial_reversal_invalidates_each_crossed_setup_boundary(tmp_path):
    ids = []
    for step in range(5):
        doc, attempt = start(tmp_path, {"dirty": False}, start_step=step)
        ids.append(attempt)
    rows = tq.load_records(tmp_path / "trial.rank0.jsonl", all_attempts=True)

    def pairs(indices):
        facts = provenance_summary(doc, (rows[i] for i in indices))["setup_provenance"]
        return [(item["before"], item["after"]) for item in facts["comparisons"]]

    all_pairs = list(zip(ids, ids[1:]))
    assert pairs([2]) == all_pairs
    assert pairs([0, 2, 4]) == all_pairs
    assert pairs([4, 0]) == []
    assert pairs([2, 0, 3, 4]) == all_pairs[-1:]
    assert pairs([0, 1, 4, 2]) == all_pairs[:1]


@pytest.mark.parametrize("reader", ["records", "file", "folder", "compare", "all_ranks"])
def test_scalar_only_start_interrupts_setup_adjacency_without_moving_the_step(tmp_path, monkeypatch, reader):
    import os

    from tensorquill import compare, evidence_report, evidence_report_runs

    path = tmp_path / "trial.rank0.jsonl"
    first, a = start(tmp_path, {"dirty": False})
    replace = os.replace

    def deny_setup(source, target):
        if target == tmp_path / "trial.run.json":
            raise PermissionError("no setup")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", deny_setup)
        with pytest.warns(RuntimeWarning, match="run manifest"), tq.init(
                torch.nn.Linear(1, 1), run_id="trial", sink=tq.JsonlSink(path), quiet=True,
                start_step=1, auto_step=False, provenance={"dirty": False}) as middle:
            middle.log({"mixed": 1}, step=20)
    doc, c = start(tmp_path, {"dirty": False}, start_step=1)
    rows = tq.load_records(path, all_attempts=True, scalars=True)
    assert [r["attempt"] for r in rows] == [a, middle.attempt, c]
    assert rows[1]["seq"] == 0 and [row["step"] for row in tq.load_records(path)] == [0, 1]
    now = "2026-12-28T19:00:00Z"
    if reader == "records":
        for change in ({"rank": 1}, {"run_id": "other"}):
            other = [rows[0], dict(rows[1], **change), rows[2]]
            valid = provenance_summary(doc, iter(other))["setup_provenance"]
            assert valid["comparisons"][0]["fields"]["dirty"] == "same"
        stale = provenance_summary(first, iter(rows[:2]))["setup_provenance"]
        assert stale["current"]["reason_code"] == "not_current"
        summary = provenance_summary(doc, iter(rows))
    elif reader in ("file", "folder"):
        if reader == "file":
            report, _ = evidence_report._rank_file_report(path, generated_at_utc=now)
        else:
            run, runs = evidence_report_runs._choose(tmp_path, "trial")
            report, _ = evidence_report_runs._folder_report(tmp_path, run, runs, generated_at_utc=now)
        assert [span["attempt"] for span in report["attempts"]] == [a, middle.attempt, c]
        assert report["progress"]["judged_place"] == {"attempt": c, "step": 1}
        summary = report["provenance"]
    else:
        if reader == "all_ranks":
            (tmp_path / "trial.rank1.jsonl").write_text(json.dumps(dict(rows[0], rank=1)) + "\n")
        opened = compare.open_run("trial", source=tmp_path)
        assert opened["last_step"] == 1
        assert bool(opened["read_from"].get("all_ranks")) == (reader == "all_ranks")
        summary = opened["provenance"]
    facts = summary["setup_provenance"]
    assert facts["current"]["attempt"] == c
    assert facts["comparisons"] == [] and facts["earlier_incomplete"]


@pytest.mark.parametrize("reader", ["report", "compare", "all_ranks"])
def test_stored_setup_uses_the_servers_order_while_parts_stay_closed(tmp_path, reader):
    from tensorquill import compare, evidence_report_store
    from test_stored_judgment_report import A1, A2, NOW, finished, make_case, rank_folder, rows, stored_report

    folder = make_case(tmp_path, "current")
    start(tmp_path, {"dirty": False}, run=folder.name)
    doc, _ = start(tmp_path, {"dirty": False}, run=folder.name, start_step=1)
    setup = doc["setup_provenance"]
    setup["earlier"][0]["attempt"] = A1
    setup["current"]["attempt"] = A2
    if reader == "all_ranks":
        doc["world_size"] = 2
        records = rows(folder.name, 1, A2, 12000, 12480)
        rank_folder(folder, 1, [(A2, 12000, 12480)],
                    stored_report(records, attempt=A2, last_step=12480), order=[A2, A1])
        status = json.loads((folder / "watchdog.json").read_bytes())
        status["world_size"] = 2
        status["ranks"].append(finished(1, A2, 12480))
        (folder / "watchdog.json").write_text(json.dumps(status))
    (folder / "run.json").write_text(json.dumps(doc))
    order = folder / "rank=0" / "attempts.json"

    def read():
        if reader == "report":
            report, _ = evidence_report_store._store_document(folder, generated_at_utc=NOW)
        else:
            report = compare.open_run(folder.name, source=tmp_path / "store", read_parts=False)
            assert bool(report["read_from"].get("all_ranks")) == (reader == "all_ranks")
            assert report["last_step"] == 12480
        return report["provenance"]["setup_provenance"]

    assert read()["comparisons"][0]["fields"]["dirty"] == "same"
    order.write_text(json.dumps({"attempts": [{"attempt": a, "by": "rows"} for a in (A1, 0, A2)]}))
    gap = read()
    assert gap["current"]["attempt"] == A2
    assert gap["comparisons"] == [] and gap["earlier_incomplete"]
    if reader == "report":
        order.write_text(json.dumps({"attempts": [{"attempt": A2}, {"attempt": A1}]}))
        stale = read()
        assert stale["current"]["reason_code"] == "not_current"
        assert stale["earlier"][-1]["attempt"] == A2 and stale["comparisons"] == []
        for fallback in ('{"attempts":[{"attempt":1},{"attempt":1}]}', 'invalid'):
            order.write_text(fallback)
            unreliable = read()
            assert unreliable["earlier_incomplete"] and unreliable["comparisons"] == []
            assert unreliable["current"]["attempt"] == A2


@pytest.mark.parametrize("reader", ["file", "folder", "compare"])
def test_conflicting_files_cannot_verify_setup_order_by_attempt_number(tmp_path, reader):
    from tensorquill import compare, evidence_report, evidence_report_runs

    start(tmp_path, {"dirty": False})
    _, latest = start(tmp_path, {"dirty": True}, start_step=1)
    path, other = tmp_path / "trial.rank0.jsonl", tmp_path / "other.jsonl"
    rows = tq.load_records(path, all_attempts=True)
    now = "2026-12-28T19:00:00Z"

    def read(records):
        other.write_text("".join(json.dumps(dict(row, step=row["step"] + 2)) + "\n" for row in records))
        if reader == "file":
            report, _ = evidence_report._rank_file_report(path, generated_at_utc=now, more=(other,))
        elif reader == "folder":
            run, runs = evidence_report_runs._choose(tmp_path, "trial")
            report, _ = evidence_report_runs._folder_report(tmp_path, run, runs, generated_at_utc=now)
        else:
            report = compare.open_run("trial", source=tmp_path)
        return report["provenance"]["setup_provenance"]

    assert read(rows)["comparisons"][0]["fields"]["dirty"] == "changed"
    fallback = read(reversed(rows))
    assert fallback["current"]["attempt"] == latest
    assert fallback["comparisons"] == [] and fallback["earlier_incomplete"]


def test_a_rank_with_only_scalar_rows_can_disprove_current_setup(tmp_path):
    from tensorquill import compare, evidence_report_runs

    path = tmp_path / "trial.rank0.jsonl"
    _, a = start(tmp_path, {"dirty": False})
    row = tq.load_records(path)[0]
    (tmp_path / "trial.rank1.jsonl").write_text(json.dumps(dict(row, rank=1)) + "\n")
    path.write_text("".join(json.dumps({"schema_version": 2, "record": "scalars", "run_id": "trial", "rank": 0,
                                        "attempt": attempt, "step": 20, "seq": 0, "scalars": {"x": 1}}) + "\n"
                            for attempt in (a, a + 1)))
    opened = compare.open_run("trial", source=tmp_path)
    assert opened["last_step"] == 0
    run, runs = evidence_report_runs._choose(tmp_path, "trial")
    report, _ = evidence_report_runs._folder_report(tmp_path, run, runs, generated_at_utc="2026-12-28T19:00:00Z")
    for result in (opened, report):
        setup = result["provenance"]["setup_provenance"]
        assert setup["current"]["reason_code"] == "not_current"
        assert setup["earlier"][-1]["attempt"] == a


def test_a_gap_can_interrupt_any_boundary_between_its_observed_neighbors(tmp_path):
    for step in range(5):
        doc, _ = start(tmp_path, {"dirty": True}, start_step=step)
    rows = tq.load_records(tmp_path / "trial.rank0.jsonl", all_attempts=True)
    a, b, c, d, e = (r["attempt"] for r in rows)
    extra = {"schema_version": 2, "record": "scalars", "rank": 0, "run_id": "trial",
             "attempt": 0, "step": 200, "seq": 0, "scalars": {"x": 1}}

    def pairs(observed):
        facts = provenance_summary(doc, iter(observed))["setup_provenance"]
        return [(item["before"], item["after"]) for item in facts["comparisons"]]

    assert pairs([rows[0], rows[3], rows[4]]) == [(a, b), (b, c), (c, d), (d, e)]
    assert pairs([rows[0], extra, rows[3], rows[4]]) == [(d, e)]
    assert pairs([rows[0], rows[1], extra, rows[4]]) == [(a, b)]


def test_named_and_unnamed_attempts_never_share_setup_history(tmp_path):
    doc, a = start(tmp_path, {"dirty": False})
    row = tq.load_records(tmp_path / "trial.rank0.jsonl")[0]
    scalar = {"schema_version": 2, "record": "scalars", "rank": 0, "attempt": a + 1,
              "step": 10, "seq": 0, "scalars": {"loss": 1}}
    legacy = dict(doc)
    legacy.pop("run_id")
    unnamed = dict(row)
    unnamed.pop("run_id")
    for other in (scalar, dict(scalar, run_id=None), dict(scalar, run_id=11), dict(scalar, run_id="")):
        named = provenance_summary(doc, [row, other])["setup_provenance"]
        assert named["current"]["attempt"] == a
        stale = provenance_summary(legacy, [unnamed, other])["setup_provenance"]
        assert stale["current"]["reason_code"] == "not_current"
    local = provenance_summary(legacy, [unnamed, dict(scalar, run_id="trial")])["setup_provenance"]
    assert local["current"]["attempt"] == a


@pytest.mark.parametrize("other_rank", [False, True])
@pytest.mark.parametrize("layout", ["single", "supplement", "competing"])
def test_scalar_only_setup_survives_the_no_training_refusal(tmp_path, layout, other_rank):
    from tensorquill import compare, evidence_report_runs
    from tensorquill.runs_find import RunLookupError

    path = tmp_path / "trial.rank0.jsonl"
    _, a = start(tmp_path, {"dirty": False})
    _, b = start(tmp_path, {"dirty": True}, start_step=1)
    if other_rank:
        row = tq.load_records(path)[0]
        (tmp_path / "trial.rank1.jsonl").write_text(json.dumps(dict(row, rank=1)) + "\n")

    def scalar(attempt, ts):
        return json.dumps({"schema_version": 2, "record": "scalars", "run_id": "trial", "rank": 0,
                           "attempt": attempt, "step": 20, "seq": 0, "ts": ts, "scalars": {"x": 1}}) + "\n"

    last = scalar(b + 1, 3.0)
    path.write_text(scalar(a, 1.0) + scalar(b, 2.0) + (last if layout == "single" else ""))
    if layout != "single":
        extra = "trial.rank0.234.jsonl" if layout == "competing" else "more.jsonl"
        (tmp_path / extra).write_text(last)
    run, runs = evidence_report_runs._choose(tmp_path, "trial")
    report, _ = evidence_report_runs._folder_report(tmp_path, run, runs, generated_at_utc="2026-12-28T19:00:00Z")
    assert report["progress"]["freshness"]["judged_to_step"] == (0 if other_rank else None)
    readers = [report]
    if layout == "competing" or not other_rank:
        with pytest.raises(RunLookupError):
            compare.open_run("trial", source=tmp_path)
    else:
        opened = compare.open_run("trial", source=tmp_path)
        assert opened["last_step"] == 0
        readers.append(opened)
    for result in readers:
        setup = result["provenance"]["setup_provenance"]
        assert setup["current"]["reason_code"] == ("not_checked" if layout == "competing" else "not_current")
        assert setup["earlier"][-1]["attempt"] == b and setup["earlier_incomplete"]
        if layout == "competing":
            assert not setup["comparisons"]
        else:
            assert [(x["before"], x["after"]) for x in setup["comparisons"]] == [(a, b)]


@pytest.mark.parametrize("family", ["part", "scalars"])
def test_unlisted_parts_cannot_confirm_current_setup_even_when_parts_stay_closed(tmp_path, family):
    from tensorquill import compare, evidence_report_store, evidence_status, mcp_server, mcp_summary
    from test_stored_judgment_report import A1, A2, NOW, make_case

    folder = make_case(tmp_path, "current")
    rank = folder / "rank=0"
    start(tmp_path, {"dirty": False}, run=folder.name)
    doc, _ = start(tmp_path, {"dirty": False}, run=folder.name, start_step=1)
    setup = doc["setup_provenance"]
    setup["earlier"][0]["attempt"] = A1
    setup["current"]["attempt"] = A2
    (folder / "run.json").write_text(json.dumps(doc))
    middle = A1 + 1
    target = rank / f"attempt={middle}"
    target.mkdir()

    def readers():
        report, _ = evidence_report_store._store_document(folder, generated_at_utc=NOW)
        opened = compare.open_run(folder.name, source=tmp_path / "store", read_parts=False)
        assert opened["last_step"] == 12480
        assert report["progress"]["judged_place"] == {"attempt": A2, "step": 12480}
        summary = mcp_summary.get_run_summary(mcp_server.Source(folder), {"include_provenance": True})
        return [result["provenance"]["setup_provenance"] for result in (report, opened, summary)]

    for facts in readers():
        assert facts["comparisons"][0]["fields"]["dirty"] == "same"
    if family == "part":
        incidents = rank / "incidents.json"
        report = json.loads(incidents.read_bytes())
        report["training_parts"] = 3
        incidents.write_text(json.dumps(report))
    (target / f"{family}-0-0.parquet").write_bytes(b"closed")
    assert evidence_status.read_server_report(rank)["state"] == "current"
    for facts in readers():
        assert facts["current"]["reason_code"] == "not_checked"
        assert facts["earlier"][-1]["attempt"] == A2 and facts["earlier_incomplete"]
        assert not facts["comparisons"]
    (rank / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": n} for n in (A1, middle, A2)]}))
    for facts in readers():
        assert facts["current"]["attempt"] == A2 and facts["earlier_incomplete"]
        assert not facts["comparisons"]


def test_a_supplied_store_order_cannot_hide_observed_starts(tmp_path):
    _, a = start(tmp_path, {"dirty": True})
    doc, c = start(tmp_path, {"dirty": True}, start_step=1)
    first, last = tq.load_records(tmp_path / "trial.rank0.jsonl", all_attempts=True)
    middle = dict(first, attempt=c + 1)
    for rank in (1, 0):
        rows = iter([first, dict(middle, rank=rank), last])
        facts = provenance_summary(doc, rows, source_kind="store", setup_order=[a, c])["setup_provenance"]
        if rank == 1:
            assert facts["comparisons"][0]["fields"]["dirty"] == "same"
        else:
            assert facts["current"]["reason_code"] == "not_checked"
            assert not facts["comparisons"] and facts["earlier_incomplete"]


def test_a_filename_does_not_assign_legacy_rows_to_a_named_setup(tmp_path):
    from tensorquill import evidence_report

    doc, a = start(tmp_path, {"dirty": False})
    path = tmp_path / "trial.rank0.jsonl"
    manifest_path = tmp_path / "trial.run.json"
    row = tq.load_records(path)[0]
    scalar = {"schema_version": 2, "record": "scalars", "run_id": "trial", "rank": 0,
              "step": 10, "seq": 0, "attempt": a + 1, "scalars": {"x": 1}}

    def report(rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        result, _ = evidence_report._rank_file_report(path, generated_at_utc="2026-12-28T19:00:00Z")
        return result["provenance"]["setup_provenance"]

    assert report([])["current"]["attempt"] == a
    assert report([row, scalar])["current"]["reason_code"] == "not_current"
    row.pop("run_id")
    scalar.pop("run_id")
    assert report([row, scalar])["reason_code"] == "manifest_missing"
    assert provenance_summary(doc, [row, scalar])["setup_provenance"]["current"]["attempt"] == a
    doc.pop("run_id")
    manifest_path.write_text(json.dumps(doc))
    assert report([row, scalar])["reason_code"] == "manifest_missing"
    assert provenance_summary(doc, [row, scalar])["setup_provenance"]["current"]["reason_code"] == "not_current"


@pytest.mark.parametrize("reader", ["folder", "local_compare", "store", "store_compare"])
def test_a_selected_named_run_cannot_displace_an_unnamed_manifest_start(tmp_path, reader):
    from tensorquill import compare, evidence_report_runs, evidence_report_store
    from test_stored_judgment_report import A1, NOW, make_case

    if reader.startswith("store"):
        run = make_case(tmp_path, "current")
        name = run.name
        doc, _ = start(tmp_path, {"dirty": False}, run=name)
        doc["setup_provenance"]["current"]["attempt"] = A1
        setup = run / "run.json"
        a = A1
    else:
        doc, a = start(tmp_path, {"dirty": False})
        setup = tmp_path / "trial.run.json"
        with (tmp_path / "trial.rank0.jsonl").open("a") as stream:
            stream.write(json.dumps({"schema_version": 2, "record": "scalars", "run_id": "trial",
                                     "rank": 0, "attempt": a + 1, "step": 20, "seq": 0, "scalars": {"x": 1}}) + "\n")

    def read():
        if reader == "store":
            result, _ = evidence_report_store._store_document(run, generated_at_utc=NOW)
        elif reader == "store_compare":
            result = compare.open_run(name, source=tmp_path / "store", read_parts=False)
        elif reader == "folder":
            selected, runs = evidence_report_runs._choose(tmp_path, "trial")
            result, _ = evidence_report_runs._folder_report(tmp_path, selected, runs, generated_at_utc=NOW)
        else:
            result = compare.open_run("trial", source=tmp_path)
        return result["provenance"]["setup_provenance"]["current"]

    setup.write_text(json.dumps(doc))
    assert read()["reason_code"] == "not_current"
    doc.pop("run_id")
    setup.write_text(json.dumps(doc))
    assert read()["attempt"] == a


@pytest.mark.parametrize("layout", ["training", "mixed", "scalars"])
@pytest.mark.parametrize("reader", ["file", "folder", "all_ranks"])
def test_copied_rows_preserve_each_files_setup_order(tmp_path, reader, layout):
    from tensorquill import compare, evidence_report, evidence_report_runs

    path = tmp_path / "trial.rank0.jsonl"
    other = tmp_path / "z-more.jsonl"
    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    first, last = tq.load_records(path, all_attempts=True)
    if reader == "all_ranks":
        (tmp_path / "trial.rank1.jsonl").write_text(json.dumps(dict(first, rank=1)) + "\n")
    scalar = {"schema_version": 2, "record": "scalars", "run_id": "trial", "rank": 0,
              "step": 20, "seq": 0, "scalars": {"x": 1}}
    left = dict(scalar if layout == "scalars" else first, attempt=a, ts=1.)
    right = dict(scalar if layout == "scalars" else last, attempt=c, ts=2.)
    middle = dict(dict(last, step=7) if layout == "training" else scalar, attempt=c + 1, ts=3.)
    now = "2026-12-28T19:00:00Z"

    def read(supplement, primary=(left, right)):
        for file, rows in ((path, primary), (other, supplement)):
            file.write_text("".join(json.dumps(row) + "\n" for row in rows))
        if reader == "file":
            result, _ = evidence_report._rank_file_report(path, rank=0, generated_at_utc=now, more=(other,))
        elif reader == "folder":
            selected, runs = evidence_report_runs._choose(tmp_path, "trial")
            result, _ = evidence_report_runs._folder_report(tmp_path, selected, runs, generated_at_utc=now)
        else:
            result = compare.open_run("trial", source=tmp_path)
            assert result["read_from"]["all_ranks"]
        return result["provenance"]["setup_provenance"]

    copied = read([left, right])
    assert copied["comparisons"][0]["fields"]["dirty"] == "changed"
    assert copied["current"]["attempt"] == c
    for setup in (read([left, middle, right]), read([middle, right], [left, middle]), read([right, left])):
        assert setup["current"]["attempt"] == c
        assert not setup["comparisons"] and setup["earlier_incomplete"]


def test_compare_keeps_copied_setup_anchors_separate_from_the_training_merge(tmp_path):
    from tensorquill import compare

    path = tmp_path / "trial.rank0.jsonl"
    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    first, last = tq.load_records(path, all_attempts=True)
    middle = dict(last, step=7, attempt=c + 1, ts=last["ts"] + 1)
    other = tmp_path / "z-more.jsonl"
    other.write_text("".join(json.dumps(r) + "\n" for r in [first, middle, last]))
    for rank in (None, 0):
        opened = compare.open_run("trial", source=tmp_path, rank=rank)
        assert opened["last_step"] == 7
        setup = opened["provenance"]["setup_provenance"]
        assert setup["current"]["attempt"] == c
        assert setup["earlier"][0]["attempt"] == a
        assert not setup["comparisons"] and setup["earlier_incomplete"]


def test_stored_observations_must_follow_the_verified_order_even_with_missing_starts(tmp_path):
    ids = []
    for step in range(3):
        doc, attempt = start(tmp_path, {"dirty": bool(step)}, start_step=step)
        ids.append(attempt)
    a, b, c = tq.load_records(tmp_path / "trial.rank0.jsonl", all_attempts=True)
    first, middle, latest = ids

    def facts(rows):
        return provenance_summary(doc, iter(rows), source_kind="store", setup_order=ids)["setup_provenance"]

    for rows in ([], [a], [c], [a, c], [a, b, c], [a, b, a, c]):
        valid = facts(rows)
        assert valid["current"]["attempt"] == latest
        assert [(item["before"], item["after"]) for item in valid["comparisons"]] == [
            (first, middle), (middle, latest)]
    for rows in ([c, a], [b, a, c], [a, c, b], [c, dict(a, seq=0)]):
        disputed = facts(rows)
        assert disputed["current"]["reason_code"] == "not_checked"
        assert disputed["earlier"][-1]["attempt"] == latest
        assert disputed["earlier_incomplete"] and not disputed["comparisons"]


def test_a_recomputed_scalar_span_can_disprove_the_training_rows_setup_order(tmp_path, monkeypatch):
    from tensorquill import evidence_records, evidence_report_store
    from test_stored_judgment_report import A1, A2, NOW, make_case, rows

    folder = make_case(tmp_path, "current")
    start(tmp_path, {"dirty": False}, run=folder.name)
    doc, _ = start(tmp_path, {"dirty": True}, run=folder.name, start_step=1)
    setup = doc["setup_provenance"]
    setup["earlier"][0]["attempt"] = A1
    setup["current"]["attempt"] = A2
    (folder / "run.json").write_text(json.dumps(doc))
    training = rows(folder.name, 0, A2, 12000, 12480)
    scalar = {"schema_version": 2, "record": "scalars", "run_id": folder.name, "rank": 0,
              "step": 20000, "seq": 0, "attempt": A1, "scalars": {"x": 1}}

    def read(decoded):
        # Supply decoded rows at the Parquet boundary, keeping the real report and training judge.
        def ordered(path, rank, orders, *, scalars, score_gaps=None):
            assert path == folder / "rank=0" and rank == 0 and scalars
            return decoded

        monkeypatch.setattr(evidence_records, "_ordered_records", ordered)
        reading = evidence_report_store._one_reading(folder, True)
        report = evidence_report_store._document(folder, None, reading, NOW, [], True)
        assert report["progress"]["judged_place"] == {"attempt": A2, "step": 12480}
        assert [span["attempt"] for span in report["attempts"]] == list(dict.fromkeys(r["attempt"] for r in decoded))
        return report["provenance"]["setup_provenance"]

    assert read([scalar, *training])["comparisons"][0]["fields"]["dirty"] == "changed"
    conflict = read([*training, scalar])
    assert conflict["current"]["reason_code"] == "not_checked"
    assert conflict["earlier_incomplete"] and not conflict["comparisons"]


def test_a_requested_peer_rank_falls_back_to_the_single_rank_with_its_setup(tmp_path):
    from tensorquill import compare

    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    path = tmp_path / "trial.rank0.jsonl"
    copy = tmp_path / "z-copy.jsonl"
    left, right = tq.load_records(path, all_attempts=True)
    for number in (0, 1):
        peer = dict(left, run_id="two", rank=number)
        (tmp_path / f"two.rank{number}.jsonl").write_text(json.dumps(peer) + "\n")
    middle = dict(right, attempt=c + 1, step=7, ts=right["ts"] + 1)
    for records in ([left, right], [left, middle, right], [left, right]):
        copy.write_text("".join(json.dumps(r) + "\n" for r in records))
        expected = [(a, c)] if len(records) == 2 else []
        for requested in (0, 1):
            opened = compare.open_run("trial", source=tmp_path, rank=requested)
            assert opened["read_from"]["rank"] == 0
            result = tq.compare_runs("trial", "two", source=tmp_path, rank=requested)
            assert [item["read_from"]["rank"] for item in result["runs"]] == [0, requested]
            for provenance in (opened["provenance"], result["setup"]["provenance"]["A"]):
                history = provenance["setup_provenance"]
                assert history["current"]["attempt"] == c
                assert [(item["before"], item["after"]) for item in history["comparisons"]] == expected


@pytest.mark.parametrize("peer_first", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
def test_shared_supplement_preserves_rank_zero_setup_independently_of_training_ownership(tmp_path, peer_first, scalar):
    from tensorquill import compare, evidence_report, evidence_report_runs

    start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    path = tmp_path / "trial.rank0.jsonl"
    left, right = tq.load_records(path, all_attempts=True)
    peer = dict(left, rank=1)
    (tmp_path / "trial.rank1.jsonl").write_text(json.dumps(peer) + "\n")
    extra = tmp_path / "z-extra.jsonl"
    middle = dict(right, attempt=c + 1, step=7, ts=right["ts"] + 1)
    if scalar:
        middle = {"schema_version": 2, "record": "scalars", "run_id": "trial", "rank": 0,
                  "step": 20, "seq": 0, "attempt": c + 1, "ts": right["ts"] + 1, "scalars": {"x": 1}}
    zero = [left, middle, right]
    rows = [peer, *zero] if peer_first else [*zero, peer]
    extra.write_text("".join(json.dumps(r) + "\n" for r in rows))
    run, runs = evidence_report_runs._choose(tmp_path, "trial")
    now = "2026-12-28T19:00:00Z"
    folder, _ = evidence_report_runs._folder_report(tmp_path, run, runs, generated_at_utc=now)
    selected, _ = evidence_report._rank_file_report(path, rank=0, more=(extra,), generated_at_utc=now)
    opened = compare.open_run("trial", source=tmp_path)
    zero_rank = compare.open_run("trial", source=tmp_path, rank=0)
    (tmp_path / "two.rank0.jsonl").write_text(json.dumps(dict(left, run_id="two")) + "\n")
    pair = tq.compare_runs("trial", "two", source=tmp_path, rank=0)
    for facts in (folder["provenance"], selected["provenance"], opened["provenance"], zero_rank["provenance"],
                  pair["setup"]["provenance"]["A"]):
        history = facts["setup_provenance"]
        assert history["current"]["attempt"] == c
        assert not history["comparisons"] and history["earlier_incomplete"]
    one = compare.open_run("trial", source=tmp_path, rank=1)
    assert one["read_from"]["rank"] == 1
    assert one["provenance"]["setup_provenance"]["comparisons"][0]["fields"]["dirty"] == "changed"


def test_unselected_scalar_ranks_do_not_mask_or_supply_rank_zero_history(tmp_path):
    from tensorquill import evidence_report

    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    path = tmp_path / "trial.rank0.jsonl"

    def scalar(rank, attempt):
        return json.dumps({"schema_version": 2, "record": "scalars", "run_id": "trial", "rank": rank,
                           "step": 20, "seq": 0, "attempt": attempt, "scalars": {"x": 1}}) + "\n"

    for gap in (False, True):
        path.write_text(scalar(1, c) + scalar(0, a) + (scalar(0, c + 1) if gap else "") + scalar(0, c) + scalar(1, a))
        for rank in (None, 0, 1):
            report, _ = evidence_report._rank_file_report(path, rank=rank, generated_at_utc="2026-12-28T19:00:00Z")
            assert report["progress"]["judged_place"]["step"] is None
            setup = report["provenance"]["setup_provenance"]
            assert setup["current"]["attempt"] == c
            assert bool(setup["comparisons"]) == (not gap or rank == 1)


def test_setup_uses_the_first_timestamp_per_file_and_recovers_from_an_unknown_timestamp(tmp_path):
    from tensorquill import evidence_report

    start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    path = tmp_path / "trial.rank0.jsonl"
    first, last = tq.load_records(path, all_attempts=True)
    extra = tmp_path / "late.jsonl"
    extra.write_text(json.dumps(dict(last, ts=2.0)) + "\n")
    for stamp in (1.0, None, 2.0, {"value": 1}, 1.0):
        rows = [dict(first, ts=stamp), dict(first, ts=3.0, step=4)]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report, _ = evidence_report._rank_file_report(path, rank=0, more=(extra,), generated_at_utc="2026-12-28T19:00:00Z")
        setup = report["provenance"]["setup_provenance"]
        assert setup["current"]["attempt"] == c
        assert bool(setup["comparisons"]) == (stamp == 1.0)


def test_retried_setup_uses_only_the_surviving_file_membership(tmp_path, monkeypatch):
    from tensorquill import evidence_report_runs

    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    path = tmp_path / "trial.rank0.jsonl"
    extra = tmp_path / "z-extra.jsonl"
    first, last = tq.load_records(path, all_attempts=True)
    rows = [first, dict(last, step=7, attempt=c + 1), last]
    extra.write_text("".join(json.dumps(r) + "\n" for r in rows))
    run, runs = evidence_report_runs._choose(tmp_path, "trial")
    read = evidence_report_runs._one_reading

    def remove_copy_after_read(*args, **kwargs):
        result = read(*args, **kwargs)
        extra.unlink(missing_ok=True)
        return result

    monkeypatch.setattr(evidence_report_runs, "_one_reading", remove_copy_after_read)
    report, changes = evidence_report_runs._folder_report(tmp_path, run, runs, generated_at_utc="2026-12-28T19:00:00Z")
    assert not changes
    setup = report["provenance"]["setup_provenance"]
    assert setup["current"]["attempt"] == c
    assert [(pair["before"], pair["after"]) for pair in setup["comparisons"]] == [(a, c)]


@pytest.mark.parametrize("peer", [True, False])
def test_unjudged_primary_keeps_setup_from_readable_supplements(tmp_path, monkeypatch, peer):
    from tensorquill import evidence_report_runs
    from test_selected_run_report import _refuse_reading

    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    path = tmp_path / "trial.rank0.jsonl"
    first, last = tq.load_records(path, all_attempts=True)
    others = [dict(first, rank=1)] if peer else []
    if peer:
        (tmp_path / "trial.rank1.jsonl").write_text(json.dumps(others[0]) + "\n")
    extra = tmp_path / "z-other.jsonl"
    _refuse_reading(monkeypatch, path.name)
    middle = dict(last, attempt=c + 1, step=7)
    scalar = {"schema_version": 2, "record": "scalars", "run_id": "trial", "rank": 0,
              "step": 20, "seq": 0, "attempt": c + 1, "scalars": {"x": 1}}
    for gap in ([], [middle], [scalar], []):
        extra.write_text("".join(json.dumps(r) + "\n" for r in [*others, first, *gap, last]))
        run, runs = evidence_report_runs._choose(tmp_path, "trial")
        report, _ = evidence_report_runs._folder_report(
            tmp_path, run, runs, generated_at_utc="2026-12-28T19:00:00Z")
        assert report["scope"]["rank_states"][0]["state"] == "not_read"
        assert 0 not in report["scope"]["ranks_covered"]
        history = report["provenance"]["setup_provenance"]
        assert history["current"]["attempt"] == c
        expected = [] if gap else [(a, c)]
        assert [(item["before"], item["after"]) for item in history["comparisons"]] == expected


@pytest.mark.parametrize("prefix", ["", '{"torn":\n', '{"run_id":"other"}\n'], ids=["whole", "torn", "invalid"])
def test_selected_zero_uses_only_matching_setup_rows_after_a_peer(tmp_path, prefix):
    from tensorquill import compare

    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    path = tmp_path / "trial.rank0.jsonl"
    first, last = tq.load_records(path, all_attempts=True)
    peer = dict(first, rank=1)
    extra = tmp_path / "a-more.jsonl"
    for run in ("other", "trial", "other"):
        middle = dict(last, run_id=run, attempt=c + 1, step=7)
        invalid = dict(last, rank=False, attempt=c + 2)
        contents = prefix + "".join(json.dumps(r) + "\n" for r in [peer, first, middle, last, invalid])
        extra.write_text(contents)
        if not prefix.startswith('{"torn"'):
            from tensorquill.identity import MalformedRecordError
            with pytest.raises(MalformedRecordError):
                compare.open_run("trial", source=tmp_path, rank=0)
            extra.write_text('{"rank":1,"step":0}\n' + contents)
        selected = compare.open_run("trial", source=tmp_path, rank=0)
        assert selected["last_step"] == 1
        history = selected["provenance"]["setup_provenance"]
        assert history["current"]["attempt"] == c
        expected = [] if run == "trial" else [(a, c)]
        assert [(item["before"], item["after"]) for item in history["comparisons"]] == expected
        explicit = compare.open_run(path, rank=0)["provenance"]["setup_provenance"]
        assert explicit["comparisons"][0]["fields"]["dirty"] == "changed"


@pytest.mark.parametrize("scalar", [False, True])
def test_plain_file_setup_belongs_to_each_recorded_run(tmp_path, scalar):
    import gzip
    from tensorquill import compare

    rows = []
    for name in ("trial", "two"):
        start(tmp_path, {"dirty": False}, run=name)
        _, c = start(tmp_path, {"dirty": True}, run=name, start_step=1)
        left, right = tq.load_records(tmp_path / f"{name}.rank0.jsonl", all_attempts=True)
        (tmp_path / f"{name}.rank1.jsonl").write_text(json.dumps(dict(left, rank=1)) + "\n")
        gap = dict(right, step=7, attempt=c + 1)
        if scalar:
            gap = {"schema_version": 2, "record": "scalars", "run_id": name,
                   "step": 20, "seq": 0, "attempt": c + 1, "scalars": {"x": 1}}
        rows.append((left, gap, right))
    outsider = dict(left, run_id="other", rank=1)
    extra = tmp_path / "elsewhere.jsonl.gz"
    for changed in (None, 0, 1, None):
        records = [outsider]
        for index, (first, middle, last) in enumerate(rows):
            records.extend([first, middle, last] if index == changed else [first, last])
        encoded = "".join(json.dumps(r) + "\n" for r in records).encode()
        extra.write_bytes(gzip.compress(encoded))
        with pytest.raises(ValueError, match="more than one run"):
            tq.compare_runs("trial", "two", source=tmp_path, rank=0)
        # No known training owner. Setup still uses only each run's own validated rows.
        extra.write_bytes(gzip.compress(b'{"step":0,"rank":1}\n' + encoded))
        for rank in (None, 0, 1):
            pair = tq.compare_runs("trial", "two", source=tmp_path, rank=rank)["setup"]["provenance"]
            for index, (name, label) in enumerate((("trial", "A"), ("two", "B"))):
                one = compare.open_run(name, source=tmp_path, rank=rank)
                expected = [] if index == changed and rank != 1 else ["changed"]
                for facts in (one["provenance"], pair[label]):
                    history = facts["setup_provenance"]
                    assert history["current"]["attempt"] == rows[index][2]["attempt"]
                    assert [item["fields"]["dirty"] for item in history["comparisons"]] == expected


@pytest.mark.parametrize("layout", ["long", "unterminated", "compressed"])
def test_complete_scalar_starts_count_outside_the_listing_tail(tmp_path, layout):
    import gzip
    from tensorquill import compare, evidence_report_runs

    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    first, last = tq.load_records(tmp_path / "trial.rank0.jsonl", all_attempts=True)

    def point(n, ts):
        return {"schema_version": 2, "record": "scalars", "run_id": "trial", "rank": 0,
                "attempt": n, "seq": 0, "step": 20, "ts": ts, "scalars": {"x": 1}}

    middle = point(c + 1, (first["ts"] + last["ts"]) / 2)
    extra = tmp_path / ("extra.jsonl.gz" if layout == "compressed" else "extra.jsonl")
    outside = dict(middle, run_id="another", rank=1, scalars={"padding": "x" * 1024})
    tail = (json.dumps(outside) + "\n").encode() * 1024
    for gap in (False, True, False):
        if layout == "unterminated":
            data = json.dumps(middle).encode()
            extra.write_bytes(data if gap else data[:-1])
        else:
            points = [point(a, first["ts"]), *([middle] if gap else []), point(c, last["ts"])]
            data = "".join(json.dumps(p) + "\n" for p in points).encode()
            extra.write_bytes(gzip.compress(data) + gzip.compress(tail) if layout == "compressed" else data + tail)
        report, _ = evidence_report_runs._folder_report(
            tmp_path, *evidence_report_runs._choose(tmp_path, "trial"), generated_at_utc="2026-12-29T04:00:00Z")
        for result in (report, compare.open_run("trial", source=tmp_path, rank=0),
                       compare.open_run("trial", source=tmp_path)):
            setup = result["provenance"]["setup_provenance"]
            assert setup["current"]["attempt"] == c
            assert bool(setup["comparisons"]) == (not gap)


@pytest.mark.parametrize("named", [True, False])
def test_inferred_setup_prefers_plain_while_explicit_gzip_keeps_its_own_attempts(tmp_path, named):
    import gzip
    from tensorquill import compare, evidence_report_runs

    start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    path = tmp_path / "trial.rank0.jsonl"
    first, last = tq.load_records(path, all_attempts=True)
    later = dict(last, step=7, attempt=c + 1)
    plain = path if named else tmp_path / "extra.jsonl"
    twin = plain.with_suffix(".jsonl.gz")
    data = "".join(json.dumps(r) + "\n" for r in [first, last]).encode()
    twin.write_bytes(gzip.compress(data + (json.dumps(later) + "\n").encode()))
    for both in (True, False, True):
        if both:
            plain.write_bytes(data)
        else:
            plain.unlink()
        report, _ = evidence_report_runs._folder_report(
            tmp_path, *evidence_report_runs._choose(tmp_path, "trial"), generated_at_utc="2026-12-29T04:00:00Z")
        for result in (report, compare.open_run("trial", source=tmp_path, rank=0),
                       compare.open_run("trial", source=tmp_path)):
            current = result["provenance"]["setup_provenance"]["current"]
            assert current.get("attempt", current.get("reason_code")) == (c if both else "not_current")
        explicit = compare.open_run(twin, rank=0)
        assert explicit["last_step"] == 7
        assert explicit["provenance"]["setup_provenance"]["current"]["reason_code"] == "not_current"


@pytest.mark.parametrize("reader", ["selected", "folder"])
def test_setup_candidates_take_part_in_the_same_retry_and_output_guard(tmp_path, monkeypatch, reader):
    from argparse import ArgumentParser, Namespace
    from tensorquill import evidence_report, evidence_report_runs

    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    first, last = tq.load_records(tmp_path / "trial.rank0.jsonl", all_attempts=True)
    extra = tmp_path / "other.jsonl"
    outside = json.dumps(dict(first, run_id="outside", rank=1)) + "\n"
    point = {"schema_version": 2, "record": "scalars", "run_id": "trial", "rank": 0,
             "seq": 0, "attempt": c + 1, "step": 20, "ts": (first["ts"] + last["ts"]) / 2,
             "scalars": {"x": 1}}
    args = Namespace(input=tmp_path, run="trial", rank=0 if reader == "selected" else None,
                     flight_recorder=None, flight_recorder_prefix=None, traincheck=None)
    module, method = ((evidence_report, "_rank_file_read") if reader == "selected"
                      else (evidence_report_runs, "_one_reading"))
    read = getattr(module, method)
    for change in ("appears", "replaced", "twice", "leaves"):
        extra.unlink(missing_ok=True)
        if change != "appears":
            extra.write_text(outside)
        events = []

        def moving(*values, **options):
            result = read(*values, **options)
            if not events or change == "twice":
                if change == "leaves":
                    extra.unlink()
                else:
                    replacement = tmp_path / "new"
                    replacement.write_text(outside + (json.dumps(point) if change != "twice" else " " * len(events)))
                    replacement.replace(extra)
            events.append(1)
            return result

        monkeypatch.setattr(module, method, moving)
        report, changed, _, protected = evidence_report_runs._from_folder(
            args, ArgumentParser(), "2026-12-29T04:00:00Z")
        assert len(events) == 2
        assert changed == ([extra.name] if change == "twice" else [])
        if change != "leaves":
            assert extra in protected
        history = report["provenance"]["setup_provenance"]
        expected = [(a, c)] if change == "leaves" else []
        assert [(item["before"], item["after"]) for item in history["comparisons"]] == expected
        if change == "twice":
            assert history["earlier_incomplete"]


def test_failed_owner_check_cannot_reopen_a_shared_file_for_setup(tmp_path, monkeypatch):
    from tensorquill import compare, evidence_report_runs, runs_find
    from test_selected_run_report import _refuse_reading

    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    first, last = tq.load_records(tmp_path / "trial.rank0.jsonl", all_attempts=True)
    extra = tmp_path / "restart.jsonl"
    records = [dict(first, run_id="outside", rank=1), first, dict(last, attempt=c + 1, step=7), last]
    extra.write_text("".join(json.dumps(row) + "\n" for row in records))
    observed = runs_find._recorded

    def lost(path, *, receipt=None):
        with monkeypatch.context() as patch:
            _refuse_reading(patch, extra.name)
            return observed(path, receipt=receipt)

    for failed in (False, True, False):
        for module in (runs_find, evidence_report_runs):
            monkeypatch.setattr(module, "_recorded", lost if failed else observed)
        folder, _ = evidence_report_runs._folder_report(
            tmp_path, *evidence_report_runs._choose(tmp_path, "trial"), generated_at_utc="2026-12-29T04:00:00Z")
        opened = compare.open_run("trial", source=tmp_path, rank=0)
        if failed:
            assert opened["evidence"]["run_state"]["state"] == "unknown"
            assert any(limit["reason"] == "not_read" for limit in folder["source_limitations"])
        for result in (opened, folder):
            setup = result["provenance"]["setup_provenance"]
            assert setup["current"]["attempt"] == c
            assert [(item["before"], item["after"]) for item in setup["comparisons"]] == ([(a, c)] if failed else [])


@pytest.mark.parametrize("primary", [False, True])
def test_selected_setup_uses_the_form_active_on_retry_even_if_training_keeps_its_input(tmp_path, monkeypatch, primary):
    import gzip
    from argparse import ArgumentParser, Namespace
    from tensorquill import evidence_report, evidence_report_runs

    _, a = start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    path = tmp_path / "trial.rank0.jsonl"
    first, last = tq.load_records(path, all_attempts=True)
    plain = path if primary else tmp_path / "extra.jsonl"
    if primary:
        plain.unlink()
    data = "".join(json.dumps(row) + "\n" for row in [first, last]).encode()
    stale = dict(last, step=7, attempt=c + 1)
    twin = plain.with_suffix(".jsonl.gz")
    twin.write_bytes(gzip.compress(data + (json.dumps(stale) + "\n").encode()))
    read = evidence_report._rank_file_read

    def restore_plain(*values, **options):
        result = read(*values, **options)
        if not plain.exists():
            plain.write_bytes(data)
        return result

    monkeypatch.setattr(evidence_report, "_rank_file_read", restore_plain)
    args = Namespace(input=tmp_path, run="trial", rank=0, flight_recorder=None,
                     flight_recorder_prefix=None, traincheck=None)
    report, changed, _, protected = evidence_report_runs._from_folder(
        args, ArgumentParser(), "2026-12-29T04:00:00Z")
    assert not changed and plain in protected and twin in protected
    assert report["progress"]["judged_place"] == {"step": 7, "attempt": c + 1}
    setup = report["provenance"]["setup_provenance"]
    assert setup["current"]["attempt"] == c
    assert [(item["before"], item["after"]) for item in setup["comparisons"]] == [(a, c)]


@pytest.mark.parametrize("reader", ["selected", "folder"])
def test_setup_published_during_a_report_uses_all_sources_on_retry(tmp_path, monkeypatch, reader):
    from argparse import ArgumentParser, Namespace
    from tensorquill import evidence_report, evidence_report_runs

    start(tmp_path, {"dirty": False})
    doc, c = start(tmp_path, {"dirty": True}, start_step=1)
    first, last = tq.load_records(tmp_path / "trial.rank0.jsonl", all_attempts=True)
    middle = {"schema_version": 2, "record": "scalars", "run_id": "trial", "rank": 0,
              "seq": 0, "attempt": c + 1, "step": 20, "ts": (first["ts"] + last["ts"]) / 2,
              "scalars": {"x": 1}}
    extra = tmp_path / "other.jsonl"
    sidecar = tmp_path / "trial.run.json"
    args = Namespace(input=tmp_path, run="trial", rank=0 if reader == "selected" else None,
                     flight_recorder=None, flight_recorder_prefix=None, traincheck=None)
    module, method = ((evidence_report, "_rank_file_read") if reader == "selected"
                      else (evidence_report_runs, "_one_reading"))
    read = getattr(module, method)

    def publish(*values, **options):
        result = read(*values, **options)
        if not extra.exists():
            extra.write_text(json.dumps(middle))
            sidecar.write_text(json.dumps(doc))
        return result

    monkeypatch.setattr(module, method, publish)
    for original in (None, {k: v for k, v in doc.items() if k != "setup_provenance"}):
        extra.unlink(missing_ok=True)
        if original is None:
            sidecar.unlink()
        else:
            sidecar.write_text(json.dumps(original))
        report, changed, _, protected = evidence_report_runs._from_folder(
            args, ArgumentParser(), "2026-12-29T05:00:00Z")
        assert not changed
        assert report["progress"]["judged_place"] == {"attempt": c, "step": 1}
        history = report["provenance"]["setup_provenance"]
        assert history["current"]["attempt"] == c
        assert history["comparisons"] == []
        assert extra in protected


def test_setup_only_visible_during_each_selected_read_cannot_certify_adjacency(tmp_path, monkeypatch):
    from argparse import ArgumentParser, Namespace
    from tensorquill import evidence_report, evidence_report_runs

    start(tmp_path, {"dirty": False})
    _, c = start(tmp_path, {"dirty": True}, start_step=1)
    first, last = tq.load_records(tmp_path / "trial.rank0.jsonl", all_attempts=True)
    middle = dict(last, attempt=c + 1, ts=(first["ts"] + last["ts"]) / 2)
    (tmp_path / "extra.jsonl").write_text(json.dumps(middle) + "\n")
    sidecar = tmp_path / "trial.run.json"
    contents = sidecar.read_bytes()
    sidecar.unlink()
    read = evidence_report._rank_file_read

    def transient(*values, **options):
        sidecar.write_bytes(contents)
        try:
            return read(*values, **options)
        finally:
            sidecar.unlink()

    monkeypatch.setattr(evidence_report, "_rank_file_read", transient)
    args = Namespace(input=tmp_path, run="trial", rank=0, flight_recorder=None,
                     flight_recorder_prefix=None, traincheck=None)
    report, changed, _, _ = evidence_report_runs._from_folder(
        args, ArgumentParser(), "2026-12-29T05:00:00Z")
    history = report["provenance"]["setup_provenance"]
    assert history["comparisons"] == []
    assert history["earlier_incomplete"]
    assert changed == [sidecar.name]


def test_selected_plain_file_tracks_the_known_runs_manifest_on_retry(tmp_path, monkeypatch):
    from argparse import ArgumentParser, Namespace
    from tensorquill import evidence_report, evidence_report_runs

    old, a = start(tmp_path, {"dirty": False})
    new, c = start(tmp_path, {"dirty": True}, start_step=1)
    (tmp_path / "trial.rank0.jsonl").rename(tmp_path / "plain.jsonl")
    sidecar = tmp_path / "trial.run.json"
    sidecar.write_text(json.dumps(old))
    read = evidence_report._rank_file_read

    def publish(*values, **options):
        result = read(*values, **options)
        if json.loads(sidecar.read_bytes()) == old:
            sidecar.write_text(json.dumps(new))
        return result

    monkeypatch.setattr(evidence_report, "_rank_file_read", publish)
    args = Namespace(input=tmp_path, run="trial", rank=0, flight_recorder=None,
                     flight_recorder_prefix=None, traincheck=None)
    report, changed, _, _ = evidence_report_runs._from_folder(
        args, ArgumentParser(), "2026-12-29T05:00:00Z")
    assert not changed
    history = report["provenance"]["setup_provenance"]
    assert history["current"]["attempt"] == c
    assert [(entry["before"], entry["after"]) for entry in history["comparisons"]] == [(a, c)]
