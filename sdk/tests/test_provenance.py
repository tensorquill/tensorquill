"""Setup facts come from the training run, including what it could not record."""

import json

import tensorquill as tq
from test_runs_compare import cli, local_run


def test_setup_summary_counts_fields_that_could_not_be_compared_once_across_runs(tmp_path):
    local_run(tmp_path, "old", config={})
    local_run(tmp_path, "partial", hardware={"accelerator": {"not_read": "CUDA is not initialized"}},
              capture={"layers": ["/home/PRIVATE"], "every": 2})
    local_run(tmp_path, "new", hardware={"accelerator": {"value": "H100"}}, capture={"every": 3})
    for names, differences in ((("old", "partial"), "0 differences"), (("old", "partial", "new"), "1 difference")):
        result = tq.compare_runs(*names, source=tmp_path)
        gaps = result["setup"]["not_comparable"]
        assert gaps["hardware.accelerator"] == {"A": "not_recorded_older_sdk", "B": "cuda_uninitialized"}
        assert gaps["capture.layers"]["B"] == "redacted_private_path"
        assert gaps["capture.every"] == {"A": "not_recorded_older_sdk"}
        line = f"1. Setup: {differences}, {len(gaps)} fields not comparable across all runs"
        assert line in result["summary"].splitlines()
        printed = cli("compare", *names, "--source", str(tmp_path), cwd=tmp_path)
        assert printed.returncode == 0, printed.stderr
        assert line in printed.stdout.splitlines()
        assert "PRIVATE" not in result["summary"] + printed.stdout + printed.stderr


def test_missing_and_legacy_manifests_never_borrow_the_reader_host(tmp_path, monkeypatch):
    import platform

    monkeypatch.setattr(platform, "python_version", lambda: "reader-python")
    monkeypatch.setenv("PATH", "")
    local_run(tmp_path, "old", torch_version=None, config_left_out=True)
    local_run(tmp_path, "missing")
    local_run(tmp_path, "incomplete", hardware={"accelerator": {"not_read": "CUDA is not initialized"}})
    setup = tq.compare_runs("old", "missing", "incomplete", source=tmp_path)["setup"]
    old, missing, incomplete = setup["provenance"].values()
    assert missing["versions"]["python_version"] == {
        "source": "manifest.python_version", "scope": "attempt", "observed_at": "init",
        "state": "unavailable", "reason_code": "manifest_missing",
    }
    assert missing["hardware"]["platform"]["reason_code"] == "manifest_missing"
    assert missing["versions"]["torch_version"]["state"] == "unavailable"
    assert old["versions"]["python_version"]["reason_code"] == "not_recorded_older_sdk"
    assert old["versions"]["torch_version"]["state"] == "unavailable"
    assert old["config"]["reason_code"] == "config_left_out_size_limit"
    assert old["git"]["reason_code"] == "not_collected_in_0_1_0"
    assert incomplete["hardware"]["accelerator"]["reason_code"] == "cuda_uninitialized"
    assert "reader-python" not in json.dumps(setup)
    assert "python_version" not in setup["same"] and "torch_version" not in setup["same"]
    assert "python_version" in setup["not_comparable"]
    assert setup["not_comparable"]["git"]["A"] == "not_collected_in_0_1_0"
    assert setup["no_manifest"] == ["B"]
    assert old["capture"]["mode"]["reason_code"] == "not_recorded_older_sdk"
    assert old["automatic_seeds"]["reason_code"] == "not_collected_in_0_1_0"

    # Missing reader selections, null hardware and absent config keys cannot imply equality.
    local_run(tmp_path, "earlier", readers={"router": []}, config={"option": None},
              hardware={"device_count": {"value": None}})
    local_run(tmp_path, "newer", readers={"router": [], "dataset": []},
              hardware={"device_count": {"value": None}})
    result = tq.compare_runs("earlier", "newer", source=tmp_path)
    assert "hardware.device_count" not in result["setup"]["same"]
    assert "readers" in result["setup"]["not_comparable"]
    assert [item["field"] for item in result["setup"]["differs"]] == ["config.option"]
    assert "config.option: A null, B not declared" in result["summary"]

    from tensorquill.manifest import build_manifest

    unsafe = "https://unit.test/device?sig=PRIVATE"
    for i, run in enumerate(("a", "b")):
        doc = build_manifest(run_id=run, run_id_source="explicit", name=run, project="/home/" + run,
                             group="x" * 254 + run)
        local_run(tmp_path, run, project=doc["project"], group=doc["group"], readers={"router": []},
                  capture={"reader_matches": {unsafe: ["custom"]}},
                  omissions_and_redactions=doc["omissions_and_redactions"],
                  numerical_settings={"settings": {unsafe: {"value": i}, "flag": {"value": i}},
                                      "earlier_starts": [{"settings": {unsafe: {"value": 9}}}]})
    result = tq.compare_runs("a", "b", source=tmp_path)
    assert "PRIVATE" not in json.dumps(result)
    assert result["setup"]["differs"] == [{"field": "numerical_settings.flag", "values": {"A": 0, "B": 1}}]
    for field, reason in (("readers", "not_recorded_older_sdk"), ("project", "redacted_private_path"),
                          ("group", "field_truncated_size_limit")):
        assert result["setup"]["not_comparable"][field] == {"A": reason, "B": reason}
        assert field not in result["setup"]["same"]
    assert "dataset" in result["setup"]["provenance"]["A"]["capture"]["readers"]["families_missing"]


def test_setup_distinguishes_observed_declared_redacted_and_truncated_values(tmp_path):
    digest = {"_tq_truncated": True, "type": "dict", "len": 128000, "sha256": "aa11bb22cc33dd44"}
    for changed, run in enumerate(("left", "right")):
        config = {"seed": 0, "value": 0 if changed else False, "empty": None, "git": {"commit": "abc"},
                  "source": "https://example.org/code?signature=SECRET", "secret": {"token": "SECRET"},
                  "model_path": "/Users/SECRET/model", "vocab": digest,
                  "another": dict(digest, sha256="dd44cc33bb22aa11") if changed else digest,
                  "longer": dict(digest, len=128000 + changed), "kind": dict(digest, type="list" if changed else "dict"),
                  "unknown": {"_tq_truncated": True, "type": "list", "len": 65536}}
        local_run(tmp_path, run, config=config, hardware={"accelerator": {"value": "A100" if changed else "H100"}},
                  readers={"dataset": [] if changed else ["custom"]}, capture={"every": 2 + changed, "layers": ["/home/SECRET"]},
                  python_version="3.12" if changed else "3.11", role="eval" if changed else "trainer",
                  earlier_attempts=[{"python_version": "3.10", "hardware": {"accelerator": {"value": "V100"}}}])
    result = tq.compare_runs("left", "right", source=tmp_path)
    assert "SECRET" not in json.dumps(result)
    setup = result["setup"]
    left = setup["provenance"]["A"]
    assert left["versions"]["python_version"]["value"] == "3.11"
    assert left["hardware"]["accelerator"]["value"] == "H100"
    assert left["hardware"]["attempt_drift"]["value"][0]["hardware"]["accelerator"]["value"] == "V100"
    assert left["git"]["state"] == left["config"]["state"] == "declared"
    assert left["config"]["value"]["empty"] is None
    assert type(left["config"]["value"]["seed"]) is int
    assert left["config"]["value"]["source"] == "https://example.org/code"
    assert left["config"]["value"]["model_path"] == {"_tq_redacted": "redacted_private_path"}
    assert left["capture"]["readers"]["value"]["dataset"] == ["custom"]
    assert setup["provenance"]["B"]["capture"]["readers"]["value"]["dataset"] == []
    assert {item["field"] for item in setup["differs"]} == {
        "hardware.accelerator", "python_version", "role", "readers", "capture.every", "config.another",
        "config.longer", "config.kind", "config.value"}
    assert setup["config_keys_same"] == ["empty", "git", "seed", "source", "vocab"]
    assert setup["not_comparable"]["config.model_path"] == {"A": "redacted_private_path", "B": "redacted_private_path"}
    assert setup["not_comparable"]["config.secret"]["B"] == "redacted_credential"
    assert setup["not_comparable"]["config.unknown"]["A"] == "field_truncated_size_limit"
    assert setup["not_comparable"]["capture.layers"]["A"] == "redacted_private_path"
    assert "capture.layers" not in setup["same"]
    assert "config.vocab" in result["summary"] and "sha256" in result["summary"]
    assert "config.model_path" in result["summary"] and "not comparable" in result["summary"]
    reasons = {item["reason_code"] for item in left["omissions_and_redactions"]}
    assert {"redacted_credential", "redacted_private_path", "redacted_signed_url", "field_truncated_size_limit"} <= reasons

    # A hidden child cannot decide a comparison or hide a difference we can see beside it.
    cut = "<cut: a dict nested past the 32 levels kept>"
    partial = {"_tq_truncated": True, "type": "list", "len": 1000}
    local_run(tmp_path, "nested", config={"shape": {"child": cut}, "layers": [{"width": False, "data": cut}],
                                         "hidden": ["/home/PRIVATE"], "unknown": partial, "same_cut": [cut]})
    local_run(tmp_path, "scalar", config={"shape": 2, "layers": [{"width": 0, "data": partial}],
                                         "hidden": [2], "unknown": 2, "same_cut": [cut]})
    local_run(tmp_path, "opaque", config={"shape": cut, "layers": [{"width": cut, "data": 2}],
                                         "hidden": [cut], "unknown": cut, "same_cut": [partial]})
    result = tq.compare_runs("nested", "scalar", "opaque", source=tmp_path)
    setup = result["setup"]
    assert {d["field"]: list(d["values"]) for d in setup["differs"]} == {
        "config.layers": ["A", "B"], "config.shape": ["A", "B"]}
    assert setup["config_keys_same"] == []
    assert setup["not_comparable"]["config.shape"] == {
        "A": "field_truncated_size_limit", "C": "field_truncated_size_limit"}
    assert setup["not_comparable"]["config.hidden"]["A"] == "redacted_private_path"
    assert "config.shape not fully comparable in A" in result["summary"]
    assert "PRIVATE" not in json.dumps(result)

    # A third run's hidden fields cannot erase a comparison of two public readings.
    for index, path in enumerate(("org/a", "org/b", "/home/PRIVATE")):
        local_run(tmp_path, f"wide{index}", config={"vocab": "v" * 30000, "seed": 0, "lr": index, "model": path},
                  group="public", numerical_settings={"settings": {"device": {"value": path}}})
    setup = tq.compare_runs("wide0", "wide1", "wide2", source=tmp_path)["setup"]
    for field in ("config.model", "numerical_settings.device"):
        assert {"field": field, "values": {"A": "org/a", "B": "org/b"}} in setup["differs"]
        assert setup["not_comparable"][field] == {"C": "redacted_private_path"}
    assert "seed" in setup["config_keys_same"] and "group" in setup["same"]
    assert setup["provenance"]["B"]["config"]["value"]["lr"] == 1
    assert setup["provenance"]["A"]["config"]["value"]["vocab"]["_tq_truncated"] is True
    assert "PRIVATE" not in json.dumps(setup)

    from tensorquill import compare, manifest

    # Only stable keys can identify a child. Two signed URLs may collapse to the same public name.
    url = "https://store/object"
    a, b = url + "?sig=a", url + "?sig=b"
    for i, run in enumerate(("first", "second")):
        signed = {a: 1, b: 2} if not i else {b: 2, a: 1}
        config = manifest.clean_config({
            "widths": {"path": "/home/PRIVATE", "sizes": [64, 128][:i + 1]},
            "items": ["/home/PRIVATE"] + [1] * i,
            "model": {"path": "/home/PRIVATE", "settings": {"width": 32, **({"alpha": 1} if i else {})}},
            "renamed": {"path": "/home/PRIVATE", ("depth" if i else "width"): 32},
            "text": {"path": "/home/PRIVATE", "name": "x" if i else "x" * 600},
            "collision": {"path": "/home/PRIVATE", **signed},
            "aliases": {url: 0, **signed},
            "sibling": {"size": 42 + i, **signed},
        })
        local_run(tmp_path, run, config=config)
    setup = tq.compare_runs("first", "second", source=tmp_path)["setup"]
    assert {d["field"] for d in setup["differs"]} == {
        "config.widths", "config.items", "config.model", "config.renamed", "config.text", "config.sibling"}
    assert setup["config_keys_same"] == []
    for key in config:
        assert set(setup["not_comparable"]["config." + key]) == {"A", "B"}
    assert setup["not_comparable"]["config.aliases"] == {"A": "not_recorded_older_sdk", "B": "not_recorded_older_sdk"}
    assert "?sig=" not in json.dumps(setup) and "PRIVATE" not in json.dumps(setup)

    # The dictionary still records how many entries it holds when a secret value is hidden.
    local_run(tmp_path, "large", config=manifest.clean_config({"net": {str(i): "x" * 450 for i in range(50)}}))
    local_run(tmp_path, "small", config={"net": {"width": 32, "password": "PRIVATE"}})
    setup = tq.compare_runs("large", "small", source=tmp_path)["setup"]
    assert [d["field"] for d in setup["differs"]] == ["config.net"]
    assert setup["not_comparable"]["config.net"] == {"B": "redacted_credential"}
    assert "PRIVATE" not in json.dumps(setup)

    # The public endpoints survive, but the collision marker alone cannot say why a URL was shortened.
    user, other = "https://alice@store/object", "https://bob@store/object"
    for keys, reason in (((a, b), "redacted_signed_url"), ((user, other), "redacted_credential"),
                         ((a, user), "not_recorded_older_sdk")):
        for run in ("train", "eval"):
            net = {keys[0]: 1, keys[1]: 2, "https://store/" + run: 4}
            doc = manifest.build_manifest(run_id=run, project="default", run_id_source="explicit", name=run,
                                          config={"net": net})
            local_run(tmp_path, run, config=doc["config"], omissions_and_redactions=doc["omissions_and_redactions"])
        setup = tq.compare_runs("train", "eval", source=tmp_path)["setup"]
        assert [d["field"] for d in setup["differs"]] == ["config.net"]
        assert setup["not_comparable"]["config.net"] == {"A": reason, "B": reason}
        for facts in setup["provenance"].values():
            assert [item["reason_code"] for item in facts["omissions_and_redactions"]
                    if item["source"] == "manifest.config.net"] == [reason]
        assert not any(text in json.dumps(setup) for text in ("?sig=", "alice@", "bob@"))

    # Rebudgeting a previously sanitized subtree cannot issue a new fingerprint of a hidden value.
    for run in ("one", "two"):
        local_run(tmp_path, run, config={"seed": 0, "vocab": digest, "data": ["x" * 450] * 46 + ["/home/" + run]})
    setup = tq.compare_runs("one", "two", source=tmp_path)["setup"]
    assert setup["config_keys_same"] == ["seed", "vocab"]
    assert "config.data" in setup["not_comparable"]
    assert all("sha256" not in item["config"]["value"]["data"] for item in setup["provenance"].values())

    for url in ("https://user:{}@example.org/x", "https://example.org/x?sig={}"):
        for run in ("one", "two"):
            local_run(tmp_path, run, config={"data": ["x" * 450] * 46 + [{"url": url.format(run)}], "vocab": digest})
        setup = tq.compare_runs("one", "two", source=tmp_path)["setup"]
        assert setup["config_keys_same"] == ["vocab"]
        assert "config.data" in setup["not_comparable"]
        assert all("sha256" not in item["config"]["value"]["data"] for item in setup["provenance"].values())
        for run, label in (("one", "x"), ("two", "x"), ("changed", "y")):
            local_run(tmp_path, run, config={"data": [label * 450] * 46, "url": url.format(run)})
        shared = tq.compare_runs("one", "two", source=tmp_path)["setup"]
        assert "data" in shared["config_keys_same"] and "config.data" not in shared["not_comparable"]
        different = tq.compare_runs("one", "changed", source=tmp_path)["setup"]
        assert [item["field"] for item in different["differs"]] == ["config.data"]

    readers = dict.fromkeys(("gradient", "router", "attention", "dataset", "checkpoint", "update", "tensor"), [])
    opened = []
    for i, selected in enumerate((dict(readers, dataset=["custom"], tensor=["torchao"]), readers, {"router": []})):
        doc = manifest.build_manifest(run_id=f"r{i}", run_id_source="explicit", name="test", project="redacted",
                                      config={"password": "PRIVATE"})
        doc.update(readers=selected, capture={"layers": ["x" * 126 + str(i)]},
                   numerical_settings={"earlier_starts_not_recorded": True, "settings": {"flag": {"value": False}}})
        opened.append({"manifest": manifest.manifest_to_send(doc)[0]})
    setup = compare.compare_setup(opened, ["A", "B", "C"])
    assert setup["not_comparable"]["capture.layers"]["A"] == "field_truncated_size_limit"
    assert "capture.layers" not in setup["same"]
    assert setup["not_comparable"]["readers"] == {"C": "not_recorded_older_sdk"}
    change, = [d for d in setup["differs"] if d["field"] == "readers"]
    assert change["values"]["A"]["dataset"] == ["custom"] and change["values"]["B"]["dataset"] == []
    assert change["values"]["A"]["tensor"] == ["torchao"] and change["values"]["B"]["tensor"] == []
    assert "C" not in change["values"]
    assert "project" not in setup["same"] and setup["not_comparable"]["project"]["A"] == "not_recorded_older_sdk"
    assert "field-specific reason was not recorded" in setup["provenance"]["A"]["identity"]["project"]["detail"]
    assert "PRIVATE" not in json.dumps(setup)
    sources = {gap["source"] for gap in setup["provenance"]["C"]["omissions_and_redactions"]}
    assert {"manifest.readers", "manifest.numerical_settings.earlier_starts_not_recorded"} <= sources


def test_datasets_follow_their_rank_attempt_and_first_step(tmp_path):
    from test_mcp_server import dense

    for run, revision in (("old", "v1"), ("new", "v2")):
        local_run(tmp_path, run, dense(2, run=run), world_size=2)
        rows = dense(5, rank=1, run=run)
        for row, attempt, step in zip(rows, (93, 4, 4, 4, 4), (12480, 12479, 12480, 12481, 12482)):
            row.update(attempt=attempt, step=step)
        known = {"name": "org/corpus", "revision": revision, "origin": "observed", "name_origin": "declared"}
        rows[0]["data"] = {"dataset": {"name": "other", "origin": "declared"}}
        rows[2]["data"] = {"datasets": [known]}
        rows[3]["data"] = {"microbatches": [{"ref": {"dataset": known, "sample": "PRIVATE"}}]}
        rows[4]["data"] = {"dataset": dict(known, revision="v3")}
        local_run(tmp_path, run, rows, rank=1)
    result = tq.compare_runs("old", "new", source=tmp_path)
    setup = result["setup"]
    datasets = setup["provenance"]["B"]["datasets"]
    previous, late, changed = datasets["value"]
    assert previous["attempt"] == 93 and previous["revision"]["reason_code"] == "streaming_dataset_no_revision"
    assert late["origin"] == "observed"
    assert "streaming_dataset_no_revision" in {
        gap["reason_code"] for gap in setup["provenance"]["B"]["omissions_and_redactions"]}
    assert late["observed_at"] == "step:12480"
    assert late["discovered_after_init"] is True and late["first_observed_step"] == 12480
    assert late["last_observed_step"] == 12481 and (late["rank"], late["attempt"]) == (1, 4)
    assert late["revision"]["state"] == "observed" and late["revision"]["value"] == "v2"
    assert late["name"]["state"] == "declared" and late["name"]["value"] == "org/corpus"
    assert late["before"]["state"] == "unavailable"
    assert late["before"]["reason_code"] == "late_discovered_not_present_at_init"
    assert changed["revision"]["value"] == "v3" and datasets["revision_changed"] is True
    assert "PRIVATE" not in json.dumps(result)
    assert [item["field"] for item in setup["differs"]] == ["dataset"]
    assert "12480" in result["summary"] and "v2" in result["summary"]
    assert "streaming_dataset_no_revision" in result["summary"] and "revision changed" in result["summary"]
    assert "steps before 12480" in result["summary"]
    assert "git not comparable" in result["summary"]
    rank_zero = tq.compare_runs("old", "new", source=tmp_path, rank=0)["setup"]
    assert rank_zero["provenance"]["B"]["datasets"]["state"] == "unavailable"
    assert "dataset" not in rank_zero["same"]
    for run in ("left", "right"):
        row, = dense(1, run=run)
        row["data"] = {"dataset": {"name": "/Users/PRIVATE", "revision": "r"}}
        local_run(tmp_path, run, [row])
    hidden = tq.compare_runs("left", "right", source=tmp_path)["setup"]
    assert "PRIVATE" not in json.dumps(hidden) and "dataset" not in hidden["same"]
    assert hidden["not_comparable"]["dataset"]["A"] == "redacted_private_path"

    # An absent attempt is the wire's attempt zero. It does not identify a revision's origin.
    for run in ("left", "right"):
        row, = dense(1, run=run)
        del row["attempt"]
        row["data"] = {"dataset_revision": "legacy"}
        local_run(tmp_path, run, [row])
    older = tq.compare_runs("left", "right", source=tmp_path)["setup"]
    assert older["not_comparable"]["dataset"]["A"] == "not_recorded_older_sdk"
    legacy = older["provenance"]["A"]["datasets"]["value"][0]
    assert legacy["attempt"] == 0 and legacy["revision"]["state"] == "unavailable"
    assert legacy["revision"]["source"] == "step.data.dataset_revision"

    def compare(a, b):
        for run, events in (("one", a), ("two", b)):
            rows = dense(len(events), run=run)
            for row, (attempt, sources) in zip(rows, events):
                row.update(step=12480, data={"datasets": sources})
                if attempt is None:
                    del row["attempt"]
                else:
                    row["attempt"] = attempt
            local_run(tmp_path, run, rows)
        return tq.compare_runs("one", "two", source=tmp_path)["setup"]

    a, b = ({"name": name, "revision": version, "origin": "declared"} for name, version in (("a", "1"), ("b", "2")))
    same = compare([(0, [a, b])], [(None, [b, a])])
    assert "dataset" in same["same"] and same["differs"] == []
    moved = compare([(21, [a]), (7, [])], [(98, []), (101, [a])])
    assert [d["field"] for d in moved["differs"]] == ["dataset"]
    for first in ({"name": "b", "origin": "declared"}, {"revision": "2", "origin": "declared"}):
        partial = compare([(1, [a, first])], [(4, [a, b])])
        assert "dataset" in partial["not_comparable"] and "dataset" not in partial["same"]
        assert partial["differs"] == []
    assert "dataset" in setup["not_comparable"]  # the unknown revision beside the real change still matters

    # A third run's unidentified source cannot erase a difference between fully identified sets.
    left, right = dict(a, name="y"), dict(a, name="z")
    compare([(1, [a, left])], [(2, [a, right])])
    third, = dense(1, run="third")
    third.update(step=12480, data={"dataset": {"name": "w", "origin": "observed"}})
    local_run(tmp_path, "third", [third])
    three = tq.compare_runs("one", "two", "third", source=tmp_path)["setup"]
    assert "dataset" not in three["same"] and three["not_comparable"]["dataset"]["C"] == "streaming_dataset_no_revision"
    delta, = [d for d in three["differs"] if d["field"] == "dataset"]
    assert set(delta["values"]) == {"A", "B"}
    # The unidentified revision could itself be the second recorded revision.
    uncertain = compare([(1, [a, {"name": "a", "origin": "observed"}])], [(4, [a, dict(a, revision="2")])])
    assert "dataset" in uncertain["not_comparable"] and "dataset" not in uncertain["same"]
    assert uncertain["differs"] == []

    for field in ("split", "config"):
        first = dict(b, **{field: "train"})
        uncertain = compare([(1, [a, first])], [(2, [a, b])])
        assert uncertain["differs"] == [] and "dataset" not in uncertain["same"]
        assert uncertain["not_comparable"]["dataset"] == {"B": "not_declared"}
        del first["revision"]
        complementary = compare([(1, [a, first])], [(2, [a, b])])
        assert complementary["differs"] == [] and "dataset" not in complementary["same"]
        assert complementary["not_comparable"]["dataset"] == {"A": "streaming_dataset_no_revision", "B": "not_declared"}
        conflict = compare([(1, [a, first])], [(2, [a, dict(b, **{field: "validation"})])])
        assert [item["field"] for item in conflict["differs"]] == ["dataset"]


def test_rank_settings_distinguish_sidecars_and_replica_observations(tmp_path):
    from test_replica_settings import CASES

    flag = "torch.backends.cudnn.deterministic"
    failed = "torch.backends.cudnn.benchmark"
    var = "os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')"
    zero = {flag: {"value": False}, var: {"value": None}, failed: {"not_read": "read refused"}}
    for run in ("local", "replicas", "partial"):
        for row in CASES["settings_env_variable_differs"]["records"]:
            local_run(tmp_path, run, [dict(row, run_id=run)], rank=row["rank"],
                      world_size=4 if run == "partial" else 3, numerical_settings={"settings": zero})
    for rank in (1, 2):
        one = {**zero, flag: {"value": rank == 1}}
        (tmp_path / f"local.rank{rank}.settings.json").write_text(json.dumps({
            "run_id": "local", "rank": rank, "numerical_settings": {"settings": one}}))
    setup = tq.compare_runs("local", "replicas", "partial", source=tmp_path)["setup"]
    local, replicas, partial = (one["numerical_settings"] for one in setup["provenance"].values())
    assert local["settings"][flag]["value"] is False
    assert local["settings"][var]["value"] is None
    assert local["settings"][failed]["reason_code"] == "read_error"
    assert failed not in setup["numerical_settings_same"]
    assert setup["not_comparable"]["numerical_settings." + failed]["A"] == "read_error"
    assert local["rank_divergence"]["source"] == "local.rank_settings"
    assert local["rank_divergence"]["value"]["differ"] == [{"rank": 1, "settings": [flag]}]
    assert replicas["rank_divergence"]["source"] == "replica.settings"
    assert replicas["rank_divergence"]["value"][0]["group"] == [0, 1, 2]
    assert replicas["rank_divergence"]["value"][0]["same"] is False
    assert partial["rank_divergence"]["state"] == "unavailable"
    assert local["rank_settings_coverage"] == "local"
    assert local["settings"][failed]["detail"] == "read refused"

    from tensorquill import compare, sink
    from test_mcp_server import dense

    # A local startup reading and a later replica observation are independent.
    assert local["replica_settings"]["value"] == replicas["rank_divergence"]["value"]
    for sidecar in ({"value": False}, {"not_read": "failed at launch"}):
        (tmp_path / "replicas.rank1.settings.json").write_text(json.dumps({
            "run_id": "replicas", "rank": 1, "numerical_settings": {"settings": {flag: sidecar}}}))
        facts = compare.open_run("replicas", source=tmp_path)["provenance"]["numerical_settings"]
        replica = facts.get("replica_settings", facts["rank_divergence"])
        startup = facts.get("local_rank_settings", facts["rank_divergence"])
        assert replica["observed_at"].startswith("step:") and replica["value"][0]["same"] is False
        assert startup["observed_at"] == "init" and startup["source"] == "local.rank_settings"
        assert startup.get("value", startup)["not_recorded"] == [2]
        if "not_read" in sidecar:
            assert startup["state"] == "unavailable" and startup["reason_code"] == "read_error"
            assert startup["not_comparable"]["1"][flag]["detail"] == "failed at launch"
        else:
            assert startup["value"]["compared_with_rank_0"] == [1]

    for row in CASES["settings_env_variable_differs"]["records"]:
        local_run(tmp_path, "local", [dict(row, run_id="local", step=i) for i in range(9)],
                  rank=row["rank"], world_size=3, numerical_settings={"settings": zero})
    both = compare.open_run("local", source=tmp_path)["provenance"]["numerical_settings"]
    assert both["replica_settings"]["history_incomplete"] is True
    assert both["replica_settings"]["reason_code"] == "field_truncated_size_limit"
    assert "history_incomplete" not in both["rank_divergence"]

    # Rank 1 can record its setup before committing the first complete training row.
    for run, one in (("unread", {flag: {"not_read": "read refused"}}),
                     ("early", {flag: {"value": True}, failed: {"not_read": "read refused"}})):
        for rank in (0, 1):
            local_run(tmp_path, run, dense(1, run=run, rank=rank) if rank == 0 else [], rank=rank, world_size=3,
                      numerical_settings={"settings": {flag: zero[flag], failed: {"value": False}}})
        (tmp_path / f"{run}.rank1.settings.json").write_text(json.dumps({
            "run_id": run, "rank": 1, "numerical_settings": {"settings": one}}))
    result = tq.compare_runs("unread", "early", source=tmp_path)
    setup = result["setup"]
    unread, early = (item["numerical_settings"] for item in setup["provenance"].values())
    assert setup["numerical_settings_ranks"]["A"]["compared_with_rank_0"] == []
    assert unread["rank_divergence"]["reason_code"] == "read_error"
    assert unread["rank_settings_coverage"] == "rank_0_only"
    assert early["rank_divergence"]["value"]["differ"] == [{"rank": 1, "settings": [flag]}]
    assert early["rank_divergence"]["value"]["not_recorded"] == [2]
    assert early["rank_divergence"]["value"]["not_comparable"]["1"][failed]["detail"] == "read refused"
    assert early["rank_settings_coverage"] == "partial"
    assert "read refused" in result["summary"]
    assert "sidecars" not in compare.open_run("early", source=tmp_path, rank=0)

    stopped = dense(3, run="stopped", rank=1)
    stopped[1]["data"] = {"dataset": {"name": "org/data", "revision": "r5", "origin": "observed"}}
    local_run(tmp_path, "stopped", dense(4, run="stopped"), world_size=2)
    path = local_run(tmp_path, "stopped", stopped, rank=1, world_size=2)
    assert sink.write_stop_notice(path, run_id="stopped", rank=1, attempt=stopped[0].get("attempt", 0),
                                  step=2, reason="sink_error")
    for pick in (None, 1):
        run = compare.open_run("stopped", source=tmp_path, rank=pick)
        assert run["read_from"]["unknown_ranks"] == [1]
        assert "records_unreadable" not in run["provenance"]
        assert run["provenance"]["datasets"]["value"][0]["rank"] == 1
    for run, end in (("late", 22), ("obsolete", 21)):
        rows = dense(3, run=run)
        for row, attempt in zip(rows, (21, 22, 21)):
            row["attempt"] = attempt
        path = local_run(tmp_path, run, rows, world_size=1)
        assert sink.write_end_marker(path, run_id=run, rank=0, attempt=end,
                                     last_step=1 if end == 22 else 2, pinned_flush_fallback=True)
        fact = compare.open_run(run, source=tmp_path)["provenance"]["capture"]["pinned_flush_fallback"]
        if end == 22:
            assert fact["value"] is True and fact["ranks"] == [{"rank": 0, "attempt": 22}]
        else:
            assert fact["state"] == "unavailable"


def test_checkpoint_positions_and_capture_facts_use_only_recorded_statements(tmp_path):
    from test_mcp_server import dense
    from tensorquill import _batch_plan, evidence_provenance

    save = {"after_step": 0, "folder": "/home/PRIVATE", "components": {"model": {"files": ["PRIVATE"]}},
            "resume_config": {"v": 1, "digest": "1234567890abcdef", "fields": 1, "sidecar": "written"}}
    load = {"tensors": {"state": "compared", "model": 3, "matched": 2,
                        "adapter_config": {"hash": "1234567890abcdef"}},
            "resume_config": {"v": 1, "state": "read", "checkpoint": {"after_step": 0},
                              "current": {"precision": "bf16", "optimizer": "adamw", "data_parallel_size": 1},
                              "current_sources": {"precision": "given", "optimizer": "optimizer",
                                                  "data_parallel_size": "given"}}}
    rows = dense(3, run="checkpoints")
    rows[0]["batch_plan"] = {"v": 1, "digest": _batch_plan.digest(_batch_plan.checked_plan({"rows": 4})), "plan": {"rows": 4}, "world_size": 1,
                             "completed": 0, "completed_known": False}
    rows[1]["batch_plan"] = dict(rows[0]["batch_plan"], completed=1)
    rows[0]["weights_not_read"] = {"projection": "unavailable"}
    rows[1]["checkpoint"] = {"save": save, "more_saves": [{"after_step": None}]}
    rows[2].update(attempt=9, checkpoint={"load": load},
                   resume_position={"source": "start_step", "next_step": 2, "reason": "explicit"})
    local_run(tmp_path, "checkpoints", rows, pinned_flush=False)
    local_run(tmp_path, "empty")
    setup = tq.compare_runs("checkpoints", "empty", source=tmp_path)["setup"]
    found = setup["provenance"]["A"]
    assert "PRIVATE" not in json.dumps(found)
    early, saved, loaded = found["checkpoints"]["value"]
    assert early["saved_after_step"] is None and saved["saved_after_step"] == 0 and saved["step"] == 1
    assert saved["folder_recorded"] is True and saved["components"] == ["model"]
    assert saved["resume_config"]["digest"] == "1234567890abcdef"
    assert loaded["event"] == "load" and loaded["attempt"] == 9 and loaded["tensors"]["matched"] == 2
    assert loaded["adapter_config_hash"] == "1234567890abcdef"
    assert loaded["resume_config"]["current"]["precision"]["state"] == "declared"
    assert loaded["resume_config"]["current"]["optimizer"]["state"] == "observed"
    assert found["resume_position"]["value"][0]["value"]["next_step"] == 2
    assert found["capture"]["batch_plan"]["value"][0]["value"]["completed_known"] is False
    assert found["capture"]["pinned_flush_fallback"]["state"] == "unavailable"
    assert found["weights_not_read"]["value"][0]["step"] == 0
    assert setup["provenance"]["B"]["checkpoints"]["state"] == "unavailable"
    assert early["identity"]["state"] == "unavailable"
    assert loaded["resume_config"]["checkpoint"]["after_step"] == 0
    comparison = dense(1, run="other")
    comparison[0]["batch_plan"] = dict(rows[0]["batch_plan"], digest=_batch_plan.digest(_batch_plan.checked_plan({"rows": 8})), plan={"rows": 8})
    local_run(tmp_path, "other", comparison)
    setup = tq.compare_runs("checkpoints", "other", source=tmp_path)["setup"]
    assert any(item["field"] == "capture.batch_plan" for item in setup["differs"])

    at_end = {"saved_after_step": 0, "after_step": 7, "folder": "/PRIVATE",
              "contents": {"state": "unavailable", "why": "remote"},
              "tensors": {"state": "unavailable", "why": "folder", "file": "/PRIVATE"}}
    lineage = dense(2, run="lineage")
    lineage[0]["checkpoint"] = {"load": {"saved_after_step": 12479}, "save": {"after_step": 0}}
    lineage[1]["checkpoint"] = {"more_saves": [{"after_step": 0}], "load": at_end,
                                "save": {"after_step": 7, "after_load": True}}
    lineage[1]["step"] = 7
    local_run(tmp_path, "lineage", lineage)
    chain = tq.compare_runs("lineage", "empty", source=tmp_path)["setup"]["provenance"]["A"]["checkpoints"]["value"]
    assert [event["event"] for event in chain] == ["load", "save", "save", "load", "save"]
    assert "PRIVATE" not in json.dumps(chain)
    first, _, _, end, after = chain
    assert first["saved_after_step"] == 12479 and "after_step" not in first
    assert end["saved_after_step"] == 0 and end["after_step"] == 7
    assert end["contents"] == {"state": "unavailable", "why": "remote"}
    assert end["tensors"] == {"state": "unavailable", "why": "folder"}
    assert after["after_load"] is True and after["saved_after_step"] == 7

    assert len(found["capture"]["batch_plan"]["value"]) == 1
    assert "capture.batch_plan" not in setup["same"]
    plan = rows[0]["batch_plan"]
    for i, changes in enumerate(({"v": 99}, {"digest": "abcdef12"}, {"completed": -1},
                                 {"plan": {"rows": 0}, "digest": _batch_plan.digest({"rows": 0})})):
        run = f"invalid-{i}"
        bad = dense(1, run=run)
        bad[0]["batch_plan"] = {**plan, **changes}
        local_run(tmp_path, run, bad)
        setup = tq.compare_runs(run, "other", source=tmp_path)["setup"]
        assert setup["not_comparable"]["capture.batch_plan"]["A"] == "read_error"
        assert "capture.batch_plan" not in setup["same"]
        assert all(item["field"] != "capture.batch_plan" for item in setup["differs"])
    declaration = {"objective": "token_mean", "rank_reduction": "ddp_mean", "precision": "float32",
                   "world_size": 2, "window_id": "window-1"}
    recorded = {"step": 12, "rank": 0, "attempt": 10, "loss_weighting": {**declaration, "terms": ["PRIVATE"]}}
    live = evidence_provenance.provenance_summary({}, [recorded], evidence={
        "kind_checks": {"stalled_weights": {"below_precision": {"step": 9, "count": 1}}}})
    fact, = live["capture"]["loss_weighting"]["value"]
    assert fact["value"] == declaration and fact["state"] == "declared"
    assert fact["observed_at"] == "step:12" and fact["attempt"] == 10
    assert live["below_precision"]["observed_at"] == "step:9"
    assert "PRIVATE" not in json.dumps(live)

    from tensorquill import evidence_loss

    # An immediate save of restored state can ride the preceding training record.
    pair = [{"step": 3, "checkpoint": {"save": {"after_step": 3, "after_load": True}}},
            {"step": 4, "checkpoint": {"load": {"saved_after_step": 1, "tensors": {
                "state": "unavailable", "why": "folder", "file": "PRIVATE", "tensor": "PRIVATE", "refused": "short_file"}}}}]
    first, second = evidence_provenance.provenance_summary({}, pair)["checkpoints"]["value"]
    assert (first["event"], first["step"], second["event"], second["step"]) == ("load", 4, "save", 3)
    assert first["tensors"] == {"state": "unavailable", "why": "folder", "refused": "short_file"}
    assert second["after_load"] is True and second["saved_after_step"] == 3
    # Two distinct carriers can have the same step. Only the preceding record's marked suffix moves.
    pair[0]["checkpoint"]["more_saves"] = [{"after_step": 3}, {"after_step": 3, "after_load": True}]
    pair[1]["step"] = 3
    pair[1]["checkpoint"]["save"] = {"after_step": 3}
    chain = evidence_provenance.provenance_summary({}, pair)["checkpoints"]["value"]
    assert [(item["event"], item.get("after_load")) for item in chain] == [
        ("save", None), ("load", None), ("save", True), ("save", True), ("save", None)]
    pair.insert(1, {"step": 3})
    chain = evidence_provenance.provenance_summary({}, pair)["checkpoints"]["value"]
    assert [item["event"] for item in chain] == ["save", "save", "save", "load", "save"]
    rolled_back = [{"step": 4, "batch_plan": dict(plan, completed=3, completed_known=True)},
                   {"step": 2, "batch_plan": dict(plan, completed=0, completed_known=False),
                    "loss_weighting": {"state": "not_checked", "reason": evidence_loss.PRECISION}}]
    note = {"step": 12, "parameters": ["a"], "classed_at": {"a": 13}}
    retried = evidence_provenance.provenance_summary({}, rolled_back, evidence={
        "kind_checks": {"stalled_weights": {"below_precision": note}}})
    assert retried["below_precision"]["observed_at"] == "step:13"
    assert retried["below_precision"]["value"]["step"] == 12
    history = retried["capture"]["batch_plan"]
    assert [(r["step"], r["value"]["completed"], r["value"]["completed_known"]) for r in history["value"]] == [
        (4, 3, True), (2, 0, False)]
    assert len(evidence_provenance.batch_plan_comparison(history)["value"]) == 1
    refusal, = retried["capture"]["loss_weighting"]["value"]
    assert refusal["state"] == "unavailable" and refusal["detail"] == evidence_loss.PRECISION
    assert refusal["reason_code"] != "read_error"
    rolled_back[-1]["loss_weighting"]["reason"] = "PRIVATE"
    note["classed_at"] = {}
    unread = evidence_provenance.provenance_summary({}, rolled_back, evidence={
        "kind_checks": {"stalled_weights": {"below_precision": note}}})
    assert "PRIVATE" not in json.dumps(unread)
    assert unread["below_precision"]["observed_at"] == "evidence"


def test_large_histories_report_their_omissions(tmp_path):
    from test_mcp_server import dense

    for run in ("first", "second"):
        rows = dense(250, run=run)
        for row in rows:
            row["data"] = {"dataset": {"revision": str(row["step"]), "origin": "observed"}}
            row["checkpoint"] = {"save": {"after_step": row["step"]}}
        local_run(tmp_path, run, rows, config={"seed": 0} if run == "first" else {},
                  omissions_and_redactions={"counts": {"keys_omitted": 1}})
    setup = tq.compare_runs("first", "second", source=tmp_path)["setup"]
    for key in ("datasets", "checkpoints"):
        facts = setup["provenance"]["A"][key]
        assert len(facts["value"]) + facts["omitted"] == 250
        assert facts["reason_code"] == "field_truncated_size_limit"
        assert len(json.dumps(facts["value"], separators=(",", ":")).encode()) <= 20480
    assert setup["provenance"]["A"]["checkpoints"]["value"][-1]["step"] == 249
    assert setup["not_comparable"]["dataset"]["A"] == "field_truncated_size_limit"
    assert setup["not_comparable"]["config.seed"]["B"] == "field_truncated_size_limit"
    assert "dataset" not in setup["same"] and setup["differs"] == []

    # An evicted revision seen again cannot acquire a new first observation.
    path = tmp_path / "first.rank0.jsonl"
    repeated = json.loads(path.read_text().splitlines()[100])
    repeated.update(step=1000, weights_not_read={"projection": "x" * 30000})
    with path.open("a") as file:
        file.write(json.dumps(repeated) + "\n")
    facts = tq.compare_runs("first", "second", source=tmp_path)["setup"]["provenance"]["A"]
    assert not any(row["first_observed_step"] == 1000 for row in facts["datasets"]["value"])
    assert facts["datasets"]["revision_changed"] is True
    assert any("weights_not_read" in gap["source"] and gap["reason_code"] == "field_truncated_size_limit"
               for gap in facts["omissions_and_redactions"])


def test_local_and_streamed_provenance_agree_on_the_same_two_runs(tmp_path, monkeypatch):
    import time

    import pytest
    import torch

    from tensorquill import evidence
    from test_mcp_server import tree
    from test_run_manifest import real_server

    local, store = tmp_path / "local", tmp_path / "store"
    ids = ("baseline", "changed")
    server = real_server(store)
    try:
        config = {"lr": 0.0003, "seed": 2**127 + 1, "vocab": {f"token_{i}": i for i in range(128000)},
                  "path": "/home/PRIVATE", "url": "https://example.org/corpus?sig=PRIVATE", "token": "PRIVATE"}
        monkeypatch.setenv("WORLD_SIZE", "2")
        for run in ids:
            for rank in (0, 1):
                monkeypatch.setenv("RANK", str(rank))
                monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", str(rank + 1))
                with pytest.warns(RuntimeWarning, match="pinned flush"), tq.init(
                             torch.nn.Linear(2, 2), sink=tq.JsonlSink(local / f"{run}.rank{rank}.jsonl"),
                             run_id=run, config=config, auto_step=False, start_step=12479, every=1,
                             endpoint=server.endpoint, pinned_flush=True) as session:
                    session.step()
                    if rank == 1:
                        session.checkpoint_files("s3://bucket/PRIVATE", event="load", after_step=12479)
                        session.data(dataset_name="org/corpus", dataset_revision=run)
                    session.step()
        deadline = time.monotonic() + 30
        for run in ids:
            for rank in (0, 1):
                folder = store / "runs" / run / f"rank={rank}"
                while evidence.read_server_report(folder)["state"] != "current":
                    assert time.monotonic() < deadline
                    time.sleep(0.05)
    finally:
        assert server.terminate() == 0
    before = tree(tmp_path)
    files = tq.compare_runs(*ids, source=local)["setup"]
    stored = tq.compare_runs(*ids, source=store)["setup"]
    assert tree(tmp_path) == before
    assert "PRIVATE" not in json.dumps([files, stored])
    assert [item["field"] for item in files["differs"]] == ["dataset"]
    assert files["differs"] == stored["differs"]
    for label in ("A", "B"):
        left, right = files["provenance"][label], stored["provenance"][label]
        for key in ("identity", "hardware", "versions", "capture", "config", "datasets", "manifest_ledger"):
            assert json.dumps(left[key], sort_keys=True) == json.dumps(right[key], sort_keys=True), key
        assert right["config"]["value"]["seed"] == 2**127 + 1
        assert right["config"]["value"]["url"] == "https://example.org/corpus"
        assert right["config"]["value"]["vocab"] == {"_tq_truncated": True, "type": "dict", "len": 128000}
        assert right["datasets"]["value"][0]["observed_at"] == "step:12480"
        assert right["capture"]["pinned_flush_fallback"]["value"] is True
        for facts in (left, right):
            loaded, = facts["checkpoints"]["value"]
            assert loaded["event"] == "load" and loaded["saved_after_step"] == 12479
            assert loaded["step"] == 12480 and loaded["rank"] == 1
            assert loaded["contents"] == {"state": "unavailable", "why": "remote"}
            assert loaded["tensors"] == {"state": "unavailable", "why": "folder"}
        assert left["numerical_settings"]["rank_divergence"]["value"]["differ"][0]["rank"] == 1
        assert right["numerical_settings"]["rank_settings_coverage"] == "rank_0_only"
        assert right["numerical_settings"]["rank_divergence"]["reason_code"] == "streamed_rank_settings_unavailable"

    def refuse(*args, **kwargs):
        raise AssertionError("the stored parts must stay closed")

    from tensorquill import evidence_records
    monkeypatch.setattr(evidence_records, "load_records", refuse)
    monkeypatch.setattr(evidence_records, "_parquet_parts", refuse)
    limited = tq.compare_runs(*ids, source=store, read_parts=False)["setup"]
    assert limited["provenance"]["A"]["datasets"]["state"] == "unavailable"
    assert limited["provenance"]["A"]["datasets"]["reason_code"] == "not_checked"
    assert "dataset" not in limited["same"]
    assert "stored parts not opened" in limited["provenance"]["A"]["datasets"]["detail"]


_STEP_FACTS = ("datasets", "checkpoints", "resume_position", "weights_not_read", "slices")
_STEP_FACTS_IN_CAPTURE = ("batch_plan", "loss_weighting")


def test_setup_from_saved_evidence_says_its_step_facts_are_not_in_it_not_that_they_were_not_configured():
    from tensorquill import evidence_provenance

    summary = evidence_provenance.provenance_summary(None, source_kind="evidence")
    facts = {**{name: summary[name] for name in _STEP_FACTS},
             **{name: summary["capture"][name] for name in (*_STEP_FACTS_IN_CAPTURE, "pinned_flush_fallback")}}
    assert {name: (fact["state"], fact["reason_code"]) for name, fact in facts.items()} == {
        name: ("unavailable", "not_in_saved_evidence") for name in facts}
    local = evidence_provenance.provenance_summary(None, source_kind="local")
    assert local["datasets"]["reason_code"] == "not_configured"


def test_comparing_runs_opened_from_evidence_files_does_not_call_their_datasets_not_configured(tmp_path):
    for run in ("left", "right"):
        local_run(tmp_path, run, evidence=True)
    result = tq.compare_runs(str(tmp_path / "left.rank0.evidence.json"), str(tmp_path / "right.rank0.evidence.json"))
    assert result["setup"]["not_comparable"]["dataset"] == {"A": "not_in_saved_evidence", "B": "not_in_saved_evidence"}
    assert result["setup"]["not_comparable"]["capture.batch_plan"] == {
        "A": "not_in_saved_evidence", "B": "not_in_saved_evidence"}
    assert "   dataset not comparable in A (not_in_saved_evidence), B (not_in_saved_evidence)" in result["summary"]
    assert "not_configured" not in result["summary"]


def test_an_unreadable_rank_is_a_read_error_even_when_other_parts_were_left_closed():
    from tensorquill import evidence_provenance

    for unread, code, detail in (({}, "not_checked", "stored parts not opened"),
                                 ({1: "read_error"}, "read_error", "records unreadable")):
        summary = evidence_provenance.provenance_summary(None, source_kind="store", parts_closed=True, unread=unread)
        facts = [summary[name] for name in _STEP_FACTS] + [
            summary["capture"][name] for name in (*_STEP_FACTS_IN_CAPTURE, "pinned_flush_fallback")]
        assert [(fact["state"], fact["reason_code"], fact["detail"]) for fact in facts] == [
            ("unavailable", code, detail)] * 8
        assert summary["records_unreadable"] == sorted(unread)


def test_a_stale_rank_keeps_its_reason_without_a_read_error_when_comparison_leaves_parts_closed(tmp_path, monkeypatch):
    from tensorquill import evidence_records
    from test_stored_incident_not_read import _mcp, _run

    store = tmp_path / "store"
    run = _run(store, "mixed", {})
    _run(store, "other", {})
    (run / "rank=1" / "attempt=1" / "part-00000010-00000019.parquet").write_bytes(b"")

    def refuse(*args, **kwargs):
        raise AssertionError("comparison must leave the parts closed")

    with monkeypatch.context() as closed:
        closed.setattr(evidence_records, "load_records", refuse)
        closed.setattr(evidence_records, "_parquet_parts", refuse)
        direct = tq.compare_runs("mixed", "other", source=store, read_parts=False)
        reply = _mcp(run, "compare_runs", {"runs": ["mixed", "other"]})
        assert not reply["isError"]
        reason = direct["runs"][0]["read_from"]["unknown_why"][1]
        assert reason.startswith("behind")
        for result in (direct, json.loads(reply["content"][0]["text"])):
            read = result["runs"][0]["read_from"]
            assert read["judged_ranks"] == [0] and read["unknown_ranks"] == [1]
            assert list(read["unknown_why"].values()) == [reason]
            setup = result["setup"]["provenance"]["A"]
            assert setup["records_unreadable"] == []
            assert setup["datasets"]["reason_code"] == "not_checked"
            assert setup["datasets"]["detail"] == "stored parts not opened"

    def read_part(source, rank, orders=None, **kwargs):
        if rank == 1:
            raise OSError("torn part")
        return [{"step": 9, "rank": rank, "attempt": 1}]

    monkeypatch.setattr(evidence_records, "_ordered_records", read_part)
    monkeypatch.setattr(evidence_records, "load_records", read_part)
    compared = tq.compare_runs("mixed", "other", source=store)
    assert "torn part" in compared["runs"][0]["read_from"]["unknown_why"][1]
    opened = compared["setup"]["provenance"]["A"]
    assert opened["records_unreadable"] == [1]
    assert opened["datasets"]["reason_code"] == "read_error" and opened["datasets"]["detail"] == "records unreadable"
