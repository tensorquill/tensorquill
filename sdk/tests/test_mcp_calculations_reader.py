"""Follow a calculation back to the exact input through the configured measurement reader."""

from _real_server_readers import BINARY, needs_binary
from tensorquill import mcp_reader
from tensorquill.mcp_source import Source
from test_mcp_access_dispatch import ask
from test_mcp_attempt_series import _row, _write


@needs_binary
def test_work_forecast_binds_remaining_work_and_assumptions_to_the_sample(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    rows = []
    for step in range(10):
        start = 10**9 * (step + 1)
        span = dict(rank=0, process=8, batch=step, operation=step, phase="step", observed_step=step,
                    start_ns=start, end_ns=start + 10**9)
        entry = dict(source="phases", name="phase", kind="span", version=1, value=span)
        rows.append(dict(_row(7, step, 1.0), batch_plan={"world_size": 1}, step_skipped=False,
                         measurements=dict(version=1, entries=[entry], omissions=[], overflow=0)))
    source = Source(_write(tmp_path / "r.jsonl", rows))
    with mcp_reader.session(source):
        listing = ask(source, "list_outputs", {"calculations": True, "q": "work_rates"})
        rate, = listing["items"]
        target = dict(work_unit="attempted_updates", remaining=20, assume_stable=True)
        assert target.keys() <= set(rate["selectors"])
        args = dict(id=rate["id"], generation=listing["generation"], limit=6, **target)
        for bad in ({"assume_stable": False}, {"remaining": True}, {"remaining": -1}, {"work_unit": "seconds"}):
            assert ask(source, "get_output", args | bad, error=True).startswith("invalid_selection:")
        first = ask(source, "get_output", args)
        follow = first["pagination"]["next_call"]["arguments"]
        assert ask(source, "get_output", dict(follow, remaining=21), error=True).startswith("stale_continuation:")
        last = ask(source, "get_output", follow)
        assert last == ask(source, "get_output", follow, request_id=19)
        summary, = [i["payload"] for i in last["items"] if i["payload"]["type"] == "work_rates"]
        forecast = summary["value"]["forecast"]
        assert forecast["status"] == "conditional" and forecast["remaining"] == "20"
        assert forecast["seconds"] == 20 and forecast["half_rates"] == [1, 1]


@needs_binary
def test_clipping_retains_call_order_and_rounded_input_precision_across_replayed_parts(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    calls = [{"ordinal": i, "norm": 10.0, "limit": 1.0, "norm_type": 2, "dtype": dtype,
              "source": "torch", "source_version": "2.6.0", "scope": "rank", "outcome": "completed",
              "algorithm": "norm", "gradients": "present"} for i, dtype in enumerate(("float32", "float16"), 1)]
    row = dict(_row(7, 12, 2.0), clipping={"version": 1, "omitted": 0, "calls": calls})
    path = _write(tmp_path / "r.jsonl", [row])
    source = Source(path)
    with mcp_reader.session(source):
        listing = ask(source, "list_outputs", {"calculations": True, "q": "clipping", "rank": 0})
        [descriptor] = listing["items"]
        generation = listing["generation"]
        args = dict(id=descriptor["id"], generation=generation, rank=0, attempt=7, limit=1)
        first = ask(source, "get_output", args)
        [item] = first["items"]
        assert item["payload"]["value"]["factor"] == 0.09999999403953552
        follow = first["pagination"]["next_call"]["arguments"]
        last = ask(source, "get_output", follow)
        assert ask(source, "get_output", follow, request_id=17) == last
        assert last["pagination"]["next_call"] is None
        [other] = last["items"]
        assert other["payload"]["value"]["factor"] == 0.0999755859375
        for i, derived in enumerate((item, other), 1):
            [ref] = derived["payload"]["inputs"]
            assert ref["ordinal"] == str(i)
            point = ask(source, "get_measurement", dict(id=ref["id"], generation=generation, rank=0,
                                                        attempt=7, step=12, ordinal=i, mode="point"))
            [sample] = point["items"]
            assert sample["kind"] == "recorded" and derived["kind"] == "derived"
            assert sample["payload"]["value"]["norm"] == calls[i - 1]["norm"]
        report = ask(source, "list_outputs", {"q": "clipping_summary"})
        aggregate, = report["items"]
        total, = ask(source, "get_output", dict(id=aggregate["id"], generation=report["generation"]))["items"]
        assert total["payload"]["attempted"]["reduced_calls"] == 2
        assert total["payload"]["attempted"]["call_fraction"] == 1
        assert total["payload"]["applied"]["call_fraction"] is None
        history = ask(source, "list_outputs", {"q": "history"})
        observation, = ask(source, "get_output", dict(id=history["items"][0]["id"],
                                                       generation=history["generation"]))["items"]
        assert observation["payload"]["clipping"]["result"] == "reduced"
        _write(path, [dict(row, step=13)])
        assert ask(source, "get_output", follow, error=True).startswith("stale_continuation:")


@needs_binary
def test_calculated_window_keeps_attempt_and_exclusive_end_when_an_update_is_replaced(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    rows = [dict(_row(9, 19, 1.0), step_skipped=False), dict(_row(9, 20, 2.0), step_skipped=True),
            dict(_row(2, 20, 3.0), step_skipped=False), dict(_row(2, 21, 4.0), step_skipped=True)]
    source = Source(_write(tmp_path / "r.jsonl.gz", rows, packed=True))
    with mcp_reader.session(source):
        listing = ask(source, "list_outputs", {"calculations": True, "q": "optimizer"})
        [descriptor] = [d for d in listing["items"] if d["payload"]["name"] == "optimizer"]
        args = dict(id=descriptor["id"], generation=listing["generation"], rank=0, from_step=20, to_step=21)
        for scope, expected, application in (({}, "2", "applied"), ({"attempt": 9}, "9", "skipped")):
            answer = ask(source, "get_output", args | scope)
            [item] = answer["items"]
            assert item["occurrence"]["attempt"] == expected and item["occurrence"]["step"] == "20"
            assert item["payload"]["value"]["application"] == application


@needs_binary
def test_derived_model_inputs_drill_into_the_selected_attempt_even_after_a_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    rows = [dict(_row(99, 2, 1.0), grad_norms={"w": 4.0}), dict(_row(5, 2, 2.0), grad_norms={"w": 0.0})]
    source = Source(_write(tmp_path / "r.jsonl", rows))
    with mcp_reader.session(source):
        catalog = ask(source, "list_outputs", {"calculations": True, "q": "model"})
        [model] = catalog["items"]
        generation = catalog["generation"]
        for scope, attempt, norm in (({}, 5, 0.0), ({"attempt": 99}, 99, 4.0)):
            page = ask(source, "get_output", dict(id=model["id"], generation=generation, rank=0, **scope))
            [parameter] = [item["payload"] for item in page["items"] if item["payload"]["type"] == "parameter"]
            assert parameter["value"]["reading"] == norm
            [ref] = parameter["inputs"]
            assert ref["attempt"] == str(attempt)
            point = ask(source, "get_measurement", dict(id=ref["id"], generation=generation, rank=0,
                                                        attempt=attempt, step=2, mode="point"))
            [sample] = point["items"]
            assert sample["payload"]["value"] == norm


@needs_binary
def test_derived_probe_and_rank_results_distinguish_masked_zero_and_missing_peer(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    attention = dict(rows=4, masked_rows=2, invalid_rows=1, query_len=2, key_len=2, entropy=[0, "nan"],
                     entropy_share=[0, "nan"], max_logit=[1, "-inf"], map=[[1, 0], [0, 0]])
    row = dict(_row(5, 4, 2.0), probe={"attention": {"block": attention}}, batch_plan={"world_size": 2},
               replica=dict(v=1, group=[0, 1], launch="private", projection="same",
                            params={"w": dict(fp=[3.0, 2.0], shape=[8], dtype="float32")}))
    source = Source(_write(tmp_path / "r.jsonl", [row]))
    with mcp_reader.session(source):
        catalog = ask(source, "list_outputs", {"calculations": True})
        ids = {item["payload"]["name"]: item["id"] for item in catalog["items"]}

        def read(name, kind):
            page = ask(source, "get_output", dict(id=ids[name], generation=catalog["generation"]))
            [item] = [x["payload"] for x in page["items"] if x["payload"]["type"] == kind]
            return item, page["coverage"]["status"]

        probe, _ = read("probes", "map")
        assert probe["value"]["matrix"] == [[1, 0], [None, None]]
        column, _ = read("experts", "expert_column")
        assert [cell["share"] for cell in column["value"]["cells"]] == [0.5, 0.5]
        comparison, state = read("replicas", "replica_comparison")
        assert state == "partial"
        assert comparison["status"] == "unavailable" and comparison["value"] is None and comparison["reason"]


@needs_binary
def test_missing_clip_calls_are_charged_to_their_attachment_once_across_page_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("TENSORQUILL_SERVER_BIN", str(BINARY))
    call = dict(norm=10.0, limit=1.0, norm_type=2, dtype="float32", source="torch", source_version="2.6.0",
                scope="rank", outcome="completed", algorithm="norm", gradients="present")
    rows = [dict(_row(7, step, 2.0), clipping=dict(version=1, omitted=omitted,
                                                  calls=[dict(call, ordinal=i) for i in range(1, kept + 1)]))
            for step, omitted, kept in [(12, 6, 0), (13, 4, 2), (14, 0, 1)]]
    source = Source(_write(tmp_path / "r.jsonl", rows))
    with mcp_reader.session(source):
        catalog = ask(source, "list_outputs", {"calculations": True, "q": "clipping"})
        [descriptor] = catalog["items"]
        for limit in (1, 32):
            args = dict(id=descriptor["id"], generation=catalog["generation"], rank=0, attempt=7, limit=limit)
            omissions = []
            retained = []
            while args:
                page = ask(source, "get_output", args)
                if "cursor" in args:
                    assert ask(source, "get_output", args, request_id=8) == page
                assert page["coverage"]["status"] == "partial"
                for gap in page["coverage"]["omissions"]:
                    omissions.append((gap["rank"], gap["attempt"], gap["step"], gap["count"]))
                for item in page["items"]:
                    where = item["occurrence"]
                    if where["ordinal"] is not None:
                        retained.append((where["step"], where["ordinal"]))
                following = page["pagination"]["next_call"]
                args = following and following["arguments"]
            assert omissions == [(0, "7", "12", 6), (0, "7", "13", 4)]
            assert retained == [("13", "1"), ("13", "2"), ("14", "1")]
