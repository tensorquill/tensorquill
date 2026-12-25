"""Privacy of the labels and configuration a researcher records or reads."""

import json
from pathlib import Path

import pytest

from tensorquill import manifest


def test_signed_urls_lose_credentials_parameters_and_fragments_even_inside_text():
    for url in ("https//user:hidden@bucket/train?X-Amz-Signature=hidden",
                "s3://alice：hidden＠bucket/train", "https://bucket.123/train"):
        assert manifest.sanitize_url(url) == manifest.sanitize_text(url) == "<redacted:unparseable_uri>"
    read = manifest.find_manifest({"name": "https://user:hidden@bucket/train"})
    assert read["name"] == "https://bucket/train"
    assert read["omissions_and_redactions"]["counts"] == {"redacted_credential": 1}
    for url, clean in (
        ("https://name:password@bucket.s3.amazonaws.com/train;private?X-Amz-Signature=hidden#part",
         "https://bucket.s3.amazonaws.com/train"),
        ("gs://bucket/train?X-Goog-Signature=hidden", "gs://bucket/train"),
        ("https://blob.core.windows.net/set?sv=1&sig=hidden", "https://blob.core.windows.net/set"),
        ("https://ghp_hidden@github.com/org/repo", "https://github.com/org/repo"),
        ("https://user:@[::1]:8080/path;secret/next", "https://[::1]:8080/path"),
        ("https://name;secret@Host:443/train", "https://Host:443/train"),
        ("s3://public/train", "s3://public/train"),
        ("https://example.org/file:443/https:/data", "https://example.org/file:443/https:/data"),
        ("http://s3:9000/train", "http://s3:9000/train"),
        ("https://file:443/docs", "https://file:443/docs"),
        ("https://[::1]:443/train", "https://[::1]:443/train"),
        ("wss://127.0.0.1:65535/train", "wss://127.0.0.1:65535/train"),
        ("https://auth:443/train", "https://auth:443/train"),
        ("https://api-key.com:2345/path", "https://api-key.com:2345/path"),
        ("https://%65xample.org/home/me?sig=hidden", "https://%65xample.org/home/me"),
        ("https://[::ffff:192.0.2.128]/x", "https://[::ffff:192.0.2.128]/x"),
    ):
        assert manifest.sanitize_url(url) == clean
        assert manifest.sanitize_text(f"--data {url} --epochs 2") == f"--data {clean} --epochs 2"
    for url in ("https://[bad", "https:///private", "https://user@host:bad/path", "https://host:99999"):
        assert manifest.sanitize_url(url) == "<redacted:unparseable_uri>"
    for url in ("https://host;hidden?q=x", "https://user:pass word@host/data",
                "https://name secret@host/data", "https://[::1]hidden/",
                "https:/user:pass@host/train?sig=hidden", "https://host/my file?X-Amz-Signature=hidden",
                "--data https://host/a b;hidden", "s3:/bucket/private?sig=hidden",
                "https:bucket.example/train?X-Amz-Signature=hidden",
                "https://bucket/train?X-Amz-Signature=\nhidden", "https://bucket/train?sig= hidden",
                "https://host/my file?X-Amz-Signature=hidden&next=https://example.org/x"):
        assert manifest.sanitize_text(url) == "<redacted:unparseable_uri>"
    for authority in ("bad|host", "h<o>st", "a^b", "a%ff", "a%00", "a%40b", "a%3Ab", "a%2Fb", "a%zz", "127.1"):
        url = f"s3://{authority}/hidden"
        assert manifest.sanitize_url(url) == manifest.sanitize_text(url) == "<redacted:unparseable_uri>"
    for text in ("--data https\u200b://alice:hidden@bucket/train?sig=hidden", "file\u200b://corp/share/hidden",
                 "https://public/train,https: /corp/hidden"):
        assert manifest.sanitize_text(text) == "<redacted:unparseable_uri>"
    assert manifest.sanitize_text("https ://user:pass@host/train?sig=hidden") == "<redacted:unparseable_uri>"
    assert manifest.sanitize_text("https://public/train,https ://corp/hidden") == "<redacted:unparseable_uri>"
    assert manifest.sanitize_text("url https://host/train,custom://bucket/hidden") == "url <redacted:unparseable_uri>"
    assert manifest.sanitize_text("https://host/a@b https://host/train,file://corp/hidden") == "<redacted:private_path>"
    assert manifest.sanitize_url("https://host/" + chr(0xdcff) + "?sig=hidden") == "https://host/-"
    for tail in ("a@b@host", "host/private@other", "host?a=b@other", "host#private@other"):
        assert manifest.sanitize_url("https://" + tail) == "<redacted:credential>"
    for url in ("https://[::1%eth0]/train", "wss://127.1%E2%80%8B/train"):
        assert manifest.sanitize_url(url) == manifest.sanitize_text(url) == "<redacted:unparseable_uri>"
    assert manifest.sanitize_text("https://public/train,file://corp/share/hidden") == "<redacted:private_path>"
    assert manifest.sanitize_text("https://public/train,https:/bucket/hidden") == "<redacted:unparseable_uri>"


def test_private_paths_are_hashless_and_public_ids_and_relative_names_survive():
    public = ["meta-llama/Llama-3.1-8B", "samples/corpus.jsonl", "data/team/train", "./cache", "train/loss"]
    paths = [f"/{root}/private/run" for root in
             ("Users", "home", "root", "mnt", "Volumes", "scratch", "workspace", "data", "tmp", "var", "private", "opt")]
    public += ["org/mask-language-modeling-base", "runs/task-abcdefghijklmnopq", "facebook/mask-former-swin-base-ade"]
    paths += ["file:///Users/Alice Cooper/private", r"C:\Users\hidden", "D:/private", r"\\host\share\private", "//host/share",
              "file:///Users/me/private", "file://host/%2Fmnt/hidden", "../outside", "--out=/tmp/private",
              "src:/home/hidden", r"public;C:\Users\hidden", r"public;\\host\hidden",
              "`/home/hidden`", "</home/hidden>"]
    for path in paths:
        assert manifest.sanitize_text(path) == "<redacted:private_path>"
    assert manifest.sanitize_text(r"--data=s3://public/a --save=/mnt/hidden") == "<redacted:private_path>"
    assert manifest.sanitize_url("file:///tmp/hidden") == "<redacted:private_path>"
    assert [manifest.sanitize_text(text) for text in public] == public
    cleaned = manifest.clean_config({"public": public, "paths": paths})
    assert cleaned == {"public": public, "paths": [{"_tq_redacted": "redacted_private_path"}] * len(paths)}


def test_token_formats_and_auth_headers_are_removed_under_innocent_names():
    for message in ('request rejected: {"api_key":"hidden"}', "request rejected: {'token': 'hidden'}",
                    r'api_key\\": "hidden"'):
        assert manifest.clean_config({message: "hidden"}) == {
            "<redacted:credential>": {"_tq_redacted": "redacted_credential"}}
        assert manifest.sanitize_text(message) == "<redacted:credential>"
    tokens = [prefix + "A" * 36 for prefix in (
        "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "hf_", "sk-", "sk-proj-", "sk-ant-",
        "xoxb-", "xoxa-", "xoxp-", "xoxr-", "xoxs-", "glpat-", "wandb_",
    )]
    tokens += ["AKIA" + "Z" * 16, "ASIA" + "X" * 16, "AIza" + "b" * 35, "BEARER hidden",
               "Authorization: bAsIc dXNlcjpwYXNz", "-----BEGIN RSA PRIVATE KEY-----\nhidden\n",
               "eyJabcdefghijk.eyJ01234567890.abcdefghijk", "--api-key=hidden", "token: hidden"]
    for token in tokens:
        assert manifest.sanitize_text(token) == "<redacted:credential>"
    class Number(float):
        def __str__(self):
            return "Bearer hidden"

    assert manifest.clean_config({"loss": Number("nan")}) == {"loss": "nan"}
    repeated = "eyJ" * 10000 + "."
    assert manifest.sanitize_text(repeated) == repeated
    assert manifest.sanitize_url("https://host/a/" + tokens[0]) == "<redacted:credential>"
    assert manifest.clean_config({"pad_token": tokens}) == {
        "pad_token": [{"_tq_redacted": "redacted_credential"}] * len(tokens)
    }


def test_mixed_case_secret_keys_hide_the_entire_value_but_keep_training_options():
    keys = (
        "token", "Secret", "myPassword", "db-PASSWD", "pwd", "service.api_key", "aPiKeY", "AccessKeyId",
        "secretKey", "private_key", "CLIENT-SECRET", "dbAuth", "Authorization", "Bearer", "cookie",
        "credential", "Credentials", "dsn", "sas_token", "signing_key", "webhookURL", "hf_token",
        "wandb_api_key", "AWS_SESSION_TOKEN", "access_token_id", "tokenizer.authToken",
    )
    options = {
        "max_tokens": 16, "num_tokens": 8, "total_tokens": 8, "tokens_per_batch": 8, "tokens_per_step": 8,
        "token_id": 2, "token_ids": [1, 2], "pad_token": "[PAD]", "eos_token": "</s>", "eos_token_id": 1,
        "bosToken": "<s>", "unk_token": "?", "sep_token": "|", "cls_token": "[CLS]", "mask_token": "[MASK]",
        "special_tokens": [], "added_tokens": [], "token_entropy": 0.3, "tokenizer": "org/model",
        "tokenizer_name": "model", "tokenizer_class": "SomeTokenizer", "token_type_ids": [1], "loss_tokens": 0,
        "sequence_tokens": 8, "supervised_tokens": 6, "valid_tokens": 6, "author": "team", "dropout": False,
    }
    for key in keys:
        for assignment in (f"{key}=hidden", f"--{key}: hidden"):
            assert manifest.sanitize_text(assignment) == "<redacted:credential>"
            assert manifest.clean_config({assignment: "hidden"}) == {
                "<redacted:credential>": {"_tq_redacted": "redacted_credential"}}
    for key in (*options, "tokenIDs", "tokenTypeIDs"):
        assert manifest.sanitize_text(f"{key}=1") == f"{key}=1"
        assert manifest.clean_config({key: 1}) == {key: 1}
    for value in ("hidden", {"nested": ["hidden"]}, ["hidden"]):
        config = {"options": options, "extra": [dict.fromkeys(keys, value)]}
        assert manifest.clean_config(config) == {
            "options": options, "extra": [dict.fromkeys(keys, {"_tq_redacted": "redacted_credential"})],
        }
        assert config["extra"][0]["token"] is value

    class PretendInt(dict):
        @property
        def __class__(self):
            return int

    nested = {"extra": PretendInt(seed=7, password="hidden", path="/home/hidden")}
    expected = {"extra": {"seed": 7, "password": {"_tq_redacted": "redacted_credential"},
                          "path": {"_tq_redacted": "redacted_private_path"}}}
    assert manifest.clean_config(nested) == expected
    assert manifest.find_manifest({"config": nested})["config"] == expected


def test_sensitive_keys_cannot_leak_or_overwrite_benign_fields():
    path = {"_tq_redacted": "redacted_private_path"}
    config = {"/home/hidden": "hidden", "<redacted:private_path>": 17,
              "nested": {"https://store/object?sig=hidden": 12, "ghp_hidden": "hidden"}}
    safe = manifest.clean_config(config)
    assert safe == {"<redacted:private_path>": 17, "<redacted:private_path>#2": path,
                    "nested": {"https://store/object": 12,
                               "<redacted:credential>": {"_tq_redacted": "redacted_credential"}}}
    assert manifest.clean_config(safe) == safe
    signed = {"https://bucket/file?sig=hidden": "signed", "https://bucket/file": "original"}
    keys = manifest.clean_config(signed)
    assert len(keys) == 2 and keys["https://bucket/file"] == "original"
    assert "signed" in keys.values() and manifest.clean_config(keys) == keys

    # Removing malformed URLs can make a short key longer than its allowance.
    expanding = "x" * 110 + " https://[bad"
    assert len(compact(expanding)) == 125
    assert len(compact(manifest.sanitize_text(expanding))) > 128
    doc = build({"seed": 3, expanding: 1, "nested": {expanding: 2}, "<redacted:key>": 4})
    assert doc["config"] == {"seed": 3, "nested": {"_tq_truncated": True, "type": "dict", "len": 1},
                             "<redacted:key>": 4}
    assert doc["omissions_and_redactions"]["counts"]["keys_omitted"] == 1
    assert "sha256" not in compact(doc).decode()

    class Meta(type):
        def __hash__(cls):
            raise RuntimeError("hidden")

    class Config(dict, metaclass=Meta):
        pass

    assert manifest.clean_config(Config(seed=7, path="/home/hidden")) == {"seed": 7, "path": path}

    from collections import UserDict

    class MappingMeta(type(UserDict)):
        def __hash__(cls):
            raise RuntimeError("hidden")

        @property
        def __name__(cls):
            raise RuntimeError("hidden")

    class Options(UserDict, metaclass=MappingMeta):
        pass

    options = Options(seed=7, path="/home/hidden")
    options["self"] = options
    assert manifest.find_manifest({"config": options})["config"] == {
        "seed": 7, "path": path, "self": "<cut: holds a Options it is inside>"}


def hostile_metadata():
    url = "https://hidden:pass@storage.example/shard;hidden?sig=hidden#hidden"
    return dict(project="ghp_hidden", name=url, group="/home/hidden", tags=["v1", url, "Bearer hidden"],
                config={"seed": 2**100 + 1, "eos_token_id": 1, "remote": url, "nested": [{"auth": "hidden"}],
                        "local": "/tmp/hidden", "model": "org/model"})


def assert_scrubbed(document):
    assert "hidden" not in json.dumps(document)
    url = "https://storage.example/shard"
    assert document["project"] == "redacted"
    assert document["name"] == url
    assert document["group"] == "<redacted:private_path>"
    assert document["tags"] == ["v1", url, "<redacted:credential>"]
    assert document["config"] == {
        "seed": 2**100 + 1, "eos_token_id": 1, "remote": url, "model": "org/model",
        "nested": [{"auth": {"_tq_redacted": "redacted_credential"}}],
        "local": {"_tq_redacted": "redacted_private_path"},
    }
    assert document["run_id"] == "trial"
    assert document["omissions_and_redactions"]["counts"] == {
        "redacted_credential": 3, "redacted_signed_url": 3, "redacted_private_path": 2,
    }


def test_local_and_streamed_files_contain_only_sanitized_metadata(toy_moe, tmp_path, monkeypatch):
    from test_run_manifest import real_server, streamed

    store = tmp_path / "store"
    server = real_server(store)
    try:
        streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, "trial", **hostile_metadata())
    finally:
        assert server.terminate() == 0
    local = json.loads((tmp_path / "local/trial.run.json").read_text())
    remote = json.loads((store / "runs/trial/run.json").read_text())
    assert_scrubbed(local)
    assert_scrubbed(remote)
    assert json.dumps(local, sort_keys=True) == json.dumps(remote, sort_keys=True)


def test_old_files_and_mappings_are_scrubbed_without_mutation_or_double_counting(tmp_path, caplog):
    import warnings
    from collections import UserDict

    class Readable(UserDict):
        @property
        def __class__(self):
            raise RuntimeError("hidden")

        def __bool__(self):
            raise RuntimeError("Bearer hidden")

    class Unreadable(UserDict):
        def __iter__(self):
            raise RuntimeError("/home/hidden")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        valid = Readable(name="public")
        target = tmp_path / "direct.run.json"
        assert manifest.find_manifest(valid) == {"name": "public"}
        assert manifest.manifest_to_send(valid) == ({"name": "public"}, None)
        assert manifest.write_manifest(target, valid)
        invalid = Unreadable(name="hidden")
        assert manifest.find_manifest(invalid) is None
        sent, warning = manifest.manifest_to_send(invalid)
        assert sent is None and isinstance(warning, str) and warning and "hidden" not in warning
        assert "hidden" not in caplog.text
        caplog.clear()
        assert manifest.write_manifest(target, invalid) is False
        assert caplog.text and "hidden" not in caplog.text
        assert json.loads(target.read_text()) == {"name": "public"}

    deep = {"seed": 7, "path": "/home/hidden"}
    for _ in range(32):
        deep = {"x": deep}
    read = manifest.find_manifest({"config": deep})
    assert manifest.find_manifest(read) == read
    leaf = read["config"]
    for _ in range(32):
        leaf = leaf["x"]
    assert leaf == {"seed": 7, "path": {"_tq_redacted": "redacted_private_path"}}

    fixture = json.loads((Path(__file__).parent / "fixtures/manifest_privacy.json").read_text())
    read = manifest.find_manifest(fixture["input"])
    assert json.dumps(read, sort_keys=True) == json.dumps(fixture["expected"], sort_keys=True)
    old = dict(schema_version=1, run_id="trial", **hostile_metadata())
    raw = json.dumps(old)
    path = tmp_path / "trial.run.json"
    path.write_text(raw)
    safe = manifest.read_manifest(path)
    assert_scrubbed(safe)
    assert manifest.find_manifest(old, "trial") == safe
    assert manifest.find_manifest(old, "different") is None
    assert manifest.find_manifest({"tags": [{"token": "hidden"}]})["tags"] == [
        {"token": {"_tq_redacted": "redacted_credential"}}
    ]
    bad = {"tags": {"token": "hidden"}, "group": ["/home/hidden"], "project": {"auth": "hidden"},
           "name": {"auth": "hidden"}, "role": {"token": "hidden"}}
    for reader in (manifest.find_manifest, lambda doc: manifest.manifest_to_send(doc)[0]):
        assert "hidden" not in json.dumps(reader(bad))
    partial = {"config": {"password": "hidden"}, "omissions_and_redactions": {
        "counts": {"redacted_signed_url": 1, "/tmp/hidden": 5}, "examples": ["/home/hidden"]}}
    merged = manifest.find_manifest(partial)
    assert merged["omissions_and_redactions"] == {
        "counts": {"redacted_signed_url": 1, "redacted_credential": 1}}
    assert manifest.find_manifest(merged) == merged
    assert manifest.run_block("trial", old) == {
        "project": "redacted", "name": "https://storage.example/shard", "run_id": "trial",
    }
    assert manifest.manifest_to_send(old) == (safe, None)
    assert manifest.manifest_to_send(safe) == (safe, None)
    assert json.dumps(old) == path.read_text() == raw
    copy = tmp_path / "copy.run.json"
    assert manifest.write_manifest(copy, old)
    assert json.loads(copy.read_text()) == safe

    setup = {
        "run_id": "trial", "created_at": "2026-12-01T00:00:00Z", "run_id_source": "Bearer hidden",
        "readers": {"dataset": ["/home/hidden/model", "org/model"]},
        "numerical_settings": {"settings": {"env": {"value": "Bearer hidden", "cut_from_length": 200}},
                               "earlier_starts": [{"settings": {"env": {"value": ":4096:8"},
                                                                 "mode": {"not_read": "Basic hidden"}}}]},
        "hardware": {"accelerator": {"value": "https://unit.test/device?sig=hidden", "cut_from_length": 201},
                     "model": {"value": "safe", "cut_from_length": 202},
                     "memory_per_device_bytes": {"value": [2**100 + 1]}},
        "earlier_attempts": [{"hardware": {"accelerator": "/mnt/hidden"}, "sdk_version": "https://[hidden"}],
        "capture": {"every": 7, "token": False, "mode": "Bearer hidden"},
        "sdk_version": "/tmp/hidden", "torch_version": "https://[hidden", "python_version": "Bearer hidden",
        "versions": {"package": "https://unit.test/pkg?sig=hidden"}, "git": {"remote": "https://unit.test/repo?sig=hidden"},
        "distributed": {"backend": "/home/hidden", "enabled": True},
        "omissions_and_redactions": {"counts": {"keys_omitted": 1}, "sample_paths": ["config.1"]},
    }
    raw = compact(setup)
    path.write_bytes(raw)
    safe = manifest.read_manifest(path)
    assert "hidden" not in compact(safe).decode()
    assert safe["run_id"] == "trial" and safe["created_at"] == "2026-12-01T00:00:00Z"
    assert safe["readers"]["dataset"] == ["<redacted:private_path>", "org/model"]
    assert safe["numerical_settings"]["settings"]["env"] == {"value": "<redacted:credential>"}
    assert safe["numerical_settings"]["earlier_starts"][0]["settings"]["env"] == {"value": ":4096:8"}
    assert safe["hardware"]["accelerator"] == {"value": "https://unit.test/device"}
    assert safe["hardware"]["model"] == {"value": "safe", "cut_from_length": 202}
    assert safe["hardware"]["memory_per_device_bytes"]["value"] == [2**100 + 1]
    assert safe["capture"] == {"every": 7, "token": False, "mode": "<redacted:credential>"}
    assert safe["omissions_and_redactions"] == {
        "counts": {"keys_omitted": 1, "redacted_private_path": 4, "redacted_credential": 5,
                   "redacted_signed_url": 3, "redacted_unparseable_uri": 2},
        "sample_paths": ["config.1"], "additional_paths_omitted": 14,
    }
    assert manifest.find_manifest(setup) == manifest.find_manifest(safe) == safe
    assert manifest.manifest_to_send(setup) == (safe, None)
    assert compact(manifest.manifest_to_send(safe)[0]) == compact(safe)
    assert manifest.numerical_settings(setup)["settings"] == safe["numerical_settings"]["settings"]
    assert manifest.hardware_of(setup)["accelerator"] == safe["hardware"]["accelerator"]
    assert path.read_bytes() == compact(setup) == raw


def test_failed_metadata_access_is_isolated_and_disabled_capture_never_inspects_it(tmp_path, monkeypatch, caplog):
    import warnings
    from argparse import Namespace

    import pytest
    import torch
    import tensorquill

    accessed = []

    class Config(dict):
        def items(self):
            accessed.append("config")
            raise RuntimeError("/home/hidden")

    class Tags:
        def __iter__(self):
            accessed.append("tags")
            raise RuntimeError("Bearer hidden")

    class Meta(type):
        def __getattribute__(cls, name):
            if name in ("__iter__", "__dict__"):
                raise RuntimeError("hidden")
            return super().__getattribute__(name)

        @property
        def __dict__(cls):
            raise RuntimeError("hidden")

        @property
        def __mro__(cls):
            raise RuntimeError("hidden")

    class Role(str):
        def strip(self):
            raise RuntimeError("hidden")

    class Labels(list, metaclass=Meta):
        @property
        def __class__(self):
            raise RuntimeError("hidden")

    def forbidden(*args, **kwargs):
        pytest.fail("CUDA initialization attempted while recording labels")

    def no_format(*args, **kwargs):
        pytest.fail("formatting a tensor may read the device")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setenv("TENSORQUILL_PROJECT", "/home/hidden")
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    metadata = dict(role=Role("trainer"), config=Config(a=1), tags=Tags(), name="https://[hidden", group="secret=hidden")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tensorquill.init(model, enabled=False, **metadata).close()
        assert not accessed
        assert manifest.clean_tags(Labels(["public"])) == ["public"]
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "__str__", no_format)
            patch.setattr(torch.Tensor, "__repr__", no_format)
            patch.setattr(torch.Tensor, "__format__", no_format)
            value = torch.ones(1)
            assert manifest.clean_tags([value]) == ["<Tensor>"]
            assert manifest.clean_config({value: value}) == {"<Tensor>": "<Tensor>"}

            class TensorName(type):
                @property
                def __name__(cls):
                    return value

            class Weights(set, metaclass=TensorName):
                pass

            containers = [{value}, Namespace(weight=value), Weights([value])]
            assert manifest.clean_tags(containers) == ["<set>", "<Namespace>", "<set>"]
            assert manifest.clean_config({"inputs": containers}) == {"inputs": ["<set>", "<Namespace>", "<set>"]}
        error = RuntimeError("training exception")
        with pytest.raises(RuntimeError) as caught:
            with tensorquill.init(model, sink=tensorquill.JsonlSink(tmp_path / "trial.rank0.jsonl"),
                                  run_id="trial", **metadata) as session:
                model(torch.ones(1, 2)).sum().backward()
                optimizer.step()
                raise error
        assert caught.value is error
    assert sorted(accessed) == ["config", "tags"]
    assert session.manifest["config"] == {} and session.manifest["tags"] == []
    assert session.manifest["name"] == "<redacted:unparseable_uri>"
    assert session.manifest["group"] == "<redacted:credential>"
    assert "hidden" not in caplog.text + (tmp_path / "trial.run.json").read_text()
    assert "config" in caplog.text and "tags" in caplog.text
    assert (tmp_path / "trial.rank0.jsonl").read_text()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        direct = {"name": "trial", "config": Config(a=1)}
        path = tmp_path / "direct.run.json"
        assert manifest.write_manifest(path, direct)
        sent, reason = manifest.manifest_to_send(direct)
        assert reason is None
        for document in (json.loads(path.read_text()), manifest.find_manifest(direct), sent):
            assert document["name"] == "trial"
            assert "config" not in document
            assert "hidden" not in json.dumps(document)
        assert "hidden" not in caplog.text

    class ErrorMeta(type):
        @property
        def __name__(cls):
            raise RuntimeError("hidden") from None

    class WriteError(RuntimeError, metaclass=ErrorMeta):
        pass

    def fail_write(*args, **kwargs):
        raise failure("hidden")

    with warnings.catch_warnings(), monkeypatch.context() as patch:
        warnings.simplefilter("error")
        patch.setattr(Path, "write_text", fail_write)
        for failure in (type("Bearer hidden", (RuntimeError,), {}), WriteError):
            caplog.clear()
            assert manifest.write_manifest(path, {"name": "trial"}) is False
            assert caplog.text and "hidden" not in caplog.text


def test_offline_redaction_never_attempts_optional_imports(tmp_path):
    from test_import_without_torch import BLOCK_OPTIONAL, _run

    result = _run(tmp_path, BLOCK_OPTIONAL + """
from tensorquill.manifest import find_manifest, sanitize_text, sanitize_url
assert sanitize_text("Bearer hidden") == "<redacted:credential>"
assert sanitize_url("s3://data/shard?sig=hidden") == "s3://data/shard"
assert find_manifest({"config": {"path": "/tmp/hidden"}})["config"]["path"] == {
    "_tq_redacted": "redacted_private_path"}
assert not attempted, attempted
""")
    assert result.returncode == 0, result.stderr


def test_a_redacted_leaf_at_the_depth_limit_survives_repeated_reads(tmp_path):
    import pytest

    config = {"path": "/home/hidden"}
    for _ in range(manifest.CONFIG_DEPTH - 1):
        config = {"next": config}
    document = manifest.find_manifest({"config": config})
    assert manifest.find_manifest(document) == document
    leaf = document["config"]
    for _ in range(manifest.CONFIG_DEPTH - 1):
        leaf = leaf["next"]
    assert leaf["path"] == {"_tq_redacted": "redacted_private_path"}

    class Label(str):
        def __eq__(self, other):
            return True

    forged = {"_tq_redacted": Label("/home/hidden")}
    for _ in range(32):
        forged = {"x": forged}
    path = tmp_path / "forged.run.json"
    assert manifest.write_manifest(path, {"config": forged})
    with pytest.warns(RuntimeWarning, match="32 levels"):
        assert "hidden" not in json.dumps(manifest.clean_config(forged))
    assert "hidden" not in path.read_text()

    # The outer manifest and the leaf bring the document to 100 nested objects.
    config = {"seed": 2**100 + 1, "path": "/home/hidden", "password": "hidden"}
    for _ in range(98):
        config = {"x": config}
    legacy = {"config": config}
    path = tmp_path / "legacy.run.json"
    path.write_text(json.dumps(legacy))
    safe = manifest.read_manifest(path)
    leaf = safe["config"]
    for _ in range(98):
        leaf = leaf["x"]
    assert leaf == {"seed": 2**100 + 1, "path": "<redacted:private_path>", "password": "<redacted:credential>"}
    assert safe["omissions_and_redactions"]["counts"] == {"redacted_private_path": 1, "redacted_credential": 1}
    assert manifest.manifest_to_send(legacy) == manifest.manifest_to_send(safe) == (safe, None)
    assert manifest.write_manifest(path, legacy)
    assert json.loads(path.read_text()) == manifest.read_manifest(path) == safe
    assert manifest.write_manifest(path, safe)
    assert json.loads(path.read_text()) == manifest.read_manifest(path) == safe


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def start_identity(document):
    block = document["numerical_settings"]
    assert len(block["origin"]) == 32 and block["origin_start"] >= 1
    return {"origin": block["origin"], "origin_start": block["origin_start"]}


def marked(document, path):
    """`document` with the start identity that the run folder's file at `path` carries. A built manifest
    has none: the file gets it when it is written, and the folder's file is what a run sends."""
    pair = start_identity(json.loads(path.read_bytes()))
    return {**document, "numerical_settings": {**document["numerical_settings"], **pair}}


def unmarked(document):
    block = {k: v for k, v in document["numerical_settings"].items() if k not in ("origin", "origin_start")}
    return {**document, "numerical_settings": block}


def build(config, **kwargs):
    return manifest.build_manifest(run_id="bounded", run_id_source="explicit", project="test",
                                   name=kwargs.pop("name", "baseline"), config=config, **kwargs)


def test_large_subtrees_leave_room_for_scalars_and_each_other(tmp_path):
    matrix = [[i] * 256 for i in range(256)]
    config = {"matrix": matrix, "small": {"levels": list(range(128))},
              "nested": {"other": list(range(256))}, "local_checkpoint": "/home/private-cache",
              "apiKey": {"token": "private-token"}, "lr": 0.001, "seed": 2**127 + 5}
    doc = build(config)
    clean = doc["config"]
    assert clean["lr"] == 0.001 and clean["seed"] == 2**127 + 5
    assert clean["local_checkpoint"] == {"_tq_redacted": "redacted_private_path"}
    assert clean["apiKey"] == {"_tq_redacted": "redacted_credential"}
    assert clean["matrix"] == {"_tq_truncated": True, "type": "list", "len": 256}
    assert clean["small"] == config["small"] and clean["nested"] == config["nested"]
    assert "private-" not in compact(doc).decode()
    assert config["matrix"] is matrix and config["matrix"][-1][-1] == 255
    assert manifest.clean_config(config) == clean

    class Eager(dict):
        def items(self):
            pytest.fail("a subtree already wider than the item limit must not be expanded")

    too_many = Eager({str(i): i for i in range(257)})
    assert manifest.clean_config({"large": too_many, "lr": 0.1, "seed": 3}) == {
        "lr": 0.1, "seed": 3, "large": {"_tq_truncated": True, "type": "dict", "len": 257},
    }

    # A converted scalar can itself contain an enormous collection of cells.
    assert len(compact(manifest.clean_tags([matrix]))) <= 1024
    # Capture does not assume every integer in a configuration is a seed.
    huge = build({"integer": 10**400, "seed": 2**127 + 5})["config"]
    assert huge["seed"] == 2**127 + 5
    assert huge["integer"] == {"_tq_truncated": True, "type": "int"}
    integer = 10**5000
    marker = {"_tq_truncated": True, "type": "int"}
    for tag, value, expected in (("direct", integer, marker), ("nested", [integer, 4], [marker, 4])):
        doc = build({"extra": value, "note": "ordinary", "lr": 0.01, "seed": 17})
        assert doc["config"]["lr"] == 0.01 and doc["config"]["seed"] == 17
        path = tmp_path / f"{tag}.run.json"
        assert manifest.write_manifest(path, doc)
        sent, warning = manifest.manifest_to_send(marked(doc, path))
        assert sent["config"] == {"extra": expected, "note": "ordinary", "lr": 0.01, "seed": 17}
        assert sent["omissions_and_redactions"]["counts"] == {"field_truncated_size_limit": 1}
        assert warning is None and "config_left_out" not in sent
        assert compact(sent) == path.read_bytes() and manifest.find_manifest(sent) == sent

    # The integer is one Python scalar but its JSON marker occupies three nodes.
    def nodes(value):
        if isinstance(value, dict):
            return 1 + sum(map(nodes, value.values()))
        if isinstance(value, list):
            return 1 + sum(map(nodes, value))
        return 1

    for tail in (248, 250):
        matrix = [[0] * 255 for _ in range(7)] + [[0] * tail]
        doc = build({"lr": 0.1, "seed": 17, "extra": integer, "matrix": matrix})
        assert doc["config"]["extra"] == integer
        path = tmp_path / f"node-limit-{tail}.run.json"
        assert manifest.write_manifest(path, doc)
        sent, warning = manifest.manifest_to_send(marked(doc, path))
        assert warning is None and compact(sent) == path.read_bytes()
        assert sent["config"]["extra"] == marker
        assert sent["config"]["lr"] == 0.1 and sent["config"]["seed"] == 17
        assert nodes(sent["config"]) <= 2048
        if tail == 248:
            assert nodes(sent["config"]) == 2048 and sent["config"]["matrix"] == matrix


def test_only_clean_complete_values_are_fingerprinted(monkeypatch):
    import hashlib

    clean = {f"w{i:03}": "x" * 200 for i in range(150)}
    dirty = {**clean, "cache": "/home/private-cache", "token": "private-key"}
    seed = 2**120 + 42
    text = "🙂" * 128
    config = {"words": clean, "dirty": dirty, "text": text, "seed": seed,
              "query": "https://example.org/" + "x" * 520 + "?sig=private-value",
              "oversized": ["short"] * 256 + ["/home/private-cache"],
              "a" * 126: "x" * 510, "b" * 127: "private-extra"}
    result = build(config)
    kept = result["config"]
    assert kept["words"] == {"_tq_truncated": True, "type": "dict", "len": 150,
                             "sha256": hashlib.sha256(compact(clean)).hexdigest()[:16]}
    assert kept["text"] == {"_tq_truncated": True, "type": "str", "len": 128,
                            "sha256": hashlib.sha256(compact(text)).hexdigest()[:16]}
    assert "sha256" not in compact([kept["dirty"], kept["query"], kept["oversized"]]).decode()
    assert "private-" not in compact(result).decode()
    assert kept["seed"] == seed and kept["a" * 126] == "x" * 510 and "b" * 127 not in kept
    assert len(compact(kept)) <= 20_480
    almost = {f"w{i:03}": "x" * 191 for i in range(100)}
    limited = build({"note": "x" * 510, "words": almost})["config"]
    assert limited["words"]["sha256"] == hashlib.sha256(compact(almost)).hexdigest()[:16]

    words = {str(i): "x" * 510 for i in reversed(range(256))}
    expected = hashlib.sha256(compact(dict(sorted(words.items())))).hexdigest()[:16]
    encode = json.dumps
    sizes = []

    def bounded(*args, **kwargs):
        text = encode(*args, **kwargs)
        sizes.append(len(text))
        return text

    with monkeypatch.context() as patch:
        patch.setattr(json, "dumps", bounded)
        assert manifest.clean_config({"words": words})["words"]["sha256"] == expected
    assert max(sizes, default=0) <= 20_480, "oversized configuration serialized in full"
    cycle = []
    cycle.append(cycle)
    with pytest.warns(RuntimeWarning, match="inside itself"):
        doc = build({"cycle": cycle, "words": words})
    assert doc["config"]["words"]["sha256"] == expected
    assert doc["omissions_and_redactions"]["counts"] == {"field_truncated_size_limit": 2}


def test_flat_configs_have_bounded_work_and_safe_omission_counts():
    from collections import OrderedDict, UserDict, defaultdict, deque

    class Counted(dict):
        seen = 0

        def items(self):
            for pair in super().items():
                self.seen += 1
                yield pair

    values = Counted({f"field_{i}": i for i in range(100_000)})
    assert len(manifest.clean_config(values)) == 256
    assert values.seen <= 2_047
    middle = build({**{f"x{i}": i for i in range(1500)}, "lr": 1e-4, "seed": 13,
                    **{f"y{i}": i for i in range(1500)}})
    assert middle["config"]["lr"] == 1e-4 and middle["config"]["seed"] == 13
    doc = build({**values, "lr": 1e-4, "seed": 13})
    assert doc["config"]["lr"] == 1e-4 and doc["config"]["seed"] == 13
    ledger = doc["omissions_and_redactions"]
    assert ledger["counts"]["keys_omitted"] == 100_002 - len(doc["config"])
    assert len(ledger["sample_paths"]) == 32
    assert ledger["additional_paths_omitted"] == ledger["counts"]["keys_omitted"] - 32
    assert manifest.find_manifest(doc) == doc

    front = {str(i): i for i in range(3000)}
    for kind in (dict, OrderedDict, UserDict):
        wide = kind({**front, "lr": 0.01, "seed": 2**80 + 1})
        doc = build(wide)
        assert doc["config"]["lr"] == 0.01 and doc["config"]["seed"] == 2**80 + 1
        assert doc["omissions_and_redactions"]["counts"] == {"keys_omitted": 3002 - 256}
        wide["seed"] = "/home/private-seed"
        doc = build(wide)
        assert doc["config"]["seed"] == {"_tq_redacted": "redacted_private_path"}
        ledger = doc["omissions_and_redactions"]
        # A direct lookup doesn't reveal a position. Only scanned omissions can be sampled.
        assert ledger["sample_paths"] == [f"config.{i}" for i in range(254, 286)]
        assert ledger["additional_paths_omitted"] == 3002 - 256 + 1 - 32
    defaults = defaultdict(lambda: pytest.fail("lookup created a missing value"), front, seed=7)
    assert manifest.clean_config(defaults)["seed"] == 7
    assert "lr" not in defaults

    class Filtered(dict):
        def items(self):
            return ((key, value) for key, value in super().items() if key != "seed")

    # A custom mapping may not expose every value in its backing storage.
    assert "seed" not in manifest.clean_config(Filtered(front, seed=7))

    labels = deque(["x"] * 100)
    doc = build({}, tags=labels)
    assert len(doc["tags"]) == 32 and doc["tags_omitted"] == 68
    assert doc["omissions_and_redactions"]["counts"] == {"tags_omitted": 68}
    one_shot = (str(i) for i in range(100))
    doc = build({}, tags=one_shot)
    assert doc["tags_omitted"] == 1 and next(one_shot) == "33"

    many = {f"password_{i}": "private-value" for i in range(500)}
    many["/tmp/private-key"] = "/tmp/private-value"
    doc = build({**many, "seed": 13})
    ledger = doc["omissions_and_redactions"]
    assert doc["config"]["seed"] == 13
    assert ledger["counts"]["redacted_credential"] == 500
    assert ledger["counts"]["redacted_private_path"] == 1
    assert len(ledger["sample_paths"]) == 32
    assert all(len(compact(path)) <= 96 for path in ledger["sample_paths"])
    assert "private-" not in compact(doc).decode()
    assert len(compact(doc["config"])) <= 20_480 and len(compact(ledger)) <= 4096
    assert manifest.manifest_to_send(doc) == (doc, None)


def large_config(fill):
    tree = [1]
    for _ in range(9):
        tree = [tree]
    return {
        "vocab": {f"word{i}": "x" * 45 for i in range(100_000)},
        "matrix": [[1] * 256 for _ in range(256)], "tree": tree,
        **{f"{i}-" + "a" * 10_000: "private-key" for i in range(100)},
        "local_checkpoint": "/home/private-path", "api_token": "private-token",
        "data_url": "s3://bucket/data?sig=private-sig",
        "description": "x" * 510, "notes": "y" * 510,
        **{f"str{i}": fill * 2000 for i in range(200)},
        **{f"cache_{i}": "/home/private-path/" + "p" * 2000 for i in range(256)},
        **{f"api_key_{i}": "private-secret" for i in range(244)},
        "lr": 0.01, "seed": 2**127 + 1,
    }


def setup_with_history(fill, path, monkeypatch):
    # Supply the optional blocks as data. No machine or repository discovery is needed.
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "🙂" * 500)
    hardware = {"memory_per_device_bytes": {"value": [2**36] * 64}, "device_count": {"value": 64},
                **{name: {"value": fill * 256, "source": "observed"}
                   for name in ("platform", "machine", "runtime_version", "accelerator")},
                "cpu_count": {"not_read": fill * 256}}
    built = build(large_config(fill), hardware=hardware, name=fill * 10_000, group=fill * 1000,
                  tags=[fill * 500] * 200, role="trainer", pinned_flush=True)
    assert len(compact(built["name"])) <= 256 and len(compact(built["group"])) <= 256
    assert built["tags"] and all(len(compact(tag)) <= 64 for tag in built["tags"])
    assert len(manifest.clean_tags(["x"] * 100)) == 32
    assert len(built["tags"]) <= 32 and len(compact(built["tags"])) <= 1024
    assert built["tags_omitted"] == 200 - len(built["tags"])
    settings = built["numerical_settings"]["settings"]
    assert len(compact(settings["os.environ.get('CUBLAS_WORKSPACE_CONFIG')"]["value"])) <= 192
    assert settings["os.environ.get('CUBLAS_WORKSPACE_CONFIG')"]["cut_from_length"] == 500
    assert len(compact(built["hardware"]["accelerator"]["value"])) <= 192
    assert len(compact(built["hardware"]["cpu_count"]["not_read"])) <= 192
    assert len(compact(built["hardware"])) <= 3072

    def start(i):
        return {"starts": 1, "read_at_utc": f"start-{i}",
                "settings": {f"setting{j}": {"value": fill * 256, "warning": fill * 200}
                             for j in range(5)}}

    previous = {"run_id": "bounded", "created_at": "2020-01-01T00:00:00Z",
                "numerical_settings": {**start(11), "earlier_starts": [start(i) for i in range(11)]}}
    path.write_bytes(compact(previous))
    built.update(
        python_version="3.11", readers={family: ["first"] + [fill * 100] * 20 for family in
                                        ("gradient", "dataset", "attention", "router", "checkpoint", "update")},
        capture={"every": 5, "layers": [fill * 1000]},
        git={"commit": "a" * 40, "branch": fill * 2000},
        versions={"python": "3.11", "dependencies": fill * 4000}, distributed={"mesh": fill * 1500},
        earlier_attempts=[{"attempt": i, "hardware": {"accelerator": fill * 500}} for i in range(20)],
    )
    assert manifest.write_manifest(path, built)
    doc = json.loads(path.read_bytes())
    if fill == "🙂\0":
        check_limits(doc)
        # The oversized input above exercises eviction. Also fill all the blocks
        # together with values that should *not* be evicted.
        saturate(doc)
        # A fresh path keeps these earlier starts intact.
        full = path.with_suffix(".full")
        assert manifest.write_manifest(full, doc)
        full.replace(path)
        # The folder held settings of this run without a token, so it got none. A fresh path is
        # another folder: it makes a token of its own.
        written = json.loads(path.read_bytes())
        assert "origin" not in doc["numerical_settings"] and "origin_start" not in doc["numerical_settings"]
        assert unmarked(written) == doc and start_identity(written)
        doc = written
    return doc


def saturate(doc):
    doc.update(project="\0" * 128, role="🙂" * 64, python_version="3.11.0",
               git={"commit": "a" * 40, "branch": "x" * 948},
               versions={f"package{i}": "x" * 110 for i in range(16)},
               distributed={"mesh": "x" * 1000},
               capture={"every": 5, "layers": ["layer" + "x" * 52] * 12},
               earlier_attempts_left_out=12,
               earlier_attempts=[{"attempt": i, "hardware": {
                   name: {"value": "x" * 157} for name in ("machine", "runtime_version", "accelerator", "platform")
               }} for i in (0, 13, 14, 15, 16, 17, 18, 19)])
    doc["readers"] = {family: ["first", "x" * 50, "y" * 50] for family in doc["readers"]}
    doc["hardware"] = {
        "memory_per_device_bytes": {"value": [2**36] * 64}, "device_count": {"value": 64},
        **{field: {"value": "x" * 190, "source": "y" * 142} for field in
           ("device_type", "platform", "machine", "runtime_version", "accelerator", "cpu_count")},
    }
    block = doc["numerical_settings"]
    block["earlier_starts_left_out"] = 4
    block["earlier_starts"] = [
        {"starts": 1, "read_at_utc": f"start-{i}",
         "settings": {f"s{j}": {"value": "x" * 178, "warning": "y" * 156} for j in range(5)}}
        for i in (0, 5, 6, 7, 8, 9, 10, 11)]
    # Dotted positions can describe nested containers without spelling a key.
    doc["omissions_and_redactions"]["sample_paths"] = [f"config.{i}" + ".123" * 21 for i in range(32)]


def check_limits(doc):
    settings = doc["numerical_settings"]
    assert doc["created_at"] == "2020-01-01T00:00:00Z"
    starts = settings["earlier_starts"]
    assert [starts[0]["read_at_utc"], starts[-1]["read_at_utc"]] == ["start-0", "start-11"]
    assert len(starts) <= 8 and settings["earlier_starts_left_out"] == 12 - len(starts)
    assert all(len(compact(entry[field])) <= 192 for start in starts for entry in start["settings"].values()
               for field in ("value", "warning"))
    assert len(compact(settings)) <= 16_384
    assert len(doc["hardware"]["memory_per_device_bytes"]["value"]) == 64
    assert len(compact(doc["hardware"])) <= 3072
    assert len(compact(doc["capture"])) <= 768 and doc["capture"]["every"] == 5
    assert len(compact(doc["readers"])) <= 768
    for names in doc["readers"].values():
        assert names[0] == "first" and len(names) <= 16 and all(len(compact(s)) <= 64 for s in names)
    history = doc["earlier_attempts"]
    assert len(history) <= 8 and doc["earlier_attempts_left_out"] == 20 - len(history)
    assert (history[0]["attempt"], history[-1]["attempt"]) == (0, 19)
    assert all(entry["hardware"]["accelerator"] for entry in (history[0], history[-1]))
    assert len(compact(history)) <= 6_144
    assert len(compact(doc["git"])) <= 1024 and len(compact(doc["versions"])) <= 2048
    assert len(compact(doc["distributed"])) <= 1024
    config = doc["config"]
    assert config["lr"] == 0.01 and config["seed"] == 2**127 + 1
    assert config["local_checkpoint"] == {"_tq_redacted": "redacted_private_path"}
    assert config["api_token"] == {"_tq_redacted": "redacted_credential"}
    assert config["data_url"] == "s3://bucket/data"
    assert len(config) <= 256 and len(compact(config)) <= 20_480
    ledger = doc["omissions_and_redactions"]
    assert ledger["counts"]["redacted_credential"] == 245
    assert ledger["counts"]["redacted_private_path"] == 257
    assert ledger["counts"]["redacted_signed_url"] == 1
    assert len(compact(ledger)) <= 4_096 and len(ledger["sample_paths"]) == 32
    assert ledger["additional_paths_omitted"] > 0
    blocks = {"numerical_settings", "hardware", "earlier_attempts", "config", "omissions_and_redactions",
              "git", "versions", "distributed"}
    core = {k: v for k, v in doc.items() if k not in blocks}
    assert len(compact(core)) <= 4500
    assert len(compact(doc)) - len(compact(core)) - sum(len(compact(doc[k])) for k in blocks) <= 512
    assert len(compact(doc)) <= 59_284 < 60_000 < 65_536
    assert "private-" not in compact(doc).decode()
    if doc["role"] == "🙂" * 64:
        assert len(compact(core)) >= 4100 and len(compact(settings)) >= 15_500
        assert len(compact(doc["hardware"])) >= 2900 and len(compact(history)) >= 5800
        assert sum(len(compact(doc[k])) for k in ("git", "versions", "distributed")) >= 4000
        assert len(compact(config)) >= 20_000 and len(compact(ledger)) >= 3200
        assert len(compact(doc)) >= 55_500


@pytest.mark.parametrize("fill", ["x", "🙂", "\0", "🙂\0"], ids=["ascii", "emoji", "nul", "saturated"])
def test_all_manifest_limits_hold_together(fill, tmp_path, monkeypatch):
    path = tmp_path / "bounded.run.json"
    doc = setup_with_history(fill, path, monkeypatch)
    check_limits(doc)
    assert path.read_bytes() == compact(doc)
    assert manifest.read_manifest(path) == doc
    assert manifest.manifest_to_send(doc) == (doc, None)


def test_final_shedding_preserves_counts_and_the_old_config_flag(tmp_path):
    import hashlib
    from collections import deque

    enriched = build({"api_key": "secret"})
    enriched["readers"] = {"dataset": ["x" * 65, "chosen"]}
    path = tmp_path / "enriched.run.json"
    assert manifest.write_manifest(path, enriched)
    local = json.loads(path.read_bytes())
    assert local["readers"] == {"dataset": ["chosen"]}
    assert local["omissions_and_redactions"] == {
        "counts": {"redacted_credential": 1, "setup_fields_omitted": 1},
        "sample_paths": ["config.0"], "additional_paths_omitted": 1,
    }
    assert manifest.manifest_to_send(local) == (local, None)
    assert manifest.manifest_to_send(marked(enriched, path)) == (local, None)

    fresh = build({"lr": 0.01, "seed": 17})
    fresh["earlier_attempts"] = [{"attempt": i} for i in range(9)]
    raw = compact(fresh)
    path = tmp_path / "fresh.run.json"
    assert manifest.write_manifest(path, fresh)
    sent, warning = manifest.manifest_to_send(marked(fresh, path))
    assert warning is None and path.read_bytes() == compact(sent)
    assert [s["attempt"] for s in sent["earlier_attempts"]] == [0, *range(2, 9)]
    assert sent["earlier_attempts_left_out"] == 1 and compact(fresh) == raw

    # A byte cut can turn a public label into an incomplete URL or a private path.
    for kind, label in (("url", "x" * 181 + " https://gpu.example"), ("path", "x" * 184 + " /homebrew")):
        fresh["earlier_attempts"] = [{"hardware": {"accelerator": {"value": label}}}]
        path = tmp_path / f"clipped-{kind}.run.json"
        assert manifest.write_manifest(path, fresh)
        raw = path.read_bytes()
        sent, warning = manifest.manifest_to_send(marked(fresh, path))
        assert warning is None and raw == compact(sent) == compact(manifest.read_manifest(path))
        assert raw == compact(manifest.manifest_to_send(sent)[0])
        entry = sent["earlier_attempts"][0]["hardware"]["accelerator"]
        assert label.startswith(entry["value"]) and entry["value"].startswith("x" * 181)
        assert len(compact(entry["value"])) <= 192 and entry["cut_from_length"] == len(label)
        assert sent["omissions_and_redactions"]["counts"] == {"setup_fields_omitted": 1}

    for ids in (True, False):
        fresh["earlier_attempts"] = [
            {**({"attempt": i} if ids else {}), "hardware": {"accelerator": f"gpu-{i} " + "🙂\0" * 310},
             "sdk_version": f"0.{i}", "torch_version": "2.6", "python_version": "3.11", "world_size": 2}
            for i in range(20)]
        raw = compact(fresh)
        path = tmp_path / f"large-{ids}.run.json"
        assert manifest.write_manifest(path, fresh)
        sent, warning = manifest.manifest_to_send(marked(fresh, path))
        assert warning is None and sent["config"] == fresh["config"]
        assert compact(fresh) == raw and path.read_bytes() == compact(sent)
        attempts = sent["earlier_attempts"]
        assert 2 <= len(attempts) <= 8 and len(compact(attempts)) <= 6_144
        assert sent["earlier_attempts_left_out"] == 20 - len(attempts)
        for i, entry in ((0, attempts[0]), (19, attempts[-1])):
            assert entry["hardware"]["accelerator"].startswith(f"gpu-{i} ")
            assert len(compact(entry["hardware"]["accelerator"])) <= 192
            assert entry["sdk_version"] == f"0.{i}" and entry["torch_version"] == "2.6"
            assert entry["python_version"] == "3.11" and entry["world_size"] == 2
        assert manifest.manifest_to_send(sent) == (sent, None)

    # Two complete hardware blocks alone can exhaust the history allowance.
    for attempt in fresh["earlier_attempts"]:
        attempt["hardware"] = {
            "memory_per_device_bytes": {"value": [2**36] * 64},
            **{field: {"value": field + "x" * 500, "source": "y" * 500} for field in
               ("device_type", "platform", "machine", "runtime_version", "accelerator", "cpu_count")},
        }
    sent, _ = manifest.manifest_to_send(fresh)
    attempts = sent["earlier_attempts"]
    assert [a["sdk_version"] for a in attempts] == ["0.0", "0.19"]
    assert all(a["hardware"]["accelerator"]["value"].startswith("accelerator") for a in attempts)
    assert len(compact(attempts)) <= 6_144 and sent["earlier_attempts_left_out"] == 18

    # A future field can exhaust the margin independently of the known blocks.
    def over(doc, extra):
        whole = dict(doc, future="")
        whole["future"] = "x" * (60_000 - len(compact(whole)) + extra)
        return whole

    doc = build({"seed": 3, **{f"password_{i}": "private" for i in range(80)}})
    doc.update(readers={"dataset": ["chosen"]}, capture={"every": 7})
    original = compact(doc)
    one_over = over(doc, 1)
    sent, _ = manifest.manifest_to_send(one_over)
    path = tmp_path / "extension.run.json"
    assert manifest.write_manifest(path, one_over)
    assert path.read_bytes() == compact(manifest.manifest_to_send(marked(one_over, path))[0])
    assert sent["readers"] == doc["readers"] and sent["capture"] == doc["capture"]
    assert sent["config"] == doc["config"] and "config_left_out" not in sent
    ledger = sent["omissions_and_redactions"]
    assert ledger["counts"] == {"redacted_credential": 80}
    assert ledger["additional_paths_omitted"] + len(ledger.get("sample_paths", [])) == 80
    assert len(compact(sent)) <= 60_000
    payload = over(doc, 1000)
    sent, warning = manifest.manifest_to_send(payload)
    assert sent["config_left_out"] and sent["config"] == {} and "no config" in warning
    assert "config_sha256" not in sent
    assert sent["omissions_and_redactions"]["additional_paths_omitted"] == 80
    assert compact(doc) == original
    path = tmp_path / "bounded.run.json"
    assert manifest.write_manifest(path, payload)
    assert path.read_bytes() == compact(manifest.manifest_to_send(marked(payload, path))[0])
    assert manifest.manifest_to_send(sent) == (sent, None)

    tagged = build({"api_key": "private"}, tags=deque(["x" * 20] * 100))
    assert tagged["tags_omitted"] == 68
    payload = over(tagged, 200)
    sent, _ = manifest.manifest_to_send(payload)
    assert len(sent["tags"]) == 25 and sent["tags_omitted"] == 75
    assert sent["omissions_and_redactions"] == {
        "counts": {"redacted_credential": 1, "tags_omitted": 75}, "additional_paths_omitted": 76,
    }
    path = tmp_path / "tags.run.json"
    assert manifest.write_manifest(path, payload)
    filed = compact(manifest.manifest_to_send(marked(payload, path))[0])
    assert path.read_bytes() == filed == compact(manifest.read_manifest(path))
    assert len(path.read_bytes()) <= 60_000 and tagged["tags_omitted"] == 68

    plain = build({"n": "x" * 450})
    sent, _ = manifest.manifest_to_send(over(plain, 5))
    assert sent["config_sha256"] == hashlib.sha256(compact(plain["config"])).hexdigest()[:16]
    assert sent["config_left_out"] and len(compact(sent)) <= 60_000
    cycle, deep = [], []
    cycle.append(cycle)
    for _ in range(33):
        deep = [deep]
    for value in (cycle, deep):
        with pytest.warns(RuntimeWarning, match="config given to init"):
            cut = build({"cut": value, "n": "x" * 450})
        assert cut["omissions_and_redactions"]["counts"] == {"field_truncated_size_limit": 1}
        assert "<cut:" in compact(cut["config"]).decode()
        for source in (cut, manifest.find_manifest(cut), {"config": cut["config"]}):
            sent, _ = manifest.manifest_to_send(over(source, 100))
            assert sent["config_left_out"] and "config_sha256" not in sent
    signed = build({"n": "x" * 450, "url": "https://bucket/train?sig=private"})
    assert "config_sha256" not in manifest.manifest_to_send(over(signed, 100))[0]
    shortened = build(plain["config"], name="n" * 300)
    sent, _ = manifest.manifest_to_send(over(shortened, 5))
    assert sent["config_sha256"] == hashlib.sha256(compact(plain["config"])).hexdigest()[:16]

    plain.update(tags=["a" * 50] * 12, earlier_attempts=[{"id": i, "v": "x" * 250} for i in range(3)])
    plain["numerical_settings"]["earlier_starts"] = [{"id": i, "v": "y" * 250} for i in range(3)]
    for excess, retained in ((500, (2, 3, 12)), (780, (2, 2, 12)), (970, (2, 2, 9))):
        sent, _ = manifest.manifest_to_send(over(plain, excess))
        assert sent["config_left_out"] and len(compact(sent)) <= 60_000
        attempts = sent["earlier_attempts"]
        starts = sent["numerical_settings"]["earlier_starts"]
        assert (len(attempts), len(starts)) == retained[:2]
        assert [s["id"] for s in attempts] == [0, 2]
        assert len(sent["tags"]) == 12 if excess < 970 else 0 < len(sent["tags"]) < 12
        assert sent["earlier_attempts_left_out"] == 1
        assert sent["numerical_settings"].get("earlier_starts_left_out", 0) == 3 - len(starts)
        assert sent.get("tags_omitted", 0) == 12 - len(sent["tags"])
        if sent.get("tags_omitted"):
            assert sent["omissions_and_redactions"]["counts"]["tags_omitted"] == sent["tags_omitted"]


def test_the_full_bounded_manifest_reaches_the_store_unchanged(toy_moe, tmp_path, monkeypatch):
    from test_run_manifest import real_server, streamed

    store = tmp_path / "store"
    server = real_server(store)
    try:
        from test_flight import append, record
        from tensorquill.flight import FlightSender

        for i, fill in enumerate(("x", "🙂", "\0", "🙂\0")):
            run_id = f"bounded-{i}"
            path = tmp_path / f"{run_id}.run.json"
            doc = setup_with_history(fill, path, monkeypatch)
            check_limits(doc)
            doc["run_id"] = run_id
            assert manifest.write_manifest(path, doc)
            # The path held another run's manifest: this run starts there under a token of its own.
            written = json.loads(path.read_bytes())
            assert unmarked(written) == unmarked(doc)
            assert start_identity(written)["origin"] != doc["numerical_settings"].get("origin")
            doc = written
            rows = tmp_path / f"{run_id}.rank0.jsonl"
            append(rows, [record(0, run_id=run_id)])
            sender = FlightSender(rows, server.endpoint, run_id, 0, manifest=manifest.read_manifest(path))
            assert sender.close() is True
            assert path.read_bytes() == compact(doc)
            # The history beside the new token is older than the token, so its number does not cover it. The
            # server keeps such a first manifest without the pair and counts its folder as far as the block shows.
            saved = json.loads((store / "runs" / run_id / "run.json").read_bytes())
            (row,) = saved.pop("origin_starts")
            assert row["origin"] == doc["numerical_settings"]["origin"]
            assert row["origin_start"] > doc["numerical_settings"]["origin_start"]
            assert saved == unmarked(doc)
        streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, "live-bounded",
                 config=large_config("🙂\0"), tags=["🙂" * 64] * 100, name="x" * 10_000)

        # Exercise both destinations on fresh input. An already bounded local
        # sidecar would hide omissions made by only one of the two paths.
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "Bearer private-value")
        monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8")
        fresh = build({"lr": 0.01, "seed": 17}, hardware={"machine": {"value": "/home/private-machine"}})
        fresh.update(readers={"dataset": ["archive", "/home/private-reader"]}, capture={"every": 7},
                     earlier_attempts=[{"hardware": {"accelerator": f"gpu-{i} " + "x" * 3100},
                                        "sdk_version": str(i)} for i in range(20)])
        fresh["earlier_attempts"][0]["hardware"]["machine"] = {"value": "x" * 181 + " https://gpu.example"}
        fresh["earlier_attempts"][-1]["hardware"]["machine"] = {"value": "x" * 184 + " /homebrew"}
        fresh["run_id"] = "fresh"
        before = compact(fresh)
        path = tmp_path / "fresh.run.json"
        assert manifest.write_manifest(path, fresh)
        rows = tmp_path / "fresh.rank0.jsonl"
        append(rows, [record(0, run_id="fresh")])
        sender = FlightSender(rows, server.endpoint, "fresh", 0, manifest=marked(fresh, path))
        assert sender.close() is True and compact(fresh) == before
        saved = (store / "runs/fresh/run.json").read_bytes()
        assert saved == path.read_bytes() and b"private-" not in saved
        assert saved == compact(manifest.read_manifest(path)) == compact(manifest.manifest_to_send(json.loads(saved))[0])
        doc = json.loads(saved)
        assert doc["config"] == {"lr": 0.01, "seed": 17}
        assert doc["readers"]["dataset"] == ["archive", "<redacted:private_path>"]
        assert doc["hardware"]["machine"]["value"] == "<redacted:private_path>"
        assert doc["omissions_and_redactions"]["counts"]["redacted_private_path"] == 2
        assert doc["omissions_and_redactions"]["counts"]["redacted_credential"] == 1
        history = doc["earlier_attempts"]
        assert 2 <= len(history) <= 8 and len(compact(history)) <= 6144
        assert history[0]["sdk_version"] == "0" and history[-1]["sdk_version"] == "19"
        assert all(h["hardware"]["machine"]["value"].startswith("x" * 181) for h in (history[0], history[-1]))
        assert doc["earlier_attempts_left_out"] == 20 - len(history)

        from test_dataset_readers import Archive

        class PrivateReader(Archive):
            name = "/home/private-reader"

        streamed(toy_moe, tmp_path, monkeypatch, server.endpoint, "private-setup",
                 dataset_readers=[Archive, PrivateReader])
        saved = (store / "runs/private-setup/run.json").read_bytes()
        assert saved == (tmp_path / "local/private-setup.run.json").read_bytes()
        assert b"private-reader" not in saved and b"private-value" not in saved
        doc = json.loads(saved)
        assert doc["readers"]["dataset"] == ["archive", "<redacted:private_path>"]
        settings = doc["numerical_settings"]["settings"]
        assert settings["os.environ.get('CUBLAS_WORKSPACE_CONFIG')"] == {"value": "<redacted:credential>"}
        assert settings["os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')"] == {"value": "8"}
    finally:
        assert server.terminate() == 0
    live = (tmp_path / "local" / "live-bounded.run.json").read_bytes()
    assert live == (store / "runs/live-bounded/run.json").read_bytes()
    assert json.loads(live)["config"]["seed"] == 2**127 + 1 and b"private-" not in live
