"""Privacy of the labels and configuration a researcher records or reads."""

import json
from pathlib import Path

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
