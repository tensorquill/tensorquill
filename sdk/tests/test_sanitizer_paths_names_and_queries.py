"""What the shared sanitizer of run text replaces and what it keeps: a private path that follows a word with
no separator or runs through a home folder, and the words "the file: x" beside a `file:` URI. And what the MCP
server does with a sentence that holds a private path with a space in it. And what begins a key behind `sk-` and
behind `hf_`, and the query of a URL that a space parts from it."""

import random
import string

import pytest

from tensorquill import manifest
from tensorquill.mcp_protocol import _safe

PRIVATE_PATH = "<redacted:private_path>"


@pytest.mark.parametrize("text", [
    "www/Users/alice/secret-project/ckpt.pt",
    "run7/mnt/disk/secret/ckpt.pt",
    "nas1/Volumes/Data/x",
    "cafe\u0301/Users/alice/x",
    "x-/Users/a/b",
    "/c/Users/alice",
    "/gpfs/home/alice/x",
    "/export/home/alice",
    "--out=/work/root/.cache/x",
    "/srv/private/alice/x",
    "saved to www/Users/alice/secret-project/ckpt.pt",
    "s3://bucket/train www/Users/alice/secret-project/ckpt.pt",
])
def test_a_private_path_glued_to_a_word_is_replaced(text):
    assert manifest.sanitize_text(text) == PRIVATE_PATH
    assert manifest.find_manifest({"name": text})["name"] == PRIVATE_PATH


def test_a_private_path_glued_to_a_word_is_replaced_in_an_answer_of_the_mcp_server():
    assert _safe("www/Users/alice/secret-project/ckpt.pt", ()) == PRIVATE_PATH
    assert _safe("saved to www/Users/alice/secret-project/ckpt.pt", ()) == f"saved to {PRIVATE_PATH}"


@pytest.mark.parametrize("text", [
    "https://bucket.example/Users/alice/train",
    "s3://bucket/data/train",
    "--data gs://bucket/home/train --epochs 2",
    "org/home",
    "org/home/x",
    "eval/private/accuracy",
    "lb/private/auc",
    "tree/root/split_gain",
    "val/home/loss",
    "datasets/private/train.jsonl",
    "configs/private/base.yaml",
    "the scalar eval/private/accuracy fell at step 40",
    "run_7/home/alice/x",
    "github.com/home/alice/x",
    "outputs/data/run1",
    "train/opt/lr",
    "eval/tmp/loss",
])
def test_a_remote_path_and_a_relative_path_are_kept(text):
    assert manifest.sanitize_text(text) == text


@pytest.mark.parametrize("text", [
    "key:/gpfs/home/alice/x",
    "rsync host:/gpfs/home/alice/x .",
    "-v cache:/work/root/.cache",
    "see:/lustre/home/bob",
    "copied key:/gpfs/home/alice/x at step 3",
    "key:/gpfs:x/home/alice",
    "git@host:/org/private/repo.git",
])
def test_a_path_through_a_home_folder_directly_after_a_colon_is_replaced(text):
    assert manifest.sanitize_text(text) == PRIVATE_PATH
    assert manifest.find_manifest({"name": text})["name"] == PRIVATE_PATH


@pytest.mark.parametrize("text", [
    "https://github.com/org/private/x",
    "s3://bucket/home/train",
    "abc://bucket/home/x",
    "hf://datasets/org/private/x",
    "https://h/gpfs/home/a",
    "localhost:8080/home/index",
    "at 12:30 the eval/home/loss rose",
    "ratio 1:2/home",
    "git@github.com:org/private/repo.git",
])
def test_a_remote_address_a_port_or_a_time_before_a_home_folder_is_kept(text):
    assert manifest.sanitize_text(text) == text


@pytest.mark.parametrize("text", [
    "acct.blob.core.windows.net/c/blob.pt?sv=2022-11-02&se=2026-12-31T00%3A00%3A00Z&sr=b&sp=r"
    "&sig=Zm9vYmFyYmF6cXV4Zm9vYmFyYmF6cXV4Zm9vYmFyYg%3D%3D",
    "bucket.s3.amazonaws.com/k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=deadbeefdeadbeef",
    "storage.googleapis.com/bucket/obj?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Signature=0a1b2c3d",
    "name?Signature=abcdef0123456789&Expires=1700000000&Key-Pair-Id=APKAEXAMPLE",
    "name?X-Amz-Signature=deadbeefdeadbeefdeadbeefdeadbeef",
    "see name?X-Amz-Signature=deadbeef here",
    "ckpt?sig=abc123",
    "ckpt?SIG=abc123",
    "obj?x-goog-signature=0a1b2c3d",
    "acct.blob.core.windows.net/c/b.pt?sv=2022-11-02&amp;sr=b&amp;sig=Zm9vYmFy%3D",
    "bucket.oss-cn-hangzhou.aliyuncs.com/k?x-oss-signature=deadbeef",
    "b.cos.ap-guangzhou.myqcloud.com/k?q-sign-algorithm=sha1&q-signature=deadbeef",
    "h/k ?sv=1&sig=abc",
    "name?X-OSS-Signature=deadbeef",
    "k?sv=1&AMP;Sig=abc",
])
def test_a_signature_in_a_query_with_no_scheme_is_replaced(text):
    assert manifest.sanitize_text(text) == "<redacted:credential>"
    counts = {}
    assert manifest._metadata_text(text, counts) == "<redacted:credential>"
    assert counts == {"redacted_credential": 1}


@pytest.mark.parametrize("text", [
    "signature: abcdef",
    "sig=0.5",
    "noise sig=0.1",
    "run?key=value",
    "what?",
    "is it ok?yes=no",
    "loss?lr=0.1",
    "ckpt?sig=",
    "ckpt?signatures=abc",
    "a &amp;sig=abc",
    "R&amp;D sig=0.5",
    "x&amp;sigma=0.5",
    "lr=0.1&amp;sign=1",
    "h/k ?sig=abc",
])
def test_a_signature_named_outside_a_query_and_a_plain_query_are_kept(text):
    assert manifest.sanitize_text(text) == text


def test_a_config_key_named_signature_is_kept():
    config = {"signature": "abcdef", "sig": 0.5}
    assert manifest.find_manifest({"config": config})["config"] == config


@pytest.mark.parametrize("text", [
    "-I/home/alice/include",
    "-L/home/alice/lib -ltorch",
    "CFLAGS=-I/home/alice/include",
    "-I/gpfs/home/alice/include",
    "gcc -O2 -I/home/alice/include x.c",
    "-o/tmp/out",
])
def test_a_private_path_glued_behind_a_flag_is_replaced(text):
    assert manifest.sanitize_text(text) == PRIVATE_PATH
    assert manifest.find_manifest({"name": text})["name"] == PRIVATE_PATH


@pytest.mark.parametrize("text", [
    "eval-A/home/loss",
    "run-b/data/x",
    "top-k/tmp/acc",
    "./gpfs/home/alice/x",
    "outputs/data/run1",
    "-lr/1e-3",
    "--lr/decay",
    "-I",
    "-isystem/home/alice/include",
    "--sysroot/opt/alice",
    "python train.py --train/opt/lr=0.1 --seed 3",
    "--train/data/num_workers=4",
    "--eval/data/batch_size 32",
    "-train/data/x",
    "--opt/lr=0.1",
    "--logs/eval/private/accuracy",
])
def test_a_hyphen_inside_a_word_and_a_flag_before_no_root_are_kept(text):
    assert manifest.sanitize_text(text) == text


@pytest.mark.parametrize("text", ["the file: x", "loaded the file: x at step 3", "the file : x"])
def test_the_words_the_file_are_no_file_uri(text):
    assert manifest.sanitize_text(text) == text
    assert _safe(text, ()) == text


@pytest.mark.parametrize("text", [
    "file:///Users/alice/x",
    "file:/home/u/x",
    "file:x",
    "a file:x",
    "file ://x",
    "file //x",
    "the file: /etc/passwd",
    "the file: etc/passwd",
    "the file: ./x",
    "the file:",
    "the file: s3://bucket/x",
    "see file:///etc/passwd now",
])
def test_a_file_uri_is_still_replaced(text):
    assert manifest.sanitize_text(text) == PRIVATE_PATH


@pytest.mark.parametrize("text, safe", [
    ("loaded /Users/alice/My Documents/secret ckpt.pt at step 3", f"loaded {PRIVATE_PATH}"),
    ("loaded C:\\Users\\alice\\My Documents\\secret ckpt.pt at step 3", f"loaded {PRIVATE_PATH}"),
    ("loaded '/Users/alice/Al's Documents/secret ckpt.pt' at step 3", f"loaded {PRIVATE_PATH}"),
    ("see file:///Users/alice/My Documents/secret ckpt.pt now", f"see {PRIVATE_PATH}"),
    ("kept ../My Documents/secret ckpt.pt and went on", f"kept {PRIVATE_PATH}"),
    ("then loaded www/Users/alice/My Documents/secret ckpt.pt at step 3", f"then loaded {PRIVATE_PATH}"),
    ("step 3: checkpoint=/home/alice/My Documents/secret ckpt.pt was read", f"step 3: {PRIVATE_PATH}"),
])
def test_nothing_of_a_private_path_with_a_space_stays_in_a_sentence(text, safe):
    assert _safe(text, ()) == safe
    assert _safe(text, ("/srv/store",)) == safe


def test_a_sentence_keeps_its_words_up_to_the_first_private_path_and_whole_without_one():
    kept = "loaded s3://bucket/My Documents/train and src/loader.py at step 3"
    assert _safe(kept, ()) == kept
    assert _safe("run <redacted:private_path> stopped at step 3", ()) == "run <redacted:private_path> stopped at step 3"
    assert _safe("read /srv/store today", ("/srv/store",)) == "read /srv/store today"
    assert _safe("read /srv/store and /home/alice/My Documents/x today", ("/srv/store",)) == (
        f"read /srv/store and {PRIVATE_PATH}")
    assert _safe("loaded /home/alice/x with token=abc", ()) == "<redacted:credential>"


CREDENTIAL = "<redacted:credential>"
LETTERS_AND_DIGITS = string.ascii_letters + string.digits
KEY_SHAPES = {
    "sk- and 48 letters and digits": ("sk-", LETTERS_AND_DIGITS, 48, 48),
    "sk-proj- and 100 to 160 of letters, digits, _ and -": ("sk-proj-", LETTERS_AND_DIGITS + "_-", 100, 160),
    "sk-ant-api03- and 93 of letters, digits, _ and -": ("sk-ant-api03-", LETTERS_AND_DIGITS + "_-", 93, 93),
    "hf_ and 34 letters and digits": ("hf_", LETTERS_AND_DIGITS, 34, 34),
    "sk- and 32 lowercase hexadecimal digits": ("sk-", "0123456789abcdef", 32, 32),
}


@pytest.mark.parametrize("token", [
    "hf_oauth_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789abcd",
    "hf_oauth__refresh_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
    "hf_Ab-CdEfGhIjKlMnOpQrStUvWxYz012345",
])
def test_a_token_with_a_separator_behind_hf_is_replaced(token):
    for text in (token, f"--token {token}", f"the hub was read with {token} at step 3"):
        assert manifest.sanitize_text(text) == CREDENTIAL
        assert _safe(text, ()) == CREDENTIAL


@pytest.mark.parametrize("name", [
    "hf_vision_text_dual_encoder.vision_model",
    "hf_hub_download_timeout",
    "hf_wav2vec2_large_960h_lv60",
    "hf_llama3_8b_instruct_lora",
    "hf_roberta_large_mnli_3epochs",
    "hf_model_v2_checkpoint_1000",
    "hf_ViT_base_patch16_224",
    "The gradient norm of hf_vision_text_dual_encoder.vision_model rose at step 3.",
])
def test_a_name_shaped_like_a_key_behind_hf_is_replaced_too(name):
    """The limit of the rule: a key issued with a separator cannot be told from a name, so a module or a run
    named with 17 or more letters, digits, `_` and `-` behind `hf_` is replaced."""
    assert manifest.sanitize_text(name) == CREDENTIAL
    assert manifest.find_manifest({"name": name})["name"] == CREDENTIAL
    assert _safe(name, ()) == CREDENTIAL


@pytest.mark.parametrize("name", ["hf_hub_cache", "hf_token_path", "hf_model.encoder.layers.0", "sk-learn", "sk-learn.metrics"])
def test_a_short_run_behind_hf_or_sk_is_kept(name):
    assert manifest.sanitize_text(name) == name
    assert manifest.find_manifest({"name": name})["name"] == name
    assert _safe(name, ()) == name
    sentence = f"The gradient norm of {name} rose at step 3."
    assert manifest.sanitize_text(sentence) == sentence
    assert _safe(sentence, ()) == sentence


@pytest.mark.parametrize("key", [
    "sk-my-local-vllm-key",
    "sk-litellm-master-key",
    "sk-learn-baseline-accuracy-top1",
    "hf_distilbertbaseuncasedfinetuned",
])
def test_a_key_of_plain_words_is_replaced_in_a_field_and_in_a_sentence(key):
    for text in (key, f"--api-key {key}", f"the server was started with {key} at step 3"):
        assert manifest.sanitize_text(text) == CREDENTIAL
        assert _safe(text, ()) == CREDENTIAL


def test_every_shape_of_a_key_behind_sk_and_a_token_behind_hf_is_replaced():
    """300 keys of each shape, drawn with a fixed seed: the keys of hosted services, and keys made by hand of
    groups of letters or of words, which cannot be told from a name."""
    draw = random.Random(7)
    low, digits, capitals = string.ascii_lowercase, string.digits, string.ascii_uppercase
    base32, hexadecimal, base64 = low + "234567", "0123456789abcdef", low + capitals + digits + "-_"
    words = ["my", "secret", "master", "key", "litellm", "prod", "team", "admin", "token", "api", "dev", "local", "test",
             "proxy"]

    def run(alphabet, length):
        return "".join(draw.choice(alphabet) for _ in range(length))

    def groups(alphabet, length, count, joint="-"):
        return joint.join(run(alphabet, length) for _ in range(count))

    shapes = {
        "sk-helicone-": lambda: groups(base32, 7, 4),
        "sk-helicone-eu-": lambda: groups(base32, 7, 4),
        "sk-lf-": lambda: groups(hexadecimal, 8, 4),
        "sk-or-v1-": lambda: run(hexadecimal, 64),
        "sk-proj-": lambda: run(base64, 120),
        "sk-ant-api03-": lambda: run(base64, 93) + "AA",
        "sk-": lambda: draw.choice([
            lambda: run(hexadecimal, 32), lambda: run(low + capitals + digits, 48), lambda: run(low, 48),
            lambda: groups(low + digits, 5, 5), lambda: groups(low, 6, 4), lambda: groups(base32, 8, 3, "_"),
            lambda: run(base64, 24), lambda: run(base64, 32), lambda: run(low + digits + "-_", 24),
            lambda: "-".join(draw.choice(words) for _ in range(draw.randint(4, 6))).ljust(17, "x"),
        ])(),
        "hf_": lambda: draw.choice([lambda: run(low + capitals, 34), lambda: run(low + capitals + digits, 34),
                                    lambda: run(low, 34), lambda: run(base64, 34)])(),
    }
    for prefix, body in shapes.items():
        for _ in range(300):
            key = prefix + body()
            assert manifest.sanitize_text(key) == CREDENTIAL, key
            assert manifest.sanitize_text(f"the key is {key}.") == CREDENTIAL, key


@pytest.mark.parametrize("shape", KEY_SHAPES)
def test_every_real_key_shape_is_still_replaced(shape):
    """10,000 keys of each shape, drawn with a fixed seed: alone, as a word of a sentence, and with the parts of
    a module's name after it."""
    prefix, alphabet, shortest, longest = KEY_SHAPES[shape]
    draw = random.Random(20261224)
    for _ in range(10_000):
        key = prefix + "".join(draw.choices(alphabet, k=draw.randint(shortest, longest)))
        assert manifest.sanitize_text(key) == CREDENTIAL, key
        assert manifest.sanitize_text(f"the key is {key}.") == CREDENTIAL, key
        assert manifest.sanitize_text(f"{key}.layers.0") == CREDENTIAL, key


@pytest.mark.parametrize("text, safe", [
    ("fetched https://bucket.example/key?part=1 &sig=abc at step 3", "fetched https://bucket.example/key at step 3"),
    ("fetched s3://bucket/key ?versionId=abc", "fetched s3://bucket/key"),
    ("the query ?sig=abc was sent", "the query was sent"),
    ("the query    ?sig=abc   was sent", "the query   was sent"),
    ("   ?sig=abc was sent", " was sent"),
    ("fetched s3://bucket/key \t ?versionId=abc &part=2", "fetched s3://bucket/key"),
])
def test_a_query_that_a_space_parts_from_its_url_is_dropped_from_a_sentence(text, safe):
    assert _safe(text, ()) == safe


def test_a_parted_query_is_never_kept_where_the_whole_text_was_replaced_and_other_words_stay():
    assert _safe("https://bucket.example/key ?X-Amz-Signature=abc&X-Amz-Credential=def", ()) == (
        "<redacted:unparseable_uri>")
    assert _safe("fetched https://bucket.example/key ?X-Amz-Signature=abc&X-Amz-Credential=def now", ()) == (
        "<redacted:credential>")
    for kept in ("is it done? yes & no", "the mark ?= is read", "a &b and ?c", "x?a=b and R&D=3"):
        assert _safe(kept, ()) == kept


@pytest.mark.parametrize("text", [
    "got https://h/k?a=1& X-Amz-Signature=deadbeef here",
    "got h/k?a=1& X-Amz-Signature=deadbeef here",
    "got https://h/k? X-Goog-Signature=deadbeef here",
    "got h/k? q-signature=deadbeef here",
    "fetched https://bucket.example/key ?X-Amz-Signature=abc&X-Amz-Date=def at step 3",
])
def test_a_makers_signature_that_a_space_parts_from_its_query_never_reaches_an_answer_of_the_mcp_server(text):
    assert _safe(text, ()) == "<redacted:credential>"


@pytest.mark.parametrize("text", [
    "params: a=1 & X-Amz-Signature=deadbeef",
    "X-Amz-Signature=deadbeef",
    "x-goog-signature=abcd1234 in the log",
    "see k?a=1;X-Amz-Signature=deadbeef",
    "k;X-OSS-Signature=deadbeef",
    "(q-signature=deadbeef)",
    '"X-Amz-Signature=deadbeef"',
    "a,X-Goog-Signature=deadbeef",
    "k?a=1&amp; x-oss-signature=deadbeef",
    "--x-amz-signature=deadbeef",
    "my-x-amz-signature=deadbeef",
    "run_x-amz-signature=deadbeef",
])
def test_a_makers_signature_key_with_a_value_is_replaced_at_any_boundary(text):
    assert manifest.sanitize_text(text) == "<redacted:credential>"
    counts = {}
    assert manifest._metadata_text(text, counts) == "<redacted:credential>"
    assert counts == {"redacted_credential": 1}


@pytest.mark.parametrize("folder, shown", [
    ("/data/q-signature=v2", ("<redacted:credential>", ["credential"])),
    ("/data/x-amz-signature=1/train", ("<redacted:credential>", ["credential"])),
    ("/data/freq-signature=0.5", ("/data/freq-signature=0.5", None)),
    ("/data/x-amz-signature/train", ("/data/x-amz-signature/train", None)),
])
def test_an_opted_in_folder_whose_path_holds_a_makers_signature_with_a_value_is_replaced(folder, shown):
    """The folder a script asks to record for a save or a load is read by the same credential check: a local path
    that holds one of the makers' signature keys with `=` and a value is replaced, a name glued to such a key and the
    key with no value are kept."""
    from tensorquill.data import folder_text

    assert folder_text(folder) == shown


@pytest.mark.parametrize("text", [
    "sig=0.5 lr=0.1",
    "k?a=1& sig=abc",
    "k;sig=abc",
    "myx-amz-signature=deadbeef",
    "x-amz-signatures=deadbeef",
    "X-Amz-Signature=",
    "the X-Amz-Signature header",
])
def test_a_short_key_apart_from_its_query_and_a_name_glued_to_a_makers_key_are_kept(text):
    assert manifest.sanitize_text(text) == text
