"""What the shared sanitizer of run text replaces and what it keeps: a private path that follows a word with
no separator, and the words "the file: x" beside a `file:` URI. And what the MCP server does with a sentence
that holds a private path with a space in it. And which names that begin as a key does are no key, and the
query of a URL that a space parts from it."""

import random
import string

import pytest

from tensorquill import manifest
from tensorquill.mcp_protocol import _safe

PRIVATE_PATH = "<redacted:private_path>"


@pytest.mark.parametrize("text", [
    "www/Users/alice/secret-project/ckpt.pt",
    "ckpt_7/home/alice/run/ckpt.pt",
    "run7/mnt/disk/secret/ckpt.pt",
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
    "outputs/data/run1",
    "train/opt/lr",
    "eval/tmp/loss",
])
def test_a_remote_path_and_a_relative_path_are_kept(text):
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


@pytest.mark.parametrize("name", [
    "hf_vision_text_dual_encoder.vision_model",
    "sk-learn-baseline-accuracy-top1",
    "hf_resnet50_backbone_features.conv1",
    "sk-learn_random_forest-depth12.fold3",
    "hf_vision_text_dual_encoder.layers.0.attention",
    "hf_vision_text_dual_encoder.vision_model.encoder.layers.11.self_attn.k_proj",
])
def test_a_name_of_plain_words_that_begins_like_a_key_is_kept(name):
    assert manifest.sanitize_text(name) == name
    assert manifest.find_manifest({"name": name})["name"] == name
    assert _safe(name, ()) == name
    sentence = f"The gradient norm of {name} rose at step 3."
    assert manifest.sanitize_text(sentence) == sentence
    assert _safe(sentence, ()) == sentence


@pytest.mark.parametrize("text", [
    "hf_Vision_text_dual_encoder_model",
    "sk-learn-baseline-accuracy-top1234",
    "hf_vision_text_dual_encoder_2d_model",
    "sk-learn-baseline-accuracy--top1",
    "hf_vision_text_dual_encoder_",
    "hf_Vision_text_dual_encoder.layers.0",
    "hf_abcdefghijklmnopqrstuvwxyz.layers.0",
    "sk-0123456789abcdef0123456789abcdef.x",
    "sk-abcdefghijklmnopq",
    "hf_abcdefghijklmnopqrstuvwxyz",
    "sk-0123456789abcdef0123456789abcdef",
    "sk-abcdefabcdefabcdefabcdefabcdefab",
    "sk-or-v1-0a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d",
])
def test_a_name_that_is_not_all_plain_words_is_still_a_key(text):
    assert manifest.sanitize_text(text) == CREDENTIAL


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
    ("fetched https://bucket.example/key ?X-Amz-Signature=abc&X-Amz-Date=def at step 3",
     "fetched https://bucket.example/key at step 3"),
    ("fetched https://bucket.example/key?part=1 &sig=abc at step 3", "fetched https://bucket.example/key at step 3"),
    ("fetched s3://bucket/key ?versionId=abc", "fetched s3://bucket/key"),
    ("the query ?sig=abc was sent", "the query was sent"),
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
