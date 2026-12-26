"""Properties of the run-ID rule over any text, also with lone surrogates, control characters and the cleaner's own
marks in it (`manifest.conform_run_id`, `check_run_id`, `fit_run_id` and `_cleaner_rule`): a replaced ID is never
random, legal, kept by the cleaner, within the bound and a fixed point; an explicit ID is taken exactly when it is
legal and the cleaner keeps it; and neither the refusal nor the warning repeats what the cleaner removed.
"""

from __future__ import annotations

import hashlib
import warnings

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from tensorquill import manifest

PLANTED = "hf_finetune_llama3_8b_lora_r16"
CLEANED = ("TensorQuill takes no run ID that its cleaner of private text would change, since a run ID names files "
           "and is written into records, logs and the server's store; the ID is not repeated here.")


def _suffix(raw: str) -> str:
    return "-" + hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:8]


SAME = settings(max_examples=300, deadline=None, derandomize=True, database=None,
                suppress_health_check=list(HealthCheck))


_PIECES = [PLANTED, "max_token_len=2048", "job password=hunter2", "/home/alice/x", "../", "https://h.example/a?sig=b",
           "<redacted:credential>", "<redacted:private_path>", "<redacted:unparseable_uri>", "redacted-credential",
           "\ud800", "\udcff", "\x00", "\n", "\x7f", "/", "\\", ":", ".", "..", "-", " ", "=", "é", "€" * 60, "e" * 120,
           "sk:" + "a" * 20, "exp-X-Amz-Signature=abcd1234", "file:x", "Bearer x", "wandb_", "glpat"]
TEXTS = st.lists(st.one_of(st.text(st.characters(exclude_categories=()), max_size=12), st.sampled_from(_PIECES)),
                 max_size=6).map("".join)
_VOCABULARY = " ".join([*manifest._CLEANER_RULES.values(), CLEANED, *manifest._RUN_ID_SOURCES.values(),
                        *(mark[1:-1].replace(":", "-") for mark in manifest._REDACTIONS),
                        *(manifest._CLEANER_RULES["assignment"].replace("{name}", name) for name in (
                            "token", "secret", "password", "passwd", "pwd", "auth", "authorization", "bearer",
                            "cookie", "dsn", "credential", "credentials", "api_key", "apikey", "access_key",
                            "accesskey", "private_key", "privatekey", "signing_key", "signingkey", "webhook_url",
                            "webhookurl"))])


def _windows(text: str, size: int = 6) -> set[str]:
    return {text[i:i + size] for i in range(len(text) - size + 1)}


def _repeated(raw: str, said: str) -> set[str]:
    """Runs of 6 characters of `raw` that the cleaner removed and `said` holds, past the fixed words of the texts and
    the cleaner's marks as a replaced ID writes them."""
    removed = _windows(raw) - _windows(manifest.sanitize_text(raw)) - _windows(_VOCABULARY)
    return {run for run in removed if run in said}


@SAME
@given(TEXTS)
def test_the_rule_reader_names_a_rule_exactly_when_the_cleaner_changes_the_text(text):
    assert (manifest._cleaner_rule(text) is None) == (manifest.sanitize_text(text) == text)


@SAME
@given(TEXTS)
def test_a_replaced_id_is_legal_kept_by_the_cleaner_within_the_bound_a_fixed_point_and_never_random(text):
    fitted = manifest.conform_run_id(text)
    assert manifest.conform_run_id(text) == fitted
    assert manifest.run_id_problem(fitted) is None
    assert len(fitted.encode("utf-8", "surrogatepass")) <= manifest.RUN_ID_MAX_BYTES
    assert manifest.sanitize_text(fitted) == fitted
    assert manifest.conform_run_id(fitted) == fitted
    assert manifest.check_run_id(fitted) == fitted
    if manifest.run_id_problem(text) is None and manifest.sanitize_text(text) == text:
        assert fitted == text
    else:
        assert fitted.endswith(_suffix(text))


@SAME
@given(TEXTS)
def test_an_explicit_id_is_taken_exactly_when_it_is_legal_and_the_cleaner_keeps_it(text):
    keeps = text == "" or (manifest.run_id_problem(text) is None and manifest.sanitize_text(text) == text)
    try:
        assert manifest.check_run_id(text) == text
        taken = True
    except ValueError:
        taken = False
    assert taken is keeps


@SAME
@given(TEXTS)
def test_a_refusal_and_a_warning_repeat_nothing_the_cleaner_removed(text):
    if not text or manifest.sanitize_text(text) == text:
        return
    with pytest.raises(ValueError) as raised:
        manifest.check_run_id(text)
    assert _repeated(text, str(raised.value)) == set()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        manifest.fit_run_id(text, "env")
    assert said and all(_repeated(text, str(w.message)) == set() for w in said)
