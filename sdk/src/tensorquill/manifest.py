"""The run manifest: a run's project, name and setup, in one small file.

A run is still identified by its run ID, and every file and folder is still keyed by it. The
manifest adds the labels a person lists and compares runs by:

- beside local files it is `<run_id>.run.json`, next to `<run_id>.rank<N>.jsonl`, written by
  rank 0 at `tensorquill.init` (not by a second writer of rank 0, whose file another session holds);
- in a server's store it is `runs/<run_id>/run.json`, written by the server from the copy that
  rides on rank 0's first batch of each stream (`flight.py`).

Rank 0's numerical settings are in the manifest; each rank above 0 writes its own beside its
records, `<run_id>.rank<N>.settings.json` (`write_rank_settings`, local only).

A run recorded before the manifest existed has none. It reads as project `uncategorized` with
its run ID as its name (`run_block`).

The metadata checks need only the standard library, also when reading older files.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json

from .identity import MAX_EXPECTED_RANKS
from .jsontext import DEPTH_LIMIT, loads as _json_loads
from .readers import _CREDENTIAL_SEARCH, _CREDENTIAL_TOKEN
import math
import os
import platform
import re
import secrets
import sys
import threading
import unicodedata
import warnings
from collections import OrderedDict, UserDict, defaultdict
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote, urlsplit

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_PROJECT = "uncategorized"
PROJECT_ENV = "TENSORQUILL_PROJECT"
NAME_ENV = "TENSORQUILL_RUN_NAME"
PROJECT_MAX_LENGTH = 128
PROJECT_FORBIDDEN = "/\\#?%:"
RUN_ID_FORBIDDEN = "/\\:"
RUN_ID_MAX_BYTES = 171



_private_folders: set[str] = set()


def mark_private(folder: Path) -> None:
    """Files written beside the records in `folder` from now on are 0600 (`keep_private`)."""
    _private_folders.add(str(folder))


def keep_private(path: Path) -> None:
    """`path` (a scratch file about to be renamed into place) made 0600 when its folder is one `mark_private`
    named; nothing otherwise. Never raises."""
    if not _private_folders:
        return
    try:
        if str(Path(path).parent) in _private_folders:
            os.chmod(path, 0o600)
    except Exception:  # noqa: BLE001  the folder itself is 0700: a mode left as the umask gave is no failure
        pass


def process_scratch_path(path: Path, pid: int | None = None) -> Path:
    """`.<name>.<pid>.tmp` beside `path`: for a file one thread of a process writes (the run manifest,
    a rank's settings, the end marker)."""
    return path.with_name(f".{path.name}.{os.getpid() if pid is None else pid}.tmp")


def thread_scratch_path(path: Path, pid: int | None = None, thread: int | None = None) -> Path:
    """`.<name>.<pid>.<thread>.tmp` beside `path`: for a file several threads of a process may write
    (the stop notice and the beat file, `sink._write_beside`; the offset file, `flight.write_offset`)."""
    thread = threading.get_ident() if thread is None else thread
    return path.with_name(f".{path.name}.{os.getpid() if pid is None else pid}.{thread}.tmp")


def token_scratch_path(path: Path, pid: int | None = None, token: str | None = None) -> Path:
    """`<name>.<pid>.<12 hex digits>.tmp` beside `path`: for a file two writers in one process may
    write at once (`evidence.replace_atomically`: an evidence file, its compact form, a trigger's state)."""
    token = secrets.token_hex(6) if token is None else token
    return path.with_name(f"{path.name}.{os.getpid() if pid is None else pid}.{token}.tmp")
MANIFEST_SUFFIX = ".run.json"
STORE_MANIFEST = "run.json"
METADATA_KEY = "run_manifest"
MANIFEST_SEND_BYTES = 60_000
_RANK_FILE = re.compile(r"^(?P<run_id>.+)\.rank[0-9]+(?:\.[0-9]+)?\.jsonl(?:\.gz)?$")


_caller = threading.local()


def at_the_caller(function: Any) -> Any:
    """`function` (`capture.init`), made to keep the frame that called it while it runs, for
    `_pointing`: the first frame above it that is not in PyTorch's own folder, so the wrapper of
    `torch.compiler.disable` around it, however many frames that is, is passed over. Kept per thread,
    and put back as it was when the call ends, so a warning given after `init` points where it did."""
    import functools

    @functools.wraps(function)
    def kept(*args: Any, **kwargs: Any) -> Any:
        before = getattr(_caller, "frame", None)
        frame = None
        try:
            frame = sys._getframe(1)
            torch = sys.modules.get("torch")
            folder = os.path.dirname(getattr(torch, "__file__", None) or "") if torch is not None else ""
            while folder and frame is not None and frame.f_code.co_filename.startswith(folder + os.sep):
                frame = frame.f_back
        except Exception:  # noqa: BLE001  a frame not found leaves each warning's own stacklevel
            frame = None
        _caller.frame = frame
        try:
            return function(*args, **kwargs)
        finally:
            _caller.frame = before
            del frame

    return kept


def _pointing(stacklevel: int) -> int:
    """The `stacklevel` for `warnings.warn`, called by the function that calls this one: one that
    names the caller of `tensorquill.init` while that call runs on this thread (`at_the_caller`),
    else `stacklevel`. Never raises."""
    try:
        target = getattr(_caller, "frame", None)
        if target is None:
            return stacklevel
        frame, level = sys._getframe(1), 1
        while frame is not None:
            if frame is target:
                return level
            frame, level = frame.f_back, level + 1
    except Exception:  # noqa: BLE001
        pass
    return stacklevel


def _say(message: str, stacklevel: int = 2) -> None:
    """`warnings.warn(message, RuntimeWarning)`, which never raises (lane Y6, XC3). Under
    `python -W error` (or a filter that makes a RuntimeWarning an error) the message is logged
    on the `tensorquill` logger instead (stderr, through logging's last-resort handler, when no
    handler is set): a project name that had to be made to fit, a manifest that could not be
    written or one too large for a stream is said, and the run goes on. A filter that ignores
    the warning still silences it. `stacklevel` counts from the caller, as `warnings.warn`'s
    does. The same as `tracker._say` and `capture._warn`, kept here since this module imports
    nothing else of the package; `flight.py` uses it too."""
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=_pointing(stacklevel + 1))
    except Exception:  # noqa: BLE001  nothing here may stop a run
        try:
            import logging

            logging.getLogger("tensorquill").warning("%s", message)
        except Exception:  # noqa: BLE001
            pass


def project_problem(project: str) -> str | None:
    """Why `project` is not a project name by W&B's rule, or None when it is one."""
    if not project:
        return "it is empty"
    if len(project) > PROJECT_MAX_LENGTH:
        return f"it is {len(project)} characters long and at most {PROJECT_MAX_LENGTH} are allowed"
    bad = sorted({c for c in project if c in PROJECT_FORBIDDEN})
    if bad:
        return "it holds " + ", ".join(repr(c) for c in bad) + f" (none of {' '.join(PROJECT_FORBIDDEN)} is allowed)"
    return None


def conform_project(project: str) -> str:
    """`project` with each forbidden character replaced by `-` and cut to the allowed length."""
    cleaned = "".join("-" if c in PROJECT_FORBIDDEN else c for c in project)[:PROJECT_MAX_LENGTH]
    return cleaned or DEFAULT_PROJECT


def _run_id_forbidden(c: str) -> bool:
    return c in RUN_ID_FORBIDDEN or unicodedata.category(c) in ("Cc", "Cs")


def run_id_problem(run_id: str) -> str | None:
    """Why `run_id` cannot name a run's files in the output folder (`RUN_ID_FORBIDDEN`), or None."""
    if not run_id:
        return "it is empty"
    if run_id in (".", ".."):
        return f"it is {run_id!r}, which names a folder, not a run"
    problems = []
    bad = sorted({c for c in run_id if _run_id_forbidden(c)})
    if bad:
        problems.append("it holds " + ", ".join(repr(c) for c in bad) + " (it names files in the output folder, so "
                        "it may hold no '/', '\\', ':', control character or character UTF-8 cannot encode)")
    size = _run_id_bytes(run_id)
    if size > RUN_ID_MAX_BYTES:
        problems.append(f"it is {size} bytes long in UTF-8, over the {RUN_ID_MAX_BYTES} that leave room for the "
                        "longest file name TensorQuill makes of it within 255 bytes")
    return "; ".join(problems) or None


def _run_id_bytes(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


def conform_run_id(run_id: str) -> str:
    """`run_id` as it is when it can name a run's files (`run_id_problem`) and the shared cleaner keeps it
    (`sanitize_text`); else what the cleaner makes of it, each of the cleaner's marks written so a file may hold it
    (`<redacted:credential>` as `redacted-credential`), each character `run_id_problem` refuses as `-`, its first
    whole characters kept (a text of nothing, `.` or `..` is left out), and then `-` and 8 hex digits of the
    SHA-256 of the whole `run_id` as given: `RUN_ID_MAX_BYTES` bytes at most, never refused by `run_id_problem` or
    changed by the cleaner, and given back as it is when made to fit again. Where a `-` put for a character, the cut
    or those digits make a text the cleaner would change (`sk:` and 20 letters gives `sk-` and 20), the same is done
    once more to that text, which gives the cleaner's mark and the same digits. It depends on `run_id` alone, so
    every rank and every resume makes the same ID of one ID, two different raw IDs (`a/b` and `a:b`, two keys the
    cleaner replaces whole) give two, and an ID and its own replaced form name one run (`a/b` gives
    `a-b-c14cddc0`, which is taken as it is)."""
    if run_id_problem(run_id) is None and sanitize_text(run_id) == run_id:
        return run_id
    mark = "-" + hashlib.sha256(run_id.encode("utf-8", "surrogatepass")).hexdigest()[:8]
    fitted = _fitted_run_id(run_id, mark)
    if sanitize_text(fitted) != fitted:
        fitted = _fitted_run_id(fitted, mark)
    return fitted


def _fitted_run_id(text: str, mark: str) -> str:
    cleaned = sanitize_text(text)
    for redacted in _REDACTIONS:
        cleaned = cleaned.replace(redacted, redacted[1:-1].replace(":", "-"))
    cleaned = "".join("-" if _run_id_forbidden(c) else c for c in cleaned)
    room, kept = RUN_ID_MAX_BYTES - len(mark), []
    for c in cleaned:
        room -= _run_id_bytes(c)
        if room < 0:
            break
        kept.append(c)
    cleaned = "".join(kept)
    return ("" if cleaned in (".", "..") else cleaned) + mark


RUN_ID_TAKES_PATHS = True


def check_run_id(run_id: Any) -> str | None:
    """`init`'s explicit `run_id`, normalised and checked before anything is opened, and the only form
    of it `init` goes on with: None as None, a string as itself (a subclass as a plain `str`), and,
    while `RUN_ID_TAKES_PATHS`, an `os.PathLike` (a `Path`) as its text, `os.fspath(run_id)`, judged
    as that string. Anything else raises `ValueError`, as a `group` or `name` that is not a string
    does. A string that could name a file outside the output folder (`run_id_problem`) raises
    `ValueError` too. The empty string is returned as it is and, as None, means "not given"."""
    if run_id is None:
        return None
    wanted = "a string or a path" if RUN_ID_TAKES_PATHS else "a string"
    if RUN_ID_TAKES_PATHS and not isinstance(run_id, str) and isinstance(run_id, os.PathLike):
        try:
            text = os.fspath(run_id)
        except Exception as error:  # noqa: BLE001  a path whose __fspath__ raises or gives neither str nor bytes
            raise ValueError(f"run_id must be {wanted}, and {type(run_id).__name__}'s path cannot be read: "
                             f"{type(error).__name__}: {error}") from error
        if not isinstance(text, str):
            raise ValueError(f"run_id must be {wanted}, not {type(run_id).__name__} of {type(text).__name__}")
        run_id = text
    if not isinstance(run_id, str):
        raise ValueError(f"run_id must be {wanted}, not {type(run_id).__name__}")
    run_id = str.__str__(run_id)
    if run_id:
        rule = _cleaner_rule(run_id)
        if rule is not None:
            raise ValueError(_cleaned_run_id_refusal(run_id, rule))
        problem = run_id_problem(run_id)
        if problem:
            raise ValueError(f"run_id {run_id!r} cannot be used: {problem}")
    return run_id


_RUN_ID_CLEANED = ("TensorQuill takes no run ID that its cleaner of private text would change, since a run ID names "
                   "files and is written into records, logs and the server's store; the ID is not repeated here.")


def _cleaned_run_id_refusal(run_id: str, rule: tuple[str, int, str]) -> str:
    """The refusal of an explicit `run_id` the shared cleaner would change: the shape and where it begins, and the
    ID's other problems, in words that hold nothing of the ID."""
    also = ""
    if any(_run_id_forbidden(c) for c in run_id):
        also += (" It also holds a character a run ID may not hold ('/', '\\', ':', a control character or a lone "
                 "surrogate).")
    if _run_id_bytes(run_id) > RUN_ID_MAX_BYTES:
        also += f" It is also longer than the {RUN_ID_MAX_BYTES} bytes of UTF-8 a run ID may hold."
    return (f"run_id cannot be used: it has the shape of {_cleaner_shape(rule)}. {_RUN_ID_CLEANED}{also} Choose "
            "another run_id.")


_RUN_ID_SOURCES = {
    "explicit": "rank 0's run_id", "env": "MLFLOW_RUN_ID", "mlflow": "the MLflow run", "wandb": "the W&B run",
    "launcher": "the launcher's job ID", "generated": "the generated run ID", "logger": "the trainer's logger",
    "saved": "saved progress",
}


def fit_run_id(run_id: Any, source: str, stacklevel: int = 4) -> Any:
    """A run ID TensorQuill was not given (the environment's, a tracker's, a launcher's, a trainer's logger's, the
    one saved progress holds, or one rank 0 shared from an older TensorQuill) made to fit (`conform_run_id`) when `run_id_problem` refuses it or
    the shared cleaner would change it, with a warning, as `resolve_project` fits a project name from there: an ID
    TensorQuill was never given must not stop a run from starting, nor name a file outside the output folder, nor
    write a credential or a private path into a file name. The warning for one the cleaner would change names the
    shape and where it begins, never the ID (`_cleaner_rule`).

    One that is not a string (a rank 0 on an older TensorQuill given `run_id=123` shares the integer,
    and a stand-in tracker may give any object) is taken by its text, with a warning, and then fitted
    the same way: what comes back is a string, unless `run_id` is None or empty. `stacklevel` is the
    warning's, counted from this function's caller."""
    where = _RUN_ID_SOURCES.get(source, source)
    if run_id is not None and not isinstance(run_id, str):
        try:
            text = os.fspath(run_id) if isinstance(run_id, os.PathLike) else str(run_id)
        except Exception:  # noqa: BLE001  a value whose __str__ or __fspath__ raises
            text = type(run_id).__name__
        if not isinstance(text, str):
            text = type(run_id).__name__
        shown = f", {text!r}" if sanitize_text(text) == text else ", made to fit as the next warning says"
        _say(f"{where} gives a run ID that is not a string ({type(run_id).__name__}); the run is recorded under "
             f"its text{shown}. Pass run_id= to choose the ID.", stacklevel=stacklevel)
        run_id = text or "-"
    if not isinstance(run_id, str) or not run_id:
        return run_id
    fitted = conform_run_id(run_id)
    if fitted == run_id:
        return run_id
    rule = _cleaner_rule(run_id)
    if rule is not None:
        _say(f"{where} gives a run ID that has the shape of {_cleaner_shape(rule)}. "
             f"TensorQuill does not write it: the run is recorded under {fitted!r}, the same on every rank and at "
             "every resume; the ID is not repeated here. Pass run_id= to choose the ID.", stacklevel=stacklevel)
        return fitted
    _say(
        f"{where} gives the run ID {run_id!r}, which cannot name TensorQuill's files "
        f"({run_id_problem(run_id)}); the run is recorded under {fitted!r}. Pass run_id= to choose the ID.",
        stacklevel=stacklevel,
    )
    return fitted


_URI = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]{0,15}://[^\s]*")
# A host such as s3:9000 or file:443 inside a valid URL isn't a second scheme.
# The words "the file: x" are no URI: a colon, a space and one word with no slash in it.
_FILE_URI = re.compile(r"\bfile\s*(?://|:(?!\s+[^\s/\\]+(?:\s|$)))", re.I)
_NETWORK_SCHEME = r"(?:https?|s3a?|gs|gcs|az|abfss?|ftps?|wss?)"
_MALFORMED_SCHEME = re.compile(r"\b" + _NETWORK_SCHEME + r"\s*(?://|:)", re.I)
_BAD_URI = "<redacted:unparseable_uri>"
_CREDENTIAL = "<redacted:credential>"
_PRIVATE_PATH = "<redacted:private_path>"
_REDACTIONS = {_CREDENTIAL: "redacted_credential", _PRIVATE_PATH: "redacted_private_path",
               _BAD_URI: "redacted_unparseable_uri"}
_PRIVATE_ROOT = r"/(?:Users|home|root|mnt|Volumes|scratch|workspace|data|tmp|var|private|opt)(?:/|$)"
_ABSOLUTE_PATH = "(?:" + _PRIVATE_ROOT + r"|[a-zA-Z]:[\\/]|\\\\|~[\\/])"
_PATH_LIST = re.compile(":" + _ABSOLUTE_PATH)
_PATH_BOUNDARY = r"""(?:^|[\s="'([{,;`<>|“”‘’])"""
_PATH = re.compile(
    _PATH_BOUNDARY + "(?P<private_path>" + _ABSOLUTE_PATH + "|//|-[A-Za-z]" + _PRIVATE_ROOT
    + r")|(?:^|[\\/])(?P<parent_folder>\.\.[\\/])")
# A path after a colon is looked for from the first such colon between two boundaries, which reaches every home
# folder a later colon reaches and keeps the search linear.
_GLUED_PATH = re.compile(
    "(?P<glued_path>/(?:Users|mnt|Volumes)/)|" + _PATH_BOUNDARY
    + r"""(?P<home_path>(?:(?:-[A-Za-z])?/|(?:[^\s="'([{,;`<>|“”‘’:]|:(?!/[^/\s="'([{,;`<>|“”‘’]))*"""
    + r""":/[^/\s="'([{,;`<>|“”‘’])[^\s="'([{,;`<>|“”‘’]*/(?:home|root|private)/)""")


def sanitize_url(url: str) -> str:
    """Keep a remote URL's scheme, host, port and path, without credentials or options."""
    url = re.sub("[\ud800-\udfff]", "-", str.__str__(url))
    if url.lower().startswith("file:"):
        return _PRIVATE_PATH
    if not _URI.fullmatch(url) or "\\" in url or re.search(r"[\x00-\x1f\x7f]", url):
        return _BAD_URI
    scheme, _, rest = url.partition("://")
    authority = re.split("[/?#]", rest, maxsplit=1)[0]
    tail = rest[len(authority):]
    if authority.count("@") > 1 or "@" in tail:
        return _CREDENTIAL
    # urlsplit caches its arguments. Validate only the authority we intend to keep.
    host = authority.rsplit("@", 1)[-1]
    if ";" in host or ("[" in host and not re.fullmatch(r"\[[^]]+\](?::[0-9]+)?", host)):
        return _BAD_URI
    try:
        parts = urlsplit(f"{scheme}://{host}")
        if not parts.hostname or host.endswith(":"):
            return _BAD_URI
        if host.startswith("["):
            if "%" in host or ":" not in parts.hostname:
                return _BAD_URI
        else:
            name = unquote(parts.hostname, errors="strict")
            if not name.isascii() and any(unicodedata.category(c) == "Cf" for c in name):
                return _BAD_URI
            if re.search(r"[/#?@:]", unicodedata.normalize("NFKC", name)):
                return _BAD_URI
            if re.search(r"[\s\x00-\x1f\x7f|<>^%/#?@:\\\[\]]", name):
                return _BAD_URI
            # For these schemes the server parses numeric final labels as IPv4.
            special = scheme.lower() in ("http", "https", "ftp", "ws", "wss")
            domain = unicodedata.normalize("NFKC", name).replace("。", ".")
            last = domain.removesuffix(".").rsplit(".", 1)[-1]
            if (special and re.fullmatch(r"[0-9]+|0[xX][\da-fA-F]*", last)) or (
                    "." in name and re.fullmatch("[0-9.]+", name)):
                ipaddress.IPv4Address(name.removesuffix("."))
        _ = parts.port  # Reject non-numeric and out-of-range ports.
    except ValueError:
        return _BAD_URI
    path = re.split("[;?#]", tail, maxsplit=1)[0]
    # A punctuation-separated second URI may share the first whitespace token.
    # Preserve ordinary remote path segments such as /file:443/https:/train.
    if re.search(r"(?i)\bfile://|[^\w/]file\s*(?::|//)", path):
        return _PRIVATE_PATH
    if "://" in path or re.search(r"(?i)[^\w/]" + _NETWORK_SCHEME + r"(?::|//)", path):
        return _BAD_URI
    clean = f"{scheme}://{host}{path}"
    return _CREDENTIAL if _has_credential(clean) else clean


def sanitize_text(text: str) -> str:
    """Remove recognized private metadata from text, including embedded URLs.

    A text that holds a private path is replaced whole. The path of a remote URL is kept. A path boundary is
    the start of the text, a space, a quote (`"`, `'`, a backtick or a curly quote), an opening bracket (`(`,
    `[`, `{`) or one of `= , ; < > |`. A private path is any of:

    - at a path boundary: one of the private roots (`/Users`, `/home`, `/root`, `/mnt`, `/Volumes`, `/scratch`,
      `/workspace`, `/data`, `/tmp`, `/var`, `/private`, `/opt`, alone or with more after it), a drive letter
      with a slash (`C:/`, `C:\\`), two backslashes, `~/` or `//`; a private root, a drive letter, two backslashes
      or `~/` directly after a colon counts too;
    - `../` at the start of the text or after a slash;
    - anywhere, after any character: `/Users/`, `/mnt/` or `/Volumes/` (`www/Users/alice/x`), which are no
      everyday name of a folder or of a group of metrics;
    - a path that begins with `/` at a path boundary or directly after a colon and runs through `/home/`,
      `/root/` or `/private/` before the next boundary (`/gpfs/home/alice/x`, `--out=/work/root/x`,
      `key:/gpfs/home/alice/x`, `host:/gpfs/home/alice/x`). The `//` of a URL begins no such path, and a remote
      address that puts a path behind its colon (`git@host:/org/private/repo.git`) cannot be told from a host's
      private path and is replaced too;
    - directly behind a flag, one hyphen and one letter at a path boundary (`-I/home/alice/include`,
      `CFLAGS=-I/gpfs/home/alice/include`, `-L/home/alice/lib`, `-o/tmp/out`): a private root, or a path that runs
      through `/home/`, `/root/` or `/private/` before the next boundary. A drive letter, two backslashes, `~/` or
      `//` behind a flag is not taken, and a hyphen inside a word begins no flag (`top-k/tmp/acc`,
      `eval-A/home/loss`).

    The words "the file: x" (a colon, a space and one word with no slash) are no `file:` URI; `file:x`, `file: /x`,
    `file: a/b` and `file://x` are, and are replaced as a private path.

    A text that holds a credential is replaced whole. Besides a key of a known shape and an assignment to a secret
    name, that is a signature of a signed query, also with no scheme before it (`host/blob?sv=...&sig=...`,
    `name?X-Amz-Signature=...`), with `=` and a value:

    - `X-Amz-Signature`, `X-Goog-Signature`, `X-OSS-Signature` or `q-signature`, in any case of letters, wherever
      the name begins at the start of the text or after any character but an ASCII letter or digit (a space, `?`,
      `&`, `;`, a quote, a bracket, a comma, `-`, `_`), as these names are nothing else (`a=1 & X-Amz-Signature=...`,
      `k;q-signature=...`). A longer name joined to one by `-` or `_` (`my-x-amz-signature=...`) is taken, as the
      key shapes are taken after `_` or `-`; one glued to a letter or digit (`myx-amz-signature=...`, a
      percent-encoded `&` before it) is kept;
    - `sig` or `Signature`, in any case of letters, only directly after a `?`, `&` or `&amp;` that is not at the
      start of the text and follows a character other than ASCII white space (a space, a tab, a line feed, a
      carriage return, a vertical tab or a form feed).

    Kept too: the short keys outside a query, as a model's signature or a sigma (`signature: abcdef`, `sig=0.5`),
    a percent-encoded `&`, `=` or key, and the numeric forms of the ampersand (`&#38;`) before a short key; before
    one of the four names they end in `;` and are taken.

    What it does not replace, and what it replaces too much, accepted as limits:

    - not looked for at all, and so shown as written: an e-mail address (`alice@example.com`), a host name or an IP
      address, also as the host of an address with its port (`node17.cluster.example.org`,
      `tcp://192.0.2.10:29500`), a bucket or container name (`s3://example-bucket/train`), a relative path that
      holds none of the forms above (`data/train.jsonl`, `./ckpt/model.pt`) and a home folder named by its user
      (`~alice/data/x`);
    - a root behind a word is kept, since it is an everyday name of a folder in a relative path and of a group of
      metrics (`outputs/data/run1`, `train/opt/lr`, `eval/private/accuracy`), also where it begins a private path
      (`www/data/alice/x`, `run_7/home/alice/x`);
    - a home path behind punctuation that is no path boundary, or with a space in its leading part, is shown
      (`x-/gpfs/home/a/b`, `cache@/home/alice/x`, `/My Drive/home/alice/x`): taking every character but a letter
      or digit as the beginning of a path would replace relative paths and groups of metrics
      (`./gpfs/home/alice/x`, `data/*/x/private/y`);
    - a path glued behind a flag of more than one letter is shown (`-isystem/home/alice/include`,
      `--sysroot/opt/alice`), since a training script's option is written so (`--train/data/num_workers=4`) and
      would be replaced;
    - a short signature key is kept where it does not stand directly after its `?` or `&` (`k?a=1& sig=abc`,
      `k;sig=abc`, `sig=abc`), and where its `?` or `&` follows white space, any of the six characters above
      (`h/k ?sig=abc`; `h/k ?sv=1&sig=abc` is replaced, its `&` following `1`), since a setting named `sig` is
      ordinary in a training configuration (`sig=0.5 lr=0.1`). Kept too: any of the six key names with `:` in
      place of `=` (`X-Amz-Signature: abc`, as a header is written) and a value in quotes
      (`X-Amz-Signature="abc"`);
    - a name shaped like a key, `hf_` or `sk-` and 17 or more letters, digits, `_` or `-`, is read as a key: a
      module, metric or run so named (`hf_vision_text_dual_encoder.vision_model`) is replaced whole as a
      credential, and cannot be asked for by its name.

    In an answer of the MCP server, a name the run's own evidence gives is read as a name, not as a credential,
    where this function keeps it as it stands (a scalar named `X-Amz-Signature`); the shape of a key is still
    looked for in every word, so a name shaped like a key is replaced there too (`mcp_protocol._safe`)."""
    return _metadata_text(text, None)


def _without_locations(text: str, names: Callable[[], frozenset[str]] | None) -> str:
    """`text` with each of `names()` that stands whole in it, and that the sanitizer leaves as it is, replaced by a
    neutral word."""
    if names is None:
        return text
    here = sorted((name for name in names() if name in text and sanitize_text(name) == name), key=len, reverse=True)
    for number, name in enumerate(here):
        text = re.sub(r"(?<![\w.-])" + re.escape(name) + r"(?![\w.-])", f"tqlocation{number}x", text)
    return text


_OWN_BEFORE, _OWN_AFTER = r"(?<![\w.~/\\-])", r"(?![\w/\\-]|\.\w)"
_ONE_FIELD = re.compile(r"\s*(?:[/~]|[A-Za-z]:[\\/]|\\\\|[A-Za-z][A-Za-z0-9+.-]{0,15}://)")


def _safe_text(text: str, own: tuple[str, ...], names: Callable[[], frozenset[str]] | None = None) -> str:
    """`text` as the shared sanitizer of run labels leaves it (`manifest.sanitize_text`), the server's own paths
    apart: one of `own` where it stands as a whole path, never as the beginning of a longer path and never after a
    slash or a character of a name. The sanitizer reads one field: it replaces the whole of a field that holds a
    private path. So a text with no space in it, and a text that
    begins as a path or a URL whatever spaces it holds, is given to it whole. In any other sentence only the words
    that hold a slash are given to it, each on its own, and the other words are kept, up to the first word it
    replaces as a private path: a path may hold spaces and where it ends cannot be told, so that word and every
    word after it, to the end of the text, become the one mark. That is a limit: what a sentence says after a
    private path is lost with it, also when the path held no space. A word that is a query (it begins `?` or `&`
    and holds `name=value`) is left out with the space before it, as the sanitizer leaves out the query of a URL:
    a space may part a signed query from its URL. A sentence in which it
    finds a credential is replaced whole. There, a name the run's own evidence gives (`names`, `_incident_names`)
    that stands before a colon or an equals sign is a place and no assignment of a credential, and the shape of a
    key is still looked for in every word. The same exemption covers the four makers' signature keys, an accepted
    limit: where the run gives `X-Amz-Signature` as the name of a scalar, `X-Amz-Signature=deadbeef at step 3` is
    shown as written, since a name the run gives must be shown as written or its series cannot be asked for."""
    held: dict[str, str] = {}
    for number, path in enumerate(own):
        if path in text:
            mark = f"tqownpath{number}x"
            while mark in text:
                mark += "x"
            text, held[mark] = re.sub(_OWN_BEFORE + re.escape(path) + _OWN_AFTER, mark, text), path
    if not any(character.isspace() for character in text) or _ONE_FIELD.match(text):
        safe = sanitize_text(text)
    else:
        words = re.split(r"(\s+)", text)
        clean = [sanitize_text(word) if "/" in word or "\\" in word else word for word in words]
        safe = "".join(clean)
        if _has_credential(safe) and _has_credential(_without_locations(safe, names)):
            safe = _CREDENTIAL
        else:
            for at, word in enumerate(clean):
                if word == _PRIVATE_PATH != words[at]:
                    safe = "".join(clean[:at + 1])
                    break
            safe = re.sub(r"(?:^|(?<!\s)\s+)[?&][^\s=]+=\S*", "", safe)
    for mark, path in held.items():
        safe = safe.replace(mark, path)
    return safe


def _urls_in_text(text: str) -> tuple[str, str | None]:
    # Check for broken schemes only outside complete URLs. Inspect both the
    # prefix and all gaps so punctuation can't hide an embedded private URL.
    matches = _URI.finditer(text)
    current = next(matches, None)
    end = 0
    signed = False
    while True:
        gap = text[end:current.start() if current else len(text)].strip()
        if _FILE_URI.search(gap) or (current and current.group()[:5].lower() == "file:"):
            return _PRIVATE_PATH, _PRIVATE_PATH
        if "://" in gap or _MALFORMED_SCHEME.search(gap):
            return _BAD_URI, _BAD_URI
        # Whitespace can split a credential or a signed query across tokens.
        if end and gap and (text[end - 1] == ":" or gap.startswith(":") or re.search("[@?;#&]", gap) or
                             (signed and not re.fullmatch(r"--[a-zA-Z][\w-]*(?:\s+\d+)?", gap))):
            return _BAD_URI, _BAD_URI
        # A colon can separate local paths, but is also valid in remote URL paths.
        if _PATH_LIST.search(gap):
            return _PRIVATE_PATH, _PRIVATE_PATH
        if current is None:
            break
        signed = bool(re.search("[?;#]", current.group()))
        end = current.end()
        current = next(matches, None)

    # One count per changed field, even when several URLs occur in the same text.
    marker = None

    def replace(match: re.Match[str]) -> str:
        nonlocal marker
        raw = match.group()
        clean = sanitize_url(raw)
        if marker == _PRIVATE_PATH:
            return clean
        if clean == _PRIVATE_PATH or (clean in _REDACTIONS and marker != _CREDENTIAL):
            marker = clean
        elif clean != raw and "@" in raw and not re.search("[;?#]", raw.rpartition("@")[2]):
            marker = _CREDENTIAL
        return clean

    result = _URI.sub(replace, text)
    return (_PRIVATE_PATH if marker == _PRIVATE_PATH else result), marker


def _metadata_text(text: str, counts: dict[str, int] | None) -> str:
    return _metadata_text_rule(text, counts)[0]


_URL_RULES = {_PRIVATE_PATH: "url_private_path", _BAD_URI: "url_unparseable", _CREDENTIAL: "url_credential",
              None: "url_signed"}


def _metadata_text_rule(text: str, counts: dict[str, int] | None = None) -> tuple[str, tuple[str, int, str] | None]:
    """`_metadata_text`, and the rule that decides what it gives (`_cleaner_rule`): None exactly when it gives
    `text` back as it is."""
    raw = str.__str__(text)
    text = re.sub("[\ud800-\udfff]", "-", raw)
    rule = None if text == raw else ("surrogate", re.search("[\ud800-\udfff]", raw).start(), "")
    if text.isalnum() and not any(prefix in text for prefix in ("AKIA", "ASIA", "AIza")):
        return text, rule
    safe, marker = _urls_in_text(text) if ":" in text or "//" in text else (text, None)
    limit = len(text)
    if safe != text:
        if safe in _REDACTIONS:
            found = [m.start() for m in (_URI.search(text), _FILE_URI.search(text), _MALFORMED_SCHEME.search(text),
                                         _PATH_LIST.search(text)) if m] + [i for i in (text.find("://"),) if i >= 0]
            limit = min(found, default=0)
        else:
            limit = next((i for i, (a, b) in enumerate(zip(text, safe)) if a != b), min(len(text), len(safe)))
        rule = (_URL_RULES.get(marker, "url_signed"), limit, "")
    path = _PATH.search(safe)
    glued = None if path else _GLUED_PATH.search(_URI.sub(" ", safe))
    if path or glued:
        found = path or glued
        at = found.start(found.lastgroup or 0)
        if glued and (url := _URI.search(safe)):
            at = min(at, url.start())
        safe, rule = _PRIVATE_PATH, (found.lastgroup or "private_path", min(at, limit), "")
    elif (credential := _credential_rule(safe)) is not None:
        safe, rule = _CREDENTIAL, (credential[0], min(credential[1], limit), credential[2])
    if counts is not None and safe != text:
        reason = _REDACTIONS.get(safe, _REDACTIONS[marker] if marker else "redacted_signed_url")
        counts[reason] = counts.get(reason, 0) + 1
    return safe, rule


def _cleaner_rule(text: str) -> tuple[str, int, str] | None:
    """Which rule of the shared cleaner (`sanitize_text`) changes `text`, and where: (its key in `_CLEANER_RULES`,
    the index of the character where what that rule found begins, the secret's name of an assignment or ""), or
    None when the cleaner gives `text` back as it is. It is the cleaner's own reading, by its own compiled patterns
    and in its own order, so the rule named is the one that decides what the cleaner gives."""
    return _metadata_text_rule(text)[1]


_CLEANER_RULES = {
    "github": "a GitHub token (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_` or `github_pat_`, not after a letter or digit)",
    "hugging_face": "a Hugging Face token (`hf_` and 17 or more letters, digits, `_` or `-`)",
    "sk": "an API key (`sk-` and 17 or more letters, digits, `_` or `-`)",
    "aws": "an AWS access key ID (`AKIA` or `ASIA` and 16 capital letters or digits)",
    "google": "a Google API key (`AIza` and 35 letters, digits, `_` or `-`)",
    "slack": "a Slack token (`xoxb-`, `xoxa-`, `xoxp-`, `xoxr-` or `xoxs-`, not after a letter or digit)",
    "gitlab": "a GitLab token (`glpat-`, not after a letter or digit)",
    "wandb": "a W&B API key (`wandb_` and 20 or more letters, digits, `_` or `-`)",
    "private_key": "a private key (`-----BEGIN`, a kind, `PRIVATE KEY-----`)",
    "jwt": "a JSON Web Token (three parts of 10 or more characters joined by `.`, the first two beginning `eyJ`)",
    "authorization": "an authorization header (`Bearer` or `Basic`, in any case, then a space and a word)",
    "makers_signature": "a signed URL's signature (`X-Amz-Signature=`, `X-Goog-Signature=`, `X-OSS-Signature=` or "
                        "`q-signature=`, in any case, and a value)",
    "query_signature": "a signed URL's signature (`sig=` or `signature=` and a value, directly after a `?` or `&`)",
    "assignment": "an assignment to a name that holds `{name}` (`name=value` or `name: value`)",
    "private_path": "a private path (`/home`, `/Users`, `/root`, `/mnt`, `/Volumes`, `/scratch`, `/workspace`, "
                    "`/data`, `/tmp`, `/var`, `/private` or `/opt` at the start or after a space, `=`, a quote or a "
                    "bracket; a drive letter such as `C:/`; `~/`; `//` or two backslashes)",
    "parent_folder": "a step out of the folder (`../` at the start or after a slash)",
    "glued_path": "a private folder inside a word (`/Users/`, `/mnt/` or `/Volumes/`)",
    "home_path": "a path through a home folder (`/home/`, `/root/` or `/private/` further on, as in `/gpfs/home/x`)",
    "url_private_path": "a local file address (`file:`) or a private path after a `:`",
    "url_unparseable": "an address that cannot be read safely as a URL",
    "url_credential": "an address with a user name or a password in it",
    "url_signed": "a URL whose query, fragment or user part is left out",
    "surrogate": "a character UTF-8 cannot encode (a lone surrogate)",
}


def _cleaner_shape(rule: tuple[str, int, str]) -> str:
    """The words for a rule `_cleaner_rule` names and where it begins, counted from 1, never the text itself."""
    key, at, name = rule
    words = _CLEANER_RULES.get(key, "a credential or a private path").replace("{name}", name)
    return f"{words}, beginning at character {at + 1} of the ID (the first character is 1)"


def _config_text(text: str, counts: dict[str, int] | None) -> str | dict[str, str]:
    safe = _metadata_text(text, counts)
    if safe != str.__str__(text) and safe in _REDACTIONS:
        return {"_tq_redacted": _REDACTIONS[safe]}
    return safe


def _text(value: Any) -> str | None:
    return (str.__str__(value) or None) if isinstance(value, str) else None


def _project_label(text: str, counts: dict[str, int] | None = None) -> str:
    text = re.sub("[\ud800-\udfff]", "-", str.__str__(text))
    return text if _metadata_text(text, counts) == text else "redacted"


def resolve_project(argument: str | None, tracker: str | None = None, *,
                    counts: dict[str, int] | None = None) -> str:
    """The argument, then `TENSORQUILL_PROJECT`, then the tracker's, then `uncategorized`.

    An argument that breaks the rule raises `ValueError`, at `init`, like any other bad
    argument. A name from the environment or the tracker that breaks it (an MLflow experiment
    is often a path) is made to fit, with a warning: a name TensorQuill was never given must
    not stop a run from starting.
    """
    if argument is not None:
        if not isinstance(argument, str):
            raise ValueError(f"project must be a string, not {type(argument).__name__}")
        argument = str.__str__(argument)
        label = _project_label(argument, counts)
        problem = project_problem(argument)
        if problem:
            if label != argument:
                raise ValueError("a private project label cannot be used")
            raise ValueError(f"project {argument!r} cannot be used: {problem}")
        return label
    for found, where in ((os.environ.get(PROJECT_ENV), PROJECT_ENV), (tracker, "the tracker's project")):
        if not _text(found):
            continue
        found = str.__str__(found)
        label = _project_label(found, counts)
        if label != found and label == "redacted":
            _say(f"{where} is private and cannot be a TensorQuill project name. The run is filed under 'redacted'.",
                 stacklevel=4)
            return label
        found = label
        problem = project_problem(found)
        if problem is None:
            return found
        fitted = conform_project(found)
        _say(
            f"{where} is {found!r}, which cannot be a TensorQuill project name ({problem}); "
            f"the run is filed under {fitted!r}. Pass project= to choose the name.",
            stacklevel=4,
        )
        return fitted
    return DEFAULT_PROJECT


def resolve_name(argument: str | None, run_id: str | None, tracker: str | None = None, *,
                 counts: dict[str, int] | None = None) -> str | None:
    """The argument, then `TENSORQUILL_RUN_NAME`, then the tracker's run name, then the run ID.
    A label: it may repeat within a project."""
    if argument is not None and not isinstance(argument, str):
        raise ValueError(f"name must be a string, not {type(argument).__name__}")
    name = _text(argument) or _text(os.environ.get(NAME_ENV)) or _text(tracker) or run_id
    return _metadata_text(name, counts) if name is not None else None


_SECRET_KEY = re.compile(
    r"(?:^|_)(?:token|secret|password|passwd|pwd|api_?key|access_?key|private_?key|auth|authorization|bearer"
    r"|cookie|credentials?|dsn|signing_?key|webhook_?url)(?:_|$)"
)
_TRAINING_TOKEN = re.compile(
    r"^(?:(?:pad|eos|bos|unk|sep|cls|mask)_token(?:_i_?ds?)?|token_(?:i_?ds?|type_i_?ds|entropy))$"
)


def _secret_key(key: str) -> bool:
    """Check both the literal segments and camel case, including APIKey and webhookURL."""
    return _secret_name(key) is not None


def _secret_name(key: str) -> str | None:
    """The secret's name `_secret_key` finds in `key`, as it reads it (`token` in `max_token_len`), or None."""
    split = re.sub(r"([A-Z])([A-Z][a-z])", r"\1_\2", key)
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", split)
    for form in (key, split):
        normalized = re.sub("[^a-z0-9]+", "_", form.lower()).strip("_")
        if _TRAINING_TOKEN.fullmatch(normalized):
            return None
        found = _SECRET_KEY.search(normalized)
        if found:
            return found.group().strip("_")
    return None


_ASSIGNMENT = re.compile(r"""(?<![\w.-])([\w.-]+)(?:\\*["'])?\s*([:=])\s*(?=\S)""")
_QUERY_KEY = re.compile(r"(?:&[Aa][Mm][Pp];|[?&])([A-Za-z-]+)=[A-Za-z0-9%+/_.~-]")
_MAKERS_SIGNATURE = re.compile(
    r"(?:^|[^A-Za-z0-9])(?P<makers_signature>(?:[Xx]-(?:[Aa][Mm][Zz]|[Gg][Oo][Oo][Gg]|[Oo][Ss][Ss])-|[Qq]-)"
    r"[Ss][Ii][Gg][Nn][Aa][Tt][Uu][Rr][Ee]=[A-Za-z0-9%+/_.~-])")
_SIGNATURE_KEYS = ("sig", "signature")


def _has_credential(text: str) -> bool:
    return _credential_rule(text) is not None


def _credential_rule(text: str) -> tuple[str, int, str] | None:
    """The first rule of `_has_credential` that finds a credential in `text`, as (its key in `_CLEANER_RULES`, the
    index where what it found begins, the secret's name an assignment's name holds or "" for another rule)."""
    # Treat an inline assignment like the same key in a config dictionary.
    found = _CREDENTIAL_SEARCH.search(text)
    found = _CREDENTIAL_TOKEN.match(text, found.start()) if found else _MAKERS_SIGNATURE.search(text)
    if found:
        return found.lastgroup or "credential", found.start(found.lastgroup or 0), ""
    for match in _QUERY_KEY.finditer(text):
        if match.start() and text[match.start() - 1] not in " \t\n\r\v\f" and match[1].lower() in _SIGNATURE_KEYS:
            return "query_signature", match.start(1), ""
    for match in _ASSIGNMENT.finditer(text):
        if match[2] == ":" and text.endswith("://", 0, match.start()):
            continue  # A host followed by its port.
        name = _secret_name(match[1])
        if name is not None:
            return "assignment", match.start(1), name
    return None


def _metadata_string(value: Any) -> str:
    """Formatting an existing tensor can read the device, even for a single scalar."""
    if isinstance(value, str):
        return str.__str__(value)
    tensor = getattr(sys.modules.get("torch"), "Tensor", None)
    if tensor is not None and isinstance(value, tensor):
        return "<Tensor>"
    # A container repr can format its tensors without going through Tensor.__str__.
    for kind in (set, frozenset, SimpleNamespace):
        if issubclass(type(value), kind):
            return f"<{kind.__name__}>"
    if issubclass(type(value), getattr(sys.modules.get("argparse"), "Namespace", ())):
        return "<Namespace>"
    return str(value)


def _is_mapping(value: Any) -> bool:
    """Check the actual type. A proxy's __class__ may raise or pretend to be a scalar."""
    kind = type(value)
    if issubclass(kind, dict):
        return True
    try:
        return issubclass(kind, Mapping)
    except Exception:  # noqa: BLE001  ABC caching can invoke a user metaclass's hash
        return any(base is Mapping for base in type.__dict__["__mro__"].__get__(kind))


def _value_type(value: Any) -> str:
    return sanitize_text(type.__dict__["__name__"].__get__(type(value)))


CONFIG_DEPTH = 32
MAX_NODES = 2_048
MAX_COLLECTION_ITEMS = 256
MAX_KEY_JSON_BYTES = 128
MAX_STR_JSON_BYTES = 512
_CONFIG_BYTES = 20_480
_LEDGER_REASONS = (*_REDACTIONS.values(), "redacted_signed_url", "field_truncated_size_limit",
                   "keys_omitted", "tags_omitted", "setup_fields_omitted")
_LEDGER_PATH = re.compile(r"config(?:\.[0-9]{1,10}){1,32}")


def _nodes(value: Any) -> int:
    if type(value) is dict:
        value = value.values()
    elif type(value) is not list:
        return 1
    return 1 + sum(_nodes(item) for item in value)


class _TooLarge(Exception):
    """The rest of this subtree is outside the traversal allowance."""


def _collection(value: Any) -> bool:
    return _is_mapping(value) or issubclass(type(value), (list, tuple))


def _config_chunks(value: Any) -> Iterator[bytes]:
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    for chunk in encoder.iterencode(value):
        yield chunk.encode("utf-8")


def _fingerprint(value: Any) -> str:
    digest = hashlib.sha256()
    for chunk in _config_chunks(value):
        digest.update(chunk)
    return digest.hexdigest()[:16]


def _truncated(value: Any, *, complete: bool = False) -> dict[str, Any]:
    if issubclass(type(value), int):
        return {"_tq_truncated": True, "type": "int"}
    kind = "str" if issubclass(type(value), str) else "dict" if _is_mapping(value) else "list"
    marker: dict[str, Any] = {"_tq_truncated": True, "type": kind, "len": len(value)}
    if complete:
        marker["sha256"] = _fingerprint(value)
    return marker


class _ConfigBudget:
    """Only for new configurations. Older manifests must remain readable at their original depth."""

    def __init__(self, counts: dict[str, int], paths: list[str]) -> None:
        self.counts = counts
        self.paths = paths
        self.positions: dict[str, int] = {}
        self.complete: set[str] = set()
        self.remaining = MAX_NODES - 1
        self.share = 0

    def note_truncation(self) -> None:
        reason = "field_truncated_size_limit"
        self.counts[reason] = self.counts.get(reason, 0) + 1

    def truncate(self, value: Any, *, complete: bool = False) -> dict[str, Any]:
        self.note_truncation()
        return _truncated(value, complete=complete)

    def omit(self, count: int = 1) -> None:
        if count:
            self.counts["keys_omitted"] = self.counts.get("keys_omitted", 0) + count

    def sample(self, position: int | None) -> None:
        # Use positions in the supplied mapping. A key itself may contain sensitive text.
        if position is not None and len(self.paths) < 32:
            self.paths.append(f"config.{position}")

    def entries(self, config: Mapping[Any, Any]) -> list[tuple[Any, Any]]:
        size = len(config)
        table = config.data if type(config) is UserDict else config
        wide = size > self.remaining and type(table) in (dict, OrderedDict, defaultdict)
        entries = list(islice(config.items(), self.remaining - 2 if wide else self.remaining))
        self.positions = {key: i for i, (key, _) in enumerate(entries) if type(key) is str}
        # The two reserved dictionary lookups have no known ordinal. Use dict.get
        # directly so a missing option never invokes a default factory.
        if wide:
            missing = object()
            for key in ("lr", "seed"):
                if key not in self.positions:
                    value = dict.get(table, key, missing)
                    if value is not missing:
                        entries.append((key, value))
        self.omit(max(0, size - len(entries)))
        scalars = []
        subtrees = []
        for key, item in entries:
            (subtrees if _collection(item) else scalars).append((key, item))
        def priority(pair: tuple[Any, Any]) -> int:
            if type(pair[0]) is str and pair[0] in ("lr", "seed"):
                return 0
            return 1 if type(pair[1]) in (int, float, bool) else 2

        scalars.sort(key=priority)
        self.share = 0 if wide else (self.remaining - len(entries)) // max(1, len(subtrees))
        return scalars + subtrees

    def fit(self, config: dict[str, Any]) -> dict[str, Any]:
        kept = {}
        size = 2  # braces
        nodes = 1
        for key, item in config.items():
            overhead = _block_bytes(key) + 1 + bool(kept)
            try:
                cost = overhead + _block_bytes(item)
                count = _nodes(item)
            except ValueError:
                # Keep the Python integer but charge the marker's bytes and nodes.
                marker = _truncated(item)
                cost = overhead + _block_bytes(marker)
                count = _nodes(marker)
            if ((size + cost > _CONFIG_BYTES or nodes + count > MAX_NODES)
                    and key in self.complete and len(kept) < MAX_COLLECTION_ITEMS):
                item = self.truncate(item, complete=True)
                self.sample(self.positions.get(key))
                cost = overhead + _block_bytes(item)
                count = _nodes(item)
            if len(kept) >= MAX_COLLECTION_ITEMS or size + cost > _CONFIG_BYTES or nodes + count > MAX_NODES:
                self.omit()
                self.sample(self.positions.get(key))
                continue
            size += cost
            nodes += count
            kept[key] = item
        return kept

    def children(self, value: Any) -> Any:
        if len(value) > min(MAX_COLLECTION_ITEMS, self.remaining):
            raise _TooLarge
        items = value.items() if _is_mapping(value) else value
        for index, item in enumerate(items):
            if index >= MAX_COLLECTION_ITEMS or self.remaining <= 0:
                raise _TooLarge
            self.remaining -= 1
            yield item


def _plain(value: Any, depth: int = 1, above: frozenset[int] = frozenset(), cut: list[str] | None = None,
           counts: dict[str, int] | None = None, limit: int = CONFIG_DEPTH,
           budget: _ConfigBudget | None = None) -> Any:
    """A config value with private keys and values masked. Keep scalar types (a
    number that is not finite as its text), lists and dictionaries of those, anything else
    as its text. `depth` is the level `value` sits at (the config's own dictionary is 1): a dictionary or list at a
    level past `limit` is replaced by a text that says it was cut there, and one that holds a dictionary or
    list it is inside by a text that says so; each is noted in `cut`. What lies under a cut is not read at all, so a
    cut costs nothing however much it held (its depth is not measured: that would walk every value under it)."""
    if issubclass(type(value), str):
        # At the JSON reader's last container, an object marker would make the
        # sanitized file unreadable. A text marker needs no additional level.
        if depth > DEPTH_LIMIT:
            return _metadata_text(value, counts)
        text = _config_text(value, counts)
        if budget and isinstance(text, str) and (
                len(text) > MAX_STR_JSON_BYTES or _block_bytes(text) > MAX_STR_JSON_BYTES):
            return budget.truncate(text, complete=text == str.__str__(value))
        return text
    if value is None or issubclass(type(value), int):
        if value is not None and int.bit_length(value) > 1023:
            # serde_json rejects numbers outside its floating-point range before
            # preserving the raw text. Ordinary wide seeds remain exact.
            if budget and depth > 2:
                return budget.truncate(value)
            try:
                _block_bytes(value)
            except ValueError:
                if budget:
                    return value  # The direct Python build keeps this top-level scalar.
                if counts is not None:
                    reason = "field_truncated_size_limit"
                    counts[reason] = counts.get(reason, 0) + 1
                return _truncated(value)
            if budget:
                return budget.truncate(value)
        return value
    if issubclass(type(value), float):
        return value if math.isfinite(value) else float.__repr__(value)
    mapping = _is_mapping(value)
    if mapping or issubclass(type(value), (list, tuple)):
        if id(value) in above:
            if cut is not None:
                cut.append("itself")
            if budget:
                budget.note_truncation()
            return f"<cut: holds a {_value_type(value)} it is inside>"
        if depth > limit:
            # A scalar at the last level can become a one-field marker on the first pass.
            if depth <= DEPTH_LIMIT and type(value) is dict and len(value) == 1:
                key, reason = next(iter(value.items()))
                if type(key) is str and key == "_tq_redacted" and type(reason) is str and reason in _REDACTIONS.values():
                    return {"_tq_redacted": reason}
            if cut is not None:
                cut.append("deep")
            if budget:
                budget.note_truncation()
            return f"<cut: a {_value_type(value)} nested past the {limit} levels kept>"
        inside = above | {id(value)}
        if mapping:
            result = {}
            renamed = []
            items = value.items() if budget is None else (
                budget.entries(value) if depth == 1 else budget.children(value))
            for key, item in items:
                before = sum(budget.counts.values()) if budget and depth == 1 else 0
                raw = _metadata_string(key)
                oversized = budget and (len(raw) > MAX_KEY_JSON_BYTES or _block_bytes(raw) > MAX_KEY_JSON_BYTES)
                safe = raw if oversized else _metadata_text(raw, counts)
                if oversized or (budget and safe != raw and _block_bytes(safe) > MAX_KEY_JSON_BYTES):
                    if depth > 1:
                        raise _TooLarge
                    budget.omit()
                    budget.sample(budget.positions.get(raw))
                    continue
                if safe != raw and safe in _REDACTIONS:
                    kept = safe if depth >= DEPTH_LIMIT else {"_tq_redacted": _REDACTIONS[safe]}
                elif _secret_key(safe) and item is not None:
                    kept = _CREDENTIAL if depth >= DEPTH_LIMIT else {"_tq_redacted": "redacted_credential"}
                    if counts is not None and not (type(item) is type(kept) and item == kept):
                        counts["redacted_credential"] = counts.get("redacted_credential", 0) + 1
                else:
                    if budget is not None and depth == 1:
                        budget.remaining = budget.share
                    try:
                        kept = _plain(item, depth + 1, inside, cut, counts, limit, budget)
                    except _TooLarge:
                        if depth != 1:
                            raise
                        kept = budget.truncate(item)
                if budget and depth == 1:
                    changed = sum(budget.counts.values()) > before
                    if _collection(item) and sum(map(len, _config_chunks(kept))) > _CONFIG_BYTES:
                        kept = budget.truncate(kept, complete=not changed)
                        changed = True
                    if changed:
                        budget.sample(budget.positions.get(raw))
                    elif _collection(item):
                        budget.complete.add(safe)
                if safe == raw:
                    result[safe] = kept
                else:
                    renamed.append((safe, kept))
            suffixes = {}
            for key, kept in renamed:
                candidate = key
                base = key if key in _REDACTIONS else "<redacted:key>"
                while candidate in result:
                    suffixes[base] = suffixes.get(base, 1) + 1
                    candidate = f"{base}#{suffixes[base]}"
                result[candidate] = kept
            return result
        values = value if budget is None else budget.children(value)
        return [_plain(v, depth + 1, inside, cut, counts, limit, budget) for v in values]
    try:
        text = _config_text(_metadata_string(value), counts)
        if budget and isinstance(text, str) and _block_bytes(text) > MAX_STR_JSON_BYTES:
            return budget.truncate(text)
        return text
    except Exception:  # noqa: BLE001  a config value's own __str__
        return f"<{_value_type(value)}>"


def check_metadata(tags: Any, config: Any) -> None:
    """Validate arguments on every rank. Only the manifest writer traverses their contents."""
    if config is not None and not _is_mapping(config):
        raise ValueError(f"config must be a dictionary of hyperparameters, not {type(config).__name__}")
    if tags is not None:
        # Check iteration support without invoking user metaclass attributes or descriptors.
        bases = type.__dict__["__mro__"].__get__(type(tags))
        for base in bases:
            namespace = type.__dict__["__dict__"].__get__(base)
            if "__iter__" in namespace or "__getitem__" in namespace:
                return
        raise ValueError(f"tags must be a list of strings, not {type(tags).__name__}")


def clean_config(config: Any, *, counts: dict[str, int] | None = None,
                 paths: list[str] | None = None) -> dict[str, Any]:
    """`config` as the manifest keeps it (`_plain`): nested at most `CONFIG_DEPTH` levels, with one warning, never an
    error, when something was cut."""
    if config is None:
        return {}
    check_metadata(None, config)
    cut: list[str] = []
    if counts is None:
        counts = {}
    try:
        budget = _ConfigBudget(counts, paths if paths is not None else [])
        cleaned = budget.fit(_plain(config, 1, frozenset(), cut, counts, budget=budget))
    except Exception:  # noqa: BLE001  a mapping may fail while being inspected
        _say("TensorQuill could not read the run config and left it out.", stacklevel=3)
        return {}
    if cut:
        what = [words for kind, words in (("deep", f"is nested more than {CONFIG_DEPTH} levels deep"),
                                          ("itself", "holds a dictionary or list inside itself")) if kind in cut]
        _say(f"the config given to init {' and '.join(what)}: the run manifest keeps {CONFIG_DEPTH} levels and no"
             " dictionary or list inside itself, and each value cut is a text that says so", stacklevel=3)
    return cleaned


def _cut_json(text: str, limit: int) -> str:
    """Largest prefix fitting a UTF-8 JSON string, including escapes and both quotes."""
    text = text[:limit - 2]
    if _block_bytes(text) <= limit:
        return text
    low, high = 0, len(text)
    while high - low > 1:
        middle = (low + high) // 2
        if _block_bytes(text[:middle]) <= limit:
            low = middle
        else:
            high = middle
    return text[:low]


def _setup_prefix(safe: str, limit: int) -> str:
    """A clipped label must pass the same privacy check when read back."""
    kept = _cut_json(safe, limit)
    if kept != safe:
        # A partial URL or path can look private even though the full label was safe.
        while kept and sanitize_text(kept) != kept:
            kept = kept[:-1]
    return kept


def _label(text: str, counts: dict[str, int] | None, limit: int) -> str:
    safe = _metadata_text(text, counts)
    kept = _setup_prefix(safe, limit)
    if kept != safe and counts is not None:
        counts["field_truncated_size_limit"] = counts.get("field_truncated_size_limit", 0) + 1
    return kept


def clean_tags(tags: Any, *, counts: dict[str, int] | None = None) -> list[str]:
    if tags is None:
        return []
    if issubclass(type(tags), str):
        return [_label(tags, counts, 64)]
    check_metadata(tags, None)
    try:
        result: list[str] = []
        size = 2
        for tag in tags:
            if len(result) == 32:
                break
            if _collection(tag):
                budget = _ConfigBudget(counts if counts is not None else {}, [])
                try:
                    tag = _plain(tag, depth=2, counts=counts, budget=budget)
                except _TooLarge:
                    tag = "<truncated>"
            text = _label(_metadata_string(tag), counts, 64)
            size += _block_bytes(text) + bool(result)
            if size > 1024:
                break
            result.append(text)
        else:
            return result
        if counts is not None:
            # For a one-shot iterable only the first skipped tag is known.
            try:
                omitted = 1 if isinstance(tags, Iterator) else max(1, len(tags) - len(result))
            except Exception:  # noqa: BLE001  length can be unavailable even for an iterable
                omitted = 1
            counts["tags_omitted"] = counts.get("tags_omitted", 0) + omitted
        return result
    except Exception:  # noqa: BLE001  a tag or the iterator may fail
        _say("TensorQuill could not read the run tags and left them out.", stacklevel=3)
        return []


def _versions() -> tuple[str | None, str | None]:
    package = sys.modules.get(__package__ or "tensorquill")
    torch = sys.modules.get("torch")
    return getattr(package, "__version__", None), getattr(torch, "__version__", None) and str(torch.__version__)


NUMERICAL_SETTINGS_KEY = "numerical_settings"
PINNED_FLUSH_KEY = "pinned_flush"
NOT_RECORDED = "the run manifest was written before TensorQuill recorded the run's numerical settings"
SETTING_TEXT_MAX = 190  # ASCII characters between the two JSON quotes.
_ERROR_TEXT_MAX = 192
_TORCH_SETTINGS: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("torch.are_deterministic_algorithms_enabled()", ("are_deterministic_algorithms_enabled",), True),
    ("torch.is_deterministic_algorithms_warn_only_enabled()", ("is_deterministic_algorithms_warn_only_enabled",), True),
    ("torch.backends.cudnn.deterministic", ("backends", "cudnn", "deterministic"), False),
    ("torch.backends.cudnn.benchmark", ("backends", "cudnn", "benchmark"), False),
    ("torch.backends.cuda.matmul.allow_tf32", ("backends", "cuda", "matmul", "allow_tf32"), False),
    ("torch.utils.deterministic.fill_uninitialized_memory", ("utils", "deterministic", "fill_uninitialized_memory"), False),
    ("torch.backends.cuda.matmul.fp32_precision", ("backends", "cuda", "matmul", "fp32_precision"), False),
    ("torch.backends.cudnn.allow_tf32", ("backends", "cudnn", "allow_tf32"), False),
)
_ENV_SETTINGS = ("CUBLAS_WORKSPACE_CONFIG", "CUDA_DEVICE_MAX_CONNECTIONS")


def _cut(text: str, limit: int) -> str:
    return _cut_json(text, limit)


def _setting_value(value: Any, *, bound: bool = True) -> dict[str, Any]:
    """A setting's value as the manifest keeps it: plain JSON as it is, anything else as its
    text, and a text longer than `SETTING_TEXT_MAX` cut, with its length."""
    if value is None or isinstance(value, (bool, int)):
        return {"value": value}
    if isinstance(value, float):
        return {"value": value if math.isfinite(value) else str(value)}
    if not isinstance(value, str):
        try:
            value = str(value)
        except Exception:  # noqa: BLE001  a value's own __str__
            value = f"<{type(value).__name__}>"
    if not bound:
        # Setup is scrubbed as a block before retaining any prefix or length.
        return {"value": value}
    short = _cut_json(value, SETTING_TEXT_MAX + 2)
    if short != value:
        return {"value": short, "cut_from_length": len(value)}
    return {"value": value}


class _Missing(Exception):
    """A setting this PyTorch does not have."""


def _read_one(read: Any, keep_warning: bool = True) -> dict[str, Any]:
    """`read()` as an entry: its value, or why it could not be read. Never raises. With `keep_warning` a warning
    the read gives is kept beside the value (`catch_warnings`, which swaps the process's warning filters while it
    reads); without it the filters are left alone, so a warning is shown as any other, or under `-W error` read
    as an error and recorded under `not_read`.

    With `keep_warning` (the manifest's read at `init`) an error is kept with its message, which `_setup_value` cleans
    with the rest of the manifest. Without it (a replica observation's read, on the training thread at a step's end)
    an error is kept by its type's name alone: its message is never read there."""
    try:
        if not keep_warning:
            return _setting_value(read())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            entry = _setting_value(read(), bound=False)
        if caught:
            first = caught[0]
            entry["warning"] = f"{first.category.__name__}: {first.message}"
        return entry
    except _Missing as missing:
        message = str(missing)
        return {"not_read": message} if keep_warning else {"not_read": _cut(sanitize_text(message), _ERROR_TEXT_MAX)}
    except Exception as error:  # noqa: BLE001  a read that raises is recorded, never raised
        if not keep_warning:
            return {"not_read": f"reading it raised {type(error).__name__}"}
        return {"not_read": f"reading it raised {type(error).__name__}: {error}"}


def _tf32_from_fp32_precision(torch: Any, path: tuple[str, ...]) -> bool | None:
    """When PyTorch 2.9+ refuses a legacy `allow_tf32` read because the caller set TF32 through
    the new `fp32_precision` API (`torch.backends.fp32_precision = 'tf32'`, as `transformers`
    `TrainingArguments` does for `bf16`), read the equivalent boolean from `fp32_precision` without
    mutating any state. Returns None when no single unambiguous `fp32_precision` value applies."""
    if path == ("backends", "cuda", "matmul", "allow_tf32"):
        matmul = getattr(getattr(getattr(torch, "backends", None), "cuda", None), "matmul", None)
        mode = getattr(matmul, "fp32_precision", None)
        if mode in ("tf32", "ieee"):
            return mode == "tf32"
    elif path == ("backends", "cudnn", "allow_tf32"):
        cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
        conv = getattr(getattr(cudnn, "conv", None), "fp32_precision", None)
        rnn = getattr(getattr(cudnn, "rnn", None), "fp32_precision", None)
        if conv == rnn and conv in ("tf32", "ieee"):
            return conv == "tf32"
    return None


def _torch_reader(torch: Any, path: tuple[str, ...], call: bool) -> Any:
    def read() -> Any:
        found = torch
        for depth, part in enumerate(path):
            try:
                found = getattr(found, part)
            except AttributeError:
                version = getattr(torch, "__version__", None)
                raise _Missing(f"this PyTorch{f' ({version})' if version else ''} has no "
                               f"torch.{'.'.join(path[: depth + 1])}") from None
            except RuntimeError:
                if not call and depth == len(path) - 1:
                    resolved = _tf32_from_fp32_precision(torch, path)
                    if resolved is not None:
                        return resolved
                raise
        return found() if call else found

    return read


def _read_numerical_settings(keep_warning: bool = True) -> dict[str, Any]:
    torch = sys.modules.get("torch")
    settings: dict[str, Any] = {}
    for name, path, call in _TORCH_SETTINGS:
        settings[name] = ({"not_read": "torch is not imported"} if torch is None
                          else _read_one(_torch_reader(torch, path, call), keep_warning))
    for variable in _ENV_SETTINGS:
        settings[f"os.environ.get('{variable}')"] = _read_one(lambda variable=variable: os.environ.get(variable),
                                                              keep_warning)
    return {"read_at": "init", "settings": settings}


TORCH_VERSION_SETTING = "torch.__version__"
THREADS_SETTING = "torch.get_num_threads()"
DEVICE_NAME_SETTING = "device_name"


def observation_settings(device_name: Any = None) -> dict[str, Any]:
    """The numerical settings one replica observation carries (its `settings`), read on the training thread at the
    step's end by each rank: every setting the manifest's `numerical_settings` reads, as it writes them
    (`{"value": ...}` or `{"not_read": why}`), and `torch.__version__`, `torch.get_num_threads()` and
    `device_name` (the caller's, read once: an entry, or None for one not read). Whether healthy replicas come out
    bit-identical depends on them, and ranks above 0 write no manifest the store sees, so the judge can say which
    differed between the ranks it compares only from here.

    The warning filters are left alone (`_read_one` without `keep_warning`): `catch_warnings` swaps them for the
    whole process, so a warning the writer thread gave meanwhile would be lost. Cost: 10 attribute and environment
    reads and two calls: 8.0 microseconds a read, against 59 with the warnings kept (the median of 7 runs of 2,000
    reads, an Apple M1 Pro, PyTorch 2.15, Dec 1, 2026, load average 59 to 147 from other work), every `replica_every`
    steps. Never raises. A read that raises is kept by the error's type's name alone, its message never read."""
    try:
        settings = dict(_read_numerical_settings(keep_warning=False)["settings"])
        torch = sys.modules.get("torch")
        settings[TORCH_VERSION_SETTING] = ({"not_read": "torch is not imported"} if torch is None
                                           else _read_one(lambda: str(torch.__version__), False))
        settings[THREADS_SETTING] = ({"not_read": "torch is not imported"} if torch is None
                                     else _read_one(lambda: torch.get_num_threads(), False))
        settings[DEVICE_NAME_SETTING] = (dict(device_name) if isinstance(device_name, Mapping)
                                         else {"not_read": "the device was not named"})
        return settings
    except Exception as error:  # noqa: BLE001  nothing here may stop a run
        return {"not_read": {"not_read": f"reading them raised {type(error).__name__}"}}


def numerical_settings_block(*, counts: dict[str, int] | None = None) -> dict[str, Any]:
    """The manifest's `numerical_settings`: each setting as this process has it now. Never raises."""
    try:
        return _bounded_start(_setup_value(_read_numerical_settings(), counts))
    except Exception as error:  # noqa: BLE001  nothing here may stop a run
        reason = _metadata_text(f"reading them raised {type(error).__name__}: {error}", counts)
        return {"read_at": "init", "not_read": _setup_prefix(reason, _ERROR_TEXT_MAX)}


def numerical_settings(manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    """What a run manifest says of the run's numerical settings, for every reader that shows them:
    the block with `recorded: True`, or `{"recorded": False, "why": ...}` for a run without a
    manifest or one written before they were recorded. A run whose settings were not recorded is
    never read as having the defaults."""
    if not isinstance(manifest, Mapping):
        return {"recorded": False, "why": "the run has no manifest"}
    block = manifest.get(NUMERICAL_SETTINGS_KEY)
    if not isinstance(block, Mapping):
        return {"recorded": False, "why": NOT_RECORDED}
    return {"recorded": True, **_setup_value(dict(block), None)}


EARLIER_STARTS_MAX = 8
NUMERICAL_SETTINGS_MAX_BYTES = 16_384
SETTING_COMPARED = ("value", "not_read", "cut_from_length")
_START_KEYS = ("read_at_utc", "starts", "settings", "not_read")


def _comparable(block: Mapping[str, Any]) -> Any:
    settings = block.get("settings")
    settings = settings if isinstance(settings, Mapping) else {}
    return ({str(name): {k: entry[k] for k in SETTING_COMPARED if k in entry}
             for name, entry in settings.items() if isinstance(entry, Mapping)}, block.get("not_read"))


def _block_bytes(block: Any) -> int:
    return len(json.dumps(block, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8", "replace"))


def _settings_bytes(block: Any) -> int:
    """The size of a numerical settings block as its limit counts it: without the start identity, so
    the same settings fit with it and without it."""
    if _origin_of(block):
        block = {k: v for k, v in block.items() if k not in ("origin", "origin_start")}
    return _block_bytes(block)


def merge_numerical_settings(earlier: Mapping[str, Any], document: Mapping[str, Any]) -> dict[str, Any]:
    """`document`, the manifest of a start of the run whose manifest was `earlier`, with the earlier
    starts' numerical settings kept as docs/adr/sdk-manifest/numerical-settings-across-restarts.md says.
    Never raises: what cannot be merged is left as `document` has it."""
    document = dict(document)
    new = document.get(NUMERICAL_SETTINGS_KEY)
    if not isinstance(new, Mapping):
        return document
    try:
        before = earlier.get(NUMERICAL_SETTINGS_KEY)
        if not isinstance(before, Mapping):
            document[NUMERICAL_SETTINGS_KEY] = {**new, "earlier_starts_not_recorded": True}
            return document
        kept = [dict(e) for e in before.get("earlier_starts") or () if isinstance(e, Mapping)]
        left_out = before.get("earlier_starts_left_out")
        left_out = left_out if isinstance(left_out, int) and not isinstance(left_out, bool) and left_out > 0 else 0
        merged = dict(new)
        if _comparable(before) == _comparable(new):
            starts = before.get("starts")
            merged["starts"] = (starts if isinstance(starts, int) and not isinstance(starts, bool) else 1) + 1
            if "read_at_utc" in before:
                merged["read_at_utc"] = before["read_at_utc"]
        else:
            kept.append({k: before[k] for k in _START_KEYS if k in before})
        if before.get("earlier_starts_not_recorded"):
            merged["earlier_starts_not_recorded"] = True
        while kept:
            merged.pop("earlier_starts", None)
            merged.pop("earlier_starts_left_out", None)
            merged["earlier_starts"] = kept
            if left_out:
                merged["earlier_starts_left_out"] = left_out
            if len(kept) <= EARLIER_STARTS_MAX and _settings_bytes(merged) <= NUMERICAL_SETTINGS_MAX_BYTES:
                break
            del kept[1 if len(kept) > 1 else 0]
            left_out += 1
        if not kept:
            merged.pop("earlier_starts", None)
            if left_out:
                merged["earlier_starts_left_out"] = left_out
        document[NUMERICAL_SETTINGS_KEY] = merged
    except Exception:  # noqa: BLE001  nothing here may stop a run: the latest start's settings stand
        pass
    return document


_ORIGIN = re.compile("[0-9a-f]{32}")


def _origin_of(block: Any) -> dict[str, Any]:
    """The start identity on a numerical settings block, or nothing when the pair is not well formed:
    `origin`, 32 lowercase hexadecimal characters, and `origin_start`, an integer of at least 1."""
    if not isinstance(block, Mapping):
        return {}
    token, number = block.get("origin"), block.get("origin_start")
    if type(token) is str and _ORIGIN.fullmatch(token) and type(number) is int and number >= 1:
        return {"origin": token, "origin_start": number}
    return {}


def _mark_start(earlier: Any, document: dict[str, Any]) -> None:
    """Put the identity of the start that `document` records on its numerical settings block, so a
    server can tell which starts of this folder it has already counted. `origin` is a random token
    the folder makes at its first recorded start (`secrets.token_hex(16)`, never derived from the
    host, the path, the process, the time or the run ID) and keeps from then on. `origin_start` is 1
    at that start and one more at each later start the folder records, so the number is never
    below the starts the block shows. `earlier` is the manifest the folder holds. The token is made
    only when that holds no numerical settings of this run: no manifest, one that cannot be read,
    one of another run, or one without the block. Settings of this run without a well-formed pair
    (a folder written before the pair existed, or a damaged pair) get none, at this start or any
    later one, and what is left of a pair is taken out: a token would be younger than the starts
    beside it. A document without the block gets nothing. Never raises: a start that cannot be
    marked is written without the pair."""
    try:
        block = document.get(NUMERICAL_SETTINGS_KEY)
        if not isinstance(block, dict):
            return
        pair = None
        if isinstance(earlier, Mapping) and earlier.get("run_id") == document.get("run_id"):
            held = earlier.get(NUMERICAL_SETTINGS_KEY)
            if isinstance(held, Mapping):
                before = _origin_of(held)
                pair = {"origin": before["origin"], "origin_start": before["origin_start"] + 1} if before else {}
        if pair is None:
            pair = {"origin": secrets.token_hex(16), "origin_start": 1}
        document[NUMERICAL_SETTINGS_KEY] = {
            **{k: v for k, v in block.items() if k not in ("origin", "origin_start")}, **pair}
    except Exception:  # noqa: BLE001  nothing here may stop a run
        pass


_SETUP_FIELDS = ("readers", "capture", "numerical_settings", "hardware", "earlier_attempts", "sdk_version",
                 "torch_version", "python_version", "run_id_source", "versions", "git", "distributed")


def _setup_value(value: Any, counts: dict[str, int] | None) -> Any:
    """Setup uses schema keys and typed observations. Redact labels as text, even in history."""
    if isinstance(value, str):
        return _metadata_text(value, counts)
    if isinstance(value, (list, tuple)):
        return [_setup_value(item, counts) for item in value]
    if _is_mapping(value):
        result = {k: _setup_value(v, counts) for k, v in value.items()}
        if isinstance(value.get("value"), str) and result["value"] != value["value"]:
            result.pop("cut_from_length", None)
        return result
    return value


def _bounded_entries(entries: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key, entry in entries.items():
        if isinstance(entry, dict):
            entry = dict(entry)
            for name, value in tuple(entry.items()):
                if isinstance(value, str):
                    entry[name] = _setup_prefix(value, 192)
                    if name == "value" and value != entry[name]:
                        entry.setdefault("cut_from_length", len(value))
            if key == "memory_per_device_bytes" and isinstance(entry.get("value"), list):
                devices = entry["value"]
                if len(devices) > HARDWARE_DEVICES_MAX:
                    entry["devices_left_out"] = len(devices) - HARDWARE_DEVICES_MAX
                    entry["value"] = devices[:HARDWARE_DEVICES_MAX]
        elif isinstance(entry, str):
            entry = _setup_prefix(entry, 192)
        result[key] = entry
    return result


def _bounded_start(block: dict[str, Any]) -> dict[str, Any]:
    result = dict(block)
    if isinstance(result.get("not_read"), str):
        result["not_read"] = _setup_prefix(result["not_read"], 192)
    if isinstance(result.get("settings"), dict):
        result["settings"] = _bounded_entries(result["settings"])
    return result


_ATTEMPT_BYTES = 6_144
_VERSION_FIELDS = ("sdk_version", "torch_version", "python_version")
_ATTEMPT_FIELDS = ("attempt", "created_at", *_VERSION_FIELDS, "world_size", "pinned_flush")


def _valid_world_size(value: Any) -> bool:
    return type(value) is int and 0 < value <= MAX_EXPECTED_RANKS


def _bounded_attempt(entry: dict[str, Any]) -> dict[str, Any]:
    result = dict(entry)
    if not _valid_world_size(result.get("world_size")):
        result.pop("world_size", None)
    for field in _ATTEMPT_FIELDS:
        if isinstance(result.get(field), str):
            result[field] = _setup_prefix(result[field], 192)
    if isinstance(result.get("hardware"), dict):
        result["hardware"] = _bounded_entries(result["hardware"])
    return result


def _compact_endpoint(entry: dict[str, Any]) -> dict[str, Any]:
    # If even the two endpoints together overflow, give each half the array.
    # Keep version drift and actual observations ahead of source annotations.
    result = {k: entry[k] for k in _ATTEMPT_FIELDS if k in entry and _block_bytes(entry[k]) <= 192}
    hardware = entry.get("hardware")
    if isinstance(hardware, dict):
        kept = result["hardware"] = {}
        for key in ("accelerator", "runtime_version", "device_type", "device_count", "platform", "machine",
                    "cpu_count", "memory_per_device_bytes"):
            if key not in hardware:
                continue
            fact = hardware[key]
            if isinstance(fact, dict):
                fact = {k: v for k, v in fact.items() if k not in ("source", "note")}
            kept[key] = fact
            if _block_bytes(result) > (_ATTEMPT_BYTES - 3) // 2:
                del kept[key]
    return result


def _trim_history(block: dict[str, Any], key: str, limit: int) -> int:
    if not isinstance(block.get(key), list):
        return 0
    items = block[key] = list(block[key])
    omitted = key + "_left_out"
    if len(items) > EARLIER_STARTS_MAX:
        block[omitted] = block.get(omitted, 0) + len(items) - EARLIER_STARTS_MAX
        del items[1:1 - EARLIER_STARTS_MAX]
    shortened = 0
    if key == "earlier_attempts":
        for i, entry in enumerate(items):
            if isinstance(entry, dict):
                items[i] = _bounded_attempt(entry)
                shortened += items[i] != entry
    while (_settings_bytes(block) if key == "earlier_starts" else _block_bytes(items)) > limit:
        if len(items) < 3:
            if key == "earlier_attempts":
                block[key] = [_compact_endpoint(entry) for entry in items if isinstance(entry, dict)]
                shortened += 1
            break
        del items[1]
        block[omitted] = block.get(omitted, 0) + 1
    return shortened


def _count_unsampled(ledger: dict[str, Any]) -> None:
    if "sample_paths" in ledger or "additional_paths_omitted" in ledger:
        missing = sum(ledger["counts"].values()) - len(ledger.get("sample_paths", ()))
        ledger["additional_paths_omitted"] = min(2**64 - 1, max(0, missing))


def _bounded_reader_names(families: dict[str, Any]) -> tuple[dict[str, list[str]], int]:
    readers: dict[str, list[str]] = {}
    omitted = 0
    for family, names in families.items():
        if not isinstance(names, list):
            continue
        kept = [name for name in names[:16] if isinstance(name, str) and _block_bytes(name) <= 64]
        if kept or not names:
            readers[family] = kept
        omitted += len(names) - len(kept)
    return readers, omitted


def _bound_setup(document: dict[str, Any]) -> dict[str, Any]:
    """Check setup again after attaching readers and after combining earlier starts."""
    omitted = 0
    ledger = document.get("omissions_and_redactions", {"counts": {}})
    if isinstance(document.get("capture"), dict):
        capture = dict(document["capture"])
        for key, value in list(capture.items()):
            if (isinstance(value, int) and int.bit_length(value) > 64
                    or not isinstance(value, (bool, int, str, list, dict, type(None)))):
                del capture[key]
                omitted += 1
        layers = capture.get("layers")
        if isinstance(layers, list):
            capture["layers"] = [_label(name, ledger["counts"], 128) for name in layers[:64]
                                 if isinstance(name, str)]
            omitted += len(layers) - len(capture["layers"])
        capture = document["capture"] = _setup_value(capture, ledger["counts"])
        if isinstance(capture.get("reader_matches"), dict):
            capture["reader_matches"], dropped = _bounded_reader_names(capture["reader_matches"])
            omitted += dropped
        if isinstance(capture.get("layers"), list):
            while capture["layers"] and _block_bytes(capture) > 768:
                capture["layers"].pop()
                omitted += 1
    for key in ("sdk_version", "torch_version", "python_version", "created_at", "run_id_source"):
        if isinstance(document.get(key), str) and _block_bytes(document[key]) > 192:
            document[key] = _setup_prefix(document[key], 192)
            omitted += 1
    for key, limit in (("git", 1024), ("versions", 2048), ("distributed", 1024), ("capture", 768)):
        if key in document and _block_bytes(document[key]) > limit:
            block = dict(document[key]) if isinstance(document[key], dict) else {}
            while _block_bytes(block) > limit:
                del block[max(block, key=lambda k: _block_bytes(block[k]))]
            document[key] = block
            omitted += 1
    if isinstance(document.get("readers"), dict):
        names_by_family = _setup_value(document["readers"], ledger["counts"])
        readers, dropped = _bounded_reader_names(names_by_family)
        omitted += dropped
        # A long list in one family must not displace a later family or an explicit opt-out.
        while _block_bytes(readers) > 768:
            family = max(readers, key=lambda k: (len(readers[k]), _block_bytes(readers[k])))
            if len(readers[family]) > 1:
                readers[family].pop()
            else:
                del readers[family]
            omitted += 1
        document["readers"] = readers
    if isinstance(document.get(HARDWARE_KEY), dict):
        hardware = _bounded_entries(document[HARDWARE_KEY])
        if _block_bytes(hardware) > 3072:
            for entry in hardware.values():
                if isinstance(entry, dict):
                    entry.pop("source", None)
            omitted += 1
        if _block_bytes(hardware) > 3072:
            hardware = {"read_at": "init", "not_read": "hardware exceeded the manifest size limit"}
        document[HARDWARE_KEY] = hardware
    if isinstance(document.get(NUMERICAL_SETTINGS_KEY), dict):
        block = _bounded_start(document[NUMERICAL_SETTINGS_KEY])
        if isinstance(block.get("earlier_starts"), list):
            block["earlier_starts"] = [_bounded_start(s) for s in block["earlier_starts"] if isinstance(s, dict)]
        _trim_history(block, "earlier_starts", NUMERICAL_SETTINGS_MAX_BYTES)
        if _settings_bytes(block) > NUMERICAL_SETTINGS_MAX_BYTES:
            # The earlier groups go with the settings. They stay counted as left out.
            dropped, left_out = block.get("earlier_starts"), block.get("earlier_starts_left_out")
            left_out = (left_out if type(left_out) is int and left_out > 0 else 0) + (
                len(dropped) if isinstance(dropped, list) else 0)
            block = {"read_at": "init", "not_read": "settings exceeded the manifest size limit",
                     **({"earlier_starts_left_out": left_out} if left_out else {}), **_origin_of(block)}
            omitted += 1
        document[NUMERICAL_SETTINGS_KEY] = block
    omitted += _trim_history(document, "earlier_attempts", _ATTEMPT_BYTES)
    # An unknown extension belongs to the final size check, not the core budget.
    core = {k: document[k] for k in (
        "schema_version", "project", "name", "run_id", "run_id_source", "group", "tags", "tags_omitted",
        "created_at", "world_size", "sdk_version", "torch_version", "python_version", "pinned_flush",
        "role", "capture", "readers") if k in document}
    # Labels can fill the core even when every individual field fits. Keep the resolved
    # setup and drop tail tags, including the omission counter itself in the byte check.
    tags = core.get("tags")
    if (("capture" in core or "readers" in core) and isinstance(tags, list)
            and _block_bytes(core) > 4500 and _block_bytes(tags) <= 1024):
        while tags and _block_bytes(core) > 4500:
            tags.pop()
            core["tags_omitted"] = document["tags_omitted"] = document.get("tags_omitted", 0) + 1
            ledger["counts"]["tags_omitted"] = document["tags_omitted"]
    for key in ("capture", "readers"):
        if key in core and _block_bytes(core) > 4500:
            del document[key], core[key]
            omitted += 1
    if omitted:
        counts = ledger["counts"]
        counts["setup_fields_omitted"] = counts.get("setup_fields_omitted", 0) + omitted
    if ledger["counts"]:
        _count_unsampled(ledger)
        document["omissions_and_redactions"] = ledger
    return document


def build_manifest(
    *,
    run_id: str | None,
    run_id_source: str,
    project: str,
    name: str | None,
    group: str | None = None,
    tags: Any = None,
    config: Mapping[str, Any] | None = None,
    world_size: int | None = None,
    created_at: str | None = None,
    pinned_flush: bool | None = None,
    role: str | None = None,
    hardware: Mapping[str, Any] | None = None,
    counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """The run manifest. `pinned_flush` records the switch after applying the device default.
    The flush may still have fallen back to the blocking copy (no CUDA, a failed copy), which
    the session says once. Left out (None), as by a caller that is not `init`, the manifest has no
    `pinned_flush` key, so it never claims the switch was off (`PINNED_FLUSH_KEY`).

    `role` (`init(role=...)`, `"trainer"` by default) and `hardware` (`hardware_block`, read at `init`) are
    left out the same way when None, so a manifest that has neither was not written by an `init` that recorded
    them, and `role_of` and `hardware_of` read it as not recorded."""
    if counts is None:
        counts = {}
    project = _project_label(project, counts)
    name = _label(name, counts, 256) if name is not None else None
    paths: list[str] = []
    config = clean_config(config, counts=counts, paths=paths)
    tags = clean_tags(tags, counts=counts)
    group = _label(group, counts, 256) if group is not None else None
    role = _metadata_text(role, counts) if role is not None else None
    sdk_version, torch_version = _versions()
    created_at = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    document = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "project": project,
        "name": name,
        "run_id": run_id,
        "group": group,
        "tags": list(tags or ()),
        "created_at": created_at,
        "world_size": world_size,
        "python_version": ".".join(map(str, sys.version_info[:3])),
        "sdk_version": _setup_value(sdk_version, counts),
        "torch_version": _setup_value(torch_version, counts),
        "run_id_source": _setup_value(run_id_source, counts),
        "config": dict(config or {}),
        NUMERICAL_SETTINGS_KEY: {**numerical_settings_block(counts=counts), "read_at_utc": created_at, "starts": 1},
    }
    if hardware is not None:
        document[HARDWARE_KEY] = _setup_value(dict(hardware), counts)
    if counts:
        ledger: dict[str, Any] = {"counts": counts}
        if paths:
            ledger.update(sample_paths=paths, additional_paths_omitted=sum(counts.values()) - len(paths))
        document["omissions_and_redactions"] = ledger
    if counts.get("tags_omitted"):
        document["tags_omitted"] = counts["tags_omitted"]
    if pinned_flush is not None:
        document[PINNED_FLUSH_KEY] = bool(pinned_flush)
    if role is not None:
        document[ROLE_KEY] = role
    try:
        text = json.dumps(document, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001  nothing here may stop a run (a config integer past Python's digit limit)
        return _bound_setup(document)
    kept = re.sub("[\ud800-\udfff]", "-", text)
    return _bound_setup(document if kept == text else json.loads(kept))


def pinned_flush_of(manifest: Mapping[str, Any] | None) -> bool | None:
    """The `pinned_flush` switch a run manifest records, or None for a manifest that does not record
    it (one written before lane AR-6, or not by `init`): never read as off."""
    found = manifest.get(PINNED_FLUSH_KEY) if isinstance(manifest, Mapping) else None
    return found if isinstance(found, bool) else None


ROLE_KEY = "role"
DEFAULT_ROLE = "trainer"
ROLE_MAX_LENGTH = 64
ROLE_NOT_RECORDED = "the run manifest was written before TensorQuill recorded the run's role"
HARDWARE_KEY = "hardware"
HARDWARE_NOT_RECORDED = "the run manifest was written before TensorQuill recorded the run's hardware"
HARDWARE_DEVICES_MAX = 64


def role_problem(role: str) -> str | None:
    """Why `role` cannot be a run's role, or None. A short label (v0.2 scopes cross-rank checks by it: `"actor"`,
    `"critic"`, `"rollout"`): 1 to `ROLE_MAX_LENGTH` characters, none of them a control character or a lone
    surrogate, and not only white space."""
    if not role.strip():
        return "it is empty"
    if len(role) > ROLE_MAX_LENGTH:
        return f"it has {len(role)} characters, more than {ROLE_MAX_LENGTH}"
    if any(unicodedata.category(c) in ("Cc", "Cs") for c in role):
        return "it holds a control character or a lone surrogate"
    return None


def resolve_role(argument: Any) -> str:
    """`init(role=...)` checked: None is `DEFAULT_ROLE`; a string that `role_problem` passes is itself. Anything
    else raises `ValueError` at `init`, before anything is made, as a bad `project` or `group` does. The role
    is read from the argument only: no environment variable sets it."""
    if argument is None:
        return DEFAULT_ROLE
    if not isinstance(argument, str):
        raise ValueError(f"role must be a string, not {type(argument).__name__}")
    argument = str.__str__(argument)
    problem = role_problem(argument)
    if problem:
        if sanitize_text(argument) != argument:
            raise ValueError("a private role label cannot be used")
        raise ValueError(f"role {argument!r} cannot be used: {problem}")
    return argument


def role_of(manifest: Mapping[str, Any] | None) -> str | None:
    """The role a run manifest records, or None for a manifest that records none (one written before the role was
    recorded, or not by `init`), or no manifest: never read as `"trainer"`."""
    found = manifest.get(ROLE_KEY) if isinstance(manifest, Mapping) else None
    return found if isinstance(found, str) and found else None


def hardware_of(manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    """What a run manifest says of the run's hardware, as `numerical_settings` says of its settings: the block with
    `recorded: True`, or `{"recorded": False, "why": ...}` for a run without a manifest or one written before the
    hardware was recorded. A run whose hardware was not recorded is never read as having no accelerator."""
    if not isinstance(manifest, Mapping):
        return {"recorded": False, "why": "the run has no manifest"}
    block = manifest.get(HARDWARE_KEY)
    if not isinstance(block, Mapping):
        return {"recorded": False, "why": HARDWARE_NOT_RECORDED}
    return {"recorded": True, **_setup_value(dict(block), None)}


def _read_entry(read: Any, source: str) -> dict[str, Any]:
    """`read()` as a hardware entry: `{"value": ..., "source": source}`, a list of whole numbers kept as it is and
    anything else as `_setting_value` keeps it, or `{"not_read": why}` when it raises (a warning under `-W error`
    included). Never raises."""
    try:
        value = read()
    except Exception as error:  # noqa: BLE001
        return {"not_read": f"reading it raised {type(error).__name__}: {error}"}
    if isinstance(value, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        entry: dict[str, Any] = {"value": value}
    else:
        entry = _setting_value(value, bound=False)
    entry["source"] = source
    return entry


def _device_reads(torch: Any, device: Any) -> dict[str, Any]:
    """The accelerator, the device count, each device's memory and the runtime's version, read for the device type the
    model is on only. CUDA's are read only when CUDA is already initialised in this process: at PyTorch v2.6.0 and
    v2.15.0 `torch.cuda.is_available()` calls `cudaGetDeviceCount` (which runs `cuInit`), `device_count()` falls
    back to it when NVML cannot answer, and `get_device_properties()` runs `_lazy_init()`, so asking any of them
    in a process that had not touched CUDA would initialise it there, and a fork after `init` would then find CUDA
    unusable. Once it is initialised, `device_count()` is cached and `get_device_properties(i)` reads properties
    kept on the host: neither waits on a GPU. MPS's are read only for a model on MPS: `torch.backends.mps.get_name()`
    where this PyTorch has it (v2.15.0 does, v2.6.0 does not), `torch.mps.recommended_max_memory()` (the working
    set Metal recommends, not the machine's whole memory) and macOS's version (`platform.mac_ver()`, a file read).
    No subprocess is started (Accelerate's `env` command runs `sysctl` for the chip's name)."""
    kind = getattr(device, "type", None) or str(device)
    reads: dict[str, Any] = {}
    names = ("accelerator", "device_count", "memory_per_device_bytes", "runtime_version")
    if kind == "cuda":
        cuda = torch.cuda
        if not cuda.is_initialized():
            why = ("CUDA is not initialised in this process, and reading its devices would initialise it "
                   "(a fork after init would then find CUDA unusable)")
            return {name: {"not_read": why} for name in names}
        index = getattr(device, "index", None)
        index = cuda.current_device() if index is None else index
        count = cuda.device_count()
        shown = range(min(count, HARDWARE_DEVICES_MAX))
        reads["accelerator"] = _read_entry(lambda: cuda.get_device_properties(index).name,
                                           f"torch.cuda.get_device_properties({index}).name")
        reads["device_count"] = {"value": count, "source": "torch.cuda.device_count()"}
        memory = _read_entry(lambda: [int(cuda.get_device_properties(i).total_memory) for i in shown],
                             "torch.cuda.get_device_properties(i).total_memory")
        if count > HARDWARE_DEVICES_MAX and "value" in memory:
            memory["devices_left_out"] = count - HARDWARE_DEVICES_MAX
        reads["memory_per_device_bytes"] = memory
        hip = getattr(torch.version, "hip", None)
        reads["runtime_version"] = (_read_entry(lambda: f"HIP {hip}", "torch.version.hip") if hip else
                                    _read_entry(lambda: f"CUDA {torch.version.cuda}", "torch.version.cuda"))
        if "value" in reads["runtime_version"]:
            reads["runtime_version"]["note"] = "the version this PyTorch was built with, not the driver's"
        return reads
    if kind == "mps":
        get_name = getattr(torch.backends.mps, "get_name", None)
        version = getattr(torch, "__version__", None)
        reads["accelerator"] = (_read_entry(get_name, "torch.backends.mps.get_name()") if callable(get_name) else
                                {"not_read": f"this PyTorch ({version}) has no torch.backends.mps.get_name"})
        reads["device_count"] = _read_entry(torch.mps.device_count, "torch.mps.device_count()")
        reads["memory_per_device_bytes"] = _read_entry(lambda: [int(torch.mps.recommended_max_memory())],
                                                       "torch.mps.recommended_max_memory()")
        reads["runtime_version"] = _read_entry(lambda: f"macOS {platform.mac_ver()[0]}", "platform.mac_ver()")
        return reads
    why = (f"the model is on {kind}, and accelerators are read only for the device the model is on" if kind == "cpu"
           else f"TensorQuill reads no facts of a {kind} device")
    return {name: {"not_read": why} for name in names}


def hardware_block(device: Any, *, counts: dict[str, int] | None = None) -> dict[str, Any]:
    """The manifest's `hardware`, read once at `init` on the host: the device type the model is on (`device`, the
    session's buffers' device), the accelerator's name, the device count, each device's total memory and the
    runtime's version (`_device_reads`), and the CPU count (`os.cpu_count()`), the operating system and its release
    (`platform.system()`, `platform.release()`) and the machine (`platform.machine()`). Each entry is
    `{"value": ..., "source": ...}` or `{"not_read": why}`, as the numerical settings are.

    Safe before a fork and under `torch.compile`: no thread, no subprocess (on POSIX `platform` reads
    `os.uname()` and keeps it), no CUDA initialised and nothing that waits on a device (`_device_reads`); `init`
    runs eagerly (`torch.compiler.disable`), so nothing here is traced. The warning filters are left alone. Never
    raises: `{"read_at": "init", "not_read": why}` when reading fails as a whole."""
    try:
        torch = sys.modules.get("torch")
        kind = getattr(device, "type", None) or (str(device) if device is not None else None)
        block: dict[str, Any] = {"read_at": "init"}
        block["device_type"] = ({"value": kind} if kind else {"not_read": "the model's device was not given"})
        if torch is None or not kind:
            why = "torch is not imported" if torch is None else "the model's device was not given"
            block.update({name: {"not_read": why}
                          for name in ("accelerator", "device_count", "memory_per_device_bytes", "runtime_version")})
        else:
            try:
                block.update(_device_reads(torch, device))
            except Exception as error:  # noqa: BLE001
                why = f"reading them raised {type(error).__name__}: {error}"
                block.update({name: {"not_read": why}
                              for name in ("accelerator", "device_count", "memory_per_device_bytes", "runtime_version")})
        block["cpu_count"] = _read_entry(os.cpu_count, "os.cpu_count()")
        block["platform"] = _read_entry(lambda: f"{platform.system()} {platform.release()}".strip(),
                                        "platform.system(), platform.release()")
        block["machine"] = _read_entry(platform.machine, "platform.machine()")
        return _bounded_entries(_setup_value(block, counts))
    except Exception as error:  # noqa: BLE001
        reason = _metadata_text(f"reading it raised {type(error).__name__}: {error}", counts)
        return {"read_at": "init", "not_read": _setup_prefix(reason, _ERROR_TEXT_MAX)}


def _safe_manifest(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    """Also protect files and direct mappings written before metadata was filtered."""
    try:
        document = dict(manifest)
    except Exception:  # noqa: BLE001  a supplied mapping can fail even before any field is read
        return None
    counts = {}
    for key in ("name", "project", "role", "group", "tags", "config", *_SETUP_FIELDS):
        if key not in document:
            continue
        value = document[key]
        # A readable older document can be deeper than a newly captured config.
        try:
            if key in _SETUP_FIELDS:
                document[key] = _setup_value(value, counts)
            elif key == "tags" and issubclass(type(value), list):
                document[key] = [_metadata_text(tag, counts) if issubclass(type(tag), str)
                                 else _plain(tag, depth=3, counts=counts, limit=DEPTH_LIMIT) for tag in value]
            elif key == "project" and issubclass(type(value), str):
                document[key] = _project_label(value, counts)
            elif key != "config" and issubclass(type(value), str):
                document[key] = _metadata_text(value, counts)
            else:
                document[key] = _plain(value, depth=2, counts=counts, limit=DEPTH_LIMIT)
        except Exception:  # noqa: BLE001  a caller-supplied field may not be readable
            del document[key]
    if "setup_provenance" in document:
        from . import setup_provenance

        document["setup_provenance"] = setup_provenance.clean(document["setup_provenance"])
    earlier = document.get("omissions_and_redactions")
    if type(earlier) is dict and type(earlier.get("counts")) is dict:
        for reason in _LEDGER_REASONS:
            total = earlier["counts"].get(reason)
            if type(total) is int and 0 <= total < 2**64:
                counts[reason] = min(2**64 - 1, total + counts.get(reason, 0))
    if counts:
        # New findings and restored counts must serialize in the same order on replay.
        counts = {key: counts[key] for key in _LEDGER_REASONS if key in counts}
        ledger: dict[str, Any] = {"counts": counts}
        if type(earlier) is dict:
            samples = earlier.get("sample_paths")
            if type(samples) is list:
                ledger["sample_paths"] = [s for s in samples[:32] if type(s) is str and len(s) <= 94
                                          and _LEDGER_PATH.fullmatch(s)]
            additional = earlier.get("additional_paths_omitted")
            if type(additional) is int and 0 <= additional < 2**64:
                ledger["additional_paths_omitted"] = additional
            _count_unsampled(ledger)
        document["omissions_and_redactions"] = ledger
    else:
        document.pop("omissions_and_redactions", None)
    return document


def _fit_manifest(document: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Last line of defense for future fields and unbounded legacy documents."""
    if "setup_provenance" in document:
        from . import setup_provenance

        block = document.pop("setup_provenance")
        base, warning = _fit_manifest(document)
        if base is not None:
            base["setup_provenance"] = block
            if _block_bytes(base) > MANIFEST_SEND_BYTES:
                warning = warning or "TensorQuill omitted setup provenance to fit the run manifest."
            setup_provenance.fit(base)
            if _block_bytes(base) > MANIFEST_SEND_BYTES:
                del base["setup_provenance"]
        return base, warning
    _bound_setup(document)
    try:
        full = _block_bytes(document)
    except ValueError:
        # An integer beyond the interpreter's digit limit cannot go in JSON.
        without = {**document, "config": {}, "config_left_out": True}
        if _block_bytes(without) <= MANIFEST_SEND_BYTES:
            return without, "the run config cannot be encoded as JSON, so the manifest has no config"
        return None, "the run manifest cannot be encoded or sent"
    if full <= MANIFEST_SEND_BYTES:
        return document, None

    ledger = document.get("omissions_and_redactions", {})
    samples = ledger.pop("sample_paths", [])
    if samples:
        _count_unsampled(ledger)
        if _block_bytes(document) <= MANIFEST_SEND_BYTES:
            return document, "the run manifest left out sample paths to fit the stream"

    config = document.get("config")
    # Keep the legacy fallback for unbounded configs. Only fingerprint complete,
    # clean content that was small enough to inspect in full.
    counts = ledger.get("counts", {})
    incomplete = counts.get("keys_omitted") or any(k.startswith("redacted_") and v for k, v in counts.items())
    if config and _block_bytes(config) <= _CONFIG_BYTES and not incomplete:
        text = json.dumps(config, ensure_ascii=False)
        if "_tq_" not in text and "<redacted:" not in text and "<cut:" not in text:
            document["config_sha256"] = _fingerprint(config)
    document.update(config={}, config_left_out=True)
    for key in ("earlier_attempts", "earlier_starts"):
        owner = document if key == "earlier_attempts" else document.get(NUMERICAL_SETTINGS_KEY)
        if not isinstance(owner, dict) or not isinstance(owner.get(key), list):
            continue
        if owner is not document:
            owner = document[NUMERICAL_SETTINGS_KEY] = dict(owner)
        items = owner[key] = list(owner[key])
        while len(items) > 2 and _block_bytes(document) > MANIFEST_SEND_BYTES:
            del items[1]
            owner[key + "_left_out"] = owner.get(key + "_left_out", 0) + 1
    tags = document.get("tags")
    if isinstance(tags, list) and _block_bytes(tags) <= 1024:
        while tags and _block_bytes(document) > MANIFEST_SEND_BYTES:
            tags.pop()
            document["tags_omitted"] = document.get("tags_omitted", 0) + 1
            ledger = document.setdefault("omissions_and_redactions", {"counts": {}})
            ledger["counts"]["tags_omitted"] = document["tags_omitted"]
            _count_unsampled(ledger)
    size = _block_bytes(document)
    if size <= MANIFEST_SEND_BYTES:
        return document, (f"the run manifest is {full:,} bytes with its config, more than the {MANIFEST_SEND_BYTES:,} a "
                          "stream carries, so the server's copy has the project and the name and no config")
    return None, (f"the run manifest is {size:,} bytes even without its config, more than the "
                  f"{MANIFEST_SEND_BYTES:,} a stream carries, so it is not sent and the server's store has no manifest "
                  "for this run")


def manifest_to_send(manifest: Mapping[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
    """The sanitized, bounded copy carried on the stream, with any last-resort omission warning."""
    if manifest is None:
        return None, None
    whole = _safe_manifest(manifest)
    if whole is None:
        return None, "TensorQuill could not read the run manifest and did not send it."
    if not whole:
        return None, None
    return _fit_manifest(whole)


def _safe_run_id_component(run_id: str) -> str:
    """Validate that `run_id` is a single path component that cannot escape a directory."""
    if not isinstance(run_id, str) or not run_id or "/" in run_id or "\\" in run_id or "\x00" in run_id or os.path.basename(run_id) != run_id or run_id in (".", ".."):
        raise ValueError(f"invalid run_id for local path: {run_id!r}")
    return run_id


def local_manifest_path(records_file: str | Path, run_id: str) -> Path:
    """`<run_id>.run.json` in the folder of a rank's `.jsonl` file, whatever that file is named."""
    return Path(records_file).parent / f"{_safe_run_id_component(run_id)}{MANIFEST_SUFFIX}"


def read_manifest(path: str | Path) -> dict[str, Any] | None:
    """The manifest at `path`, or None when there is no file or it is not a JSON object."""
    return _read_manifest(path, None)


def _read_manifest(path, receipt):
    try:
        path = Path(path)
        text = path.read_text(encoding="utf-8") if receipt is None else receipt.read_text(path)
        found = _json_loads(text)
    except (OSError, ValueError):
        return None
    return _safe_manifest(found) if isinstance(found, dict) else None


def _creation_time(value: Any) -> datetime | None:
    if isinstance(value, str):
        try:
            when = datetime.fromisoformat(value)
            if when.tzinfo is not None:
                return when
        except ValueError:
            pass
    return None


def _attempt_facts(document: dict[str, Any]) -> dict[str, Any]:
    """Only carry facts of the expected type from an older, possibly malformed file."""
    facts = {key: document[key] for key in _VERSION_FIELDS if isinstance(document.get(key), str)}
    if _valid_world_size(document.get("world_size")):
        facts["world_size"] = document["world_size"]
    if type(switch := document.get("pinned_flush")) is bool:
        facts["pinned_flush"] = switch
    if isinstance(document.get("hardware"), dict):
        facts["hardware"] = document["hardware"]
    return facts


def _restart(earlier: dict[str, Any], document: dict[str, Any]) -> dict[str, Any]:
    """Keep the earliest creation time and consecutive changes of host or transfer settings."""
    previous = _creation_time(earlier.get("created_at"))
    current = _creation_time(document.get("created_at"))
    if previous and (not current or previous <= current):
        document["created_at"] = earlier["created_at"]
    before = _attempt_facts(earlier)
    history = earlier.get("earlier_attempts")
    kept = [item for item in history if isinstance(item, dict)] if isinstance(history, list) else []
    if before and before != _attempt_facts(document):
        kept.append(before)
    if kept:
        document["earlier_attempts"] = kept
        omitted = earlier.get("earlier_attempts_left_out")
        if type(omitted) is int and omitted > 0:
            document["earlier_attempts_left_out"] = omitted
    return merge_numerical_settings(earlier, document)


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> bool:
    """Write the manifest by a temporary file and a rename. A run that starts again under the
    same run ID keeps the first start's `created_at`. Never raises: a manifest that cannot be
    written is warned about and the run goes on without one. A scratch file that the failed
    write or rename left (`.<name>.<pid>.tmp`) is removed (lane Z6, L23), and a removal that
    fails is let be; the manifest already there is left as it was."""
    return _write_manifest(path, manifest, stacklevel=5) is not None


def _write_manifest(path: str | Path, manifest: Mapping[str, Any], stacklevel: int = 4) -> dict[str, Any] | None:
    """What `write_manifest` does, giving the document as the file now holds it, with the folder's
    start identity and its earlier starts, or None when nothing was written. The document is read
    from the very text that is written, as `read_manifest` would give it, and before the rename,
    so the file is not read a second time and a text that cannot be read back replaces nothing."""
    path = Path(path)
    scratch: Path | None = None
    try:
        earlier = read_manifest(path)
        document = _safe_manifest(manifest)
        if document is None:
            _say("TensorQuill could not write the run manifest because it could not be read.", stacklevel=stacklevel)
            return None
        _mark_start(earlier, document)
        if "setup_provenance" in document or earlier and "setup_provenance" in earlier:
            from . import setup_provenance

            setup_provenance.restart(earlier, document)
        if earlier and earlier.get("run_id") == document.get("run_id"):
            document = _restart(_bound_setup(earlier), document)
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch = process_scratch_path(path)
        earlier_count = len(document.get("setup_provenance", {}).get("earlier", ()))
        document, _ = _fit_manifest(document)
        if document and earlier_count:
            dropped = earlier_count - len(document.get("setup_provenance", {}).get("earlier", ()))
            if dropped:
                _say(f"TensorQuill omitted {dropped} earlier setup snapshots to fit the run manifest.")
        if document is None:
            _say("TensorQuill could not fit the run manifest and left it out.", stacklevel=stacklevel)
            return None
        text = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
        written = _safe_manifest(_json_loads(text))
        if written is None:
            raise ValueError("the manifest text does not read back")
        scratch.write_text(text, encoding="utf-8")
        keep_private(scratch)
        os.replace(scratch, path)
        return written
    except Exception:  # noqa: BLE001  nothing here may stop a run
        if scratch is not None:
            try:
                scratch.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001  a scratch file that stays is untidy, never a failure
                pass
        _say(
            "tensorquill could not write the run manifest; the run goes on, and is listed "
            f"under {DEFAULT_PROJECT!r} with its run ID as its name.",
            stacklevel=stacklevel,
        )
        return None


def run_id_of_file(path: str | Path) -> str | None:
    """The run ID a file named `<run_id>.rank<N>.jsonl` or `<run_id>.rank<N>.<pid>.jsonl` (a second
    writer's) carries. The match is anchored at the end, since a run ID may hold dots
    (`run-slurm1234.0`)."""
    found = _RANK_FILE.fullmatch(Path(path).name)
    return found.group("run_id") if found else None


def manifest_candidates(source: str | Path, run_id: str | None = None) -> list[Path]:
    """Where the manifest of the run at `source` would be: `source` is a manifest itself, a
    run folder of a server's store or a `rank=<n>` folder in it, or a rank's `.jsonl` file."""
    source = Path(source)
    if source.name == STORE_MANIFEST or source.name.endswith(MANIFEST_SUFFIX):
        return [source]
    if source.is_dir():
        from .evidence_records import rank_number

        folder = source.resolve()
        if rank_number(folder.name) is not None:
            folder = folder.parent
        return [folder / STORE_MANIFEST]
    ids = [i for i in (run_id, run_id_of_file(source)) if i]
    paths: list[Path] = []
    for candidate in dict.fromkeys(str(i) for i in ids):
        try:
            paths.append(local_manifest_path(source, candidate))
        except ValueError:
            continue
    return paths


def find_manifest(source: Any, run_id: Any = None) -> dict[str, Any] | None:
    """The manifest of the run at `source` (see `manifest_candidates`), a manifest given as a
    dictionary, or None. A manifest that names another run ID than `run_id` is not this run's."""
    return _find_manifest(source, run_id, read_manifest)


def _find_manifest(source, run_id, read):
    if _is_mapping(source):
        found: dict[str, Any] | None = _safe_manifest(source)
    elif isinstance(source, (str, Path)):
        if run_id is not None and os.path.basename(str(run_id)) != str(run_id):
            return None
        found = next((m for m in map(read, manifest_candidates(source, _text(run_id))) if m is not None), None)
    else:
        return None
    if found is not None and run_id is not None and found.get("run_id") not in (None, run_id):
        return None
    return found


def run_block(run_id: Any, manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    """The `run` block of an evidence file: the project, the name and the run ID. Without a
    manifest (a run recorded before there was one) the project is `uncategorized` and the name
    is the run ID."""
    manifest = manifest if isinstance(manifest, Mapping) else {}
    project = _text(manifest.get("project"))
    name = _text(manifest.get("name"))
    return {
        "project": _project_label(project) if project and project_problem(project) is None else DEFAULT_PROJECT,
        "name": sanitize_text(name) if name else (str(run_id) if run_id is not None else None),
        "run_id": run_id,
    }


RANK_SETTINGS_SUFFIX = ".settings.json"
RANK_SETTINGS_SCHEMA_VERSION = 1


def rank_settings_path(records_file: str | Path, run_id: str, rank: int) -> Path:
    """Where rank `rank` of run `run_id` keeps its numerical settings: the records file's own name
    with `.settings.json` for `.jsonl` when it is that rank's file of the run (`<run_id>.rank<N>.jsonl`
    or a second writer's `<run_id>.rank<N>.<pid>.jsonl`), and `<run_id>.rank<N>.settings.json` in its
    folder for a file of another name."""
    run_id = _safe_run_id_component(run_id)
    records_file = Path(records_file)
    found = _RANK_FILE.fullmatch(records_file.name)
    name = records_file.name
    stem = name[: -len(".jsonl.gz")] if name.endswith(".jsonl.gz") else name[: -len(".jsonl")]
    if found is not None and found.group("run_id") == run_id:
        rest = stem[len(run_id):]
        if rest.split(".")[1] == f"rank{rank}":
            return records_file.with_name(stem + RANK_SETTINGS_SUFFIX)
    return records_file.parent / f"{run_id}.rank{rank}{RANK_SETTINGS_SUFFIX}"


def _put_back(path: Path) -> Any:
    """An undo step that puts `path` back as it is now: its bytes, or no file. Never raises."""
    try:
        before: bytes | None = path.read_bytes()
    except OSError:
        before = None

    def restore() -> None:
        try:
            if before is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(before)
        except OSError:
            pass

    return restore


def write_rank_settings(records_file: str | Path | None, run_id: Any, rank: Any, undo: list[Any], *,
                        second_writer: bool = False) -> bool:
    """Write rank `rank`'s numerical settings beside `records_file` (`rank_settings_path`), by a
    temporary file and a rename, and add to `undo` what puts the file back as it was. Nothing is
    written for rank 0 (its settings are in the run manifest) unless the session is a second writer
    of it (`second_writer`: its sink writes `<run_id>.rank0.<pid>.jsonl` and it writes no manifest,
    lane AR-7), for a sink with no file, or with no run ID. Never raises: a file that cannot be
    written is said once and the run goes on."""
    if records_file is None or not run_id or not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
        return False
    if rank == 0 and not second_writer:
        return False
    path: Any = records_file
    scratch: Path | None = None
    try:
        path = rank_settings_path(records_file, str(run_id), rank)
        undo.append(_put_back(path))
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        document: dict[str, Any] = {
            "schema_version": RANK_SETTINGS_SCHEMA_VERSION, "run_id": str(run_id), "rank": rank,
            NUMERICAL_SETTINGS_KEY: {**numerical_settings_block(), "read_at_utc": now, "starts": 1},
        }
        earlier = read_manifest(path)
        if earlier and earlier.get("run_id") == document["run_id"] and earlier.get("rank") == rank:
            document = merge_numerical_settings(_bound_setup(earlier), document)
        scratch = process_scratch_path(path)
        scratch.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        keep_private(scratch)
        os.replace(scratch, path)
        return True
    except Exception as error:  # noqa: BLE001  nothing here may stop a run
        if scratch is not None:
            try:
                scratch.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass
        _say(f"tensorquill could not write rank {rank}'s numerical settings to {path} ({error}); the run goes on, "
             "and only rank 0's settings are recorded for it.", stacklevel=4)
        return False


def read_rank_settings(path: str | Path) -> dict[str, Any] | None:
    """The settings file at `path` (`write_rank_settings`), or None when there is no such file, it is
    not a JSON object, or it does not name a run ID and a rank. `numerical_settings` reads its block
    as it reads a manifest's."""
    found = read_manifest(path)
    if found is None or not isinstance(found.get("run_id"), str):
        return None
    rank = found.get("rank")
    return found if isinstance(rank, int) and not isinstance(rank, bool) else None


def rank_settings(folder: str | Path, run_id: str) -> dict[int, dict[str, Any]]:
    """Every rank's settings file of run `run_id` in `folder`, by rank: the first writer's
    `<run_id>.rank<N>.settings.json` of each rank whose document names that run ID and rank. A second
    writer's file (with a pid) is not one of them; `rank_settings_path` of its records file names it.
    Never raises."""
    folder = Path(folder)
    pattern = re.compile(re.escape(run_id) + r"\.rank([0-9]+)" + re.escape(RANK_SETTINGS_SUFFIX))
    found: dict[int, dict[str, Any]] = {}
    try:
        names = sorted(entry.name for entry in os.scandir(folder))
    except OSError:
        return {}
    for name in names:
        matched = pattern.fullmatch(name)
        if matched is None:
            continue
        document = read_rank_settings(folder / name)
        if document is not None and document["run_id"] == run_id and document["rank"] == int(matched.group(1)):
            found[document["rank"]] = document
    return dict(sorted(found.items()))
