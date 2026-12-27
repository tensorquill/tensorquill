"""Every Python block of the front pages and the guides runs as a reader would run it, or says on the page why not.

Each page is run whole by Sybil in a child process under `python -W error`, its blocks in order in one namespace,
so a block that continues an earlier one runs as written and a warning that escapes fails it. The blocks are
compiled under `<page>.py`, a Python file the child writes that holds each block at its page's line numbers and
nothing else: PyTorch's compiler reads a compiled function's source file back, which a Markdown page is not, and a
block's traceback still names its page and line. In the child a compile that names no backend (`torch.compile(model)`,
`model.compile()`, as the pages write them) uses `aot_eager`, as the suite's other compiles do: a reader's own run uses
PyTorch's default backend, Inductor, which needs a C++ compiler on the machine and generates code that no test here
holds; `aot_eager` traces the model the same way and runs the traced graph without generating code. A block that cannot
run here carries a skip comment with its reason, which a reader of the page's source sees; a block that needs a
library runs in the CI job that installs it and is skipped with the library's name elsewhere. Hidden setup
(`<!-- invisible-code-block: python -->`) gives a block the model, loader and optimizer it names.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path
from unittest import SkipTest

import pytest
from sybil import Document
from sybil.parsers.markdown import PythonCodeBlockParser, SkipParser

SDK = Path(__file__).resolve().parents[1]
ROOT = SDK.parent
PAGES = ("README.md", "sdk/README.md", "sdk/RUN_ON_YOUR_JOB.md", "sdk/WRITING_AN_INTEGRATION.md")
W_ERROR = ("-W", "error", "-W", "ignore:Failed to initialize NumPy")
FENCE = re.compile(r"^ {0,3}(```|~~~)")
HEADING = re.compile(r"^(#{1,6}) +(.+?) *#*$")


def document(page, text=None, path=None):
    """The page parsed by Sybil, from its file or from `text`; its blocks are compiled under `path` (the page's)."""
    doc = Document((ROOT / page).read_text(encoding="utf-8") if text is None else text, str(path or ROOT / page))
    for parser in (PythonCodeBlockParser(), SkipParser()):
        for region in parser(doc):
            doc.add(region)
    return doc


def _headings(text):
    """(offset, heading) of each Markdown heading outside fenced code and HTML comments (a hidden block's code)."""
    found, fenced, comment, offset = [], None, False, 0
    for line in text.splitlines(keepends=True):
        fence = FENCE.match(line)
        if comment:
            comment = "-->" not in line
        elif fence and (fenced is None or fence.group(1) == fenced):
            fenced = fence.group(1) if fenced is None else None
        elif fenced is None and line.lstrip().startswith("<!--"):
            comment = "-->" not in line
        elif fenced is None and (match := HEADING.match(line.rstrip("\n"))):
            found.append((offset, match.group(2)))
        offset += len(line)
    return found


def examples(doc, page):
    """Each example with its kind (`block`, `setup` or `skip`) and, for a block, its id: the page, the heading it
    is under and its place among that heading's blocks, so that an edit which moves lines renames no test."""
    headings, counts, out = _headings(doc.text), {}, []
    for example in doc:
        if not isinstance(example.parsed, str):
            out.append(("skip", None, example))
            continue
        if doc.text.startswith("<!--", example.start):
            out.append(("setup", None, example))
            continue
        heading = next((h for offset, h in reversed(headings) if offset < example.start), "(top)")
        counts[heading] = counts.get(heading, 0) + 1
        out.append(("block", f"{page}:{heading}:{counts[heading]}", example))
    return out


def run_page(page, out_file, text=None):
    """Evaluate the page's examples in order and write each block's outcome to `out_file` (in the child)."""
    source = Path(out_file).parent / "pages" / f"{page}.py"
    doc = document(page, text, source)
    lines = {}  # Sybil compiles a block padded by `line` newlines: its first line is line `line + 1` of the file
    for example in doc:
        if isinstance(example.parsed, str):
            first = example.line + example.parsed.line_offset
            lines.update(enumerate(example.parsed.splitlines(), start=first + 1))
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("".join(lines.get(n, "") + "\n" for n in range(1, max(lines, default=0) + 1)), encoding="utf-8")
    doc.namespace["installed"] = lambda name: importlib.util.find_spec(name) is not None
    results, setup_failed, last_skip = {}, None, ""
    for kind, ident, example in examples(doc, page):
        if kind == "skip":
            last_skip = example.parsed[1] or ""
        try:
            example.evaluate()
        except SkipTest as skip:
            outcome = {"outcome": "skipped", "reason": str(skip), "library": last_skip.lstrip().startswith("if")}
        except BaseException:  # noqa: BLE001  any failure of a block is its outcome
            outcome = {"outcome": "failed", "reason": traceback.format_exc(limit=-3)}
        else:
            outcome = {"outcome": "passed"}
        if kind == "setup" and outcome["outcome"] == "failed":
            setup_failed = outcome
        elif kind == "block":
            results[ident], last = setup_failed or outcome, ident
            setup_failed = None
    if setup_failed and results and results[last]["outcome"] != "failed":
        results[last] = {"outcome": "failed",
                         "reason": "a hidden block after the page's last block failed:\n" + setup_failed["reason"]}
    Path(out_file).write_text(json.dumps(results), encoding="utf-8")


def run_in_child(page, tmp, text=None, env=None):
    """Run the page in a child process under -W error, from an empty folder, its records and caches under it."""
    tmp = Path(tmp)
    out = tmp / "outcomes.json"
    source = tmp / "page.md"
    source.write_text((ROOT / page).read_text(encoding="utf-8") if text is None else text, encoding="utf-8")
    child_env = dict(os.environ, TENSORQUILL_DIR=str(tmp / "out"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                     HF_HOME=str(tmp / "hf"), TORCHINDUCTOR_CACHE_DIR=str(tmp / "inductor"),
                     PYTHONPATH=os.pathsep.join([str(SDK / "src"), str(SDK / "tests"),
                                                 os.environ.get("PYTHONPATH", "")]), **(env or {}))
    work = tmp / "work"
    work.mkdir()
    done = subprocess.run([sys.executable, *W_ERROR, __file__, page, str(source), str(out)], cwd=work,
                          env=child_env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0 and out.exists(), done.stderr[-3000:]
    return json.loads(out.read_text(encoding="utf-8"))


IDS = [(page, ident) for page in PAGES for kind, ident, _ in examples(document(page), page) if kind == "block"]
_OUTCOMES = {}


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory):
    def get(page):
        if page not in _OUTCOMES:
            _OUTCOMES[page] = run_in_child(page, tmp_path_factory.mktemp("page"))
        return _OUTCOMES[page]
    return get


@pytest.mark.parametrize(("guide", "ident"), IDS, ids=[ident for _, ident in IDS])
def test_every_python_block_runs_or_says_why(outcomes, guide, ident):
    result = outcomes(guide)[ident]
    if result["outcome"] == "failed":
        pytest.fail(result["reason"])
    if result["outcome"] == "skipped":
        assert result["reason"].strip(), "a block that does not run says why"
        if result["library"]:
            pytest.skip(result["reason"])


@pytest.mark.parametrize("hidden", ["x += 1", "raise RuntimeError('the hidden block failed')"],
                         ids=["passes", "fails"])
def test_a_hidden_block_after_a_page_s_last_block_is_held_by_that_block(tmp_path, hidden):
    text = f"# Page\n\n```python\nx = 1\n```\n\n<!-- invisible-code-block: python\n{hidden}\n-->\n"
    run_page("page.md", tmp_path / "outcomes.json", text)
    (result,) = json.loads((tmp_path / "outcomes.json").read_text(encoding="utf-8")).values()
    if hidden.startswith("raise"):
        assert result["outcome"] == "failed" and "the hidden block failed" in result["reason"], result
    else:
        assert result == {"outcome": "passed"}


@pytest.mark.parametrize("guide", PAGES)
def test_every_skip_on_a_page_gives_its_reason(guide):
    bare = [example.line for kind, _, example in examples(document(guide), guide)
            if kind == "skip" and example.parsed[0] in ("start", "next") and not (example.parsed[1] or "").strip()]
    assert bare == [], f"{guide}: a skip without its reason at line {bare}"


def test_the_cleaner_keeps_plain_names_and_changes_a_home_folder_and_a_credential():
    from tensorquill.manifest import sanitize_text

    for text in ["alice@example.com", "node17.cluster.example.org", "s3://example-bucket/train", "data/train.jsonl",
                 "~alice/data/x"]:
        assert sanitize_text(text) == text, text
    for text in ["/home/alice/x", "https://user:secret@example.org/x"]:
        assert sanitize_text(text) != text, text


BLOCKER = ("import sys\nclass _Absent:\n    def find_spec(self, name, path=None, target=None):\n"
           "        if name.split('.')[0] == {name!r}:\n"
           "            raise ModuleNotFoundError('No module named ' + repr({name!r}), name={name!r})\n"
           "sys.meta_path.insert(0, _Absent())\n")


def _child(code, tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(SDK / "src"), os.environ.get("PYTHONPATH", "")]),
               TENSORQUILL_DIR=str(tmp_path / "out"))
    return subprocess.run([sys.executable, *W_ERROR, "-c", code], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=300)


@pytest.mark.parametrize(("library", "module"), [("lightning", "lightning"), ("transformers", "huggingface"),
                                                 ("accelerate", "accelerator"), ("olmo_core", "olmo_core")])
def test_an_integration_without_its_library_raises_python_s_error_naming_it(tmp_path, library, module):
    done = _child(BLOCKER.format(name=library) + f"import tensorquill.integrations.{module}\n", tmp_path)
    assert done.returncode == 1
    assert done.stderr.strip().splitlines()[-1] == f"ModuleNotFoundError: No module named '{library}'"


def test_without_torch_init_says_in_one_line_what_to_install(tmp_path):
    done = _child(BLOCKER.format(name="torch") + "import tensorquill\ntensorquill.init(object())\n", tmp_path)
    assert done.returncode == 1
    assert done.stderr.strip().splitlines()[-1] == (
        "ImportError: tensorquill.init needs PyTorch, which is not installed: pip install 'tensorquill[torch]'")


def test_a_disabled_session_runs_the_front_page_and_writes_nothing(tmp_path):
    results = run_in_child("README.md", tmp_path, env={"TENSORQUILL_DISABLED": "1"})
    assert {result["outcome"] for result in results.values()} == {"passed"}, results
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


@pytest.mark.parametrize("asked", [False, True], ids=["torch_save_alone", "session_checkpoint"])
def test_a_checkpoint_is_recorded_only_where_the_loop_asks(tmp_path, asked):
    import torch

    import tensorquill

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    session = tensorquill.init(model, run_id="saves", sink=tensorquill.JsonlSink(str(tmp_path / "run.jsonl")))
    for _ in range(2):
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        state = {"model": model.state_dict(), "tensorquill": session.state_dict()}
        torch.save(state, tmp_path / "checkpoint.pt")
        if asked:
            session.checkpoint(state)
    session.close()
    records = tensorquill.load_records(str(tmp_path / "run.jsonl"))
    assert records
    assert any(record.get("checkpoint") for record in records) is asked


def _aot_eager_unless_named():
    """In the child: a `torch.compile` or `Module.compile` call that names no backend gets `backend="aot_eager"`."""
    import torch

    def default(compile_):
        def wrapped(*args, **kwargs):
            kwargs.setdefault("backend", "aot_eager")
            return compile_(*args, **kwargs)
        return wrapped

    torch.compile = default(torch.compile)
    torch.nn.Module.compile = default(torch.nn.Module.compile)


if __name__ == "__main__":
    _page, _source, _out = sys.argv[1:4]
    _aot_eager_unless_named()
    run_page(_page, _out, Path(_source).read_text(encoding="utf-8"))
