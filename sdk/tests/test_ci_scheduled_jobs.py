"""The deciding scripts of the scheduled CI jobs no gate needs, run here as the jobs run them: the choice of the
capture and compile tests (torch-nightly), the declared floors (frameworks-floor), the file order of a seed and the
comparison of three seeded runs (three-seeds), and the import-time and wheel-size record (import-record)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

SDK = Path(__file__).resolve().parents[1]


def run(*args, cwd=SDK, env=None):
    return subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True, env=env)


def test_the_compile_test_rule_finds_files_by_name_and_by_a_compile_call_and_fails_when_it_finds_none(tmp_path):
    done = run("ci/compile_tests.py")
    assert done.returncode == 0, done.stderr
    chosen = done.stdout.split()
    assert "tests/test_capture_hook_lifecycle.py" in chosen
    by_call = [line for line in done.stderr.splitlines() if ": calls " in line]
    assert any("torch.compile()" in line for line in by_call) and any(".compile()" in line and "torch.compile" not in line
                                                                       for line in by_call), by_call
    assert f"{len(chosen)} capture and compile test files" in done.stderr
    assert not [name for name in chosen if not (SDK / name).is_file()]
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_other.py").write_text("import re\nPATTERN = re.compile('x')\n")
    (tests / "test_model.py").write_text("def test_model(model):\n    model.compile()\n")
    (tests / "test_compiled_names.py").write_text("")
    done = run("ci/compile_tests.py", tests)
    assert done.returncode == 0 and done.stdout.split() == ["tests/test_compiled_names.py", "tests/test_model.py"], done.stderr
    (tests / "test_model.py").unlink()
    (tests / "test_compiled_names.py").unlink()
    done = run("ci/compile_tests.py", tests)
    assert done.returncode == 1 and done.stdout == ""
    assert "the rule finds nothing to run" in done.stderr


def test_the_floor_script_writes_each_lower_bound_and_refuses_a_requirement_without_a_plain_one(tmp_path):
    project = tmp_path / "pyproject.toml"
    project.write_text('[project.optional-dependencies]\nlightning = ["lightning>=2.4"]\n'
                       'huggingface = ["transformers >= 4.46.1", "accelerate>=1.0"]\n')
    done = run("packaging/framework_floors.py", project)
    assert done.returncode == 0 and done.stdout.split() == ["lightning==2.4", "transformers==4.46.1", "accelerate==1.0"]
    project.write_text('[project.optional-dependencies]\nlightning = ["lightning"]\nhuggingface = []\n')
    done = run("packaging/framework_floors.py", project)
    assert done.returncode == 1 and "the lightning extra's requirement 'lightning' is not a plain name>=version" in done.stderr


HIDE = """import sys


class Hide:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in {names!r}:
            raise ModuleNotFoundError(f"No module named {{name.partition('.')[0]!r}}", name=name.partition(".")[0])


sys.meta_path.insert(0, Hide())
"""


def test_the_floor_check_leaves_out_each_test_that_imports_a_package_the_job_does_not_install_and_no_other(tmp_path):
    """The floors job installs neither TRL nor PEFT, and its check is the frameworks job's with LEFT_OUT_PACKAGES. A
    pytest run where those packages cannot be imported, with a test that imports one in its body, a parameter that
    imports one and a file that imports one before its tests, passes the job's check: those tests are left out and
    counted, and every other test passed. The same report fails the frameworks job's check, and the check fails when a
    test is skipped for want of any other package or when a package named there left out no test."""
    import os
    import re
    import textwrap

    from test_ci_workflow import WORKFLOW, job

    step = job("frameworks-floor").split("      - name: The framework cases, offline, each required case run\n", 1)[1]
    step = step.split("\n      - ", 1)[0]
    (group,) = re.findall(r"\n          CASES_GROUP: (\S+)", step)
    (packages,) = re.findall(r"\n          LEFT_OUT_PACKAGES: (.*)", step)
    assert packages.split() == ["trl", "peft"]
    first, last = packages.split()
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "conftest.py").write_text(HIDE.format(names=set(packages.split())))
    kept = textwrap.dedent(f"""\
        import pytest


        def test_runs():
            pass


        @pytest.mark.parametrize("case", ["kept", "left"])
        def test_by_parameter(case):
            if case == "left":
                pytest.importorskip("{first}.trainer")


        def test_in_body():
            pytest.importorskip("{last}")
        """)
    (tests / "test_kept.py").write_text(kept)
    (tests / "test_whole_file.py").write_text(f"import pytest\n\npytest.importorskip({first!r})\n\n\n"
                                               "def test_one():\n    pass\n\n\ndef test_two():\n    pass\n")
    required = ["tests/test_kept.py::test_runs", "tests/test_kept.py::test_by_parameter[kept]",
                "tests/test_kept.py::test_by_parameter[left]", "tests/test_kept.py::test_in_body",
                "tests/test_whole_file.py::test_one", "tests/test_whole_file.py::test_two"]
    (tmp_path / "ci").mkdir()
    (tmp_path / "ci/required_cases.json").write_text(json.dumps({group: required}))
    base = {k: v for k, v in os.environ.items()
            if k not in ("PYTEST_ADDOPTS", "LEFT_OUT_PACKAGES", "EXPECTED_SKIPS", "REQUIRED_CASES")}
    script = textwrap.dedent(WORKFLOW.split("  CASES_CHECK: |\n", 1)[1].split("\njobs:", 1)[0])
    xml = tmp_path / "cases.xml"

    def check(status=0, **env):
        done = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "junit_family=xunit1",
                               f"--junitxml={xml}", "tests"], cwd=tmp_path, capture_output=True, text=True, env=base)
        assert done.returncode == status, done.stdout + done.stderr
        return subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True,
                              env={**base, "CASES_REPORT": str(xml), "CASES_GROUP": group, **env})

    done = check(LEFT_OUT_PACKAGES=packages)
    assert done.returncode == 0, done.stdout
    assert "6 required, 0 expected skips; 4 required left out (1 for want of peft, 3 for want of trl)" in done.stdout
    done = check()
    assert done.returncode == 1
    assert {line for line in done.stdout.splitlines() if line.startswith("::error::")} == {
        "::error::tests/test_kept.py::test_by_parameter[left]: required, and skipped",
        "::error::tests/test_kept.py::test_in_body: required, and skipped",
        "::error::tests/test_whole_file.py::test_one: required, and not in the report",
        "::error::tests/test_whole_file.py::test_two: required, and not in the report",
        "::error::tests/test_whole_file.py::tests.test_whole_file: skipped, and not named as an expected skip"}
    done = check(LEFT_OUT_PACKAGES=packages + " datasets")
    assert done.returncode == 1
    assert "::error::datasets: named in LEFT_OUT_PACKAGES, and no test was skipped for want of it" in done.stdout
    (tests / "test_kept.py").write_text(kept.replace("    pass", "    pytest.importorskip('a_package_not_installed')"))
    done = check(LEFT_OUT_PACKAGES=packages)
    assert done.returncode == 1
    assert [line for line in done.stdout.splitlines() if line.startswith("::error::")] == [
        "::error::tests/test_kept.py::test_runs: required, and skipped"]
    (tests / "test_kept.py").write_text(kept.replace("    pass", f"    import {first}"))
    done = check(1, LEFT_OUT_PACKAGES=packages)
    assert done.returncode == 1
    assert [line for line in done.stdout.splitlines() if line.startswith("::error::")] == [
        "::error::tests/test_kept.py::test_runs: required, and failure"]


def report(tmp_path, seed, results, collectors=()):
    folder = tmp_path / f"scheduled-seed-{seed}"
    folder.mkdir(parents=True)
    rows = {case: [{"phase": phase, "outcome": outcome} for phase, outcome in zip(("setup", "call", "teardown"), outcomes)]
            for case, outcomes in results.items()}
    (folder / "outcomes.json").write_text(json.dumps({"results": rows, "collectors": list(collectors)}))


def test_the_seed_comparison_lists_every_test_whose_outcome_differs_with_its_seeds_and_fails_on_a_missing_file(tmp_path):
    same = ("passed", "passed", "passed")
    for seed in (11, 12, 13):
        report(tmp_path, seed, {"tests/test_a.py::test_one": same, "tests/test_a.py::test_two": ("passed", "skipped", "passed")})
    done = run("ci/compare_seeds.py", tmp_path, "[11, 12, 13]")
    assert done.returncode == 0 and "0 tests whose outcome is not the same in all three" in done.stdout, done.stdout
    shutil.rmtree(tmp_path / "scheduled-seed-12")
    report(tmp_path, 12, {"tests/test_a.py::test_one": ("passed", "failed", "passed"), "tests/test_b.py::test_new": same},
           [{"id": "tests/test_c.py", "outcome": "failed", "reason": "ImportError"}])
    done = run("ci/compare_seeds.py", tmp_path, "[11, 12, 13]")
    assert done.returncode == 1, done.stdout
    lines = done.stdout.splitlines()
    assert "- tests/test_a.py::test_one: seed 11 passed; seed 12 call failed; seed 13 passed" in lines
    assert "- tests/test_a.py::test_two: seed 11 call skipped; seed 12 absent; seed 13 call skipped" in lines
    assert "- tests/test_b.py::test_new: seed 11 absent; seed 12 passed; seed 13 absent" in lines
    assert "- tests/test_c.py: seed 11 absent; seed 12 collection failed; seed 13 absent" in lines
    assert "::error::4 tests have an outcome that is not the same for the three seeds (listed above)" in lines
    shutil.rmtree(tmp_path / "scheduled-seed-13")
    done = run("ci/compare_seeds.py", tmp_path, "[11, 12, 13]")
    assert done.returncode == 1 and "::error::seed 13: the outcome file" in done.stdout and "is missing" in done.stdout


def test_the_file_order_plugin_puts_the_files_in_the_order_of_the_seed_and_keeps_the_order_inside_each_file(tmp_path):
    for name in "abcdefgh":
        (tmp_path / f"test_{name}.py").write_text("def test_2():\n    pass\n\n\ndef test_1():\n    pass\n")

    def order(*options):
        done = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                               "-p", "ci.pytest_file_order", *options, str(tmp_path)],
                              cwd=SDK, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(SDK)})
        assert done.returncode == 0, done.stdout + done.stderr
        return [line.rsplit("/", 1)[-1] for line in done.stdout.splitlines() if "::" in line]

    plain = order()
    assert plain == [f"test_{name}.py::test_{n}" for name in "abcdefgh" for n in (2, 1)]
    first, again, other = order("--file-order-seed=11"), order("--file-order-seed=11"), order("--file-order-seed=12")
    assert first == again and first != plain and other != first
    for seeded in (first, other):
        assert sorted(seeded) == sorted(plain)
        files = [case.split("::")[0] for case in seeded]
        assert files[::2] == files[1::2] and [case.split("::")[1] for case in seeded] == ["test_2", "test_1"] * 8


def test_the_import_record_measures_the_tree_and_fails_when_torch_is_imported_or_a_number_passes_the_tag_s_bound(tmp_path):
    import os

    wheel = tmp_path / "tensorquill-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"w" * 1200)
    env = {**os.environ, "PYTHONPATH": str(SDK / "src")}
    env.pop("GITHUB_STEP_SUMMARY", None)
    done = run("ci/import_record.py", wheel, "--out", tmp_path / "tip.json", env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    record = json.loads((tmp_path / "tip.json").read_text())
    assert record["wheel_bytes"] == 1200 and len(record["import_seconds"]) == 9 and record["torch_imported"] is False
    assert record["modules"] > 0 and record["imported_from"] == str(SDK / "src/tensorquill/__init__.py")
    tag = dict(record, wheel_bytes=1000)
    (tmp_path / "tag.json").write_text(json.dumps(tag))
    done = run("ci/import_record.py", wheel, "--out", tmp_path / "tip.json", "--against", tmp_path / "tag.json", env=env)
    assert done.returncode == 1 and "::error::the wheel's size in bytes is 1200, more than 1.1 times the tag's 1000" in done.stdout
    (tmp_path / "tag.json").write_text(json.dumps(dict(record, modules=1, import_seconds_median=record["import_seconds_median"] / 100)))
    done = run("ci/import_record.py", wheel, "--out", tmp_path / "tip.json", "--against", tmp_path / "tag.json", env=env)
    assert done.returncode == 1 and "the import's median time in seconds is" in done.stdout
    assert "the modules the import loads is" in done.stdout and "the wheel's size" not in done.stdout
    copy = tmp_path / "src"
    shutil.copytree(SDK / "src/tensorquill", copy / "tensorquill", ignore=shutil.ignore_patterns("__pycache__"))
    init = copy / "tensorquill/__init__.py"
    init.write_text("import torch\n" + init.read_text(encoding="utf-8"), encoding="utf-8")
    done = run("ci/import_record.py", wheel, "--out", tmp_path / "torch.json", env={**env, "PYTHONPATH": str(copy)})
    assert done.returncode == 1 and "::error::`import tensorquill` loaded torch (torch" in done.stdout, done.stdout
    broken = tmp_path / "broken/tensorquill"
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text("raise ImportError('a package that cannot be imported')\n")
    done = run("ci/import_record.py", wheel, "--out", tmp_path / "none.json", env={**env, "PYTHONPATH": str(broken.parent)})
    assert done.returncode == 1 and "::error::`import tensorquill` could not be measured (exit 1)" in done.stdout
    assert "a package that cannot be imported" in done.stdout
