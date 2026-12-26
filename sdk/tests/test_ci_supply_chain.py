"""The supply-chain checks: cargo-deny's settings and the gate's step, the weekly workflow of advisories (never among
the gate's needs), the same check of the crates before an upload, Dependabot's settings, every action pinned by commit
with its version alone beside it, every tool installed at one exact version, and the pytest the dev extra pins. Read
with the standard library alone, as the other CI tests read the workflows: the plain jobs install no YAML package."""
import json
import re
import subprocess
import sys
import textwrap
import tomllib

from test_ci_workflow import SDK, WORKFLOW, job

ROOT = SDK.parent
WORKFLOWS = ROOT / ".github" / "workflows"
SCHEDULED = (WORKFLOWS / "supply-chain.yml").read_text(encoding="utf-8")
WHEELS = (WORKFLOWS / "server-wheels.yml").read_text(encoding="utf-8")
LICENCES = ["MIT", "Apache-2.0", "Unicode-3.0", "ISC", "BSD-3-Clause", "BSD-2-Clause", "Zlib"]


def jobs_of(text):
    return re.findall(r"^  ([\w-]+):\n", text.split("\njobs:\n", 1)[1], re.M)


def job_in(text, name):
    return re.split(r"\n  [\w-]+:\n", text.split(f"\n  {name}:\n", 1)[1], maxsplit=1)[0]


def step(text, name):
    return text.split(f"      - name: {name}\n", 1)[1].split("\n      - ", 1)[0]


def test_deny_toml_allows_the_seven_licences_of_about_toml_and_ignores_one_advisory():
    deny = tomllib.loads((ROOT / "server" / "deny.toml").read_text(encoding="utf-8"))
    about = tomllib.loads((ROOT / "server" / "about.toml").read_text(encoding="utf-8"))
    assert deny["licenses"] == {"allow": LICENCES} and about["accepted"] == LICENCES
    assert deny["graph"] == {"targets": about["targets"], "all-features": True}
    assert deny["bans"] == {"multiple-versions": "warn", "wildcards": "deny"}
    assert deny["sources"] == {"unknown-registry": "deny", "unknown-git": "deny"}
    assert set(deny["advisories"]) == {"yanked", "ignore"} and deny["advisories"]["yanked"] == "deny"
    (entry,) = deny["advisories"]["ignore"]
    assert set(entry) == {"id", "reason"} and entry["id"] == "RUSTSEC-2026-0543"
    for words in ("chrono is unmaintained", "no fixed version", "arrow-arith, arrow-array, arrow-cast, parquet and "
                  "object_store require it", "Accepted Dec 26, 2026", "reviewed by Mar 31, 2027"):
        assert words in entry["reason"], entry["reason"]


def test_every_gate_checks_licences_bans_sources_and_unused_crates_and_no_advisory():
    rust = job("server-rust")
    deny = step(rust, "Licences, bans and sources of the crates (cargo-deny)").split("\n        if:", 1)[1]
    assert deny == (" ${{ !cancelled() }}\n        working-directory: ${{ github.workspace }}\n        run: |\n"
                    "          cargo install --locked cargo-deny@0.22.3\n"
                    "          cargo deny --manifest-path server/Cargo.toml check licenses bans sources"), deny
    machete = step(rust, "No unused dependency (cargo-machete)").rstrip("\n")
    assert machete == ("        if: ${{ !cancelled() }}\n        working-directory: server\n        run: |\n"
                       "          cargo install --locked cargo-machete@0.10.1\n          cargo machete"), machete
    assert "advisories" not in "\n".join(line for line in WORKFLOW.splitlines() if "cargo deny" in line)
    assert "continue-on-error" not in rust


def triggers(text):
    block = text.split("\non:\n", 1)[1].split("\n\n", 1)[0]
    return re.findall(r"^  ([\w-]+):", block, re.M)


def test_the_scheduled_checks_are_no_job_the_gate_needs():
    assert triggers(SCHEDULED) == ["schedule", "workflow_dispatch"]
    assert "workflow_call" not in SCHEDULED and "supply-chain.yml" not in "\n".join(
        line for line in WORKFLOW.splitlines() if "uses:" in line)
    scheduled = jobs_of(SCHEDULED)
    assert scheduled == ["crates", "python"]
    needs = [name for line in re.findall(r"^    needs: (.*)$", WORKFLOW, re.M) for name in line.strip("[]").split(", ")]
    assert set(needs) <= set(jobs_of(WORKFLOW)) and not set(needs) & set(scheduled), needs
    assert "continue-on-error" not in SCHEDULED


def run_block(text):
    return text.split("        run: |\n", 1)[1]


def test_the_crates_are_checked_word_for_word_before_an_upload_and_only_then():
    scheduled = step(job_in(SCHEDULED, "crates"), "cargo-deny check advisories")
    before = step(job_in(WHEELS, "advisories"), "cargo-deny check advisories")
    assert scheduled == before
    lines = run_block(scheduled).splitlines()
    assert lines[:4] == [
        "          cargo install --locked cargo-deny@0.22.3", "          status=0",
        '          cargo deny --format json --manifest-path server/Cargo.toml check advisories 2> '
        '"$RUNNER_TEMP/advisories.json" || status=$?',
        '          python3 - "$RUNNER_TEMP/advisories.json" <<\'EOF\'']
    assert lines[-1] == "          exit $status"
    assert "advisories" in job_in(WHEELS, "publish").split("    needs: [", 1)[1].split("]", 1)[0].split(", ")

    def runs(name, event, publish, ref="refs/heads/main"):
        condition = job_in(WHEELS, name).split("    if: ", 1)[1].split("\n    runs-on:", 1)[0]
        condition = " ".join(condition.removeprefix(">-").split())
        code = (condition.replace("&&", " and ").replace("||", " or ").replace("github.event_name", "event")
                .replace("inputs.publish", "publish").replace("github.ref", "ref"))
        return eval(code, {}, {"event": event, "publish": publish, "ref": ref})

    cases = [("push", None), ("pull_request", None), ("workflow_dispatch", "none"),
             ("workflow_dispatch", "testpypi"), ("workflow_dispatch", "pypi")]
    assert [runs("advisories", event, publish) for event, publish in cases] == [False, False, False, True, True]
    for event, publish in cases:
        for ref in ("refs/heads/main", "refs/heads/other"):
            assert not runs("publish", event, publish, ref) or runs("advisories", event, publish, ref)


def test_python_advisories_cover_the_runtime_dependency_and_every_extra():
    python = job_in(SCHEDULED, "python")
    (cells,) = re.findall(r"\n        set: \[(.*)\]\n", python)
    extras = tomllib.loads((SDK / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert sorted(cells.split(", ")) == sorted(["runtime", *extras])
    assert "fail-fast: false" in python
    block = run_block(step(python, "pip-audit"))
    assert block.startswith('          python -m pip install "pip-audit==2.10.1"\n')
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in block and "exit $status" in block


def test_a_package_pip_audit_could_not_audit_fails_its_cell(tmp_path):
    block = run_block(step(job_in(SCHEDULED, "python"), "pip-audit"))
    script = textwrap.dedent(block.split("<<'EOF'\n", 1)[1].split("\n          EOF\n", 1)[0])

    def cell(report):
        path = tmp_path / "audit.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        return subprocess.run([sys.executable, "-", str(path)], input=script, text=True, capture_output=True)

    skipped = cell({"dependencies": [{"name": "torch", "skip_reason": "Dependency not found on PyPI and could not be "
                                      "audited: torch (2.16.0+cpu)"}]})
    assert skipped.returncode == 1 and "::error::torch: not audited:" in skipped.stdout, skipped
    clean = cell({"dependencies": [{"name": "torch", "version": "2.16.0", "vulns": []}]})
    assert clean.returncode == 0 and clean.stdout == "", clean


def test_the_audit_reads_each_resolved_version_without_its_local_label(tmp_path):
    block = run_block(step(job_in(SCHEDULED, "python"), "pip-audit"))
    script = textwrap.dedent(block.split("<<'PINS'\n", 1)[1].split("\n          PINS\n", 1)[0])
    resolved = tmp_path / "resolved.json"
    resolved.write_text(json.dumps({"version": "1", "install": [
        {"metadata": {"name": "torch", "version": "2.16.0+cpu"}, "requested": True},
        {"metadata": {"name": "filelock", "version": "3.20.0"}, "requested": False},
        {"metadata": {"name": "torchvision", "version": "0.31+git1a2b"}, "requested": False}]}), encoding="utf-8")
    done = subprocess.run([sys.executable, "-", str(resolved)], input=script, text=True, capture_output=True)
    assert done.returncode == 0 and done.stdout == "torch==2.16.0\nfilelock==3.20.0\ntorchvision==0.31\n", done


def test_python_advisories_audit_what_pip_resolves_never_the_unpinned_requirements():
    lines = [line.strip() for line in run_block(step(job_in(SCHEDULED, "python"), "pip-audit")).splitlines()]
    (resolve,) = [line for line in lines if "--dry-run" in line]
    assert resolve == ('python -m pip install --dry-run --ignore-installed --quiet --report "$RUNNER_TEMP/resolved.json" '
                       '--requirement "$RUNNER_TEMP/requirements.txt" --extra-index-url https://download.pytorch.org/whl/cpu')
    pin = 'python - "$RUNNER_TEMP/resolved.json" > "$RUNNER_TEMP/pinned.txt" <<\'PINS\''
    audits = [line for line in lines if re.match(r"pip-audit\b", line)]
    assert audits == ['pip-audit --disable-pip --no-deps --requirement "$RUNNER_TEMP/pinned.txt" --progress-spinner off '
                      '--format json --output "$RUNNER_TEMP/audit.json" || status=$?'], audits
    assert lines.index(resolve) < lines.index(pin) < lines.index(audits[0])
    assert not [line for line in lines if re.search(r"pip[-_]audit", line) and "requirements.txt" in line]


def test_every_action_is_pinned_by_commit_with_its_version_alone_beside_it():
    seen = {}
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not re.match(r"\s*(- )?uses:", line):
                continue
            found = re.fullmatch(r"\s*(?:- )?uses: ([\w.-]+/[\w./-]+)@([0-9a-f]{40}) # (v\d+\.\d+\.\d+)", line)
            assert found, f"{path.name}:{number}: {line.strip()}"
            assert seen.setdefault(found[2], found[3]) == found[3], f"{path.name}:{number}: {line.strip()}"


def test_every_tool_a_workflow_installs_is_one_exact_version():
    """Every `cargo install` names --locked and one version of one crate; ruff and pip-audit are installed at one
    version. The versions are the ones the steps were run with here."""
    installed = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            where = f"{path.name}:{number}: {line.strip()}"
            if line.lstrip().startswith("#"):
                continue
            if "cargo install" in line:
                found = re.fullmatch(r"\s*cargo install --locked ([\w-]+)@(\d+\.\d+\.\d+)( --features cli)?", line)
                assert found, where
                installed.append(f"{found[1]}@{found[2]}")
            for tool in ("ruff", "pip-audit"):
                if re.search(rf"pip install .*(?<![\w-]){tool}(?![\w-])", line):
                    found = re.search(rf'pip install "{tool}==(\d+\.\d+\.\d+)"$', line)
                    assert found, where
                    installed.append(f"{tool}=={found[1]}")
    assert sorted(set(installed)) == ["cargo-about@0.9.3", "cargo-deny@0.22.3", "cargo-machete@0.10.1",
                                      "pip-audit==2.10.1", "ruff==0.17.8"]


def load(text):
    """The block YAML that .github/dependabot.yml is written in: mappings, lists, plain or quoted scalars."""
    rows = [[len(raw) - len(raw.lstrip()), raw.strip()] for raw in text.splitlines()
            if raw.strip() and not raw.lstrip().startswith("#")]
    assert not any("\t" in row[1] for row in rows)

    def scalar(text):
        text = text.strip()
        return text[1:-1] if text[:1] in "\"'" else int(text) if text.isdigit() else text

    def block(i, indent):
        if rows[i][1].startswith("- "):
            items = []
            while i < len(rows) and rows[i][0] == indent and rows[i][1].startswith("- "):
                rest = rows[i][1][2:]
                if re.match(r"[\w-]+:( |$)", rest):
                    rows[i] = [indent + 2, rest]
                    value, i = block(i, indent + 2)
                else:
                    value, i = scalar(rest), i + 1
                items.append(value)
            return items, i
        found = {}
        while i < len(rows) and rows[i][0] == indent and not rows[i][1].startswith("- "):
            key, _, rest = rows[i][1].partition(":")
            assert key not in found, key
            if rest.strip():
                found[key], i = scalar(rest), i + 1
            else:
                assert rows[i + 1][0] > indent, rows[i]
                found[key], i = block(i + 1, rows[i + 1][0])
        return found, i

    value, end = block(0, 0)
    assert end == len(rows), rows[end]
    return value


def test_dependabot_proposes_actions_crates_and_python_weekly_in_groups():
    text = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    weekly = {"interval": "weekly"}
    assert load(text) == {"version": 2, "updates": [
        {"package-ecosystem": "github-actions", "directory": "/", "schedule": weekly,
         "groups": {"actions": {"patterns": ["*"]}}},
        {"package-ecosystem": "cargo", "directory": "/server", "schedule": weekly,
         "groups": {"arrow-parquet-object-store": {"patterns": ["arrow", "arrow-*", "parquet", "object_store"]},
                    "crates": {"patterns": ["*"]}}},
        {"package-ecosystem": "pip", "directory": "/sdk", "exclude-paths": ["packaging/framework-pins.txt"],
         "schedule": weekly, "groups": {"python": {"patterns": ["*"]}}},
    ]}
    cargo = load(text)["updates"][1]["groups"]
    assert list(cargo) == ["arrow-parquet-object-store", "crates"], "a crate goes to the first group it matches"
    head = " ".join(line.lstrip("# ") for line in text.split("\nversion: 2\n", 1)[0].splitlines())
    for words in ("through a gate/ branch", "never by merging Dependabot's pull request",
                  "THIRD-PARTY-LICENSES must be generated again",
                  "cargo fetch --locked && cargo about generate --frozen -c about.toml about.hbs",
                  "sdk/packaging/framework-pins.txt", "rust-toolchain.toml", "No docker entry"):
        assert words in head, words


def test_dependabot_leaves_the_framework_pins_to_be_updated_by_hand():
    """Dependabot's pip entry also reads the requirements files of its folder and of each folder directly under it;
    framework-pins.txt is one, so the entry names it among the paths to leave alone, relative to its directory."""
    updates = load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))["updates"]
    (pip,) = [entry for entry in updates if entry["package-ecosystem"] == "pip"]
    assert pip["directory"] == "/sdk" and pip["exclude-paths"] == ["packaging/framework-pins.txt"], pip
    assert (SDK / "packaging" / "framework-pins.txt").is_file()


def test_the_dev_extra_pins_the_pytest_the_jobs_run():
    dev = tomllib.loads((SDK / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]["dev"]
    pinned = [spec for spec in dev if re.match(r"pytest\b(?!-)", spec)]
    assert pinned == ["pytest==9.2.0"], dev
    assert set(re.findall(r"\bpytest==[\w.]+", WORKFLOW)) == set(pinned)
