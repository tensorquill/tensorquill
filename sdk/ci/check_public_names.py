"""Compare the public Python names with a release tag's, with griffe: `python sdk/ci/check_public_names.py v0.1.0`,
run from the repository's root. griffe compares every name without an underscore in every module; only a breakage in a
name `sdk/README.md` lists as public fails (the names in `tensorquill.__all__`, with the session's methods and
`init`'s options, the readers, the integrations, the router registry and the five helpers). A breakage in a module
the page calls internal is printed as a note and does not fail. griffe reads the code without running it: a name
taken out of `_LAZY` in `__init__.py` alone, or out of `__all__` alone, is not seen here (the capability table's tests
hold those), nor are the command line, the MCP tools or the record fields (the tests of the 0.1.0 recording hold
those)."""

import sys

import griffe

PUBLIC = ("tensorquill.readers", "tensorquill.integrations", "tensorquill.router_registry",
          "tensorquill.probe.AttentionReader", "tensorquill.capture_updates.UpdateReader",
          "tensorquill.capture_updates.SGDReader", "tensorquill.data.dataset_info",
          "tensorquill.reply_endings.reply_endings_for", "tensorquill.resume_config.build_config",
          "tensorquill.manifest.sanitize_text", "tensorquill.manifest.sanitize_url")


def main(tag):
    old = griffe.load_git("tensorquill", ref=tag, search_paths=["sdk/src"], resolve_aliases=True, resolve_external=None)
    new = griffe.load("tensorquill", search_paths=["sdk/src"], resolve_aliases=True, resolve_external=None)
    roots = set(PUBLIC)
    for name in old.exports or ():
        roots.add(f"tensorquill.{name}")
        member = old.members.get(name)
        if member is not None and member.is_alias:
            roots.add(member.target_path)
    failed = 0
    for breakage in griffe.find_breaking_changes(old, new):
        path = breakage.obj.path
        public = any(path == root or path.startswith(root + ".") for root in roots)
        failed += public
        print(breakage.explain(style=griffe.ExplanationStyle.GITHUB) if public
              else "Not public, so not failed: " + breakage.explain(style=griffe.ExplanationStyle.ONE_LINE))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
