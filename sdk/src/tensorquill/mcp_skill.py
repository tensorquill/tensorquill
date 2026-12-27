"""The MCP server's guidance served as one skill, `tensorquill-evidence`, by the Skills extension (SEP-2640) of the
MCP Python SDK (`mcp.extensions.skills`, mcp 2.4), beside `get_guide`, which stays as it is.

The skill's files are the packaged guide's topic files, read once when the server starts through `get_guide`'s own
reader (`mcp_guide.topic_text`) and served from memory:

    skill://tensorquill-evidence/SKILL.md                  a YAML frontmatter, then the bytes of guide/core.md
    skill://tensorquill-evidence/references/<topic>.md     the bytes of guide/<topic>.md, for each other topic

The frontmatter holds `name`, `description` and `license`, and nothing else. The SDK's `Skills`, built from a catalog,
declares the capabilities itself (`resources`, with `listChanged` and `subscribe` false, and the extension
`io.modelcontextprotocol/skills` with `directoryRead` true) and answers `skills/list`, `skills/get`,
`resources/list`, `resources/templates/list`, `resources/read` and `resources/directory/read` on its own path:
those replies are not cut to `MAX_ANSWER_BYTES`, and none reaches `call_tool`. The SDK marks the extension
provisional (it may change in a 2.x minor release), so the `mcp` extra stays below 2.5.

Imports: the standard library and `mcp_guide` at the top; the SDK only inside `attach`.
"""

from __future__ import annotations

import json
from typing import Any

from .mcp_guide import TOPICS, topic_text

SKILL_NAME = "tensorquill-evidence"

DESCRIPTION = (
    "How to read what this TensorQuill MCP server's tools say about one PyTorch training run: what an incident, a"
    " not_checked entry, the freshness of an answer and the run state mean, and what may and may not be concluded"
    " from them. Load it before explaining a run from these tools. This main file is enough for a routine"
    " diagnosis; the files under references/ are for the exception (a field not known, a stall, several ranks or a"
    " replica drift, a comparison of runs, a rare block whose note is not enough), one file a topic. The same text"
    " as the server's get_guide tool."
)


def skill_files() -> dict[str, str]:
    """The skill's files by their path in the catalog (`<skill name>/<path in the skill>`), read now from the package:
    `SKILL.md` is the frontmatter, then `core`'s text; each other topic is `references/<topic>.md`, its text."""
    frontmatter = f"---\nname: {SKILL_NAME}\ndescription: {json.dumps(DESCRIPTION)}\nlicense: MIT\n---\n"
    files = {f"{SKILL_NAME}/SKILL.md": frontmatter + topic_text("core")}
    for topic in TOPICS:
        if topic != "core":
            files[f"{SKILL_NAME}/references/{topic}.md"] = topic_text(topic)
    return files


def attach(server: Any) -> None:
    """Attach the skill to the SDK's low-level `server`, once, before it serves. Raises ImportError without the
    `mcp` package at 2.4 or without PyYAML (`mcp_server.mcp_package_problem` says so in one line first)."""
    from mcp.extensions.skills.catalog import SkillCatalog
    from mcp.extensions.skills.server import Skills
    from mcp.server import apply_extensions

    apply_extensions(server, [Skills(SkillCatalog(skill_files()))])
