"""The MCP server's `get_guide` tool: the guidance for an agent that reads TensorQuill evidence, one Markdown file a
topic under `tensorquill/guide/`, served as the file is written.

`TOPICS` is the topic names in the order they are listed. Each file begins with one line, `# ` and the words that
say what the topic holds; with no topic the tool lists each name with those words, read from the file at the call,
so the line is written once. The topic `core` is the page an agent reads first (`AGENT_INSTRUCTIONS.md` beside the
package is a byte copy of it). The tool reads no run and no file outside the package: it answers the same on any
path the server was started on, and its answer carries no run state, no `freshness` and no `not_checked`.

Imports: the standard library only. `import tensorquill` does not import it, and it imports without the `mcp`
package. Another package can read a topic with no server: `importlib.resources.files("tensorquill")
.joinpath("guide", "kinds.md").read_text()`.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any, Mapping

TOPICS: tuple[str, ...] = (
    "core", "setup", "kinds", "not_checked", "ranks", "records", "stalls", "incident", "updates", "series", "compare",
    "benign_causes",
)


class UnknownTopic(ValueError):
    """A topic that is not one of `TOPICS`; its words name the topics."""


def topic_text(name: str) -> str:
    """The text of one topic's file, as written."""
    return files("tensorquill").joinpath("guide").joinpath(f"{name}.md").read_text(encoding="utf-8")


def about(text: str) -> str:
    """A topic's first line without its `# `: what the topic holds."""
    return text.split("\n", 1)[0].removeprefix("# ").strip()


def get_guide(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """`get_guide`'s answer. With no `topic` (or `topic` null): `{"topics": [{"topic", "about"}, ...]}` in the order
    of `TOPICS`. With one: `{"topic", "text"}`, the text being the file's. Any other topic raises `UnknownTopic`."""
    topic = arguments.get("topic")
    if topic is None:
        return {"topics": [{"topic": name, "about": about(topic_text(name))} for name in TOPICS]}
    if not isinstance(topic, str) or topic not in TOPICS:
        raise UnknownTopic(f"get_guide has no topic {str(topic)[:100]!r}. The topics are: {', '.join(TOPICS)}.")
    return {"topic": topic, "text": topic_text(topic)}
