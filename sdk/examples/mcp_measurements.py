"""Print discovery pages and the first readable measurement's rows for a saved capture."""

import argparse
import json
import sys
from pathlib import Path

import anyio
from mcp import Client, StdioServerParameters


async def pages(client, tool, arguments):
    call = {"tool": tool, "arguments": arguments}
    while call is not None:
        result = await client.call_tool(call["tool"], call["arguments"])
        text = result.content[0].text
        if result.is_error:
            raise RuntimeError(text)
        print(text)
        page = json.loads(text)
        yield page
        call = page["pagination"]["next_call"]


async def main(path):
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "tensorquill.mcp_server", str(path.resolve())]
    )
    async with Client(server) as client:
        selection = None
        async for page in pages(client, "list_measurements", {"limit": 2}):
            for item in page["items"]:
                if selection is None and "rows" in item["payload"]["modes"]:
                    selection = {"id": item["id"], "generation": page["generation"],
                                 "rank": item["payload"]["rank"], "mode": "rows"}
        if selection is None:
            raise SystemExit("No whole descriptor offered rows. Check coverage and fragments.")
        async for page in pages(client, "get_measurement", selection):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    anyio.run(main, parser.parse_args().capture)
