"""General MCP transport still owns a purpose-built test child."""
import asyncio
import sys

from mcp import ClientSession

from app.mcp.stdio_transport import OwnedStdioTransport


_SERVER = """
import json
import sys

for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    if message["method"] == "initialize":
        result = {
            "protocolVersion": message["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "local fixture", "version": "1"},
        }
    else:
        assert message["method"] == "tools/list"
        result = {"tools": []}
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
"""


def test_mcp_sdk_round_trip_releases_child_and_scratch(tmp_path):
    async def exchange():
        transport = OwnedStdioTransport([sys.executable, "-B", "-c", _SERVER], root=tmp_path)
        async with asyncio.timeout(10):
            async with transport.open() as streams:
                async with ClientSession(*streams) as session:
                    try:
                        assert (await session.initialize()).server_info.name == "local fixture"
                        assert (await session.list_tools()).tools == []
                    finally:
                        transport.abort()
        assert transport.process.poll() is not None
        assert transport.temporary_released
        assert not list((tmp_path / "state/mcp/tmp").iterdir())

    asyncio.run(exchange())
