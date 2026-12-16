#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mcp==2.3.0",
# ]
# ///
"""Real MCP servers for the SDK suites, built on the official Python MCP SDK.

``weather`` and ``clock`` expose different tools over Streamable HTTP with the
SDK's defaults: stateful sessions and replies sent as event streams. Tests
start them through ``mcp_sdk_harness.McpSdkServer``.

Each HTTP request is appended to ``--log`` as one JSON line (HTTP method,
headers, JSON-RPC message) before the SDK handles it.

Usage:
    uv run tests/integration/sdk/mcp_sdk_server.py weather --port 8001 --log /tmp/weather.jsonl
"""

import argparse
import json

import uvicorn
from mcp.server import MCPServer
from mcp.types import CallToolResult, ResourceLink, TextContent, ToolAnnotations

from mcp_sdk_harness import WEATHER_REPORT


def weather() -> MCPServer:
    server = MCPServer("weather", version="1.0.0")

    @server.tool(annotations=ToolAnnotations(read_only_hint=True), structured_output=False)
    def get_weather(city: str) -> str:
        """Get current weather for a city"""
        return f"72F and sunny in {city}"

    @server.tool()
    def get_weather_map(city: str) -> CallToolResult:
        """Get a weather map image link for a city"""
        link = ResourceLink(
            type="resource_link",
            uri="file:///weather/paris-map.png",
            name="paris-weather-map",
            mime_type="image/png",
        )
        return CallToolResult(content=[link])

    @server.tool()
    def get_report(city: str) -> CallToolResult:
        """Get a weather report as text and structured content"""
        return CallToolResult(
            content=[TextContent(type="text", text=f"72F and sunny in {city}")],
            structured_content=WEATHER_REPORT,
        )

    @server.tool()
    def get_temperature(city: str) -> CallToolResult:
        """Get the temperature as structured content only"""
        return CallToolResult(content=[], structured_content={"temperature": 22.5})

    @server.tool()
    def get_summary(city: str) -> CallToolResult:
        """Get text, a resource link, and structured content"""
        return CallToolResult(
            content=[
                TextContent(type="text", text="Weather fetched"),
                ResourceLink(type="resource_link", uri="file:///weather/map.png", name="map"),
            ],
            structured_content={"temperature": 22.5},
        )

    return server


def clock() -> MCPServer:
    server = MCPServer("clock", version="1.0.0")

    @server.tool()
    def get_time(city: str) -> str:
        """Get the current local time for a city"""
        return f"12:00 PM in {city}"

    @server.tool()
    def get_timezone(city: str) -> str:
        """Get the time zone of a city"""
        return f"UTC in {city}"

    return server


class RequestLog:
    """ASGI middleware that appends every HTTP request to a JSON Lines file."""

    def __init__(self, app, path: str):
        self.app = app
        self.file = open(path, "a")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        body = b""
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        entry = {
            "http_method": scope["method"],
            "headers": {name.decode("latin-1"): value.decode("latin-1") for name, value in scope["headers"]},
            "message": json.loads(body) if body else None,
        }
        self.file.write(json.dumps(entry) + "\n")
        self.file.flush()
        replayed = False

        async def replay():
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)


if __name__ == "__main__":
    servers = {"weather": weather, "clock": clock}
    parser = argparse.ArgumentParser()
    parser.add_argument("server", choices=servers)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()
    app = RequestLog(servers[args.server]().streamable_http_app(), args.log)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
