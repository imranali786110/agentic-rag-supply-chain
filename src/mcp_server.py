"""
mcp_server.py
-------------
A minimal, dependency-free implementation of the *shape* of the Model
Context Protocol (MCP): a tool manifest ("list_tools") and a JSON-RPC-style
"call_tool" dispatcher. This is intentionally simplified to demonstrate the
protocol pattern without pulling in the full MCP SDK — swap in the official
`mcp` Python package for a spec-compliant server (stdio or SSE transport).

Why this matters for the JD: "shared RAG service, MCP, and AI Runtime
environments" and "orchestration protocols (e.g., LangChain, LangGraph,
MCP, A2A)" — this file is a from-scratch illustration of the underlying
contract those frameworks implement, which is useful to be able to
explain in an interview even when using a higher-level library day to day.
"""
from __future__ import annotations

import json
from typing import Any, Dict

from .tools import build_tool_registry
from .vector_store import VectorStore


class MCPToolServer:
    def __init__(self, vector_store: VectorStore):
        self.registry = build_tool_registry(vector_store)

    def list_tools(self) -> list:
        """Equivalent to MCP's `tools/list` response."""
        return [
            {
                "name": name,
                "description": spec["description"],
                "input_schema": spec["input_schema"],
            }
            for name, spec in self.registry.items()
        ]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> dict:
        """Equivalent to MCP's `tools/call` request/response."""
        if name not in self.registry:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
            }
        try:
            result = self.registry[name]["fn"](**arguments)
            return {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(result, default=str)}],
            }
        except TypeError as e:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Invalid arguments for '{name}': {e}"}],
            }

    def handle_rpc(self, request: dict) -> dict:
        """Very small JSON-RPC-style dispatcher, mirroring MCP's message shape."""
        method = request.get("method")
        params = request.get("params", {})
        req_id = request.get("id")

        if method == "tools/list":
            result = self.list_tools()
        elif method == "tools/call":
            result = self.call_tool(params.get("name"), params.get("arguments", {}))
        else:
            return {"id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

        return {"id": req_id, "result": result}
