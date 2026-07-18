"""
tools.py
--------
Tool definitions exposed to the agent, following an MCP-style contract
(name, description, input schema, callable) — deliberately shaped so it
maps cleanly onto the real Model Context Protocol (MCP) if you later wire
this into an actual MCP server/client (see mcp_server.py).

These represent "integrate AI capabilities with internal APIs, enterprise
platforms, and user-facing applications" — each tool below simulates an
internal enterprise API a real deployment would call (WMS, TMS, knowledge
base). Swap the mock data for real API/DB calls to productionize.
"""
from __future__ import annotations

from typing import Callable, Dict

from .vector_store import VectorStore

# --- Mock enterprise data sources ------------------------------------------

_MOCK_SHIPMENTS = {
    "SHP-10021": {"status": "In Transit", "eta": "2026-07-21", "origin": "Singapore", "destination": "Sydney"},
    "SHP-10022": {"status": "Delivered", "eta": "2026-07-15", "origin": "Singapore", "destination": "Melbourne"},
    "SHP-10023": {"status": "Delayed", "eta": "2026-07-25", "origin": "Singapore", "destination": "Auckland"},
}

_MOCK_INVENTORY = {
    "SKU-4471": {"description": "Pallet racking bracket", "on_hand": 340, "warehouse": "SG-WH-02"},
    "SKU-4899": {"description": "RF scanner handheld unit", "on_hand": 12, "warehouse": "SG-WH-01"},
    "SKU-5120": {"description": "Conveyor belt roller", "on_hand": 0, "warehouse": "SG-WH-02"},
}


# --- Tool implementations ---------------------------------------------------

def get_shipment_status(query: str) -> dict:
    """Look up shipment status by ID, or return all if none matched in the query."""
    for shipment_id, info in _MOCK_SHIPMENTS.items():
        if shipment_id.lower() in query.lower():
            return {"shipment_id": shipment_id, **info}
    return {"note": "No shipment ID matched in query.", "known_ids": list(_MOCK_SHIPMENTS)}


def check_inventory(query: str) -> dict:
    """Look up inventory by SKU, or return all if none matched."""
    for sku, info in _MOCK_INVENTORY.items():
        if sku.lower() in query.lower():
            return {"sku": sku, **info}
    return {"note": "No SKU matched in query.", "known_skus": list(_MOCK_INVENTORY)}


def make_search_knowledge_base(vector_store: VectorStore) -> Callable:
    def search_knowledge_base(query: str, top_k: int = 3, region: str = None) -> dict:
        results = vector_store.search(query, top_k=top_k, region_filter=region)
        return {"query": query, "results": results}

    return search_knowledge_base


# --- Tool registry (MCP-style schema) ---------------------------------------

def build_tool_registry(vector_store: VectorStore) -> Dict[str, dict]:
    """
    Returns a registry keyed by tool name, each entry holding:
      - description: what the tool does (used for LLM tool selection)
      - input_schema: JSON-schema-like description of expected args
      - fn: the callable implementation

    This shape intentionally mirrors an MCP tool manifest so it can be
    exposed via mcp_server.py with minimal translation.
    """
    return {
        "get_shipment_status": {
            "description": "Get the current status, ETA, origin and destination of a shipment by ID.",
            "input_schema": {"query": "string — free text containing a shipment ID like SHP-10021"},
            "fn": get_shipment_status,
        },
        "check_inventory": {
            "description": "Check on-hand inventory quantity and warehouse location for a SKU.",
            "input_schema": {"query": "string — free text containing a SKU like SKU-4471"},
            "fn": check_inventory,
        },
        "search_knowledge_base": {
            "description": "Search company policies, SOPs, and FAQs using RAG retrieval over the knowledge base.",
            "input_schema": {
                "query": "string — natural language question",
                "top_k": "int — number of results to return (default 3)",
                "region": "string — optional region filter (e.g. 'sg', 'anz')",
            },
            "fn": make_search_knowledge_base(vector_store),
        },
    }
