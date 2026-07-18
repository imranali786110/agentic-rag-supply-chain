"""
api.py
------
Self-service AI Framework API interface.

Maps to: "guide the organization in adopting the self-service AI Framework
and API interface" and "integrate AI capabilities with internal APIs,
enterprise platforms, and user-facing applications."

Endpoints:
  POST /chat              - send a message to the agent, get a response
  GET  /tools              - list available MCP-style tools (transparency)
  GET  /knowledge-base/stats - inspect what's loaded into the RAG store
  GET  /audit-log          - view recent audit trail (governance/ops visibility)
  GET  /health              - liveness probe

Run with:
  uvicorn src.api:app --reload --port 8000

Requires: pip install fastapi uvicorn pydantic  (see requirements.txt)
"""
from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .agent import AgentOrchestrator
from .governance import AuditLogger
from .llm_provider import ModelManager
from .vector_store import VectorStore

app = FastAPI(
    title="Supply Chain Self-Service AI Platform",
    description=(
        "Demo enterprise AI platform: RAG + MCP-style tools + agentic "
        "orchestration + governance guardrails, in one API."
    ),
    version="0.1.0",
)

KB_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base")
AUDIT_LOG_PATH = os.getenv("AUDIT_LOG_PATH", "audit_log.jsonl")

_vector_store = VectorStore()
_vector_store.ingest_directory(KB_DIR, region="sg")

_model_manager = ModelManager(provider=os.getenv("LLM_PROVIDER", "mock"))
_agent = AgentOrchestrator(
    vector_store=_vector_store,
    model_manager=_model_manager,
    audit_log_path=AUDIT_LOG_PATH,
)


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"


class ChatResponse(BaseModel):
    response: str
    tool_trace: list
    hops_used: Optional[int] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")
    result = _agent.run(req.message)
    return ChatResponse(
        response=result["final_response"],
        tool_trace=result["tool_trace"],
        hops_used=result.get("hops_used"),
    )


@app.get("/tools")
def list_tools():
    return _agent.mcp.list_tools()


@app.get("/knowledge-base/stats")
def kb_stats():
    return _vector_store.stats()


@app.get("/audit-log")
def audit_log(limit: int = 50):
    logger = AuditLogger(AUDIT_LOG_PATH)
    events = logger.read_all()
    return events[-limit:]
