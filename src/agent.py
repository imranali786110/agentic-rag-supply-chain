"""
agent.py
--------
Agentic orchestration loop (ReAct-style: reason -> act -> observe -> respond).

Maps to: "Agentic AI", "LLM-based and agentic workflows", "context-aware
agents", "orchestration protocols". Frameworks like LangGraph model this as
a state graph; this file shows the underlying control flow explicitly so
it's easy to reason about and explain, before you'd swap in LangGraph for
a production system with branching/parallel/human-in-the-loop nodes.

Flow per turn:
  1. Guardrail check on user input (governance.py)
  2. LLM decides: answer directly, or call a tool (MCP tool server)
  3. If tool call -> execute via MCPToolServer -> feed observation back to LLM
  4. LLM produces final response
  5. Full turn is written to the audit log
"""
from __future__ import annotations

from typing import List, Optional

from .governance import AuditLogger, apply_guardrails
from .llm_provider import ChatMessage, LLMResponse, ModelManager
from .mcp_server import MCPToolServer
from .vector_store import VectorStore

SYSTEM_PROMPT = (
    "You are an internal supply chain operations assistant. You have access "
    "to tools for shipment tracking, inventory lookup, and company knowledge "
    "base search. Use a tool when the user's question requires current data "
    "or documented policy; otherwise answer directly and concisely."
)


class AgentOrchestrator:
    def __init__(
        self,
        vector_store: VectorStore,
        model_manager: Optional[ModelManager] = None,
        max_tool_hops: int = 3,
        audit_log_path: str = "audit_log.jsonl",
    ):
        self.vector_store = vector_store
        self.model_manager = model_manager or ModelManager(provider="mock")
        self.mcp = MCPToolServer(vector_store)
        self.max_tool_hops = max_tool_hops
        self.audit = AuditLogger(audit_log_path)
        self.history: List[ChatMessage] = [ChatMessage(role="system", content=SYSTEM_PROMPT)]

    def run(self, user_input: str) -> dict:
        guard_result = apply_guardrails(user_input, self.audit, actor="user")
        if guard_result["blocked"]:
            return {
                "final_response": (
                    "This request was blocked by an automated safety check "
                    "(possible prompt injection). Please rephrase or contact support."
                ),
                "tool_trace": [],
                "guardrail": guard_result,
            }

        safe_input = guard_result["safe_text"]
        self.history.append(ChatMessage(role="user", content=safe_input))

        tool_specs = self.mcp.list_tools()
        tool_trace = []

        for hop in range(self.max_tool_hops):
            response: LLMResponse = self.model_manager.chat(self.history, tools=tool_specs)

            if response.tool_calls:
                for call in response.tool_calls:
                    tool_name = call["tool"]
                    args = call.get("args", {})
                    result = self.mcp.call_tool(tool_name, args)

                    tool_trace.append({"tool": tool_name, "args": args, "result": result})
                    self.audit.log(
                        actor="agent",
                        action="tool_call",
                        detail={"tool": tool_name, "args": args, "is_error": result.get("isError")},
                    )

                    observation_text = result["content"][0]["text"] if result.get("content") else ""
                    self.history.append(
                        ChatMessage(role="tool", content=f"[{tool_name}] -> {observation_text}")
                    )
                # loop again so the LLM can respond using the tool observation
                continue

            # No tool call this hop -> treat as final answer
            self.history.append(ChatMessage(role="assistant", content=response.content))
            self.audit.log(actor="agent", action="final_response", detail={"content": response.content})
            return {
                "final_response": response.content,
                "tool_trace": tool_trace,
                "guardrail": guard_result,
                "hops_used": hop + 1,
                "model_usage": self.model_manager.usage_stats(),
            }

        # Hop budget exhausted — degrade gracefully rather than looping forever.
        fallback = (
            "I gathered some information but wasn't able to fully resolve this "
            "within the allowed number of steps. Here's what I found: "
            + "; ".join(t["result"]["content"][0]["text"] for t in tool_trace if t["result"].get("content"))
        )
        self.audit.log(actor="agent", action="max_hops_exceeded", detail={"hops": self.max_tool_hops})
        return {
            "final_response": fallback,
            "tool_trace": tool_trace,
            "guardrail": guard_result,
            "hops_used": self.max_tool_hops,
        }
