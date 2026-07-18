"""
llm_provider.py
----------------
Model management / provider abstraction layer.

Maps to the JD's "Model Management", "AI Runtime environments", and
"hands-on experience with cloud-based AI services such as Microsoft Azure
ML, AI Foundry, BTP AI Core, or Bedrock" requirements.

The pattern: a single `LLMProvider` interface with multiple backends,
selected via config/env var. This is how enterprise AI platforms avoid
vendor lock-in and support side-by-side model evaluation (a core part
of "operationalizing AI models" and "architectural alignment").

Ships with a MockProvider so the whole project runs with zero API keys.
Real providers (Azure AI Foundry, Bedrock) are stubbed with clear
integration points — fill in the client call and you're production-ready.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str


@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str
    tool_calls: Optional[list] = None


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def chat(self, messages: List[ChatMessage], tools: Optional[list] = None) -> LLMResponse:
        ...


class MockProvider(LLMProvider):
    """
    Deterministic rule-based provider for local development, demos, and
    unit tests. Simulates simple intent routing so the agent loop can be
    exercised end-to-end without any network access or API key.
    """

    name = "mock"

    def chat(self, messages: List[ChatMessage], tools: Optional[list] = None) -> LLMResponse:
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        lowered = last_user.lower()

        # If the most recent message is a tool observation, synthesize a final
        # answer from it rather than calling another tool — mirrors how a real
        # LLM stops looping once it has enough context to answer.
        if messages and messages[-1].role == "tool":
            observation = messages[-1].content
            return LLMResponse(
                content=f"Based on the data I retrieved: {observation}",
                model="mock-router-v1",
                provider=self.name,
            )

        # Very simple intent -> tool-call simulation, mirroring how a real
        # LLM would emit a function/tool call in an agentic workflow.
        # Knowledge-base / policy keywords are checked first since they can
        # co-occur with domain nouns like "shipment" (e.g. "SOP for delayed
        # shipments" should hit the knowledge base, not the tracking API).
        if tools:
            if any(k in lowered for k in ["policy", "return", "sop", "procedure", "how do i", "faq", "pdpa"]):
                return LLMResponse(
                    content="",
                    model="mock-router-v1",
                    provider=self.name,
                    tool_calls=[{"tool": "search_knowledge_base", "args": {"query": last_user}}],
                )
            if any(k in lowered for k in ["shipment", "track", "order status", "where is"]):
                return LLMResponse(
                    content="",
                    model="mock-router-v1",
                    provider=self.name,
                    tool_calls=[{"tool": "get_shipment_status", "args": {"query": last_user}}],
                )
            if any(k in lowered for k in ["stock", "inventory", "available", "sku"]):
                return LLMResponse(
                    content="",
                    model="mock-router-v1",
                    provider=self.name,
                    tool_calls=[{"tool": "check_inventory", "args": {"query": last_user}}],
                )

        return LLMResponse(
            content=f"[mock-llm] I understood: '{last_user}'. No matching tool found; "
                    f"answering directly from context.",
            model="mock-router-v1",
            provider=self.name,
        )


class AzureAIFoundryProvider(LLMProvider):
    """
    Stub for Azure AI Foundry / Azure OpenAI.
    Fill in with `azure-ai-inference` or `openai` SDK calls:

        from azure.ai.inference import ChatCompletionsClient
        from azure.core.credentials import AzureKeyCredential

        client = ChatCompletionsClient(
            endpoint=os.environ["AZURE_AI_ENDPOINT"],
            credential=AzureKeyCredential(os.environ["AZURE_AI_KEY"]),
        )
    """

    name = "azure_ai_foundry"

    def __init__(self, endpoint: Optional[str] = None, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        self.endpoint = endpoint or os.getenv("AZURE_AI_ENDPOINT")
        self.api_key = api_key or os.getenv("AZURE_AI_KEY")
        self.model = model

    def chat(self, messages: List[ChatMessage], tools: Optional[list] = None) -> LLMResponse:
        if not self.endpoint or not self.api_key:
            raise RuntimeError(
                "AzureAIFoundryProvider requires AZURE_AI_ENDPOINT and AZURE_AI_KEY. "
                "Falling back to MockProvider is recommended for local dev — "
                "see ModelManager(provider='mock')."
            )
        raise NotImplementedError(
            "Wire up the Azure AI Foundry SDK call here. Left as an integration "
            "point deliberately — see class docstring."
        )


class BedrockProvider(LLMProvider):
    """Stub for AWS Bedrock (boto3 bedrock-runtime client)."""

    name = "bedrock"

    def __init__(self, region: str = "ap-southeast-1", model_id: str = "anthropic.claude-3-sonnet"):
        self.region = region
        self.model_id = model_id

    def chat(self, messages: List[ChatMessage], tools: Optional[list] = None) -> LLMResponse:
        raise NotImplementedError(
            "Wire up boto3 bedrock-runtime invoke_model here."
        )


class ModelManager:
    """
    Central registry for model lifecycle + selection — the "Model
    Management" component of the platform. Supports:
      - registering multiple providers/models
      - runtime provider switching (for A/B eval or failover)
      - basic usage tracking for lifecycle/ops visibility
    """

    _REGISTRY = {
        "mock": MockProvider,
        "azure_ai_foundry": AzureAIFoundryProvider,
        "bedrock": BedrockProvider,
    }

    def __init__(self, provider: str = "mock", **provider_kwargs):
        if provider not in self._REGISTRY:
            raise ValueError(f"Unknown provider '{provider}'. Options: {list(self._REGISTRY)}")
        self.provider_name = provider
        self.provider: LLMProvider = self._REGISTRY[provider](**provider_kwargs)
        self.call_count = 0

    def chat(self, messages: List[ChatMessage], tools: Optional[list] = None) -> LLMResponse:
        self.call_count += 1
        return self.provider.chat(messages, tools=tools)

    def switch_provider(self, provider: str, **kwargs) -> None:
        self.provider_name = provider
        self.provider = self._REGISTRY[provider](**kwargs)

    def usage_stats(self) -> dict:
        return {"provider": self.provider_name, "calls_this_session": self.call_count}
