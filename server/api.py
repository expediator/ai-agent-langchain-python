"""FastAPI server exposing the AI agent as a REST API."""
from __future__ import annotations

import logging
import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent.core import AgentRunner, AgentConfig
from agent.guardrails import GuardrailsMiddleware
from memory.episodic import EpisodicMemory
from tools.registry import get_all_tools

logger = logging.getLogger(__name__)
app = FastAPI(title="AI Agent API", version="1.0.0")

# Global agent (one per process — in production, use a pool or per-user sessions)
_config = AgentConfig(
    model=os.getenv("AGENT_MODEL", "claude-haiku-4-5-20251001"),
    max_steps=int(os.getenv("AGENT_MAX_STEPS", "10")),
    verbose=os.getenv("AGENT_VERBOSE", "false").lower() == "true",
)
_guardrails = GuardrailsMiddleware(
    redact_pii=True,
    block_injections=True,
    block_topics=True,
)
_memory = EpisodicMemory()
_agent = AgentRunner(tools=get_all_tools(), config=_config)


class ChatRequest(BaseModel):
    message: str
    user_id: str = "anonymous"
    session_id: Optional[str] = None
    use_memory: bool = True


class ChatResponse(BaseModel):
    output: str
    steps: int
    tool_calls: List[str]
    duration_ms: float
    guardrail_flags: List[str]
    model: str


class MemorySaveRequest(BaseModel):
    user_id: str
    summary: str
    key_facts: List[str]
    session_id: Optional[str] = None


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    # Inject user's episodic memory into the query context
    query = req.message
    if req.use_memory:
        ctx = _memory.format_context(req.user_id, query)
        if "No prior context" not in ctx:
            query = f"{ctx}\n\nUser question: {query}"

    response = _agent.run(query, guardrails=_guardrails)

    return ChatResponse(
        output=response.output,
        steps=response.steps,
        tool_calls=response.tool_calls,
        duration_ms=response.duration_ms,
        guardrail_flags=response.guardrail_flags,
        model=_config.model,
    )


@app.post("/memory")
async def save_memory(req: MemorySaveRequest):
    ep = _memory.save(
        user_id=req.user_id,
        summary=req.summary,
        key_facts=req.key_facts,
        session_id=req.session_id,
    )
    return {"saved": True, "user_id": req.user_id, "created_at": ep.created_at}


@app.get("/memory/{user_id}")
async def get_memory(user_id: str, query: Optional[str] = None):
    episodes = _memory.retrieve(user_id, query)
    return {
        "user_id": user_id,
        "episodes": [
            {"summary": ep.summary, "key_facts": ep.key_facts, "created_at": ep.created_at}
            for ep in episodes
        ],
    }


@app.delete("/memory/{user_id}")
async def clear_memory(user_id: str):
    _memory.clear(user_id)
    return {"cleared": True, "user_id": user_id}


@app.get("/health")
async def health():
    return {"status": "ok", "model": _config.model}
