"""
Episodic memory: store + retrieve relevant past conversations.

WHY EPISODIC MEMORY:
ConversationBufferMemory keeps the last N messages (sliding window).
But for a customer support agent that handles thousands of users, you need:
- Per-user memory that persists across sessions
- Semantic retrieval: "what did the user say about their subscription?" → find it
- Automatic summarization: compress old context to save tokens

IMPLEMENTATION:
Stores episodes (conversation summaries) with embeddings.
On retrieval, finds the most similar episodes to the current query (semantic search).
In production: replace in-memory store with Pinecone, Chroma, or pgvector.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Episode:
    user_id: str
    summary: str
    key_facts: List[str]
    created_at: float = field(default_factory=time.time)
    session_id: Optional[str] = None
    embedding: Optional[List[float]] = None


class EpisodicMemory:
    """
    In-memory episodic store. Production: swap _store with a vector database.
    """

    def __init__(self):
        self._store: dict[str, List[Episode]] = {}

    def save(self, user_id: str, summary: str, key_facts: List[str], session_id: str = None) -> Episode:
        ep = Episode(
            user_id=user_id,
            summary=summary,
            key_facts=key_facts,
            session_id=session_id,
        )
        self._store.setdefault(user_id, []).append(ep)
        return ep

    def retrieve(self, user_id: str, query: str = None, limit: int = 3) -> List[Episode]:
        """Return recent episodes for user. With embeddings: return most similar to query."""
        episodes = self._store.get(user_id, [])
        if not episodes:
            return []
        # Keyword match (replace with cosine similarity when embeddings available)
        if query:
            scored = []
            for ep in episodes:
                score = sum(1 for w in query.lower().split() if w in ep.summary.lower())
                scored.append((score, ep))
            scored.sort(key=lambda x: -x[0])
            return [ep for _, ep in scored[:limit]]
        return episodes[-limit:]

    def format_context(self, user_id: str, query: str = None) -> str:
        """Format retrieved episodes into a string for the agent prompt."""
        episodes = self.retrieve(user_id, query)
        if not episodes:
            return "No prior context for this user."
        parts = ["Prior context:"]
        for ep in episodes:
            parts.append(f"- {ep.summary}")
            for fact in ep.key_facts:
                parts.append(f"  • {fact}")
        return "\n".join(parts)

    def clear(self, user_id: str) -> None:
        self._store.pop(user_id, None)

    def all_users(self) -> List[str]:
        return list(self._store.keys())
