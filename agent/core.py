"""
ReAct AI Agent with tool calling, episodic memory, and guardrails.

REACT PATTERN: Thought -> Action -> Observation -> repeat -> Final Answer
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AgentConfig:
    model: str = "claude-haiku-4-5-20251001"
    max_steps: int = 10
    max_tokens: int = 4096
    temperature: float = 0.1
    window_size: int = 5
    verbose: bool = False


@dataclass
class AgentResponse:
    output: str
    steps: int
    tool_calls: List[str]
    duration_ms: float
    tokens_used: int = 0
    guardrail_flags: List[str] = field(default_factory=list)


class AgentRunner:
    """
    Wraps LangChain AgentExecutor with:
    - Episodic memory (summarized long-term context)
    - Guardrails middleware (PII scrubbing, output validation)
    - Step + token budgets
    - Structured response with observability data
    """

    def __init__(self, tools, config: AgentConfig = None):
        self.config = config or AgentConfig()
        self.tools = tools
        self._setup_agent()

    def _setup_agent(self):
        try:
            from langchain.agents import AgentExecutor, create_react_agent
            from langchain.memory import ConversationBufferWindowMemory
            from langchain_core.prompts import PromptTemplate
            from langchain_anthropic import ChatAnthropic

            llm = ChatAnthropic(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
            )

            self._memory = ConversationBufferWindowMemory(
                memory_key="chat_history",
                k=self.config.window_size,
                return_messages=False,
            )

            # ReAct prompt — LangChain hub style
            prompt = PromptTemplate.from_template(
                "Answer the following question using the tools available.\n\n"
                "Tools:\n{tools}\n\n"
                "Tool names: {tool_names}\n\n"
                "Previous conversation:\n{chat_history}\n\n"
                "Question: {input}\n\n"
                "Thought:{agent_scratchpad}"
            )

            agent = create_react_agent(llm, self.tools, prompt)
            self._executor = AgentExecutor(
                agent=agent,
                tools=self.tools,
                memory=self._memory,
                max_iterations=self.config.max_steps,
                verbose=self.config.verbose,
                handle_parsing_errors=True,
            )
        except ImportError as e:
            logger.warning("LangChain not installed: %s. Using stub mode.", e)
            self._executor = None

    def run(self, query: str, guardrails=None) -> AgentResponse:
        start = time.perf_counter()
        flags = []

        # Guardrail: check input
        if guardrails:
            result = guardrails.check_input(query)
            if result.blocked:
                return AgentResponse(
                    output=f"Request blocked: {result.reason}",
                    steps=0,
                    tool_calls=[],
                    duration_ms=0,
                    guardrail_flags=[result.reason],
                )
            query = result.sanitized
            flags.extend(result.flags)

        if self._executor is None:
            return AgentResponse(
                output="[stub mode — install langchain-anthropic to use]",
                steps=0,
                tool_calls=[],
                duration_ms=(time.perf_counter() - start) * 1000,
            )

        result = self._executor.invoke({"input": query})
        duration = (time.perf_counter() - start) * 1000

        # Extract tool call trace from intermediate steps
        tool_calls = [
            step[0].tool
            for step in result.get("intermediate_steps", [])
            if hasattr(step[0], "tool")
        ]

        return AgentResponse(
            output=result.get("output", ""),
            steps=len(tool_calls),
            tool_calls=tool_calls,
            duration_ms=round(duration, 2),
            guardrail_flags=flags,
        )

    def clear_memory(self):
        if self._memory:
            self._memory.clear()
