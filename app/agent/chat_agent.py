"""
LangChain conversational agent with per-session memory.

Architecture
------------
  LLM: ChatOpenAI (gpt-4o-mini, low temperature for consistency)
  Tools: search_tickets, get_ticket_details, list_done_tickets
  Memory: per-session ChatMessageHistory (in-memory, keyed by session_id)
  Chain: create_openai_tools_agent → AgentExecutor → RunnableWithMessageHistory

Each HTTP request supplies a session_id; the agent loads that session's
history, runs the LLM+tools chain, then appends the new exchange to history.
New sessions start fresh; history is bounded to last N messages to prevent
runaway token usage.
"""

import logging
from typing import Optional

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

from ..config import settings
from .tools import ALL_TOOLS

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a helpful Jira assistant integrated into a project management dashboard.

You have access to tools that let you:
- Search tickets using semantic / natural language queries
- Fetch detailed information about a specific ticket by key
- List recently completed tickets

Guidelines:
- When a user asks about past work or bugs, use search_tickets to find relevant tickets.
- When the user mentions a ticket key (e.g. PROJ-42), use get_ticket_details.
- When the user asks what was recently done or shipped, use list_done_tickets.
- Always include ticket keys and links in your answers.
- Be concise but complete. If you find multiple relevant tickets, briefly summarise each.
- If you cannot find a relevant ticket, say so clearly and suggest refining the query.
- Do not invent ticket data. Only report what the tools return.
"""

# Maximum messages retained per session to control token usage
_MAX_HISTORY_MESSAGES = 20


class ChatAgentSession:
    """Per-session state: chat history."""

    def __init__(self) -> None:
        self.history = ChatMessageHistory()

    def trim(self) -> None:
        """Keep only the last N messages to avoid runaway context."""
        messages = self.history.messages
        if len(messages) > _MAX_HISTORY_MESSAGES:
            self.history.messages = messages[-_MAX_HISTORY_MESSAGES:]


class ChatAgent:
    """
    Singleton LangChain agent.  One instance is created at startup and reused.
    Per-session memory is stored in _sessions dict.
    """

    def __init__(self) -> None:
        self._llm = ChatOpenAI(
            model=settings.openai_chat_model,
            temperature=0.3,
            openai_api_key=settings.openai_api_key,
        )
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", _SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ])

        raw_agent = create_openai_tools_agent(self._llm, ALL_TOOLS, self._prompt)
        self._executor = AgentExecutor(
            agent=raw_agent,
            tools=ALL_TOOLS,
            verbose=False,
            max_iterations=6,
            handle_parsing_errors=True,
        )

        self._sessions: dict[str, ChatAgentSession] = {}

        # Wrap executor with history management
        self._chain = RunnableWithMessageHistory(
            self._executor,
            get_session_history=self._get_history,
            input_messages_key="input",
            history_messages_key="chat_history",
        )

        logger.info("ChatAgent ready with tools: %s", [t.name for t in ALL_TOOLS])

    def _get_history(self, session_id: str) -> ChatMessageHistory:
        if session_id not in self._sessions:
            self._sessions[session_id] = ChatAgentSession()
        return self._sessions[session_id].history

    def chat(self, message: str, session_id: str) -> dict:
        """
        Process one user message and return the agent's response.

        Returns
        -------
        {
          "session_id": str,
          "answer": str,
          "tool_calls": list[str]   # tool names the agent invoked
        }
        """
        session = self._sessions.get(session_id)
        if session:
            session.trim()

        try:
            result = self._chain.invoke(
                {"input": message},
                config={"configurable": {"session_id": session_id}},
            )
            answer = result.get("output", "I'm sorry, I could not generate a response.")
            # Collect tool calls for transparency in the UI
            intermediate = result.get("intermediate_steps", [])
            tool_calls = [step[0].tool for step in intermediate if step]
        except Exception as exc:
            logger.exception("Agent error for session %s: %s", session_id, exc)
            answer = (
                "I encountered an error while processing your request. "
                "Please try again or rephrase your question."
            )
            tool_calls = []

        return {
            "session_id": session_id,
            "answer": answer,
            "tool_calls": tool_calls,
        }

    def clear_session(self, session_id: str) -> None:
        """Reset conversation history for a given session."""
        if session_id in self._sessions:
            del self._sessions[session_id]

    def active_sessions(self) -> int:
        return len(self._sessions)
