"""
LangChain / LangGraph conversational agent — compatible with LangChain 1.x.

LangChain 1.0 removed AgentExecutor.  The replacement is LangGraph's
create_react_agent, which builds a ReAct-style tool-calling loop and manages
conversation state via a MemorySaver checkpointer.

Each session is identified by a `thread_id` (the session_id from the frontend).
LangGraph stores the full message history per thread_id in-memory.
"""

import logging

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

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


class ChatAgent:
    """
    Singleton LangGraph ReAct agent.

    LangGraph's MemorySaver keeps per-session conversation history automatically —
    no manual history management needed.  Pass the same session_id across turns
    to maintain context; pass a new one to start fresh.
    """

    def __init__(self) -> None:
        llm = ChatOpenAI(
            model=settings.openai_chat_model,
            temperature=0.3,
            openai_api_key=settings.openai_api_key,
        )
        self._memory = MemorySaver()
        self._agent = create_react_agent(
            model=llm,
            tools=ALL_TOOLS,
            prompt=_SYSTEM_PROMPT,
            checkpointer=self._memory,
        )
        self._active_sessions: set[str] = set()
        logger.info(
            "ChatAgent ready (LangGraph). Tools: %s", [t.name for t in ALL_TOOLS]
        )

    def chat(self, message: str, session_id: str) -> dict:
        """
        Process one user message and return the agent's response.

        LangGraph automatically:
          - Appends the HumanMessage to the thread's history
          - Runs the ReAct loop (think → call tool → observe → repeat)
          - Appends the final AIMessage to history

        Returns
        -------
        { "session_id": str, "answer": str, "tool_calls": list[str] }
        """
        self._active_sessions.add(session_id)
        try:
            result = self._agent.invoke(
                {"messages": [HumanMessage(content=message)]},
                config={"configurable": {"thread_id": session_id}},
            )
        except Exception as exc:
            logger.exception("Agent error for session %s: %s", session_id, exc)
            return {
                "session_id": session_id,
                "answer": (
                    "I encountered an error while processing your request. "
                    "Please try again or rephrase your question."
                ),
                "tool_calls": [],
            }

        messages = result.get("messages", [])

        # Last AIMessage with non-empty text content is the final answer
        answer = next(
            (
                msg.content
                for msg in reversed(messages)
                if isinstance(msg, AIMessage) and msg.content
            ),
            "I'm sorry, I could not generate a response.",
        )

        # Collect unique tool names called during this turn
        tool_calls: list[str] = []
        for msg in messages:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
                    if name and name not in tool_calls:
                        tool_calls.append(name)

        return {"session_id": session_id, "answer": answer, "tool_calls": tool_calls}

    def clear_session(self, session_id: str) -> None:
        """
        Mark the session as cleared.  The frontend always generates a new UUID
        after clearing, so the old thread_id is simply abandoned in memory.
        """
        self._active_sessions.discard(session_id)

    def active_sessions(self) -> int:
        return len(self._active_sessions)
