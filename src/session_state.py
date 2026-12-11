"""Multi-turn Streamlit session-state manager for the chat UI (Owned by Nashrah Naseem - 2025AA05919).

Keeps the chat message history and one ``ConversationOrchestrator`` alive across Streamlit reruns, and
offers a reset helper. Every function works on any ``MutableMapping`` (``st.session_state`` in the app, a
plain ``dict`` in tests), so this module never imports Streamlit and can be unit-tested headlessly.

Stored under ``state``:
    ``messages``      list of ``{"role": "user" | "assistant", "content": str, "response": RAGResponse | None}``
    ``orchestrator``  the single ``ConversationOrchestrator`` (it owns the rewrite history used for follow-ups)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, MutableMapping, Optional

from src.orchestrator import ConversationOrchestrator
from src.schemas import RAGResponse, RetrieverProtocol

MESSAGES_KEY = "messages"
ORCHESTRATOR_KEY = "orchestrator"

RetrieverFactory = Callable[[], RetrieverProtocol]


def default_retriever_factory() -> RetrieverProtocol:
    """Build the real FAISS retriever; the saved index is loaded lazily on the first search.

    A missing index is not an error here: ``ConversationOrchestrator`` turns the resulting
    ``FileNotFoundError`` into a friendly ``INDEX_NOT_FOUND`` answer. Tests and demos can replace this
    function (or pass ``retriever_factory`` explicitly) to plug in a mock implementing ``RetrieverProtocol``.
    """
    from src.retriever import SemanticPaperRetriever

    return SemanticPaperRetriever()


def init_session_state(
    state: MutableMapping[str, Any],
    retriever_factory: Optional[RetrieverFactory] = None,
) -> ConversationOrchestrator:
    """Create the message list and orchestrator once; later Streamlit reruns reuse them."""
    if MESSAGES_KEY not in state:
        state[MESSAGES_KEY] = []
    if ORCHESTRATOR_KEY not in state:
        factory = retriever_factory or default_retriever_factory
        state[ORCHESTRATOR_KEY] = ConversationOrchestrator(retriever=factory())
    return state[ORCHESTRATOR_KEY]


def get_orchestrator(state: MutableMapping[str, Any]) -> ConversationOrchestrator:
    """Return the session's orchestrator (``init_session_state`` must have run first)."""
    return state[ORCHESTRATOR_KEY]


def get_messages(state: MutableMapping[str, Any]) -> List[Dict[str, Any]]:
    """Return the chat messages to render, oldest first."""
    return state.setdefault(MESSAGES_KEY, [])


def submit_user_query(state: MutableMapping[str, Any], user_query: Optional[str]) -> RAGResponse:
    """Run one conversational turn and record both the user's message and the assistant's reply.

    Never raises for bad input or a missing index: ``handle_turn`` returns a ``RAGResponse`` with
    ``abstained=True`` and an ``error`` code instead, and that response is stored like any other.
    """
    response = get_orchestrator(state).handle_turn(user_query)
    messages = get_messages(state)
    messages.append({"role": "user", "content": user_query or "", "response": None})
    messages.append({"role": "assistant", "content": response.answer, "response": response})
    return response


def reset_conversation(state: MutableMapping[str, Any]) -> None:
    """Start a new conversation: clear the chat messages and the orchestrator's follow-up history.

    The orchestrator (and the retriever it holds) is kept, so the embedding model is not reloaded.
    """
    get_messages(state).clear()
    orchestrator: Optional[ConversationOrchestrator] = state.get(ORCHESTRATOR_KEY)
    if orchestrator is not None:
        orchestrator.reset_history()
