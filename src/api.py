"""FastAPI service: a chat endpoint and a Server-Sent Events streaming endpoint."""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from groq import APIConnectionError, APITimeoutError, RateLimitError
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field

from src.graph import MAX_ITERATIONS, build_graph
from src.guardrails import check_query

log = logging.getLogger("api")
_graph: Any = None


def get_graph() -> Any:
    """Return the shared agent graph, building it on first use.

    Returns:
        The compiled LangGraph agent with an in-memory checkpointer.
    """
    global _graph
    if _graph is None:
        _graph = build_graph(MemorySaver())
    return _graph


def warm_up() -> None:
    """Load the embedding model and the vector store once at start-up."""
    import torch  # noqa: F401  (import order matters on Windows)
    import chromadb  # noqa: F401

    from src.tools import store

    store()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Run the warm-up before the server starts accepting requests.

    Args:
        app: The FastAPI application.

    Yields:
        Control to the running server.
    """
    await asyncio.to_thread(warm_up)
    yield


app = FastAPI(title="Paper search agent", lifespan=lifespan)


class ChatRequest(BaseModel):
    """Body of a chat request."""

    question: str
    thread_id: str | None = Field(default=None, max_length=64)


def new_state(question: str) -> dict[str, Any]:
    """Build the starting agent state for one user turn.

    Args:
        question: The user's question.

    Returns:
        A state dictionary with empty documents, logs and answer.
    """
    return {
        "question": question,
        "query": question,
        "messages": [{"role": "user", "content": question}],
        "documents": [],
        "grade": "",
        "iterations": 0,
        "tool_log": [],
        "answer": "",
    }


def describe(error: Exception) -> tuple[int, str]:
    """Turn an exception into a safe HTTP status and message.

    Internal details are never returned to the client.

    Args:
        error: The exception raised while running the agent.

    Returns:
        The HTTP status code and a short public message.
    """
    if isinstance(error, RateLimitError):
        return 429, "The model is rate limited. Please try again in a minute."
    if isinstance(error, APITimeoutError | APIConnectionError):
        return 503, "Could not reach the model. Please try again."
    return 500, "Something went wrong."


def sse(event: str, data: dict[str, Any]) -> str:
    """Format one Server-Sent Event.

    Args:
        event: The event name.
        data: The JSON-serialisable payload.

    Returns:
        The event as text, ending with a blank line.
    """
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def status_after(node: str, update: dict[str, Any], iterations: int) -> str | None:
    """Describe what the agent does after a node finishes.

    Args:
        node: The node that just finished.
        update: The state changes that node returned.
        iterations: How many searches have been made so far.

    Returns:
        A status message for the client, or None if there is nothing to say.
    """
    if node == "retrieve":
        return "Grading retrieved documents..."
    if node == "grade_documents":
        if update["grade"] == "relevant":
            return "Writing the answer..."
        if iterations >= MAX_ITERATIONS:
            return "Nothing relevant found. Preparing a fallback answer..."
        return "Documents not relevant. Rewriting query..."
    if node == "rewrite_query":
        return f"Searching with: {update['query']}"
    return None


async def prepare(
    graph: Any, request: ChatRequest
) -> tuple[str, dict[str, Any], bool, str | None]:
    """Resolve the thread, check whether it is new, and run the guardrails.

    Args:
        graph: The compiled agent.
        request: The incoming chat request.

    Returns:
        The thread id, the graph config, whether this is the first turn, and a
        rejection message (None if the question is allowed).
    """
    thread_id = request.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
    snapshot = await graph.aget_state(config)
    first_turn = not snapshot.values.get("messages")
    blocked = await asyncio.to_thread(check_query, request.question, first_turn)
    return thread_id, config, first_turn, blocked


@app.get("/api/health")
async def health() -> dict[str, str]:
    """Report that the service is running.

    Returns:
        A dictionary with the status ``ok``.
    """
    return {"status": "ok"}


@app.post("/api/chat")
async def chat(request: ChatRequest, graph: Any = Depends(get_graph)) -> dict[str, Any]:
    """Answer a question and return the full result in one response.

    Args:
        request: The question and optional thread id.
        graph: The agent, injected by FastAPI.

    Returns:
        The thread id, answer, sources, and the agent's step log.

    Raises:
        HTTPException: If the agent fails (429, 503 or 500).
    """
    thread_id, config, _, blocked = await prepare(graph, request)
    if blocked:
        return {
            "thread_id": thread_id,
            "answer": blocked,
            "blocked": True,
            "sources": [],
            "steps": [],
        }
    try:
        result = await graph.ainvoke(new_state(request.question), config)
    except Exception as error:
        log.exception("chat failed")
        status, message = describe(error)
        raise HTTPException(status_code=status, detail=message) from error
    sources = [{"title": d["title"], "arxiv": d["arxiv"]} for d in result["documents"]]
    return {
        "thread_id": thread_id,
        "answer": result["answer"],
        "blocked": False,
        "sources": sources,
        "steps": result["tool_log"],
    }


async def event_stream(graph: Any, request: ChatRequest) -> AsyncIterator[str]:
    """Run the agent and yield Server-Sent Events as it works.

    Args:
        graph: The compiled agent.
        request: The incoming chat request.

    Yields:
        ``start``, ``status``, ``token``, ``done`` and ``error`` events as text.
    """
    try:
        thread_id, config, first_turn, blocked = await prepare(graph, request)
        yield sse("start", {"thread_id": thread_id})
        if blocked:
            yield sse("done", {"answer": blocked, "blocked": True})
            return
        first_status = "Searching the papers..." if first_turn else "Rewriting query..."
        yield sse("status", {"message": first_status})
        iterations, answer = 0, ""
        async for mode, chunk in graph.astream(
            new_state(request.question), config, stream_mode=["updates", "custom"]
        ):
            if mode == "custom":
                yield sse("token", {"text": chunk["token"]})
                continue
            for node, update in chunk.items():
                iterations = update.get("iterations", iterations)
                if node in ("generate", "fallback"):
                    answer = update["answer"]
                message = status_after(node, update, iterations)
                if message:
                    yield sse("status", {"message": message})
        yield sse("done", {"answer": answer, "blocked": False})
    except Exception as error:
        log.exception("stream failed")
        yield sse("error", {"message": describe(error)[1]})


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest, graph: Any = Depends(get_graph)) -> StreamingResponse:
    """Answer a question as a stream of Server-Sent Events.

    Args:
        request: The question and optional thread id.
        graph: The agent, injected by FastAPI.

    Returns:
        A `text/event-stream` response.
    """
    return StreamingResponse(
        event_stream(graph, request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
