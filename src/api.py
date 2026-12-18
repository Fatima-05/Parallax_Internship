import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from groq import APIConnectionError, APITimeoutError, RateLimitError
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field

from src.graph import MAX_ITERATIONS, build_graph
from src.guardrails import check_query

log = logging.getLogger("api")
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph(MemorySaver())
    return _graph


def warm_up():
    import torch  # noqa: F401  (import order matters on Windows)
    import chromadb  # noqa: F401
    from src.tools import store
    store()


@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(warm_up)
    yield


app = FastAPI(title="Paper search agent", lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str
    thread_id: str | None = Field(default=None, max_length=64)


def new_state(question):
    return {"question": question, "query": question,
            "messages": [{"role": "user", "content": question}],
            "documents": [], "grade": "", "iterations": 0, "tool_log": [], "answer": ""}


def describe(error):
    if isinstance(error, RateLimitError):
        return 429, "The model is rate limited. Please try again in a minute."
    if isinstance(error, (APITimeoutError, APIConnectionError)):
        return 503, "Could not reach the model. Please try again."
    return 500, "Something went wrong."


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def status_after(node, update, iterations):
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


async def prepare(graph, request):
    thread_id = request.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
    snapshot = await graph.aget_state(config)
    first_turn = not snapshot.values.get("messages")
    blocked = await asyncio.to_thread(check_query, request.question, first_turn)
    return thread_id, config, first_turn, blocked


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/chat")
async def chat(request: ChatRequest, graph=Depends(get_graph)):
    thread_id, config, _, blocked = await prepare(graph, request)
    if blocked:
        return {"thread_id": thread_id, "answer": blocked, "blocked": True, "sources": [], "steps": []}
    try:
        result = await graph.ainvoke(new_state(request.question), config)
    except Exception as e:
        log.exception("chat failed")
        status, message = describe(e)
        raise HTTPException(status_code=status, detail=message)
    sources = [{"title": d["title"], "arxiv": d["arxiv"]} for d in result["documents"]]
    return {"thread_id": thread_id, "answer": result["answer"], "blocked": False,
            "sources": sources, "steps": result["tool_log"]}


async def event_stream(graph, request):
    try:
        thread_id, config, first_turn, blocked = await prepare(graph, request)
        yield sse("start", {"thread_id": thread_id})
        if blocked:
            yield sse("done", {"answer": blocked, "blocked": True})
            return
        yield sse("status", {"message": "Searching the papers..." if first_turn else "Rewriting query..."})
        iterations, answer = 0, ""
        async for mode, chunk in graph.astream(new_state(request.question), config,
                                               stream_mode=["updates", "custom"]):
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
    except Exception as e:
        log.exception("stream failed")
        yield sse("error", {"message": describe(e)[1]})


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest, graph=Depends(get_graph)):
    return StreamingResponse(event_stream(graph, request), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})