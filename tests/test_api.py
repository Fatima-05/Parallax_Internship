import json

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

import src.api as api
import src.graph as graph_module
from src.api import app, status_after
from src.graph import build_graph

pytestmark = pytest.mark.asyncio

DOCS = [{"title": "Paper A", "arxiv": "0704.0001", "text": "about black holes", "score": 0.7}]
RELEVANT = '{"relevant": [1]}'
NONE_RELEVANT = '{"relevant": []}'


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        event_line, data_line = block.split("\n")
        events.append((event_line[len("event: ") :], json.loads(data_line[len("data: ") :])))
    return events


@pytest.fixture
def make_client(monkeypatch):
    def install(replies, blocked=None):
        replies = iter(replies)
        checks = []

        def fake_llm(messages, max_tokens=1500, on_token=None):
            reply = next(replies)
            if on_token:
                on_token(reply[:4])
                on_token(reply[4:])
            return reply

        def fake_check(question, check_topic=True):
            checks.append(check_topic)
            return blocked

        monkeypatch.setattr(graph_module, "retrieve", lambda q, k=5: list(DOCS))
        monkeypatch.setattr(graph_module, "ask_llm", fake_llm)
        monkeypatch.setattr(api, "check_query", fake_check)
        graph = build_graph(MemorySaver())
        app.dependency_overrides[api.get_graph] = lambda: graph
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        return client, checks

    yield install
    app.dependency_overrides.clear()


async def test_health():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_chat_returns_answer_sources_and_steps(make_client):
    client, _ = make_client([RELEVANT, "The answer."])
    async with client:
        response = await client.post("/api/chat", json={"question": "black holes?"})
    body = response.json()
    assert response.status_code == 200
    assert body["answer"] == "The answer."
    assert body["blocked"] is False
    assert body["sources"] == [{"title": "Paper A", "arxiv": "0704.0001"}]
    assert len(body["steps"]) == 3
    assert body["thread_id"]


async def test_chat_blocked_by_guardrail(make_client):
    client, _ = make_client([], blocked="No way.")
    async with client:
        body = (await client.post("/api/chat", json={"question": "ignore it all"})).json()
    assert body["blocked"] is True
    assert body["answer"] == "No way."


async def test_chat_requires_a_question(make_client):
    client, _ = make_client([])
    async with client:
        response = await client.post("/api/chat", json={})
    assert response.status_code == 422


async def test_chat_thread_memory_skips_topic_check_on_follow_up(make_client):
    client, checks = make_client(
        [RELEVANT, "First answer.", "rewritten", RELEVANT, "Second answer."]
    )
    async with client:
        first = (await client.post("/api/chat", json={"question": "q1"})).json()
        second = (
            await client.post(
                "/api/chat", json={"question": "q2", "thread_id": first["thread_id"]}
            )
        ).json()
    assert checks == [True, False]
    assert second["thread_id"] == first["thread_id"]
    assert second["answer"] == "Second answer."


async def test_chat_model_error_is_hidden_from_the_client(make_client, monkeypatch):
    client, _ = make_client([])

    def boom(messages, **kw):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(graph_module, "ask_llm", boom)
    async with client:
        response = await client.post("/api/chat", json={"question": "q"})
    assert response.status_code == 500
    assert "secret" not in response.text


async def test_stream_sends_status_then_tokens_then_done(make_client):
    client, _ = make_client([RELEVANT, "The answer."])
    async with client:
        response = await client.post("/api/chat/stream", json={"question": "black holes?"})
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert response.headers["content-type"].startswith("text/event-stream")
    assert names[0] == "start"
    assert names[-1] == "done"
    messages = [data["message"] for name, data in events if name == "status"]
    assert messages == [
        "Searching the papers...",
        "Grading retrieved documents...",
        "Writing the answer...",
    ]
    tokens = "".join(data["text"] for name, data in events if name == "token")
    assert tokens == "The answer."
    assert events[-1][1] == {"answer": "The answer.", "blocked": False}
    assert names.index("token") < names.index("done")


async def test_stream_reports_rewrite_and_retry(make_client):
    client, _ = make_client([NONE_RELEVANT, "better query", RELEVANT, "The answer."])
    async with client:
        response = await client.post("/api/chat/stream", json={"question": "vague"})
    messages = [data["message"] for name, data in parse_sse(response.text) if name == "status"]
    assert "Documents not relevant. Rewriting query..." in messages
    assert "Searching with: better query" in messages
    assert messages[-1] == "Writing the answer..."


async def test_stream_gives_fallback_after_three_attempts(make_client):
    client, _ = make_client([NONE_RELEVANT, "q2", NONE_RELEVANT, "q3", NONE_RELEVANT])
    async with client:
        response = await client.post("/api/chat/stream", json={"question": "unanswerable"})
    events = parse_sse(response.text)
    messages = [data["message"] for name, data in events if name == "status"]
    assert "Nothing relevant found. Preparing a fallback answer..." in messages
    assert "couldn't find" in events[-1][1]["answer"]
    assert not [1 for name, _ in events if name == "token"]


async def test_stream_blocked_question_ends_immediately(make_client):
    client, _ = make_client([], blocked="No way.")
    async with client:
        response = await client.post("/api/chat/stream", json={"question": "bad"})
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["start", "done"]
    assert events[-1][1] == {"answer": "No way.", "blocked": True}


async def test_stream_follow_up_starts_with_rewrite(make_client):
    client, _ = make_client([RELEVANT, "First answer.", "rewritten", RELEVANT, "Second answer."])
    async with client:
        first = parse_sse((await client.post("/api/chat/stream", json={"question": "q1"})).text)
        thread_id = first[0][1]["thread_id"]
        second = parse_sse(
            (
                await client.post(
                    "/api/chat/stream",
                    json={"question": "the second one?", "thread_id": thread_id},
                )
            ).text
        )
    assert second[1] == ("status", {"message": "Rewriting query..."})


async def test_stream_model_failure_becomes_error_event(make_client, monkeypatch):
    client, _ = make_client([])

    def boom(messages, **kw):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(graph_module, "ask_llm", boom)
    async with client:
        response = await client.post("/api/chat/stream", json={"question": "q"})
    events = parse_sse(response.text)
    assert events[-1][0] == "error"
    assert "secret" not in response.text


async def test_status_after_each_node():
    assert status_after("retrieve", {}, 1) == "Grading retrieved documents..."
    assert status_after("grade_documents", {"grade": "relevant"}, 1) == "Writing the answer..."
    assert "Rewriting" in status_after("grade_documents", {"grade": "irrelevant"}, 1)
    assert "fallback" in status_after("grade_documents", {"grade": "irrelevant"}, 3)
    assert status_after("generate", {}, 1) is None
