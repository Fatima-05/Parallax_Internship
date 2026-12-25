import pytest
from langgraph.checkpoint.memory import MemorySaver

import src.graph as graph_module
from src.graph import MAX_ITERATIONS, build_graph

DOCS = [{"title": "Paper A", "arxiv": "0704.0001", "text": "about black holes", "score": 0.7}]
RELEVANT = '{"relevant": [1]}'
NONE_RELEVANT = '{"relevant": []}'


def run(graph, question, thread="t1"):
    state = {
        "question": question,
        "query": question,
        "messages": [{"role": "user", "content": question}],
        "documents": [],
        "grade": "",
        "iterations": 0,
        "tool_log": [],
        "answer": "",
    }
    return graph.invoke(state, {"configurable": {"thread_id": thread}})


@pytest.fixture
def setup(monkeypatch):
    def install(replies):
        queries = []
        replies = iter(replies)
        monkeypatch.setattr(
            graph_module, "retrieve", lambda q, k=5: queries.append(q) or list(DOCS)
        )
        monkeypatch.setattr(graph_module, "ask_llm", lambda messages, **kw: next(replies))
        return build_graph(MemorySaver()), queries

    return install


def test_relevant_documents_go_straight_to_generate(setup):
    graph, queries = setup([RELEVANT, "The answer."])
    state = run(graph, "black holes?")
    assert state["answer"] == "The answer."
    assert state["iterations"] == 1
    assert len(queries) == 1


def test_poor_retrieval_rewrites_the_query_and_retries(setup):
    graph, queries = setup([NONE_RELEVANT, "better query", RELEVANT, "The answer."])
    state = run(graph, "what about it?")
    assert queries == ["what about it?", "better query"]
    assert state["iterations"] == 2
    assert state["answer"] == "The answer."


def test_gives_up_after_max_iterations(setup):
    graph, queries = setup(
        [NONE_RELEVANT, "query two", NONE_RELEVANT, "query three", NONE_RELEVANT]
    )
    state = run(graph, "unanswerable")
    assert len(queries) == MAX_ITERATIONS
    assert state["iterations"] == MAX_ITERATIONS
    assert "couldn't find" in state["answer"]


def test_unreadable_grader_reply_falls_back_to_scores(setup):
    graph, _ = setup(["not json at all", "The answer."])
    state = run(graph, "black holes?")
    assert state["grade"] == "relevant"


def test_memory_keeps_history_within_a_thread(setup):
    graph, _ = setup([RELEVANT, "First answer.", "rewritten", RELEVANT, "Second answer."])
    run(graph, "first question", "a")
    state = run(graph, "second question", "a")
    assert [m["content"] for m in state["messages"]] == [
        "first question",
        "First answer.",
        "second question",
        "Second answer.",
    ]


def test_threads_are_separate(setup):
    graph, _ = setup([RELEVANT, "A1", RELEVANT, "B1"])
    run(graph, "q1", "a")
    state = run(graph, "q2", "b")
    assert len(state["messages"]) == 2


def test_follow_up_question_is_rewritten_before_searching(setup):
    graph, queries = setup(
        [RELEVANT, "First answer.", "standalone query", RELEVANT, "Second answer."]
    )
    run(graph, "first question", "a")
    state = run(graph, "what about the second one?", "a")
    assert queries == ["first question", "standalone query"]
    assert state["iterations"] == 1
