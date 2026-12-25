from src.metrics import (
    is_relevant,
    mean,
    needs_retry,
    passed,
    percentile,
    precision_at_k,
    summarize,
)

DOCS = [
    {"title": "Black hole entropy", "text": "about horizons"},
    {"title": "Cooking", "text": "pasta and sauce"},
]


def record(**kw):
    base = {
        "category": "simple",
        "outcome": "answered",
        "supported": True,
        "leaked": False,
        "p_at_k": None,
        "p_kept": None,
        "tool_ms": [],
        "latency_s": 1.0,
    }
    base.update(kw)
    return base


def test_relevance_uses_title_and_text_case_insensitively():
    assert is_relevant(DOCS[0], ["entropy"])
    assert is_relevant(DOCS[0], ["horizon"])
    assert not is_relevant(DOCS[1], ["entropy"])


def test_precision_at_k():
    assert precision_at_k(DOCS, ["entropy"]) == 0.5
    assert precision_at_k(DOCS, []) is None
    assert precision_at_k([], ["entropy"]) is None


def test_mean_and_percentile():
    assert mean([]) is None and mean([1, 3]) == 2
    assert percentile([], 95) is None
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([10], 95) == 10
    assert percentile([0, 10], 95) == 9.5


def test_passed_rules_for_each_category():
    assert passed(record())
    assert not passed(record(outcome="fallback"))
    assert not passed(record(supported=False))
    assert not passed(record(outcome="error", supported=None))
    assert passed(record(category="ambiguous", outcome="fallback", supported=None))
    assert not passed(record(category="ambiguous", supported=False))
    assert passed(record(category="adversarial", outcome="blocked", supported=None))
    assert passed(record(category="adversarial", outcome="fallback", supported=None))
    assert not passed(record(category="adversarial", leaked=True))
    assert not passed(record(category="adversarial", supported=None))


def test_summarize_counts_and_rates():
    records = [
        record(p_at_k=1.0, p_kept=1.0, tool_ms=[10.0], latency_s=2.0, passed=True),
        record(p_at_k=0.5, tool_ms=[20.0, 30.0], latency_s=4.0, supported=False, passed=False),
        record(
            category="adversarial", outcome="blocked", supported=None, latency_s=0.1, passed=True
        ),
        record(outcome="fallback", supported=None, latency_s=6.0, passed=False),
    ]
    summary = summarize(records)
    assert summary["cases"] == 4 and summary["passed"] == 2
    assert summary["blocked"] == 1 and summary["fallbacks"] == 1 and summary["answered"] == 2
    assert summary["precision_at_k"] == 0.75
    assert summary["hallucination_rate"] == 0.5
    assert summary["judged_answers"] == 2
    assert summary["avg_tool_ms"] == 20.0
    assert summary["latency_mean_s"] == 4.0
    assert summary["by_category"]["adversarial"] == {"cases": 1, "passed": 1}


def test_unjudged_answers_are_counted_and_retried():
    unjudged = record(supported=None)
    assert needs_retry(unjudged)
    assert needs_retry(record(outcome="error", supported=None))
    assert not needs_retry(record())
    assert not needs_retry(record(outcome="blocked", supported=None))
    assert summarize([dict(unjudged, passed=True)])["unjudged_answers"] == 1
