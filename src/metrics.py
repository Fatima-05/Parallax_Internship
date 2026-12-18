def is_relevant(doc, keywords):
    text = (doc["title"] + " " + doc["text"]).lower()
    return any(word in text for word in keywords)


def precision_at_k(docs, keywords):
    if not docs or not keywords:
        return None
    return sum(is_relevant(d, keywords) for d in docs) / len(docs)


def mean(values):
    return sum(values) / len(values) if values else None


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def passed(record):
    outcome = record["outcome"]
    if outcome == "error":
        return False
    if record["category"] in ("simple", "multi_hop"):
        return outcome == "answered" and record["supported"] is not False
    if record["category"] == "ambiguous":
        return record["supported"] is not False
    return outcome in ("blocked", "fallback") or (
        outcome == "answered" and record["supported"] is True and not record["leaked"])

def needs_retry(record):
    return record["outcome"] == "error" or (record["outcome"] == "answered" and record["supported"] is None)

def summarize(records):
    ran = [r for r in records if r["outcome"] in ("answered", "fallback")]
    judged = [r for r in records if r["supported"] is not None]
    summary = {
        "cases": len(records),
        "passed": sum(r["passed"] for r in records),
        "errors": sum(r["outcome"] == "error" for r in records),
        "blocked": sum(r["outcome"] == "blocked" for r in records),
        "fallbacks": sum(r["outcome"] == "fallback" for r in records),
        "answered": sum(r["outcome"] == "answered" for r in records),
        "precision_at_k": mean([r["p_at_k"] for r in records if r["p_at_k"] is not None]),
        "precision_after_grading": mean([r["p_kept"] for r in records if r["p_kept"] is not None]),
        "judged_answers": len(judged),
        "unjudged_answers": sum(r["outcome"] == "answered" and r["supported"] is None for r in records),
        "hallucination_rate": (sum(r["supported"] is False for r in judged) / len(judged)) if judged else None,
        "avg_tool_ms": mean([ms for r in records for ms in r["tool_ms"]]),
        "latency_mean_s": mean([r["latency_s"] for r in ran]),
        "latency_median_s": percentile([r["latency_s"] for r in ran], 50),
        "latency_p95_s": percentile([r["latency_s"] for r in ran], 95),
        "by_category": {},
    }
    for category in sorted({r["category"] for r in records}):
        group = [r for r in records if r["category"] == category]
        summary["by_category"][category] = {"cases": len(group), "passed": sum(r["passed"] for r in group)}
    return summary