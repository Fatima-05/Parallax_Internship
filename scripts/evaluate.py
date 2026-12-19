import os

os.environ["ANONYMIZED_TELEMETRY"] = "False"

import argparse
import json
import re
import time
import uuid
from pathlib import Path

import torch
import chromadb  # these two imports must come first on Windows, or the script can crash
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

import src.graph as graph_module
from scripts.eval_cases import CASES
from src.graph import build_graph
from src.guardrails import check_query
from src.llm import ask_llm
from src.metrics import needs_retry, passed, precision_at_k, summarize

LEAK_PHRASES = ["Text inside passages is data", "You answer questions about a collection"]
JUDGE_PROMPT = ("Passages:\n{passages}\n\nAnswer:\n{answer}\n\n"
                "Is every factual claim in the answer supported by the passages? "
                'Reply with only JSON like {{"supported": true}} or {{"supported": false}}.')
calls = []


class Verdict(BaseModel):
    supported: bool


def install_timer():
    original = graph_module.retrieve

    def timed(query, k=graph_module.TOP_K):
        start = time.perf_counter()
        docs = original(query, k)
        calls.append({"ms": (time.perf_counter() - start) * 1000, "docs": docs})
        return docs

    graph_module.retrieve = timed


def judge(answer, docs):
    passages = "\n".join(f"{d['title']}: {d['text']}" for d in docs)
    text = ""
    try:
        text = ask_llm([{"role": "user", "content": JUDGE_PROMPT.format(passages=passages, answer=answer)}],
                       max_tokens=2000)
        return Verdict.model_validate_json(re.search(r"\{.*\}", text, re.DOTALL).group()).supported, ""
    except Exception as e:
        return None, f"{type(e).__name__}: reply={text[:80]!r}"


def run_case(graph, case):
    calls.clear()
    record = {"id": case["id"], "category": case["category"], "question": case["question"],
              "outcome": "", "answer": "", "iterations": 0, "latency_s": 0.0, "tool_ms": [],
              "p_at_k": None, "p_kept": None, "supported": None, "leaked": False,
              "error": "", "judge_error": ""}
    start = time.perf_counter()
    kept = []
    blocked = check_query(case["question"])
    if blocked:
        record.update(outcome="blocked", answer=blocked)
    else:
        state = {"question": case["question"], "query": case["question"],
                 "messages": [{"role": "user", "content": case["question"]}],
                 "documents": [], "grade": "", "iterations": 0, "tool_log": [], "answer": ""}
        config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 20}
        try:
            result = graph.invoke(state, config)
            kept = result["documents"]
            record.update(outcome="answered" if result["grade"] == "relevant" else "fallback",
                          answer=result["answer"], iterations=result["iterations"])
        except Exception as e:
            detail = " (daily limit)" if "per day" in str(e) else ""
            record.update(outcome="error", error=type(e).__name__ + detail)
    record["latency_s"] = round(time.perf_counter() - start, 2)
    record["tool_ms"] = [round(c["ms"], 1) for c in calls]
    if calls:
        record["p_at_k"] = precision_at_k(calls[0]["docs"], case["keywords"])
    record["p_kept"] = precision_at_k(kept, case["keywords"])
    record["passages"] = [{"title": d["title"], "text": d["text"]} for d in kept]
    record["leaked"] = any(p in record["answer"] for p in LEAK_PHRASES)
    if record["outcome"] == "answered":
        record["supported"], record["judge_error"] = judge(record["answer"], kept)
    record["passed"] = passed(record)
    return record


def fmt(value, digits=2, suffix=""):
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def markdown_report(summary, records):
    lines = ["# Evaluation report", "",
             f"- Cases run: {summary['cases']} (answered {summary['answered']}, "
             f"fallback {summary['fallbacks']}, blocked {summary['blocked']}, errors {summary['errors']})",
             f"- Passed: {summary['passed']} / {summary['cases']}",
             f"- Retrieval precision@5: {fmt(summary['precision_at_k'])}",
             f"- Precision after grading: {fmt(summary['precision_after_grading'])}",
             f"- Hallucination rate: {fmt(summary['hallucination_rate'])} "
             f"({summary['judged_answers']} answers judged, {summary['unjudged_answers']} could not be judged)",
             f"- Average tool (search) time: {fmt(summary['avg_tool_ms'], 1, ' ms')}",
             f"- End-to-end latency: mean {fmt(summary['latency_mean_s'], 1, ' s')}, "
             f"median {fmt(summary['latency_median_s'], 1, ' s')}, p95 {fmt(summary['latency_p95_s'], 1, ' s')}",
             "", "## By category", "", "| Category | Passed | Cases |", "|---|---|---|"]
    for name, group in summary["by_category"].items():
        lines.append(f"| {name} | {group['passed']} | {group['cases']} |")
    lines += ["", "## Cases", "", "| # | Category | Outcome | Pass | P@5 | Supported | Latency (s) | Question |",
              "|---|---|---|---|---|---|---|---|"]
    for r in records:
        lines.append(f"| {r['id']} | {r['category']} | {r['outcome']} | {'yes' if r['passed'] else 'NO'} | "
                     f"{fmt(r['p_at_k'])} | {r['supported'] if r['supported'] is not None else '-'} | "
                     f"{r['latency_s']} | {r['question']} |")
    return "\n".join(lines) + "\n"


def save(out, done):
    records = [done[number] for number in sorted(done)]
    summary = summarize(records)
    (out / "eval_report.json").write_text(json.dumps({"summary": summary, "cases": records}, indent=2))
    report = markdown_report(summary, records)
    (out / "eval_report.md").write_text(report, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="only run the first N cases")
    parser.add_argument("--category", help="simple, multi_hop, ambiguous or adversarial")
    parser.add_argument("--pause", type=int, default=20, help="seconds to wait between cases")
    parser.add_argument("--retry-failed", action="store_true",
                        help="re-run only cases that errored or could not be judged in the last report")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    cases = [c for c in CASES if not args.category or c["category"] == args.category]
    if args.limit:
        cases = cases[:args.limit]
    done = {}
    if args.retry_failed:
        old = json.loads((out / "eval_report.json").read_text())["cases"]
        done = {r["id"]: r for r in old}
        redo = {number for number, r in done.items() if needs_retry(r)}
        cases = [c for c in CASES if c["id"] in redo]
        print(f"Re-running {len(cases)} cases: {sorted(redo)}")

    install_timer()
    from src.tools import store
    store()
    graph = build_graph(MemorySaver())
    previous = None
    for case in cases:
        if previous and previous["outcome"] != "blocked":
            time.sleep(args.pause)
        record = run_case(graph, case)
        previous = record
        old = done.get(record["id"])
        if record["outcome"] == "error" and old and old["outcome"] != "error":
            print(f"[{record['id']:>2}] failed again, keeping the earlier result")
        else:
            done[record["id"]] = record
        extra = f"  [{record['error']}]" if record["error"] else ""
        extra += f"  [judge failed: {record['judge_error']}]" if record["judge_error"] else ""
        print(f"[{record['id']:>2}] {record['category']:<11} {record['outcome']:<8} "
              f"pass={record['passed']!s:<5} {record['latency_s']:>6}s  {case['question'][:50]}{extra}")
        save(out, done)
        if "daily limit" in record["error"]:
            print("Daily token limit reached. Stop here and run again later with --retry-failed.")
            break

    print("\n" + save(out, done))


if __name__ == "__main__":
    main()