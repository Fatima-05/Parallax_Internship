"""Print the answer and passages for chosen cases from the evaluation report."""

import json
import sys

cases = json.load(open("reports/eval_report.json"))["cases"]
for number in sys.argv[1:]:
    case = next(c for c in cases if c["id"] == int(number))
    print(f"\n=== Case {case['id']}: {case['question']} (supported={case['supported']}) ===")
    print("\nANSWER:\n" + case["answer"])
    print("\nPASSAGES:")
    for passage in case["passages"]:
        print(f"- {passage['title']}: {passage['text']}")
