"""Run questions.json against the running service and print a score.

    python evaluate.py [--url http://localhost:8000] [--questions questions.json]

A question passes if answerable matches, and for answerable ones, the first
source is the expected document and all numbers from the expected answer show up.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request

NUMBER_PATTERN = re.compile(r"\d+(?:[:.,]\d+)?")


def find_numbers(text: str) -> set[str]:
    return {number.replace(",", "") for number in NUMBER_PATTERN.findall(text)}


def key_numbers(expected_answer: str) -> set[str]:
    # The expected answers sometimes have extra info in brackets or a "Note:".
    # We ignore those parts and only check the main numbers.
    main_part = re.sub(r"\(.*?\)", "", expected_answer)
    main_part = main_part.split("Note:")[0]
    return find_numbers(main_part)


def ask(url: str, question: str) -> dict:
    request = urllib.request.Request(
        f"{url}/ask",
        data=json.dumps({"question": question}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--questions", default="questions.json")
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8") as file:
        questions = json.load(file)

    passed = 0
    for test in questions:
        result = ask(args.url, test["question"])
        sources = [source["document"] for source in result.get("sources", [])]

        checks = {"answerable": result.get("answerable") == test["answerable"]}
        if test["answerable"]:
            checks["source"] = len(sources) > 0 and sources[0] == test["source_document"]
            answer_numbers = find_numbers(result.get("answer", ""))
            checks["facts"] = key_numbers(test["expected_answer"]).issubset(answer_numbers)

        ok = all(checks.values())
        if ok:
            passed += 1

        print(f"{'PASS' if ok else 'FAIL'}  {test['id']} [{test['language']}] {test['question_in_english']}")
        print(f"      answer:   {result.get('answer')}")
        print(f"      expected: {test['expected_answer']}")
        print(f"      sources:  {sources[:3]}  (expected {test['source_document']})")
        if not ok:
            failed = [name for name, passed_check in checks.items() if not passed_check]
            print(f"      failed:   {failed}")
        print()

    print(f"Score: {passed}/{len(questions)}")
    return 0 if passed == len(questions) else 1


if __name__ == "__main__":
    sys.exit(main())
