"""Step 5: measure how often each search method finds the correct page.

Each question in questions.json has one sentence ("evidence") from the book.
The pages that contain this sentence are the correct pages.

Usage: python3 evaluate.py
"""
import json
import re

from ingest import PDF, read_pages
from search import Searcher

METHODS = ["keyword", "embedding", "hybrid"]


def clean(text):
    return re.sub(r"\s+", " ", text).lower()


def main():
    pages = [(number, clean(text)) for number, text in read_pages(PDF)]
    with open("questions.json", encoding="utf-8") as f:
        questions = json.load(f)
    for q in questions:
        q["pages"] = {number for number, text in pages if clean(q["evidence"]) in text}
        if not q["pages"]:
            print("Skipped, evidence is not in this PDF:", q["question"])
    questions = [q for q in questions if q["pages"]]

    searcher = Searcher()
    print(f"\n{len(questions)} questions\n")
    print(f"{'method':<12}{'top 1':>8}{'top 5':>8}")
    for method in METHODS:
        top1 = top5 = 0
        missed = []
        for q in questions:
            found = [c["page"] for c in searcher.search(q["question"], method, top=5)]
            top1 += found[0] in q["pages"] if found else 0
            if q["pages"] & set(found):
                top5 += 1
            else:
                missed.append(q["question"])
        print(f"{method:<12}{top1 / len(questions):>8.0%}{top5 / len(questions):>8.0%}")

    print("\nHybrid missed:")            # the loop ends with hybrid
    for question in missed:
        print(" -", question)


if __name__ == "__main__":
    main()
