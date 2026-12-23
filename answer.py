"""Step 3: let a local LLM answer from the chunks that were found.

Usage: python3 answer.py "how do I undo the last commit"
"""
import json
import os
import re
import sys
import urllib.request

from search import Searcher

URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
NOT_FOUND = "Not found in the book."

RULES = f"""You answer questions about Git using only the numbered passages you are given.
After each fact, write the passage number in square brackets, like [2].
If the passages do not contain the answer, reply exactly: {NOT_FOUND}
Keep the answer short. Copy commands exactly."""


def build_prompt(question, chunks):
    passages = "\n\n".join(f"[{n}]\n{c['text']}" for n, c in enumerate(chunks, start=1))
    return f"Passages:\n\n{passages}\n\nQuestion: {question}"


def ask_llm(question, chunks):
    body = {
        "model": LLM,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 4096},
        "messages": [{"role": "system", "content": RULES},
                     {"role": "user", "content": build_prompt(question, chunks)}],
    }
    request = urllib.request.Request(URL + "/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["message"]["content"].strip()


def cited_pages(text, chunks):
    """Turn [1], [2] into page numbers. The LLM never writes a page number itself."""
    numbers = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    return sorted({chunks[n - 1]["page"] for n in numbers if 1 <= n <= len(chunks)})


def answer(question, searcher):
    """Return (answer or None, cited pages, chunks). None means Ollama did not answer."""
    chunks = searcher.search(question)
    try:
        text = ask_llm(question, chunks)
    except OSError:                  # not running, model missing or too slow
        return None, [], chunks
    return text, cited_pages(text, chunks), chunks


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    text, pages, chunks = answer(sys.argv[1], Searcher())
    if text is None:
        print("Ollama did not answer, so here are the passages that were found:\n")
        for chunk in chunks:
            print(f"--- Page {chunk['page']} ---\n{chunk['text']}\n")
    else:
        print(text)
        if pages:
            print("\nSource: Pro Git, page", ", ".join(map(str, pages)))
