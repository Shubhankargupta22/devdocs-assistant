"""Step 1: read the PDF, cut it into chunks and save an embedding for each chunk.

Usage: python3 ingest.py
"""
import json

import numpy as np
from fastembed import TextEmbedding
from pypdf import PdfReader

PDF = "progit.pdf"
MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 800      # characters
OVERLAP_LINES = 2     # lines repeated at the start of the next chunk


def read_pages(path):
    """Return a list of (printed page number, text)."""
    reader = PdfReader(path)
    labels = reader.page_labels      # the numbers printed in the book: i, ii, 1, 2...

    # The index at the end is only a word list, so stop before it
    end = len(reader.pages)
    for item in reader.outline:
        if not isinstance(item, list) and item.title == "Index":
            end = reader.get_destination_page_number(item)

    pages = []
    for i in range(end):
        if not labels[i].isdigit():  # title page and table of contents
            continue
        lines = reader.pages[i].extract_text().splitlines()
        if lines and lines[-1].strip() == labels[i]:
            lines.pop()              # the printed page number itself
        pages.append((int(labels[i]), "\n".join(lines)))
    return pages


def split_page(text):
    """Cut one page into chunks of about CHUNK_SIZE characters."""
    chunks, current = [], []
    for line in text.splitlines():
        if current and len("\n".join(current + [line])) > CHUNK_SIZE:
            chunks.append("\n".join(current))
            current = current[-OVERLAP_LINES:]
        current.append(line)
    if "".join(current).strip():
        chunks.append("\n".join(current))
    return chunks


def make_chunks(pages):
    return [{"page": number, "text": chunk}
            for number, text in pages for chunk in split_page(text)]


def main():
    chunks = make_chunks(read_pages(PDF))
    print(f"{len(chunks)} chunks. Creating embeddings, this can take a few minutes...")

    model = TextEmbedding(MODEL)
    vectors = np.array(list(model.embed([c["text"] for c in chunks])), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    np.save("vectors.npy", vectors)
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    print("Saved chunks.json and vectors.npy")


if __name__ == "__main__":
    main()
