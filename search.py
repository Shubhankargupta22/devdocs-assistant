"""Step 2: find the best chunks for a question.

Usage: python3 search.py "how do I undo the last commit"
"""
import json
import math
import re
import sys
from collections import Counter

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
STOPWORDS = set("a an and are as at be by can do does for from how i in is it my of on "
                "or that the this to what when which with you your".split())


def tokenize(text):
    """Lowercase words. Options such as --soft stay in one piece."""
    words = re.findall(r"-{0,2}[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower())
    return [w for w in words if w not in STOPWORDS]


class BM25:
    """Keyword search: rare words count more, and long chunks get no unfair advantage."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(texts)
        self.k1, self.b = k1, b
        found_in = Counter(word for c in self.counts for word in c)
        self.idf = {word: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5))
                    for word, n in found_in.items()}

    def scores(self, question):
        result = np.zeros(len(self.counts))
        for word in set(tokenize(question)):
            if word not in self.idf:
                continue
            for i, counts in enumerate(self.counts):
                n = counts[word]
                if n:
                    norm = 1 - self.b + self.b * self.lengths[i] / self.average
                    result[i] += self.idf[word] * n * (self.k1 + 1) / (n + self.k1 * norm)
        return result


class Searcher:
    def __init__(self):
        from fastembed import TextEmbedding
        with open("chunks.json", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.vectors = np.load("vectors.npy")
        self.bm25 = BM25([c["text"] for c in self.chunks])
        self.model = TextEmbedding(MODEL)

    def keyword(self, question):
        """Chunk numbers, best first. Chunks with no matching word are left out."""
        scores = self.bm25.scores(question)
        return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]

    def embedding(self, question):
        """Chunk numbers, best first, by cosine similarity."""
        vector = np.array(next(iter(self.model.query_embed(question))))
        scores = self.vectors @ (vector / np.linalg.norm(vector))
        return [int(i) for i in np.argsort(-scores, kind="stable")]

    def hybrid(self, question, depth=50, k=60):
        """Join both lists with Reciprocal Rank Fusion: each list gives 1 / (k + rank)."""
        points = Counter()
        for ranking in (self.keyword(question), self.embedding(question)):
            for rank, i in enumerate(ranking[:depth], start=1):
                points[i] += 1 / (k + rank)
        return [i for i, _ in points.most_common()]

    def search(self, question, method="hybrid", top=5):
        ranking = getattr(self, method)(question)
        return [self.chunks[i] for i in ranking[:top]]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for chunk in Searcher().search(sys.argv[1]):
        print(f"--- Page {chunk['page']} ---\n{chunk['text']}\n")
