"""From everyday words to policy words.

People ask "will they pay for a C-section?", policies say "maternity expenses". Each topic in data/everyday_questions.jsonl
has sample questions and the same question in a policy's own language. The nearest topics tell the search what to look for,
and questions about cars, taxes or the weather land on a topic that has no answer here."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


class Topics:
    def __init__(self, embed, path=DATA / "everyday_questions.jsonl"):
        self.items = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
        asks = [(i, a) for i, t in enumerate(self.items) for a in t["asks"] + ([] if t.get("off") else [f"What does the policy say about {t['topic']}?", f"Is there a {t['topic']}?"])]
        self.embed = embed
        self.of, self.asks = np.array([i for i, _ in asks]), embed([a for _, a in asks])
        self.clauses = embed([t.get("clause", t["asks"][0]) for t in self.items])
        self.elsewhere = np.array([not t.get("rules") for t in self.items])        # topics on which the rules library has nothing to say
        self.words = [re.compile(t["words"], re.I) if t.get("words") else None for t in self.items]

    def scores(self, question: str, q: np.ndarray, hide=False):
        best, sim = np.full(len(self.items), -1.), self.asks @ q
        if hide:
            sim[sim > .999] = -1
        np.maximum.at(best, self.of, sim)
        return best + .5 * (self.clauses @ q) + .1 * np.array([bool(w and w.search(question)) for w in self.words])

    def words_for(self, i):
        return self.items[i].get("clause") or f"Not about health insurance: {self.items[i]['asks'][0]}"

    def shown(self, i, leave_out=None):
        """A topic as the larger reranker reads it: the policy's wording and up to twelve sample questions."""
        return " ".join([self.words_for(i), *[a for a in self.items[i]["asks"] if a != leave_out][:12]])

    def nearest(self, question: str, q: np.ndarray, n=2, hide=False, read=None):
        """[(topic index, score)]: closest sample question, how close the policy's wording of it is, and shared words.
        `read` is (small reranker, large reranker); with it the eight closest topics are read next to the question.
        `hide` leaves out the question itself when it is one of the samples, for training."""
        score = self.scores(question, q, hide)
        if read:
            top = [int(i) for i in np.argsort(-score)[:8]]
            z = score[top] + .05 * np.asarray(read[0](question, [self.words_for(i) for i in top])) + .15 * np.asarray(read[1](question, [self.shown(i, question if hide else None) for i in top]))
            return [(top[k], float(z[k])) for k in np.argsort(-z)[:n]]
        return [(int(i), float(score[i])) for i in np.argsort(-score)[:n]]


class Line:
    """A logistic regression stored as plain numbers in data/search_weights.json, trained by scripts/train_search.py."""

    def __init__(self, name, path=DATA / "search_weights.json"):
        d = json.loads(Path(path).read_text())[name]
        self.mean, self.scale, self.w, self.b, self.cut = np.array(d["mean"]), np.array(d["scale"]), np.array(d["weights"]), d["bias"], d["cut"]

    def __call__(self, x):
        return 1 / (1 + np.exp(-((np.asarray(x, float) - self.mean) / self.scale @ self.w + self.b)))
