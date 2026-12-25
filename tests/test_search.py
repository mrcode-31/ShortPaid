"""Rulebook questions, everyday topics and questions about an uploaded policy, with the trained models."""
import json
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from shortpaid import minilm, rag, search, verdict

ON = date(2026, 12, 1)


@lru_cache
def index():
    return rag.Index(minilm.Embedder(), rerank=minilm.Reranker("reranker"), ranker=minilm.Reranker("ranker"))


@pytest.mark.parametrize("question, entry", [
    ("The bill is final but the insurer has not cleared it for five hours", "irdai-2024-discharge"),
    ("Can my advocate appear before the Ombudsman for me?", "ombudsman-lawyer"),
    ("They pay late. Do I get interest?", "irdai-2024-interest"),
])
def test_everyday_questions_find_their_rule(question, entry):
    a = index().answer(question, ON)
    assert not a["refused"] and a["citations"][0]["id"] == entry


@pytest.mark.parametrize("question", ["How do I repair a leaking tap?", "Which mutual fund should I buy?", "Is OPD covered?"])
def test_questions_outside_the_rulebook_are_refused(question):
    assert index().answer(question, ON)["refused"]


def test_a_withdrawn_rule_is_never_returned():
    hits = index().search("Can medicines be cut because of my room?", ON, k=12)
    assert hits and not [h["id"] for h in hits if h["id"].startswith("irdai-2020")]


POLICY = ["We shall not pay for any pre-existing disease until 36 months of continuous cover have elapsed since the start of the first policy.",
          "Dental treatment or surgery of any kind is excluded unless it follows an accident and needs hospitalisation.",
          "Ambulance charges are paid up to Rs. 2,000 for each hospitalisation.",
          "Expenses for childbirth, including caesarean section, are not payable under this policy.",
          "The policy may be cancelled by giving 15 days' written notice, and the premium is refunded on a short period scale.",
          "All disputes about the amount to be paid shall be referred to a sole arbitrator."]


@pytest.mark.parametrize("question, page", [("Will they pay for a C-section?", 4), ("I already have diabetes, when does cover for it start?", 1), ("Can I get a root canal done on this policy?", 2)])
def test_a_policy_answers_in_its_own_words(question, page):
    a = search.ask(question, [("A", [{"page": i + 1, "text": t} for i, t in enumerate(POLICY)])], index().embed, index().rerank, topics=index().topics, ranker=index().ranker)[0]
    assert a["found"] and a["hits"][0]["page"] == page


def test_a_question_about_a_meaning_is_told_from_a_question_about_a_rule():
    for q in ("What is a co-payment clause?", "What does cashless mean?", "What are deductibles?", "What is meant by donor expenses?"):
        assert search.MEANING.search(q), q
    for q in ("What is the waiting period for hernia?", "What is covered?", "Is there a co-payment?", "What are the main exclusions?"):
        assert not search.MEANING.search(q), q


def test_a_policy_says_nothing_about_other_things():
    a = search.ask("Will you repair my car?", [("A", [{"page": 1, "text": t} for t in POLICY])], index().embed, index().rerank, topics=index().topics, ranker=index().ranker)[0]
    assert a == {"name": "A", "found": False, "hits": []}


def test_an_unsure_search_offers_the_closest_clause_without_calling_it_an_answer(monkeypatch):
    strict = search.Line("policy")
    strict.cut = 1.1
    monkeypatch.setattr(search, "weights", lambda: strict)
    a = search.ask("Can I get a root canal done on this policy?", [("A", [{"page": i + 1, "text": t} for i, t in enumerate(POLICY)])], index().embed, index().rerank, topics=index().topics, ranker=index().ranker)[0]
    assert not a["found"] and a["hits"] == [] and a["maybe"]["page"] == 2


@pytest.mark.parametrize("said, pages", [(2, "second"), (0, None), (99, "learned")])
def test_a_language_model_may_pick_the_clause_but_not_invent_one(said, pages):
    class Fake:
        def json(self, system, messages, schema):
            self.saw = messages[0]["content"]
            return {"extract": said}
    fake, passages = Fake(), [{"page": i + 1, "text": t} for i, t in enumerate(POLICY)]
    how = dict(topics=index().topics, ranker=index().ranker)
    plain = search.ask("Will they pay for a C-section? Mail me at a@b.co", [("A", passages)], index().embed, index().rerank, **how)[0]
    a = search.ask("Will they pay for a C-section? Mail me at a@b.co", [("A", passages)], index().embed, index().rerank, llm=fake, **how)[0]
    assert "a@b.co" not in fake.saw
    if pages is None:
        assert not a["found"] and a["hits"] == []
    elif pages == "learned":
        assert a == plain
    else:
        assert a["found"] and a["hits"][0]["page"] != plain["hits"][0]["page"] and f'<extract number="2">{POLICY[a["hits"][0]["page"] - 1]}' in fake.saw


def test_every_entry_has_sample_questions_and_every_topic_a_clause():
    data = Path(rag.CORPUS).parent
    docs = [json.loads(x) for x in rag.CORPUS.read_text().splitlines()]
    assert all(len(d["asks"]) >= 2 for d in docs) and len({d["id"] for d in docs}) == len(docs)
    topics = [json.loads(x) for x in (data / "everyday_questions.jsonl").read_text().splitlines()]
    assert all(t["asks"] and (t.get("off") or t["clause"]) for t in topics)


def test_the_weigher_reads_its_file():
    w = verdict.load()
    p = w([np.zeros(len(verdict.NAMES)), np.ones(len(verdict.NAMES))])
    assert len(w.weights) == len(verdict.NAMES) and ((0 <= p) & (p <= 1)).all()
