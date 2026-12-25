"""Retrieval and refusal results on the practice questions. Pass --llm to also test generated answers with the configured model.
The app remembers these questions, so each one is hidden from it while it is asked."""
import json, pathlib, sys, time
from functools import lru_cache, partial
from datetime import date
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from shortpaid import llm as M, minilm, rag  # noqa: E402
Q = [json.loads(x) for x in (ROOT / "data/rag_questions.jsonl").read_text().splitlines()]
E = minilm.Embedder()
small, large = minilm.Reranker("reranker"), minilm.Reranker("ranker")
plain, reranked, ix = rag.Index(E), rag.Index(E, rerank=small, learned=False), rag.Index(E, rerank=small, ranker=large)
_look = lru_cache(None)(partial(ix.search, k=5, hide=True))
ix.search = lambda q, on=None, insurer=None, k=5: _look(q, on, insurer=insurer)[:k]
model = M.default() if "--llm" in sys.argv else None
METHODS = {"keyword only": (plain, dict(mode="bm25")), "vector only": (plain, dict(mode="dense")), "hybrid": (plain, {}), "hybrid + fine-tuned reranker": (reranked, {}),
           "the same, no date filter": (reranked, dict(filtered=False)), "every signal weighed, used by the app": (ix, {})}


def evaluate(Q, show):
    pos, neg = [q for q in Q if q["gold"]], [q for q in Q if not q["gold"]]
    res = {"questions": len(pos), "unanswerable": len(neg), "retrieval": {}}
    n = len(pos)
    for name, (index, kw) in METHODS.items():
        r1 = r3 = wrong = 0
        for q in pos:
            on = date.fromisoformat(q["on"]); ids = [h["id"] for h in index.search(q["q"], on, insurer=q.get("insurer"), k=5, **kw)]
            rank = next((i for i, x in enumerate(ids) if x in q["gold"]), 9); r1 += rank == 0; r3 += rank < 3
            ok = ix.allowed(on, None, q.get("insurer")); wrong += any(not ok[ix.docs.index(ix.by_id[i])] for i in ids[:3])
        res["retrieval"][name] = {"top1": round(r1 / n, 3), "top3": round(r3 / n, 3), "out_of_date_or_wrong_insurer_in_top3": round(wrong / n, 3)}
    for label, index, check in (("full system", ix, True), ("without reranker", plain, True), ("without any check", ix, False)):
        t0 = time.time(); a = [index.answer(q["q"], date.fromisoformat(q["on"]), q.get("insurer"), model, check) for q in Q]
        hit = [bool({c["id"] for c in x["citations"]} & set(q["gold"])) for x, q in zip(a, Q)]
        P = [i for i, q in enumerate(Q) if q["gold"]]; Z = [i for i, q in enumerate(Q) if not q["gold"]]
        res.setdefault("answers", {})[label] = {"right_source": round(sum(hit[i] for i in P) / n, 3), "wrong_source": round(sum(not a[i]["refused"] and not hit[i] for i in P) / n, 3),
                                                "handled_right": round((sum(hit[i] for i in P) + sum(a[i]["refused"] for i in Z)) / len(Q), 3), "refused_when_unanswerable": round(sum(a[i]["refused"] for i in Z) / len(Z), 3), "seconds": round((time.time() - t0) / len(Q), 2)}
        if show and label == "full system":
            for i, q in enumerate(Q):
                if (i in P and not hit[i]) or (i in Z and not a[i]["refused"]):
                    print("  miss:", q["q"][:75], "->", [c["id"] for c in a[i]["citations"]] or a[i].get("reason"), [h["id"] for h in a[i]["hits"][:3]])
    return res


res = {"tuned": evaluate(Q, True)}
if model:
    res["model"] = model.name
print(json.dumps(res, indent=1))
(ROOT / f"results/{'parts/rag_' + model.name if model else 'rag'}.json").write_text(json.dumps(res, indent=1))
