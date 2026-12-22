"""Retrieval and refusal results. Pass --llm to also test generated answers with the configured model."""
import json, pathlib, sys, time
from datetime import date
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from shortpaid import llm as M, minilm, rag  # noqa: E402
ix = rag.Index(minilm.Embedder()); Q = [json.loads(x) for x in (ROOT / "data/rag_questions.jsonl").read_text().splitlines()]
pos, neg = [q for q in Q if q["gold"]], [q for q in Q if not q["gold"]]
res = {"questions": len(pos), "unanswerable": len(neg), "retrieval": {}}
for name, kw in {"keyword only": dict(mode="bm25"), "vector only": dict(mode="dense"), "hybrid": {}, "hybrid, no date filter": dict(filtered=False)}.items():
    r1 = r3 = mrr = wrong = 0
    for q in pos:
        on = date.fromisoformat(q["on"]); hits = ix.search(q["q"], on, insurer=q.get("insurer"), k=5, **kw); ids = [h["id"] for h in hits]
        rank = next((i for i, x in enumerate(ids) if x in q["gold"]), 9)
        r1 += rank == 0; r3 += rank < 3; mrr += 1 / (rank + 1) if rank < 9 else 0
        ok = ix.allowed(on, None, q.get("insurer")); wrong += any(not ok[ix.docs.index(ix.by_id[i])] for i in ids[:3])
    n = len(pos); res["retrieval"][name] = {"top1": round(r1 / n, 3), "top3": round(r3 / n, 3), "mrr": round(mrr / n, 3), "out_of_date_or_wrong_insurer_in_top3": round(wrong / n, 3)}
    print(name, res["retrieval"][name])
model = M.default() if "--llm" in sys.argv else None
for label, check in (("with citation check", True), ("without citation check", False)):
    t0 = time.time(); a = [ix.answer(q["q"], date.fromisoformat(q["on"]), q.get("insurer"), model, check) for q in Q]
    good = sum(not x["refused"] and any(c["id"] in q["gold"] for c in x["citations"]) for x, q in zip(a, Q) if q["gold"])
    row = {"answered_with_right_source": round(good / len(pos), 3), "answered_with_wrong_source": round(sum(not x["refused"] and not any(c["id"] in q["gold"] for c in x["citations"]) for x, q in zip(a, Q) if q["gold"]) / len(pos), 3),
           "refused_when_unanswerable": round(sum(x["refused"] for x, q in zip(a, Q) if not q["gold"]) / len(neg), 3), "seconds_per_question": round((time.time() - t0) / len(Q), 2)}
    res[f"answers {label}" + (f" ({model.name})" if model else " (extractive)")] = row; print(label, row)
    if check:
        for x, q in zip(a, Q):
            c = [c["id"] for c in x["citations"]]
            if (not q["gold"]) != x["refused"] or (q["gold"] and not set(c) & set(q["gold"])):
                print("  miss:", q["q"][:70], "->", c or x.get("reason"), [h["id"] for h in x["hits"][:3]], x["hits"][0]["similarity"] if x["hits"] else "")
f = ROOT / "results/rag.json"; old = json.loads(f.read_text()) if f.exists() else {}
f.write_text(json.dumps(old | res, indent=1))
