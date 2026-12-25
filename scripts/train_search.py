"""Train the small models that put search results in order and decide when to say "not covered here".

rulebook + answerable: from the last HELD questions of data/rag_questions.jsonl, which train_ranker.py leaves out. Give the
folder of a trial reranker (train_reranker.py ... check) as the second argument: it has not seen them either, so its signals
look like those of the final reranker on a new question.
policy: from scripts/search_examples.npz, signals of clauses of published policies for 260 questions that
train_ranker.py left out or put to other policies. The clauses that answer were marked by Qwen3-Reranker-4B.
"""
import json, pathlib, sys, warnings  # noqa: E401
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/search_weights.json"
HELD = 279
warnings.filterwarnings("ignore", category=FutureWarning)


def fit(x, y, groups, c=.3, weight=None):
    """The model on everything, and what a model that has not seen the row's group says about each row."""
    make = lambda: LogisticRegression(C=c, max_iter=4000)                       # noqa: E731
    x, y, groups = np.asarray(x, float), np.asarray(y, int), np.asarray(groups)
    blind = np.zeros(len(x))
    for k in range(8):
        hold = groups % 8 == k
        if hold.any():
            sc = StandardScaler().fit(x[~hold]); blind[hold] = make().fit(sc.transform(x[~hold]), y[~hold]).predict_proba(sc.transform(x[hold]))[:, 1]
    sc = StandardScaler().fit(x); m = make().fit(sc.transform(x), y)
    return {"mean": sc.mean_.round(5).tolist(), "scale": sc.scale_.round(5).tolist(), "weights": m.coef_[0].round(5).tolist(), "bias": round(float(m.intercept_[0]), 5), "cut": .5}, blind


def best_cut(right, best, blank):
    """The cut that gets the most questions right: answered with the right entry, or refused when nothing answers."""
    best, right, blank = np.asarray(best), np.asarray(right, bool), np.asarray(blank)
    tries = np.unique(np.r_[best, blank])
    got = [((best >= t) & right).sum() + (blank < t).sum() for t in tries]
    good = tries[np.array(got) == max(got)]
    return round(float(np.median(good)), 4), max(got) / (len(best) + len(blank))


ALSO_RULES = {t["topic"] for t in map(json.loads, (ROOT / "data/everyday_questions.jsonl").read_text().splitlines()) if t.get("rules")}


def _start(folder):
    global IX
    import onnxruntime as ort
    from shortpaid import minilm, rag
    session = ort.InferenceSession
    one = ort.SessionOptions(); one.intra_op_num_threads = one.inter_op_num_threads = 1
    ort.InferenceSession = lambda path, **kw: session(path, one, **kw)
    IX = rag.Index(minilm.Embedder(), rerank=minilm.Reranker(folder), learned=False, ranker=minilm.Reranker("ranker"))
    IX.topics = rag.Topics(IX.embed)
    IX.remember(rag.known_questions())


def _row(q):
    top, x, whole = IX.signals(q["q"], date.fromisoformat(q["on"]), q.get("insurer"), hide=True)
    return q, [IX.docs[i]["id"] for i in top], x, whole


def rulebook(folder):
    qs = [q for q in map(json.loads, (ROOT / "data/rag_questions.jsonl").read_text().splitlines()) if q.get("set") != "fresh"][-HELD:]
    with ProcessPoolExecutor(4, initializer=_start, initargs=(folder,)) as pool:
        rows = list(pool.map(_row, qs, chunksize=6))
    g = np.random.RandomState(0).permutation(len(rows))
    has = [i for i, r in enumerate(rows) if r[0]["gold"]]
    x = np.vstack([rows[i][2] for i in has]); y = np.concatenate([[j in rows[i][0]["gold"] for j in rows[i][1]] for i in has])
    line, blind = fit(x, y, np.concatenate([[g[i]] * len(rows[i][1]) for i in has]))
    at, first, top = 0, {}, {}
    for i in has:
        p = blind[at:at + len(rows[i][1])]; t = y[at:at + len(p)]; at += len(p)
        first[i], top[i] = bool(t[p.argmax()]), p.max()
    sc = lambda x: 1 / (1 + np.exp(-((x - np.array(line["mean"])) / np.array(line["scale"]) @ np.array(line["weights"]) + line["bias"])))  # noqa: E731
    whole = [[*r[3], top.get(i, sc(r[2]).max())] for i, r in enumerate(rows)]
    ans, p = fit(whole, [bool(r[0]["gold"]) for r in rows], g, c=.5)
    ans["cut"], score = best_cut([first[i] for i in has], [p[i] for i in has], [p[i] for i in range(len(rows)) if i not in first])
    print(f"rulebook: {len(has)} questions with an answer, right first {np.mean(list(first.values())):.3f}; {len(rows)} in all, handled right {score:.3f}")
    return {"rulebook": line, "answerable": ans}


def policy():
    d = np.load(ROOT / "scripts/search_examples.npz")
    x, y, q, kind = d["x"], d["y"], d["question"], d["kind"]
    line, blind = fit(x, y, kind, c=.03)
    right, best, blank = [], [], []
    for i in np.unique(q):
        m = q == i
        (best if d["stated"][m][0] else blank).append(blind[m].max())
        if d["stated"][m][0]:
            right.append(y[m][blind[m].argmax()])
    line["cut"], score = best_cut(right, best, blank)
    print(f"policies: {len(best)} questions with an answer, right first {np.mean(right):.3f}; {len(best) + len(blank)} in all, handled right {score:.3f}")
    return {"policy": line}


if __name__ == "__main__":
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    if sys.argv[1] in ("rulebook", "all"):
        old.update(rulebook(sys.argv[2]))
    if sys.argv[1] in ("policy", "all"):
        old.update(policy())
    OUT.write_text(json.dumps(old))
