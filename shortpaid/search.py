"""Ask one question of several policies at once. Each policy answers with its own closest clause, or with nothing."""
from __future__ import annotations

import hashlib
import re
from collections import OrderedDict

import numpy as np

FLOOR = -3.5                                    # reranker score below which a clause has nothing to do with the question (unrelated questions score under -7)
DEFINES = re.compile(r"\b(?:means?|refers to|is defined as)\b", re.I)
_seen: OrderedDict[bytes, np.ndarray] = OrderedDict()      # vectors by hash of the text; the text itself is never kept


def vectors(embed, texts: list[str], most=6000) -> np.ndarray:
    keys = [hashlib.sha256(t.encode()).digest() for t in texts]
    have = {k: _seen.get(k) for k in keys}
    todo = [i for i, k in enumerate(keys) if have[k] is None]
    if todo:
        todo.sort(key=lambda i: len(texts[i]))                 # texts of like length share a batch, which halves the time
        for i, v in zip(todo, embed([texts[i] for i in todo])):
            have[keys[i]] = _seen[keys[i]] = v
    while len(_seen) > most:
        _seen.popitem(last=False)
    return np.stack([have[k] for k in keys])


def focus(text: str, q: np.ndarray, embed, most=420) -> str:
    """The part of a long clause that is closest to the question, from the start of a sentence."""
    if len(text) <= most:
        return text
    parts = [m for m in re.finditer(r"[^.;]+(?:[.;](?=\s|$)|$|[.;])", text) if len(m[0].strip()) > 25]
    if not parts:
        return text[:most]
    best = int(np.argmax(embed([m[0].strip() for m in parts]) @ q))
    start = parts[max(best - 1, 0)].start() if parts[best].end() - parts[max(best - 1, 0)].start() <= most else parts[best].start()
    cut = text[start:start + most].strip()
    return ("… " if start else "") + cut + (" …" if start + most < len(text) else "")


COMMON = set("""the and for any are can could does get got how much many not our out per that this was what when where which who why will with would you your have has had
cover covered covers coverage treatment treatments policy policies insurer insurance insured pay pays paid claim claims expense expenses cost costs medical hospital illness disease surgery include included back""".split())


def topic(question: str, texts: list[str]) -> re.Pattern | None:
    """The question's own subject words ("dental", "outside India"), cut to their stem, if this policy uses them at all."""
    words = {w[:6] for w in re.findall(r"[a-z]{3,}", question.lower()) if w not in COMMON}
    used = [w for w in words if any(w in t.lower() for t in texts)]
    return re.compile("|".join(rf"\b{w}" for w in used), re.I) if used else None


def ask(question: str, policies: list[tuple[str, list[dict]]], embed, rerank=None, short=16) -> list[dict]:
    """policies: [(name, [{page, text}])] -> [{name, found, hits: [{page, text, score}]}]"""
    q, out = embed([question])[0], []
    for name, passages in policies:
        if not passages:
            out.append({"name": name, "found": False, "hits": []})
            continue
        sim = vectors(embed, [p["text"] for p in passages]) @ q
        about = topic(question, [p["text"] for p in passages])
        on = np.array([len({m.lower() for m in about.findall(p["text"])}) if about else 0 for p in passages])
        # Half the shortlist by meaning, half by meaning among the clauses that name the subject.
        top = np.array(list(dict.fromkeys([*np.argsort(-sim)[:short // 2], *np.argsort(-(sim + (on > 0)))[:short]]))[:short + short // 2])
        score = np.asarray(rerank(question, [passages[i]["text"] for i in top])) if rerank else sim[top] * 20 - 9
        score = score - np.array([3 * bool(DEFINES.search(passages[i]["text"][:160])) for i in top])      # a definition is rarely the answer
        if about:
            score = score - 3 * (on[top] == 0)                                 # a clause that never names the subject is rarely about it
        best = [(float(score[k]), int(top[k])) for k in np.argsort(-score)[:3]]
        hits = [{"page": passages[i]["page"], "text": focus(passages[i]["text"], q, embed), "score": round(s, 2)} for s, i in best if s >= FLOOR]
        plain = [h for h in hits if not DEFINES.search(h["text"])]
        hits = plain or hits
        out.append({"name": name, "found": bool(hits), "hits": hits})
    return out
