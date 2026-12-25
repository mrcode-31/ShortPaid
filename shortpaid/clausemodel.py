"""A small trained model that reads policy wording: what each printed number limits, and what a costly room cuts.

The hand-written patterns in clauses.py are exact on wording they know. This model generalises to wording they do not.
Every number in the document is shown to the model with the words around it. The text never leaves the machine.
"""
from __future__ import annotations

import json
import re

import numpy as np

from .minilm import MODELS, tokenizer

KINDS = ["other", "room", "icu", "copay", "deductible", "treatment", "sum_insured"]
SCOPES = ["none", "room_only", "associated", "all"]
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "twenty five": 25, "twenty-five": 25, "thirty": 30, "forty": 40, "fifty": 50}
UNIT = {"lakh": 1e5, "lac": 1e5, "crore": 1e7, "thousand": 1e3}
NUMBER = re.compile(r"(?<![\w.])(?:(?P<pct>\d{1,3}(?:\.\d+)?|" + "|".join(sorted(WORDS, key=len, reverse=True)) + r")\s*(?:%|per ?cent\b)"
                    r"|(?:rs\.?|inr|₹|rupees|`)\s*\)?\s*(?P<amt>\d{1,3}(?:, \d{2})?, \d{3}(?!\d)|\d{1,2}\.000(?=\s*/)|\d[\d,]*(?:\.\d+)?)\s*(?P<unit>lakhs?|lacs?|crores?|thousand)?\b|(?P<bare>\d{1,3}(?:,\d{2,3})+)(?:\s*/-)?(?![\d%]))", re.I)
BEFORE, AFTER = 200, 190
SHORT = 25_000      # characters: a certificate with its own clauses, not a whole published wording


def flatten(text):
    """One line of text. A line break is kept as a bar only where short lines suggest a table or a schedule."""
    lines = [re.sub(r"\s+", " ", x).strip() for x in text.splitlines()]
    out = ""
    for a, b in zip(lines, lines[1:] + [""]):
        out += a + (" | " if a and len(a) < 60 and len(b) < 75 else " ")
    return re.sub(r"\s+", " ", out).strip()


def mentions(flat):
    """[{value, pct, text, at}]: every percentage or rupee amount with the words around it, the number itself in square brackets."""
    out = []
    for m in NUMBER.finditer(flat):
        if m["pct"]:
            v = WORDS.get(m["pct"].lower()) or float(m["pct"]) if m["pct"].lower() in WORDS or m["pct"][0].isdigit() else None
        else:
            v = float(re.sub(r"[, ]|\.(?=000$)", "", m["amt"] or m["bare"]))      # "Rs.5, 000" and "Rs 5.000/-" are how scans print 5,000
            v *= next((x for k, x in UNIT.items() if (m["unit"] or "").lower().startswith(k)), 1)
        a, b = flat[max(m.start() - BEFORE, 0):m.start()], flat[m.end():m.end() + AFTER]
        out.append({"value": v, "pct": bool(m["pct"]), "text": f"{a.split(' ', 1)[-1] if m.start() > BEFORE else a}[ {m[0]} ]{b.rsplit(' ', 1)[0] if m.end() + AFTER < len(flat) else b}", "at": m.start()})
    return out


ABOUT_ROOM = re.compile(r"room|accommodat|\brent|tariff|\bward\b|\bbeds?\b", re.I)
CUTS = re.compile(r"proportion|pro-?rat|\bratio\b|rat(?:e)?abl|scal(?:e|ed|ing)\b|percentage|same (?:extent|share|fraction)|differen(?:ce|tial)|extra|excess|other (?:charges|expenses|heads|items)|rest of|remaining|entire|whole|alone|"
                  r"reduc|\bcut|affect|trim|shrink|in full|as billed|untouched|associated? medical", re.I)


def rules_about_rooms(flat, most=160, wide=False):
    """Sentences that may say what a costly room cuts, each in square brackets with its neighbours: [(text, sentence)].
    `wide` drops the word list and shows the model every sentence near a mention of a room, which a short document allows."""
    parts = [x.strip() for x in re.split(r"(?<=[a-z)\d][.;:])\s+(?=[A-Z(\d•])", flat) if x.strip()]
    out = []
    for i, x in enumerate(parts):
        if (wide or CUTS.search(x)) and ABOUT_ROOM.search(" ".join(parts[max(i - 1, 0):i + 2])):
            before, after = parts[i - 1][-160:] if i else "", parts[i + 1][:220] if i + 1 < len(parts) else ""
            out.append((" ".join(f"{before} [ {x[:420]} ] {after}".split()), x))
    return out[:most]


class ClauseReader:
    """The trained reader, run with ONNX. Returns probabilities, so the caller can insist on being sure."""

    def __init__(self):
        import onnxruntime as ort
        d = MODELS / "clause_reader"
        self.meta = json.loads((d / "meta.json").read_text())
        self.s = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
        self.tok = tokenizer(self.meta["max_length"])

    def __call__(self, texts):
        """[(kind probabilities, chance that the rule holds only for some, room scope probabilities)] for each text."""
        if not texts:
            return []
        out, order = [None] * len(texts), sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for a in range(0, len(order), 32):
            at = order[a:a + 32]
            ids, mask, inside = encode(self.tok, [texts[i] for i in at])
            k, s, r = self.s.run(None, {"ids": ids, "mask": mask, "inside": inside})
            k, r, s = _soft(k / self.meta["temperature"]), _soft(r / self.meta["scope_temperature"]), 1 / (1 + np.exp(-s))
            for j, i in enumerate(at):
                out[i] = (k[j], float(s[j]), r[j])
        return out


def _soft(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def encode(tok, texts):
    """Token ids, attention mask, and which tokens lie between the square brackets."""
    enc = tok.encode_batch(list(texts))
    ids, mask = np.array([e.ids for e in enc], np.int64), np.array([e.attention_mask for e in enc], np.int64)
    inside = np.zeros_like(mask)
    for j, e in enumerate(enc):
        a = e.tokens.index("[") if "[" in e.tokens else 0
        b = next((i for i in range(len(e.tokens) - 1, a, -1) if e.tokens[i] == "]"), sum(e.attention_mask) - 1)
        inside[j, a:b + 1] = 1
    return ids, mask, inside


LOOSE = re.compile(r"room|accommodat|\brent|tariff|ward|\bbed|icu|iccu|intensive|critical|co-?\s?pay|shar(?:e|ing)|\bbear|borne|\bmeet|own pocket|contribut|deduct|\bfirst\b|initial|exceed|excess|threshold|franchise|over and above|limit|up ?to|maximum|capped", re.I)
FIELD = {("room", True): "room_cap_pct", ("room", False): "room_cap", ("icu", True): "icu_cap_pct", ("icu", False): "icu_cap", ("copay", True): "copay_pct", ("deductible", False): "deductible"}


def plausible(field, v):
    return v is not None and (0 < v <= 10 if field in ("room_cap_pct", "icu_cap_pct") else 0 < v <= 50 and v % 1 == 0 if field == "copay_pct" else (100 if field == "room_cap" else 300) <= v <= 1e7)


def sentence(text):
    """The sentence around the number in square brackets, as it reads on the page."""
    i, j = text.index("[ "), text.index(" ]")
    a = max([m.end() for m in re.finditer(r"(?<=[a-z)\d%])[.;]\s+(?=[A-Z(\d])|\s\|\s(?=[A-Z(])", text[:i])] or [0])
    b = re.search(r"(?<=[a-z)\d%])[.;](?:\s+(?=[A-Z(\d])|$)", text[j + 2:])
    out = text[a:i] + text[i + 2:j].strip() + " " + text[j + 2:][:b.start() if b else 90].lstrip()
    return re.sub(r"\s+([,.;/)])", r"\1", re.sub(r"[\s|]+", " ", out)).strip()


def read(text, model, most=700):
    """What the model makes of a document: {"numbers": [{field, kind, value, quote, sure, some}], "room": [{value, quote, sure}]}."""
    flat = flatten(text)
    found = [m for m in mentions(flat) if m["value"] is not None]
    if len(found) > most // 4:                                       # a whole published wording: skip numbers with no sign of a payment rule near them
        found = [m for m in found if LOOSE.search(m["text"])][:most]
    rooms = rules_about_rooms(flat, wide=len(flat) < SHORT)
    got = model([m["text"] for m in found] + [x for x, _ in rooms])
    numbers = []
    for m, (k, some, _) in zip(found, got):
        kind = KINDS[int(k.argmax())]
        numbers.append({"kind": kind, "field": FIELD.get((kind, m["pct"])), "value": float(m["value"]), "pct": m["pct"], "sure": float(k.max()), "kinds": [round(float(x), 4) for x in k], "some": some, "at": m["at"], "text": m["text"], "quote": sentence(m["text"])})
    scopes = [{"value": SCOPES[int(r.argmax())], "sure": float(r.max()), "quote": s} for (_, s), (_, _, r) in zip(rooms, got[len(found):])]
    return {"numbers": numbers, "room": [x for x in scopes if x["value"] != "none"]}


def load():
    """The reader, or None when its files are not installed. The patterns still work without it."""
    global _reader
    if _reader is None:
        _reader = ClauseReader() if (MODELS / "clause_reader" / "model.onnx").exists() else False
    return _reader or None


_reader = None
