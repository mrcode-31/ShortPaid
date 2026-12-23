"""Reads a bill: words with positions -> tags -> rows -> checked line items.

The tagger is MiniLM with extra embeddings for each word's position on the page (the LayoutLM idea),
trained in scripts/train_layout.py. Scans go through RapidOCR first, then the same model.
"""
from __future__ import annotations

import io
import itertools
import re
from collections import defaultdict

import numpy as np

from .billgen import TAGS
from .minilm import MODELS, tokenizer

MAXLEN = 400
NUM = re.compile(r"^(?:rs\.?|₹|inr)?\s*-?\d[\d,]*(?:\.\d+)?/?-?$", re.I)
DATE = re.compile(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}$")
PAYMENT = re.compile(r"received|less ?adv|\badv\b|\b(receipt|advance|deposit|paid|refund\w*|balance|due|net (?:provisional|payable|amount)|amount in words|rupees only)\b", re.I)
TOTAL_LINE = re.compile(r"\b(total|gross|net|payable|bill amount|bill value)", re.I)
TOTAL_NAME = re.compile(r"\b(?:grand|bill|invoice|gross|net|final|claim|hospital)\s*(?:total|value|amount|charges?)\b|\btotal\b|\bamount (?:payable|chargeable|claimed)\b|\ball\s?together\b|\bto pay\b", re.I)
RATE = r"(?:rs\.?|inr|₹)?\s*(\d[\d,]*(?:\.\d+)?)"
UNITS = r"(?:days?|nights?|units?|nos?\.?|hours?|hrs?|visits?|sessions?|shifts?|times?|pcs|qty)"
TIMES = re.compile(rf"\b(\d{{1,4}}(?:\.\d+)?)\s*(?:{UNITS}\s*(?:x|×|@|at|of|\*)|x|×|@|\*)\s*{RATE}", re.I)          # "5 days at ₹4,400", "5 x 4400"
EACH = re.compile(rf"{RATE}\s*(?:/-)?\s*(?:x|×|\*|per \w+(?:,| for| x)?|/ ?\w+ (?:x|×|for))\s*(\d{{1,4}}(?:\.\d+)?)\b", re.I)      # "₹4,400 x 5 days", "₹4,400 per day for 5 days"
STAY = re.compile(r"(?:^|[(,;:|·]\s*|\bto\b.*\s)(\d{1,2})\s*(?:days?|nights?)\b\)?\.?$", re.I)                 # "12 Mar to 16 Mar, 4 days"
TOTAL_ITEM = re.compile(r"\btotal\s+(?:leu[ck]oc\w*|protein|bilirubin|cholesterol|w\.?b\.?c|r\.?b\.?c|(?:platelet |cell )?count|iron|ig[aegm]\b|t[34]\b|psa|hip|knee|body|parenteral|thyro\w*|lymph\w*|thyroidectomy|abdominal|laparoscop\w*|calcium|testosterone)", re.I)      # tests and operations with "total" in their name
SKIP = re.compile(r"\b(sub ?-?total|total|grand|net payable|advance|deposit|discount|balance|page|bill no|uhid|sum insured|gross bill)\b", re.I)


def to_number(t):
    t = re.sub(r"[^\d.]", "", t.replace("/-", ""))
    t = re.sub(r"(?<=[1-9])((?:\d*\.\d{2,3})*)\.(\d{3})$", lambda m: m[1].replace(".", "") + m[2], t)      # "6.000": a comma read as a point
    if t.count(".") > 1:
        t = t.replace(".", "", t.count(".") - 1)
    try:
        return float(t)
    except ValueError:
        return None


def reading_order(words):
    """Group words into visual lines, then sort left to right."""
    lines = []
    for w in sorted(words, key=lambda w: (w[1][1] + w[1][3]) / 2):
        mid, h = (w[1][1] + w[1][3]) / 2, w[1][3] - w[1][1]
        if lines and abs(mid - lines[-1][0]) < max(h * .5, 2):
            lines[-1][1].append(w)
        else:
            lines.append((mid, [w]))
    return [w for _, ln in lines for w in sorted(ln, key=lambda w: w[1][0])]


def encode(words, tok):
    """Token ids, boxes and the index of the word each token starts (-1 for later pieces)."""
    ids, box, first = [101], [[0] * 4], [-1]
    enc = tok.encode_batch([w[0].lower() for w in words], add_special_tokens=False) if words else []
    for i, (w, e) in enumerate(zip(words, enc)):
        b = [int(min(999, max(0, v))) for v in w[1]]
        real = [t for t, m in zip(e.ids, e.attention_mask) if m][:6] or [100]
        for k, t in enumerate(real):
            ids.append(t)
            box.append(b)
            first.append(i if k == 0 else -1)
    return ids, box, first


def windows(n, size=MAXLEN, step=300):
    s = 0
    while True:
        yield s, min(n, s + size)
        if s + size >= n:
            return
        s += step


class LayoutTagger:
    def __init__(self, path=None):
        import onnxruntime as ort
        self.s = ort.InferenceSession(str((path or MODELS / "layout_tagger") / "model.onnx"), providers=["CPUExecutionProvider"])
        self.tok = tokenizer(16)
        self.tok.no_padding()

    def __call__(self, words):
        if not words:
            return np.zeros((0, len(TAGS)))
        ids, box, first = encode(words, self.tok)
        ids, box = np.array(ids, np.int64), np.array(box, np.int64)
        out, n = np.zeros((len(words), len(TAGS))), np.zeros(len(words))
        for a, b in windows(len(ids)):
            z = self.s.run(None, {"ids": ids[None, a:b], "bbox": box[None, a:b], "mask": np.ones((1, b - a), np.int64)})[0][0]
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            for k in range(a, b):
                if first[k] >= 0:
                    out[first[k]] += p[k - a]
                    n[first[k]] += 1
        return out / np.maximum(n, 1)[:, None]


def _amount_column(words, amts):
    """Keep amounts that line up in a column. Page numbers, years and numbers in footnotes do not."""
    if len(amts) < 3:
        return amts
    best = []
    for edge in (lambda b: b[2], lambda b: b[0], lambda b: (b[0] + b[2]) / 2):      # right, left or centre aligned
        at = np.array([edge(words[i][1]) for i in amts])
        near = [i for i, d in zip(amts, abs(at - max(at, key=lambda x: (abs(at - x) < 12).sum()))) if d < 25]
        best = near if len(near) > len(best) else best
    keep = best
    decimals = [bool(re.search(r"\.\d\d\D*$", words[i][0])) for i in keep]
    if sum(decimals) >= .7 * len(keep):      # a bill printed with paise does not switch to a bare "2"
        keep = [i for i, d in zip(keep, decimals) if d or to_number(words[i][0]) >= 100]
    return keep


def _lines(words):
    """Word numbers of each visual line, top to bottom, left to right."""
    out = []
    hgt = float(np.median([w[1][3] - w[1][1] for w in words])) if words else 10
    for i in sorted(range(len(words)), key=lambda i: words[i][1][1] + words[i][1][3]):
        m = (words[i][1][1] + words[i][1][3]) / 2
        if not out or m - out[-1][0] > hgt * .5:
            out.append((m, []))
        out[-1][1].append(i)
    return [sorted(ii, key=lambda i: words[i][1][0]) for _, ii in out]


def _columns_by_arithmetic(words, tag):
    """Which column holds the charge is a matter of arithmetic, not of order: it is quantity times rate on every row,
    and a running balance grows by it. Retags the numbers of those rows and returns True, or changes nothing."""
    rows = []
    for ii in _lines(words):
        got = [(i, to_number(words[i][0])) for i in ii if NUM.match(words[i][0])]
        if len(got) >= 2:
            rows.append([(i, v) for i, v in got if v is not None])
    right = lambda i: words[i][1][2]  # noqa: E731
    product, balance, before = [], [], None      # (row, quantity, rate, charge) and (row, charge, balance)
    for n, r in enumerate(rows):
        hits = [(q, p, a) for q, x in r for p, y in r for a, z in r if len({q, p, a}) == 3 and 1 < x <= 400 and y > 1 and x == int(x) and abs(x * y - z) <= .05]
        product += [(n, *h) for h in hits]
        if before:
            hits = [(a, b) for a, x in r for b, z in r for b0, z0 in before if a != b and abs(right(b) - right(b0)) < 25 and right(b) > right(a) and z0 > 0 and abs(z0 + x - z) <= .05]
            if hits:
                balance.append((n, *hits[-1]))
        before = r

    def column(found):                           # where most of them stand
        x = np.array([right(i) for i in found])
        at = max(x, key=lambda v: (abs(x - v) < 25).sum())
        return float(np.median(x[abs(x - at) < 25])), int((abs(x - at) < 25).sum())
    where = tail = None
    if len({n for n, *_ in product}) >= 3:
        x, _ = column([a for *_, a in product])
        product = [h for h in product if abs(right(h[3]) - x) < 25] if len({h[0] for h in product if abs(right(h[3]) - x) < 25}) >= max(3, .7 * len({n for n, *_ in product})) else []
    else:
        product = []
    if product:
        where = x
        q, _ = column([h[1] for h in product])       # 12 x 16 could be read either way round, so the column decides
        product.sort(key=lambda h: -abs(right(h[1]) - q))
    if len(balance) >= 4:
        x, n = column([b for *_, b in balance])
        if n >= max(4, .5 * len(rows) - 1):
            tail = x
            c, m = column([a for _, a, _ in balance])
            where = c if where is None and m >= .7 * n else where
    if where is None or tail is not None and abs(where - tail) < 25:
        return False
    where = _after_discount_and_tax(rows, right, where, tail)
    usual = np.median([len(r) for r in rows])
    sure = {n: (q, p) for n, q, p, _ in product}
    for n, r in enumerate(rows):
        near = min(r, key=lambda z: abs(right(z[0]) - where), default=None)
        if near is None or abs(right(near[0]) - where) > 25:
            continue
        if n not in sure and tag[near[0]] == "TOTAL" and len(r) < usual or not any(re.search(r"[A-Za-z]{2}", words[i][0]) for i in range(len(words)) if abs(words[i][1][1] - words[near[0]][1][1]) < 12):
            continue
        for i, _ in r:
            if n in sure and i in sure[n] or i == near[0]:
                tag[i] = "AMOUNT" if i == near[0] else "QTY" if i == sure[n][0] else "RATE"
            elif tag[i] == "AMOUNT":
                tag[i] = "O" if tail is not None and abs(right(i) - tail) < 25 else "RATE"
    return True


def _after_discount_and_tax(rows, right, where, tail):
    """Quantity times rate can be followed by a discount or a tax and then the charge. Returns where the charge stands."""
    at = lambda r, x: next((v for i, v in r if abs(right(i) - x) < 12), None)  # noqa: E731
    lines = [r for r in rows if at(r, where) is not None]
    spots, later = [], sorted(right(i) for r in lines for i, _ in r if right(i) > where + 12 and (tail is None or abs(right(i) - tail) > 25))
    for x in later:
        if not spots or x - spots[-1][-1] > 12:
            spots.append([])
        spots[-1].append(x)
    spots = [float(np.median(x)) for x in spots if len(x) >= 3]
    for net in reversed(spots):
        between = [x for x in spots if x < net]
        for some in (c for n in (1, 2, 3) for c in itertools.combinations(between, n)):
            for sign in itertools.product((-1, 1), repeat=len(some)):
                ok = [abs(at(r, where) + sum(s * (at(r, x) or 0) for s, x in zip(sign, some)) - at(r, net)) <= .06 for r in lines if at(r, net) is not None]
                if len(ok) >= .8 * len(lines) and sum(ok) >= .8 * len(ok):
                    return net
    return where


def _vote_by_column(words, probs, tag):
    """Numbers printed in one column mean the same thing, so a column decides together whether it holds rates or amounts."""
    rate, amount = TAGS.index("RATE"), TAGS.index("AMOUNT")
    left = [i for i, t in enumerate(tag) if t in ("RATE", "AMOUNT") and to_number(words[i][0]) is not None]
    while left:
        right = np.array([words[i][1][2] for i in left])
        best = max(right, key=lambda x: (abs(right - x) < 8).sum())
        col = [i for i, x in zip(left, right) if abs(x - best) < 8]
        if len(col) < 4:
            return
        name = "AMOUNT" if probs[col, amount].mean() > probs[col, rate].mean() else "RATE"
        for i in col:
            tag[i] = name
        left = [i for i in left if i not in col]


def _name(line):
    """The words of a line without its numbers, for a charge whose name the model missed. Better a rough name than a lost charge."""
    words = [w for w in line.split() if not NUM.match(w)]
    return " ".join(words) if re.search(r"[A-Za-z]{3}", " ".join(words)) else ""


HEADS = [      # what a bill calls its sections, first match wins
    ("icu", r"intensive|critical care|\bicu\b|high dependency"),
    ("non_medical", r"^(?:others?|sundr\w*|misc\w*|non.?medical|non.?payable|administrative|admin|general|other (?:charges|services|items)|convenience|hospitality)\b"),
    ("nursing", r"\bnurs\w*"),
    ("implant", r"\bimplant\w*|prosthe\w+"),
    ("consumable", r"consumable|disposable|surgical (?:stores?|items?|supplies|goods)|material|\bstores\b"),
    ("pharmacy", r"pharmac|medicine|\bdrugs?\b|medication"),
    ("diagnostic", r"investigat|laborator|radiolog|imaging|diagnos|patholog|\btests?\b|\blab\b|scans"),
    ("ot", r"theatre|operati(?:ng|on)|procedure|cath ?lab|\bo\.?t\.?\b"),
    ("professional", r"professional|consult|doctor|surgeon|physician|specialist"),
    ("room", r"\brooms?\b|\bbeds?\b|accommodation|\bward\b|boarding|\bstay\b"),
]
HEAD_EXTRA = re.compile(r"\b(?:and|the|of|for|other|charges?|fees?|services?|issues?|items?|section|dept|department|unit|bill|expenses?|medical|surgical|s\.?no|total)\b|[^a-z ]", re.I)


def heading(text):
    """The types a section heading names, or None for anything that reads like an item or a sentence."""
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z. ]", " ", text.lower())).strip()
    if not t or len(t) > 40 or re.search(r"\d|:|\btotal\b|hospital|clinic|nursing home|institute|centre|\bward no|consultant in|diagnosis$", text, re.I):
        return None
    if len(HEAD_EXTRA.sub(" ", t).split()) > 2:
        return None
    hits = [c for c, rx in HEADS if re.search(rx, t)]
    goods = [c for c in hits if c in ("implant", "consumable", "pharmacy")]      # "Pharmacy and consumables" is one section with both
    return goods if hits and hits[0] in goods else hits[:1] or None


def _department_column(words, rows, hgt):
    """A column that names the department of every row ("Drugs", "Nursing"). Returns {row id: types} and takes those words out of the names."""
    if len(rows) < 4:
        return {}
    cells = [sorted((w for w in words if abs((w[1][1] + w[1][3]) / 2 - r["y"]) < hgt * .5), key=lambda w: w[1][0]) for r in rows]
    used = np.zeros(1002, bool)              # strips of the page that no row prints in separate the columns
    for ws in cells:
        for w in ws:
            used[max(int(w[1][0]), 0):min(int(np.ceil(w[1][2])), 1000) + 1] = True
    edges = [x for x in range(1, 1002) if used[x] and not used[x - 1]]
    for a, b in itertools.pairwise([*edges, 1002]):
        texts = [" ".join(w[0] for w in ws if a <= w[1][0] < b) for ws in cells]
        kinds = [heading(t) for t in texts]
        if sum(map(bool, kinds)) >= .75 * len(rows) and len({k[0] for k in kinds if k}) >= 3 and max(len(t.split()) for t in texts) <= 4:
            for r, t in zip(rows, texts):
                name = f" {r['desc']} ".replace(f" {t} ", " ", 1).strip()
                r["desc"] = name if t and len(name) > 2 else r["desc"]
            return {id(r): k for r, k in zip(rows, kinds) if k}
    return {}


def _sections(words, rows):
    """Give each row the type of the section heading it is printed under, or of a department printed on its own line."""
    if not words:
        return
    hgt = float(np.median([w[1][3] - w[1][1] for w in words]))
    lines = []
    for w in sorted(words, key=lambda w: w[1][1] + w[1][3]):
        m = (w[1][1] + w[1][3]) / 2
        if not lines or m - lines[-1][0] > hgt * .5:
            lines.append((m, []))
        lines[-1][1].append(w)
    first, heads = min((r["y"] for r in rows), default=1e9), []
    for m, ws in lines:
        ws = sorted(ws, key=lambda w: w[1][0])
        if any(NUM.match(w[0]) for w in ws) or any(abs(r["y"] - m) < hgt * .9 for r in rows) or m < first - hgt * 6:
            continue
        if kind := heading(" ".join(w[0] for w in ws)):
            heads.append((m, kind))
    beside = _department_column(words, rows, hgt)
    for r in rows:
        above = [k for m, k in heads if m < r["y"]]
        r["section"] = beside.get(id(r)) or (above[-1] if above else None)


def _sections_from_totals(rows, repeats):
    """A category total above its items ("Pharmacy 12,400") or below them names their section too."""
    totals = {id(r) for r in repeats}
    if not totals or not rows:
        return
    if id(rows[0]) not in totals:
        if id(rows[-1]) not in totals:
            return
        rows = rows[::-1]
    kind = None
    for r in rows:
        if id(r) in totals:
            kind = heading(re.sub(r"\b(?:sub ?-?)?total\b|\bsum\b", " ", r["desc"], flags=re.I))
        elif not r.get("section"):
            r["section"] = kind


def _multiple(text, amount):
    """Quantity and rate written in words, accepted only when they multiply to the amount."""
    for rx, q, v in ((TIMES, 1, 2), (EACH, 2, 1)):
        for m in rx.finditer(text):
            qty, rate = to_number(m[q]), to_number(m[v])
            if qty and rate and abs(qty * rate - amount) <= 1:
                return qty, rate
    return None


def _below(words, mid, hgt, y, until):
    """The visual lines printed under a row, before the next one: [(y, text)]."""
    out = []
    for i in sorted((i for i, m in enumerate(mid) if y + hgt * .6 < m < min(until - hgt * .5, y + hgt * 4.5)), key=lambda i: mid[i]):
        if out and mid[i] - out[-1][0] < hgt * .5:
            out[-1][1].append(i)
        else:
            out.append((mid[i], [i]))
    return [(m, " ".join(words[i][0] for i in sorted(ii, key=lambda i: words[i][1][0]))) for m, ii in out]


def rows_from_tags(words, probs):
    """Anchor a row at each AMOUNT and attach the closest description, quantity and rate.
    Returns the rows and the printed totals, most likely first."""
    tag = [TAGS[i] for i in probs.argmax(1)]
    mid = [(w[1][1] + w[1][3]) / 2 for w in words]
    heights = [w[1][3] - w[1][1] for w in words]
    hgt = float(np.median(heights)) if heights else 10
    if not _columns_by_arithmetic(words, tag):
        _vote_by_column(words, probs, tag)
    for i, t in enumerate(tag):
        if t == "TOTAL" and NUM.match(words[i][0]) and TOTAL_ITEM.search(" ".join(words[k][0] for k in range(len(words)) if abs(mid[k] - mid[i]) < hgt * .5)):
            tag[i] = "AMOUNT"
    amts = [i for i, t in enumerate(tag) if t == "AMOUNT" and to_number(words[i][0]) is not None]
    amts = _amount_column(words, amts)
    amts.sort(key=lambda i: mid[i])
    for i, t in enumerate(tag):              # "Implant charge 1": a number right after a word belongs to the name
        if t == "QTY" and i and tag[i - 1] in ("DESC", "O") and not NUM.match(words[i - 1][0]) and abs(mid[i] - mid[i - 1]) < hgt * .5 \
                and 0 <= words[i][1][0] - words[i - 1][1][2] < hgt * .6 and re.match(r"^\d{1,2}$", words[i][0]):
            tag[i] = "DESC"
    ay = np.array([mid[i] for i in amts])
    for order in (range(1, len(words)), range(len(words) - 1, 0, -1)):      # a clipped name: join words that touch one already in it
        for i in order:
            a, b = i - 1, i
            if abs(mid[a] - mid[b]) > hgt * .5 or not 0 <= words[b][1][0] - words[a][1][2] < hgt * .6 or not len(ay) or abs(ay - mid[i]).min() > hgt * .5:
                continue
            for x, z in ((a, b), (b, a)):
                if tag[x] == "DESC" and tag[z] == "O" and not NUM.match(words[z][0]) and not DATE.match(words[z][0]):
                    tag[z] = "DESC"
    rows = [{"desc": [], "qty": None, "rate": None, "amount": to_number(words[i][0]), "y": mid[i], "conf": float(probs[i].max())} for i in amts]
    if rows:
        ys = np.array([r["y"] for r in rows])
        bottom = [mid[i] for i, t in enumerate(tag) if t == "TOTAL"]      # the label beside the printed total is not an item name
        for i, t in enumerate(tag):
            if t not in ("DESC", "QTY", "RATE") or DATE.match(words[i][0]) or any(abs(mid[i] - b) < hgt * .5 for b in bottom):
                continue
            d = mid[i] - ys
            # Wrapped descriptions continue below their amount, so prefer the row at or just above.
            ok = np.flatnonzero((d > -hgt * .6) & (d < hgt * 4.5)) if t == "DESC" else np.flatnonzero(abs(d) < hgt * .7)
            if not len(ok):
                continue
            j = int(ok[np.argmin(np.where(d[ok] < -hgt * .6, 1e9, abs(d[ok])))]) if t != "DESC" else int(ok[-1])
            if t == "DESC":
                rows[j]["desc"].append((round(mid[i] / max(hgt * .6, 1)), words[i][1][0], words[i][0], mid[i]))
            else:
                rows[j][t.lower()] = to_number(words[i][0])
    line = {}                                # full text of each visual line, whatever the tags say
    for r, i in zip(rows, amts):
        line[id(r)] = " ".join(words[k][0] for k in range(len(words)) if abs(mid[k] - mid[i]) < hgt * .5 and k != i)
    for k, r in enumerate(rows):             # the quantity may be written out, beside the name or on a small line under it
        got, end = _multiple(line[id(r)], r["amount"] or 0), None
        for y, text in _below(words, mid, hgt, r["y"], rows[k + 1]["y"] if k + 1 < len(rows) else 1e9):
            sub, stay = _multiple(text, r["amount"] or 0), STAY.search(text)
            if sub or stay:
                got, end = got or sub or (float(stay[1]), None), y
                break
        if got and not (r["qty"] and r["qty"] > 1):
            r["qty"], r["rate"] = got[0], got[1] or r["rate"]
        last, keep = r["y"], []
        for w in sorted(r["desc"], key=lambda w: w[3]):      # the name ends at that small line, or at a clear gap before the next heading
            if w[3] - last > hgt * 1.6 or end is not None and w[3] > end - hgt * .5:
                break
            last = max(last, w[3])
            keep.append(w)
        r["desc"] = keep
    out, paid = [], []
    for r in rows:
        x = min((w[1] for w in r["desc"]), default=0)
        name = re.sub(r"(?<=\w)\s+qty\.?\s*[\d.,]*\s*(?:each|@.*)?$", "", " ".join(w[2] for w in sorted(r["desc"])), flags=re.I)
        r = {**r, "desc": name or _name(line[id(r)]), "x": x, "line": line[id(r)]}
        if r["amount"] and PAYMENT.search(r["line"]):
            paid.append({"name": r["line"], "amount": r["amount"]})
        elif r["desc"] and r["amount"]:
            out.append(r)
    tot = [(float(probs[i, TAGS.index("TOTAL")]), to_number(words[i][0]), mid[i]) for i, t in enumerate(tag) if t == "TOTAL" and to_number(words[i][0])]
    seen = {v for _, v, _ in tot}
    for i, w in enumerate(words):            # other lines that say "total" are second choices
        v = to_number(w[0]) if NUM.match(w[0]) else None
        beside = " ".join(words[k][0] for k in range(len(words)) if abs(mid[k] - mid[i]) < hgt * .5) if v and v >= 100 and v not in seen else ""
        if TOTAL_LINE.search(beside) and not TOTAL_ITEM.search(beside):
            tot.append((0.0, v, mid[i]))
    return out, paid, [(v, y) for _, v, y in sorted(tot, key=lambda t: -t[0])]


def _runs(amt, backwards=False):
    """Rows that equal everything since the last such row: a bill with a total after (or before) every group."""
    out, start = [], 0
    for i, a in enumerate(amt):
        if i > start and abs(sum(amt[start:i]) - a) <= .5:
            out.append(i)
            start = i + 1
    return tuple(len(amt) - 1 - i for i in out) if backwards else tuple(out)


def receipt_rows(words):
    """A till-receipt bill prints the name on one line and "4 nos. at Rs 3,000 ... 12,000" on the next.
    Used only when the rows prove themselves: every one multiplies out, and they add up to a number printed below them.
    Returns (rows, total), or None for any other bill."""
    lines = []
    for w in sorted(words, key=lambda w: w[1][1] + w[1][3]):
        m, h = (w[1][1] + w[1][3]) / 2, w[1][3] - w[1][1]
        if not lines or m - lines[-1][0] > max(h * .5, 2):
            lines.append((m, []))
        lines[-1][1].append(w)
    lines = [(m, " ".join(w[0] for w in sorted(ws, key=lambda w: w[1][0]))) for m, ws in lines]
    rows, last = [], 0
    for k in range(1, len(lines)):
        m = re.match(rf"^(\d{{1,4}}(?:\.\d+)?)\s*(?:{UNITS}\.?)?\s*(?:x|×|@|at|\*)\s*{RATE}\s+(?:rs\.?|₹|inr)?\s*(\d[\d,]*(?:\.\d+)?)(?:\s*/-)?$", lines[k][1].strip(), re.I)
        if m and re.search(r"[A-Za-z]{3}", lines[k - 1][1]):
            qty, rate, amount = to_number(m[1]), to_number(m[2]), to_number(m[3])
            if qty and rate and amount and abs(qty * rate - amount) <= 1:
                rows.append({"desc": lines[k - 1][1].strip(), "qty": qty, "rate": rate, "amount": amount, "y": lines[k][0], "conf": 1.0, "x": 0, "line": lines[k - 1][1], "section": None})
                last = k
    s = sum(r["amount"] for r in rows)
    after = [v for _, t in lines[last + 1:] for w in t.split() if NUM.match(w) and (v := to_number(w))]
    return (rows, s) if len(rows) >= 3 and any(abs(v - s) <= 1 for v in after) else None


def fold_totals(rows, totals):
    """Find rows that repeat others: a category total printed above its breakdown, or a subtotal below it.
    Returns (rows without them, the repeats, the printed total they agree with)."""
    amt = [round(r["amount"], 2) for r in rows]
    cand = {}
    for i, a in enumerate(amt):
        for step in (1, -1):
            s, j = 0.0, i + step
            while 0 <= j < len(rows) and s < a - .5:
                s = round(s + amt[j], 2)
                j += step
            kids = list(range(i + 1, j)) if step == 1 else list(range(j + 1, i))
            if abs(s - a) <= .5 and kids:
                indented = step == 1 and all(rows[k].get("x", 0) > rows[i].get("x", 0) + 5 for k in kids)
                cand.setdefault(i, (kids, indented))
    whole = sum(amt)
    named = {i for i in range(len(rows)) if SKIP.search(TOTAL_ITEM.sub(" ", rows[i]["desc"])) or re.match(r"sum of\b", rows[i]["desc"], re.I)}
    sure = [i for i, (_, indented) in cand.items() if indented or i in named]

    def without(c, t):
        return [r for i, r in enumerate(rows) if i not in c], [rows[i] for i in sorted(c)], t

    order = sure + [i for i in cand if i not in sure]
    for t in totals:                         # the clear repeats first, then the smallest set that makes the bill add up
        if abs(whole - t) <= 1:
            return rows, [], t
        sets = (itertools.islice(itertools.combinations(order, n), 4000) for n in range(1, min(len(order), 8) + 1))
        for c in itertools.chain([tuple(sure), tuple(sorted(named)), _runs(amt), _runs(amt[::-1], True), tuple(order)], *sets):
            if abs(whole - sum(amt[i] for i in c) - t) <= 1:
                return without(c, t)
    return without(sure, totals[0] if totals else None)


def most_detailed(rows, total, marks):
    """A bill may list the same charges twice, as a summary and again in detail. Each list adds up to the total.
    Returns (rows of the longest list, the other rows), or None when there is only one list."""
    cuts, s = {n for v, n in marks if abs(v - total) <= 1}, 0.0
    for i, r in enumerate(rows):
        s += r["amount"]
        if abs(s - total) <= 1:
            cuts.add(i + 1)
            break
    edges = sorted({0, len(rows), *cuts})
    lists = [(a, b) for a, b in itertools.pairwise(edges) if abs(sum(r["amount"] for r in fold_totals(rows[a:b], [total])[0]) - total) <= 1]
    if len(lists) < 2:
        return None
    a, b = max(lists, key=lambda ab: ab[1] - ab[0])
    return rows[a:b], rows[:a] + rows[b:]


def unlabelled_total(rows):
    """When no total was recognised: a row near the end that equals everything above it is the total, whatever it is called.
    Returns (rows, total, rows below it), or None."""
    for n in range(len(rows) - 1, max(2, len(rows) - 5), -1):
        v, above = rows[n]["amount"], sum(r["amount"] for r in rows[:n])
        if abs(sum(r["amount"] for r in fold_totals(rows[:n], [v])[0]) - v) <= 1:
            return rows[:n], v, rows[n + 1:]
        if TOTAL_NAME.search(rows[n]["line"]) and abs(above - v) <= .2 * v:      # a line was misread, so the sum is only close
            return rows[:n], v, rows[n + 1:]
    return None


def heuristic_rows(words):
    """Baseline: a visual line that ends in a number is an item, unless it mentions a total."""
    rows, total, lines = [], None, defaultdict(list)
    y = None
    for w in reading_order(words):
        m = (w[1][1] + w[1][3]) / 2
        if y is None or abs(m - y) > 4:
            y = m
        lines[y].append(w[0])
    for ws in lines.values():
        text = " ".join(ws)
        if len(ws) < 2 or not NUM.match(ws[-1]):
            continue
        v = to_number(ws[-1])
        if SKIP.search(text):
            if re.search(r"total|payable|gross", text, re.I) and not re.search(r"sub", text, re.I):
                total = v
            continue
        nums = list(itertools.takewhile(lambda t: NUM.match(t), reversed(ws)))
        desc = [t for t in ws[:len(ws) - len(nums)] if not NUM.match(t) and "/" not in t]
        if desc and v:
            rows.append({"desc": " ".join(desc), "amount": v, "qty": to_number(nums[-1]) if len(nums) > 2 else None, "rate": None, "conf": .5})
    return rows, total


CONFUSE = {"0": "869", "1": "74", "2": "7", "3": "85", "4": "19", "5": "63", "6": "508", "7": "12", "8": "3609", "9": "840"}


def _readings(row):
    """Plausible corrections of one amount: [(value, cost, reason)]."""
    a, out = row["amount"], []
    if row.get("qty") and row.get("rate"):
        v = round(row["qty"] * row["rate"], 2)
        if abs(v - a) > .5 and v > 0:
            out.append((v, 1.0, "quantity × rate"))
    s = f"{a:.2f}"
    for i, ch in enumerate(s):
        for alt in CONFUSE.get(ch, ""):
            if not (i == 0 and alt == "0"):
                out.append((float(s[:i] + alt + s[i + 1:]), 3.0, f"{ch} read for {alt}"))
    out += [(a / 100, 2.5, "missed decimal point"), (a * 100, 3.5, "false decimal point")]
    return out


def reconcile(rows, total):
    """If the rows do not add up to the printed total, find the cheapest misreading that explains it."""
    s = round(sum(r["amount"] for r in rows), 2)
    info = {"sum": s, "total": total, "matches": total is None or abs(s - total) <= 1, "fixes": [], "suggestions": []}
    if total is None or info["matches"] or not rows:
        return rows, info
    diff, cand = total - s, [(i, v, v - r["amount"], c, why) for i, r in enumerate(rows) for v, c, why in _readings(r)]
    hits = [(c, [(i, v, why)]) for i, v, d, c, why in cand if abs(d - diff) <= 1]
    if not hits:
        by = defaultdict(list)
        for x in cand:
            by[round(x[2])].append(x)
        for x in cand:
            for k in (-1, 0, 1):
                for z in by.get(round(diff - x[2]) + k, []):
                    if z[0] > x[0] and abs(x[2] + z[2] - diff) <= 1:
                        hits.append((x[3] + z[3], [(x[0], x[1], x[4]), (z[0], z[1], z[4])]))
    if hits:
        hits.sort(key=lambda h: h[0])
        same = [h for h in hits if h[0] <= hits[0][0] + .01 and h[1] != hits[0][1]]

        def show(h):
            return [{"row": i, "from": rows[i]["amount"], "to": round(v, 2), "why": why} for i, v, why in h[1]]
        # Only quantity × rate is strong enough evidence to change a number. A lookalike digit is a suggestion for the user.
        if not same and all(why == "quantity × rate" for *_, why in hits[0][1]):
            info["fixes"] = show(hits[0])
            rows = [dict(r) for r in rows]
            for f in info["fixes"]:
                rows[f["row"]]["amount"] = f["to"]
            info["matches"], info["sum"] = True, round(sum(r["amount"] for r in rows), 2)
        else:
            info["suggestions"] = [show(h) for h in hits[:3]]
    return rows, info


GLUED = re.compile(r"(?<=\d)\s*([x×*=@])\s*(?=\d)", re.I)      # "3x8,800=26,400" is three numbers


def _split_sums(ws):
    """Give each number of a sum printed without spaces its own box."""
    out = []
    for t, (x0, y0, x1, y1) in ws:
        parts = GLUED.sub(r" \1 ", t).split() if GLUED.search(t) else [t]
        step, at = (x1 - x0) / max(sum(map(len, parts)), 1), x0
        for q in parts:
            out.append((q, (at, y0, at + step * len(q), y1)))
            at += step * len(q)
    return out


def pdf_words(data: bytes):
    """[page words]. Falls back to OCR for pages without a text layer."""
    import pdfplumber
    pages = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        if len(pdf.pages) > 30:
            raise ValueError("the PDF has more than 30 pages")
        for p in pdf.pages:
            ws = [(w["text"], (1000 * w["x0"] / p.width, 1000 * w["top"] / p.height, 1000 * w["x1"] / p.width, 1000 * w["bottom"] / p.height))
                  for w in p.extract_words(x_tolerance=1.5)]
            pages.append(_split_sums(ws) if len(ws) >= 8 else ocr_words(np.array(p.to_image(resolution=200).original.convert("RGB"))))
    return pages


_OCR = None


def _straighten(res, width):
    """Undo tilt and perspective. In a photo the text lines slope, so a name on the left sits level with the wrong amount on the right.
    The slope of the long text boxes, which may change down the page, says how far to move each box."""
    lines = []
    for q, *_ in res:
        dx = (q[1][0] - q[0][0] + q[2][0] - q[3][0]) / 2
        if dx > .08 * width:
            lines.append((sum(p[1] for p in q) / 4, (q[1][1] - q[0][1] + q[2][1] - q[3][1]) / 2 / dx, dx))
    if len(lines) < 6:
        return res
    y, slope, w = map(np.array, zip(*lines))
    keep = abs(slope - np.median(slope)) < .03
    if keep.sum() < 6:
        return res
    b, a = np.polyfit(y[keep], slope[keep], 1, w=np.sqrt(w[keep])) if np.ptp(y[keep]) > .2 * width else (0.0, np.median(slope[keep]))
    return [([[p[0], p[1] - (a + b * p[1]) * (p[0] - width / 2)] for p in q], text, score) for q, text, score in res]


def ocr_words(img):
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    res, _ = _OCR(img[:, :, ::-1])
    h, w = img.shape[:2]
    out = []
    for quad, text, _score in _straighten(res or [], w):
        x0, x1 = min(q[0] for q in quad), max(q[0] for q in quad)
        y0, y1 = min(q[1] for q in quad), max(q[1] for q in quad)
        step, pos = (x1 - x0) / max(len(text), 1), 0
        text = re.sub(r"(?<!\S)(\d{1,2})(?=[A-Z][a-z]{2})", r"\1 ", text)      # "4Infusion set": the quantity ran into the name
        for t in text.split():        # OCR returns phrases; share the box out by character count
            pos = text.index(t, pos)
            out.append((t, (1000 * (x0 + pos * step) / w, 1000 * y0 / h, 1000 * (x0 + (pos + len(t)) * step) / w, 1000 * y1 / h)))
            pos += len(t)
    return _split_sums(out)


def read_bill(data: bytes, filename="", tagger=None, check=True):
    if data[:4] == b"%PDF":
        pages = pdf_words(data)
    else:
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        im.thumbnail((2400, 2400))
        pages = [ocr_words(np.array(im))]
    tagger = tagger or LayoutTagger()
    return parse_pages(pages, tagger, check)


def parse_pages(pages, tagger, check=True):
    if tagger and (hit := receipt_rows([(w, (b[0], b[1] + 1000 * n, b[2], b[3] + 1000 * n)) for n, ws in enumerate(pages) for w, b in ws])):
        rows, total = hit
        rows, info = reconcile(rows, total)
        return rows, {**info, "category_totals": [], "not_charges": []}
    rows, paid, totals, marks = [], [], [], []
    for ws in pages:
        ws = reading_order(ws)
        if tagger:
            r, p, t = rows_from_tags(ws, tagger(ws))
            _sections(ws, r)
            if r and rows and r[0]["section"] is None:      # a section can run over to the next page
                for x in itertools.takewhile(lambda x: x["section"] is None, r):
                    x["section"] = rows[-1].get("section")
            totals = [v for v, _ in t] + totals
            marks += [(v, len(rows) + sum(x["y"] < y for x in r)) for v, y in t]
            paid += p
        else:
            r, t = heuristic_rows(ws)
            totals = [t] + totals if t else totals
        rows += r
    if tagger:
        top, also = max(totals, default=0), []
        name = lambda x: {"name": x["line"] or x["desc"], "amount": x["amount"]}  # noqa: E731
        if not any(abs(sum(x["amount"] for x in fold_totals(rows, [v])[0]) - v) <= 1 for v in totals) and (hit := unlabelled_total(rows)):
            rows, top, below = hit
            totals, marks, paid = [top], [], paid + [name(x) for x in below]
        if top and (hit := most_detailed(rows, top, marks)):
            rows, also = hit
            marks = []
        # Nothing below the final printed total is a charge, if the rows above it already explain that total.
        for v, n in marks:
            if v == top and n < len(rows) and abs(sum(x["amount"] for x in fold_totals(rows[:n], [v])[0]) - v) <= 1:
                paid += [name(x) for x in rows[n:]]
                rows = rows[:n]
                break
        printed = rows
        rows, repeats, total = fold_totals(rows, [v for v in totals if v >= top / 2])   # smaller ones are section subtotals
        _sections_from_totals(printed, repeats)
        repeats = also + repeats
    else:
        repeats, total = [], totals[0] if totals else None
    if check:
        rows, info = reconcile(rows, total)
    else:
        info = {"sum": round(sum(r["amount"] for r in rows), 2), "total": total}
    info["category_totals"] = [{"name": r["desc"], "amount": r["amount"]} for r in repeats]
    info["not_charges"] = paid
    for r in rows:
        if not r.get("qty") or r["qty"] <= 0:
            r["qty"] = 1.0
    return rows, info
