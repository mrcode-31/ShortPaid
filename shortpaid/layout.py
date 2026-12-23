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
SKIP = re.compile(r"\b(sub ?-?total|total|grand|net payable|advance|deposit|discount|balance|page|bill no|uhid|sum insured|gross bill)\b", re.I)


def to_number(t):
    t = re.sub(r"[^\d.]", "", t.replace("/-", ""))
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


def rows_from_tags(words, probs):
    """Anchor a row at each AMOUNT and attach the closest description, quantity and rate."""
    tag = [TAGS[i] for i in probs.argmax(1)]
    mid = [(w[1][1] + w[1][3]) / 2 for w in words]
    heights = [w[1][3] - w[1][1] for w in words]
    hgt = float(np.median(heights)) if heights else 10
    amts = [i for i, t in enumerate(tag) if t == "AMOUNT" and to_number(words[i][0]) is not None]
    amts.sort(key=lambda i: mid[i])
    rows = [{"desc": [], "qty": None, "rate": None, "amount": to_number(words[i][0]), "y": mid[i], "conf": float(probs[i].max())} for i in amts]
    totals = [(float(probs[i, TAGS.index("TOTAL")]), to_number(words[i][0])) for i, t in enumerate(tag) if t == "TOTAL" and to_number(words[i][0])]
    if rows:
        ys = np.array([r["y"] for r in rows])
        for i, t in enumerate(tag):
            if t not in ("DESC", "QTY", "RATE") or DATE.match(words[i][0]):
                continue
            d = mid[i] - ys
            # Wrapped descriptions continue below their amount, so prefer the row at or just above.
            ok = np.flatnonzero((d > -hgt * .6) & (d < hgt * 4.5)) if t == "DESC" else np.flatnonzero(abs(d) < hgt * .7)
            if not len(ok):
                continue
            j = int(ok[np.argmin(np.where(d[ok] < -hgt * .6, 1e9, abs(d[ok])))]) if t != "DESC" else int(ok[-1])
            if t == "DESC":
                rows[j]["desc"].append((round(mid[i] / max(hgt * .6, 1)), words[i][1][0], words[i][0]))
            else:
                rows[j][t.lower()] = to_number(words[i][0])
    out = [{**r, "desc": " ".join(w for *_, w in sorted(r["desc"]))} for r in rows if r["desc"] and r["amount"]]
    return out, (max(totals)[1] if totals else None)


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
            pages.append(ws if len(ws) >= 8 else ocr_words(np.array(p.to_image(resolution=200).original.convert("RGB"))))
    return pages


_OCR = None


def ocr_words(img):
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    res, _ = _OCR(img[:, :, ::-1])
    h, w = img.shape[:2]
    out = []
    for quad, text, _score in res or []:
        x0, x1 = min(q[0] for q in quad), max(q[0] for q in quad)
        y0, y1 = min(q[1] for q in quad), max(q[1] for q in quad)
        step, pos = (x1 - x0) / max(len(text), 1), 0
        for t in text.split():        # OCR returns phrases; share the box out by character count
            pos = text.index(t, pos)
            out.append((t, (1000 * (x0 + pos * step) / w, 1000 * y0 / h, 1000 * (x0 + (pos + len(t)) * step) / w, 1000 * y1 / h)))
            pos += len(t)
    return out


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
    rows, total = [], None
    for ws in pages:
        ws = reading_order(ws)
        r, t = rows_from_tags(ws, tagger(ws)) if tagger else heuristic_rows(ws)
        rows += r
        total = t or total
    if check:
        rows, info = reconcile(rows, total)
    else:
        info = {"sum": round(sum(r["amount"] for r in rows), 2), "total": total}
    for r in rows:
        if not r.get("qty") or r["qty"] <= 0:
            r["qty"] = 1.0
    return rows, info
