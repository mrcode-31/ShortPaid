"""Bill reading on layouts never seen in training: headings, column orders and fonts are all held out."""
import io, json, pathlib, random, re, sys, tempfile, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from layout_data import grouped  # noqa: E402
from shortpaid import billgen as B, layout as L, synth  # noqa: E402
N, SCANS = 60, 12
tagger = L.LayoutTagger()


def norm(s):
    # A code in front of the item name ("25511 BUN") may be read as its own column. That does not change the item.
    return "".join(c for c in re.sub(r"^\d{4,}\s+", "", re.sub(r"^\d{4,}\s+", "", s.lower())) if c.isalnum())


def score(rows, bill):
    """A line counts when amount and description both match."""
    left, hit = [(norm(d), round(a, 2)) for d, a, *_ in bill], 0
    for r in rows:
        for x in left:
            if abs(x[1] - r["amount"]) < .01 and (norm(r["desc"]) == x[0] or (len(x[0]) > 4 and sum(a == b for a, b in zip(norm(r["desc"]), x[0])) > .85 * max(len(x[0]), len(norm(r["desc"]))))):
                left.remove(x); hit += 1
                break
    return hit


def make(seed, held=True):
    r = random.Random(seed); pol = synth.make_policy(r); bill = synth.make_bill(r, synth.Hospital(300 + seed % 20, .8), pol)
    pages, total = B.draw(bill, r, held); f = tempfile.mktemp(suffix=".pdf"); B.to_pdf(pages, f)
    return bill, total, pathlib.Path(f).read_bytes()


def make_grouped(seed):
    pages, total, items = grouped(seed, 300 + seed % 20, True); f = tempfile.mktemp(suffix=".pdf"); B.to_pdf(pages, f)
    return items, total, pathlib.Path(f).read_bytes()


methods = [("text heuristic", None), ("layout model", tagger)]
if (ROOT / "models/layoutlmv3_bill").exists():
    from lmv3 import LayoutLMv3Tagger  # noqa: E402
    methods.append(("LayoutLMv3 (comparison)", LayoutLMv3Tagger()))
res = {}
sets = {"digital, unseen layouts": [make(30000 + i) for i in range(N)], "digital, familiar layouts": [make(40000 + i, False) for i in range(N // 2)],
        "digital, category totals, unseen layouts": [make_grouped(50000 + i) for i in range(N)]}
for name, data in sets.items():
    words = [L.pdf_words(d) for *_, d in data]
    for m, t in methods[:2] if "category" in name else methods:      # LayoutLMv3 was trained before these bills existed
        t1 = time.time(); hit = got = want = exact = 0
        for (bill, total, _), ws in zip(data, words):
            rows, info = L.parse_pages(ws, t, check=False); h = score(rows, bill); hit += h; got += len(rows); want += len(bill)
            exact += h == len(bill) == len(rows) and info["total"] is not None and abs(info["total"] - total) < .01
        res.setdefault(name, {})[m] = {"bills": len(data), "line_precision": round(hit / got, 4), "line_recall": round(hit / want, 4), "bills_perfect": round(exact / len(data), 3), "seconds_per_bill": round((time.time() - t1) / len(data), 3)}
        print(name, m, res[name][m], flush=True)
import pypdfium2  # noqa: E402


def scan(data):
    r = np.random.default_rng(len(data[0])); pages = []
    for p in pypdfium2.PdfDocument(data[2]):
        im = p.render(scale=200 / 72).to_pil().convert("RGB").rotate(r.uniform(-.6, .6), fillcolor="white")
        a = np.asarray(im).astype(np.int16) + r.normal(0, 10, (im.height, im.width, 1)).astype(np.int16)
        pages.append(L.ocr_words(np.clip(a, 0, 255).astype(np.uint8)))
    return data[0], data[1], pages


for name in ("digital, unseen layouts", "digital, category totals, unseen layouts"):
    t0 = time.time(); scans = [scan(d) for d in sets[name][:SCANS]]; spent = time.time() - t0; key = name.replace("digital", "scanned")
    for m, t in methods[1:2] if "category" in name else methods[1:]:
        hit = got = want = 0; t1 = time.time()
        for bill, total, pages in scans:
            rows, _ = L.parse_pages(pages, t, check=False); hit += score(rows, bill); got += len(rows); want += len(bill)
        res.setdefault(key, {})[m] = {"bills": SCANS, "line_precision": round(hit / got, 4), "line_recall": round(hit / want, 4), "seconds_per_bill": round((spent + time.time() - t1) / SCANS, 1)}
    print(key, res[key], flush=True)
# Arithmetic check: damage one or two digits per bill, as OCR would, and see whether the total repairs them.
g = random.Random(4); out = {"repaired": 0, "left_flagged": 0, "wrong_repair": 0, "bills": 0}
for bill, total, _ in sets["digital, unseen layouts"] + sets["digital, familiar layouts"]:
    rows = [{"desc": d, "amount": round(a, 2), "qty": q, "rate": round(a / q, 2) if g.random() < .5 else None} for d, a, q, _ in bill]
    for i in g.sample(range(len(rows)), g.choice([1, 1, 2])):
        s = f"{rows[i]['amount']:.2f}"; k = g.choice([j for j, c in enumerate(s) if c in L.CONFUSE and j < len(s) - 3]); alts = [c for c in L.CONFUSE[s[k]] if not (k == 0 and c == "0")]
        rows[i]["amount"] = float(s[:k] + g.choice(alts) + s[k + 1:])
    fixed, info = L.reconcile(rows, total); ok = all(abs(f["amount"] - round(b[1], 2)) < .01 for f, b in zip(fixed, bill)); out["bills"] += 1
    out["repaired" if ok else "left_flagged" if not info["matches"] else "wrong_repair"] += 1
    out["cause_suggested"] = out.get("cause_suggested", 0) + bool(info["suggestions"])
res["arithmetic_check_on_damaged_amounts"] = out; print(out)
(ROOT / "results/reading.json").write_text(json.dumps(res, indent=1))
