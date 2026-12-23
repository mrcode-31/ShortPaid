"""Draws synthetic hospital bills with a known tag for every word, for training and testing the reader."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth

W, H = A4
TAGS = ["O", "DESC", "QTY", "RATE", "AMOUNT", "TOTAL"]
HEAD = {"sr": ["Sr", "S.No", "#", "Sl No"], "date": ["Date", "Dt", "Bill Date"], "code": ["Code", "Item Code", "HSN"],
        "desc": ["Particulars", "Description", "Service Name", "Item", "Charge Details"], "qty": ["Qty", "Units", "No", "Days/Qty"],
        "rate": ["Rate", "Unit Price", "Price", "Rate (Rs)"], "disc": ["Disc", "Less"], "amount": ["Amount", "Amt", "Net Amount", "Amount (Rs)", "Total"]}
HELD_HEAD = {"sr": ["Line"], "date": ["Service Dt"], "code": ["Tariff ID"], "desc": ["Head of Charge", "Narration"], "qty": ["Nos."],
             "rate": ["Per Unit"], "disc": ["Concession"], "amount": ["Payable", "Value INR"]}
TOTALS = ["Grand Total", "Total Amount", "Net Payable", "Bill Total", "Total Bill Amount"]
HELD_TOTALS = ["Gross Bill Value", "Total Hospital Charges"]


@dataclass
class Page:
    strings: list = field(default_factory=list)   # (x, y_top, text, font, size, tag, row)

    def put(self, x, y, text, font, size, tag="O", row=-1, align="left"):
        if align == "right":
            x -= stringWidth(text, font, size)
        self.strings.append((x, y, text, font, size, tag, row))

    def words(self):
        """[(text, (x0, y0, x1, y1) in 0..1000, tag, row)]"""
        out = []
        for x, y, text, font, size, tag, row in self.strings:
            for w in text.split(" "):
                wd = stringWidth(w, font, size)
                if w:
                    out.append((w, (1000 * x / W, 1000 * (y - size * .8) / H, 1000 * (x + wd) / W, 1000 * (y + size * .2) / H), tag, row))
                x += wd + stringWidth(" ", font, size)
        return out


def money(v, style):
    s = f"{v:,.2f}" if style != "plain" else f"{v:.2f}"
    if style == "indian":
        whole, dec = f"{v:.2f}".split(".")
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        s = ",".join([x for x in [head, *parts, tail] if x]) + "." + dec
    return s


def draw(bill, r: random.Random, held_out=False):
    """bill: [(description, amount, qty, category)]. Returns (pages, grand_total)."""
    heads, totals = (HELD_HEAD, HELD_TOTALS) if held_out else (HEAD, TOTALS)
    font = r.choice(["Times-Roman", "Courier"] if held_out else ["Helvetica", "Helvetica", "Times-Roman"])
    bold, size = {"Helvetica": "Helvetica-Bold", "Times-Roman": "Times-Bold", "Courier": "Courier-Bold"}[font], r.choice([8, 9, 9, 10])
    if font == "Courier":
        size = 8
    order = r.choice([["sr", "desc", "rate", "qty", "disc", "amount"], ["code", "date", "desc", "qty", "amount"]] if held_out else [
        ["sr", "desc", "qty", "rate", "amount"], ["date", "desc", "qty", "rate", "amount"], ["desc", "qty", "amount"], ["sr", "date", "desc", "amount"],
        ["sr", "code", "desc", "qty", "rate", "amount"], ["desc", "amount"], ["sr", "desc", "rate", "qty", "amount"], ["date", "code", "desc", "qty", "rate", "disc", "amount"]])
    width = {"sr": 28, "date": 58, "code": 52, "qty": 48, "rate": 66, "disc": 46, "amount": 78}
    left, right = r.randint(28, 50), W - r.randint(28, 50)
    dw = right - left - sum(width[c] for c in order if c != "desc")
    xs, x = {}, left
    for c in order:
        xs[c] = (x, x + (dw if c == "desc" else width[c]))
        x = xs[c][1]
    style, gap = r.choice(["plain", "comma", "indian"]), size + r.choice([3, 5, 7])
    hd = {c: r.choice(heads[c]) for c in order}
    page, pages = Page(), []

    def cell(c, y, text, tag="O", row=-1, f=None):
        if c in ("qty", "rate", "disc", "amount"):
            page.put(xs[c][1] - 3, y, text, f or font, size, tag, row, "right")
        else:
            page.put(xs[c][0], y, text, f or font, size, tag, row)

    def header(y):
        for c in order:
            cell(c, y, hd[c], f=bold)
        return y + gap + 3

    y = r.randint(40, 60)
    page.put(left, y, r.choice(["Sunrise Multispeciality Hospital", "City Care Hospital", "Shree Medical Centre", "Lakeview Institute of Medical Sciences"]), bold, size + 5)
    y += 18
    page.put(left, y, r.choice(["Plot 12, MG Road, Pune 411001", "Sector 8, Rohini, Delhi 110085", "14 Lake Rd, Kochi 682001"]) + f"  Ph {r.randint(7000000000, 9999999999)}", font, size)
    y += 18
    info = [f"Bill No: {r.randint(10000, 999999)}", f"UHID: {r.randint(10 ** 6, 10 ** 7)}", f"Age: {r.randint(18, 80)}", f"Ward: {r.randint(100, 500)}",
            f"Admitted: {r.randint(1, 28):02d}/{r.randint(1, 12):02d}/2023", f"Sum Insured: {r.choice([300000, 500000])}"]
    r.shuffle(info)
    for i, t in enumerate(info[:r.randint(3, 6)]):
        page.put(left + (i % 2) * 260, y + (i // 2) * (size + 4), t, font, size)
    y = header(y + 3 * (size + 4) + 14)
    sections = r.random() < .4
    bill = sorted(bill, key=lambda b: b[3]) if sections else list(bill)
    last, sub, total = None, 0.0, 0.0
    for i, (desc, amt, qty, cat) in enumerate(bill):
        if y > H - 90:
            pages.append(page)
            page = Page()
            y = header(50)
        if sections and cat != last:
            if last is not None and r.random() < .8:
                page.put(xs["amount"][1] - 100, y, "Sub Total", bold, size, align="right")
                cell("amount", y, money(sub, style), f=bold)
                y += gap
            page.put(left, y, str(cat.value).replace("_", " ").title() + " Charges", bold, size)
            y, last, sub = y + gap, cat, 0.0
        unit = amt / qty
        cell_txt = {"sr": str(i + 1), "date": f"{r.randint(1, 28):02d}/{r.randint(1, 12):02d}/23", "code": f"{r.randint(1000, 99999)}", "disc": "0.00"}
        for c in order:
            if c in cell_txt:
                cell(c, y, cell_txt[c])
        lines, cur = [], ""
        for w in desc.split():
            if stringWidth(cur + " " + w, font, size) > dw - 8 and cur:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        for k, t in enumerate(lines[:3]):
            page.put(xs["desc"][0], y + k * (size + 1), t, font, size, "DESC", i)
        if "qty" in order:
            cell("qty", y, str(int(qty)) if r.random() < .7 else f"{qty:.2f}", "QTY", i)
        if "rate" in order:
            cell("rate", y, money(unit, style), "RATE", i)
        cell("amount", y, money(amt, style), "AMOUNT", i)
        y += gap + (len(lines) - 1) * (size + 1)
        sub += amt
        total += amt
    y += 6
    total = round(total, 2)
    page.put(xs["amount"][1] - 100, y, r.choice(totals), bold, size, align="right")
    cell("amount", y, money(total, style), "TOTAL", f=bold)
    if r.random() < .5:
        y += gap
        page.put(xs["amount"][1] - 100, y, r.choice(["Advance Paid", "Deposit"]), font, size, align="right")
        cell("amount", y, money(r.randint(5, 50) * 1000, style))
    page.put(left, y + 34, r.choice(["This is a computer generated bill.", "E. & O. E.  Authorised Signatory", "Subject to local jurisdiction"]), font, size - 1)
    return pages + [page], total


GROUPS = {"room": ["Room & bed", "Accommodation"], "icu": ["Critical care", "Intensive care"], "nursing": ["Nursing care", "Nursing"], "professional": ["Doctor fees", "Consultation & surgeon"],
          "ot": ["Procedures", "Cardiac & vascular", "Theatre & procedures"], "pharmacy": ["Pharmacy", "Drugs & medicines"], "consumable": ["Consumables", "Medical supplies"],
          "implant": ["Implant charges", "Implants & devices"], "diagnostic": ["Investigations", "Laboratory & imaging"], "non_medical": ["Other charges", "Administrative charges"]}
HELD_GROUPS = {"room": ["Stay charges"], "icu": ["ICU stay"], "nursing": ["Nurse services"], "professional": ["Medical professionals"], "ot": ["Interventions", "Surgery & theatre"],
               "pharmacy": ["Medication"], "consumable": ["Disposables"], "implant": ["Prosthetics"], "diagnostic": ["Tests"], "non_medical": ["Miscellaneous"]}
NOTES = ["Source provisional bill dated {d}, packet page {n}. Category totals include the indented items.", "Printed on {d} at 14:{m}. Page {n} of {n2}", "Bill summary continues on page {n}.",
         "See page {n} for receipts and page {n2} for insurer approval.", "Computer generated copy, not valid without seal. {n} / {n2}", "Payment due within {m} days. Helpline 1800 {m} {m2}"]
HELD_NOTES = ["Refer annexure {n} for tariff. Prepared {d} by desk {m}.", "Sheet {n} out of {n2}", "This statement has {n2} sheets and replaces the one issued {d}"]
PAID = ["Amount received on provisional bill", "Less advance", "Amount paid", "Receipts to date", "Paid by patient", "Advance received"]
HELD_PAID = ["Deposit adjusted", "Already received from attendant"]
NET = ["Net provisional amount", "Net amount", "Balance due", "Net bill"]
WORDS = "one two three four five six seven eight nine ten twenty thirty forty fifty sixty seventy eighty ninety hundred thousand lakh".split()


def draw_grouped(bill, r: random.Random, held_out=False):
    """A modern summary bill: category totals printed above their indented breakdown, then payments, notes and page numbers.
    Category rows are tagged like items. Which rows repeat others is decided later, by arithmetic."""
    groups, notes, paid = (HELD_GROUPS, HELD_NOTES, HELD_PAID) if held_out else (GROUPS, NOTES, PAID)
    font = r.choice(["Times-Roman", "Courier"] if held_out else ["Helvetica", "Helvetica", "Times-Roman"])
    bold = {"Helvetica": "Helvetica-Bold", "Times-Roman": "Times-Bold", "Courier": "Courier-Bold"}[font]
    size = 8 if font == "Courier" else r.choice([8, 9, 10, 11])
    left, right, gap = r.randint(20, 60), W - r.randint(20, 60), size + r.choice([5, 8, 12])
    style, qty_col, indent = r.choice(["comma", "indian", "indian", "plain"]), r.random() < .3, r.choice([0, 8, 14, 20])
    pad, pages, page, y = r.randint(0, 12), [], Page(), r.randint(30, 60)
    note = lambda: r.choice(notes).format(d=f"{r.randint(1, 28):02d} Dec 2024", n=r.randint(1, 5), n2=r.randint(2, 9), m=r.randint(10, 59), m2=r.randint(1000, 9999))  # noqa: E731
    page.put(left, y, r.choice(["Provisional hospital bill", "Final bill", "Interim bill summary", "Inpatient bill"]), bold, size + r.randint(4, 11))
    y += gap + 6
    page.put(left, y, r.choice(["Sunrise Multispeciality Hospital, Sector 8, Delhi", "City Care Hospital, Pune", "Lakeview Institute, Kochi"]), font, size)
    y += gap + 10
    for t in r.sample(["PATIENT", "Mr. Test Patient", f"IP No. 26/{r.randint(1000, 99999)}  |  Reg. No. {r.randint(1000, 99999)}", f"Admission {r.randint(1, 28)} Nov 2024, 1:{r.randint(10, 59)} PM  Discharge {r.randint(1, 28)} Dec 2024, 3:24 PM",
                       "Consultant  Dr. A Example (Cardiologist)", "Sponsor  Example Insurance (credit)", f"Ward {r.randint(1, 9)}  Bed {r.randint(100, 500)}", f"Age {r.randint(18, 90)}"], r.randint(3, 8)):
        page.put(left + pad, y, t, font, size)
        y += gap
    y += 6
    if r.random() < .5:
        page.put(left, y, r.choice(["Itemized charges", "Charges", "Bill details"]), bold, size + 3)
        y += gap + 6

    def header(y):
        page.put(left + pad, y, r.choice(["Head of Charge", "Narration"] if held_out else ["Particulars", "Description", "Service"]), bold, size)
        if qty_col:
            page.put(right - 120, y, "Qty", bold, size, align="right")
        page.put(right - pad, y, r.choice(["Payable", "Value INR"] if held_out else ["Amount (INR)", "Amount", "Total (Rs)"]), bold, size, align="right")
        return y + gap + 3

    def line(y, text, amt, f, x=0, qty=None, row=-1):
        lines, cur = [], ""
        for w in text.split():
            if cur and stringWidth(cur + " " + w, f, size) > right - left - 200:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        for k, t in enumerate([*lines, cur][:3]):
            page.put(left + pad + x, y + k * (size + 1), t, f, size, "DESC", row)
        if qty_col and qty:
            page.put(right - 120, y, str(int(qty)), font, size, "QTY", row, "right")
        page.put(right - pad, y, money(amt, style), f, size, "AMOUNT", row, "right")
        return y + gap + min(len(lines), 2) * (size + 1)

    y, total, by = header(y), 0.0, {}
    for b in bill:
        by.setdefault(str(getattr(b[3], "value", b[3])), []).append(b)
    order = list(by)
    r.shuffle(order)
    row = 0
    for c in order:
        items = by[c]
        shown = [(f"{d} {k + 1}" if r.random() < .15 and not d[-1:].isdigit() else d, round(a, 2), q) for k, (d, a, q, _) in enumerate(items)]
        by[c] = shown
        grouped = len(shown) > 1 or r.random() < .2
        if y > H - 130 - gap * 2:
            page.put(r.choice([left, W / 2, right - 40]), H - 25, f"Page {len(pages) + 1}", font, size - 1)
            pages.append(page)
            page = Page()
            y = header(50)
        if grouped:
            y = line(y, r.choice(groups.get(c, ["Other"])), round(sum(a for _, a, _ in shown), 2), bold)
        for d, a, q in shown:
            if y > H - 130:
                pages.append(page)
                page = Page()
                y = header(50)
            y = line(y, d, a, font, indent if grouped else 0, q, row)
            total += a
            row += 1
    total, y = round(total, 2), y + 8
    page.put(left + pad, y, r.choice(HELD_TOTALS if held_out else TOTALS + ["Total bill amount", "Total"]), bold, size)
    page.put(right - pad, y, money(total, style), bold, size, "TOTAL", align="right")
    y += gap
    if r.random() < .7:
        adv = min(r.randint(1, 50) * 1000, int(total))
        page.put(left + pad, y, r.choice(paid), font, size)
        page.put(right - pad, y, money(adv, style), font, size, align="right")
        y += gap + 4
        page.put(left + pad, y, r.choice(NET), bold, size + 2)
        page.put(right - pad, y, money(total - adv, style), bold, size + 2, align="right")
        y += gap
    if r.random() < .5:
        page.put(left, y + 6, r.choice(["Net amount in words ", "Rupees "]) + " ".join(r.choice(WORDS) for _ in range(r.randint(4, 9))) + " rupees only.", font, size - 1)
        y += gap
    for _ in range(r.randint(0, 3)):
        page.put(left, y + 12, note(), font, size - 1)
        y += gap
    if r.random() < .6:
        page.put(r.choice([left, W / 2, right - 40]), H - 25, r.choice([f"{len(pages) + 1}", f"Page {len(pages) + 1}", note()]), font, size - 1)
    return pages + [page], total, [(d, a, q, c) for c in order for d, a, q in by[c]]


def to_pdf(pages, path):
    from reportlab.pdfgen.canvas import Canvas
    c = Canvas(str(path), pagesize=A4)
    for p in pages:
        for x, y, text, font, size, *_ in p.strings:
            c.setFont(font, size)
            c.drawString(x, H - y, text)
        c.showPage()
    c.save()
