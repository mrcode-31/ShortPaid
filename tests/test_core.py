from datetime import date

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from shortpaid import clauses, layout, rulebook
from shortpaid.domain import CATS, BillLine, Claim, Policy
from shortpaid.engine import ROOM_RULES, Rule, calculate, rule_for
from shortpaid.infer import infer


def example(paid, **kw):
    pol = Policy(sum_insured=500000, room_cap=5000, room_scope="associated")
    return Claim(policy=pol, paid=paid, differential_billing=True, lines=[
        BillLine.known("Room", 32000, "room", 4), BillLine.known("Surgeon", 80000, "professional"),
        BillLine.known("Medicines and tests", 60000, "pharmacy")], **kw)


def test_worked_example_from_the_plan():
    r = infer(example(107500))
    assert r["verdict"] == "underpaid"
    assert r["disputable"]["mean"] == pytest.approx(22500, abs=1)
    assert "including medicines" in r["explanations"][0]["text"]
    assert r["explanations"][0]["probability"] > .9


def test_insurer_is_right():
    r = infer(example(130000))
    assert r["verdict"] == "insurer_correct" and r["disputable"]["mean"] < 1


def test_unexplained_payment_is_not_forced_to_fit():
    r = infer(example(99123))
    assert r["p_unexplained"] > .5 and r["verdict"] == "underpaid_unexplained"


def test_dropped_line_is_found():
    c = example(0)
    c.lines.append(BillLine.known("MRI Brain", 9137, "diagnostic"))
    c = c.model_copy(update={"paid": 130000})
    top = infer(c)["explanations"][0]
    assert top["dropped_line"] == 3


def test_uncertain_line_gives_range_and_question():
    c = example(107500)
    c.lines.append(BillLine(description="OT DISP KIT", amount=12000, probs={"consumable": .5, "ot": .5}))
    c = c.model_copy(update={"paid": 115000})
    r = infer(c)
    assert r["disputable"]["high"] - r["disputable"]["low"] == pytest.approx(4500, abs=2)
    assert r["questions"][0]["line"] == 3 and r["questions"][0]["spread_after"] == 0


@pytest.mark.parametrize("start,filed,expect", [
    (date(2019, 1, 1), None, False), (date(2020, 12, 1), None, None),
    (date(2020, 12, 1), date(2020, 11, 1), True), (date(2022, 1, 1), None, True),
    (date(2024, 5, 28), None, True), (date(2025, 1, 1), None, False), (None, None, None)])
def test_dates(start, filed, expect):
    assert rulebook.protection_in_force(start, filed) is expect


def test_regulation_overrides_harsher_wording_only_while_in_force():
    p = Policy(sum_insured=5e5, room_cap=5000, room_scope="all")
    assert rulebook.room_scope(p, date(2022, 1, 1)).scope == "associated"
    assert rulebook.room_scope(p, date(2025, 1, 1)).scope == "all"


lines = st.lists(st.builds(lambda a, c, q: BillLine.known("x", a, c, q), st.integers(1, 200000),
                           st.sampled_from(CATS), st.integers(1, 9)), min_size=1, max_size=10)
rules = st.builds(Rule, room=st.sampled_from(ROOM_RULES), cap=st.integers(500, 20000).map(float),
                  icu_cap=st.none() | st.just(9000.0), no_non_medical=st.booleans(), no_consumables=st.booleans(),
                  copay=st.sampled_from([0., 10., 20.]), deductible=st.sampled_from([0., 5000.]),
                  sublimit=st.none() | st.just(60000.), sum_insured=st.just(300000.))


def _claim(ls):
    return Claim(policy=Policy(sum_insured=300000), lines=ls, paid=0)


@given(lines, rules)
@settings(max_examples=150, deadline=None)
def test_payable_is_bounded_and_monotone(ls, r):
    c = _claim(ls)
    p = calculate(c, r)["payable"]
    assert -0.01 <= p <= min(c.billed, 300000) + 0.01
    assert calculate(c, r.with_(copay=min(100, r.copay + 10)))["payable"] <= p + .01
    assert calculate(c, r.with_(cap=r.cap * 2))["payable"] >= p - .01
    order = [calculate(c, r.with_(room=s))["payable"] for s in ROOM_RULES]
    assert all(a >= b - .01 for a, b in zip(order, order[1:]))


@given(lines)
@settings(max_examples=40, deadline=None)
def test_paying_the_fair_amount_never_flags(ls):
    pol = Policy(sum_insured=300000, room_cap=3000, room_scope="associated", copay_pct=10)
    c = _claim(ls).model_copy(update={"policy": pol, "differential_billing": True})
    c = c.model_copy(update={"paid": calculate(c, rule_for(pol, "associated"))["payable"]})
    r = infer(c)
    assert r["disputable"]["mean"] <= 1 and r["verdict"] == "insurer_correct"
    assert np.isclose(sum(sum(d.values()) for d in r["line_posteriors"]), len(ls), atol=.01)


def test_nursing_added_to_room_ratio():
    """The insurer's mistake in Ombudsman award AHD-G-049-1718-0018."""
    pol = Policy(sum_insured=500000, room_cap=5000, room_scope="associated")
    c = Claim(policy=pol, paid=0, differential_billing=True, lines=[
        BillLine.known("Room", 30000, "room", 4), BillLine.known("Nursing", 4000, "nursing"),
        BillLine.known("Surgeon", 71000, "professional"), BillLine.known("Drugs", 23000, "pharmacy")])
    used = rule_for(pol, "associated").with_(nursing_in_cap=True)
    c = c.model_copy(update={"paid": calculate(c, used)["payable"]})
    r = infer(c)
    assert "counting nursing" in r["explanations"][0]["text"] and r["verdict"] == "underpaid"


def test_percent_limit_in_rupee_field_is_moved_and_gaps_are_filled():
    q = "Room rent up to 1% of the Sum Insured per day"
    t = clauses.fix_unit(clauses.Term(field="room_cap", value="1", quote=q))
    assert t.field == "room_cap_pct" and clauses.check(t, q) == (1.0, None)
    wording = q + ". A co-payment of 10% applies."
    got = clauses.fill_gaps({"room_cap_pct": {"value": 1.0, "quote": q}}, wording)
    assert got["copay_pct"]["value"] == 10 and "room_cap" not in got


def summary_bill():
    """A one-page provisional bill: category totals above their items, a payment, a net amount and page numbers in the notes."""
    from shortpaid import billgen as B
    p = B.Page()
    for y, t in ((40, "Provisional hospital bill"), (60, "Example Care Hospital, Sector 1, Delhi"), (90, "Mr. Test Patient"), (105, "IP No. 26/11111 | Reg. No. 22222"),
                 (120, "Admission 03 Nov 2024, 1:15 PM Discharge 05 Nov 2024, 3:40 PM")):
        p.put(30, y, t, "Helvetica", 9)
    y = 160
    p.put(36, y, "Particulars", "Helvetica-Bold", 9)
    p.put(560, y, "Amount (INR)", "Helvetica-Bold", 9, align="right")
    lines = [("Registration fees", "600.00", 0), ("Cardiac & vascular", "1,87,500.00", 1), ("Coronary angiography", "22,500.00", 2), ("Coronary angioplasty (PTCA)", "1,65,000.00", 2),
             ("TPA processing charge", "750.00", 0), ("Implant charges", "68,200.00", 1), ("Implant charge 1", "31,000.00", 2), ("Implant charge 2", "37,200.00", 2)]
    for text, amount, kind in lines:
        y += 22
        font = "Helvetica-Bold" if kind == 1 else "Helvetica"
        p.put(50 if kind == 2 else 36, y, text, font, 9)
        p.put(560, y, amount, font, 9, align="right")
    for text, amount in (("Total bill amount", "2,57,050.00"), ("Amount received on provisional bill", "15,000.00"), ("Net provisional amount", "2,42,050.00")):
        y += 26
        p.put(36, y, text, "Helvetica-Bold", 10)
        p.put(560, y, amount, "Helvetica-Bold", 10, align="right")
    for text in ("Net amount in words Two lakh forty-two thousand fifty rupees only.", "Source Provisional bill dated 05 Nov 2024, packet page 3. Category totals include the indented items.",
                 "The insurer authorization and separate receipts are summarized on page 2.", "Transcription for testing, not a hospital-issued invoice. 1 / 3"):
        y += 18
        p.put(30, y, text, "Helvetica", 8)
    return p


SUMMARY_ITEMS = [("Registration fees", 600), ("Coronary angiography", 22500), ("Coronary angioplasty (PTCA)", 165000), ("TPA processing charge", 750), ("Implant charge 1", 31000), ("Implant charge 2", 37200)]


@pytest.mark.parametrize("scan", [False, True])
def test_category_totals_payments_and_page_numbers_are_not_charges(tmp_path, scan):
    from shortpaid import billgen as B
    B.to_pdf([summary_bill()], tmp_path / "b.pdf")
    if scan:
        import pypdfium2
        pypdfium2.PdfDocument(tmp_path / "b.pdf")[0].render(scale=2.5).to_pil().convert("RGB").save(tmp_path / "b.png")
    rows, info = layout.read_bill((tmp_path / ("b.png" if scan else "b.pdf")).read_bytes(), tagger=layout.LayoutTagger())
    assert [r["amount"] for r in rows] == [a for _, a in SUMMARY_ITEMS]
    assert info["matches"] and info["total"] == 257050
    assert [c["amount"] for c in info["category_totals"]] == [187500, 68200]
    if not scan:
        assert [r["desc"] for r in rows] == [d for d, _ in SUMMARY_ITEMS]


def test_two_equal_charges_are_kept():
    rows = [{"desc": d, "amount": a, "x": 0} for d, a in (("Dressing", 500.0), ("Injection", 500.0), ("Room", 4000.0))]
    assert len(layout.fold_totals(rows, [5000.0])[0]) == 3      # the bill adds up as it stands
    assert len(layout.fold_totals(rows, [])[0]) == 3            # no total to check against, so nothing is dropped


def test_many_category_totals_and_a_single_item_subtotal():
    rows = [r for k in range(12) for r in ({"desc": f"Group {k}", "amount": 300.0 + 2 * k, "x": 0}, {"desc": f"a{k}", "amount": 100.0 + k, "x": 14}, {"desc": f"b{k}", "amount": 200.0 + k, "x": 14})]
    kept, repeats, _ = layout.fold_totals(rows, [round(12 * 300 + 2 * 66, 2)])
    assert len(kept) == 24 and all(r["desc"].startswith("Group") for r in repeats)
    kept, *_ = layout.fold_totals([{"desc": "ECG", "amount": 400.0, "x": 0}, {"desc": "Sub Total", "amount": 400.0, "x": 0}, {"desc": "Room", "amount": 900.0, "x": 0}], [1300.0])
    assert [r["desc"] for r in kept] == ["ECG", "Room"]


def test_procedures_are_not_tests():
    from shortpaid.classify import LABELS, LineClassifier
    p = LineClassifier().probs(["Coronary angioplasty (PTCA)", "Coronary angiography", "Implant charge 1"])
    assert [LABELS[i] for i in p.argmax(1)] == ["ot", "diagnostic", "implant"]


def _row(desc, amount, line=None):
    return {"desc": desc, "amount": float(amount), "line": line or desc, "x": 0, "y": 0}


def test_total_under_an_unfamiliar_name_is_not_a_charge():
    rows = [_row("Room", 9000), _row("Surgeon", 20000), _row("Medicines", 1500), _row("Balance carried", 30500), _row("Footnote", 12)]
    kept, total, below = layout.unlabelled_total(rows)
    assert [r["desc"] for r in kept] == ["Room", "Surgeon", "Medicines"] and total == 30500 and len(below) == 1
    assert layout.unlabelled_total(rows[:3]) is None and layout.unlabelled_total(rows[:2] + [_row("Implant", 29000)]) is None


def test_the_detailed_list_wins_over_the_summary():
    summary, detail = [_row("Stay", 9000), _row("Doctors", 5000)], [_row("Room", 9000), _row("Surgeon", 3000), _row("Visits", 2000)]
    for rows, marks in ((summary + detail, [(14000.0, 2), (14000.0, 5)]), (detail + summary, [(14000.0, 5)]), (summary + detail, [])):
        kept, rest = layout.most_detailed(rows, 14000.0, marks)
        assert kept == detail and rest == summary
    assert layout.most_detailed(detail, 14000.0, [(14000.0, 3)]) is None


def test_quantity_written_in_words():
    assert layout._multiple("5 days at ₹4,400", 22000) == (5, 4400) and layout._multiple("₹4,400 per day for 5 days", 22000) == (5, 4400)
    assert layout._multiple("5 days at ₹4,400", 23000) is None and layout._multiple("Mesh 14 x 9", 21500) is None


def test_days_under_the_name_and_the_next_heading():
    def put(y, text, tag, x=50):
        out = []
        for w in text.split():
            out.append(((w, (x, y, x + 7 * len(w), y + 10)), tag)); x += 7 * len(w) + 4
        return out
    ws = (put(100, "Private cabin", "DESC") + put(100, "22,000.00", "AMOUNT", 850) + put(113, "5 days at 4,400", "DESC") + put(145, "Nursing section", "DESC")
          + put(165, "Ward care", "DESC") + put(165, "3,000.00", "AMOUNT", 850) + put(177, "with night cover", "DESC") + put(220, "Theatre", "DESC") + put(220, "8,000.00", "AMOUNT", 850))
    rows, *_ = layout.rows_from_tags([w for w, _ in ws], np.eye(len(layout.TAGS))[[layout.TAGS.index(t) for _, t in ws]])
    assert [(r["desc"], r["qty"]) for r in rows] == [("Private cabin", 5), ("Ward care with night cover", None), ("Theatre", None)]


@pytest.mark.parametrize("below", [True, False])
def test_a_total_for_every_group_however_many(below):
    groups = [[float(100 * g + k) for k in range(1 + g % 3)] for g in range(1, 13)]      # single-item groups repeat the same amount
    rows = [_row(f"{name}{g}", a) for g, items in enumerate(groups)
            for name, a in ([("item", a) for a in items] + [("Sum", sum(items))] if below else [("Sum", sum(items))] + [("item", a) for a in items])]
    kept, repeats, _ = layout.fold_totals(rows, [sum(map(sum, groups))])
    assert {r["desc"][:4] for r in kept} == {"item"} and len(repeats) == 12


def _put(y, text, x=50):
    out = []
    for w in text.split():
        out.append((w, (x, y, x + 7 * len(w), y + 10)))
        x += 7 * len(w) + 4
    return out


@pytest.mark.parametrize("text,types", [
    ("Pharmacy", ["pharmacy"]), ("DRUGS AND DISPOSABLES", ["consumable", "pharmacy"]), ("Operating room charges", ["ot"]), ("Laboratory & Radiology", ["diagnostic"]),
    ("Intensive care unit", ["icu"]), ("Other charges", ["non_medical"]), ("Consultants", ["professional"]), ("Sunrise Nursing Home", None), ("Diagnosis: fever", None),
    ("Ward No 4", None), ("Bone cement with drug", None), ("Thank you for choosing us", None)])
def test_section_headings(text, types):
    assert layout.heading(text) == types


def test_lines_take_the_heading_above_them():
    ws = _put(100, "Pharmacy") + _put(120, "Zeta 40") + _put(120, "300.00", 850) + _put(140, "Investigations") + _put(160, "Film") + _put(160, "500.00", 850)
    rows = [{"desc": "Zeta 40", "y": 125}, {"desc": "Film", "y": 165}]
    layout._sections(ws, rows)
    assert [r["section"] for r in rows] == [["pharmacy"], ["diagnostic"]]


def test_department_column_is_used_and_leaves_the_name():
    data = [("Drugs", "Zeta 40"), ("Drugs", "Omega syrup"), ("Nursing", "Night care"), ("Consultants", "Dr visit"), ("Investigations", "Film")]
    ws, rows = [], []
    for i, (dept, name) in enumerate(data):
        ws += _put(100 + 20 * i, dept) + _put(100 + 20 * i, name, 250) + _put(100 + 20 * i, "300.00", 850)
        rows.append({"desc": f"{dept} {name}", "y": 105 + 20 * i})
    layout._sections(ws, rows)
    assert [r["desc"] for r in rows] == [n for _, n in data] and [r["section"][0] for r in rows] == ["pharmacy", "pharmacy", "nursing", "professional", "diagnostic"]


@pytest.mark.parametrize("below", [True, False])
def test_category_totals_name_their_section(below):
    head, items = [_row("Pharmacy total", 300), _row("Nursing", 900)], [[_row("Zeta", 100), _row("Omega", 200)], [_row("Care", 900)]]
    rows = [r for h, k in zip(head, items) for r in (k + [h] if below else [h] + k)]
    layout._sections_from_totals(rows, head)
    assert [k["section"] for g in items for k in g] == [["pharmacy"], ["pharmacy"], ["nursing"]]


def test_section_decides_only_when_the_name_is_unclear():
    from shortpaid.classify import with_section
    from shortpaid.domain import CATS
    p = np.full(len(CATS), .001)
    p[CATS.index("implant")], p[CATS.index("room")] = .7, .25
    assert CATS[with_section(p, ["room"]).argmax()] == "room"
    p[CATS.index("implant")], p[CATS.index("room")] = .99, .002
    assert CATS[with_section(p, ["room"]).argmax()] == "implant"


def test_composed_lines_never_repeat_the_test_lines():
    from shortpaid import compose, synth
    first = compose.dataset(2000, 3, synth.BRANDS)
    again = compose.dataset(2000, 3, synth.BRANDS, avoid=[t for t, _ in first[:50]])
    assert {c for _, c in first} == {c.value for c in compose.Cat} and not {t.lower() for t, _ in first[:50]} & {t.lower() for t, _ in again}


def test_group_sums_are_found_when_two_items_cost_the_same():
    rows = [_row("Bottles", 1800), _row("Cake", 1800), _row("Cot", 3500), _row("Sum of others", 7100), _row("Bed", 900), _row("Sum of bed", 900)]
    kept, repeats, _ = layout.fold_totals(rows, [8000.0])
    assert [r["desc"] for r in kept] == ["Bottles", "Cake", "Cot", "Bed"]


def test_a_sloping_photo_is_straightened():
    page = [(x, y) for y in range(100, 1100, 50) for x in (100, 900)]
    slope = lambda x, y: (.03 - 2e-5 * y) * (x - 600)  # noqa: E731
    res = [([[x, y + slope(x, y)], [x + 250, y + slope(x + 250, y)], [x + 250, y + 20 + slope(x + 250, y)], [x, y + 20 + slope(x, y)]], "t", 1) for x, y in page]
    tops = [q[0][1] for q, *_ in layout._straighten(res, 1200)]
    assert max(abs(a - b) for a, b in zip(tops[::2], tops[1::2])) < 2 < max(abs(a[0][0][1] - b[0][0][1]) for a, b in zip(res[::2], res[1::2]))


def test_a_column_of_amounts_votes_together():
    words, tag = [], []
    for k in range(6):
        words += [("70.00", (600, 100 + 20 * k, 650, 110 + 20 * k)), ("70.00", (750, 100 + 20 * k, 800, 110 + 20 * k))]
        tag += ["RATE", "RATE" if k == 2 else "AMOUNT"]
    probs = np.zeros((12, len(layout.TAGS)))
    probs[range(12), [layout.TAGS.index(t) for t in tag]] = 1
    layout._vote_by_column(words, probs, tag)
    assert tag == ["RATE", "AMOUNT"] * 6


def test_till_receipt_with_the_amount_under_the_name():
    items = [("Bed near door", 2, 900), ("Ward care", 2, 250), ("Zeta 40", 6, 12)]
    ws, y = [], 100
    for name, q, p in items:
        ws += _put(y, name) + _put(y + 14, f"{q} nos. at Rs {p}.00") + _put(y + 14, f"{q * p:.2f}", 700)
        y += 34
    rows, total = layout.receipt_rows(ws + _put(y, "TO PAY") + _put(y, "2372.00", 700))
    assert [(r["desc"], r["qty"], r["amount"]) for r in rows] == [(n, q, q * p) for n, q, p in items] and total == 2372
    assert layout.receipt_rows(ws + _put(y, "TO PAY") + _put(y, "9999.00", 700)) is None      # the sum proves it, or it is not used
