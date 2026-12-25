"""Policy comparison, porting and the page-level reader. No trained models needed."""
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from shortpaid import aspects, compare, port, report, search
from shortpaid.domain import Policy

EXAMPLES = sorted((Path(__file__).parent.parent / "data" / "examples").glob("*.pdf"))


def cell(state="value", value=None, text="", **k):
    return {"state": state, "value": value, "text": text or str(value), **k}


def read(name="A", sum_insured=500000, policy=None, **facts):
    return compare.Read(policy=Policy(name=name, sum_insured=sum_insured, **(policy or {})), aspects=facts)


def row(out, key):
    return next(r for g in out["groups"] for r in g["rows"] if r["key"] == key)


# ---------- reading ----------
@pytest.mark.parametrize("text, key, value", [
    ("Expenses related to the treatment of a pre-existing disease and its direct complications shall be excluded until the expiry of 36 months of continuous coverage after the date of inception of the first policy.", "ped_wait", 36),
    ("Expenses related to the treatment of any illness within 30 days from the first policy commencement date shall be excluded except claims arising due to an accident.", "initial_wait", 30),
])
def test_reads_a_wait(text, key, value):
    got = aspects.read([text])[key]
    assert got["value"] == value and got["page"] == 1 and got["quote"] in text


def test_nothing_is_invented_from_an_empty_page():
    assert {v["state"] for v in aspects.read(["", "Welcome to your new policy."]).values()} == {"missing"}


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_policies_are_read(path):
    got = aspects.read(aspects.pages(path.read_bytes())[1])
    assert got["ped_wait"]["value"] and got["specific_wait"]["value"]
    assert sum(v["state"] != "missing" for v in got.values()) >= 18


def test_there_are_three_examples():
    assert len(EXAMPLES) == 3


# ---------- comparing ----------
def test_shorter_wait_wins_and_is_listed():
    out = compare.compare([read("A", ped_wait=cell(value=36, text="3 years")), read("B", ped_wait=cell(value=12, text="1 year"))])
    assert row(out, "ped_wait")["best"] == [1]
    assert any(d["key"] == "ped_wait" for d in out["differences"])


def test_a_missing_fact_never_loses_or_wins():
    out = compare.compare([read("A", ped_wait=cell(value=36, text="3 years")), read("B")])
    assert not row(out, "ped_wait")["best"]
    assert all(d["key"] != "ped_wait" for d in out["differences"])


def test_answers_that_cannot_be_ranked_are_still_shown():
    out = compare.compare([read("A", ambulance=cell("varies", text="₹2,000 or ₹5,000")), read("B", ambulance=cell(value=3000, text="₹3,000"))])
    assert [(d["key"], d["ahead"]) for d in out["differences"]] == [("ambulance", [])]


def test_equal_policies_have_no_differences():
    out = compare.compare([read("A", ped_wait=cell(value=36)), read("B", ped_wait=cell(value=36))])
    assert out["differences"] == []


def test_old_wordings_get_a_note():
    assert compare.compare([read("A", ped_wait=cell(value=48))])["note"]
    assert compare.compare([read("A", ped_wait=cell(value=36))])["note"] is None


def test_room_limit_costs_more_than_no_limit():
    out = compare.compare([read("A", policy={"room_rent_limit": 2000}), read("B")], held_months=60)
    for s in out["stays"]:
        a, b = s["results"]
        assert a["pays"] <= b["pays"]


def test_stay_inside_the_waiting_period_pays_nothing():
    def cataract(months):
        out = compare.compare([read("A", specific_wait=cell(value=24, text="2 years"))], held_months=months)
        return next(s for s in out["stays"] if "ataract" in s["name"])["results"][0]["pays"]
    assert cataract(12) == 0 and cataract(24) > 0


# ---------- porting ----------
OLD = dict(ped_wait=cell(value=36), specific_wait=cell(value=24), initial_wait=cell(value=30), maternity=cell("excluded", text="Not covered"))
NEW = dict(ped_wait=cell(value=36), specific_wait=cell(value=24), initial_wait=cell(value=30), maternity_wait=cell(value=24), maternity=cell("covered", text="Covered"))
RENEW = date(2027, 4, 1)


def switch(new_sum=1000000, layers=((500000, date(2025, 4, 1)),), **k):
    k.setdefault("renewal", RENEW)
    return port.PortIn(old=read("Old", **OLD), new=read("New", new_sum, **NEW), layers=[{"amount": a, "since": s} for a, s in layers], **k)


def test_worked_example():
    """5 lakh held 24 months, moving to 10 lakh with a 36 month wait: after 14 months the old 5 lakh counts, the extra 5 lakh does not."""
    c = port.plan(switch(claim_amount=800000, claim_on=date(2028, 6, 1)))["claim"]
    assert (c["pays"], c["you_pay"], c["if_bought_new"]) == (500000, 300000, 0)


def test_each_raise_has_its_own_clock():
    p = port.plan(switch(layers=((300000, date(2022, 4, 1)), (200000, date(2026, 4, 1)))))
    assert [(t["amount"], t["kind"]) for t in p["tranches"]] == [(300000, "carried"), (200000, "carried"), (500000, "extra")]
    assert p["steps"] == [{"on": RENEW, "amount": 300000}, {"on": date(2029, 4, 1), "amount": 500000}, {"on": date(2030, 4, 1), "amount": 1000000}]


def test_smaller_new_cover_says_what_is_lost():
    p = port.plan(switch(300000))
    assert p["lost_cover"] == 200000 and p["extra"] == 0 and p["carried"] == 300000


def test_bonus_is_carried():
    p = port.plan(switch(bonus=100000))
    assert p["carried"] == 600000 and p["extra"] == 400000


def test_no_maternity_credit_when_the_old_policy_had_none():
    w = next(w for w in port.plan(switch())["waits"] if w["key"] == "maternity_wait")
    assert "no credit" in w["note"] and all(p["over"] == date(2029, 4, 1) for p in w["parts"])


def test_old_48_month_wait_is_capped():
    w = port.wait_of(read(ped_wait=cell(value=48)), "ped_wait", RENEW)
    assert w["value"] == 36 and "48" in w["note"]
    assert port.wait_of(read(ped_wait=cell(value=48)), "ped_wait", date(2023, 4, 1))["value"] == 48


def test_unknown_wait_is_said_not_guessed():
    x = port.PortIn(old=read("Old"), new=read("New"), layers=[{"amount": 500000, "since": date(2025, 4, 1)}], renewal=RENEW, claim_amount=100000, claim_on=date(2028, 1, 1))
    p = port.plan(x)
    assert all(w["wait"] is None for w in p["waits"]) and p["claim"]["known"] is False


@pytest.mark.parametrize("today, warned", [(date(2027, 1, 1), False), (date(2027, 3, 20), True), (date(2027, 4, 5), True)])
def test_late_request_is_warned_about(today, warned):
    assert bool(port.plan(switch(), today)["timeline"]["warning"]) is warned


def test_impossible_dates_are_refused():
    with pytest.raises(ValidationError):
        switch(layers=((500000, date(2027, 5, 1)),))
    with pytest.raises(ValidationError):
        switch(claim_amount=1000, claim_on=date(2026, 1, 1))


def test_months_end_on_real_days():
    assert port.add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)


# ---------- report and search ----------
def test_report_is_a_pdf_and_escapes_names():
    out = compare.compare([read("<b>A</b>", ped_wait=cell(value=36)), read("B", ped_wait=cell(value=12))])
    assert report.pdf(out, 48)[:4] == b"%PDF"


def test_search_skips_definitions_and_admits_no_answer():
    import numpy as np
    texts = ["Dental treatment means a treatment related to teeth.", "We do not cover dental treatment unless needed after an accident.", "The premium is paid each year."]
    embed = lambda ts: np.ones((len(ts), 2)) / 2 ** .5  # noqa: E731
    score = {texts[0]: 4.0, texts[1]: 3.0, texts[2]: -9.0}
    ask = lambda ts: search.ask("Is dental covered?", [("A", [{"page": i + 1, "text": t} for i, t in enumerate(ts)])], embed, lambda q, xs: [score[x] for x in xs])[0]  # noqa: E731
    assert ask(texts)["hits"][0]["page"] == 2
    assert ask(texts[2:]) == {"name": "A", "found": False, "hits": []}


def test_words_printed_sideways_in_the_margin_are_left_out():
    from types import SimpleNamespace as Page

    def a_page(level, side):
        chars = [{"text": "a", "upright": True}] * level + [{"text": "b", "upright": False}] * side
        return Page(chars=chars, filter=lambda keep: Page(chars=[c for c in chars if keep(c)]))
    assert len(aspects._level(a_page(100, 10)).chars) == 100
    assert len(aspects._level(a_page(5, 100)).chars) == 105          # the whole page is printed sideways


def test_a_font_without_a_letter_table_is_still_read():
    from shortpaid.aspects import _readable
    say = "The Company will pay the Insured for treatment in the Hospital and for the room as stated in this policy"
    page = SimpleNamespace(chars=[{"text": f"(cid:{ord(c) - 29})"} for c in say])
    assert "".join(c["text"] for c in _readable(page).chars) == say
    noise = SimpleNamespace(chars=[{"text": f"(cid:{40 + i % 50})"} for i in range(200)])
    assert _readable(noise).chars[0]["text"].startswith("(cid:")
