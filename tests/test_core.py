from datetime import date

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from shortpaid import clauses, rulebook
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
