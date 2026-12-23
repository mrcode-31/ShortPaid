import random
import sys
from pathlib import Path

import pytest

from shortpaid import clausemodel as M, policydoc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import clause_data as D  # noqa: E402

needs_model = pytest.mark.skipif(not (M.MODELS / "clause_reader" / "model.onnx").exists(), reason="the trained clause reader is not installed")


def test_every_amount_is_found_with_its_words():
    m = M.mentions(M.flatten("Room rent\nup to one per cent of the sum insured,\nmaximum Rs. 5,000/- a day. Cover of Rs 7.5 lakh; 10,000 in the ICU."))
    assert [(x["value"], x["pct"]) for x in m] == [(1, True), (5000, False), (750000, False), (10000, False)]
    assert "[ Rs. 5,000" in m[1]["text"] and "Room rent" in m[1]["text"]


def test_sentence_is_the_one_around_the_number():
    m = M.mentions("Ambulance is covered. A share of 10% of each claim is yours to pay. Call us within 24 hours.")
    assert M.sentence(m[0]["text"]) == "A share of 10% of each claim is yours to pay"


def test_invented_wording_marks_every_number_it_knows():
    r = random.Random(1)
    rows = [x for _ in range(200) for x in D.mention_examples(r, M.mentions, M.flatten)]
    assert {k for _, k, _ in rows} == set(M.KINDS) and not any("\ue000" <= c <= "\ue00f" for t, _, _ in rows for c in t)
    assert {D.scope_example(r)[1] for _ in range(60)} == set(M.SCOPES)


def fake(kind, sure, some=0., scope="none"):
    """A reader that says the same about every number."""
    import numpy as np

    def read(texts):
        k, s = np.full(len(M.KINDS), (1 - sure) / 6), np.full(4, .01)
        k[M.KINDS.index(kind)], s[M.SCOPES.index(scope)] = sure, .97
        return [(k, some, s) for _ in texts]
    return read


def test_the_reader_adds_what_the_patterns_miss_only_when_sure():
    text = "Fifteen rupees in every hundred (15%) of a claim fall to the member."
    assert policydoc.read(text, reader=None)["terms"].get("copay_pct") is None
    assert policydoc.read(text, reader=fake("copay", .97))["terms"]["copay_pct"]["value"] == 15
    assert "copay_pct" not in policydoc.read(text, reader=fake("copay", .6))["terms"]
    r = policydoc.read(text, reader=fake("copay", .97, some=.95))
    assert "copay_pct" not in r["terms"] and r["sometimes"][0]["value"] == 15


def test_the_reader_can_overrule_a_pattern_but_not_the_certificate():
    text = "Room rent up to Rs. 4,000 per day."
    assert policydoc.read(text, reader=fake("other", .99))["terms"].get("room_cap") is None
    assert policydoc.read(text, reader=fake("other", .7))["terms"]["room_cap"]["value"] == 4000
    cert = "Policy start date 04/06/2024\nCo-payment 20%\n"
    assert policydoc.read(cert, reader=fake("other", .99))["terms"]["copay_pct"]["value"] == 20


@needs_model
@pytest.mark.parametrize("text,field,value", [
    ("The daily rent of your ward or room is met up to Rs. 3,800.", "room_cap", 3800),
    ("For intensive care we allow 2.5% of the sum insured for each day.", "icu_cap_pct", 2.5),
    ("Out of every approved claim, 15% is left for you to pay and we settle the rest.", "copay_pct", 15),
    ("Claims are paid only for the part of the bill beyond Rs. 60,000.", "deductible", 60000),
])
def test_reader_on_new_wording(text, field, value):
    assert policydoc.read(text)["terms"][field]["value"] == value


@needs_model
def test_reader_leaves_rules_for_some_people_alone():
    r = policydoc.read("Members treated outside their own zone meet 20% of the claim. Ambulance is paid up to Rs. 2,000 per trip.")
    assert not {"copay_pct", "deductible", "room_cap"} & set(r["terms"])
