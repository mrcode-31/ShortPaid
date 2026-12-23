"""Reading a whole policy. The document below is invented; it copies only the shape of a real one."""
import pytest

from shortpaid import clauses, policydoc

CERTIFICATE = """Example Insurance Certificate
Policyholder Name: MR. TEST PERSON Policy Number 11112222333344
Policyholder Address: Policy Commencement Date and Time From 05/03/2024 00:00
Policy Expiry Date and Time To 04/03/2025 23:59
12 EXAMPLE STREET, Base Sum Insured INR7,00,000
Person ported from Tata AIG General Insurance. Issued by Care Health Insurance. Care Health Insurance Ltd. Care Health Insurance.
Personal Accident Sum Insured INR 20,00,000
Safeguard+ {safeguard}
Co-payment {copay}
Room Type Modification {room}
Annual Aggregate Deductible Not Opted
"""
WORDING = """
4. Benefits
4.1.2. Expenses during Hospitalization
Room Type Capping: Covered up to Sum Insured
Optional Benefit:
4.1.14. Annual Aggregate Deductible
You pay the first Rs. 50,000 of claims in a year as a deductible.
4.1.16. Co-Payment:
It is the percentage of admissible claim amount you would bear for every claim. A co-payment of 20% applies to each claim.
4.1.18. Room Type Modification
Note: You will have to bear additional co-payment IF treatment is taken in a higher room category than the eligible room category
Category Available in the Base Plan Category Claimed for Co-Payment Percentage
Shared Room Standard Single Room 10%
4.1.21. Safeguard+
4.1.21.1. We will cover non-payable items mentioned in List I of Annexure I.
5. General conditions
i. Irrespective of the reasons mentioned, the policyholder shall be entitled to a refund of the premium paid subject only to a deduction of a proportionate risk premium for the period of cover.
c. The expenses that are not covered or subsumed into room charges are placed as Annexure I.
d. If you opt for a room which is higher than the eligible room category, then we will pay only a
pro-rated portion of the total Associated Medical Expenses.
Associated Medical Expenses shall include Room Rent, nursing charges, Medical Practitioners' fees and operation theatre charges.
e. All claims will be paid in INR only.
"""


def policy(safeguard="Not Opted", copay="Not Opted", room="Not Opted"):
    return CERTIFICATE.format(safeguard=safeguard, copay=copay, room=room) + WORDING + "\nThis page is left blank on purpose.\n" * 200


def values(r):
    return {k: v["value"] for k, v in r["terms"].items()}


def test_options_that_were_not_taken_are_ignored():
    r = policydoc.read(policy())
    assert values(r) == {"sum_insured": 700000, "copay_pct": 0, "deductible": 0, "room_cap": None, "room_scope": "associated", "excludes_non_medical": True}
    assert "pro-rated" in r["terms"]["room_scope"]["quote"] and "refund" not in r["terms"]["room_scope"]["quote"]
    assert {"Co-Payment", "Room Type Modification", "Annual Aggregate Deductible"} <= set(r["left_out"])
    assert (r["starts"].isoformat(), r["ends"].isoformat(), r["insurer"]) == ("2024-03-05", "2025-03-04", "Care Health")
    assert r["room_by_category"] and not r["sometimes"]


def test_options_that_were_taken_are_used():
    r = policydoc.read(policy(safeguard="Opted", copay="20%", room="Opted"))
    assert values(r)["copay_pct"] == 20 and values(r)["excludes_non_medical"] is False
    assert "Room Type Modification" not in r["left_out"]


@pytest.mark.parametrize("text", [
    "A co-payment of 20% applies if the insured is aged above 60 years.", "Treatment in a Zone A city is subject to a co-payment of 15%.",
    "Voluntary co-payment: you shall bear 10% / 20% co-payment on each and every claim."])
def test_a_copayment_for_some_people_is_reported_not_filled_in(text):
    r = policydoc.read(text)
    assert "copay_pct" not in r["terms"] and r["sometimes"][0]["field"] == "copay_pct"


def test_pasted_clauses_still_work():
    r = policydoc.read("Room rent up to 1% of the Sum Insured per day. A co-payment of 10% applies to each claim.")
    assert values(r) == {"room_cap_pct": 1, "copay_pct": 10}


def test_plan_dependent_limits_and_sums_on_sale_are_not_filled_in():
    r = policydoc.read("Sum Insured Rs. 5,00,000\nExpenses SILVER GOLD DIAMOND\ni. Room Rent 1% of the Sum Insured per day 2% of the Sum Insured per day Rs.10,000\n" + "Other text here.\n" * 400)
    assert not r["terms"]


def test_amounts_need_digits_and_words_do_not_end_in_rs():
    assert "sublimit" not in clauses.extract_patterns("Treatment costs up to Rs. , as in the schedule")
    assert "deductible" not in clauses.extract_patterns("The deductible is not applicable to optional covers 2400")


def test_a_refund_clause_is_never_a_room_rule():
    q = "a refund of the premium paid subject only to a deduction of a proportionate risk premium"
    assert "room_scope" not in clauses.extract_patterns("Room rent is covered. The policyholder shall get " + q + ".")
    assert clauses.check(clauses.Term(field="room_scope", value="all", quote=q), "Room rent is covered. " + q)[1]
