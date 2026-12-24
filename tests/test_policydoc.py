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


SCOPES = {
    "associated": [
        "If you take a room above your limit, doctor, nursing and theatre charges are paid in the ratio of the limit to the actual rent. Medicines and tests are paid in full.",
        "For a costlier room we settle surgeon's fees, nursing and operation theatre charges on a pro-rata basis.",
        "Where the room rent exceeds the eligible amount, all other charges except medicines, implants, consumables and diagnostics are reduced proportionately.",
        "In a room of a higher tariff, associated medical expenses will be payable in the same ratio as eligible rent to actual rent.",
        "Your share of nursing, doctor and theatre bills rises in proportion if the room rent is more than the limit. This does not touch pharmacy, implant or diagnostic bills.",
        "Room rent above the limit leads to a rateable reduction in medical practitioners' fees, nursing and theatre charges, excluding the cost of drugs, implants and investigations."],
    "all": [
        "If the room rent is above the limit, every item of the hospital bill will be paid in the same ratio.",
        "When a higher room is taken, the whole claim, including medicines and diagnostics, is scaled down in proportion to the eligible rent.",
        "A room dearer than the limit reduces all other charges, whatever their nature, on a pro-rata basis.",
        "Should the accommodation cost more than the eligible tariff, the total bill shall be settled proportionately.",
        "All expenses other than ICU charges, including the cost of drugs and implants, are reduced proportionately if the room rent limit is exceeded."],
    "room_only": [
        "If you choose a costlier room, you bear only the difference in room rent. The remaining charges are paid in full.",
        "We do not apply proportionate deductions. Only the rent above the limit is yours to pay when you take a higher room.",
        "Excess room rent alone is payable by you; no pro-rata cut is made on other charges when a room above the limit is used.",
        "A higher room will not lead to any proportionate deduction from doctor or theatre charges. You pay the extra rent only."],
    None: [
        "On cancellation the premium is refunded in proportion to the unexpired period.",
        "Room rent is paid up to the limit in the schedule.",
        "The sum insured will be proportionately shared between family members."]}


@pytest.mark.parametrize("want,text", [(k, t) for k, v in SCOPES.items() for t in v])
def test_what_a_costly_room_cuts_in_many_wordings(want, text):
    assert policydoc.read(text)["terms"].get("room_scope", {}).get("value") == want


def test_schedule_wordings_and_treatment_limits():
    r = policydoc.read("""Period of cover 1st June 2024 to 31st May 2025
Sum insured per person Rs. 6,00,000
Voluntary co-payment 15%
Voluntary deductible No
Cataract surgery up to Rs. 40,000
Ambulance up to Rs. 2,000
""" + "Other text here.\n" * 400)
    assert (values(r)["sum_insured"], values(r)["copay_pct"], r["starts"].isoformat(), r["ends"].isoformat()) == (600000, 15, "2024-06-01", "2025-05-31")
    assert [(x["name"], x["value"]) for x in r["limits"]] == [("Cataract surgery", 40000)] and "sublimit" not in r["terms"]


def test_option_table_and_unlabelled_period():
    c = policydoc.certificate("Runs from 04/06/2024 to midnight of 03/06/2025\nSum Insured (Rs) 6,00,000\nOption Chosen? Value\nB: Yearly deductible No -\nD: Co-payment on every claim Yes 15%\n")
    assert c["terms"]["sum_insured"]["value"] == 600000 and c["terms"]["copay_pct"]["value"] == 15 and c["terms"]["deductible"]["value"] == 0
    assert str(c["starts"]) == "2024-06-04" and str(c["ends"]) == "2025-06-03"
    c = policydoc.certificate("Issued 01/05/2024\nCover 04/06/2024, 03/06/2025\nSum insured Rs. 6,00,000")      # no usual label, so the two dates a year apart
    assert str(c["starts"]) == "2024-06-04"
    assert "copay_pct" not in policydoc.certificate("Policy start date 04/06/2024\nCo-payment outside your zone 20%")["terms"]


@pytest.mark.parametrize("text,field,value", [
    ("Of every claim, ten per cent (10%) is the policyholder's own share.", "copay_pct", 10),
    ("We pay up to Rs. 4,000 a day in a ward and up to Rs. 9,000 a day in intensive care.", "icu_cap", 9000)])
def test_number_before_the_word_it_belongs_to(text, field, value):
    from shortpaid.clauses import extract_patterns
    assert extract_patterns(text)[field]["value"] == value


FILLER = "\n".join(f"{i}. The insurer will answer letters about this product within {i} working days of receiving them at its office." for i in range(1, 75))


def _published(rule):
    """A long published wording, with no certificate, that holds one rule."""
    return policydoc.read(f"Example Health Policy wording.\n{FILLER}\n{rule}\n{FILLER.replace('letters', 'emails')}", reader=None)


@pytest.mark.parametrize("field,rule", [
    ("room_cap", "Room, Boarding and Nursing Expenses up to a cap of Rs. 4000 per day for Rs. 3,00,000 Threshold and Rs. 7000 per day for Rs. 6,00,000 Threshold."),
    ("room_cap", "Room Rent - upto Rs.3000/day for 2.5, 3.5, 4.5 lakhs SI."),
    ("copay_pct", "This policy is subject to co-payment of 10% of each and every claim amount for fresh as well as renewal policies for insured persons whose age at the time of entry is 61 years and above."),
    ("deductible", "If an insured opted for an aggregate deductible of Rs.50,000 in a year, claims are added up first.")])
def test_a_rule_for_some_buyers_is_reported_not_filled_in(field, rule):
    r = _published(rule)
    assert field not in r["terms"] and any(x["field"] == field for x in r["sometimes"])


@pytest.mark.parametrize("rule", [
    "Room, boarding expenses as provided by the Hospital up to the limits below: Sum Insured Rs. 2,00,000.",
    "If the insured person stays in a shared room accommodation, a hospital cash of Rs. 2,000 per day is paid.",
    "Health check-up up to the per day room rent as opted by You, maximum up to Rs. 5000/- during the block of 3 years."])
def test_other_amounts_near_the_word_room_are_not_the_room_limit(rule):
    assert not _published(rule)["terms"].get("room_cap", {}).get("value")


def test_a_share_everybody_pays_is_filled_in():
    assert _published("Co-payment: This policy is subject to co-payment of 20% of each and every claim.")["terms"]["copay_pct"]["value"] == 20
    assert _published("This Policy will be subject to 50% base co-payment and the insured shall pay 50% of each and every claim.")["terms"]["copay_pct"]["value"] == 50


def test_room_limits_that_hold_for_everybody_stay():
    t = _published("Room Rent, Boarding and Nursing limited to 1% of Sum Insured (excluding cumulative bonus) per day subject to a maximum of Rs.4,000/- per day.")["terms"]
    assert (t["room_cap_pct"]["value"], t["room_cap"]["value"]) == (1, 4000)
