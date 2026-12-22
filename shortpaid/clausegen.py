"""Policy clauses with known answers: phrasing families for training, separate families and hand-written clauses for testing."""
from __future__ import annotations

import random

# {a} is a rupee amount, {p} a percentage. A family is (field, template).
TRAIN = {
    "room_cap": ["Room rent is payable up to Rs. {a} per day.", "Room, boarding and nursing expenses are limited to INR {a} for each day of hospitalisation.",
                 "The Company shall pay room rent subject to a maximum of ₹{a}/day.", "Our liability for accommodation charges will not exceed Rs {a} per day.",
                 "Room rent: actual expenses or Rs. {a} a day, whichever is less."],
    "room_cap_pct": ["Room rent up to {p}% of the Sum Insured per day.", "Room, boarding and nursing expenses are covered subject to a limit of {p}% of Sum Insured per day.",
                     "The maximum room rent payable per day is {p} percent of the sum insured.", "Normal room: {p}% of the basic sum insured per day."],
    "icu_cap_pct": ["Intensive Care Unit expenses up to {p}% of the Sum Insured per day.", "ICU / ICCU charges are limited to {p}% of sum insured for each day.",
                    "For admission in an Intensive Care Unit the limit is {p} percent of the sum insured per day."],
    "icu_cap": ["ICU charges are payable up to Rs. {a} per day.", "Intensive care expenses shall not exceed INR {a} for each day."],
    "copay_pct": ["Each and every claim shall be subject to a co-payment of {p}%.", "The insured shall bear {p}% of the admissible claim amount.",
                  "A co-pay of {p} percent applies to all claims under this policy.", "Co-payment: {p}% of the assessed claim will be borne by the policyholder."],
    "deductible": ["The Company is liable only for the amount exceeding a deductible of Rs. {a}.", "A deductible of INR {a} applies to each hospitalisation.",
                   "The first ₹{a} of every claim shall be borne by the insured."],
    "sublimit": ["Expenses for cataract surgery are limited to Rs. {a} per eye.", "Our maximum liability for this treatment is INR {a}.",
                 "Hernia surgery is covered up to a sub-limit of ₹{a}."],
    "excludes_non_medical": ["Expenses on items listed in Annexure I (non-medical items) are not payable.", "Items of personal comfort and convenience are excluded.",
                             "Registration, admission and service charges shall not be covered."],
    "excludes_consumables": ["The cost of consumables such as gloves, syringes and masks is not covered.", "Surgical disposables and consumables are excluded from this policy."],
    "room_scope:associated": ["If the insured occupies a room above the eligible limit, Associate Medical Expenses shall be reduced in the same proportion as the eligible rent bears to the actual rent. Associate Medical Expenses do not include pharmacy, consumables, implants, devices and diagnostics.",
                              "Proportionate deduction applies to doctor, nursing and theatre charges but not to medicines, implants or diagnostic tests."],
    "room_scope:all": ["If the insured opts for a higher room category, all other expenses incurred shall be payable in the same proportion as the admissible room rent bears to the actual room rent.",
                       "All charges in the hospital bill will be reduced in proportion to the eligible room rent."],
    "room_scope:room_only": ["Only the difference in room rent will be borne by the insured; no proportionate deduction applies to other charges."],
    "": ["This policy may be renewed by mutual consent before its expiry date.", "The insured must give notice of a claim within 48 hours of admission.",
         "The policy covers hospitalisation expenses for at least 24 consecutive hours.", "Pre-existing diseases are covered after 36 months of continuous cover.",
         "Any dispute will be subject to the jurisdiction of Indian courts."],
}
TEST = {
    "room_cap": ["We will reimburse the room tariff, but never more than Rs. {a} for a single day's stay.", "Daily hospital room entitlement: ₹{a}."],
    "room_cap_pct": ["Per-day room charges are admissible only to the extent of {p}% of S.I.", "You are entitled to a room whose daily rent is within {p}% of your sum insured."],
    "icu_cap_pct": ["Where the patient is in intensive care, we pay a daily amount not above {p}% of sum insured."],
    "icu_cap": ["Daily entitlement in an intensive care unit: Rs. {a}."],
    "copay_pct": ["You will share {p}% of every approved claim with us.", "We pay {q}% of the admissible amount and the balance {p}% is your share."],
    "deductible": ["We start paying once your hospital expenses in a claim cross Rs. {a}."],
    "sublimit": ["For knee replacement, the most we will pay is Rs. {a} per knee."],
    "excludes_non_medical": ["We do not pay for toiletries, telephone, television or attendant's food."],
    "excludes_consumables": ["Disposable items used in treatment, for example PPE kits and gloves, must be paid for by you."],
    "room_scope:associated": ["Choosing a costlier room scales down surgeon, anaesthetist, nursing and OT charges by the ratio of eligible to actual rent; medicines, implants and tests are paid in full."],
    "room_scope:all": ["If your room costs more than your entitlement, we scale down every item on the bill in the same ratio."],
    "room_scope:room_only": ["If you take a costlier room you pay the extra rent, and nothing else in your claim is reduced."],
    "": ["Cover ends when the insured person reaches the maximum age shown in the schedule.", "We may ask our doctor to examine you at our cost.", "A grace period of 30 days is allowed for paying the premium.",
         "You can cancel within 15 days of receiving the policy."],
}
# Longer clauses in the style of real wordings, written by hand. Several rules or a trap in each.
HARD = [
    ("Room, Boarding and Nursing Expenses as provided by the Hospital up to 1% of the Sum Insured per day. Intensive Care Unit (ICU) expenses up to 2% of the Sum Insured per day.", {"room_cap_pct": 1.0, "icu_cap_pct": 2.0}),
    ("Room rent is restricted to Rs. 4,000 per day and intensive care to Rs. 8,000 per day. A co-payment of 10% applies where the insured is aged 61 years or above at entry.", {"room_cap": 4000.0, "icu_cap": 8000.0, "copay_pct": 10.0}),
    ("The insured person shall bear 20% of each admissible claim. The premium will be reduced by 5% if no claim is made during the year.", {"copay_pct": 20.0}),
    ("Cataract: up to Rs. 40,000 per eye. The policy also has a deductible of Rs. 25,000 on each claim.", {"sublimit": 40000.0, "deductible": 25000.0}),
    ("Room rent up to INR 6,000 per day. If a higher room is chosen, the claim for associate medical expenses will be paid in the proportion of eligible to actual rent. Cost of pharmacy, consumables, implants and diagnostics is not part of associate medical expenses.", {"room_cap": 6000.0, "room_scope": "associated"}),
    ("There is no limit on room rent under this plan. A cumulative bonus of 10% of Sum Insured is added for each claim-free year.", {}),
    ("Notice of claim must reach us within 24 hours of an emergency admission or Rs. 500 will be charged as a late fee.", {}),
    ("Room rent limit is one percent of sum insured per day. All expenses shall be reduced in the same proportion where the room rent exceeds this limit.", {"room_cap_pct": 1.0, "room_scope": "all"}),
    ("Expenses for toiletries, cosmetics, attendant charges and other non-medical items in Annexure I will not be paid. Disposable surgical consumables are covered.", {"excludes_non_medical": True}),
    ("A compulsory co-pay of 15% is applicable on all claims. Room rent: Rs. 3,500 per day.", {"copay_pct": 15.0, "room_cap": 3500.0}),
    ("Hospital cash of Rs. 1,000 per day is paid for each completed day of stay, up to 10 days.", {}),
    ("Ambulance charges are covered up to Rs. 2,000 per hospitalisation.", {}),
    ("The waiver removes the 10% co-payment. After buying it, no co-payment applies to your claims.", {}),
    ("Treatment for this illness is capped at Rs. 1,50,000. The insured pays the first Rs. 10,000 of the claim.", {"sublimit": 150000.0, "deductible": 10000.0}),
    ("Accommodation in a standard single room is covered at actuals. For intensive care we pay up to 2 percent of sum insured per day.", {"icu_cap_pct": 2.0}),
]


def indian(n):
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail, parts = s[:-3], s[-3:], []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([x for x in [head, *parts] if x]) + "," + tail


def one(fam, field, r):
    t = r.choice(fam[field])
    name, _, choice = field.partition(":")
    if not name:
        return t, {}
    if choice:
        return t, {name: choice}
    if name.startswith("excludes"):
        return t, {name: True}
    if name.endswith("_pct"):
        v = r.choice([10, 15, 20, 25, 30] if name == "copay_pct" else [1, 1.5, 2, 3])
        return t.format(p=f"{v:g}", q=f"{100 - v:g}"), {name: float(v)}
    v = r.choice([2000, 3000, 3500, 4000, 5000, 6000, 7500, 8000, 10000] if name.endswith("cap") else [10000, 25000, 40000, 50000, 75000, 150000])
    return t.format(a=indian(v) if r.random() < .8 else str(v)), {name: float(v)}


def sample(fam, r, joint=.45):
    keys = list(fam)
    text, terms = one(fam, r.choice(keys), r)
    if r.random() < joint:
        for _ in range(r.choice([1, 1, 2])):
            t, d = one(fam, r.choice(keys), r)
            base = {k.replace("_pct", "") for k in terms}
            if not any(k.replace("_pct", "") in base for k in d) and t not in text:
                text, terms = f"{text} {t}", terms | d
    return text, terms


def test_set(n=60, seed=9):
    r = random.Random(seed)
    fams = list(TEST)
    out = [one(TEST, f, r) for f in fams for _ in TEST[f]]
    while len(out) < n:
        x = sample(TEST, r, 1)
        if x[0] not in [o[0] for o in out]:
            out.append(x)
    return out[:n]
