"""Sample claims for the demo. The paid amount is produced by the calculator from a stated rule."""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from shortpaid.domain import BillLine as B, Claim, Policy  # noqa: E402
from shortpaid.engine import calculate, rule_for  # noqa: E402
bill = [("PVT ROOM RENT", 32000, 4, "room"), ("NSG CHGS", 6000, 4, "nursing"), ("SURGEON FEE - LAP CHOLE", 55000, 1, "professional"), ("ANAES FEE", 14000, 1, "professional"), ("OT CHGS", 18000, 1, "ot"),
        ("INJ PANTOP 40", 1240, 8, "pharmacy"), ("INJ MONOCEF 1GM", 3360, 8, "pharmacy"), ("PHARMACY IP BILL", 14800, 1, "pharmacy"), ("IV CANNULA 20G", 720, 3, "consumable"), ("TROCAR DISP 11MM", 6900, 2, "consumable"),
        ("USG ABDOMEN", 1800, 1, "diagnostic"), ("CBC", 450, 1, "diagnostic"), ("HISTOPATHOLOGY", 2200, 1, "diagnostic"), ("ADMISSION FEE", 1000, 1, "non_medical"), ("MRD CHARGES", 500, 1, "non_medical")]
P = dict(sum_insured=500000, room_cap_pct=1, room_scope="associated", excludes_non_medical=True)


def one(id, title, note, pol, change, start="2023-04-01", admitted="2023-09-12", paid=None, insurer=None):
    pol = Policy(name="Your policy", **pol); known = Claim(policy=pol, lines=[B.known(d, a, c, q) for d, a, q, c in bill], paid=0)
    paid = paid or round(calculate(known, rule_for(pol, "associated").with_(**change))["payable"])
    return {"id": id, "title": title, "note": note, "insurer": insurer, "clauses": ["Room rent up to 1% of the Sum Insured per day."] if pol.room_cap_pct else [],
            "claim": json.loads(Claim(policy=pol, lines=[B(description=d, amount=a, qty=q) for d, a, q, _ in bill], paid=paid, policy_start=start, admitted_on=admitted).model_dump_json())}


S = [one("whole-bill", "Room cut applied to medicines", "A ₹8,000 room on a ₹5,000 limit", P, dict(room="all")),
     one("fair", "Insurer got it right", "Same stay, correct deduction", P, {}),
     one("copay", "Co-pay nobody mentioned", "No room limit, but 10% is missing", dict(sum_insured=500000, excludes_non_medical=True, room_scope="associated"), dict(copay=10.0), "2024-11-01", "2025-06-03"),
     one("mystery", "A number no rule explains", "Settled “as per policy terms”", P, {}, "2024-11-01", "2025-06-03", paid=88350)]
(ROOT / "data/samples.json").write_text(json.dumps(S, ensure_ascii=False, indent=1)); print([(s["id"], s["claim"]["paid"]) for s in S])
