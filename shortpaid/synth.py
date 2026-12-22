"""Synthetic hospital bill lines, claims and settlements.

Every hospital gets its own writing style (abbreviations, codes, casing, typos) and stocks its own
subset of items, so train/calibration/test can be split by hospital instead of at random.
"""
from __future__ import annotations

import random
import re
from datetime import date
from pathlib import Path

import numpy as np

from .domain import CATS, BillLine, Cat, Claim, Policy
from .engine import Rule, calculate, rule_for

DRUGS = """Pantoprazole:Pantop:40mg|Ceftriaxone:Monocef:1gm|Paracetamol:Dolo:650mg|Meropenem:Meronem:1gm|Ondansetron:Emeset:4mg|
Amoxycillin Clavulanate:Augmentin:1.2gm|Piperacillin Tazobactam:Pipzo:4.5gm|Tramadol:Tramazac:50mg|Diclofenac:Voveran:75mg|
Metronidazole:Metrogyl:500mg|Enoxaparin:Clexane:40mg|Insulin Actrapid:Actrapid:40IU|Furosemide:Lasix:20mg|Ranitidine:Rantac:50mg|
Dexamethasone:Decadron:8mg|Hydrocortisone:Efcorlin:100mg|Atracurium:Atrapure:25mg|Propofol:Neorof:1%|Fentanyl:Trofentyl:2ml|
Atorvastatin:Atorva:40mg|Clopidogrel:Clopilet:75mg|Aspirin:Ecosprin:75mg|Metoprolol:Metolar:25mg|Amlodipine:Amlong:5mg|
Potassium Chloride:KCL:10ml|Normal Saline:NS:500ml|Ringer Lactate:RL:500ml|Dextrose:DNS:500ml|Remdesivir:Covifor:100mg|
Levofloxacin:Levoflox:500mg|Amikacin:Mikacin:500mg|Vancomycin:Vancocin:1gm|Azithromycin:Azee:500mg|Budesonide:Budecort:0.5mg|
Levosalbutamol:Levolin:1.25mg|Noradrenaline:Norad:2ml|Heparin:Hep:25000IU|Human Albumin:Alburel:20%|Tranexamic Acid:Pause:500mg|Midazolam:Mezolam:5mg""".replace("\n", "")
DRUGS = [x.split(":") for x in DRUGS.split("|")]

ITEMS: dict[Cat, list[str]] = {
    Cat.ROOM: ["Room Rent", "Bed Charges", "Private Room", "Semi Private Room", "Deluxe Room", "General Ward", "Twin Sharing Room",
               "Single AC Room", "Suite Room", "Ward Charges", "Room Charges AC", "Accommodation Charges", "Bed Charges Private Ward",
               "Room Tariff", "Day Care Bed", "Super Deluxe Room", "Economy Ward Bed", "Ward Stay"],
    Cat.ICU: ["ICU Charges", "ICCU Bed", "Intensive Care Unit", "NICU Charges", "HDU Bed Charges", "ICU Bed", "SICU Stay", "MICU Bed Charges",
              "Critical Care Unit", "Ventilator ICU Package", "ICU Monitoring Bed", "CCU Charges", "PICU Bed", "Intensive Care Bed"],
    Cat.NURSING: ["Nursing Charges", "Staff Nurse Charges", "Nursing Care", "Special Nursing", "Nursing Procedure Charges", "Ward Nursing",
                  "RMO and Nursing", "Nursing Services", "Injection Administration Charges", "Bed Side Nursing", "Nursing Care Per Day",
                  "IV Administration Charges"],
    Cat.PROFESSIONAL: ["Surgeon Fee", "Consultant Visit", "Doctor Visit Charges", "Anaesthetist Fee", "Assistant Surgeon Fee", "Consultation",
                       "Professional Fees", "Physician Visit", "Cardiologist Consultation", "Anaesthesia Charges", "Specialist Visit", "RMO Charges",
                       "Surgery Charges", "Dietician Consultation", "Physiotherapy Session", "Surgical Team Fee", "Intensivist Visit", "Duty Doctor Charges",
                       "Orthopaedic Surgeon Charges", "Cross Consultation Neurology"],
    Cat.OT: ["OT Charges", "Operation Theatre Charges", "Theatre Rent", "OT Rent Major", "OT Equipment Charges", "Cath Lab Charges",
             "C-Arm Charges", "OT Gas Charges", "Laparoscopy Equipment Charges", "Minor OT Charges", "Labour Room Charges", "Recovery Room Charges",
             "Harmonic Scalpel Usage", "Anaesthesia Machine Charges", "Operation Theatre Hourly"],
    Cat.CONSUMABLE: ["Disposable Syringe 5ml", "IV Cannula 20G", "IV Set", "Surgical Gloves Sterile", "Foleys Catheter 16F", "Suture Vicryl 2-0",
                     "Dressing Pad", "Surgical Drape", "Cautery Pad", "Urobag", "Oxygen Mask", "Nebuliser Mask Kit", "Gauze Swab", "Micropore Tape",
                     "Ryles Tube", "Skin Stapler", "Three Way Stopcock", "Extension Line", "Surgical Blade", "Ethilon Suture", "Crepe Bandage", "ECG Electrodes",
                     "Central Line Kit", "Endotracheal Tube", "Suction Catheter", "Spinal Needle", "OT Consumables", "Chest Drain Kit", "Cotton Roll", "Surgical Tape"],
    Cat.IMPLANT: ["Drug Eluting Stent", "Titanium Plate", "Cortical Screw", "Knee Implant", "Hip Prosthesis", "Intraocular Lens", "Hernia Mesh",
                  "Pacemaker", "Bone Cement", "Cancellous Screw", "Heart Valve Prosthesis", "DJ Stent", "Coronary Stent", "Interlocking Nail", "K Wire",
                  "Femoral Component", "Acetabular Cup", "Foldable IOL", "Spinal Cage", "Prolene Mesh"],
    Cat.DIAGNOSTIC: ["Complete Blood Count", "CBC", "X-Ray Chest", "MRI Brain", "CT Scan Abdomen", "USG Abdomen", "ECG", "2D Echo", "Lipid Profile",
                     "Liver Function Test", "LFT", "Kidney Function Test", "KFT", "Blood Culture", "Urine Routine", "HbA1c", "Dengue NS1", "RT PCR", "D Dimer",
                     "Serum Creatinine", "Histopathology", "Troponin I", "Thyroid Profile", "CRP", "HIV Test", "Endoscopy Diagnostic", "Angiography", "ABG Analysis",
                     "Procalcitonin", "Serum Electrolytes", "PT INR", "Blood Sugar Random", "Laboratory Charges", "Radiology Charges", "Pathology"],
    Cat.NON_MEDICAL: ["Admission Fee", "Registration Charges", "Medical Records Charges", "MRD Charges", "Food and Beverages", "Attendant Food", "Diet Charges",
                      "Telephone Charges", "Television Charges", "Laundry Charges", "Housekeeping", "Toiletries Kit", "Visitor Pass", "Biomedical Waste Charges",
                      "Documentation Charges", "Service Charges", "Baby Food", "Tissue Paper", "Mineral Water", "Slippers", "Administrative Charges",
                      "Establishment Charges", "File Charges", "Attendant Bed", "Discharge Processing Fee", "Infection Control Charges", "Luxury Tax", "Hand Sanitizer"],
}
_DATA = Path(__file__).resolve().parent.parent / "data"
for _row in (_DATA / "extra_items.txt").read_text().splitlines():
    _c, _, _v = _row.partition(": ")
    ITEMS[Cat(_c)] += _v.split("|")
# 9,000 real Indian medicine names, sampled from junioralive/Indian-Medicine-Dataset (MIT licence).
BRANDS = (_DATA / "medicine_brands.txt").read_text().splitlines()
ABBR = {"charges": ["chgs", "chrgs", "chg", "charge"], "charge": ["chg"], "consultation": ["consltn", "consult", "cons"], "consultant": ["consult", "cons"],
        "surgeon": ["surg", "surgn"], "operation theatre": ["ot", "o.t."], "private": ["pvt"], "room": ["rm", "room"], "nursing": ["nsg", "nurs"],
        "professional": ["prof"], "anaesthetist": ["anaes", "anesth"], "anaesthesia": ["anaes", "anesth"], "disposable": ["disp"], "surgical": ["surg"],
        "administration": ["admn", "admin"], "registration": ["regn", "reg"], "documentation": ["docn"], "medical": ["med"], "records": ["rec"],
        "equipment": ["eqpt", "equip"], "catheter": ["cath"], "ultrasound": ["usg"], "syringe": ["syr"], "visit": ["vst"], "assistant": ["asst"],
        "deluxe": ["dlx"], "laboratory": ["lab"], "abdomen": ["abd"], "complete": ["comp"], "implant": ["impl"], "screw": ["scrw"], "general": ["gen"],
        "accommodation": ["accom"], "physiotherapy": ["physio"], "procedure": ["proc"], "consumables": ["consumbl", "cons"],
        "test": ["tst"], "serum": ["sr", "sr.", "s."], "x ray": ["xr", "x-ray"], "doctor": ["dr", "dr."], "suture": ["sut"], "bandage": ["bndg"],
        "dressing": ["drsg"], "stay": ["days"], "per day": ["/day", "daily"], "intensive": ["int"], "physician": ["phys"], "food": ["meals"],
        "service": ["svc"], "services": ["svc"], "processing": ["procsg"], "culture": ["c/s"], "major": ["maj"], "emergency": ["emer", "emg"],
        "prosthesis": ["prosth"], "titanium": ["ti"], "theatre": ["theater", "thtr"], "needle": ["ndl"], "disp ": ["dispo "], "profile": ["prof", "panel"]}
PRICE = {Cat.ROOM: (1500, 15000), Cat.ICU: (6000, 28000), Cat.NURSING: (300, 2500), Cat.PROFESSIONAL: (800, 90000), Cat.OT: (4000, 45000),
         Cat.PHARMACY: (40, 9000), Cat.CONSUMABLE: (30, 6000), Cat.IMPLANT: (6000, 140000), Cat.DIAGNOSTIC: (200, 14000), Cat.NON_MEDICAL: (50, 3500)}


class Hospital:
    def __init__(self, seed: int, stock: float = .7):
        r = self.r = random.Random(seed)
        self.id = seed
        self.case = r.choice(["upper", "upper", "title", "lower"])
        self.abbr = r.uniform(.0, .8)
        self.typo = r.uniform(0, .06)
        self.code = r.choice(["", "", "", "num", "dept", "hsn"])
        self.brand = r.uniform(.2, .9)
        self.decor = r.uniform(0, .35)
        self.form_first = r.random() < .7
        self.level = r.uniform(.6, 1.6)
        self.stock = {c: r.sample(v, max(3, int(len(v) * stock))) for c, v in ITEMS.items()}
        self.drugs = r.sample(DRUGS, int(len(DRUGS) * stock))

    def base(self, cat, r):
        if cat != Cat.PHARMACY:
            return r.choice(self.stock[cat])
        if r.random() < .12:
            return r.choice(["Pharmacy Charges", "Medicines", "Drugs and Medicines", "Pharmacy Bill", "Oxygen Charges", "Blood Transfusion PRBC", "IV Fluids"])
        if r.random() < .55:
            s = r.choice(BRANDS)
            if r.random() < .75:   # bills usually shorten "Dolo 650 Tablet" to "TAB DOLO 650" or "DOLO 650"
                forms = {"Tablet": "Tab", "Injection": "Inj", "Capsule": "Cap", "Syrup": "Syp", "Suspension": "Susp", "Cream": "", "Infusion": ""}
                for long, short in forms.items():
                    if s.endswith(long):
                        s = s[:-len(long)].strip()
                        s = f"{short} {s}".strip() if r.random() < .5 else s
            words = s.split()
            return " ".join(words[:r.choice([1, 2, 2, 3, 5])]) if len(words) > 1 and len(words[0]) > 3 else s
        generic, brand, dose = r.choice(self.drugs)
        name = brand if r.random() < self.brand else generic
        form = r.choice(["Inj", "Inj.", "Injection"] if r.random() < .6 else ["Tab", "Tab.", "Cap", "Syp", "Infusion"])
        dose = dose if r.random() < .8 else ""
        return " ".join(x for x in ([form, name, dose] if self.form_first else [name, dose, form]) if x)

    def write(self, cat, r):
        s = self.base(cat, r)
        for k, v in ABBR.items():
            if r.random() < self.abbr:
                s = re.sub(rf"\b{k}\b", r.choice(v), s, flags=re.I)
        if r.random() < self.typo * 3 and len(s) > 6:
            i = r.randrange(1, len(s) - 2)
            s = r.choice([s[:i] + s[i + 1:], s[:i] + s[i + 1] + s[i] + s[i + 2:]])
        if r.random() < self.decor:
            s = r.choice([f"{s} x{r.randint(2, 9)}", f"{s} - IP", f"IP {s}", f"{s} ({r.randint(1, 9)} days)", f"{s} / day", f"{s} [{r.randint(1, 30)}/{r.randint(1, 12)}]",
                          f"{s} - {r.choice('ABC')}", f"Dr {r.choice(['Rao', 'Mehta', 'Iyer', 'Khan', 'Das', 'Gupta'])} {s}" if cat == Cat.PROFESSIONAL else s])
        if self.code == "num":
            s = f"{r.randrange(1000, 99999)} {s}"
        elif self.code == "dept":
            s = f"{r.choice(['IPD', 'WRD', 'SVC', 'GEN'])}/{s}"
        elif self.code == "hsn" and cat in (Cat.PHARMACY, Cat.CONSUMABLE, Cat.IMPLANT):
            s = f"{s} HSN{r.randrange(3000, 9100)}"
        return {"upper": s.upper(), "lower": s.lower(), "title": s}[self.case]


def line_dataset(hospitals, per_hospital, seed=0, stock=.7):
    """(text, category, hospital) rows with a realistic, uneven category mix."""
    rows, mix = [], [6, 3, 5, 12, 6, 28, 16, 4, 16, 8]
    for h in hospitals:
        hosp, r = Hospital(h, stock), random.Random(seed * 100003 + h)
        for cat in r.choices(CATS, mix_for(mix), k=per_hospital):
            rows.append((hosp.write(cat, r), cat.value, h))
    return rows


def mix_for(mix):
    # CATS order: room icu nursing professional ot pharmacy consumable implant diagnostic non_medical
    return mix


def make_policy(r: random.Random) -> Policy:
    si = r.choice([200000, 300000, 500000, 500000, 1000000])
    kind = r.random()
    return Policy(
        name="Synthetic", sum_insured=si, room_cap_pct=1 if kind < .45 else (2 if kind < .55 else None),
        room_cap=r.choice([3000, 4000, 5000]) if .55 <= kind < .85 else None, icu_cap_pct=2 if r.random() < .25 else None,
        copay_pct=r.choice([0, 0, 0, 10, 20]), excludes_non_medical=True, excludes_consumables=r.random() < .25,
        room_scope=r.choice(["associated", "associated", "associated", "unspecified"]))


def make_bill(r: random.Random, hosp: Hospital, policy: Policy):
    """Returns [(text, amount, qty, category)]."""
    days = r.randint(2, 7)
    cap = policy.room_cap_rupees or 5000
    rate = round(cap * r.choice([.8, 1.0, 1.25, 1.5, 1.6, 2.0]) / 100) * 100
    out = [(hosp.write(Cat.ROOM, r), rate * days, days, Cat.ROOM)]
    if r.random() < .3:
        d = r.randint(1, 3)
        out.append((hosp.write(Cat.ICU, r), round(r.uniform(7000, 18000), -2) * d, d, Cat.ICU))
    plan = [(Cat.NURSING, (1, 2)), (Cat.PROFESSIONAL, (2, 4)), (Cat.OT, (0, 2)), (Cat.PHARMACY, (4, 10)), (Cat.CONSUMABLE, (2, 6)),
            (Cat.IMPLANT, (0, 1)), (Cat.DIAGNOSTIC, (2, 6)), (Cat.NON_MEDICAL, (1, 3))]
    for cat, (lo, hi) in plan:
        for _ in range(r.randint(lo, hi)):
            a, b = PRICE[cat]
            amt = float(np.exp(r.uniform(np.log(a), np.log(b)))) * hosp.level
            q = r.choice([1, 1, 1, 2, 3, 5, 10]) if cat in (Cat.PHARMACY, Cat.CONSUMABLE) else 1
            unit = round(amt / q, 2 if cat == Cat.PHARMACY else 0) or 1.0
            out.append((hosp.write(cat, r), round(unit * q, 2), q, cat))
    return out


ERRORS = ("cut_everything", "wrong_cap", "extra_copay", "consumables_removed", "line_dropped", "cut_icu_too", "unexplained")


def make_claim(seed: int, hospital: int, p_wrong=.6) -> dict:
    """A claim with a known truth: the rule used, the lawful payable and the rupees wrongly cut."""
    r = random.Random(seed)
    for _ in range(50):
        pol = make_policy(r)
        bill = make_bill(r, Hospital(hospital, .8), pol)
        lines = [BillLine.known(t, a, c, q) for t, a, q, c in bill]
        claim = Claim(policy=pol, lines=lines, paid=0, policy_start=date(2023, r.randint(1, 12), 1), differential_billing=True)
        fair = rule_for(pol, "associated")
        due = calculate(claim, fair)["payable"]
        error, used, dropped = None, fair, None
        if r.random() < p_wrong:
            error = r.choice(ERRORS)
            si = pol.sum_insured
            if error == "cut_everything":
                used = fair.with_(room="all")
            elif error == "cut_icu_too":
                used = fair.with_(room="everything")
            elif error == "wrong_cap":
                caps = [c for c in (si * .01, si * .015) if c < (fair.cap or 1e12) - 1]
                if not caps:
                    continue
                used = fair.with_(room="associated", cap=r.choice(caps))
            elif error == "extra_copay":
                used = fair.with_(copay=fair.copay + 10)
            elif error == "consumables_removed":
                used = fair.with_(no_consumables=True)
        paid = calculate(claim, used)["payable"]
        if error == "line_dropped":
            share = [x["allowed"] for x in calculate(claim, fair)["lines"]]
            pick = [i for i, v in enumerate(share) if v > 800]
            dropped = r.choice(pick)
            rest = claim.model_copy(update={"lines": [x if i != dropped else x.model_copy(update={"amount": 0.0}) for i, x in enumerate(lines)]})
            paid = calculate(rest, fair)["payable"]
        elif error == "unexplained":
            paid = due * r.uniform(.55, .93)
        paid = float(round(paid))
        if error and due - paid < 300:
            continue
        return {"id": seed, "hospital": hospital, "claim": claim.model_copy(update={"paid": paid}), "error": error, "rule": used,
                "dropped": dropped, "due": due, "wrong": round(max(due - paid, 0), 2) if error else 0.0, "cats": [c.value for *_, c in bill]}
    raise RuntimeError("could not build a claim with a visible error")
