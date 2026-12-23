"""Put several policies side by side: every rule and benefit, who is ahead on it, and what the same stay would cost under each."""
from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, Field

from . import aspects, rulebook
from .domain import BillLine, Claim, Policy
from .engine import calculate, rule_for
from .explain import rs


class Cell(BaseModel):
    state: str = Field(max_length=20)
    value: float | None = None
    values: list[float] | None = Field(default=None, max_length=20)
    text: str = Field(max_length=200)
    quote: str | None = Field(default=None, max_length=1500)
    page: int | None = None


class Term(BaseModel):
    value: float | bool | str | None = None
    quote: str | None = Field(default=None, max_length=3000)


class Limit(BaseModel):
    name: str = Field(max_length=200)
    value: float
    quote: str = Field(default="", max_length=600)


class Sometimes(BaseModel):
    field: str = Field(max_length=40)
    value: float | bool | str | None = None
    quote: str = Field(default="", max_length=1500)


class Read(BaseModel):
    """One policy as the reader returned it, with any corrections the person made to `policy`."""
    policy: Policy
    terms: dict[str, Term] = Field(default={}, max_length=30)
    aspects: dict[str, Cell] = Field(default={}, max_length=60)
    limits: list[Limit] = Field(default=[], max_length=20)
    sometimes: list[Sometimes] = Field(default=[], max_length=20)
    room_by_category: bool = False
    insurer: str | None = Field(default=None, max_length=80)
    starts: date | None = None


SCOPE = {"room_only": "Only the room charge", "associated": "Room, nursing, doctors and theatre", "all": "Every charge on the bill"}
MONEY = [("sum_insured", "Sum insured", 1), ("room", "Room rent limit", 1), ("room_scope", "What is cut if the room costs more", 0), ("icu", "ICU limit", 1), ("copay_pct", "Share you always pay (co-payment)", -1),
         ("copay_cases", "Extra co-payment in some cases", 0), ("deductible", "Amount you pay first (deductible)", -1), ("excludes_non_medical", "Gloves, masks and other non-medical items", 0), ("limits", "Limits for single treatments", 0)]
# What usually moves the most money or trouble, first.
WEIGHT = ["room", "copay_pct", "copay_cases", "ped_wait", "specific_wait", "deductible", "maternity", "restore", "sum_insured", "home_care", "bonus_max", "post_days", "pre_days", "opd", "modern", "donor", "newborn", "ayush", "day_care", "icu", "bonus", "ambulance", "checkup"]
FAR = 1e12                                    # "no limit" as a number


def _label(name: str) -> str:
    """'We will pay maternity expenses' -> 'Maternity expenses'"""
    n = re.sub(r"^(?:(?:we|the company|the insurer) (?:will|shall) (?:pay|indemnify|reimburse)|the|our|expenses? (?:for|of|on)|(?:up to|limited to)|for|treatment of)\s+", "", re.sub(r"^the expenses", "expenses", name, flags=re.I), flags=re.I).strip() or name
    return n[0].upper() + n[1:]


def _money(p: Read, key: str) -> dict:
    x, t = p.policy, p.terms

    def cell(state, text, value=None, field=None):
        src = t.get(field or key)
        typed = src is None or src.value != getattr(x, field or key, None)
        return {"state": state, "text": text, "value": value, "quote": None if typed or not src else src.quote, "page": None}
    if key == "sum_insured":
        known = key in t and t[key].value == x.sum_insured
        return cell("value", rs(x.sum_insured), x.sum_insured) if known else {"state": "value", "text": f"{rs(x.sum_insured)} (entered, not in the PDF)", "value": x.sum_insured, "quote": None, "page": None}
    if key in ("room", "icu"):
        flat, pct = getattr(x, f"{key}_cap"), getattr(x, f"{key}_cap_pct")
        cap = x.room_cap_rupees if key == "room" else x.icu_cap_rupees
        field = f"{key}_cap" if flat else f"{key}_cap_pct"
        if cap:
            return cell("value", f"{rs(cap)} a day" + (f" ({pct:g}% of the sum insured)" if pct and cap != flat else ""), cap, field)
        if t.get(f"{key}_cap") and t[f"{key}_cap"].value is None:
            return cell("value", "No rupee limit", FAR, f"{key}_cap")
        if key == "room" and p.room_by_category:
            return {"state": "stated", "text": "Set by room category, no rupee limit", "value": None, "quote": t["room_scope"].quote if "room_scope" in t else None, "page": None}
        return {"state": "missing", "text": "No limit found", "value": None, "quote": None, "page": None}
    if key == "room_scope":
        if x.room_scope == "unspecified":
            return {"state": "missing", "text": "Not found", "value": None, "quote": None, "page": None}
        return cell("value", SCOPE[x.room_scope])
    if key == "copay_pct":
        return cell("value", f"{x.copay_pct:g}%" if x.copay_pct else "None", x.copay_pct) if x.copay_pct or key in t else {"state": "missing", "text": "None found", "value": None, "quote": None, "page": None}
    if key == "deductible":
        return cell("value", rs(x.deductible) if x.deductible else "None", x.deductible) if x.deductible or key in t else {"state": "missing", "text": "None found", "value": None, "quote": None, "page": None}
    if key == "copay_cases":
        c = [s for s in p.sometimes if s.field == "copay_pct" and isinstance(s.value, float | int) and s.value]
        if not c:
            return {"state": "missing", "text": "None found", "value": None, "quote": None, "page": None}
        v = sorted({s.value for s in c})
        return {"state": "varies", "text": " or ".join(f"{a:g}%" for a in v[:4]) + ", see the quote", "value": None, "quote": c[0].quote, "page": None}
    if key == "excludes_non_medical":
        if key not in t:
            return {"state": "missing", "text": "Usually not covered", "value": None, "quote": None, "page": None}
        return cell("excluded" if x.excludes_non_medical else "covered", "Not covered" if x.excludes_non_medical else "Covered")
    if not p.limits:
        return {"state": "missing", "text": "None found", "value": None, "quote": None, "page": None}
    return {"state": "varies", "text": "; ".join(f"{_label(a.name)}: {rs(a.value)}" for a in p.limits[:6]) + ("; and more" if len(p.limits) > 6 else ""), "value": None, "quote": p.limits[0].quote, "page": None}


def _best(cells, better):
    """Which policies are ahead on this row. Silent unless every policy can be compared, because 'not found' is not 'not covered'."""
    states = [c["state"] for c in cells]
    if any(s in ("covered", "excluded") for s in states):
        if all(s in ("covered", "excluded", "optional", "some plans") for s in states) and "covered" in states and len(set(states)) > 1:
            return [i for i, s in enumerate(states) if s == "covered"]
        return []
    vals = [c["value"] for c in cells]
    if not better or any(v is None for v in vals) or len(set(vals)) < 2:
        return []
    top = max(vals) if better > 0 else min(vals)
    return [i for i, v in enumerate(vals) if v == top]


def table(policies: list[Read]) -> list[dict]:
    """[{name, rows: [{key, name, better, cells, best, differs}]}]"""
    groups = [{"name": "What it pays", "rows": [(k, n, b, [_money(p, k) for p in policies]) for k, n, b in MONEY]}]
    blank = Cell(state="missing", text="Not found")
    for g in aspects.GROUPS:
        groups.append({"name": g, "rows": [(a.key, a.name, a.better, [p.aspects.get(a.key, blank).model_dump() for p in policies]) for a in aspects.ASPECTS if a.group == g]})
    for g in groups:
        g["rows"] = [{"key": k, "name": n, "better": b, "cells": c, "best": _best(c, b), "differs": len({x["text"] for x in c}) > 1} for k, n, b, c in g["rows"]]
    return groups


def differences(groups, names, most=8) -> list[dict]:
    """The rows that differ, most important first: {key, name, ahead: [names], text}. `ahead` is empty when the answers can't be ranked."""
    def counts(r):
        return r["key"] in WEIGHT and (r["best"] or (r["differs"] and all(c["state"] != "missing" for c in r["cells"])))
    rows = sorted((r for g in groups for r in g["rows"] if counts(r)), key=lambda r: WEIGHT.index(r["key"]))
    rows = sorted(rows[:most], key=lambda r: not r["best"])
    low = lambda t: t if t.startswith("ICU") else t[0].lower() + t[1:]  # noqa: E731
    return [{"key": r["key"], "name": r["name"], "ahead": [names[i] for i in r["best"]], "text": ". ".join(f"{n}: {low(c['text'])}" for n, c in zip(names, r["cells"]))} for r in rows]


# ---------------------------------------------------------------- the same stay under each policy

K = BillLine.known
STAYS = [
    {"id": "fever", "name": "Dengue, 4 days", "wait": "initial_wait", "limit": r"dengue", "lines": [K("Private room", 28000, "room", 4), K("Nursing", 6000, "nursing", 4), K("Doctor visits", 9600, "professional", 8), K("Medicines", 14500, "pharmacy"), K("Tests", 11900, "diagnostic"), K("Gloves and masks", 2100, "non_medical")]},
    {"id": "cataract", "name": "Cataract surgery, one eye", "wait": "specific_wait", "limit": r"cataract", "lines": [K("Room", 7000, "room"), K("Surgeon", 28000, "professional"), K("Theatre", 14000, "ot"), K("Lens", 24000, "implant"), K("Medicines", 3200, "pharmacy"), K("Tests", 2300, "diagnostic"), K("Eye kit and slippers", 900, "non_medical")]},
    {"id": "gallbladder", "name": "Gallbladder surgery, 3 days", "wait": "specific_wait", "limit": r"gall|cholecyst|stone", "lines": [K("Private room", 24000, "room", 3), K("Nursing", 4500, "nursing", 3), K("Surgeon and anaesthetist", 69000, "professional"), K("Theatre", 26000, "ot"), K("Medicines", 18400, "pharmacy"), K("Disposables", 12600, "consumable"), K("Tests", 9800, "diagnostic"), K("Admission kit and records fee", 2700, "non_medical")]},
    {"id": "bypass", "name": "Heart bypass for a known heart condition, 8 days", "wait": "ped_wait", "limit": r"bypass|cardiac|heart", "lines": [K("Private room", 40000, "room", 5), K("ICU", 54000, "icu", 3), K("Nursing", 14000, "nursing", 8), K("Surgeons", 180000, "professional"), K("Theatre", 95000, "ot"), K("Medicines", 62000, "pharmacy"), K("Disposables", 48000, "consumable"), K("Tests", 39000, "diagnostic"), K("Non-medical items", 11000, "non_medical")]},
]


def _wait(p: Read, key: str) -> tuple[float | None, bool]:
    """(months, is it the longest of several)"""
    c = p.aspects.get(key)
    if not c or c.state == "missing":
        return None, False
    v = c.value if c.value is not None else max(c.values or [0])
    return (v / 30 if key == "initial_wait" else v), c.value is None


def stay(p: Read, lines, held_months: int, wait: str | None = None, limit: str | None = None) -> dict:
    """What this policy pays for one stay. The notes say what the figure rests on."""
    billed, notes, policy = sum(x.amount for x in lines), [], p.policy
    if wait:
        w, longest = _wait(p, wait)
        if w is None:
            notes.append("Waiting period not found, so none is applied.")
        elif held_months < w:
            return {"pays": 0.0, "you_pay": billed, "notes": [f"Nothing yet: the waiting period is {aspects.show(aspects.BY_KEY[wait], w * 30 if wait == 'initial_wait' else w)}{' at most' if longest else ''}."]}
    if limit and (hit := next((x for x in p.limits if re.search(limit, x.name, re.I)), None)):
        policy = policy.model_copy(update={"sublimit": hit.value})
        notes.append(f"Limit for this treatment: {rs(hit.value)}.")
    elif policy.sublimit and limit:
        policy = policy.model_copy(update={"sublimit": None})        # a limit typed in for one claim does not follow to other treatments
    scope = rulebook.room_scope(policy, p.starts).scope
    out = calculate(Claim(policy=policy, lines=lines, paid=0), rule_for(policy, scope))["payable"]
    if policy.room_cap_rupees and any(x.probs and "room" in x.probs and x.amount / x.qty > policy.room_cap_rupees for x in lines):
        notes.append("The room costs more than the limit" + (", so other charges are cut too." if scope != "room_only" else "."))
    if p.room_by_category and not policy.room_cap_rupees:
        notes.append("Assumes the room is in your category.")
    return {"pays": out, "you_pay": round(billed - out, 2), "notes": notes}


def stays(policies: list[Read], held_months: int, own: list[BillLine] | None = None) -> list[dict]:
    todo = [*STAYS]
    if own:
        todo.insert(0, {"id": "own", "name": "Your own bill", "wait": None, "limit": None, "lines": own})
    return [{"id": s["id"], "name": s["name"], "billed": round(sum(x.amount for x in s["lines"]), 2), "results": [stay(p, s["lines"], held_months, s["wait"], s["limit"]) for p in policies]} for s in todo]


def old_rules(policies: list[Read]) -> str | None:
    """Published wordings from before April 2024 still print longer waits than IRDAI now allows."""
    top = lambda k: max([max([a.value or 0, *(a.values or [])]) for p in policies if (a := p.aspects.get(k))], default=0)  # noqa: E731
    if top("ped_wait") > 36 or top("specific_wait") > 36 or top("moratorium") > 60:
        return "Some of these PDFs are older wordings. Since 2024, IRDAI allows at most 3 years for illnesses you already have and for listed treatments, and 5 years for non-disclosure. Ask for the current wording."
    return None


def compare(policies: list[Read], held_months=48, own=None) -> dict:
    groups, names = table(policies), [p.policy.name for p in policies]
    found = [sum(c["state"] != "missing" for g in groups for r in g["rows"] for c in [r["cells"][i]]) for i in range(len(policies))]
    return {"names": names, "groups": groups, "differences": differences(groups, names), "stays": stays(policies, held_months, own), "note": old_rules(policies), "found": found, "facts": sum(len(g["rows"]) for g in groups)}
