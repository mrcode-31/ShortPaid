"""Switching insurer at renewal (portability): what waiting time carries over, what starts again, and when.

Sources. IRDAI Master Circular on Health Insurance Business, 29 May 2024, Chapter I: para 12 (portability: credits up to the
sum insured and no claim bonus; old insurer answers in 72 hours, new insurer decides in 5 days) and para 13 (moratorium, 60 months,
counting ported credit). IRDAI (Insurance Products) Regulations 2024: waits of at most 36 months from 1 April 2024.
The sum insured is treated as tranches, each with the date its cover began, because an increase starts its own clocks.
"""
from __future__ import annotations

import calendar
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from . import aspects
from .compare import Read, table
from .explain import rs

MAX_WAIT, MORATORIUM = 36, 60                   # months
CAP_FROM = date(2024, 4, 1)
KINDS = {"ped_wait": "an illness you already had", "specific_wait": "a listed treatment, such as cataract or hernia", "maternity_wait": "maternity", "initial_wait": "a new illness"}


def add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    return date(d.year + y, m + 1, min(d.day, calendar.monthrange(d.year + y, m + 1)[1]))


class Layer(BaseModel):
    amount: float = Field(gt=0, le=1e9)
    since: date


class PortIn(BaseModel):
    old: Read
    new: Read
    layers: list[Layer] = Field(min_length=1, max_length=8, description="the old sum insured, as amounts added on different dates without a break")
    bonus: float = Field(default=0, ge=0, le=1e9)
    renewal: date
    claim_amount: float | None = Field(default=None, gt=0, le=1e9)
    claim_on: date | None = None
    claim_for: Literal["ped_wait", "specific_wait", "maternity_wait", "initial_wait"] = "ped_wait"

    @model_validator(mode="after")
    def _dates(self):
        if any(x.since >= self.renewal for x in self.layers):
            raise ValueError("The cover must have started before the renewal date.")
        if any(x.since.year < 1950 for x in self.layers):
            raise ValueError("Check the date your cover started.")
        if self.claim_on and self.claim_on < self.renewal:
            raise ValueError("The test claim must be after the switch.")
        return self


def tranches(x: PortIn) -> list[dict]:
    """The new sum insured, oldest cover first: [{amount, since, kind}]. kind: carried | bonus | extra"""
    left, out = x.new.policy.sum_insured, []
    old = sorted(x.layers, key=lambda a: a.since)
    todo = [(a.amount, a.since, "carried") for a in old] + ([(x.bonus, old[0].since, "bonus")] if x.bonus else [])
    for amount, since, kind in todo:
        take = min(amount, left)
        if take > 0:
            out.append({"amount": take, "since": since, "kind": kind})
            left -= take
    if left > 0:
        out.append({"amount": left, "since": x.renewal, "kind": "extra"})
    return out


def wait_of(p: Read, key: str, on: date) -> dict | None:
    """{months or days, note} for one wait of a policy, or None if it was not found."""
    c = p.aspects.get(key)
    if not c or c.state == "missing" or (c.value is None and not c.values):
        return None
    v, note = (c.value, None) if c.value is not None else (max(c.values), "The wording gives several figures, so the longest is used.")
    if key in ("ped_wait", "specific_wait") and v > MAX_WAIT and on >= CAP_FROM:
        v, note = MAX_WAIT, f"The wording says {v:g} months. IRDAI has allowed at most {MAX_WAIT} since April 2024, so {MAX_WAIT} is used."
    return {"value": v, "note": note}


def _over(since: date, key: str, v: float) -> date:
    return since + timedelta(days=int(v)) if key == "initial_wait" else add_months(since, int(round(v)))


def plan(x: PortIn, today: date | None = None) -> dict:
    today, parts = today or date.today(), tranches(x)
    waits = []
    for key, what in KINDS.items():
        w = wait_of(x.new, key, x.renewal)
        if key == "maternity_wait" and x.new.aspects.get("maternity") and x.new.aspects["maternity"].state == "excluded":
            continue
        if w is None:
            waits.append({"key": key, "for": what, "wait": None, "note": "Not found in the new policy. Ask the insurer.", "parts": []})
            continue
        note, credit = w["note"], True
        if key == "maternity_wait" and (not (m := x.old.aspects.get("maternity")) or m.state in ("excluded", "missing")):
            credit = False
            note = "We did not find maternity cover in your old policy, so no credit is counted. Ask the new insurer."
        rows = [{**p, "since": p["since"] if credit else x.renewal, "over": _over(p["since"] if credit else x.renewal, key, w["value"])} for p in parts]
        waits.append({"key": key, "for": what, "wait": aspects.show(aspects.BY_KEY[key], w["value"]), "note": note, "parts": rows, "fresh": _over(x.renewal, key, w["value"])})
    out = {
        "tranches": parts, "waits": waits, "new_sum": x.new.policy.sum_insured, "carried": sum(p["amount"] for p in parts if p["kind"] != "extra"), "extra": sum(p["amount"] for p in parts if p["kind"] == "extra"),
        "lost_cover": max(0.0, sum(a.amount for a in x.layers) + x.bonus - x.new.policy.sum_insured),
        "moratorium": [{**p, "over": add_months(p["since"], MORATORIUM)} for p in parts],
        "steps": steps(waits, "ped_wait", x.renewal), "timeline": timeline(x.renewal, today), "changes": changes(x), "claim": None,
        "cannot_know": ["Whether the new insurer accepts you. It can refuse, ask for medical tests or charge more.", "The premium it will quote.", "Any illness it asks to exclude or cover on special terms.", "Whether your hospital is on its cashless list."],
    }
    if x.claim_amount and x.claim_on:
        out["claim"] = claim(x, waits)
    return out


def steps(waits, key, start) -> list[dict]:
    """How the usable cover for one kind of illness grows: [{on, amount}], from the day of the switch."""
    w = next((w for w in waits if w["key"] == key and w["parts"]), None)
    if not w:
        return []
    days = sorted({max(p["over"], start) for p in w["parts"]} | {start})
    return [{"on": d, "amount": sum(p["amount"] for p in w["parts"] if p["over"] <= d)} for d in days]


def claim(x: PortIn, waits) -> dict:
    w = next((w for w in waits if w["key"] == x.claim_for), None)
    if not w or not w["parts"]:
        return {"known": False, "text": f"We can't work this out, because the new policy's waiting period for {KINDS[x.claim_for]} was not found or it is not covered."}
    ready = sum(p["amount"] for p in w["parts"] if p["over"] <= x.claim_on)
    pays = min(ready, x.claim_amount)
    fresh = min(x.new.policy.sum_insured, x.claim_amount) if w["fresh"] <= x.claim_on else 0.0
    return {"known": True, "ready": ready, "pays": pays, "you_pay": x.claim_amount - pays, "if_bought_new": fresh,
            "text": f"{rs(ready)} of the {rs(x.new.policy.sum_insured)} cover has finished its wait by then. Room limits, co-payments and other rules can lower the payment further."}


def timeline(renewal: date, today: date) -> dict:
    d = lambda n: renewal - timedelta(days=n)  # noqa: E731
    left = (renewal - today).days
    late = "The renewal date has passed. You can port only at renewal, so plan for the next one and do not let the policy lapse." if left < 0 else \
        "Less than 30 days are left. Some insurers still accept a request up to 15 days before renewal. Ask at once, and renew the old policy if there is no answer in time." if left < 30 else None
    return {"days_left": left, "warning": late, "steps": [
        {"on": d(60), "what": "Earliest day most insurers accept a request"}, {"on": d(45), "what": "Good day to apply by. Older policy wordings ask for 45 days"},
        {"on": d(30), "what": "Latest day for most insurers"}, {"on": renewal, "what": "Renewal date. The new policy must start here, without a gap"}]}


def changes(x: PortIn) -> dict:
    """What gets better, what gets worse and what could not be compared."""
    out: dict = {"better": [], "worse": [], "check": []}
    for g in table([x.old, x.new]):
        for r in g["rows"]:
            a, b = r["cells"]
            row = {"key": r["key"], "name": r["name"], "old": a["text"], "new": b["text"]}
            if r["best"]:
                out["better" if r["best"] == [1] else "worse"].append(row)
            elif r["differs"] and {a["state"], b["state"]} != {"missing"}:
                out["check"].append(row)
    return out
