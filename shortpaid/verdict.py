"""The last word on whether a number in a policy is a rule for every buyer.

The patterns, the clause reader and the checks in policydoc.py each say something about a number, and they do not always
agree. This module turns what they say into a few dozen signals and weighs them with a small model trained on policies
whose rules were written down by hand (scripts/train_verdict.py). One value per rule is kept, or none.
"""
from __future__ import annotations

import json
import re

import numpy as np

from .minilm import MODELS

FIELDS = ("room_cap", "room_cap_pct", "icu_cap", "icu_cap_pct", "copay_pct", "deductible")
KIND = {"room_cap": 1, "room_cap_pct": 1, "icu_cap": 2, "icu_cap_pct": 2, "copay_pct": 3, "deductible": 4}
WINDOW = {       # words near the number that often mean "not for everybody" or "not this kind of limit"
    "plan": r"\bplans?\b|\b(?:silver|gold|platinum|diamond|classic|premier|basic)\b", "age": r"\bage[ds]?\b|\byears? (?:of age|and above|old)|\bentry\b|senior", "choice": r"\bopt(?:s|ed|ing|ion|ional)?\b|volunt|\badd-?on\b|choose|chosen|discount|loading",
    "place": r"\bzone\b|\btier\b|class [a-c]\b|\bcit(?:y|ies)\b|network|metro", "money_steps": r"\d\s*(?:lakhs?|lacs?)\b|\b\d{1,2},\d\d,000\b", "cash": r"\bcash\b|allowance|\bbenefit\b|convalesc|attendant|accompan|companion",
    "one_illness": r"pre-?existing|cataract|hernia|knee|maternity|dialysis|specified (?:disease|illness)|major illness|ayush|domiciliary|psychiatr", "schedule": r"schedule|certificate of insurance|as (?:mentioned|specified|stated|shown)",
    "example": r"illustrat|example|scenario|\be\.?g\b", "per_day": r"per day|/ ?day|a day|daily|each day", "of_sum": r"of (?:the )?(?:base |basic )?(?:sum insured|sum assured|\bs\.?i\b)", "all_claims": r"(?:each|every|all|any)\b[^.]{0,30}\bclaims?", "whichever": r"whichever|maximum|not exceed|subject to|up ?to|limited to"}
NAMES = [*(f"is_{f}" for f in FIELDS), "best", "mean", "sure", "some_low", "some_high", "times", "rival", "rivals", "pattern", "pattern_doubts", "rules", "rules_doubt", "checks_ok", "checks_some", "checks_other", "partner", "partner_rules", "family", "family_rules", "family_doubt",
         "other_kind", "plans", "length", "pair_twice", "pair_near", "usual", "named_plan", *(f"near_{k}" for k in WINDOW), *(f"copay_near_{k}" for k in WINDOW)]


NAMED_PLAN = re.compile(r"\b(?:under|for|in case of|in)\b[^.]{0,12}\b(?:[A-Z][\w-]+ (?:and |& )?){1,3}(?:[Pp]lans?|[Vv]ariants?)\b")
USUAL = {"room_cap": (4000, 5000), "room_cap_pct": (1, 2), "icu_cap": (8000, 10000), "icu_cap_pct": (2, 4, 5), "copay_pct": (5, 10, 20), "deductible": ()}


def candidates(seen, patterns, doubts, rules, rules_doubt, check, plausible, flat, plans):
    """[{field, value, quote, x}] for every value anybody proposed. `patterns` and `rules` are {field: {value, quote}} from
    the hand-written patterns alone and from all the rules together; `check(field, value, quote)` is policydoc.second_look."""
    by: dict = {}
    for n in seen["numbers"]:
        for f in FIELDS:
            p = n["kinds"][KIND[f]]
            if f.endswith("_pct") == n["pct"] and p > .15 and plausible(f, n["value"]):
                by.setdefault((f, n["value"]), []).append((p, n))
    for src in (patterns, rules):
        for f, t in src.items():
            if f in FIELDS and t.get("value"):
                by.setdefault((f, float(t["value"])), [])
    alive = {k: max([p * (1 - n["some"]) for p, n in v] or [0]) for k, v in by.items()}
    base = lambda f: f.removesuffix("_pct")                         # noqa: E731
    both = lambda f: (base(f), base(f) + "_pct")                    # noqa: E731
    out = []
    for (f, v), ms in by.items():
        ms.sort(key=lambda m: -m[0] * (1 - m[1]["some"]))
        known = rules.get(f) if rules.get(f, {}).get("value") == v else patterns.get(f) if patterns.get(f, {}).get("value") == v else None
        quote = known["quote"] if known else ms[0][1]["quote"]
        verdict = check(f, v, quote, flat) if known else check(f, v, ms[0][1]["quote"], flat)
        rivals = [a for (g, w), a in alive.items() if g == f and w != v]
        partner = [a for (g, w), a in alive.items() if g != f and base(g) == base(f)] if f[:4] in ("room", "icu_") else []
        other = both({"room_cap": "icu_cap", "icu_cap": "room_cap"}[base(f)]) if base(f) in ("room_cap", "icu_cap") else ()
        mine, theirs = f in ("icu_cap", "icu_cap_pct"), [w for (g, w), a in alive.items() if g in other and g.endswith("_pct") == f.endswith("_pct") and (a > .3 or rules.get(g, {}).get("value") == w)]
        ratios = [v / w if mine else w / v for w in theirs]          # intensive care is allowed twice the ordinary room, more or less
        named = bool(f in KIND and any(NAMED_PLAN.search(re.sub(r"\b(?:[Bb]oth|[Aa]ll|[Aa]ny|[Ee]ither)\b[^.]{0,8}[Pp]lans?", "", n["text"][max(0, n["text"].index("[ ") - 90):n["text"].index(" ]") + 60])) for _, n in ms))
        named |= f[:4] in ("room", "icu_") and bool(ms) and all(re.search(r"\bactuals?\s+actuals?\b", n["text"][max(0, n["text"].index("[ ") - 90):n["text"].index(" ]") + 130], re.I) for _, n in ms)      # the other plans' columns say "actual"
        near = " ".join(n["text"][max(0, n["text"].index("[ ") - 110):n["text"].index(" ]") + 110] for _, n in ms[:3]) or quote
        words = [float(bool(re.search(rx, near, re.I))) for rx in WINDOW.values()]
        some = [n["some"] for _, n in ms] or [.5]
        x = [*(float(f == g) for g in FIELDS), alive[f, v], float(np.mean([p * (1 - n["some"]) for p, n in ms])) if ms else 0., max([p for p, _ in ms] or [0.]), min(some), max(some), min(len(ms), 5) / 5,
             max(rivals or [0.]), min(sum(a > .3 for a in rivals), 4) / 4, float(patterns.get(f, {}).get("value") == v), float(any(d["field"] == f and d["value"] == v for d in doubts)),
             float(rules.get(f, {}).get("value") == v), float(any(d["field"] == f and d["value"] == v for d in rules_doubt)), float(verdict is None), float(verdict == "some"), float(verdict == "other"),
             max(partner or [0.]), float(any(rules.get(g, {}).get("value") for g in both(f) if g != f)) if partner else 0., max([a for (g, _), a in alive.items() if g in other] or [0.]), float(any(rules.get(g, {}).get("value") for g in other)),
             float(any(d["field"] in other for d in rules_doubt) and not any(rules.get(g, {}).get("value") for g in other)), max([sum(n["kinds"][k] for k in (0, 5, 6)) for _, n in ms] or [0.]), float(plans), min(len(flat), 300_000) / 300_000,
             float(any(abs(r - 2) < .01 for r in ratios)), float(any(1.2 <= r <= 3 for r in ratios)), float(v in USUAL[f]), float(named),
             *words, *(w * (f == "copay_pct") for w in words)]
        out.append({"field": f, "value": v, "quote": quote, "x": x})
    return out


def decide(proposed):
    """{field: the value to fill in, or None} for every field somebody proposed a value for. Empty without a trained weigher."""
    model = load()
    if not model or not proposed:
        return {}
    out = {}
    for c, p in sorted(zip(proposed, model([c["x"] for c in proposed])), key=lambda z: -z[1]):
        never = any(c["x"][NAMES.index(n)] for n in ("checks_other", "named_plan"))      # the words around it say it is another amount, or one plan's
        out.setdefault(c["field"], {**c, "sure": float(p)} if p > CUT and not never else None)
    return out


CUT = .45       # chosen by cross-validation over insurers


class Weigher:
    """Boosted trees and a logistic regression, stored as plain numbers, so the app needs no training library."""

    def __init__(self, path=None):
        d = json.loads((path or MODELS / "clause_reader" / "verdict.json").read_text())
        self.trees, self.start, self.rate = [[np.array(a) for a in t] for t in d["trees"]], d["start"], d["rate"]

        self.weights, self.bias, self.mean, self.scale = (np.array(d["linear"][k]) for k in ("weights", "bias", "mean", "scale"))

    def __call__(self, xs):
        """The average of two opinions: boosted trees and a straight line."""
        x = np.asarray(xs, float)
        z = np.full(len(x), self.start)
        for feature, cut, left, right, value in self.trees:
            at = np.zeros(len(x), int)
            while (inner := feature[at] >= 0).any():
                go = x[np.arange(len(x)), np.maximum(feature[at], 0)] <= cut[at]
                at = np.where(inner, np.where(go, left[at], right[at]), at)
            z += self.rate * value[at]
        line = (x - self.mean) / self.scale @ self.weights + self.bias
        return (1 / (1 + np.exp(-z)) + 1 / (1 + np.exp(-line))) / 2


def load():
    """The trained weigher, or None when its file is not installed. The rules in policydoc.py then decide alone."""
    global _weigher
    if _weigher is None:
        _weigher = Weigher() if (MODELS / "clause_reader" / "verdict.json").exists() else False
    return _weigher or None


_weigher = None
