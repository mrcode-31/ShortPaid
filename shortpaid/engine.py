"""The deterministic payout calculator. No model output is ever used as a number here."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .domain import ASSOCIATED, CATS, IDX, PROTECTED, Cat, Claim, Policy

ROOM_RULES = ("none", "room_only", "associated", "all", "everything")
_ASSOC = [IDX[c] for c in ASSOCIATED]
_PROT = [IDX[c] for c in PROTECTED]
R, I, N = IDX[Cat.ROOM], IDX[Cat.ICU], IDX[Cat.NURSING]
NM, CO = IDX[Cat.NON_MEDICAL], IDX[Cat.CONSUMABLE]


@dataclass(frozen=True)
class Rule:
    """One complete way of turning a categorised bill into a payment."""
    room: str = "none"            # how far the room-rent cut reaches; "everything" also hits ICU
    cap: float | None = None      # rupees per day
    icu_cap: float | None = None
    no_non_medical: bool = False
    no_consumables: bool = False
    copay: float = 0.0            # percent
    deductible: float = 0.0
    sublimit: float | None = None
    sum_insured: float = float("inf")
    nursing_in_cap: bool = False  # nursing counted with room rent against the daily cap

    def with_(self, **kw):
        return replace(self, **kw)

    @property
    def complexity(self):
        return ((self.room != "none") + (self.room in ("all", "everything")) + (self.room == "everything")
                + self.no_non_medical + self.no_consumables + (self.copay > 0) + (self.deductible > 0)
                + (self.sublimit is not None) + (self.icu_cap is not None) + self.nursing_in_cap)


def rule_for(policy: Policy, scope: str) -> Rule:
    """The rule the policy (plus any binding regulation) actually supports."""
    cap = policy.room_cap_rupees
    return Rule(
        room=scope if cap else "none", cap=cap, icu_cap=policy.icu_cap_rupees,
        no_non_medical=policy.excludes_non_medical, no_consumables=policy.excludes_consumables,
        copay=policy.copay_pct, deductible=policy.deductible, sublimit=policy.sublimit,
        sum_insured=policy.sum_insured, nursing_in_cap=bool(cap) and policy.cap_includes_nursing)


def _ratio(cap, total, days):
    """min(1, cap / daily rate), elementwise, 1 where there is no such charge."""
    if cap is None:
        return np.ones_like(total)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, np.minimum(1.0, cap * days / np.where(total > 0, total, 1)), 1.0)


def coefficients(rule: Rule, sums: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Share of each category that survives the line-level rules. sums, days: (K, C) -> (K, C)."""
    coef = np.ones_like(sums)
    if rule.room != "none":
        base = sums[:, R] + (sums[:, N] if rule.nursing_in_cap else 0)
        rho = np.where(sums[:, R] > 0, _ratio(rule.cap, base, days[:, R]), 1.0)
        coef[:, R] = rho
        if rule.nursing_in_cap:
            coef[:, N] = rho
        if rule.room in ("associated", "all", "everything"):
            coef[:, _ASSOC] = rho[:, None]
        if rule.room in ("all", "everything"):
            coef[:, _PROT] = rho[:, None]
            coef[:, NM] = rho
        if rule.room == "everything":
            coef[:, I] = rho
    if rule.icu_cap is not None:
        coef[:, I] = np.minimum(coef[:, I], _ratio(rule.icu_cap, sums[:, I], days[:, I]))
    if rule.no_non_medical:
        coef[:, NM] = 0
    if rule.no_consumables:
        coef[:, CO] = 0
    return coef


def settle(rule: Rule, gross):
    """Claim-level steps, in the usual order: sub-limit, deductible, co-pay, sum insured."""
    x = gross if rule.sublimit is None else np.minimum(gross, rule.sublimit)
    x = np.maximum(x - rule.deductible, 0) * (1 - rule.copay / 100)
    return np.minimum(x, rule.sum_insured)


def payable(rule: Rule, sums, days):
    return settle(rule, (coefficients(rule, sums, days) * sums).sum(1))


def totals(amounts, qtys, assign):
    """Category sums and day counts for K category assignments. assign: (K, N) ints."""
    onehot = np.eye(len(CATS))[assign]                      # K, N, C
    return np.einsum("n,knc->kc", amounts, onehot), np.einsum("n,knc->kc", qtys, onehot)


def map_assignment(claim: Claim) -> np.ndarray:
    return np.array([IDX[max(x.probs, key=x.probs.get)] for x in claim.lines])


def calculate(claim: Claim, rule: Rule, assign=None) -> dict:
    """Line-by-line working for one rule, for the screen and the evidence pack."""
    a = np.array([x.amount for x in claim.lines], float)
    q = np.array([x.qty for x in claim.lines], float)
    assign = map_assignment(claim) if assign is None else np.asarray(assign)
    sums, days = totals(a, q, assign[None])
    coef = coefficients(rule, sums, days)[0]
    allowed = a * coef[assign]
    gross = float(allowed.sum())
    return {
        "lines": [{"description": x.description, "category": CATS[k].value, "billed": round(float(v), 2),
                   "allowed": round(float(w), 2), "share": round(float(coef[k]), 6)}
                  for x, k, v, w in zip(claim.lines, assign, a, allowed)],
        "gross": round(gross, 2), "payable": round(float(settle(rule, gross)), 2)}
