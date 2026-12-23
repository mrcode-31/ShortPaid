"""Core types. Money is rupees as float, rounded to paise only at the edges."""
from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Cat(StrEnum):
    ROOM = "room"
    ICU = "icu"
    NURSING = "nursing"
    PROFESSIONAL = "professional"
    OT = "ot"
    PHARMACY = "pharmacy"
    CONSUMABLE = "consumable"
    IMPLANT = "implant"
    DIAGNOSTIC = "diagnostic"
    NON_MEDICAL = "non_medical"


CATS = list(Cat)
IDX = {c: i for i, c in enumerate(CATS)}
# Charges that usually vary with the room category ("associate medical expenses").
ASSOCIATED = (Cat.NURSING, Cat.PROFESSIONAL, Cat.OT)
# Heads the 2020 IRDAI circular kept out of that definition.
PROTECTED = (Cat.PHARMACY, Cat.CONSUMABLE, Cat.IMPLANT, Cat.DIAGNOSTIC)

RoomScope = Literal["room_only", "associated", "all", "unspecified"]


class BillLine(BaseModel):
    description: str
    amount: float = Field(ge=0)
    qty: float = Field(default=1, gt=0)
    # Filled by the classifier, or a one-hot vector once the user confirms it.
    probs: dict[Cat, float] | None = None
    confirmed: bool = False
    # The types named by the bill's own section heading above this line, if it has one.
    section: list[Cat] | None = None

    @model_validator(mode="after")
    def _probs_ok(self):
        if self.probs is not None:
            total = sum(self.probs.values())
            if total <= 0 or min(self.probs.values()) < 0:
                raise ValueError("category probabilities must be non-negative and sum above zero")
            self.probs = {c: p / total for c, p in self.probs.items()}
        return self

    @classmethod
    def known(cls, description, amount, cat, qty=1):
        return cls(description=description, amount=amount, qty=qty, probs={Cat(cat): 1.0}, confirmed=True)


class Policy(BaseModel):
    name: str = "Policy"
    sum_insured: float = Field(gt=0)
    room_cap: float | None = Field(default=None, gt=0, description="rupees per day")
    room_cap_pct: float | None = Field(default=None, gt=0, le=100, description="% of sum insured per day")
    cap_includes_nursing: bool = Field(default=False, description="wording caps 'room, boarding and nursing' together")
    icu_cap: float | None = Field(default=None, gt=0)
    icu_cap_pct: float | None = Field(default=None, gt=0, le=100)
    copay_pct: float = Field(default=0, ge=0, le=100)
    deductible: float = Field(default=0, ge=0)
    sublimit: float | None = Field(default=None, gt=0, description="limit for this treatment")
    excludes_non_medical: bool = True
    excludes_consumables: bool = False
    room_scope: RoomScope = "unspecified"
    filed_on: date | None = None

    def _cap(self, flat, pct):
        opts = [x for x in (flat, pct and self.sum_insured * pct / 100) if x]
        return min(opts) if opts else None

    @property
    def room_cap_rupees(self):
        return self._cap(self.room_cap, self.room_cap_pct)

    @property
    def icu_cap_rupees(self):
        return self._cap(self.icu_cap, self.icu_cap_pct)


class Claim(BaseModel):
    policy: Policy
    lines: list[BillLine] = Field(min_length=1, max_length=400)
    paid: float = Field(ge=0)
    # Date the policy in force at admission started or was last renewed.
    policy_start: date | None = None
    admitted_on: date | None = None
    # None means the user does not know; it then stays uncertain in the inference.
    differential_billing: bool | None = None

    @property
    def billed(self):
        return sum(x.amount for x in self.lines)

    @model_validator(mode="after")
    def _paid_ok(self):
        if self.billed <= 0:
            raise ValueError("the bill total must be above zero")
        if self.paid > self.billed * 1.001 + 1:
            raise ValueError("the amount paid is higher than the bill total")
        return self
