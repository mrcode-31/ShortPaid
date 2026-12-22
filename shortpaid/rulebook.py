"""Which protections applied on which date, and how sure we are.

Every entry carries its source and a confidence note. Nothing here is legal advice.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .domain import Policy

NEW_PRODUCTS = date(2020, 10, 1)
EXISTING_PRODUCTS = date(2021, 4, 1)
MASTER_CIRCULAR = date(2024, 5, 29)


@dataclass(frozen=True)
class Basis:
    scope: str              # room_only | associated | all
    basis: str              # wording | regulation | assumed
    note: str
    source_id: str | None = None


def protection_in_force(policy_start: date | None, filed_on: date | None) -> bool | None:
    """Was the 2020 circular's protected list binding on this policy? None = cannot tell."""
    if policy_start is None:
        return None
    if policy_start >= MASTER_CIRCULAR:
        return False
    if policy_start >= EXISTING_PRODUCTS:
        return True
    if policy_start < NEW_PRODUCTS:
        return False
    return None if filed_on is None else filed_on >= NEW_PRODUCTS


def room_scope(policy: Policy, policy_start: date | None) -> Basis:
    """How far a room-rent cut may lawfully reach for this policy."""
    force = protection_in_force(policy_start, policy.filed_on)
    if policy.room_scope in ("room_only", "associated"):
        return Basis(policy.room_scope, "wording", "The policy wording itself sets how far the cut can reach.")
    if force:
        return Basis(
            "associated", "regulation",
            "The June 2020 IRDAI circular was in force: medicines, consumables, implants, devices, "
            "diagnostics and ICU charges could not be cut in proportion.", "irdai-2020-proportionate")
    if policy.room_scope == "all":
        why = ("The 2020 protection had been superseded by the May 2024 master circular"
               if policy_start and policy_start >= MASTER_CIRCULAR
               else "We could not confirm that the 2020 protection applied on this date")
        return Basis("all", "wording", f"{why}, and this wording cuts every head.", "irdai-2024-master")
    return Basis(
        "associated", "assumed",
        "The wording was not entered. We assumed the usual definition, which leaves out medicines, "
        "consumables, implants and diagnostics. Check the 'associate medical expenses' clause.",
        "irdai-2024-master")
