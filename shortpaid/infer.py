"""Infer the hidden rule behind an insurer's payment.

Unknowns: the rule r the insurer used, the true category of every bill line z, and
(optionally) whether the hospital bills differently by room category. We observe one
number, the amount paid. By Bayes,

    P(r, z | paid)  is proportional to  P(paid | r, z) * P(r) * P(z)

P(z) comes from the calibrated line classifier. P(paid | r, z) is tight around the exact
recalculation. An "unexplained" hypothesis with a flat density competes with every rule,
so a payment that nothing reproduces is reported as unexplained instead of forced to fit.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from . import rulebook
from .domain import CATS, IDX, Claim, Policy
from .engine import Rule, calculate, coefficients, payable, rule_for, settle, totals

COPAYS = (5, 10, 15, 20, 25, 30)


@dataclass
class Config:
    beam: int = 512
    samples: int = 384             # random assignments standing in for everything the beam leaves out
    guided: bool = True            # also try category changes that would explain the payment exactly
    min_prob: float = 0.004
    guided_min: float = 0.04       # only for real alternatives; long shots can "explain" any number by chance
    p_unexplained: float = 0.10
    p_line_dropped: float = 0.12
    drop_beam: int = 24
    p_diff_billing: float = 0.93
    material: float = 100.0        # rupees; smaller gaps are treated as rounding


def _density(err):
    """Rounding noise, plus a small wider component for per-line rounding and tiny adjustments."""
    def n(x, s):
        return np.exp(-0.5 * (x / s) ** 2) / (s * 2.5066282746)
    return 0.93 * n(err, 1.5) + 0.07 * n(err, 15.0)


def _options(line, cfg):
    if line.probs is None:
        raise ValueError(f"line {line.description!r} has no category probabilities")
    opts = [(IDX[c], p) for c, p in line.probs.items() if p >= cfg.min_prob]
    opts = opts or [(IDX[max(line.probs, key=line.probs.get)], 1.0)]
    z = sum(p for _, p in opts)
    return np.array([c for c, _ in opts]), np.array([p / z for _, p in opts])


def beam_assignments(options, beam):
    """The most probable joint category assignments: (K, N) ints and their log probabilities."""
    seqs, logp = np.zeros((1, 0), int), np.zeros(1)
    for cats, p in options:
        cand = (logp[:, None] + np.log(p)[None]).ravel()
        keep = np.argsort(-cand, kind="stable")[:beam]
        seqs = np.column_stack([seqs[keep // len(cats)], cats[keep % len(cats)]])
        logp = cand[keep]
    return seqs, logp


def guided_assignments(claim, options, z0, rules, amounts, qtys, cfg, limit=400):
    """Up to three category changes that close the gap between a rule's prediction and the payment.

    The beam only holds likely readings of the bill. When many lines are uncertain the true reading may be too
    unlikely to make the beam, even though it matches the payment to the rupee. Changes to room, ICU and nursing
    lines are left to the beam because they also move the ratio.
    """
    fixed = {IDX[c] for c in ("room", "icu", "nursing")}
    moves = [(n, c, np.log(p / q[cats == z0[n]][0])) for n, (cats, q) in enumerate(options) if z0[n] not in fixed
             for c, p in zip(cats, q) if c != z0[n] and c not in fixed and p > cfg.guided_min]
    if not moves:
        return np.zeros((0, len(z0)), int)
    moves = sorted(moves, key=lambda m: -m[2])[:80]
    line, cat = np.array([m[0] for m in moves]), np.array([m[1] for m in moves])
    lp = np.array([m[2] for m in moves])
    sums, days = totals(amounts, qtys, z0[None])
    ii, jj = np.triu_indices(len(moves), 1)
    ok = line[ii] != line[jj]
    ii, jj = ii[ok], jj[ok]
    found = {}
    for r in rules:
        co = coefficients(r, sums, days)[0]
        d = amounts[line] * (co[cat] - co[z0[line]]) * (1 - r.copay / 100)
        need = claim.paid - float(payable(r, sums, days)[0])
        hits = [((k,), lp[k]) for k in np.flatnonzero(abs(d - need) <= 2)]
        pair = d[ii] + d[jj]
        hits += [((ii[k], jj[k]), lp[ii[k]] + lp[jj[k]]) for k in np.flatnonzero(abs(pair - need) <= 2)]
        for t in range(min(20, len(moves))):
            for k in np.flatnonzero(abs(pair + d[t] - need) <= 2):
                if ii[k] > t and line[t] not in (line[ii[k]], line[jj[k]]):
                    hits.append(((t, ii[k], jj[k]), lp[t] + lp[ii[k]] + lp[jj[k]]))
        for ks, score in sorted(hits, key=lambda h: -h[1])[:12]:
            z = z0.copy()
            for k in ks:
                z[line[k]] = cat[k]
            found[z.tobytes()] = (score, z)
    best = sorted(found.values(), key=lambda f: -f[0])[:limit]
    return np.array([z for _, z in best]) if best else np.zeros((0, len(z0)), int)


def assignments(claim, cfg, rules, amounts, qtys):
    """Weighted readings of the bill. Listed readings carry their exact probability; random ones share the remainder."""
    options = [_options(x, cfg) for x in claim.lines]
    Z, logp = beam_assignments(options, cfg.beam)
    if cfg.guided and len(Z) >= cfg.beam:
        extra = guided_assignments(claim, options, Z[0], rules, amounts, qtys, cfg)
        seen = {z.tobytes() for z in Z}
        extra = np.array([z for z in extra if z.tobytes() not in seen]).reshape(-1, Z.shape[1]).astype(int)
        lp = [sum(np.log(q[cats == z[n]][0]) for n, (cats, q) in enumerate(options)) for z in extra]
        Z, logp = np.vstack([Z, extra]), np.concatenate([logp, lp])
    p = np.exp(logp)
    covered = float(min(1.0, p.sum()))
    if covered < .995 and cfg.samples:
        rng, seen = np.random.default_rng(0), {z.tobytes() for z in Z}
        S = np.column_stack([rng.choice(cats, cfg.samples, p=q) for cats, q in options])
        S = np.array([z for z in S if z.tobytes() not in seen]).reshape(-1, Z.shape[1]).astype(int)
        if len(S):
            Z, p = np.vstack([Z, S]), np.concatenate([p, np.full(len(S), (1 - covered) / len(S))])
    return Z, p / p.sum(), covered


def hypotheses(policy: Policy):
    """Candidate rules with prior weights. Priors favour what the policy says, but allow mistakes."""
    cap, si = policy.room_cap_rupees, policy.sum_insured
    if cap:
        rooms = [("none", None, .06), ("room_only", cap, .14), ("associated", cap, .40),
                 ("all", cap, .24), ("everything", cap, .08)]
        alts = [x for x in (si * .01, si * .02, si * .015) if abs(x - cap) > 1]
    else:
        rooms = [("none", None, .94)]
        alts = [si * .01, si * .02]
    left = 1 - sum(r[2] for r in rooms)
    rooms += [(s, c, left / (3 * len(alts))) for c in alts for s in ("room_only", "associated", "all")]

    def flag(says):
        return [(says, .85), (not says, .15)]
    cop = {0.0: .12}
    cop.update({float(c): .10 / len(COPAYS) for c in COPAYS})
    cop[float(policy.copay_pct)] = cop.get(float(policy.copay_pct), 0) + .78
    ded = [(0.0, 1.0)] if not policy.deductible else [(policy.deductible, .9), (0.0, .1)]
    sub = [(None, 1.0)] if not policy.sublimit else [(policy.sublimit, .9), (None, .1)]
    icu = [(None, 1.0)] if not policy.icu_cap_rupees else [(policy.icu_cap_rupees, .9), (None, .1)]

    out = []
    for (room, c, p1), (nm, p2), (co, p3), (cp, p4), (dd, p5), (sl, p6), (ic, p7) in itertools.product(
            rooms, flag(policy.excludes_non_medical), flag(policy.excludes_consumables), cop.items(), ded, sub, icu):
        p = p1 * p2 * p3 * p4 * p5 * p6 * p7
        if room == "none" or c != cap:
            out.append((Rule(room, c, ic, nm, co, cp, dd, sl, si), p))
        else:
            says = policy.cap_includes_nursing
            out += [(Rule(room, c, ic, nm, co, cp, dd, sl, si, n), p * (.92 if n == says else .08)) for n in (False, True)]
    z = sum(p for _, p in out)
    return [(r, p / z) for r, p in out]


def describe(rule: Rule, policy: Policy | None = None) -> str:
    parts = []
    where = {"room_only": "to the room charge only", "associated": "to room, nursing, doctor and theatre charges",
             "all": "to the whole bill except ICU, including medicines and tests",
             "everything": "to the whole bill, including ICU"}
    if rule.room != "none":
        s = f"Room cap of ₹{rule.cap:,.0f} a day applied {where[rule.room]}"
        if policy and policy.room_cap_rupees and abs(rule.cap - policy.room_cap_rupees) > 1:
            s += f" (your policy says ₹{policy.room_cap_rupees:,.0f})"
        elif policy and not policy.room_cap_rupees:
            s += " (your policy has no room cap)"
        if rule.nursing_in_cap:
            s += ", counting nursing as part of room rent"
        parts.append(s)
    if rule.icu_cap:
        parts.append(f"ICU cap of ₹{rule.icu_cap:,.0f} a day")
    if rule.no_non_medical:
        parts.append("non-medical items removed")
    if rule.no_consumables:
        parts.append("consumables removed")
    if rule.sublimit:
        parts.append(f"treatment limit of ₹{rule.sublimit:,.0f}")
    if rule.deductible:
        parts.append(f"deductible of ₹{rule.deductible:,.0f}")
    if rule.copay:
        parts.append(f"{rule.copay:g}% co-pay")
    text = "; ".join(parts) or "No deduction rule: the full bill"
    return text[0].upper() + text[1:]


def _quantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(cw, q * cw[-1]), len(x) - 1)])


def _merge(rules, prior, pred):
    """Rules that always predict the same payment cannot be told apart. Pool them under the simplest."""
    groups = defaultdict(list)
    for i, key in enumerate(map(bytes, np.round(pred).astype(np.int64))):
        groups[key].append(i)
    reps, pw, members = [], [], []
    for g in groups.values():
        g.sort(key=lambda i: (rules[i].complexity, -prior[i]))
        reps.append(g[0])
        pw.append(sum(prior[i] for i in g))
        members.append(g)
    return np.array(reps), np.array(pw), members


def infer(claim: Claim, cfg: Config | None = None, today_scope: str | None = None) -> dict:
    cfg = cfg or Config()
    pol = claim.policy
    basis = rulebook.room_scope(pol, claim.policy_start)
    scope = today_scope or basis.scope
    amounts = np.array([x.amount for x in claim.lines], float)
    qtys = np.array([x.qty for x in claim.lines], float)
    hyps = hypotheses(pol)
    rules, prior = [h[0] for h in hyps], np.array([h[1] for h in hyps])
    likely = [rules[i] for i in np.argsort(-prior)[:60]]
    Z, pz, covered = assignments(claim, cfg, likely, amounts, qtys)
    sums, days = totals(amounts, qtys, Z)
    K, N = Z.shape

    pred = np.stack([payable(r, sums, days) for r in rules])          # H, K
    reps, pr, members = _merge(rules, prior, pred)
    pred = pred[reps]
    rules_m = [rules[i] for i in reps]

    p_rule = 1 - cfg.p_unexplained - cfg.p_line_dropped
    joint = p_rule * pr[:, None] * pz[None] * _density(pred - claim.paid)      # G, K

    # One line silently disallowed on top of an otherwise ordinary rule.
    kk = np.arange(min(cfg.drop_beam, K))
    drops = {}
    top = np.argsort(-pr)[:160]
    drop_mass = np.zeros(K)
    for g in top:
        r = rules_m[g]
        co = coefficients(r, sums[kk], days[kk])
        allowed = co[kk[:, None], Z[kk]] * amounts                              # k, N
        net = settle(r, allowed.sum(1, keepdims=True) - allowed)
        like = _density(net - claim.paid) * (np.abs(net - pred[g, kk][:, None]) > 1.0)
        w = cfg.p_line_dropped * pr[g] * pz[kk, None] / N * like
        if w.max() > 1e-14:
            for n in np.flatnonzero(w.sum(0) > 1e-14):
                drops[(g, n)] = float(w[:, n].sum())
            drop_mass[kk] += w.sum(1)

    flat = cfg.p_unexplained / max(claim.billed, 1)
    evidence = joint.sum() + drop_mass.sum() + flat
    joint /= evidence
    p_unexpl = float(flat / evidence)
    pk = joint.sum(0) + drop_mass / evidence + p_unexpl * pz                    # P(z | paid)

    # What should have been paid. The rule is known here; only categories and billing type are not.
    fair = rule_for(pol, scope)
    ent_diff = payable(fair, sums, days)
    nodiff = fair.with_(room="room_only") if fair.room != "none" else fair
    ent_same = payable(nodiff, sums, days)
    pd = {None: cfg.p_diff_billing, True: 1.0, False: 0.0}[claim.differential_billing]
    if fair.room in ("none", "room_only"):
        pd = 1.0
    ent = np.concatenate([ent_diff, ent_same])
    w = np.concatenate([pk * pd, pk * (1 - pd)])
    w /= w.sum()
    gap = ent - claim.paid
    mean = float((w * gap).sum())
    p_under = float(w[gap > cfg.material].sum())
    p_ok = float(w[np.abs(gap) <= cfg.material].sum())

    ranked = [("rule", g, float(v)) for g, v in enumerate(joint.sum(1)) if v > .005]
    ranked += [("drop", k, v / evidence) for k, v in drops.items() if v / evidence > .005]
    ranked.sort(key=lambda t: -t[2])
    kbest = int(np.argmax(pk))
    expl = []
    for kind, key, p in ranked[:6]:
        g, line = (key, None) if kind == "rule" else key
        r = rules_m[g]
        text = describe(r, pol)
        if line is not None:
            text += f"; and “{claim.lines[line].description}” not paid at all"
        expl.append({"probability": round(p, 4), "text": text, "rule": _rule_dict(r),
                     "dropped_line": None if line is None else int(line),
                     "predicted_paid": round(float(_pred_one(claim, r, Z[kbest], line)), 2),
                     "same_result_as": [describe(rules[i], pol) for i in members[g][1:4]]
                     if len(members[g]) > 1 and line is None else []})

    expl = _pool(expl)
    warnings = []
    for x, k in zip(claim.lines, Z[kbest]):
        cap = {IDX["room"]: pol.room_cap_rupees, IDX["icu"]: pol.icu_cap_rupees}.get(int(k))
        if cap and x.qty == 1 and x.amount > 2 * cap:
            warnings.append(f"“{x.description}” is counted as 1 day at ₹{x.amount:,.0f}. If it covers a longer stay, enter the number of days, because the daily limit depends on it.")
    verdict = _verdict(p_under, p_ok, p_unexpl, expl)
    diff_known = pd in (0.0, 1.0)
    fair_used = fair if pd >= .5 else nodiff
    fair_calc = calculate(claim, fair_used, Z[kbest])
    if expl:
        top_rule = rules_m[ranked[0][1] if ranked[0][0] == "rule" else ranked[0][1][0]]
        ins = calculate(claim, top_rule, Z[kbest])
        d = expl[0]["dropped_line"]
        if d is not None:
            ins["lines"][d]["allowed"] = 0.0
            ins["gross"] = round(sum(x["allowed"] for x in ins["lines"]), 2)
            ins["payable"] = expl[0]["predicted_paid"]
    else:
        ins = None

    return {
        "billed": round(claim.billed, 2), "paid": round(claim.paid, 2),
        "entitled": {"mean": round(float((w * ent).sum()), 2), "low": round(_quantile(ent, w, .1), 2),
                     "high": round(_quantile(ent, w, .9), 2), "likely": fair_calc["payable"]},
        "disputable": {"mean": round(max(mean, 0), 2), "low": round(max(_quantile(gap, w, .1), 0), 2),
                       "high": round(max(_quantile(gap, w, .9), 0), 2),
                       "likely": round(max(fair_calc["payable"] - claim.paid, 0), 2)},
        "gap_mean": round(mean, 2), "p_underpaid": round(p_under, 4), "p_correct": round(p_ok, 4),
        "p_unexplained": round(p_unexpl, 4), "verdict": verdict, "warnings": warnings, "explanations": expl,
        "questions": questions(claim, Z, pk, ent_diff, ent_same, pd, diff_known, cfg),
        "fair_rule": describe(fair_used, pol), "basis": basis.__dict__,
        "fair_calculation": fair_calc, "insurer_calculation": ins,
        "category_mass_covered": round(covered, 4),
        "line_posteriors": _line_posteriors(Z, pk),
    }


def _pool(expl):
    """On this bill, rules that pay the same amount are one explanation. Show the simplest and list the rest."""
    out = []
    for e in expl:
        twin = next((o for o in out if o["dropped_line"] == e["dropped_line"] and abs(o["predicted_paid"] - e["predicted_paid"]) < .5), None)
        if twin:
            twin["probability"] = round(twin["probability"] + e["probability"], 4)
            twin["same_result_as"] = list(dict.fromkeys(twin["same_result_as"] + [e["text"]]))[:4]
        else:
            out.append(e)
    return sorted(out, key=lambda e: -e["probability"])


def _pred_one(claim, rule, z, drop):
    amounts = np.array([x.amount for x in claim.lines], float)
    sums, days = totals(amounts, np.array([x.qty for x in claim.lines], float), z[None])
    allowed = coefficients(rule, sums, days)[0][z] * amounts
    if drop is not None:
        allowed[drop] = 0
    return settle(rule, allowed.sum())


def _rule_dict(r: Rule):
    d = dict(r.__dict__)
    if not np.isfinite(d["sum_insured"]):
        d["sum_insured"] = None
    return d


def _verdict(p_under, p_ok, p_unexpl, expl):
    if p_under >= .8:
        return "underpaid_unexplained" if p_unexpl > .5 or not expl else "underpaid"
    if p_ok >= .8:
        return "insurer_correct"
    if p_under + p_ok < .2:
        return "overpaid"
    return "cannot_tell"


def _line_posteriors(Z, pk):
    out = []
    for n in range(Z.shape[1]):
        m = np.bincount(Z[:, n], weights=pk, minlength=len(CATS))
        m = m / m.sum()
        out.append({CATS[c].value: round(float(m[c]), 4) for c in np.argsort(-m) if m[c] > .005})
    return out


def _var(x, w):
    s = w.sum()
    if s <= 0:
        return 0.0
    m = (w * x).sum() / s
    return float((w * (x - m) ** 2).sum() / s)


def questions(claim, Z, pk, ent_diff, ent_same, pd, diff_known, cfg, limit=3):
    """Rank questions by how much the answer is expected to shrink the spread of the rupee result."""
    ent = np.concatenate([ent_diff, ent_same])
    w = np.concatenate([pk * pd, pk * (1 - pd)])
    w = w / w.sum()
    base = _var(ent, w)
    if base < 25 ** 2:
        return []
    out = []
    for n in range(Z.shape[1]):
        zz = np.concatenate([Z[:, n], Z[:, n]])
        cats = [c for c in np.unique(zz) if w[zz == c].sum() > .01]
        if len(cats) < 2:
            continue
        left = sum(w[zz == c].sum() * _var(ent[zz == c], w[zz == c]) for c in cats)
        out.append({"kind": "category", "line": n, "text": claim.lines[n].description,
                    "amount": claim.lines[n].amount,
                    "options": [CATS[c].value for c in sorted(cats, key=lambda c: -w[zz == c].sum())[:4]],
                    "spread_before": round(base ** .5), "spread_after": round(max(left, 0) ** .5)})
    if not diff_known:
        left = pd * _var(ent_diff, pk) + (1 - pd) * _var(ent_same, pk)
        out.append({"kind": "differential_billing", "line": None,
                    "text": "Does this hospital charge more for doctors and surgery in costlier rooms?",
                    "amount": None, "options": ["yes", "no"],
                    "spread_before": round(base ** .5), "spread_after": round(max(left, 0) ** .5)})
    out = [q for q in out if q["spread_before"] - q["spread_after"] >= max(10, .05 * q["spread_before"])]
    return sorted(out, key=lambda q: q["spread_after"])[:limit]
