"""End-to-end benchmark and ablations on synthetic claims with known errors. Hospitals and claims are held out from training."""
import argparse, csv, json, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from shortpaid import synth  # noqa: E402
from shortpaid.classify import LineClassifier, keyword_probs  # noqa: E402
from shortpaid.domain import CATS, BillLine  # noqa: E402
from shortpaid.engine import calculate, rule_for  # noqa: E402
from shortpaid.infer import Config, infer  # noqa: E402
HARD = {}
for r in csv.DictReader(open(ROOT / "data/final_test_lines.csv")):
    HARD.setdefault(r["category"], []).append(r["text"])
NAMES = ["full system", "full system, unfamiliar item names", "without guided search", "without guided search, unfamiliar item names", "true categories given", "without calibration", "without calibration, unfamiliar item names", "hard labels (no uncertainty)", "keyword categories", "without 'unexplained' option", "always assume cut-everything"]


def mean(x, nd=None):
    return round(float(np.mean(x)), nd) if nd else round(float(np.mean(x)))


def median(x):
    return round(float(np.median(x)))


def lines_with(claim, probs):
    return claim.model_copy(update={"lines": [BillLine(description=x.description, amount=x.amount, qty=x.qty, probs={c: float(v) for c, v in zip(CATS, p) if v >= .001}) for x, p in zip(claim.lines, probs)]})


def run(args):
    seeds, name = args; clf, out = LineClassifier(), []
    for s in seeds:
        d = synth.make_claim(s, 400 + s % 25); c = d["claim"]; t = [x.description for x in c.lines]; cfg = Config()
        if name == "true categories given":
            pass
        elif name == "without calibration":
            c = lines_with(c, clf.probs(t, calibrated=False))
        elif name.endswith("unfamiliar item names"):   # wording from the hand-written final test, which the classifier gets 85% right
            g = np.random.default_rng(s); t = [str(g.choice(HARD[k])) for k in d["cats"]]
            c = c.model_copy(update={"lines": [x.model_copy(update={"description": w}) for x, w in zip(c.lines, t)]}); c = lines_with(c, clf.probs(t, calibrated=not name.startswith("without calibration")))
        elif name == "hard labels (no uncertainty)":
            c = lines_with(c, np.eye(len(CATS))[clf.probs(t).argmax(1)])
        elif name == "keyword categories":
            c = lines_with(c, keyword_probs(t))
        else:
            c = lines_with(c, clf.probs(t))
        if name.startswith("without guided search"):
            cfg = Config(guided=False, samples=0)
        if name == "without 'unexplained' option":
            cfg = Config(p_unexplained=1e-12)
        if name == "always assume cut-everything":
            # What a simple tool does: compare with the policy calculation and blame the usual suspect.
            due = calculate(c, rule_for(c.policy, "associated"))["payable"]; gap = max(due - c.paid, 0)
            r = {"disputable": {"mean": gap, "low": gap, "high": gap}, "verdict": "underpaid" if gap > 100 else "insurer_correct", "explanations": [{"rule": {"room": "all"}, "dropped_line": None}], "p_unexplained": 0}
        else:
            r = infer(c, cfg)
        top = r["explanations"][0] if r["explanations"] else None
        if d["error"] == "unexplained":
            named = r["p_unexplained"] > .5
        elif top is None or r["p_unexplained"] > .5:
            named = False
        elif d["error"] == "line_dropped":
            named = top["dropped_line"] == d["dropped"]
        elif name == "always assume cut-everything":
            named = d["error"] == "cut_everything"
        else:   # right when the named rule pays exactly what the insurer's true rule pays on this bill
            from shortpaid.engine import Rule
            q = dict(top["rule"]); q["sum_insured"] = q["sum_insured"] or float("inf")
            truth = d["claim"]; named = top["dropped_line"] is None and abs(calculate(truth, Rule(**q))["payable"] - truth.paid) <= 1.5
        out.append({"error": d["error"], "abs": abs(r["disputable"]["mean"] - d["wrong"]), "in": r["disputable"]["low"] - 100 <= d["wrong"] <= r["disputable"]["high"] + 100,
                    "flag": r["verdict"].startswith("underpaid"), "unsure": r["verdict"] == "cannot_tell", "named": named})
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("-n", type=int, default=240); a.add_argument("--workers", type=int, default=4); a.add_argument("--only", help="version names separated by |"); a.add_argument("--seed", type=int, default=50000); a = a.parse_args()
    res = {"claims": a.n, "versions": {}}
    with ProcessPoolExecutor(a.workers) as ex:
        for name in a.only.split("|") if a.only else NAMES:
            t0 = time.time(); seeds = np.array_split(np.arange(a.seed, a.seed + a.n), a.workers * 2)
            o = [x for p in ex.map(run, [(list(map(int, s)), name) for s in seeds]) for x in p]
            bad, ok = [x for x in o if x["error"]], [x for x in o if not x["error"]]
            r = {"mean_rupee_error": mean([x["abs"] for x in o]), "median_rupee_error": median([x["abs"] for x in o]), "wrong_cuts_caught": mean([x["flag"] for x in bad], 3), "false_flags": mean([x["flag"] for x in ok], 3),
                 "says_cannot_tell": mean([x["unsure"] for x in o], 3), "range_contains_truth": mean([x["in"] for x in o], 3), "right_reason": mean([x["named"] for x in bad], 3)}
            if name == "full system":
                r["right_reason_by_error"] = {e: [mean([x["named"] for x in bad if x["error"] == e], 2), sum(x["error"] == e for x in bad)] for e in synth.ERRORS}
            res["versions"][name] = r; print(name, r, f"{time.time() - t0:.0f}s", flush=True)
    if not a.only:
        res["wrong_cuts"], res["correct_claims"] = len(bad), len(ok)
        (ROOT / "results/claims.json").write_text(json.dumps(res, indent=1))
