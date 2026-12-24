"""Collect results/parts into results/clauses.json and refresh the results tables in README.md."""
import json, pathlib, re
ROOT = pathlib.Path(__file__).resolve().parent.parent
R = ROOT / "results"
load = lambda n: json.loads((R / n).read_text())  # noqa: E731
pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


parts = [load(f"parts/{n}.json") for n in ("patterns", "base", "lora", "local", "local_patterns", "claude", "claude_patterns") if (R / f"parts/{n}.json").exists()]
tests = {k: max(p["tests"][k] for p in parts) for k in parts[0]["tests"]}
label = lambda p: p["name"] + ("" if p["tests"] == tests else f" (first {p['tests']['New phrasing']} only)")  # noqa: E731
clauses = {"tests": tests, "models": {label(p): p["row"] for p in parts}}
(R / "clauses.json").write_text(json.dumps(clauses, indent=1))

c, f, g = load("claims.json"), load("classifier.json"), load("rag.json")
lm, us = load("parts/llm_baseline.json"), load("parts/llm_baseline_ours.json")
w = load("policies.json")
rp = load("real_policies.json")
a = load("aspects.json")
cr = load("clause_reader.json"); lo, ka = cr["insurers_left_out"], cr["kept_aside_wordings"]
md = f"""**Whole claims, from upload to answer.** Four sets of 24 invented claims with invented policies and hand-written bills in 22 designs, some scanned or photographed. Almost none of the item names are in the training lists (25 of 315 in the fourth set are).
A claim is right when the verdict is right and any amount is within 2% or ₹100. "Upload only" accepts whatever the app read, without the check it asks for.

{table(["Set", "Upload only", "Bill lines and policy rules corrected", "Line types corrected too", "Bills read perfectly"], [[k, *(f"{v[x]} of {v['claims']}" for x in ("upload_only", "lines_and_rules_corrected", "types_corrected_too", "bills_read_perfectly"))] for k, v in load("unseen.json").items()])}

Only a first run is a fair score, because each set was then used to find bugs. The scores after the fixes show the bugs are gone, not how the app will do on the next policy.
The fourth set was made to be hard: every clause and bill design is new. Its first run read 62 of 72 policy rules (the version before the clause reader read 55) but misread half of the bills, mostly by taking a running balance or a rate for the charge.
The app now finds the charge column by arithmetic: quantity times rate, less any discount or plus any tax. On 600 more invented tables with columns in many orders it read all but one without a mistake.
Unfamiliar layouts and wording are still the weak point. Check the bill lines and the policy rules the page shows before relying on a result.

**Finding wrong deductions.** {c['claims']} generated claims, {c['wrong_cuts']} with a planted error and {c['correct_claims']} settled correctly.
"Unfamiliar item names" uses wording the classifier never saw, and is the better guide to real use.

{table(["Version", "Average rupee error", "Wrong cuts caught", "False flags", "Right reason", "Range holds the truth"],
       [[k, f"₹{v['mean_rupee_error']:,}", pct(v['wrong_cuts_caught']), pct(v['false_flags']), pct(v['right_reason']), pct(v['range_contains_truth'])] for k, v in c['versions'].items()])}

With this line sorter, calibration and guided search change little: they cost a few rupees with familiar names and save some with unfamiliar ones.
With perfect line sorting the rule is almost always found.

**Compared with asking a language model.** The same {lm['claims']} claims, given to {lm['model']} in one prompt. It is a small model that runs on a laptop.
A frontier model would probably do much better and has not been tested.

{table(["Method", "Average rupee error", "Wrong cuts caught", "False flags"], [[k, f"₹{v['mean_rupee_error']:,}", pct(v['wrong_cuts_caught']), pct(v['false_flags'])] for k, v in (("Language model alone", lm), ("ShortPaid, before the line sorter was retrained", us))])}

**Sorting bill lines.** {f['final_test_lines']} hand-written lines, separate from the training generator.

{table(["Model", "Accuracy", "Macro F1", "Calibration error"], [[k, pct(v['final_test']['accuracy']), f"{v['final_test']['macro_f1']:.2f}", f"{100 * v['final_test']['ece']:.1f}%"] for k, v in f['models'].items()])}

**Reading bills.** Rendered bills, some in layouts held out from training.

{table(["Bills", "Method", "Lines found", "Lines correct"], [[k, m, f"{x['line_recall']:.1%}", f"{x['line_precision']:.1%}"] for k, v in load('reading.json').items() if 'layouts' in k for m, x in v.items()])}

LayoutLMv3 is 125 million parameters against 24 million here, and trained for the same 25 minutes. It is better on clean PDFs.
It was not run on the bills with category totals.
The app keeps the small model because LayoutLMv3's licence does not allow commercial use and it needs PyTorch to run. On scans both are held back by the text recognition step.

Bills with category totals print a group's total above its own items, then payments, notes and page numbers. These tests were added after a real bill of that shape was misread. The earlier version got none of the 60 right to the last line, and this one gets {round(60 * load('reading.json')['digital, category totals, unseen layouts']['layout model']['bills_perfect'])}. Retraining the model on 600 such bills gave no gain, so the fix is in the steps after it.
The model reads the rows, then arithmetic decides which rows repeat others: a row is dropped only if it equals the items beside it, and either the bill then adds up to its printed total or the items are visibly indented under it.

**Policy clauses.** Share of clauses where every field was exactly right.

{table(["Method", *(f"{k} ({n})" for k, n in tests.items())], [[k, *(pct(v[t]) for t in tests)] for k, v in clauses['models'].items()])}

The hard clauses are typical policy sentences with traps. A bug found on them was fixed, so the 3B rows on that column are a little optimistic.
The app uses the last method when a language model is on, shows the quote behind each field, and asks you to confirm it.

**Whole policies.** {w['policies']} published wordings from irdai.gov.in, compared with the rules a person finds in them (`scripts/eval_policies.py`). A limit that depends on the plan, age, city or an option counts as wrong if it is filled in.

{table(["Policies", "Rules found", "Wrong rules filled in"], [["8 wordings, first time read", f"{w['first_look']['rules_found']} of {w['first_look']['rules']}", w['first_look']['wrong_rules']], ["The same 8, read by the earlier version", f"{w['first_look']['before']['rules_found']} of {w['first_look']['rules']}", w['first_look']['before']['wrong_rules']], [f"All {w['policies']}, after fixing what they showed", f"{w['rules_found']} of {w['rules']}", w['wrong_rules']]])}

The first row is the fair estimate for a policy it has not seen. The earlier version also failed with an error on two of the eight.

**Policies kept aside.** {ka['policies']} more published wordings were never used for training or fixing before this score. Most leave their limits to a schedule, so filling in nothing is usually the right answer.

{table(["Version", "Rules found", "Wrong rules filled in", "Wordings with no mistake"], [[n, f"{ka[k]['rules_found']} of {ka['rules']}", ka[k]['wrong_rules'], f"{ka[k]['fully_right']} of {ka['policies']}"] for n, k in (("Patterns only", "before"), ("With the trained clause reader, first look", "first_look"), ("After fixing what it showed", "after_fixes"))])}

The first look is the fair score, and the gain there is small.
**Published wordings picked at random.** Two more groups from irdai.gov.in, none of them read by the app before. The right answers were written down before each run. About half have no rule that holds for every buyer, so filling in nothing is right there. The first group was used to fix the reader. The second was read only after the fixes were finished.

{table(["Group", "Version", "Rules found", "Wrong rules filled in", "Wordings with no mistake"], [[g, v, f"{r['rules_found']} of {n['rules']}", r['wrong_rules'], f"{r['fully_right']} of {n['policies']}"] for g, v, r, n in (("First 100", "Before the fixes", rp['first'], rp['first']), ("Next 97", "Before the fixes", rp['second']['before'], rp['second']), ("Next 97", "After the fixes", rp['second']['after'], rp['second']))])}

The clause reader learned from {cr['hand_labelled_numbers']} numbers and {cr['hand_labelled_room_rules']} room rules labelled by hand in 119 other published policies, plus invented wording.
On insurers left out of its training it gave the right meaning to {pct(lo['meaning_right'])} of the {lo['hardest_numbers']} hardest numbers, and knew whether a rule holds only for some people in {pct(lo['holds_for_some_right'])} of {lo['holds_for_some_only']}.

**Facts for comparing policies.** {a['facts']} facts (waiting periods, benefits, bonus, deadlines) in {a['policies']} published wordings, written down by hand before the reader was run on them (`scripts/eval_aspects.py`).

{table(["Run", "Right", "Missed", "Wrong"], [["First time read", *(f"{a['first_look'][x]} of {a['facts']}" for x in ("right", "missed", "wrong"))], ["After fixing what it showed", *(f"{a[x]} of {a['facts']}" for x in ("right", "missed", "wrong"))]])}

The first row is the fair estimate. Most of the wrong ones are benefits that depend on the plan, so every answer opens to its clause and page.

**Finding the right rule.** {g['fresh']['questions']} fresh questions, written before the search was tried on them, and {g['tuned']['questions']} that were used for tuning.

{table(["Search", "Right first, fresh", "Right first, tuned", "Out-of-date or wrong-insurer result in top 3, tuned"], [[k, pct(v['top1']), pct(g['tuned']['retrieval'][k]['top1']), pct(g['tuned']['retrieval'][k]['out_of_date_or_wrong_insurer_in_top3'])] for k, v in g['fresh']['retrieval'].items()])}

For questions the library cannot answer, the app should refuse.

{table(["Version", f"Refused, fresh ({g['fresh']['unanswerable']})", f"Refused, tuned ({g['tuned']['unanswerable']})"], [[k, pct(v['refused_when_unanswerable']), pct(g['tuned']['answers'][k]['refused_when_unanswerable'])] for k, v in g['fresh']['answers'].items()])}

These sets are small, so one question moves a fresh score by {100 / g['fresh']['questions']:.0f} points.
"""
p = ROOT / "README.md"
s = p.read_text()
s = re.sub(r"## Results\n.*?(?=\n## Limits)", lambda _: "## Results\n\n" + md, s, flags=re.S)
p.write_text(s)
print(md)
