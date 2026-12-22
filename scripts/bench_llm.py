"""Baseline: one prompt to a language model with the whole claim. Uses the configured model (a local 3B model unless a key is set)."""
import json, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from shortpaid import llm, synth  # noqa: E402
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
M = llm.default(); S = {"type": "object", "additionalProperties": False, "required": ["amount_payable", "wrongly_deducted", "reason"], "properties": {"amount_payable": {"type": "number"}, "wrongly_deducted": {"type": "number"}, "reason": {"type": "string"}}}
SYS = "You audit Indian health insurance claims. Work out what the policy should pay for this bill, compare it with what the insurer paid, and give the rupees wrongly deducted (0 if the insurer is right) and the likely reason in one sentence."
err, flag, false, t0 = [], [], [], time.time()
for s in range(50000, 50000 + n):
    d = synth.make_claim(s, 400 + s % 25); c = d["claim"]; p = c.policy
    pol = f"Sum insured Rs {p.sum_insured:.0f}. Room rent limit: {f'Rs {p.room_cap_rupees:.0f} per day' if p.room_cap_rupees else 'none'}. If the room costs more, room, nursing, doctor and theatre charges are cut in proportion; medicines, consumables, implants, tests and ICU are not. ICU limit: {f'Rs {p.icu_cap_rupees:.0f} per day' if p.icu_cap_rupees else 'none'}. Co-payment {p.copay_pct:g}%. Non-medical items are not covered. Consumables are {'not ' if p.excludes_consumables else ''}covered."
    text = pol + "\nBill:\n" + "\n".join(f"{x.description} | qty {x.qty:g} | Rs {x.amount:.2f}" for x in c.lines) + f"\nBill total Rs {c.billed:.2f}. Insurer paid Rs {c.paid:.0f}."
    try:
        r = M.json(SYS, [{"role": "user", "content": text}], S); v = min(max(float(r["wrongly_deducted"]), 0), c.billed)
    except llm.LLMError:
        v = 0
    err.append(abs(v - d["wrong"])); (flag if d["error"] else false).append(v > 100)
out = {"model": M.name, "claims": n, "mean_rupee_error": round(float(np.mean(err))), "median_rupee_error": round(float(np.median(err))), "wrong_cuts_caught": round(float(np.mean(flag)), 3), "false_flags": round(float(np.mean(false)), 3), "seconds_per_claim": round((time.time() - t0) / n, 1)}
print(out); (ROOT / "results/parts/llm_baseline.json").write_text(json.dumps(out))

# ShortPaid on the same claims, for a like-for-like row.
from bench_claims import mean, median, run  # noqa: E402
o = run((list(range(50000, 50000 + n)), "full system"))
ours = {"claims": n, "mean_rupee_error": mean([x["abs"] for x in o]), "median_rupee_error": median([x["abs"] for x in o]),
        "wrong_cuts_caught": mean([x["flag"] for x in o if x["error"]], 3), "false_flags": mean([x["flag"] for x in o if not x["error"]], 3)}
print(ours); (ROOT / "results/parts/llm_baseline_ours.json").write_text(json.dumps(ours))
