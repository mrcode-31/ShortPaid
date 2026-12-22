"""Clause -> rule accuracy. A clause counts only when every field and value is right and nothing is added.
usage: eval_clauses.py patterns|base|lora|local|claude [limit]"""
import copy, json, pathlib, re, sys, time
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from shortpaid import clausegen as G, clauses as C  # noqa: E402
which, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
sets = {"New phrasing": G.test_set()[:limit], "Hard clauses": G.HARD}


def small(lora):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = str(ROOT / "models/qwen3-0.6b"); tok = AutoTokenizer.from_pretrained(P); m = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16)
    if lora:
        m = PeftModel.from_pretrained(m, ROOT / "models/clause_lora").merge_and_unload().to(torch.bfloat16)
    shots = "" if lora else "".join(f"Clause: {t}\nTerms: {json.dumps(d)}\n\n" for t, d in [G.one(G.TRAIN, f, __import__('random').Random(1)) for f in G.TRAIN if f])

    # The examples are the same for every clause, so their attention cache is computed once and copied.
    head = tok(shots, return_tensors="pt")["input_ids"] if shots else None
    with torch.no_grad():
        cache = m(head, use_cache=True).past_key_values if shots else None

    def f(t):
        ids = tok(f"Clause: {t}\nTerms:", return_tensors="pt")["input_ids"]
        x = torch.cat([head, ids], 1) if shots else ids
        with torch.no_grad():
            y = m.generate(input_ids=x, attention_mask=torch.ones_like(x), past_key_values=copy.deepcopy(cache), max_new_tokens=70, do_sample=False,
                           stop_strings=["}"], tokenizer=tok, pad_token_id=tok.eos_token_id)[0, x.shape[1]:]
        hit = re.search(r"\{[^{}]*\}", tok.decode(y, skip_special_tokens=True))
        try:
            return json.loads(hit.group(0)) if hit else None
        except json.JSONDecodeError:
            return None
    return f


name = {"patterns": "Hand-written patterns", "base": "Qwen3 0.6B, 12 examples in the prompt", "lora": "Qwen3 0.6B, LoRA fine-tuned", "local": "Qwen2.5 3B with tests and repair", "claude": "Claude Opus 5.6 with tests and repair"}[which]
if which == "patterns":
    f = lambda t: {k: v["value"] for k, v in C.extract_patterns(t).items()}  # noqa: E731
elif which in ("base", "lora"):
    f = small(which == "lora")
else:
    from shortpaid import llm
    L = llm.Local() if which == "local" else llm.Claude(); first = []

    def f(t):
        tr = []
        out = {k: v["value"] for k, v in C.extract(t, L, trace=tr).items()}
        first.append(bool(tr and tr[0]["rejected"])); return out
row = {}
for k, s in sets.items():
    t0, ok, fails = time.time(), 0, []
    for t, d in s:
        g = f(t); ok += g == d
        if g != d:
            fails.append((t[:110], g, d))
    row[k] = round(ok / len(s), 3); print(name, k, row[k], f"{(time.time() - t0) / len(s):.2f}s each", flush=True)
    for x in fails[:7]:
        print("   ", x)
p = ROOT / f"results/parts"; p.mkdir(exist_ok=True); (p / f"{which}.json").write_text(json.dumps({"name": name, "row": row, "tests": {k: len(s) for k, s in sets.items()}}))
