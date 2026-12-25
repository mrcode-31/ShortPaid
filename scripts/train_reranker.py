"""Fine-tune the reranker on how people ask about health policies, and export it for the app.

Starts from the public cross-encoder/ms-marco-MiniLM-L6-v2 (folder given as the first argument). Learns from two kinds of
pairs: rulebook questions with the entry that answers them (data/corpus.jsonl, data/rag_questions.jsonl), and everyday
questions with clauses of published policies (a pickle made from downloaded wordings, not kept in this repository).
usage: train_reranker.py <public model folder> <policy pairs.pkl> <output folder> [check]     "check" leaves out 52 rulebook questions and a fifth of the policies
"""
import json, math, pathlib, pickle, random, shutil, sys, time  # noqa: E401
from datetime import date

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from shortpaid import minilm, rag  # noqa: E402

HELD = 52


def rulebook_groups(r, check):
    """[(question, [(text, target)])]: the entry that answers, close misses, and a few random ones."""
    ix = rag.Index(minilm.Embedder(), learned=False)
    body = [f"{d['title']}. {d['text']}" for d in ix.docs]
    qs = [json.loads(x) for x in (ROOT / "data/rag_questions.jsonl").read_text().splitlines()]
    qs = [q for q in qs if q.get("set") != "fresh"]
    qs = [(q["q"], date.fromisoformat(q["on"]), q.get("insurer"), q["gold"]) for q in (qs[:-HELD] if check else qs)]
    for d in ix.docs:
        on = date.fromisoformat(d["effective_to"] or "2025-06-01") if d["kind"] in ("regulation", "wording") else date(2025, 6, 1)
        qs += [(a, on, d.get("insurer") if d["kind"] == "wording" else None, [d["id"]]) for a in d["asks"]]
    topics = [json.loads(x) for x in (ROOT / "data/everyday_questions.jsonl").read_text().splitlines()]
    out = []
    for q, on, insurer, gold in qs:
        ok, sim = ix.allowed(on, None, insurer), ix.vec @ ix.embed([q])[0]
        near = [int(i) for i in np.argsort(-np.where(ok, sim, -9))[:9] if ok[i] and ix.docs[i]["id"] not in gold]
        far = r.sample([i for i in range(len(body)) if ok[i] and ix.docs[i]["id"] not in gold], 3)
        # An award other than the marked one may answer too, so a near award is only a mild "no".
        no = [(body[i], .15 if ix.docs[i]["kind"] == "award" and gold and gold[0].startswith("aw-") else .03) for i in dict.fromkeys(r.sample(near, min(4, len(near))) + far)]
        yes = [(body[i], .95) for i, d in enumerate(ix.docs) if d["id"] in gold]
        out.append((q, r.sample(yes, min(2, len(yes))) + no[:6 - min(2, len(yes))]))
    from train_search import ALSO_RULES
    base = ix.allowed(date(2025, 6, 1))
    for t in topics:                                                 # questions the rulebook has nothing on, with the entries that look closest
        if t["topic"] in ALSO_RULES:
            continue
        for q in r.sample(t["asks"], min(2, len(t["asks"]))):
            near = np.argsort(-np.where(base, ix.vec @ ix.embed([q])[0], -9))[:8]
            out.append((q, [(body[i], .03) for i in r.sample([int(i) for i in near], 4)]))
    return out


def policy_groups(r, file, most, check):
    out = []
    asks = {t["topic"]: t["asks"] for t in map(json.loads, (ROOT / "data/everyday_questions.jsonl").read_text().splitlines())}
    for x in pickle.load(open(file, "rb")):
        if check and x["doc"][1] % 5 == 0:
            continue
        rows = []
        for t, z, g in zip(x["text"], x["teacher"], x["gold"]):
            soft = 1 / (1 + math.exp(-max(min(z, 12), -12) / 2))
            rows.append((t, soft if g is None else (.95 if z > -6 else .6) if g else .03 if z < 0 else .3))
        yes, no = [p for p in rows if p[1] > .5], [p for p in rows if p[1] <= .5]
        yes, no = r.sample(yes, min(2, len(yes))), r.sample(no, min(4, len(no)))
        if len(yes) + len(no) >= 3:
            out.append((r.choice(asks.get(x["topic"], []) + [x["q"]]), yes + no))      # the clauses that answer depend on the topic, not on how it is asked
    out = r.sample(out, min(most, len(out)))
    # Questions about cars, wages or tickets, each with the clauses that sound most like it ("cancel", "refund", "pay").
    pool = r.sample(sorted({t for x in pickle.load(open(file, "rb")) for t in x["text"]}), 5000)
    emb = minilm.Embedder(); vecs = emb([t[:500] for t in pool])
    for t in map(json.loads, (ROOT / "data/everyday_questions.jsonl").read_text().splitlines()):
        for q in t["asks"] * bool(t.get("off")):
            near = [int(i) for i in np.argsort(-(vecs @ emb([q])[0]))[:24]]
            out += [(q, [(pool[i], .02) for i in r.sample(near, 5)]) for _ in range(2)]
    return out


def train(folder, groups, epochs=1, lr=4e-5, per=8, seed=0):
    torch.manual_seed(seed); r = random.Random(seed)
    net = AutoModelForSequenceClassification.from_pretrained(folder, num_labels=1)
    tok = Tokenizer.from_file(f"{folder}/tokenizer.json"); tok.enable_truncation(192); tok.enable_padding()
    for part in (net.bert.embeddings, *net.bert.encoder.layer[:2]):      # the first layers know enough English already
        part.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=.01)
    steps, done, t0 = epochs * (len(groups) // per), 0, time.time()
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=.1)
    for _ in range(epochs):
        net.train(); r.shuffle(groups)
        big = [sorted(groups[i:i + per * 30], key=lambda g: sum(len(t) for t, _ in g[1])) for i in range(0, len(groups), per * 30)]
        batches = [b[i:i + per] for b in big for i in range(0, len(b) - per + 1, per)]; r.shuffle(batches)
        for b in batches:
            flat = [(q, t) for q, rows in b for t, _ in rows]
            y = torch.tensor([s for _, rows in b for _, s in rows]); of = torch.tensor([i for i, (_, rows) in enumerate(b) for _ in rows])
            e = tok.encode_batch(flat)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                z = net(input_ids=torch.tensor([x.ids for x in e]), attention_mask=torch.tensor([x.attention_mask for x in e]), token_type_ids=torch.tensor([x.type_ids for x in e])).logits[:, 0].float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
            for i in range(len(b)):                                  # and the answer should come before the others
                m = of == i
                if y[m].max() > .5:
                    loss = loss - (torch.log_softmax(z[m], 0) * (y[m] * (y[m] > .5)) / (y[m] * (y[m] > .5)).sum()).sum() / len(b) * .5
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); done += 1
            if done % 50 == 0:
                print(f"step {done}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    return net.eval()


def export(net, folder, out):
    class Score(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.net = net

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.net(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits

    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    x = torch.ones(2, 9, dtype=torch.long)
    names = ["input_ids", "attention_mask", "token_type_ids"]
    torch.onnx.export(Score(), (x, x, x * 0), out / "model.onnx", input_names=names, output_names=["logits"], dynamic_axes={n: {0: "b", 1: "s"} for n in names} | {"logits": {0: "b"}}, dynamo=False, opset_version=17)
    shutil.copy(f"{folder}/tokenizer.json", out / "tokenizer.json")


if __name__ == "__main__":
    r = random.Random(3)
    book = rulebook_groups(r, "check" in sys.argv)
    pol = policy_groups(r, sys.argv[2], 3600, "check" in sys.argv)
    print(len(book), "rulebook questions,", len(pol), "policy questions", flush=True)
    export(train(sys.argv[1], book * 2 + pol), sys.argv[1], sys.argv[3])
