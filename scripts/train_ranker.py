"""Teach the larger reranker what counts as an answer in a health policy or in the rules library, and export it for the app.

Starts from the public gte-reranker-modernbert-base (folder given first). A far larger public model, Qwen3-Reranker-4B, which is
much too slow for the app, first marked clauses of published policies for about a thousand everyday questions. Those marks are the
targets here, next to the rulebook questions whose entry is known. The marked clauses are not kept in this repository.
usage: train_ranker.py <public model folder> <marks.pkl,...> <output folder>
The last HELD rulebook questions are left out, so that train_search.py can fit the last step on questions this model has not seen.
"""
import json, math, pathlib, pickle, random, shutil, sys, time  # noqa: E401
from datetime import date

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from shortpaid import minilm, rag  # noqa: E402
from shortpaid.everyday import Topics  # noqa: E402
from train_search import HELD  # noqa: E402


def held(topic):
    """One policy question type in five is kept out as well."""
    return sum(map(ord, topic or "other")) % 5 == 0


def rulebook_groups(r):
    ix = rag.Index(minilm.Embedder(), learned=False)
    qs = [q for q in map(json.loads, (ROOT / "data/rag_questions.jsonl").read_text().splitlines()) if q.get("set") != "fresh"][:-HELD]
    qs = [(q["q"], date.fromisoformat(q["on"]), q.get("insurer"), q["gold"], None) for q in qs]
    for d in ix.docs:
        on = date.fromisoformat(d["effective_to"] or "2025-06-01") if d["kind"] in ("regulation", "wording") else date(2025, 6, 1)
        qs += [(a, on, d.get("insurer") if d["kind"] == "wording" else None, [d["id"]], a) for a in d["asks"]]
    out = []
    for q, on, insurer, gold, own in qs:
        ok, sim = ix.allowed(on, None, insurer), ix.vec @ ix.embed([q])[0]
        ask = r.random() < .5                                            # the app shows an entry with and without its sample questions
        body = lambda d: f"{d['title']}. {d['text']}" + (" People ask: " + " ".join(a for a in d.get("asks", []) if a != own) if ask else "")  # noqa: E731
        near = [int(i) for i in np.argsort(-np.where(ok, sim, -9))[:9] if ok[i] and ix.docs[i]["id"] not in gold]
        far = r.sample([i for i in range(len(ix.docs)) if ok[i] and ix.docs[i]["id"] not in gold], 1)
        no = [(body(ix.docs[i]), .2 if ix.docs[i]["kind"] == "award" and gold and gold[0].startswith("aw-") else .03) for i in dict.fromkeys(r.sample(near, min(4, len(near))) + far)]
        yes = [(body(d), .95) for d in ix.docs if d["id"] in gold]
        out.append((q, r.sample(yes, min(2, len(yes))) + no))
    for t in map(json.loads, (ROOT / "data/everyday_questions.jsonl").read_text().splitlines()):
        if t.get("rules") or held(t["topic"]):
            continue
        q = r.choice(t["asks"]); near = np.argsort(-np.where(ix.allowed(date(2025, 6, 1)), ix.vec @ ix.embed([q])[0], -9))[:6]
        out.append((q, [(f"{ix.docs[i]['title']}. {ix.docs[i]['text']}", .03) for i in r.sample([int(i) for i in near], 4)]))
    return out


def topic_groups(r, most=420):
    """A question next to the topics it may be about, written the way everyday.Topics.nearest shows them."""
    top = Topics(minilm.Embedder()); out = []
    qs = [(a, i) for i, t in enumerate(top.items) if not held(t["topic"]) for a in t["asks"]]
    for q, i in r.sample(qs, min(most, len(qs))):
        order = [int(k) for k in np.argsort(-top.scores(q, top.embed([q])[0], hide=True)) if k != i][:5]
        out.append((q, [(top.shown(k, q), .95 if k == i else .05) for k in [i, *order]]))
    return out


def policy_groups(files):
    return [(x["q"], [(t, 1 / (1 + math.exp(-z))) for t, z in zip(x["text"], x["mark"])]) for f in files.split(",") for x in pickle.load(open(f, "rb")) if not held(x["topic"])]


def train(folder, groups, epochs=2, lr=3e-5, per=2, seed=0):
    torch.manual_seed(seed); r = random.Random(seed)
    net = AutoModelForSequenceClassification.from_pretrained(folder, num_labels=1, attn_implementation="eager", dtype=torch.float32)
    tok = Tokenizer.from_file(f"{folder}/tokenizer.json"); tok.enable_truncation(256); tok.enable_padding(pad_id=net.config.pad_token_id, pad_token="[PAD]")
    for part in (net.model.embeddings, *net.model.layers[:8]):           # the first layers know enough English already
        part.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=.01)
    steps, done, seen, t0 = epochs * (len(groups) // per), 0, [], time.time()
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=.1)
    for _ in range(epochs):
        net.train(); r.shuffle(groups)
        for b in (groups[i:i + per] for i in range(0, len(groups) - per + 1, per)):
            flat = sorted(((q, t, s, i) for i, (q, rows) in enumerate(b) for t, s in rows), key=lambda x: len(x[1]))
            y, of, z = torch.tensor([x[2] for x in flat]), torch.tensor([x[3] for x in flat]), []
            for k in range(0, len(flat), 8):                             # short clauses with short ones
                e = tok.encode_batch([x[:2] for x in flat[k:k + 8]])
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    z.append(net(input_ids=torch.tensor([x.ids for x in e]), attention_mask=torch.tensor([x.attention_mask for x in e])).logits[:, 0].float())
            z = torch.cat(z); loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
            for i in range(len(b)):                                      # and the order within one question
                m = of == i
                loss = loss + .3 * torch.nn.functional.kl_div(torch.log_softmax(z[m], 0), torch.softmax(torch.logit(y[m].clamp(.01, .99)), 0), reduction="sum") / len(b)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); done += 1; seen.append(loss.item())
            if done % 25 == 0:
                print(f"step {done}/{steps} loss {np.mean(seen[-25:]):.3f} {time.time() - t0:.0f}s", flush=True)
    return net.eval()


def export(net, folder, out):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    class Score(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.net = net

        def forward(self, input_ids, attention_mask):
            return self.net(input_ids=input_ids, attention_mask=attention_mask).logits

    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    x, names = torch.ones(2, 19, dtype=torch.long), ["input_ids", "attention_mask"]
    torch.onnx.export(Score(), (x, x), out / "full.onnx", input_names=names, output_names=["logits"], dynamic_axes={n: {0: "b", 1: "s"} for n in names} | {"logits": {0: "b"}}, dynamo=False, opset_version=17)
    quantize_dynamic(out / "full.onnx", out / "model.onnx", weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gather"])
    shutil.copy(f"{folder}/tokenizer.json", out / "tokenizer.json")


if __name__ == "__main__":
    r = random.Random(3)
    book, about, pol = rulebook_groups(r), topic_groups(r), policy_groups(sys.argv[2])
    print(len(book), "rulebook questions,", len(about), "topic questions,", len(pol), "policy questions", flush=True)
    net = train(sys.argv[1], r.sample(book, min(len(book), 450)) + about + pol)
    net.save_pretrained(sys.argv[3] + "_pt"); export(net, sys.argv[1], sys.argv[3])
