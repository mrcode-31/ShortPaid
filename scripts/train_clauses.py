"""Train the clause reader (shortpaid/clausemodel.py). Writes models/clause_reader and results/clause_reader.json.

Learns from invented wording (clause_data.py) and from hand-labelled excerpts of published policies (clause_labels.json).
    python scripts/train_clauses.py check    # leaves out some insurers and reports how well their wording is read
    python scripts/train_clauses.py final    # trains on everything and saves the model the app uses
    python scripts/train_clauses.py fold 0 <folder>   # one of three smaller readers that never saw a third of the insurers;
                                             # train_verdict.py learns from what they say about the insurers they left out
"""
import hashlib, json, pathlib, random, sys, time

import numpy as np
import torch
from torch.nn import functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import clause_data as D  # noqa: E402
from shortpaid import clausemodel as M, minilm  # noqa: E402

ROOT, LENGTH, HELD = HERE.parent, 144, {"SHA", "CHO", "OIC", "OICH", "NAV", "BAJ", "BAJHLGP", "RSA", "HDF", "HDH", "HDHH"}
KIND, SCOPE = {k: i for i, k in enumerate(M.KINDS)}, {k: i for i, k in enumerate(M.SCOPES)}
torch.set_num_threads(4)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bert, self.drop = minilm.load_bert(hidden_dropout_prob=.1), torch.nn.Dropout(.15)
        self.kind, self.some, self.scope = (torch.nn.Linear(768, n) for n in (len(M.KINDS), 1, len(M.SCOPES)))

    def forward(self, ids, mask, inside):
        h = self.bert(ids, attention_mask=mask).last_hidden_state

        def mean(m):
            m = m.unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1).clamp(min=1)
        x = self.drop(torch.cat([mean(inside), mean(mask)], 1))
        return self.kind(x), self.some(x).squeeze(-1), self.scope(x)


tok = minilm.tokenizer(LENGTH)


def rows(numbers, rooms):
    """(text, kind, some, scope, weight); -1 where a head has nothing to learn from the row."""
    out = []
    for t, k, some, w in numbers:
        out.append((t, KIND[k], int(some) if k in ("room", "icu", "copay", "deductible") else -1, -1, w))
    return out + [(t, -1, -1, SCOPE[s], w) for t, s, w in rooms]


def invented(n, n_rooms, seed):
    r, nums = random.Random(seed), []
    while len(nums) < n:
        nums += [(t, k, x, 1.) for t, k, x in D.mention_examples(r, M.mentions, M.flatten)]
    return rows(nums[:n], [(*D.scope_example(r), 1.) for _ in range(n_rooms)])


def scuffed(data, seed, share=.12):
    """A copy of some rows as a poor scan would give them."""
    r = random.Random(seed)
    return [(D.scuff(r, x[0], r.choice([.01, .03, .06])), *x[1:4], x[4] * .7) for x in data if "[ " in x[0] and " ]" in x[0] and r.random() < share]


def published(keep):
    d = json.loads((HERE / "clause_labels.json").read_text())
    return (rows([(x["text"], x["kind"], x["some"], 1.) for x in d["numbers"] if keep(x)], [(x["text"], x["scope"], 1.) for x in d["rooms"] if keep(x) and not x.get("weak")]),
            rows([(x["text"], x["kind"], x["some"], .7) for x in d["weak"] if keep(x)], [(x["text"], x["scope"], .5) for x in d["rooms"] if keep(x) and x.get("weak")]))


def train(data, epochs, seed=0, bs=48):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net()
    for m in (net.bert.embeddings, *net.bert.encoder.layer[:2]):        # the lowest layers know enough English already
        m.requires_grad_(False)
    heads = [p for n, p in net.named_parameters() if not n.startswith("bert.")]
    opt = torch.optim.AdamW([{"params": [p for p in net.bert.parameters() if p.requires_grad], "lr": 6e-5}, {"params": heads, "lr": 1.5e-3}], weight_decay=.01)
    steps, t0, done = epochs * (len(data) // bs + 1), time.time(), 0
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [6e-5, 1.5e-3], total_steps=steps, pct_start=.1)
    for ep in range(epochs):
        net.train()
        order = np.random.permutation(len(data))
        big = [sorted(order[i:i + bs * 40], key=lambda j: len(data[j][0])) for i in range(0, len(order), bs * 40)]      # texts of one length together: less padding
        batches = [b[i:i + bs] for b in big for i in range(0, len(b), bs)]
        random.Random(ep).shuffle(batches)
        for b in batches:
            ids, mask, inside = map(torch.tensor, M.encode(tok, [data[j][0] for j in b]))
            k, s, r, w = (torch.tensor([data[j][c] for j in b]) for c in (1, 2, 3, 4))
            with torch.autocast("cpu", dtype=torch.bfloat16):          # about a third faster on processors that support it
                pk, ps, pr = (x.float() for x in net(ids, mask, inside))
            loss = sum(((v * w[m]).sum() / len(b)) for v, m in (
                (F.cross_entropy(pk[k >= 0], k[k >= 0], label_smoothing=.03, reduction="none"), k >= 0),
                (F.binary_cross_entropy_with_logits(ps[s >= 0], s[s >= 0].float(), reduction="none"), s >= 0),
                (F.cross_entropy(pr[r >= 0], r[r >= 0], label_smoothing=.03, reduction="none"), r >= 0)) if m.any())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
            done += 1
            if done % 50 == 0:
                print(f"step {done}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    return net.eval()


def predict(net, data):
    with torch.no_grad():
        out = [net(*map(torch.tensor, M.encode(tok, [x[0] for x in data[i:i + 64]]))) for i in range(0, len(data), 64)]
    return [torch.cat(x).numpy() for x in zip(*out)]


def temperature(z, y):
    return float(min(np.arange(.6, 3.05, .1), key=lambda t: -np.log(M._soft(z / t)[np.arange(len(y)), y] + 1e-9).mean()))


def report(name, net, data):
    k, s, r = predict(net, data)
    y = {c: np.array([x[i] for x in data]) for c, i in (("k", 1), ("s", 2), ("r", 3))}
    out = {}
    if (m := y["k"] >= 0).any():
        p = k.argmax(1)
        out["numbers"] = {"n": int(m.sum()), "right": round(float((p[m] == y["k"][m]).mean()), 4)}
        for c, i in KIND.items():
            tp, fp, fn = ((p == i) & (y["k"] == i)).sum(), ((p == i) & m & (y["k"] != i)).sum(), ((p != i) & (y["k"] == i)).sum()
            if tp + fn:
                out["numbers"][c] = {"n": int(tp + fn), "precision": round(float(tp / max(tp + fp, 1)), 3), "recall": round(float(tp / (tp + fn)), 3)}
    if (m := y["s"] >= 0).any():
        out["for_some_only"] = {"n": int(m.sum()), "right": round(float(((s[m] > 0) == y["s"][m]).mean()), 4)}
    if (m := y["r"] >= 0).any():
        out["room_rule"] = {"n": int(m.sum()), "right": round(float((r.argmax(1)[m] == y["r"][m]).mean()), 4), "rules_found": round(float((r.argmax(1)[m & (y["r"] > 0)] == y["r"][m & (y["r"] > 0)]).mean()), 4) if (y["r"] > 0).any() else None}
    print(name, json.dumps(out, indent=1), flush=True)
    return out, (k, s, r, y)


def check():
    held, held_weak = published(lambda x: x["insurer"] in HELD)
    real, weak = published(lambda x: x["insurer"] not in HELD)
    net = train(invented(10000, 3000, 1) + real * 4 + weak, 2)
    res = {"held_out_insurers": report("published wording of insurers left out", net, held)[0], "held_out_weak": report("their other numbers", net, held_weak)[0],
           "invented": report("invented wording", net, invented(1500, 500, 99))[0]}
    _, (k, s, r, y) = report("all left out", net, held + held_weak)
    kt, rt = temperature(k[y["k"] >= 0], y["k"][y["k"] >= 0]), temperature(r[y["r"] >= 0], y["r"][y["r"] >= 0])
    print("temperatures", kt, rt)
    for x, a, b, c in zip(held, k, s, r):
        if x[1] >= 0 and (a.argmax() != x[1] or x[2] >= 0 and (b > 0) != x[2]):
            i = x[0].index("[ ")
            print("WRONG", M.KINDS[a.argmax()], b > 0, "should be", M.KINDS[x[1]], x[2], "::", x[0][max(0, i - 110):i + 90])
        if x[3] >= 0 and c.argmax() != x[3]:
            print("WRONG", M.SCOPES[c.argmax()], "should be", M.SCOPES[x[3]], "::", x[0][:300])
    file = ROOT / "results/clause_reader.json"
    file.write_text(json.dumps({**json.loads(file.read_text()), "last_check": res, "temperature": kt, "scope_temperature": rt}, indent=1))


def final():
    real, weak = published(lambda x: True)
    made = invented(13000, 4000, 2)
    net = train(made + scuffed(made, 5) + real * 4 + weak + scuffed(real + weak, 6, .3), 2)
    save(net, ROOT / "models/clause_reader")


def fold_of(insurer):
    return int(hashlib.md5(insurer[:3].encode()).hexdigest(), 16) % 3


def fold(k, folder):
    real, weak = published(lambda x: fold_of(x["insurer"]) != k)
    save(train(invented(5000, 1500, 20 + k) + real * 4 + weak + scuffed(real + weak, 6, .3), 2, seed=k), pathlib.Path(folder))


def save(net, out):
    t = json.loads((ROOT / "results/clause_reader.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    ids, mask, inside = map(torch.tensor, M.encode(tok, ["Room rent up to [ 1% ] of sum insured per day.", "Ambulance [ Rs. 2,000 ]"]))
    axes = {n: {0: "b", 1: "s"} for n in ("ids", "mask", "inside")} | {n: {0: "b"} for n in ("kind", "some", "scope")}
    torch.onnx.export(net, (ids, mask, inside), out / "model.onnx", input_names=["ids", "mask", "inside"], output_names=["kind", "some", "scope"], dynamic_axes=axes, dynamo=False, opset_version=17)
    (out / "meta.json").write_text(json.dumps({"kinds": M.KINDS, "scopes": M.SCOPES, "max_length": LENGTH, "temperature": t["temperature"], "scope_temperature": t["scope_temperature"]}))


if __name__ == "__main__":
    fold(int(sys.argv[2]), sys.argv[3]) if sys.argv[1] == "fold" else {"check": check, "final": final}[sys.argv[1]]()
