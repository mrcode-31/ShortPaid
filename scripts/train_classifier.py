"""Train and compare the line classifiers. Writes models/line_classifier and results/classifier.json."""
import csv, json, pathlib, random, sys, time

import numpy as np
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from shortpaid import classify as C, compose, minilm, synth  # noqa: E402

torch.manual_seed(0); random.seed(0); np.random.seed(0)
ROOT = pathlib.Path(__file__).resolve().parent.parent
Y = {l: i for i, l in enumerate(C.LABELS)}
TRAIN, CAL, TEST = range(0, 90), range(100, 125), range(200, 230)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = minilm.load_bert(hidden_dropout_prob=.1)
        self.drop, self.out = torch.nn.Dropout(.2), torch.nn.Linear(384, len(C.LABELS))

    def forward(self, ids, mask):
        h = self.bert(ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        return self.out(self.drop((h * m).sum(1) / m.sum(1)))


tok = minilm.tokenizer(32)


def batch(texts):
    e = tok.encode_batch([C.clean(t) or "unknown" for t in texts])
    return torch.tensor([x.ids for x in e]), torch.tensor([x.attention_mask for x in e])


def train(texts, y, epochs=3, bs=64):
    net = Net()
    opt = torch.optim.AdamW([{"params": net.bert.parameters(), "lr": 8e-5}, {"params": net.out.parameters(), "lr": 2e-3}], weight_decay=.01)
    steps = epochs * (len(texts) // bs + 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [8e-5, 2e-3], total_steps=steps, pct_start=.1)
    for ep in range(epochs):
        net.train()
        order, tot = np.random.permutation(len(texts)), 0
        for i in range(0, len(order), bs):
            j = order[i:i + bs]
            with torch.autocast("cpu", torch.bfloat16):              # seven times faster on a CPU with these instructions
                loss = torch.nn.functional.cross_entropy(net(*batch([texts[k] for k in j])), torch.tensor(y[j]), label_smoothing=.03)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            tot += loss.item() * len(j)
        print(f"epoch {ep} loss {tot/len(order):.3f}", flush=True)
    return net.eval()


def logits(net, texts):
    with torch.no_grad():
        return np.concatenate([net(*batch(texts[i:i + 128])).numpy() for i in range(0, len(texts), 128)])


def rows(h, n, seed=0):
    d = synth.line_dataset(h, n, seed)
    return [x[0] for x in d], np.array([Y[x[1]] for x in d])


def widen(xs, ys, n, seed):
    """Add wordings composed from parts (shortpaid/compose.py) to the invented hospitals' lines."""
    d = compose.dataset(n, seed, synth.BRANDS, avoid)
    return xs + [t for t, _ in d], np.concatenate([ys, [Y[c] for _, c in d]])


full = {c: list(v) for c, v in synth.ITEMS.items()}
drugs = list(synth.DRUGS)
xte, yte = rows(TEST, 50)
xca, yca = rows(CAL, 50)
with open(ROOT / "data/final_test_lines.csv") as f:
    ch = list(csv.DictReader(f))
xch, ych = [r["text"] for r in ch], np.array([Y[r["category"]] for r in ch])
with open(ROOT / "data/challenge_lines.csv") as f:   # seen during development, so reported apart
    dv = list(csv.DictReader(f))
xdv, ydv = [r["text"] for r in dv], np.array([Y[r["category"]] for r in dv])
avoid = xch + xdv      # no composed line may repeat a test line
xtr, ytr = widen(*rows(TRAIN, 110), 22000, 5)

# Temperature: fitted on wording the model never saw, because real bills will contain new wording.
r = random.Random(1)
for c in full:
    synth.ITEMS[c] = r.sample(full[c], int(len(full[c]) * .75))
synth.DRUGS[:] = r.sample(drugs, int(len(drugs) * .75))
lists = compose.vocab(); words = [list(v) for v in lists]
kept = [set(r.sample(v, int(len(v) * .75))) for v in words]
for v, w, k in zip(lists, words, kept):
    v[:] = [x for x in w if x in k]
xs, ys = widen(*rows(TRAIN, 60), 12000, 6)
for v, w, k in zip(lists, words, kept):
    v[:] = [x for x in w if x not in k]
for c in full:
    synth.ITEMS[c] = [v for v in full[c] if v not in synth.ITEMS[c]]
synth.DRUGS[:] = [v for v in drugs if v not in synth.DRUGS]
xun, yun = widen(*rows(CAL, 50, 7), 1500, 8)
for v, w in zip(lists, words):
    v[:] = w
synth.ITEMS.update(full); synth.DRUGS[:] = drugs
part = train(xs, ys, 2)
T_new = C.fit_temperature(logits(part, xun), yun)
unseen_acc = float((logits(part, xun).argmax(1) == yun).mean())

net = train(xtr, ytr)
T_seen = C.fit_temperature(logits(net, xca), yca)
print("temperature seen wording", T_seen, "new wording", T_new, "accuracy on new wording", unseen_acc)

out = ROOT / "models/line_classifier"; out.mkdir(parents=True, exist_ok=True)
ids, mask = batch(["inj pantop 40", "room rent"])
torch.onnx.export(net, (ids, mask), out / "model.onnx", input_names=["ids", "mask"], output_names=["logits"],
                  dynamic_axes={"ids": {0: "b", 1: "s"}, "mask": {0: "b", 1: "s"}, "logits": {0: "b"}}, dynamo=False, opset_version=17)
(out / "meta.json").write_text(json.dumps({"temperature": T_new, "temperature_seen_wording": T_seen, "labels": C.LABELS}))

lr = C.train_tfidf(xtr, ytr)
C.save_chars(lr, out / "chars.npz")
clf = C.LineClassifier()
res = {"train_lines": len(xtr), "test_lines": len(xte), "final_test_lines": len(xch), "dev_lines": len(xdv), "temperature": T_new, "temperature_seen_wording": T_seen, "models": {}}


def score(name, ps, extra=None):
    d = {}
    for k, p, y in (("synthetic", ps[0], yte), ("final_test", ps[1], ych), ("dev_set", ps[2], ydv)):
        d[k] = {"accuracy": round(float((p.argmax(1) == y).mean()), 4), "macro_f1": round(float(f1_score(y, p.argmax(1), average="macro")), 4), "ece": round(C.ece(p, y), 4)}
    res["models"][name] = d | (extra or {})
    print(name, d, extra or "")


score("keyword rules", [C.keyword_probs(x) for x in (xte, xch, xdv)])
score("tf-idf + logistic regression", [lr.predict_proba(x) for x in (xte, xch, xdv)])
t0 = time.time(); clf.probs(xte); ms = (time.time() - t0) / len(xte) * 1000
score("fine-tuned MiniLM, uncalibrated", [clf.probs(x, False, both=False) for x in (xte, xch, xdv)])
score("fine-tuned MiniLM, calibrated", [clf.probs(x, both=False) for x in (xte, xch, xdv)])
score("both combined, used by the app", [clf.probs(x) for x in (xte, xch, xdv)], {"ms_per_line": round(ms, 2)})

# Active learning: which 25 lines to label next, chosen by uncertainty or at random.
from sklearn.linear_model import LogisticRegression  # noqa: E402
emb = minilm.Embedder()
Etr, Ete = emb([C.clean(t) for t in xtr[:3000]]), emb([C.clean(t) for t in xch])
curve = {"labels": [], "random": [], "uncertainty": []}
for n in range(50, 401, 50):
    curve["labels"].append(n)
for how in ("random", "uncertainty"):
    runs = []
    for s in range(5):
        g = np.random.default_rng(s); have = list(g.choice(3000, 50, replace=False)); accs = []
        while True:
            m = LogisticRegression(C=10, max_iter=300).fit(Etr[have], ytr[have])
            if len(have) % 50 == 0:
                accs.append((m.predict(Ete) == ych).mean())
            if len(have) >= 400:
                break
            rest = np.setdiff1d(np.arange(3000), have)
            if how == "random":
                new = g.choice(rest, 25, replace=False)
            else:
                p = np.sort(m.predict_proba(Etr[rest]), 1); new = rest[np.argsort(p[:, -1] - p[:, -2])[:25]]
            have += list(new)
        runs.append(accs)
    curve[how] = [round(float(x), 4) for x in np.mean(runs, 0)]
res["active_learning"] = curve
print(curve)
wrong = [(t, C.LABELS[a], C.LABELS[b]) for t, a, b in zip(xch, ych, clf.probs(xch).argmax(1)) if a != b]
print(len(wrong), "final-test errors", wrong[:45])
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/classifier.json").write_text(json.dumps(res, indent=1))
