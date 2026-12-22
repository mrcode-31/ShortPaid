"""Train the layout tagger on generated bills. Test layouts use headings, column orders and fonts never seen in training."""
import pathlib, random, sys, time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shortpaid import billgen as B, layout as L, minilm, synth  # noqa: E402

torch.manual_seed(0); np.random.seed(0)
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 420


def bills(seed, hospital, held_out=False):
    r = random.Random(seed)
    pol = synth.make_policy(r)
    return B.draw(synth.make_bill(r, synth.Hospital(hospital, .8), pol), r, held_out)[0]


class Tagger(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = minilm.load_bert(hidden_dropout_prob=.1)
        self.x, self.y = torch.nn.Embedding(1000, 384), torch.nn.Embedding(1000, 384)
        self.w = torch.nn.Embedding(1000, 384)
        for e in (self.x, self.y, self.w):
            torch.nn.init.normal_(e.weight, std=.01)
        self.out = torch.nn.Linear(384, len(B.TAGS))

    def forward(self, ids, bbox, mask):
        e = self.bert.embeddings.word_embeddings(ids) + self.x(bbox[..., 0]) + self.x(bbox[..., 2]) + self.y(bbox[..., 1]) \
            + self.w((bbox[..., 2] - bbox[..., 0]).clamp(0, 999))
        return self.out(self.bert(inputs_embeds=e, attention_mask=mask).last_hidden_state)


tok = minilm.tokenizer(16); tok.no_padding()
t0, data = time.time(), []
g = random.Random(5)
for i in range(1100):
    for p in bills(i, i % 90):
        ws = L.reading_order(p.words())
        # Shift, stretch and jitter so the model learns relations between columns, not absolute positions.
        dx, dy, sx = g.uniform(-15, 15), g.uniform(-60, 60), g.uniform(.93, 1.05)
        ws = [(w, tuple(np.array(b) * [sx, 1, sx, 1] + [dx, dy, dx, dy] + g.uniform(-1, 1)), t, r) for w, b, t, r in ws]
        ids, box, first = L.encode(ws, tok)
        y = [B.TAGS.index(ws[k][2]) if k >= 0 else -100 for k in first]
        for a, b in L.windows(len(ids)):
            data.append((ids[a:b], box[a:b], y[a:b]))
data.sort(key=lambda d: len(d[0]))
bs = 8
batches = [data[i:i + bs] for i in range(0, len(data), bs)]
print(len(data), "windows", round(time.time() - t0), "s", flush=True)
net = Tagger()
new = [p for n, p in net.named_parameters() if not n.startswith("bert.")]
opt = torch.optim.AdamW([{"params": net.bert.parameters(), "lr": 1e-4}, {"params": new, "lr": 1e-3}], weight_decay=.01)
wt = torch.tensor([1., 1., 2., 2., 2., 6.])
t0, step, done = time.time(), 0, False
while not done:
    for k in np.random.permutation(len(batches)):
        frac = (time.time() - t0) / BUDGET
        if frac >= 1:
            done = True
            break
        for gr, lr in zip(opt.param_groups, (1e-4, 1e-3)):
            gr["lr"] = lr * min(1, step / 30) * (1 - frac) ** .9
        b = batches[k]; m = max(len(x[0]) for x in b)
        ids = torch.tensor([x[0] + [0] * (m - len(x[0])) for x in b]); box = torch.tensor([x[1] + [[0] * 4] * (m - len(x[1])) for x in b])
        y = torch.tensor([x[2] + [-100] * (m - len(x[2])) for x in b]); mask = torch.tensor([[1] * len(x[0]) + [0] * (m - len(x[0])) for x in b])
        loss = torch.nn.functional.cross_entropy(net(ids, box, mask).flatten(0, 1), y.flatten(), weight=wt)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
        if step % 40 == 0:
            print(step, f"{loss.item():.4f}", round(time.time() - t0), "s", flush=True)
net.eval()
out = ROOT / "models/layout_tagger"; out.mkdir(parents=True, exist_ok=True)
ids, box, mask = torch.tensor([data[0][0]]), torch.tensor([data[0][1]]), torch.ones(1, len(data[0][0]), dtype=torch.long)
ax = {0: "b", 1: "s"}
torch.onnx.export(net, (ids, box, mask), out / "model.onnx", input_names=["ids", "bbox", "mask"], output_names=["logits"],
                  dynamic_axes={"ids": ax, "bbox": ax, "mask": ax, "logits": ax}, dynamo=False, opset_version=17)
print("steps", step)
