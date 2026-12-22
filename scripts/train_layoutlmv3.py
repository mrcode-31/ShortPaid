"""Comparison only: fine-tune microsoft/layoutlmv3-base on the same generated bills as our layout tagger.
Its licence (CC BY-NC-SA 4.0) does not allow commercial use, so the app does not ship it.
usage: train_layoutlmv3.py [seconds]   needs models/layoutlmv3-base (config, weights, vocab.json, merges.txt)"""
import pathlib, sys, time

import numpy as np
import torch
from transformers import LayoutLMv3ForTokenClassification

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from layout_data import training_pages  # noqa: E402
from lmv3 import encode  # noqa: E402
from shortpaid import billgen as B, layout as L  # noqa: E402

torch.manual_seed(0); np.random.seed(0)
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 1500
data = []
for ws in training_pages():
    ids, box, first = encode(ws)
    y = [B.TAGS.index(ws[k][2]) if k >= 0 else -100 for k in first]
    data += [(ids[a:b], box[a:b], y[a:b]) for a, b in L.windows(len(ids))]
data.sort(key=lambda d: len(d[0]))
batches = [data[i:i + 8] for i in range(0, len(data), 8)]
print(len(data), "windows", len(batches), "batches", flush=True)
# Text and layout inputs only. The page image is left out: it adds 196 tokens a page and generated bills have no pictures to learn from.
net = LayoutLMv3ForTokenClassification.from_pretrained(ROOT / "models/layoutlmv3-base", num_labels=len(B.TAGS), visual_embed=False)
head = [p for n, p in net.named_parameters() if n.startswith("classifier")]
opt = torch.optim.AdamW([{"params": net.layoutlmv3.parameters()}, {"params": head}], weight_decay=.01)
wt = torch.tensor([1., 1., 2., 2., 2., 6.])
t0, step = time.time(), 0
order = iter(())
while (frac := (time.time() - t0) / BUDGET) < 1:
    try:
        k = next(order)
    except StopIteration:
        order = iter(np.random.permutation(len(batches)).tolist()); k = next(order)
    for gr, lr in zip(opt.param_groups, (5e-5, 1e-3)):
        gr["lr"] = lr * min(1, (step + 1) / 30) * (1 - frac) ** .9
    b = batches[k]; m = max(len(x[0]) for x in b); pad = lambda v, f: torch.tensor([list(x) + [f] * (m - len(x)) for x in v])  # noqa: E731
    ids, box, y = pad([x[0] for x in b], 1), pad([x[1] for x in b], [0] * 4), pad([x[2] for x in b], -100)
    with torch.autocast("cpu", torch.bfloat16):
        z = net(input_ids=ids, bbox=box, attention_mask=(ids != 1).long()).logits
    loss = torch.nn.functional.cross_entropy(z.float().flatten(0, 1), y.flatten(), weight=wt)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    if step % 20 == 0:
        print(step, f"{loss.item():.4f}", round(time.time() - t0), "s", flush=True)
net.save_pretrained(ROOT / "models/layoutlmv3_bill")
print("steps", step, "epochs", round(step / len(batches), 2))
