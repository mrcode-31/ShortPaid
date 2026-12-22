"""LayoutLMv3 tokenisation and a tagger with the same interface as shortpaid.layout.LayoutTagger."""
import pathlib

import numpy as np
from tokenizers import ByteLevelBPETokenizer

from shortpaid import billgen as B, layout as L

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = ROOT / "models/layoutlmv3-base"
TOK = ByteLevelBPETokenizer(str(BASE / "vocab.json"), str(BASE / "merges.txt"), add_prefix_space=True)


def encode(words):
    ids, box, first = [0], [[0] * 4], [-1]
    for i, w in enumerate(words):
        b = [int(min(999, max(0, v))) for v in w[1]]
        for k, t in enumerate(TOK.encode(w[0]).ids[:6] or [3]):
            ids.append(t); box.append(b); first.append(i if k == 0 else -1)
    return ids, box, first


class LayoutLMv3Tagger:
    def __init__(self):
        from transformers import LayoutLMv3ForTokenClassification
        self.m = LayoutLMv3ForTokenClassification.from_pretrained(ROOT / "models/layoutlmv3_bill").eval()

    def __call__(self, words):
        import torch
        out, n = np.zeros((len(words), len(B.TAGS))), np.zeros(len(words))
        if not words:
            return out
        ids, box, first = encode(words)
        for a, b in L.windows(len(ids)):
            with torch.no_grad():
                p = self.m(input_ids=torch.tensor([ids[a:b]]), bbox=torch.tensor([box[a:b]]), attention_mask=torch.ones(1, b - a, dtype=torch.long)).logits[0].softmax(-1).numpy()
            for k in range(a, b):
                if first[k] >= 0:
                    out[first[k]] += p[k - a]; n[first[k]] += 1
        return out / np.maximum(n, 1)[:, None]
