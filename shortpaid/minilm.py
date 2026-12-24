"""A small BERT-style encoder. Loads the public all-MiniLM-L6-v2 weights from their ONNX release."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

MODELS = Path(os.environ.get("SHORTPAID_MODELS", Path(__file__).resolve().parent.parent / "models"))
NEEDED = ("minilm", "reranker", "line_classifier", "layout_tagger", "clause_reader")      # what the app uses, and what the Dockerfile must copy


def missing():
    """Model folders that are not installed. The app can start without some of them, but it reads worse."""
    return [n for n in NEEDED if not (MODELS / n / "model.onnx").exists()]


def tokenizer(max_length=32):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODELS / "minilm" / "tokenizer.json"))
    tok.enable_truncation(max_length)
    tok.enable_padding()
    return tok


def load_bert(**kw):
    """BertModel with weights copied from the ONNX graph, so it can be fine-tuned in PyTorch."""
    import onnx
    import torch
    from onnx import numpy_helper
    from transformers import BertConfig, BertModel
    cfg = BertConfig(vocab_size=30522, hidden_size=384, num_hidden_layers=6, num_attention_heads=12, intermediate_size=1536, **kw)
    model = BertModel(cfg, add_pooling_layer=False)
    g = onnx.load(MODELS / "minilm" / "model.onnx").graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    # Linear weights are exported as anonymous MatMul constants; recover their names from the node paths.
    named = {k.removeprefix("model.").removeprefix("bert."): v for k, v in init.items()}
    for n in g.node:
        if n.op_type == "MatMul":
            for i in n.input:
                if i in init and init[i].ndim == 2:
                    path = n.name.strip("/").removesuffix("/MatMul").replace("/", ".")
                    path = path.removeprefix("model.").removeprefix("bert.")
                    named[path + ".weight"] = init[i].T
    sd, missing = model.state_dict(), []
    for k in sd:
        if k in named and named[k].shape == tuple(sd[k].shape):
            sd[k] = torch.tensor(np.array(named[k]))
        elif "position_ids" not in k and "token_type_ids" not in k:
            missing.append(k)
    if missing:
        raise RuntimeError(f"weights not found for {missing[:5]} ({len(missing)} in total)")
    model.load_state_dict(sd)
    return model


class Embedder:
    """Sentence embeddings with ONNX Runtime (no PyTorch needed when serving)."""

    def __init__(self):
        import onnxruntime as ort
        self.s = ort.InferenceSession(str(MODELS / "minilm" / "model.onnx"), providers=["CPUExecutionProvider"])
        self.tok = tokenizer(256)

    def __call__(self, texts):
        out = []
        for i in range(0, len(texts), 32):
            enc = self.tok.encode_batch(list(texts[i:i + 32]))
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            h = self.s.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
            v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return np.concatenate(out)


class Reranker:
    """Cross-encoder (ms-marco-MiniLM-L6-v2) that reads a question and a passage together."""

    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.s = ort.InferenceSession(str(MODELS / "reranker" / "model.onnx"), providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(MODELS / "reranker" / "tokenizer.json"))
        self.tok.enable_truncation(320)
        self.tok.enable_padding()
        self.names = {i.name for i in self.s.get_inputs()}

    def __call__(self, question, passages):
        enc = self.tok.encode_batch([(question, p) for p in passages])
        x = {"input_ids": [e.ids for e in enc], "attention_mask": [e.attention_mask for e in enc], "token_type_ids": [e.type_ids for e in enc]}
        return self.s.run(None, {k: np.array(v, np.int64) for k, v in x.items() if k in self.names})[0].reshape(-1)
