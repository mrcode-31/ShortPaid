"""Bill-line classifiers: keyword rules, TF-IDF + logistic regression, and a fine-tuned transformer."""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np

from .domain import CATS, Cat
from .minilm import MODELS, tokenizer

LABELS = [c.value for c in CATS]
KEYWORDS = [  # first match wins
    (Cat.ICU, r"\b(icu|iccu|nicu|picu|micu|sicu|hdu|ccu|intensive|critical care)\b"),
    (Cat.NON_MEDICAL, r"\b(admission|registration|regn|food|diet|telephone|television|laundry|housekeeping|toilet|visitor|waste|documentation|records?|mrd|file|attendant|tax|service)\b"),
    (Cat.NURSING, r"\b(nurs\w*|nsg)\b"),
    (Cat.IMPLANT, r"\b(implant|stent|plate|screw|prosthesis|mesh|pacemaker|iol|lens|valve|nail)\b"),
    (Cat.PROFESSIONAL, r"\b(surgeon|surg|consult\w*|cons|doctor|dr|visit|vst|fee|fees|physician|anaes\w*|physio\w*)\b"),
    (Cat.OT, r"\b(ot|o\.t|theatre|cath ?lab|c-arm)\b"),
    (Cat.ROOM, r"\b(room|rm|bed|ward|accom\w*)\b"),
    (Cat.CONSUMABLE, r"\b(syringe|syr|cannula|gloves?|catheter|cath|suture|dressing|drape|kit|mask|tube|disp\w*|gauze|tape|set|needle|pad)\b"),
    (Cat.DIAGNOSTIC, r"\b(x-?ray|mri|ct|usg|ecg|echo|cbc|test|profile|culture|serum|blood|urine|lab\w*|scan|lft|kft|crp)\b"),
    (Cat.PHARMACY, r"\b(inj\w*|tab|cap|syp|infusion|\d+ ?(mg|ml|gm|iu)|pharmacy|medicines?|drugs?)\b"),
]


def clean(t: str) -> str:
    t = re.sub(r"\bHSN\s*\d+\b", " ", t, flags=re.I)
    t = re.sub(r"^\s*(\d{4,}|[A-Z]{3}/)\s*", "", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def keyword_probs(texts):
    out = np.full((len(texts), len(CATS)), .02 / len(CATS))
    for i, t in enumerate(texts):
        hit = next((c for c, rx in KEYWORDS if re.search(rx, clean(t))), Cat.PHARMACY)
        out[i, CATS.index(hit)] += .98
    return out


def train_tfidf(texts, y):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    m = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, preprocessor=clean),
                      LogisticRegression(C=8, max_iter=600))
    return m.fit(texts, y)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits, y):
    grid = np.exp(np.linspace(np.log(.3), np.log(8), 300))
    nll = [-np.log(softmax(logits / t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def ece(p, y, bins=10):
    conf, ok = p.max(1), p.argmax(1) == y
    edges = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[edges == b].mean() - ok[edges == b].mean()) * (edges == b).mean() for b in np.unique(edges)))


def with_section(p, section):
    """Weigh the name against the heading it is printed under. Hospitals often file disposables under pharmacy, so that pull is weaker."""
    if not section:
        return p
    w = np.ones(len(CATS))
    for c in section:
        w[CATS.index(c)] = 15
    if Cat.PHARMACY in section:
        w = np.maximum(w, [5 if c == Cat.CONSUMABLE else 2 if c == Cat.IMPLANT else 1 for c in CATS])
    return p * w / (p * w).sum()


def save_chars(pipe, path):
    """Store the trained TF-IDF model as plain arrays, so serving does not need scikit-learn."""
    tf, lr = pipe[0], pipe[-1]
    terms = sorted(tf.vocabulary_, key=tf.vocabulary_.get)
    np.savez_compressed(path, terms="\n".join(terms), idf=tf.idf_.astype(np.float32), coef=lr.coef_.astype(np.float32), bias=lr.intercept_.astype(np.float32), classes=lr.classes_)


class CharModel:
    """The stored TF-IDF model: groups of 2 to 5 letters inside each word, then a linear layer."""

    def __init__(self, path):
        z = np.load(path)
        self.at = {t: i for i, t in enumerate(str(z["terms"]).split("\n"))}
        self.idf, self.coef, self.bias, self.classes = z["idf"], z["coef"], z["bias"], z["classes"]

    def probs(self, texts):
        out = np.zeros((len(texts), len(CATS)))
        for k, t in enumerate(texts):
            n = Counter()
            for w in clean(t).split():
                w = f" {w} "
                for size in range(2, 6):
                    n.update(w[i:i + size] for i in range(max(len(w) - size, 0) + 1))
                    if len(w) <= size:
                        break
            hits = [(self.at[g], c) for g, c in n.items() if g in self.at]
            z = self.bias.astype(float)
            if hits:
                i, c = map(np.array, zip(*hits))
                v = (1 + np.log(c)) * self.idf[i]
                z = z + self.coef[:, i] @ (v / np.linalg.norm(v))
            out[k, self.classes] = softmax(z[None])[0]
        return out


class LineClassifier:
    """The served model: a fine-tuned MiniLM in ONNX with a calibrated temperature, averaged with the letter-group model.
    One knows what words mean, the other copes with brand names and misspellings, and they make different mistakes."""

    def __init__(self, path=None):
        import onnxruntime as ort
        path = path or MODELS / "line_classifier"
        self.s = ort.InferenceSession(str(path / "model.onnx"), providers=["CPUExecutionProvider"])
        self.t = json.loads((path / "meta.json").read_text())["temperature"]
        self.tok = tokenizer(32)
        self.chars = CharModel(path / "chars.npz") if (path / "chars.npz").exists() else None

    def logits(self, texts):
        out = []
        for i in range(0, len(texts), 64):
            enc = self.tok.encode_batch([clean(t) or "unknown" for t in texts[i:i + 64]])
            out.append(self.s.run(None, {"ids": np.array([e.ids for e in enc], np.int64),
                                         "mask": np.array([e.attention_mask for e in enc], np.int64)})[0])
        return np.concatenate(out)

    def probs(self, texts, calibrated=True, both=True):
        p = softmax(self.logits(texts) / (self.t if calibrated else 1.0))
        if both and self.chars and len(texts):
            p = np.sqrt(p * self.chars.probs(texts))
            p /= p.sum(1, keepdims=True)
        return p

    def label(self, lines):
        """Fill in probabilities on lines the user has not confirmed."""
        todo = [x for x in lines if not x.confirmed or not x.probs]
        if todo:
            for x, p in zip(todo, self.probs([x.description for x in todo])):
                x.probs = {c: float(v) for c, v in zip(CATS, with_section(p, x.section)) if v >= .001}
        return lines
