"""Train the final decision on policy rules (shortpaid/verdict.py) from scripts/verdict_examples.npz.

Each row is one number that some part of the reader proposed in a published policy, with its signals and whether the
policy, read by hand, really has that rule for every buyer. Rows of one insurer are never on both sides of the check.
Run it again after the clause reader is retrained: the signals change with it.
usage: train_verdict.py [check]
"""
import json, pathlib, sys, warnings  # noqa: E401

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)
from shortpaid import verdict  # noqa: E402


def train(x, y):
    trees = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=.06, subsample=.7, min_samples_leaf=8, random_state=0).fit(x, y)
    sc = StandardScaler().fit(x)
    line = LogisticRegression(C=.05, max_iter=4000).fit(sc.transform(x), y)
    prior = y.mean()
    ts = [t[0].tree_ for t in trees.estimators_]
    return {"trees": [[t.feature.tolist(), t.threshold.round(6).tolist(), t.children_left.tolist(), t.children_right.tolist(), t.value[:, 0, 0].round(6).tolist()] for t in ts], "start": float(np.log(prior / (1 - prior))), "rate": .06,
            "linear": {"weights": line.coef_[0].round(6).tolist(), "bias": float(line.intercept_[0]), "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist()}}, lambda z: (trees.predict_proba(z)[:, 1] + line.predict_proba(sc.transform(z))[:, 1]) / 2


if __name__ == "__main__":
    d = np.load(ROOT / "scripts/verdict_examples.npz")
    x, y, insurer = d["x"].astype(float), d["y"].astype(int), d["insurer"]
    if "check" in sys.argv:
        p = np.zeros(len(x))
        for k in range(8):
            m = insurer % 8 == k
            if m.any():
                p[m] = train(x[~m], y[~m])[1](x[m])
        for cut in (.35, .4, .45, .5):
            print(f"cut {cut}: {((p > cut) & (y == 1)).sum()} of {y.sum()} rules kept, {((p > cut) & (y == 0)).sum()} wrong ones let through")
    model, predict = train(x, y)
    out = ROOT / "models/clause_reader/verdict.json"
    out.write_text(json.dumps(model))
    assert np.abs(verdict.Weigher(out)(x) - predict(x)).max() < 1e-3
    print(f"{len(x)} rows, {y.sum()} rules, saved {out.stat().st_size // 1000} KB")
