"""CI gate: rule inference on synthetic claims with known categories. Needs no trained model."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from shortpaid import synth  # noqa: E402
from shortpaid.infer import infer  # noqa: E402
bad = missed = false = 0
err = []
N = 150
for s in range(90000, 90000 + N):
    d = synth.make_claim(s, 500 + s % 20)
    r = infer(d["claim"])
    flag = r["verdict"].startswith("underpaid")
    bad += bool(d["error"])
    missed += bool(d["error"]) and not flag
    false += not d["error"] and flag
    err.append(abs(r["disputable"]["mean"] - d["wrong"]))
mean = sum(err) / N
print(f"{N} claims, {bad} with a wrong cut: missed {missed}, false flags {false}, mean rupee error {mean:.1f}")
sys.exit(missed > 1 or false > 0 or mean > 50)
