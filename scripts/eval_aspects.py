"""How well does the app read waits, benefits and deadlines from published wordings?

The answers were written by hand from the text before the reader was run on these policies. A figure must match exactly;
where a wording gives a figure for each plan, the reader must show all of them. The PDFs come from irdai.gov.in, see eval_policies.py.
usage: eval_aspects.py [folder with the PDFs already downloaded]
"""
import json, logging, pathlib, re, sys  # noqa: E401
from concurrent.futures import ProcessPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from shortpaid import aspects  # noqa: E402
logging.disable(50)
Y, X, YS = {"covered"}, {"excluded"}, {"covered", "optional", "some plans"}
NO = {"missing"}
UNSAID = {"missing", "excluded"}          # the wording does not promise it: either answer is fair
# number: that figure. list: a figure for each plan. set: any of these states.
TRUTH = {
    "UNIHLIP23006": ("Universal Sompo, Complete Healthcare", dict(initial_wait=30, specific_wait=12, ped_wait=36, maternity_wait=36, moratorium=96, pre_days=30, post_days=60, ambulance=Y, day_care=Y, ayush=Y, home_care=Y, modern=Y, donor=Y,
        maternity=YS, newborn=YS, opd=YS, air_ambulance=YS, checkup=Y, cash=YS, restore=Y, bonus=[10, 20], bonus_max=[50, 100], notice_planned=48, notice_emergency=24, papers=30, free_look=15, grace=30)),
    "USGIC-CSC": ("Universal Sompo, Individual", dict(initial_wait=30, specific_wait=12, ped_wait=48, maternity_wait=NO, moratorium=NO, pre_days=30, post_days=60, ambulance=1000, day_care=Y, ayush=X, home_care=Y, modern=UNSAID, donor=UNSAID,
        maternity=X, newborn=UNSAID, opd=X, air_ambulance=UNSAID, checkup=Y, cash=Y, restore=UNSAID, bonus=5, bonus_max=30, notice_planned=48, notice_emergency=24, papers=30, free_look=15)),
    "RELHLIP22229": ("Reliance, Health Gain", dict(initial_wait=30, specific_wait=24, ped_wait=36, maternity_wait=NO, moratorium=96, pre_days=60, post_days=[60, 90], ambulance=Y, day_care=Y, ayush=Y, home_care=Y, modern=Y, donor=Y,
        maternity=X, opd=X, air_ambulance=YS, checkup=YS, cash=YS, restore=Y, bonus=33.33, bonus_max=100, notice_planned=48, notice_emergency=24, free_look=15, grace=30)),
    "SHAHLIP21603": ("Star Health, Cardiac Care Platinum", dict(initial_wait=30, specific_wait=24, ped_wait=48, maternity_wait=NO, moratorium=96, pre_days=30, post_days=60, ambulance=Y, day_care=Y, ayush=X, home_care=UNSAID, modern=Y, donor=UNSAID,
        maternity=X, opd=Y, air_ambulance=UNSAID, checkup=Y, cash=UNSAID, restore=Y, bonus=10, bonus_max=100, notice_planned=NO, notice_emergency=24, papers=15, free_look=15, grace=30)),
}
# The score the first time the reader met these four. The mistakes were then used to improve it, so later scores are not fair ones.
FIRST_LOOK = {"right": 83, "missed": 10, "wrong": 11}


def grade(got, want):
    if isinstance(want, set):
        return "right" if got["state"] in want else "missed" if got["state"] == "missing" else "wrong"
    if got["state"] == "missing":
        return "missed"
    vals = set(got.get("values") or [got["value"]])
    return "right" if vals == set(want if isinstance(want, list) else [want]) else "wrong"


def one(f):
    return f.name, aspects.read(aspects.pages(f.read_bytes())[1])


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".cache/policies"
    files = [f for f in sorted(folder.glob("*.pdf")) if any(f.name.startswith(k) for k in TRUTH)]
    n = {"right": 0, "missed": 0, "wrong": 0}
    with ProcessPoolExecutor(4) as pool:
        for name, got in pool.map(one, files):
            title, want = next(v for k, v in TRUTH.items() if name.startswith(k))
            for k, w in want.items():
                g = grade(got[k], w); n[g] += 1
                if g != "right":
                    print(f"{title[:28]:28} {k:16} {g:7} want {w} got {got[k]['text']} | {re.sub(chr(10), ' ', got[k]['quote'] or '')[:150]}")
    total = sum(n.values())
    res = {"policies": len(files), "facts": total, **n, "first_look": FIRST_LOOK}
    print(res)
    if len(files) == len(TRUTH):
        (ROOT / "results/aspects.json").write_text(json.dumps(res, indent=1))
