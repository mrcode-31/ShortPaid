"""Read published policy wordings and compare with what a person finds in them.

The files stay on irdai.gov.in and are downloaded once into .cache. They are wordings on sale, not anyone's policy.
usage: eval_policies.py [folder with the PDFs already downloaded]
"""
import json, logging, pathlib, sys, time, urllib.request
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from shortpaid import aspects, policydoc  # noqa: E402
logging.disable(50)
BASE = "https://irdai.gov.in/documents/37343/931203/"
STANDARD = {"room_cap_pct": 2, "room_cap": 5000, "icu_cap_pct": 5, "icu_cap": 10000, "copay_pct": 5, "room_scope": "all"}
# Rules that hold for every buyer. A limit that depends on the plan, age, city or an option must not be filled in.
POLICIES = [
    ("Bharti AXA, Arogya Sanjeevani", "BHAHLIP2014V011920_2019-2020.pdf/76041573-c868-20cc-0879-dab3d697e982", STANDARD),
    ("Cholamandalam MS, Arogya Sanjeevani", "CHOHLIP20153V011920_2019-2020.pdf/5e80e5c4-575f-6282-a903-41f8484985d3", STANDARD),
    ("IFFCO Tokio, Arogya Sanjeevani", "IFFHLIP20161V011920_2019-2020.pdf/49574392-876a-2071-91e5-a873534a89f8", STANDARD),
    ("Navi, Arogya Sanjeevani", "NAVHLIP20162V011920_2019-2020.pdf/6605b273-9ea6-5797-5285-755166ea77c3", STANDARD),
    ("Royal Sundaram, Arogya Sanjeevani", "RSAHLGP21542V012021_2020-2021.pdf/cf3b91fa-f7ea-563e-6d3c-21ebb034ae1e", STANDARD),
    ("SBI General, Arogya Sanjeevani", "SBIHLIP20180V011920_2019-2020.pdf/2de1fc0b-c744-58c9-289d-4b45fa29113a", STANDARD),
    ("Star Health, Arogya Sanjeevani", "SHAHLIP22027V032122_HEALTH2049.pdf/f4d863fa-cd41-e55d-d747-d2ff2d88d060", STANDARD),
    ("Bajaj Allianz, Health Guard", "BAJHLIP21227V042021_2020-2021.pdf/64022b8d-b6cc-2e14-1951-4078c1044501", {"room_scope": "associated"}),
    ("CignaTTK, ProHealth", "CignaTTK+ProHealth+Insurance_Policy+Wording_2015-2016.pdf/d55f9494-fcca-bea5-6644-e7a8400fd4e8", {"room_scope": "associated"}),
    ("HDFC ERGO, group policy", "HDHHGP21544V012021_HEALTH2025.pdf/4131738c-fca5-bf2f-f689-8d86759c92a1", {}),      # the room rule stands inside an option
    ("ICICI Lombard, group policy", "ICIHLGP21601V012021_2020-2021.pdf/2484e655-f13b-4846-f682-621523791938", {"room_scope": "associated"}),
    ("SBI General, Arogya Supreme", "SBIHLIP21043V012122_HEALTH2046.pdf/a7ae7064-d08b-718d-e2b0-ed00576693a9", {"room_scope": "associated"}),
    ("Star Health, SHAHLIP21580", "SHAHLIP21580V052021_2020-2021.pdf/5c958698-8b6a-97ee-6e40-ced231001800", {"room_cap": 4000, "room_scope": "associated"}),
    ("Star Health, Cardiac Care Platinum", "SHAHLIP21603V012021_2020-2021.pdf/4b92708a-c8f0-d40c-b1bd-06d6374219d3", {"room_scope": "associated"}),
    ("Tata AIG, Group MediCare", "TATHLGP21248V022021_2020-2021.pdf/c58e9d19-2435-7527-8209-40d27704bbfb", {"room_scope": "associated"}),
    ("New India, Mediclaim", "NIAHLIP21277V042021_2020-2021.pdf/31273485-8a70-a74c-04be-e4847c286349", {"room_cap_pct": 1, "icu_cap_pct": 2, "room_scope": "all"}),
    ("New India, Floater Mediclaim", "NIA_NewIndiaFloaterMediclaimPolicy_2017-2018.pdf/6a8ae87d-ef2d-c09b-50b6-583085e053d4", {"room_cap_pct": 1, "icu_cap_pct": 2, "room_scope": "all"}),
    ("National, NICHLIP21219", "NICHLIP21219V022021_2020-2021.pdf/d3e6993e-ca90-adc0-5697-7511d657d723", {"room_cap_pct": 1, "icu_cap_pct": 2}),
    ("Oriental, Happy Family Floater", "OICHLIP445V032021_2020-2021.pdf/66e8156e-9055-31a7-9f95-c7339d0682c1", {"room_scope": "associated"}),
    ("Oriental, OICHLIP446", "OICHLIP446V032021_2020-2021.pdf/1ac1b9f5-a128-ed90-2bb3-5dbab9cefd59", {"room_cap_pct": 1, "icu_cap_pct": 2, "room_scope": "associated"}),
    ("Reliance, Health Gain", "RELHLIP22229V032122.pdf/eb32b89f-7f14-d8f6-344b-ab7e7a321a89", {"room_scope": "associated"}),
    ("United India, UNIHLIP23006", "UNIHLIP23006V032223.pdf/a78a1bbf-533e-247a-b9a0-136768029158", {}),
    ("Universal Sompo, Individual", "USGIC-CSCIndividualHealthInsurance_2017-2018.pdf/d0a545ec-0494-b0cf-cbb8-a93a6cf907e3", {"room_cap_pct": 1, "icu_cap_pct": 2}),
]
# The last eight were first read after the reader was written. That first score is the fair one, so it is kept here.
FIRST_LOOK = {"policies": 8, "rules": 15, "rules_found": 12, "wrong_rules": 7, "before": {"rules_found": 10, "wrong_rules": 12, "crashed": 2}}
FIELDS = ("sum_insured", "room_cap", "room_cap_pct", "icu_cap", "icu_cap_pct", "copay_pct", "deductible", "sublimit", "room_scope")
cache = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".cache/policies"
cache.mkdir(parents=True, exist_ok=True)
found = wanted = extra = perfect = 0
t0 = time.time()
for name, path, want in POLICIES:
    f = cache / path.split("/")[0]
    if not f.exists():
        req = urllib.request.Request(BASE + path + "?download=true", headers={"User-Agent": "Mozilla/5.0"})
        f.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    plain, cols = aspects.pages(f.read_bytes())
    got = policydoc.read("\n\n".join(cols), plain="\n\n".join(plain))["terms"]
    got = {k: v["value"] for k, v in got.items() if k in FIELDS and v["value"] is not None}
    ok, wrong = sum(got.get(k) == v for k, v in want.items()), {k: v for k, v in got.items() if want.get(k) != v}
    found += ok; wanted += len(want); extra += len(wrong); perfect += ok == len(want) and not wrong
    print(f"{name:40} {ok}/{len(want)}", "wrong or not for everyone: " + str(wrong) if wrong else "", {k: v for k, v in want.items() if k not in got} or "", flush=True)
res = {"policies": len(POLICIES), "rules": wanted, "rules_found": found, "wrong_rules": extra, "policies_perfect": perfect, "seconds_per_policy": round((time.time() - t0) / len(POLICIES), 1), "first_look": FIRST_LOOK}
(ROOT / "results/policies.json").write_text(json.dumps(res, indent=1))
print(res)
