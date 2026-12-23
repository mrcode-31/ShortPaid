import json
from datetime import date

import pytest
from fastapi.testclient import TestClient

from shortpaid import api, clauses, layout, llm, rag


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ["DATABASE_URL"] = f"sqlite:///{tmp_path_factory.mktemp('db')}/t.db"
    os.environ["SHORTPAID_LLM"] = "none"
    for f in (api.db, api.model):
        f.cache_clear()
    with TestClient(api.app) as c:
        yield c


@pytest.fixture(scope="module")
def samples(client):
    return {s["id"]: s for s in client.get("/api/samples").json()}


def body(s):
    return {"claim": s["claim"], "insurer": s["insurer"], "clauses": s["clauses"]}


@pytest.mark.parametrize("sid,verdict,words", [("whole-bill", "underpaid", "including medicines"), ("fair", "insurer_correct", ""),
                                               ("copay", "underpaid", "10% co-pay"), ("mystery", "underpaid_unexplained", "")])
def test_samples(client, samples, sid, verdict, words):
    r = client.post("/api/audit", json=body(samples[sid])).json()
    assert r["verdict"] == verdict
    if words:
        assert words in r["explanations"][0]["text"]
    assert any(d["outcome"] == "lost" for d in r["disputes"])
    assert r["headline"]["hi"] != r["headline"]["en"]


def test_superseded_rule_is_not_cited_for_later_policy(client, samples):
    ids = [d["id"] for d in client.post("/api/audit", json=body(samples["mystery"])).json()["documents"]]
    assert not any(i.startswith("irdai-2020") for i in ids)
    old = [d["id"] for d in client.post("/api/audit", json=body(samples["whole-bill"])).json()["documents"]]
    assert "irdai-2020-proportionate" in old


def test_evidence_pdf(client, samples):
    r = client.post("/api/evidence", json=body(samples["whole-bill"]))
    assert r.status_code == 200 and r.content[:4] == b"%PDF"


def test_save_load_delete(client, samples):
    cid = client.post("/api/cases", json=body(samples["fair"])).json()["id"]
    assert client.get(f"/api/cases/{cid}").json()["claim"]["paid"] == samples["fair"]["claim"]["paid"]
    assert client.delete(f"/api/cases/{cid}").status_code == 204
    assert client.get(f"/api/cases/{cid}").status_code == 404


def test_simulate_matches_plan_table(client):
    k = lambda d, a, c, q=1: {"description": d, "amount": a, "qty": q, "probs": {c: 1}, "confirmed": True}  # noqa: E731
    ls = [k("Room", 32000, "room", 4), k("Surgeon", 80000, "professional"), k("Medicines", 60000, "pharmacy")]
    pol = [{"name": "A", "sum_insured": 5e5, "room_cap": 5000, "room_scope": "associated"}, {"name": "B", "sum_insured": 5e5, "copay_pct": 10}, {"name": "C", "sum_insured": 5e5}]
    r = client.post("/api/simulate", json={"lines": ls, "policies": pol}).json()
    assert [x["pays"] for x in r["results"]] == [130000, 154800, 172000]


@pytest.mark.parametrize("data", [b"", b"not a pdf", b"%PDF-1.4 broken"])
def test_bad_files(client, data):
    assert client.post("/api/read-bill", files={"file": ("x.pdf", data)}).status_code == 422


def test_bad_claims(client, samples):
    c = json.loads(json.dumps(samples["fair"]["claim"]))
    for change in ({"paid": 1e9}, {"lines": []}, {"paid": -5}):
        assert client.post("/api/audit", json={"claim": c | change}).status_code == 422


def test_read_generated_bill(client, tmp_path):
    import random

    from shortpaid import billgen, synth
    r = random.Random(3)
    bill = synth.make_bill(r, synth.Hospital(3), synth.make_policy(r))
    pages, total = billgen.draw(bill, r)
    billgen.to_pdf(pages, tmp_path / "b.pdf")
    out = client.post("/api/read-bill", files={"file": ("b.pdf", (tmp_path / "b.pdf").read_bytes())}).json()
    assert sum(x["amount"] for x in out["lines"]) == pytest.approx(total, rel=.05)


def test_reconcile():
    rows = [{"desc": "a", "amount": 1800., "qty": 3, "rate": 100.}, {"desc": "b", "amount": 50., "qty": None, "rate": None}]
    fixed, info = layout.reconcile(rows, 350)
    assert fixed[0]["amount"] == 300 and info["fixes"][0]["why"] == "quantity × rate"
    _, info = layout.reconcile([{"desc": "a", "amount": 180.}, {"desc": "b", "amount": 50.}], 150)
    assert not info["matches"] and info["suggestions"][0][0]["to"] == 100


class Fake:
    name = "fake"

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def json(self, system, messages, schema):
        self.seen.append(messages)
        return self.replies.pop(0)


def test_clause_repair_loop_and_redaction():
    src = "Insured name: Asha Rao\nRoom rent up to 1% of the Sum Insured per day. Phone 9876543210"
    bad = {"terms": [{"field": "room_cap", "value": "1", "quote": "Room rent up to 1% of the Sum Insured per day"}, {"field": "copay_pct", "value": "20", "quote": "20% co-pay on all claims"}]}
    good = {"terms": [{"field": "room_cap_pct", "value": "1", "quote": "Room rent up to 1% of the Sum Insured per day"}]}
    m, trace = Fake(bad, good), []
    out = clauses.extract(src, m, trace=trace)
    assert out == {"room_cap_pct": {"value": 1.0, "quote": "Room rent up to 1% of the Sum Insured per day"}}
    assert trace[0]["accepted"] == 1 and len(trace[0]["rejected"]) == 1 and "failed testing" in m.seen[1][-1]["content"]
    sent = m.seen[0][-1]["content"]
    assert "Asha" not in sent and "9876543210" not in sent


def test_unsupported_answers_are_refused(client):
    ix, on = api.index(), date(2025, 3, 1)
    q = "Do I get interest if my claim is paid late?"
    ok = ix.answer(q, on, llm=Fake({"answerable": True, "answer": "Yes, interest is due at the bank rate plus 2 percent if payment is delayed.", "source_ids": ["irdai-2024-interest"]}))
    assert not ok["refused"]
    assert ix.answer(q, on, llm=Fake({"answerable": True, "answer": "Yes, interest is due at 18 percent.", "source_ids": ["irdai-2024-interest"]}))["refused"]
    assert ix.answer(q, on, llm=Fake({"answerable": True, "answer": "Yes, you get interest.", "source_ids": ["made-up"]}))["refused"]


def test_no_expired_rule_is_ever_retrieved(client):
    ix = api.index()
    for d in (date(2019, 1, 1), date(2022, 1, 1), date(2025, 1, 1)):
        for h in ix.search("proportionate deduction medicines diagnostics", d, k=46):
            assert not h["effective_from"] or h["effective_from"] <= d.isoformat()
            assert not h["effective_to"] or h["effective_to"] >= d.isoformat()


def test_redact():
    assert llm.redact("PAN ABCDE1234F mail a@b.co UHID: 12345") == "PAN [PAN] mail [EMAIL] UHID [ID]"


def test_numbers():
    assert clauses.numbers("Rs. 1,50,000 or 2.5%") == {150000.0, 2.5}
    assert rag.toks("co-pay") == ["copay"]


# ---------- comparing and switching policies ----------
@pytest.fixture(scope="module")
def policies(client):
    return client.get("/api/example-policies").json()


def _sent(p):
    return {k: p[k] for k in ("policy", "terms", "aspects", "limits", "sometimes", "room_by_category", "insurer", "starts") if k in p}


def test_policy_upload_matches_the_example(client, policies):
    name = next(iter(sorted(p.name for p in (api.ROOT / "data" / "examples").glob("*.pdf"))))
    pdf = client.get(f"/api/example-policies/{name}")
    assert pdf.content[:4] == b"%PDF"
    r = client.post("/api/policy", files={"file": (name, pdf.content, "application/pdf")})
    assert r.status_code == 200
    assert r.json()["aspects"] == policies[0]["aspects"]


def test_compare_and_its_pdf(client, policies):
    x = {"policies": [_sent(p) for p in policies], "held_months": 12}
    out = client.post("/api/compare", json=x).json()
    assert len(out["names"]) == 3 and out["differences"] and len(out["stays"]) == 4
    assert client.post("/api/compare-pdf", json=x).content[:4] == b"%PDF"


def test_compare_takes_at_most_five(client, policies):
    assert client.post("/api/compare", json={"policies": [_sent(policies[0])] * 6}).status_code == 422


def test_port_route(client, policies):
    x = {"old": _sent(policies[0]), "new": _sent(policies[2]), "layers": [{"amount": 300000, "since": "2024-04-01"}], "renewal": "2027-04-01"}
    r = client.post("/api/port", json=x)
    assert r.status_code == 200 and r.json()["tranches"][0]["since"] == "2024-04-01"
    assert client.post("/api/port", json={**x, "renewal": "2020-01-01"}).status_code == 422


def test_ask_policies(client, policies):
    r = client.post("/api/ask-policies", json={"question": "Is cataract surgery covered?", "policies": [[p["policy"]["name"], p["clauses"]] for p in policies]})
    assert r.status_code == 200 and [a["name"] for a in r.json()["answers"]] == [p["policy"]["name"] for p in policies]


def test_policy_upload_refuses_junk(client):
    assert client.post("/api/policy", files={"file": ("x.pdf", b"not a pdf", "application/pdf")}).status_code in (400, 415, 422)
    assert client.get("/api/example-policies/..%2F..%2FREADME.md").status_code == 404
