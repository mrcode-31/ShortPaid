"""HTTP API and static web app."""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import DateTime, String, Text, create_engine, delete, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from . import aspects, compare, evidence, explain, layout, llm, minilm, policydoc, port, rag, report, rulebook, search
from .classify import LineClassifier
from .domain import BillLine, Cat, Claim, Policy
from .engine import Rule, calculate, rule_for
from .infer import infer

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 15 * 1024 * 1024
KEEP_DAYS = 30
if minilm.missing():
    logging.getLogger("uvicorn.error").warning("Model files not found: %s. The app runs, but reads bills and policies worse.", ", ".join(minilm.missing()))


class Base(DeclarativeBase):
    pass


class Case(Base):
    __tablename__ = "cases"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    created: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    claim: Mapped[str] = mapped_column(Text)


@lru_cache
def db():
    e = create_engine(os.environ.get("DATABASE_URL", f"sqlite:///{ROOT / 'shortpaid.db'}"), pool_pre_ping=True)
    Base.metadata.create_all(e)
    return e


@lru_cache
def classifier():
    return LineClassifier()


@lru_cache
def tagger():
    return layout.LayoutTagger()


@lru_cache
def index():
    small = minilm.Reranker("reranker") if (minilm.MODELS / "reranker/model.onnx").exists() else None
    large = minilm.Reranker("ranker") if (minilm.MODELS / "ranker/model.onnx").exists() else None
    return rag.Index(minilm.Embedder(), rerank=small, ranker=large)


@lru_cache
def model():
    return llm.default()


@asynccontextmanager
async def lifespan(_):
    await run_in_threadpool(lambda: (db(), classifier(), index()))
    yield


app = FastAPI(title="ShortPaid", lifespan=lifespan)


@app.exception_handler(ValueError)
async def bad_value(_: Request, e: ValueError):
    return JSONResponse({"detail": str(e)}, 422)


class AuditIn(BaseModel):
    claim: Claim
    insurer: str | None = Field(default=None, max_length=80)
    clauses: list[str] = Field(default=[], max_length=20)


def audit(x: AuditIn):
    c = x.claim
    classifier().label(c.lines)
    r = infer(c)
    r["headline"] = {k: explain.headline(r, k) for k in ("en", "hi")}
    r["advice"] = {k: explain.advice(r, k) for k in ("en", "hi")}
    for e in r["explanations"]:
        q = dict(e["rule"])
        q["sum_insured"] = q["sum_insured"] or float("inf")
        d = e["dropped_line"]
        e["text_hi"] = explain.reason_hi(Rule(**q), c.policy, None if d is None else c.lines[d].description)
    r["documents"] = supporting(r, c, x.insurer)
    r["disputes"] = index().similar_disputes(dispute_query(r))
    r["lines"] = [m.model_dump() for m in c.lines]
    return r


def dispute_query(r):
    if not r["explanations"] or r["p_unexplained"] > .5:
        return "insurer gave no reasons for the deduction, unexplained deduction"
    e = r["explanations"][0]
    q, out = e["rule"], []
    if q["room"] in ("all", "everything"):
        out.append("proportionate deduction applied to medicines and tests as well as room rent")
    elif q["room"] != "none":
        out.append("room rent cap and proportionate deduction above entitled room")
    if q["nursing_in_cap"]:
        out.append("nursing charges added to room rent ratio")
    if q["copay"]:
        out.append("co-payment deducted")
    if q["no_consumables"]:
        out.append("consumables PPE deducted")
    if e["dropped_line"] is not None:
        out.append("one item deducted without justification")
    return ", ".join(out) or "deduction for non-payable items"


def supporting(r, c: Claim, insurer):
    ix, on, ids = index(), c.policy_start, []
    if r["basis"].get("source_id"):
        ids.append(r["basis"]["source_id"])
    if rulebook.protection_in_force(on, c.policy.filed_on) and c.policy.room_cap_rupees:
        ids += ["irdai-2020-proportionate", "irdai-2020-differential"]
        if any(x["category"] == "icu" for x in r["fair_calculation"]["lines"]):
            ids.append("irdai-2020-icu")
    # Claim handling follows the date of the claim, not of the policy.
    if (c.admitted_on or date.today()) >= rulebook.MASTER_CIRCULAR and r["verdict"].startswith("underpaid"):
        ids += ["irdai-2024-partial", "irdai-2024-grievance"]
    if insurer and "new india" in insurer.lower() and on and on >= date(2024, 10, 1):
        ids.append("nia-ame")
    if r["verdict"].startswith("underpaid"):
        ids.append("ombudsman-who")
    return [rag._cite(ix.by_id[i]) for i in dict.fromkeys(ids)]


async def body(f: UploadFile):
    data = await f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    if not data:
        raise HTTPException(422, "The file is empty.")
    return data


@app.post("/api/read-bill")
async def read_bill(file: UploadFile = File()):
    data = await body(file)

    def work():
        rows, info = layout.read_bill(data, tagger=tagger())
        lines = [BillLine(description=r["desc"][:200], amount=round(r["amount"], 2), qty=r["qty"], section=r.get("section")) for r in rows]
        classifier().label(lines)
        need = []
        for i, m in enumerate(lines):
            if m.qty == 1 and max(m.probs, key=m.probs.get) in (Cat.ROOM, Cat.ICU):
                days = re.search(r"(\d{1,2})\s*(?:days?|nights?|d\b)|\bx\s*(\d{1,2})\b", m.description, re.I)
                m.qty = float((days.group(1) or days.group(2)) if days else 1) or 1.0
                if m.qty == 1:
                    need.append(i)
        return {"lines": [m.model_dump() for m in lines], "check": info, "days_needed": need}
    try:
        out = await run_in_threadpool(work)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(422, "We could not open this file. Use a PDF, JPG or PNG that is not password protected.") from e
    if not out["lines"]:
        raise HTTPException(422, "We found no bill lines in this file. Try a clearer copy, or type the lines in.")
    return out


class WordingIn(BaseModel):
    text: str = Field(min_length=10, max_length=60000)


def read_terms(text, plain=None):
    return policydoc.read(text, model(), plain=plain)


@app.post("/api/read-policy-text")
def read_policy_text(x: WordingIn):
    return read_terms(x.text)


@app.post("/api/read-policy")
async def read_policy(file: UploadFile = File()):
    data = await body(file)

    try:
        plain, cols = ("\n\n".join(x) for x in await run_in_threadpool(aspects.pages, data))
    except Exception as e:
        raise HTTPException(422, "We could not open this policy. Use a PDF that is not password protected.") from e
    if len(plain.strip()) < 50:
        raise HTTPException(422, "This PDF has no readable text. Paste the room rent and co-payment clauses instead.")
    return await run_in_threadpool(read_terms, cols, plain)


def profile(data: bytes, name: str) -> dict:
    """Everything the app can read from one policy: payment rules, waits, benefits, deadlines, and clauses to search."""
    plain, cols = aspects.pages(data)
    text = "\n\n".join(plain)
    if len(text.strip()) < 200:
        raise HTTPException(422, "This PDF has no readable text. It may be a scan. Ask the insurer for the original PDF.")
    r = read_terms("\n\n".join(cols), text)
    if r["insurer"] and re.search(r"\d{5}|^(?:policy|document|download|scan)\b", name, re.I):
        name = r["insurer"]                                          # a file name full of digits tells nobody which policy it is
    fields = {k: v["value"] for k, v in r["terms"].items() if k in Policy.model_fields and v["value"] is not None}
    policy = Policy(**{"sum_insured": 500000, **fields, "name": name[:60]})
    return {**r, "policy": policy.model_dump(mode="json"), "aspects": aspects.read(cols), "clauses": aspects.passages(cols), "pages": len(plain), "example": False}


@app.post("/api/policy")
async def policy_profile(file: UploadFile = File()):
    data = await body(file)
    name = re.sub(r"[_\s-]+", " ", Path(file.filename or "Policy").stem).strip() or "Policy"
    try:
        return await run_in_threadpool(profile, data, name)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(422, "We could not open this policy. Use a PDF that is not password protected.") from e


@lru_cache
def example_profiles():
    """The made-up policies in data/examples, read by the same code as an upload."""
    out = []
    for f in sorted((ROOT / "data" / "examples").glob("*.pdf")):
        out.append({**profile(f.read_bytes(), f.stem.split("-", 1)[-1].replace("-", " ").capitalize()), "example": True, "file": f.name})
    return out


@app.get("/api/example-policies")
def example_policies():
    return example_profiles()


@app.get("/api/example-policies/{name}")
def example_policy_pdf(name: str):
    f = next((f for f in (ROOT / "data" / "examples").glob("*.pdf") if f.name == name), None)
    if not f:
        raise HTTPException(404, "There is no example with this name.")
    return Response(f.read_bytes(), media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{f.name}"'})


class CompareIn(BaseModel):
    policies: list[compare.Read] = Field(min_length=1, max_length=5)
    held_months: int = Field(default=48, ge=0, le=600)
    lines: list[BillLine] | None = Field(default=None, max_length=400)


def compared(x: CompareIn):
    own = classifier().label([m.model_copy() for m in x.lines]) if x.lines else None
    return compare.compare(x.policies, x.held_months, own)


@app.post("/api/compare")
def compare_route(x: CompareIn):
    return compared(x)


@app.post("/api/compare-pdf")
def compare_pdf(x: CompareIn):
    return Response(report.pdf(compared(x), x.held_months), media_type="application/pdf", headers={"Content-Disposition": 'attachment; filename="policy-comparison.pdf"'})


@app.post("/api/port")
def port_route(x: port.PortIn):
    return port.plan(x)


class Clause(BaseModel):
    page: int
    text: str = Field(max_length=1600)


class SearchIn(BaseModel):
    question: str = Field(min_length=3, max_length=400)
    policies: list[tuple[str, list[Clause]]] = Field(min_length=1, max_length=5)


@app.post("/api/ask-policies")
def ask_policies(x: SearchIn):
    ix = index()
    return {"answers": search.ask(x.question, [(n, [c.model_dump() for c in cs[:500]]) for n, cs in x.policies], ix.embed, ix.rerank, topics=ix.topics, ranker=ix.ranker, llm=model())}


class LabelIn(BaseModel):
    lines: list[BillLine] = Field(max_length=400)


@app.post("/api/label")
def label(x: LabelIn):
    return {"lines": [m.model_dump() for m in classifier().label(x.lines)]}


@app.post("/api/audit")
def audit_route(x: AuditIn):
    return audit(x)


class SimulateIn(BaseModel):
    lines: list[BillLine] = Field(min_length=1, max_length=400)
    policies: list[Policy] = Field(min_length=1, max_length=5)
    policy_start: date | None = None
    room_rent: float | None = Field(default=None, gt=0, description="replace the daily room rent")


@app.post("/api/simulate")
def simulate(x: SimulateIn):
    """The same bill under each policy. room_rent moves only the room charge; hospitals may also change other prices."""
    lines = classifier().label([m.model_copy() for m in x.lines])
    room = [m for m in lines if max(m.probs, key=m.probs.get) == Cat.ROOM]
    if x.room_rent:
        for m in room:
            m.amount = x.room_rent * m.qty
    billed, out = sum(m.amount for m in lines), []
    for p in x.policies:
        scope = rulebook.room_scope(p, x.policy_start).scope
        res = calculate(Claim(policy=p, lines=lines, paid=0), rule_for(p, scope))
        out.append({"name": p.name, "pays": res["payable"], "you_pay": round(billed - res["payable"], 2)})
    days = sum(m.qty for m in room)
    return {"billed": round(billed, 2), "room_rent": round(sum(m.amount for m in room) / days) if days else None, "results": out}


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=600)
    on: date | None = None
    insurer: str | None = Field(default=None, max_length=80)


@app.post("/api/ask")
def ask(x: AskIn):
    r = index().answer(x.question, x.on or date.today(), x.insurer, model())
    r["hits"] = [rag._cite(h) for h in r["hits"]]
    return r


@app.post("/api/evidence")
def evidence_pdf(x: AuditIn):
    r = audit(x)
    docs = r["documents"] + [rag._cite(d) for d in r["disputes"][:4]]
    data = evidence.pdf(r, docs, x.clauses, x.insurer, claim_date=x.claim.admitted_on)
    return Response(data, media_type="application/pdf", headers={"Content-Disposition": 'attachment; filename="shortpaid-evidence.pdf"'})


@app.post("/api/cases", status_code=201)
def save_case(x: AuditIn):
    """Stored only when the user asks. The random id is the only way back to it, and it expires."""
    now, cid = datetime.now(UTC), secrets.token_urlsafe(24)
    with Session(db()) as s:
        s.execute(delete(Case).where(Case.created < now - timedelta(days=KEEP_DAYS)))
        s.add(Case(id=cid, created=now, claim=x.model_dump_json()))
        s.commit()
    return {"id": cid, "days": KEEP_DAYS}


@app.get("/api/cases/{cid}")
def load_case(cid: str):
    with Session(db()) as s:
        c = s.scalar(select(Case).where(Case.id == cid, Case.created >= datetime.now(UTC) - timedelta(days=KEEP_DAYS)))
        if not c:
            raise HTTPException(404, "This saved claim does not exist or has expired.")
        return json.loads(c.claim)


@app.delete("/api/cases/{cid}", status_code=204)
def drop_case(cid: str):
    with Session(db()) as s:
        s.execute(delete(Case).where(Case.id == cid))
        s.commit()


@app.get("/api/samples")
def samples():
    return json.loads((ROOT / "data" / "samples.json").read_text())


@app.get("/api/results")
def results():
    return {p.stem: json.loads(p.read_text()) for p in sorted((ROOT / "results").glob("*.json"))}


@app.get("/api/health")
def health():
    return {"ok": True, "language_model": model().name if model() else None, "missing_models": minilm.missing()}


if (ROOT / "web" / "out").exists():
    app.mount("/", StaticFiles(directory=ROOT / "web" / "out", html=True))
