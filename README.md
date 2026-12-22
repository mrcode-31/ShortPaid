# ShortPaid

Indian health insurers often pay less than the hospital bill, and the settlement letter rarely says which rule they used.
ShortPaid works out that hidden rule from the amount paid, checks it against the policy and the rules in force on that date,
and shows how much looks wrongly deducted.

![Checking a claim](docs/check.png)

## How it works

1. **Read the bill.** A small layout transformer (MiniLM plus 2-D position embeddings) finds item, quantity and amount on each row. The lines are checked against the printed total. Scans go through RapidOCR first.
2. **Sort each line** into room, ICU, nursing, doctors, theatre, medicines, consumables, tests, implants, non-medical or other. This is a fine-tuned MiniLM that reports a calibrated probability, not only a label.
3. **Read the policy.** Clauses become rule fields (room limit, co-pay, deductible and so on). Every field must quote its source text and pass generated tests. If a test fails, the model gets the failure back and tries again.
4. **Infer the insurer's rule.** Every plausible rule is run through an exact calculator over many possible line sortings. Bayes' rule scores each one by how close it lands to the amount paid. One option is always "no known rule explains this".
5. **Ask one useful question** when the answer is unclear, chosen by how much it would narrow the rupee range.
6. **Explain and dispute.** Date-aware search finds the rule that applied at the time. The app refuses when it has no source. The evidence pack is a PDF with the calculation and a draft letter, in English or Hindi.

"Compare policies" runs the same bill through several policies.

## Run it

```bash
export POSTGRES_PASSWORD=choose-one
docker compose up --build            # http://localhost:8000
```

Without Docker:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt      # WeasyPrint also needs Pango: apt install libpango-1.0-0 libpangoft2-1.0-0
(cd web && npm ci && npx next build)
uvicorn shortpaid.api:app --port 8000   # SQLite unless DATABASE_URL is set
```

The trained models are in `models/`. To rebuild them: `pip install -r requirements-train.txt`, `python scripts/get_encoder.py`,
then `scripts/train_classifier.py` and `scripts/train_layout.py`.

### Language model (optional)

Everything above works without one. Clause reading then uses hand-written patterns, and answers are quoted directly from the sources.

| `SHORTPAID_LLM` | What it uses |
|---|---|
| `none` | Patterns and quotes only |
| `local` | Qwen2.5 3B on your CPU. Put a GGUF file at `models/qwen2.5-3b/model.gguf` and `pip install llama-cpp-python` |
| `claude` | Claude Opus 5.6. This adapter is written but **has not been run against the live API** |

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Names, phone numbers, emails and ID numbers are masked before text goes to a model. Claude Opus 5.6 requires 30-day data retention.

## Results

<!-- results -->

## Limits

- **No real bills were used.** Claims, bills and errors are generated. Real accuracy is unknown until it is tried on real, consented, anonymised documents.
- The legal text in `data/corpus.jsonl` is mostly paraphrase with short quotes, taken from the sources linked in each entry. Some links are secondary sources. Check the original before relying on it.
- Policy porting is not built.
- This is an estimate, not legal advice.

## Layout

| Path | Contents |
|---|---|
| `shortpaid/engine.py`, `infer.py` | Exact calculator and hidden-rule inference |
| `shortpaid/classify.py`, `layout.py` | The two trained models |
| `shortpaid/clauses.py`, `rag.py`, `llm.py` | Clause extraction, search with citations, model adapters |
| `shortpaid/api.py`, `web/` | FastAPI service and Next.js app |
| `scripts/` | Data generation, training and every benchmark above |
| `tests/` | 36 tests, including property tests on the calculator |

`.github/workflows/ci.yml` runs the tests, the web build and a rule-inference benchmark that fails if accuracy drops.

## Deploying to AWS

Not deployed yet. The image is one stateless container, so ECS Fargate (2 vCPU, 4 GB) behind a load balancer with RDS PostgreSQL
is enough. Push the image to ECR, set `DATABASE_URL` from Secrets Manager, and use `/api/health` as the health check.
Saved cases expire after 30 days.

## Licences of what it builds on

all-MiniLM-L6-v2 and Qwen3 0.6B: Apache 2.0. Qwen2.5 3B: Qwen Research Licence, which is non-commercial.
Medicine names: junioralive/Indian-Medicine-Dataset, MIT.
