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
6. **Explain and dispute.** Date-aware search finds the rule that applied at the time, and a cross-encoder reranks the results. The app refuses when it has no source. The evidence pack is a PDF with the calculation and a draft letter, in English or Hindi.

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

**Finding wrong deductions.** 200 generated claims, 108 with a planted error and 92 settled correctly.
"Unfamiliar item names" uses wording the classifier never saw, and is the better guide to real use.

| Version | Average rupee error | Wrong cuts caught | False flags | Right reason | Range holds the truth |
|---|---|---|---|---|---|
| full system | ₹704 | 87% | 0% | 83% | 99% |
| full system, unfamiliar item names | ₹2,664 | 85% | 9% | 64% | 88% |
| without guided search | ₹548 | 87% | 0% | 86% | 98% |
| without guided search, unfamiliar item names | ₹2,707 | 91% | 18% | 69% | 80% |
| true categories given | ₹0 | 100% | 0% | 96% | 100% |
| without calibration | ₹329 | 98% | 0% | 94% | 98% |
| without calibration, unfamiliar item names | ₹2,666 | 92% | 20% | 68% | 81% |
| hard labels (no uncertainty) | ₹1,013 | 99% | 4% | 86% | 92% |
| keyword categories | ₹8,890 | 97% | 79% | 23% | 14% |
| without 'unexplained' option | ₹1,036 | 85% | 0% | 62% | 98% |
| always assume cut-everything | ₹1,013 | 99% | 4% | 7% | 92% |

With familiar names, calibration and guided search slightly hurt. They are kept because with unfamiliar names each one roughly halves false flags.
With perfect line sorting the rule is almost always found, so the classifier is the part to improve next.

**Compared with asking a language model.** The same 20 claims, given to qwen2.5-3b in one prompt. It is a small model that runs on a laptop.
A frontier model would probably do much better and has not been tested.

| Method | Average rupee error | Wrong cuts caught | False flags |
|---|---|---|---|
| Language model alone | ₹40,789 | 100% | 100% |
| ShortPaid | ₹2,293 | 100% | 0% |

**Sorting bill lines.** 151 hand-written lines, separate from the training generator.

| Model | Accuracy | Macro F1 | Calibration error |
|---|---|---|---|
| keyword rules | 61% | 0.68 | 37.3% |
| tf-idf + logistic regression | 79% | 0.83 | 5.2% |
| fine-tuned MiniLM, uncalibrated | 85% | 0.88 | 6.7% |
| fine-tuned MiniLM, calibrated | 85% | 0.88 | 3.9% |

**Reading bills.** Rendered bills, some in layouts held out from training.

| Bills | Method | Lines found | Lines correct |
|---|---|---|---|
| digital, unseen layouts | text heuristic | 90% | 85% |
| digital, unseen layouts | layout model | 98% | 98% |
| digital, unseen layouts | LayoutLMv3 (comparison) | 100% | 100% |
| digital, familiar layouts | text heuristic | 88% | 83% |
| digital, familiar layouts | layout model | 99% | 99% |
| digital, familiar layouts | LayoutLMv3 (comparison) | 100% | 100% |
| scanned, unseen layouts | layout model | 75% | 84% |
| scanned, unseen layouts | LayoutLMv3 (comparison) | 77% | 77% |

LayoutLMv3 is 125 million parameters against 24 million here, and both trained for 25 minutes on the same bills. It is better on clean PDFs.
The app keeps the small model because LayoutLMv3's licence does not allow commercial use and it needs PyTorch to run. On scans both are held back by the text recognition step.

**Policy clauses.** Share of clauses where every field was exactly right.

| Method | New phrasing (60) | Hard clauses (15) |
|---|---|---|
| Hand-written patterns | 18% | 87% |
| Qwen3 0.6B, 12 examples in the prompt | 7% | 13% |
| Qwen3 0.6B, LoRA fine-tuned | 52% | 33% |
| Qwen2.5 3B with tests and repair (first 30 only) | 53% | 67% |
| Qwen2.5 3B with tests and repair, patterns fill gaps (first 30 only) | 57% | 80% |

The hard clauses are typical policy sentences with traps. A bug found on them was fixed, so the 3B rows on that column are a little optimistic.
The app uses the last method when a language model is on, shows the quote behind each field, and asks you to confirm it.

**Finding the right rule.** 12 fresh questions, written before the search was tried on them, and 28 that were used for tuning.

| Search | Right first, fresh | Right first, tuned | Out-of-date or wrong-insurer result in top 3, tuned |
|---|---|---|---|
| keyword only | 83% | 79% | 0% |
| vector only | 67% | 71% | 0% |
| hybrid | 83% | 79% | 0% |
| hybrid + reranker | 92% | 86% | 0% |
| hybrid + reranker, no date filter | 92% | 86% | 21% |

For questions the library cannot answer, the app should refuse.

| Version | Refused, fresh (4) | Refused, tuned (9) |
|---|---|---|
| full system | 100% | 89% |
| without reranker | 100% | 56% |
| without any check | 0% | 0% |

These sets are small, so one question moves a fresh score by 8 points.

## Limits

- **No real bills were used.** Claims, bills and errors are generated. Real accuracy is unknown until it is tried on real, consented, anonymised documents.
- The rules library (`data/corpus.jsonl`) has 71 entries: summaries with short quotes, each linked to its source. The 2020 IRDAI circular and the Ombudsman award figures were checked against the original documents. The 2024 circulars were read from copies on third-party sites. Check the original before relying on it.
- The awards were picked because they concern room rent, proportionate cuts, co-pay or non-payable items. They are examples, not odds of winning.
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

all-MiniLM-L6-v2, ms-marco-MiniLM-L6-v2 and Qwen3 0.6B: Apache 2.0. LayoutLMv3 (comparison only, not shipped): CC BY-NC-SA 4.0. Qwen2.5 3B: Qwen Research Licence, which is non-commercial.
Medicine names: junioralive/Indian-Medicine-Dataset, MIT.
