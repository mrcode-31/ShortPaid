# ShortPaid

Indian health insurers often pay less than the hospital bill, and the settlement letter rarely says which rule they used.
ShortPaid works out that hidden rule from the amount paid, checks it against the policy and the rules in force on that date,
and shows how much looks wrongly deducted.

![Checking a claim](docs/check.png)

## How it works

1. **Read the bill.** A small layout transformer (MiniLM plus 2-D position embeddings) finds item, quantity and amount on each row. The lines are checked against the printed total. Scans go through RapidOCR first.
2. **Sort each line** into room, ICU, nursing, doctors, theatre, medicines, consumables, tests, implants, non-medical or other. Two models vote: a fine-tuned MiniLM, which knows what words mean, and a letter-group model, which copes with brand names and misspellings. The bill's own section headings count too. The result is a calibrated probability, not only a label.
3. **Read the policy.** Clauses become rule fields (room limit, co-pay, deductible and so on). Every field must quote its source text and pass generated tests. If a test fails, the model gets the failure back and tries again.
4. **Infer the insurer's rule.** Every plausible rule is run through an exact calculator over many possible line sortings. Bayes' rule scores each one by how close it lands to the amount paid. One option is always "no known rule explains this".
5. **Ask one useful question** when the answer is unclear, chosen by how much it would narrow the rupee range.
6. **Explain and dispute.** Date-aware search finds the rule that applied at the time, and a cross-encoder reranks the results. The app refuses when it has no source. The evidence pack is a PDF with the calculation and a draft letter, in English or Hindi.

The other pages:

- **Compare policies.** Upload up to five policy PDFs. The app reads 26 facts from each, next to the payment rules: waiting periods, benefits, bonus and deadlines. It shows where the policies differ most, what each would pay for the same four hospital stays (and your own bill), and every point side by side with its clause and page. You can ask all of them one question, and download the comparison as a PDF. "Not found" never counts as "not covered".
- **Switch insurer.** Works out what porting keeps: which part of the new cover has finished each waiting period and on which date, what starts again, what a claim after the switch would pay, and when to apply. Each increase in cover runs its own clock. It follows paragraphs 12 and 13 of the IRDAI Master Circular of 29 May 2024.
- **Examples.** Made-up claims and policies, kept apart from your own. The three example policy PDFs are built by `scripts/make_policies.py`.

## Run it

The trained models are too large for git, so they are a [release download](https://github.com/Pratyakshshm/ShortPaid/releases/tag/models-v1) (about 460 MB). Fetch them once after cloning:

```bash
git clone https://github.com/mrcode-31/ShortPaid.git && cd ShortPaid
python scripts/get_models.py
# no Python? docker run --rm -v "${PWD}:/app" -w /app python:3.13-slim python scripts/get_models.py
```

Then start the app:

```bash
export POSTGRES_PASSWORD=choose-one  # PowerShell: $env:POSTGRES_PASSWORD="choose-one"
docker compose up --build            # http://localhost:8000
```

Without Docker, on Python 3.12 (the text recognition package does not support newer versions):

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt      # WeasyPrint also needs Pango: apt install libpango-1.0-0 libpangoft2-1.0-0
(cd web && npm ci && npx next build)
uvicorn shortpaid.api:app --port 8000   # SQLite unless DATABASE_URL is set
```

To train the models yourself instead of downloading them: `pip install -r requirements-train.txt`, `python scripts/get_encoder.py`,
then `scripts/train_classifier.py`, `scripts/train_layout.py`, `scripts/train_clauses.py final`, `scripts/train_verdict.py`, `scripts/train_reranker.py`, `scripts/train_ranker.py` and `scripts/train_search.py`.
`scripts/shrink_models.py` stores the weights of the encoder and the small reranker in half precision, which changes their scores by less than 0.002.

### Language model (optional)

Everything above works without one. A pasted clause is then read with hand-written patterns, a whole policy with those patterns and the trained clause reader, and answers are quoted directly from the sources.
With one, it also picks which of the twelve likeliest clauses answers a question about an uploaded policy. That step has only been tested with a stand-in model, not with a real one.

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

**Whole claims, from upload to answer.** Four sets of 24 invented claims with invented policies and hand-written bills in 22 designs, some scanned or photographed. Almost none of the item names are in the training lists (25 of 315 in the fourth set are).
A claim is right when the verdict is right and any amount is within 2% or ₹100. "Upload only" accepts whatever the app read, without the check it asks for.

| Set | Upload only | Bill lines and policy rules corrected | Line types corrected too | Bills read perfectly |
|---|---|---|---|---|
| First set, before the fixes | 14 of 24 | 19 of 24 | 24 of 24 | 14 of 24 |
| First set, after the fixes | 16 of 24 | 19 of 24 | 24 of 24 | 23 of 24 |
| Second set, before the fixes | 7 of 24 | 19 of 24 | 24 of 24 | 17 of 24 |
| Second set, first run after the fixes (the fair score) | 8 of 24 | 19 of 24 | 24 of 24 | 21 of 24 |
| Second set, after one more fix it led to | 9 of 24 | 19 of 24 | 24 of 24 | 22 of 24 |
| First set, after the policy and sorting work | 22 of 24 | 21 of 24 | 24 of 24 | 24 of 24 |
| Second set, after the policy and sorting work | 22 of 24 | 22 of 24 | 24 of 24 | 24 of 24 |
| Third set, by the version before that work | 7 of 24 | 15 of 24 | 24 of 24 | 20 of 24 |
| Third set, first run (the fair score) | 7 of 24 | 22 of 24 | 24 of 24 | 20 of 24 |
| Third set, after the fixes it led to | 21 of 24 | 22 of 24 | 24 of 24 | 24 of 24 |
| Fourth set, by the version before the clause reader | 4 of 24 | 17 of 24 | 24 of 24 | 10 of 24 |
| Fourth set, first run (the fair score) | 5 of 24 | 17 of 24 | 24 of 24 | 10 of 24 |
| Fourth set, after the fixes it led to | 15 of 24 | 17 of 24 | 24 of 24 | 24 of 24 |

Only a first run is a fair score, because each set was then used to find bugs. The scores after the fixes show the bugs are gone, not how the app will do on the next policy.
The fourth set was made to be hard: every clause and bill design is new. Its first run read 62 of 72 policy rules (the version before the clause reader read 55) but misread half of the bills, mostly by taking a running balance or a rate for the charge.
The app now finds the charge column by arithmetic: quantity times rate, less any discount or plus any tax. On 600 more invented tables with columns in many orders it read all but one without a mistake.
Unfamiliar layouts and wording are still the weak point. Check the bill lines and the policy rules the page shows before relying on a result.

**Finding wrong deductions.** 200 generated claims, 111 with a planted error and 89 settled correctly.
"Unfamiliar item names" uses wording the classifier never saw, and is the better guide to real use.

| Version | Average rupee error | Wrong cuts caught | False flags | Right reason | Range holds the truth |
|---|---|---|---|---|---|
| full system | ₹242 | 96% | 0% | 92% | 100% |
| full system, unfamiliar item names | ₹726 | 92% | 0% | 82% | 97% |
| without guided search | ₹219 | 96% | 0% | 93% | 100% |
| without guided search, unfamiliar item names | ₹833 | 91% | 0% | 86% | 97% |
| true categories given | ₹0 | 100% | 0% | 96% | 100% |
| without calibration | ₹223 | 96% | 0% | 92% | 100% |
| without calibration, unfamiliar item names | ₹754 | 92% | 0% | 82% | 98% |
| hard labels (no uncertainty) | ₹503 | 99% | 2% | 85% | 92% |
| keyword categories | ₹9,319 | 97% | 84% | 22% | 12% |
| without 'unexplained' option | ₹278 | 96% | 0% | 78% | 99% |
| always assume cut-everything | ₹503 | 99% | 2% | 14% | 92% |

With this line sorter, calibration and guided search change little: they cost a few rupees with familiar names and save some with unfamiliar ones.
With perfect line sorting the rule is almost always found.

**Compared with asking a language model.** The same 20 claims, given to qwen2.5-3b in one prompt. It is a small model that runs on a laptop.
A frontier model would probably do much better and has not been tested.

| Method | Average rupee error | Wrong cuts caught | False flags |
|---|---|---|---|
| Language model alone | ₹40,789 | 100% | 100% |
| ShortPaid, before the line sorter was retrained | ₹2,293 | 100% | 0% |

**Sorting bill lines.** 151 hand-written lines, separate from the training generator.

| Model | Accuracy | Macro F1 | Calibration error |
|---|---|---|---|
| keyword rules | 61% | 0.68 | 37.3% |
| tf-idf + logistic regression | 91% | 0.93 | 6.2% |
| fine-tuned MiniLM, uncalibrated | 87% | 0.89 | 7.2% |
| fine-tuned MiniLM, calibrated | 87% | 0.89 | 6.7% |
| both combined, used by the app | 89% | 0.91 | 2.0% |

**Reading bills.** Rendered bills, some in layouts held out from training.

| Bills | Method | Lines found | Lines correct |
|---|---|---|---|
| digital, unseen layouts | text heuristic | 91.0% | 86.1% |
| digital, unseen layouts | layout model | 98.9% | 98.9% |
| digital, unseen layouts | LayoutLMv3 (comparison) | 100.0% | 100.0% |
| digital, familiar layouts | text heuristic | 88.4% | 84.2% |
| digital, familiar layouts | layout model | 100.0% | 100.0% |
| digital, familiar layouts | LayoutLMv3 (comparison) | 100.0% | 100.0% |
| digital, category totals, unseen layouts | text heuristic | 90.3% | 59.5% |
| digital, category totals, unseen layouts | layout model | 99.1% | 99.2% |
| scanned, unseen layouts | layout model | 79.0% | 79.0% |
| scanned, unseen layouts | LayoutLMv3 (comparison) | 80.2% | 80.2% |
| scanned, category totals, unseen layouts | layout model | 88.7% | 88.7% |

LayoutLMv3 is 125 million parameters against 24 million here, and trained for the same 25 minutes. It is better on clean PDFs.
It was not run on the bills with category totals.
The app keeps the small model because LayoutLMv3's licence does not allow commercial use and it needs PyTorch to run. On scans both are held back by the text recognition step.

Bills with category totals print a group's total above its own items, then payments, notes and page numbers. These tests were added after a real bill of that shape was misread. The earlier version got none of the 60 right to the last line, and this one gets 52. Retraining the model on 600 such bills gave no gain, so the fix is in the steps after it.
The model reads the rows, then arithmetic decides which rows repeat others: a row is dropped only if it equals the items beside it, and either the bill then adds up to its printed total or the items are visibly indented under it.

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

**Whole policies.** 23 published wordings from irdai.gov.in, compared with the rules a person finds in them (`scripts/eval_policies.py`). A limit that depends on the plan, age, city or an option counts as wrong if it is filled in.

| Policies | Rules found | Wrong rules filled in |
|---|---|---|
| 8 wordings, first time read | 12 of 15 | 7 |
| The same 8, read by the earlier version | 10 of 15 | 12 |
| All 23, after fixing what they showed | 64 of 65 | 1 |

The first row is the fair estimate for a policy it has not seen. The earlier version also failed with an error on two of the eight.

**Policies kept aside.** 16 more published wordings were never used for training or fixing before this score. Most leave their limits to a schedule, so filling in nothing is usually the right answer.

| Version | Rules found | Wrong rules filled in | Wordings with no mistake |
|---|---|---|---|
| Patterns only | 9 of 10 | 10 | 10 of 16 |
| With the trained clause reader, first look | 9 of 10 | 8 | 10 of 16 |
| After fixing what it showed | 10 of 10 | 3 | 14 of 16 |

The first look is the fair score, and the gain there is small.
**Real policies it had never read.** Published wordings of Indian insurers. The right answers were written down before each run, and the first score is the one that counts, because each group was then used to find mistakes. Close to half have no rule that holds for every buyer, so filling in nothing is right there. The writer of the answers built the app and is not an insurance expert.

| Group | Version | Rules found | Wrong rules filled in | Policies with no mistake |
|---|---|---|---|---|
| 100 policies from irdai.gov.in | the first one tested | 63 of 83 | 35 | 67 of 100 (67%) |
| 97 more | before the fixes | 78 of 85 | 28 | 74 of 97 (76%) |
| The same 97 | after the fixes | 76 of 85 | 17 | 77 of 97 (79%) |
| 100 more, answers sealed first | retrained reader and the learned final decision | 94 of 107 | 7 | 83 of 100 (83%) |
| 60 newer ones from brokers and insurers, answers sealed first | retrained again on everything read before | 73 of 79 | 4 | 52 of 60 (87%) |
| 30 more, mostly unlike any policy read before | after fixing what the 60 showed | 29 of 29 | 6 | 26 of 30 (87%) |
| 9 more, long brochures | after fixing what the 30 showed | 5 of 5 | 4 | 7 of 9 (78%) |

The answers were written by reading the policies before each run, and the counts are the first scores against them. Reading the disputed clauses again showed five mistakes in those answers. Corrected, the sealed 100 stands at 82 instead of 83 and the 60 at 53 instead of 52. Over the last 99 policies that is 86 with no mistake (87%).

The clause reader learned from 965 numbers and 968 room rules labelled by hand in published policies, about 7,464 more labelled quickly, and invented wording.
A second small model (`shortpaid/verdict.py`) then weighs what the patterns, the clause reader and the checks say about each number, and keeps one value per rule or none. It learned from three clause readers that had each never seen a third of the insurers, so it knows how far to trust one on a new insurer.
With insurers kept apart in that way, 560 of the 577 policies read so far come out with no mistake. The hand-written patterns were fixed on those same policies, so that figure is too kind.

**Facts for comparing policies.** 104 facts (waiting periods, benefits, bonus, deadlines) in 4 published wordings, written down by hand before the reader was run on them (`scripts/eval_aspects.py`).

| Run | Right | Missed | Wrong |
|---|---|---|---|
| First time read | 83 of 104 | 10 of 104 | 11 of 104 |
| After fixing what it showed | 97 of 104 | 0 of 104 | 7 of 104 |

The first row is the fair estimate. Most of the wrong ones are benefits that depend on the plan, so every answer opens to its clause and page.

**Answering questions.** Two searches answer questions: one over the rules library, one over the policies you upload. Both weigh keywords, meaning, a small reranker and a larger one, and both refuse when nothing fits. A public model far too slow for the app (Qwen3-Reranker-4B) marked which clauses of published policies answer a question, and the larger reranker learned from those marks.

| Test, each asked once | Version | Questions | Right |
|---|---|---|---|
| Rules library, first round | Before any of the search work | 90 | 54 (60%) |
| Rules library, first round | New search | 90 | 59 (66%) |
| Uploaded policies, first round | Before any of the search work | 100 | 37 (37%) |
| Uploaded policies, first round | New search | 100 | 47 (47%) |
| Rules library, second round | After teaching the larger reranker | 74 | 58 (78%) |
| Uploaded policies, second round | After teaching the larger reranker | 100 | 61 (61%) |

The questions were copied from public FAQ pages and each round used new questions. The answers for the rules library were written down before the run. The policy questions went to 25 policies in each round, and the answers were judged afterwards by reading the policies. "Right" means that the first source or clause shown answers the question, or that the app says it found nothing when nothing answers it. In the last test the right clause was among the three shown for 66 of the 100. The misses of the second round were then used to improve the search once more, so the version in this repository has no score on new questions yet. On 279 and 260 practice questions, each kept out of the fit that scored it, the two searches got 83% and 78% right. The second of these uses marks from the larger model, not a person's reading.

The rules-library search on 434 practice questions, which is kinder than a new question would be:

| Search | Right first | In the first three |
|---|---|---|
| keyword only | 55% | 70% |
| vector only | 61% | 79% |
| hybrid | 66% | 83% |
| hybrid + fine-tuned reranker | 79% | 92% |
| the same, no date filter | 72% | 90% |
| every signal weighed, used by the app | 91% | 99% |

## Limits

- **The claim and bill numbers above come from generated claims and bills.** Only the policy test uses real documents. One real bill has been tried. It was misread at first, and the fix is covered by a test with made-up names and amounts. One bill is not a measure of accuracy, so accuracy on real bills is still unknown.
- **About one unseen policy in eight still has a mistake in its payment rules.** The usual causes are a limit that holds for one plan only and tables whose columns run together. Check each filled-in rule against the clause shown beside it.
- **The question search is often wrong on questions of a new kind.** On questions it had never seen, about 8 in 10 on the rules library and 6 in 10 on uploaded policies came out right. "Nothing found" was wrong almost half the time, so it never means "not covered".
- Some wordings cut every charge except medicines when the room costs too much. The app has no setting for that, so it uses "every charge", which can hide a wrong cut to medicines.
- The rules library (`data/corpus.jsonl`) has 80 entries: summaries with short quotes, each linked to its source. The 2020 IRDAI circular and the Ombudsman award figures were checked against the original documents. The 2024 circulars were read from copies on third-party sites. Check the original before relying on it.
- The awards were picked because they concern room rent, proportionate cuts, co-pay or non-payable items. They are examples, not odds of winning.
- The porting planner counts waiting periods only. It cannot tell whether the new insurer will accept you or what it will charge.
- A comparison shows what the app could read. A benefit that changes with the plan is often shown as one figure, so open the clause before choosing.
- This is an estimate, not legal advice.

## Layout

| Path | Contents |
|---|---|
| `shortpaid/engine.py`, `infer.py` | Exact calculator and hidden-rule inference |
| `shortpaid/classify.py`, `layout.py` | The trained models for sorting and reading bill lines |
| `shortpaid/compose.py` | Builds varied bill wording for training |
| `shortpaid/policydoc.py`, `clauses.py` | Reading a whole policy: the certificate first, then the clauses it switches on |
| `shortpaid/clausemodel.py` | The trained model that says what each number in a policy means and who it applies to |
| `shortpaid/verdict.py` | The last word on each number: a rule for every buyer, or not filled in |
| `shortpaid/aspects.py`, `compare.py`, `report.py` | Facts from a policy PDF, the comparison and its PDF |
| `shortpaid/port.py`, `search.py` | The switching planner, one question asked of several policies |
| `shortpaid/rag.py`, `everyday.py`, `llm.py` | Search with citations, everyday ways of asking the same thing, model adapters |
| `shortpaid/api.py`, `web/` | FastAPI service and Next.js app |
| `scripts/` | Data generation, training and every benchmark above |
| `tests/` | 219 tests, including property tests on the calculator |

`.github/workflows/ci.yml` runs the tests, the web build and a rule-inference benchmark that fails if accuracy drops.

## Deploying to AWS

Not deployed yet. The image is one stateless container, so ECS Fargate (2 vCPU, 4 GB) behind a load balancer with RDS PostgreSQL
is enough. Push the image to ECR, set `DATABASE_URL` from Secrets Manager, and use `/api/health` as the health check.
Saved cases expire after 30 days.

## Licences of what it builds on

all-MiniLM-L6-v2, ms-marco-MiniLM-L6-v2, gte-reranker-modernbert-base, Qwen3 0.6B and Qwen3-Reranker-4B (used only to mark training data, not shipped): Apache 2.0. LayoutLMv3 (comparison only, not shipped): CC BY-NC-SA 4.0. Qwen2.5 3B: Qwen Research Licence, which is non-commercial.
Medicine names: junioralive/Indian-Medicine-Dataset, MIT.
