# Human-eval rating instructions (task A13)

Thank you for helping check whether an automated LLM judge, used throughout this
project, agrees with a human reader. You'll do two rating tasks, each rating
against the same criteria the LLM judge itself uses. **Total time: about
110-120 minutes** (Task 1 ~70 min, Task 2 ~45-50 min — Task 2's time depends on
which source text you get, since they vary in length).

**Please don't discuss your ratings with the other raters until everyone has
submitted.** Several items are rated by more than one of you on purpose, to measure
how much independent readers agree — that only works if your ratings are actually
independent.

You'll get either a personal web-app link or two files (`rater_<n>.xlsx`, or
`rater_<n>_sheet.csv` + `rater_<n>_chunk_sheet.csv`) depending on how this was sent
to you. Either way, fill in every blank rating field described below and send your
answers back the way you were asked to. Don't edit any other column/field.

---

## Task 1 — which answer is better? (~70 min, 25 items)

Each item has a `question`, a `reference` answer (the "correct" answer), and two
candidate answers, `answer_a` and `answer_b`, from two different AI models. You don't
know (and shouldn't try to guess) which model produced which — that's the point.

For each item, rate 4 things on a **0-10 slider**: 10 = strongly prefer A, 0 = strongly
prefer B, 5 = tie/no preference. Use the middle of the range (not just the endpoints) to
show how strong your preference is, not just which way it leans.
- **Relevance** (`relevance_pref`) — which answer better addresses the question asked?
- **Accuracy** (`accuracy_pref`) — which answer is more factually correct?
- **Completeness** (`completeness_pref`) — which answer more fully covers the reference?
- **Overall preference** (`preferred_answer`) — your overall call.

Plus:
- **Confidence** (`confidence_1_5`) in your overall preference: 1 = not confident, this
  was a tough call → 5 = very confident, this was clear-cut.
- **Notes** (optional): anything worth flagging — e.g. both answers wrong, the
  reference itself looks off, etc.

Judge on substance, not length or writing style — a shorter, more direct answer that's
equally correct is not worse than a longer one. The 4 ratings can point different ways
(e.g. Answer A is more complete but Answer B is more accurate) — that's fine and
expected, rate each on its own terms.

---

## Task 2 — is this training example good? (~45-50 min)

This checks a different thing: whether question/answer pairs generated from a source
document (for training a model) are actually good training examples.

You'll see one source text — **read it once first** — followed by several generated
`question`/`answer` pairs that are supposed to be grounded in that text.

For each pair, rate 4 specific things, each 1 (poor) to 5 (excellent):
- **Question specificity** (`question_specificity_1_5`) — is the question precise and
  well-formed, or vague/generic?
- **Answer specificity** (`answer_specificity_1_5`) — is the answer precise and
  substantive, or vague/generic?
- **Technical correctness** (`technical_correctness_1_5`) — is the answer factually/
  technically correct?
- **Electrochemistry relevance** (`electrochem_relevance_1_5`) — is this squarely
  on-topic for an electrochemistry QA dataset, or off-topic?

Plus:
- **Overall quality** (`overall_quality_1_5`): 1 (bad) to 5 (excellent) — your holistic call.
- **Decision tier** (`decision_tier`) — your overall call, using these tiers:
  - `CORE_TRAIN` — excellent; a genuinely strong training example.
  - `TRAIN_OK` — solid; fine to include.
  - `LOW_PRIORITY` — okay but not great; a weak or generic example.
  - `REVIEW_OR_DROP` — has real problems (vague question, weak/incomplete answer).
  - `DROP` — bad; wrong, unsupported by the source text, or irrelevant.
- **Confidence** (`confidence_1_5`) in your overall call: 1 = not confident, this was a
  tough call → 5 = very confident, this was clear-cut.
- **Notes** (optional): what drove your call, especially for `REVIEW_OR_DROP`/`DROP`.

Judge the question and answer strictly against what the source text actually says —
if the answer states something the text doesn't support, that's a real problem even
if the fact happens to be true in general.

---

## Why this matters

This project uses an ensemble of LLMs to automatically judge (1) which model gives
better answers, scored on relevance/accuracy/completeness/overall, and (2) which
generated training examples are good, scored on a longer rubric including the 4
criteria you're rating in Task 2. Task 1 checks judge type (1); Task 2 checks judge
type (2). Your ratings, compared against the LLM judges' own verdicts on the exact
same items and the exact same criteria, are the tie-breaker for whether those
automated judgments can be trusted.
