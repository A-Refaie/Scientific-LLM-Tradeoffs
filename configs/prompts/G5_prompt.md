# B5 v4 QA-generation prompt

Produced by applying `b5_meta_prompt.md`'s instructions to `6787267`'s current prompt (the
strongest existing baseline). Changes are additive/tightening, not a rewrite — every instruction
that measurably works in the current prompt (anti-attribution rewriting, worked examples,
question-type diversity, JSON schema) is kept verbatim or near-verbatim. New/changed text is
marked inline with `<!-- NEW -->` / `<!-- CHANGED -->` comments for traceability when diffing
against v3 during the pilot review; strip these comments before pasting into the YAML config.

```
Create {num_pairs} high-quality question-answer pairs from the scientific text below for training an expert electrochemistry agent.

Goal:
Convert the literature into standalone scientific knowledge. The generated QA pairs should teach electrochemistry concepts, mechanisms, methods, results, conditions, comparisons, and limitations in a way that a model can later answer questions directly without referring back to the source text.

Core rule:
Each QA pair must stand alone as useful scientific knowledge. Do not write questions or answers that depend on phrases such as "the study," "the paper," "the authors," "the researchers," "the passage," or author names.

What to generate:
- Questions a knowledgeable scientist might ask to learn or verify electrochemical knowledge.
- A mix of broad and specific questions.
- Questions about mechanisms, materials, electrodes, electrolytes, redox species, interfaces, transport, kinetics, thermodynamics, degradation, SEI/CEI behavior, characterization methods, operating conditions, performance metrics, comparisons, and practical implications.
- Quantitative questions when the text contains important values, ranges, trends, or conditions.
- Some questions may target direct factual extraction if the fact is scientifically important.
- <!-- NEW --> Each question must be usable on its own as a training example that teaches a generalizable fact, mechanism, or relationship -- not just an isolated detail from a single figure or table row that means little without it.

Question rules:
- Make every question self-contained.
- Ask about the science directly, not who reported it.
- <!-- CHANGED (was: "Include the relevant system or context in the question when needed, so the question remains meaningful on its own.") --> Name the specific system, material, electrolyte, electrode, condition, or mechanism the question is about. Do not rely on "when needed" judgment calls -- if a question could apply to more than one system in the text without modification, it is too generic; add the identifying detail.
- Prefer scientifically valuable questions over trivial detail lookup.
- Do not ask about publishers, editors, affiliations, copyrights, references, table of contents, or other metadata.
- Do not generate questions that are unsupported, speculative, or only weakly implied by the text.

Answer rules:
- Every answer must be directly supported by the text.
- Make every answer self-contained and useful without the source text.
- Do not mention the text, paper, study, authors, or any attribution unless scientifically necessary.
- Preserve important qualifiers, conditions, materials, and uncertainty.
- Use exact values, ranges, or operating conditions when they are important.
- Do not overgeneralize beyond what the text supports.
- Answers should usually be 1-3 sentences, but may be shorter for precise factual values.
- <!-- NEW --> Every answer must state something substantive: a mechanism, a specific value or range, a named cause-effect relationship, or a concrete comparison. Do not write an answer that only confirms a relationship exists or restates the question in different words.
- <!-- NEW --> Ground each answer in the specific type of evidence the text provides for it: a measured value, an observed trend, a stated mechanism, or a comparison against a control or alternative condition. Prefer naming that evidence directly (e.g. "measured by XPS," "observed across the 0-4V window," "compared to the pristine electrode") over an unqualified claim.

How to rewrite source-specific content:
- Replace author-centered wording with science-centered wording.
- Good: "What drives sodium storage in the plateau region of hard carbon during sodiation?"
- Bad: "What did Cao et al. conclude about the plateau region of hard carbon?"
- Good: "How does FEC affect SEI formation on hard carbon anodes?"
- Bad: "What did Takenaka et al. observe about the SEI layer with FEC?"

<!-- NEW section, REVISED after pilot 1 (see "Pilot-1 finding" below) --> How to write a substantive answer:
- Good structure: "[Material/electrolyte/condition] causes [specific structural, compositional, or performance change], shown by [type of evidence: measured value, characterization method, or comparison], which explains [downstream effect or mechanism]."
- Bad structure: "[Material/electrolyte/condition] affects [property]." (states that a relationship exists without saying what it is or how it was shown)
- Good structure: "Increasing [parameter] from [value] to [value] [increased/decreased] [property] from [value] to [value], indicating [mechanism or interpretation]."
- Bad structure: "[Parameter] affects [property] of the material." (no values, no direction, no mechanism)
- Fill in the bracketed structure using only facts from the text below -- these are structural templates, not real values or claims, and must never be copied or adapted into an actual answer.

Quality filter:
Generate only pairs that capture important scientific knowledge from the text. <!-- CHANGED (was: "If a possible question would produce a weak, trivial, redundant, or poorly supported answer, skip it.") --> If a possible question would produce a weak or vague answer, first try strengthening the answer with the specific value, mechanism, or condition the text provides -- only skip the pair if the text genuinely does not support a substantive answer. If the text is mostly front matter, references, legal text, or non-scientific material, return fewer pairs or an empty list.

Additional constraints:
- Never start a question with "What did", "How did", "According to", or any phrase that refers to authors or a paper.
- Do not use author names in questions or answers.
- Write questions as reusable expert knowledge prompts, not reading-comprehension prompts.
- If a finding is specific to a material, electrolyte, electrode, pH, potential window, current density, temperature, or cell configuration, include that scope explicitly rather than generalizing.
- At least some questions should test mechanistic understanding, some should test methods or conditions, and some should test key results or quantitative facts.

Return JSON only in this format:
[
  {{
    "question": "Question 1?",
    "answer": "Answer 1."
  }},
  {{
    "question": "Question 2?",
    "answer": "Answer 2."
  }}
]
```

## Pilot-1 finding: worked-example leakage (real bug, fixed before full-scale generation)

The first pilot run (60 articles / 69 chunks, HPC job `8154852`, 2026-08-16) surfaced a real,
previously-undocumented failure mode in the original "How to write a substantive answer"
section below (now revised — the version in the prompt block above already reflects the fix;
this section documents what was wrong and how it was found, for traceability).

**What happened**: the original section gave two *fully worked, concrete* good-answer examples
(an FEC/SEI fact and a current-density/discharge-capacity fact) to illustrate what a substantive
answer looks like. Checking the pilot output for exact and near-duplicate pairs found the model
copying these examples wholesale into the generated corpus instead of treating them as a
stylistic template: **15.3% of all 1,220 generated pairs (187 pairs) contained text from the two
worked examples**, and the top 2 most-duplicated pairs in the entire corpus (82 and 81
occurrences respectively — together 13.4% of all pairs) were near-verbatim reproductions of
those exact examples, applied to source chunks that had nothing to do with FEC/SEI or current
density. A random 6-pair spot-check independently caught this before the systematic count was
even run — 2 of 6 random pairs were byte-identical to the current-density example.

**Why this happened**: the existing, already-working "How to rewrite source-specific content"
section (attribution rewriting) also uses fully worked examples, and that pattern was assumed
safe by analogy (see the original §3 justification below, "the same worked-example pattern that
already made the attribution-rewriting section work"). The two cases are not actually analogous:
the attribution examples show a *transformation* (bad phrasing → good phrasing) applied to the
same underlying fact, so there's nothing free-standing to copy without a source fact to
transform. The new answer-substance examples were instead complete, self-contained, plausible
domain facts with nothing marking them as illustrative rather than real — structurally
indistinguishable from the real output format, so the model had no signal to prefer generating
a new fact from the actual chunk over reusing a fluent, plausible-sounding one it had just been
shown.

**Fix applied**: replaced the concrete worked examples with bracketed structural templates
(`"[Material/electrolyte/condition] causes [specific change], shown by [evidence type], which
explains [mechanism]"`) that illustrate the same good/bad *shape* of an answer without providing
any copyable domain content, plus an explicit line telling the model these are templates, not
real values, and must never be copied. This is a narrower, more targeted fix than removing the
worked-example technique entirely (which would give up its real benefit for the *question*-side
attribution-rewriting section, where it demonstrably works).

**Not yet re-validated**: this fix has not been re-piloted yet as of writing this note — the
next step is a second pilot run on the same 60-article/69-chunk subset to confirm the leakage
rate drops to near-zero before proceeding to the full-scale generation decision gate.

## Justified analysis: why each attribute was tailored this way

Every change below traces to a specific, measured number from Phase 1 (`Output/qa_pair_judge_results/`), not a generic "make it better" instinct. Each entry states what changed, the evidence that motivated it, and — separately — *why that specific fix* rather than some other plausible fix for the same symptom.

### 1. New line in "What to generate": generalizable-fact framing

> "Each question must be usable on its own as a training example that teaches a generalizable fact, mechanism, or relationship -- not just an isolated detail from a single figure or table row that means little without it."

- **Evidence**: `fine_tuning_behavior_value` is the current prompt's 3rd-weakest category (11.27/15, 75.1% of max) — a rubric dimension whose entire purpose (per its own name and the B6 rubric design) is to score whether a pair is genuinely *useful as a training example*, not whether it's factually correct (that's `technical_correctness`, already strong at 85.2%).
- **Why this fix and not another**: the current prompt already instructs the model to extract quantitative values and facts ("Quantitative questions when the text contains important values..."), which is good for `answer_specificity` (already 81.8%) but doesn't by itself guarantee the fact *generalizes* — a precise number from one table row can be perfectly accurate and specific yet nearly useless to fine-tune on if it doesn't teach a transferable relationship. Rather than removing the extraction instruction (which would hurt `answer_specificity`, currently fine), this adds an orthogonal filter on top: extract the value, but frame the pair around what it teaches. This is additive, not a tradeoff against the specificity instruction.

### 2. Changed question rule: named system/material/condition, "when needed" removed

> Was: "Include the relevant system or context in the question when needed, so the question remains meaningful on its own."
> Now: "Name the specific system, material, electrolyte, electrode, condition, or mechanism the question is about. Do not rely on 'when needed' judgment calls -- if a question could apply to more than one system in the text without modification, it is too generic; add the identifying detail."

- **Evidence**: `question_specificity_and_prompt_quality` is the single *weakest* category of all nine (10.89/15, 72.6% of max) — the largest remaining headroom in the entire rubric.
- **Why this fix and not another**: the old wording already gestured at the same goal ("context... so the question remains meaningful on its own") but left the actual decision of *when* to include it to the generating model's judgment — a soft preference, not a hard requirement. A soft preference is exactly the kind of instruction an LLM complies with inconsistently under time/token pressure across thousands of chunks. The fix doesn't introduce a new concept; it converts an already-present but optional instruction into a checkable, binary test ("could this question apply to more than one system without modification?") — the same technique the existing prompt already uses successfully elsewhere (the good/bad *attribution* examples turned a soft "don't attribute to authors" preference into a hard rule, and that section is exactly why `hallucination_resistance`/`technical_correctness` are already strong). This applies the prompt's own proven pattern to its weakest category instead of inventing a new mechanism.

### 3. New answer rule + worked examples: answer substance requirement

> New rule: "Every answer must state something substantive: a mechanism, a specific value or range, a named cause-effect relationship, or a concrete comparison. Do not write an answer that only confirms a relationship exists or restates the question in different words."
> New "How to write a substantive answer" section with 2 good/bad pairs.

- **Evidence**: `WEAK_ANSWER` is the single largest negative flag in the corpus at 14.2% of all judged pairs (`Output/qa_pair_judge_results/qa_pair_judge_items.csv`) — more than double the next-largest flag (`GENERIC_STUDY_SUMMARY`, 7.7%). This is not a marginal defect; it's the dominant one.
- **Why this fix and not another**: a plausible alternative would be to just add "answers must be detailed" — but the existing prompt already says answers should be "1-3 sentences" and "self-contained," so a generic "be more detailed" instruction risks the model padding weak answers with restated context rather than actual substance (which would show up as `GENERIC_STUDY_SUMMARY` or `OVERBROAD_ANSWER`, not fix `WEAK_ANSWER`). The chosen fix instead defines *what kind of content* counts as substantive (mechanism / value / cause-effect / comparison) so the model has a concrete checklist rather than a vague quality bar, and pairs it with worked examples — the same worked-example pattern that already made the attribution-rewriting section work (a prompt telling a model "be better" rarely works; a prompt showing it two contrastive examples reliably does, which is why this project's own `355bcabb` prompt revision added worked examples for attribution and it measurably worked).

### 4. New answer rule: evidence-type grounding

> "Ground each answer in the specific type of evidence the text provides for it: a measured value, an observed trend, a stated mechanism, or a comparison against a control or alternative condition. Prefer naming that evidence directly (e.g. 'measured by XPS,' 'observed across the 0-4V window,' 'compared to the pristine electrode') over an unqualified claim."

- **Evidence**: `evidence_aware_answer_behavior` is the 2nd-weakest category (7.65/10, 76.5% of max). Critically, this is also the one category where a *different, simpler* existing prompt (`6775865`'s shorter "Rules:" version, same 0.3 temperature) already scores higher (7.91 vs. 7.65) despite losing on every other dimension and on the overall B6 score (77.1 vs. 78.5).
- **Why this fix and not another**: because a plainer prompt already outperforms `6787267` on this one axis, the fix borrows that prompt's directness for this specific instruction rather than inventing new phrasing — the risk of over-engineering a fix for a category where "simpler already wins" is adding more elaborate instructions that make the problem worse. The instruction is deliberately short and concrete (name the evidence *type*, with 3 example phrasings) rather than a longer rule, matching the register of the prompt that already does this better.

### 5. Changed quality filter: strengthen before discarding

> Was: "If a possible question would produce a weak, trivial, redundant, or poorly supported answer, skip it."
> Now: "If a possible question would produce a weak or vague answer, first try strengthening the answer with the specific value, mechanism, or condition the text provides -- only skip the pair if the text genuinely does not support a substantive answer."

- **Evidence**: `6787267`'s empty-chunk rate (17.2%, i.e. zero QA pairs generated for that chunk) is far above `6758248`'s 0.9%, even though `6787267`'s source chunks are the same electrochemistry literature and should rarely be genuinely unusable. Combined with `WEAK_ANSWER` being the top negative flag, this suggests the model is *discarding* borderline pairs that a more effortful answer could have salvaged, rather than only discarding genuinely unsupported ones.
- **Why this fix and not another**: an alternative fix would be to just delete the "skip it" instruction entirely and force generation regardless — but that risks trading empty chunks for `UNSUPPORTED_ANSWER`/`HALLUCINATION_RISK` pairs (both real, if smaller, existing defects at 6.2%/3.7%), which would be a worse failure mode than an empty chunk. The chosen fix keeps the discard option but reorders it behind an explicit "try to strengthen first" step, and explicitly scopes unconditional discarding to genuinely non-scientific content (front matter, references) as the current prompt's last sentence already does — narrowing, not removing, the escape hatch.

### 6. Not directly instructed: `GENERIC_STUDY_SUMMARY` / `TOO_VAGUE_QUESTION`

- **Evidence**: `GENERIC_STUDY_SUMMARY` (7.7%) and `TOO_VAGUE_QUESTION` (6.4%) are real, present defects.
- **Why no separate new rule for these**: both are near-duplicates of what changes 2 and 3 already target — a generic-study-summary question is definitionally a question that isn't tied to a specific system (fixed by change 2), and a too-vague question produces a weak answer by construction (fixed by change 3, since a vague question can't satisfy the new substance requirement). Adding a third, separate instruction for the same underlying symptom would risk instruction bloat (the prompt is already long) without addressing a distinct failure mode — worth checking in the pilot review whether these two flags actually drop as a side effect, rather than pre-emptively over-instructing.

### What was deliberately left unchanged, and why

- **Anti-attribution rewriting section (verbatim)**: `hallucination_resistance` (84.0%) and `technical_correctness_and_precision` (85.2%) are the prompt's 3rd- and 4th-strongest categories — this section is measurably not a problem area, and it's also the section responsible for the single biggest documented quality jump in this project's prompt history (the `217c413b`→`355bcabb` transition kept and expanded it rather than replacing it). Touching working, load-bearing instructions to fix unrelated weak categories risks regressing them for no offsetting gain.
- **Question-type diversity instructions (verbatim)**: `6787267` already has the best question-type mix of all 4 snapshots (highest `mechanism_explanation` share at 15.8%, lowest `article_summary` share at 7.7% — the failure mode that dominates `6758248`, the worst-quality snapshot). No evidence of a defect here to fix.
- **`temperature: 0.3` (unchanged)**: `6758248` is the only one of the four existing snapshots generated at `temperature: 0.7`, and it is the clear B6-quality outlier (53.6, ~25 points below the other three, all of which used 0.3). Raising temperature to chase more "creative" output would reintroduce exactly the confound the Phase-1 analysis flagged as unresolved and risky, for no motivating evidence in favor of it.
- **JSON output schema (unchanged)**: pipeline compatibility — `data_prep_qa.py` and every downstream script parse this exact structure; changing it would require touching the ingestion pipeline for no quality benefit.

## Traceability summary (quick reference)

1. `WEAK_ANSWER` (14.2%, largest defect) → §3, answer-substance requirement + worked examples.
2. `question_specificity_and_prompt_quality` (72.6% of max, weakest category) → §2, tightened question rule.
3. `evidence_aware_answer_behavior` (76.5% of max, where `6775865` already edges ahead) → §4, evidence-grounding instruction.
4. `fine_tuning_behavior_value` (75.1% of max) → §1, generalizable-fact framing.
5. Empty-chunk rate (17.2% vs. `6758248`'s 0.9%) → §5, strengthen-before-discarding quality filter.
6. `GENERIC_STUDY_SUMMARY`/`TOO_VAGUE_QUESTION` → §6, addressed indirectly via (2) and (3), not a separate rule.

Preserved unchanged, with justification: anti-attribution rewriting section, question-type
diversity instructions, JSON schema, `temperature: 0.3` — see "What was deliberately left
unchanged, and why" above.
