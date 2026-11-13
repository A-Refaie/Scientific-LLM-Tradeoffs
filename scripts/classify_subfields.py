#!/usr/bin/env python3
"""
Subfield classification of the corpus for task G7 (publication-track).

Classifies every article in the manuscript's authoritative dataset snapshot
(`FT_ready_v2_6787267` -- see `scripts/dataset_stats.py`'s module docstring
for why this snapshot, not `v4`/`v4_clean`, is the one describing the corpus
in `manuscript/draft.md`) into a fixed electrochemistry-subfield taxonomy:

    battery            -- batteries, supercapacitors, energy-storage electrodes/electrolytes
    corrosion           -- corrosion, inhibitors, protective coatings, alloy degradation
    electrocatalysis    -- electrocatalysts, OER/HER/ORR/CO2RR, electro-oxidation/reduction
    fuel_cell           -- fuel cells, PEMFC, SOFC
    sensor_analytical   -- electrochemical sensors, biosensors, analytical electrochemistry
    other               -- anything that doesn't clearly fit the above (incl. non-electrochemistry)

No Scopus subject-area/keyword metadata exists in `data/Scopus_articles/metadata/`
(verified: fields present are dc:title, prism:publicationName, dc:creator, dates,
DOI etc. -- no subjarea/authkeywords/dc:subject on any sampled record).

Method (deterministic regex over title + auto-generated summary), and why
------------------------------------------------------------------------
An LLM classifier (this project's own `phi4-electrochem` Ollama model, over
title+summary with a few-shot prompt) was tried first and rejected: it showed
a strong, prompt-resistant bias toward labelling almost anything ambiguous as
"sensor_analytical" (confirmed on a 17-case adversarial validation set even
after adding explicit negative instructions and a matching contrastive
example -- accuracy stuck at 59%, all 7 failures the same over-triggering
pattern). A full ~2.5hr run under that classifier put sensor_analytical at
34.6% of the corpus, nearly 3x its keyword-matched share; manual inspection
confirmed most of that was wrong (e.g. "Unraveling the energy storage
mechanism in graphene-based ... electrochemical capacitors" -> mislabelled
sensor_analytical, obviously a battery/energy-storage article). That run's
output is not used.

The regex classifier below was iteratively validated against the same
17-case set (100%) plus several rounds of random-sample manual review
(40-item draws from the actual corpus) used to catch both false positives
(e.g. bare "sensing" matching non-electrochemical optical/thermal sensing;
"sensory" substring-matching "sensor") and false negatives (e.g.
"electrochemical reduction of CO2" not matching an "electroreduction"-only
pattern). Two design choices came out of that process:
  1. Title keywords are checked BEFORE title+summary keywords, and used
     alone if they hit -- the auto-generated summary sometimes name-checks
     an adjacent subfield in one closing sentence (e.g. a glucose-oxidation
     electrocatalysis paper's summary mentioning "glucose-based biofuel
     cells" once) which otherwise outranks the paper's actual, title-stated
     subject under naive whole-text keyword search.
  2. On a multi-category keyword hit, PRIORITY below picks the most specific
     category first (fuel_cell/corrosion/electrocatalysis are narrower and
     less prone to passing-mention false positives than battery's broad
     electrolyte/electrode vocabulary).
This is not a perfect classifier -- residual false positive/negative noise
on the order of a few percent remains after this tuning (documented in the
G7 write-up in FUTURE_TASKS.md) -- but it is deterministic, fully auditable
(every label traces to an explicit regex match), and measurably more
accurate than the LLM alternative on the same validation set.
"""

import json
import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(REPO_ROOT, "data", "FT_ready_v2_6787267")
MANIFEST_PATH = os.path.join(DATASET_DIR, "articles_manifest.jsonl")
SUMMARIES_PATH = os.path.join(DATASET_DIR, "summaries_all.jsonl")

OUT_DIR = os.path.join(REPO_ROOT, "Output", "subfield_breadth")
CACHE_PATH = os.path.join(OUT_DIR, "subfield_labels.jsonl")

CATEGORIES = ["battery", "corrosion", "electrocatalysis", "fuel_cell", "sensor_analytical", "other"]

# Priority order for resolving multi-category keyword hits: most specific /
# least prone to passing-mention false positives first.
PRIORITY = ["fuel_cell", "corrosion", "electrocatalysis", "battery", "sensor_analytical"]

KEYWORDS = {
    "fuel_cell": r"fuel cell|\bPEMFC\b|\bSOFC\b|proton[- ]exchange membrane",
    "corrosion": r"\bcorrosion\b|\bcorrosive\b|corrosion inhibitor|anti-?corrosion|\brust(?:ing)?\b|\bpassivat",
    "electrocatalysis": (
        r"electrocataly|electro-?oxidation|electro-?reduction|\bOER\b|\bHER\b|\bORR\b|\bCO2RR\b|"
        r"oxygen evolution reaction|hydrogen evolution reaction|oxygen reduction reaction|"
        r"nitrogen reduction reaction|electroreduction|electrooxidation|electrochemical reduction|"
        r"electrochemical oxidation|\bCO2 reduction\b|\bCO2 conversion\b|CO2-to-\w+|electrosynthesis"
    ),
    "battery": (
        r"\bbatter(?:y|ies)\b|lithium.?ion batter|Li-ion batter|\bLi-S\b|sodium.?ion batter|Na-ion batter|"
        r"\bsupercapacitor|ion capacitor|\bLIB\b|cathode material|anode material|\benergy stor(?:age|ing)\b|"
        r"solid.?state electrolyte|solid electrolyte"
    ),
    "sensor_analytical": (
        r"sensors?\b|electrochemical sensing|electroanaly|voltammetric (?:determination|detection)|"
        r"amperometric detection|electrochemical detection|electrochemical measurement|"
        r"electrochemical determination|electrochemical quantification|heavy metal detection|"
        r"metal ion detection|detection of \w+|for the detection\b"
    ),
}


def _match(text, k):
    return re.search(KEYWORDS[k], text, re.I) is not None


def classify(title, summary):
    title_hits = [k for k in PRIORITY if _match(title, k)]
    if title_hits:
        return title_hits[0], title_hits
    text = title + " " + summary
    hits = [k for k in PRIORITY if _match(text, k)]
    if not hits:
        return "other", hits
    return hits[0], hits


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main():
    manifest = {d["article_id"]: d for d in load_jsonl(MANIFEST_PATH)}
    summaries = {d["article_id"]: d["summary"] for d in load_jsonl(SUMMARIES_PATH)}
    print(f"{len(manifest)} articles in manifest, {len(summaries)} summaries loaded")

    os.makedirs(OUT_DIR, exist_ok=True)
    import collections
    counts = collections.Counter()
    with open(CACHE_PATH, "w") as out:
        for aid, rec in manifest.items():
            title = rec.get("title", "")
            summary = summaries.get(aid, "")
            label, hits = classify(title, summary)
            counts[label] += 1
            out.write(json.dumps({
                "article_id": aid,
                "label": label,
                "source": "keyword",
                "keyword_hits": hits,
            }) + "\n")

    print(f"Wrote {CACHE_PATH}")
    total = len(manifest)
    for k, v in counts.most_common():
        print(f"  {k:20s} {v:5d}  ({100 * v / total:.1f}%)")


if __name__ == "__main__":
    main()
