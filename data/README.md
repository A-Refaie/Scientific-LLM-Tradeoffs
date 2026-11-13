# Data

## Release policy

This repository releases code, configurations and aggregate numbers only. It does not release:

| Not released | Reason |
|---|---|
| Article full text, chunks and abstracts | copyrighted third-party text; an open-access label does not establish a reuse license |
| Generated question-answer pairs (train, validation, benchmark splits) | derived from and partly quoting the articles |
| Per-item model outputs and judge outputs | contain the questions and reference answers, and model answers that quote them |
| Error-analysis examples (Figure 4) | verbatim questions, references and outputs |
| Human-pilot rating sheets and responses (Figure 3d) | data from human participants, including free-text notes; consent terms for publication were not available when this repository was prepared |
| Bibliographic metadata of the corpus (titles, journals, citation counts) | taken from Scopus; redistribution terms were not checked. Only the DOIs are released (`G4_articles.csv`) |
| Trained adapters and model weights | not released; base models have their own licenses |

## How the dataset was built

1. Articles were identified with the Scopus Search API, and their PDFs were obtained through the Unpaywall
   REST API (manuscript Section 2.1; `scripts/notebooks/corpus_collection.ipynb`, stored outputs cleared).
   Running the notebook needs your own API key, set as an environment variable.
2. PDFs were converted to text with synthetic-data-kit and split into overlapping, token-bounded chunks
   (`scripts/qa_generation_three_stage_v3.py`, `scripts/chunk_data.py`).
3. Question-answer pairs were generated with synthetic-data-kit and a local vLLM server
   (`scripts/qa_generation_three_stage_v2.py`) using the configs in `configs/generation/`. Five generation
   runs are labelled G1 to G5; `REPRODUCE.md` section 3.1 maps them to configs.
4. Pairs were split by article into training, validation and benchmark sets (`scripts/data_prep_qa.py`;
   SI Section S1.2).

To rebuild a comparable dataset you need your own copies of the articles.

## Article list (`G4_articles.csv`)

The 4,983 articles of generation run G4 (`FT_ready_v2_6787267`), the reported dataset of the manuscript
(SI Table S1). One row per article, identifiers only:

| Column | Meaning |
|---|---|
| `doi` | the article's DOI; empty for the 37 rows marked `unresolved` |
| `article_id` | the identifier the project used: the DOI with every `/` replaced by `_` |
| `doi_resolution` | how the DOI was obtained (see below) |
| `split` | `benchmark` (499 articles) or `train or validation` (4,484); these counts agree with SI Table S1 (499 benchmark; 3,986 training and 498 validation articles); the available files do not separate training from validation |

How the DOIs were obtained (`data/tools/build_article_list.py`, run against the project's working repository):

- `single separator` (4,935 rows): the identifier contains exactly one `_`. A DOI always contains a `/`,
  so that `_` is the slash and the DOI is certain. Every one of these identifiers that also appears in a
  record holding the real DOI (1,099 of them) agrees with this rule.
- `record` (11 rows): the identifier has two or more `_`, and a record holding the real DOI (a Scopus
  search record or an article metadata file of the working repository) resolves it.
- `unresolved` (37 rows): two or more `_` and no record. Each extra `_` could be a slash or an underscore
  of the DOI, so no DOI is given rather than a guess. Running the build script with
  `--scopus-metadata-dir` pointing to the working repository's `data/Scopus_articles/metadata` folder
  (not in its git history) should resolve them.

The article set comes from `Output/subfield_breadth/subfield_labels.jsonl` of the project's working repository, which
holds one record per article of the G4 snapshot. Benchmark membership comes from a G4 benchmark output
of that repository with 8,481 items (the size of the G4 benchmark split) drawn from 499 articles, all
of them in the article set; that output does not record its snapshot name, so its identification as G4
rests on this size and membership.
