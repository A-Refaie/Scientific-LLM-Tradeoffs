# Cost and environmental footprint model

This folder reconstructs the cost and environmental-footprint calculation of the manuscript (Sections 2.4
and 3.5, Figure 6) and its Supplementary Information (Sections S8 and S14): training cost and footprint,
the cost and footprint of one pass over the 8,481-item benchmark, project-wide accounting, the minimal
clean rebuild, break-even volumes, cost per acceptable answer and the API acceptance needed to tie. All
quantities are estimates, not measurements. The model implements Equations S1 to S25 of the SI.

## Document versions and table numbers

The inputs and the reference values used for checking were extracted from the cost section and its SI as
they stood on 2026-11-02, in which the cost section was numbered 4.5, its SI section S6, and its tables
S15 to S24. The SI was reorganised afterwards. The table numbers below and in `check_against_si.py`,
`reference/` and `inputs/` refer to the 2026-11-02 version; the workbook sheets use the current numbers:

| 2026-11-02 version | Current SI | Workbook sheet |
|---|---|---|
| Table S15, training runs | Table S18 | `S18_training` |
| Table S16, one pass over the benchmark | values in manuscript Section 3.5 and Figure 6, and SI S14.2 | `one_pass` |
| Table S17, commercial models and prices | Table S3 | `S3_api_prices` |
| Table S18, inputs and verification status | inputs stated in the text of SI S8.2 to S8.5 | `Inputs` |
| Table S19, all jobs by pipeline stage | Table S20 | `S20_all_jobs` |
| Table S20, minimal clean rebuild | Table S21 | `S21_rebuild` |
| Table S21, retrieval-augmented system | text of SI S8.7 and S14.4 | `retrieval` |
| Table S22, break-even and workstation | Table S19 | `S19_breakeven` |
| Table S23, acceptance and cost per acceptable answer | Table S22 | `S22_acceptance` |
| Table S24, required API acceptance | Table S23 | `S23_required_acceptance` |

In the current SI the fast-tier model Gemini 3.7 Flash of the earlier version is replaced by Gemini 3.8
Flash at the same price (USD 0.75 / 3.75 per million tokens until 2026-12-31), so the cost ranges do not
change. The batch-pricing variant of the break-even analysis in manuscript Section 3.5 is not part of
this model.

## Files

| File | What it is |
|---|---|
| `cost_model.py` | the model: every output defined once as a formula over named inputs, evaluated per case (low, mid, high) |
| `cost_model.xlsx` | the same model as a spreadsheet; every value is a live formula; inputs on the `Inputs` sheet, one sheet per table (see above) |
| `build_workbook.py` | generates `cost_model.xlsx` from `cost_model.py`; `--recalc` recalculates it in LibreOffice and checks every cell against Python |
| `check_against_si.py` | compares every output with the values reported in the 2026-11-02 version |
| `inputs/parameters.csv` | 54 scalar inputs stated in the documents, each with its location and the exact quoted text |
| `inputs/api_prices.csv`, `training_runs.csv`, `job_accounting.csv`, `rebuild_components.csv`, `acceptance.csv` | inputs read from Tables S17, S15, S19, S20 and S23 |
| `inputs/assumptions.csv` | 11 inputs the documents do not state, each with how it was derived (see below) |
| `reference/si_tables.csv`, `reference/si_text.csv` | every cell of Tables S15 to S24 and the paragraphs used for checking, as reported |
| `tools/extract_inputs.py` | reads the two documents and writes `inputs/` and `reference/` (no value is typed in by hand) |
| `tools/derive_assumptions.py` | writes `inputs/assumptions.csv` |
| `outputs/cost_model_outputs.csv` | all 360 outputs, three cases each, with their formulas |
| `outputs/check_against_si.csv` | all 377 comparisons with the reported values |

## Running it

```bash
python cost/cost_model.py
```

```bash
python cost/build_workbook.py --recalc
```

```bash
python cost/check_against_si.py
```

The first writes the outputs, the second builds and verifies the workbook (needs LibreOffice for
`--recalc`), the third compares with the SI. To change an input, edit `inputs/*.csv` (or the `Inputs`
sheet of a copy of the workbook) and rerun. To re-extract the inputs from the documents:

```bash
python cost/tools/extract_inputs.py --si <SI.docx> --section <cost_section.docx>
```

```bash
python cost/tools/derive_assumptions.py
```

## Cases

Each quantity has a low, a mid and a high case in which facility overhead (PUE), water intensities, device
power and rental prices take their low, central or high values together (SI S8.1). The time per
query is not part of the cases: outputs that depend on it are given separately for the fast end (shortest
job divided by the largest item count) and the slow end (longest job divided by the smallest item count),
because the SI gives these as ranges without pairing jobs and item counts.

## Inputs the documents do not state

`inputs/assumptions.csv` lists them; the workbook highlights them. In short:

| Input | Value used | How it was obtained |
|---|---|---|
| V100 power, mid case | 275 W | mean of the stated 250 W (low) and 300 W (high) |
| PDF processing in the clean rebuild | 42.5 core-hours | back-solved from Table S20 (USD 1.7 at USD 0.04 per core-hour) |
| Validation pass in the clean rebuild | 3.04 (fine-tuned) and 4.94 (retrieval) L40S GPU-hours | back-solved from Table S20 (USD 2.4 and 3.9 at USD 0.79) |
| GPU type of QA auditing | L40S | 20.3 GPU-hours x USD 0.79 = USD 16.04 matches Table S20 |
| Cores for retriever adaptation | 16 | the index-build core count; gives the stated USD 4.3 |
| API energy per query beyond the disclosed 0.24 Wh | back-solved per scenario | from the Table S16 energy ranges; the SI marks the scaling of its energy anchors as not documented |
| Workstation active power (GPU plus host) | 250.8 W | mean of the values implied by the four workstation energies of Table S16 (250.2 to 251.8 W) |
| Workstation busy time per query, mid case | 3.15 s | back-solved from Table S22 (113 busy hours at 129,000 queries) |

## Verification

**Spreadsheet against Python.** After recalculation in LibreOffice 24.2, all 1,080 formula cells (360
outputs x 3 cases) equal the Python values (relative difference at most 1e-9).

**Model against the SI.** 377 reported values were compared at the precision they are printed with;
348 match and 29 differ. Each comparison is labelled by what it rests on:

| Basis | Match | Differ |
|---|---:|---:|
| independent (stated inputs only) | 169 | 6 |
| uses the mid-case V100 power (275 W) | 23 | 0 |
| uses a back-solved input (consistency check only) | 142 | 20 |
| circular (the reported value was used to derive an input) | 14 | 3 |

By table: S15 36 of 36, S16 58 of 70, S17 32 of 32, S19 9 of 9, S20 50 of 50, S21 11 of 11, S22 52 of 59,
S23 25 of 27, S24 9 of 10; worked checks, table notes and other text values 66 of 73.

The six independent differences:

| Where | Reported | Computed | Likely cause |
|---|---|---|---|
| Table S16, fine-tuned model on the cluster, energy (low) | 0.44 kWh | 0.434 | 0.44 needs at least 0.5073 s per query, more than the 0.5068 s that the shortest stated job allows (4,529 s / 8,936 items); the row's midpoint cost (0.94, matched) needs 0.5024 to 0.5078 s, so the row may mix the rounded 0.51 s with unrounded times |
| Table S16, same row, CO2e (low) | 0.15 kg | 0.145 | same |
| Table S16, retrieval system on the cluster, cost (mid) | USD 2.84 | 2.834 | matches if the fastest retrieval job had 8,936 items rather than 8,956; per-job item counts are not given |
| SI S6.2, retrieval time per query (fast end) | 1.53 s | 1.523 | same |
| Table S19 note, total cost (high) | USD 21,306 | 21,306.65 | rounding (0.003%) |
| Section 4.5, retrieval compute ratio | 2.0 to 3.0 | 2.04 to 3.06 | SI S6.9 states 2.0 to 3.1, which matches; the two documents disagree |

The other 23 differences are at most 3.7% and all involve back-solved inputs or circular comparisons:
API water with retrieval context, workstation values at the high end, and break-even and per-answer
values in Tables S22 to S24. The SI says (S6.6) that it used the rounded per-query costs USD 0.000164 and
0.000340; rerunning with those values does not explain the differences (69 of the 78 affected comparisons
match with them, against 71 with the computed costs), so the model keeps the costs computed from the
recorded times. `outputs/check_against_si.csv` lists both results for each comparison.

## Not reproduced

- **Per-stage cost and water of Table S19.** They need the GPU type of each job; only the project totals by
  GPU type (4,235 V100 and 2,973 L40S GPU-hours) are stated. Totals, shares and the not-completed fraction
  are reproduced.
- **The scheduler accounting records** behind Tables S15 and S19, the benchmark job times, the energy
  metering (1,082 W per single-L40S job) and the retrieval recall (70.4% to 78.6%) are taken as reported.
- **Acceptance counts** come from the reported percentages (for example 44.5% of 200 = 89); the per-item
  judge scores are not in this repository.
- **The change in training FLOPs with LoRA rank** (SI S8.9, Table S4) was derived from the training code
  by inspection and is not part of this model.
- **API energy, workstation power and workstation busy time** are back-solved (see above), so outputs that
  use them are consistency checks, not independent reproductions.
