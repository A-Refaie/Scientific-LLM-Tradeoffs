"""Extract the inputs of the cost model, and the values reported in the SI, from the two source documents.

Nothing is typed in by hand: every value is read from a table cell or matched in a paragraph of the
Supplementary Information for Section 4.5 (SI) or of Section 4.5 itself, and the matched text is kept
next to the value so it can be checked.

Usage:
    python cost/tools/extract_inputs.py --si <Section_4.5_SI.docx> --section <Section_4.5.docx>

Writes (relative to the repository root):
    cost/inputs/parameters.csv          scalar inputs with low/mid/high, unit, status and source quote
    cost/inputs/api_prices.csv          Table S17 prices
    cost/inputs/training_runs.csv       Table S15 GPU-hours and hardware
    cost/inputs/job_accounting.csv      Table S19 stage GPU-hours, core-hours and job counts
    cost/inputs/rebuild_components.csv  Table S20 component compute amounts
    cost/inputs/acceptance.csv          Table S23 acceptance counts (k of n = 200)
    cost/reference/si_tables.csv        every cell of Tables S15 to S24 as reported (for checking)
    cost/reference/si_text.csv          the SI and Section 4.5 paragraphs used for checking

The documents read are the 2026-11-02 drafts of the cost section and its SI, in which the cost
section was numbered 4.5 and its tables S15 to S24; cost/README.md maps them to the current numbering.
"""
import argparse
import csv
import os
import re
import sys

import docx

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NUM = r"[0-9][0-9,]*(?:\.[0-9]+)?"


def num(s):
    return float(s.replace(",", ""))


class Extractor:
    def __init__(self, si_path, sec_path):
        self.si = docx.Document(si_path)
        self.sec = docx.Document(sec_path)
        self.si_paras = [p.text for p in self.si.paragraphs]
        self.sec_paras = [p.text for p in self.sec.paragraphs]
        self.tables = {}
        for t in self.si.tables:
            rows = [[c.text.strip() for c in r.cells] for r in t.rows]
            self.tables[len(self.tables)] = rows
        # Table numbering: SI tables appear in order S15 ... S24
        self.tnames = {i: f"S{15 + i}" for i in self.tables}
        self.params = []

    def para(self, doc, idx):
        return (self.si_paras if doc == "SI" else self.sec_paras)[idx]

    def find_para(self, doc, needle):
        paras = self.si_paras if doc == "SI" else self.sec_paras
        hits = [i for i, p in enumerate(paras) if needle in p]
        if len(hits) != 1:
            sys.exit(f"anchor not unique in {doc}: {needle!r} -> {hits}")
        return hits[0]

    def from_para(self, doc, anchor, pattern, names, unit, status, cases=None):
        """Match `pattern` in the paragraph containing `anchor`; each group becomes a value."""
        i = self.find_para(doc, anchor)
        m = re.search(pattern, self.para(doc, i))
        if not m:
            sys.exit(f"pattern not found in {doc} paragraph {i}: {pattern!r}")
        vals = [num(g) for g in m.groups()]
        loc = f"{doc} paragraph {i}"
        self._add(names, vals, unit, status, loc, m.group(0), cases)

    def table_row(self, tname, label):
        t = self.tables[int(tname[1:]) - 15]
        hits = [r for r in t if r[0].startswith(label)]
        if len(hits) != 1:
            sys.exit(f"row not unique in Table {tname}: {label!r}")
        return hits[0]

    def from_table(self, tname, label, col, pattern, names, unit, cases=None, status_col=None):
        row = self.table_row(tname, label)
        m = re.search(pattern, row[col])
        if not m:
            sys.exit(f"pattern not found in Table {tname} row {label!r} col {col}: {pattern!r} in {row[col]!r}")
        vals = [num(g) for g in m.groups()]
        status = row[status_col] if status_col is not None else ""
        self._add(names, vals, unit, status, f"Table {tname}, row '{label}', column {col + 1}", m.group(0), cases)

    def _add(self, names, vals, unit, status, loc, quote, cases):
        """names: one name per value, or a single name with cases=('low','mid','high') etc."""
        if cases:
            assert len(names) == 1 and len(cases) == len(vals), (names, cases, vals)
            rec = {"name": names[0], "low": "", "mid": "", "high": ""}
            for c, v in zip(cases, vals):
                rec[c] = v
            rows = [rec]
        else:
            assert len(names) == len(vals), (names, vals)
            rows = [{"name": n, "low": v, "mid": v, "high": v} for n, v in zip(names, vals)]
        for r in rows:
            r.update({"unit": unit, "status": status, "source": loc, "quote": quote})
            self.params.append(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--si", required=True)
    ap.add_argument("--section", required=True)
    a = ap.parse_args()
    x = Extractor(a.si, a.section)
    LMH = ("low", "mid", "high")
    S18 = "S18"

    # --- Table S18: inputs with verification status (column 3) ---
    x.from_table(S18, "Facility overhead", 1, rf"({NUM}) / ({NUM}) / ({NUM})", ["pue"], "ratio", LMH, 2)
    x.from_table(S18, "On-site water use", 1, rf"({NUM}) / ({NUM}) / ({NUM})", ["wue_L_per_ITkWh"], "L per IT-kWh", LMH, 2)
    x.from_table(S18, "Texas grid water intensity", 1, rf"({NUM}) / ({NUM}) / ({NUM}) L per kWh", ["ewif_L_per_kWh"], "L per kWh", LMH, 2)
    x.from_table(S18, "Grid emission factor", 1, rf"({NUM}) g CO2e per kWh", ["grid_g_co2e_per_kWh"], "g CO2e per kWh", None, 2)
    x.from_table(S18, "Industrial electricity price", 1, rf"USD ({NUM}) per kWh", ["price_electricity_cluster_usd_per_kWh"], "USD per kWh", None, 2)
    x.from_table(S18, "Residential electricity price", 1, rf"USD ({NUM}) per kWh", ["price_electricity_workstation_usd_per_kWh"], "USD per kWh", None, 2)
    x.from_table(S18, "L40S rental", 1, rf"USD ({NUM}) / ({NUM}) / ({NUM}) per GPU-hour", ["rent_l40s_usd_per_gpu_h"], "USD per GPU-hour", LMH, 2)
    x.from_table(S18, "V100 rental", 1, rf"USD ({NUM}) / ({NUM}) / ({NUM}) per GPU-hour", ["rent_v100_usd_per_gpu_h"], "USD per GPU-hour", LMH, 2)
    x.from_table(S18, "V100 rated power", 1, rf"({NUM}) W \(PCIe\) / ({NUM}) W \(SXM2\)", ["power_v100_W"], "W", ("low", "high"), 2)
    x.from_table(S18, "CPU power and price", 1, rf"({NUM}) / ({NUM}) / ({NUM}) W per allocated core", ["power_cpu_core_W"], "W per core", LMH, 2)
    x.from_table(S18, "CPU power and price", 1, rf"USD ({NUM}) / ({NUM}) / ({NUM}) per core-hour", ["rent_cpu_usd_per_core_h"], "USD per core-hour", LMH, 2)
    x.from_table(S18, "Workstation", 1, rf"System USD ({NUM}) / ({NUM}) / ({NUM})", ["ws_price_usd"], "USD", LMH, 2)
    x.from_table(S18, "Workstation", 1, rf"life ({NUM}) / ({NUM}) / ({NUM}) years", ["ws_life_years"], "years", LMH, 2)
    x.from_table(S18, "Workstation", 1, rf"maintenance ({NUM})% per year", ["ws_maintenance_pct_per_year"], "% of price per year", None, 2)
    x.from_table(S18, "Workstation", 1, rf"idle ({NUM}) W", ["ws_idle_power_W"], "W", None, 2)
    x.from_table(S18, "Provider-disclosed median prompt", 1, rf"({NUM}) Wh and ({NUM}) mL per query",
                 ["api_energy_disclosed_Wh_per_query", "api_water_disclosed_mL_per_query"], "per query", None, 2)
    x.from_table(S18, "US-average data-center factors", 1, rf"WUE ({NUM}) L per IT-kWh; PUE ({NUM}); EWIF ({NUM}) L per kWh",
                 ["us_avg_wue_L_per_ITkWh", "us_avg_pue", "us_avg_ewif_L_per_kWh"], "see name", None, 2)

    # --- SI text ---
    x.from_para("SI", "The IT energy of a set of jobs", rf"\(({NUM}) W for the L40S", ["power_l40s_W"], "W", "rated power (SI S6.3)")
    x.from_para("SI", "The functional unit was one pass", rf"one pass over the ({NUM})-item benchmark", ["n_benchmark_items"], "items", "")
    x.from_para("SI", "Prices and factors.", rf"with ({NUM}) input tokens and ({NUM}) \(terse\) or ({NUM}) \(verbose\) output tokens",
                ["tokens_in", "tokens_out_terse", "tokens_out_verbose"], "tokens per query", "")
    x.from_para("SI", "Adding the retrieval context", rf"k = ({NUM}) passages of w = ({NUM}) words at ρ = ({NUM}) tokens per word",
                ["rag_passages_k", "rag_words_per_passage", "rag_tokens_per_word"], "see name", "")
    x.from_para("SI", "Time per query.", rf"seven array tasks of the benchmark runs \(({NUM}) to ({NUM}) s\)",
                ["ft_job_time_s"], "s", "recorded", ("low", "high"))
    x.from_para("SI", "Time per query.", rf"two benchmark jobs \(({NUM}) and ({NUM}) s\)", ["rag_job_time_s"], "s", "recorded", ("low", "high"))
    x.from_para("SI", "Time per query.", rf"({NUM}) to ({NUM}) items", ["benchmark_job_items"], "items", "recorded", ("low", "high"))
    x.from_para("SI", "Time per query.", rf"fine-tuned model \(({NUM}) to ({NUM}) s\)", ["ft_time_per_query_reported_s"], "s", "reported (rounded)", ("low", "high"))
    x.from_para("SI", "A purchased workstation", rf"slowdown σ relative to the L40S \(({NUM}) to ({NUM})", ["ws_slowdown"], "ratio", "analytical estimate", ("low", "high"))
    x.from_para("SI", "A purchased workstation", rf"maintenance at a fraction m = ({NUM})", ["ws_maintenance_fraction"], "per year", "")
    x.from_para("SI", "The index held", rf"The index held ({NUM}) passages", ["rag_index_passages"], "passages", "")
    x.from_para("SI", "The index held", rf"\(({NUM}) dimensions\)", ["rag_embedding_dim"], "dimensions", "")
    x.from_para("SI", "The index held", rf"on ({NUM}) CPU cores in ({NUM}) s \(({NUM}) ms per passage\)",
                ["rag_index_cores", "rag_index_build_s", "rag_embed_ms_per_passage"], "see name", "recorded")
    x.from_para("SI", "The index held", rf"CPU only, ({NUM}) s\)", ["rag_retriever_adaptation_s"], "s", "recorded")
    x.from_para("SI", "Three deployable systems were compared.", rf"drawn from the ({NUM})-article corpus", ["corpus_articles"], "articles", "")
    x.from_para("SI", "Development burden.", rf"Of the ({NUM}) GPU-hours, ({NUM}) were on V100 and ({NUM}) on L40S GPUs",
                ["accounting_gpu_h_total", "accounting_gpu_h_v100", "accounting_gpu_h_l40s"], "GPU-hours", "recorded")
    x.from_para("SI", "Development burden.", rf"({NUM}) jobs of the project were retained", ["accounting_jobs"], "jobs", "recorded")
    x.from_para("SI", "Answer quality.", rf"\(final checkpoint, mean ({NUM})\).*?off-the-shelf retriever \(({NUM})\).*?fine-tuned retriever \(({NUM})\)",
                ["judge_mean_ft", "judge_mean_rag_offshelf", "judge_mean_rag_adapted"], "judge score (1 to 5)", "reported")
    x.from_para("SI", "Acceptance q_a(τ) was the share", rf"Wilson 95% interval \(z = ({NUM})", ["wilson_z"], "", "")
    x.from_para("SI", "Commercial API energy per query", rf"the only provider-disclosed emission value is ({NUM}) g CO2e per query",
                ["api_co2e_disclosed_g_per_query"], "g CO2e per query", "reported by provider")
    x.from_para("SI", "The total cost of system a for N queries", rf"\(USD ({NUM}) for the fine-tuned model and ({NUM}) for retrieval\)",
                ["stated_cost_per_query_ft_usd", "stated_cost_per_query_rag_usd"], "USD per query",
                "stated as the values used (rounded)")
    x.from_para("Section 4.5", "An earlier 8-bit run", rf"GPU-hours \(({NUM})\)", ["llama_8bit_run_gpu_h"], "GPU-hours", "recorded")
    x.from_table("S19", "Total", 6, rf"({NUM}) GPU-hours", ["accounting_gpu_h_not_completed"], "GPU-hours")

    # --- Tables S15, S17, S19, S20, S23 as structured inputs ---
    def write(path, header, rows):
        p = os.path.join(ROOT, path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
        print(f"wrote {path}: {len(rows)} rows")

    write("cost/inputs/parameters.csv", ["name", "low", "mid", "high", "unit", "status", "source", "quote"],
          [[r[k] for k in ["name", "low", "mid", "high", "unit", "status", "source", "quote"]] for r in x.params])

    t = x.tables[2]  # S17
    rows, group = [], ""
    for r in t[1:]:
        if r[1] == "" and r[2] == "":
            group = r[0]
            continue
        m = re.fullmatch(rf"({NUM}) / ({NUM})", r[2])
        rows.append([r[0], r[1], group, num(m.group(1)), num(m.group(2)), "Table S17"])
    write("cost/inputs/api_prices.csv", ["model", "tier", "group", "usd_per_1M_input", "usd_per_1M_output", "source"], rows)

    t = x.tables[0]  # S15
    rows = []
    for r in t[1:]:
        m = re.fullmatch(r"(.+) \((\d+) × (L40S|V100)(?:, ([^)]+))?\)", r[0])
        rows.append([m.group(1), int(m.group(2)), m.group(3), m.group(4) or "", num(r[1]), "Table S15, column 2"])
    write("cost/inputs/training_runs.csv", ["model", "n_gpus", "gpu_type", "precision_note", "gpu_hours", "source"], rows)

    t = x.tables[4]  # S19
    rows = []
    for r in t[1:]:
        m = re.fullmatch(rf"({NUM})(?: \(\+({NUM}) core-hours\))?", r[2])
        rows.append([r[0], int(num(r[1])), num(m.group(1)), num(m.group(2)) if m.group(2) else 0.0, r[6], "Table S19"])
    write("cost/inputs/job_accounting.csv", ["stage", "jobs", "gpu_hours", "core_hours", "not_completed_as_reported", "source"], rows)

    t = x.tables[5]  # S20, column 1 labels carry compute amounts
    comp = []
    for label, pat, gtype in [("Teacher inference", rf"\(({NUM}) V100 GPU-hours\)", "V100"),
                              ("QA auditing", rf"\(({NUM}) GPU-hours\)", "unspecified")]:
        row = [r for r in t if r[0].startswith(label)][0]
        comp.append([label, gtype, num(re.search(pat, row[0]).group(1)), "", f"Table S20 row label: {row[0]}"])
    row = [r for r in t if r[0].startswith("Training or retriever adaptation")][0]
    m = re.search(rf"\(({NUM}) L40S GPU-hours\)", row[1])
    comp.append(["Training (fine-tuned model)", "L40S", num(m.group(1)), "", f"Table S20 cell: {row[1]}"])
    write("cost/inputs/rebuild_components.csv", ["component", "gpu_type", "gpu_hours", "core_hours", "source"], comp)

    t = x.tables[8]  # S23
    rows = []
    for r in t[1:]:
        for col, tau in [(1, 3), (2, 4)]:
            m = re.match(rf"({NUM})% \(({NUM})–({NUM})\)", r[col])
            pct = num(m.group(1))
            k = round(pct / 100 * 200)
            rows.append([r[0], tau, k, 200, pct, num(m.group(2)), num(m.group(3)), f"Table S23 column {col + 1}: {r[col]}"])
    write("cost/inputs/acceptance.csv", ["system", "score_threshold", "k_accepted", "n_judged", "reported_pct",
                                         "reported_wilson_low_pct", "reported_wilson_high_pct", "source"], rows)

    rows = []
    for i, t in x.tables.items():
        hdr = t[0]
        for ri, r in enumerate(t[1:], start=1):
            for ci, cell in enumerate(r[1:], start=1):
                rows.append([x.tnames[i], ri, r[0], hdr[ci], cell])
    write("cost/reference/si_tables.csv", ["table", "row", "row_label", "column", "cell_text"], rows)

    rows = [["SI", i, p] for i, p in enumerate(x.si_paras) if p.strip()] + \
           [["Section 4.5", i, p] for i, p in enumerate(x.sec_paras) if p.strip()]
    write("cost/reference/si_text.csv", ["document", "paragraph", "text"], rows)


if __name__ == "__main__":
    main()
