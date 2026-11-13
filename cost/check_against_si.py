"""Compare the model's outputs with the values reported in the SI and in Section 4.5.

A computed value matches if it equals the reported value at the precision the report shows (for
example, "0.94" to the nearest 0.01, "96,000" to the nearest 1,000, "1.9 million" to the nearest 0.1
million). Each comparison is labelled by what it rests on:

  independent           uses only values stated in the documents
  assumes V100 mid      uses the mid-case V100 power, which the SI does not state (cost/inputs/assumptions.csv)
  assumes device        uses a device type or core count the SI does not state
  back-solved input     uses an input derived from another reported result; a consistency check only
  circular              the reported value was itself used to derive an input; agreement proves nothing

Usage: python cost/check_against_si.py     (writes cost/outputs/check_against_si.csv, prints a summary)

The documents read are the 2026-11-02 drafts of the cost section and its SI, in which the cost
section was numbered 4.5 and its tables S15 to S24; cost/README.md maps them to the current numbering.
"""
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost_model as cm  # noqa: E402

TOK = re.compile(r"([0-9][0-9,]*(?:\.[0-9]+)?)( million)?(%)?")


def parse_numbers(text):
    outv = []
    for m in TOK.finditer(text):
        raw, mil, pct = m.groups()
        val = float(raw.replace(",", ""))
        if "." in raw:
            step = 10 ** -len(raw.split(".")[1])
        else:
            digits = raw.replace(",", "")
            tz = len(digits) - len(digits.rstrip("0"))
            step = 10 ** tz if tz and len(digits) > tz else 1
        if mil:
            val, step = val * 1e6, step * 1e6
        if pct:
            val, step = val / 100, step / 100
        outv.append((val, step, m.group(0)))
    return outv


def load_ref():
    tables = list(csv.DictReader(open(os.path.join(cm.ROOT, "cost/reference/si_tables.csv"))))
    text = list(csv.DictReader(open(os.path.join(cm.ROOT, "cost/reference/si_text.csv"))))
    return tables, text


TABLES, TEXT = load_ref()


def cell_by_label(table, label, col, exact=False):
    hits = [r for r in TABLES if r["table"] == table and (r["row_label"] == label if exact else r["row_label"].startswith(label))
            and r["column"].startswith(col)]
    assert len(hits) == 1, (table, label, col, len(hits))
    return hits[0]


def cell_by_row(table, row, col_index):
    hits = [r for r in TABLES if r["table"] == table and int(r["row"]) == row]
    return hits[col_index - 1]


def para(doc, anchor):
    hits = [r for r in TEXT if r["document"] == doc and anchor in r["text"]]
    assert len(hits) == 1, (doc, anchor, len(hits))
    return hits[0]


# ---------------------------------------------------------------- comparison list
# Each entry: (where, source_text, nth number in source_text, computed key or callable, case, circular?)
CHECKS = []


def T(table, label, col, idx, key, case, circular=False, exact=False):
    c = cell_by_label(table, label, col, exact)
    CHECKS.append((f"Table {table}, '{label}', '{col}'", c["cell_text"], idx, key, case, circular))


def R(table, row, col_index, idx, key, case, circular=False):
    c = cell_by_row(table, row, col_index)
    CHECKS.append((f"Table {table}, row {row} '{c['row_label'][:40]}', '{c['column'][:30]}'", c["cell_text"], idx, key, case, circular))


def P(doc, anchor, pattern, idx, key, case, circular=False):
    p = para(doc, anchor)
    m = re.search(pattern, p["text"])
    assert m, (doc, anchor, pattern)
    CHECKS.append((f"{doc} paragraph {p['paragraph']}: '{m.group(0)[:60]}'", m.group(0), idx, key, case, circular))


def build_checks():
    # Table S15
    for key, label in [("llama_3_1_8b", "Llama-3.1-8B"), ("qwen2_5_7b", "Qwen2.5-7B"),
                       ("mistral_nemo", "Mistral-Nemo"), ("qwen2_5_14b", "Qwen2.5-14B")]:
        for col, out, pairs in [("Facility energy", "fac_kWh", [(0, "low"), (1, "high")]),
                                ("CO2e", "co2_kg", [(0, "low"), (1, "high")]),
                                ("Water", "water_L", [(0, "low"), (1, "high")]),
                                ("Cost, USD (midpoint)", "cost_usd", [(0, "mid")]),
                                ("Cost, USD (rental band)", "cost_usd", [(0, "low"), (1, "high")])]:
            for idx, case in pairs:
                T("S15", label, col, idx, f"s15_{key}_{out}", case)
    # Table S16
    a = "Commercial API, terse"
    for idx, m in enumerate(["gemini_3_1_pro", "claude_opus_5", "gpt_5_6_luna", "claude_haiku_4_5"]):
        T("S16", a, "Cost", idx, f"s16_api__{m}__terse_cost_usd", "mid")
    T("S16", a, "Energy", 0, "s16_api_terse_kWh", "low")
    T("S16", a, "Energy", 1, "s16_api_terse_kWh", "high", circular=True)
    for col, k in [("CO2e", "co2_kg"), ("Water", "water_L")]:
        T("S16", a, col, 0, f"s16_api_terse_{k}", "low")
        T("S16", a, col, 1, f"s16_api_terse_{k}", "high")
    a = "Commercial API, verbose"
    for idx, m in enumerate(["gemini_3_1_pro", "claude_opus_5", "gpt_5_6_luna", "claude_haiku_4_5"]):
        T("S16", a, "Cost", idx, f"s16_api__{m}__verbose_cost_usd", "mid")
    for col, k in [("Energy", "kWh"), ("CO2e", "co2_kg"), ("Water", "water_L")]:
        T("S16", a, col, 0, f"s16_api_verbose_{k}", "low", circular=(k == "kWh"))
        T("S16", a, col, 1, f"s16_api_verbose_{k}", "high", circular=(k == "kWh"))
    a = "API with retrieval context"
    for idx, k in [(0, "s16_api__gpt_5_6_luna__rag_terse_cost_usd"), (1, "s16_api__claude_opus_5__rag_terse_cost_usd"),
                   (2, "s16_api__gpt_5_6_luna__rag_verbose_cost_usd"), (3, "s16_api__claude_opus_5__rag_verbose_cost_usd")]:
        T("S16", a, "Cost", idx, k, "mid")
    for col, k in [("Energy", "kWh"), ("CO2e", "co2_kg"), ("Water", "water_L")]:
        T("S16", a, col, 0, f"s16_api_rag_context_{k}", "low", circular=(k == "kWh"))
        T("S16", a, col, 1, f"s16_api_rag_context_{k}", "high", circular=(k == "kWh"))
    for sysk, label in [("ft", "Fine-tuned model, cluster"), ("rag", "Retrieval-augmented system, cluster")]:
        for idx, (end, case) in enumerate([("fast", "mid"), ("slow", "mid"), ("fast", "low"), ("slow", "high")]):
            T("S16", label, "Cost", idx, f"s16_{sysk}_{end}_cost_usd", case)
        T("S16", label, "Cost", 4, f"s16_{sysk}_fast_elec_usd", "low")
        T("S16", label, "Cost", 5, f"s16_{sysk}_slow_elec_usd", "high")
        for col, k in [("Energy", "fac_kWh"), ("CO2e", "co2_kg"), ("Water", "water_L")]:
            T("S16", label, col, 0, f"s16_{sysk}_fast_{k}", "low")
            T("S16", label, col, 1, f"s16_{sysk}_slow_{k}", "high")
    for sysk, label in [("ft", "Fine-tuned model, workstation"), ("rag", "Retrieval-augmented system, workstation")]:
        T("S16", label, "Cost", 0, f"s16_ws_{sysk}_elec_usd", "low")
        T("S16", label, "Cost", 1, f"s16_ws_{sysk}_elec_usd", "high")
        for col, k in [("Energy", "kWh"), ("CO2e", "co2_kg"), ("Water", "water_L")]:
            T("S16", label, col, 0, f"s16_ws_{sysk}_{k}", "low", circular=(k == "kWh"))
            T("S16", label, col, 1, f"s16_ws_{sysk}_{k}", "high", circular=(k == "kWh"))
    P("SI", "Note. Estimates. Terse and verbose", r"equal to [0-9.]+ kg per pass", 0, "s16_api_disclosed_co2_kg", "mid")
    P("SI", "Note. Estimates. Terse and verbose", r"[0-9.]+ to [0-9.]+ L per terse pass", 0, "s16_api_disclosed_water_L", "mid")
    # Table S17
    for m in cm.API_ALL:
        for col, scen in [("Terse", "terse"), ("Verbose", "verbose")]:
            T("S17", m, col, 0, f"s17__{cm.slug(m)}__{scen}", "mid", exact=True)
    # Table S19
    stages = {"PDF processing": "pdf_processing", "Teacher inference": "teacher_inference", "QA-pair auditing": "qa_pair_auditing",
              "Training": "training", "Evaluation, generation": "evaluation_generation_and_benchmarks", "Evaluation, LLM judge": "evaluation_llm_judge"}
    for label, s in stages.items():
        c = cell_by_label("S19", label, "Share")
        if c["cell_text"]:
            T("S19", label, "Share", 0, f"s19_share__{s}", "mid")
    T("S19", "Total", "GPU-hours", 0, "s19_stage_gpu_h_sum", "mid")
    T("S19", "Total", "Cost", 0, "s19_cost_usd", "mid")
    T("S19", "Total", "Water", 0, "s19_water_L", "mid")
    T("S19", "Total", "Not completed", 1, "s19_not_completed_share", "mid")
    note = "Note. Source: scheduler accounting"
    P("SI", note, r"cost USD [0-9,]+ and [0-9,]+", 0, "s19_cost_usd", "low")
    P("SI", note, r"cost USD [0-9,]+ and [0-9,]+", 1, "s19_cost_usd", "high")
    P("SI", note, r"water [0-9,]+ and [0-9,]+ L", 0, "s19_water_L", "low")
    P("SI", note, r"water [0-9,]+ and [0-9,]+ L", 1, "s19_water_L", "high")
    for i, case in enumerate(["low", "mid", "high"]):
        P("SI", note, r"CO2e [0-9,]+, [0-9,]+ \(midpoint\), and [0-9,]+ kg", i + 1, "s19_co2_kg", case)  # index 0 is the 2 of CO2e
        P("SI", note, r"facility energy [0-9,]+, [0-9,]+ \(midpoint\), and [0-9,]+ kWh", i, "s19_fac_kWh", case)
    P("SI", note, r"electricity-only cost USD [0-9,]+ to [0-9,]+", 0, "s19_elec_usd", "low")
    P("SI", note, r"electricity-only cost USD [0-9,]+ to [0-9,]+", 1, "s19_elec_usd", "high")
    # Table S20
    R("S20", 1, 1, 0, "s20_pdf_cost_usd", "mid", circular=True)
    R("S20", 2, 1, 0, "s20_teacher_cost_usd", "mid")
    R("S20", 3, 1, 0, "s20_audit_cost_usd", "mid", circular=True)
    R("S20", 4, 1, 0, "s20_train_cost_usd", "mid")
    R("S20", 4, 3, 0, "s20_adapt_cost_usd", "mid", circular=True)
    R("S20", 5, 2, 0, "s20_index_cost_usd", "mid")
    R("S20", 6, 1, 0, "s20_valid_ft_cost_usd", "mid", circular=True)
    R("S20", 6, 2, 0, "s20_valid_rag_cost_usd", "mid", circular=True)
    for col, sysk in [(1, "ft"), (2, "rag_off"), (3, "rag_ad")]:
        for row, k in [(7, f"D_{sysk}"), (8, f"s20_{sysk}_water_L"), (9, f"s20_{sysk}_co2_kg"), (10, f"s20_{sysk}_fac_kWh")]:
            for i, case in enumerate(["low", "mid", "high"]):
                R("S20", row, col, i, k, case)
        R("S20", 11, col, 0, f"s20_{sysk}_elec_usd", "low")
        R("S20", 11, col, 1, f"s20_{sysk}_elec_usd", "high")
    P("SI", "Note. Cost components are at the midpoint", r"derives [0-9]+% of its cost from teacher inference", 0, "s20_ft_teacher_share", "mid")
    P("SI", "Note. Cost components are at the midpoint", r"[0-9.]+% from training", 0, "s20_ft_train_share", "mid")
    # Table S21 and S6.7 / S6.9 text
    upd = cell_by_row("S21", 6, 1)["cell_text"]
    # numbers in the cell: 556, 16, 2.5, 0.10, 67, 100 (from "V100"), 4, 5.6, 63, 600, 0.33
    for idx, k in [(0, "s21_update_rag_s"), (2, "s21_update_rag_core_h"), (3, "s21_update_rag_usd"), (4, "s21_update_teacher_v100_h"),
                   (6, "s21_update_audit_h"), (8, "s21_update_ft_usd"), (9, "s21_update_ratio")]:
        CHECKS.append(("Table S21, row 6 'Cost of adding 1,000 articles'", upd, idx, k, "mid", False))
    R("S21", 4, 1, 0, "s21_flop_ret_gflop", "mid")
    R("S21", 2, 1, 5, "s21_adapt_usd", "mid", circular=True)  # numbers: 22, 71,000, 24,180, 6, 43, 4.3, ...
    P("SI", "The index held", r"\([0-9.]+ ms per passage\)", 0, "s21_ms_per_passage", "mid")
    P("SI", "The index held", r"[0-9.]+ GFLOP, against", 0, "s21_flop_ret_gflop", "mid")
    P("SI", "The index held", r"occupying [0-9]+ MB on disk.*?and ([0-9]+) MB in memory", 1, "s21_ram_MB", "mid")
    R("S21", 8, 1, 1, lambda o: min(o[f"s21_rag_multiplier__{cm.slug(m)}"]["mid"] for m in cm.API6), "mid")
    R("S21", 8, 1, 2, lambda o: max(o[f"s21_rag_multiplier__{cm.slug(m)}"]["mid"] for m in cm.API6), "mid")
    # Table S22, cluster break-even (rows 2 to 10)
    rows = [(2, "ft", "claude_opus_5"), (3, "ft", "gemini_3_1_pro"), (4, "ft", "claude_haiku_4_5"), (5, "ft", "gpt_5_6_luna"),
            (6, "rag_off", "claude_opus_5"), (7, "rag_off", "claude_haiku_4_5"), (8, "rag_off", "gpt_5_6_luna"),
            (9, "rag_ad", "claude_opus_5"), (10, "rag_ad", "gpt_5_6_luna")]
    for row, sysk, api in rows:
        for col, scen in [(1, "terse"), (2, "verbose")]:
            text = cell_by_row("S22", row, col)["cell_text"]
            key = f"be__{sysk}__{api}__{scen}"
            if text.startswith("none"):
                CHECKS.append((f"Table S22, row {row}, {scen}", text, "none", key, "mid", False))
            else:
                for i, case in enumerate(["mid", "low", "high"]):
                    R("S22", row, col, i, key, case)
    # Table S22, workstation (rows 12 to 15)
    for row, api in [(12, "claude_opus_5"), (13, "gemini_3_1_pro"), (14, "claude_haiku_4_5"), (15, "gpt_5_6_luna")]:
        R("S22", row, 1, 0, f"vstar__{api}__terse", "mid", circular=(row == 12))
        R("S22", row, 2, 0, f"vstar__{api}__verbose", "mid")
    R("S22", 12, 1, 1, "vstar_busy_h__claude_opus_5", "mid", circular=True)
    R("S22", 15, 1, 1, "vstar_busy_h__gpt_5_6_luna", "mid")
    R("S22", 15, 1, 2, lambda o: o["vstar_busy_h__gpt_5_6_luna"]["mid"] / 8760, "mid")
    note = "Note. Equations S17 and S18"
    P("SI", note, r"USD [0-9.]+ \(fine-tuned\)", 0, "c_ft", "mid")
    P("SI", note, r"[0-9.]+ \(retrieval\) at the slower end", 0, "c_rag", "mid")
    P("SI", note, r"after [0-9,]+ queries against Claude Opus 5", 0, "be_elec__ft__claude_opus_5", "mid")
    P("SI", note, r"and [0-9,]+ against GPT-5.6 Luna at terse output", 0, "be_elec__ft__gpt_5_6_luna", "mid")
    P("SI", note, r"off-the-shelf retriever after [0-9,]+ and [0-9,]+", 0, "be_elec__rag_off__claude_opus_5", "mid")
    P("SI", note, r"off-the-shelf retriever after [0-9,]+ and [0-9,]+", 1, "be_elec__rag_off__gpt_5_6_luna", "mid")
    for i, case in enumerate(["mid", "low", "high"]):
        P("SI", note, r"fixed annual cost of USD [0-9,]+ \([0-9,]+ to [0-9,]+\)", i, "ws_fixed_usd_per_year", case)
    for i, v in enumerate([10000, 100000, 1000000]):
        P("SI", note, r"cost per query of USD [0-9.]+, [0-9.]+, and [0-9.]+", i, f"ws_cost_per_query_at_{v}", "mid")
    # Table S23
    for row, sysk in [(1, "ft"), (2, "rag_off"), (3, "rag_ad")]:
        for col, t in [(1, 3), (2, 4)]:
            R("S23", row, col, 1, lambda o, k=f"q__{sysk}_t{t}_lo": 100 * o[k]["mid"], "mid")  # bounds are printed in percent without a % sign
            R("S23", row, col, 2, lambda o, k=f"q__{sysk}_t{t}_hi": 100 * o[k]["mid"], "mid")
        for col, k in [(3, f"cpa__{sysk}_t3_10000"), (4, f"cpa__{sysk}_t3_1000000"), (5, f"cpa__{sysk}_t3_10000000"),
                       (6, f"cpa__{sysk}_t4_1000000"), (7, f"cpa__{sysk}_t4_10000000")]:
            R("S23", row, col, 0, k, "mid")
    # Table S24
    for col, sysk in [(1, "ft"), (2, "rag_off")]:
        for i, (scen, t) in enumerate([("terse", 3), ("verbose", 3), ("terse", 4), ("verbose", 4)]):
            R("S24", 1, col, i + (1 if i >= 2 else 0), f"qreq__gpt_5_6_luna__{sysk}__{scen}_t{t}", "mid")
        text = cell_by_row("S24", 2, col)["cell_text"]
        CHECKS.append((f"Table S24, row 2 'Claude Opus 5', column {col}", text, "above1",
                       lambda o, s=sysk: min(o[f"qreq__claude_opus_5__{s}__{sc}_t{t}"]["mid"] for sc in ("terse", "verbose") for t in (3, 4)),
                       "mid", False))
    # Worked checks (S6.9) and S6.3
    w = "Training run (Llama-3.1-8B"
    P("SI", w, r"5\.43 × 0\.350 = [0-9.]+ kWh", 2, "s15_llama_3_1_8b_it_kWh", "mid")
    P("SI", w, r"intensity of 4\.23 L per IT-kWh gives [0-9.]+ L", 1, "s15_llama_3_1_8b_water_usavg_L", "mid")
    P("SI", w, r"\(39\.0 GPU-hours\) gives [0-9.]+ kWh", 1, "s15_llama_8bit_it_kWh", "mid")
    P("SI", w, r"kWh, [0-9.]+ to [0-9.]+ kg CO2e", 0, "s15_llama_8bit_co2_kg", "low")
    P("SI", w, r"kWh, [0-9.]+ to [0-9.]+ kg CO2e", 1, "s15_llama_8bit_co2_kg", "high")
    P("SI", w, r"and [0-9.]+ to [0-9.]+ L\.$", 0, "s15_llama_8bit_water_L", "low")
    P("SI", w, r"and [0-9.]+ to [0-9.]+ L\.$", 1, "s15_llama_8bit_water_L", "high")
    P("SI", "Break-even. For the fine-tuned model", r"= ([0-9,]+) queries", 0, "be__ft__claude_opus_5__terse", "mid")
    P("SI", "Break-even. For the fine-tuned model", r"= USD 0\.0033,", 0, "c_api__claude_opus_5__terse", "mid")
    P("SI", "Break-even. For the fine-tuned model", r"= USD 0\.000138 is", 0, "c_api__gpt_5_6_luna__terse", "mid")
    P("SI", "Cost per acceptable answer. For the fine-tuned", r"= USD 466", 0, lambda o: o["D_ft"]["mid"] + 1e6 * o["c_ft"]["mid"], "mid")
    P("SI", "Cost per acceptable answer. For the fine-tuned", r"TC = 6 \+ 340 = USD 346", 2,
      lambda o: o["D_rag_off"]["mid"] + 1e6 * o["c_rag"]["mid"], "mid")
    P("SI", "Cost per acceptable answer. For the fine-tuned", r"= 0\.13 \(Equation S21\)", 0, "qreq__gpt_5_6_luna__ft__terse_t3", "mid")
    P("SI", "Water was the sum of on-site", r"combined intensities of [0-9.]+, [0-9.]+, and [0-9.]+", 0, "combined_water", "low")
    P("SI", "Water was the sum of on-site", r"combined intensities of [0-9.]+, [0-9.]+, and [0-9.]+", 1, "combined_water", "mid")
    P("SI", "Water was the sum of on-site", r"combined intensities of [0-9.]+, [0-9.]+, and [0-9.]+", 2, "combined_water", "high")
    P("SI", "Water was the sum of on-site", r"give [0-9.]+ L per IT-kWh, which lies", 0, "us_avg_combined", "mid")
    for i, case in enumerate(["low", "mid", "high"]):
        P("SI", "For the commercial APIs, water was recomputed", r"understated combined water by [0-9]+%, [0-9]+%, and [0-9]+%", i,
          "grid_only_understatement", case)
    P("SI", "Time per query.", r"fine-tuned model \([0-9.]+ to [0-9.]+ s\)", 0, "tau_ft_fast", "mid")
    P("SI", "Time per query.", r"fine-tuned model \([0-9.]+ to [0-9.]+ s\)", 1, "tau_ft_slow", "mid")
    P("SI", "Time per query.", r"retrieval-augmented system \([0-9.]+ to [0-9.]+ s\)", 0, "tau_rag_fast", "mid")
    P("SI", "Time per query.", r"retrieval-augmented system \([0-9.]+ to [0-9.]+ s\)", 1, "tau_rag_slow", "mid")
    P("SI", "One pass of the retrieval-augmented system.", r"The time per query is [0-9.]+ to [0-9.]+ times", 0, "rag_time_ratio_min", "mid")
    P("SI", "One pass of the retrieval-augmented system.", r"The time per query is [0-9.]+ to [0-9.]+ times", 1, "rag_time_ratio_max", "mid")
    # Section 4.5 values not in a table
    s = "Section 4.5"
    P(s, "Energy, emissions, and water per pass", r"The resulting [0-9.]+ to [0-9.]+ Wh per query", 0, "s16_ft_fast_wh_per_query", "mid")
    P(s, "Energy, emissions, and water per pass", r"The resulting [0-9.]+ to [0-9.]+ Wh per query", 1, "s16_ft_slow_wh_per_query", "mid")
    P(s, "Energy, emissions, and water per pass", r"retrieval required [0-9.]+ to [0-9.]+ times its compute", 0, "rag_time_ratio_min", "mid")
    P(s, "Energy, emissions, and water per pass", r"retrieval required [0-9.]+ to [0-9.]+ times its compute", 1, "rag_time_ratio_max", "mid")
    P(s, "Energy, emissions, and water per pass", r"used [0-9]+ to [0-9]+ times less energy", 0,
      lambda o: o["s16_api_terse_kWh"]["low"] / o["s16_ft_slow_fac_kWh"]["high"], "mid")
    P(s, "Energy, emissions, and water per pass", r"used [0-9]+ to [0-9]+ times less energy", 1,
      lambda o: o["s16_api_terse_kWh"]["high"] / o["s16_ft_fast_fac_kWh"]["low"], "mid")
    P(s, "At midpoint rental prices", r"USD [0-9.]+ to [0-9.]+ per query for the fine-tuned model", 0, "c_ft_fast", "mid")
    P(s, "At midpoint rental prices", r"USD [0-9.]+ to [0-9.]+ per query for the fine-tuned model", 1, "c_ft", "mid")
    P(s, "At midpoint rental prices", r"and [0-9.]+ to [0-9.]+ with retrieval", 0, "c_rag_fast", "mid")
    P(s, "At midpoint rental prices", r"and [0-9.]+ to [0-9.]+ with retrieval", 1, "c_rag", "mid")
    flag = lambda o, k: o[k]["mid"]
    P(s, "For the fine-tuned model on the cluster it was", r"cost [0-9]+ to [0-9]+ times the fine-tuned model", 0,
      lambda o: flag(o, "s16_api__gemini_3_1_pro__terse_cost_usd") / o["s16_ft_slow_cost_usd"]["mid"], "mid")
    P(s, "For the fine-tuned model on the cluster it was", r"cost [0-9]+ to [0-9]+ times the fine-tuned model", 1,
      lambda o: flag(o, "s16_api__claude_opus_5__terse_cost_usd") / o["s16_ft_fast_cost_usd"]["mid"], "mid")
    P(s, "For the fine-tuned model on the cluster it was", r"and [0-9]+ to [0-9]+ times the retrieval-augmented system", 0,
      lambda o: flag(o, "s16_api__gemini_3_1_pro__terse_cost_usd") / o["s16_rag_slow_cost_usd"]["mid"], "mid")
    P(s, "For the fine-tuned model on the cluster it was", r"and [0-9]+ to [0-9]+ times the retrieval-augmented system", 1,
      lambda o: flag(o, "s16_api__claude_opus_5__terse_cost_usd") / o["s16_rag_fast_cost_usd"]["mid"], "mid")
    P(s, "Beyond the final run", r"equivalent to USD [0-9.]+ thousand to [0-9.]+ thousand", 0, lambda o: o["s19_cost_usd"]["low"] / 1000, "mid")
    P(s, "Beyond the final run", r"equivalent to USD [0-9.]+ thousand to [0-9.]+ thousand", 1, lambda o: o["s19_cost_usd"]["high"] / 1000, "mid")


# ---------------------------------------------------------------- dependency labels

def dependency_kinds():
    vals, meta = cm.load_inputs()
    exprs = {k: e for _, k, _, _, e in cm.OUTPUTS}
    memo = {}

    def kinds(name):
        if name in memo:
            return memo[name]
        if name in meta:
            k = meta[name]["kind"]
            memo[name] = {k} if not k.startswith("stated") and not k.startswith("derived") else set()
            return memo[name]
        e = exprs[name]
        es = e.values() if isinstance(e, dict) else [e]
        s = set()
        for x in es:
            for n, _ in cm.refs(x):
                s |= kinds(n)
        memo[name] = s
        return s
    return kinds


def compare(text, idx, comp):
    if idx == "none":
        return "none", "", comp == "none", ""
    if idx == "above1":
        return "above 100%", "", isinstance(comp, float) and comp > 1, ""
    rv, step, rep = parse_numbers(text)[idx]
    ok = isinstance(comp, float) and abs(comp - rv) <= step / 2 + 1e-12 * max(1, abs(rv))
    gap = (comp - rv) / rv if isinstance(comp, float) and rv else ""
    return rep, step, ok, gap


def main():
    build_checks()
    rows, vals, _ = cm.evaluate()
    o = {r["key"]: {c: r[c] for c in cm.CASES} for r in rows}
    # Second pass: the SI (S6.6) states that its break-even and acceptance calculations used the rounded
    # per-query costs USD 0.000164 and 0.000340; rerun with exactly those values for comparison.
    stated = {"c_ft": vals["stated_cost_per_query_ft_usd"], "c_rag": vals["stated_cost_per_query_rag_usd"]}
    rows2, _, _ = cm.evaluate(overrides=stated)
    o2 = {r["key"]: {c: r[c] for c in cm.CASES} for r in rows2}
    kinds = dependency_kinds()
    report = []
    for where, text, idx, key, case, circular in CHECKS:
        comp = key(o) if callable(key) else o[key][case]
        comp2 = key(o2) if callable(key) else o2[key][case]
        deps = set()
        if not callable(key):
            deps = kinds(key)
        else:
            import inspect
            src = inspect.getsource(key)
            for n in re.findall(r'o\["([A-Za-z0-9_]+)"\]|o\[f"([^"]+)"\]', src):
                for nn in n:
                    if nn and "{" not in nn:
                        deps |= kinds(nn)
            if "s21_rag_multiplier" in src or "qreq__claude_opus_5" in src:
                deps |= set()
        if circular:
            basis = "circular"
        elif "back-solved" in deps:
            basis = "back-solved input"
        elif "device" in deps:
            basis = "assumes device"
        elif "midpoint" in deps:
            basis = "assumes V100 mid"
        else:
            basis = "independent"
        rep, step, ok, gap = compare(text, idx, comp)
        _, _, ok2, _ = compare(text, idx, comp2)
        changed = comp2 != comp
        report.append({"where": where, "reported": rep, "precision": step, "computed": comp, "case": case,
                       "key": key if isinstance(key, str) else "derived (see check script)", "basis": basis,
                       "status": "match" if ok else "differs", "relative_gap": gap,
                       "computed_with_si_rounded_cost_per_query": comp2 if changed else "",
                       "status_with_si_rounded_cost_per_query": ("match" if ok2 else "differs") if changed else ""})
    p = os.path.join(cm.ROOT, "cost", "outputs", "check_against_si.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]), lineterminator="\n")
        w.writeheader()
        for r in report:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    from collections import Counter
    c = Counter((r["basis"], r["status"]) for r in report)
    print(f"{len(report)} comparisons written to cost/outputs/check_against_si.csv")
    for b in ["independent", "assumes V100 mid", "assumes device", "back-solved input", "circular"]:
        print(f"  {b:18s} match {c[(b, 'match')]:4d}   differs {c[(b, 'differs')]:3d}")
    aff = [r for r in report if r["status_with_si_rounded_cost_per_query"]]
    print(f"Comparisons affected by the per-query cost: {len(aff)}; matches with computed costs "
          f"{sum(r['status'] == 'match' for r in aff)}, with the SI's rounded costs "
          f"{sum(r['status_with_si_rounded_cost_per_query'] == 'match' for r in aff)}")
    print("Differences:")
    for r in report:
        if r["status"] == "differs":
            g = f"{r['relative_gap']:+.2%}" if isinstance(r["relative_gap"], float) else ""
            comp = f"{r['computed']:.6g}" if isinstance(r["computed"], float) else r["computed"]
            alt = f" | with SI rounded cost per query: {r['status_with_si_rounded_cost_per_query']}" if r["status_with_si_rounded_cost_per_query"] else ""
            print(f"  [{r['basis']}] {r['where']}: reported {r['reported']} ({r['case']}), computed {comp} {g}{alt}")


if __name__ == "__main__":
    main()
