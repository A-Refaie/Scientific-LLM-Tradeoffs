"""Cost and environmental-footprint model of manuscript Sections 2.4 and 3.5 and SI Sections S8 and S14
(Equations S1 to S25).

Every output is defined once, as a formula over named inputs, in OUTPUTS below. The same formula is
evaluated here in Python and written into cost/cost_model.xlsx as a live Excel formula
(cost/build_workbook.py), so the two cannot drift apart.

Inputs (all in cost/inputs/):
    parameters.csv          values stated in the cost section and its SI, extracted by tools/extract_inputs.py
    assumptions.csv         values the documents do not state, derived by tools/derive_assumptions.py
    api_prices.csv, training_runs.csv, job_accounting.csv, rebuild_components.csv, acceptance.csv

Cases: every quantity has a low, mid and high case in which all uncertain inputs take their low,
central or high value together (SI S6.1). `name@mid` forces one case of an input.

Usage:
    python cost/cost_model.py            writes cost/outputs/cost_model_outputs.csv
"""
import csv
import math
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CASES = ("low", "mid", "high")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ---------------------------------------------------------------- inputs

def load_inputs():
    """Return {name: {case: value or None}} and {name: metadata}."""
    vals, meta = {}, {}

    def put(name, low, mid, high, unit, kind, source):
        if name in vals and kind not in ("midpoint",):
            raise ValueError(f"duplicate input {name}")
        conv = lambda x: None if x in ("", None) else float(x)
        vals[name] = {"low": conv(low), "mid": conv(mid), "high": conv(high)}
        meta[name] = {"unit": unit, "kind": kind, "source": source}

    d = os.path.join(ROOT, "cost", "inputs")
    for r in csv.DictReader(open(os.path.join(d, "parameters.csv"))):
        put(r["name"], r["low"], r["mid"], r["high"], r["unit"], "stated" + (f" ({r['status']})" if r["status"] else ""),
            f"{r['source']}: \"{r['quote']}\"")
    for r in csv.DictReader(open(os.path.join(d, "assumptions.csv"))):
        put(r["name"], r["low"], r["mid"], r["high"], r["unit"], r["kind"], r["basis"])
    for r in csv.DictReader(open(os.path.join(d, "api_prices.csv"))):
        s = slug(r["model"])
        put(f"price_in__{s}", r["usd_per_1M_input"], r["usd_per_1M_input"], r["usd_per_1M_input"], "USD per 1M tokens", "stated", f"{r['source']}: {r['model']}")
        put(f"price_out__{s}", r["usd_per_1M_output"], r["usd_per_1M_output"], r["usd_per_1M_output"], "USD per 1M tokens", "stated", f"{r['source']}: {r['model']}")
    for r in csv.DictReader(open(os.path.join(d, "training_runs.csv"))):
        s = slug(r["model"])
        put(f"train_gpu_h__{s}", r["gpu_hours"], r["gpu_hours"], r["gpu_hours"], f"GPU-hours ({r['gpu_type']})", "stated", f"{r['source']}: {r['model']}")
    for r in csv.DictReader(open(os.path.join(d, "job_accounting.csv"))):
        s = slug(r["stage"].split("(")[0])
        put(f"acct_gpu_h__{s}", r["gpu_hours"], r["gpu_hours"], r["gpu_hours"], "GPU-hours", "stated", f"{r['source']}: {r['stage']}")
        put(f"acct_core_h__{s}", r["core_hours"], r["core_hours"], r["core_hours"], "core-hours", "stated", f"{r['source']}: {r['stage']}")
    names = {"Teacher inference": "rebuild_teacher_v100_gpu_h", "QA auditing": "rebuild_audit_gpu_h",
             "Training (fine-tuned model)": "rebuild_train_l40s_gpu_h"}
    for r in csv.DictReader(open(os.path.join(d, "rebuild_components.csv"))):
        put(names[r["component"]], r["gpu_hours"], r["gpu_hours"], r["gpu_hours"], "GPU-hours", "stated", r["source"])
    sysmap = {"Fine-tuned model": "ft", "Retrieval, off-the-shelf retriever": "rag_off", "Retrieval, adapted retriever": "rag_ad"}
    for r in csv.DictReader(open(os.path.join(d, "acceptance.csv"))):
        n = f"acc_k__{sysmap[r['system']]}_t{r['score_threshold']}"
        put(n, r["k_accepted"], r["k_accepted"], r["k_accepted"], "items", "derived from stated %",
            f"{r['source']}; k = {r['reported_pct']}% x {r['n_judged']}")
    put("acc_n", 200, 200, 200, "items", "stated", "SI S6.2 and Table S23 note: each system's own 200 judged items")
    return vals, meta


# ---------------------------------------------------------------- outputs

OUTPUTS = []  # (sheet, key, label, unit, expr) ; expr is a str or {case: str}


def out(sheet, key, label, unit, expr):
    OUTPUTS.append((sheet, key, label, unit, expr))


API6 = ["Claude Opus 5", "GPT-5.6 Sol", "Gemini 3.1 Pro", "Claude Haiku 4.5", "Gemini 3.7 Flash", "GPT-5.6 Luna"]
API_ALL = API6 + ["Claude Fable 5.1", "Claude Opus 5.5", "Claude Haiku 5.5", "GPT-6 Astra", "GPT-6.1 Sol", "GPT-6 Luna",
                  "Gemini 4 Argon (to 2026-11-30)", "Gemini 4 Argon (from 2026-12-01)",
                  "Gemini 3.8 Flash (to 2026-12-31)", "Gemini 3.8 Flash (from 2027-01-01)"]
SYSTEMS = {"ft": "Fine-tuned model", "rag_off": "Retrieval, off-the-shelf retriever", "rag_ad": "Retrieval, adapted retriever"}


def define():
    F = "Factors"
    out(F, "combined_water", "Combined water intensity WUE + PUE x EWIF (Eq. S4)", "L per IT-kWh", "wue_L_per_ITkWh + pue*ewif_L_per_kWh")
    out(F, "us_avg_combined", "US-average combined water intensity (Li et al. factors)", "L per IT-kWh",
        "us_avg_wue_L_per_ITkWh + us_avg_pue*us_avg_ewif_L_per_kWh")
    out(F, "grid_only_understatement", "Share of combined water missed when counting generation only (Eq. S7 vs S4)", "fraction",
        "wue_L_per_ITkWh/(wue_L_per_ITkWh + pue*ewif_L_per_kWh)")
    out(F, "tau_ft_fast", "Fine-tuned model, GPU time per query, fast end (shortest job / most items; Eq. S12)", "s",
        "ft_job_time_s@low/benchmark_job_items@high")
    out(F, "tau_ft_slow", "Fine-tuned model, GPU time per query, slow end (longest job / fewest items)", "s",
        "ft_job_time_s@high/benchmark_job_items@low")
    out(F, "tau_rag_fast", "Retrieval system, GPU time per query, fast end", "s", "rag_job_time_s@low/benchmark_job_items@high")
    out(F, "tau_rag_slow", "Retrieval system, GPU time per query, slow end", "s", "rag_job_time_s@high/benchmark_job_items@low")
    out(F, "rag_time_ratio_min", "Retrieval / fine-tuned time per query, smallest ratio", "ratio", "tau_rag_fast/tau_ft_slow")
    out(F, "rag_time_ratio_max", "Retrieval / fine-tuned time per query, largest ratio", "ratio", "tau_rag_slow/tau_ft_fast")
    out(F, "tokens_in_rag", "Input tokens with retrieval context (Eq. S11)", "tokens",
        "tokens_in + rag_passages_k*rag_words_per_passage*rag_tokens_per_word")

    # ---- Table S15: training runs (Eqs. S1 to S4, S8)
    T = "S18_training"
    runs = [("llama_3_1_8b", "l40s"), ("qwen2_5_7b", "l40s"), ("mistral_nemo", "v100"), ("qwen2_5_14b", "v100")]
    for m, g in runs + [("llama_8bit", "l40s")]:
        gh = "llama_8bit_run_gpu_h" if m == "llama_8bit" else f"train_gpu_h__{m}"
        lab = "Llama-3.1-8B, earlier 8-bit run (2 x L40S)" if m == "llama_8bit" else m
        out(T, f"s15_{m}_it_kWh", f"{lab}: IT energy (Eq. S1)", "kWh", f"{gh}*power_{g}_W/1000")
        out(T, f"s15_{m}_fac_kWh", f"{lab}: facility energy (Eq. S2)", "kWh", f"s15_{m}_it_kWh*pue")
        out(T, f"s15_{m}_co2_kg", f"{lab}: CO2e (Eq. S3)", "kg", f"s15_{m}_fac_kWh*grid_g_co2e_per_kWh/1000")
        out(T, f"s15_{m}_water_L", f"{lab}: combined water (Eq. S4)", "L", f"s15_{m}_it_kWh*combined_water")
        out(T, f"s15_{m}_cost_usd", f"{lab}: cloud-equivalent cost (Eq. S8)", "USD", f"{gh}*rent_{g}_usd_per_gpu_h")
    out(T, "s15_llama_3_1_8b_water_usavg_L", "llama_3_1_8b: water at the US-average intensity", "L",
        "s15_llama_3_1_8b_it_kWh*us_avg_combined")

    # ---- Table S16: one pass over the benchmark
    T = "one_pass"
    for sysk, lab in [("ft", "Fine-tuned model"), ("rag", "Retrieval-augmented system")]:
        for end in ("fast", "slow"):
            tau = f"tau_{sysk}_{end}"
            p = f"s16_{sysk}_{end}"
            out(T, f"{p}_wh_per_query", f"{lab}, cluster, {end} end: IT energy per query (Eq. S13)", "Wh", f"{tau}*power_l40s_W/3600")
            out(T, f"{p}_gpu_h", f"{lab}, cluster, {end} end: GPU-hours per pass", "GPU-hours", f"{tau}*n_benchmark_items/3600")
            out(T, f"{p}_it_kWh", f"{lab}, cluster, {end} end: IT energy per pass", "kWh", f"{p}_gpu_h*power_l40s_W/1000")
            out(T, f"{p}_fac_kWh", f"{lab}, cluster, {end} end: facility energy per pass", "kWh", f"{p}_it_kWh*pue")
            out(T, f"{p}_co2_kg", f"{lab}, cluster, {end} end: CO2e per pass", "kg", f"{p}_fac_kWh*grid_g_co2e_per_kWh/1000")
            out(T, f"{p}_water_L", f"{lab}, cluster, {end} end: combined water per pass", "L", f"{p}_it_kWh*combined_water")
            out(T, f"{p}_cost_usd", f"{lab}, cluster, {end} end: cloud-equivalent cost per pass (Eq. S14)", "USD",
                f"{p}_gpu_h*rent_l40s_usd_per_gpu_h")
            out(T, f"{p}_elec_usd", f"{lab}, cluster, {end} end: electricity-only cost per pass (Eq. S9)", "USD",
                f"{p}_fac_kWh*price_electricity_cluster_usd_per_kWh")
        # workstation (Eq. S6, S16); low case = fast end and smallest slowdown, high = slow end and largest
        p = f"s16_ws_{sysk}"
        out(T, f"{p}_kWh", f"{lab}, workstation: wall energy per pass", "kWh",
            {"low": f"tau_{sysk}_fast*ws_slowdown@low*n_benchmark_items*ws_active_power_W/3.6e6",
             "high": f"tau_{sysk}_slow*ws_slowdown@high*n_benchmark_items*ws_active_power_W/3.6e6"})
        out(T, f"{p}_co2_kg", f"{lab}, workstation: CO2e per pass", "kg", f"{p}_kWh*grid_g_co2e_per_kWh/1000")
        out(T, f"{p}_water_L", f"{lab}, workstation: water per pass, generation only (Eq. S6)", "L", f"{p}_kWh*ewif_L_per_kWh")
        out(T, f"{p}_elec_usd", f"{lab}, workstation: electricity cost per pass", "USD", f"{p}_kWh*price_electricity_workstation_usd_per_kWh")
    for scen, toks_in, toks_out in [("terse", "tokens_in", "tokens_out_terse"), ("verbose", "tokens_in", "tokens_out_verbose"),
                                    ("rag_terse", "tokens_in_rag", "tokens_out_terse"), ("rag_verbose", "tokens_in_rag", "tokens_out_verbose")]:
        for m in API6:
            s = slug(m)
            out(T, f"c_api__{s}__{scen}", f"{m}, {scen}: cost per query (Eq. S10)", "USD",
                f"({toks_in}*price_in__{s} + {toks_out}*price_out__{s})/1e6")
            out(T, f"s16_api__{s}__{scen}_cost_usd", f"{m}, {scen}: cost per pass", "USD", f"c_api__{s}__{scen}*n_benchmark_items")
    for scen in ("terse", "verbose", "rag_context"):
        e = ({"low": "api_energy_disclosed_Wh_per_query*n_benchmark_items/1000",
              "high": "api_energy_Wh_per_query_terse*n_benchmark_items/1000"} if scen == "terse" else
             {"low": f"api_energy_Wh_per_query_{scen}*n_benchmark_items/1000",
              "high": f"api_energy_Wh_per_query_{scen}*n_benchmark_items/1000"})
        out(T, f"s16_api_{scen}_kWh", f"Commercial API, {scen}: energy per pass", "kWh", e)
        out(T, f"s16_api_{scen}_co2_kg", f"Commercial API, {scen}: CO2e per pass (Eq. S3)", "kg",
            f"s16_api_{scen}_kWh*grid_g_co2e_per_kWh/1000")
        out(T, f"s16_api_{scen}_water_L", f"Commercial API, {scen}: recomputed water per pass (Eq. S5)", "L",
            f"s16_api_{scen}_kWh*(ewif_L_per_kWh + wue_L_per_ITkWh/pue)")
    out(T, "s16_api_disclosed_co2_kg", "Commercial API: provider-disclosed CO2e per terse pass", "kg",
        "api_co2e_disclosed_g_per_query*n_benchmark_items/1000")
    out(T, "s16_api_disclosed_water_L", "Commercial API: provider-disclosed water per terse pass", "L",
        "api_water_disclosed_mL_per_query*n_benchmark_items/1000")

    # ---- Table S17: pass cost for all listed models
    T = "S3_api_prices"
    for m in API_ALL:
        s = slug(m)
        for scen, toks_out in [("terse", "tokens_out_terse"), ("verbose", "tokens_out_verbose")]:
            out(T, f"s17__{s}__{scen}", f"{m}: {scen} pass cost", "USD",
                f"(tokens_in*price_in__{s} + {toks_out}*price_out__{s})/1e6*n_benchmark_items")

    # ---- Table S19: all project jobs (totals; per-stage cost and water need per-job records)
    T = "S20_all_jobs"
    stages = ["pdf_processing", "teacher_inference", "qa_pair_auditing", "training", "retrieval_index_and_retriever_adaptation",
              "evaluation_generation_and_benchmarks", "evaluation_llm_judge"]
    out(T, "s19_core_h_total", "CPU core-hours shown in Table S19", "core-hours", " + ".join(f"acct_core_h__{s}" for s in stages))
    out(T, "s19_stage_gpu_h_sum", "Sum of stage GPU-hours (check against the total row)", "GPU-hours",
        " + ".join(f"acct_gpu_h__{s}" for s in stages))
    for s in stages:
        out(T, f"s19_share__{s}", f"{s}: share of GPU-hours (Eq. S25)", "fraction", f"acct_gpu_h__{s}/accounting_gpu_h_total")
    out(T, "s19_not_completed_share", "Share of GPU-hours in jobs that did not complete (Eq. S25)", "fraction",
        "accounting_gpu_h_not_completed/accounting_gpu_h_total")
    out(T, "s19_it_kWh", "All jobs: IT energy (Eq. S1)", "kWh",
        "accounting_gpu_h_v100*power_v100_W/1000 + accounting_gpu_h_l40s*power_l40s_W/1000 + s19_core_h_total*power_cpu_core_W/1000")
    out(T, "s19_fac_kWh", "All jobs: facility energy", "kWh", "s19_it_kWh*pue")
    out(T, "s19_co2_kg", "All jobs: CO2e", "kg", "s19_fac_kWh*grid_g_co2e_per_kWh/1000")
    out(T, "s19_water_L", "All jobs: combined water", "L", "s19_it_kWh*combined_water")
    out(T, "s19_cost_usd", "All jobs: cloud-equivalent cost (Eq. S8)", "USD",
        "accounting_gpu_h_v100*rent_v100_usd_per_gpu_h + accounting_gpu_h_l40s*rent_l40s_usd_per_gpu_h + s19_core_h_total*rent_cpu_usd_per_core_h")
    out(T, "s19_elec_usd", "All jobs: electricity-only cost (Eq. S9)", "USD", "s19_fac_kWh*price_electricity_cluster_usd_per_kWh")

    # ---- Table S20: minimal clean rebuild
    T = "S21_rebuild"
    out(T, "s20_index_core_h", "Index build, core-hours", "core-hours", "rag_index_build_s*rag_index_cores/3600")
    out(T, "s20_adapt_core_h", "Retriever adaptation, core-hours", "core-hours", "rag_retriever_adaptation_s*retriever_adaptation_cores/3600")
    comps = {  # component: (v100 GPU-h, l40s GPU-h, core-h)
        "pdf": ("0", "0", "rebuild_pdf_core_h"),
        "teacher": ("rebuild_teacher_v100_gpu_h", "0", "0"),
        "audit": ("0", "rebuild_audit_gpu_h*rebuild_audit_gpu_is_l40s", "0"),
        "train": ("0", "rebuild_train_l40s_gpu_h", "0"),
        "adapt": ("0", "0", "s20_adapt_core_h"),
        "index": ("0", "0", "s20_index_core_h"),
        "valid_ft": ("0", "rebuild_validation_ft_l40s_gpu_h", "0"),
        "valid_rag": ("0", "rebuild_validation_rag_l40s_gpu_h", "0"),
    }
    for c, (v, l, k) in comps.items():
        out(T, f"s20_{c}_cost_usd", f"Component '{c}': cloud-equivalent cost", "USD",
            f"{v}*rent_v100_usd_per_gpu_h + {l}*rent_l40s_usd_per_gpu_h + {k}*rent_cpu_usd_per_core_h")
        out(T, f"s20_{c}_it_kWh", f"Component '{c}': IT energy", "kWh",
            f"{v}*power_v100_W/1000 + {l}*power_l40s_W/1000 + {k}*power_cpu_core_W/1000")
    members = {"ft": ["pdf", "teacher", "audit", "train", "valid_ft"],
               "rag_off": ["pdf", "index", "valid_rag"],
               "rag_ad": ["pdf", "teacher", "audit", "adapt", "index", "valid_rag"]}
    for sysk, comp_list in members.items():
        lab = SYSTEMS[sysk]
        out(T, f"D_{sysk}", f"{lab}: total cost (development cost D)", "USD", " + ".join(f"s20_{c}_cost_usd" for c in comp_list))
        out(T, f"s20_{sysk}_it_kWh", f"{lab}: IT energy", "kWh", " + ".join(f"s20_{c}_it_kWh" for c in comp_list))
        out(T, f"s20_{sysk}_fac_kWh", f"{lab}: facility energy", "kWh", f"s20_{sysk}_it_kWh*pue")
        out(T, f"s20_{sysk}_co2_kg", f"{lab}: CO2e", "kg", f"s20_{sysk}_fac_kWh*grid_g_co2e_per_kWh/1000")
        out(T, f"s20_{sysk}_water_L", f"{lab}: combined water", "L", f"s20_{sysk}_it_kWh*combined_water")
        out(T, f"s20_{sysk}_elec_usd", f"{lab}: electricity-only cost", "USD", f"s20_{sysk}_fac_kWh*price_electricity_cluster_usd_per_kWh")
    out(T, "s20_ft_teacher_share", "Fine-tuned model: teacher-inference share of cost (midpoint)", "fraction", "s20_teacher_cost_usd@mid/D_ft@mid")
    out(T, "s20_ft_train_share", "Fine-tuned model: training share of cost (midpoint)", "fraction", "s20_train_cost_usd@mid/D_ft@mid")
    out(T, "s20_rag_off_vs_ft_cost_ratio", "Fine-tuned / off-the-shelf retrieval development cost (midpoint)", "ratio", "D_ft@mid/D_rag_off@mid")

    # ---- Table S21: retrieval system, update cost (Eqs. S22 to S24)
    T = "retrieval"
    out(T, "s21_ms_per_passage", "Embedding time per passage (index build)", "ms", "rag_index_build_s/rag_index_passages*1000")
    out(T, "s21_flop_ret_gflop", "Retrieval compute per query, 2 n_p d (Eq. S22)", "GFLOP", "2*rag_index_passages*rag_embedding_dim/1e9")
    out(T, "s21_ram_MB", "Index memory, 4 n_p d bytes (Eq. S22)", "MB", "4*rag_index_passages*rag_embedding_dim/1e6")
    out(T, "s21_update_rag_s", "Adding 1,000 articles: retrieval embedding time (Eq. S23)", "s",
        "1000*(rag_index_passages/corpus_articles)*rag_embed_ms_per_passage/1000")
    out(T, "s21_update_rag_core_h", "Adding 1,000 articles: retrieval core-hours", "core-hours", "s21_update_rag_s*rag_index_cores/3600")
    out(T, "s21_update_rag_usd", "Adding 1,000 articles: retrieval cost", "USD", "s21_update_rag_core_h*rent_cpu_usd_per_core_h")
    out(T, "s21_update_teacher_v100_h", "Adding 1,000 articles: teacher inference", "GPU-hours", "rebuild_teacher_v100_gpu_h*1000/corpus_articles")
    out(T, "s21_update_audit_h", "Adding 1,000 articles: QA auditing", "GPU-hours", "rebuild_audit_gpu_h*1000/corpus_articles")
    out(T, "s21_update_ft_usd", "Adding 1,000 articles: fine-tuning cost (Eq. S24)", "USD",
        "s21_update_teacher_v100_h*rent_v100_usd_per_gpu_h + s21_update_audit_h*rent_l40s_usd_per_gpu_h + rebuild_train_l40s_gpu_h*rent_l40s_usd_per_gpu_h")
    out(T, "s21_update_ratio", "Adding 1,000 articles: fine-tuning / retrieval cost (midpoint)", "ratio", "s21_update_ft_usd@mid/s21_update_rag_usd@mid")
    out(T, "s21_adapt_usd", "Retriever adaptation cost", "USD", "s20_adapt_cost_usd")
    for m in API6:
        s = slug(m)
        out(T, f"s21_rag_multiplier__{s}", f"{m}: API pass cost with retrieval context / without (terse)", "ratio",
            f"c_api__{s}__rag_terse/c_api__{s}__terse")

    # ---- Table S22: break-even (Eq. S18) and workstation (Eqs. S15 to S17)
    T = "S19_breakeven"
    out(T, "c_ft", "Fine-tuned model: operating cost per query, slow end, midpoint rate (Eq. S14)", "USD",
        "tau_ft_slow*rent_l40s_usd_per_gpu_h@mid/3600")
    out(T, "c_ft_fast", "Fine-tuned model: operating cost per query, fast end, midpoint rate", "USD", "tau_ft_fast*rent_l40s_usd_per_gpu_h@mid/3600")
    out(T, "c_rag", "Retrieval system: operating cost per query, slow end, midpoint rate", "USD", "tau_rag_slow*rent_l40s_usd_per_gpu_h@mid/3600")
    out(T, "c_rag_fast", "Retrieval system: operating cost per query, fast end, midpoint rate", "USD", "tau_rag_fast*rent_l40s_usd_per_gpu_h@mid/3600")
    sys_c = {"ft": "c_ft", "rag_off": "c_rag", "rag_ad": "c_rag"}
    for sysk, c in sys_c.items():
        for m in API6:
            s = slug(m)
            for scen in ("terse", "verbose"):
                out(T, f"be__{sysk}__{s}__{scen}", f"{SYSTEMS[sysk]} vs {m}, {scen}: break-even queries (D varies by case)", "queries",
                    f"IF(c_api__{s}__{scen} > {c}, D_{sysk}/(c_api__{s}__{scen} - {c}), \"none\")")
    out(T, "c_ft_elec", "Fine-tuned model: electricity-only cost per query (slow end, midpoint PUE)", "USD",
        "tau_ft_slow*power_l40s_W*pue@mid/3.6e6*price_electricity_cluster_usd_per_kWh")
    out(T, "c_rag_elec", "Retrieval system: electricity-only cost per query (slow end, midpoint PUE)", "USD",
        "tau_rag_slow*power_l40s_W*pue@mid/3.6e6*price_electricity_cluster_usd_per_kWh")
    for sysk, c in [("ft", "c_ft_elec"), ("rag_off", "c_rag_elec")]:
        for m in ("Claude Opus 5", "GPT-5.6 Luna"):
            s = slug(m)
            out(T, f"be_elec__{sysk}__{s}", f"{SYSTEMS[sysk]} vs {m}, terse, electricity only: break-even queries (midpoint)", "queries",
                f"s20_{sysk}_elec_usd@mid/(c_api__{s}__terse - {c})")
    out(T, "ws_fixed_usd_per_year", "Workstation fixed annual cost F (Eq. S15)", "USD per year",
        "ws_price_usd/ws_life_years + ws_maintenance_fraction*ws_price_usd + ws_idle_power_W*8760*price_electricity_workstation_usd_per_kWh/1000")
    out(T, "ws_active_usd_per_query", "Workstation active cost per query a, midpoint (Eq. S16)", "USD",
        "ws_busy_s_per_query_mid@mid*ws_active_power_W@mid/3.6e6*price_electricity_workstation_usd_per_kWh@mid")
    for m in API6:
        s = slug(m)
        for scen in ("terse", "verbose"):
            out(T, f"vstar__{s}__{scen}", f"Workstation vs {m}, {scen}: queries per year above which it is cheaper (Eq. S17, midpoint)",
                "queries per year", f"IF(c_api__{s}__{scen} > ws_active_usd_per_query@mid, ws_fixed_usd_per_year@mid/(c_api__{s}__{scen} - ws_active_usd_per_query@mid), \"none\")")
        out(T, f"vstar_busy_h__{s}", f"Workstation vs {m}, terse: busy hours per year at the break-even volume", "hours",
            f"vstar__{s}__terse@mid*ws_busy_s_per_query_mid@mid/3600")
    for v in (1e4, 1e5, 1e6):
        out(T, f"ws_cost_per_query_at_{int(v)}", f"Workstation cost per query at {int(v):,} queries per year (Eq. S16)", "USD",
            f"ws_fixed_usd_per_year@mid/{v:g} + ws_active_usd_per_query@mid")

    # ---- Table S23: acceptance and cost per acceptable answer (Eqs. S19, S20)
    T = "S22_acceptance"
    for sysk in SYSTEMS:
        for t in (3, 4):
            q = f"q__{sysk}_t{t}"
            out(T, q, f"{SYSTEMS[sysk]}: acceptance, score >= {t}", "fraction", f"acc_k__{sysk}_t{t}/acc_n")
            for side, sign in (("lo", "-"), ("hi", "+")):
                out(T, f"{q}_{side}", f"{SYSTEMS[sysk]}: Wilson 95% {side} bound, score >= {t} (Eq. S19)", "fraction",
                    f"({q} + wilson_z^2/(2*acc_n) {sign} wilson_z*SQRT({q}*(1-{q})/acc_n + wilson_z^2/(4*acc_n^2)))/(1 + wilson_z^2/acc_n)")
            for N in (1e4, 1e6, 1e7):
                out(T, f"cpa__{sysk}_t{t}_{int(N)}", f"{SYSTEMS[sysk]}: USD per acceptable answer at {int(N):,} queries, score >= {t} (Eq. S20)",
                    "USD", f"(D_{sysk}@mid + {N:g}*{sys_c[sysk]})/({N:g}*{q})")

    # ---- Table S24: required API acceptance at N = 1e6 (Eq. S21)
    T = "S23_required_acceptance"
    for m in ("GPT-5.6 Luna", "Claude Opus 5"):
        s = slug(m)
        for sysk in ("ft", "rag_off"):
            for scen in ("terse", "verbose"):
                for t in (3, 4):
                    out(T, f"qreq__{s}__{sysk}__{scen}_t{t}", f"{m} vs {SYSTEMS[sysk]}, {scen}, score >= {t}: required acceptance", "fraction",
                        f"q__{sysk}_t{t}*1e6*c_api__{s}__{scen}/(D_{sysk}@mid + 1e6*{sys_c[sysk]})")


define()

# ---------------------------------------------------------------- evaluation

TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:@(?:low|mid|high))?|\"[^\"]*\"|[0-9.]+(?:e[+-]?[0-9]+)?|\*\*|[-+*/^(),<>=]|\s+")
FUNCS = {"IF", "SQRT", "MIN", "MAX"}


def tokens(expr):
    pos, out_ = 0, []
    while pos < len(expr):
        m = TOKEN.match(expr, pos)
        if not m:
            raise SyntaxError(f"cannot parse {expr[pos:]!r} in {expr!r}")
        out_.append(m.group(0))
        pos = m.end()
    return out_


def refs(expr):
    """Names referenced by an expression, with their forced case (or None)."""
    r = []
    for t in tokens(expr):
        if re.match(r"[A-Za-z_]", t) and t.split("@")[0] not in FUNCS:
            name, _, case = t.partition("@")
            r.append((name, case or None))
    return r


def IF(c, a, b):
    return a if c else b


def evaluate(overrides=None):
    """Evaluate every output. `overrides` maps an output key to {case: value} used instead of its formula
    (for sensitivity runs such as cost/check_against_si.py's run with the SI's rounded per-query costs)."""
    vals, meta = load_inputs()
    results = {}  # key -> {case: value}
    rows = []
    overrides = overrides or {}
    for sheet, key, label, unit, expr in OUTPUTS:
        if key in overrides:
            results[key] = dict(overrides[key])
            rows.append({"sheet": sheet, "key": key, "label": label, "unit": unit, **results[key], "formula": "override"})
            continue
        res = {}
        for case in CASES:
            e = expr.get(case) if isinstance(expr, dict) else expr
            if e is None:
                res[case] = None
                continue
            env, missing, py = {}, False, []
            for t in tokens(e):
                if re.match(r"[A-Za-z_]", t) and t.split("@")[0] not in FUNCS:
                    name, _, forced = t.partition("@")
                    c = forced or case
                    src = vals.get(name) or results.get(name)
                    if src is None:
                        raise KeyError(f"{key}: unknown name {name}")
                    v = src[c]
                    if v is None:
                        missing = True
                        break
                    var = f"_{len(env)}"
                    env[var] = v
                    py.append(var)
                elif t == "^":
                    py.append("**")
                else:
                    py.append(t)
            if missing:
                res[case] = None
                continue
            res[case] = eval("".join(py), {"IF": IF, "SQRT": math.sqrt, "MIN": min, "MAX": max}, env)
        results[key] = res
        rows.append({"sheet": sheet, "key": key, "label": label, "unit": unit,
                     **{c: res[c] for c in CASES},
                     "formula": expr if isinstance(expr, str) else "; ".join(f"{c}: {x}" for c, x in expr.items())})
    return rows, vals, meta


def main():
    rows, _, _ = evaluate()
    p = os.path.join(ROOT, "cost", "outputs", "cost_model_outputs.csv")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sheet", "key", "label", "unit", "low", "mid", "high", "formula"], lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else ("" if v is None else v)) for k, v in r.items()})
    print(f"wrote cost/outputs/cost_model_outputs.csv: {len(rows)} outputs")


if __name__ == "__main__":
    main()
