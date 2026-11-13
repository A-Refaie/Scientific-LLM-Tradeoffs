"""Derive the inputs that the source documents do not state, and record how each was obtained.

The SI and Section 4.5 leave some inputs of the cost model unstated. This script derives each one from
a stated value and writes it to cost/inputs/assumptions.csv with its basis. Every value is computed
here from cost/inputs/parameters.csv or cost/reference/si_tables.csv; none is typed in.

Kinds:
  midpoint      the SI states the low and high values only; the mid case uses their mean
  back-solved   computed from a value the SI reports as a result; outputs that depend on it are only
                consistency checks, not independent reproductions (cost/check_against_si.py marks them)
  device        a device type that the SI does not state, chosen because it matches the stated cost

Usage: python cost/tools/derive_assumptions.py

The documents read are the 2026-11-02 drafts of the cost section and its SI, in which the cost
section was numbered 4.5 and its tables S15 to S24; cost/README.md maps them to the current numbering.
"""
import csv
import os
import re
import statistics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NUM = r"[0-9][0-9,]*(?:\.[0-9]+)?"


def num(s):
    return float(s.replace(",", ""))


def load_params():
    with open(os.path.join(ROOT, "cost/inputs/parameters.csv")) as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def cell(table, row_prefix, col_prefix):
    with open(os.path.join(ROOT, "cost/reference/si_tables.csv")) as f:
        hits = [r for r in csv.DictReader(f) if r["table"] == table and r["row_label"].startswith(row_prefix)
                and r["column"].startswith(col_prefix)]
    assert len(hits) == 1, (table, row_prefix, col_prefix, len(hits))
    return hits[0]["cell_text"]


def main():
    P = load_params()
    v = lambda name, case="mid": float(P[name][case])
    n = v("n_benchmark_items")
    rows = []

    def add(name, low, mid, high, unit, kind, basis):
        rows.append([name, low, mid, high, unit, kind, basis])

    # 1. V100 mid-case power
    lo, hi = v("power_v100_W", "low"), v("power_v100_W", "high")
    m = (lo + hi) / 2
    add("power_v100_W", lo, m, hi, "W", "midpoint",
        f"SI Table S18 and S6.3 give {lo:g} W (low) and {hi:g} W (high) only; mid = ({lo:g} + {hi:g})/2")

    # 2. Table S20 components stated only as midpoint costs
    pdf_cost = num(re.search(rf"USD ({NUM})", cell("S20", "PDF processing", "Fine-tuned")).group(1))
    cpu_mid = v("rent_cpu_usd_per_core_h")
    add("rebuild_pdf_core_h", pdf_cost / cpu_mid, pdf_cost / cpu_mid, pdf_cost / cpu_mid, "core-hours", "back-solved",
        f"Table S20 'PDF processing' = USD {pdf_cost:g} at the midpoint CPU rate USD {cpu_mid:g} per core-hour; "
        "treated as CPU work (the full-project PDF stage in Table S19 is mostly CPU)")
    l40s_mid = v("rent_l40s_usd_per_gpu_h")
    for sys_key, col in [("ft", "Fine-tuned"), ("rag", "Retrieval, off-the-shelf")]:
        c = num(re.search(rf"USD ({NUM})", cell("S20", "One validation pass", col)).group(1))
        add(f"rebuild_validation_{sys_key}_l40s_gpu_h", c / l40s_mid, c / l40s_mid, c / l40s_mid, "GPU-hours", "back-solved",
            f"Table S20 'One validation pass' ({col}) = USD {c:g} at the midpoint L40S rate USD {l40s_mid:g}; "
            "benchmark and judge jobs ran on L40S GPUs")
    add("rebuild_audit_gpu_is_l40s", 1, 1, 1, "flag", "device",
        "Table S20 gives 20.3 QA-auditing GPU-hours without a GPU type; L40S is used because "
        "20.3 x 0.79 = 16.04 matches the stated USD 16.0")
    cores = v("rag_index_cores")
    add("retriever_adaptation_cores", cores, cores, cores, "cores", "device",
        f"SI S6.7 states the retriever adaptation time (CPU only) but not its cores; the {cores:g} cores of the "
        "index build are used, which gives the stated USD 4.3 at the midpoint CPU rate")

    # 3. API energy per query beyond the disclosed 0.24 Wh (SI S6.3: scaling 'not reproduced in this section')
    def energy_range(row_prefix):
        t = cell("S16", row_prefix, "Energy")
        a, b = re.fullmatch(rf"({NUM})–({NUM})", t).groups()
        return num(a), num(b)
    for key, prefix in [("terse", "Commercial API, terse"), ("verbose", "Commercial API, verbose"),
                        ("rag_context", "API with retrieval context")]:
        lo_k, hi_k = energy_range(prefix)
        add(f"api_energy_Wh_per_query_{key}", lo_k / n * 1000, "", hi_k / n * 1000, "Wh per query", "back-solved",
            f"Table S16 energy {lo_k:g}–{hi_k:g} kWh per pass divided by {n:g} queries; the SI does not "
            "document how its energy anchors were scaled to this project's token counts")

    # 4. Workstation active power (GPU plus host), not stated
    t_lo, t_hi = v("ft_job_time_s", "low"), v("ft_job_time_s", "high")
    r_lo, r_hi = v("rag_job_time_s", "low"), v("rag_job_time_s", "high")
    i_lo, i_hi = v("benchmark_job_items", "low"), v("benchmark_job_items", "high")
    s_lo, s_hi = v("ws_slowdown", "low"), v("ws_slowdown", "high")
    implied = []
    for prefix, tau_fast, tau_slow in [("Fine-tuned model, workstation", t_lo / i_hi, t_hi / i_lo),
                                       ("Retrieval-augmented system, workstation", r_lo / i_hi, r_hi / i_lo)]:
        e_lo, e_hi = energy_range(prefix)
        implied.append(e_lo * 3.6e6 / (tau_fast * s_lo * n))
        implied.append(e_hi * 3.6e6 / (tau_slow * s_hi * n))
    pw = statistics.mean(implied)
    add("ws_active_power_W", pw, pw, pw, "W", "back-solved",
        "Not stated in the SI. Mean of the values implied by the four workstation energies of Table S16 "
        f"({', '.join(f'{x:.1f}' for x in implied)} W) with the fast time per query and slowdown "
        f"{s_lo:g} (low) and the slow time and slowdown {s_hi:g} (high)")

    # 5. Workstation busy time per query in the midpoint case (Table S22)
    # the workstation rows of Table S22 are the cells that mention busy hours
    with open(os.path.join(ROOT, "cost/reference/si_tables.csv")) as f:
        ws = [r for r in csv.DictReader(f) if r["table"] == "S22" and "busy hours" in r["cell_text"]]
    first = ws[0]["cell_text"]
    q, h = re.match(rf"({NUM}) \(({NUM}) busy hours", first).groups()
    busy = num(h) * 3600 / num(q)
    add("ws_busy_s_per_query_mid", "", busy, "", "s per query", "back-solved",
        f"Table S22: {first!r} -> {h} h x 3600 / {q} queries; the SI does not state the midpoint "
        "time per query or slowdown used for the workstation")

    p = os.path.join(ROOT, "cost/inputs/assumptions.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "low", "mid", "high", "unit", "kind", "basis"])
        for r in rows:
            w.writerow([f"{x:.10g}" if isinstance(x, float) else x for x in r])
    print(f"wrote cost/inputs/assumptions.csv: {len(rows)} rows")


if __name__ == "__main__":
    main()
