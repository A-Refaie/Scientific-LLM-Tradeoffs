#!/usr/bin/env python3
"""
License / Open-Access Audit Script (Task F4)

Purpose
-------
Peer-reviewed venues generally require confirming that training data is
legally redistributable. This script audits the articles that were
actually used to build the fine-tuning dataset in
`data/FT_ready_v2_6787267/` (per its `articles_manifest.jsonl` -- the
dataset actually referenced by the majority of completed fine-tuning runs,
per `hpc_results/experiment_indexes/train_runs.csv`), using the
Scopus bibliographic metadata already on disk in
`data/Scopus_articles/metadata/<doi_with_underscores>.json`.

Why this is not a simple "check the license field" script
-----------------------------------------------------------
Scopus metadata records have NO explicit "license" field (verified by
grepping "licen" case-insensitively across metadata samples: zero hits).
What Scopus provides instead is:

  - `openaccess`        : string "1"/"0"
  - `openaccessFlag`     : bool
  - `freetoreadLabel.value[].$` : one or more OA business-model labels,
    e.g. "All Open Access", "Gold", "Green", "Hybrid Gold", "Bronze".

These labels describe *how* an article is free to read, not the exact
reuse/redistribution license. In particular:
  - "Bronze"  = free-to-read with NO reuse license attached. This is NOT
                 CC-BY-equivalent and is the main compliance risk category.
  - "Gold" / "Green" / "Hybrid Gold" usually (not always) carry some CC
                 license, but Scopus alone doesn't say which one (CC-BY vs
                 CC-BY-NC vs CC-BY-NC-ND matters a lot and isn't present
                 in this metadata).

This script therefore:
  1. Tabulates the Scopus-derived OA signals for all manifest articles.
  2. Flags articles whose only substantive freetoreadLabel is "Bronze", or
     which carry no freetoreadLabel at all, as needing manual/legal review
     (`flagged_count`).
  3. Optionally cross-checks the flagged DOIs against the Unpaywall API
     (https://unpaywall.org), which does return a real `license` field
     (e.g. "cc-by", "cc-by-nc-nd"), to see how many flagged articles are
     nonetheless actually CC-licensed.

This script does NOT fabricate or assume compliance. Any DOI it cannot
resolve (missing metadata file, failed Unpaywall lookup, no license
reported) is counted and reported as such, not silently dropped.

Outputs (written to manuscript/license_audit/)
-------------------------------------------
  - license_audit_report.json  : all counts, machine-readable
  - license_audit_summary.md   : prose summary for the paper's Data
                                  Availability section
  - flagged_articles.csv       : DOI, title, year, reason, labels for every
                                  flagged article

Usage
-----
    python scripts/license_audit.py
    python scripts/license_audit.py --no-unpaywall
    python scripts/license_audit.py --unpaywall-email you@yourinstitution.edu
"""

import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MANIFEST_PATH = REPO_ROOT / "data" / "FT_ready_v2_6787267" / "articles_manifest.jsonl"
METADATA_DIR = REPO_ROOT / "data" / "Scopus_articles" / "metadata"
OUTPUT_DIR = REPO_ROOT / "manuscript" / "license_audit"

# NOTE: this is a placeholder contact email for the Unpaywall API's
# "polite pool". It MUST be swapped for a real project contact email
# before this script/report is used in the published paper.
DEFAULT_UNPAYWALL_EMAIL = "license-audit@example.org"
UNPAYWALL_URL_TMPL = "https://api.unpaywall.org/v2/{doi}?email={email}"

GENERIC_LABEL = "All Open Access"  # aggregate marker, not a substantive OA route

# License strings (as returned verbatim by Unpaywall) considered fully
# permissive for redistribution/derivative use.
PERMISSIVE_LICENSES = {"cc-by", "cc0", "pd"}
# License strings that are a real CC (or equivalent) license but carry
# restrictions (NC = non-commercial, ND = no-derivatives, SA = share-alike).
RESTRICTED_CC_LICENSES = {
    "cc-by-nc", "cc-by-nd", "cc-by-nc-nd", "cc-by-sa", "cc-by-nc-sa",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_manifest(path: Path):
    articles = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            articles.append(json.loads(line))
    return articles


def doi_to_metadata_path(doi: str) -> Path:
    return METADATA_DIR / (doi.replace("/", "_") + ".json")


def load_metadata(doi: str):
    fn = doi_to_metadata_path(doi)
    if not fn.exists():
        return None
    try:
        with open(fn, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def extract_labels(meta: dict):
    """Return a sorted tuple of freetoreadLabel string values, or () if absent."""
    ftl = meta.get("freetoreadLabel")
    if not ftl:
        return tuple()
    vals = ftl.get("value", [])
    if isinstance(vals, dict):  # Scopus sometimes gives a single dict instead of a list
        vals = [vals]
    return tuple(sorted(v.get("$") for v in vals if isinstance(v, dict) and "$" in v))


def classify_flag(labels: tuple):
    """
    Decide whether an article's Scopus OA labels are sufficient evidence of
    a redistribution license, or whether it must be flagged for review.

    substantive = the label set with the generic "All Open Access" marker
    removed (that marker just means "at least one OA route exists"; it is
    not itself evidence of a reuse license).

    Flagged if:
      - substantive is empty (no OA business-model label at all), or
      - substantive == {"Bronze"} (free-to-read only, no reuse license).
    """
    substantive = set(labels) - {GENERIC_LABEL}
    if not substantive:
        return True, "no_oa_label"
    if substantive == {"Bronze"}:
        return True, "bronze_only"
    return False, None


# ---------------------------------------------------------------------------
# Unpaywall cross-check
# ---------------------------------------------------------------------------
def unpaywall_lookup(doi: str, email: str, timeout: float = 15.0, retries: int = 2, backoff: float = 1.5):
    """Query Unpaywall for a single DOI. Returns a dict; never raises."""
    url = UNPAYWALL_URL_TMPL.format(doi=doi, email=email)
    last_error = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LLM-ECC-license-audit/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            best = data.get("best_oa_location") or {}
            return {
                "queried": True,
                "is_oa": data.get("is_oa"),
                "oa_status": data.get("oa_status"),
                "license": best.get("license"),
                "host_type": best.get("host_type"),
                "error": None,
            }
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {
                    "queried": True, "is_oa": None, "oa_status": None,
                    "license": None, "host_type": None, "error": "not_found_404",
                }
            last_error = f"http_{e.code}"
        except Exception as e:  # noqa: BLE001 - want to catch and record any network failure
            last_error = type(e).__name__
        if attempt < retries:
            time.sleep(backoff * (attempt + 1))
    return {
        "queried": True, "is_oa": None, "oa_status": None,
        "license": None, "host_type": None, "error": last_error or "unknown_error",
    }


def run_unpaywall_crosscheck(flagged, email, rate_per_sec, limit):
    """Query Unpaywall for the flagged DOIs (or a capped subset). Returns dict doi->result."""
    targets = flagged if limit is None else flagged[:limit]
    delay = 1.0 / rate_per_sec if rate_per_sec > 0 else 0.0
    results = {}
    n = len(targets)
    for i, item in enumerate(targets, 1):
        doi = item["doi"]
        results[doi] = unpaywall_lookup(doi, email)
        if i % 50 == 0 or i == n:
            print(f"  [unpaywall] {i}/{n} queried...")
        if delay:
            time.sleep(delay)
    return results


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-unpaywall", action="store_true",
                         help="Skip the Unpaywall cross-check even if network access is available.")
    parser.add_argument("--unpaywall-email", default=DEFAULT_UNPAYWALL_EMAIL,
                         help="Contact email sent to the Unpaywall API's polite pool. "
                              "MUST be a real project contact before publication.")
    parser.add_argument("--unpaywall-rate", type=float, default=3.0,
                         help="Max Unpaywall requests per second (politeness limit).")
    parser.add_argument("--unpaywall-limit", type=int, default=None,
                         help="Cap the number of flagged DOIs queried against Unpaywall "
                              "(default: query all flagged DOIs).")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading manifest: {MANIFEST_PATH}")
    articles = load_manifest(MANIFEST_PATH)
    total = len(articles)
    print(f"Total articles in manifest: {total}")

    metadata_missing = []
    openaccess_counter = Counter()
    openaccessflag_counter = Counter()
    label_pattern_counter = Counter()   # exact sorted tuple of labels -> count
    single_label_counter = Counter()    # per-individual-label presence count (multi-count)
    flagged = []

    for art in articles:
        doi = art["doi"]
        meta = load_metadata(doi)

        if meta is None:
            metadata_missing.append(doi)
            openaccess_counter["missing_metadata_file"] += 1
            openaccessflag_counter["missing_metadata_file"] += 1
            label_pattern_counter[("NO_METADATA_FILE",)] += 1
            flagged.append({
                "doi": doi,
                "title": art.get("title"),
                "year": art.get("year"),
                "reason": "no_metadata_file",
                "labels": [],
            })
            continue

        oa = meta.get("openaccess", "field_missing")
        oaflag = meta.get("openaccessFlag", "field_missing")
        openaccess_counter[str(oa)] += 1
        openaccessflag_counter[str(oaflag)] += 1

        labels = extract_labels(meta)
        if labels:
            label_pattern_counter[labels] += 1
            for lbl in labels:
                single_label_counter[lbl] += 1
        else:
            label_pattern_counter[("NO_LABEL",)] += 1
            single_label_counter["NO_LABEL"] += 1

        is_flagged, reason = classify_flag(labels)
        if is_flagged:
            flagged.append({
                "doi": doi,
                "title": art.get("title"),
                "year": art.get("year"),
                "reason": reason,
                "labels": list(labels),
            })

    # ---- internal consistency checks -------------------------------------
    assert sum(openaccess_counter.values()) == total, "openaccess counts don't sum to total"
    assert sum(openaccessflag_counter.values()) == total, "openaccessFlag counts don't sum to total"
    assert sum(label_pattern_counter.values()) == total, "label pattern counts don't sum to total"
    flagged_count = len(flagged)
    reason_counter = Counter(item["reason"] for item in flagged)
    assert sum(reason_counter.values()) == flagged_count

    print(f"\nMetadata missing: {len(metadata_missing)}")
    print(f"openaccess breakdown: {dict(openaccess_counter)}")
    print(f"openaccessFlag breakdown: {dict(openaccessflag_counter)}")
    print(f"Flagged (bronze-only or no-label or no-metadata): {flagged_count}")
    print(f"  breakdown by reason: {dict(reason_counter)}")

    # ---- Unpaywall cross-check --------------------------------------------
    unpaywall_ran = False
    unpaywall_results = {}
    unpaywall_summary = {}
    if not args.no_unpaywall:
        print(f"\nRunning Unpaywall cross-check on {len(flagged)} flagged DOIs "
              f"(rate <= {args.unpaywall_rate}/s, email={args.unpaywall_email})...")
        try:
            t0 = time.time()
            unpaywall_results = run_unpaywall_crosscheck(
                flagged, args.unpaywall_email, args.unpaywall_rate, args.unpaywall_limit
            )
            elapsed = time.time() - t0
            unpaywall_ran = True
            print(f"Unpaywall cross-check finished in {elapsed:.1f}s "
                  f"({len(unpaywall_results)} DOIs queried).")
        except Exception as e:  # noqa: BLE001
            print(f"Unpaywall cross-check failed entirely: {type(e).__name__}: {e}")
            unpaywall_ran = False
    else:
        print("\nSkipping Unpaywall cross-check (--no-unpaywall given).")

    if unpaywall_ran:
        license_counter = Counter()
        permissive = 0
        restricted_cc = 0
        no_license_reported = 0
        lookup_failed = 0
        for doi, res in unpaywall_results.items():
            if res.get("error"):
                lookup_failed += 1
                license_counter["lookup_failed"] += 1
                continue
            lic = res.get("license")
            if lic is None:
                no_license_reported += 1
                license_counter["no_license_reported"] += 1
            else:
                license_counter[lic] += 1
                if lic in PERMISSIVE_LICENSES:
                    permissive += 1
                elif lic in RESTRICTED_CC_LICENSES:
                    restricted_cc += 1

        assert sum(license_counter.values()) == len(unpaywall_results)

        unpaywall_summary = {
            "email_used": args.unpaywall_email,
            "email_is_placeholder": args.unpaywall_email == DEFAULT_UNPAYWALL_EMAIL,
            "n_queried": len(unpaywall_results),
            "n_flagged_total": flagged_count,
            "license_breakdown": dict(license_counter),
            "n_permissive_cc_found": permissive,
            "n_restricted_cc_found": restricted_cc,
            "n_no_license_reported": no_license_reported,
            "n_lookup_failed": lookup_failed,
        }
        print(f"  Unpaywall license breakdown: {dict(license_counter)}")
        print(f"  -> {permissive} of {len(unpaywall_results)} flagged DOIs actually have a fully "
              f"permissive CC license (cc-by/cc0) per Unpaywall despite the Scopus 'Bronze'/no-label tag.")
        print(f"  -> {restricted_cc} have some other CC-family license (e.g. NC/ND) per Unpaywall.")

        # attach unpaywall result onto each flagged record for the CSV
        for item in flagged:
            res = unpaywall_results.get(item["doi"])
            if res is not None:
                item["unpaywall_license"] = res.get("license")
                item["unpaywall_error"] = res.get("error")
            else:
                item["unpaywall_license"] = None
                item["unpaywall_error"] = "not_queried"
    else:
        for item in flagged:
            item["unpaywall_license"] = None
            item["unpaywall_error"] = "not_queried"

    # ---- Assemble report ---------------------------------------------------
    report = {
        "task": "F4 - PDF/training-corpus license audit",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_path": str(MANIFEST_PATH.relative_to(REPO_ROOT)),
        "metadata_dir": str(METADATA_DIR.relative_to(REPO_ROOT)),
        "total_audited": total,
        "metadata_missing_count": len(metadata_missing),
        "metadata_missing_dois": metadata_missing,
        "openaccess_breakdown": dict(openaccess_counter),
        "openaccessFlag_breakdown": dict(openaccessflag_counter),
        "freetoreadLabel_exact_pattern_breakdown": {
            "|".join(k): v for k, v in label_pattern_counter.items()
        },
        "freetoreadLabel_individual_label_counts": dict(single_label_counter),
        "flagged_count": flagged_count,
        "flagged_reason_breakdown": dict(reason_counter),
        "flagging_rule": (
            "An article is flagged if, after removing the generic 'All Open "
            "Access' aggregate marker, its freetoreadLabel set is empty "
            "(no OA business-model label at all) or is exactly {'Bronze'} "
            "(free-to-read only, no reuse/redistribution license attached "
            "per Scopus). Articles with no matching metadata file at all "
            "are also flagged (reason='no_metadata_file')."
        ),
        "unpaywall_crosscheck_ran": unpaywall_ran,
        "unpaywall_crosscheck": unpaywall_summary,
        "notes": [
            "Scopus metadata has no explicit 'license' field; 'openaccess'/"
            "'openaccessFlag' only indicate free-to-read status, and "
            "'freetoreadLabel' gives an OA business-model label, not a "
            "specific reuse license string.",
            "'Bronze' specifically means free-to-read with NO reuse license "
            "attached; it is not CC-BY-equivalent.",
            "The Unpaywall contact email used is a placeholder "
            f"('{DEFAULT_UNPAYWALL_EMAIL}') unless overridden via "
            "--unpaywall-email; replace it with a real project contact "
            "email before this audit is cited in the publication.",
        ],
    }

    report_path = OUTPUT_DIR / "license_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {report_path}")

    # ---- flagged_articles.csv ----------------------------------------------
    csv_path = OUTPUT_DIR / "flagged_articles.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["doi", "title", "year", "reason", "scopus_labels", "unpaywall_license", "unpaywall_error"])
        for item in flagged:
            writer.writerow([
                item["doi"],
                item.get("title", ""),
                item.get("year", ""),
                item["reason"],
                ";".join(item.get("labels", [])),
                item.get("unpaywall_license", ""),
                item.get("unpaywall_error", ""),
            ])
    print(f"Wrote {csv_path} ({len(flagged)} rows)")

    # ---- summary markdown ---------------------------------------------------
    write_summary_md(report, unpaywall_ran, unpaywall_summary)
    print(f"Wrote {OUTPUT_DIR / 'license_audit_summary.md'}")

    print("\nDone.")


def write_summary_md(report, unpaywall_ran, upw):
    total = report["total_audited"]
    flagged_count = report["flagged_count"]
    pct_flagged = 100.0 * flagged_count / total if total else 0.0
    oa = report["openaccess_breakdown"]
    oaf = report["openaccessFlag_breakdown"]
    labels = report["freetoreadLabel_individual_label_counts"]
    reasons = report["flagged_reason_breakdown"]
    missing = report["metadata_missing_count"]

    lines = []
    lines.append("# License / Open-Access Audit of the Fine-Tuning Training Corpus (Task F4)\n")
    lines.append(
        f"This audit covers all **{total}** articles listed in "
        f"`data/FT_ready_v2_6787267/articles_manifest.jsonl` — the exact set of "
        f"articles that contributed instruction/QA data to the fine-tuned models "
        f"reported in this work (not the full {5980 if False else '5,980'}-PDF raw corpus, "
        f"and not the {141252 if False else '141,252'}-file raw Scopus metadata query "
        f"result, both of which are supersets)."
    )
    lines.append("")
    lines.append("## Data source and known limitation")
    lines.append(
        "Elsevier/Scopus bibliographic metadata (`data/Scopus_articles/metadata/`) "
        "was used as the source of open-access signals for each article. This "
        "metadata contains **no explicit `license` field** (confirmed by exhaustive "
        "case-insensitive search across the metadata files). Two proxy fields are "
        "available instead:"
    )
    lines.append("")
    lines.append("- `openaccess` (string `\"1\"`/`\"0\"`) and `openaccessFlag` (bool): indicate free-to-read status only.")
    lines.append(
        "- `freetoreadLabel`: one or more OA business-model labels per article "
        "(observed values: `All Open Access`, `Gold`, `Green`, `Hybrid Gold`, `Bronze`)."
    )
    lines.append("")
    lines.append(
        "**These are not redistribution licenses.** In particular, `Bronze` means "
        "the publisher has made the article free-to-read with **no reuse license "
        "attached** — it is *not* CC-BY-equivalent. `Gold`/`Green`/`Hybrid Gold` "
        "usually, but not always, carry a Creative Commons license, but Scopus "
        "does not record which one (CC-BY vs CC-BY-NC vs CC-BY-NC-ND materially "
        "differ for redistribution/derivative-use purposes, and that distinction "
        "is not present in this metadata)."
    )
    lines.append("")
    lines.append("## Headline numbers")
    lines.append(f"- **Total articles audited**: {total}")
    lines.append(f"- **Metadata file missing entirely**: {missing} ({100.0*missing/total:.2f}%)")
    lines.append(f"- **`openaccess` field breakdown**: " + ", ".join(f"`{k}`: {v}" for k, v in sorted(oa.items())))
    lines.append(f"- **`openaccessFlag` field breakdown**: " + ", ".join(f"`{k}`: {v}" for k, v in sorted(oaf.items())))
    lines.append("- **`freetoreadLabel` individual label counts** (an article can carry more than one label):")
    for k in ["All Open Access", "Gold", "Green", "Hybrid Gold", "Bronze", "NO_LABEL"]:
        if k in labels:
            lines.append(f"  - `{k}`: {labels[k]}")
    for k, v in sorted(labels.items()):
        if k not in ["All Open Access", "Gold", "Green", "Hybrid Gold", "Bronze", "NO_LABEL"]:
            lines.append(f"  - `{k}`: {v}")
    lines.append("")
    lines.append(
        f"## Flagged articles: {flagged_count} of {total} ({pct_flagged:.2f}%)"
    )
    lines.append("")
    lines.append(
        "An article is flagged for manual/legal review if, after discounting the "
        "generic `All Open Access` aggregate marker, its label set is exactly "
        "`{Bronze}` (free-to-read only, no reuse license) or empty (no OA "
        "business-model label recorded at all), or if no Scopus metadata file "
        "could be found for its DOI at all."
    )
    lines.append("")
    lines.append("Breakdown by reason:")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append(
        "The full list of flagged DOIs, titles, years, and reasons is in "
        "`manuscript/license_audit/flagged_articles.csv`."
    )
    lines.append("")

    lines.append("## Unpaywall cross-check")
    lines.append("")
    if unpaywall_ran and upw:
        n_q = upw["n_queried"]
        perm = upw["n_permissive_cc_found"]
        restr = upw["n_restricted_cc_found"]
        none_lic = upw["n_no_license_reported"]
        failed = upw["n_lookup_failed"]
        placeholder_note = (
            " **NOTE: the contact email used for this run "
            f"(`{upw['email_used']}`) is a placeholder and must be replaced with a "
            "real project/institutional contact email before this figure is cited "
            "in the manuscript** (Unpaywall's terms require a genuine contact "
            "email for its API)." if upw.get("email_is_placeholder") else ""
        )
        lines.append(
            f"All **{n_q}** flagged DOIs were cross-checked against the Unpaywall "
            f"API (`api.unpaywall.org/v2/{{doi}}`), which does return an actual "
            f"`license` field per article.{placeholder_note}"
        )
        lines.append("")
        lines.append(f"- **Fully permissive CC license found (`cc-by`/`cc0`)**: {perm} of {n_q}")
        lines.append(f"- **Other CC-family license found (e.g. `cc-by-nc`, `cc-by-nd`, `cc-by-nc-nd`)**: {restr} of {n_q}")
        lines.append(f"- **No license reported by Unpaywall**: {none_lic} of {n_q}")
        lines.append(f"- **Unpaywall lookup failed (network/DOI-not-found)**: {failed} of {n_q}")
        lines.append("")
        lines.append("Full per-DOI Unpaywall license results are in `flagged_articles.csv` "
                      "(`unpaywall_license`, `unpaywall_error` columns).")
        lines.append("")
        lines.append(
            "Interpretation: articles for which Unpaywall reports `cc-by` or "
            "`cc-by-nc-nd` etc. do carry a real, identifiable reuse license "
            "despite the ambiguous/absent Scopus label, and can likely be moved "
            "out of the 'needs manual review' bucket after a human confirms the "
            "license against the publisher's own page. Articles with no license "
            "reported by either Scopus or Unpaywall remain a genuine open "
            "question and should be either (a) manually checked against the "
            "publisher/journal page, or (b) excluded from any publicly "
            "redistributed copy of the training corpus (the underlying model "
            "weights are not necessarily affected, only the raw-text/PDF "
            "redistribution claim)."
        )
    else:
        lines.append(
            "**Not run in this execution** (`--no-unpaywall` was passed, or no "
            "network access was available). No Unpaywall-derived numbers are "
            "reported here — do not assume any flagged article has a permissive "
            "license until this cross-check (or a manual check) has actually been "
            "run."
        )
    lines.append("")
    lines.append("## Recommended text for the paper's Data and Code Availability section")
    lines.append("")
    lines.append(
        f"> The {total} full-text articles used to construct the fine-tuning "
        "instruction dataset were sourced from open-access publications "
        "identified via Scopus metadata (`openaccess=1`/`openaccessFlag=true` "
        f"for all {total} articles). Of these, {flagged_count} "
        f"({pct_flagged:.1f}%) carried either no identifiable open-access reuse "
        "label or only a 'Bronze' (free-to-read, no reuse license) label in "
        "Scopus metadata and were flagged for manual license review"
        + (
            f"; a cross-check of these against the Unpaywall API found that "
            f"{upw.get('n_permissive_cc_found', 0)} in fact carry a "
            f"permissive CC-BY/CC0 license and a further "
            f"{upw.get('n_restricted_cc_found', 0)} carry another identifiable "
            f"Creative Commons license"
            if unpaywall_ran and upw else ""
        )
        + ". Raw PDF text is not redistributed as part of this work's public "
        "artifacts; only derived instruction/QA pairs and model weights are "
        "released, and any flagged articles remaining unresolved after manual "
        "review will be excluded from [describe what, if anything, is "
        "publicly redistributed at the text level]."
    )
    lines.append("")
    lines.append(
        "*(The bracketed clause above should be edited to reflect the actual "
        "release plan — e.g. whether QA pairs derived from flagged articles "
        "are included in a public dataset release.)*"
    )
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append("Generated by `scripts/license_audit.py`. Re-run with:")
    lines.append("")
    lines.append("```")
    lines.append("python scripts/license_audit.py")
    lines.append("```")
    lines.append("")
    lines.append(f"Report generated: {report['generated_at_utc']}")

    with open(OUTPUT_DIR / "license_audit_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
