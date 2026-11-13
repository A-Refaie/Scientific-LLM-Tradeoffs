"""Build data/G4_articles.csv: the DOIs of the 4,983 articles of generation run G4 (snapshot FT_ready_v2_6787267).

The source project identifies articles by a file-safe form of the DOI in which every "/" became "_"
(for example 10.1002_aoc.6982). This script turns those identifiers back into DOIs without guessing:

  1. Identifiers with exactly one "_": a DOI always contains a "/", so that "_" is the slash and the
     DOI is certain. (Checked: every such identifier that also appears in a Scopus record or DOI list
     of the source project agrees with this rule.)
  2. Identifiers with two or more "_": each extra "_" may be a slash or an underscore of the DOI. They
     are resolved only from records that hold the real DOI: Scopus search records in the source
     project's git history (prism:doi), the project's DOI lists, the article JSON of
     src/jats_matches_api, and, if given, the Scopus metadata folder of the source project
     (--scopus-metadata-dir, data/Scopus_articles/metadata, which is not in git). Identifiers that no
     record resolves are written with an empty doi and resolution "unresolved".

Benchmark membership comes from a G4 benchmark output in the source project (8,481 items, the size of
the G4 benchmark split); the other articles are in the training or validation split, which the
available files do not separate.

Sources (source project): Output/subfield_breadth/subfield_labels.jsonl (one record per G4 article,
written by scripts/classify_subfields.py), the files named above. Only DOIs, identifiers and split
membership are written.

Usage:
    python data/tools/build_article_list.py --source <source project> [--scopus-metadata-dir <dir>]
"""
import argparse
import collections
import csv
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH = "Output/llm_judge_results/a24_ckpt_fix/qwen25_3b_default_seed42/generated_responses.csv"


def scopus_history_dois(src):
    """prism:doi of every Scopus record ever committed under src/Scopus_articles/."""
    log = subprocess.run(["git", "-C", src, "log", "--all", "--diff-filter=A", "--format=COMMIT:%H", "--name-only",
                          "--", "src/Scopus_articles/*.json"], capture_output=True, text=True, check=True).stdout
    pairs, cur = [], None
    for line in log.splitlines():
        if line.startswith("COMMIT:"):
            cur = line[7:]
        elif line.strip():
            pairs.append((cur, line.strip()))
    p = subprocess.Popen(["git", "-C", src, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out = []
    for c, path in pairs:
        p.stdin.write(f"{c}:{path}\n".encode())
        p.stdin.flush()
        hdr = p.stdout.readline().split()
        if hdr[-1] == b"missing":
            continue
        data = p.stdout.read(int(hdr[2]))
        p.stdout.read(1)
        try:
            d = json.loads(data).get("prism:doi")
        except ValueError:
            continue
        if d:
            out.append(d)
    p.stdin.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--scopus-metadata-dir", default=None)
    a = ap.parse_args()
    src = lambda p: os.path.join(a.source, p)
    csv.field_size_limit(sys.maxsize)

    ids = [json.loads(l)["article_id"] for l in open(src("Output/subfield_breadth/subfield_labels.jsonl"))]
    assert len(ids) == len(set(ids)), "duplicate article ids"

    records = collections.defaultdict(set)  # file-safe id -> real DOIs seen in records

    def add(d):
        d = str(d or "").strip()
        if "/" in d:
            records[d.replace("/", "_")].add(d)

    for d in scopus_history_dois(a.source):
        add(d)
    for p in ["src/oa_dois_electrochemistry_2010_2026.txt", "src/failed_dois.txt", "src/no_pdf_dois.txt"]:
        for line in open(src(p)):
            add(line)
    for p in glob.glob(src("src/jats_matches_api/*/*.json")):
        add(json.load(open(p)).get("doi"))
    if a.scopus_metadata_dir:
        for p in glob.glob(os.path.join(a.scopus_metadata_dir, "*.json")):
            try:
                rec = json.load(open(p))
            except ValueError:
                continue
            add(rec.get("prism:doi") or rec.get("doi"))

    rule_checked = rule_agree = 0
    rows = []
    for i in ids:
        if i.count("_") == 1:
            doi, how = i.replace("_", "/", 1), "single separator"
            if i in records:
                rule_checked += 1
                rule_agree += records[i] == {doi}
        elif len(records.get(i, ())) == 1:
            doi, how = next(iter(records[i])), "record"
        else:
            doi, how = "", "unresolved"
        rows.append((i, doi, how))
    if rule_agree != rule_checked:
        sys.exit(f"the single-separator rule disagrees with records for {rule_checked - rule_agree} identifiers")

    with open(src(BENCH), newline="", encoding="utf-8") as f:
        bench_items = list(csv.DictReader(f))
    bench_ids = {r["doi"].strip().replace("/", "_") for r in bench_items}
    if bench_ids - set(ids):
        sys.exit("benchmark articles outside the G4 article set")

    out = os.path.join(ROOT, "data", "G4_articles.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["doi", "article_id", "doi_resolution", "split"])
        for i, doi, how in sorted(rows, key=lambda r: r[0].lower()):
            w.writerow([doi, i, how, "benchmark" if i in bench_ids else "train or validation"])
    c = collections.Counter(h for _, _, h in rows)
    print(f"wrote data/G4_articles.csv: {len(rows)} articles; doi_resolution {dict(c)}; "
          f"single-separator rule checked against records for {rule_checked} identifiers, all agree; "
          f"{len(bench_ids)} benchmark articles from {len(bench_items)} benchmark items")


if __name__ == "__main__":
    main()
