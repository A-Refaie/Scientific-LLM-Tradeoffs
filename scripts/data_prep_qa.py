#!/usr/bin/env python3
import json
import argparse
import random
import re
from pathlib import Path
from collections import defaultdict, Counter

try:
    from datasketch import MinHash, MinHashLSH
    _HAVE_DATASKETCH = True
except ImportError:
    _HAVE_DATASKETCH = False
# Usage example:
# python scripts/data_prep_qa.py --dataset_name Synthetic_data_v2

COMMON_PARENT = Path("hpc_results")
METADATA_DIR_DEFAULT = Path("data/Scopus_articles/metadata")
OUT_PARENT_DEFAULT = Path("data")

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def first_present(d, keys, default=None):
    for k in keys:
        if k in d and d[k] not in (None, "", [], {}):
            return d[k]
    return default

def normalize_doi_key(s: str) -> str:
    return s.strip().replace("/", "_")

def restore_doi_from_key(s: str) -> str:
    return s.strip().replace("_", "/")

def extract_title(meta):
    return first_present(
        meta,
        ["title", "dc:title", "prism:title", "article_title", "document_title"],
        default=""
    )

def extract_year(meta):
    candidates = [
        first_present(meta, ["year", "publication_year", "coverYear"]),
        first_present(meta, ["prism:coverDate", "coverDate", "published", "date"]),
    ]
    for c in candidates:
        if c is None:
            continue
        if isinstance(c, int):
            return c
        s = str(c)
        for token in s.replace("/", "-").split("-"):
            if len(token) == 4 and token.isdigit():
                y = int(token)
                if 1900 <= y <= 2100:
                    return y
    return None

# Task A4: keyword-heuristic question-type classifier, checked in priority
# order (first match wins) since categories overlap (e.g. "effect of doping"
# matches both synthesis_methods and mechanism -- synthesis_methods wins).
QUESTION_TYPE_KEYWORDS = [
    ("administrative", [
        "registration fee", "submission deadline", "conference registration",
        "manuscript submission", "corrected article", "erratum", "retraction",
        "special issue", "call for papers",
    ]),
    ("synthesis_methods", [
        "synthesiz", "synthesis", "prepared", "preparation", "fabricat",
        "deposit", "electrodeposit", "coat", "doped", "doping", "grown",
        "annealed", "calcin",
    ]),
    ("characterization", [
        "characteriz", "technique", "spectroscop", "microscop", "diffraction",
        "xrd", "sem", "tem", "xps", "ftir", "raman", "employed to", "used to evaluate",
        "used to characterize", "used to determine", "analyz",
    ]),
    ("mechanism", [
        "mechanism", "role of", "effect of", "how does", "influence",
        "relationship between", "impact of", "why does", "why is",
    ]),
    ("results_performance", [
        "efficiency", "performance", "capacity", "yield", "sensitivity",
        "detection limit", "current density", "potential", "rate of",
        "value of", "percentage", "increase", "decrease", "improvement",
        "concentration", "activity of",
    ]),
    ("comparison_application", [
        "compare", "comparison", "advantage", "benefit", "application",
        "purpose of", "criterion", "consideration", "used for",
    ]),
]


def classify_question_type(question: str) -> str:
    q = (question or "").lower()
    for label, keywords in QUESTION_TYPE_KEYWORDS:
        if any(kw in q for kw in keywords):
            return label
    return "other"


# Task B1: questions that ask about the paper's own metadata (title, authors,
# journal, DOI, publication date, ...) rather than its scientific content --
# these leak bibliographic bookkeeping into training data instead of teaching
# electrochemistry content, and are low-value even when well-formed.
METADATA_LEAK_PATTERNS = [
    r"^what is the title\b",
    r"^what is the name of (this|the) (article|paper|study|journal|manuscript)\b",
    r"^what (journal|conference) (was|is) this",
    r"^(which|what) journal (was|is|published)",
    r"^who (are|is) the author",
    r"^who wrote (this|the) (article|paper|study)",
    r"^what is the doi\b",
    r"^what is the issn\b",
    r"^when was (this|the) (article|paper|study|manuscript) published",
    r"^what (year|date) was (this|the) (article|paper|study) published",
    r"^what volume\b",
    r"^what (page|pages) (number|range)",
    r"^what is the publication (year|date)\b",
    r"^what is the corresponding author",
]
_METADATA_LEAK_RE = [re.compile(p, re.IGNORECASE) for p in METADATA_LEAK_PATTERNS]


def is_metadata_leak_question(question: str) -> bool:
    q = (question or "").strip()
    return any(p.search(q) for p in _METADATA_LEAK_RE)


# Task B1: "answer does not contain scientific content" -- validated directly
# against this project's real generated QA data (2026-08-25) rather than
# applying FUTURE_TASKS.md's suggested `len(answer.split()) < 20` literally.
# That word-count rule was checked against the 6787267 snapshot and rejected:
# median answer length there is ~19 words and a huge share of the *best*
# pairs are short, precise numeric facts ("98.4%", "0.45 Ω", "88%") -- a
# blind <20-word cutoff would have dropped ~53% of pairs, disproportionately
# the highest-value ones. The actual "no scientific content" failure mode
# found in this corpus is the model admitting it can't answer (e.g. "Not
# specified in the text", "The study does not provide a specific value..."),
# confirmed at ~0.08% incidence with no false positives on a full-corpus
# scan requiring the evasive phrase to co-occur with a source-document
# reference (so real negative scientific findings like "does not indicate
# significant aromaticity" are correctly left alone).
_DOC_WORD = r"(text|article|passage|study|paper|manuscript)"
EVASIVE_ANSWER_PATTERNS = [
    rf"\bnot (specified|provided|mentioned|given|stated|disclosed|reported|indicated|available)\b[^.]{{0,60}}\b{_DOC_WORD}\b",
    rf"\b{_DOC_WORD}\b[^.]{{0,60}}\bnot (specified|provided|mentioned|given|stated|disclosed|available)\b",
    rf"\b{_DOC_WORD}\b[^.]{{0,40}}\bdoes not (specify|mention|provide|state|indicate|report)\b",
    r"\bcannot be determined\b[^.]{0,40}\bfrom the (text|article|passage|study|paper)\b",
    rf"\bno information\b[^.]{{0,40}}\b{_DOC_WORD}\b",
    r"\bunable to determine\b",
]
_EVASIVE_ANSWER_RE = [re.compile(p, re.IGNORECASE) for p in EVASIVE_ANSWER_PATTERNS]


def is_evasive_non_answer(answer: str) -> bool:
    a = (answer or "").strip()
    return any(p.search(a) for p in _EVASIVE_ANSWER_RE)


def quality_filter_reason(question: str, answer: str, min_answer_words: int, min_question_words: int):
    """Task B1: return a drop reason string, or None if the pair passes."""
    if len(answer.split()) < min_answer_words:
        return "answer_too_short"
    if len(question.split()) < min_question_words:
        return "question_too_short"
    if is_metadata_leak_question(question):
        return "metadata_leak_question"
    if is_evasive_non_answer(answer):
        return "evasive_non_answer"
    return None


def normalize_answer(qa):
    ans = qa.get("answer")
    if ans is None:
        ans = qa.get("Answer")
    return ans

def find_qa_file(article_dir: Path):
    files = sorted(article_dir.glob("*_qa_pairs.jsonl"))
    return files[0] if files else None

def suffix_from_dataset_name(dataset_name: str) -> str:
    lower = dataset_name.lower()
    marker = "synthetic_data_"
    idx = lower.find(marker)
    if idx != -1:
        return dataset_name[idx + len(marker):]
    return dataset_name

def load_matching_metadata(metadata_dir, qa_output_dir):
    metadata_dir = Path(metadata_dir)
    qa_output_dir = Path(qa_output_dir)

    article_dirs = [p for p in qa_output_dir.iterdir() if p.is_dir()]

    metadata_map = {}
    for meta_file in metadata_dir.glob("*.json"):
        key = normalize_doi_key(meta_file.stem).lower()
        metadata_map[key] = meta_file

    matching = {}
    unmatched_article_dirs = []

    for article_dir in article_dirs:
        key = normalize_doi_key(article_dir.name).lower()
        meta_file = metadata_map.get(key)

        if meta_file is None:
            unmatched_article_dirs.append(article_dir.name)
            continue

        matching[article_dir.name] = load_json(meta_file)

    return matching, unmatched_article_dirs

def collect_articles(
    metadata_dir,
    qa_output_dir,
    enable_quality_filter=True,
    min_answer_words=1,
    min_question_words=5,
):
    qa_output_dir = Path(qa_output_dir)
    matching_metadata, unmatched_article_dirs = load_matching_metadata(metadata_dir, qa_output_dir)

    articles = []
    skipped = [{"article_id": x, "reason": "metadata_not_found"} for x in unmatched_article_dirs]
    quality_filter_counts = Counter()

    for doi_key, meta in matching_metadata.items():
        article_dir = qa_output_dir / doi_key
        qa_file = find_qa_file(article_dir)

        if qa_file is None:
            skipped.append({"article_id": doi_key, "reason": "missing_qa_file"})
            continue

        title = extract_title(meta)
        year = extract_year(meta)

        if year is None:
            skipped.append({"article_id": doi_key, "reason": "missing_year"})
            continue

        rows = load_jsonl(qa_file)

        qa_records = []
        summary_records = []
        qa_idx = 0

        for row in rows:
            if "qa_pairs" in row and isinstance(row["qa_pairs"], list):
                for qa in row["qa_pairs"]:
                    q = qa.get("question")
                    a = normalize_answer(qa)
                    if not q or not a:
                        continue

                    q_stripped = q.strip()
                    a_stripped = a.strip()

                    if enable_quality_filter:
                        reason = quality_filter_reason(
                            q_stripped, a_stripped, min_answer_words, min_question_words
                        )
                        if reason is not None:
                            quality_filter_counts[reason] += 1
                            continue

                    qa_records.append({
                        "id": f"{doi_key}_q{qa_idx:04d}",
                        "article_id": doi_key,
                        "doi": restore_doi_from_key(doi_key),
                        "title": title,
                        "year": year,
                        "task": "qa",
                        "question": q_stripped,
                        "answer": a_stripped,
                        "question_type": classify_question_type(q),
                        "source_file": str(qa_file),
                    })
                    qa_idx += 1

            if "summary" in row and row["summary"]:
                summary_records.append({
                    "id": f"{doi_key}_summary",
                    "article_id": doi_key,
                    "doi": restore_doi_from_key(doi_key),
                    "title": title,
                    "year": year,
                    "task": "summary",
                    "summary": str(row["summary"]).strip(),
                    "source_file": str(qa_file),
                })

        if not qa_records:
            skipped.append({"article_id": doi_key, "reason": "no_valid_qas"})
            continue

        articles.append({
            "article_id": doi_key,
            "doi": restore_doi_from_key(doi_key),
            "title": title,
            "year": year,
            "qa_records": qa_records,
            "summary_records": summary_records,
        })

    quality_filter_stats = {
        "enabled": enable_quality_filter,
        "min_answer_words": min_answer_words,
        "min_question_words": min_question_words,
        "n_dropped_total": sum(quality_filter_counts.values()),
        "dropped_by_reason": dict(quality_filter_counts),
    }

    return articles, skipped, quality_filter_stats

def temporal_split_articles(articles, train_ratio=0.80, val_ratio=0.10):
    articles = sorted(articles, key=lambda x: (x["year"], x["article_id"]))
    n = len(articles)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = articles[:n_train]
    val = articles[n_train:n_train + n_val]
    benchmark = articles[n_train + n_val:]

    return train, val, benchmark


def random_split_articles(articles, train_ratio=0.80, val_ratio=0.10, seed=42):
    """Same 80/10/10 ratios as temporal_split_articles, but article order is
    shuffled first (task A3) instead of sorted by year, so train/val/benchmark
    are drawn from the same year distribution rather than disjoint eras."""
    articles = sorted(articles, key=lambda x: x["article_id"])  # deterministic pre-shuffle order
    rng = random.Random(seed)
    shuffled = articles[:]
    rng.shuffle(shuffled)
    n = len(shuffled)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    benchmark = shuffled[n_train + n_val:]

    return train, val, benchmark


# Task B2: near-duplicate QA pair deduplication via MinHash LSH on the
# question text. Overlapping chunks (CHUNK_OVERLAP, see chunk_data.py) mean
# near-duplicate questions can be generated both within an article and across
# articles, so dedup runs globally over the flattened pair list, not per-article.

_WORD_RE = re.compile(r"[a-z0-9]+")


def _shingle_question(question: str, n: int = 3):
    tokens = _WORD_RE.findall((question or "").lower())
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def _minhash_for_question(question: str, num_perm: int):
    m = MinHash(num_perm=num_perm)
    for shingle in _shingle_question(question):
        m.update(shingle.encode("utf-8"))
    return m


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def deduplicate_qa_records(articles, threshold=0.85, num_perm=128):
    """Cluster near-duplicate questions (Jaccard >= threshold over word
    3-shingles, via MinHash LSH) and keep one representative per cluster --
    the member with the longest answer, ties broken by id for determinism.
    Mutates each article's qa_records in place and returns dedup stats."""
    if not _HAVE_DATASKETCH:
        raise ImportError("datasketch is required for --dedup_threshold (pip install datasketch)")

    flat = [rec for art in articles for rec in art["qa_records"]]

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    uf = _UnionFind()

    for rec in flat:
        mh = _minhash_for_question(rec["question"], num_perm)
        for match_id in lsh.query(mh):
            uf.union(rec["id"], match_id)
        lsh.insert(rec["id"], mh)

    clusters = defaultdict(list)
    for rec in flat:
        clusters[uf.find(rec["id"])].append(rec)

    keep_ids = set()
    removed_ids = set()
    cluster_sizes = []

    for members in clusters.values():
        cluster_sizes.append(len(members))
        if len(members) == 1:
            keep_ids.add(members[0]["id"])
            continue
        best = max(members, key=lambda r: (len(r["answer"].split()), r["id"]))
        keep_ids.add(best["id"])
        for m in members:
            if m["id"] != best["id"]:
                removed_ids.add(m["id"])

    for art in articles:
        art["qa_records"] = [r for r in art["qa_records"] if r["id"] in keep_ids]

    stats = {
        "enabled": True,
        "threshold": threshold,
        "num_perm": num_perm,
        "n_before": len(flat),
        "n_removed": len(removed_ids),
        "n_after": len(flat) - len(removed_ids),
        "n_duplicate_clusters": sum(1 for s in cluster_sizes if s > 1),
        "largest_cluster_size": max(cluster_sizes) if cluster_sizes else 0,
    }
    return articles, stats


def write_jsonl(records, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def flatten_articles(articles, key):
    out = []
    for art in articles:
        out.extend(art[key])
    return out

def split_stats(articles):
    years = [a["year"] for a in articles]
    per_year = Counter(years)
    return {
        "n_articles": len(articles),
        "n_qa_pairs": sum(len(a["qa_records"]) for a in articles),
        "n_summaries": sum(len(a["summary_records"]) for a in articles),
        "year_min": min(years) if years else None,
        "year_max": max(years) if years else None,
        "articles_per_year": dict(sorted(per_year.items())),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        help="Folder name under the common parent, e.g. Synthetic_data_v2"
    )
    ap.add_argument(
        "--common_parent",
        type=Path,
        default=COMMON_PARENT,
        help="Common parent that contains all dataset folders"
    )
    ap.add_argument(
        "--metadata_dir",
        type=Path,
        default=METADATA_DIR_DEFAULT
    )
    ap.add_argument(
        "--out_parent",
        type=Path,
        default=OUT_PARENT_DEFAULT,
        help="Parent folder where FT_ready_* output folder will be created"
    )
    ap.add_argument("--train_ratio", type=float, default=0.80)
    ap.add_argument("--val_ratio", type=float, default=0.10)
    ap.add_argument(
        "--split_strategy",
        choices=["temporal", "random"],
        default="temporal",
        help="'temporal' (default): train on earliest years, benchmark on latest. "
             "'random' (task A3): shuffle articles before splitting, so all splits "
             "share the same year distribution -- a cleaner apples-to-apples "
             "comparison that doesn't penalize base models for not having seen "
             "the benchmark years."
    )
    ap.add_argument("--seed", type=int, default=42, help="Shuffle seed for --split_strategy random")
    ap.add_argument(
        "--min_answer_words", type=int, default=1,
        help="Task B1: drop QA pairs whose answer has fewer than this many words. "
             "Default is deliberately low (not the 20 originally suggested in "
             "FUTURE_TASKS.md) -- validated against real data, this dataset's best "
             "answers are frequently short precise facts (e.g. '98.4%%', '0.45 Ω'); "
             "a 20-word floor drops ~53%% of pairs, disproportionately the good ones. "
             "The real 'no scientific content' signal is handled separately by the "
             "evasive_non_answer rule. Raise this only if you've checked it against "
             "your own data first."
    )
    ap.add_argument(
        "--min_question_words", type=int, default=5,
        help="Task B1: drop QA pairs whose question has fewer than this many words"
    )
    ap.add_argument(
        "--skip_quality_filter", action="store_true",
        help="Task B1: disable quality filtering (keep every pair with a non-empty question/answer)"
    )
    ap.add_argument(
        "--dedup_threshold", type=float, default=0.85,
        help="Task B2: MinHash Jaccard similarity threshold above which two questions "
             "are treated as near-duplicates"
    )
    ap.add_argument(
        "--dedup_num_perm", type=int, default=128,
        help="Task B2: number of MinHash permutations"
    )
    ap.add_argument(
        "--skip_dedup", action="store_true",
        help="Task B2: disable near-duplicate deduplication"
    )
    args = ap.parse_args()

    dataset_name = args.dataset_name.strip()
    dataset_suffix = suffix_from_dataset_name(dataset_name)
    if args.split_strategy == "random":
        dataset_suffix = f"{dataset_suffix}_random"

    dataset_root = args.common_parent / dataset_name
    qa_output_dir = dataset_root / "output"
    out_dir = args.out_parent / f"FT_ready_{dataset_suffix}"

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_root}")
    if not qa_output_dir.exists():
        raise FileNotFoundError(f"Expected QA output folder not found: {qa_output_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    articles, skipped, quality_filter_stats = collect_articles(
        args.metadata_dir,
        qa_output_dir,
        enable_quality_filter=not args.skip_quality_filter,
        min_answer_words=args.min_answer_words,
        min_question_words=args.min_question_words,
    )
    articles = sorted(articles, key=lambda x: (x["year"], x["article_id"]))

    if args.skip_dedup:
        dedup_stats = {"enabled": False}
    else:
        articles, dedup_stats = deduplicate_qa_records(
            articles, threshold=args.dedup_threshold, num_perm=args.dedup_num_perm
        )
        emptied_articles = [a for a in articles if not a["qa_records"]]
        for a in emptied_articles:
            skipped.append({"article_id": a["article_id"], "reason": "no_valid_qas_after_dedup"})
        articles = [a for a in articles if a["qa_records"]]

    if args.split_strategy == "random":
        train_articles, val_articles, benchmark_articles = random_split_articles(
            articles,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    else:
        train_articles, val_articles, benchmark_articles = temporal_split_articles(
            articles,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
        )

    qa_train = flatten_articles(train_articles, "qa_records")
    qa_val = flatten_articles(val_articles, "qa_records")
    qa_benchmark = flatten_articles(benchmark_articles, "qa_records")

    summaries_all = flatten_articles(articles, "summary_records")
    summaries_train = flatten_articles(train_articles, "summary_records")
    summaries_val = flatten_articles(val_articles, "summary_records")
    summaries_benchmark = flatten_articles(benchmark_articles, "summary_records")

    write_jsonl(qa_train, out_dir / "qa_train.jsonl")
    write_jsonl(qa_val, out_dir / "qa_val.jsonl")
    write_jsonl(qa_benchmark, out_dir / "qa_benchmark.jsonl")

    if summaries_all:
        write_jsonl(summaries_all, out_dir / "summaries_all.jsonl")
        write_jsonl(summaries_train, out_dir / "summaries_train.jsonl")
        write_jsonl(summaries_val, out_dir / "summaries_val.jsonl")
        write_jsonl(summaries_benchmark, out_dir / "summaries_benchmark.jsonl")

    manifest = []
    for art in articles:
        manifest.append({
            "article_id": art["article_id"],
            "doi": art["doi"],
            "title": art["title"],
            "year": art["year"],
            "n_qa_pairs": len(art["qa_records"]),
            "n_summaries": len(art["summary_records"]),
        })
    write_jsonl(manifest, out_dir / "articles_manifest.jsonl")

    report = {
        "dataset_name": dataset_name,
        "dataset_suffix": dataset_suffix,
        "split_strategy": args.split_strategy,
        "seed": args.seed if args.split_strategy == "random" else None,
        "input": {
            "dataset_root": str(dataset_root),
            "qa_output_dir": str(qa_output_dir),
            "metadata_dir": str(args.metadata_dir),
        },
        "output_dir": str(out_dir),
        "totals": {
            "matched_articles": len(articles),
            "skipped_articles": len(skipped),
        },
        "quality_filter": quality_filter_stats,
        "dedup": dedup_stats,
        "splits": {
            "train": split_stats(train_articles),
            "val": split_stats(val_articles),
            "benchmark": split_stats(benchmark_articles),
        },
        "skipped_examples": skipped[:3],
    }

    with open(out_dir / "split_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()