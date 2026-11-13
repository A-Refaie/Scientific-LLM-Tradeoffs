"""Find QA pairs contaminated by the leaked FEC/SEI/hard-carbon fact family.

Reproduces task B7's ad hoc audit as a committed, reusable script (task B8).
Searches an answer field for the fact family (contains "FEC" + "SEI" + "hard
carbon", case-insensitive) rather than an exact-string match, since the
leak survived as heavy paraphrasing after B5's verbatim-only fix.

Usage:
    python scripts/find_fec_sei_leak.py data/FT_ready_v2_v4/qa_benchmark.jsonl
    python scripts/find_fec_sei_leak.py data/FT_ready_v2_v4/qa_train.jsonl data/FT_ready_v2_v4/qa_val.jsonl data/FT_ready_v2_v4/qa_benchmark.jsonl
"""

import json
import re
import sys

# Word-boundary patterns: a plain substring check on "fec"/"sei" false-positives
# on common English words that happen to contain those letters in sequence
# ("affects", "effect", "perfect", "defect" all contain "fec"; "design",
# "seismic" etc. contain "sei"). FEC/SEI only ever appear as standalone
# tokens/acronyms in this domain, so \b...\b is the correct match.
FACT_PATTERNS = [
    re.compile(r"\bfec\b", re.IGNORECASE),
    re.compile(r"\bsei\b", re.IGNORECASE),
    re.compile(r"\bhard carbon\b", re.IGNORECASE),
]


def is_leaked(answer: str) -> bool:
    return all(p.search(answer) for p in FACT_PATTERNS)


def main(paths: list[str]) -> None:
    total = 0
    leaked = []
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                total += 1
                answer = row.get("answer", row.get("Answer", ""))
                if is_leaked(answer):
                    leaked.append({"file": path, **row})

    print(f"Total QA pairs scanned: {total}")
    print(f"Leaked (FEC+SEI+hard carbon fact family): {len(leaked)} "
          f"({100 * len(leaked) / total:.3f}%)")

    by_article = {}
    for row in leaked:
        by_article.setdefault(row["article_id"], []).append(row)

    print(f"Distinct articles affected: {len(by_article)}")
    print()
    for article_id, rows in sorted(by_article.items(), key=lambda kv: -len(kv[1])):
        print(f"  {article_id}  ({rows[0].get('doi', '?')})  "
              f"{rows[0].get('title', '?')[:70]!r}  -- {len(rows)} leaked pair(s)")

    out_path = "leaked_fec_sei_items.jsonl"
    with open(out_path, "w") as f:
        for row in leaked:
            f.write(json.dumps(row) + "\n")
    print(f"\nWrote {len(leaked)} leaked item(s) to {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
