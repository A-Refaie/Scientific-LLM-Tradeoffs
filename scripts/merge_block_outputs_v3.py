#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def collect_jsonl(path: Path):
    records = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(records, path: Path):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")


def merge_pattern(final_dir: Path, pattern: str, output_name: str):
    records = []
    matched = sorted(final_dir.glob(pattern))
    for path in matched:
        records.extend(collect_jsonl(path))
    output_path = final_dir / output_name
    write_jsonl(records, output_path)
    return matched, output_path, len(records)


def main():
    script_dir = Path(__file__).resolve().parent
    work_dir = script_dir.parent

    parser = argparse.ArgumentParser(description="Merge v3 block jsonl outputs.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=work_dir / "data" / "Synthetic_data_v3",
        help="Root of the Synthetic_data_v3 tree.",
    )
    args = parser.parse_args()

    final_dir = args.output_root / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("all_qa_pairs.block_*_of_*.jsonl", "all_qa_pairs.merged.jsonl"),
        ("qa_pairs_only.block_*_of_*.jsonl", "qa_pairs_only.merged.jsonl"),
        ("summaries_only.block_*_of_*.jsonl", "summaries_only.merged.jsonl"),
    ]

    for pattern, output_name in jobs:
        matched, output_path, count = merge_pattern(final_dir, pattern, output_name)
        print(f"{pattern}: matched {len(matched)} files")
        print(f"Wrote {count} records to {output_path}")


if __name__ == "__main__":
    main()