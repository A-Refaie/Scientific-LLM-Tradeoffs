"""Task C17: walk every checkpointed training run's trainer_state.json and flag
runs where load_best_model_at_end (metric_for_best_model="eval_loss") resolved
to the very first eval -- i.e. eval_loss got monotonically worse for the rest of
training, so the "best"/saved checkpoint is a severely undertrained snapshot
(usually ~1.5% into training, right after warmup) rather than the intended
final model. Run against the HPC models directory (default
models); prints one row per run with its selected
pattern (MONO_UP / FROZEN / NORMAL) and job config for correlation.
"""
import argparse
import glob
import json
import os
import re


def scan(base):
    rows = []
    for d in sorted(glob.glob(os.path.join(base, "*"))):
        if not os.path.isdir(d):
            continue
        ckpts = sorted(
            [c for c in glob.glob(os.path.join(d, "checkpoint-*")) if os.path.isdir(c)],
            key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)),
        )
        if not ckpts:
            continue
        latest = ckpts[-1]
        ts_path = os.path.join(latest, "trainer_state.json")
        if not os.path.exists(ts_path):
            continue
        try:
            j = json.load(open(ts_path))
        except Exception:
            continue
        hist = [e for e in j.get("log_history", []) if "eval_loss" in e]
        if not hist:
            continue
        first = hist[0]
        best_step, best_val = None, None
        for e in hist:
            if best_val is None or e["eval_loss"] < best_val:
                best_val, best_step = e["eval_loss"], e["step"]
        spread = max(h["eval_loss"] for h in hist) - min(h["eval_loss"] for h in hist)
        pattern = (
            "MONO_UP" if best_step == first["step"]
            else ("FROZEN" if spread < 0.02 else "NORMAL")
        )

        spec = {}
        summary_path = os.path.join(d, "train_summary.json")
        if os.path.exists(summary_path):
            try:
                s = json.load(open(summary_path))
                spec = {k: s.get(k) for k in [
                    "model_name", "load_in_4bit", "load_in_8bit", "include_metadata",
                    "packing", "learning_rate", "batch_size", "grad_accum",
                    "lora_r", "warmup_ratio",
                ]}
            except Exception:
                pass
        rows.append((os.path.basename(d), pattern, best_step, len(hist), spec))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", default="models")
    args = ap.parse_args()

    rows = scan(args.models_dir)
    print("pattern\tbest_step\tn_evals\tmodel_name\tload_in_4bit\tload_in_8bit\t"
          "include_metadata\tpacking\tlr\tbs\tga\tlora_r\twarmup\tname")
    for name, pattern, best_step, n_evals, spec in rows:
        print(f"{pattern}\t{best_step}\t{n_evals}\t{spec.get('model_name')}\t"
              f"{spec.get('load_in_4bit')}\t{spec.get('load_in_8bit')}\t"
              f"{spec.get('include_metadata')}\t{spec.get('packing')}\t"
              f"{spec.get('learning_rate')}\t{spec.get('batch_size')}\t"
              f"{spec.get('grad_accum')}\t{spec.get('lora_r')}\t"
              f"{spec.get('warmup_ratio')}\t{name}")

    n = len(rows)
    counts = {}
    for _, pattern, *_ in rows:
        counts[pattern] = counts.get(pattern, 0) + 1
    print(f"\n# {n} runs scanned: " + ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
