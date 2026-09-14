
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ["replace", "skip_input", "reset", "residual", "layernorm", "highway",
            "gate", "gate_channel"]


def best_val_roc(out_dir: Path) -> float | None:
    hits = list(out_dir.rglob("metrics.csv"))
    if not hits:
        return None
    df = pd.read_csv(hits[0])
    if "val/roc" not in df:
        return None
    col = df["val/roc"].dropna()
    return float(col.max()) if len(col) else None


def run(dataset: str, target: str, variant: str | None, seed: int, epochs: int,
        out_root: Path, with_attention: bool) -> float | None:
    tag = variant or "baseline"
    out_dir = out_root / f"{dataset}_{tag}_seed{seed}"

    cmd = [sys.executable, "-m", "chemprop.cli.main", "train",
           "-i", str(ROOT / "data" / "splits" / f"{dataset}_seed{seed}.csv"),
           "-s", "smiles", "--target-columns", target, "-o", str(out_dir),
           "-t", "classification", "--metrics", "roc", "prc",
           "--splits-column", "split", "--data-seed", str(seed),
           "--pytorch-seed", str(seed), "--epochs", str(epochs), "--patience", "10",
           "-b", "128", "--dropout", "0.2", "--message-hidden-dim", "300",
           "--depth", "3", "--ffn-hidden-dim", "300", "--max-lr", "1e-3",
           "--final-lr", "1e-5", "--weight-decay", "1e-5", "--lr-schedule", "cosine"]

    if variant is not None:
        cmd += ["--use-gru", "--gru-variant", variant]
    if with_attention:
        cmd += ["--use-attention"]

    subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return best_val_roc(out_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bbbp")
    ap.add_argument("--target", default="p_np")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--with-attention", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--out", default="runs_gru")
    args = ap.parse_args()

    out_root = ROOT / args.out
    out_root.mkdir(exist_ok=True)
    path = out_root / "val_scores.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["variant"], r["seed"]) for r in rows}

    todo = ([None] if args.baseline else []) + list(args.variants)
    for variant in todo:
        for seed in args.seeds:
            tag = variant or "baseline"
            if (tag, seed) in done:
                continue
            val = run(args.dataset, args.target, variant, seed, args.epochs,
                      out_root, args.with_attention)
            rows.append({"variant": tag, "seed": seed, "val_roc": val})
            print(json.dumps(rows[-1]), flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()
