
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TARGETS = {"bbbp": "p_np", "clintox_tox": "CT_TOX", "clintox_fda": "FDA_APPROVED"}

CONFIGS = {
    "baseline": [],
    "attention": ["--use-attention"],
    "positional": ["--use-position-encoding", "--use-ring-encoding"],
    "motif": ["--use-motif-encoding"],
    "full": [
        "--use-attention",
        "--use-position-encoding",
        "--use-ring-encoding",
        "--use-motif-encoding",
        "--use-mol-descriptors",
    ],
}

COMMON = [
    "-t", "classification",
    "--metrics", "roc", "prc",
    "--epochs", "30",
    "--patience", "10",
    "-b", "128",
    "--dropout", "0.2",
    "--message-hidden-dim", "300",
    "--depth", "3",
    "--ffn-hidden-dim", "300",
    "--max-lr", "1e-3",
    "--final-lr", "1e-5",
    "--weight-decay", "1e-5",
    "--lr-schedule", "cosine",
    "--num-workers", "0",
    "--accelerator", "cpu",
    "--splits-column", "split",
    "--tracking-metric", "roc",
]


def ensure_motifs(dataset: str, seed: int, target: str) -> Path:
    out = ROOT / "motifs" / f"{dataset}_seed{seed}.json"
    if out.exists():
        return out

    df = pd.read_csv(ROOT / "data" / "splits" / f"{dataset}_seed{seed}.csv")
    tmp = ROOT / "motifs" / f"_train_{dataset}_{seed}.csv"
    tmp.parent.mkdir(exist_ok=True)
    df[df.split == "train"][["smiles", target]].to_csv(tmp, index=False)

    subprocess.run(
        [sys.executable, "-m", "chemprop.motif.aco_miner",
         "-i", str(tmp), "-s", "smiles", "-o", str(out),
         "--n-ants", "200", "--n-iter", "100", "--top-k", "30",
         "--freq-sample", "400", "--seed", str(seed), "-y", target],
        cwd=ROOT, check=True, capture_output=True,
    )
    tmp.unlink()
    return out


def parse_metrics(log: str) -> dict[str, float]:
    out = {}
    for line in log.splitlines():
        if "test/" in line:
            frag = line.split("test/")[-1]
            key, _, val = frag.partition(":")
            try:
                out[key.strip()] = float(val)
            except ValueError:
                pass
    return out


def run_one(dataset: str, config: str, seed: int, out_root: Path) -> dict:
    data = ROOT / "data" / "splits" / f"{dataset}_seed{seed}.csv"
    out_dir = out_root / f"{dataset}_{config}_seed{seed}"

    cmd = [sys.executable, "-m", "chemprop.cli.main", "train",
           "-i", str(data), "-s", "smiles",
           "--target-columns", TARGETS[dataset],
           "-o", str(out_dir),
           "--data-seed", str(seed), "--pytorch-seed", str(seed),
           *COMMON, *CONFIGS[config]]

    if "--use-motif-encoding" in CONFIGS[config]:
        cmd += ["--motif-library-path", str(ensure_motifs(dataset, seed, TARGETS[dataset]))]

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    elapsed = time.time() - t0

    metrics = parse_metrics(proc.stdout + proc.stderr)
    row = {"dataset": dataset, "config": config, "seed": seed,
           "seconds": round(elapsed, 1), "ok": proc.returncode == 0, **metrics}

    if proc.returncode != 0:
        (out_root / f"FAILED_{dataset}_{config}_seed{seed}.log").write_text(
            proc.stdout + proc.stderr
        )
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(TARGETS))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    out_root = ROOT / args.out
    out_root.mkdir(exist_ok=True)
    results_path = out_root / "results.csv"

    rows = []
    if results_path.exists():
        rows = pd.read_csv(results_path).to_dict("records")
    done = {(r["dataset"], r["config"], r["seed"]) for r in rows}

    for dataset in args.datasets:
        for seed in args.seeds:
            for config in args.configs:
                if (dataset, config, seed) in done:
                    continue
                rows.append(run_one(dataset, config, seed, out_root))
                pd.DataFrame(rows).to_csv(results_path, index=False)


if __name__ == "__main__":
    main()
