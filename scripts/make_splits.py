
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def scaffold_split(smiles, seed, sizes=(0.8, 0.1, 0.1)):
    groups = {}
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        key = "" if mol is None else MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        groups.setdefault(key, []).append(i)

    rng = np.random.default_rng(seed)
    buckets = list(groups.values())
    rng.shuffle(buckets)
    buckets.sort(key=len, reverse=True)

    n = len(smiles)
    n_train, n_val = int(sizes[0] * n), int(sizes[1] * n)
    split = np.empty(n, dtype=object)
    tr, va = [], []
    for b in buckets:
        if len(tr) + len(b) <= n_train:
            tr += b
        elif len(va) + len(b) <= n_val:
            va += b
        else:
            split[b] = "test"
    split[tr] = "train"
    split[va] = "val"
    split[split == None] = "test"
    return split

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "chemprop"

DATASETS = {
    "bbbp": (SRC / "BBBP_experiments/BBBP_p_np", "BBBP_p_np", "p_np"),
    "clintox_tox": (SRC / "clintox_experiments/clintox_CT_TOX", "clintox_CT_TOX", "CT_TOX"),
    "clintox_fda": (
        SRC / "clintox_experiments/clintox_FDA_APPROVED",
        "clintox_FDA_APPROVED",
        "FDA_APPROVED",
    ),
}


def stratified_split(y: np.ndarray, seed: int, sizes=(0.8, 0.1, 0.1)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    split = np.empty(len(y), dtype=object)

    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_train = int(round(sizes[0] * len(idx)))
        n_val = int(round(sizes[1] * len(idx)))
        split[idx[:n_train]] = "train"
        split[idx[n_train : n_train + n_val]] = "val"
        split[idx[n_train + n_val :]] = "test"

    return split


def main(seeds, mode="random"):
    out_dir = ROOT / "data" / "splits"
    out_dir.mkdir(exist_ok=True)

    for name, (folder, stem, target) in DATASETS.items():
        frames = [
            pd.read_csv(folder / f"{stem}_{part}.csv")
            for part in ("train", "test")
            if (folder / f"{stem}_{part}.csv").exists()
        ]
        df = pd.concat(frames, ignore_index=True)
        df = df[["smiles", target]].dropna().drop_duplicates(subset="smiles").reset_index(drop=True)

        for seed in seeds:
            out = df.copy()
            if mode == "scaffold":
                out["split"] = scaffold_split(out["smiles"].tolist(), seed)
            else:
                out["split"] = stratified_split(out[target].to_numpy(), seed)
            suffix = "_scaffold" if mode == "scaffold" else ""
            path = out_dir / f"{name}{suffix}_seed{seed}.csv"
            out.to_csv(path, index=False)

            counts = out["split"].value_counts().to_dict()
            print(f"{path.name}: n={len(out)} pos_rate={out[target].mean():.3f} {counts}")


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = "scaffold" if "--scaffold" in args else "random"
    seeds = [int(a) for a in args if a.isdigit()] or [0, 1, 2]
    main(seeds, mode)
