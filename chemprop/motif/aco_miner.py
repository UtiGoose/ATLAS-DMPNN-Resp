
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 2.0
DEFAULT_RHO = 0.3

HETERO = {7, 8, 15, 16, 9, 17, 35, 53}


def bond_heuristic(bond: Chem.Bond) -> float:
    eta = 1.0
    if bond.IsInRing():
        eta += 1.0
    if bond.GetIsConjugated():
        eta += 1.0

    a, b = bond.GetBeginAtom(), bond.GetEndAtom()
    if a.GetAtomicNum() in HETERO or b.GetAtomicNum() in HETERO:
        eta += 0.5
    if bond.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
        eta += 0.5
    return eta


def fragment_validity(mol: Chem.Mol, atoms: set[int]) -> float:
    validity = 1.0

    for ring in mol.GetRingInfo().AtomRings():
        inside = sum(1 for i in ring if i in atoms)
        if inside == 0 or inside == len(ring):
            continue
        aromatic = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
        validity *= 0.4 if aromatic else 0.7

    for bond in mol.GetBonds():
        if bond.GetBondType() is not Chem.BondType.DOUBLE:
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (i in atoms) ^ (j in atoms):
            other = mol.GetAtomWithIdx(j if i in atoms else i)
            if other.GetAtomicNum() in (7, 8, 16):
                validity *= 0.6

    return max(validity, 0.05)


def chemistry_prior(mol: Chem.Mol, atoms: set[int]) -> float:
    els = [mol.GetAtomWithIdx(i) for i in atoms]
    prior = 0.25
    if any(a.GetAtomicNum() in HETERO for a in els):
        prior += 0.75
    if sum(a.IsInRing() for a in els) >= 3:
        prior += 0.75
    if any(a.GetIsAromatic() for a in els):
        prior += 0.5
    return prior


class ACOMotifMiner:
    def __init__(
        self,
        n_ants: int = 200,
        n_iter: int = 100,
        size_min: int = 3,
        size_max: int = 8,
        alpha: float = DEFAULT_ALPHA,
        beta: float = DEFAULT_BETA,
        rho: float = DEFAULT_RHO,
        top_k: int = 30,
        freq_sample: int = 400,
        min_freq: int = 5,
        cov_min: float = 0.02,
        cov_max: float = 0.60,
        cov_soft: float = 0.10,
        max_jaccard: float = 0.6,
        shrink_z: float = 1.0,
        seed: int = 0,
    ):
        self.n_ants = n_ants
        self.n_iter = n_iter
        self.size_min = size_min
        self.size_max = size_max
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.top_k = top_k
        self.freq_sample = freq_sample
        self.min_freq = min_freq
        self.cov_min = cov_min
        self.cov_max = cov_max
        self.cov_soft = cov_soft
        self.max_jaccard = max_jaccard
        self.shrink_z = shrink_z
        self.rng = random.Random(seed)

    def _walk(self, mol: Chem.Mol, tau: dict[int, float]) -> set[int] | None:
        n = mol.GetNumAtoms()
        if n < self.size_min:
            return None

        target = self.rng.randint(self.size_min, min(self.size_max, n))
        atoms = {self.rng.randrange(n)}

        while len(atoms) < target:
            frontier = []
            for i in atoms:
                for bond in mol.GetAtomWithIdx(i).GetBonds():
                    j = bond.GetOtherAtomIdx(i)
                    if j in atoms:
                        continue
                    w = (tau[bond.GetIdx()] ** self.alpha) * (self._eta[bond.GetIdx()] ** self.beta)
                    frontier.append((j, w))
            if not frontier:
                break

            total = sum(w for _, w in frontier)
            if total <= 0:
                atoms.add(self.rng.choice(frontier)[0])
                continue

            r = self.rng.random() * total
            acc = 0.0
            for j, w in frontier:
                acc += w
                if acc >= r:
                    atoms.add(j)
                    break

        return atoms if len(atoms) >= self.size_min else None

    def _to_smarts(self, mol: Chem.Mol, atoms: set[int]) -> str | None:
        symbols = []
        for i in range(mol.GetNumAtoms()):
            a = mol.GetAtomWithIdx(i)
            q = f"#{a.GetAtomicNum()}"
            q += ";a" if a.GetIsAromatic() else ";A"
            q += ";R" if a.IsInRing() else ";!R"
            if a.GetFormalCharge():
                q += f";{'+' if a.GetFormalCharge() > 0 else '-'}{abs(a.GetFormalCharge())}"
            symbols.append(f"[{q}]")

        try:
            smarts = Chem.MolFragmentToSmiles(
                mol,
                atomsToUse=sorted(atoms),
                atomSymbols=symbols,
                allBondsExplicit=True,
                canonical=True,
            )
        except Exception:
            return None
        if not smarts or Chem.MolFromSmarts(smarts) is None:
            return None
        return smarts

    def _stats(self, smarts: str) -> tuple[int, float]:
        if smarts in self._freq_cache:
            return self._freq_cache[smarts]

        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            self._freq_cache[smarts] = (0, 0.0)
            return self._freq_cache[smarts]

        mask = [m.HasSubstructMatch(patt) for m in self._freq_mols]
        hits = sum(mask)

        sep = 0.0
        if 0 < hits < len(mask):
            hit_y = [y for y, h in zip(self._freq_y, mask) if h]
            mis_y = [y for y, h in zip(self._freq_y, mask) if not h]
            n1, n2 = len(hit_y), len(mis_y)
            p1, p2 = sum(hit_y) / n1, sum(mis_y) / n2
            var = p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2
            sep = max(0.0, abs(p1 - p2) - self.shrink_z * math.sqrt(max(var, 0.0)))

        self._freq_cache[smarts] = (hits, sep)
        return hits, sep

    def _score(self, mol, atoms, freq, sep, n_ref) -> float:
        cov = freq / n_ref
        if not (self.cov_min <= cov <= self.cov_max):
            return 0.0
        return (
            min(1.0, cov / self.cov_soft)
            * sep
            * math.log2(len(atoms))
            * fragment_validity(mol, atoms)
            * chemistry_prior(mol, atoms)
        )

    def mine(self, smiles: list[str], labels: list[float]) -> list[str]:
        pairs = []
        for i, smi in enumerate(smiles):
            m = Chem.MolFromSmiles(smi)
            if m is not None and m.GetNumAtoms() >= self.size_min:
                pairs.append((m, labels[i]))
        mols = [m for m, _ in pairs]
        ys = [y for _, y in pairs]
        if not mols:
            raise ValueError("no valid molecules")

        if len(mols) <= self.freq_sample:
            idx = list(range(len(mols)))
        else:
            idx = self.rng.sample(range(len(mols)), self.freq_sample)
        self._freq_mols = [mols[i] for i in idx]
        self._freq_y = [ys[i] for i in idx]
        n_ref = len(self._freq_mols)
        self._freq_cache: dict[str, tuple[int, float]] = {}

        tau = [defaultdict(lambda: 1.0) for _ in mols]
        eta_all = [{b.GetIdx(): bond_heuristic(b) for b in m.GetBonds()} for m in mols]
        best: dict[str, float] = {}

        for _ in range(self.n_iter):
            deposits = [defaultdict(float) for _ in mols]

            for _ in range(self.n_ants):
                gi = self.rng.randrange(len(mols))
                mol = mols[gi]
                self._eta = eta_all[gi]

                atoms = self._walk(mol, tau[gi])
                if atoms is None:
                    continue

                smarts = self._to_smarts(mol, atoms)
                if smarts is None:
                    continue

                freq, sep = self._stats(smarts)
                if freq < self.min_freq:
                    continue

                score = self._score(mol, atoms, freq, sep, n_ref)
                if score <= 0:
                    continue

                best[smarts] = max(best.get(smarts, 0.0), score)
                for bond in mol.GetBonds():
                    i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    if i in atoms and j in atoms:
                        deposits[gi][bond.GetIdx()] += score

            for gi, dep in enumerate(deposits):
                t = tau[gi]
                for key in list(t):
                    t[key] *= 1.0 - self.rho
                for key, val in dep.items():
                    t[key] = t[key] + val
                if t:
                    hi = max(t.values())
                    if hi > 10.0:
                        for key in t:
                            t[key] *= 10.0 / hi

        return self._select(best)

    def _select(self, best: dict[str, float]) -> list[str]:
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        n_ref = len(self._freq_mols)

        selected: list[str] = []
        chosen_bits: list[set[int]] = []
        for smarts, _ in ranked:
            patt = Chem.MolFromSmarts(smarts)
            if patt is None:
                continue

            bits = {i for i, m in enumerate(self._freq_mols) if m.HasSubstructMatch(patt)}
            if not (self.cov_min <= len(bits) / n_ref <= self.cov_max):
                continue
            if any(len(bits & b) / max(len(bits | b), 1) > self.max_jaccard for b in chosen_bits):
                continue

            chosen_bits.append(bits)
            selected.append(smarts)
            if len(selected) >= self.top_k:
                break

        return selected


def mine_to_json(
    csv_path: str,
    smiles_column: str,
    target_column: str,
    out_json: str,
    top_k: int = 30,
    **kwargs,
) -> list[str]:
    import pandas as pd

    df = pd.read_csv(csv_path)[[smiles_column, target_column]].dropna()
    miner = ACOMotifMiner(top_k=top_k, **kwargs)
    motifs = miner.mine(
        df[smiles_column].astype(str).tolist(), df[target_column].astype(float).tolist()
    )

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(motifs, indent=2))
    return motifs


def main() -> None:
    p = argparse.ArgumentParser(description="ACO motif mining")
    p.add_argument("-i", "--input", required=True, help="training CSV")
    p.add_argument("-s", "--smiles-column", default="smiles")
    p.add_argument("-y", "--target-column", required=True)
    p.add_argument("-o", "--output", required=True, help="output JSON")
    p.add_argument("--n-ants", type=int, default=200)
    p.add_argument("--n-iter", type=int, default=100)
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--freq-sample", type=int, default=400)
    p.add_argument("--min-freq", type=int, default=5)
    p.add_argument("--cov-min", type=float, default=0.02)
    p.add_argument("--cov-max", type=float, default=0.60)
    p.add_argument("--cov-soft", type=float, default=0.10)
    p.add_argument("--max-jaccard", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    motifs = mine_to_json(
        args.input,
        args.smiles_column,
        args.target_column,
        args.output,
        top_k=args.top_k,
        n_ants=args.n_ants,
        n_iter=args.n_iter,
        freq_sample=args.freq_sample,
        min_freq=args.min_freq,
        cov_min=args.cov_min,
        cov_max=args.cov_max,
        cov_soft=args.cov_soft,
        max_jaccard=args.max_jaccard,
        seed=args.seed,
    )
    print(f"mined {len(motifs)} motifs -> {args.output}")
    for m in motifs:
        print(" ", m)


if __name__ == "__main__":
    main()
