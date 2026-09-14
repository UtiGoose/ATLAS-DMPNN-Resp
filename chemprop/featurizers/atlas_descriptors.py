
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import QED, Crippen, Descriptors, rdMolDescriptors

from chemprop.featurizers.base import VectorFeaturizer

__all__ = ["ATLAS_DESCRIPTOR_NAMES", "atlas_descriptors", "ATLASDescriptorFeaturizer"]

ATLAS_DESCRIPTOR_NAMES = (
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "NumAromaticRings",
    "NumAliphaticRings",
    "FractionCSP3",
    "NumHeteroatoms",
    "HeavyAtomCount",
    "MolMR",
    "LabuteASA",
    "BertzCT",
    "NumBasicN",
    "NumAcidicO",
    "QED",
    "LogPMinusTPSA",
)

_BASIC_N = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(N-[!#6]);!$(N=*);!$(N#*);!$(N-a)]")
_ACIDIC = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")


def _safe_qed(mol: Chem.Mol) -> float:
    try:
        return QED.qed(mol)
    except Exception:
        return 0.0


def atlas_descriptors(mol: Chem.Mol) -> np.ndarray:
    x = np.zeros(len(ATLAS_DESCRIPTOR_NAMES), dtype=np.float64)
    if mol is None:
        return x

    try:
        logp = Crippen.MolLogP(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        x[:] = [
            Descriptors.MolWt(mol),
            logp,
            tpsa,
            rdMolDescriptors.CalcNumHBD(mol),
            rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
            rdMolDescriptors.CalcNumAliphaticRings(mol),
            rdMolDescriptors.CalcFractionCSP3(mol),
            rdMolDescriptors.CalcNumHeteroatoms(mol),
            mol.GetNumHeavyAtoms(),
            Crippen.MolMR(mol),
            rdMolDescriptors.CalcLabuteASA(mol),
            Descriptors.BertzCT(mol),
            len(mol.GetSubstructMatches(_BASIC_N)),
            len(mol.GetSubstructMatches(_ACIDIC)),
            _safe_qed(mol),
            logp - tpsa / 100.0,
        ]
    except Exception:
        pass

    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


class ATLASDescriptorFeaturizer(VectorFeaturizer[Chem.Mol]):
    def __len__(self) -> int:
        return len(ATLAS_DESCRIPTOR_NAMES)

    def __call__(self, mol: Chem.Mol) -> np.ndarray:
        return atlas_descriptors(mol)
