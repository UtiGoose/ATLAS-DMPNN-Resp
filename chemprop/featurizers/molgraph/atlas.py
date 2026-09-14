
from dataclasses import InitVar, dataclass, field

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Mol, rdMolDescriptors, rdPartialCharges

from chemprop.data.molgraph import MolGraph
from chemprop.featurizers.base import GraphFeaturizer
from chemprop.featurizers.molgraph.mixins import _MolGraphFeaturizerMixin

RWSE_KS = (2, 3, 4, 5, 6, 7, 8, 10, 12, 16)
POSITION_FDIM = len(RWSE_KS) + 2
CHEM_FDIM = 7
RING_FDIM = 12


@dataclass
class ATLASMolGraphFeaturizer(_MolGraphFeaturizerMixin, GraphFeaturizer[Mol]):
    use_position: bool = True
    use_ring: bool = True
    use_3d: bool = False
    motif_smarts: tuple[str, ...] = ()
    extra_atom_fdim: InitVar[int] = 0
    extra_bond_fdim: InitVar[int] = 0
    _patterns: list = field(default_factory=list, init=False, repr=False)

    def __post_init__(self, extra_atom_fdim: int = 0, extra_bond_fdim: int = 0):
        super().__post_init__()

        self.d_base = self.atom_fdim + extra_atom_fdim

        if self.use_position:
            self.d_chem = CHEM_FDIM
            self.d_pos = POSITION_FDIM + CHEM_FDIM + (3 if self.use_3d else 0)
        else:
            self.d_chem = 0
            self.d_pos = 0

        self.d_ring = RING_FDIM if self.use_ring else 0

        self._patterns = []
        for smarts in self.motif_smarts:
            patt = Chem.MolFromSmarts(smarts)
            if patt is None:
                raise ValueError(f"bad SMARTS: {smarts!r}")
            self._patterns.append(patt)
        self.d_motif = len(self._patterns)

        self.atom_fdim = self.d_base + self.d_pos + self.d_ring + self.d_motif
        self.bond_fdim += extra_bond_fdim

    @property
    def block_dims(self) -> dict[str, int]:
        return {
            "d_base": self.d_base,
            "d_pos": self.d_pos,
            "d_ring": self.d_ring,
            "d_motif": self.d_motif,
        }

    def __call__(
        self,
        mol: Chem.Mol,
        atom_features_extra: np.ndarray | None = None,
        bond_features_extra: np.ndarray | None = None,
    ) -> MolGraph:
        n_atoms = mol.GetNumAtoms()
        n_bonds = mol.GetNumBonds()

        if n_atoms == 0:
            V = np.zeros((1, self.atom_fdim), dtype=np.single)
        else:
            blocks = [np.array([self.atom_featurizer(a) for a in mol.GetAtoms()], dtype=np.single)]
            if atom_features_extra is not None:
                blocks.append(np.asarray(atom_features_extra, dtype=np.single))
            if self.d_pos:
                blocks.append(self._position_features(mol))
                blocks.append(self._chem_features(mol))
            if self.d_ring:
                blocks.append(self._ring_features(mol))
            if self.d_motif:
                blocks.append(self._motif_features(mol))
            V = np.hstack(blocks).astype(np.single)

        E = np.empty((2 * n_bonds, self.bond_fdim), dtype=np.single)
        edge_index = [[], []]

        i = 0
        for bond in mol.GetBonds():
            x_e = self.bond_featurizer(bond)
            if bond_features_extra is not None:
                x_e = np.concatenate((x_e, bond_features_extra[bond.GetIdx()]), dtype=np.single)
            E[i : i + 2] = x_e

            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            edge_index[0].extend([u, v])
            edge_index[1].extend([v, u])
            i += 2

        rev_edge_index = np.arange(len(E)).reshape(-1, 2)[:, ::-1].ravel()
        return MolGraph(V, E, np.array(edge_index, int), rev_edge_index)

    def _position_features(self, mol: Chem.Mol) -> np.ndarray:
        n = mol.GetNumAtoms()
        width = POSITION_FDIM + (3 if self.use_3d else 0)
        out = np.zeros((n, width), dtype=np.single)

        A = np.asarray(Chem.GetAdjacencyMatrix(mol), dtype=np.float64)
        deg = A.sum(1)
        deg[deg == 0] = 1.0
        P = A / deg[:, None]

        Pk = np.eye(n, dtype=np.float64)
        want = {k: i for i, k in enumerate(RWSE_KS)}
        for k in range(1, max(RWSE_KS) + 1):
            Pk = Pk @ P
            if k in want:
                out[:, want[k]] = np.diag(Pk)

        j = len(RWSE_KS)
        D = np.asarray(Chem.GetDistanceMatrix(mol), dtype=np.float64)
        D[~np.isfinite(D)] = 0.0
        D[D > 1e6] = 0.0
        diam = max(D.max(), 1.0)
        out[:, j] = D.max(1) / diam
        out[:, j + 1] = D.mean(1) / diam

        if self.use_3d:
            radial = self._radial(mol, n)
            if radial is not None:
                out[:, -3], out[:, -2], out[:, -1] = radial

        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _radial(self, mol: Chem.Mol, n: int):
        conf_mol = self._embed(mol)
        if conf_mol is None:
            return None
        conf = conf_mol.GetConformer()
        pos = np.array([list(conf.GetAtomPosition(i)) for i in range(n)], dtype=np.single)
        pos = pos - pos.mean(0)
        r = np.sqrt((pos**2).sum(1))
        s = r.max() + 1e-6
        return r / s, (r / s) ** 2, np.exp(-r / s)

    def _chem_features(self, mol: Chem.Mol) -> np.ndarray:
        n = mol.GetNumAtoms()
        out = np.zeros((n, CHEM_FDIM), dtype=np.single)

        try:
            m = Chem.Mol(mol)
            rdPartialCharges.ComputeGasteigerCharges(m, nIter=12, throwOnParamFailure=False)
            q = np.array(
                [a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()], dtype=np.float64
            )
            out[:, 0] = np.clip(np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
        except Exception:
            pass

        try:
            contribs = rdMolDescriptors._CalcCrippenContribs(mol)
            out[:, 1] = [c[0] for c in contribs]
            out[:, 2] = [c[1] / 10.0 for c in contribs]
        except Exception:
            pass

        try:
            out[:, 3] = np.asarray(rdMolDescriptors._CalcTPSAContribs(mol)) / 10.0
        except Exception:
            pass

        try:
            out[:, 4] = np.asarray(rdMolDescriptors._CalcLabuteASAContribs(mol)[0][:n]) / 10.0
        except Exception:
            pass

        for i, a in enumerate(mol.GetAtoms()):
            z = a.GetAtomicNum()
            out[i, 5] = float(z in (7, 8) and a.GetTotalNumHs() > 0)
            out[i, 6] = float(z in (7, 8) and a.GetFormalCharge() <= 0)

        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _ring_features(self, mol: Chem.Mol) -> np.ndarray:
        n = mol.GetNumAtoms()
        out = np.zeros((n, RING_FDIM), dtype=np.single)
        rings = mol.GetRingInfo().AtomRings()

        for idx in range(n):
            atom = mol.GetAtomWithIdx(idx)
            member = [r for r in rings if idx in r]
            sizes = [len(r) for r in member]

            out[idx, 0] = float(atom.IsInRing())
            for s in sizes:
                out[idx, min(max(s, 3), 8) - 2] = 1.0
            out[idx, 7] = min(len(sizes), 3) / 3.0
            arom = [all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r) for r in member]
            out[idx, 8] = float(any(arom))
            out[idx, 9] = float(any(not a for a in arom))
            shared = [len(set(a) & set(b)) for i, a in enumerate(member) for b in member[i + 1 :]]
            out[idx, 10] = float(any(s >= 2 for s in shared))
            out[idx, 11] = float(bool(shared) and all(s == 1 for s in shared))
        return out

    def _motif_features(self, mol: Chem.Mol) -> np.ndarray:
        out = np.zeros((mol.GetNumAtoms(), self.d_motif), dtype=np.single)
        for k, patt in enumerate(self._patterns):
            for match in mol.GetSubstructMatches(patt, uniquify=True, maxMatches=64):
                out[list(match), k] = 1.0
        return out

    @staticmethod
    def _embed(mol: Chem.Mol) -> Chem.Mol | None:
        if mol.GetNumConformers() > 0:
            return mol
        try:
            mh = Chem.AddHs(Chem.Mol(mol))
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            if AllChem.EmbedMolecule(mh, params) != 0:
                return None
            AllChem.MMFFOptimizeMolecule(mh, maxIters=200)
            return Chem.RemoveHs(mh)
        except Exception:
            return None
