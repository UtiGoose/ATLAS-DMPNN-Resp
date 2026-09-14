
import json
import logging
from pathlib import Path
from typing import Sequence

from chemprop.data.datapoints import MoleculeDatapoint
from chemprop.data.datasets import MoleculeDataset
from chemprop.featurizers import get_multi_hot_atom_featurizer
from chemprop.featurizers.bond import MultiHotBondFeaturizer, RIGRBondFeaturizer
from chemprop.featurizers.molgraph.atlas import ATLASMolGraphFeaturizer

logger = logging.getLogger(__name__)


def atlas_enabled(args) -> bool:
    return bool(
        getattr(args, "use_attention", False)
        or getattr(args, "use_position_encoding", False)
        or getattr(args, "use_ring_encoding", False)
        or getattr(args, "use_motif_encoding", False)
        or getattr(args, "use_gru", False)
    )


def load_motifs(args) -> tuple[str, ...]:
    if not getattr(args, "use_motif_encoding", False):
        return ()

    path = getattr(args, "motif_library_path", None)
    if path is None:
        raise ValueError("--use-motif-encoding requires --motif-library-path")

    motifs = json.loads(Path(path).read_text())
    if not isinstance(motifs, list) or not all(isinstance(m, str) for m in motifs):
        raise ValueError(f"{path} must contain a JSON list of SMARTS strings")

    logger.info(f"loaded {len(motifs)} motifs from {path}")
    return tuple(motifs)


def make_atlas_dataset(args, data: Sequence[MoleculeDatapoint]) -> MoleculeDataset:
    mode = args.multi_hot_atom_featurizer_mode
    atom_featurizer = get_multi_hot_atom_featurizer(mode)
    bond_featurizer = RIGRBondFeaturizer() if mode == "RIGR" else MultiHotBondFeaturizer()

    extra_atom_fdim = data[0].V_f.shape[1] if data[0].V_f is not None else 0
    extra_bond_fdim = data[0].E_f.shape[1] if data[0].E_f is not None else 0

    featurizer = ATLASMolGraphFeaturizer(
        atom_featurizer=atom_featurizer,
        bond_featurizer=bond_featurizer,
        use_position=bool(getattr(args, "use_position_encoding", False)),
        use_ring=bool(getattr(args, "use_ring_encoding", False)),
        use_3d=bool(getattr(args, "use_3d_info", False)),
        motif_smarts=load_motifs(args),
        extra_atom_fdim=extra_atom_fdim,
        extra_bond_fdim=extra_bond_fdim,
    )
    return MoleculeDataset(data, featurizer)


def atlas_mp_kwargs(args, featurizer) -> dict:
    dims = featurizer.block_dims
    return dict(
        d_pos=dims["d_pos"],
        d_ring=dims["d_ring"],
        d_motif=dims["d_motif"],
        lambda_p=getattr(args, "lambda_p", 0.1),
        lambda_r=getattr(args, "lambda_r", 0.1),
        attention=bool(getattr(args, "use_attention", False)),
        d_attn=getattr(args, "attention_hidden_dim", 150),
        gru=bool(getattr(args, "use_gru", False)),
        gru_variant=getattr(args, "gru_variant", "gate"),
        motif_smarts=tuple(featurizer.motif_smarts),
        use_3d=bool(getattr(args, "use_3d_info", False)),
    )


def featurizer_from_model(model, mode: str = "V2", extra_atom_fdim: int = 0, extra_bond_fdim: int = 0):
    mp = model.message_passing
    atom_featurizer = get_multi_hot_atom_featurizer(mode)
    bond_featurizer = RIGRBondFeaturizer() if mode == "RIGR" else MultiHotBondFeaturizer()
    return ATLASMolGraphFeaturizer(
        atom_featurizer=atom_featurizer,
        bond_featurizer=bond_featurizer,
        use_position=mp.d_pos > 0,
        use_ring=mp.d_ring > 0,
        use_3d=getattr(mp, "use_3d", False),
        motif_smarts=tuple(getattr(mp, "motif_smarts", ())),
        extra_atom_fdim=extra_atom_fdim,
        extra_bond_fdim=extra_bond_fdim,
    )
