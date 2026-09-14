
import torch
from torch import Tensor, nn

from chemprop.conf import DEFAULT_BOND_FDIM, DEFAULT_HIDDEN_DIM
from chemprop.data import BatchMolGraph
from chemprop.nn.message_passing.base import _MessagePassingBase
from chemprop.nn.transforms import GraphTransform, ScaleTransform
from chemprop.nn.utils import Activation

GRU_GATE_INIT = 0.5


class ATLASMessagePassing(_MessagePassingBase):
    def __init__(
        self,
        d_v: int,
        d_e: int = DEFAULT_BOND_FDIM,
        d_h: int = DEFAULT_HIDDEN_DIM,
        bias: bool = False,
        depth: int = 3,
        dropout: float = 0.0,
        activation: str | Activation = Activation.RELU,
        undirected: bool = False,
        d_vd: int | None = None,
        V_d_transform: ScaleTransform | None = None,
        graph_transform: GraphTransform | None = None,
        d_pos: int = 0,
        d_ring: int = 0,
        d_motif: int = 0,
        lambda_p: float = 1.0,
        lambda_r: float = 1.0,
        attention: bool = True,
        d_attn: int = 150,
        gru: bool = True,
        gru_variant: str = "gate",
        motif_smarts: tuple = (),
        use_3d: bool = False,
    ):
        self.d_pos = int(d_pos)
        self.d_ring = int(d_ring)
        self.d_motif = int(d_motif)
        self.d_base = int(d_v) - self.d_pos - self.d_ring - self.d_motif
        if self.d_base <= 0:
            raise ValueError(f"blocks exceed d_v: {d_v=} {d_pos=} {d_ring=} {d_motif=}")
        self.d_xprime = self.d_base + self.d_pos + self.d_ring
        self.lambda_p = float(lambda_p)
        self.lambda_r = float(lambda_r)
        self.use_attention = bool(attention)
        self.use_gru = bool(gru)
        self.gru_variant = str(gru_variant)
        self.motif_smarts = tuple(motif_smarts)
        self.use_3d = bool(use_3d)

        super().__init__(
            self.d_xprime,
            d_e,
            d_h,
            bias,
            depth,
            dropout,
            activation,
            undirected,
            d_vd,
            V_d_transform,
            graph_transform,
        )

        self.save_hyperparameters(ignore=["V_d_transform", "graph_transform"])
        self.hparams["V_d_transform"] = V_d_transform
        self.hparams["graph_transform"] = graph_transform
        self.hparams["cls"] = self.__class__

        self.pos_norm = nn.BatchNorm1d(self.d_pos) if self.d_pos else None

        self.W_p = nn.Linear(self.d_pos, self.d_pos, bias=False) if self.d_pos else None
        self.W_r = nn.Linear(self.d_ring, self.d_ring, bias=False) if self.d_ring else None
        if self.W_p is not None:
            nn.init.eye_(self.W_p.weight)
        if self.W_r is not None:
            nn.init.eye_(self.W_r.weight)

        if self.use_attention:
            self.f_alpha = nn.Sequential(
                nn.Linear(2 * d_h, d_attn), nn.ReLU(), nn.Linear(d_attn, 1)
            )
            nn.init.normal_(self.f_alpha[-1].weight, std=1e-2)
            nn.init.zeros_(self.f_alpha[-1].bias)

        if self.use_gru:
            self.gru = nn.GRUCell(d_h, d_h)
            if self.gru_variant == "gate":
                self.gru_gate = nn.Parameter(torch.full((1,), GRU_GATE_INIT))
            elif self.gru_variant == "gate_channel":
                self.gru_gate = nn.Parameter(torch.full((d_h,), GRU_GATE_INIT))
            elif self.gru_variant == "layernorm":
                self.gru_norm = nn.LayerNorm(d_h)
            elif self.gru_variant == "highway":
                self.gru_gate_fn = nn.Linear(2 * d_h, d_h)
                nn.init.zeros_(self.gru_gate_fn.weight)
                nn.init.constant_(self.gru_gate_fn.bias, -1.0)

    def setup(self, d_v, d_e, d_h=DEFAULT_HIDDEN_DIM, d_vd=None, bias=False):
        W_i = nn.Linear(d_v + self.d_motif + d_e, d_h, bias)
        W_h = nn.Linear(d_h, d_h, bias)
        W_o = nn.Linear(d_v + self.d_motif + d_h, d_h)
        W_d = nn.Linear(d_h + d_vd, d_h + d_vd) if d_vd else None
        return W_i, W_h, W_o, W_d

    def _project_vertices(self, V: Tensor) -> tuple[Tensor, Tensor | None]:
        i = self.d_base
        parts = [V[:, :i]]

        if self.d_pos:
            parts.append(self.lambda_p * self.W_p(self.pos_norm(V[:, i : i + self.d_pos])))
            i += self.d_pos
        if self.d_ring:
            parts.append(self.lambda_r * self.W_r(V[:, i : i + self.d_ring]))
            i += self.d_ring

        S = V[:, i : i + self.d_motif] if self.d_motif else None
        return torch.cat(parts, dim=1), S

    def initialize(self, bmg: BatchMolGraph, V_prime: Tensor, S: Tensor | None = None) -> Tensor:
        X = V_prime if S is None else torch.cat([V_prime, S], dim=1)
        return self.W_i(torch.cat([X[bmg.edge_index[0]], bmg.E], dim=1))

    def message(self, H: Tensor, bmg: BatchMolGraph) -> Tensor:
        if self.use_attention:
            alpha = 2.0 * torch.sigmoid(self.f_alpha(torch.cat([H, H[bmg.rev_edge_index]], dim=1)))
            H = alpha * H

        index_torch = bmg.edge_index[1].unsqueeze(1).repeat(1, H.shape[1])
        M_all = torch.zeros(len(bmg.V), H.shape[1], dtype=H.dtype, device=H.device).scatter_reduce_(
            0, index_torch, H, reduce="sum", include_self=False
        )[bmg.edge_index[0]]

        return M_all - H[bmg.rev_edge_index]

    def update(self, M_t: Tensor, H_0: Tensor, H_t: Tensor | None = None) -> Tensor:
        H_lin = self.tau(H_0 + self.W_h(M_t))
        if not self.use_gru:
            return self.dropout(H_lin)

        H_prev = H_t if H_t is not None else H_0
        v = self.gru_variant

        if v == "replace":
            return self.dropout(self.gru(M_t, H_prev))
        if v == "skip_input":
            return self.dropout(self.gru(M_t + H_0, H_prev))
        if v == "reset":
            return self.dropout(self.gru(M_t, H_0))
        if v == "residual":
            return self.dropout(H_lin + self.gru(M_t, H_prev))
        if v == "layernorm":
            return self.dropout(self.gru_norm(self.gru(M_t + H_0, H_prev)) + H_0)
        if v == "highway":
            H_gru = self.gru(M_t + H_0, H_prev)
            g = torch.sigmoid(self.gru_gate_fn(torch.cat([H_lin, H_gru], dim=1)))
            return self.dropout((1 - g) * H_lin + g * H_gru)
        H_gru = self.gru(M_t + H_0, H_prev)
        return self.dropout(H_lin + self.gru_gate * (H_gru - H_lin))

    def finalize(self, M: Tensor, V_prime: Tensor, S: Tensor | None, V_d: Tensor | None) -> Tensor:
        parts = [V_prime, M] if S is None else [V_prime, S, M]
        H = self.dropout(self.tau(self.W_o(torch.cat(parts, dim=1))))

        if V_d is not None and self.W_d is not None:
            V_d = self.V_d_transform(V_d)
            H = self.dropout(self.W_d(torch.cat((H, V_d), dim=1)))

        return H

    def forward(self, bmg: BatchMolGraph, V_d: Tensor | None = None) -> Tensor:
        bmg = self.graph_transform(bmg)
        V_prime, S = self._project_vertices(bmg.V)

        H_0 = self.initialize(bmg, V_prime, S)
        H = self.tau(H_0)

        for _ in range(1, self.depth):
            if self.undirected:
                H = (H + H[bmg.rev_edge_index]) / 2
            M = self.message(H, bmg)
            H = self.update(M, H_0, H)

        index_torch = bmg.edge_index[1].unsqueeze(1).repeat(1, H.shape[1])
        M = torch.zeros(len(bmg.V), H.shape[1], dtype=H.dtype, device=H.device).scatter_reduce_(
            0, index_torch, H, reduce="sum", include_self=False
        )
        return self.finalize(M, V_prime, S, V_d)


EnhancedMessagePassing = ATLASMessagePassing
