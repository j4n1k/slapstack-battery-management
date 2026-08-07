"""Probe models: context block + one of three encoders, shared MLP head.

The context block is the verbatim 16-feature RL list from
``experiments/rl/config/config.yaml``.  Entity features are the per-AGV
(40 x 9) and per-CS (3 x 5) tensors recorded by ``record_decisions.py``.
Only the input encoder differs between the three ablations; the MLP head
structure is shared.
"""
import torch
import torch.nn as nn

N_ACTIONS = 6
HIDDEN = 128


class _Head(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, N_ACTIONS),
        )

    def forward(self, z):
        return self.mlp(z)


class HandcraftedEncoder(nn.Module):
    """Context block only; no entity features."""

    out_dim = HIDDEN

    def __init__(self, context_dim=16):
        super().__init__()
        self.ctx = nn.Sequential(nn.Linear(context_dim, HIDDEN), nn.ReLU())

    def forward(self, c, agv_feats, cs_feats):
        return self.ctx(c)


class FlattenedEncoder(nn.Module):
    """Context block + entity features flattened in fixed AGV/CS order."""

    out_dim = 2 * HIDDEN

    def __init__(self, context_dim=16, n_agvs=40, d_agv=9, n_cs=3, d_cs=5):
        super().__init__()
        self.ctx = nn.Sequential(nn.Linear(context_dim, HIDDEN), nn.ReLU())
        flat_dim = n_agvs * d_agv + n_cs * d_cs
        self.flat = nn.Sequential(nn.Linear(flat_dim, HIDDEN), nn.ReLU())

    def forward(self, c, agv_feats, cs_feats):
        z_ctx = self.ctx(c)
        z_flat = self.flat(torch.cat([agv_feats.reshape(agv_feats.shape[0], -1),
                                      cs_feats.reshape(cs_feats.shape[0], -1)],
                                     dim=1))
        return torch.cat([z_ctx, z_flat], dim=1)


class DeepSetsEncoder(nn.Module):
    """Context block + per-entity shared MLP, sum-pooled over each set.

    Permutation-invariant over AGVs and over CSs by construction.
    """

    out_dim = 3 * HIDDEN

    def __init__(self, context_dim=16, d_agv=9, d_cs=5):
        super().__init__()
        self.ctx = nn.Sequential(nn.Linear(context_dim, HIDDEN), nn.ReLU())
        self.agv_phi = nn.Sequential(nn.Linear(d_agv, HIDDEN), nn.ReLU())
        self.agv_pool = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.ReLU())
        self.cs_phi = nn.Sequential(nn.Linear(d_cs, HIDDEN), nn.ReLU())
        self.cs_pool = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.ReLU())

    def forward(self, c, agv_feats, cs_feats):
        z_ctx = self.ctx(c)
        z_agv = self.agv_pool(self.agv_phi(agv_feats).sum(dim=1))
        z_cs = self.cs_pool(self.cs_phi(cs_feats).sum(dim=1))
        return torch.cat([z_ctx, z_agv, z_cs], dim=1)


class ProbeModel(nn.Module):
    """Encoder + shared MLP regression head over the 6 action indices."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = _Head(encoder.out_dim)

    def forward(self, c, agv_feats, cs_feats):
        return self.head(self.encoder(c, agv_feats, cs_feats))


def build_model(name):
    if name == "handcrafted":
        return ProbeModel(HandcraftedEncoder())
    if name == "flattened":
        return ProbeModel(FlattenedEncoder())
    if name == "deepsets":
        return ProbeModel(DeepSetsEncoder())
    raise ValueError(f"unknown model {name!r}")
