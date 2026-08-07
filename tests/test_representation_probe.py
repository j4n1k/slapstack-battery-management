"""Focused tests for the supervised representation probe.

The three simulator-backed tests run on wepastacks_bm pt=3 with
``interrupt_charging_mode=True`` (the probe's label regime) with injection at
decision 0 (full-episode exactness regression) and at decision 507 (a legal
charge target); the truncated branches are the same mechanism the label
generator uses.  The encoder and sampling tests are pure and fast.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.rl.representation_probe.label_branches import (
    _branch_task, _stratified_sample,
)
from experiments.rl.representation_probe.models import (
    DeepSetsEncoder, FlattenedEncoder,
)


def test_full_episode_nominal_branch_reproduces_final_flow():
    # From-scratch replay with the nominal action is the nominal episode
    # (interrupt mode on: nominal flow 22201285.8).
    step_idx, action, down_time, n_total, flow = _branch_task((3, 0, 0, True))
    assert step_idx == 0 and action == 0
    assert n_total > 30000  # full WEPA episode
    assert abs(flow - 22201285.79999926) < 1e-6


def test_branch_replay_deterministic():
    a = _branch_task((3, 0, 0, True))
    b = _branch_task((3, 0, 0, True))
    assert a[4] == b[4]           # final flow identical
    assert a[3] == b[3]           # decision count identical
    c = _branch_task((3, 507, 5, False))
    d = _branch_task((3, 507, 5, False))
    assert c[2] == d[2]           # downtime identical
    assert c[3] == d[3]           # stop decision identical


def test_work_branch_downtime_zero():
    # Work action at decision 0: focal AMR stays in service -> downtime 0,
    # and the truncated replay stops after the injected step.
    step_idx, action, down_time, n_total, _ = _branch_task((3, 0, 0, False))
    assert step_idx == 0 and action == 0
    assert down_time == 0.0
    assert n_total == 1


def test_charge_branch_downtime_positive():
    # Decision 507 has battery 79.2 and only work + charge-to-80 legal.
    # Charging takes the AMR out of service, so downtime > 0 and the replay
    # continues past the injected decision.
    step_idx, action, down_time, n_total, _ = _branch_task((3, 507, 5, False))
    assert action == 5
    assert down_time > 0.0
    assert n_total > step_idx + 1


def test_deepsets_encoder_permutation_invariant():
    torch.manual_seed(0)
    enc = DeepSetsEncoder()
    agv = torch.randn(2, 40, 9)
    cs = torch.randn(2, 3, 5)
    c = torch.randn(2, 16)
    out = enc(c, agv, cs)
    perm_agv = torch.randperm(40)
    perm_cs = torch.randperm(3)
    out_perm = enc(c, agv[:, perm_agv], cs[:, perm_cs])
    torch.testing.assert_close(out, out_perm, atol=1e-5, rtol=1e-5)


def test_flattened_encoder_permutation_sensitive():
    torch.manual_seed(0)
    enc = FlattenedEncoder()
    agv = torch.randn(1, 40, 9)
    cs = torch.randn(1, 3, 5)
    c = torch.randn(1, 16)
    out = enc(c, agv, cs)
    perm_agv = torch.randperm(40)
    out_perm = enc(c, agv[:, perm_agv], cs)
    assert not torch.allclose(out, out_perm, atol=1e-3)


def test_stratified_sample_respects_strata_and_counts():
    rng = np.random.default_rng(0)
    counts = {"lc1": 5, "lc23": 25, "lc45": 40, "lc6": 30}
    bands = ([1] * counts["lc1"]
             + rng.choice([2, 3], size=counts["lc23"]).tolist()
             + rng.choice([4, 5], size=counts["lc45"]).tolist()
             + [6] * counts["lc6"])
    mask = np.zeros((len(bands), 6), dtype=bool)
    for i, k in enumerate(bands):
        mask[i, rng.choice(6, k, replace=False)] = True
    sel = _stratified_sample(mask, counts)
    assert len(sel) == 100
    assert len(set(sel)) == 100
    sel_lc = np.asarray(bands)[np.asarray(sel)]
    for lo, hi, key in [(1, 1, "lc1"), (2, 3, "lc23"),
                        (4, 5, "lc45"), (6, 6, "lc6")]:
        assert ((sel_lc >= lo) & (sel_lc <= hi)).sum() == counts[key]


def test_charging_check_mask_semantics():
    # Action mask = (thresholds == 0) | (thresholds > battery); WEPA
    # thresholds [0, 40, 50, 60, 70, 80].  Action 0 (work) is always legal;
    # a charge target is legal iff it exceeds the current battery level.
    thresholds = np.array([0, 40, 50, 60, 70, 80])
    work = thresholds == 0
    assert list((work | (thresholds > 100)).astype(int)) == [1, 0, 0, 0, 0, 0]
    assert list((work | (thresholds > 30)).astype(int)) == [1, 1, 1, 1, 1, 1]
    assert list((work | (thresholds > 10)).astype(int)) == [1, 1, 1, 1, 1, 1]
    assert list((work | (thresholds > 80)).astype(int)) == [1, 0, 0, 0, 0, 0]
    assert list((work | (thresholds > 70)).astype(int)) == [1, 0, 0, 0, 0, 1]
