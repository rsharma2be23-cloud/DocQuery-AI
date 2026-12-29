"""Offline invariants for the optional Phase 4X research environment."""

import numpy as np
import pytest

from evaluation.phase4x.select import eligible, frontier


def test_gate_requires_both_and_pareto_keeps_tradeoffs():
    assert not eligible(
        {"ndcg@10": 0.8, "recall@10": 0.59}, {"ndcg@10": 0.7, "recall@10": 0.6}
    )
    assert frontier({"quick": [1, 4], "slow": [2, 3], "weak": [1, 3]}) == [
        "quick",
        "slow",
    ]


def test_selection_preserves_branch_leaders_and_top_five():
    pytest.importorskip("lightgbm")
    from evaluation.phase4x.cascade import choose

    x = np.zeros((20, 20))
    x[:, 4] = np.arange(20)[::-1]
    x[19, 2] = 1
    x[18, 3] = 1
    chosen = choose(x, {k: np.ones(20) for k in ("point", "listwise", "margin")})
    assert list(range(5)) == chosen[:5]
    assert 19 in chosen and 18 in chosen and len(chosen) == len(set(chosen))


def test_fusion_preserves_unique_low_rank_evidence():
    pytest.importorskip("sklearn")
    from evaluation.phase4x.branches import fuse

    assert fuse([[1, 2, 3], [2, 4]]) == [2, 1, 4, 3]


def test_paired_bootstrap_checks_query_alignment():
    from evaluation.phase4x.frontiers import paired

    with pytest.raises(AssertionError):
        paired([dict(id="one")], [dict(id="two")])


def test_no_frozen_split_argument():
    from inspect import signature
    from evaluation.phase4x.data import finance

    assert not signature(finance).parameters
