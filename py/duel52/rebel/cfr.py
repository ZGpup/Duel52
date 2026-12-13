"""CFR over a :class:`~.tree.SubgameTree`, vectorized over worlds.

One iteration: regret matching gives a strategy σ per information set; reaches flow down the
tree per player; leaf values come from ``leaf_values(q)`` — the value net, given the joint
weight ``q = prior · reach₀ · reach₁`` of every leaf world, which is what defines the PBS at
each leaf (ReBeL queries the net with the *current* iteration's beliefs); values flow back up;
instantaneous regrets are the counterfactual-reach-weighted action advantages.

Variants, named as in rebel's ``SubgameSolvingParams``: plain CFR, linear CFR
(``linear_update``: iteration t weighted by t in regrets, average strategy and root values)
and DCFR (``dcfr`` with α, β, γ). Updates are simultaneous.

Outputs:

* the **average** strategy (what exploitability is measured on),
* the strategy of a **sampled iteration** t* (rebel's ``act_iteration``): self-play and
  test-time play act with it, which is what makes ReBeL's search sound,
* **root values** per root information set of each player, a (linearly weighted) running mean
  over iterations — the training targets — in [-1, 1], conditional on the information set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .tree import SubgameTree

LeafFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass
class CFRResult:
    average: np.ndarray  # [n_ia]
    sampled: np.ndarray  # [n_ia], σ at iteration t*
    sampled_iter: int
    root_values: list  # per player: [root rows] conditional values
    root_weights: list  # per player: [root rows] prior mass
    iters: int


def _regret_match(R: np.ndarray, ia_iset: np.ndarray, iset_n: np.ndarray) -> np.ndarray:
    pos = np.maximum(R, 0.0)
    denom = np.bincount(ia_iset, weights=pos, minlength=len(iset_n))
    d = denom[ia_iset]
    uniform = 1.0 / iset_n[ia_iset]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, pos / np.where(d > 0, d, 1.0), uniform)


def _normalize(S: np.ndarray, ia_iset: np.ndarray, iset_n: np.ndarray) -> np.ndarray:
    denom = np.bincount(ia_iset, weights=S, minlength=len(iset_n))[ia_iset]
    uniform = 1.0 / iset_n[ia_iset]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, S / np.where(denom > 0, denom, 1.0), uniform)


class CFR:
    def __init__(self, tree: SubgameTree, params):
        self.t = tree
        self.params = params
        t = tree
        self.levels = []
        for lvl in range(1, len(t.level_start)):
            lo = t.level_start[lvl]
            hi = t.level_start[lvl + 1] if lvl + 1 < len(t.level_start) else t.n
            c = np.arange(lo, hi, dtype=np.int64)
            p = t.parent[c]
            self.levels.append((c, p, t.ia_of[c], t.to_move[p].astype(np.int64)))
        # Backward-pass bookkeeping, per level: parents are contiguous in the level above.
        self.back = []
        for c, p, ia, mover in self.levels:
            lo = int(p.min())
            span = int(p.max()) - lo + 1
            self.back.append((lo, span, np.unique(p)))
        self.leaf_idx = np.nonzero(t.leaf)[0]
        self.term_idx = np.nonzero(t.terminal)[0]
        n0 = t.level_start[1] if len(t.level_start) > 1 else t.n
        self.n0 = n0

    def reaches(self, sigma: np.ndarray) -> np.ndarray:
        t = self.t
        reach = np.ones((2, t.n), dtype=np.float64)
        for c, p, ia, mover in self.levels:
            s = sigma[ia]
            r0 = reach[0, p]
            r1 = reach[1, p]
            reach[0, c] = np.where(mover == 0, r0 * s, r0)
            reach[1, c] = np.where(mover == 1, r1 * s, r1)
        return reach

    def run(
        self,
        leaf_values: LeafFn,
        num_iters: int,
        sample_iter: Optional[int] = None,
        on_iter: Optional[Callable[[int, np.ndarray], None]] = None,
    ) -> CFRResult:
        t, P = self.t, self.params
        n_ia = t.n_ia
        R = np.zeros(n_ia)
        S = np.zeros(n_ia)
        sampled = None
        n0 = self.n0
        root_sum = [np.zeros(len(t.root_rep[p])) for p in (0, 1)]
        weight_sum = 0.0
        root_w = [
            np.bincount(t.root_row[p, :n0], weights=t.prior[:n0], minlength=len(t.root_rep[p]))
            for p in (0, 1)
        ]
        v = np.zeros((2, t.n))
        v[0, self.term_idx] = t.u0[self.term_idx]
        v[1, self.term_idx] = -t.u0[self.term_idx]
        if sample_iter is None:
            sample_iter = num_iters
        for it in range(1, num_iters + 1):
            sigma = _regret_match(R, t.ia_iset, t.iset_n) if n_ia else R
            if it == sample_iter:
                sampled = sigma.copy()
            reach = self.reaches(sigma)
            if len(self.leaf_idx):
                q = t.prior[self.leaf_idx] * reach[0, self.leaf_idx] * reach[1, self.leaf_idx]
                lv0, lv1 = leaf_values(q)
                v[0, self.leaf_idx] = lv0
                v[1, self.leaf_idx] = lv1
            # Backward: internal worlds take the σ-weighted mean of their children.
            for (c, p, ia, mover), (lo, span, parents) in zip(
                reversed(self.levels), reversed(self.back)
            ):
                s = sigma[ia]
                acc0 = np.bincount(p - lo, weights=s * v[0, c], minlength=span)
                acc1 = np.bincount(p - lo, weights=s * v[1, c], minlength=span)
                v[0, parents] = acc0[parents - lo]
                v[1, parents] = acc1[parents - lo]
            # Regrets.
            inst = np.zeros(n_ia)
            for c, p, ia, mover in self.levels:
                vm_c = np.where(mover == 0, v[0, c], v[1, c])
                vm_p = np.where(mover == 0, v[0, p], v[1, p])
                cf = t.prior[p] * np.where(mover == 0, reach[1, p], reach[0, p])
                inst += np.bincount(ia, weights=cf * (vm_c - vm_p), minlength=n_ia)
            own = reach[t.iset_player, t.iset_rep][t.ia_iset] if n_ia else inst
            if P.dcfr:
                R += inst
                a = it**P.dcfr_alpha / (it**P.dcfr_alpha + 1.0)
                b = it**P.dcfr_beta / (it**P.dcfr_beta + 1.0)
                R = np.where(R > 0, R * a, R * b)
                S = S * (it / (it + 1.0)) ** P.dcfr_gamma + own * sigma
                w_it = 1.0
            elif P.linear_update:
                R += it * inst
                S += it * own * sigma
                w_it = float(it)
            else:
                R += inst
                S += own * sigma
                w_it = 1.0
            # Root values under this iteration's strategy, conditional per root infoset.
            for p_ in (0, 1):
                num = np.bincount(
                    t.root_row[p_, :n0],
                    weights=t.prior[:n0] * v[p_, :n0],
                    minlength=len(t.root_rep[p_]),
                )
                with np.errstate(invalid="ignore", divide="ignore"):
                    root_sum[p_] += w_it * np.where(root_w[p_] > 0, num / np.where(root_w[p_] > 0, root_w[p_], 1), 0.0)
            weight_sum += w_it
            if on_iter is not None:
                on_iter(it, sigma)
        average = _normalize(S, t.ia_iset, t.iset_n) if n_ia else S
        if sampled is None:
            sampled = average.copy()
        return CFRResult(
            average=average,
            sampled=sampled,
            sampled_iter=sample_iter,
            root_values=[root_sum[p] / max(weight_sum, 1e-12) for p in (0, 1)],
            root_weights=root_w,
            iters=num_iters,
        )


def sample_iteration(num_iters: int, rng: np.random.Generator, linear: bool) -> int:
    """rebel's random stopping iteration: uniform for self-play; linear-weighted (∝ t) for
    test-time play, which matches the linearly-weighted average."""
    if linear:
        w = np.arange(1, num_iters + 1, dtype=np.float64)
        return int(rng.choice(np.arange(1, num_iters + 1), p=w / w.sum()))
    return int(rng.integers(1, num_iters + 1))
