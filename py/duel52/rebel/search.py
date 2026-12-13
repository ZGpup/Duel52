"""One ReBeL solve: build the subgame, embed its leaf rows once, run CFR with the value net.

The per-iteration leaf evaluation is where the PBS enters: at each public leaf the joint
weights ``q`` of its worlds define each player's belief over their information sets there; the
belief summary is the q-weighted mean of that player's row embeddings; every row is scored as
``finish(pre(e_row) + proj_self(s_self) + proj_opp(s_opp))``. ``pre(e_row)`` is computed once
per solve, so an iteration costs two small projections per public leaf and one ``finish``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from .cfr import CFR, CFRResult, sample_iteration
from .tree import SubgameTree, build_tree
from .worlds import Rows


@dataclass
class Solve:
    tree: SubgameTree
    result: CFRResult
    root_rows: list  # per player: Rows (CSR) of the root information sets
    timings: dict = field(default_factory=dict)

    def policy(self, iset: int, which: str = "sampled") -> np.ndarray:
        t = self.tree
        o, k = t.iset_off[iset], t.iset_n[iset]
        src = self.result.sampled if which == "sampled" else self.result.average
        p = np.clip(src[o : o + k], 0.0, None)
        s = p.sum()
        return p / s if s > 0 else np.full(k, 1.0 / k)

    def root_policy_entropy(self) -> float:
        """Mean entropy (nats) of the sampled policy over root information sets of the mover."""
        t = self.tree
        roots = np.nonzero(t.iset_node == 0)[0]
        if len(roots) == 0:
            return 0.0
        ent = []
        for i in roots:
            p = self.policy(int(i))
            p = p[p > 0]
            ent.append(float(-(p * np.log(p)).sum()))
        return float(np.mean(ent))

    def mixed_fraction(self, threshold: float = 0.95) -> float:
        """Share of root information sets whose sampled policy puts < threshold on one action."""
        t = self.tree
        roots = np.nonzero(t.iset_node == 0)[0]
        if len(roots) == 0:
            return 0.0
        return float(np.mean([self.policy(int(i)).max() < threshold for i in roots]))

    def sample(self) -> dict:
        """The training example: both players' root rows, belief weights and targets."""
        out = {}
        for p in (0, 1):
            r: Rows = self.root_rows[p]
            out[f"indptr{p}"] = r.indptr.astype(np.int32)
            out[f"index{p}"] = r.index.astype(np.uint16)
            out[f"value{p}"] = r.value.astype(np.float32)
            out[f"weight{p}"] = self.result.root_weights[p].astype(np.float32)
            out[f"target{p}"] = self.result.root_values[p].astype(np.float32)
        out["dim"] = np.int32(self.root_rows[0].dim)
        return out


def _to_dense(rows: Rows, device: torch.device) -> torch.Tensor:
    n = len(rows)
    out = torch.zeros((n, rows.dim), dtype=torch.float32)
    if n:
        counts = np.diff(rows.indptr)
        r = torch.from_numpy(np.repeat(np.arange(n), counts))
        c = torch.from_numpy(rows.index.astype(np.int64))
        out[r, c] = torch.from_numpy(rows.value)
    return out.to(device)


class Searcher:
    """Runs solves with one value net (eager or TorchScript), on CPU by default."""

    def __init__(self, model, params, device: str = "cpu", embed_chunk: int = 4096):
        self.model = model
        self.params = params
        self.device = torch.device(device)
        self.embed_chunk = embed_chunk

    @torch.no_grad()
    def _embed(self, rows: Rows) -> torch.Tensor:
        if len(rows) == 0:
            return torch.zeros((0, 1))
        outs = []
        for lo in range(0, len(rows), self.embed_chunk):
            part = rows.take(np.arange(lo, min(lo + self.embed_chunk, len(rows))))
            outs.append(self.model.embed(_to_dense(part, self.device)))
        return torch.cat(outs)

    @torch.no_grad()
    def solve(
        self,
        root,
        prior: np.ndarray,
        rng: np.random.Generator,
        *,
        test_time: bool = False,
        want_sample: bool = True,
    ) -> Solve:
        P = self.params
        times = {}
        t0 = time.perf_counter()
        tree = build_tree(root, prior, P.max_depth)
        t1 = time.perf_counter()
        times["build"] = t1 - t0

        # ---- leaf rows: embed once, pre-activate once -------------------------------------
        leaf_pre, leaf_emb, row_node_local, n_leaf_nodes = [], [], [], 0
        leaf_nodes = np.unique(tree.node[tree.leaf]) if tree.leaf.any() else np.zeros(0, np.int64)
        n_leaf_nodes = len(leaf_nodes)
        for p in (0, 1):
            reps = tree.leaf_rep[p]
            rows = tree.encode_worlds(reps, np.full(len(reps), p))
            e = self._embed(rows) if len(reps) else torch.zeros((0, 1))
            leaf_emb.append(e)
            leaf_pre.append(self.model.pre(e) if len(reps) else e)
            row_node_local.append(
                torch.from_numpy(np.searchsorted(leaf_nodes, tree.leaf_row_node[p]))
            )
        t2 = time.perf_counter()
        times["embed"] = t2 - t1

        leaf_idx = np.nonzero(tree.leaf)[0]
        rows_of = [torch.from_numpy(tree.leaf_row[p, leaf_idx]) for p in (0, 1)]
        prior_leaf = tree.prior[leaf_idx]

        def summaries(q: np.ndarray) -> list:
            out = []
            for p in (0, 1):
                e = leaf_emb[p]
                Q = torch.from_numpy(
                    np.bincount(rows_of[p].numpy(), weights=q, minlength=len(e))
                ).to(e.dtype)
                num = torch.zeros((n_leaf_nodes, e.shape[1]), dtype=e.dtype)
                num.index_add_(0, row_node_local[p], Q.unsqueeze(1) * e)
                den = torch.zeros(n_leaf_nodes, dtype=e.dtype)
                den.index_add_(0, row_node_local[p], Q)
                out.append((num, den))
            return out

        # Fallback beliefs where a leaf is unreachable under the current strategy: the prior.
        fallback = summaries(prior_leaf) if len(leaf_idx) else None

        def leaf_values(q: np.ndarray):
            sums = summaries(q)
            s = []
            for p in (0, 1):
                num, den = sums[p]
                fnum, fden = fallback[p]
                use = (den > 1e-12).unsqueeze(1)
                num = torch.where(use, num, fnum)
                den = torch.where(use.squeeze(1), den, fden)
                s.append(num / den.clamp_min(1e-30).unsqueeze(1))
            out = []
            for p in (0, 1):
                if len(leaf_pre[p]) == 0:
                    out.append(np.zeros(len(leaf_idx)))
                    continue
                ps = self.model.proj_self(s[p])
                po = self.model.proj_opp(s[1 - p])
                z = leaf_pre[p] + ps[row_node_local[p]] + po[row_node_local[p]]
                v_row = self.model.finish(z)
                out.append(v_row[rows_of[p]].double().numpy())
            return out[0], out[1]

        cfr = CFR(tree, P)
        t_star = sample_iteration(P.num_iters, rng, linear=test_time and P.linear_update)
        result = cfr.run(leaf_values, P.num_iters, sample_iter=t_star)
        t3 = time.perf_counter()
        times["cfr"] = t3 - t2

        root_rows = []
        if want_sample:
            for p in (0, 1):
                reps = tree.root_rep[p]
                root_rows.append(tree.encode_worlds(reps, np.full(len(reps), p)))
        times["total"] = time.perf_counter() - t0
        times["worlds"] = tree.n
        times["leaf_rows"] = int(len(tree.leaf_rep[0]) + len(tree.leaf_rep[1]))
        return Solve(tree=tree, result=result, root_rows=root_rows, timings=times)
