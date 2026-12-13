"""Self-play episodes and the test-time agent, over any game adapter.

An adapter wraps one game (``duel.DuelAdapter``, ``leduc.LeducAdapter``) and answers: who
moves, their information key, the public key, the root worlds + prior for a search, the legal
actions as encoded ids, and how to apply one. Everything rules-related stays behind it.

The episode is rebel's ``RlRunner::step`` played on a real deal: solve at the root; draw the
stopping iteration t*; act with σ^{t*} for the true information set; with ``sample_leaf`` keep
acting from the same solve while the true information set is still in its tree; exploration
picks one seat per solve that plays uniformly with ``random_action_prob``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .search import Searcher, Solve


@dataclass
class EpisodeStats:
    solves: int = 0
    decisions: int = 0
    explored: int = 0
    entropy: List[float] = field(default_factory=list)
    mixed: List[float] = field(default_factory=list)
    solve_secs: List[float] = field(default_factory=list)
    worlds: List[int] = field(default_factory=list)

    def reset(self) -> None:
        """Zero in place: a running episode holds a reference to this object."""
        self.solves = self.decisions = self.explored = 0
        self.entropy.clear()
        self.mixed.clear()
        self.solve_secs.clear()
        self.worlds.clear()


def walk(adapter, g, solve: Solve, rng, *, explore_seat: int = -1, sample_leaf: bool = True) -> tuple[int, Optional[int]]:
    """Act from ``solve`` for as long as the true information set is in its tree.

    Returns ``(decisions made, public node reached or None)``.
    """
    tree = solve.tree
    node: Optional[int] = 0
    made = 0
    while node is not None and not adapter.is_over(g):
        p = adapter.to_move(g)
        iset = tree.find_iset(node, adapter.info_key(g, p))
        if iset is None:
            break
        acts = tree.iset_actions(iset)
        if p == explore_seat:
            a = int(acts[rng.integers(len(acts))])
        else:
            probs = solve.policy(iset)
            a = int(acts[rng.choice(len(acts), p=probs)])
        adapter.apply_encoded(g, a)
        made += 1
        node = tree.child_node(node, adapter.public_key(g))
        if not sample_leaf:
            break
    return made, node


def play_episode(
    adapter,
    searcher: Searcher,
    g,
    rng: np.random.Generator,
    env,
    *,
    explore: bool,
    test_time: bool = False,
    on_solve: Optional[Callable[[Solve], None]] = None,
    stats: Optional[EpisodeStats] = None,
) -> EpisodeStats:
    stats = stats or EpisodeStats()
    while not adapter.is_over(g):
        worlds, prior = adapter.root(g, rng, env.particles)
        solve = searcher.solve(worlds, prior, rng, test_time=test_time, want_sample=on_solve is not None)
        stats.solves += 1
        stats.solve_secs.append(solve.timings["total"])
        stats.worlds.append(solve.timings["worlds"])
        stats.entropy.append(solve.root_policy_entropy())
        stats.mixed.append(solve.mixed_fraction())
        if on_solve is not None:
            on_solve(solve)
        explore_seat = -1
        if explore and rng.random() < env.random_action_prob:
            explore_seat = int(rng.integers(2))
            stats.explored += 1
        made, node = walk(adapter, g, solve, rng, explore_seat=explore_seat, sample_leaf=env.sample_leaf)
        if made == 0:
            raise RuntimeError("the true information set is not in its own search tree")
        stats.decisions += made
        if node is not None:
            adapter.after_walk(g, solve, node)
    return stats


class RebelAgent:
    """ReBeL at test time: search at each of its own decisions, act with σ^{t*} (t* drawn
    ∝ t, matching linear averaging), reuse a solve while the game stays inside its tree."""

    def __init__(self, adapter, searcher: Searcher, env, seed: int):
        self.adapter = adapter
        self.searcher = searcher
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.solve: Optional[Solve] = None
        self.solves = 0
        self.solve_secs = 0.0

    def _cached_node(self, g) -> Optional[int]:
        if self.solve is None or not self.env.sample_leaf:
            return None
        t = self.solve.tree
        key = np.uint64(self.adapter.public_key(g))
        me = self.adapter.to_move(g)
        info = self.adapter.info_key(g, me)
        for nd in np.nonzero(t.node_key == key)[0]:
            if t.find_iset(int(nd), info) is not None:
                return int(nd)
        return None

    def choose_encoded(self, g) -> int:
        node = self._cached_node(g)
        if node is None:
            worlds, prior = self.adapter.root(g, self.rng, self.env.particles)
            t0 = time.perf_counter()
            self.solve = self.searcher.solve(worlds, prior, self.rng, test_time=True, want_sample=False)
            self.solve_secs += time.perf_counter() - t0
            self.solves += 1
            node = 0
        t = self.solve.tree
        iset = t.find_iset(node, self.adapter.info_key(g, self.adapter.to_move(g)))
        if iset is None:
            raise RuntimeError("the true information set is not in its own search tree")
        acts = t.iset_actions(iset)
        probs = self.solve.policy(iset, self.env.test_policy)
        return int(acts[self.rng.choice(len(acts), p=probs)])
