"""Leduc poker: the validation game for the ReBeL machinery.

Small enough to enumerate (6 cards, 120 deals, a few hundred public states) so exploitability
is **exact**, yet it has what the Duel 52 search needs exercised: a hidden-from-everyone card
(the board) revealed mid-game, which splits public nodes the way a Duel 52 kill or base flip
does, and private cards whose beliefs a policy shapes.

A test fixture for the solver, the value net and the training loop — not a second Duel 52
engine. Rules (Southey et al. 2005): ante 1; two betting rounds, raise 2 then 4, at most two
raises a round; P0 opens each round; a pair with the board wins, else the higher card. Fold is
offered only facing a bet. Utilities are normalised by 13 (the largest pot share) into [-1, 1].
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

FOLD, CALL, RAISE = 0, 1, 2
RAISE_SIZE = (2, 4)
MAX_RAISES = 2
SCALE = 13.0
CARDS = 6
DEALS = [d for d in itertools.permutations(range(CARDS), 3)]  # (c0, c1, board)

U64 = (1 << 64) - 1


def rank(card: int) -> int:
    return card // 2


class LeducState:
    __slots__ = ("cards", "hist", "to_move", "rnd", "raises", "contrib", "terminal", "folded")

    def __init__(self, cards, hist=((), ()), to_move=0, rnd=0, raises=0, contrib=(1, 1), terminal=False, folded=-1):
        self.cards = cards
        self.hist = hist
        self.to_move = to_move
        self.rnd = rnd
        self.raises = raises
        self.contrib = contrib
        self.terminal = terminal
        self.folded = folded

    # ------------------------------------------------------------------ the rules --
    def facing_bet(self) -> bool:
        return self.contrib[self.to_move] < self.contrib[1 - self.to_move]

    def legal(self) -> List[int]:
        if self.terminal:
            return []
        acts = [FOLD] if self.facing_bet() else []
        acts.append(CALL)
        if self.raises < MAX_RAISES:
            acts.append(RAISE)
        return acts

    def apply(self, a: int) -> "LeducState":
        me, other = self.to_move, 1 - self.to_move
        hist = list(self.hist)
        hist[self.rnd] = hist[self.rnd] + (a,)
        hist = tuple(hist)
        contrib = list(self.contrib)
        if a == FOLD:
            return LeducState(self.cards, hist, me, self.rnd, self.raises, tuple(contrib), True, me)
        if a == RAISE:
            contrib[me] = contrib[other] + RAISE_SIZE[self.rnd]
            return LeducState(self.cards, hist, other, self.rnd, self.raises + 1, tuple(contrib))
        # call / check
        was_bet = contrib[me] < contrib[other]
        contrib[me] = contrib[other]
        round_over = was_bet or len(hist[self.rnd]) >= 2
        if not round_over:
            return LeducState(self.cards, hist, other, self.rnd, self.raises, tuple(contrib))
        if self.rnd == 0:
            return LeducState(self.cards, hist, 0, 1, 0, tuple(contrib))
        return LeducState(self.cards, hist, me, 1, self.raises, tuple(contrib), True, -1)

    def u0(self) -> float:
        if self.folded == 0:
            return -self.contrib[0] / SCALE
        if self.folded == 1:
            return self.contrib[1] / SCALE
        b = rank(self.cards[2])
        r0, r1 = rank(self.cards[0]), rank(self.cards[1])
        s0 = (r0 == b, r0)
        s1 = (r1 == b, r1)
        if s0 > s1:
            return self.contrib[1] / SCALE
        if s1 > s0:
            return -self.contrib[0] / SCALE
        return 0.0

    # ---------------------------------------------------------- the world protocol --
    def board_public(self) -> int:
        return rank(self.cards[2]) if self.rnd >= 1 else -1

    def public_key(self) -> int:
        return hash(("pub", self.hist, self.board_public(), self.terminal)) & U64

    def info_key(self, p: int) -> int:
        return hash(("info", p, self.hist, self.board_public(), self.terminal, rank(self.cards[p]))) & U64

    def encode(self, p: int) -> np.ndarray:
        x = np.zeros(OBS_DIM, dtype=np.float32)
        x[rank(self.cards[p])] = 1
        b = self.board_public()
        if b >= 0:
            x[3 + b] = 1
        x[6 + self.rnd] = 1
        x[8 + p] = 1
        x[10] = float(self.to_move == p)
        for r in range(2):
            for i, a in enumerate(self.hist[r][:4]):
                x[11 + r * 12 + i * 3 + a] = 1
        x[35] = self.contrib[p] / SCALE
        x[36] = self.contrib[1 - p] / SCALE
        return x


OBS_DIM = 37


def deal(cards) -> LeducState:
    return LeducState(tuple(cards))


def replay(cards, hist) -> LeducState:
    s = deal(cards)
    for r in range(2):
        for a in hist[r]:
            s = s.apply(a)
    return s


def consistent_deals(state: LeducState) -> List[Tuple[int, int, int]]:
    b = state.board_public()
    return [d for d in DEALS if b < 0 or rank(d[2]) == b]


def root_worlds(state: LeducState, beliefs: Optional[List[np.ndarray]] = None):
    """All deals consistent with ``state``'s public record, replayed to it, with a prior.

    ``beliefs`` = per-player distributions over the 6 card indices (rebel's PBS); ``None`` is
    the uniform prior (``belief_mode = "uniform"``). The board is uniform over the cards left.
    """
    from .worlds import ToyWorlds

    deals = consistent_deals(state)
    states = [replay(d, state.hist) for d in deals]
    if beliefs is None:
        prior = np.full(len(deals), 1.0 / len(deals))
    else:
        prior = np.array([beliefs[0][d[0]] * beliefs[1][d[1]] for d in deals], dtype=np.float64)
        # Uniform board among the cards the deal leaves, i.e. equal weight per (c0, c1).
        if prior.sum() <= 0:
            prior = np.full(len(deals), 1.0)
        prior /= prior.sum()
    return ToyWorlds(states), prior, deals


# ------------------------------------------------------------------------ exploitability --

PolicyFn = Callable[[LeducState], np.ndarray]


def _br_values(states: List[LeducState], mask: np.ndarray, reach_opp: np.ndarray, br: int, policy: PolicyFn) -> np.ndarray:
    """Best-response utility per deal (for player ``br``) at one public node.

    ``states`` holds one state per deal (all 120), ``mask`` the deals at this public node.
    """
    n = len(states)
    out = np.zeros(n)
    first = int(np.nonzero(mask)[0][0])
    s0 = states[first]
    if s0.terminal:
        sign = 1.0 if br == 0 else -1.0
        for i in np.nonzero(mask)[0]:
            out[i] = sign * states[i].u0()
        return out
    mover = s0.to_move
    acts = s0.legal()
    idx = np.nonzero(mask)[0]
    probs = None
    if mover != br:
        probs = np.zeros((n, len(acts)))
        for i in idx:
            probs[i] = policy(states[i])
    child_vals = []
    for k, a in enumerate(acts):
        kids = list(states)
        for i in idx:
            kids[i] = states[i].apply(a)
        r = reach_opp if mover == br else reach_opp * probs[:, k]
        vals = np.zeros(n)
        # A child public node splits when the board is revealed.
        groups: Dict[int, List[int]] = {}
        for i in idx:
            groups.setdefault(kids[i].public_key(), []).append(i)
        for members in groups.values():
            m = np.zeros(n, dtype=bool)
            m[members] = True
            vals += _br_values(kids, m, r, br, policy) * m
        child_vals.append(vals)
    child_vals = np.array(child_vals)  # [acts, n]
    if mover == br:
        my_rank = np.array([rank(states[i].cards[br]) for i in range(n)])
        for rk in range(3):
            sel = idx[my_rank[idx] == rk]
            if len(sel) == 0:
                continue
            scores = (child_vals[:, sel] * reach_opp[sel]).sum(axis=1)
            best = int(np.argmax(scores))
            out[sel] = child_vals[best, sel]
    else:
        out[idx] = (probs[idx].T * child_vals[:, idx]).sum(axis=0)
    return out


def exploitability(policy: PolicyFn) -> dict:
    """Exact NashConv / 2 of ``policy`` (a function of the mover's information set)."""
    states = [deal(d) for d in DEALS]
    mask = np.ones(len(states), dtype=bool)
    prior = 1.0 / len(states)
    br = []
    for p in (0, 1):
        v = _br_values(states, mask, np.ones(len(states)), p, policy)
        br.append(float(v.sum() * prior))
    e = (br[0] + br[1]) / 2.0
    return {"br0": br[0], "br1": br[1], "exploitability": e, "exploitability_chips": e * SCALE}


def table_policy(table: Dict[int, np.ndarray]) -> PolicyFn:
    """A policy from ``{info_key: probs over legal()}``; uniform where missing."""

    def f(s: LeducState) -> np.ndarray:
        p = table.get(s.info_key(s.to_move))
        if p is None:
            n = len(s.legal())
            return np.full(n, 1.0 / n)
        return p

    return f


def tree_policy_table(tree, sigma: np.ndarray, table: Optional[dict] = None) -> dict:
    """Write every internal information set's strategy into ``{info_key: probs}``, with
    actions in ``legal()`` order (fold, call, raise as available)."""
    table = {} if table is None else table
    for i in range(len(tree.iset_key)):
        o, k = tree.iset_off[i], tree.iset_n[i]
        acts = tree.ia_action[o : o + k]
        probs = np.clip(sigma[o : o + k], 0, None)
        probs = probs / probs.sum() if probs.sum() > 0 else np.full(k, 1.0 / k)
        order = np.argsort(acts)  # legal() lists actions in ascending id order
        table[int(tree.iset_key[i])] = probs[order]
    return table


def recursive_policy(searcher, belief_mode: str, rng: np.random.Generator, which: str = "average") -> dict:
    """ReBeL's policy over the whole game: solve from the root, then re-solve at every leaf
    public state of every subgame (rebel's ``compute_strategy_recursive_to_leaf``).

    ``propagate`` passes each leaf's beliefs down (rebel); ``uniform`` restarts every subgame
    from the uniform prior over consistent deals (what the Duel 52 agent does).
    """
    table: dict = {}
    uniform = np.full(CARDS, 1.0 / CARDS)
    queue = [(deal(DEALS[0]), [uniform, uniform])]
    while queue:
        state, beliefs = queue.pop()
        worlds, prior, deals = root_worlds(state, beliefs if belief_mode == "propagate" else None)
        solve = searcher.solve(worlds, prior, rng, test_time=True, want_sample=False)
        sigma = solve.result.average if which == "average" else solve.result.sampled
        tree_policy_table(solve.tree, sigma, table)
        t = solve.tree
        leaf_nodes = np.unique(t.node[t.leaf])
        if len(leaf_nodes) == 0:
            continue
        reach = None
        if belief_mode == "propagate":
            from .cfr import CFR

            reach = CFR(t, searcher.params).reaches(sigma)
        root_deal = np.array([d for d in deals])
        for nd in leaf_nodes:
            ws = np.nonzero((t.node == nd) & t.leaf)[0]
            w0 = int(ws[0])
            batch, local = t.world_batch(w0)
            rep_state: LeducState = batch.game(local)
            if belief_mode == "propagate":
                new = []
                for p in (0, 1):
                    b = np.zeros(CARDS)
                    root_ids = _root_ancestor(t, ws)
                    for w, r in zip(ws, root_ids):
                        c = root_deal[r][p]
                        b[c] = beliefs[p][c] * reach[p, w]
                    s = b.sum()
                    new.append(b / s if s > 0 else uniform)
                queue.append((rep_state, new))
            else:
                queue.append((rep_state, [uniform, uniform]))
    return table


def _root_ancestor(tree, worlds: np.ndarray) -> np.ndarray:
    w = np.asarray(worlds, dtype=np.int64).copy()
    while True:
        p = tree.parent[w]
        if np.all(p < 0):
            return w
        w = np.where(p >= 0, p, w)


def propagate_beliefs(tree, sigma, node: int, beliefs: List[np.ndarray], deals) -> List[np.ndarray]:
    """rebel's belief update to public node ``node`` of a solved tree, under ``sigma``."""
    from .cfr import CFR

    uniform = np.full(CARDS, 1.0 / CARDS)
    reach = CFR(tree, None).reaches(sigma)
    ws = np.nonzero(tree.node == node)[0]
    roots = _root_ancestor(tree, ws)
    out = []
    for p in (0, 1):
        b = np.zeros(CARDS)
        for w, r in zip(ws, roots):
            c = deals[r][p]
            b[c] = beliefs[p][c] * reach[p, w]
        s = b.sum()
        out.append(b / s if s > 0 else uniform)
    return out


@dataclass
class LeducAdapter:
    """The game adapter the self-play episode drives (see ``selfplay.py``)."""

    belief_mode: str = "uniform"

    def new_game(self, seed: int, rng: np.random.Generator):
        d = DEALS[int(rng.integers(len(DEALS)))]
        return {"state": deal(d), "beliefs": None, "moves": []}

    def is_over(self, g) -> bool:
        return g["state"].terminal

    def to_move(self, g) -> int:
        return g["state"].to_move

    def info_key(self, g, p: int) -> int:
        return g["state"].info_key(p)

    def public_key(self, g) -> int:
        return g["state"].public_key()

    def root(self, g, rng, particles: int):
        beliefs = g["beliefs"] if self.belief_mode == "propagate" else None
        worlds, prior, deals = root_worlds(g["state"], beliefs)
        g["_deals"] = deals
        return worlds, prior

    def legal_encoded(self, g) -> List[int]:
        return g["state"].legal()

    def apply_encoded(self, g, a: int) -> None:
        g["moves"].append(g["state"].legal().index(a))
        g["state"] = g["state"].apply(a)

    def after_walk(self, g, solve, node: int) -> None:
        if self.belief_mode != "propagate":
            return
        uniform = np.full(CARDS, 1.0 / CARDS)
        start = g["beliefs"] or [uniform, uniform]
        g["beliefs"] = propagate_beliefs(solve.tree, solve.result.sampled, node, start, g["_deals"])

    def outcome(self, g) -> float:
        return g["state"].u0()
