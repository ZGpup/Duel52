"""Duel 52 for ReBeL: root sampling and the game adapter.

**Root beliefs are uniform samples of what is consistent** (the owner's choice; ``PLAN``):

* the acting player's K hypotheses: their true half (from ``determinize(G, me)``, which keeps
  everything they know and redeals their own base cards, pile order and removed cards) plus
  K−1 halves from ``determinize_public()`` — what the opponent's view of them allows;
* the opponent's K hypotheses: halves from ``determinize(G, me)`` — what the actor cannot rule
  out.

Every actor half is spliced with every opponent half (``WorldSet.product``): K² worlds,
uniform prior. Splicing never fails in the split variants, because a card's rank comes from
its owner's deck and who-knows-what is public; a 4-peek's result follows the other half, and
information sets split on it through ``info_key``. [ASSUMED] the actor's opponent-view
hypotheses share the actor's real peek results (they come from the opponent halves).

Everything here reads only what the acting player is entitled to: ``determinize(me)``,
``determinize_public()``, and its own ``info_key``. ``test_rebel_agent_does_not_read_hidden_
information`` checks the agent's move is the same from the real game and from a sample.
"""

from __future__ import annotations

from typing import List

import numpy as np

from .worlds import EngineWorlds

PLAYERS = ("p0", "p1")


class DuelAdapter:
    def __init__(self, rules_file: str, encoding_slots: int, threads: int = 1):
        self.rules_file = rules_file
        self.encoding_slots = encoding_slots
        self.threads = threads

    # ------------------------------------------------------------------ game state --
    def new_game(self, seed: int, rng=None):
        from .._engine import Game

        g = Game(rules_file=self.rules_file, seed=int(seed), encoding_slots=self.encoding_slots)
        moves = list(g.advance_forced())
        return {"game": g, "moves": moves}

    def wrap(self, game, moves: List[int]):
        return {"game": game, "moves": moves}

    def is_over(self, g) -> bool:
        return g["game"].is_over

    def to_move(self, g) -> int:
        return 0 if g["game"].to_move == "p0" else 1

    def info_key(self, g, p: int) -> int:
        return g["game"].info_key(PLAYERS[p])

    def public_key(self, g) -> int:
        return g["game"].public_key()

    def legal_encoded(self, g) -> List[int]:
        return g["game"].legal_encoded()

    def apply_encoded(self, g, a: int) -> None:
        game = g["game"]
        idx = game.legal_encoded().index(int(a))
        game.apply_index(idx)
        g["moves"].append(idx)
        g["moves"].extend(game.advance_forced())

    def after_walk(self, g, solve, node: int) -> None:
        return None  # uniform roots: nothing carries between searches

    def outcome(self, g) -> float:
        return g["game"].utility_p0()

    # ------------------------------------------------------------------ the root --
    def root(self, g, rng: np.random.Generator, particles: int):
        game = g["game"]
        me = PLAYERS[self.to_move(g)]
        other = PLAYERS[1 - self.to_move(g)]
        seeds = rng.integers(0, 2**63 - 1, size=3 * particles)
        xs = [game.determinize(me, int(seeds[0]))]
        xs += [game.determinize_public(int(s)) for s in seeds[1:particles]]
        ys = [game.determinize(me, int(s)) for s in seeds[particles : 2 * particles]]
        worlds = EngineWorlds.product(xs, ys, owner=other, threads=self.threads)
        n = len(worlds)
        return worlds, np.full(n, 1.0 / n)
