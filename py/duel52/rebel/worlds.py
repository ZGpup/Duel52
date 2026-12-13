"""World batches: the one interface the subgame builder reads.

A *world* is a fully specified hidden state. A batch of them must answer four questions, in
bulk: their keys (public node, each player's information set, who moves, terminal utility),
their children, and the observation rows the value net reads. Two implementations:

* :class:`EngineWorlds` — Duel 52, over the engine's ``WorldSet`` (rules, keys and encoder
  all in Rust; ``engine/src/pbs.rs``).
* :class:`ToyWorlds` — a list of Python toy-game states (Leduc), for validation against exact
  exploitability. A toy game is a test fixture, not a second Duel 52 rules engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class Keys:
    public: np.ndarray  # uint64 [n]
    info: np.ndarray  # uint64 [2, n]
    to_move: np.ndarray  # int8 [n]
    terminal: np.ndarray  # bool [n]
    u0: np.ndarray  # float32 [n], zero-sum utility for P0 where terminal

    def __len__(self) -> int:
        return len(self.public)


@dataclass
class Expansion:
    parent: np.ndarray  # int64 [m], index into the parent batch
    legal_index: np.ndarray  # int64 [m]
    encoded: np.ndarray  # int64 [m], action identity shared across an information set
    keys: Keys


@dataclass
class Rows:
    """Observation rows in CSR form."""

    indptr: np.ndarray  # int64 [n + 1]
    index: np.ndarray  # int32
    value: np.ndarray  # float32
    dim: int

    def __len__(self) -> int:
        return len(self.indptr) - 1

    def dense(self) -> np.ndarray:
        out = np.zeros((len(self), self.dim), dtype=np.float32)
        counts = np.diff(self.indptr)
        rows = np.repeat(np.arange(len(self)), counts)
        out[rows, self.index] = self.value
        return out

    def take(self, which: np.ndarray) -> "Rows":
        which = np.asarray(which, dtype=np.int64)
        starts, stops = self.indptr[which], self.indptr[which + 1]
        lengths = stops - starts
        indptr = np.zeros(len(which) + 1, dtype=np.int64)
        np.cumsum(lengths, out=indptr[1:])
        gather = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops)]) if len(which) else np.zeros(0, dtype=np.int64)
        return Rows(indptr, self.index[gather], self.value[gather], self.dim)

    @staticmethod
    def concat(parts: Sequence["Rows"]) -> "Rows":
        parts = [p for p in parts if len(p)]
        if not parts:
            return Rows(np.zeros(1, dtype=np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32), 0)
        dim = parts[0].dim
        offsets = np.cumsum([0] + [p.indptr[-1] for p in parts[:-1]])
        indptr = np.concatenate([[0]] + [p.indptr[1:] + o for p, o in zip(parts, offsets)])
        return Rows(
            indptr.astype(np.int64),
            np.concatenate([p.index for p in parts]),
            np.concatenate([p.value for p in parts]),
            dim,
        )


def _keys_from_engine(d: dict) -> Keys:
    return Keys(
        public=np.frombuffer(d["public"], dtype="<u8").copy(),
        info=np.stack(
            [np.frombuffer(d["info0"], dtype="<u8"), np.frombuffer(d["info1"], dtype="<u8")]
        ),
        to_move=np.frombuffer(d["to_move"], dtype=np.uint8).astype(np.int8),
        terminal=np.frombuffer(d["terminal"], dtype=np.uint8).astype(bool),
        u0=np.frombuffer(d["u0"], dtype="<f4").copy(),
    )


class EngineWorlds:
    """Duel 52 worlds held in Rust."""

    def __init__(self, ws, threads: int = 1):
        self.ws = ws
        self.threads = threads

    @staticmethod
    def from_games(games: Sequence, threads: int = 1) -> "EngineWorlds":
        from .._engine import WorldSet

        return EngineWorlds(WorldSet(list(games)), threads)

    @staticmethod
    def product(xs: Sequence, ys: Sequence, owner: str, threads: int = 1) -> "EngineWorlds":
        """``xs[i]`` with ``owner``'s deck taken from ``ys[j]``, x-major."""
        from .._engine import WorldSet

        return EngineWorlds(
            WorldSet.product(WorldSet(list(xs)), WorldSet(list(ys)), owner, threads), threads
        )

    def __len__(self) -> int:
        return len(self.ws)

    def keys(self) -> Keys:
        return _keys_from_engine(self.ws.keys(self.threads))

    def expand(self) -> tuple[Expansion, "EngineWorlds"]:
        info, kids = self.ws.expand(self.threads)
        exp = Expansion(
            parent=np.frombuffer(info["parent"], dtype="<u4").astype(np.int64),
            legal_index=np.frombuffer(info["legal_index"], dtype="<u4").astype(np.int64),
            encoded=np.frombuffer(info["encoded"], dtype="<u4").astype(np.int64),
            keys=_keys_from_engine(info),
        )
        return exp, EngineWorlds(kids, self.threads)

    def encode(self, indices: np.ndarray, observers: np.ndarray) -> Rows:
        d = self.ws.encode_csr(
            np.asarray(indices, dtype="<u4").tobytes(),
            np.asarray(observers, dtype=np.uint8).tobytes(),
            self.threads,
        )
        return Rows(
            np.frombuffer(d["indptr"], dtype="<u4").astype(np.int64),
            np.frombuffer(d["index"], dtype="<u4").astype(np.int32),
            np.frombuffer(d["value"], dtype="<f4").copy(),
            int(d["obs_dim"]),
        )

    def game(self, i: int):
        return self.ws.get(int(i))


class ToyWorlds:
    """A batch of toy-game states implementing the world protocol:

    ``legal() -> list[int]`` (action ids), ``apply(a) -> state``, ``public_key() -> int``,
    ``info_key(p) -> int``, ``to_move``, ``terminal``, ``u0()``, ``encode(p) -> np.ndarray``.
    """

    def __init__(self, states: List):
        self.states = list(states)

    def __len__(self) -> int:
        return len(self.states)

    def keys(self) -> Keys:
        s = self.states
        return Keys(
            public=np.array([x.public_key() for x in s], dtype=np.uint64),
            info=np.array([[x.info_key(0) for x in s], [x.info_key(1) for x in s]], dtype=np.uint64).reshape(2, len(s)),
            to_move=np.array([x.to_move for x in s], dtype=np.int8),
            terminal=np.array([x.terminal for x in s], dtype=bool),
            u0=np.array([x.u0() if x.terminal else 0.0 for x in s], dtype=np.float32),
        )

    def expand(self) -> tuple[Expansion, "ToyWorlds"]:
        parent, li, enc, kids = [], [], [], []
        for i, x in enumerate(self.states):
            if x.terminal:
                continue
            for j, a in enumerate(x.legal()):
                parent.append(i)
                li.append(j)
                enc.append(a)
                kids.append(x.apply(a))
        child = ToyWorlds(kids)
        return (
            Expansion(
                np.array(parent, dtype=np.int64),
                np.array(li, dtype=np.int64),
                np.array(enc, dtype=np.int64),
                child.keys(),
            ),
            child,
        )

    def encode(self, indices: np.ndarray, observers: np.ndarray) -> Rows:
        dense = np.stack([self.states[int(i)].encode(int(o)) for i, o in zip(indices, observers)]).astype(np.float32) if len(indices) else np.zeros((0, 0), np.float32)
        nz = dense != 0
        indptr = np.zeros(len(dense) + 1, dtype=np.int64)
        np.cumsum(nz.sum(axis=1), out=indptr[1:])
        rows, cols = np.nonzero(nz)
        dim = dense.shape[1] if len(dense) else (self.states[0].encode(0).shape[0] if self.states else 0)
        return Rows(indptr, cols.astype(np.int32), dense[rows, cols].astype(np.float32), dim)

    def game(self, i: int):
        return self.states[int(i)]
