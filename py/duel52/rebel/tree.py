"""The depth-limited subgame, as flat arrays over sampled worlds.

ReBeL's subgame is a public tree; here every public node holds the *worlds* that reach it.
Root worlds are the sampled hidden states (with a prior); each level expands every
non-terminal world into one child per legal action. Children are grouped into public nodes by
``(parent node, public key)`` — so a reveal that differs between worlds (a kill exposing a
face-down rank, a sprung 3, a base flip) splits a public node exactly like a chance event —
and each world's acting player's **information set** is ``(public node, info key)``.

That is full CFR on the game "nature deals one of the sampled worlds, then play", which is
the sampled approximation of CFR on the true PBS subgame. Within the tree, perfect recall
comes from the public path plus the information key (``engine/src/pbs.rs``).

Worlds at depth ``max_depth`` that are not terminal are **leaves**: the value net scores each
player's information set there. Rows are deduplicated per ``(public node, info key)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .worlds import Keys, Rows


def _pair_unique(a: np.ndarray, b: np.ndarray):
    """``np.unique`` over ``(a, b)`` pairs: (first index, inverse, count)."""
    rec = np.empty(len(a), dtype=[("a", "<i8"), ("b", "<u8")])
    rec["a"] = a
    rec["b"] = b
    _, first, inverse = np.unique(rec, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


@dataclass
class SubgameTree:
    max_depth: int
    parent: np.ndarray  # int64 [n], -1 at the root level
    level: np.ndarray  # int16 [n]
    node: np.ndarray  # int64 [n], public node id (root = 0)
    to_move: np.ndarray  # int8 [n]
    terminal: np.ndarray  # bool [n]
    u0: np.ndarray  # float32 [n]
    info: np.ndarray  # uint64 [2, n]
    prior: np.ndarray  # float64 [n], the root ancestor's prior
    internal: np.ndarray  # bool [n], expanded
    leaf: np.ndarray  # bool [n], net-evaluated
    encoded: np.ndarray  # int64 [n], action that led here (-1 at roots)
    level_start: List[int]
    level_worlds: List  # one world batch per level
    node_parent: np.ndarray  # int64 [nodes]
    node_key: np.ndarray  # uint64 [nodes]
    node_level: np.ndarray  # int16 [nodes]
    # information sets of internal worlds
    iset: np.ndarray  # int64 [n], -1 if not internal
    iset_player: np.ndarray
    iset_node: np.ndarray
    iset_key: np.ndarray
    iset_rep: np.ndarray  # a representative world
    iset_off: np.ndarray  # first infoset-action
    iset_n: np.ndarray
    ia_iset: np.ndarray  # int64 [n_ia]
    ia_action: np.ndarray  # int64 [n_ia], encoded action
    ia_of: np.ndarray  # int64 [n], infoset-action that led to this world (-1 at roots)
    # rows the value net scores: leaf rows and root rows, per player
    leaf_row: np.ndarray  # int64 [2, n], -1 where not a leaf
    leaf_rep: List[np.ndarray] = field(default_factory=list)  # per player: world per row
    leaf_row_node: List[np.ndarray] = field(default_factory=list)  # per player: public node per row
    root_row: np.ndarray = None  # int64 [2, n], -1 off the root level
    root_rep: List[np.ndarray] = field(default_factory=list)
    root_key: List[np.ndarray] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.parent)

    @property
    def n_ia(self) -> int:
        return len(self.ia_iset)

    def world_batch(self, w: int):
        lvl = int(self.level[w])
        return self.level_worlds[lvl], int(w - self.level_start[lvl])

    def encode_worlds(self, worlds: np.ndarray, observers: np.ndarray) -> Rows:
        """Observation rows for global world indices, encoded level by level, in order."""
        worlds = np.asarray(worlds, dtype=np.int64)
        observers = np.asarray(observers, dtype=np.int64)
        if len(worlds) == 0:
            return Rows(np.zeros(1, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32), 0)
        levels = self.level[worlds]
        parts, order = [], []
        for lvl in np.unique(levels):
            sel = np.nonzero(levels == lvl)[0]
            local = worlds[sel] - self.level_start[lvl]
            parts.append(self.level_worlds[lvl].encode(local, observers[sel]))
            order.append(sel)
        rows = Rows.concat(parts)
        order = np.concatenate(order)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return rows.take(inv)

    def find_iset(self, node: int, key: int) -> Optional[int]:
        hit = np.nonzero((self.iset_node == node) & (self.iset_key == np.uint64(key)))[0]
        return int(hit[0]) if len(hit) else None

    def child_node(self, node: int, public_key: int) -> Optional[int]:
        hit = np.nonzero((self.node_parent == node) & (self.node_key == np.uint64(public_key)))[0]
        return int(hit[0]) if len(hit) else None

    def iset_actions(self, i: int) -> np.ndarray:
        o = self.iset_off[i]
        return self.ia_action[o : o + self.iset_n[i]]


def build_tree(root, prior: np.ndarray, max_depth: int) -> SubgameTree:
    """Expand ``root`` (a world batch) to ``max_depth`` decisions."""
    keys: Keys = root.keys()
    if len(np.unique(keys.public)) != 1:
        raise ValueError("root worlds must share one public state")
    n0 = len(keys)
    prior = np.asarray(prior, dtype=np.float64)
    if prior.shape != (n0,):
        raise ValueError("prior must have one entry per root world")

    parent = [np.full(n0, -1, dtype=np.int64)]
    level = [np.zeros(n0, dtype=np.int16)]
    node = [np.zeros(n0, dtype=np.int64)]
    encoded = [np.full(n0, -1, dtype=np.int64)]
    all_keys = [keys]
    priors = [prior]
    level_start = [0]
    level_worlds = [root]
    node_parent = [-1]
    node_key = [keys.public[0]]
    node_level = [0]

    cur, cur_keys, start = root, keys, 0
    for d in range(max_depth):
        if cur_keys.terminal.all():
            break
        exp, kids = cur.expand()
        if len(kids) == 0:
            break
        gparent = exp.parent + start
        pnode = node[-1][exp.parent]
        first, inverse = _pair_unique(pnode, exp.keys.public)
        new_ids = np.arange(len(first), dtype=np.int64) + len(node_key)
        node_parent.extend(pnode[first].tolist())
        node_key.extend(exp.keys.public[first].tolist())
        node_level.extend([d + 1] * len(first))
        start += len(cur_keys)
        parent.append(gparent)
        level.append(np.full(len(kids), d + 1, dtype=np.int16))
        node.append(new_ids[inverse])
        encoded.append(exp.encoded)
        all_keys.append(exp.keys)
        priors.append(priors[-1][exp.parent])
        level_start.append(start)
        level_worlds.append(kids)
        cur, cur_keys = kids, exp.keys

    parent_a = np.concatenate(parent)
    level_a = np.concatenate(level)
    node_a = np.concatenate(node)
    to_move = np.concatenate([k.to_move for k in all_keys])
    terminal = np.concatenate([k.terminal for k in all_keys])
    u0 = np.concatenate([k.u0 for k in all_keys])
    info = np.concatenate([k.info for k in all_keys], axis=1)
    prior_a = np.concatenate(priors)
    encoded_a = np.concatenate(encoded)
    n = len(parent_a)
    has_kids = np.zeros(n, dtype=bool)
    has_kids[parent_a[parent_a >= 0]] = True
    internal = has_kids
    leaf = (~terminal) & (~internal)
    if np.any(internal & terminal):
        raise AssertionError("a terminal world has children")

    # ---- information sets of internal worlds -------------------------------------------
    iw = np.nonzero(internal)[0]
    mover_key = info[to_move[iw].astype(np.int64), iw]
    first, inv = _pair_unique(node_a[iw], mover_key)
    iset = np.full(n, -1, dtype=np.int64)
    iset[iw] = inv
    n_isets = len(first)
    iset_rep = iw[first]
    iset_player = to_move[iset_rep].astype(np.int64)
    iset_node = node_a[iset_rep]
    iset_key = mover_key[first]

    # Children of every internal world: the canonical action list of an infoset is its
    # representative's children, sorted by encoded action.
    nonroot = np.nonzero(parent_a >= 0)[0]
    child_parent = parent_a[nonroot]
    child_enc = encoded_a[nonroot]
    child_iset = iset[child_parent]
    # The representative's own children: those whose parent IS their infoset's rep.
    rep_children = np.nonzero(iset_rep[child_iset] == child_parent)[0]
    order = np.lexsort((child_enc[rep_children], child_iset[rep_children]))
    rc = rep_children[order]
    ia_iset = child_iset[rc]
    ia_action = child_enc[rc]
    iset_n = np.bincount(ia_iset, minlength=n_isets).astype(np.int64)
    iset_off = np.zeros(n_isets, dtype=np.int64)
    np.cumsum(iset_n[:-1], out=iset_off[1:])

    combined_ia = ia_iset * (1 << 32) + ia_action
    combined_child = child_iset * (1 << 32) + child_enc
    pos = np.searchsorted(combined_ia, combined_child)
    pos = np.clip(pos, 0, len(combined_ia) - 1)
    if len(combined_child) and not np.array_equal(combined_ia[pos], combined_child):
        raise AssertionError(
            "two worlds in one information set offer different actions — the information "
            "key does not capture something the legal set depends on"
        )
    ia_of = np.full(n, -1, dtype=np.int64)
    ia_of[nonroot] = pos
    kids_per_world = np.bincount(child_parent, minlength=n)
    if np.any(kids_per_world[iw] != iset_n[iset[iw]]):
        raise AssertionError("a world offers a strict subset of its information set's actions")

    # ---- rows the value net scores --------------------------------------------------------
    leaf_row = np.full((2, n), -1, dtype=np.int64)
    leaf_rep, leaf_row_node = [], []
    lw = np.nonzero(leaf)[0]
    for p in (0, 1):
        if len(lw):
            f, inv_p = _pair_unique(node_a[lw], info[p, lw])
            leaf_row[p, lw] = inv_p
            leaf_rep.append(lw[f])
            leaf_row_node.append(node_a[lw[f]])
        else:
            leaf_rep.append(np.zeros(0, np.int64))
            leaf_row_node.append(np.zeros(0, np.int64))
    root_row = np.full((2, n), -1, dtype=np.int64)
    root_rep, root_key = [], []
    for p in (0, 1):
        ukeys, f, inv_p = np.unique(info[p, :n0], return_index=True, return_inverse=True)
        root_row[p, :n0] = inv_p.reshape(-1)
        root_rep.append(f.astype(np.int64))
        root_key.append(ukeys)

    return SubgameTree(
        max_depth=max_depth,
        parent=parent_a,
        level=level_a,
        node=node_a,
        to_move=to_move,
        terminal=terminal,
        u0=u0,
        info=info,
        prior=prior_a,
        internal=internal,
        leaf=leaf,
        encoded=encoded_a,
        level_start=level_start,
        level_worlds=level_worlds,
        node_parent=np.array(node_parent, dtype=np.int64),
        node_key=np.array(node_key, dtype=np.uint64),
        node_level=np.array(node_level, dtype=np.int16),
        iset=iset,
        iset_player=iset_player,
        iset_node=iset_node,
        iset_key=iset_key,
        iset_rep=iset_rep,
        iset_off=iset_off,
        iset_n=iset_n,
        ia_iset=ia_iset,
        ia_action=ia_action,
        ia_of=ia_of,
        leaf_row=leaf_row,
        leaf_rep=leaf_rep,
        leaf_row_node=leaf_row_node,
        root_row=root_row,
        root_rep=root_rep,
        root_key=root_key,
    )
