"""Training examples, the replay buffer, and batching.

One example is one solve (rebel's "query", for both traversers at once): for each player, the
sparse observation rows of their root information sets, the prior mass of each (the root
belief), and the CFR root value of each (the target). Stored sparse — a Duel 52 row is 4290
floats of which ~200 are non-zero.

The belief summaries the net conditions on are **recomputed at train time** from the stored
rows and weights with the net being trained, exactly as search computes them at a leaf.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch


class Replay:
    """A ring buffer of examples, sampled uniformly (rebel: ``use_priority = false``)."""

    def __init__(self, capacity: int, seed: int):
        self.capacity = capacity
        self.items: List[dict] = []
        self.pos = 0
        self.added = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def num_add(self) -> int:
        return self.added

    def add(self, sample: dict) -> None:
        if len(self.items) < self.capacity:
            self.items.append(sample)
        else:
            self.items[self.pos] = sample
            self.pos = (self.pos + 1) % self.capacity
        self.added += 1

    def sample(self, n: int) -> List[dict]:
        idx = self.rng.integers(0, len(self.items), size=n)
        return [self.items[i] for i in idx]

    def save(self, path: Path) -> None:
        tmp = Path(str(path) + ".tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"items": self.items, "added": self.added}, f, protocol=5)
        os.replace(tmp, path)


def collate(samples: List[dict], device: torch.device):
    """Dense rows plus segment ids: segment ``2*s + p`` is player p's rows of example s."""
    dim = int(samples[0]["dim"])
    indptrs, indices, values, seg, weight, target = [], [], [], [], [], []
    base = 0
    for s_i, s in enumerate(samples):
        for p in (0, 1):
            ip = s[f"indptr{p}"].astype(np.int64)
            n = len(ip) - 1
            if n == 0:
                continue
            indptrs.append(ip[1:] + base)
            indices.append(s[f"index{p}"].astype(np.int64))
            values.append(s[f"value{p}"])
            seg.append(np.full(n, 2 * s_i + p, dtype=np.int64))
            weight.append(s[f"weight{p}"])
            target.append(s[f"target{p}"])
            base += int(ip[-1])
    rows = sum(len(x) for x in seg)
    indptr = np.concatenate([[0]] + indptrs)
    counts = np.diff(indptr)
    r = np.repeat(np.arange(rows), counts)
    X = torch.zeros((rows, dim), dtype=torch.float32)
    X[torch.from_numpy(r), torch.from_numpy(np.concatenate(indices))] = torch.from_numpy(
        np.concatenate(values).astype(np.float32)
    )
    seg_t = torch.from_numpy(np.concatenate(seg))
    return (
        X.to(device),
        seg_t.to(device),
        torch.from_numpy(np.concatenate(weight).astype(np.float32)).to(device),
        torch.from_numpy(np.concatenate(target).astype(np.float32)).to(device),
        2 * len(samples),
    )


def predict(net, X, seg, weight, n_seg):
    """The PBS value of every row, with summaries from the batch's own root beliefs."""
    e = net.embed(X)
    w = weight.clamp_min(0).unsqueeze(1)
    num = torch.zeros((n_seg, e.shape[1]), device=e.device, dtype=e.dtype).index_add_(0, seg, w * e)
    den = torch.zeros(n_seg, device=e.device, dtype=e.dtype).index_add_(0, seg, w.squeeze(1))
    S = num / den.clamp_min(1e-12).unsqueeze(1)
    opp = torch.bitwise_xor(seg, torch.ones_like(seg))
    z = net.pre(e) + net.proj_self(S)[seg] + net.proj_opp(S)[opp]
    return net.finish(z)


def loss_fn(kind: str, err: torch.Tensor) -> torch.Tensor:
    """rebel's "huber": x² inside |x| ≤ 1, 2|x| − 1 outside."""
    if kind == "huber":
        a = err.abs()
        return torch.where(a > 1, 2 * a - 1, err * err)
    return err * err


# -------------------------------------------------------------------------- shards --


def write_shard(path: Path, samples: List[dict], meta: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"samples": samples, "meta": meta}, f, protocol=5)
    os.replace(tmp, path)


def read_shard(path: Path) -> Optional[dict]:
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except (EOFError, pickle.UnpicklingError, FileNotFoundError):
        return None
