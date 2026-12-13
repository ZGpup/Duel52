"""Measuring a ReBeL checkpoint: the AlphaZero match, and the analysis corpus.

**The match** (every checkpoint, and a longer one at the end): the checkpoint's TorchScript
ReBeL agent against a Rust agent — by default ``netmcts:models/duel52-split-az-32c24h.d52nn@256``
— on fixed, colour-paired deals: game ``g`` is deal ``seed + g // 2`` with ReBeL in seat
``g % 2``, so both sides play every deal from both seats and every checkpoint plays the same
deals. The interval is clustered on the deal. Every game is written as a ``duel52-play/1``
record, so ``duel52 replay`` walks it.

Exact exploitability is impossible on full Duel 52; the match gives the **witness bound**
instead: whichever side scores ``w > 0.5`` proves the other's exploitability is at least
``2(w − 0.5)`` (``analysis/witness-bounds.csv`` on the best-response branch uses the same
arithmetic). ``witness_lo`` uses the interval's lower end, so it is a bound one can quote.

**The analysis corpus** (end of run): ReBeL self-play games with the final checkpoint,
recorded, then handed to ``duel52 analyze --from-records`` — the engine takes every statistic
with the same code a live ``analyze`` corpus uses.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np

_WORKER: dict = {}


def agent_checkpoint(spec: str) -> Optional[dict]:
    """The ``.d52nn`` a Rust agent spec plays (``netmcts:<path>@N``), with its SHA-256, so
    every match record names the exact bytes it was played against — ``models/README.md``
    lists the shipped hashes. ``None`` for agents without a checkpoint (``ismcts:200``)."""
    if ":" not in spec:
        return None
    path = spec.split(":", 1)[1].rsplit("@", 1)[0]
    if not path.endswith(".d52nn"):
        return None
    p = Path(path)
    if not p.exists():
        return {"path": path, "sha256": None}
    return {"path": path, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def _worker_init(ckpt: str, cfg_path: str) -> None:
    import torch

    torch.set_num_threads(1)
    from .actor import make_adapter
    from .config import load_config
    from .search import Searcher
    from .valuenet import load_torchscript

    cfg = load_config(cfg_path)
    _WORKER["cfg"] = cfg
    _WORKER["adapter"] = make_adapter(cfg)
    _WORKER["searcher"] = Searcher(load_torchscript(ckpt), cfg.env.subgame_params)


def _play_match_game(task):
    """One game: ``(g, deal_seed, rebel_seat, opponent, agent_seed)`` -> result dict."""
    from .. import _engine
    from .selfplay import RebelAgent

    g_index, deal_seed, rebel_seat, opponent, agent_seed = task
    cfg, adapter, searcher = _WORKER["cfg"], _WORKER["adapter"], _WORKER["searcher"]
    t0 = time.perf_counter()
    game = adapter.new_game(deal_seed)
    rebel = RebelAgent(adapter, searcher, cfg.env, seed=agent_seed)
    opp = _engine.Agent(opponent, seed=agent_seed)
    rebel_secs = 0.0
    while not adapter.is_over(game):
        if adapter.to_move(game) == rebel_seat:
            t = time.perf_counter()
            adapter.apply_encoded(game, rebel.choose_encoded(game))
            rebel_secs += time.perf_counter() - t
        else:
            G = game["game"]
            idx = opp.choose_index(G)
            G.apply_index(idx)
            game["moves"].append(idx)
            game["moves"].extend(G.advance_forced())
    u0 = adapter.outcome(game)
    u = u0 if rebel_seat == 0 else -u0
    return {
        "g": g_index,
        "deal": deal_seed,
        "seat": rebel_seat,
        "score": 0.5 * (u + 1.0),
        "moves": game["moves"],
        "secs": time.perf_counter() - t0,
        "rebel_secs": rebel_secs,
        "solves": rebel.solves,
    }


def _play_selfplay_game(task):
    """One recorded ReBeL self-play game (no exploration): ``(g, deal_seed, agent_seed)``."""
    from .selfplay import RebelAgent

    g_index, deal_seed, agent_seed = task
    cfg, adapter, searcher = _WORKER["cfg"], _WORKER["adapter"], _WORKER["searcher"]
    t0 = time.perf_counter()
    game = adapter.new_game(deal_seed)
    agents = [RebelAgent(adapter, searcher, cfg.env, seed=agent_seed * 2 + s) for s in (0, 1)]
    while not adapter.is_over(game):
        p = adapter.to_move(game)
        adapter.apply_encoded(game, agents[p].choose_encoded(game))
    return {"g": g_index, "deal": deal_seed, "moves": game["moves"], "u0": adapter.outcome(game), "secs": time.perf_counter() - t0}


def _pool(workers: int, ckpt: str, cfg_path: str):
    ctx = mp.get_context("spawn")
    return ctx.Pool(processes=max(1, workers), initializer=_worker_init, initargs=(ckpt, cfg_path))


def summarize_match(results: list) -> dict:
    scores = np.array([r["score"] for r in results])
    by_deal: dict = {}
    for r in results:
        by_deal.setdefault(r["deal"], []).append(r["score"])
    deal_means = np.array([np.mean(v) for v in by_deal.values()])
    n = len(deal_means)
    mean = float(scores.mean()) if len(scores) else float("nan")
    se = float(deal_means.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    ci = 1.96 * se
    wins = int(np.sum(scores == 1.0))
    losses = int(np.sum(scores == 0.0))
    draws = len(scores) - wins - losses
    first = [r["score"] for r in results if r["seat"] == 0]
    edge = abs(mean - 0.5)
    return {
        "games": len(scores),
        "score": mean,
        "ci95": ci,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score_as_p0": float(np.mean(first)) if first else float("nan"),
        "score_as_p1": float(np.mean([r["score"] for r in results if r["seat"] == 1])) if results else float("nan"),
        "witness": 2.0 * edge,
        "witness_lo": max(0.0, 2.0 * (edge - ci)) if not math.isnan(ci) else 0.0,
        "witness_on": "rebel" if mean < 0.5 else "opponent",
        "secs_per_game": float(np.mean([r["secs"] for r in results])) if results else 0.0,
        "rebel_secs_per_solve": float(
            sum(r["rebel_secs"] for r in results) / max(1, sum(r["solves"] for r in results))
        ),
    }


def match(ckpt: str, cfg_path: str, opponent: str, games: int, first_seed: int, workers: int, record: Optional[Path] = None) -> dict:
    games = games + (games % 2)
    tasks = [(g, first_seed + g // 2, g % 2, opponent, 31 * first_seed + g) for g in range(games)]
    with _pool(workers, ckpt, cfg_path) as pool:
        results = sorted(pool.map(_play_match_game, tasks, chunksize=1), key=lambda r: r["g"])
    if record is not None:
        from .. import _engine
        from .config import load_config

        cfg = load_config(cfg_path)
        record.parent.mkdir(parents=True, exist_ok=True)
        for r in results:
            G = _engine.Game(rules_file=cfg.env.rules_file, seed=r["deal"], encoding_slots=cfg.env.encoding_slots)
            for i in r["moves"]:
                G.apply_index(i)
            label = f"{opponent} vs rebel(seat p{r['seat']})"
            G.append_record(str(record), r["moves"], label)
    out = summarize_match(results)
    out["opponent"] = opponent
    ck = agent_checkpoint(opponent)
    if ck is not None:
        out["opponent_sha256"] = ck["sha256"]
    out["checkpoint"] = ckpt
    out["first_seed"] = first_seed
    return out


def selfplay_records(ckpt: str, cfg_path: str, games: int, first_seed: int, workers: int, out: Path) -> dict:
    """Play and record ReBeL self-play games for the analysis corpus, in game order."""
    from .. import _engine
    from .config import load_config

    games = games + (games % 2)
    tasks = [(g, first_seed + g // 2, 17 * first_seed + g) for g in range(games)]
    t0 = time.time()
    with _pool(workers, ckpt, cfg_path) as pool:
        results = sorted(pool.map(_play_selfplay_game, tasks, chunksize=1), key=lambda r: r["g"])
    cfg = load_config(cfg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    for r in results:
        G = _engine.Game(rules_file=cfg.env.rules_file, seed=r["deal"], encoding_slots=cfg.env.encoding_slots)
        for i in r["moves"]:
            G.apply_index(i)
        G.append_record(str(out), r["moves"], "rebel self-play")
    u = np.array([r["u0"] for r in results])
    return {
        "games": len(results),
        "p0_score": float(np.mean(0.5 * (u + 1))),
        "secs": time.time() - t0,
        "secs_per_game": float(np.mean([r["secs"] for r in results])),
    }


def extract_corpus(engine: Path, records: Path, name: str, dataset: str, root: Path = Path("analysis"),
                   play_secs: Optional[float] = None, play_threads: Optional[int] = None) -> str:
    """``duel52 analyze --from-records``: the engine builds the corpus from the records.
    ``play_secs`` / ``play_threads`` are the wall clock and processes the games took to play,
    so the document's corpus table reports play time rather than the extraction's."""
    cmd = [str(engine), "analyze", "--from-records", str(records), "--agent-name", name, "--dataset", dataset, "--out", str(root)]
    if play_secs is not None:
        cmd += ["--play-secs", f"{play_secs:.3f}", "--play-threads", str(play_threads or 1)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout.strip()
