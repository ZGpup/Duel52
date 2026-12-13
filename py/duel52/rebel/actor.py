"""A self-play actor process (rebel's ``DataThreadLoop`` running ``RlRunner::step``).

Plays games forever with the newest ``ckpt/latest.torchscript``, writing training examples to
``samples/`` in shards the trainer picks up and deletes. Single-threaded torch and engine: the
parallelism is across actor processes. Stops when the trainer sets the stop event.
"""

from __future__ import annotations

import os
import time
import traceback
from pathlib import Path

import numpy as np


def make_adapter(cfg, threads: int = 1):
    if cfg.env.game == "leduc":
        from .leduc import LeducAdapter

        return LeducAdapter(cfg.env.belief_mode)
    from .duel import DuelAdapter

    return DuelAdapter(cfg.env.rules_file, cfg.env.encoding_slots, threads)


def actor_main(run_dir: str, actor_id: int, stop_event, salt: int = 0) -> None:
    import torch

    torch.set_num_threads(1)
    from .config import load_config
    from .replay import write_shard
    from .search import Searcher
    from .selfplay import EpisodeStats, play_episode
    from .valuenet import load_torchscript

    run = Path(run_dir)
    cfg = load_config(run / "config.toml")
    latest = run / "ckpt" / "latest.torchscript"
    while not latest.exists():
        if stop_event.is_set():
            return
        time.sleep(1.0)

    def load():
        return load_torchscript(latest), latest.stat().st_mtime

    model, stamp = load()
    searcher = Searcher(model, cfg.env.subgame_params)
    adapter = make_adapter(cfg)
    # Seeded from the config, the actor and the epoch the trainer (re)started at — never the
    # clock — so a run's game stream is reproducible up to which weights were live when.
    rng = np.random.default_rng([cfg.seed, 7919, actor_id, salt])
    out = run / "samples"
    out.mkdir(exist_ok=True)
    buffer: list = []
    shard_no = 0
    games = {"n": 0, "p0": 0, "p1": 0, "draw": 0, "decisions": 0}
    stats = EpisodeStats()
    log = open(run / "logs" / f"actor{actor_id:02d}.log", "a", buffering=1)

    def flush():
        nonlocal shard_no, buffer, games
        if not buffer and games["n"] == 0:
            return
        meta = {
            "actor": actor_id,
            "games": dict(games),
            "solves": stats.solves,
            "explored": stats.explored,
            "solve_secs": float(np.sum(stats.solve_secs)),
            "entropy": float(np.mean(stats.entropy)) if stats.entropy else 0.0,
            "mixed": float(np.mean(stats.mixed)) if stats.mixed else 0.0,
            "worlds": float(np.mean(stats.worlds)) if stats.worlds else 0.0,
            "model_mtime": stamp,
        }
        write_shard(out / f"a{actor_id:02d}-{shard_no:07d}.pkl", buffer, meta)
        shard_no += 1
        buffer = []
        games = {"n": 0, "p0": 0, "p1": 0, "draw": 0, "decisions": 0}
        stats.reset()

    class Stop(Exception):
        pass

    def on_solve(solve):
        nonlocal model, stamp, searcher
        buffer.append(solve.sample())
        if len(buffer) >= cfg.selfplay.solves_per_shard:
            flush()
        if stop_event.is_set():
            raise Stop()
        try:
            m = latest.stat().st_mtime
        except FileNotFoundError:
            m = stamp
        if m != stamp:
            try:
                model, stamp = load()
                searcher.model = model
            except Exception:  # a half-written file; try again next solve
                pass

    game_seed = 1_000_000_000 + 10_000_000 * actor_id + int(rng.integers(0, 1_000_000))
    try:
        while not stop_event.is_set():
            g = adapter.new_game(game_seed, rng)
            game_seed += 1
            try:
                play_episode(adapter, searcher, g, rng, cfg.env, explore=True, on_solve=on_solve, stats=stats)
            except Stop:
                break
            u = adapter.outcome(g)
            games["n"] += 1
            games["decisions"] += len(g.get("moves", []))
            games["p0" if u > 0 else "p1" if u < 0 else "draw"] += 1
        flush()
    except Exception:
        log.write(traceback.format_exc())
        raise
    finally:
        log.close()
