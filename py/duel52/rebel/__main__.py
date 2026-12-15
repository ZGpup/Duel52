"""``python -m duel52.rebel`` — the ReBeL command line.

    check    --config C                      resolve and print a config, five seconds
    bench    --config C [--decisions N]      time solves; suggest train_epoch_size
    run      --config C --run-dir D [--resume] [--set key=value ...]
    eval     --run-dir D --epoch N           the AlphaZero match on ckpt/epochN.torchscript
    analyze  --run-dir D [--epoch N]         ReBeL self-play corpus -> analysis/<dataset>/
    sweep    --sweep S                       AZ column, every run in S, then the document
    summary  --sweep-dir D                   one table across the runs of a sweep
    exploit  --config C --checkpoint T       exact exploitability (Leduc) of a TorchScript file
    export   --run-dir D [--epoch N] [--out P]  a checkpoint as a .d52nn: the agent rebel:<P>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np


def _parse_sets(items) -> dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--set wants key=value, got {item!r}")
        key, raw = item.split("=", 1)
        try:
            value = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw
        out[key.strip()] = value
    return out


def cmd_check(args) -> int:
    from .config import dump_toml, load_config
    from .trainer import build_model, resolve_device

    cfg = load_config(args.config, _parse_sets(args.set))
    print(dump_toml(cfg))
    net, desc = build_model(cfg)
    print(f"# net: {desc}")
    print(f"# trainer device: {resolve_device(cfg.run.device)}")
    sp = cfg.env.subgame_params
    print(f"# worlds per root: {cfg.env.particles ** 2 if cfg.env.game == 'duel52' else 'all consistent deals'} · depth {sp.max_depth} · {sp.num_iters} iterations")
    if cfg.env.game == "duel52":
        if not Path("target/release/duel52").exists():
            print("error: target/release/duel52 is missing — cargo build --release", file=sys.stderr)
            return 1
        if cfg.eval.opponent and ":" in cfg.eval.opponent:
            ck = cfg.eval.opponent.split(":", 1)[1].rsplit("@", 1)[0]
            if not Path(ck).exists():
                print(f"error: eval opponent checkpoint {ck} is missing", file=sys.stderr)
                return 1
            from .evaluate import agent_checkpoint

            info = agent_checkpoint(cfg.eval.opponent)
            if info is not None:
                print(f"# eval opponent: {info['path']} · sha256 {info['sha256']}")
    return 0


def bench(cfg, decisions: int, seed: int = 1) -> dict:
    """Time ``decisions`` solves at positions spread over whole games.

    Each solve starts from a fresh deal advanced by a uniformly random number of random legal
    moves (0–150 nodes), because solve cost grows with the board: the opening alone
    underestimates it several-fold (0.03 s against 0.18 s mid-game at K = 16, measured).
    """
    import torch

    torch.set_num_threads(1)
    from .actor import make_adapter
    from .search import Searcher
    from .trainer import build_model
    from .valuenet import script

    net, _ = build_model(cfg)
    sm = script(net)
    searcher = Searcher(sm, cfg.env.subgame_params)
    adapter = make_adapter(cfg)
    rng = np.random.default_rng(seed)
    times, worlds = [], []
    t0 = time.time()
    while len(times) < decisions:
        g = adapter.new_game(int(rng.integers(1 << 30)), rng)
        for _ in range(int(rng.integers(0, 151))):
            if adapter.is_over(g):
                break
            acts = adapter.legal_encoded(g)
            adapter.apply_encoded(g, int(acts[rng.integers(len(acts))]))
        if adapter.is_over(g):
            continue
        w, prior = adapter.root(g, rng, cfg.env.particles)
        s = searcher.solve(w, prior, rng)
        times.append(s.timings["total"])
        worlds.append(s.timings["worlds"])
    return {
        "solves": len(times),
        "secs_per_solve": float(np.mean(times)),
        "secs_per_solve_p90": float(np.percentile(times, 90)),
        "worlds_per_solve": float(np.mean(worlds)),
        "wall_secs": time.time() - t0,
    }


def suggest_epoch_size(cfg, b: dict, checkpoint_minutes: float = 25.0) -> int:
    """``train_epoch_size`` such that ``checkpoint_every`` epochs take ~``checkpoint_minutes``.

    Generation is the bottleneck (the trainer waits on ``train_gen_ratio``), so an epoch lasts
    ``train_epoch_size / ratio`` new examples. Actors share the cores with the trainer and the
    eval workers, and half the M-series cores are efficiency cores: [ASSUMED] 0.6 per actor.
    """
    per_actor = 1.0 / max(b["secs_per_solve"], 1e-6)
    rate = 0.6 * cfg.selfplay.cpu_gen_threads * per_actor
    epoch_secs = checkpoint_minutes * 60.0 / cfg.run.checkpoint_every
    size = int(rate * epoch_secs * cfg.train_gen_ratio)
    bs = cfg.data.train_batch_size
    return max(bs * 4, (size // bs) * bs)


def cmd_bench(args) -> int:
    from .config import load_config

    cfg = load_config(args.config, _parse_sets(args.set))
    b = bench(cfg, args.decisions)
    size = suggest_epoch_size(cfg, b, args.checkpoint_minutes)
    print(json.dumps({**b, "suggested_train_epoch_size": size}, indent=2))
    return 0


def cmd_run(args) -> int:
    from .config import load_config
    from .trainer import Trainer

    run_dir = Path(args.run_dir)
    sets = _parse_sets(args.set)
    if args.resume and (run_dir / "config.toml").exists() and not sets:
        cfg = load_config(run_dir / "config.toml")
    else:
        cfg = load_config(args.config, sets)
    if run_dir.exists() and (run_dir / "state.pt").exists() and not args.resume:
        print(f"error: {run_dir} holds a run; pass --resume to continue it", file=sys.stderr)
        return 1
    Trainer(cfg, run_dir, resume=args.resume).run()
    return 0


def cmd_eval(args) -> int:
    from ..train.durable import write_json_atomically
    from .config import load_config
    from .evaluate import match

    run = Path(args.run_dir)
    cfg = load_config(run / "config.toml")
    ts = run / "ckpt" / f"epoch{args.epoch}.torchscript"
    games = args.games or cfg.eval.games
    res = match(str(ts), str(run / "config.toml"), cfg.eval.opponent, games, cfg.eval.seed,
                args.workers or cfg.eval.workers, run / "eval" / f"epoch{args.epoch:04d}.jsonl")
    res["epoch"] = args.epoch
    if cfg.eval.progress_opponent and cfg.eval.progress_games:
        res["progress"] = match(str(ts), str(run / "config.toml"), cfg.eval.progress_opponent,
                                cfg.eval.progress_games, cfg.eval.seed + 50_000_000,
                                args.workers or cfg.eval.workers, None)
    write_json_atomically(run / "eval" / f"epoch{args.epoch:04d}.json", res)
    print(json.dumps(res, indent=2))
    return 0


def _last_epoch(run: Path) -> int:
    eps = [int(p.stem[5:]) for p in (run / "ckpt").glob("epoch*.torchscript")]
    if not eps:
        raise SystemExit(f"no checkpoints in {run / 'ckpt'}")
    return max(eps)


def cmd_analyze(args) -> int:
    from .config import load_config
    from .evaluate import extract_corpus, selfplay_records

    run = Path(args.run_dir)
    cfg = load_config(run / "config.toml")
    epoch = args.epoch if args.epoch is not None else _last_epoch(run)
    ts = run / "ckpt" / f"epoch{epoch}.torchscript"
    name = cfg.analysis.name or f"rebel-{cfg.run.name or run.name}"
    rec = run / "analysis" / "selfplay.jsonl"
    info = selfplay_records(str(ts), str(run / "config.toml"), args.games or cfg.analysis.games,
                            cfg.analysis.first_seed, args.workers or 8, rec)
    print(json.dumps(info))
    print(extract_corpus(Path("target/release/duel52"), rec, name, cfg.analysis.dataset))
    return 0


def cmd_exploit(args) -> int:
    from .config import load_config
    from .leduc import exploitability, recursive_policy, table_policy
    from .search import Searcher
    from .valuenet import load_torchscript

    cfg = load_config(args.config)
    if cfg.env.game != "leduc":
        print("exact exploitability needs a game small enough to unroll: env.game = leduc", file=sys.stderr)
        return 1
    s = Searcher(load_torchscript(args.checkpoint), cfg.env.subgame_params)
    ex = exploitability(table_policy(recursive_policy(s, cfg.env.belief_mode, np.random.default_rng(0))))
    print(json.dumps(ex, indent=2))
    return 0


# --------------------------------------------------------------------------- sweep --


def _tee(cmd, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
            f.flush()
        return proc.wait()


def cmd_sweep(args) -> int:
    from .config import load_config

    spec = tomllib.loads(Path(args.sweep).read_text())
    base = spec["base"]
    sweep_dir = Path(spec.get("sweep_dir", "runs/rebel-sweep"))
    sweep_dir.mkdir(parents=True, exist_ok=True)
    runs = spec["runs"]
    py = sys.executable
    t0 = time.time()
    print(f"══ ReBeL sweep · {len(runs)} runs · {sweep_dir} · started {time.strftime('%Y-%m-%d %H:%M')} ══", flush=True)

    base_cfg = load_config(base)
    az = spec.get("az_column", {})
    if az.get("games", 0) and base_cfg.eval.opponent:
        print(f"── AlphaZero analysis column: {base_cfg.eval.opponent}, {az['games']} self-play games ──", flush=True)
        cmd = [py, "-m", "duel52.analysis", "--config", base_cfg.env.rules_file, "--dataset", base_cfg.analysis.dataset,
               "--agents", base_cfg.eval.opponent, "--games", str(az["games"]), "--chunk", str(az.get("chunk", 250)),
               "--encoding-slots", str(base_cfg.env.encoding_slots), "--eval-batch", str(az.get("eval_batch", 32))]
        rc = _tee(cmd, sweep_dir / "az-column.log")
        if rc != 0:
            print(f"  AZ column failed (exit {rc}); continuing with the runs", flush=True)

    for r in runs:
        name = r["name"]
        run_dir = sweep_dir / name
        log = run_dir / "log.jsonl"
        if log.exists() and '"kind": "final"' in log.read_text():
            print(f"── run {name}: already finished — skipped ──", flush=True)
            continue
        sets = {"run.name": name, **r.get("set", {})}
        cfg = load_config(base, sets)
        if "data.train_epoch_size" not in sets:
            if (run_dir / "state.pt").exists():
                sets["data.train_epoch_size"] = load_config(run_dir / "config.toml").data.train_epoch_size
            else:
                print(f"── bench {name} ──", flush=True)
                b = bench(cfg, spec.get("bench_decisions", 40))
                sets["data.train_epoch_size"] = suggest_epoch_size(cfg, b, spec.get("checkpoint_minutes", 25.0))
                print(f"  {b['secs_per_solve']:.2f} s/solve (p90 {b['secs_per_solve_p90']:.2f}) · "
                      f"{b['worlds_per_solve']:.0f} worlds → train_epoch_size {sets['data.train_epoch_size']}", flush=True)
        cmd = [py, "-m", "duel52.rebel", "run", "--config", base, "--run-dir", str(run_dir)]
        for k, v in sets.items():
            cmd += ["--set", f"{k}={json.dumps(v)}"]
        if (run_dir / "state.pt").exists():
            cmd.append("--resume")
        rc = _tee(cmd, run_dir / "stdout.log")
        print(f"── run {name} exited {rc} · sweep elapsed {(time.time() - t0) / 3600:.2f} h ──", flush=True)

    print("── rendering the analysis document ──", flush=True)
    names = []
    if az.get("games", 0) and base_cfg.eval.opponent:
        names.append(base_cfg.eval.opponent)
    names += [f"rebel-{r['name']}" for r in runs]
    _tee([py, "-m", "duel52.analysis", "--dataset", base_cfg.analysis.dataset, "--render-only", "--agents", ",".join(names)],
         sweep_dir / "render.log")
    args.sweep_dir = str(sweep_dir)
    return cmd_summary(args)


def cmd_summary(args) -> int:
    sweep_dir = Path(args.sweep_dir)
    rows = []
    for run in sorted(p for p in sweep_dir.iterdir() if (p / "log.jsonl").exists()):
        epochs, evals, final = [], {}, None
        for line in (run / "log.jsonl").read_text().splitlines():
            d = json.loads(line)
            if d.get("kind") == "epoch":
                epochs.append(d)
            elif d.get("kind") == "eval":
                evals[d["epoch"]] = d
            elif d.get("kind") == "final":
                final = d
        if not epochs:
            continue
        last = epochs[-1]
        hours = last["elapsed"] / 3600
        curve = " ".join(
            f"{e}:{v['score']:.2f}" + (f"/{v['progress']['score']:.2f}" if v.get("progress") else "")
            for e, v in sorted(evals.items())
        )
        fm = (final or {}).get("final_match")
        rows.append((run.name, len(epochs), hours, last.get("selfplay/games", 0), last.get("selfplay/solves", 0),
                     last["loss/train"], curve, fm))
    print(f"\n══ ReBeL sweep summary · {sweep_dir} ══")
    print(f"{'run':<12} {'epochs':>6} {'hours':>6} {'games':>7} {'solves':>8} {'loss':>8}  final vs AZ              score by epoch (AZ/progress)")
    for name, ne, h, g, s, loss, curve, fm in rows:
        fin = f"{fm['score']:.3f} ± {fm['ci95']:.3f} ({fm['games']})" if fm else "—"
        print(f"{name:<12} {ne:>6} {h:>6.2f} {int(g):>7} {int(s):>8} {loss:>8.4f}  {fin:<24} {curve}")
    doc = Path("analysis")
    print(f"\nanalysis document: {doc}/<dataset>.md and .html (see each run's config.toml for the dataset)")
    return 0


def cmd_h2h(args) -> int:
    """ReBeL against AlphaZero in the same games: analysis/rebel-vs-alphazero.{md,html}."""
    from .h2h import run as h2h_run

    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    az = Path(args.az_dataset) if args.az_dataset else None
    for path in h2h_run(Path(args.sweep_dir), runs, args.epoch0_run or None, Path(args.out), az,
                        args.az_selfplay_games, args.workers):
        print(f"wrote {path}")
    return 0


def cmd_export(args) -> int:
    from .export import export_run

    out = export_run(args.run_dir, args.epoch, args.out)
    print(f"wrote {out} — play it as rebel:{out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m duel52.rebel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check"); p.add_argument("--config", required=True); p.add_argument("--set", action="append")
    p = sub.add_parser("bench"); p.add_argument("--config", required=True); p.add_argument("--set", action="append")
    p.add_argument("--decisions", type=int, default=60); p.add_argument("--checkpoint-minutes", type=float, default=25.0)
    p = sub.add_parser("run"); p.add_argument("--config", required=True); p.add_argument("--run-dir", required=True)
    p.add_argument("--resume", action="store_true"); p.add_argument("--set", action="append")
    p = sub.add_parser("eval"); p.add_argument("--run-dir", required=True); p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--games", type=int, default=0); p.add_argument("--workers", type=int, default=0)
    p = sub.add_parser("analyze"); p.add_argument("--run-dir", required=True); p.add_argument("--epoch", type=int)
    p.add_argument("--games", type=int, default=0); p.add_argument("--workers", type=int, default=0)
    p = sub.add_parser("sweep"); p.add_argument("--sweep", required=True)
    p = sub.add_parser("summary"); p.add_argument("--sweep-dir", required=True)
    p = sub.add_parser("exploit"); p.add_argument("--config", required=True); p.add_argument("--checkpoint", required=True)
    p = sub.add_parser("export", help="a checkpoint as a .d52nn the engine plays as rebel:<path>")
    p.add_argument("--run-dir", required=True); p.add_argument("--epoch", type=int); p.add_argument("--out")
    p = sub.add_parser("h2h", help="ReBeL vs AlphaZero head-to-head document from the recorded matches")
    p.add_argument("--sweep-dir", default="runs/rebel-sweep"); p.add_argument("--runs", default="baseline,k32,depth2")
    p.add_argument("--epoch0-run", default="baseline"); p.add_argument("--out", default="analysis/rebel-vs-alphazero")
    p.add_argument("--az-dataset", default="analysis/rebel-sweep")
    p.add_argument("--az-selfplay-games", type=int, default=100); p.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    return {
        "check": cmd_check, "bench": cmd_bench, "run": cmd_run, "eval": cmd_eval, "analyze": cmd_analyze,
        "sweep": cmd_sweep, "summary": cmd_summary, "exploit": cmd_exploit, "h2h": cmd_h2h,
        "export": cmd_export,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
