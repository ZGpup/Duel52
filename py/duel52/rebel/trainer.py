"""The ReBeL trainer: rebel's ``CFVExp.run_trainer`` loop, on this repo's conventions.

Structure kept from rebel (``cfvpy/selfplay.py``):

* an **epoch** is ``train_epoch_size // train_batch_size`` gradient steps, not a data pass;
* burn-in until the buffer holds two batches; the ``train_gen_ratio`` throttle
  (``added × ratio ≥ train_epoch_size × (epoch + 1)``) caps how often an example is reused;
* the learning rate halves every ``decrease_lr_every`` epochs, at most ``decrease_lr_times``;
* actors get the newest weights every ``network_sync_epochs`` (and every epoch for the first 15);
* a validation snapshot every ``create_validation_set_every`` epochs, all scored every 10;
* **every ``run.checkpoint_every`` (10) epochs: ``ckpt/epoch{N}.ckpt`` (state_dict) and
  ``ckpt/epoch{N}.torchscript``**, which the evaluation reads.

Added for this project: a flushed **progress block** at every checkpoint, the AlphaZero match
on each checkpoint's TorchScript file (a background process, so training continues), exact
exploitability on Leduc every ``exploit_every`` epochs, ``log.jsonl`` written atomically, a
wall-clock budget, ``--resume``, and the end of run: a longer final match and the analysis
corpus.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..train.durable import append_line, write_json_atomically
from .config import RebelConfig, dump_toml
from .replay import Replay, collate, loss_fn, predict, read_shard
from .valuenet import PBSValueNet, MlpTrunk, build_duel52_net, save_torchscript


def say(msg: str = "") -> None:
    print(msg, flush=True)


def fmt_secs(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def build_model(cfg: RebelConfig) -> tuple[PBSValueNet, dict]:
    if cfg.env.game == "leduc":
        from .leduc import OBS_DIM

        torch.manual_seed(cfg.seed)
        net = PBSValueNet(MlpTrunk(OBS_DIM, cfg.model.width, cfg.model.blocks), cfg.model.width, cfg.model.value_hidden)
        return net, {"arch": "toy-mlp", "width": cfg.model.width, "blocks": cfg.model.blocks, "params": sum(p.numel() for p in net.parameters())}
    return build_duel52_net(cfg.model, cfg.env, cfg.seed)


def short_agent(spec: str) -> str:
    """``netmcts:models/duel52-split-az-32c24h.d52nn@256`` → ``split-az-32c24h@256``; an agent
    without a checkpoint (``ismcts:200``, ``random``) keeps its whole name."""
    if ":" not in spec or ".d52nn" not in spec:
        return spec
    kind, rest = spec.split(":", 1)
    budget = ""
    if "@" in rest:
        rest, b = rest.rsplit("@", 1)
        budget = "@" + b
    stem = Path(rest).stem.replace("duel52-split-", "").replace("duel52-", "")
    return stem + budget


class Trainer:
    def __init__(self, cfg: RebelConfig, run_dir: Path, resume: bool = False):
        self.cfg = cfg
        self.run_dir = run_dir
        self.name = cfg.run.name or run_dir.name
        self.device = resolve_device(cfg.run.device)
        for sub in ("ckpt", "samples", "logs", "eval", "dumped_data"):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)
        (run_dir / "config.toml").write_text(dump_toml(cfg))
        self.log_path = run_dir / "log.jsonl"
        self.net, self.desc = build_model(cfg)
        self.net.to(self.device)
        opt_cls = getattr(torch.optim, cfg.optimizer.classname)
        self.opt = opt_cls(self.net.parameters(), **cfg.optimizer.kwargs)
        self.replay = Replay(cfg.replay.capacity, seed=cfg.seed)
        self.epoch = 0
        self.num_decays = 0
        self.elapsed_before = 0.0
        self.counters = defaultdict(float)
        self.val_sets: list = []
        self.pending_evals: list = []  # epochs waiting for the eval process
        self.running_eval: Optional[tuple] = None  # (epoch, Popen)
        self.eval_results: dict = {}
        self.stop_requested = False
        if resume and (run_dir / "state.pt").exists():
            self._load_state()

    # ------------------------------------------------------------------ persistence --
    def _state_path(self) -> Path:
        return self.run_dir / "state.pt"

    def save_state(self) -> None:
        tmp = self.run_dir / "state.pt.tmp"
        torch.save(
            {
                "net": self.net.state_dict(),
                "opt": self.opt.state_dict(),
                "epoch": self.epoch,
                "num_decays": self.num_decays,
                "elapsed": self.elapsed(),
                "counters": dict(self.counters),
                "pending_evals": self.pending_evals + ([self.running_eval[0]] if self.running_eval else []),
                "eval_results": self.eval_results,
            },
            tmp,
        )
        os.replace(tmp, self._state_path())

    def _load_state(self) -> None:
        st = torch.load(self._state_path(), map_location="cpu", weights_only=False)
        self.net.load_state_dict(st["net"])
        self.net.to(self.device)
        self.opt.load_state_dict(st["opt"])
        self.epoch = st["epoch"]
        self.num_decays = st["num_decays"]
        self.elapsed_before = st["elapsed"]
        self.counters.update(st["counters"])
        self.pending_evals = list(st.get("pending_evals", []))
        self.eval_results = st.get("eval_results", {})
        say(f"  resumed at epoch {self.epoch} after {fmt_secs(self.elapsed_before)} (replay starts empty)")

    def elapsed(self) -> float:
        return self.elapsed_before + (time.time() - self.t_start)

    def write_latest(self) -> None:
        save_torchscript(self.net, self.run_dir / "ckpt" / "latest.torchscript", self.device)

    def write_checkpoint(self, epoch: int) -> tuple[Path, Path]:
        ck = self.run_dir / "ckpt" / f"epoch{epoch}.ckpt"
        ts = self.run_dir / "ckpt" / f"epoch{epoch}.torchscript"
        tmp = Path(str(ck) + ".tmp")
        torch.save({k: v.detach().cpu() for k, v in self.net.state_dict().items()}, tmp)
        os.replace(tmp, ck)
        save_torchscript(self.net, ts, self.device)
        # The same weights as a `.d52nn`, so every checkpoint is also an engine agent
        # (`rebel:ckpt/epochN.d52nn`) — `export.py`. Duel 52 only: Leduc has no engine.
        if self.cfg.env.game == "duel52":
            from .export import write_rebel_checkpoint

            write_rebel_checkpoint(
                self.run_dir / "ckpt" / f"epoch{epoch}.d52nn",
                self.net,
                self.cfg.env,
                self.cfg.model.init_from or None,
            )
        return ck, ts

    # ---------------------------------------------------------------------- actors --
    def start_actors(self) -> None:
        ctx = mp.get_context("spawn")
        self.stop_event = ctx.Event()
        from .actor import actor_main

        self.actors = []
        for k in range(self.cfg.selfplay.cpu_gen_threads):
            p = ctx.Process(target=actor_main, args=(str(self.run_dir), k, self.stop_event, self.epoch), daemon=True)
            p.start()
            self.actors.append(p)

    def stop_actors(self) -> None:
        if not getattr(self, "actors", None):
            return
        self.stop_event.set()
        deadline = time.time() + 120
        for p in self.actors:
            p.join(timeout=max(1.0, deadline - time.time()))
        for p in self.actors:
            if p.is_alive():
                p.terminate()
        self.ingest()

    def ingest(self) -> int:
        n = 0
        for path in sorted((self.run_dir / "samples").glob("*.pkl")):
            shard = read_shard(path)
            if shard is None:
                continue
            for s in shard["samples"]:
                self.replay.add(s)
            n += len(shard["samples"])
            m = shard["meta"]
            c = self.counters
            c["games"] += m["games"]["n"]
            c["p0"] += m["games"]["p0"]
            c["p1"] += m["games"]["p1"]
            c["draw"] += m["games"]["draw"]
            c["decisions"] += m["games"]["decisions"]
            c["solves"] += m["solves"]
            c["explored"] += m["explored"]
            c["solve_secs"] += m["solve_secs"]
            c["entropy_sum"] += m["entropy"] * m["solves"]
            c["mixed_sum"] += m["mixed"] * m["solves"]
            c["worlds_sum"] += m["worlds"] * m["solves"]
            c["examples"] += len(shard["samples"])
            path.unlink(missing_ok=True)
        return n

    def check_actors(self) -> None:
        dead = [k for k, p in enumerate(self.actors) if not p.is_alive()]
        if dead and not self.stop_event.is_set():
            logs = ", ".join(str(self.run_dir / "logs" / f"actor{k:02d}.log") for k in dead)
            raise RuntimeError(f"actor(s) {dead} died; see {logs}")

    # ---------------------------------------------------------------------- eval --
    def queue_eval(self, epoch: int) -> None:
        if self.cfg.env.game != "duel52" or not self.cfg.eval.opponent:
            return
        self.pending_evals.append(epoch)
        self.poll_evals()

    def poll_evals(self) -> None:
        if self.running_eval is not None:
            epoch, proc = self.running_eval
            if proc.poll() is None:
                return
            self.running_eval = None
            out = self.run_dir / "eval" / f"epoch{epoch:04d}.json"
            if out.exists():
                res = json.loads(out.read_text())
                self.eval_results[str(epoch)] = res
                say(self.eval_line(epoch, res))
                append_line(self.log_path, json.dumps({"kind": "eval", "epoch": epoch, **res}))
            else:
                say(f"  ▸ eval epoch {epoch} failed — see {self.run_dir / 'logs' / f'eval-epoch{epoch:04d}.log'}")
        if self.running_eval is None and self.pending_evals:
            epoch = self.pending_evals.pop(0)
            log = open(self.run_dir / "logs" / f"eval-epoch{epoch:04d}.log", "w")
            cmd = [sys.executable, "-m", "duel52.rebel", "eval", "--run-dir", str(self.run_dir), "--epoch", str(epoch)]
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            self.running_eval = (epoch, proc)

    def eval_line(self, epoch, r: dict) -> str:
        who = "ε(rebel)" if r["witness_on"] == "rebel" else "ε(opponent)"
        line = (
            f"  ▸ eval epoch {epoch} vs {short_agent(r['opponent'])}: {r['score']:.3f} ± {r['ci95']:.3f} "
            f"(W{r['wins']} L{r['losses']} D{r['draws']}, {r['games']} games) · as P0 {r['score_as_p0']:.2f} / "
            f"as P1 {r['score_as_p1']:.2f} · witness {who} ≥ {r['witness']:.2f} (95% lo {r['witness_lo']:.2f}) · "
            f"{r['secs_per_game']:.0f} s/game"
        )
        p = r.get("progress")
        if p:
            line += (
                f"\n  ▸ progress epoch {epoch} vs {short_agent(p['opponent'])}: {p['score']:.3f} ± {p['ci95']:.3f} "
                f"(W{p['wins']} L{p['losses']} D{p['draws']}, {p['games']} games)"
            )
        return line

    # --------------------------------------------------------------- Leduc exploit --
    def leduc_exploitability(self, ts_path: Path) -> dict:
        from .leduc import exploitability, recursive_policy, table_policy
        from .search import Searcher
        from .valuenet import load_torchscript

        searcher = Searcher(load_torchscript(ts_path), self.cfg.env.subgame_params)
        table = recursive_policy(searcher, self.cfg.env.belief_mode, np.random.default_rng(0))
        return exploitability(table_policy(table))

    # ---------------------------------------------------------------------- the loop --
    def run(self) -> None:
        cfg = self.cfg
        self.t_start = time.time()
        budget = cfg.run.hours * 3600.0
        bs = cfg.data.train_batch_size
        steps_per_epoch = max(1, cfg.data.train_epoch_size // bs)

        def on_signal(signum, frame):
            self.stop_requested = True
            say(f"  signal {signum}: finishing this epoch, then saving")

        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, on_signal)

        say(f"── ReBeL · run {self.name} · {self.run_dir} ──")
        sp = cfg.env.subgame_params
        say(
            f"  game {cfg.env.game} · rules {cfg.env.rules_file if cfg.env.game == 'duel52' else 'leduc'} · "
            f"K={cfg.env.particles} · depth {sp.max_depth} · {sp.num_iters} CFR iters "
            f"({'DCFR' if sp.dcfr else 'linear CFR' if sp.linear_update else 'CFR'}) · explore {cfg.env.random_action_prob}"
        )
        say(f"  net {self.desc} · trainer on {self.device} · {cfg.selfplay.cpu_gen_threads} actors")
        say(
            f"  epoch = {steps_per_epoch} steps × {bs} examples · ratio {cfg.train_gen_ratio} · "
            f"checkpoint every {cfg.run.checkpoint_every} epochs · budget {cfg.run.hours:.2f} h"
        )
        if cfg.env.game == "duel52" and cfg.eval.opponent:
            from .evaluate import agent_checkpoint

            say(f"  eval every {cfg.eval.every_checkpoints} checkpoint(s): {cfg.eval.games} games vs {cfg.eval.opponent}")
            ck = agent_checkpoint(cfg.eval.opponent)
            if ck is not None:
                say(f"  eval opponent sha256 {ck['sha256']}")
        say("")

        self.write_latest()
        self.start_actors()
        try:
            self._loop(budget, steps_per_epoch)
        finally:
            self.stop_actors()
            self.save_state()
        self.finish()

    def _wait_for(self, need_added: int, why: str) -> bool:
        last = time.time()
        while self.replay.num_add() < need_added:
            if self.stop_requested or self.elapsed() > self.cfg.run.hours * 3600.0:
                return False
            if self.ingest() == 0:
                time.sleep(1.0)
            self.check_actors()
            self.poll_evals()
            if time.time() - last > self.cfg.run.heartbeat_secs:
                say(f"  … {why}: {self.replay.num_add()}/{need_added} examples · {fmt_secs(self.elapsed())}")
                last = time.time()
        return True

    def _loop(self, budget: float, steps_per_epoch: int) -> None:
        cfg = self.cfg
        bs = cfg.data.train_batch_size
        burn_in = 2 * bs
        self.added_at_start = self.replay.num_add()
        self.epoch_at_start = self.epoch
        if not self._wait_for(burn_in, "warming up the replay buffer"):
            return
        say(f"  replay warm: {len(self.replay)} examples after {fmt_secs(self.elapsed())}")
        gen_t0, gen_n0 = time.time(), self.replay.num_add()
        while self.epoch < cfg.max_epochs:
            epoch = self.epoch
            if self.stop_requested or self.elapsed() > budget:
                break
            if epoch % cfg.decrease_lr_every == cfg.decrease_lr_every - 1:
                if not cfg.decrease_lr_times or self.num_decays < cfg.decrease_lr_times:
                    for g in self.opt.param_groups:
                        g["lr"] /= 2
                    self.num_decays += 1
            if cfg.create_validation_set_every and epoch % cfg.create_validation_set_every == 0:
                k = min(1024, len(self.replay))
                self.val_sets.append((f"valid_snapshot_{epoch:04d}", self.replay.sample(k)))
            if cfg.selfplay.dump_dataset_every_epochs and epoch % cfg.selfplay.dump_dataset_every_epochs == 0:
                self.replay.save(self.run_dir / "dumped_data" / f"data_{epoch:04d}.pkl")
            # rebel's throttle, counted from this process's start.
            # Counted in epochs run by *this* process: a resumed run starts with an empty buffer.
            need = int(math.ceil(cfg.data.train_epoch_size * (epoch - self.epoch_at_start + 1) / cfg.train_gen_ratio))
            if not self._wait_for(self.added_at_start + min(need, 10**12), "throttled (train_gen_ratio)"):
                break
            # ---- one epoch of gradient steps --------------------------------------------
            t_train = time.time()
            losses, gmax, gsum, clipped = [], 0.0, 0.0, 0
            self.net.train()
            for step in range(steps_per_epoch):
                if step % 25 == 0:
                    self.ingest()
                    self.poll_evals()
                X, seg, w, y, n_seg = collate(self.replay.sample(bs), self.device)
                pred = predict(self.net, X, seg, w, n_seg)
                loss = loss_fn(cfg.loss, pred - y).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.grad_clip:
                    gn = float(torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip))
                    gmax = max(gmax, gn)
                    gsum += gn
                    clipped += int(gn >= cfg.grad_clip - 1e-5)
                self.opt.step()
                losses.append(float(loss.detach()))
            train_secs = time.time() - t_train
            self.epoch = epoch + 1
            metrics = {
                "kind": "epoch",
                "epoch": epoch,
                "optim/lr": self.opt.param_groups[0]["lr"],
                "loss/train": float(np.mean(losses)),
                "optim/grad_max": gmax,
                "optim/grad_mean": gsum / max(1, steps_per_epoch),
                "optim/grad_clip_ratio": clipped / max(1, steps_per_epoch),
                "buffer/size": len(self.replay),
                "buffer/added": self.replay.num_add(),
                "bps/train": steps_per_epoch / max(train_secs, 1e-9),
                "bps/gen": (self.replay.num_add() - gen_n0) / max(time.time() - gen_t0, 1e-9) / bs,
                "elapsed": self.elapsed(),
                **{f"selfplay/{k}": v for k, v in self.counters.items()},
            }
            if (epoch + 1) % cfg.selfplay.network_sync_epochs == 0 or epoch < 15:
                self.write_latest()
            if epoch % 10 == 0 and self.val_sets:
                self.net.eval()
                with torch.no_grad():
                    for name, data in self.val_sets:
                        errs = []
                        for lo in range(0, len(data), bs):
                            X, seg, w, y, n_seg = collate(data[lo : lo + bs], self.device)
                            errs.append(float(loss_fn(cfg.loss, predict(self.net, X, seg, w, n_seg) - y).mean()))
                        metrics[f"loss/{name}"] = float(np.mean(errs))
            if cfg.env.game == "leduc" and cfg.exploit and epoch % cfg.exploit_every == 0:
                ts = self.run_dir / "ckpt" / "exploit-tmp.torchscript"
                save_torchscript(self.net, ts, self.device)
                ex = self.leduc_exploitability(ts)
                metrics["exploitability_last"] = ex["exploitability"]
                say(f"  exploitability to leaf (epoch={epoch}): {ex['exploitability']:.4f} ({ex['exploitability_chips']:.3f} chips)")
            say(f"  Metrics: epoch {epoch} · loss {metrics['loss/train']:.4f} · buffer {len(self.replay)} · "
                f"gen {metrics['bps/gen'] * bs:.1f} ex/s · train {metrics['bps/train']:.1f} steps/s · {fmt_secs(self.elapsed())}")
            append_line(self.log_path, json.dumps(metrics))
            if epoch % cfg.run.checkpoint_every == 0:
                ck, ts = self.write_checkpoint(epoch)
                self.progress_block(epoch, metrics, ck, ts, budget)
                if (epoch // cfg.run.checkpoint_every) % max(1, cfg.eval.every_checkpoints) == 0:
                    self.queue_eval(epoch)
                self.save_state()
            self.check_actors()
        # Make sure the last epoch has a checkpoint the end of run can use.
        last = self.epoch - 1
        if last >= 0 and not (self.run_dir / "ckpt" / f"epoch{last}.torchscript").exists():
            self.write_checkpoint(last)

    def progress_block(self, epoch, m, ck, ts, budget) -> None:
        c = self.counters
        el = self.elapsed()
        games = c["games"]
        solves = max(c["solves"], 1)
        line = "─" * 8
        say(f"── checkpoint · epoch {epoch} · run {self.name} · {fmt_secs(el)} elapsed · ~{fmt_secs(budget - el)} left {line}")
        if games:
            say(
                f"  self-play   {int(games)} games ({games / max(el, 1) * 60:.1f}/min) · P0 {c['p0'] / games:.0%} "
                f"P1 {c['p1'] / games:.0%} draw {c['draw'] / games:.0%} · {int(c['decisions'] / games)} nodes/game"
            )
        say(
            f"  search      {int(c['solves'])} solves · {c['solve_secs'] / solves:.2f} s/solve · "
            f"{c['worlds_sum'] / solves:.0f} worlds/solve · root entropy {c['entropy_sum'] / solves:.2f} nats · "
            f"mixed {c['mixed_sum'] / solves:.0%} · explored {c['explored'] / solves:.0%}"
        )
        say(
            f"  buffer      {len(self.replay)} examples (cap {self.cfg.replay.capacity}) · added {self.replay.num_add()} · "
            f"gen {m['bps/gen'] * self.cfg.data.train_batch_size:.1f} ex/s · train {m['bps/train']:.1f} steps/s"
        )
        # Every snapshot is in log.jsonl; the block shows the first and the newest.
        snaps = [(k[len("loss/") :], v) for k, v in m.items() if k.startswith("loss/valid")]
        val = [f"{k} {v:.4f}" for k, v in (snaps[:1] + snaps[-1:] if len(snaps) > 1 else snaps)]
        say(
            f"  value net   train {self.cfg.loss} {m['loss/train']:.4f}"
            + (f" · {' · '.join(val)}" if val else "")
            + f" · lr {m['optim/lr']:.1e} · grad max {m['optim/grad_max']:.2f}"
        )
        say(f"  saved       {ck.relative_to(self.run_dir)}, {ts.relative_to(self.run_dir)}")
        if self.cfg.env.game == "duel52" and self.cfg.eval.opponent:
            extra = (f" + {self.cfg.eval.progress_games} vs {self.cfg.eval.progress_opponent}"
                     if self.cfg.eval.progress_opponent and self.cfg.eval.progress_games else "")
            say(f"  eval        queued: {self.cfg.eval.games} games vs {short_agent(self.cfg.eval.opponent)}{extra} (result prints when done)")
        say("")

    # ------------------------------------------------------------------ end of run --
    def finish(self) -> None:
        cfg = self.cfg
        # Let a running checkpoint eval finish; drop queued ones (the final match replaces them).
        if self.running_eval is not None:
            say("  waiting for the running checkpoint eval …")
            self.running_eval[1].wait()
            self.poll_evals()
        self.pending_evals.clear()
        last = self.epoch - 1
        if last < 0:
            say("  no epoch completed — nothing to evaluate")
            return
        ts = self.run_dir / "ckpt" / f"epoch{last}.torchscript"
        say(f"── end of run {self.name} · {self.epoch} epochs · {fmt_secs(self.elapsed())} ──")
        summary = {"kind": "final", "epoch": last, "checkpoint": str(ts), "epochs": self.epoch}
        if cfg.env.game == "leduc":
            ex = self.leduc_exploitability(ts)
            summary["exploitability"] = ex
            say(f"  final exploitability {ex['exploitability']:.4f} ({ex['exploitability_chips']:.3f} chips)")
        elif cfg.eval.opponent and cfg.eval.final_games:
            from .evaluate import match

            say(f"  final match: {cfg.eval.final_games} games vs {cfg.eval.opponent} …")
            res = match(str(ts), str(self.run_dir / "config.toml"), cfg.eval.opponent, cfg.eval.final_games,
                        cfg.eval.seed, max(cfg.eval.workers, cfg.selfplay.cpu_gen_threads), self.run_dir / "eval" / "final.jsonl")
            if cfg.eval.progress_opponent and cfg.eval.progress_games:
                res["progress"] = match(str(ts), str(self.run_dir / "config.toml"), cfg.eval.progress_opponent,
                                        2 * cfg.eval.progress_games, cfg.eval.seed + 50_000_000,
                                        max(cfg.eval.workers, cfg.selfplay.cpu_gen_threads), None)
            write_json_atomically(self.run_dir / "eval" / "final.json", res)
            summary["final_match"] = res
            say(self.eval_line(f"{last} (final)", res))
        if cfg.env.game == "duel52" and cfg.analysis.games:
            summary["analysis"] = self.run_analysis(ts, last)
        append_line(self.log_path, json.dumps(summary))
        say(f"  log         {self.log_path}")
        say(f"  checkpoints {self.run_dir / 'ckpt'}")

    def run_analysis(self, ts: Path, epoch: int) -> dict:
        from .evaluate import extract_corpus, selfplay_records

        cfg = self.cfg
        name = cfg.analysis.name or f"rebel-{self.name}"
        rec = self.run_dir / "analysis" / "selfplay.jsonl"
        workers = max(cfg.eval.workers, cfg.selfplay.cpu_gen_threads)
        say(f"  analysis: {cfg.analysis.games} ReBeL self-play games with epoch {epoch} on {workers} processes …")
        info = selfplay_records(str(ts), str(self.run_dir / "config.toml"), cfg.analysis.games, cfg.analysis.first_seed, workers, rec)
        engine = Path("target/release/duel52")
        out = extract_corpus(engine, rec, name, cfg.analysis.dataset, play_secs=info["secs"], play_threads=workers)
        say(f"  analysis corpus: {info['games']} games ({info['secs_per_game']:.0f} s/game) · {out}")
        say(f"  render with: .venv/bin/python -m duel52.analysis --dataset {cfg.analysis.dataset} --render-only")
        return {"name": name, "records": str(rec), **info}
