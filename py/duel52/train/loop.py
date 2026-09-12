"""The AlphaZero loop — ``PLAN.md`` Phase 3, step 3.

Per generation:

1. **Self-play.** ``duel52 selfplay`` plays the current best checkpoint against itself with
   root noise on, and writes a ``.d52sp`` trajectory shard.
2. **Replay.** The shard is replayed through the Rust encoder into the sliding buffer.
3. **Train.** A fixed number of optimisation steps over the whole buffer.
4. **Reference panel.** The candidate plays fixed opponents that will not cooperate with a
   stall — `random` and `greedy` by default.
5. **Gate.** The candidate plays the incumbent, colour-paired, noise off, and is promoted
   only if it clears *both* the reference veto and a decisive-games threshold.

Everything expensive is a subprocess call to the engine binary, for the reason
``DESIGN.md`` §9 gives: search and inference are in Rust and the Elo harness only takes an
``AgentSpec``. Python owns the gradients and nothing else.

Why gating rather than "newest wins"
------------------------------------

A generation can be worse than the one before it — a bad batch, an unlucky self-play sample,
a value head that collapses onto the draw. Without a gate that regression becomes the next
generation's teacher and the run quietly walks backwards, which is expensive to diagnose
after the fact and nearly free to prevent.

Why the gate looks the way it does
----------------------------------

Because the obvious version of it failed, and ``FINDINGS.md`` F3.6 is the record. A single
mirror match with a 0.5 threshold promoted three consecutive generations of a collapsing
agent, because the candidate and the incumbent stalled each other out: 199 draws in 200
games scores exactly 0.500, and 0.500 clears a 0.5 bar. The loss curves looked healthy
throughout. Two changes, both aimed at that:

* **The mirror match is scored on decisive games only**, so a stall reads as *no evidence*
  rather than as a tie.
* **The reference panel runs on the candidate, before the decision, and can veto.** It is
  the only measurement in the loop taken against an opponent with no incentive to stall, and
  it is what would have caught F3.6 at generation 2 — mirror 0.502, `random` 0.929 → 0.600.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..nn.model import spec_for
from .buffer import Generation, LaneAugmenter, ReplayBuffer, load_generation
from .config import TrainConfig
from .trainer import Trainer

__all__ = ["MatchResult", "TrainingLoop", "run_loop"]

#: Default generation the fixed holdout is carved from, when ``train.holdout_generation`` is
#: not set. One, because that is the only generation guaranteed to exist for the whole run and
#: ``--resume`` can rebuild the holdout from it without remembering anything.
#:
#: ⚠️ It is the wrong default for a **from-scratch** run, whose generation 1 is played by a
#: random init — see ``TrainSettings.holdout_generation`` and ``FINDINGS.md`` F4.6.
HOLDOUT_GENERATION = 1

#: `MatchStats::report` in `engine/src/ladder.rs`. Parsed rather than re-derived so the
#: score the loop gates on is literally the score the CLI prints.
_SCORE = re.compile(r"score for .*?:\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")
_WLD = re.compile(r"W(\d+)\s+L(\d+)\s+D(\d+)")


@dataclass
class MatchResult:
    score: float
    ci95: float
    wins: int
    losses: int
    draws: int

    @property
    def decisive(self) -> int:
        """Games that actually resolved. A stalled mirror match has none."""
        return self.wins + self.losses

    @property
    def decisive_score(self) -> float:
        """``W / (W + L)`` — the score with draws out of the denominator rather than
        counted as half a point each.

        This is the number the gate reads. ``FINDINGS.md`` F3.6: two agents that stall each
        other out score exactly 0.500 on the ordinary scale, which is indistinguishable from
        a dead-even fight and cleared a 0.5 threshold three generations running. Here the
        same match reports 0 decisive games, which is *no evidence* — a different thing, and
        the gate treats it as one. Returns 0.5 when nothing was decided, but callers should
        check :attr:`decisive` first rather than trust that.
        """
        return 0.5 if self.decisive == 0 else self.wins / self.decisive

    @property
    def decisive_ci95(self) -> float:
        """95% interval on :attr:`decisive_score`, from the decisive games alone.

        Conservative — the mirror match is colour-paired on a fixed seed, so the real
        interval is tighter than this — and reported anyway, because ``FINDINGS.md`` F3.7's
        three run-ending refusals were every one of them inside their own interval of even
        and nothing in the readout said so while the run was live. A gate whose interval
        straddles the threshold is a gate that is not deciding anything.
        """
        if self.decisive == 0:
            return 0.0
        p = self.wins / self.decisive
        return 1.96 * math.sqrt(max(p * (1.0 - p), 1e-12) / self.decisive)

    def __str__(self) -> str:
        return (
            f"{self.score:.3f} ± {self.ci95:.3f} (W{self.wins} L{self.losses} D{self.draws}"
            + (
                f", decisive {self.decisive_score:.3f} ± {self.decisive_ci95:.3f} "
                f"of {self.decisive})"
                if self.decisive
                else ", none decisive)"
            )
        )


def say(*args: object) -> None:
    """``print``, flushed.

    The engine's progress lines go to stderr and this loop's go to stdout, and stdout is
    block-buffered the moment the run is piped into a file or a pager — which is exactly
    when someone is watching it. Unflushed, the readout arrives in the wrong order or not
    until the end.
    """
    print(*args, flush=True)


def _hms(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


class TrainingLoop:
    def __init__(
        self,
        config: TrainConfig,
        run_dir: Path,
        *,
        resume: bool = False,
        init_from: str | Path | None = None,
    ):
        self.config = config
        self.run_dir = run_dir
        self.shards = run_dir / "shards"
        self.checkpoints = run_dir / "checkpoints"
        self.log_path = run_dir / "log.jsonl"
        self.baseline_path = run_dir / "baseline.json"
        for d in (self.run_dir, self.shards, self.checkpoints):
            d.mkdir(parents=True, exist_ok=True)

        self.engine = Path(config.run.engine)
        if not self.engine.exists():
            raise FileNotFoundError(
                f"engine binary {self.engine} not found — run `cargo build --release` first"
            )

        self.spec = spec_for(
            config.game.variant, config.game.encoding_slots, config.game.rules_file
        )
        self.rng = np.random.default_rng(config.run.seed)
        #: The six lane relabellings, or ``None``. Built once from the engine — never in
        #: Python (``CLAUDE.md``: one encoder, and a permutation table is a reading of it).
        self.augment = (
            LaneAugmenter.from_engine(
                config.game.variant, config.game.encoding_slots, config.game.rules_file
            )
            if config.train.lane_augment
            else None
        )
        self.buffer = ReplayBuffer(
            max_generations=config.train.buffer_generations,
            max_samples=config.train.buffer_samples,
            stride=config.train.sample_stride,
            threads=config.run.threads,
            augment=self.augment,
        )
        self.history: list[dict] = []
        self.generation = 0
        self.best = self.checkpoints / "best.d52nn"
        self.optimizer_state = self.checkpoints / "optimizer.pt"
        #: Samples carved off generation 1's shard and never trained on. ``None`` when
        #: ``train.holdout_samples`` is 0, or before generation 1 has been played.
        self.holdout: Generation | None = None
        #: **High-water mark** per reference opponent — the best score any promoted
        #: checkpoint has managed, not the incumbent's current one.
        #:
        #: Measuring against the incumbent would let the run ratchet downwards: a candidate
        #: that gives up `reference_tolerance − ε` passes, becomes the new baseline, and the
        #: next one gives up as much again. Five generations of that is a collapse made of
        #: individually-legal steps, which is `FINDINGS.md` F3.6 in slow motion. Against a
        #: high-water mark the tolerance is a total budget rather than a per-generation one.
        self.reference_best: dict[str, float] = {}
        self.refusals = 0
        #: Best-response mode, or ``None`` for ordinary self-play — ``PLAN.md`` §6a.
        self.br = config.br if config.br.opponent else None
        #: Best exploitability found so far, on the same high-water-mark principle as
        #: ``reference_best`` and for the same reason: promoting on "better than last
        #: generation" lets a run ratchet backwards one legal step at a time.
        #:
        #: Starts at 0.0 rather than −∞, which is a real assertion and not a placeholder. A
        #: warm start from σ itself begins at ε̂ = 0 by construction, and a *negative* ε̂
        #: means the candidate lost to σ — worse than the strategy it started from, and never
        #: something to carry forward as the run's best.
        self.best_epsilon = 0.0
        #: The checkpoint that achieved :attr:`best_epsilon`. Separate from ``best.d52nn``
        #: because in a best-response run those are two different jobs — see the promotion
        #: block. This is the one the final measurement should be run against.
        self.most_exploitative = self.checkpoints / "most-exploitative.d52nn"

        if resume and self.log_path.exists():
            self.history = [json.loads(line) for line in self.log_path.read_text().splitlines() if line.strip()]
            self.generation = max((h["generation"] for h in self.history), default=0)
            say(f"resuming {run_dir} at generation {self.generation}")
            # Refill the window from disk. Without this the first generation after a resume
            # trains on one shard, which is exactly the narrow-buffer failure the window
            # exists to prevent — and it would be invisible in the readout.
            recent = [h for h in self.history[-config.train.buffer_generations :]]
            for h in recent:
                shard = self.shards / f"gen{h['generation']:03d}.d52sp"
                if shard.exists():
                    self._replay_into_buffer(shard, h["generation"])
            if self.buffer.generations:
                say(f"  refilled the buffer with {self.buffer.samples:,} samples from disk")
            # The holdout is derived from `train.holdout_generation`'s shard, so it survives
            # a resume without being stored — but only if that shard is still on disk, and
            # after a few generations it is no longer in the window that was just refilled.
            self._rebuild_holdout()
            # A warm-started run's veto baseline is the checkpoint it started from, which
            # is in `baseline.json` and in no history record.
            if self.baseline_path.exists():
                stored = json.loads(self.baseline_path.read_text()).get("reference", {})
                for name, score in stored.items():
                    self.reference_best[name] = max(
                        self.reference_best.get(name, float(score)), float(score)
                    )
            # The veto needs the incumbent's reference scores; the last promoted generation
            # is where they are. Without this a resumed run would promote its first
            # candidate unconditionally, which is the hole the veto exists to close.
            for h in self.history:
                if h.get("promoted"):
                    for name, score in h.get("benchmarks", {}).items():
                        self.reference_best[name] = max(
                            self.reference_best.get(name, float(score)), float(score)
                        )
        if not resume:
            if init_from is not None:
                self._warm_start(Path(init_from))
            used = dict(config.as_dict())
            used["init_from"] = str(init_from) if init_from is not None else None
            (run_dir / "train.toml.used").write_text(json.dumps(used, indent=2))
        else:
            self._record_config_change()

        self.trainer = Trainer(config, self.spec, self.best if self.best.exists() else None)
        if not self.best.exists():
            self.trainer.save(self.best)
            say(f"initialised {self.best} — {sum(p.numel() for p in self.trainer.model.parameters()):,} parameters")
        if resume and self.trainer.load_optimizer(self.optimizer_state):
            say(f"  restored the optimiser moments from {self.optimizer_state}")

        # A warm start begins with an incumbent that has no history, so the reference panel
        # has no high-water mark to veto against and the first candidate would be promoted
        # on the mirror match alone. Measuring the incumbent once closes that, and it is
        # also the row every later generation's reference column is read against.
        #
        # `or self.br`: a best-response run has an empty panel by design, but it has a
        # baseline worth more than the panel's — σ itself. When the run warm-starts from σ
        # that measurement is a parity check, and the only moment at which a non-zero ε̂ can
        # be read as a wiring bug rather than as a result.
        if init_from is not None and not resume and (self.config.gate.reference or self.br):
            self._measure_baseline(Path(init_from))

    def _record_config_change(self) -> None:
        """On a resume with a different config, record the new one beside the old.

        ``--resume`` re-reads the TOML, so a run can change shape halfway through — and
        this one did, at generation 2. ``CLAUDE.md``: an unreproducible finding is not a
        finding, and a run directory whose ``train.toml.used`` describes only the first
        generation cannot say what produced the rest. The original is never overwritten;
        each change is stamped with the generation it takes effect from.
        """
        recorded = sorted(self.run_dir.glob("train.toml.used*"))
        current = dict(self.config.as_dict())
        if recorded:
            previous = json.loads(recorded[-1].read_text())
            if {k: v for k, v in previous.items() if k != "init_from"} == current:
                return
        path = self.run_dir / f"train.toml.used.from-gen{self.generation + 1:03d}"
        path.write_text(json.dumps(current, indent=2))
        say(f"  config changed since this run started — recorded as {path.name}")

    # ---------------------------------------------------------------- warm start --

    def _warm_start(self, checkpoint: Path) -> None:
        """Begin the run from an existing checkpoint instead of from a random init.

        The incumbent is a file, so this is a copy — but a checked one. A checkpoint whose
        trunk does not match ``[net]`` would load anyway (the shape comes from the
        checkpoint, which is the only thing that can be right about it) and the config's
        ``blocks``/``width`` would silently mean nothing, which is precisely the class of
        quiet mismatch the layout hashes exist to prevent elsewhere.
        """
        from ..nn.checkpoint import read_checkpoint

        if not checkpoint.exists():
            raise FileNotFoundError(f"--init-from {checkpoint} does not exist")
        ckpt = read_checkpoint(checkpoint)
        ckpt.check_against(self.spec)  # variant, encoding_slots, both layout hashes
        net = self.config.net
        if ckpt.arch != net.arch:
            # Checked before the trunk sizes because it is the more fundamental mismatch and
            # the more confusing one: `128 × 6` describes both architectures, so a size-only
            # message would look like the shapes agreed when they share no tensor at all.
            raise ValueError(
                f"--init-from {checkpoint} is a {ckpt.arch!r} network but [net] asks for "
                f"{net.arch!r}. The two share no tensor names, so there is nothing to carry "
                f"over — a change of architecture is a from-scratch run by construction."
            )
        have = (ckpt.width, ckpt.blocks, ckpt.value_hidden)
        want = (net.width, net.blocks, net.value_hidden)
        if have != want:
            raise ValueError(
                f"--init-from {checkpoint} is width={ckpt.width} blocks={ckpt.blocks} "
                f"value_hidden={ckpt.value_hidden}, but [net] asks for width={net.width} "
                f"blocks={net.blocks} value_hidden={net.value_hidden}. The checkpoint would "
                f"win and [net] would silently mean nothing — change one of them."
            )
        shutil.copyfile(checkpoint, self.best)
        say(f"warm start from {checkpoint} — {ckpt.width}×{ckpt.blocks} trunk, kept as the incumbent")

    def _measure_baseline(self, checkpoint: Path) -> None:
        """Score the warm-start checkpoint on the reference panel, once, before generation 1."""
        if self.br:
            # `PLAN.md` §6a. The panel is not what a best-response run wants to know before
            # it starts — σ is. And when the run warm-starts from σ itself, this is a genuine
            # control rather than a formality: the learner *is* σ at this point, so a
            # correctly wired measurement must come back at ε̂ ≈ 0. Anything else means the
            # two sides are not playing the same strategy and the run is measuring its own
            # plumbing.
            say(f"  scoring the starting checkpoint against σ ({self.br.games} games)")
            m = self.play_match(
                f"netmcts:{self.best}@{self.br.sims}", self.br.opponent, self.br.games
            )
            epsilon = 2.0 * (m.score - 0.5)
            say(f"  baseline    vs σ {m} · ε̂ {epsilon:+.4f} ± {2.0 * m.ci95:.4f}")
            # Seeded with the warm start so the high-water mark always names a real file. If
            # no generation ever beats ε̂ = 0, the most exploitative response found *is* the
            # starting checkpoint, and the final measurement should say so rather than fall
            # back to whatever the last generation happened to leave behind.
            shutil.copyfile(self.best, self.most_exploitative)
            if abs(epsilon) > 4.0 * m.ci95 + 0.02:
                say(
                    f"  ⚠️  the starting checkpoint is not at parity with σ (ε̂ {epsilon:+.4f}). "
                    "That is expected if --init-from is not σ itself, and a wiring bug if it is."
                )
            self.baseline_path.write_text(
                json.dumps(
                    {
                        "init_from": str(checkpoint),
                        "sigma": self.br.opponent,
                        "sigma_sims": self.br.sims,
                        "baseline_score": m.score,
                        "baseline_epsilon": epsilon,
                        "baseline_epsilon_ci95": 2.0 * m.ci95,
                    },
                    indent=2,
                )
            )
            return
        say(f"  scoring the starting checkpoint on the reference panel ({self.config.gate.reference_games} games each)")
        scores = self.reference_scores(self.best)
        for name, score in scores.items():
            self.reference_best[name] = max(self.reference_best.get(name, score), score)
        self.baseline_path.write_text(
            json.dumps({"init_from": str(checkpoint), "reference": scores}, indent=2)
        )
        say("  baseline    " + " · ".join(f"vs {n} {s:.3f}" for n, s in scores.items()))

    # ------------------------------------------------------------------- holdout --

    def _check_seat_filter(self, gen: Generation) -> None:
        """Assert the extension actually dropped σ's decisions — ``PLAN.md`` §6a.

        **This exists because it failed silently once.** The rules live in Rust and reach
        Python through a PyO3 extension that is built by a *separate* step (``maturin
        develop``), so ``cargo build`` + ``cargo test`` can both be green while the trainer
        is running months-old replay code. That is what happened on 2026-09-12: the engine
        had the seat filter, every Rust test passed, and the trainer spent two generations
        fitting its value head to σ's positions as well as its own.

        Nothing crashed, and nothing could have. σ's samples carry ``policy_target = 0``, so
        the policy loss masked them correctly; only the *value* head saw them, and it simply
        learned a blend of "how good is this for me against σ" and "how good is this for σ
        against me". The value channel is the only route by which this run learns to exploit
        anything, so the one mechanism the experiment depends on was quietly averaged away.
        ε̂ read −0.037 then −0.073, which looks exactly like a real finding.

        The check is arithmetic rather than a version comparison: a best-response shard's
        kept samples must be well under the decisions it holds, because the learner owns
        about half of them and ``sample_stride`` thins from there. A stale extension returns
        every decision and trips this immediately.
        """
        kept, stride = gen.samples, self.config.train.sample_stride
        shard_decisions = gen.recorded_samples
        # The learner owns ~half the decisions; anything above 70% of them means no seat
        # filtering happened at all. Deliberately loose — a tripwire for a stale build, not a
        # unit test, and the Rust suite already pins the exact count.
        ceiling = 0.70 / max(stride, 1)
        if shard_decisions and kept > ceiling * shard_decisions:
            raise RuntimeError(
                f"best-response mode is on, but the replay kept {kept:,} of "
                f"{shard_decisions:,} decisions ({kept / shard_decisions:.0%}) — the learner "
                f"owns about half of them, so σ's are not being filtered out.\n"
                f"The PyO3 extension is almost certainly stale: run\n"
                f"    .venv/bin/maturin develop --release\n"
                f"`cargo test` does not cover this path — see PLAN.md §6a."
            )
        say(f"  seat filter {kept:,} learner samples kept (stride {stride}) — σ's decisions dropped")

    def _replay_into_buffer(self, path: Path, generation: int) -> Generation:
        """Replay a shard into the training buffer, carving the fixed holdout off the front
        of generation 1's.

        The carve happens on the way in, on every path into the buffer — the live one and
        the refill after a ``--resume`` — so a holdout sample cannot reach a gradient step
        by a back door. That is the whole value of the number: it is only a held-out score
        if it was never trained on, and "it was held out except after a restart" is not a
        distinction anyone would notice in a log file.
        """
        cfg = self.config.train
        want = cfg.holdout_samples
        if want <= 0 or generation != cfg.holdout_generation:
            gen = self.buffer.add(path, generation)
            if self.br:
                self._check_seat_filter(gen)
            return gen

        full = load_generation(path, generation, stride=cfg.sample_stride, threads=self.config.run.threads)
        if self.br:
            self._check_seat_filter(full)
        keep = min(want, full.samples // 2)  # never hold out more than half a generation
        if keep < want:
            say(f"  holdout     {full.samples:,} samples in the shard; holding out {keep:,} rather than {want:,}")
        self.holdout = full.slice(0, keep)
        return self.buffer.append(full.slice(keep, full.samples))

    def _rebuild_holdout(self) -> None:
        """Re-derive the holdout after a resume. Deterministic — it is a prefix of a shard
        that is still on disk — so nothing about it needs storing."""
        cfg = self.config.train
        if cfg.holdout_samples <= 0 or self.holdout is not None:
            return
        at = cfg.holdout_generation
        shard = self.shards / f"gen{at:03d}.d52sp"
        if not shard.exists():
            # Two different situations, and the message says which: the run has not reached
            # the holdout generation yet (normal, and it will be carved on the way past), or
            # the shard is gone (the score is lost for good).
            if self.generation < at:
                say(f"  holdout     will be carved from generation {at}, not yet played")
            else:
                say(f"  no {shard.name} on disk — the held-out score is unavailable for this run")
            return
        full = load_generation(shard, at, stride=cfg.sample_stride, threads=self.config.run.threads)
        self.holdout = full.slice(0, min(cfg.holdout_samples, full.samples // 2))
        say(f"  rebuilt the {self.holdout.samples:,}-sample holdout from {shard.name}")

    # ------------------------------------------------------------- engine calls --

    def _engine_args(self, *args: str) -> list[str]:
        out = [str(self.engine), *args, *self.config.game.cli_flags()]
        if self.config.run.threads:
            out += ["--threads", str(self.config.run.threads)]
        return out

    def selfplay(self, generation: int) -> tuple[Path, dict]:
        """Run one generation of self-play, streaming its progress to our stderr."""
        out = self.shards / f"gen{generation:03d}.d52sp"
        seed = self.config.run.seed + generation * self.config.selfplay.games
        args = self._engine_args(
            "selfplay",
            "--checkpoint", str(self.best),
            "--out", str(out),
            "--seed", str(seed),
            "--generation", str(generation),
            *self.config.selfplay.cli_flags(),
        )
        if self.br:
            # Best-response mode (`PLAN.md` §6a). σ plays its evaluation build — no root
            # noise, most-visited move — because it is a fixed strategy being measured, not a
            # player being trained. The learner takes P0 on even games and P1 on odd, which
            # is what makes `ε̂ = 2·(w − 0.5)` exact rather than an approximation carrying the
            # first-player advantage.
            args += ["--opponent", self.br.opponent]
        if self.config.run.eval_batch > 1:
            # ⚠️ **Self-play only, and that is a measurement rather than an oversight.**
            # Batching a *match* is a regression: measured on the 8-core laptop over a
            # 300-game gate between two lane nets at 256 sims, `--eval-batch 64` took
            # 401.2 s against 373.5 s unbatched — 7% slower, for identical scores. A gate
            # splits its in-flight games between two checkpoints, so it reaches only half
            # self-play's batch, and at that width the trunk saving no longer covers
            # interleaving 37 live search trees per worker. `FINDINGS.md` F4.8.
            args += ["--eval-batch", str(self.config.run.eval_batch)]
        started = time.perf_counter()
        # Progress goes to the engine's stderr and straight through to ours, so the user
        # watching the run sees games/sec and an ETA while it happens.
        result = subprocess.run(args, stdout=subprocess.PIPE, text=True)
        if result.returncode < 0:
            # Killed by a signal, which on a terminal means the Ctrl-C was meant for the
            # whole run rather than for the engine — so it surfaces as an interrupt here
            # instead of as "self-play failed", which would read like a bug.
            raise KeyboardInterrupt
        if result.returncode != 0:
            raise RuntimeError(f"self-play failed ({result.returncode}): {' '.join(args)}")
        summary = _parse_selfplay(result.stdout)
        summary["seconds"] = time.perf_counter() - started
        summary["seed"] = seed
        return out, summary

    def play_match(self, a: str, b: str, games: int) -> MatchResult:
        args = self._engine_args("match", "--a", a, "--b", b, "--games", str(games), "--seed", "1")
        result = subprocess.run(args, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"match failed: {result.stderr.strip() or result.stdout.strip()}")
        score = _SCORE.search(result.stdout)
        wld = _WLD.search(result.stdout)
        if not score or not wld:
            raise RuntimeError(f"could not read a score out of:\n{result.stdout}")
        return MatchResult(
            score=float(score.group(1)),
            ci95=float(score.group(2)),
            wins=int(wld.group(1)),
            losses=int(wld.group(2)),
            draws=int(wld.group(3)),
        )

    # ------------------------------------------------------------------- the gate --

    def reference_games_for(self, opponent: str) -> int:
        """Games for one reference row this generation — see :meth:`GateSettings.games_for`.

        Read off the *high-water mark* rather than the incumbent's latest score, for the
        same reason the veto is: a row that has saturated and then slipped is a row the
        panel should still be watching at full size.
        """
        return self.config.gate.games_for(opponent, self.reference_best.get(opponent))

    def reference_scores(self, checkpoint: Path) -> dict[str, float]:
        """Score `checkpoint` against each fixed reference opponent.

        These are the opponents that will not cooperate with a stall, which is exactly why
        they are the veto rather than the readout. Rows that have saturated are re-run at a
        smaller size; the panel is a veto, and a veto only has to resolve a cliff.
        """
        gate = self.config.gate
        return {
            opponent: self.play_match(
                f"netmcts:{checkpoint}@{gate.sims}",
                opponent,
                self.reference_games_for(opponent),
            ).score
            for opponent in gate.reference
        }

    def judge(self, mirror: MatchResult, reference: dict[str, float]) -> tuple[bool, str]:
        """Decide whether to promote, and say why in one clause.

        Two tests, both of which must pass — see :class:`GateSettings`. Returning the reason
        rather than just the verdict is not decoration: "refused" with no reason is the state
        F3.6 spent three generations in.
        """
        gate = self.config.gate

        for name, score in reference.items():
            was = self.reference_best.get(name)
            if was is not None and score < was - gate.reference_tolerance:
                return (
                    False,
                    f"regressed vs {name}: {score:.3f} is more than "
                    f"{gate.reference_tolerance} below the best-ever {was:.3f}",
                )

        if mirror.decisive < gate.min_decisive:
            # The mirror abstains: too few games were decided to mean anything. The
            # reference panel has already had its say, so this is a pass on no objection.
            return True, f"mirror abstains ({mirror.decisive} decisive of {gate.games})"

        if mirror.decisive_score >= gate.threshold:
            return True, f"decisive score {mirror.decisive_score:.3f} ≥ {gate.threshold}"
        return False, f"decisive score {mirror.decisive_score:.3f} < {gate.threshold}"

    # -------------------------------------------------------------- one generation --

    def step(self) -> dict:
        self.generation += 1
        g = self.generation
        gate = self.config.gate
        started = time.perf_counter()
        say(f"\n── generation {g} " + "─" * 40)

        shard, sp = self.selfplay(g)
        say(
            f"  self-play   {sp['games']} games · {sp['games'] / max(sp['seconds'], 1e-9):.1f} g/s · "
            f"{_hms(sp['seconds'])} · {sp['samples']:,} decisions · "
            f"P0 {sp['p0']:.0f}% P1 {sp['p1']:.0f}% draw {sp['draw']:.0f}%"
        )

        gen = self._replay_into_buffer(shard, g)
        won, drew, lost = self.buffer.value_target_mix()
        say(
            f"  buffer      {self.buffer.samples:,} samples over {len(self.buffer.generations)} "
            f"generation(s), {self.buffer.nbytes / 1e6:.0f} MB · "
            f"value targets win {won:.0%} draw {drew:.0%} loss {lost:.0%}"
        )

        # Scaled to the buffer, not fixed: a constant step count is a different number of
        # passes over the data every time the window is a different size, and four passes
        # over a quarter-full buffer is how generation 1 of `runs/fourth` memorised its
        # shard. See `TrainSettings.epochs_per_generation`.
        steps = self.config.train.steps_for(self.buffer.samples)
        epochs = steps * self.config.train.batch_size / max(self.buffer.samples, 1)
        stats = self.trainer.fit(self.buffer, self.rng, steps, generation=g)
        views = f" ×{self.augment.count} lane views" if self.augment is not None else ""
        say(
            f"  train       {stats.steps} steps · {epochs:.2f} epochs{views} · lr {stats.lr:.2e} · "
            f"policy {stats.policy_first:.3f} → {stats.policy_last:.3f} "
            f"(mean {stats.policy_mean:.3f}) · value {stats.value_first:.3f} → {stats.value_last:.3f} "
            f"(mean {stats.value_mean:.3f}) · {_hms(stats.seconds)}"
        )

        # The value head is the half that plateaued in the first run (`PLAN.md` §4.2 change
        # 7), and the training-batch number could not say so unambiguously because the
        # window slides underneath it. This one is fixed and was never trained on.
        held = self.trainer.evaluate(self.holdout) if self.holdout is not None else None
        if held is not None:
            say(
                f"  held-out    {held.samples:,} samples · value MSE {held.value_mse:.4f} · "
                f"policy {held.policy_loss:.3f}"
            )

        candidate = self.checkpoints / f"gen{g:03d}.d52nn"
        self.trainer.save(candidate)

        # The reference panel runs on the *candidate*, before the decision. Measuring the
        # winner afterwards — which is what this used to do — makes the strongest signal
        # available a report rather than a check. `FINDINGS.md` F3.6.
        #
        # Skipped entirely in best-response mode: the panel exists to catch a self-play run
        # regressing against fixed opponents, and there σ *is* a fixed opponent, measured
        # every generation by the block below.
        reference = {} if self.br else self.reference_scores(candidate)
        if reference:
            say(
                "  reference   "
                + " · ".join(
                    f"vs {name} {score:.3f}/{self.reference_games_for(name)}g"
                    + (f" (best {self.reference_best[name]:.3f})" if name in self.reference_best else "")
                    for name, score in reference.items()
                )
            )

        if self.br:
            # `PLAN.md` §6a. Not a gate: against a frozen opponent there is no "better than
            # the incumbent" question, only "how far can this be pushed". ε̂ = 2·(w − 0.5),
            # exact because `ladder.rs` seat-balances the games and the game value cancels
            # out of the two seats' best responses.
            mirror = self.play_match(
                f"netmcts:{candidate}@{self.br.sims}", self.br.opponent, self.br.games
            )
            epsilon = 2.0 * (mirror.score - 0.5)
            # Twice the score's interval, because ε̂ is twice the score.
            epsilon_ci = 2.0 * mirror.ci95
            promoted = epsilon > self.best_epsilon
            why = (
                f"ε̂ {epsilon:+.4f} ± {epsilon_ci:.4f} vs best-ever {self.best_epsilon:+.4f}"
            )
            verdict = "NEW BEST" if promoted else "no record, still training"
            say(f"  exploit     candidate vs σ {mirror} · {why} → {verdict}")
            if promoted:
                self.best_epsilon = epsilon
        else:
            mirror = self.play_match(
                f"netmcts:{candidate}@{gate.sims}", f"netmcts:{self.best}@{gate.sims}", gate.games
            )
            promoted, why = self.judge(mirror, reference)
            verdict = "PROMOTED" if promoted else "REFUSED"
            say(f"  gate        candidate vs best {mirror} · {why} → {verdict}")

        if self.br:
            # **A best-response run always advances, and that is not the gate being lax.**
            #
            # The gate rolls back because in self-play a weak candidate becomes the next
            # generation's *teacher* — it generates the data everything after it learns from.
            # Against a frozen opponent that mechanism does not exist: the data comes from
            # playing σ, and a candidate at ε̂ = −0.03 is not poisoned, only not yet better.
            # Rolling it back would reset the weights to σ every generation, so the run would
            # re-fit from σ on a growing buffer instead of accumulating gradient steps — and,
            # worse, would keep generating self-play from σ's policy, which is exactly the
            # region the exploit is *not* in.
            #
            # So the two roles are split: `best.d52nn` is the live learner and always moves,
            # and `most-exploitative.d52nn` is the high-water mark that the run's headline
            # number is measured on.
            shutil.copyfile(candidate, self.best)
            if promoted:
                shutil.copyfile(candidate, self.most_exploitative)
            self.refusals = 0
        elif promoted:
            shutil.copyfile(candidate, self.best)
            for name, score in reference.items():
                self.reference_best[name] = max(self.reference_best.get(name, score), score)
            self.refusals = 0
        else:
            # The optimiser state stays; only the weights roll back. Reloading the model is
            # what stops a bad generation from becoming the next generation's teacher.
            self.trainer.model.load_tensors(_tensors_of(self.best))
            self.refusals += 1
            say(
                f"              incumbent kept — {self.refusals} consecutive refusal(s) of "
                f"{gate.max_consecutive_refusals}"
            )

        # The optimiser's moments are saved whether or not the candidate was promoted: a
        # refusal rolls back the weights and deliberately keeps the momentum.
        self.trainer.save_optimizer(self.optimizer_state)

        record = {
            "generation": g,
            "seconds": time.perf_counter() - started,
            "selfplay": sp,
            "buffer_samples": self.buffer.samples,
            "value_mix": {"win": won, "draw": drew, "loss": lost},
            "lr": stats.lr,
            "steps": stats.steps,
            "epochs": epochs,
            "policy_loss": stats.policy_mean,
            "value_loss": stats.value_mean,
            "holdout_samples": held.samples if held else 0,
            "holdout_policy_loss": held.policy_loss if held else None,
            "holdout_value_mse": held.value_mse if held else None,
            "gate_score": mirror.score,
            "gate_decisive_score": mirror.decisive_score,
            "gate_decisive_games": mirror.decisive,
            "gate_decisive_ci95": mirror.decisive_ci95,
            "gate_ci95": mirror.ci95,
            "gate_reason": why,
            "promoted": promoted,
            "refusals": self.refusals,
            # `PLAN.md` §6a. Present only in a best-response run, where `gate_score` above is
            # the candidate's score against σ rather than against the incumbent — so ε̂ is
            # recoverable from that alone, and is written out anyway because it is the number
            # the run exists to produce.
            **(
                {
                    "epsilon": 2.0 * (mirror.score - 0.5),
                    "epsilon_ci95": 2.0 * mirror.ci95,
                    "epsilon_best": self.best_epsilon,
                    "sigma": self.br.opponent,
                    "sigma_sims": self.br.sims,
                }
                if self.br
                else {}
            ),
            "benchmarks": {k: round(v, 4) for k, v in reference.items()},
            "checkpoint": str(candidate),
            "samples_kept": gen.samples,
        }
        with self.log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        self.history.append(record)
        return record

    def run(self) -> None:
        cfg = self.config.run
        cfg_gate = self.config.gate
        budget = cfg.hours * 3600.0
        started = time.perf_counter()
        say(
            f"run {self.run_dir} · {cfg.generations} generations max · budget {_hms(budget)} · "
            f"device {self.trainer.device} · config {self.config.source}"
        )
        durations: list[float] = []
        while self.generation < cfg.generations:
            elapsed = time.perf_counter() - started
            # Stop before a generation that would overrun, not after. A budget the user set
            # to fit an afternoon should be a bound, and a generation is ~10 minutes.
            projected = elapsed + (sum(durations) / len(durations) if durations else 0.0)
            if elapsed >= budget or projected > budget:
                say(
                    f"\nstopping at generation {self.generation} after {_hms(elapsed)} — "
                    f"another generation would not fit the {_hms(budget)} budget"
                )
                break
            try:
                record = self.step()
            except KeyboardInterrupt:
                print("\ninterrupted — the best checkpoint and the log are on disk", file=sys.stderr, flush=True)
                break
            durations.append(record["seconds"])
            say(f"  elapsed     {_hms(time.perf_counter() - started)} of {_hms(budget)}")
            if self.refusals >= cfg_gate.max_consecutive_refusals:
                # Not a crash and not success. The gate is doing its job and the loop is
                # not making progress, and the worst thing to do with that is keep going
                # quietly for another two hours.
                say(
                    f"\nstopping: {self.refusals} candidates in a row were refused. The "
                    f"incumbent is still the best checkpoint. Something upstream of the "
                    f"gate needs changing — look at the self-play draw rate and the "
                    f"reference line before spending more compute."
                )
                break
        self.summary()

    def summary(self) -> None:
        say("\n" + "═" * 56)
        say(f"best checkpoint: {self.best}")
        if not self.history:
            return
        say(
            f"{'gen':>4} {'draw%':>6} {'decisive':>16} {'promo':>6} {'policy':>8} {'value':>7} "
            f"{'held-out':>9}  reference"
        )
        for h in self.history:
            marks = " ".join(f"{k}={v:.3f}" for k, v in h.get("benchmarks", {}).items())
            decisive = h.get("gate_decisive_games", 0)
            score = h.get("gate_decisive_score")
            # Score and interval together: a gate whose interval straddles the threshold
            # did not decide anything, and F3.7 is three of those in a row.
            cell = f"{score:.3f}±{h.get('gate_decisive_ci95', 0.0):.3f}" if decisive else "—"
            mse = h.get("holdout_value_mse")
            say(
                f"{h['generation']:>4} {h['selfplay'].get('draw', 0):>5.0f}% "
                f"{cell:>16} {'yes' if h['promoted'] else 'no':>6} "
                f"{h['policy_loss']:>8.3f} {h['value_loss']:>7.3f} "
                f"{(f'{mse:.4f}' if mse is not None else '—'):>9}  {marks}"
            )
        say(
            "\nNext: the real measurement is the frozen ladder —\n"
            f"  {self.engine} ladder --agents random,greedy,flatmc:600,pimc:8x1,ismcts:800,"
            f"netmcts:{self.best}@{self.config.gate.sims} \\\n"
            f"      --games 400 --markdown {' '.join(self.config.game.cli_flags())}"
        )


def _tensors_of(path: Path) -> list:
    from ..nn.checkpoint import read_checkpoint

    return read_checkpoint(path).tensors


def _parse_selfplay(text: str) -> dict:
    """Pull the numbers out of `SelfPlayReport::report`."""
    out = {"games": 0, "samples": 0, "p0": 0.0, "p1": 0.0, "draw": 0.0, "decisions_per_game": 0.0}
    m = re.search(r"—\s*(\d+) games, (\d+) samples", text)
    if m:
        out["games"], out["samples"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"([0-9.]+) decisions/game · P0 ([0-9.]+)% P1 ([0-9.]+)% draw ([0-9.]+)%", text)
    if m:
        out["decisions_per_game"] = float(m.group(1))
        out["p0"], out["p1"], out["draw"] = (float(m.group(i)) for i in (2, 3, 4))
    return out


def run_loop(
    config: TrainConfig,
    run_dir: Path,
    *,
    resume: bool = False,
    init_from: str | Path | None = None,
) -> None:
    TrainingLoop(config, run_dir, resume=resume, init_from=init_from).run()
