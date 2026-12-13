"""ReBeL run configuration.

The keys and their nesting follow facebookresearch/rebel's ``conf/c02_selfplay/liars_sp.yaml``
on purpose, so that file reads as documentation for this one. What differs, and why:

* TOML, not YAML + hydra/omegaconf, like every other config in this repo.
* **Unknown keys are errors** and every default is written here. rebel's trainer reads keys the
  yaml never sets (``device``, ``train_policy``, ``load_checkpoint``...) and omegaconf 1.x
  silently answers ``None`` — a typo there is a silent default.
* ``seed = 0`` means seed 0. rebel's ``if cfg.seed:`` made 0 mean "unseeded".
* ``env.num_dice`` / ``env.num_faces`` become the Duel 52 ruleset (``env.rules_file``) and
  ``env.particles``: hidden states cannot be enumerated in Duel 52, so beliefs are K sampled
  hidden states per player (``sampling.py``).
* Dropped: ``selfplay.threads_per_gpu`` / ``models_per_gpu`` (no CUDA on the laptop),
  ``replay.alpha`` / ``beta`` / ``use_priority`` (rebel asserts ``use_priority`` is false),
  ``min_buffer_to_send`` (never read by rebel).
* Added: ``[eval]`` (the checkpoint match against AlphaZero), ``[analysis]`` (the end-of-run
  comparison document), ``[run]`` (wall clock, device, run name).
"""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional


class ConfigError(ValueError):
    pass


def _build(cls: type, raw: dict[str, Any], where: str) -> Any:
    """Construct dataclass ``cls`` from ``raw``, refusing unknown keys."""
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ConfigError(f"[{where}] unknown key(s): {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        f = known[name]
        sub = f.metadata.get("section")
        if sub is not None:
            if not isinstance(value, dict):
                raise ConfigError(f"[{where}.{name}] must be a table")
            kwargs[name] = _build(sub, value, f"{where}.{name}" if where else name)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _section(cls: type) -> Any:
    return field(default_factory=cls, metadata={"section": cls})


@dataclass(frozen=True)
class Optimizer:
    classname: str = "Adam"
    kwargs: dict = field(default_factory=lambda: {"lr": 3e-4})


@dataclass(frozen=True)
class SubgameParams:
    """rebel's ``SubgameSolvingParams``, same names."""

    #: Solver iterations per subgame. Also the range of the random stopping iteration.
    num_iters: int = 64
    #: Depth of the public tree, counted in **decisions** (forced nodes are skipped).
    max_depth: int = 1
    #: rebel defaults to fictitious play; only CFR is implemented here, so this must be true.
    use_cfr: bool = True
    #: Linear CFR: iteration t weighted ∝ t in regrets, the average strategy and root values.
    linear_update: bool = True
    #: Discounted CFR (Brown & Sandholm 2019); excludes ``linear_update``.
    dcfr: bool = False
    dcfr_alpha: float = 1.5
    dcfr_beta: float = 0.0
    dcfr_gamma: float = 2.0
    #: rebel FP-only knob; accepted for key parity, must stay false.
    optimistic: bool = False


@dataclass(frozen=True)
class Env:
    #: ``"duel52"`` or ``"leduc"`` (the validation game with exact exploitability).
    game: str = "duel52"
    rules_file: str = "configs/rules/canonical.toml"
    encoding_slots: int = 21
    #: K sampled hidden states per player at a search root. K² worlds per subgame.
    particles: int = 16
    #: rebel's exploration: per solve, a random seat plays uniformly with this probability.
    random_action_prob: float = 0.25
    #: Keep playing from the same solve while the true information set is still in its tree.
    sample_leaf: bool = True
    #: ``"uniform"``: every root samples hidden states uniformly among those consistent with
    #: what is known. ``"propagate"`` (Leduc only): rebel's exact belief propagation.
    belief_mode: str = "uniform"
    #: Test-time play (matches, analysis games): ``"sampled"`` acts with σ at a random
    #: iteration drawn ∝ t (rebel's safe test-time policy); ``"average"`` acts with the
    #: average strategy. Self-play always uses rebel's sampled iteration.
    test_policy: str = "sampled"
    subgame_params: SubgameParams = _section(SubgameParams)


@dataclass(frozen=True)
class Selfplay:
    #: Copy the trainer's weights to the actors every N epochs (and every epoch for the
    #: first 15, as rebel does).
    network_sync_epochs: int = 1
    #: Save the replay buffer every N epochs (0 = never).
    dump_dataset_every_epochs: int = 0
    #: Actor processes. rebel: data-generation threads.
    cpu_gen_threads: int = 6
    #: Solves an actor buffers before writing a shard.
    solves_per_shard: int = 64


@dataclass(frozen=True)
class Model:
    #: ``"lane"`` / ``"mlp"`` (Duel 52 trunks, from ``init_from`` or fresh) or ``"toy"``.
    name: str = "lane"
    #: A ``.d52nn`` checkpoint whose trunk and value head initialise the PBS value net.
    #: Empty = random init with ``width`` / ``blocks`` / ``value_hidden``.
    init_from: str = ""
    width: int = 128
    blocks: int = 3
    value_hidden: int = 128


@dataclass(frozen=True)
class Data:
    #: Examples per "epoch". As in rebel, an epoch is a fixed number of gradient steps
    #: (``train_epoch_size // train_batch_size``), not a pass over the data. One example is
    #: one solve: the root rows of both players with their target values.
    train_epoch_size: int = 1024
    train_batch_size: int = 32


@dataclass(frozen=True)
class Replay:
    capacity: int = 60000
    #: Accepted for parity with rebel; batches are built synchronously here.
    prefetch: int = 8


@dataclass(frozen=True)
class Eval:
    #: The AlphaZero agent each checkpoint plays. Empty disables the match.
    opponent: str = "netmcts:models/duel52-split-az-32c24h.d52nn@256"
    #: Games per checkpoint, seat-paired on deals (rounded up to even).
    games: int = 32
    #: Games for the final checkpoint.
    final_games: int = 100
    #: Background processes for the checkpoint match.
    workers: int = 2
    #: First deal seed of every checkpoint match: the same deals for every checkpoint, so
    #: the curve compares checkpoints rather than deals.
    seed: int = 700000001
    #: Evaluate every N-th checkpoint (1 = every checkpoint).
    every_checkpoints: int = 1
    #: [ASSUMED] A second, weaker opponent played at every checkpoint so progress is visible
    #: while the AlphaZero score is pinned near zero: an untrained depth-1 ReBeL (AlphaZero's
    #: value head, one-decision lookahead) beats ismcts:200 5-3 and loses 0-8 to AlphaZero's
    #: raw policy (measured 2026-12-11). Empty disables.
    progress_opponent: str = "ismcts:200"
    progress_games: int = 16


@dataclass(frozen=True)
class Analysis:
    #: Dataset directory under ``analysis/``; every run of a sweep writes into the same one.
    dataset: str = "rebel-sweep"
    #: ReBeL self-play games for the corpus (rounded up to even). 0 disables.
    games: int = 200
    first_seed: int = 900000001
    #: Column name in the document. Empty = ``rebel-<run name>``.
    name: str = ""


@dataclass(frozen=True)
class Run:
    #: Wall-clock budget for training (eval and analysis after it are extra).
    hours: float = 2.0
    #: Trainer device: ``auto`` (MPS if available), ``cpu``, ``mps``, ``cuda``.
    device: str = "auto"
    #: Name used in logs and analysis column names. Empty = the run directory's name.
    name: str = ""
    #: Write ``ckpt/epoch{N}.ckpt`` + ``.torchscript`` every N epochs (rebel: 10).
    checkpoint_every: int = 10
    #: Seconds between "still alive" lines when the trainer is waiting on data.
    heartbeat_secs: float = 120.0


@dataclass(frozen=True)
class RebelConfig:
    seed: int = 1
    decrease_lr_every: int = 400
    decrease_lr_times: int = 2
    grad_clip: float = 5.0
    #: Exact exploitability (Leduc) every ``exploit_every`` epochs from the TorchScript file.
    exploit: bool = True
    exploit_every: int = 20
    train_gen_ratio: float = 4.0
    loss: str = "huber"
    max_epochs: int = 10000
    create_validation_set_every: int = 100
    task: str = "selfplay"
    optimizer: Optimizer = _section(Optimizer)
    env: Env = _section(Env)
    selfplay: Selfplay = _section(Selfplay)
    model: Model = _section(Model)
    data: Data = _section(Data)
    replay: Replay = _section(Replay)
    eval: Eval = _section(Eval)
    analysis: Analysis = _section(Analysis)
    run: Run = _section(Run)

    def validate(self) -> "RebelConfig":
        sp = self.env.subgame_params
        if not sp.use_cfr:
            raise ConfigError(
                "env.subgame_params.use_cfr = false asks for fictitious play, which is not "
                "implemented; rebel's README runs with use_cfr=true"
            )
        if sp.optimistic:
            raise ConfigError("optimistic is an FP-only option")
        if sp.dcfr and sp.linear_update:
            raise ConfigError("dcfr and linear_update are exclusive (rebel asserts the same)")
        if sp.num_iters < 1 or sp.max_depth < 1:
            raise ConfigError("num_iters and max_depth must be at least 1")
        if self.env.game not in ("duel52", "leduc"):
            raise ConfigError(f"env.game must be duel52 or leduc, not {self.env.game!r}")
        if self.env.belief_mode not in ("uniform", "propagate"):
            raise ConfigError("env.belief_mode must be uniform or propagate")
        if self.env.belief_mode == "propagate" and self.env.game != "leduc":
            raise ConfigError("belief_mode = propagate is implemented for Leduc only")
        if self.env.test_policy not in ("sampled", "average"):
            raise ConfigError("env.test_policy must be sampled or average")
        if self.env.particles < 1:
            raise ConfigError("env.particles must be at least 1")
        if self.loss not in ("huber", "mse"):
            raise ConfigError("loss must be huber or mse")
        if self.data.train_batch_size < 1 or self.data.train_epoch_size < self.data.train_batch_size:
            raise ConfigError("data.train_epoch_size must be at least one batch")
        if self.optimizer.classname not in ("Adam", "AdamW", "SGD"):
            raise ConfigError("optimizer.classname must be Adam, AdamW or SGD")
        return self

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def load_config(path: str | Path, overrides: Optional[dict[str, Any]] = None) -> RebelConfig:
    """Read a run config, apply dotted ``overrides`` (``{"env.particles": 32}``), validate."""
    raw = tomllib.loads(Path(path).read_text())
    for dotted, value in (overrides or {}).items():
        node = raw
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return _build(RebelConfig, raw, "").validate()


def dump_toml(cfg: RebelConfig) -> str:
    """The resolved config as TOML — written into every run directory."""

    def emit(prefix: str, obj: Any, out: list[str]) -> None:
        scalars, tables = [], []
        for f in fields(obj):
            v = getattr(obj, f.name)
            (tables if dataclasses.is_dataclass(v) else scalars).append((f.name, v))
        if prefix:
            out.append(f"\n[{prefix}]")
        for k, v in scalars:
            out.append(f"{k} = {_toml_value(v)}")
        for k, v in tables:
            emit(f"{prefix}.{k}" if prefix else k, v, out)

    out: list[str] = ["# Resolved ReBeL config (every default written out)."]
    emit("", cfg, out)
    return "\n".join(out) + "\n"


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"cannot write {v!r} as TOML")
