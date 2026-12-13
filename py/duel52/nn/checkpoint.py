"""The ``.d52nn`` checkpoint format, read and written with the standard library.

The format, from ``PHASE3_STEP1.md`` §1.4 — ``engine/src/nn/weights.rs`` is the other half::

    magic        6 bytes   b"D52NN\\0"
    version      u16 LE
    header_len   u32 LE
    header       UTF-8, newline-delimited key=value, in this fixed key order:
                     obs_dim, action_dim, width, blocks, value_hidden,
                     obs_layout_hash, action_layout_hash, param_order
    payload      for each name in param_order: a little-endian f32 array,
                 its length implied by the architecture

Why not ONNX or safetensors
---------------------------

ONNX pulls a large C++ dependency into the engine for a five-layer MLP. safetensors needs a
JSON parser on the Rust side, and ``engine`` has no dependencies by design (see the workspace
``Cargo.toml``). This is ~100 lines per side, and it costs no new pip dependency either:
:mod:`struct` and ``numpy.tobytes()`` are enough.

Why the header carries hashes
-----------------------------

Silent layout drift between the function that was trained and the function that is evaluated
does not crash anything — it produces an agent that is merely bad, at which point the natural
suspect is the training run and the real bug is a feature that moved three floats to the
left. ``obs_layout_hash`` and ``action_layout_hash`` make it a load error instead.

**Python never computes them.** They come from ``duel52.encoding_spec()``, which reads them
out of the engine; this module stamps what it is given. That is what makes the check
meaningful — two independent implementations of a hash can disagree about the hash, not just
about the layout.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "CHECKPOINT_MAGIC",
    "CHECKPOINT_VERSION",
    "Checkpoint",
    "read_checkpoint",
    "write_checkpoint",
]

CHECKPOINT_MAGIC = b"D52NN\0"
CHECKPOINT_VERSION = 1

#: Header keys every checkpoint has, in the order they are written. Fixed so the file is
#: byte-reproducible, and **required on read** — a file missing one of these is malformed.
HEADER_KEYS = (
    "obs_dim",
    "action_dim",
    "width",
    "blocks",
    "value_hidden",
    "obs_layout_hash",
    "action_layout_hash",
    "param_order",
)

#: Keys added by ``PLAN.md`` §4.2b, written after ``value_hidden`` and read back as optional.
#:
#: ⚠️ Optional is the whole point. split-az-third, split-az-fourth and split-az-fifth were written before ``arch``
#: existed, and ``CLAUDE.md``'s "all three still load" is a promise. A missing ``arch`` means
#: ``mlp``; ``lanes``/``lane_obs``/``lane_action`` appear only for ``lane``. Bumping
#: ``CHECKPOINT_VERSION`` would have been the obvious move and would have retired three
#: shipped checkpoints for nothing.
OPTIONAL_HEADER_KEYS = (
    "arch",
    "lanes",
    "lane_obs",
    "lane_action",
    "rules_name",
    "rules_hash",
    # ``PLAN.md`` item 8. Written only for an R-NaD checkpoint, so an AlphaZero checkpoint's
    # header is byte-identical to what it was before either existed.
    "value_head",
    "learner",
    # ``PLAN.md`` item 9. Written only for a ReBeL checkpoint (``learner=rebel``), whose
    # payload ends with the two belief projections ``w_self.weight`` and ``w_opp.weight``.
    "rebel_search",
)


@dataclass
class Checkpoint:
    """A parsed checkpoint: the header fields plus one flat ``float32`` array per tensor."""

    obs_dim: int
    action_dim: int
    width: int
    blocks: int
    value_hidden: int
    obs_layout_hash: str
    action_layout_hash: str
    param_order: list[str]
    tensors: list[np.ndarray]
    #: ``"mlp"`` or ``"lane"``. Defaults to ``"mlp"`` for checkpoints written before the key
    #: existed — see :data:`OPTIONAL_HEADER_KEYS`.
    arch: str = "mlp"
    lanes: int = 0
    lane_obs: int = 0
    lane_action: int = 0
    #: The ruleset this network was trained on (``MODULAR_RULES.md`` §6). ``None`` for a
    #: checkpoint written before the field existed, which can only mean the canonical rules.
    #:
    #: ⚠️ Deliberately **not** part of :meth:`check_against`. Generation 1 of every
    #: warm-started run loads a net trained under one ruleset to initialise training under
    #: another, and that is the mechanism that makes a rules experiment cost three hours
    #: rather than twenty-four. See :meth:`rules_note`.
    rules_name: str | None = None
    rules_hash: str | None = None
    #: ``"tanh"`` unless the header says ``value_head=linear`` (``PLAN.md`` item 8).
    value_head: str = "tanh"
    #: ``"rnad"`` for a checkpoint the R-NaD learner wrote, ``"rebel"`` for ReBeL's; ``None``
    #: for AlphaZero's.
    learner: str | None = None
    #: The search a ReBeL checkpoint was trained with, ``key:value,…``
    #: (``engine/src/rebel.rs::SearchParams``). ``None`` everywhere else.
    rebel_search: str | None = None

    def rules_note(self, spec: dict[str, Any]) -> str | None:
        """A one-line warning when this checkpoint was trained on a different game, or
        ``None`` when it agrees with ``spec`` (or predates the stamp)."""
        if self.rules_hash is None or self.rules_hash == spec.get("rules_hash"):
            return None
        return (
            f"checkpoint was trained on rules {self.rules_name}/{self.rules_hash} but this "
            f"run plays {spec.get('rules_name')}/{spec.get('rules_hash')} — expected for "
            f"generation 1 of a warm start, a bug at any later generation"
        )

    def named(self) -> dict[str, np.ndarray]:
        return dict(zip(self.param_order, self.tensors))

    def check_against(self, spec: dict[str, Any]) -> None:
        """Raise if this checkpoint does not match an engine encoding spec.

        The same four checks ``Weights::load`` makes on the Rust side. Doing them here too is
        not redundant: it catches the mismatch in the process that can explain it, rather
        than as a failure inside a CLI subprocess.
        """
        for field in ("obs_dim", "action_dim"):
            if getattr(self, field) != spec[field]:
                raise ValueError(
                    f"{field} is {getattr(self, field)} in the checkpoint but "
                    f"{spec[field]} in the engine — the checkpoint was built against a "
                    f"different encoder"
                )
        for field in ("obs_layout_hash", "action_layout_hash"):
            if getattr(self, field) != spec[field]:
                raise ValueError(
                    f"{field} is {getattr(self, field)} in the checkpoint but "
                    f"{spec[field]} in the engine — the layout moved since the checkpoint "
                    f"was written, so its weights no longer mean what they meant"
                )


def _header_text(
    *,
    obs_dim: int,
    action_dim: int,
    width: int,
    blocks: int,
    value_hidden: int,
    obs_layout_hash: str,
    action_layout_hash: str,
    param_order: list[str],
    arch: str = "mlp",
    lanes: int = 0,
    lane_obs: int = 0,
    lane_action: int = 0,
    rules_name: str | None = None,
    rules_hash: str | None = None,
    value_head: str = "tanh",
    learner: str | None = None,
    rebel_search: str | None = None,
) -> str:
    """The header, in ``Weights::header_string``'s exact key order.

    The order is not cosmetic: both sides write it and the file is byte-reproducible, so a
    key in the wrong place is a diff in every checkpoint.
    """
    values: dict[str, Any] = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "width": width,
        "blocks": blocks,
        "value_hidden": value_hidden,
        "arch": arch,
        "obs_layout_hash": obs_layout_hash,
        "action_layout_hash": action_layout_hash,
        "param_order": ",".join(param_order),
    }
    keys = ["obs_dim", "action_dim", "width", "blocks", "value_hidden", "arch"]
    if arch == "lane":
        values |= {"lanes": lanes, "lane_obs": lane_obs, "lane_action": lane_action}
        keys += ["lanes", "lane_obs", "lane_action"]
    # ``PLAN.md`` item 8, after the lane keys like ``Weights::header_string_with``. Both are
    # omitted at their defaults, so an AlphaZero checkpoint's header does not change.
    if value_head != "tanh":
        values["value_head"] = value_head
        keys += ["value_head"]
    if learner is not None:
        values["learner"] = learner
        keys += ["learner"]
    # ``Weights::header_string_full`` writes it straight after ``learner=rebel``.
    if rebel_search:
        values["rebel_search"] = rebel_search
        keys += ["rebel_search"]
    keys += ["obs_layout_hash", "action_layout_hash"]
    # Which game this network was trained on (``MODULAR_RULES.md`` §6). Written between the
    # layout hashes and ``param_order`` to match ``Weights::header_string`` exactly — both
    # sides write this file and it is byte-reproducible, so key order is part of the format.
    #
    # Omitted entirely when the caller has no ruleset to declare, which keeps a checkpoint
    # written by an older ``encoding_spec()`` byte-identical to what it was before.
    if rules_name is not None and rules_hash is not None:
        values |= {"rules_name": rules_name, "rules_hash": rules_hash}
        keys += ["rules_name", "rules_hash"]
    keys += ["param_order"]
    return "".join(f"{key}={values[key]}\n" for key in keys)


def write_checkpoint(
    path: str | Path,
    *,
    model: Any,
    spec: dict[str, Any],
    learner: str | None = None,
    extra: list[tuple[str, Any]] | None = None,
    rebel_search: str | None = None,
) -> Path:
    """Write ``model`` to ``path`` in the ``.d52nn`` format.

    ``spec`` is a ``duel52.encoding_spec()`` dict; its two hashes are stamped verbatim.
    ``learner`` names the learner that trained it when that is not AlphaZero (``"rnad"``,
    ``"rebel"``). ``extra`` appends named tensors after the model's own — ReBeL's two belief
    projections, which is the only use — and ``rebel_search`` is ReBeL's search line.
    """
    path = Path(path)
    param_order = model.parameter_order() + [name for name, _ in (extra or [])]
    tensors = model.tensors() + [t for _, t in (extra or [])]
    if len(tensors) != len(param_order):
        raise ValueError(
            f"the model has {len(tensors)} tensors but names {len(param_order)}"
        )

    arch = getattr(model.config, "arch", "mlp")
    header = _header_text(
        obs_dim=model.config.obs_dim,
        action_dim=model.config.action_dim,
        width=model.config.width,
        blocks=model.config.blocks,
        value_hidden=model.config.value_hidden,
        obs_layout_hash=spec["obs_layout_hash"],
        action_layout_hash=spec["action_layout_hash"],
        rules_name=spec.get("rules_name"),
        rules_hash=spec.get("rules_hash"),
        param_order=param_order,
        arch=arch,
        # Read off the module's own layers rather than recomputed here: they are the widths
        # the weights actually have, so a header and a payload cannot disagree.
        lanes=getattr(model, "lanes", 0),
        lane_obs=model.lane_in.in_features if arch == "lane" else 0,
        lane_action=model.policy_lane.out_features if arch == "lane" else 0,
        value_head=getattr(model.config, "value_head", "tanh"),
        learner=learner,
        rebel_search=rebel_search,
    ).encode("utf-8")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(CHECKPOINT_MAGIC)
        f.write(struct.pack("<H", CHECKPOINT_VERSION))
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        for tensor in tensors:
            # `ascontiguousarray` matters: a transposed view would write the same numbers in
            # a different order, which is precisely the transcription bug the parity test is
            # built to catch — better not to be able to make it here.
            flat = np.ascontiguousarray(
                np.asarray(tensor, dtype=np.float32).reshape(-1)
            )
            f.write(flat.tobytes())
    return path


def read_checkpoint(path: str | Path, *, arch: dict[str, int] | None = None) -> Checkpoint:
    """Parse a ``.d52nn`` file.

    ``arch`` is unused except as documentation of intent — tensor lengths are derived from
    the header's own architecture, so the payload cannot be misread as a different shape.
    """
    del arch  # the header is self-describing; the parameter exists to say so
    data = Path(path).read_bytes()
    if len(data) < 12:
        raise ValueError(f"{path}: truncated — not even a header")
    if data[:6] != CHECKPOINT_MAGIC:
        raise ValueError(f"{path}: not a .d52nn checkpoint (bad magic)")
    (version,) = struct.unpack_from("<H", data, 6)
    if version != CHECKPOINT_VERSION:
        raise ValueError(
            f"{path}: checkpoint format version {version}, this build reads "
            f"{CHECKPOINT_VERSION}"
        )
    (header_len,) = struct.unpack_from("<I", data, 8)
    header_end = 12 + header_len
    header = data[12:header_end].decode("utf-8")

    fields: dict[str, str] = {}
    for line in header.splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition("=")
        fields[key] = value
    missing = [k for k in HEADER_KEYS if k not in fields]
    if missing:
        raise ValueError(f"{path}: header is missing {', '.join(missing)}")

    arch = fields.get("arch", "mlp")
    if arch not in ("mlp", "lane"):
        raise ValueError(f"{path}: header arch={arch!r} is not one of 'mlp', 'lane'")
    lanes = int(fields.get("lanes", 0))
    lane_obs = int(fields.get("lane_obs", 0))
    lane_action = int(fields.get("lane_action", 0))
    value_head = fields.get("value_head", "tanh")
    if value_head not in ("tanh", "linear"):
        raise ValueError(f"{path}: header value_head={value_head!r} is not one of 'tanh', 'linear'")

    param_order = fields["param_order"].split(",")
    lengths = _tensor_lengths(
        param_order,
        obs_dim=int(fields["obs_dim"]),
        action_dim=int(fields["action_dim"]),
        width=int(fields["width"]),
        value_hidden=int(fields["value_hidden"]),
        lane_obs=lane_obs,
        global_obs=int(fields["obs_dim"]) - lanes * lane_obs,
        lane_action=lane_action,
        global_action=int(fields["action_dim"]) - lanes * lane_action,
    )
    payload = np.frombuffer(data, dtype="<f4", offset=header_end)
    if payload.size != sum(lengths):
        raise ValueError(
            f"{path}: payload holds {payload.size} floats but the architecture needs "
            f"{sum(lengths)}"
        )

    tensors: list[np.ndarray] = []
    at = 0
    for n in lengths:
        tensors.append(np.array(payload[at : at + n], dtype=np.float32))
        at += n

    return Checkpoint(
        obs_dim=int(fields["obs_dim"]),
        action_dim=int(fields["action_dim"]),
        width=int(fields["width"]),
        blocks=int(fields["blocks"]),
        value_hidden=int(fields["value_hidden"]),
        obs_layout_hash=fields["obs_layout_hash"],
        action_layout_hash=fields["action_layout_hash"],
        param_order=param_order,
        arch=arch,
        lanes=lanes,
        lane_obs=lane_obs,
        lane_action=lane_action,
        rules_name=fields.get("rules_name"),
        rules_hash=fields.get("rules_hash"),
        value_head=value_head,
        learner=fields.get("learner"),
        rebel_search=fields.get("rebel_search"),
        tensors=tensors,
    )


def _tensor_lengths(
    param_order: list[str],
    *,
    obs_dim: int,
    action_dim: int,
    width: int,
    value_hidden: int,
    lane_obs: int = 0,
    global_obs: int = 0,
    lane_action: int = 0,
    global_action: int = 0,
) -> list[int]:
    """Length of each tensor, from its name and the architecture.

    Mirrors ``Arch::params`` in ``engine/src/nn/weights.rs``. A name this does not recognise
    is an error rather than a guess: an unknown tensor means the two sides disagree about the
    architecture, and reading on would silently misalign everything after it.
    """
    lengths = []
    for name in param_order:
        if name == "in.weight":
            lengths.append(width * obs_dim)
        elif name == "lane_in.weight":
            lengths.append(width * lane_obs)
        elif name == "glob_in.weight":
            lengths.append(width * global_obs)
        elif name == "policy.weight":
            lengths.append(action_dim * width)
        elif name == "policy.bias":
            lengths.append(action_dim)
        elif name == "policy_lane.weight":
            lengths.append(lane_action * width)
        elif name == "policy_lane.bias":
            lengths.append(lane_action)
        elif name == "policy_glob.weight":
            lengths.append(global_action * width)
        elif name == "policy_glob.bias":
            lengths.append(global_action)
        elif name == "value1.weight":
            lengths.append(value_hidden * width)
        elif name == "value1.bias":
            lengths.append(value_hidden)
        elif name == "value2.weight":
            lengths.append(value_hidden)
        elif name == "value2.bias":
            lengths.append(1)
        elif name in ("w_self.weight", "w_opp.weight"):
            # ReBeL's belief projections (``PLAN.md`` item 9): width → value_hidden, like
            # ``value1.weight`` but with no bias.
            lengths.append(value_hidden * width)
        elif name.endswith((".fc1.weight", ".fc2.weight", ".fcm.weight")):
            lengths.append(width * width)
        elif name.endswith((".weight", ".bias")):
            # Every remaining tensor is width-shaped: the input bias, the LayerNorm affines,
            # and the residual blocks' linear biases.
            lengths.append(width)
        else:
            raise ValueError(f"unknown tensor name in param_order: {name!r}")
    return lengths
