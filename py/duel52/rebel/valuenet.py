"""The PBS value network.

ReBeL's value net maps a public belief state to a value for every information set in it. Duel
52's information sets cannot be listed, so this one scores **one information set at a time,
conditioned on a summary of the beliefs**:

    e      = trunk(obs)                     # the information set's observation, embedded
    s_self = Σ_r b_self(r) · e(r)           # the belief over *my* information sets
    s_opp  = Σ_r b_opp(r)  · e(r)           # the belief over the opponent's
    v      = tanh(value2(relu(value1(e) + W_s·s_self + W_o·s_opp)))

``trunk``, ``value1`` and ``value2`` are the AlphaZero network's own layers when
``model.init_from`` names a checkpoint, and ``W_s``, ``W_o`` start at zero — so before any
training the net **is** the AlphaZero value head (``test_value_equals_az_value_at_init``), and
training only has to learn what beliefs add.

The summary is a mean of *embeddings*, not the embedding of a mean observation: an average of
one-hot features is not an observation the trunk has ever seen.

Search calls the pieces separately so a CFR iteration costs almost nothing: ``embed`` and
``pre`` run once per leaf row per solve; each iteration runs only ``proj_self`` / ``proj_opp``
on one summary per public leaf and ``finish`` on the rows. All five are exported to
TorchScript, which is the checkpoint format (``ckpt/epoch{N}.torchscript``), as in rebel.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from ..nn.model import LN_EPS, LaneBlock, ResidualBlock


class LaneTrunk(nn.Module):
    """``Duel52LaneNet``'s trunk, ending at the lane-mean ``pooled`` features."""

    def __init__(self, lane_obs: torch.Tensor, global_obs: torch.Tensor, width: int, blocks: int):
        super().__init__()
        self.register_buffer("lane_obs", lane_obs.clone())
        self.register_buffer("global_obs", global_obs.clone())
        self.lane_in = nn.Linear(lane_obs.shape[1], width)
        self.glob_in = nn.Linear(global_obs.shape[0], width, bias=False)
        self.ln_in = nn.LayerNorm(width, eps=LN_EPS)
        self.blocks = nn.ModuleList([LaneBlock(width) for _ in range(blocks)])
        self.ln_out = nn.LayerNorm(width, eps=LN_EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        per_lane = x[:, self.lane_obs]
        h = self.lane_in(per_lane) + self.glob_in(x[:, self.global_obs]).unsqueeze(1)
        h = torch.relu(self.ln_in(h))
        for block in self.blocks:
            h = block(h)
        h = self.ln_out(h)
        return h.mean(dim=1)


class MlpTrunk(nn.Module):
    """``Duel52Net``'s flat trunk (``arch = "mlp"``), or a small toy-game trunk."""

    def __init__(self, obs_dim: int, width: int, blocks: int):
        super().__init__()
        self.inp = nn.Linear(obs_dim, width)
        self.ln_in = nn.LayerNorm(width, eps=LN_EPS)
        self.blocks = nn.ModuleList([ResidualBlock(width) for _ in range(blocks)])
        self.ln_out = nn.LayerNorm(width, eps=LN_EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.ln_in(self.inp(x)))
        for block in self.blocks:
            h = block(h)
        return self.ln_out(h)


class PBSValueNet(nn.Module):
    def __init__(self, trunk: nn.Module, width: int, value_hidden: int):
        super().__init__()
        self.trunk = trunk
        self.value1 = nn.Linear(width, value_hidden)
        self.w_self = nn.Linear(width, value_hidden, bias=False)
        self.w_opp = nn.Linear(width, value_hidden, bias=False)
        self.value2 = nn.Linear(value_hidden, 1)
        with torch.no_grad():
            self.w_self.weight.zero_()
            self.w_opp.weight.zero_()

    @torch.jit.export
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    @torch.jit.export
    def pre(self, e: torch.Tensor) -> torch.Tensor:
        return self.value1(e)

    @torch.jit.export
    def proj_self(self, s: torch.Tensor) -> torch.Tensor:
        return self.w_self(s)

    @torch.jit.export
    def proj_opp(self, s: torch.Tensor) -> torch.Tensor:
        return self.w_opp(s)

    @torch.jit.export
    def finish(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.value2(torch.relu(z))).squeeze(-1)

    def forward(self, x: torch.Tensor, s_self: torch.Tensor, s_opp: torch.Tensor) -> torch.Tensor:
        """Values for rows ``x`` given per-row summaries (already in embedding space)."""
        return self.finish(self.pre(self.embed(x)) + self.proj_self(s_self) + self.proj_opp(s_opp))


# ------------------------------------------------------------------------ building --


def module_name(checkpoint_name: str) -> str:
    """The :class:`PBSValueNet` parameter a ``.d52nn`` tensor name refers to.

    The checkpoint spells a block ``block0.`` where the module path is ``blocks.0.``, and the
    flat trunk's input layer ``in.`` where the module attribute is ``inp`` (``in`` is a
    Python keyword). Value-head and belief tensors sit on the net itself; everything else is
    the trunk's. :func:`checkpoint_name` is the inverse.
    """
    local = re.sub(r"^block(\d+)\.", r"blocks.\1.", checkpoint_name)
    local = re.sub(r"^in\.", "inp.", local)
    if local.startswith(("value", "w_self", "w_opp")):
        return local
    return f"trunk.{local}"


def checkpoint_name(module: str) -> str:
    """The ``.d52nn`` tensor name of a :class:`PBSValueNet` parameter — the inverse of
    :func:`module_name`."""
    local = module[len("trunk.") :] if module.startswith("trunk.") else module
    local = re.sub(r"^blocks\.(\d+)\.", r"block\1.", local)
    return re.sub(r"^inp\.", "in.", local)



def build_duel52_net(cfg_model, env, seed: int) -> tuple[PBSValueNet, dict]:
    """The PBS value net for Duel 52, warm-started from ``model.init_from`` when set.

    Returns the net and a description dict (architecture, source) for logs.
    """
    from .. import _engine
    from ..nn.checkpoint import read_checkpoint
    from ..nn.model import lane_spec_for

    spec = _engine.encoding_spec(encoding_slots=env.encoding_slots, rules_file=env.rules_file)
    torch.manual_seed(seed)
    if cfg_model.init_from:
        ck = read_checkpoint(cfg_model.init_from)
        ck.check_against(spec)
        arch, width, blocks, vh = ck.arch, ck.width, ck.blocks, ck.value_hidden
    else:
        ck = None
        arch, width, blocks, vh = (
            cfg_model.name,
            cfg_model.width,
            cfg_model.blocks,
            cfg_model.value_hidden,
        )
    if arch == "lane":
        ls = lane_spec_for(encoding_slots=env.encoding_slots, rules_file=env.rules_file)
        trunk: nn.Module = LaneTrunk(ls.lane_obs, ls.global_obs, width, blocks)
    elif arch == "mlp":
        trunk = MlpTrunk(spec["obs_dim"], width, blocks)
    else:
        raise ValueError(f"model {arch!r} is not a Duel 52 trunk")
    net = PBSValueNet(trunk, width, vh)
    if ck is not None:
        named = ck.named()
        own = dict(net.named_parameters())
        covered = set()
        with torch.no_grad():
            for name, flat in named.items():
                # The policy head has no counterpart here; everything else maps by name
                # (`module_name`). A ReBeL checkpoint (`learner=rebel`) also carries the two
                # belief projections, which then load too: warm-starting from a ReBeL
                # checkpoint keeps what its beliefs learned.
                target_name = module_name(name)
                if target_name in own:
                    t = own[target_name]
                    t.copy_(torch.as_tensor(flat, dtype=torch.float32).view_as(t))
                    covered.add(target_name)
        missing = [
            n for n in own if n not in covered and not n.startswith(("w_self", "w_opp"))
        ]
        if missing:
            raise ValueError(f"{cfg_model.init_from} does not provide {missing}")
    desc = {
        "arch": arch,
        "width": width,
        "blocks": blocks,
        "value_hidden": vh,
        "init_from": cfg_model.init_from or None,
        "params": sum(p.numel() for p in net.parameters()),
        "obs_dim": spec["obs_dim"],
        "rules_hash": spec.get("rules_hash"),
    }
    return net, desc


# ------------------------------------------------------------------- TorchScript --


def script(net: PBSValueNet) -> torch.jit.ScriptModule:
    """TorchScript the net. ``torch.jit`` is deprecated in torch 2.x in favour of
    ``torch.export``; it still works, and rebel's checkpoint contract is TorchScript, so the
    warning is silenced here and only here."""
    was_training = net.training
    net.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=DeprecationWarning)
        sm = torch.jit.script(net.cpu())
    net.train(was_training)
    return sm


def save_torchscript(net: PBSValueNet, path: str | Path, device: Optional[torch.device] = None) -> None:
    """Write ``net`` as TorchScript atomically (temp file + rename), then move it back."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    sm = script(net)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.jit.save(sm, str(tmp))
    tmp.replace(path)
    if device is not None:
        net.to(device)


def load_torchscript(path: str | Path) -> torch.jit.ScriptModule:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = torch.jit.load(str(path), map_location="cpu")
    m.eval()
    return m
