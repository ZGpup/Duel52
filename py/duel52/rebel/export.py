"""A ReBeL value net as a ``.d52nn`` checkpoint, so the engine can play it.

``PLAN.md`` item 9. The trainer's own format is TorchScript (rebel's contract), which only
Python can run. The engine plays ``.d52nn`` files, and every measuring command — ``match``,
``ladder``, ``analyze``, ``play``, ``sandbox`` — takes an agent spec naming one. This writes
the PBS value net in that format, as the agent ``rebel:<path>``:

* the trunk and value head under the **AlphaZero tensor names**, so ``engine/src/nn`` runs
  them with the code that already runs every other checkpoint;
* the policy head, which ReBeL never reads, copied from ``model.init_from`` when it is an
  AlphaZero checkpoint of the same shape and zero otherwise — present only so the payload has
  the layout ``Arch::params`` names;
* the two belief projections, appended as ``w_self.weight`` and ``w_opp.weight``;
* ``learner=rebel`` and ``rebel_search=…`` in the header: the search the net was trained
  with, which the agent plays with unless its spec overrides a key.

The file round-trips: :func:`duel52.rebel.valuenet.build_duel52_net` with
``model.init_from`` naming it rebuilds the same PBS net, belief weights included.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from .valuenet import module_name


def search_line(env) -> str:
    """``engine/src/rebel.rs::SearchParams`` as a header value, from a config's ``[env]``."""
    sp = env.subgame_params
    return ",".join(
        [
            f"particles:{env.particles}",
            f"max_depth:{sp.max_depth}",
            f"num_iters:{sp.num_iters}",
            f"linear_update:{int(sp.linear_update)}",
            f"dcfr:{int(sp.dcfr)}",
            f"dcfr_alpha:{float(sp.dcfr_alpha)!r}",
            f"dcfr_beta:{float(sp.dcfr_beta)!r}",
            f"dcfr_gamma:{float(sp.dcfr_gamma)!r}",
            f"test_policy:{env.test_policy}",
            f"sample_leaf:{int(env.sample_leaf)}",
        ]
    )


def _shape(state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Architecture read off the weights themselves, so a TorchScript file needs no config."""
    if "trunk.lane_in.weight" in state:
        arch = "lane"
    elif "trunk.inp.weight" in state:
        arch = "mlp"
    else:
        raise ValueError("not a Duel 52 PBS value net: no trunk input layer (Leduc has no .d52nn)")
    blocks = len({m.group(1) for k in state if (m := re.match(r"trunk\.blocks\.(\d+)\.", k))})
    vh, width = state["value1.weight"].shape
    return {"arch": arch, "width": int(width), "blocks": blocks, "value_hidden": int(vh)}


def write_rebel_checkpoint(
    path: str | Path,
    state: Mapping[str, torch.Tensor] | torch.nn.Module,
    env,
    policy_from: Optional[str] = None,
) -> Path:
    """Write a PBS value net (a module or its ``state_dict``) to ``path`` as ``rebel:``-playable.

    ``env`` is the run config's ``[env]``: its ruleset and slot count fix the layout hashes,
    and its search becomes the ``rebel_search`` line. Written to a temporary file and renamed,
    so a reader never sees half a checkpoint.
    """
    from .. import _engine
    from ..nn.checkpoint import read_checkpoint, write_checkpoint
    from ..nn.model import NetConfig, build_net, lane_spec_for

    if isinstance(state, torch.nn.Module):
        state = state.state_dict()
    state = {k: v.detach().cpu().float() for k, v in state.items()}
    shape = _shape(state)
    spec = _engine.encoding_spec(encoding_slots=env.encoding_slots, rules_file=env.rules_file)
    cfg = NetConfig.from_spec(spec, **shape)
    lane = (
        lane_spec_for(encoding_slots=env.encoding_slots, rules_file=env.rules_file)
        if shape["arch"] == "lane"
        else None
    )
    az = build_net(cfg, lane)
    donor = {}
    if policy_from:
        ck = read_checkpoint(policy_from)
        if ck.arch == shape["arch"] and ck.width == shape["width"]:
            donor = ck.named()
    with torch.no_grad():
        for name in az.parameter_order():
            target = az._module_for(name)
            if name.startswith("policy"):
                # ReBeL never reads it. Keep the donor's when it fits, so the file is also a
                # sensible AlphaZero-shaped network; zero otherwise.
                src = donor.get(name)
                if src is not None and src.size == target.numel():
                    target.copy_(torch.as_tensor(src).view_as(target))
                else:
                    target.zero_()
                continue
            target.copy_(state[module_name(name)].view_as(target))
    extra = [("w_self.weight", state["w_self.weight"]), ("w_opp.weight", state["w_opp.weight"])]
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    write_checkpoint(tmp, model=az, spec=spec, learner="rebel", extra=extra, rebel_search=search_line(env))
    os.replace(tmp, path)
    return path


def export_run(run_dir: str | Path, epoch: Optional[int], out: Optional[str | Path]) -> Path:
    """``ckpt/epoch{N}.torchscript`` of a run (the last if ``epoch`` is None) as a ``.d52nn``."""
    from .config import load_config
    from .valuenet import load_torchscript

    run = Path(run_dir)
    cfg = load_config(run / "config.toml")
    if cfg.env.game != "duel52":
        raise SystemExit(f"{run} plays {cfg.env.game}; only Duel 52 runs have a .d52nn form")
    if epoch is None:
        eps = [int(p.stem[5:]) for p in (run / "ckpt").glob("epoch*.torchscript")]
        if not eps:
            raise SystemExit(f"no checkpoints in {run / 'ckpt'}")
        epoch = max(eps)
    ts = run / "ckpt" / f"epoch{epoch}.torchscript"
    out = Path(out) if out else run / "ckpt" / f"epoch{epoch}.d52nn"
    return write_rebel_checkpoint(out, load_torchscript(ts).state_dict(), cfg.env, cfg.model.init_from or None)
