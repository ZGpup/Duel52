"""The Rust ReBeL search (``engine/src/rebel.rs``) against the Python one (``duel52.rebel``).

The engine plays a ReBeL checkpoint as ``rebel:<path>``, and the trainer still solves in
Python. These tests are what make the two one algorithm rather than two that agree on Leduc:

* **the same roots** — ``WorldSet.rebel_roots`` is what ``DuelAdapter.root`` calls, and on a
  split-deck ruleset it reproduces the ``WorldSet.product`` grid the adapter built before;
* **the same tree, index for index** — every array ``build_tree`` produces;
* **the same CFR** — average strategy, σ at the stopping iteration, and the root values and
  weights the trainer learns from, to float tolerance (Python's leaf net runs in float32
  under torch, Rust's in float32 by hand, and both accumulate CFR in float64);
* **the same net** — a PBS value net with nonzero belief weights, exported to ``.d52nn`` by
  ``duel52.rebel.export`` and read back by both sides.

Checked on canonical rules, on the shared-deck base game (where the prior is not uniform),
and on ``two-choose``, which uses the extended encoder layout, for both trunks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
RULES = ROOT / "configs" / "rules"
CANON = str(RULES / "canonical.toml")
BASE = str(RULES / "base.toml")
TWO_CHOOSE = str(RULES / "two-choose.toml")


def _game(rules: str, seed: int, steps: int):
    from duel52 import _engine

    g = _engine.Game(rules_file=rules, seed=seed, encoding_slots=21)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        if g.is_over:
            break
        g.apply_index(int(rng.integers(g.legal_action_count())))
    g.advance_forced()
    return g


def _net(rules: str, arch: str):
    from duel52.nn.model import lane_spec_for
    from duel52 import _engine
    from duel52.rebel.valuenet import LaneTrunk, MlpTrunk, PBSValueNet

    torch.manual_seed(3)
    if arch == "lane":
        ls = lane_spec_for(encoding_slots=21, rules_file=rules)
        trunk = LaneTrunk(ls.lane_obs, ls.global_obs, 16, 2)
    else:
        spec = _engine.encoding_spec(encoding_slots=21, rules_file=rules)
        trunk = MlpTrunk(spec["obs_dim"], 16, 2)
    net = PBSValueNet(trunk, 16, 8)
    with torch.no_grad():
        # Large enough that the belief summaries move the values visibly: a parity test that
        # passed with the projections at zero would not have tested them.
        net.w_self.weight.normal_(std=0.3)
        net.w_opp.weight.normal_(std=0.3)
    return net.eval()


def _export(tmp_path, rules: str, arch: str):
    from duel52.rebel.config import Env
    from duel52.rebel.export import write_rebel_checkpoint

    net = _net(rules, arch)
    path = tmp_path / f"{arch}-{Path(rules).stem}.d52nn"
    write_rebel_checkpoint(path, net, Env(rules_file=rules, encoding_slots=21, particles=3))
    return net, path


def _arr(d, key, dtype="<i8"):
    return np.frombuffer(d[key], dtype=dtype)


TREE_FIELDS = [
    "parent", "node", "encoded", "node_parent", "iset", "iset_node", "iset_rep",
    "iset_off", "iset_n", "ia_iset", "ia_action", "ia_of",
]

#: The leaf net is float32 on both sides, computed in different orders, so leaf values agree to
#: ~1e-7. Root values (a weighted mean) stay there. **Policies do not**: regret matching
#: divides small regrets by their sum, so near a tie it magnifies leaf noise, and the more
#: iterations, the more. Measured: perturbing *Python's own* leaf values by 1e-7 moves its
#: σ at iteration 64 by up to 0.06 — the same size as the Rust/Python gap there. So the solve
#: is compared at 12 iterations, where the gap is ≤ 2e-4, and an exact lane tie (the empty
#: board, under the lane-equivariant net) is avoided: there Python's three values are equal to
#: the bit and Rust's differ in the last one, and regret matching turns that into 0.02.
VALUE_TOL = 1e-5
POLICY_TOL = 1e-3


@pytest.mark.parametrize("arch", ["lane", "mlp"])
@pytest.mark.parametrize(
    "rules,seed,steps,depth",
    [
        (CANON, 1, 12, 1),
        (CANON, 5, 40, 2),
        (BASE, 2, 12, 1),
        (BASE, 7, 50, 2),
        (TWO_CHOOSE, 4, 30, 1),
    ],
)
def test_rust_and_python_solve_the_same_subgame(tmp_path, arch, rules, seed, steps, depth):
    from duel52 import _engine
    from duel52.rebel.config import SubgameParams
    from duel52.rebel.duel import DuelAdapter
    from duel52.rebel.search import Searcher
    from duel52.rebel.valuenet import script

    game = _game(rules, seed, steps)
    if game.is_over:
        pytest.skip("random play finished the game")
    net, path = _export(tmp_path, rules, arch)
    iters = 12
    ad = DuelAdapter(rules, 21)
    roots, prior = ad.root(ad.wrap(game, []), np.random.default_rng(seed), 3)

    # The Python solve draws t* first thing from its rng: draw the same one here.
    t_star = int(np.random.default_rng(99).integers(1, iters + 1))
    params = SubgameParams(num_iters=iters, max_depth=depth)
    py = Searcher(script(net), params).solve(roots, prior, np.random.default_rng(99))
    assert py.result.sampled_iter == t_star

    rs = _engine.rebel_solve(
        roots.ws, prior.astype("<f8").tobytes(), str(path), t_star,
        max_depth=depth, num_iters=iters, threads=2,
    )
    t = py.tree
    assert rs["n"] == t.n
    for f in TREE_FIELDS:
        assert np.array_equal(_arr(rs, f), np.asarray(getattr(t, f), dtype=np.int64)), f
    assert np.array_equal(_arr(rs, "level_start"), np.asarray(t.level_start, dtype=np.int64))
    assert np.array_equal(_arr(rs, "node_key", "<u8"), t.node_key.astype(np.uint64))
    assert np.array_equal(_arr(rs, "iset_key", "<u8"), t.iset_key.astype(np.uint64))
    for p in (0, 1):
        assert np.array_equal(_arr(rs, f"leaf_row{p}"), t.leaf_row[p])
        assert np.array_equal(_arr(rs, f"leaf_rep{p}"), np.asarray(t.leaf_rep[p], np.int64))
        assert np.array_equal(_arr(rs, f"root_row{p}"), t.root_row[p])
        assert np.array_equal(_arr(rs, f"root_key{p}", "<u8"), t.root_key[p].astype(np.uint64))
    assert rs["leaf_rows"] == len(t.leaf_rep[0]) + len(t.leaf_rep[1])
    assert rs["sampled_iter"] == t_star

    r = py.result
    np.testing.assert_allclose(_arr(rs, "average", "<f8"), r.average, atol=POLICY_TOL)
    np.testing.assert_allclose(_arr(rs, "sampled", "<f8"), r.sampled, atol=POLICY_TOL)
    for p in (0, 1):
        np.testing.assert_allclose(_arr(rs, f"root_weights{p}", "<f8"), r.root_weights[p], atol=1e-12)
        np.testing.assert_allclose(_arr(rs, f"root_values{p}", "<f8"), r.root_values[p], atol=VALUE_TOL)
    # Not vacuous: the values must actually vary, or matching them proves little.
    assert np.ptp(r.root_values[0]) > 1e-3


def test_split_roots_are_the_product_grid_duel_py_built_before():
    """``rebel_roots`` on a split-deck ruleset is ``WorldSet.product`` of the halves the old
    adapter drew, from the same seeds, world for world."""
    from duel52 import _engine

    K = 3
    for seed, steps in [(1, 0), (3, 30), (6, 80)]:
        game = _game(CANON, seed, steps)
        if game.is_over:
            continue
        me = game.to_move
        opp = "p1" if me == "p0" else "p0"
        seeds = np.random.default_rng(seed).integers(0, 2**63 - 1, size=3 * K)
        xs = [game.determinize(me, int(seeds[0]))] + [
            game.determinize_public(int(s)) for s in seeds[1:K]
        ]
        ys = [game.determinize(me, int(s)) for s in seeds[K : 2 * K]]
        old = _engine.WorldSet.product(_engine.WorldSet(xs), _engine.WorldSet(ys), opp)
        new, prior = _engine.WorldSet.rebel_roots(game, K, seeds.astype("<u8").tobytes())
        assert len(new) == len(old) == K * K
        assert np.allclose(np.frombuffer(prior, "<f8"), 1.0 / (K * K))
        for i in range(K * K):
            a, b = old.get(i), new.get(i)
            for p in ("p0", "p1"):
                assert a.info_key(p) == b.info_key(p)
                assert a.encode_observation(p) == b.encode_observation(p)


def test_base_roots_hold_the_truth_and_are_weighted():
    from duel52 import _engine

    K = 4
    for seed, steps in [(2, 0), (7, 50), (9, 100)]:
        game = _game(BASE, seed, steps)
        if game.is_over:
            continue
        me = game.to_move
        seeds = np.random.default_rng(seed).integers(0, 2**63 - 1, size=3 * K)
        ws, prior = _engine.WorldSet.rebel_roots(game, K, seeds.astype("<u8").tobytes())
        prior = np.frombuffer(prior, "<f8")
        assert 1 <= len(ws) <= K * K
        assert abs(prior.sum() - 1.0) < 1e-12 and np.all(prior > 0)
        keys = {ws.get(i).info_key(me) for i in range(len(ws))}
        assert game.info_key(me) in keys


def test_an_exported_checkpoint_round_trips_into_the_trainer(tmp_path):
    from dataclasses import replace

    from duel52.nn.checkpoint import read_checkpoint
    from duel52.rebel.config import Env, RebelConfig
    from duel52.rebel.valuenet import build_duel52_net

    for arch in ("lane", "mlp"):
        net, path = _export(tmp_path, CANON, arch)
        ck = read_checkpoint(path)
        assert ck.learner == "rebel"
        assert "particles:3" in ck.rebel_search
        cfg = RebelConfig()
        back, _ = build_duel52_net(
            replace(cfg.model, init_from=str(path)),
            Env(rules_file=CANON, encoding_slots=21), 0,
        )
        mine, theirs = net.state_dict(), back.state_dict()
        assert mine.keys() == theirs.keys()
        for k in mine:
            assert torch.equal(mine[k], theirs[k]), k


def test_the_engine_plays_an_exported_checkpoint_on_every_rules_kind(tmp_path):
    """``rebel:<path>`` through ``_engine.Agent``: a whole game against random, on the
    split deck, the shared deck and the extended layout."""
    from duel52 import _engine

    for rules in (CANON, BASE, TWO_CHOOSE):
        _, path = _export(tmp_path, rules, "lane")
        bot = _engine.Agent(f"rebel:{path}@k:2,iters:4", seed=1)
        rnd = _engine.Agent("random", seed=2)
        g = _engine.Game(rules_file=rules, seed=3, encoding_slots=21)
        while not g.is_over:
            who = bot if g.to_move == "p0" else rnd
            g.apply_index(who.choose_index(g))
        assert g.is_over


def test_export_turns_a_run_checkpoint_into_a_playable_d52nn(tmp_path):
    """``python -m duel52.rebel export`` on a run directory: the latest TorchScript checkpoint
    becomes ``ckpt/epoch{N}.d52nn``, with the run's search in its header, and the engine
    plays it."""
    import subprocess
    import sys

    from duel52 import _engine
    from duel52.nn.checkpoint import read_checkpoint
    from duel52.rebel.valuenet import save_torchscript

    run = tmp_path / "run"
    (run / "ckpt").mkdir(parents=True)
    (run / "config.toml").write_text(
        f'[env]\nrules_file = "{BASE}"\nencoding_slots = 21\nparticles = 5\n'
        "[env.subgame_params]\nnum_iters = 7\n"
    )
    net = _net(BASE, "lane")
    save_torchscript(net, run / "ckpt" / "epoch0.torchscript")
    save_torchscript(net, run / "ckpt" / "epoch10.torchscript")
    out = subprocess.run(
        [sys.executable, "-m", "duel52.rebel", "export", "--run-dir", str(run)],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert out.returncode == 0, out.stderr
    path = run / "ckpt" / "epoch10.d52nn"
    ck = read_checkpoint(path)
    assert ck.learner == "rebel"
    assert "particles:5" in ck.rebel_search and "num_iters:7" in ck.rebel_search
    bot = _engine.Agent(f"rebel:{path}@iters:3", seed=0)
    g = _engine.Game(rules_file=BASE, seed=1, encoding_slots=21)
    g.apply_index(bot.choose_index(g))
