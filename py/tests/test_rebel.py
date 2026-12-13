"""ReBeL (py/duel52/rebel): solver, value net, sampling and agent honesty.

The engine side (public determinization, splice, public / information keys, the records
corpus) is tested in ``engine/tests/rebel.rs``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
CANON = str(ROOT / "configs/rules/canonical.toml")
BEST = ROOT / "models/duel52-split-az-32c24h.d52nn"


def test_config_rejects_unknown_keys(tmp_path):
    from duel52.rebel.config import ConfigError, load_config

    p = tmp_path / "c.toml"
    p.write_text("[env]\nparticels = 3\n")
    with pytest.raises(ConfigError, match="particels"):
        load_config(p)
    p.write_text("[env.subgame_params]\nuse_cfr = false\n")
    with pytest.raises(ConfigError, match="fictitious"):
        load_config(p)


def test_config_dump_round_trips(tmp_path):
    from duel52.rebel.config import dump_toml, load_config

    cfg = load_config(ROOT / "configs/rebel/duel52_sp.toml", {"env.particles": 7})
    p = tmp_path / "resolved.toml"
    p.write_text(dump_toml(cfg))
    assert load_config(p) == cfg


def test_eval_opponent_is_the_current_default_alphazero_model():
    """Every checkpoint is measured against the newest canonical-rules AlphaZero agent: the one
    ``models/README.md`` marks "the default". Shipping a new default without updating the
    ReBeL configs fails here. The file's SHA-256 must be one the README publishes, so the
    bytes are the shipped ones."""
    import hashlib
    import re
    import tomllib

    from duel52.rebel.config import RebelConfig, load_config
    from duel52.rebel.evaluate import agent_checkpoint

    readme = (ROOT / "models/README.md").read_text()
    m = re.search(r"\*\*\[(duel52-[^\]]+\.d52nn)\]\([^)]*\)\*\* — the default", readme)
    assert m, "models/README.md no longer marks a default checkpoint"
    default = f"models/{m.group(1)}"

    sweep = tomllib.loads((ROOT / "configs/rebel/sweep.toml").read_text())
    base = load_config(ROOT / sweep["base"])
    for spec in (base.eval.opponent, RebelConfig().eval.opponent):
        assert agent_checkpoint(spec)["path"] == default, spec
    assert base.model.init_from == default
    for run in sweep["runs"]:
        assert not {"eval.opponent", "model.init_from"} & set(run.get("set", {})), run["name"]
    if (ROOT / default).exists():
        sha = hashlib.sha256((ROOT / default).read_bytes()).hexdigest()
        assert sha in readme, f"{default} is not the shipped file (sha256 {sha})"


def test_cfr_solves_leduc_full_depth():
    """Full-depth CFR over all 120 deals: the solver and the exact best response agree on
    a near-zero exploitability, and the game value is Leduc's known −0.0856 chips."""
    from duel52.rebel.cfr import CFR
    from duel52.rebel.config import SubgameParams
    from duel52.rebel.leduc import DEALS, deal, exploitability, root_worlds, table_policy, tree_policy_table
    from duel52.rebel.tree import build_tree

    w, prior, _ = root_worlds(deal(DEALS[0]))
    tree = build_tree(w, prior, 30)
    assert len(tree.iset_key) == 288 and not tree.leaf.any()
    p = SubgameParams(num_iters=1000, linear_update=False, dcfr=True)
    res = CFR(tree, p).run(lambda q: (np.zeros(0), np.zeros(0)), p.num_iters)
    ex = exploitability(table_policy(tree_policy_table(tree, res.average)))
    assert ex["exploitability_chips"] < 0.02
    value = np.average(res.root_values[0], weights=res.root_weights[0]) * 13
    assert abs(value - (-0.0856)) < 0.01


def test_uniform_policy_exploitability_is_known():
    from duel52.rebel.leduc import exploitability

    ex = exploitability(lambda s: np.full(len(s.legal()), 1.0 / len(s.legal())))
    assert ex["exploitability"] > 0.1


@pytest.mark.skipif(not BEST.exists(), reason="needs the shipped checkpoint")
def test_value_equals_az_value_at_init():
    from duel52 import _engine
    from duel52.nn.checkpoint import read_checkpoint
    from duel52.nn.model import NetConfig, build_net, lane_spec_for
    from duel52.rebel.config import RebelConfig
    from duel52.rebel.valuenet import build_duel52_net

    cfg = RebelConfig()
    net, _ = build_duel52_net(replace(cfg.model, init_from=str(BEST)), replace(cfg.env, rules_file=CANON), 1)
    net.eval()
    ck = read_checkpoint(BEST)
    az = build_net(
        NetConfig(ck.obs_dim, ck.action_dim, ck.width, ck.blocks, ck.value_hidden, ck.arch),
        lane_spec_for(encoding_slots=21, rules_file=CANON),
    )
    az.load_tensors(ck.tensors)
    az.eval()
    xs = []
    for seed in range(4):
        g = _engine.Game(rules_file=CANON, seed=seed, encoding_slots=21)
        for k in range(15 * seed):
            if g.is_over:
                break
            g.apply_index(k % g.legal_action_count())
        xs.append(g.encode_observation("p0"))
    x = torch.tensor(np.array(xs, dtype=np.float32))
    noise = torch.randn(len(xs), 128)
    with torch.no_grad():
        _, v_az = az(x)
        v = net(x, noise, noise)  # belief weights are zero: summaries cannot matter yet
    assert torch.equal(v, v_az)


def _small_net():
    from duel52.rebel.valuenet import MlpTrunk, PBSValueNet

    torch.manual_seed(0)
    net = PBSValueNet(MlpTrunk(37, 16, 1), 16, 8)
    with torch.no_grad():
        net.w_self.weight.normal_()
        net.w_opp.weight.normal_()
    return net.eval()


def test_torchscript_checkpoint_matches_eager(tmp_path):
    from duel52.rebel.valuenet import load_torchscript, save_torchscript

    net = _small_net()
    path = tmp_path / "epoch0.torchscript"
    save_torchscript(net, path)
    sm = load_torchscript(path)
    x = torch.randn(5, 37)
    s, o = torch.randn(5, 16), torch.randn(5, 16)
    with torch.no_grad():
        assert torch.allclose(net(x, s, o), sm(x, s, o))
        assert torch.allclose(net.embed(x), sm.embed(x))
        z = sm.pre(sm.embed(x)) + sm.proj_self(s) + sm.proj_opp(o)
        assert torch.allclose(sm.finish(z), net(x, s, o))


def test_rows_take_and_dense_round_trip():
    from duel52.rebel.worlds import Rows

    dense = np.array([[0, 1.5, 0], [2, 0, 0], [0, 0, 0], [0, 3, 4]], dtype=np.float32)
    nz = dense != 0
    indptr = np.concatenate([[0], np.cumsum(nz.sum(1))])
    r, c = np.nonzero(nz)
    rows = Rows(indptr, c.astype(np.int32), dense[r, c], 3)
    assert np.array_equal(rows.dense(), dense)
    assert np.array_equal(rows.take(np.array([3, 0, 2])).dense(), dense[[3, 0, 2]])
    both = Rows.concat([rows, rows.take(np.array([1]))])
    assert np.array_equal(both.dense(), np.vstack([dense, dense[[1]]]))


def _midgame(seed: int, steps: int):
    from duel52 import _engine

    g = _engine.Game(rules_file=CANON, seed=seed, encoding_slots=21)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        if g.is_over:
            break
        g.apply_index(int(rng.integers(g.legal_action_count())))
    return g


def test_encode_csr_matches_dense_encoder():
    from duel52 import _engine

    g = _midgame(2, 25)
    ws = _engine.WorldSet([g.determinize_public(s) for s in range(4)])
    from duel52.rebel.worlds import EngineWorlds

    rows = EngineWorlds(ws).encode(np.arange(4), np.array([0, 1, 0, 1]))
    dense = rows.dense()
    for i, p in enumerate(["p0", "p1", "p0", "p1"]):
        assert np.array_equal(dense[i], np.array(ws.get(i).encode_observation(p), dtype=np.float32))


def test_determinize_public_is_uniform():
    """At the deal, a public sample puts every rank in P0's hand equally often (2 of each of
    13 ranks in the colour deck), up to sampling noise."""
    from duel52 import _engine

    g = _engine.Game(rules_file=CANON, seed=11, encoding_slots=21)
    counts = np.zeros(13)
    n = 3000
    for s in range(n):
        counts += np.frombuffer(bytes(g.determinize_public(s).hand_counts("p0")), dtype=np.uint8)
    expected = counts.sum() / 13
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    assert chi2 < 40.0, chi2  # 12 dof; p ≈ 1e-4 at 40


def _duel_searcher(num_iters=6, depth=1):
    from duel52.rebel.config import SubgameParams
    from duel52.rebel.search import Searcher
    from duel52.rebel.valuenet import LaneTrunk, PBSValueNet, script
    from duel52.nn.model import lane_spec_for

    torch.manual_seed(0)
    ls = lane_spec_for(encoding_slots=21, rules_file=CANON)
    net = PBSValueNet(LaneTrunk(ls.lane_obs, ls.global_obs, 16, 1), 16, 8)
    with torch.no_grad():
        net.w_self.weight.normal_(std=0.1)
        net.w_opp.weight.normal_(std=0.1)
    return Searcher(script(net.eval()), SubgameParams(num_iters=num_iters, max_depth=depth))


def test_search_tree_contains_the_true_information_set_and_values_are_bounded():
    from duel52.rebel.duel import DuelAdapter

    ad = DuelAdapter(CANON, 21)
    s = _duel_searcher()
    for seed, steps in [(1, 0), (3, 30), (5, 70)]:
        game = _midgame(seed, steps)
        if game.is_over:
            continue
        g = ad.wrap(game, [])
        rng = np.random.default_rng(seed)
        w, prior = ad.root(g, rng, 4)
        sol = s.solve(w, prior, rng)
        me = ad.to_move(g)
        assert sol.tree.find_iset(0, ad.info_key(g, me)) is not None
        for p in (0, 1):
            v = sol.result.root_values[p]
            assert np.all(np.abs(v) <= 1.0 + 1e-6)
            assert len(v) == len(sol.root_rows[p])


def test_rebel_agent_does_not_read_hidden_information():
    """The Python twin of ``phase2_no_agent_reads_hidden_information``: the same agent seed
    must choose the same move from the real game and from any world in the same information
    set."""
    from duel52.rebel.config import Env
    from duel52.rebel.duel import DuelAdapter
    from duel52.rebel.selfplay import RebelAgent

    ad = DuelAdapter(CANON, 21)
    env = Env(rules_file=CANON, particles=3)
    s = _duel_searcher(num_iters=5)
    checked = 0
    for seed, steps in [(4, 10), (6, 40), (8, 90), (9, 140)]:
        game = _midgame(seed, steps)
        if game.is_over:
            continue
        me = game.to_move
        sample = game.determinize(me, 999)
        a = RebelAgent(ad, s, env, seed=5).choose_encoded(ad.wrap(game, []))
        b = RebelAgent(ad, s, env, seed=5).choose_encoded(ad.wrap(sample, []))
        assert a == b
        checked += 1
    assert checked >= 3


def test_replay_collate_and_predict_shapes():
    from duel52.rebel.replay import collate, loss_fn, predict

    net = _small_net()
    rng = np.random.default_rng(0)

    def fake(rows0, rows1):
        d = {}
        for p, n in ((0, rows0), (1, rows1)):
            dense = (rng.random((n, 37)) < 0.2).astype(np.float32)
            nz = dense != 0
            d[f"indptr{p}"] = np.concatenate([[0], np.cumsum(nz.sum(1))]).astype(np.int32)
            r, c = np.nonzero(nz)
            d[f"index{p}"] = c.astype(np.uint16)
            d[f"value{p}"] = dense[r, c]
            d[f"weight{p}"] = np.full(n, 1.0 / n, np.float32)
            d[f"target{p}"] = rng.uniform(-1, 1, n).astype(np.float32)
        d["dim"] = np.int32(37)
        return d

    X, seg, w, y, n_seg = collate([fake(3, 2), fake(1, 4)], torch.device("cpu"))
    assert X.shape == (10, 37) and n_seg == 4
    pred = predict(net, X, seg, w, n_seg)
    assert pred.shape == y.shape
    assert torch.isfinite(loss_fn("huber", pred - y)).all()


def test_h2h_compares_the_two_sides_within_the_same_deals():
    """The head-to-head estimator: ratio of sums per side, a deal-resampled interval for the
    difference, and ✱ only when that interval excludes zero."""
    from duel52.rebel.h2h import Obs, fmt_delta

    o = Obs()
    for deal in range(40):
        for _ in range(3):
            o.add("R", deal, 1.0)
            o.add("A", deal, 0.0 if deal % 4 else 1.0)
    c = o.compare()
    assert c["r"] == 1.0 and abs(c["a"] - 0.25) < 1e-12
    assert c["lo"] > 0 and fmt_delta(c, "pct")[1]
    same = Obs()
    for deal in range(40):
        same.add("R", deal, float(deal % 2))
        same.add("A", deal, float(deal % 2))
    assert not fmt_delta(same.compare(), "pct")[1]


def test_h2h_reads_rebels_seat_and_score_from_a_match_record(tmp_path):
    from duel52.rebel.h2h import read_records

    p = tmp_path / "m.jsonl"
    rows = [("P1 wins", 1, 1.0), ("P1 wins", 0, 0.0), ("draw — both players won", 0, 0.5)]
    p.write_text("\n".join(json.dumps({"seed": 5, "moves": [], "outcome": o,
                                       "opponent": f"netmcts:x.d52nn@256 vs rebel(seat p{s})"})
                           for o, s, _ in rows))
    recs = read_records(p)
    assert [r["seat"] for r in recs] == [1, 0, 0]
    assert [r["score"] for r in recs] == [want for _, _, want in rows]
