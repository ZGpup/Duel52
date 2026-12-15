"""ReBeL against AlphaZero, head to head: who won, and how each side played the *same* games.

``python -m duel52.rebel h2h --sweep-dir runs/rebel-sweep`` reads the recorded checkpoint
matches (``<run>/eval/final.jsonl``, and one run's ``epoch0000.jsonl``) and writes
``analysis/rebel-vs-alphazero.md`` and ``.html``. Regenerated from the records in seconds, so it
is never edited by hand; hand-written interpretation goes in
``analysis/rebel-vs-alphazero/NOTES.md``, which is placed at the top (dated, because it goes
stale when the runs move on).

**How a game is split between the two sides.** Each match record is re-extracted by the engine
(``duel52 analyze --from-records``), so every per-player and per-card statistic comes from the
same instrumentation the self-play document uses. The record's label names the seat ReBeL
played, and the corpus's ``seat`` / ``owner`` columns are the real seats, so each row is
ReBeL's or AlphaZero's. The two sides are then compared **within the same games**: the
difference is ReBeL − AlphaZero, with a 95% interval from resampling *deals* (both games of a
deal hold the same cards, so the deal is the unit). ✱ marks an interval that excludes 0.

**Replay measures.** What the corpus does not record — what an attack hit, what a peek looked
at, how much of each side's board is hidden and what each side knows about the other's hidden
cards — is read by replaying the record through the engine and asking the mover's own
``observation()``. Nothing here re-derives a rule.

**Attribution.** The epoch-0 match is ReBeL's search on AlphaZero's own value function (the
belief inputs start at zero), so a difference already present there comes from the
hidden-information *search*; one that appears only after training comes from the learned
public-belief value net. The headline section sorts each significant difference that way.
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..analysis import corpus as corpus_mod
from ..analysis import stats
from ..analysis.report import _SCRIPT, _STYLE, _inline_rich, _intro_html, _slug

SEAT = re.compile(r"rebel\(seat p(\d)\)")
BOOT = 2000


def own_turn(ply: Optional[int]) -> Optional[int]:
    return None if ply is None else ply // 2 + 1


# ---------------------------------------------------------------------------- data --
@dataclass
class Match:
    label: str
    run: str
    epoch: int
    path: Path
    seeds: List[int]
    rebel_seat: List[int]
    moves: List[List[int]]
    scores: List[float]  # ReBeL's score per game
    opponent: str
    corpus: corpus_mod.Corpus
    rules_file: str
    slots: int


def read_records(path: Path) -> List[dict]:
    out = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        m = SEAT.search(d["opponent"])
        if not m:
            raise ValueError(f"{path}: a record does not name ReBeL's seat: {d['opponent']!r}")
        seat = int(m.group(1))
        o = d["outcome"]
        score = 0.5 if o.lower().startswith("draw") else 1.0 if o.startswith(f"P{seat} ") else 0.0
        out.append({"seed": d["seed"], "seat": seat, "moves": d["moves"], "score": score,
                    "opponent": d["opponent"].split(" vs ")[0]})
    return out


def extract(engine: Path, records: Path) -> corpus_mod.Corpus:
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [str(engine), "analyze", "--from-records", str(records), "--agent-name", "h2h",
               "--dataset", "h2h", "--out", tmp]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")
        chunks = corpus_mod.find_chunks(Path(tmp) / "h2h")
        return corpus_mod.load_chunk(chunks[0])


def load_match(engine: Path, run_dir: Path, file: str, label: str, epoch: int) -> Match:
    from .config import load_config

    path = run_dir / "eval" / file
    recs = read_records(path)
    corpus = extract(engine, path)
    seeds = [r["seed"] for r in recs]
    if corpus.deal_of_game() != {g: s for g, s in enumerate(seeds)}:
        raise ValueError(f"{path}: the extracted corpus does not line up with the records")
    cfg = load_config(run_dir / "config.toml")
    return Match(label, run_dir.name, epoch, path, seeds, [r["seat"] for r in recs],
                 [r["moves"] for r in recs], [r["score"] for r in recs], recs[0]["opponent"],
                 corpus, cfg.env.rules_file, cfg.env.encoding_slots)


# --------------------------------------------------------------------- statistics --
class Obs:
    """Ratio-of-sums observations per side and deal: Σx / Σw over whatever rows were added."""

    def __init__(self):
        self.d: Dict[str, Dict[int, List[float]]] = {"R": {}, "A": {}}

    def add(self, side: str, deal: int, x: Optional[float], w: float = 1.0) -> None:
        if x is None:
            return
        s = self.d[side].setdefault(deal, [0.0, 0.0])
        s[0] += x * w
        s[1] += w

    def compare(self) -> dict:
        deals = sorted(set(self.d["R"]) | set(self.d["A"]))
        if not deals:
            return {"r": np.nan, "a": np.nan, "d": np.nan, "lo": np.nan, "hi": np.nan, "nr": 0, "na": 0}
        arr = np.array([[*self.d["R"].get(k, (0.0, 0.0)), *self.d["A"].get(k, (0.0, 0.0))] for k in deals])
        tot = arr.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r, a = tot[0] / tot[1], tot[2] / tot[3]
            rng = np.random.default_rng(20261212)
            boot = arr[rng.integers(len(deals), size=(BOOT, len(deals)))].sum(axis=1)
            dd = boot[:, 0] / boot[:, 1] - boot[:, 2] / boot[:, 3]
        lo, hi = (np.nanpercentile(dd, [2.5, 97.5]) if np.isfinite(dd).any() else (np.nan, np.nan))
        return {"r": r, "a": a, "d": r - a, "lo": lo, "hi": hi, "nr": int(tot[1]), "na": int(tot[3])}


@dataclass
class Metric:
    key: str
    group: str
    name: str
    fmt: str  # "pct" | "n1" | "n2"
    why: str


METRICS: List[Metric] = [
    # tempo and resources (games.csv)
    Metric("plays", "Tempo and resources", "cards played per game", "n1",
           "Every card played face-down is information withheld; fewer plays means a fuller hand."),
    Metric("attacks", "Tempo and resources", "attacks per game", "n1", "Aggression."),
    Metric("pairs", "Tempo and resources", "pairs declared per game", "n2",
           "A pair needs two face-up cards, so pairing is a choice to reveal."),
    Metric("hand_unlock", "Tempo and resources", "hand at the unlock", "n2",
           "Cards still held when the piles empty. `FINDINGS.md` H2: each is a turn the opponent cannot close a lane."),
    Metric("hand_margin", "Tempo and resources", "hand margin at the unlock (own − opponent's)", "n2",
           "Who wins the hand race; in strong self-play the larger hand scores ~0.77."),
    Metric("lane_conc", "Tempo and resources", "lane concentration", "n2",
           "Share of plays in the two most-used lanes (2 of 3 lanes win)."),
    Metric("attack_conc", "Tempo and resources", "attack concentration", "n2", "The same for attacks."),
    # card timing (cards.csv, played cards)
    Metric("play_turn", "Card timing", "mean own turn a card is played", "n2",
           "Earlier means spending the hand sooner."),
    Metric("flip_turn", "Card timing", "mean own turn of a chosen flip", "n2",
           "When the owner decides to reveal."),
    Metric("tenure", "Card timing", "turns face-down before a flip (flipped cards)", "n2",
           "**Concealment.** How long a card's rank stays hidden from the opponent before its owner reveals it."),
    Metric("never", "Card timing", "never flipped (share of played cards)", "pct",
           "Cards whose rank was never shown by choice: killed hidden or still hidden at the end."),
    Metric("chose", "Card fates", "flipped by choice", "pct", ""),
    Metric("cascade", "Card fates", "flipped by a cascade", "pct", "Turned up by another card's power."),
    Metric("killed_fd", "Card fates", "killed face-down", "pct",
           "Hidden cards that died hidden: concealment held to the end, or a card left exposed to attack unrevealed."),
    Metric("fd_end", "Card fates", "face-down at the end", "pct", ""),
    Metric("base_chose", "Card fates", "base cards flipped by choice", "pct",
           "A base card is hidden from its owner too (`game_rules.md` §2), so flipping it is the only way to learn it."),
    Metric("base_turn", "Card fates", "mean own turn of a chosen base flip", "n2", ""),
    # hidden information in action (replay)
    Metric("mix_play", "Hidden information in action", "share of main actions that are plays", "pct", ""),
    Metric("mix_flip", "Hidden information in action", "share that are flips", "pct", "A flip is a voluntary reveal."),
    Metric("mix_attack", "Hidden information in action", "share that are attacks", "pct", ""),
    Metric("mix_pair", "Hidden information in action", "share that are pair declarations", "pct", ""),
    Metric("atk_fd", "Hidden information in action", "attacks aimed at a face-down card", "pct",
           "**Attacking into the unknown.** A face-down target may be a Trap (3) or a card that wins the exchange; a determinized search \"knows\" what it is in every simulation."),
    Metric("atk_unknown", "Hidden information in action", "… of those, rank unknown to the attacker", "pct",
           "The rest were peeked (a 4's Foresight) or otherwise known."),
    Metric("atk_base", "Hidden information in action", "attacks aimed at a base card", "pct", ""),
    Metric("atk_from_fd", "Hidden information in action", "attacks made by a face-down attacker", "pct",
           "Attacking without revealing the attacker."),
    Metric("peek_theirs", "Hidden information in action", "peeks at the opponent's cards (vs own)", "pct",
           "**What information is worth.** A 4's Foresight either scouts an opponent's hidden card or reveals one of your own base cards to you. In a determinized world every card is already \"known\", so that search has no direct reason to value a peek; ReBeL's does."),
    Metric("peek_base", "Hidden information in action", "peeks at a base card", "pct", ""),
    Metric("hidden_share", "Hidden information in action", "own played cards on board that are face-down (turn start)", "pct",
           "**Board secrecy**, sampled at the start of each own turn."),
    Metric("hidden_count", "Hidden information in action", "own face-down played cards on board (turn start)", "n2", ""),
    Metric("known_to_opp", "Hidden information in action", "own face-down cards whose rank the opponent knows", "pct",
           "What the opponent has learned about your hidden cards (peeks, play history)."),
    Metric("know_opp", "Hidden information in action", "opponent's face-down cards whose rank you know", "pct",
           "What you have learned about theirs."),
]
GROUPS = list(dict.fromkeys(m.group for m in METRICS))
RANK_KEYS = {"play_turn", "tenure", "never", "killed_fd"}
BY_KEY = {m.key: m for m in METRICS}
RANK_METRICS = [("play_turn", "mean own play turn", "n2"), ("tenure", "turns face-down before a flip", "n2"),
                ("never", "never flipped", "pct"), ("killed_fd", "killed face-down", "pct")]


# ------------------------------------------------------------------ measurement --
def card_observations(c: corpus_mod.Corpus, side_of: Callable[[int, int], str], obs: Dict[str, Obs],
                      by_rank: Optional[Dict[Tuple[str, int], Obs]] = None,
                      keep: Optional[set] = None) -> None:
    """Per-player and per-card statistics from an engine corpus, split by ``side_of(game, seat)``;
    ``keep`` restricts it to those game indices."""
    G = c.games
    deal = c.deal_of_game()
    for i in range(len(G)):
        g, seat = G.col("game")[i], G.col("seat")[i]
        if keep is not None and g not in keep:
            continue
        s, d = side_of(g, seat), deal[g]
        obs["plays"].add(s, d, G.col("plays")[i])
        obs["attacks"].add(s, d, G.col("attacks")[i])
        obs["pairs"].add(s, d, G.col("pairs")[i])
        obs["lane_conc"].add(s, d, G.col("lane_conc")[i])
        obs["attack_conc"].add(s, d, G.col("attack_conc")[i])
        h, oh = G.col("hand_at_unlock")[i], G.col("opp_hand_at_unlock")[i]
        obs["hand_unlock"].add(s, d, h)
        if h is not None and oh is not None:
            obs["hand_margin"].add(s, d, h - oh)
    C = c.cards
    cg, co, cr, cb = C.col("game"), C.col("owner"), C.col("rank"), C.col("base")
    ce, cu, ck, cd = C.col("enter_ply"), C.col("faceup_ply"), C.col("faceup_kind"), C.col("death_ply")
    for i in range(len(C)):
        g = cg[i]
        if keep is not None and g not in keep:
            continue
        s, d = side_of(g, co[i]), deal[g]
        killed_fd = ck[i] == "trap" or (cu[i] is None and cd[i] is not None)
        if cb[i]:
            obs["base_chose"].add(s, d, 1.0 if ck[i] == "chose" else 0.0)
            if ck[i] == "chose":
                obs["base_turn"].add(s, d, own_turn(cu[i]))
            continue
        vals = {
            "play_turn": own_turn(ce[i]),
            "flip_turn": own_turn(cu[i]) if ck[i] == "chose" else None,
            "tenure": (cu[i] - ce[i]) / 2.0 if cu[i] is not None else None,
            "never": 0.0 if cu[i] is not None else 1.0,
            "chose": 1.0 if ck[i] == "chose" else 0.0,
            "cascade": 1.0 if ck[i] == "cascade" else 0.0,
            "killed_fd": 1.0 if killed_fd else 0.0,
            "fd_end": 1.0 if (cu[i] is None and cd[i] is None) else 0.0,
        }
        for k, v in vals.items():
            obs[k].add(s, d, v)
            if by_rank is not None and k in RANK_KEYS:
                by_rank.setdefault((k, cr[i]), Obs()).add(s, d, v)


def replay_observations(m: Match, obs: Dict[str, Obs], keep: Optional[set] = None) -> None:
    from .. import _engine

    def find(board, lane, mine, slot):
        for c in board:
            if c["lane"] == lane and c["is_mine"] == mine and c["slot"] == slot:
                return c
        return None

    for g, (seed, seat_r, moves) in enumerate(zip(m.seeds, m.rebel_seat, m.moves)):
        if keep is not None and g not in keep:
            continue
        G = _engine.Game(rules_file=m.rules_file, seed=seed, encoding_slots=m.slots)
        last = None
        for idx in moves:
            mover = G.to_move
            seat = 0 if mover == "p0" else 1
            s = "R" if seat == seat_r else "A"
            o = G.observation(mover)
            board = o["board"]
            if (mover, o["ply"]) != last:
                last = (mover, o["ply"])
                mine = [c for c in board if c["is_mine"] and not c["is_base"]]
                for c in mine:
                    obs["hidden_share"].add(s, seed, 0.0 if c["face_up"] else 1.0)
                obs["hidden_count"].add(s, seed, float(sum(not c["face_up"] for c in mine)))
                for c in board:
                    if not c["is_mine"] and not c["face_up"]:
                        obs["know_opp"].add(s, seed, 1.0 if c["rank_known"] else 0.0)
                theirs = G.observation("p1" if mover == "p0" else "p0")["board"]
                for c in theirs:
                    if not c["is_mine"] and not c["face_up"]:
                        obs["known_to_opp"].add(s, seed, 1.0 if c["rank_known"] else 0.0)
            a = G.legal_actions()[idx]
            k = a["kind"]
            if k in ("play", "flip", "attack", "pair"):
                for kk in ("play", "flip", "attack", "pair"):
                    obs[f"mix_{kk}"].add(s, seed, 1.0 if k == kk else 0.0)
            if k == "attack":
                t = find(board, a["lane"], False, a["target"])
                at = find(board, a["lane"], True, a["attacker"])
                if t is not None:
                    fd = not t["face_up"]
                    obs["atk_fd"].add(s, seed, 1.0 if fd else 0.0)
                    if fd:
                        obs["atk_unknown"].add(s, seed, 0.0 if t["rank_known"] else 1.0)
                    obs["atk_base"].add(s, seed, 1.0 if t["is_base"] else 0.0)
                if at is not None:
                    obs["atk_from_fd"].add(s, seed, 0.0 if at["face_up"] else 1.0)
            elif k == "peek":
                theirs_side = a["side"] == "theirs"
                obs["peek_theirs"].add(s, seed, 1.0 if theirs_side else 0.0)
                t = find(board, a["lane"], not theirs_side, a["slot"])
                if t is not None:
                    obs["peek_base"].add(s, seed, 1.0 if t["is_base"] else 0.0)
            G.apply_index(idx)


def measure(m: Match, with_ranks: bool, keep: Optional[set] = None) -> Tuple[Dict[str, dict], Dict[Tuple[str, int], dict]]:
    obs = {mt.key: Obs() for mt in METRICS}
    by_rank: Dict[Tuple[str, int], Obs] = {}
    card_observations(m.corpus, lambda g, seat: "R" if seat == m.rebel_seat[g] else "A", obs,
                      by_rank if with_ranks else None, keep)
    replay_observations(m, obs, keep)
    return ({k: o.compare() for k, o in obs.items()}, {k: o.compare() for k, o in by_rank.items()})


def _play_az_game(task) -> dict:
    """One AlphaZero self-play game, both seats their own agent (own random stream)."""
    from .. import _engine

    g_index, seed, agent, rules_file, slots = task
    G = _engine.Game(rules_file=rules_file, seed=seed, encoding_slots=slots)
    agents = {"p0": _engine.Agent(agent, seed=7_000_003 * seed + 2 * g_index),
              "p1": _engine.Agent(agent, seed=7_000_003 * seed + 2 * g_index + 1)}
    moves = []
    while not G.is_over:
        i = agents[G.to_move].choose_index(G)
        G.apply_index(i)
        moves.append(i)
    return {"g": g_index, "seed": seed, "moves": moves}


def az_selfplay_records(path: Path, agent: str, games: int, first_seed: int, rules_file: str,
                        slots: int, workers: int) -> Path:
    """Record ``games`` colour-paired AlphaZero self-play games (game g on deal
    ``first_seed + g // 2``), once: an existing file with at least that many is reused."""
    from .. import _engine
    import multiprocessing as mp

    games += games % 2
    if path.exists() and len(path.read_text().splitlines()) >= games:
        return path
    tasks = [(g, first_seed + g // 2, agent, rules_file, slots) for g in range(games)]
    print(f"recording {games} {agent} self-play games for the replay reference column …", flush=True)
    with mp.get_context("spawn").Pool(processes=max(1, workers)) as pool:
        results = sorted(pool.map(_play_az_game, tasks, chunksize=1), key=lambda r: r["g"])
    tmp = path.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    for r in results:
        G = _engine.Game(rules_file=rules_file, seed=r["seed"], encoding_slots=slots)
        for i in r["moves"]:
            G.apply_index(i)
        G.append_record(str(tmp), r["moves"], f"{agent} self-play")
    tmp.replace(path)
    return path


def replay_reference(path: Path, rules_file: str, slots: int) -> Dict[str, dict]:
    """The replay measures on one agent's self-play records: every move is side "A"."""
    recs = [json.loads(l) for l in path.read_text().splitlines()]
    m = Match("self-play", "", 0, path, [r["seed"] for r in recs], [-1] * len(recs),
              [r["moves"] for r in recs], [], "", None, rules_file, slots)  # type: ignore[arg-type]
    obs = {mt.key: Obs() for mt in METRICS if mt.group == "Hidden information in action"}
    replay_observations(m, _Defaulting(obs))
    return {k: o.compare() for k, o in obs.items() if o.d["A"]}


class _Defaulting(dict):
    """A metrics dict that silently absorbs keys it was not built with."""

    def __missing__(self, key):
        return Obs()


def selfplay_reference(dataset_dir: Path, agent_dir: str) -> Dict[str, dict]:
    """AlphaZero's own self-play corpus, as a column: what it does when it is not facing ReBeL."""
    d = dataset_dir / agent_dir
    chunks = sorted(p.parent for p in d.glob("*/meta.json"))
    if not chunks:
        return {}
    corpora = [corpus_mod.load_chunk(c) for c in chunks]
    obs = {mt.key: Obs() for mt in METRICS}
    for c in corpora:
        # Chunks cover disjoint seed ranges, so deals cannot collide; every row is side "A".
        card_observations(c, lambda g, seat: "A", obs)
    return {k: o.compare() for k, o in obs.items() if o.d["A"]}


# ------------------------------------------------------------------- formatting --
def fmt(v: float, kind: str) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{100 * v:.1f}%" if kind == "pct" else f"{v:.{2 if kind == 'n2' else 1}f}"


def fmt_delta(c: dict, kind: str) -> Tuple[str, bool]:
    if not np.isfinite(c["d"]):
        return "—", False
    sig = bool(np.isfinite(c["lo"]) and (c["lo"] > 0 or c["hi"] < 0))
    if kind == "pct":
        txt = f"{100 * c['d']:+.1f} pp [{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}]"
    else:
        p = 2 if kind == "n2" else 1
        txt = f"{c['d']:+.{p}f} [{c['lo']:+.{p}f}, {c['hi']:+.{p}f}]"
    return (txt + " ✱" if sig else txt), sig


@dataclass
class Tbl:
    headers: List[str]
    rows: List[List[str]]
    caption: str = ""
    left: int = 1  # leading left-aligned columns


@dataclass
class Sec:
    title: str
    text: str
    tables: List[Tbl]
    bullets: List[str]


# ---------------------------------------------------------------------- document --
SPLIT_KEYS = ["tenure", "hidden_share", "hidden_count", "never", "killed_fd", "play_turn", "flip_turn",
              "base_chose", "hand_unlock", "attacks", "pairs", "atk_fd", "peek_theirs", "peek_base",
              "known_to_opp", "know_opp"]


def build(matches: List[Match], measured: List[Tuple[Dict[str, dict], Dict]], ref: Dict[str, dict],
          trajectory: Dict[str, List[dict]], primary: int, epoch0: Optional[int],
          split: Optional[List[Tuple[str, int, Dict[str, dict]]]] = None,
          extra_refs: Sequence[Tuple[str, Dict[str, dict]]] = ()) -> List[Sec]:
    secs: List[Sec] = []
    opp = matches[0].opponent.split(":", 1)[-1]
    opp_short = Path(opp.rsplit("@", 1)[0]).stem.replace("duel52-", "") + ("@" + opp.rsplit("@", 1)[1] if "@" in opp else "")

    # --- results
    rows = []
    for m in matches:
        deals = m.seeds
        est = stats.clustered(m.scores, deals)
        p0 = [s for s, st in zip(m.scores, m.rebel_seat) if st == 0]
        p1 = [s for s, st in zip(m.scores, m.rebel_seat) if st == 1]
        w = sum(s == 1.0 for s in m.scores)
        d = sum(s == 0.5 for s in m.scores)
        rows.append([m.label, str(len(m.scores)), est.format(3), f"{np.mean(p0):.3f}" if p0 else "—",
                     f"{np.mean(p1):.3f}" if p1 else "—", f"W{w} L{len(m.scores) - w - d} D{d}"])
    traj_rows = []
    for run, evs in trajectory.items():
        traj_rows.append([run, " · ".join(f"{e['epoch']}: {e['score']:.2f}" for e in evs)])
    secs.append(Sec(
        "Who won",
        f"ReBeL's score against `{opp_short}` (1 win, ½ draw, 0 loss), seat-paired on fixed deals: game g "
        f"is deal `seed + g/2` with ReBeL in seat `g % 2`, so every row plays the same deals. The interval "
        f"is clustered on the deal.",
        [Tbl(["match", "games", "ReBeL score", "as P0", "as P1", "record"], rows),
         Tbl(["run", "score vs AlphaZero at each checkpoint (epoch: score)"], traj_rows,
             "32 / 12 / 16 games per checkpoint for baseline / depth2 / k32; the last entry is the final match.")],
        []))

    # --- headline
    bullets = []
    pm, pc = matches[primary], measured[primary][0]
    e0 = measured[epoch0][0] if epoch0 is not None else None
    for mt in METRICS:
        c = pc[mt.key]
        dtxt, sig = fmt_delta(c, mt.fmt)
        if not sig:
            continue
        where = ""
        if e0 is not None:
            c0 = e0[mt.key]
            d0, sig0 = fmt_delta(c0, mt.fmt)
            same = np.isfinite(c0["d"]) and np.sign(c0["d"]) == np.sign(c["d"])
            if sig0 and same:
                where = f" — **already at epoch 0** ({d0}): comes with the search"
            elif sig0:
                where = f" — reversed at epoch 0 ({d0})"
            else:
                where = f" — not significant at epoch 0 ({d0}): learned, or too few epoch-0 games to tell"
        bullets.append(f"**{mt.name}**: ReBeL {fmt(c['r'], mt.fmt)} vs AlphaZero {fmt(c['a'], mt.fmt)}, "
                       f"Δ {dtxt}{where}")
    secs.append(Sec(
        "Where ReBeL plays differently",
        f"Every measure below whose ReBeL − AlphaZero difference in **{pm.label}** has a 95% interval "
        f"excluding zero, generated from the tables that follow. "
        + (f"Each is checked against **{matches[epoch0].label}**, where ReBeL searches with AlphaZero's own "
           "value function: a difference already there comes from the hidden-information search, not from "
           "training. " if epoch0 is not None else "")
        + f"With {len(pm.scores)} games in that match and ~{len(METRICS)} measures, expect one or two "
        "false positives at 95%; weigh a difference by its size and by whether the other runs agree."
        + ("" if bullets else "\n\nNo difference is significant."),
        [], bullets))

    # --- style or losing?
    if split:
        headers = ["measure"]
        for name, n, _ in split:
            headers += [f"{name} ({n} games): ReBeL / AZ", f"{name}: Δ [95% CI]"]
        rows = []
        for key in SPLIT_KEYS:
            mt = BY_KEY[key]
            row = [mt.name]
            for _, _, meas in split:
                c = meas[key]
                row += [f"{fmt(c['r'], mt.fmt)} / {fmt(c['a'], mt.fmt)}", fmt_delta(c, mt.fmt)[0]]
            rows.append(row)
        secs.append(Sec(
            "Style or losing?",
            f"A side that is losing plays differently — it spends its hand, stops attacking, gambles — so a "
            f"difference between a weaker agent and a stronger one can be the scoreline rather than the "
            f"agent. **{pm.label}** split by result: a difference that holds in the games **ReBeL won** "
            f"cannot be what losing looks like. Draws are left out. (The epoch-0, k32 and depth2 matches "
            f"are almost all losses, so they cannot be split this way, and their differences carry this "
            f"confound in full.)",
            [Tbl(headers, rows)], []))

    # --- scalar groups
    for group in GROUPS:
        refs = [("AZ self-play", ref), *extra_refs]
        headers = ["measure"] + [label for label, _ in refs]
        for m in matches:
            headers += [f"{m.label}: ReBeL / AZ", f"{m.label}: Δ [95% CI]"]
        rows, why = [], []
        for mt in [x for x in METRICS if x.group == group]:
            row = [mt.name] + [fmt(r[mt.key]["a"], mt.fmt) if mt.key in r else "—" for _, r in refs]
            for meas, _ in measured:
                c = meas[mt.key]
                row += [f"{fmt(c['r'], mt.fmt)} / {fmt(c['a'], mt.fmt)}", fmt_delta(c, mt.fmt)[0]]
            rows.append(row)
            if mt.why:
                why.append(f"**{mt.name}** — {mt.why}")
        text = {
            "Tempo and resources": "Per player-game, from the engine's corpus of these games.",
            "Card timing": "Cards played from hand (base cards excluded). Turns are the owner's own turns, 1-based.",
            "Card fates": "What became of each card played from hand; the four fates partition them. "
                          "Base-card rows count the three base cards each player is dealt.",
            "Hidden information in action": "From replaying every recorded game through the engine and reading "
                                            "the mover's own observation before each action. The *AZ self-play* "
                                            "and *baseline self-play* columns here come from recorded "
                                            "self-play games (see the method note).",
        }[group]
        secs.append(Sec(group, text, [Tbl(headers, rows)], why))

    # --- per rank, primary match
    pr = measured[primary][1]
    ranks = pm.corpus.ranks
    powers = pm.corpus.powers
    tables = []
    for key, name, kind in RANK_METRICS:
        rows = []
        for ri, rank in enumerate(ranks):
            c = pr.get((key, ri))
            if c is None:
                rows.append([rank, powers[ri], "—", "—", "—"])
                continue
            rows.append([rank, powers[ri], fmt(c["r"], kind), fmt(c["a"], kind), fmt_delta(c, kind)[0]])
        tables.append(Tbl(["rank", "power", "ReBeL", "AlphaZero", "Δ [95% CI]"], rows, f"{name} — {pm.label}", left=2))
    secs.append(Sec(
        f"Card by card ({pm.label})",
        "The card-timing measures for each rank, played cards only. Per-rank samples are small (a few dozen "
        "cards a side), so read the pattern across ranks rather than any single row.",
        tables, []))
    return secs


def md_table(t: Tbl) -> str:
    out = ["| " + " | ".join(t.headers) + " |",
           "|" + "|".join("---" if i < t.left else "---:" for i in range(len(t.headers))) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in t.rows]
    if t.caption:
        out.append(f"\n*{t.caption}*")
    return "\n".join(out)


def html_table(t: Tbl) -> str:
    th = "".join(f"<th{' class=\"r\"' if i >= t.left else ''}>{html.escape(h)}</th>" for i, h in enumerate(t.headers))
    trs = "".join(
        "<tr>" + "".join(f"<td{' class=\"r\"' if i >= t.left else ''}>{_inline_rich(c)}</td>" for i, c in enumerate(r)) + "</tr>"
        for r in t.rows)
    cap = f"<caption>{_inline_rich(t.caption)}</caption>" if t.caption else ""
    return f"<table>{cap}<thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


TITLE = "Duel 52 — ReBeL against AlphaZero, head to head"


def render(secs: List[Sec], notes: Optional[str], matches: List[Match], out: Path, title: str = TITLE,
           lead: Optional[str] = None, method: Optional[str] = None) -> List[Path]:
    """Write ``out``.md and .html. ``grid.py`` passes its own ``title``, ``lead`` and ``method``."""
    when = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}"
    src = ", ".join(f"`{m.path}`" for m in matches)
    lead = lead or (f"Generated {when} by `python -m duel52.rebel h2h` from the recorded matches ({src}). "
            "Regenerate rather than edit; the notes at the top are hand-written and dated.")
    method = method or ("Each row is the same games seen from both sides: ReBeL's value, AlphaZero's value, and the "
              "difference ReBeL − AlphaZero with a 95% interval from resampling deals (2,000 resamples). "
              "✱ marks an interval that excludes 0; pp = percentage points. *AZ self-play* is AlphaZero "
              "playing itself — the reference for which side moved away from normal play: the 600-game "
              "corpus of `analysis/rebel-sweep` for the corpus measures, and recorded self-play games "
              "(`<sweep>/az-selfplay.jsonl`, deals from seed 1) for the replay measures. *baseline "
              "self-play* is the ReBeL baseline's final checkpoint playing itself (its 200-game "
              "analysis corpus and records): a trait it shows there as well is ReBeL's own style, one "
              "that appears only against AlphaZero is a response to the opponent.")
    md = [f"# {title}", "", lead, ""]
    if notes:
        md += [notes, "", "---", ""]
    md += [method, "", "## Contents", ""]
    titles = ([l[3:].strip() for l in notes.splitlines() if l.startswith("## ")] if notes else []) + [s.title for s in secs]
    md += [f"- [{t}](#{_slug(t)})" for t in titles] + [""]
    for s in secs:
        md += [f"## {s.title}", "", s.text, ""]
        for t in s.tables:
            md += [md_table(t), ""]
        md += [f"- {b}" for b in s.bullets] + ([""] if s.bullets else [])
    md_path = out.with_suffix(".md")
    md_path.write_text("\n".join(md).rstrip() + "\n")

    body = []
    for s in secs:
        body.append(f'<h2 id="{_slug(s.title)}">{html.escape(s.title)}</h2>')
        body.append(f'<p class="note">{_inline_rich(s.text)}</p>')
        body += [html_table(t) for t in s.tables]
        if s.bullets:
            body.append('<ul class="note">' + "".join(f"<li>{_inline_rich(b)}</li>" for b in s.bullets) + "</ul>")
    nav = "".join(f'<li><a href="#{_slug(t)}">{html.escape(t)}</a></li>' for t in titles)
    notes_html = f'<section class="intro">{_intro_html(notes)}</section>' if notes else ""
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{_STYLE}</style>
</head>
<body>
<main>
<h1>{html.escape(title)}</h1>
<p>{_inline_rich(lead)}</p>
{notes_html}
<p class="note">{_inline_rich(method)} <strong>Click a column heading</strong> to sort.</p>
<nav><ol>{nav}</ol></nav>
{"".join(body)}
</main>
<script>{_SCRIPT}</script>
</body>
</html>
"""
    html_path = out.with_suffix(".html")
    html_path.write_text(page)
    return [md_path, html_path]


def run(sweep_dir: Path, runs: Sequence[str], epoch0_run: Optional[str], out: Path,
        az_dataset: Optional[Path], az_games: int = 100, workers: int = 8,
        engine: Path = Path("target/release/duel52")) -> List[Path]:
    matches: List[Match] = []
    trajectory: Dict[str, List[dict]] = {}
    epoch0 = None
    for r in runs:
        rd = sweep_dir / r
        final = [json.loads(l) for l in (rd / "log.jsonl").read_text().splitlines() if '"kind": "final"' in l]
        evs = [json.loads(l) for l in (rd / "log.jsonl").read_text().splitlines() if '"kind": "eval"' in l]
        if not final or not (rd / "eval" / "final.jsonl").exists():
            print(f"skip {r}: no final match recorded")
            continue
        ep = final[-1]["epoch"]
        trajectory[r] = [{"epoch": e["epoch"], "score": e["score"]} for e in evs] + \
                        [{"epoch": f"{ep} final", "score": final[-1]["final_match"]["score"]}]
        matches.append(load_match(engine, rd, "final.jsonl", f"{r} · epoch {ep}", ep))
        if r == epoch0_run and (rd / "eval" / "epoch0000.jsonl").exists():
            epoch0 = len(matches)
            matches.append(load_match(engine, rd, "epoch0000.jsonl", f"{r} · epoch 0", 0))
    if not matches:
        raise SystemExit("no recorded final matches found")
    measured = [measure(m, with_ranks=(i == 0)) for i, m in enumerate(matches)]
    ref = selfplay_reference(az_dataset, _az_dir(az_dataset, matches[0].opponent)) if az_dataset else {}
    if az_games:
        rec = az_selfplay_records(sweep_dir / "az-selfplay.jsonl", matches[0].opponent, az_games, 1,
                                  matches[0].rules_file, matches[0].slots, workers)
        ref.update(replay_reference(rec, matches[0].rules_file, matches[0].slots))
    extra_refs = []
    for r in runs[:1]:  # the primary run's own self-play: ReBeL's style when AlphaZero is not there
        rec = sweep_dir / r / "analysis" / "selfplay.jsonl"
        if az_dataset and rec.exists():
            own = selfplay_reference(az_dataset, f"rebel-{r}")
            own.update(replay_reference(rec, matches[0].rules_file, matches[0].slots))
            extra_refs.append((f"{r} self-play", own))
    pm = matches[0]
    won = {g for g, sc in enumerate(pm.scores) if sc == 1.0}
    lost = {g for g, sc in enumerate(pm.scores) if sc == 0.0}
    split = [("ReBeL won", len(won), measure(pm, False, won)[0]),
             ("ReBeL lost", len(lost), measure(pm, False, lost)[0])] if won and lost else None
    secs = build(matches, measured, ref, trajectory, 0, epoch0, split, extra_refs)
    notes_file = out.parent / out.name / "NOTES.md"
    notes = notes_file.read_text().strip() if notes_file.exists() else None
    out.parent.mkdir(parents=True, exist_ok=True)
    return render(secs, notes, matches, out)


def _az_dir(dataset: Path, opponent: str) -> str:
    """The corpus directory `duel52 analyze` named for this agent: checkpoint stem + budget."""
    spec = opponent.split(":", 1)[-1]
    stem = Path(spec.rsplit("@", 1)[0]).stem
    budget = spec.rsplit("@", 1)[1] if "@" in spec else ""
    return f"{stem}-{budget}" if budget else stem
