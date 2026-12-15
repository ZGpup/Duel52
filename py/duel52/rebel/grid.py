"""One ReBeL checkpoint against AlphaZero at several search budgets on both sides.

    .venv/bin/python -m duel52.rebel.grid --run-dir runs/rebel-d1k16-10h \\
        --ks 8,16,32 --sims 64,256,1024 --games 400

ReBeL's K (sampled hidden states per player) varies down the grid and AlphaZero's simulations
across it. The weights never change: K is a test-time setting here. Every cell plays the same
deals from both seats, so cells are compared deal by deal.

A cell is a directory ``<run-dir>/grid/k{K}-s{N}/`` laid out like a run (``config.toml``,
``eval/final.jsonl``). ``done.json`` is written last and names the settings that produced it, so
an interrupted grid restarts at the first unfinished cell. Then the document, with every
measure ``h2h.py`` takes, is written to ``<out>.md`` and ``.html``. ``<out>/NOTES.md`` is
placed at the top if present. ``--render-only`` plays nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..analysis import stats
from . import h2h
from .h2h import BY_KEY, GROUPS, METRICS, RANK_METRICS, SPLIT_KEYS, Match, Obs, Sec, Tbl, fmt, fmt_delta

Cell = Tuple[int, int]  # (K, sims)
KEY_GRIDS = ["tenure", "hidden_share", "peek_theirs", "pairs"]


# ---------------------------------------------------------------------------- playing --
def final_epoch(run: Path) -> int:
    finals = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines() if '"kind": "final"' in l]
    if not finals:
        raise SystemExit(f"{run} has no final record: training has not finished")
    return finals[-1]["epoch"]


def play_cell(run: Path, cell_dir: Path, epoch: int, k: int, sims: int, games: int, seed: int, workers: int) -> None:
    from ..train.durable import write_json_atomically
    from .config import dump_toml, load_config
    from .evaluate import match

    ts = run / "ckpt" / f"epoch{epoch}.torchscript"
    cfg = load_config(run / "config.toml", {"env.particles": k})
    agent = cfg.eval.opponent.rsplit("@", 1)[0] + f"@{sims}"
    want = {"k": k, "sims": sims, "games": games, "seed": seed, "epoch": epoch,
            "checkpoint_sha256": hashlib.sha256(ts.read_bytes()).hexdigest()}
    done = cell_dir / "done.json"
    if done.exists():
        have = json.loads(done.read_text())
        if all(have.get(x) == v for x, v in want.items()):
            print(f"  K={k} vs @{sims}: already played", flush=True)
            return
        raise SystemExit(f"{cell_dir} holds a match with other settings; use another --grid-dir")
    (cell_dir / "eval").mkdir(parents=True, exist_ok=True)
    (cell_dir / "config.toml").write_text(dump_toml(cfg))
    rec = cell_dir / "eval" / "final.jsonl"
    rec.unlink(missing_ok=True)  # a partial write; records are appended
    t0 = time.time()
    res = match(str(ts), str(cell_dir / "config.toml"), agent, games, seed, workers, rec)
    write_json_atomically(done, {**want, "minutes": (time.time() - t0) / 60, "result": res})
    print(f"  K={k} vs @{sims}: {res['score']:.3f} ± {res['ci95']:.3f} (W{res['wins']} L{res['losses']} "
          f"D{res['draws']}) · {(time.time() - t0) / 60:.1f} min", flush=True)


# -------------------------------------------------------------------------- measuring --
class Measured:
    """Raw observations, kept apart by result so games can be pooled any way without replaying."""

    def __init__(self, m: Match):
        self.parts: Dict[float, Tuple[Dict[str, Obs], Dict[Tuple[str, int], Obs]]] = {}
        for res in (1.0, 0.5, 0.0):
            keep = {g for g, s in enumerate(m.scores) if s == res}
            obs = {mt.key: Obs() for mt in METRICS}
            ranks: Dict[Tuple[str, int], Obs] = {}
            if keep:
                h2h.card_observations(m.corpus, lambda g, seat: "R" if seat == m.rebel_seat[g] else "A", obs, ranks, keep)
                h2h.replay_observations(m, obs, keep)
            self.parts[res] = (obs, ranks)


def pool(ms: List[Measured], results=(1.0, 0.5, 0.0), ranks: bool = False) -> dict:
    """Merge observations; the deal stays the resampling unit, however many cells share it."""
    out: Dict = {}
    for m in ms:
        for res in results:
            for key, o in m.parts[res][1 if ranks else 0].items():
                tgt = out.setdefault(key, Obs())
                for side in ("R", "A"):
                    for deal, (x, w) in o.d[side].items():
                        s = tgt.d[side].setdefault(deal, [0.0, 0.0])
                        s[0] += x
                        s[1] += w
    return {k: o.compare() for k, o in out.items()}


def contrast(a: Match, b: Match) -> str:
    """Score of ``a`` minus ``b`` over the same deals and seats."""
    if list(zip(a.seeds, a.rebel_seat)) != list(zip(b.seeds, b.rebel_seat)):
        raise ValueError("cells do not share deals")
    d = np.array(a.scores) - np.array(b.scores)
    e = stats.clustered(list(d), a.seeds)
    return f"{e.mean:+.3f} ± {e.half_width:.3f}" + (" ✱" if abs(e.mean) > e.half_width else "")


# --------------------------------------------------------------------------- document --
def build(cells: Dict[Cell, Match], meas: Dict[Cell, Measured], ks: List[int], sims: List[int], train_k: int,
          refs: List[Tuple[str, Dict[str, dict]]], earlier: Optional[str]) -> List[Sec]:
    order = [(k, n) for k in ks for n in sims]
    n_games = len(next(iter(cells.values())).scores)
    secs: List[Sec] = []
    head = ["ReBeL \\ AlphaZero"] + [f"@{n}" for n in sims]

    def est(m: Match) -> str:
        return stats.clustered(m.scores, m.seeds).format(3)

    grid = [[f"K = {k}" + (" (trained)" if k == train_k else "")] + [est(cells[k, n]) for n in sims] for k in ks]
    detail = []
    for k, n in order:
        m = cells[k, n]
        by = [np.mean([s for s, st in zip(m.scores, m.rebel_seat) if st == p]) for p in (0, 1)]
        w, d = sum(s == 1.0 for s in m.scores), sum(s == 0.5 for s in m.scores)
        detail.append([f"K={k} vs @{n}", est(m), f"{by[0]:.3f}", f"{by[1]:.3f}", f"W{w} L{len(m.scores) - w - d} D{d}"])
    ktab = [[f"K = {a} → {b}"] + [contrast(cells[b, n], cells[a, n]) for n in sims] for a, b in zip(ks, ks[1:])]
    stab = [[f"@{a} → @{b}"] + [contrast(cells[k, b], cells[k, a]) for k in ks] for a, b in zip(sims, sims[1:])]
    secs.append(Sec(
        "Who won",
        f"ReBeL's score (1 win, ½ draw, 0 loss), {n_games} games a cell. Above 0.5, ReBeL wins more than it loses. "
        "Every cell plays the same deals from both seats." + (f" {earlier}" if earlier else ""),
        [Tbl(head, grid, "ReBeL's score"), Tbl(["match", "score", "as P0", "as P1", "record"], detail),
         Tbl(["more hidden states for ReBeL"] + [f"vs @{n}" for n in sims], ktab,
             "Change in ReBeL's score when K grows, on identical deals"),
         Tbl(["more simulations for AlphaZero"] + [f"K = {k}" for k in ks], stab,
             "Change in ReBeL's score when AlphaZero searches more, on identical deals")], []))

    per = {c: pool([meas[c]]) for c in order}
    every = pool([meas[c] for c in order])
    won, lost = (pool([meas[c] for c in order], (r,)) for r in (1.0, 0.0))
    nw, nl = (sum(s == r for m in cells.values() for s in m.scores) for r in (1.0, 0.0))

    bullets = []
    for mt in METRICS:
        c = every[mt.key]
        txt, sig = fmt_delta(c, mt.fmt)
        if not sig:
            continue
        same = sum(fmt_delta(per[x][mt.key], mt.fmt)[1] and np.sign(per[x][mt.key]["d"]) == np.sign(c["d"]) for x in order)
        w = won[mt.key]
        holds = fmt_delta(w, mt.fmt)[1] and np.sign(w["d"]) == np.sign(c["d"])
        bullets.append(f"**{mt.name}**: ReBeL {fmt(c['r'], mt.fmt)} vs AlphaZero {fmt(c['a'], mt.fmt)}, Δ {txt}; "
                       f"significant in {same} of {len(order)} cells; "
                       + ("**holds in ReBeL's wins**" if holds else "not shown in ReBeL's wins, so it may be the scoreline"))
    secs.append(Sec("Where ReBeL plays differently",
                    "Measures whose ReBeL − AlphaZero difference, pooled over all cells, has a 95% interval excluding zero. "
                    f"With {len(METRICS)} measures, expect one or two false positives.", [], bullets))

    secs.append(Sec(
        "Style or losing?",
        "The losing side plays differently whoever it is, so a difference counts as ReBeL's style only if it also "
        "holds in the games ReBeL won. All cells pooled; draws left out.",
        [Tbl(["measure", f"ReBeL won ({nw} games): ReBeL / AZ", "won: Δ [95% CI]",
              f"ReBeL lost ({nl} games): ReBeL / AZ", "lost: Δ [95% CI]"],
             [[BY_KEY[key].name] + [x for c in (won[key], lost[key]) for x in
               (f"{fmt(c['r'], BY_KEY[key].fmt)} / {fmt(c['a'], BY_KEY[key].fmt)}", fmt_delta(c, BY_KEY[key].fmt)[0])]
              for key in SPLIT_KEYS])], []))

    tables = []
    for key in KEY_GRIDS:
        mt = BY_KEY[key]
        rows = []
        for k in ks:
            row = [f"K = {k}"]
            for n in sims:
                c = per[k, n][key]
                row.append(f"{fmt(c['r'], mt.fmt)} / {fmt(c['a'], mt.fmt)}" + (" ✱" if fmt_delta(c, mt.fmt)[1] else ""))
            rows.append(row)
        tables.append(Tbl(head, rows, f"{mt.name}: ReBeL / AlphaZero"))
    secs.append(Sec("Does search budget change the style?",
                    "The same measure in every cell. A trait that fades as K grows may come from sampling too few hidden states; "
                    "one that moves along a row is a response to a stronger opponent.", tables, []))

    for group in GROUPS:
        rows, why = [], []
        for mt in [x for x in METRICS if x.group == group]:
            c = every[mt.key]
            row = [mt.name] + [fmt(r[mt.key]["a"], mt.fmt) if mt.key in r else "—" for _, r in refs]
            row += [f"{fmt(c['r'], mt.fmt)} / {fmt(c['a'], mt.fmt)}", fmt_delta(c, mt.fmt)[0]]
            for x in order:
                txt, sig = fmt_delta(per[x][mt.key], mt.fmt)
                row.append(txt.split(" [")[0] + (" ✱" if sig else ""))
            rows.append(row)
            if mt.why:
                why.append(f"**{mt.name}** — {mt.why}")
        secs.append(Sec(group, "All cells pooled, then the ReBeL − AlphaZero difference in each cell.",
                        [Tbl(["measure"] + [l for l, _ in refs] + ["pooled: ReBeL / AZ", "pooled: Δ [95% CI]"]
                             + [f"Δ K={k} @{n}" for k, n in order], rows)], why))

    pr = pool([meas[c] for c in order], ranks=True)
    corpus = cells[order[0]].corpus
    tables = []
    for key, name, kind in RANK_METRICS:
        rows = []
        for ri, rank in enumerate(corpus.ranks):
            c = pr.get((key, ri))
            rows.append([rank, corpus.powers[ri]] + (["—"] * 3 if c is None else
                        [fmt(c["r"], kind), fmt(c["a"], kind), fmt_delta(c, kind)[0]]))
        tables.append(Tbl(["rank", "power", "ReBeL", "AlphaZero", "Δ [95% CI]"], rows, name, left=2))
    secs.append(Sec("Card by card", "The card-timing measures for each rank, played cards only, all cells pooled.", tables, []))
    return secs


def main(argv=None) -> int:
    from .config import load_config

    ap = argparse.ArgumentParser(prog="python -m duel52.rebel.grid", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--ks", default="8,16,32")
    ap.add_argument("--sims", default="64,256,1024")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epoch", type=int, help="default: the run's final epoch")
    ap.add_argument("--grid-dir", help="default: <run-dir>/grid")
    ap.add_argument("--out", help="default: analysis/rebel-vs-alphazero-grid-<run name>")
    ap.add_argument("--earlier-run", default="runs/rebel-sweep/baseline", help="quote this run's final match on shared deals")
    ap.add_argument("--render-only", action="store_true")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    ks, sims = ([int(x) for x in s.split(",")] for s in (a.ks, a.sims))
    cfg = load_config(run / "config.toml")
    name = cfg.run.name or run.name
    epoch = a.epoch if a.epoch is not None else final_epoch(run)
    root = Path(a.grid_dir) if a.grid_dir else run / "grid"
    out = Path(a.out) if a.out else Path("analysis") / f"rebel-vs-alphazero-grid-{name}"
    games = a.games + a.games % 2
    if not a.render_only:
        print(f"── grid · {name} epoch {epoch} · K {ks} × sims {sims} · {games} games a cell ──", flush=True)
        for k in ks:
            for n in sims:
                play_cell(run, root / f"k{k}-s{n}", epoch, k, n, games, cfg.eval.seed, a.workers)

    engine = Path("target/release/duel52")
    cells = {(k, n): h2h.load_match(engine, root / f"k{k}-s{n}", "final.jsonl", f"K={k} vs @{n}", epoch)
             for k in ks for n in sims}
    meas = {c: Measured(m) for c, m in cells.items()}

    refs: List[Tuple[str, Dict[str, dict]]] = []
    ds = Path("analysis") / cfg.analysis.dataset
    az = h2h.selfplay_reference(ds, h2h._az_dir(ds, cfg.eval.opponent))
    az_rec = Path("runs/rebel-sweep/az-selfplay.jsonl")
    if az and az_rec.exists():
        az.update(h2h.replay_reference(az_rec, cfg.env.rules_file, cfg.env.encoding_slots))
        refs.append((f"AZ self-play @{cfg.eval.opponent.rsplit('@', 1)[1]}", az))
    own = h2h.selfplay_reference(ds, f"rebel-{name}")
    own_rec = run / "analysis" / "selfplay.jsonl"
    if own and own_rec.exists():
        own.update(h2h.replay_reference(own_rec, cfg.env.rules_file, cfg.env.encoding_slots))
        refs.append((f"ReBeL self-play K={cfg.env.particles}", own))

    earlier = None
    prev = Path(a.earlier_run) / "eval" / "final.jsonl"
    here = cells.get((cfg.env.particles, int(cfg.eval.opponent.rsplit("@", 1)[1])))
    if prev.exists() and here is not None:
        now = {(s, st): x for s, st, x in zip(here.seeds, here.rebel_seat, here.scores)}
        both = [(r["score"], now[r["seed"], r["seat"]]) for r in h2h.read_records(prev) if (r["seed"], r["seat"]) in now]
        if both:
            o, w = np.mean(both, axis=0)
            earlier = (f"For progress: on the {len(both)} games both played against `{here.opponent}`, "
                       f"`{Path(a.earlier_run).name}` scored {o:.3f} and this checkpoint {w:.3f}.")
    secs = build(cells, meas, ks, sims, cfg.env.particles, refs, earlier)
    notes_file = out / "NOTES.md"
    notes = notes_file.read_text().strip() if notes_file.exists() else None
    lead = (f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} by `python -m duel52.rebel.grid` from the records in "
            f"`{root}`. ReBeL is `{name}` epoch {epoch}, trained at K = {cfg.env.particles}, depth "
            f"{cfg.env.subgame_params.max_depth}; AlphaZero is `{cfg.eval.opponent.rsplit('@', 1)[0]}`. Regenerate rather than edit.")
    method = ("K is how many hidden states per player ReBeL samples at each decision; @N is how many simulations AlphaZero "
              "runs per move. Only these change between cells, never the weights. Differences are ReBeL − AlphaZero within the "
              "same games, with 95% intervals that treat the deal as the unit. ✱ marks an interval that excludes 0; "
              "pp = percentage points.")
    for p in h2h.render(secs, notes, list(cells.values()), out, f"Duel 52 — ReBeL ({name}) against AlphaZero across search budgets",
                        lead, method):
        print(f"wrote {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
