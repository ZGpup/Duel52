# Duel 52 — ReBeL against AlphaZero, head to head

Generated 2026-12-12 16:14 UTC by `python -m duel52.rebel h2h` from the recorded matches (`runs/rebel-sweep/baseline/eval/final.jsonl`, `runs/rebel-sweep/baseline/eval/epoch0000.jsonl`, `runs/rebel-sweep/k32/eval/final.jsonl`, `runs/rebel-sweep/depth2/eval/final.jsonl`). Regenerate rather than edit; the notes at the top are hand-written and dated.

## Reading notes — preliminary, 2026-12-12

**Written after one 2-hour ReBeL run.** The best ReBeL agent (`baseline`, epoch 78) still loses to `32c-24h-best@256`, scoring 0.290 ± 0.081 over 100 games. These notes say what looks distinct about ReBeL's play so far and how sure each point is. They will be rewritten when `baseline` has trained longer; the tables below them regenerate from the records.

### How to tell style from weakness

Three checks are built into the tables, and a difference is only called ReBeL's *style* when it passes them:

1. **It holds in the games ReBeL won** (*Style or losing?*). A losing side spends its hand and stops attacking whoever it is, so a difference seen only in losses is the scoreline.
2. **ReBeL does it in its own self-play too** (*baseline self-play* column), while AlphaZero's side of the match looks like *AZ self-play*. Then it is ReBeL moving away from normal play, not AlphaZero reacting to a weaker opponent.
3. **It is already there at epoch 0.** There ReBeL searches with AlphaZero's own value function, so anything present at epoch 0 comes from the **search**, not from what training taught the network. The epoch-0 agent lost all 32 games, so its differences also carry the losing confound. Treat it as supporting evidence only.

### What looks like ReBeL's own style

- **It keeps its cards hidden about twice as long.** A card ReBeL plays stays face-down for 1.15 of its own turns before it flips it, against 0.48 for AlphaZero in the same games. On average 26% of ReBeL's played cards on the board are face-down at the start of its turn, against 13% for AlphaZero. All three checks pass:
  - ReBeL's self-play shows the same: 1.15 turns and 25%.
  - AlphaZero's side matches its own self-play: 0.53 turns and 14%.
  - It holds in ReBeL's wins, smaller but significant: 0.90 against 0.59 turns.
  - It is already present at epoch 0.

  **This is the clearest candidate for a hidden-information effect.** In AlphaZero's determinized search, every simulation is a game where both players see every card. Flipping a card gives away nothing there, so the search flips as soon as the power is worth having. ReBeL's search makes a player choose the same move in every world it can't tell apart. So it puts a price on what a flip reveals, and the price shows up as cards left hidden. The epoch-0 result fits that: the behaviour comes from the search, before any training.
- **It hides the cards that gain most from being unknown.** In *Card by card* the concealment gap is largest for:
  - the **3** (Trap): 4.7 turns hidden against 2.1. Its power fires only when it is killed face-down, so hiding is its whole point.
  - the **2** (1.8 against 0.4), **5** (1.7 against 0.6), **4** (1.6 against 0.6), **K** and **7**.

  It is about zero for the **8**, **6**, **9** and **Q**. ReBeL also plays the 2, 3, 4, 5 and 6 three to five turns *earlier* than AlphaZero does, and the 8, 9, J, Q, 7 and A later. A face-down card could be any of these, and ReBeL seems to use that.
- **It plays its hand slightly earlier**, about half a turn sooner on average. This holds in wins and in self-play.
- **When it plays a 4, it usually peeks at its own cards.** A 4's Foresight lets its owner look at one face-down card on either side. Only 29% of ReBeL's peeks look at AlphaZero's cards, against about 60% of AlphaZero's own peeks; ReBeL's self-play shows 35%. This holds in wins. It's the opposite of the naive prediction (a hidden-information search should value scouting), and it is *not* clearly present at epoch 0 (few peeks, wide interval). It may be learned, or underpowered. **Open question.**
- **It declares more pairs**: 0.32 a game against 0.10 in AlphaZero's self-play. ReBeL does the same in its own self-play and did so at epoch 0, but the difference isn't significant in its wins. Pairing needs two face-up cards, so it's a choice to reveal. That seems to cut against the concealment story; it may simply be a weak habit AlphaZero has learned to avoid.

### What is the scoreline, not ReBeL

- **A smaller hand at the unlock, and fewer attacks.** Both appear only in ReBeL's losses. In its wins ReBeL's hand matches AlphaZero's, and it makes *more* attacks. This is what losing looks like.
- **Base cards flipped by choice.** ReBeL flips 81% of its base cards against AlphaZero's 72% in these games, but ReBeL's self-play is 76% and AlphaZero's self-play is 80%. It is AlphaZero flipping *fewer* base cards when it is ahead, and the gap shows only in ReBeL's losses.
- **The `k32`, `depth2` and epoch-0 columns** lose almost every game. Their large differences (far smaller hands, far fewer attacks) are mostly that. Where they agree with `baseline` on concealment, that is supporting evidence; where they disagree, the scoreline is the likelier reason.

### What would firm this up

- **Longer training, then regenerate.** If concealment survives a ReBeL that can win half its games, it's a real stylistic finding about the game, not just about the instrument.
- **A ReBeL concealment ablation:** the same agent with flips forced as soon as AlphaZero would make them, to measure whether hiding is what wins ReBeL its games.
- **Peek targets with more data:** whether ReBeL's own-card peeks are information it uses (it flips more of its own base cards later), or noise.

---

Each row is the same games seen from both sides: ReBeL's value, AlphaZero's value, and the difference ReBeL − AlphaZero with a 95% interval from resampling deals (2,000 resamples). ✱ marks an interval that excludes 0; pp = percentage points. *AZ self-play* is AlphaZero playing itself — the reference for which side moved away from normal play: the 600-game corpus of `analysis/rebel-sweep` for the corpus measures, and recorded self-play games (`<sweep>/az-selfplay.jsonl`, deals from seed 1) for the replay measures. *baseline self-play* is the ReBeL baseline's final checkpoint playing itself (its 200-game analysis corpus and records): a trait it shows there as well is ReBeL's own style, one that appears only against AlphaZero is a response to the opponent.

## Contents

- [Reading notes — preliminary, 2026-12-12](#reading-notes-preliminary-2026-12-12)
- [Who won](#who-won)
- [Where ReBeL plays differently](#where-rebel-plays-differently)
- [Style or losing?](#style-or-losing)
- [Tempo and resources](#tempo-and-resources)
- [Card timing](#card-timing)
- [Card fates](#card-fates)
- [Hidden information in action](#hidden-information-in-action)
- [Card by card (baseline · epoch 78)](#card-by-card-baseline-epoch-78)

## Who won

ReBeL's score against `32c-24h-best@256` (1 win, ½ draw, 0 loss), seat-paired on fixed deals: game g is deal `seed + g/2` with ReBeL in seat `g % 2`, so every row plays the same deals. The interval is clustered on the deal.

| match | games | ReBeL score | as P0 | as P1 | record |
|---|---:|---:|---:|---:|---:|
| baseline · epoch 78 | 100 | 0.290 ± 0.081 | 0.340 | 0.240 | W28 L70 D2 |
| baseline · epoch 0 | 32 | 0.000 ± 0.000 | 0.000 | 0.000 | W0 L32 D0 |
| k32 · epoch 58 | 60 | 0.033 ± 0.045 | 0.033 | 0.033 | W2 L58 D0 |
| depth2 · epoch 57 | 40 | 0.000 ± 0.000 | 0.000 | 0.000 | W0 L40 D0 |

| run | score vs AlphaZero at each checkpoint (epoch: score) |
|---|---:|
| baseline | 0: 0.00 · 10: 0.03 · 20: 0.06 · 30: 0.12 · 40: 0.22 · 50: 0.27 · 60: 0.27 · 70: 0.11 · 78 final: 0.29 |
| k32 | 0: 0.00 · 10: 0.00 · 20: 0.06 · 30: 0.06 · 40: 0.12 · 50: 0.12 · 58 final: 0.03 |
| depth2 | 0: 0.00 · 10: 0.00 · 20: 0.00 · 30: 0.00 · 40: 0.00 · 50: 0.00 · 57 final: 0.00 |

*32 / 12 / 16 games per checkpoint for baseline / depth2 / k32; the last entry is the final match.*

## Where ReBeL plays differently

Every measure below whose ReBeL − AlphaZero difference in **baseline · epoch 78** has a 95% interval excluding zero, generated from the tables that follow. Each is checked against **baseline · epoch 0**, where ReBeL searches with AlphaZero's own value function: a difference already there comes from the hidden-information search, not from training. With 100 games in that match and ~31 measures, expect one or two false positives at 95%; weigh a difference by its size and by whether the other runs agree.

- **cards played per game**: ReBeL 17.7 vs AlphaZero 17.3, Δ +0.5 [+0.2, +0.8] ✱ — **already at epoch 0** (+4.8 [+3.8, +5.7] ✱): comes with the search
- **attacks per game**: ReBeL 33.8 vs AlphaZero 36.5, Δ -2.8 [-3.6, -1.9] ✱ — **already at epoch 0** (-11.7 [-13.4, -10.0] ✱): comes with the search
- **pairs declared per game**: ReBeL 0.32 vs AlphaZero 0.15, Δ +0.17 [+0.06, +0.28] ✱ — **already at epoch 0** (+0.38 [+0.16, +0.62] ✱): comes with the search
- **hand at the unlock**: ReBeL 5.64 vs AlphaZero 6.36, Δ -0.72 [-1.06, -0.40] ✱ — **already at epoch 0** (-4.19 [-5.22, -3.25] ✱): comes with the search
- **hand margin at the unlock (own − opponent's)**: ReBeL -0.72 vs AlphaZero 0.72, Δ -1.44 [-2.12, -0.80] ✱ — **already at epoch 0** (-8.38 [-10.44, -6.50] ✱): comes with the search
- **mean own turn a card is played**: ReBeL 9.83 vs AlphaZero 10.39, Δ -0.56 [-0.75, -0.40] ✱ — **already at epoch 0** (-0.51 [-0.91, -0.03] ✱): comes with the search
- **mean own turn of a chosen flip**: ReBeL 11.14 vs AlphaZero 10.64, Δ +0.50 [+0.30, +0.70] ✱ — not significant at epoch 0 (+0.08 [-0.38, +0.58]): learned, or too few epoch-0 games to tell
- **turns face-down before a flip (flipped cards)**: ReBeL 1.15 vs AlphaZero 0.48, Δ +0.67 [+0.54, +0.80] ✱ — **already at epoch 0** (+0.39 [+0.20, +0.57] ✱): comes with the search
- **flipped by a cascade**: ReBeL 7.8% vs AlphaZero 5.0%, Δ +2.7 pp [+1.2, +4.3] ✱ — not significant at epoch 0 (+2.1 pp [-0.6, +5.2]): learned, or too few epoch-0 games to tell
- **face-down at the end**: ReBeL 0.7% vs AlphaZero 2.1%, Δ -1.5 pp [-2.3, -0.7] ✱ — **already at epoch 0** (-3.8 pp [-6.5, -1.6] ✱): comes with the search
- **base cards flipped by choice**: ReBeL 80.7% vs AlphaZero 72.0%, Δ +8.7 pp [+2.3, +14.7] ✱ — **already at epoch 0** (+13.5 pp [+2.1, +24.0] ✱): comes with the search
- **share of main actions that are plays**: ReBeL 25.6% vs AlphaZero 24.3%, Δ +1.3 pp [+0.8, +1.8] ✱ — **already at epoch 0** (+9.1 pp [+7.4, +10.9] ✱): comes with the search
- **share that are flips**: ReBeL 25.1% vs AlphaZero 24.0%, Δ +1.1 pp [+0.5, +1.8] ✱ — **already at epoch 0** (+6.8 pp [+5.2, +8.3] ✱): comes with the search
- **share that are attacks**: ReBeL 48.8% vs AlphaZero 51.5%, Δ -2.7 pp [-3.7, -1.6] ✱ — **already at epoch 0** (-16.5 pp [-19.7, -13.4] ✱): comes with the search
- **share that are pair declarations**: ReBeL 0.5% vs AlphaZero 0.2%, Δ +0.3 pp [+0.1, +0.4] ✱ — **already at epoch 0** (+0.6 pp [+0.3, +1.1] ✱): comes with the search
- **peeks at the opponent's cards (vs own)**: ReBeL 29.4% vs AlphaZero 60.2%, Δ -30.8 pp [-42.5, -19.0] ✱ — not significant at epoch 0 (-7.4 pp [-27.3, +14.9]): learned, or too few epoch-0 games to tell
- **own played cards on board that are face-down (turn start)**: ReBeL 26.1% vs AlphaZero 12.8%, Δ +13.3 pp [+10.6, +16.0] ✱ — **already at epoch 0** (+10.8 pp [+7.2, +15.0] ✱): comes with the search
- **own face-down played cards on board (turn start)**: ReBeL 0.90 vs AlphaZero 0.43, Δ +0.47 [+0.38, +0.57] ✱ — **already at epoch 0** (+0.38 [+0.26, +0.51] ✱): comes with the search
- **own face-down cards whose rank the opponent knows**: ReBeL 5.0% vs AlphaZero 2.2%, Δ +2.8 pp [+1.1, +4.5] ✱ — not significant at epoch 0 (-1.8 pp [-5.3, +1.7]): learned, or too few epoch-0 games to tell
- **opponent's face-down cards whose rank you know**: ReBeL 1.6% vs AlphaZero 4.1%, Δ -2.5 pp [-4.1, -1.0] ✱ — not significant at epoch 0 (+1.6 pp [-1.7, +5.0]): learned, or too few epoch-0 games to tell

## Style or losing?

A side that is losing plays differently — it spends its hand, stops attacking, gambles — so a difference between a weaker agent and a stronger one can be the scoreline rather than the agent. **baseline · epoch 78** split by result: a difference that holds in the games **ReBeL won** cannot be what losing looks like. Draws are left out. (The epoch-0, k32 and depth2 matches are almost all losses, so they cannot be split this way, and their differences carry this confound in full.)

| measure | ReBeL won (28 games): ReBeL / AZ | ReBeL won: Δ [95% CI] | ReBeL lost (70 games): ReBeL / AZ | ReBeL lost: Δ [95% CI] |
|---|---:|---:|---:|---:|
| turns face-down before a flip (flipped cards) | 0.90 / 0.59 | +0.30 [+0.11, +0.51] ✱ | 1.24 / 0.43 | +0.82 [+0.68, +0.96] ✱ |
| own played cards on board that are face-down (turn start) | 20.8% / 15.0% | +5.8 pp [+1.7, +10.0] ✱ | 28.3% / 12.1% | +16.3 pp [+13.0, +19.7] ✱ |
| own face-down played cards on board (turn start) | 0.74 / 0.47 | +0.27 [+0.13, +0.42] ✱ | 0.97 / 0.42 | +0.55 [+0.44, +0.67] ✱ |
| never flipped (share of played cards) | 5.9% / 6.0% | -0.1 pp [-3.5, +3.2] | 5.4% / 7.0% | -1.6 pp [-3.3, +0.1] |
| killed face-down | 5.9% / 7.3% | -1.5 pp [-5.2, +2.1] | 7.4% / 6.3% | +1.1 pp [-0.6, +2.8] |
| mean own turn a card is played | 10.04 / 10.51 | -0.48 [-0.85, -0.08] ✱ | 9.74 / 10.34 | -0.61 [-0.81, -0.39] ✱ |
| mean own turn of a chosen flip | 10.99 / 10.78 | +0.20 [-0.19, +0.64] | 11.20 / 10.58 | +0.62 [+0.38, +0.87] ✱ |
| base cards flipped by choice | 72.6% / 78.6% | -6.0 pp [-18.5, +6.0] | 83.8% / 68.6% | +15.2 pp [+8.8, +22.1] ✱ |
| hand at the unlock | 6.25 / 6.14 | +0.11 [-0.32, +0.59] | 5.36 / 6.49 | -1.13 [-1.51, -0.75] ✱ |
| attacks per game | 37.0 / 33.5 | +3.5 [+2.2, +4.9] ✱ | 32.5 / 37.7 | -5.2 [-5.9, -4.6] ✱ |
| pairs declared per game | 0.32 / 0.21 | +0.11 [-0.14, +0.36] | 0.31 / 0.11 | +0.20 [+0.07, +0.33] ✱ |
| attacks aimed at a face-down card | 13.1% / 11.0% | +2.2 pp [-1.2, +5.8] | 13.9% / 12.7% | +1.2 pp [-1.0, +3.5] |
| peeks at the opponent's cards (vs own) | 29.4% / 65.9% | -36.4 pp [-52.6, -19.9] ✱ | 29.7% / 56.3% | -26.6 pp [-43.0, -9.6] ✱ |
| peeks at a base card | 73.5% / 73.2% | +0.4 pp [-21.8, +21.3] | 69.3% / 59.2% | +10.2 pp [-0.3, +20.8] |
| own face-down cards whose rank the opponent knows | 9.9% / 1.7% | +8.2 pp [+4.5, +12.7] ✱ | 3.3% / 2.5% | +0.8 pp [-1.0, +2.7] |
| opponent's face-down cards whose rank you know | 1.1% / 8.6% | -7.4 pp [-11.9, -3.8] ✱ | 1.8% / 2.5% | -0.7 pp [-2.2, +0.9] |

## Tempo and resources

Per player-game, from the engine's corpus of these games.

| measure | AZ self-play | baseline self-play | baseline · epoch 78: ReBeL / AZ | baseline · epoch 78: Δ [95% CI] | baseline · epoch 0: ReBeL / AZ | baseline · epoch 0: Δ [95% CI] | k32 · epoch 58: ReBeL / AZ | k32 · epoch 58: Δ [95% CI] | depth2 · epoch 57: ReBeL / AZ | depth2 · epoch 57: Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cards played per game | 17.3 | 17.5 | 17.7 / 17.3 | +0.5 [+0.2, +0.8] ✱ | 18.0 / 13.2 | +4.8 [+3.8, +5.7] ✱ | 17.9 / 15.6 | +2.4 [+2.0, +2.8] ✱ | 18.0 / 13.3 | +4.7 [+3.9, +5.5] ✱ |
| attacks per game | 34.7 | 35.3 | 33.8 / 36.5 | -2.8 [-3.6, -1.9] ✱ | 24.5 / 36.2 | -11.7 [-13.4, -10.0] ✱ | 29.0 / 36.5 | -7.5 [-8.5, -6.4] ✱ | 20.4 / 33.6 | -13.2 [-14.1, -12.4] ✱ |
| pairs declared per game | 0.10 | 0.32 | 0.32 / 0.15 | +0.17 [+0.06, +0.28] ✱ | 0.41 / 0.03 | +0.38 [+0.16, +0.62] ✱ | 0.58 / 0.05 | +0.53 [+0.37, +0.68] ✱ | 0.80 / 0.00 | +0.80 [+0.55, +1.07] ✱ |
| hand at the unlock | 6.48 | 5.84 | 5.64 / 6.36 | -0.72 [-1.06, -0.40] ✱ | 3.62 / 7.81 | -4.19 [-5.22, -3.25] ✱ | 4.55 / 6.77 | -2.22 [-2.63, -1.82] ✱ | 3.40 / 7.15 | -3.75 [-4.30, -3.17] ✱ |
| hand margin at the unlock (own − opponent's) | 0.00 | 0.00 | -0.72 / 0.72 | -1.44 [-2.12, -0.80] ✱ | -4.19 / 4.19 | -8.38 [-10.44, -6.50] ✱ | -2.22 / 2.22 | -4.43 [-5.27, -3.63] ✱ | -3.75 / 3.75 | -7.50 [-8.60, -6.35] ✱ |
| lane concentration | 0.87 | 0.88 | 0.87 / 0.88 | -0.01 [-0.02, +0.01] | 0.85 / 0.92 | -0.08 [-0.10, -0.06] ✱ | 0.86 / 0.92 | -0.06 [-0.08, -0.03] ✱ | 0.78 / 0.93 | -0.14 [-0.17, -0.11] ✱ |
| attack concentration | 0.89 | 0.90 | 0.90 / 0.91 | -0.01 [-0.02, +0.00] | 0.89 / 0.94 | -0.05 [-0.08, -0.02] ✱ | 0.90 / 0.94 | -0.04 [-0.06, -0.03] ✱ | 0.86 / 0.96 | -0.10 [-0.13, -0.08] ✱ |

- **cards played per game** — Every card played face-down is information withheld; fewer plays means a fuller hand.
- **attacks per game** — Aggression.
- **pairs declared per game** — A pair needs two face-up cards, so pairing is a choice to reveal.
- **hand at the unlock** — Cards still held when the piles empty. `FINDINGS.md` H2: each is a turn the opponent cannot close a lane.
- **hand margin at the unlock (own − opponent's)** — Who wins the hand race; in strong self-play the larger hand scores ~0.77.
- **lane concentration** — Share of plays in the two most-used lanes (2 of 3 lanes win).
- **attack concentration** — The same for attacks.

## Card timing

Cards played from hand (base cards excluded). Turns are the owner's own turns, 1-based.

| measure | AZ self-play | baseline self-play | baseline · epoch 78: ReBeL / AZ | baseline · epoch 78: Δ [95% CI] | baseline · epoch 0: ReBeL / AZ | baseline · epoch 0: Δ [95% CI] | k32 · epoch 58: ReBeL / AZ | k32 · epoch 58: Δ [95% CI] | depth2 · epoch 57: ReBeL / AZ | depth2 · epoch 57: Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean own turn a card is played | 10.52 | 9.80 | 9.83 / 10.39 | -0.56 [-0.75, -0.40] ✱ | 8.36 / 8.87 | -0.51 [-0.91, -0.03] ✱ | 8.97 / 9.64 | -0.67 [-0.98, -0.36] ✱ | 8.15 / 8.18 | -0.03 [-0.39, +0.34] |
| mean own turn of a chosen flip | 10.91 | 11.00 | 11.14 / 10.64 | +0.50 [+0.30, +0.70] ✱ | 9.28 / 9.20 | +0.08 [-0.38, +0.58] | 10.44 / 9.80 | +0.64 [+0.39, +0.90] ✱ | 8.91 / 8.17 | +0.74 [+0.21, +1.21] ✱ |
| turns face-down before a flip (flipped cards) | 0.53 | 1.15 | 1.15 / 0.48 | +0.67 [+0.54, +0.80] ✱ | 1.04 / 0.65 | +0.39 [+0.20, +0.57] ✱ | 1.33 / 0.59 | +0.74 [+0.59, +0.88] ✱ | 0.79 / 0.94 | -0.16 [-0.36, +0.05] |
| never flipped (share of played cards) | 5.5% | 8.4% | 5.5% / 6.7% | -1.1 pp [-2.6, +0.3] | 10.8% / 7.8% | +3.0 pp [+0.5, +5.7] ✱ | 8.6% / 7.2% | +1.5 pp [-0.9, +3.7] | 9.7% / 18.1% | -8.4 pp [-13.5, -3.7] ✱ |

- **mean own turn a card is played** — Earlier means spending the hand sooner.
- **mean own turn of a chosen flip** — When the owner decides to reveal.
- **turns face-down before a flip (flipped cards)** — **Concealment.** How long a card's rank stays hidden from the opponent before its owner reveals it.
- **never flipped (share of played cards)** — Cards whose rank was never shown by choice: killed hidden or still hidden at the end.

## Card fates

What became of each card played from hand; the four fates partition them. Base-card rows count the three base cards each player is dealt.

| measure | AZ self-play | baseline self-play | baseline · epoch 78: ReBeL / AZ | baseline · epoch 78: Δ [95% CI] | baseline · epoch 0: ReBeL / AZ | baseline · epoch 0: Δ [95% CI] | k32 · epoch 58: ReBeL / AZ | k32 · epoch 58: Δ [95% CI] | depth2 · epoch 57: ReBeL / AZ | depth2 · epoch 57: Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flipped by choice | 87.0% | 82.4% | 84.6% / 86.2% | -1.6 pp [-3.7, +0.2] | 81.1% / 88.0% | -6.9 pp [-10.3, -3.7] ✱ | 81.8% / 84.7% | -2.9 pp [-5.5, -0.2] ✱ | 85.1% / 76.3% | +8.9 pp [+4.0, +13.8] ✱ |
| flipped by a cascade | 5.1% | 6.2% | 7.8% / 5.0% | +2.7 pp [+1.2, +4.3] ✱ | 5.9% / 3.8% | +2.1 pp [-0.6, +5.2] | 6.3% / 6.8% | -0.5 pp [-2.7, +1.6] | 3.5% / 4.9% | -1.4 pp [-2.6, -0.1] ✱ |
| killed face-down | 5.9% | 10.2% | 6.9% / 6.6% | +0.3 pp [-1.2, +1.9] | 12.8% / 4.2% | +8.6 pp [+6.1, +11.1] ✱ | 11.9% / 4.9% | +7.0 pp [+4.9, +9.1] ✱ | 11.4% / 11.1% | +0.3 pp [-3.1, +3.5] |
| face-down at the end | 2.1% | 1.2% | 0.7% / 2.1% | -1.5 pp [-2.3, -0.7] ✱ | 0.2% / 4.0% | -3.8 pp [-6.5, -1.6] ✱ | 0.0% / 3.5% | -3.5 pp [-4.8, -2.4] ✱ | 0.0% / 7.7% | -7.7 pp [-9.5, -6.0] ✱ |
| base cards flipped by choice | 80.0% | 76.1% | 80.7% / 72.0% | +8.7 pp [+2.3, +14.7] ✱ | 81.2% / 67.7% | +13.5 pp [+2.1, +24.0] ✱ | 81.1% / 66.7% | +14.4 pp [+7.8, +21.1] ✱ | 77.5% / 64.2% | +13.3 pp [+2.5, +24.2] ✱ |
| mean own turn of a chosen base flip | 15.35 | 15.42 | 15.54 / 15.83 | -0.29 [-0.69, +0.09] | 14.49 / 14.65 | -0.16 [-0.70, +0.36] | 15.27 / 15.57 | -0.29 [-0.74, +0.14] | 14.27 / 14.83 | -0.56 [-0.90, -0.23] ✱ |

- **flipped by a cascade** — Turned up by another card's power.
- **killed face-down** — Hidden cards that died hidden: concealment held to the end, or a card left exposed to attack unrevealed.
- **base cards flipped by choice** — A base card is hidden from its owner too (`game_rules.md` §2), so flipping it is the only way to learn it.

## Hidden information in action

From replaying every recorded game through the engine and reading the mover's own observation before each action. The *AZ self-play* and *baseline self-play* columns here come from recorded self-play games (see the method note).

| measure | AZ self-play | baseline self-play | baseline · epoch 78: ReBeL / AZ | baseline · epoch 78: Δ [95% CI] | baseline · epoch 0: ReBeL / AZ | baseline · epoch 0: Δ [95% CI] | k32 · epoch 58: ReBeL / AZ | k32 · epoch 58: Δ [95% CI] | depth2 · epoch 57: ReBeL / AZ | depth2 · epoch 57: Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| share of main actions that are plays | 24.8% | 25.0% | 25.6% / 24.3% | +1.3 pp [+0.8, +1.8] ✱ | 30.0% / 21.0% | +9.1 pp [+7.4, +10.9] ✱ | 27.8% / 23.1% | +4.6 pp [+3.9, +5.3] ✱ | 31.7% / 22.5% | +9.1 pp [+7.5, +10.8] ✱ |
| share that are flips | 25.1% | 23.9% | 25.1% / 24.0% | +1.1 pp [+0.5, +1.8] ✱ | 28.4% / 21.7% | +6.8 pp [+5.2, +8.3] ✱ | 26.5% / 22.6% | +3.9 pp [+2.9, +4.9] ✱ | 31.1% / 20.4% | +10.6 pp [+9.6, +11.7] ✱ |
| share that are attacks | 50.0% | 50.6% | 48.8% / 51.5% | -2.7 pp [-3.7, -1.6] ✱ | 40.8% / 57.3% | -16.5 pp [-19.7, -13.4] ✱ | 44.9% / 54.2% | -9.3 pp [-10.9, -7.8] ✱ | 35.9% / 57.0% | -21.2 pp [-23.4, -19.1] ✱ |
| share that are pair declarations | 0.1% | 0.5% | 0.5% / 0.2% | +0.3 pp [+0.1, +0.4] ✱ | 0.7% / 0.0% | +0.6 pp [+0.3, +1.1] ✱ | 0.9% / 0.1% | +0.8 pp [+0.6, +1.1] ✱ | 1.4% / 0.0% | +1.4 pp [+1.0, +1.9] ✱ |
| attacks aimed at a face-down card | 10.8% | 17.0% | 13.6% / 12.2% | +1.4 pp [-0.6, +3.3] | 12.6% / 18.7% | -6.1 pp [-10.1, -2.3] ✱ | 12.9% / 17.0% | -4.1 pp [-6.5, -1.6] ✱ | 23.7% / 18.8% | +4.9 pp [+0.5, +9.3] ✱ |
| … of those, rank unknown to the attacker | 89.8% | 98.0% | 96.9% / 95.7% | +1.2 pp [-2.5, +4.6] | 94.9% / 96.3% | -1.4 pp [-9.3, +5.2] | 93.8% / 95.2% | -1.4 pp [-6.3, +2.9] | 89.6% / 98.0% | -8.4 pp [-14.7, -3.5] ✱ |
| attacks aimed at a base card | 12.4% | 11.3% | 10.5% / 11.2% | -0.6 pp [-1.6, +0.3] | 17.0% / 11.1% | +5.9 pp [+4.4, +7.6] ✱ | 13.8% / 10.0% | +3.7 pp [+2.3, +5.4] ✱ | 13.6% / 11.2% | +2.4 pp [+1.0, +4.0] ✱ |
| attacks made by a face-down attacker | 0.0% | 0.0% | 0.0% / 0.0% | +0.0 pp [+0.0, +0.0] | 0.0% / 0.0% | +0.0 pp [+0.0, +0.0] | 0.0% / 0.0% | +0.0 pp [+0.0, +0.0] | 0.0% / 0.0% | +0.0 pp [+0.0, +0.0] |
| peeks at the opponent's cards (vs own) | 64.5% | 35.1% | 29.4% / 60.2% | -30.8 pp [-42.5, -19.0] ✱ | 36.7% / 44.1% | -7.4 pp [-27.3, +14.9] | 40.2% / 55.6% | -15.3 pp [-26.9, -3.7] ✱ | 78.6% / 37.9% | +40.6 pp [+18.9, +62.7] ✱ |
| peeks at a base card | 73.8% | 68.5% | 70.6% / 64.6% | +6.0 pp [-2.9, +14.1] | 83.7% / 52.9% | +30.7 pp [+18.0, +43.9] ✱ | 80.4% / 65.3% | +15.2 pp [+7.4, +22.4] ✱ | 85.7% / 62.1% | +23.6 pp [+1.0, +44.6] ✱ |
| own played cards on board that are face-down (turn start) | 13.8% | 24.6% | 26.1% / 12.8% | +13.3 pp [+10.6, +16.0] ✱ | 27.7% / 16.9% | +10.8 pp [+7.2, +15.0] ✱ | 28.1% / 14.3% | +13.8 pp [+10.9, +16.7] ✱ | 16.8% / 17.5% | -0.7 pp [-3.8, +2.9] |
| own face-down played cards on board (turn start) | 0.41 | 0.91 | 0.90 / 0.43 | +0.47 [+0.38, +0.57] ✱ | 0.95 / 0.57 | +0.38 [+0.26, +0.51] ✱ | 1.09 / 0.52 | +0.56 [+0.45, +0.68] ✱ | 0.70 / 0.80 | -0.10 [-0.26, +0.08] |
| own face-down cards whose rank the opponent knows | 9.0% | 1.7% | 5.0% / 2.2% | +2.8 pp [+1.1, +4.5] ✱ | 3.0% / 4.8% | -1.8 pp [-5.3, +1.7] | 5.9% / 6.5% | -0.6 pp [-3.3, +2.0] | 3.1% / 15.6% | -12.6 pp [-17.5, -7.9] ✱ |
| opponent's face-down cards whose rank you know | 7.8% | 1.2% | 1.6% / 4.1% | -2.5 pp [-4.1, -1.0] ✱ | 4.0% / 2.4% | +1.6 pp [-1.7, +5.0] | 5.6% / 5.0% | +0.6 pp [-1.8, +3.1] | 14.0% / 2.6% | +11.4 pp [+7.1, +16.0] ✱ |

- **share that are flips** — A flip is a voluntary reveal.
- **attacks aimed at a face-down card** — **Attacking into the unknown.** A face-down target may be a Trap (3) or a card that wins the exchange; a determinized search "knows" what it is in every simulation.
- **… of those, rank unknown to the attacker** — The rest were peeked (a 4's Foresight) or otherwise known.
- **attacks made by a face-down attacker** — Attacking without revealing the attacker.
- **peeks at the opponent's cards (vs own)** — **What information is worth.** A 4's Foresight either scouts an opponent's hidden card or reveals one of your own base cards to you. In a determinized world every card is already "known", so that search has no direct reason to value a peek; ReBeL's does.
- **own played cards on board that are face-down (turn start)** — **Board secrecy**, sampled at the start of each own turn.
- **own face-down cards whose rank the opponent knows** — What the opponent has learned about your hidden cards (peeks, play history).
- **opponent's face-down cards whose rank you know** — What you have learned about theirs.

## Card by card (baseline · epoch 78)

The card-timing measures for each rank, played cards only. Per-rank samples are small (a few dozen cards a side), so read the pattern across ranks rather than any single row.

| rank | power | ReBeL | AlphaZero | Δ [95% CI] |
|---|---|---:|---:|---:|
| A | Action | 6.78 | 6.25 | +0.54 [+0.10, +0.98] ✱ |
| 2 | View | 7.09 | 9.18 | -2.09 [-3.28, -0.88] ✱ |
| 3 | Trap | 8.42 | 12.67 | -4.25 [-5.78, -2.84] ✱ |
| 4 | Foresight | 10.61 | 13.97 | -3.36 [-5.06, -1.63] ✱ |
| 5 | Flip | 7.99 | 11.51 | -3.52 [-4.62, -2.37] ✱ |
| 6 | Freeze | 14.22 | 18.99 | -4.78 [-6.13, -3.39] ✱ |
| 7 | Heal All | 9.73 | 8.66 | +1.06 [+0.15, +1.95] ✱ |
| 8 | Retaliate | 8.33 | 5.62 | +2.71 [+1.89, +3.56] ✱ |
| 9 | Nimble | 9.21 | 7.67 | +1.53 [+0.41, +2.57] ✱ |
| 10 | Twinstrike | 9.80 | 11.14 | -1.35 [-2.92, +0.18] |
| J | Taunt | 6.95 | 5.86 | +1.09 [+0.66, +1.51] ✱ |
| Q | Move | 17.02 | 14.35 | +2.67 [+1.93, +3.45] ✱ |
| K | Empower | 12.35 | 11.17 | +1.18 [-0.22, +2.54] |

*mean own play turn — baseline · epoch 78*

| rank | power | ReBeL | AlphaZero | Δ [95% CI] |
|---|---|---:|---:|---:|
| A | Action | 0.39 | 0.21 | +0.18 [+0.01, +0.38] ✱ |
| 2 | View | 1.76 | 0.38 | +1.38 [+0.85, +1.99] ✱ |
| 3 | Trap | 4.71 | 2.11 | +2.60 [+1.64, +3.56] ✱ |
| 4 | Foresight | 1.61 | 0.63 | +0.98 [+0.46, +1.49] ✱ |
| 5 | Flip | 1.68 | 0.55 | +1.13 [+0.57, +1.80] ✱ |
| 6 | Freeze | 0.74 | 0.64 | +0.10 [-0.32, +0.50] |
| 7 | Heal All | 0.70 | 0.20 | +0.50 [+0.28, +0.73] ✱ |
| 8 | Retaliate | 0.17 | 0.17 | +0.00 [-0.14, +0.14] |
| 9 | Nimble | 0.54 | 0.34 | +0.20 [-0.03, +0.46] |
| 10 | Twinstrike | 0.88 | 0.36 | +0.53 [-0.03, +1.12] |
| J | Taunt | 0.40 | 0.12 | +0.27 [+0.03, +0.64] ✱ |
| Q | Move | 0.28 | 0.49 | -0.21 [-0.67, +0.10] |
| K | Empower | 1.23 | 0.51 | +0.72 [+0.26, +1.11] ✱ |

*turns face-down before a flip — baseline · epoch 78*

| rank | power | ReBeL | AlphaZero | Δ [95% CI] |
|---|---|---:|---:|---:|
| A | Action | 0.7% | 0.7% | +0.0 pp [-2.1, +2.1] |
| 2 | View | 9.4% | 10.4% | -1.1 pp [-9.1, +6.4] |
| 3 | Trap | 0.0% | 6.4% | -6.4 pp [-11.1, -2.6] ✱ |
| 4 | Foresight | 14.3% | 21.0% | -6.7 pp [-15.6, +2.5] |
| 5 | Flip | 11.4% | 12.2% | -0.8 pp [-10.0, +8.6] |
| 6 | Freeze | 7.2% | 14.2% | -7.0 pp [-13.8, -0.3] ✱ |
| 7 | Heal All | 2.9% | 0.7% | +2.2 pp [-0.8, +5.6] |
| 8 | Retaliate | 1.5% | 0.8% | +0.8 pp [-1.6, +3.6] |
| 9 | Nimble | 2.6% | 6.6% | -3.9 pp [-8.3, +0.6] |
| 10 | Twinstrike | 4.8% | 3.2% | +1.6 pp [-2.5, +5.9] |
| J | Taunt | 0.7% | 0.7% | +0.0 pp [-2.0, +2.0] |
| Q | Move | 5.1% | 6.4% | -1.3 pp [-6.8, +4.3] |
| K | Empower | 12.2% | 5.4% | +6.8 pp [-0.7, +14.8] |

*never flipped — baseline · epoch 78*

| rank | power | ReBeL | AlphaZero | Δ [95% CI] |
|---|---|---:|---:|---:|
| A | Action | 0.7% | 0.7% | +0.0 pp [-2.1, +2.1] |
| 2 | View | 8.6% | 8.2% | +0.4 pp [-6.2, +6.7] |
| 3 | Trap | 27.6% | 33.0% | -5.4 pp [-14.6, +3.9] |
| 4 | Foresight | 12.7% | 16.1% | -3.4 pp [-11.8, +4.9] |
| 5 | Flip | 11.4% | 8.4% | +3.0 pp [-5.9, +11.6] |
| 6 | Freeze | 5.6% | 7.1% | -1.5 pp [-6.9, +3.8] |
| 7 | Heal All | 2.2% | 0.0% | +2.2 pp [+0.0, +5.0] |
| 8 | Retaliate | 1.5% | 0.8% | +0.8 pp [-1.6, +3.6] |
| 9 | Nimble | 2.0% | 5.9% | -3.9 pp [-7.8, +0.0] |
| 10 | Twinstrike | 4.0% | 2.4% | +1.6 pp [-2.1, +5.5] |
| J | Taunt | 0.7% | 0.7% | +0.0 pp [-2.0, +2.0] |
| Q | Move | 4.3% | 4.3% | +0.1 pp [-4.6, +4.9] |
| K | Empower | 10.1% | 4.6% | +5.5 pp [-2.2, +13.2] |

*killed face-down — baseline · epoch 78*
