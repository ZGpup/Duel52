# Duel 52 — ReBeL (d1k16-10h) against AlphaZero across search budgets

Generated 2026-12-14 04:54 UTC by `python -m duel52.rebel.grid` from the records in `runs/rebel-d1k16-10h/grid`. ReBeL is `d1k16-10h` epoch 430, trained at K = 16, depth 1; AlphaZero is `netmcts:models/duel52-32c-24h-best.d52nn`. Regenerate rather than edit.

## Reading notes, 2026-12-13

**The agent:** ReBeL after 10 hours of laptop training (epoch 430, depth 1, trained at K = 16), playing the shipped AlphaZero model. 400 games in each of nine cells, 3,600 in all.

### The short version

- **ReBeL is level with AlphaZero@64, a little behind @256, and well behind @1024.** At its trained setting it scores 0.499, 0.431 and 0.311.
- **At about equal thinking time it is slightly behind.** K = 16 and @256 both cost roughly 4.4 seconds a game (estimated from the match timings), and ReBeL scores 0.431 ± 0.049 there.
- **A larger K has not been shown to help.** Going from K = 8 to K = 32 makes each search about 7 times slower and adds 0.031 ± 0.038 across all opponents. There may be a small gain; these games cannot confirm one.
- **More simulations clearly help AlphaZero.** Going from @256 to @1024 costs ReBeL 0.121 ± 0.036.
- **ReBeL really does play differently, above all by hiding its cards longer.** That holds in all nine cells, including those where the two sides are evenly matched.

### What is ReBeL's own style

A difference counts here if it appears in the games ReBeL won and also in its own self-play. The two card-by-card points (which ranks it plays earlier, and which it hides longest) were only checked on all games pooled, so treat them as less certain.

- **It hides cards about twice as long.** A card it flips has been face-down for 1.06 of its own turns, against 0.48 for AlphaZero. About 23% of its played cards are face-down at the start of its turn, against 13%. Changing K or the opponent's strength barely moves either number. The earlier notes asked whether this would survive a ReBeL that wins half its games. Against @64 it does win half, and it does survive.
- **It plays the 3, 4, 5 and K about three turns earlier** than AlphaZero, and the Q, 9, A and 8 later.
- **It leaves nearly every rank hidden longer**, most of all the 3 (3.6 turns against 2.0), 2, K and 10. The Q is the one exception.
- **It declares about five times as many pairs**, 0.46 a game against 0.09. This is still a small part of the game, fewer than one every two games. After two hours of training it was not clear in ReBeL's wins; now it is.
- **It attacks face-down cards a little more often**, 15.6% of attacks against 13.5%. The gap is wider between the two agents' self-play, 19.7% against 10.8%.

### What is not style

- **Hand size and number of attacks** follow the result. The side that wins has the larger hand and attacks more, whichever agent it is.
- **Flipping base cards more often** shows up only in ReBeL's losses.
- **Who knows more of the other's hidden cards.** ReBeL knows 12% of AlphaZero's against 5% the other way, but in self-play the two agents look alike (8.4% and 7.8%). It comes from how the two styles meet, not from a habit of ReBeL's.

### One earlier reading was wrong

The 2-hour notes said ReBeL mostly peeks at its own cards (29% of peeks at the opponent's) and left it as an open question. This agent aims 71% at the opponent's cards, about the same as AlphaZero's 67%. Either training changed the habit or the first sample was too small. It should not be quoted as a ReBeL trait.

### What this does not show

- **That hiding cards wins games.** ReBeL hides slightly less in its wins than in its losses, and it is not the stronger agent. Testing this needs a version of ReBeL that is made to flip sooner.
- **That hiding cards is correct play.** ReBeL weighs what a flip gives away and AlphaZero's search does not, which is a plausible cause. But this ReBeL looks only one decision ahead and treats all possible hidden hands as equally likely.

---

K is how many hidden states per player ReBeL samples at each decision; @N is how many simulations AlphaZero runs per move. Only these change between cells, never the weights. Differences are ReBeL − AlphaZero within the same games, with 95% intervals that treat the deal as the unit. ✱ marks an interval that excludes 0; pp = percentage points.

## Contents

- [Reading notes, 2026-12-13](#reading-notes-2026-12-13)
- [Who won](#who-won)
- [Where ReBeL plays differently](#where-rebel-plays-differently)
- [Style or losing?](#style-or-losing)
- [Does search budget change the style?](#does-search-budget-change-the-style)
- [Tempo and resources](#tempo-and-resources)
- [Card timing](#card-timing)
- [Card fates](#card-fates)
- [Hidden information in action](#hidden-information-in-action)
- [Card by card](#card-by-card)

## Who won

ReBeL's score (1 win, ½ draw, 0 loss), 400 games a cell. Above 0.5, ReBeL wins more than it loses. Every cell plays the same deals from both seats. For progress: on the 100 games both played against `netmcts:models/duel52-32c-24h-best.d52nn@256`, `baseline` scored 0.290 and this checkpoint 0.370.

| ReBeL \ AlphaZero | @64 | @256 | @1024 |
|---|---:|---:|---:|
| K = 8 | 0.446 ± 0.047 | 0.451 ± 0.045 | 0.306 ± 0.042 |
| K = 16 (trained) | 0.499 ± 0.048 | 0.431 ± 0.049 | 0.311 ± 0.046 |
| K = 32 | 0.504 ± 0.045 | 0.446 ± 0.047 | 0.347 ± 0.045 |

*ReBeL's score*

| match | score | as P0 | as P1 | record |
|---|---:|---:|---:|---:|
| K=8 vs @64 | 0.446 ± 0.047 | 0.465 | 0.427 | W176 L219 D5 |
| K=8 vs @256 | 0.451 ± 0.045 | 0.477 | 0.425 | W179 L218 D3 |
| K=8 vs @1024 | 0.306 ± 0.042 | 0.297 | 0.315 | W121 L276 D3 |
| K=16 vs @64 | 0.499 ± 0.048 | 0.487 | 0.510 | W198 L199 D3 |
| K=16 vs @256 | 0.431 ± 0.049 | 0.435 | 0.427 | W171 L226 D3 |
| K=16 vs @1024 | 0.311 ± 0.046 | 0.295 | 0.328 | W122 L273 D5 |
| K=32 vs @64 | 0.504 ± 0.045 | 0.502 | 0.505 | W200 L197 D3 |
| K=32 vs @256 | 0.446 ± 0.047 | 0.458 | 0.435 | W178 L221 D1 |
| K=32 vs @1024 | 0.347 ± 0.045 | 0.347 | 0.347 | W138 L260 D2 |

| more hidden states for ReBeL | vs @64 | vs @256 | vs @1024 |
|---|---:|---:|---:|
| K = 8 → 16 | +0.052 ± 0.061 | -0.020 ± 0.055 | +0.005 ± 0.058 |
| K = 16 → 32 | +0.005 ± 0.060 | +0.015 ± 0.065 | +0.036 ± 0.060 |

*Change in ReBeL's score when K grows, on identical deals*

| more simulations for AlphaZero | K = 8 | K = 16 | K = 32 |
|---|---:|---:|---:|
| @64 → @256 | +0.005 ± 0.057 | -0.068 ± 0.061 ✱ | -0.058 ± 0.060 |
| @256 → @1024 | -0.145 ± 0.058 ✱ | -0.120 ± 0.062 ✱ | -0.099 ± 0.062 ✱ |

*Change in ReBeL's score when AlphaZero searches more, on identical deals*

## Where ReBeL plays differently

Measures whose ReBeL − AlphaZero difference, pooled over all cells, has a 95% interval excluding zero. With 31 measures, expect one or two false positives.

- **cards played per game**: ReBeL 17.2 vs AlphaZero 17.5, Δ -0.3 [-0.4, -0.2] ✱; significant in 6 of 9 cells; **holds in ReBeL's wins**
- **attacks per game**: ReBeL 34.6 vs AlphaZero 35.2, Δ -0.6 [-0.8, -0.3] ✱; significant in 3 of 9 cells; not shown in ReBeL's wins, so it may be the scoreline
- **pairs declared per game**: ReBeL 0.46 vs AlphaZero 0.09, Δ +0.37 [+0.34, +0.41] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **hand at the unlock**: ReBeL 5.98 vs AlphaZero 6.42, Δ -0.44 [-0.54, -0.34] ✱; significant in 9 of 9 cells; not shown in ReBeL's wins, so it may be the scoreline
- **hand margin at the unlock (own − opponent's)**: ReBeL -0.44 vs AlphaZero 0.44, Δ -0.88 [-1.08, -0.67] ✱; significant in 9 of 9 cells; not shown in ReBeL's wins, so it may be the scoreline
- **mean own turn a card is played**: ReBeL 9.74 vs AlphaZero 10.60, Δ -0.86 [-0.92, -0.80] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **mean own turn of a chosen flip**: ReBeL 11.08 vs AlphaZero 10.84, Δ +0.24 [+0.19, +0.30] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **turns face-down before a flip (flipped cards)**: ReBeL 1.06 vs AlphaZero 0.48, Δ +0.58 [+0.54, +0.61] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **never flipped (share of played cards)**: ReBeL 5.6% vs AlphaZero 7.9%, Δ -2.3 pp [-2.7, -1.9] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **flipped by choice**: ReBeL 83.0% vs AlphaZero 84.5%, Δ -1.6 pp [-2.1, -1.1] ✱; significant in 6 of 9 cells; not shown in ReBeL's wins, so it may be the scoreline
- **flipped by a cascade**: ReBeL 8.4% vs AlphaZero 4.4%, Δ +4.0 pp [+3.6, +4.4] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **killed face-down**: ReBeL 7.8% vs AlphaZero 9.1%, Δ -1.3 pp [-1.7, -0.9] ✱; significant in 7 of 9 cells; **holds in ReBeL's wins**
- **face-down at the end**: ReBeL 0.9% vs AlphaZero 2.0%, Δ -1.1 pp [-1.3, -0.9] ✱; significant in 9 of 9 cells; not shown in ReBeL's wins, so it may be the scoreline
- **base cards flipped by choice**: ReBeL 82.1% vs AlphaZero 73.4%, Δ +8.7 pp [+7.4, +10.0] ✱; significant in 9 of 9 cells; not shown in ReBeL's wins, so it may be the scoreline
- **share that are pair declarations**: ReBeL 0.7% vs AlphaZero 0.1%, Δ +0.5 pp [+0.5, +0.6] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **attacks aimed at a face-down card**: ReBeL 15.6% vs AlphaZero 13.5%, Δ +2.0 pp [+1.6, +2.4] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **attacks aimed at a base card**: ReBeL 11.1% vs AlphaZero 11.6%, Δ -0.6 pp [-0.7, -0.4] ✱; significant in 4 of 9 cells; **holds in ReBeL's wins**
- **peeks at the opponent's cards (vs own)**: ReBeL 70.7% vs AlphaZero 67.2%, Δ +3.6 pp [+1.5, +5.8] ✱; significant in 3 of 9 cells; not shown in ReBeL's wins, so it may be the scoreline
- **peeks at a base card**: ReBeL 78.1% vs AlphaZero 65.1%, Δ +13.0 pp [+10.6, +15.3] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **own played cards on board that are face-down (turn start)**: ReBeL 23.3% vs AlphaZero 13.5%, Δ +9.8 pp [+9.1, +10.5] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **own face-down played cards on board (turn start)**: ReBeL 0.82 vs AlphaZero 0.41, Δ +0.41 [+0.38, +0.44] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **own face-down cards whose rank the opponent knows**: ReBeL 6.4% vs AlphaZero 13.7%, Δ -7.3 pp [-8.3, -6.4] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**
- **opponent's face-down cards whose rank you know**: ReBeL 12.1% vs AlphaZero 5.3%, Δ +6.8 pp [+5.9, +7.7] ✱; significant in 9 of 9 cells; **holds in ReBeL's wins**

## Style or losing?

The losing side plays differently whoever it is, so a difference counts as ReBeL's style only if it also holds in the games ReBeL won. All cells pooled; draws left out.

| measure | ReBeL won (1483 games): ReBeL / AZ | won: Δ [95% CI] | ReBeL lost (2089 games): ReBeL / AZ | lost: Δ [95% CI] |
|---|---:|---:|---:|---:|
| turns face-down before a flip (flipped cards) | 1.02 / 0.53 | +0.49 [+0.44, +0.54] ✱ | 1.08 / 0.45 | +0.62 [+0.59, +0.67] ✱ |
| own played cards on board that are face-down (turn start) | 20.8% / 15.5% | +5.3 pp [+4.3, +6.4] ✱ | 25.2% / 12.4% | +12.8 pp [+12.0, +13.6] ✱ |
| own face-down played cards on board (turn start) | 0.79 / 0.44 | +0.35 [+0.31, +0.39] ✱ | 0.83 / 0.39 | +0.44 [+0.41, +0.47] ✱ |
| never flipped (share of played cards) | 5.5% / 10.1% | -4.6 pp [-5.2, -4.0] ✱ | 5.7% / 6.3% | -0.6 pp [-1.0, -0.1] ✱ |
| killed face-down | 7.1% / 11.6% | -4.5 pp [-5.1, -3.9] ✱ | 8.2% / 7.2% | +0.9 pp [+0.5, +1.4] ✱ |
| mean own turn a card is played | 9.41 / 10.36 | -0.96 [-1.05, -0.88] ✱ | 9.95 / 10.76 | -0.82 [-0.89, -0.74] ✱ |
| mean own turn of a chosen flip | 10.72 / 10.59 | +0.13 [+0.06, +0.22] ✱ | 11.30 / 11.01 | +0.29 [+0.22, +0.35] ✱ |
| base cards flipped by choice | 76.6% / 76.8% | -0.1 pp [-2.1, +1.9] | 85.9% / 70.9% | +15.0 pp [+13.5, +16.4] ✱ |
| hand at the unlock | 6.44 / 5.89 | +0.55 [+0.39, +0.69] ✱ | 5.66 / 6.80 | -1.13 [-1.23, -1.04] ✱ |
| attacks per game | 36.0 / 31.4 | +4.6 [+4.3, +4.9] ✱ | 33.6 / 37.8 | -4.3 [-4.4, -4.1] ✱ |
| pairs declared per game | 0.47 / 0.12 | +0.35 [+0.30, +0.40] ✱ | 0.45 / 0.07 | +0.39 [+0.35, +0.42] ✱ |
| attacks aimed at a face-down card | 16.9% / 14.5% | +2.4 pp [+1.7, +3.0] ✱ | 14.6% / 12.9% | +1.7 pp [+1.2, +2.2] ✱ |
| peeks at the opponent's cards (vs own) | 66.0% / 72.4% | -6.4 pp [-9.8, -3.0] ✱ | 73.3% / 62.8% | +10.5 pp [+7.6, +13.2] ✱ |
| peeks at a base card | 75.9% / 68.7% | +7.2 pp [+3.9, +10.3] ✱ | 79.3% / 62.3% | +17.0 pp [+14.0, +19.9] ✱ |
| own face-down cards whose rank the opponent knows | 7.5% / 10.9% | -3.5 pp [-4.8, -2.1] ✱ | 5.6% / 15.7% | -10.1 pp [-11.2, -8.9] ✱ |
| opponent's face-down cards whose rank you know | 9.5% / 6.3% | +3.3 pp [+2.0, +4.5] ✱ | 13.9% / 4.6% | +9.3 pp [+8.3, +10.4] ✱ |

## Does search budget change the style?

The same measure in every cell. A trait that fades as K grows may come from sampling too few hidden states; one that moves along a row is a response to a stronger opponent.

| ReBeL \ AlphaZero | @64 | @256 | @1024 |
|---|---:|---:|---:|
| K = 8 | 1.03 / 0.49 ✱ | 1.04 / 0.47 ✱ | 1.07 / 0.46 ✱ |
| K = 16 | 1.06 / 0.51 ✱ | 1.06 / 0.48 ✱ | 1.04 / 0.49 ✱ |
| K = 32 | 1.07 / 0.50 ✱ | 1.09 / 0.48 ✱ | 1.07 / 0.47 ✱ |

*turns face-down before a flip (flipped cards): ReBeL / AlphaZero*

| ReBeL \ AlphaZero | @64 | @256 | @1024 |
|---|---:|---:|---:|
| K = 8 | 22.9% / 13.6% ✱ | 22.6% / 13.1% ✱ | 23.9% / 12.4% ✱ |
| K = 16 | 23.5% / 14.1% ✱ | 22.9% / 13.7% ✱ | 23.1% / 13.3% ✱ |
| K = 32 | 23.2% / 14.1% ✱ | 24.1% / 14.0% ✱ | 23.6% / 13.3% ✱ |

*own played cards on board that are face-down (turn start): ReBeL / AlphaZero*

| ReBeL \ AlphaZero | @64 | @256 | @1024 |
|---|---:|---:|---:|
| K = 8 | 75.4% / 66.4% ✱ | 72.1% / 68.3% | 71.2% / 64.0% ✱ |
| K = 16 | 69.4% / 70.4% | 70.6% / 68.0% | 72.7% / 64.6% ✱ |
| K = 32 | 68.2% / 67.7% | 67.8% / 68.4% | 69.4% / 66.4% |

*peeks at the opponent's cards (vs own): ReBeL / AlphaZero*

| ReBeL \ AlphaZero | @64 | @256 | @1024 |
|---|---:|---:|---:|
| K = 8 | 0.42 / 0.07 ✱ | 0.45 / 0.08 ✱ | 0.45 / 0.07 ✱ |
| K = 16 | 0.45 / 0.12 ✱ | 0.52 / 0.09 ✱ | 0.42 / 0.08 ✱ |
| K = 32 | 0.51 / 0.11 ✱ | 0.44 / 0.06 ✱ | 0.47 / 0.11 ✱ |

*pairs declared per game: ReBeL / AlphaZero*

## Tempo and resources

All cells pooled, then the ReBeL − AlphaZero difference in each cell.

| measure | AZ self-play @256 | ReBeL self-play K=16 | pooled: ReBeL / AZ | pooled: Δ [95% CI] | Δ K=8 @64 | Δ K=8 @256 | Δ K=8 @1024 | Δ K=16 @64 | Δ K=16 @256 | Δ K=16 @1024 | Δ K=32 @64 | Δ K=32 @256 | Δ K=32 @1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cards played per game | 17.3 | 17.4 | 17.2 / 17.5 | -0.3 [-0.4, -0.2] ✱ | -0.5 ✱ | -0.5 ✱ | +0.1 | -0.6 ✱ | -0.5 ✱ | +0.1 | -0.7 ✱ | -0.4 ✱ | +0.0 |
| attacks per game | 34.7 | 35.2 | 34.6 / 35.2 | -0.6 [-0.8, -0.3] ✱ | -0.3 | -0.3 | -1.9 ✱ | +0.5 | -0.3 | -1.7 ✱ | +0.4 | -0.2 | -1.5 ✱ |
| pairs declared per game | 0.10 | 0.48 | 0.46 / 0.09 | +0.37 [+0.34, +0.41] ✱ | +0.34 ✱ | +0.36 ✱ | +0.38 ✱ | +0.32 ✱ | +0.43 ✱ | +0.35 ✱ | +0.40 ✱ | +0.38 ✱ | +0.36 ✱ |
| hand at the unlock | 6.48 | 5.98 | 5.98 / 6.42 | -0.44 [-0.54, -0.34] ✱ | -0.27 ✱ | -0.33 ✱ | -0.74 ✱ | -0.28 ✱ | -0.28 ✱ | -0.68 ✱ | -0.33 ✱ | -0.46 ✱ | -0.61 ✱ |
| hand margin at the unlock (own − opponent's) | 0.00 | 0.00 | -0.44 / 0.44 | -0.88 [-1.08, -0.67] ✱ | -0.55 ✱ | -0.65 ✱ | -1.47 ✱ | -0.56 ✱ | -0.56 ✱ | -1.37 ✱ | -0.65 ✱ | -0.92 ✱ | -1.22 ✱ |
| lane concentration | 0.87 | 0.86 | 0.87 / 0.87 | +0.00 [-0.00, +0.01] | -0.00 | +0.01 | -0.01 | +0.00 | +0.01 | -0.00 | +0.00 | +0.00 | +0.01 |
| attack concentration | 0.89 | 0.89 | 0.89 / 0.89 | +0.00 [-0.00, +0.00] | -0.00 | +0.01 | -0.00 | +0.01 | +0.00 | -0.01 ✱ | +0.00 | -0.00 | +0.00 |

- **cards played per game** — Every card played face-down is information withheld; fewer plays means a fuller hand.
- **attacks per game** — Aggression.
- **pairs declared per game** — A pair needs two face-up cards, so pairing is a choice to reveal.
- **hand at the unlock** — Cards still held when the piles empty. `FINDINGS.md` H2: each is a turn the opponent cannot close a lane.
- **hand margin at the unlock (own − opponent's)** — Who wins the hand race; in strong self-play the larger hand scores ~0.77.
- **lane concentration** — Share of plays in the two most-used lanes (2 of 3 lanes win).
- **attack concentration** — The same for attacks.

## Card timing

All cells pooled, then the ReBeL − AlphaZero difference in each cell.

| measure | AZ self-play @256 | ReBeL self-play K=16 | pooled: ReBeL / AZ | pooled: Δ [95% CI] | Δ K=8 @64 | Δ K=8 @256 | Δ K=8 @1024 | Δ K=16 @64 | Δ K=16 @256 | Δ K=16 @1024 | Δ K=32 @64 | Δ K=32 @256 | Δ K=32 @1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean own turn a card is played | 10.52 | 9.85 | 9.74 / 10.60 | -0.86 [-0.92, -0.80] ✱ | -0.79 ✱ | -0.89 ✱ | -0.81 ✱ | -0.85 ✱ | -0.90 ✱ | -0.73 ✱ | -0.96 ✱ | -0.97 ✱ | -0.84 ✱ |
| mean own turn of a chosen flip | 10.91 | 11.01 | 11.08 / 10.84 | +0.24 [+0.19, +0.30] ✱ | +0.29 ✱ | +0.25 ✱ | +0.33 ✱ | +0.20 ✱ | +0.23 ✱ | +0.33 ✱ | +0.14 ✱ | +0.19 ✱ | +0.21 ✱ |
| turns face-down before a flip (flipped cards) | 0.53 | 0.99 | 1.06 / 0.48 | +0.58 [+0.54, +0.61] ✱ | +0.54 ✱ | +0.57 ✱ | +0.60 ✱ | +0.55 ✱ | +0.58 ✱ | +0.55 ✱ | +0.58 ✱ | +0.61 ✱ | +0.60 ✱ |
| never flipped (share of played cards) | 5.5% | 9.1% | 5.6% / 7.9% | -2.3 pp [-2.7, -1.9] ✱ | -2.7 pp ✱ | -2.3 pp ✱ | -1.6 pp ✱ | -2.1 pp ✱ | -2.8 pp ✱ | -1.9 pp ✱ | -2.9 pp ✱ | -2.6 pp ✱ | -1.5 pp ✱ |

- **mean own turn a card is played** — Earlier means spending the hand sooner.
- **mean own turn of a chosen flip** — When the owner decides to reveal.
- **turns face-down before a flip (flipped cards)** — **Concealment.** How long a card's rank stays hidden from the opponent before its owner reveals it.
- **never flipped (share of played cards)** — Cards whose rank was never shown by choice: killed hidden or still hidden at the end.

## Card fates

All cells pooled, then the ReBeL − AlphaZero difference in each cell.

| measure | AZ self-play @256 | ReBeL self-play K=16 | pooled: ReBeL / AZ | pooled: Δ [95% CI] | Δ K=8 @64 | Δ K=8 @256 | Δ K=8 @1024 | Δ K=16 @64 | Δ K=16 @256 | Δ K=16 @1024 | Δ K=32 @64 | Δ K=32 @256 | Δ K=32 @1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flipped by choice | 87.0% | 79.8% | 83.0% / 84.5% | -1.6 pp [-2.1, -1.1] ✱ | -0.6 pp | -1.0 pp | -2.0 pp ✱ | -1.7 pp ✱ | -1.0 pp | -2.1 pp ✱ | -1.3 pp ✱ | -1.9 pp ✱ | -2.7 pp ✱ |
| flipped by a cascade | 5.1% | 6.9% | 8.4% / 4.4% | +4.0 pp [+3.6, +4.4] ✱ | +3.8 pp ✱ | +3.5 pp ✱ | +3.8 pp ✱ | +3.9 pp ✱ | +4.1 pp ✱ | +4.6 pp ✱ | +3.8 pp ✱ | +4.4 pp ✱ | +4.2 pp ✱ |
| killed face-down | 5.9% | 12.5% | 7.8% / 9.1% | -1.3 pp [-1.7, -0.9] ✱ | -2.3 pp ✱ | -1.4 pp ✱ | -0.3 pp | -1.7 pp ✱ | -1.7 pp ✱ | -1.0 pp ✱ | -1.8 pp ✱ | -1.4 pp ✱ | -0.2 pp |
| face-down at the end | 2.1% | 0.9% | 0.9% / 2.0% | -1.1 pp [-1.3, -0.9] ✱ | -0.8 pp ✱ | -1.1 pp ✱ | -1.4 pp ✱ | -0.5 pp ✱ | -1.4 pp ✱ | -1.5 pp ✱ | -0.7 pp ✱ | -1.1 pp ✱ | -1.3 pp ✱ |
| base cards flipped by choice | 80.0% | 75.1% | 82.1% / 73.4% | +8.7 pp [+7.4, +10.0] ✱ | +8.2 pp ✱ | +9.2 pp ✱ | +11.7 pp ✱ | +4.9 pp ✱ | +8.7 pp ✱ | +12.0 pp ✱ | +8.6 pp ✱ | +5.1 pp ✱ | +10.0 pp ✱ |
| mean own turn of a chosen base flip | 15.35 | 15.51 | 15.46 / 15.44 | +0.02 [-0.04, +0.09] | -0.03 | +0.00 | -0.01 | +0.01 | +0.06 | -0.18 ✱ | +0.19 ✱ | +0.19 ✱ | -0.06 |

- **flipped by a cascade** — Turned up by another card's power.
- **killed face-down** — Hidden cards that died hidden: concealment held to the end, or a card left exposed to attack unrevealed.
- **base cards flipped by choice** — A base card is hidden from its owner too (`game_rules.md` §2), so flipping it is the only way to learn it.

## Hidden information in action

All cells pooled, then the ReBeL − AlphaZero difference in each cell.

| measure | AZ self-play @256 | ReBeL self-play K=16 | pooled: ReBeL / AZ | pooled: Δ [95% CI] | Δ K=8 @64 | Δ K=8 @256 | Δ K=8 @1024 | Δ K=16 @64 | Δ K=16 @256 | Δ K=16 @1024 | Δ K=32 @64 | Δ K=32 @256 | Δ K=32 @1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| share of main actions that are plays | 24.8% | 25.2% | 24.9% / 25.1% | -0.2 pp [-0.3, +0.0] | -0.4 pp ✱ | -0.5 pp ✱ | +0.7 pp ✱ | -0.7 pp ✱ | -0.5 pp ✱ | +0.6 pp ✱ | -0.8 pp ✱ | -0.3 pp | +0.5 pp ✱ |
| share that are flips | 25.1% | 23.3% | 24.3% / 24.4% | -0.1 pp [-0.3, +0.1] | -0.1 pp | -0.2 pp | +0.6 pp ✱ | -0.8 pp ✱ | -0.2 pp | +0.5 pp ✱ | -0.6 pp ✱ | -0.5 pp ✱ | +0.2 pp |
| share that are attacks | 50.0% | 50.8% | 50.1% / 50.4% | -0.3 pp [-0.6, +0.1] | +0.1 pp | +0.1 pp | -1.8 pp ✱ | +1.0 pp ✱ | +0.1 pp | -1.6 pp ✱ | +0.9 pp ✱ | +0.2 pp | -1.2 pp ✱ |
| share that are pair declarations | 0.1% | 0.7% | 0.7% / 0.1% | +0.5 pp [+0.5, +0.6] ✱ | +0.5 pp ✱ | +0.5 pp ✱ | +0.6 pp ✱ | +0.5 pp ✱ | +0.6 pp ✱ | +0.5 pp ✱ | +0.6 pp ✱ | +0.6 pp ✱ | +0.5 pp ✱ |
| attacks aimed at a face-down card | 10.8% | 19.7% | 15.6% / 13.5% | +2.0 pp [+1.6, +2.4] ✱ | +3.5 pp ✱ | +1.7 pp ✱ | +1.5 pp ✱ | +1.9 pp ✱ | +2.0 pp ✱ | +2.6 pp ✱ | +2.1 pp ✱ | +1.3 pp ✱ | +1.7 pp ✱ |
| … of those, rank unknown to the attacker | 89.8% | 95.5% | 93.4% / 93.7% | -0.3 pp [-1.1, +0.5] | -1.6 pp | +0.6 pp | -1.6 pp | +0.9 pp | +1.4 pp | -2.1 pp ✱ | +0.3 pp | +0.9 pp | -1.3 pp |
| attacks aimed at a base card | 12.4% | 10.8% | 11.1% / 11.6% | -0.6 pp [-0.7, -0.4] ✱ | -0.6 pp ✱ | -0.5 pp | -0.2 pp | -1.0 pp ✱ | -0.5 pp | -0.1 pp | -0.5 pp | -1.0 pp ✱ | -0.7 pp ✱ |
| attacks made by a face-down attacker | 0.0% | 0.0% | 0.0% / 0.0% | +0.0 pp [+0.0, +0.0] | +0.0 pp | +0.0 pp | +0.0 pp | +0.0 pp | +0.0 pp | +0.0 pp | +0.0 pp | +0.0 pp | +0.0 pp |
| peeks at the opponent's cards (vs own) | 64.5% | 69.7% | 70.7% / 67.2% | +3.6 pp [+1.5, +5.8] ✱ | +9.0 pp ✱ | +3.9 pp | +7.2 pp ✱ | -0.9 pp | +2.6 pp | +8.1 pp ✱ | +0.5 pp | -0.6 pp | +3.0 pp |
| peeks at a base card | 73.8% | 76.2% | 78.1% / 65.1% | +13.0 pp [+10.6, +15.3] ✱ | +14.4 pp ✱ | +11.7 pp ✱ | +11.3 pp ✱ | +13.4 pp ✱ | +15.1 pp ✱ | +12.6 pp ✱ | +11.6 pp ✱ | +13.0 pp ✱ | +13.4 pp ✱ |
| own played cards on board that are face-down (turn start) | 13.8% | 21.5% | 23.3% / 13.5% | +9.8 pp [+9.1, +10.5] ✱ | +9.3 pp ✱ | +9.5 pp ✱ | +11.5 pp ✱ | +9.4 pp ✱ | +9.3 pp ✱ | +9.8 pp ✱ | +9.1 pp ✱ | +10.1 pp ✱ | +10.3 pp ✱ |
| own face-down played cards on board (turn start) | 0.41 | 0.78 | 0.82 / 0.41 | +0.41 [+0.38, +0.44] ✱ | +0.38 ✱ | +0.41 ✱ | +0.44 ✱ | +0.40 ✱ | +0.40 ✱ | +0.38 ✱ | +0.40 ✱ | +0.44 ✱ | +0.41 ✱ |
| own face-down cards whose rank the opponent knows | 9.0% | 9.7% | 6.4% / 13.7% | -7.3 pp [-8.3, -6.4] ✱ | -7.8 pp ✱ | -7.0 pp ✱ | -7.9 pp ✱ | -6.5 pp ✱ | -6.9 pp ✱ | -7.9 pp ✱ | -7.4 pp ✱ | -7.0 pp ✱ | -7.6 pp ✱ |
| opponent's face-down cards whose rank you know | 7.8% | 8.4% | 12.1% / 5.3% | +6.8 pp [+5.9, +7.7] ✱ | +7.2 pp ✱ | +6.5 pp ✱ | +7.2 pp ✱ | +6.1 pp ✱ | +6.4 pp ✱ | +7.3 pp ✱ | +6.9 pp ✱ | +6.5 pp ✱ | +7.0 pp ✱ |

- **share that are flips** — A flip is a voluntary reveal.
- **attacks aimed at a face-down card** — **Attacking into the unknown.** A face-down target may be a Trap (3) or a card that wins the exchange; a determinized search "knows" what it is in every simulation.
- **… of those, rank unknown to the attacker** — The rest were peeked (a 4's Foresight) or otherwise known.
- **attacks made by a face-down attacker** — Attacking without revealing the attacker.
- **peeks at the opponent's cards (vs own)** — **What information is worth.** A 4's Foresight either scouts an opponent's hidden card or reveals one of your own base cards to you. In a determinized world every card is already "known", so that search has no direct reason to value a peek; ReBeL's does.
- **own played cards on board that are face-down (turn start)** — **Board secrecy**, sampled at the start of each own turn.
- **own face-down cards whose rank the opponent knows** — What the opponent has learned about your hidden cards (peeks, play history).
- **opponent's face-down cards whose rank you know** — What you have learned about theirs.

## Card by card

The card-timing measures for each rank, played cards only, all cells pooled.

| rank | power | ReBeL | AlphaZero | Δ [95% CI] |
|---|---|---:|---:|---:|
| A | Action | 7.24 | 6.42 | +0.82 [+0.66, +0.98] ✱ |
| 2 | View | 9.28 | 9.88 | -0.60 [-0.97, -0.21] ✱ |
| 3 | Trap | 8.50 | 11.42 | -2.92 [-3.28, -2.56] ✱ |
| 4 | Foresight | 8.93 | 12.60 | -3.68 [-4.18, -3.17] ✱ |
| 5 | Flip | 8.28 | 11.54 | -3.26 [-3.66, -2.86] ✱ |
| 6 | Freeze | 18.40 | 18.45 | -0.05 [-0.43, +0.34] |
| 7 | Heal All | 8.54 | 9.40 | -0.86 [-1.19, -0.51] ✱ |
| 8 | Retaliate | 6.30 | 5.57 | +0.73 [+0.59, +0.87] ✱ |
| 9 | Nimble | 8.77 | 7.42 | +1.35 [+1.08, +1.61] ✱ |
| 10 | Twinstrike | 11.35 | 11.80 | -0.44 [-0.85, -0.07] ✱ |
| J | Taunt | 6.24 | 6.00 | +0.24 [+0.13, +0.35] ✱ |
| Q | Move | 16.61 | 14.89 | +1.73 [+1.49, +1.98] ✱ |
| K | Empower | 10.12 | 13.26 | -3.14 [-3.51, -2.76] ✱ |

*mean own play turn*

| rank | power | ReBeL | AlphaZero | Δ [95% CI] |
|---|---|---:|---:|---:|
| A | Action | 0.30 | 0.19 | +0.11 [+0.06, +0.15] ✱ |
| 2 | View | 1.47 | 0.35 | +1.12 [+1.01, +1.24] ✱ |
| 3 | Trap | 3.55 | 2.00 | +1.55 [+1.30, +1.80] ✱ |
| 4 | Foresight | 1.24 | 0.77 | +0.46 [+0.35, +0.58] ✱ |
| 5 | Flip | 1.27 | 0.61 | +0.67 [+0.55, +0.79] ✱ |
| 6 | Freeze | 0.55 | 0.44 | +0.11 [+0.03, +0.21] ✱ |
| 7 | Heal All | 0.61 | 0.29 | +0.31 [+0.25, +0.37] ✱ |
| 8 | Retaliate | 0.44 | 0.14 | +0.29 [+0.23, +0.36] ✱ |
| 9 | Nimble | 0.87 | 0.40 | +0.47 [+0.38, +0.56] ✱ |
| 10 | Twinstrike | 1.09 | 0.18 | +0.91 [+0.82, +1.02] ✱ |
| J | Taunt | 0.58 | 0.22 | +0.37 [+0.27, +0.46] ✱ |
| Q | Move | 0.29 | 0.39 | -0.10 [-0.17, -0.04] ✱ |
| K | Empower | 1.46 | 0.47 | +1.00 [+0.84, +1.16] ✱ |

*turns face-down before a flip*

| rank | power | ReBeL | AlphaZero | Δ [95% CI] |
|---|---|---:|---:|---:|
| A | Action | 1.1% | 2.1% | -1.1 pp [-1.7, -0.5] ✱ |
| 2 | View | 11.7% | 9.0% | +2.7 pp [+1.3, +4.3] ✱ |
| 3 | Trap | 1.5% | 3.4% | -1.9 pp [-2.6, -1.2] ✱ |
| 4 | Foresight | 11.5% | 18.4% | -6.8 pp [-8.7, -4.8] ✱ |
| 5 | Flip | 9.5% | 13.7% | -4.2 pp [-6.0, -2.4] ✱ |
| 6 | Freeze | 5.1% | 15.6% | -10.5 pp [-11.8, -9.1] ✱ |
| 7 | Heal All | 2.9% | 4.9% | -2.0 pp [-3.0, -0.9] ✱ |
| 8 | Retaliate | 1.5% | 1.1% | +0.4 pp [-0.1, +1.1] |
| 9 | Nimble | 7.3% | 6.6% | +0.7 pp [-0.8, +2.2] |
| 10 | Twinstrike | 7.1% | 4.7% | +2.4 pp [+1.3, +3.6] ✱ |
| J | Taunt | 2.4% | 1.2% | +1.2 pp [+0.4, +2.1] ✱ |
| Q | Move | 3.1% | 9.3% | -6.3 pp [-7.3, -5.1] ✱ |
| K | Empower | 8.0% | 12.6% | -4.6 pp [-6.1, -3.1] ✱ |

*never flipped*

| rank | power | ReBeL | AlphaZero | Δ [95% CI] |
|---|---|---:|---:|---:|
| A | Action | 1.1% | 2.0% | -1.0 pp [-1.6, -0.4] ✱ |
| 2 | View | 10.1% | 7.1% | +3.1 pp [+1.7, +4.5] ✱ |
| 3 | Trap | 39.2% | 45.2% | -6.0 pp [-8.5, -3.5] ✱ |
| 4 | Foresight | 9.6% | 14.5% | -4.9 pp [-6.8, -3.0] ✱ |
| 5 | Flip | 8.8% | 10.9% | -2.1 pp [-4.0, -0.3] ✱ |
| 6 | Freeze | 3.7% | 8.6% | -5.0 pp [-6.2, -3.8] ✱ |
| 7 | Heal All | 2.5% | 4.5% | -2.0 pp [-3.0, -1.0] ✱ |
| 8 | Retaliate | 1.3% | 1.0% | +0.3 pp [-0.2, +0.9] |
| 9 | Nimble | 6.5% | 6.3% | +0.2 pp [-1.2, +1.7] |
| 10 | Twinstrike | 6.2% | 3.3% | +2.9 pp [+1.9, +4.0] ✱ |
| J | Taunt | 2.4% | 1.2% | +1.2 pp [+0.3, +2.1] ✱ |
| Q | Move | 2.1% | 6.1% | -4.0 pp [-4.8, -3.0] ✱ |
| K | Empower | 6.8% | 10.6% | -3.8 pp [-5.3, -2.3] ✱ |

*killed face-down*
