# Duel 52 — self-play analysis: `base`

Generated 2026-12-14 01:39 UTC · corpus schema 1 · figures in [`rebel-base-3h.html`](rebel-base-3h.html)

- **variant** — base
- **ruleset** — base-2026-09/8e5b455c61d08e5d
- **the 2's power** — bottom
- **lanes** — 3, 2 to win
- **hand size** — 5
- **stalemate** — 20 quiet turns
- **deal seeds** — 900000001–900000100
- **models** — rebel-rebel-base-3h
- **games per model** — 200

Every agent plays **itself**. Intervals are 95% and clustered on the deal, since both games of a colour-paired deal hold the same cards. Turn numbers are the player's own turns, 1-based.

## Contents

- [Corpora](#corpora)
- [First vs second player](#first-vs-second-player)
- [Game shape](#game-shape)
- [Average card play turn](#average-card-play-turn)
- [Average card flip turn](#average-card-flip-turn)
- [Turns spent face-down](#turns-spent-face-down)
- [Hand size at the unlock](#hand-size-at-the-unlock)
- [Win rate with each card in the opening hand](#win-rate-with-each-card-in-the-opening-hand)
- [Win rate with each card in hand at the unlock](#win-rate-with-each-card-in-hand-at-the-unlock)
- [Pairs](#pairs)
- [How cards die: face-up or face-down](#how-cards-die-face-up-or-face-down)
- [What becomes of a face-down card](#what-becomes-of-a-face-down-card)
- [What a card is worth](#what-a-card-is-worth)

## Corpora

One agent per column, each playing **itself**. Every corpus in this document was played under the ruleset named in the header, and the reader refuses to merge two that were not. *Trained on* is the ruleset the checkpoint was stamped with; ⚠️ marks a control that played rules it was not trained on (`duel52 analyze --allow-cross-ruleset`). A deal is played twice with the seats swapped, so games = 2 × deals.

| model | agent | trained on | games | deals | chunks | card rows | games/sec | cpu time |
|---|---|---|---:|---:|---:|---:|---:|---:|
| rebel-rebel-base-3h | rebel-rebel-base-3h | — | 200 | 100 | 1 | 8,111 | 0.373 | 0.15 h |

## First vs second player

The score of whoever moved first, pooled over both halves of every colour-paired deal. 0.500 is no advantage. The interval is clustered on the deal, which is the unit that was randomised — both games of a pair hold the same cards.

| model | first-player score | P0 wins | P1 wins | draws | draw rate | separated from 0.500 |
|---|---:|---:|---:|---:|---:|---:|
| rebel-rebel-base-3h | 0.4750 ± 0.0702 | 93 | 103 | 4 | 2.00% | no |

*The figure is in [`rebel-base-3h.html`](rebel-base-3h.html#first-vs-second-player).*

## Game shape

Turns here are the game's, not one player's: a game of 42 turns is 21 each. The unlock is the turn the last draw pile emptied and base cards became attackable (`game_rules.md` §3) — until then a lane cannot be won, so it divides the game in two.

| model | mean turns | median | p10 – p90 | draw rate | stalemate / mutual / cap | reached unlock | mean unlock turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| rebel-rebel-base-3h | 46.1 | 46 | 42 – 50 | 2.00% | 0 / 4 / 0 | 100.0% | 13.0 |

## Average card play turn

The owner's own turn on which a card is played from hand, face-down. Base cards are excluded — they were never played. A low number is a card that goes down early, which is not the same as a card that goes face-up early.

| model | mean play turn | cards |
|---|---:|---:|
| rebel-rebel-base-3h | 10.059 ± 0.145 | 6,911 |

| rank | power | rebel-rebel-base-3h | n |
|---|---|---:|---:|
| A | Action | 9.22 ± 0.75 | 546 |
| 2 | View | 9.73 ± 0.56 | 573 |
| 3 | Trap | 12.54 ± 0.82 | 501 |
| 4 | Foresight | 8.98 ± 0.70 | 517 |
| 5 | Flip | 7.38 ± 0.52 | 550 |
| 6 | Freeze | 10.81 ± 0.85 | 481 |
| 7 | Heal All | 7.73 ± 0.46 | 582 |
| 8 | Retaliate | 10.49 ± 0.71 | 536 |
| 9 | Nimble | 8.66 ± 0.64 | 532 |
| 10 | Twinstrike | 10.57 ± 0.79 | 491 |
| J | Taunt | 6.70 ± 0.46 | 568 |
| Q | Move | 15.62 ± 0.56 | 521 |
| K | Empower | 13.36 ± 0.62 | 513 |

*The figure is in [`rebel-base-3h.html`](rebel-base-3h.html#average-card-play-turn).*

## Average card flip turn

The turn a card goes face-up. The main table counts **only flips its owner chose** — a card turned up by a cascade or by coming back after being killed went face-up without anyone deciding to, and averaging those in answers a different question. Base cards are tabled separately: they cannot be flipped before the unlock, so their timing is a fact about the unlock rather than about the card.

| model | mean flip turn (chosen) | flips | any cause |
|---|---:|---:|---:|
| rebel-rebel-base-3h | 11.11 ± 0.14 | 5,719 | 10.90 ± 0.14 |

| rank | power | rebel-rebel-base-3h | n |
|---|---|---:|---:|
| A | Action | 9.49 ± 0.76 | 502 |
| 2 | View | 11.81 ± 0.58 | 427 |
| 3 | Trap | 17.74 ± 0.78 | 247 |
| 4 | Foresight | 11.39 ± 0.84 | 389 |
| 5 | Flip | 8.61 ± 0.54 | 466 |
| 6 | Freeze | 12.37 ± 0.90 | 421 |
| 7 | Heal All | 8.46 ± 0.46 | 526 |
| 8 | Retaliate | 10.49 ± 0.76 | 503 |
| 9 | Nimble | 9.27 ± 0.71 | 442 |
| 10 | Twinstrike | 11.69 ± 0.88 | 410 |
| J | Taunt | 7.22 ± 0.49 | 488 |
| Q | Move | 15.84 ± 0.54 | 479 |
| K | Empower | 14.24 ± 0.68 | 419 |

*Flips the owner chose, played cards only.*

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | 9.29 ± 0.74 |
| 2 | View | 11.55 ± 0.55 |
| 3 | Trap | 14.78 ± 0.74 |
| 4 | Foresight | 10.64 ± 0.76 |
| 5 | Flip | 8.59 ± 0.54 |
| 6 | Freeze | 11.97 ± 0.86 |
| 7 | Heal All | 8.37 ± 0.46 |
| 8 | Retaliate | 10.51 ± 0.75 |
| 9 | Nimble | 9.04 ± 0.69 |
| 10 | Twinstrike | 11.42 ± 0.84 |
| J | Taunt | 7.04 ± 0.46 |
| Q | Move | 15.76 ± 0.55 |
| K | Empower | 14.07 ± 0.68 |

*Any cause — chosen, cascaded, or sprung.*

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | 14.75 ± 0.49 |
| 2 | View | 15.49 ± 0.69 |
| 3 | Trap | 15.16 ± 0.55 |
| 4 | Foresight | 15.70 ± 0.60 |
| 5 | Flip | 15.86 ± 0.53 |
| 6 | Freeze | 16.06 ± 0.69 |
| 7 | Heal All | 14.61 ± 0.40 |
| 8 | Retaliate | 15.48 ± 0.71 |
| 9 | Nimble | 15.83 ± 0.64 |
| 10 | Twinstrike | 15.91 ± 0.64 |
| J | Taunt | 15.08 ± 0.55 |
| Q | Move | 14.71 ± 0.45 |
| K | Empower | 14.98 ± 0.54 |

*Base cards, any cause.*

*The figure is in [`rebel-base-3h.html`](rebel-base-3h.html#average-card-flip-turn).*

## Turns spent face-down

Measured in the owner's own turns, so a card flipped on the turn it was played is **0**. Three columns because one number would be a lie by omission: a rank that is flipped fast *and* killed fast has a short tenure for two different reasons.

* **among flipped** — cards that were eventually turned face-up. The decision.
* **never flipped** — the share that were not, whether killed hidden or still hidden at the end. This is the censoring, stated rather than dropped.
* **to exit** — every played card, counting a hidden death or the end of the game as the end of its tenure. How long a card actually spends hidden.

| model | mean turns face-down (among flipped) | never flipped | mean turns to exit (all cards) |
|---|---:|---:|---:|
| rebel-rebel-base-3h | 0.95 ± 0.06 | 8.1% | 1.04 ± 0.06 |

| rank | power | rebel-rebel-base-3h | n |
|---|---|---:|---:|
| A | Action | 0.15 ± 0.05 | 540 |
| 2 | View | 1.79 ± 0.24 | 480 |
| 3 | Trap | 2.40 ± 0.32 | 487 |
| 4 | Foresight | 1.70 ± 0.25 | 442 |
| 5 | Flip | 1.31 ± 0.20 | 481 |
| 6 | Freeze | 1.17 ± 0.36 | 446 |
| 7 | Heal All | 0.75 ± 0.13 | 555 |
| 8 | Retaliate | 0.24 ± 0.05 | 511 |
| 9 | Nimble | 0.73 ± 0.15 | 480 |
| 10 | Twinstrike | 0.95 ± 0.24 | 441 |
| J | Taunt | 0.34 ± 0.10 | 555 |
| Q | Move | 0.19 ± 0.05 | 497 |
| K | Empower | 1.00 ± 0.15 | 438 |

*Turns face-down before being flipped, by rank.*

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | 0.011 ± 0.009 |
| 2 | View | 0.162 ± 0.034 |
| 3 | Trap | 0.028 ± 0.015 |
| 4 | Foresight | 0.145 ± 0.029 |
| 5 | Flip | 0.125 ± 0.031 |
| 6 | Freeze | 0.073 ± 0.024 |
| 7 | Heal All | 0.046 ± 0.016 |
| 8 | Retaliate | 0.047 ± 0.019 |
| 9 | Nimble | 0.098 ± 0.026 |
| 10 | Twinstrike | 0.102 ± 0.028 |
| J | Taunt | 0.023 ± 0.013 |
| Q | Move | 0.046 ± 0.018 |
| K | Empower | 0.146 ± 0.032 |

*Share of played cards of each rank never turned face-up.*

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | 0.16 ± 0.05 |
| 2 | View | 1.91 ± 0.23 |
| 3 | Trap | 2.46 ± 0.32 |
| 4 | Foresight | 1.74 ± 0.21 |
| 5 | Flip | 1.39 ± 0.19 |
| 6 | Freeze | 1.26 ± 0.42 |
| 7 | Heal All | 0.77 ± 0.13 |
| 8 | Retaliate | 0.27 ± 0.05 |
| 9 | Nimble | 0.82 ± 0.14 |
| 10 | Twinstrike | 1.12 ± 0.26 |
| J | Taunt | 0.35 ± 0.09 |
| Q | Move | 0.25 ± 0.07 |
| K | Empower | 1.17 ± 0.14 |

*Turns face-down counting hidden deaths and the game's end.*

*The figure is in [`rebel-base-3h.html`](rebel-base-3h.html#turns-spent-face-down).*

## Hand size at the unlock

`FINDINGS.md` H2: every card in hand after the piles empty is a turn the opponent cannot close a lane. The score column is the **larger-hand side's**, over the games where the two hands differed — one observation per game, not per player, so a game cannot vote twice. 0.500 would mean holding more cards is worth nothing.

| model | mean hand at unlock | median | score of the larger hand | games | tied |
|---|---:|---:|---:|---:|---:|
| rebel-rebel-base-3h | 6.21 ± 0.11 | 6 | 0.7305 ± 0.0737 | 154 | 23.0% |

| margin | rebel-rebel-base-3h |
|---|---:|
| +1 | 0.6042 ± 0.1093 |
| +2 | 0.8372 ± 0.1245 |
| +3 | 0.8095 ± 0.1721 |
| +4 or more | 0.8889 ± 0.1534 |

*Score of the side holding this many more cards at the unlock.*

*The figure is in [`rebel-base-3h.html`](rebel-base-3h.html#hand-size-at-the-unlock).*

## Win rate with each card in the opening hand

The opening hand is the one held at the start of that player's **own** first turn — the deal plus the draw that opens a turn — so both players are measured on the same number of cards. (`GameState::new` performs P0's opening draw, so 'the hand at setup' would give P0 six cards and P1 five.)

**Read the exclusive table.** It is the score of the games where you held the card and your opponent did not. The inclusive one pools in the games where both held it, and those contribute a win and a loss in symmetric pairs — they pull every rank toward 0.500 without saying anything about the card.

| rank | power | rebel-rebel-base-3h | n |
|---|---|---:|---:|
| A | Action | 0.6368 ± 0.0988 | 106 |
| 2 | View | 0.3238 ± 0.0911 | 105 |
| 3 | Trap | 0.4778 ± 0.1007 | 90 |
| 4 | Foresight | 0.5043 ± 0.0922 | 116 |
| 5 | Flip | 0.5284 ± 0.1035 | 88 |
| 6 | Freeze | 0.3774 ± 0.0984 | 106 |
| 7 | Heal All | 0.4735 ± 0.0931 | 113 |
| 8 | Retaliate | 0.5938 ± 0.0972 | 112 |
| 9 | Nimble | 0.4952 ± 0.1029 | 104 |
| 10 | Twinstrike | 0.5212 ± 0.0904 | 118 |
| J | Taunt | 0.6436 ± 0.0984 | 101 |
| Q | Move | 0.5059 ± 0.1037 | 85 |
| K | Empower | 0.3982 ± 0.0918 | 113 |

*Score when you hold this rank and the opponent does not.*

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | 0.5824 ± 0.0617 |
| 2 | View | 0.3865 ± 0.0629 |
| 3 | Trap | 0.4863 ± 0.0620 |
| 4 | Foresight | 0.5029 ± 0.0621 |
| 5 | Flip | 0.5179 ± 0.0650 |
| 6 | Freeze | 0.4177 ± 0.0680 |
| 7 | Heal All | 0.4841 ± 0.0557 |
| 8 | Retaliate | 0.5709 ± 0.0745 |
| 9 | Nimble | 0.4969 ± 0.0668 |
| 10 | Twinstrike | 0.5154 ± 0.0658 |
| J | Taunt | 0.5924 ± 0.0661 |
| Q | Move | 0.5033 ± 0.0582 |
| K | Empower | 0.4286 ± 0.0657 |

*Inclusive: score whenever you hold at least one, whatever the opponent holds. Kept for contrast.*

*The figure is in [`rebel-base-3h.html`](rebel-base-3h.html#win-rate-with-each-card-in-the-opening-hand).*

## Win rate with each card in hand at the unlock

The same two estimators, on the hand held when the last pile emptied. Restricted to games that reached the unlock.

The second table is the one to trust. Holding a particular rank at the unlock is partly just holding *more cards*, and the section above shows that is worth something on its own; **adjusted** subtracts the mean score at the same hand size, leaving what is associated with the card rather than with the size of the hand it sits in. It is a difference from 0, not a win rate: `+0.02` is two points of win probability above an average hand of that size.

| rank | power | rebel-rebel-base-3h | n |
|---|---|---:|---:|
| A | Action | 0.5904 ± 0.1020 | 94 |
| 2 | View | 0.4471 ± 0.0996 | 104 |
| 3 | Trap | 0.5123 ± 0.0908 | 122 |
| 4 | Foresight | 0.5880 ± 0.0953 | 108 |
| 5 | Flip | 0.5267 ± 0.1136 | 75 |
| 6 | Freeze | 0.6552 ± 0.0884 | 116 |
| 7 | Heal All | 0.4841 ± 0.1216 | 63 |
| 8 | Retaliate | 0.5167 ± 0.0928 | 120 |
| 9 | Nimble | 0.6149 ± 0.1017 | 87 |
| 10 | Twinstrike | 0.5437 ± 0.1028 | 103 |
| J | Taunt | 0.6207 ± 0.1753 | 29 |
| Q | Move | 0.5739 ± 0.1010 | 88 |
| K | Empower | 0.5307 ± 0.0947 | 114 |

*Score when you hold this rank at the unlock and the opponent does not.*

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | +0.0275 ± 0.0952 |
| 2 | View | -0.0993 ± 0.0882 |
| 3 | Trap | -0.0263 ± 0.0884 |
| 4 | Foresight | +0.0341 ± 0.0900 |
| 5 | Flip | -0.0150 ± 0.1058 |
| 6 | Freeze | +0.0934 ± 0.0838 |
| 7 | Heal All | +0.0063 ± 0.1073 |
| 8 | Retaliate | -0.0078 ± 0.0784 |
| 9 | Nimble | +0.0506 ± 0.0945 |
| 10 | Twinstrike | +0.0106 ± 0.0970 |
| J | Taunt | +0.0636 ± 0.1653 |
| Q | Move | +0.0949 ± 0.0944 |
| K | Empower | -0.0016 ± 0.0869 |

*The same, minus the mean score at that hand size.*

*The figure is in [`rebel-base-3h.html`](rebel-base-3h.html#win-rate-with-each-card-in-hand-at-the-unlock).*

## Pairs

A pair is two face-up same-rank cards on one side of one lane, declared with an action (§5). Rates are **per player-game**, so 'pairs per game' is what one player declares in one game; the game as a whole sees twice that.

| model | pairs declared per player-game | per game (both sides) | player-games with a pair | cards that were ever paired |
|---|---:|---:|---:|---:|
| rebel-rebel-base-3h | 0.432 ± 0.084 | 0.86 | 32.5% | 4.2% |

| rank | power | rebel-rebel-base-3h | n |
|---|---|---:|---:|
| A | Action | 0.029 ± 0.022 | 612 |
| 2 | View | 0.027 ± 0.017 | 657 |
| 3 | Trap | 0.082 ± 0.034 | 607 |
| 4 | Foresight | 0.026 ± 0.017 | 611 |
| 5 | Flip | 0.065 ± 0.025 | 642 |
| 6 | Freeze | 0.044 ± 0.023 | 573 |
| 7 | Heal All | 0.084 ± 0.032 | 658 |
| 8 | Retaliate | 0.073 ± 0.033 | 640 |
| 9 | Nimble | 0.006 ± 0.008 | 650 |
| 10 | Twinstrike | 0.013 ± 0.013 | 597 |
| J | Taunt | 0.015 ± 0.016 | 654 |
| Q | Move | 0.030 ± 0.023 | 607 |
| K | Empower | 0.050 ± 0.026 | 603 |

*Share of the cards of each rank that entered play and were ever a member of a declared pair. The rate that is comparable across ranks.*

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | 0.022 ± 0.017 |
| 2 | View | 0.022 ± 0.014 |
| 3 | Trap | 0.065 ± 0.028 |
| 4 | Foresight | 0.020 ± 0.013 |
| 5 | Flip | 0.052 ± 0.020 |
| 6 | Freeze | 0.033 ± 0.018 |
| 7 | Heal All | 0.070 ± 0.028 |
| 8 | Retaliate | 0.060 ± 0.028 |
| 9 | Nimble | 0.005 ± 0.007 |
| 10 | Twinstrike | 0.010 ± 0.010 |
| J | Taunt | 0.013 ± 0.013 |
| Q | Move | 0.022 ± 0.017 |
| K | Empower | 0.037 ± 0.020 |

*Pairs of each rank declared per player-game. Depends on how often the rank is drawn as well as on how pairable it is.*

*The figure is in [`rebel-base-3h.html`](rebel-base-3h.html#pairs).*

## How cards die: face-up or face-down

Every card that entered play and was killed, split by which side it was showing when it was killed. A card killed face-down that comes back face-up counts as killed face-down, once — it is not counted again if it is killed later.

| model | deaths per game | share of cards that die | died face-up | died face-down |
|---|---:|---:|---:|---:|
| rebel-rebel-base-3h | 32.67 | 80.6% | 0.8512 ± 0.0094 | 0.1488 |

| rank | power | rebel-rebel-base-3h | n |
|---|---|---:|---:|
| A | Action | 0.967 ± 0.015 | 516 |
| 2 | View | 0.785 ± 0.040 | 512 |
| 3 | Trap | 0.505 ± 0.047 | 515 |
| 4 | Foresight | 0.810 ± 0.034 | 483 |
| 5 | Flip | 0.846 ± 0.034 | 532 |
| 6 | Freeze | 0.904 ± 0.030 | 458 |
| 7 | Heal All | 0.920 ± 0.020 | 523 |
| 8 | Retaliate | 0.906 ± 0.030 | 488 |
| 9 | Nimble | 0.874 ± 0.029 | 547 |
| 10 | Twinstrike | 0.871 ± 0.032 | 498 |
| J | Taunt | 0.947 ± 0.020 | 586 |
| Q | Move | 0.925 ± 0.026 | 439 |
| K | Empower | 0.801 ± 0.040 | 437 |

*Of the cards of this rank that died, the share that were face-up at the time.*

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | 0.843 ± 0.031 |
| 2 | View | 0.779 ± 0.032 |
| 3 | Trap | 0.848 ± 0.028 |
| 4 | Foresight | 0.791 ± 0.035 |
| 5 | Flip | 0.829 ± 0.031 |
| 6 | Freeze | 0.799 ± 0.035 |
| 7 | Heal All | 0.795 ± 0.034 |
| 8 | Retaliate | 0.762 ± 0.032 |
| 9 | Nimble | 0.842 ± 0.026 |
| 10 | Twinstrike | 0.834 ± 0.032 |
| J | Taunt | 0.896 ± 0.025 |
| Q | Move | 0.723 ± 0.034 |
| K | Empower | 0.725 ± 0.038 |

*Share of the cards of each rank that entered play and were killed at all.*

*The figure is in [`rebel-base-3h.html`](rebel-base-3h.html#how-cards-die-face-up-or-face-down).*

## What becomes of a face-down card

Every card is played face-down, so this is the whole population: of the cards you put on the board, how many ever come up, how many are killed before they do, and how many are still hidden when the game ends. The four outcomes partition the cards played from hand — base cards are excluded, since nobody chose to play them. A card killed face-down that comes back face-up counts as killed face-down.

| model | flipped by choice | flipped by a cascade | killed face-down | face-down at the end | ever face-up |
|---|---:|---:|---:|---:|---:|
| rebel-rebel-base-3h | 0.828 | 0.058 | 0.102 | 0.012 | 0.886 |

| rank | power | rebel-rebel-base-3h | n |
|---|---|---:|---:|
| A | Action | 0.989 ± 0.009 | 546 |
| 2 | View | 0.838 ± 0.034 | 573 |
| 3 | Trap | 0.513 ± 0.046 | 501 |
| 4 | Foresight | 0.855 ± 0.029 | 517 |
| 5 | Flip | 0.875 ± 0.031 | 550 |
| 6 | Freeze | 0.927 ± 0.024 | 481 |
| 7 | Heal All | 0.954 ± 0.016 | 582 |
| 8 | Retaliate | 0.953 ± 0.019 | 536 |
| 9 | Nimble | 0.902 ± 0.026 | 532 |
| 10 | Twinstrike | 0.898 ± 0.028 | 491 |
| J | Taunt | 0.977 ± 0.013 | 568 |
| Q | Move | 0.954 ± 0.018 | 521 |
| K | Empower | 0.854 ± 0.032 | 513 |

*Share of each rank played from hand that was flipped face-up, by choice or by a cascade.*

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | 0.011 ± 0.009 |
| 2 | View | 0.148 ± 0.034 |
| 3 | Trap | 0.459 ± 0.047 |
| 4 | Foresight | 0.135 ± 0.028 |
| 5 | Flip | 0.120 ± 0.031 |
| 6 | Freeze | 0.054 ± 0.022 |
| 7 | Heal All | 0.043 ± 0.016 |
| 8 | Retaliate | 0.043 ± 0.016 |
| 9 | Nimble | 0.081 ± 0.024 |
| 10 | Twinstrike | 0.088 ± 0.026 |
| J | Taunt | 0.021 ± 0.012 |
| Q | Move | 0.027 ± 0.015 |
| K | Empower | 0.123 ± 0.031 |

*Share killed while still face-down.*

*The figure is in [`rebel-base-3h.html`](rebel-base-3h.html#what-becomes-of-a-face-down-card).*

## What a card is worth

Two answers to the same question, by different routes, and they are worth reading against each other.

**Counterfactual** holds a real position fixed and swaps the card in hand, asking the value head what changed. It is exact about the position and only as good as that head. It is the one measurement in this document that cannot come from played games.

**Corpus-derived** fits the result on how many more of each rank you held than your opponent, so each rank is measured with the rest of the hand held fixed. It needs no network, so it works for any agent — including `random`. Both tables are **relative to an average card**, which is the counterfactual's convention, so the two are on the same scale.

The *dealt* table is the one with an identification argument behind it: the opening hand is dealt at random, so how many of a rank you were dealt is randomly assigned and its coefficient is a causal effect rather than a correlation. The *unlock* table is what you were still holding, which you chose, and it is descriptive.

> The counterfactual table is not available for these corpora — no agent carries a checkpoint, the engine binary was not found, or `card-value` refused the ruleset (it needs a rank to be plausibly hidden, which `mirrored` almost never allows). It is the only measurement here that cannot come from played games.

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | +8.54 ± 7.35 |
| 2 | View | -11.89 ± 8.69 |
| 3 | Trap | +1.98 ± 8.83 |
| 4 | Foresight | -1.49 ± 6.84 |
| 5 | Flip | +0.63 ± 7.19 |
| 6 | Freeze | -6.90 ± 7.90 |
| 7 | Heal All | +3.37 ± 7.85 |
| 8 | Retaliate | +9.48 ± 8.65 |
| 9 | Nimble | -0.70 ± 7.34 |
| 10 | Twinstrike | -1.15 ± 6.64 |
| J | Taunt | +4.57 ± 9.30 |
| Q | Move | +1.69 ± 7.97 |
| K | Empower | -8.13 ± 6.92 |

***Dealt.** A logistic fit of the result on how many more of each rank you were dealt than your opponent, relative to an average card, in win-probability points. The opening hand is dealt at random, so this is a randomised comparison rather than a correlation — it is the closest thing here to an experiment.*

| rank | power | rebel-rebel-base-3h |
|---|---|---:|
| A | Action | +5.94 ± 8.83 |
| 2 | View | -12.58 ± 7.85 |
| 3 | Trap | -2.73 ± 6.72 |
| 4 | Foresight | -3.06 ± 8.63 |
| 5 | Flip | -4.51 ± 13.22 |
| 6 | Freeze | +7.74 ± 7.05 |
| 7 | Heal All | +0.09 ± 11.70 |
| 8 | Retaliate | -3.13 ± 8.02 |
| 9 | Nimble | +3.81 ± 9.99 |
| 10 | Twinstrike | -2.17 ± 7.61 |
| J | Taunt | +8.21 ± 18.83 |
| Q | Move | +3.99 ± 5.18 |
| K | Empower | -1.59 ± 5.89 |

***Held at the unlock.** The same fit on the hand held when the piles emptied. Descriptive rather than randomised: you chose what to still be holding, so a card that gets kept in positions that are already won looks good for that reason.*

*The 2 figures are in [`rebel-base-3h.html`](rebel-base-3h.html#what-a-card-is-worth).*
