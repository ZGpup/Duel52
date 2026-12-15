# Duel 52 — self-play analysis: `split`

Generated 2026-12-14 03:47 UTC · corpus schema 1 · figures in [`rebel-traps-3h.html`](rebel-traps-3h.html)

- **variant** — split
- **ruleset** — two-blast-four-bomb/e108e420b08c8675
- **the 2's power** — bottom
- **lanes** — 3, 2 to win
- **hand size** — 5
- **stalemate** — 20 quiet turns
- **deal seeds** — 900000001–900000100
- **models** — rebel-rebel-traps-3h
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
| rebel-rebel-traps-3h | rebel-rebel-traps-3h | — | 200 | 100 | 1 | 8,152 | 0.707 | 0.08 h |

## First vs second player

The score of whoever moved first, pooled over both halves of every colour-paired deal. 0.500 is no advantage. The interval is clustered on the deal, which is the unit that was randomised — both games of a pair hold the same cards.

| model | first-player score | P0 wins | P1 wins | draws | draw rate | separated from 0.500 |
|---|---:|---:|---:|---:|---:|---:|
| rebel-rebel-traps-3h | 0.4225 ± 0.0781 | 84 | 115 | 1 | 0.50% | no |

*The figure is in [`rebel-traps-3h.html`](rebel-traps-3h.html#first-vs-second-player).*

## Game shape

Turns here are the game's, not one player's: a game of 42 turns is 21 each. The unlock is the turn the last draw pile emptied and base cards became attackable (`game_rules.md` §3) — until then a lane cannot be won, so it divides the game in two.

| model | mean turns | median | p10 – p90 | draw rate | stalemate / mutual / cap | reached unlock | mean unlock turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| rebel-rebel-traps-3h | 44.9 | 45 | 41 – 48 | 0.50% | 0 / 1 / 0 | 100.0% | 13.0 |

## Average card play turn

The owner's own turn on which a card is played from hand, face-down. Base cards are excluded — they were never played. A low number is a card that goes down early, which is not the same as a card that goes face-up early.

| model | mean play turn | cards |
|---|---:|---:|
| rebel-rebel-traps-3h | 9.433 ± 0.137 | 6,952 |

| rank | power | rebel-rebel-traps-3h | n |
|---|---|---:|---:|
| A | Action | 8.34 ± 0.63 | 548 |
| 2 | Blast | 9.94 ± 0.76 | 531 |
| 3 | Trap | 7.85 ± 0.72 | 544 |
| 4 | Bomb | 7.94 ± 0.75 | 537 |
| 5 | Flip | 8.83 ± 0.72 | 539 |
| 6 | Freeze | 12.86 ± 0.87 | 490 |
| 7 | Heal All | 8.88 ± 0.55 | 531 |
| 8 | Retaliate | 7.82 ± 0.69 | 565 |
| 9 | Nimble | 8.20 ± 0.57 | 573 |
| 10 | Twinstrike | 8.70 ± 0.62 | 523 |
| J | Taunt | 6.13 ± 0.50 | 538 |
| Q | Move | 16.23 ± 0.56 | 506 |
| K | Empower | 11.84 ± 0.60 | 527 |

*The figure is in [`rebel-traps-3h.html`](rebel-traps-3h.html#average-card-play-turn).*

## Average card flip turn

The turn a card goes face-up. The main table counts **only flips its owner chose** — a card turned up by a cascade or by coming back after being killed went face-up without anyone deciding to, and averaging those in answers a different question. Base cards are tabled separately: they cannot be flipped before the unlock, so their timing is a fact about the unlock rather than about the card.

| model | mean flip turn (chosen) | flips | any cause |
|---|---:|---:|---:|
| rebel-rebel-traps-3h | 10.66 ± 0.15 | 5,549 | 10.52 ± 0.13 |

| rank | power | rebel-rebel-traps-3h | n |
|---|---|---:|---:|
| A | Action | 8.57 ± 0.63 | 528 |
| 2 | Blast | 14.55 ± 1.10 | 245 |
| 3 | Trap | 13.03 ± 1.04 | 260 |
| 4 | Bomb | 12.31 ± 0.99 | 281 |
| 5 | Flip | 10.00 ± 0.72 | 454 |
| 6 | Freeze | 13.21 ± 0.86 | 429 |
| 7 | Heal All | 9.63 ± 0.57 | 481 |
| 8 | Retaliate | 7.91 ± 0.70 | 546 |
| 9 | Nimble | 8.66 ± 0.59 | 506 |
| 10 | Twinstrike | 9.74 ± 0.70 | 458 |
| J | Taunt | 6.71 ± 0.52 | 480 |
| Q | Move | 16.59 ± 0.55 | 453 |
| K | Empower | 12.83 ± 0.61 | 428 |

*Flips the owner chose, played cards only.*

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | 8.55 ± 0.63 |
| 2 | Blast | 14.29 ± 1.03 |
| 3 | Trap | 11.24 ± 0.77 |
| 4 | Bomb | 11.90 ± 0.96 |
| 5 | Flip | 10.02 ± 0.72 |
| 6 | Freeze | 13.04 ± 0.84 |
| 7 | Heal All | 9.60 ± 0.56 |
| 8 | Retaliate | 7.96 ± 0.70 |
| 9 | Nimble | 8.67 ± 0.57 |
| 10 | Twinstrike | 9.59 ± 0.66 |
| J | Taunt | 6.48 ± 0.49 |
| Q | Move | 16.43 ± 0.56 |
| K | Empower | 12.67 ± 0.58 |

*Any cause — chosen, cascaded, or sprung.*

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | 15.40 ± 0.52 |
| 2 | Blast | 16.38 ± 0.66 |
| 3 | Trap | 15.80 ± 0.53 |
| 4 | Bomb | 15.76 ± 0.63 |
| 5 | Flip | 16.22 ± 0.81 |
| 6 | Freeze | 15.98 ± 0.65 |
| 7 | Heal All | 15.03 ± 0.44 |
| 8 | Retaliate | 15.11 ± 0.68 |
| 9 | Nimble | 15.58 ± 0.67 |
| 10 | Twinstrike | 15.90 ± 0.65 |
| J | Taunt | 15.62 ± 0.62 |
| Q | Move | 15.15 ± 0.54 |
| K | Empower | 15.74 ± 0.48 |

*Base cards, any cause.*

*The figure is in [`rebel-traps-3h.html`](rebel-traps-3h.html#average-card-flip-turn).*

## Turns spent face-down

Measured in the owner's own turns, so a card flipped on the turn it was played is **0**. Three columns because one number would be a lie by omission: a rank that is flipped fast *and* killed fast has a short tenure for two different reasons.

* **among flipped** — cards that were eventually turned face-up. The decision.
* **never flipped** — the share that were not, whether killed hidden or still hidden at the end. This is the censoring, stated rather than dropped.
* **to exit** — every played card, counting a hidden death or the end of the game as the end of its tenure. How long a card actually spends hidden.

| model | mean turns face-down (among flipped) | never flipped | mean turns to exit (all cards) |
|---|---:|---:|---:|
| rebel-rebel-traps-3h | 1.18 ± 0.08 | 11.6% | 1.39 ± 0.08 |

| rank | power | rebel-rebel-traps-3h | n |
|---|---|---:|---:|
| A | Action | 0.25 ± 0.08 | 536 |
| 2 | Blast | 3.58 ± 0.58 | 271 |
| 3 | Trap | 3.48 ± 0.45 | 539 |
| 4 | Bomb | 3.32 ± 0.62 | 313 |
| 5 | Flip | 1.51 ± 0.23 | 472 |
| 6 | Freeze | 0.46 ± 0.14 | 455 |
| 7 | Heal All | 0.95 ± 0.18 | 510 |
| 8 | Retaliate | 0.25 ± 0.08 | 552 |
| 9 | Nimble | 0.61 ± 0.11 | 543 |
| 10 | Twinstrike | 0.91 ± 0.18 | 493 |
| J | Taunt | 0.38 ± 0.09 | 527 |
| Q | Move | 0.37 ± 0.07 | 470 |
| K | Empower | 1.19 ± 0.20 | 462 |

*Turns face-down before being flipped, by rank.*

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | 0.022 ± 0.015 |
| 2 | Blast | 0.490 ± 0.049 |
| 3 | Trap | 0.009 ± 0.008 |
| 4 | Bomb | 0.417 ± 0.042 |
| 5 | Flip | 0.124 ± 0.030 |
| 6 | Freeze | 0.071 ± 0.023 |
| 7 | Heal All | 0.040 ± 0.019 |
| 8 | Retaliate | 0.023 ± 0.014 |
| 9 | Nimble | 0.052 ± 0.019 |
| 10 | Twinstrike | 0.057 ± 0.020 |
| J | Taunt | 0.020 ± 0.011 |
| Q | Move | 0.071 ± 0.024 |
| K | Empower | 0.123 ± 0.029 |

*Share of played cards of each rank never turned face-up.*

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | 0.25 ± 0.08 |
| 2 | Blast | 3.38 ± 0.40 |
| 3 | Trap | 3.48 ± 0.44 |
| 4 | Bomb | 3.31 ± 0.45 |
| 5 | Flip | 1.72 ± 0.27 |
| 6 | Freeze | 0.59 ± 0.19 |
| 7 | Heal All | 0.95 ± 0.17 |
| 8 | Retaliate | 0.27 ± 0.08 |
| 9 | Nimble | 0.76 ± 0.16 |
| 10 | Twinstrike | 1.17 ± 0.22 |
| J | Taunt | 0.40 ± 0.09 |
| Q | Move | 0.41 ± 0.07 |
| K | Empower | 1.39 ± 0.22 |

*Turns face-down counting hidden deaths and the game's end.*

*The figure is in [`rebel-traps-3h.html`](rebel-traps-3h.html#turns-spent-face-down).*

## Hand size at the unlock

`FINDINGS.md` H2: every card in hand after the piles empty is a turn the opponent cannot close a lane. The score column is the **larger-hand side's**, over the games where the two hands differed — one observation per game, not per player, so a game cannot vote twice. 0.500 would mean holding more cards is worth nothing.

| model | mean hand at unlock | median | score of the larger hand | games | tied |
|---|---:|---:|---:|---:|---:|
| rebel-rebel-traps-3h | 5.50 ± 0.12 | 6 | 0.7348 ± 0.0726 | 164 | 18.0% |

| margin | rebel-rebel-traps-3h |
|---|---:|
| +1 | 0.5986 ± 0.1151 |
| +2 | 0.7333 ± 0.1340 |
| +3 | 0.9630 ± 0.0732 |
| +4 or more | 0.9048 ± 0.1311 |

*Score of the side holding this many more cards at the unlock.*

*The figure is in [`rebel-traps-3h.html`](rebel-traps-3h.html#hand-size-at-the-unlock).*

## Win rate with each card in the opening hand

The opening hand is the one held at the start of that player's **own** first turn — the deal plus the draw that opens a turn — so both players are measured on the same number of cards. (`GameState::new` performs P0's opening draw, so 'the hand at setup' would give P0 six cards and P1 five.)

**Read the exclusive table.** It is the score of the games where you held the card and your opponent did not. The inclusive one pools in the games where both held it, and those contribute a win and a loss in symmetric pairs — they pull every rank toward 0.500 without saying anything about the card.

| rank | power | rebel-rebel-traps-3h | n |
|---|---|---:|---:|
| A | Action | 0.5000 ± 0.1220 | 100 |
| 2 | Blast | 0.5134 ± 0.1033 | 112 |
| 3 | Trap | 0.4268 ± 0.1260 | 82 |
| 4 | Bomb | 0.5588 ± 0.1086 | 102 |
| 5 | Flip | 0.4907 ± 0.1114 | 108 |
| 6 | Freeze | 0.5000 ± 0.1079 | 110 |
| 7 | Heal All | 0.4817 ± 0.1239 | 82 |
| 8 | Retaliate | 0.5598 ± 0.1191 | 92 |
| 9 | Nimble | 0.5326 ± 0.1156 | 92 |
| 10 | Twinstrike | 0.4635 ± 0.1149 | 96 |
| J | Taunt | 0.5417 ± 0.1249 | 84 |
| Q | Move | 0.4167 ± 0.1060 | 102 |
| K | Empower | 0.5102 ± 0.1125 | 98 |

*Score when you hold this rank and the opponent does not.*

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | 0.5000 ± 0.0742 |
| 2 | Blast | 0.5091 ± 0.0704 |
| 3 | Trap | 0.4610 ± 0.0676 |
| 4 | Bomb | 0.5361 ± 0.0670 |
| 5 | Flip | 0.4936 ± 0.0770 |
| 6 | Freeze | 0.5000 ± 0.0681 |
| 7 | Heal All | 0.4900 ± 0.0675 |
| 8 | Retaliate | 0.5344 ± 0.0688 |
| 9 | Nimble | 0.5160 ± 0.0565 |
| 10 | Twinstrike | 0.4792 ± 0.0656 |
| J | Taunt | 0.5190 ± 0.0570 |
| Q | Move | 0.4553 ± 0.0577 |
| K | Empower | 0.5065 ± 0.0714 |

*Inclusive: score whenever you hold at least one, whatever the opponent holds. Kept for contrast.*

*The figure is in [`rebel-traps-3h.html`](rebel-traps-3h.html#win-rate-with-each-card-in-the-opening-hand).*

## Win rate with each card in hand at the unlock

The same two estimators, on the hand held when the last pile emptied. Restricted to games that reached the unlock.

The second table is the one to trust. Holding a particular rank at the unlock is partly just holding *more cards*, and the section above shows that is worth something on its own; **adjusted** subtracts the mean score at the same hand size, leaving what is associated with the card rather than with the size of the hand it sits in. It is a difference from 0, not a win rate: `+0.02` is two points of win probability above an average hand of that size.

| rank | power | rebel-rebel-traps-3h | n |
|---|---|---:|---:|
| A | Action | 0.7059 ± 0.1198 | 68 |
| 2 | Blast | 0.6225 ± 0.0998 | 102 |
| 3 | Trap | 0.4803 ± 0.1213 | 76 |
| 4 | Bomb | 0.5375 ± 0.1268 | 80 |
| 5 | Flip | 0.5774 ± 0.1176 | 84 |
| 6 | Freeze | 0.7191 ± 0.0946 | 89 |
| 7 | Heal All | 0.4643 ± 0.1124 | 84 |
| 8 | Retaliate | 0.5698 ± 0.1190 | 86 |
| 9 | Nimble | 0.5000 ± 0.1140 | 85 |
| 10 | Twinstrike | 0.5610 ± 0.1099 | 82 |
| J | Taunt | 0.5769 ± 0.2233 | 26 |
| Q | Move | 0.6224 ± 0.1500 | 49 |
| K | Empower | 0.5309 ± 0.1044 | 97 |

*Score when you hold this rank at the unlock and the opponent does not.*

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | +0.1378 ± 0.1028 |
| 2 | Blast | +0.0451 ± 0.0911 |
| 3 | Trap | -0.0827 ± 0.1060 |
| 4 | Bomb | -0.0190 ± 0.1297 |
| 5 | Flip | +0.0005 ± 0.1055 |
| 6 | Freeze | +0.1486 ± 0.0893 |
| 7 | Heal All | -0.0544 ± 0.1035 |
| 8 | Retaliate | +0.0470 ± 0.0966 |
| 9 | Nimble | -0.0547 ± 0.1051 |
| 10 | Twinstrike | -0.0087 ± 0.0996 |
| J | Taunt | +0.0282 ± 0.2144 |
| Q | Move | +0.1159 ± 0.1487 |
| K | Empower | -0.0261 ± 0.0910 |

*The same, minus the mean score at that hand size.*

*The figure is in [`rebel-traps-3h.html`](rebel-traps-3h.html#win-rate-with-each-card-in-hand-at-the-unlock).*

## Pairs

A pair is two face-up same-rank cards on one side of one lane, declared with an action (§5). Rates are **per player-game**, so 'pairs per game' is what one player declares in one game; the game as a whole sees twice that.

| model | pairs declared per player-game | per game (both sides) | player-games with a pair | cards that were ever paired |
|---|---:|---:|---:|---:|
| rebel-rebel-traps-3h | 0.255 ± 0.046 | 0.51 | 24.2% | 2.5% |

| rank | power | rebel-rebel-traps-3h | n |
|---|---|---:|---:|
| A | Action | 0.006 ± 0.008 | 650 |
| 2 | Blast | 0.013 ± 0.012 | 625 |
| 3 | Trap | 0.056 ± 0.026 | 648 |
| 4 | Bomb | 0.016 ± 0.014 | 629 |
| 5 | Flip | 0.046 ± 0.022 | 609 |
| 6 | Freeze | 0.028 ± 0.018 | 578 |
| 7 | Heal All | 0.016 ± 0.016 | 639 |
| 8 | Retaliate | 0.038 ± 0.025 | 639 |
| 9 | Nimble | 0.012 ± 0.015 | 651 |
| 10 | Twinstrike | 0.009 ± 0.011 | 635 |
| J | Taunt | 0.013 ± 0.012 | 626 |
| Q | Move | 0.027 ± 0.018 | 586 |
| K | Empower | 0.047 ± 0.024 | 637 |

*Share of the cards of each rank that entered play and were ever a member of a declared pair. The rate that is comparable across ranks.*

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | 0.005 ± 0.007 |
| 2 | Blast | 0.010 ± 0.010 |
| 3 | Trap | 0.045 ± 0.021 |
| 4 | Bomb | 0.013 ± 0.011 |
| 5 | Flip | 0.035 ± 0.017 |
| 6 | Freeze | 0.020 ± 0.013 |
| 7 | Heal All | 0.013 ± 0.013 |
| 8 | Retaliate | 0.030 ± 0.020 |
| 9 | Nimble | 0.010 ± 0.012 |
| 10 | Twinstrike | 0.007 ± 0.008 |
| J | Taunt | 0.010 ± 0.010 |
| Q | Move | 0.020 ± 0.013 |
| K | Empower | 0.037 ± 0.019 |

*Pairs of each rank declared per player-game. Depends on how often the rank is drawn as well as on how pairable it is.*

*The figure is in [`rebel-traps-3h.html`](rebel-traps-3h.html#pairs).*

## How cards die: face-up or face-down

Every card that entered play and was killed, split by which side it was showing when it was killed. A card killed face-down that comes back face-up counts as killed face-down, once — it is not counted again if it is killed later.

| model | deaths per game | share of cards that die | died face-up | died face-down |
|---|---:|---:|---:|---:|
| rebel-rebel-traps-3h | 33.02 | 81.0% | 0.8341 ± 0.0118 | 0.1659 |

| rank | power | rebel-rebel-traps-3h | n |
|---|---|---:|---:|
| A | Action | 0.959 ± 0.018 | 566 |
| 2 | Blast | 0.490 ± 0.049 | 498 |
| 3 | Trap | 0.574 ± 0.044 | 551 |
| 4 | Bomb | 0.578 ± 0.040 | 526 |
| 5 | Flip | 0.852 ± 0.033 | 466 |
| 6 | Freeze | 0.910 ± 0.028 | 454 |
| 7 | Heal All | 0.931 ± 0.026 | 480 |
| 8 | Retaliate | 0.949 ± 0.021 | 487 |
| 9 | Nimble | 0.934 ± 0.023 | 563 |
| 10 | Twinstrike | 0.934 ± 0.021 | 563 |
| J | Taunt | 0.962 ± 0.017 | 556 |
| Q | Move | 0.929 ± 0.030 | 423 |
| K | Empower | 0.854 ± 0.032 | 472 |

*Of the cards of this rank that died, the share that were face-up at the time.*

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | 0.871 ± 0.028 |
| 2 | Blast | 0.797 ± 0.033 |
| 3 | Trap | 0.850 ± 0.033 |
| 4 | Bomb | 0.836 ± 0.032 |
| 5 | Flip | 0.765 ± 0.034 |
| 6 | Freeze | 0.785 ± 0.034 |
| 7 | Heal All | 0.751 ± 0.035 |
| 8 | Retaliate | 0.762 ± 0.031 |
| 9 | Nimble | 0.865 ± 0.029 |
| 10 | Twinstrike | 0.887 ± 0.026 |
| J | Taunt | 0.888 ± 0.026 |
| Q | Move | 0.722 ± 0.038 |
| K | Empower | 0.741 ± 0.035 |

*Share of the cards of each rank that entered play and were killed at all.*

*The figure is in [`rebel-traps-3h.html`](rebel-traps-3h.html#how-cards-die-face-up-or-face-down).*

## What becomes of a face-down card

Every card is played face-down, so this is the whole population: of the cards you put on the board, how many ever come up, how many are killed before they do, and how many are still hidden when the game ends. The four outcomes partition the cards played from hand — base cards are excluded, since nobody chose to play them. A card killed face-down that comes back face-up counts as killed face-down.

| model | flipped by choice | flipped by a cascade | killed face-down | face-down at the end | ever face-up |
|---|---:|---:|---:|---:|---:|
| rebel-rebel-traps-3h | 0.798 | 0.054 | 0.132 | 0.016 | 0.852 |

| rank | power | rebel-rebel-traps-3h | n |
|---|---|---:|---:|
| A | Action | 0.978 ± 0.015 | 548 |
| 2 | Blast | 0.510 ± 0.049 | 531 |
| 3 | Trap | 0.586 ± 0.047 | 544 |
| 4 | Bomb | 0.583 ± 0.042 | 537 |
| 5 | Flip | 0.876 ± 0.030 | 539 |
| 6 | Freeze | 0.929 ± 0.023 | 490 |
| 7 | Heal All | 0.960 ± 0.019 | 531 |
| 8 | Retaliate | 0.977 ± 0.014 | 565 |
| 9 | Nimble | 0.948 ± 0.019 | 573 |
| 10 | Twinstrike | 0.943 ± 0.020 | 523 |
| J | Taunt | 0.980 ± 0.011 | 538 |
| Q | Move | 0.929 ± 0.024 | 506 |
| K | Empower | 0.877 ± 0.029 | 527 |

*Share of each rank played from hand that was flipped face-up, by choice or by a cascade.*

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | 0.018 ± 0.013 |
| 2 | Blast | 0.446 ± 0.050 |
| 3 | Trap | 0.404 ± 0.048 |
| 4 | Bomb | 0.395 ± 0.044 |
| 5 | Flip | 0.104 ± 0.028 |
| 6 | Freeze | 0.047 ± 0.018 |
| 7 | Heal All | 0.036 ± 0.018 |
| 8 | Retaliate | 0.021 ± 0.013 |
| 9 | Nimble | 0.040 ± 0.017 |
| 10 | Twinstrike | 0.040 ± 0.016 |
| J | Taunt | 0.020 ± 0.011 |
| Q | Move | 0.036 ± 0.017 |
| K | Empower | 0.101 ± 0.026 |

*Share killed while still face-down.*

*The figure is in [`rebel-traps-3h.html`](rebel-traps-3h.html#what-becomes-of-a-face-down-card).*

## What a card is worth

Two answers to the same question, by different routes, and they are worth reading against each other.

**Counterfactual** holds a real position fixed and swaps the card in hand, asking the value head what changed. It is exact about the position and only as good as that head. It is the one measurement in this document that cannot come from played games.

**Corpus-derived** fits the result on how many more of each rank you held than your opponent, so each rank is measured with the rest of the hand held fixed. It needs no network, so it works for any agent — including `random`. Both tables are **relative to an average card**, which is the counterfactual's convention, so the two are on the same scale.

The *dealt* table is the one with an identification argument behind it: the opening hand is dealt at random, so how many of a rank you were dealt is randomly assigned and its coefficient is a causal effect rather than a correlation. The *unlock* table is what you were still holding, which you chose, and it is descriptive.

> The counterfactual table is not available for these corpora — no agent carries a checkpoint, the engine binary was not found, or `card-value` refused the ruleset (it needs a rank to be plausibly hidden, which `mirrored` almost never allows). It is the only measurement here that cannot come from played games.

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | +1.73 ± 9.55 |
| 2 | Blast | +1.75 ± 9.81 |
| 3 | Trap | -2.79 ± 9.69 |
| 4 | Bomb | +5.84 ± 9.00 |
| 5 | Flip | -1.74 ± 9.00 |
| 6 | Freeze | +0.84 ± 8.74 |
| 7 | Heal All | -2.77 ± 10.80 |
| 8 | Retaliate | +2.96 ± 9.19 |
| 9 | Nimble | -1.24 ± 9.48 |
| 10 | Twinstrike | -4.89 ± 9.14 |
| J | Taunt | +7.73 ± 11.56 |
| Q | Move | -8.95 ± 9.44 |
| K | Empower | +1.52 ± 9.58 |

***Dealt.** A logistic fit of the result on how many more of each rank you were dealt than your opponent, relative to an average card, in win-probability points. The opening hand is dealt at random, so this is a randomised comparison rather than a correlation — it is the closest thing here to an experiment.*

| rank | power | rebel-rebel-traps-3h |
|---|---|---:|
| A | Action | +17.85 ± 14.82 |
| 2 | Blast | +9.93 ± 11.71 |
| 3 | Trap | -18.37 ± 11.57 |
| 4 | Bomb | -11.13 ± 13.08 |
| 5 | Flip | -1.27 ± 11.94 |
| 6 | Freeze | +12.79 ± 9.50 |
| 7 | Heal All | -8.34 ± 11.89 |
| 8 | Retaliate | -2.47 ± 10.53 |
| 9 | Nimble | +0.22 ± 12.61 |
| 10 | Twinstrike | -3.69 ± 11.96 |
| J | Taunt | -2.59 ± 19.37 |
| Q | Move | +5.40 ± 10.08 |
| K | Empower | +1.67 ± 7.85 |

***Held at the unlock.** The same fit on the hand held when the piles emptied. Descriptive rather than randomised: you chose what to still be holding, so a card that gets kept in positions that are already won looks good for that reason.*

*The 2 figures are in [`rebel-traps-3h.html`](rebel-traps-3h.html#what-a-card-is-worth).*
