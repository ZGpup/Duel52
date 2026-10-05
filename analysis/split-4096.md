# Duel 52 — self-play analysis: `split`

Generated 2026-10-05 22:06 UTC · corpus schema 1 · figures in [`split-4096.html`](split-4096.html)

- **variant** — split
- **ruleset** — canonical-2026-09/8a9767ea88977b84
- **trained on other rules** — ⚠️ traps-32c-24h-gen063@4096 (trained on `two-blast-four-bomb/e108e420b08c8675`) — a control, not a same-rules result
- **the 2's power** — bottom
- **lanes** — 3, 2 to win
- **hand size** — 5
- **stalemate** — 20 quiet turns
- **deal seeds** — 1–5632
- **models** — 32c-24h-best@4096, lane-gen032@4096, traps-32c-24h-gen063@4096
- **games per model** — 6,144, 11,264, 6,144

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
| 32c-24h-best@4096 | netmcts:models/duel52-32c-24h-best.d52nn@4096 | unstamped | 6,144 | 3,072 | 6 | 252,695 | 0.049 | 34.84 h |
| lane-gen032@4096 | netmcts:models/duel52-split-lane-gen032.d52nn@4096 | unstamped | 11,264 | 5,632 | 11 | 465,585 | 0.088 | 35.52 h |
| traps-32c-24h-gen063@4096 | netmcts:models/duel52-traps-32c-24h-gen063.d52nn@4096 | ⚠️ two-blast-four-bomb/e108e420b08c8675 | 6,144 | 3,072 | 6 | 253,591 | 0.051 | 33.57 h |

## First vs second player

The score of whoever moved first, pooled over both halves of every colour-paired deal. 0.500 is no advantage. The interval is clustered on the deal, which is the unit that was randomised — both games of a pair hold the same cards.

| model | first-player score | P0 wins | P1 wins | draws | draw rate | separated from 0.500 |
|---|---:|---:|---:|---:|---:|---:|
| 32c-24h-best@4096 | 0.4973 ± 0.0136 | 3,028 | 3,061 | 55 | 0.90% | no |
| lane-gen032@4096 | 0.5083 ± 0.0100 | 5,635 | 5,448 | 181 | 1.61% | no |
| traps-32c-24h-gen063@4096 | 0.5259 ± 0.0137 | 3,213 | 2,895 | 36 | 0.59% | yes |

*The figure is in [`split-4096.html`](split-4096.html#first-vs-second-player).*

## Game shape

Turns here are the game's, not one player's: a game of 42 turns is 21 each. The unlock is the turn the last draw pile emptied and base cards became attackable (`game_rules.md` §3) — until then a lane cannot be won, so it divides the game in two.

| model | mean turns | median | p10 – p90 | draw rate | stalemate / mutual / cap | reached unlock | mean unlock turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32c-24h-best@4096 | 47.4 | 48 | 42 – 51 | 0.90% | 0 / 55 / 0 | 100.0% | 13.0 |
| lane-gen032@4096 | 47.4 | 48 | 43 – 51 | 1.61% | 0 / 181 / 0 | 100.0% | 13.0 |
| traps-32c-24h-gen063@4096 | 46.9 | 48 | 42 – 51 | 0.59% | 0 / 36 / 0 | 100.0% | 13.0 |

## Average card play turn

The owner's own turn on which a card is played from hand, face-down. Base cards are excluded — they were never played. A low number is a card that goes down early, which is not the same as a card that goes face-up early.

| model | mean play turn | cards |
|---|---:|---:|
| 32c-24h-best@4096 | 10.482 ± 0.025 | 215,831 |
| lane-gen032@4096 | 10.456 ± 0.018 | 398,001 |
| traps-32c-24h-gen063@4096 | 10.381 ± 0.026 | 216,727 |

| rank | power | 32c-24h-best@4096 | n | lane-gen032@4096 | n | traps-32c-24h-gen063@4096 | n |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Action | 6.79 ± 0.09 | 16,958 | 7.12 ± 0.07 | 31,047 | 8.19 ± 0.12 | 16,738 |
| 2 | View | 9.60 ± 0.14 | 16,540 | 12.55 ± 0.10 | 30,269 | 10.68 ± 0.14 | 16,628 |
| 3 | Trap | 11.88 ± 0.14 | 15,812 | 12.39 ± 0.10 | 30,288 | 9.86 ± 0.13 | 16,567 |
| 4 | Foresight | 11.51 ± 0.14 | 16,704 | 13.10 ± 0.11 | 29,421 | 10.13 ± 0.13 | 16,605 |
| 5 | Flip | 9.48 ± 0.14 | 16,415 | 10.27 ± 0.10 | 29,802 | 10.09 ± 0.14 | 16,630 |
| 6 | Freeze | 18.56 ± 0.11 | 15,936 | 14.45 ± 0.09 | 30,965 | 16.34 ± 0.14 | 16,283 |
| 7 | Heal All | 8.79 ± 0.10 | 16,836 | 8.86 ± 0.08 | 30,786 | 9.41 ± 0.11 | 16,903 |
| 8 | Retaliate | 5.98 ± 0.09 | 16,862 | 6.00 ± 0.07 | 30,949 | 6.22 ± 0.10 | 16,847 |
| 9 | Nimble | 7.89 ± 0.11 | 16,834 | 7.33 ± 0.08 | 31,207 | 8.36 ± 0.12 | 16,739 |
| 10 | Twinstrike | 12.25 ± 0.13 | 16,578 | 11.32 ± 0.08 | 30,819 | 11.41 ± 0.13 | 16,848 |
| J | Taunt | 6.04 ± 0.08 | 16,944 | 5.94 ± 0.06 | 31,146 | 6.56 ± 0.10 | 16,901 |
| Q | Move | 15.08 ± 0.09 | 16,752 | 15.35 ± 0.07 | 30,461 | 13.48 ± 0.12 | 16,711 |
| K | Empower | 13.03 ± 0.13 | 16,660 | 11.62 ± 0.08 | 30,841 | 14.56 ± 0.13 | 16,327 |

*The figure is in [`split-4096.html`](split-4096.html#average-card-play-turn).*

## Average card flip turn

The turn a card goes face-up. The main table counts **only flips its owner chose** — a card turned up by a 5's cascade or by springing a 3's Trap went face-up without anyone deciding to, and averaging those in answers a different question. Base cards are tabled separately: they cannot be flipped before the unlock, so their timing is a fact about the unlock rather than about the card.

| model | mean flip turn (chosen) | flips | any cause |
|---|---:|---:|---:|
| 32c-24h-best@4096 | 10.99 ± 0.03 | 185,953 | 10.80 ± 0.03 |
| lane-gen032@4096 | 11.00 ± 0.02 | 342,610 | 10.92 ± 0.02 |
| traps-32c-24h-gen063@4096 | 11.05 ± 0.03 | 178,339 | 10.88 ± 0.03 |

| rank | power | 32c-24h-best@4096 | n | lane-gen032@4096 | n | traps-32c-24h-gen063@4096 | n |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Action | 6.99 ± 0.10 | 16,108 | 7.19 ± 0.08 | 29,867 | 8.17 ± 0.12 | 16,250 |
| 2 | View | 10.42 ± 0.16 | 13,343 | 13.85 ± 0.12 | 22,714 | 13.63 ± 0.17 | 9,210 |
| 3 | Trap | 16.86 ± 0.18 | 7,253 | 17.38 ± 0.12 | 14,003 | 13.52 ± 0.19 | 7,280 |
| 4 | Foresight | 13.00 ± 0.16 | 12,638 | 15.14 ± 0.13 | 21,097 | 12.98 ± 0.17 | 9,533 |
| 5 | Flip | 9.79 ± 0.15 | 14,909 | 10.79 ± 0.10 | 27,665 | 10.67 ± 0.15 | 14,576 |
| 6 | Freeze | 19.40 ± 0.10 | 13,540 | 15.84 ± 0.09 | 25,647 | 16.70 ± 0.14 | 14,559 |
| 7 | Heal All | 9.08 ± 0.11 | 15,614 | 8.96 ± 0.08 | 29,254 | 9.81 ± 0.11 | 15,389 |
| 8 | Retaliate | 6.09 ± 0.10 | 16,520 | 6.13 ± 0.07 | 30,246 | 6.30 ± 0.10 | 16,660 |
| 9 | Nimble | 8.22 ± 0.12 | 15,130 | 7.67 ± 0.09 | 27,346 | 8.65 ± 0.12 | 14,935 |
| 10 | Twinstrike | 12.48 ± 0.13 | 15,568 | 11.59 ± 0.09 | 29,713 | 11.92 ± 0.14 | 15,235 |
| J | Taunt | 6.46 ± 0.09 | 14,668 | 6.18 ± 0.06 | 28,657 | 6.96 ± 0.10 | 15,000 |
| Q | Move | 15.25 ± 0.09 | 15,851 | 15.47 ± 0.07 | 29,568 | 13.48 ± 0.13 | 15,376 |
| K | Empower | 13.51 ± 0.13 | 14,811 | 12.52 ± 0.09 | 26,833 | 14.92 ± 0.13 | 14,336 |

*Flips the owner chose, played cards only.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | 6.98 ± 0.09 | 7.19 ± 0.07 | 8.18 ± 0.12 |
| 2 | View | 9.78 ± 0.15 | 13.36 ± 0.11 | 13.16 ± 0.16 |
| 3 | Trap | 14.22 ± 0.14 | 14.80 ± 0.10 | 11.57 ± 0.13 |
| 4 | Foresight | 12.31 ± 0.15 | 14.05 ± 0.12 | 12.56 ± 0.16 |
| 5 | Flip | 9.76 ± 0.15 | 10.74 ± 0.10 | 10.63 ± 0.15 |
| 6 | Freeze | 19.07 ± 0.10 | 15.36 ± 0.09 | 16.58 ± 0.14 |
| 7 | Heal All | 8.94 ± 0.10 | 8.90 ± 0.08 | 9.64 ± 0.11 |
| 8 | Retaliate | 6.10 ± 0.09 | 6.15 ± 0.07 | 6.31 ± 0.10 |
| 9 | Nimble | 8.12 ± 0.11 | 7.66 ± 0.09 | 8.53 ± 0.12 |
| 10 | Twinstrike | 12.35 ± 0.13 | 11.56 ± 0.09 | 11.78 ± 0.14 |
| J | Taunt | 6.15 ± 0.08 | 6.05 ± 0.06 | 6.66 ± 0.10 |
| Q | Move | 15.22 ± 0.09 | 15.44 ± 0.07 | 13.49 ± 0.13 |
| K | Empower | 13.32 ± 0.13 | 12.30 ± 0.08 | 14.86 ± 0.13 |

*Any cause — chosen, cascaded, or sprung.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | 15.41 ± 0.09 | 16.40 ± 0.09 | 15.74 ± 0.10 |
| 2 | View | 15.65 ± 0.10 | 16.76 ± 0.10 | 15.99 ± 0.12 |
| 3 | Trap | 15.92 ± 0.10 | 16.88 ± 0.09 | 15.89 ± 0.10 |
| 4 | Foresight | 15.61 ± 0.10 | 16.69 ± 0.10 | 15.95 ± 0.10 |
| 5 | Flip | 15.68 ± 0.10 | 16.67 ± 0.10 | 15.97 ± 0.11 |
| 6 | Freeze | 15.72 ± 0.10 | 16.64 ± 0.09 | 15.98 ± 0.11 |
| 7 | Heal All | 15.25 ± 0.08 | 15.89 ± 0.08 | 15.56 ± 0.10 |
| 8 | Retaliate | 15.64 ± 0.11 | 16.27 ± 0.09 | 15.79 ± 0.10 |
| 9 | Nimble | 15.68 ± 0.10 | 16.58 ± 0.09 | 15.89 ± 0.11 |
| 10 | Twinstrike | 15.67 ± 0.11 | 16.58 ± 0.10 | 15.88 ± 0.11 |
| J | Taunt | 15.42 ± 0.09 | 16.27 ± 0.09 | 15.64 ± 0.10 |
| Q | Move | 15.72 ± 0.11 | 16.47 ± 0.10 | 15.83 ± 0.11 |
| K | Empower | 15.62 ± 0.10 | 16.43 ± 0.09 | 15.89 ± 0.11 |

*Base cards, any cause.*

*The figure is in [`split-4096.html`](split-4096.html#average-card-flip-turn).*

## Turns spent face-down

Measured in the owner's own turns, so a card flipped on the turn it was played is **0**. Three columns because one number would be a lie by omission: a rank that is flipped fast *and* killed fast has a short tenure for two different reasons.

* **among flipped** — cards that were eventually turned face-up. The decision.
* **never flipped** — the share that were not, whether killed hidden or still hidden at the end. This is the censoring, stated rather than dropped.
* **to exit** — every played card, counting a hidden death or the end of the game as the end of its tenure. How long a card actually spends hidden.

| model | mean turns face-down (among flipped) | never flipped | mean turns to exit (all cards) |
|---|---:|---:|---:|
| 32c-24h-best@4096 | 0.55 ± 0.01 | 4.6% | 0.61 ± 0.01 |
| lane-gen032@4096 | 0.65 ± 0.01 | 4.6% | 0.74 ± 0.01 |
| traps-32c-24h-gen063@4096 | 0.66 ± 0.01 | 9.1% | 0.79 ± 0.01 |

| rank | power | 32c-24h-best@4096 | n | lane-gen032@4096 | n | traps-32c-24h-gen063@4096 | n |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Action | 0.20 ± 0.01 | 16,876 | 0.08 ± 0.01 | 30,962 | 0.09 ± 0.01 | 16,554 |
| 2 | View | 0.56 ± 0.03 | 15,436 | 1.20 ± 0.03 | 26,210 | 2.28 ± 0.06 | 10,732 |
| 3 | Trap | 2.52 ± 0.06 | 15,324 | 2.73 ± 0.05 | 28,587 | 1.94 ± 0.04 | 16,156 |
| 4 | Foresight | 1.10 ± 0.04 | 14,582 | 1.23 ± 0.03 | 25,539 | 1.95 ± 0.06 | 11,051 |
| 5 | Flip | 0.62 ± 0.02 | 15,267 | 0.63 ± 0.02 | 28,368 | 0.74 ± 0.02 | 14,970 |
| 6 | Freeze | 0.46 ± 0.03 | 14,181 | 0.85 ± 0.02 | 28,460 | 0.37 ± 0.02 | 15,051 |
| 7 | Heal All | 0.24 ± 0.01 | 16,560 | 0.10 ± 0.01 | 30,573 | 0.35 ± 0.02 | 16,384 |
| 8 | Retaliate | 0.14 ± 0.01 | 16,821 | 0.16 ± 0.01 | 30,847 | 0.13 ± 0.01 | 16,736 |
| 9 | Nimble | 0.40 ± 0.02 | 16,273 | 0.50 ± 0.02 | 29,860 | 0.40 ± 0.02 | 16,053 |
| 10 | Twinstrike | 0.24 ± 0.02 | 16,089 | 0.29 ± 0.01 | 30,296 | 0.50 ± 0.03 | 15,923 |
| J | Taunt | 0.12 ± 0.01 | 16,879 | 0.12 ± 0.01 | 31,052 | 0.13 ± 0.01 | 16,805 |
| Q | Move | 0.24 ± 0.01 | 16,168 | 0.15 ± 0.01 | 29,962 | 0.23 ± 0.01 | 15,895 |
| K | Empower | 0.46 ± 0.02 | 15,500 | 0.77 ± 0.02 | 29,136 | 0.48 ± 0.02 | 14,767 |

*Turns face-down before being flipped, by rank.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | 0.005 ± 0.001 | 0.003 ± 0.001 | 0.011 ± 0.002 |
| 2 | View | 0.067 ± 0.004 | 0.134 ± 0.004 | 0.355 ± 0.008 |
| 3 | Trap | 0.031 ± 0.003 | 0.056 ± 0.003 | 0.025 ± 0.002 |
| 4 | Foresight | 0.127 ± 0.005 | 0.132 ± 0.004 | 0.334 ± 0.008 |
| 5 | Flip | 0.070 ± 0.004 | 0.048 ± 0.003 | 0.100 ± 0.005 |
| 6 | Freeze | 0.110 ± 0.006 | 0.081 ± 0.003 | 0.076 ± 0.004 |
| 7 | Heal All | 0.016 ± 0.002 | 0.007 ± 0.001 | 0.031 ± 0.003 |
| 8 | Retaliate | 0.002 ± 0.001 | 0.003 ± 0.001 | 0.007 ± 0.001 |
| 9 | Nimble | 0.033 ± 0.003 | 0.043 ± 0.002 | 0.041 ± 0.003 |
| 10 | Twinstrike | 0.029 ± 0.003 | 0.017 ± 0.001 | 0.055 ± 0.004 |
| J | Taunt | 0.004 ± 0.001 | 0.003 ± 0.001 | 0.006 ± 0.001 |
| Q | Move | 0.035 ± 0.003 | 0.016 ± 0.002 | 0.049 ± 0.004 |
| K | Empower | 0.070 ± 0.004 | 0.055 ± 0.003 | 0.096 ± 0.005 |

*Share of played cards of each rank never turned face-up.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | 0.20 ± 0.01 | 0.09 ± 0.01 | 0.10 ± 0.01 |
| 2 | View | 0.63 ± 0.03 | 1.37 ± 0.03 | 2.39 ± 0.05 |
| 3 | Trap | 2.61 ± 0.06 | 2.86 ± 0.05 | 1.98 ± 0.05 |
| 4 | Foresight | 1.21 ± 0.04 | 1.38 ± 0.04 | 2.07 ± 0.05 |
| 5 | Flip | 0.66 ± 0.02 | 0.67 ± 0.02 | 0.80 ± 0.02 |
| 6 | Freeze | 0.58 ± 0.03 | 0.99 ± 0.03 | 0.45 ± 0.02 |
| 7 | Heal All | 0.25 ± 0.01 | 0.10 ± 0.01 | 0.38 ± 0.02 |
| 8 | Retaliate | 0.14 ± 0.01 | 0.17 ± 0.01 | 0.13 ± 0.01 |
| 9 | Nimble | 0.45 ± 0.02 | 0.57 ± 0.02 | 0.45 ± 0.02 |
| 10 | Twinstrike | 0.29 ± 0.02 | 0.33 ± 0.02 | 0.57 ± 0.03 |
| J | Taunt | 0.13 ± 0.01 | 0.13 ± 0.01 | 0.13 ± 0.01 |
| Q | Move | 0.31 ± 0.02 | 0.17 ± 0.01 | 0.29 ± 0.01 |
| K | Empower | 0.54 ± 0.03 | 0.88 ± 0.03 | 0.57 ± 0.02 |

*Turns face-down counting hidden deaths and the game's end.*

*The figure is in [`split-4096.html`](split-4096.html#turns-spent-face-down).*

## Hand size at the unlock

`FINDINGS.md` H2: every card in hand after the piles empty is a turn the opponent cannot close a lane. The score column is the **larger-hand side's**, over the games where the two hands differed — one observation per game, not per player, so a game cannot vote twice. 0.500 would mean holding more cards is worth nothing.

| model | mean hand at unlock | median | score of the larger hand | games | tied |
|---|---:|---:|---:|---:|---:|
| 32c-24h-best@4096 | 6.34 ± 0.02 | 6 | 0.6926 ± 0.0139 | 4,561 | 25.8% |
| lane-gen032@4096 | 6.21 ± 0.02 | 6 | 0.6880 ± 0.0100 | 8,707 | 22.7% |
| traps-32c-24h-gen063@4096 | 6.22 ± 0.02 | 6 | 0.6996 ± 0.0134 | 4,762 | 22.5% |

| margin | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---:|---:|---:|
| +1 | 0.6277 ± 0.0195 | 0.6112 ± 0.0147 | 0.6071 ± 0.0200 |
| +2 | 0.7279 ± 0.0247 | 0.7120 ± 0.0173 | 0.7259 ± 0.0239 |
| +3 | 0.8119 ± 0.0327 | 0.8151 ± 0.0218 | 0.8231 ± 0.0303 |
| +4 or more | 0.9128 ± 0.0375 | 0.8881 ± 0.0262 | 0.9361 ± 0.0238 |

*Score of the side holding this many more cards at the unlock.*

*The figure is in [`split-4096.html`](split-4096.html#hand-size-at-the-unlock).*

## Win rate with each card in the opening hand

The opening hand is the one held at the start of that player's **own** first turn — the deal plus the draw that opens a turn — so both players are measured on the same number of cards. (`GameState::new` performs P0's opening draw, so 'the hand at setup' would give P0 six cards and P1 five.)

**Read the exclusive table.** It is the score of the games where you held the card and your opponent did not. The inclusive one pools in the games where both held it, and those contribute a win and a loss in symmetric pairs — they pull every rank toward 0.500 without saying anything about the card.

| rank | power | 32c-24h-best@4096 | n | lane-gen032@4096 | n | traps-32c-24h-gen063@4096 | n |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Action | 0.5191 ± 0.0194 | 3,016 | 0.5240 ± 0.0143 | 5,518 | 0.5337 ± 0.0196 | 3,016 |
| 2 | View | 0.4876 ± 0.0199 | 2,954 | 0.4862 ± 0.0144 | 5,470 | 0.4425 ± 0.0197 | 2,954 |
| 3 | Trap | 0.5000 ± 0.0195 | 2,984 | 0.5142 ± 0.0143 | 5,498 | 0.5226 ± 0.0195 | 2,984 |
| 4 | Foresight | 0.4701 ± 0.0194 | 2,960 | 0.4568 ± 0.0143 | 5,412 | 0.4341 ± 0.0194 | 2,960 |
| 5 | Flip | 0.4829 ± 0.0193 | 3,044 | 0.4786 ± 0.0141 | 5,612 | 0.4854 ± 0.0196 | 3,044 |
| 6 | Freeze | 0.4834 ± 0.0197 | 2,930 | 0.4515 ± 0.0142 | 5,472 | 0.4672 ± 0.0199 | 2,930 |
| 7 | Heal All | 0.5337 ± 0.0193 | 3,042 | 0.5386 ± 0.0142 | 5,526 | 0.5482 ± 0.0192 | 3,042 |
| 8 | Retaliate | 0.5211 ± 0.0195 | 2,958 | 0.5314 ± 0.0145 | 5,372 | 0.5353 ± 0.0199 | 2,958 |
| 9 | Nimble | 0.5316 ± 0.0193 | 3,010 | 0.5287 ± 0.0145 | 5,402 | 0.5523 ± 0.0195 | 3,010 |
| 10 | Twinstrike | 0.4940 ± 0.0200 | 2,902 | 0.4943 ± 0.0144 | 5,418 | 0.4978 ± 0.0199 | 2,902 |
| J | Taunt | 0.5151 ± 0.0197 | 2,982 | 0.5143 ± 0.0144 | 5,486 | 0.5173 ± 0.0196 | 2,982 |
| Q | Move | 0.5056 ± 0.0194 | 3,034 | 0.4972 ± 0.0145 | 5,468 | 0.4997 ± 0.0195 | 3,034 |
| K | Empower | 0.4734 ± 0.0196 | 2,954 | 0.5039 ± 0.0146 | 5,384 | 0.4993 ± 0.0197 | 2,954 |

*Score when you hold this rank and the opponent does not.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | 0.5113 ± 0.0115 | 0.5142 ± 0.0085 | 0.5199 ± 0.0116 |
| 2 | View | 0.4928 ± 0.0116 | 0.4919 ± 0.0085 | 0.4664 ± 0.0116 |
| 3 | Trap | 0.5000 ± 0.0112 | 0.5082 ± 0.0083 | 0.5129 ± 0.0111 |
| 4 | Foresight | 0.4827 ± 0.0113 | 0.4752 ± 0.0083 | 0.4618 ± 0.0114 |
| 5 | Flip | 0.4898 ± 0.0115 | 0.4872 ± 0.0084 | 0.4913 ± 0.0116 |
| 6 | Freeze | 0.4905 ± 0.0113 | 0.4716 ± 0.0084 | 0.4813 ± 0.0114 |
| 7 | Heal All | 0.5199 ± 0.0114 | 0.5229 ± 0.0084 | 0.5284 ± 0.0114 |
| 8 | Retaliate | 0.5123 ± 0.0113 | 0.5179 ± 0.0083 | 0.5205 ± 0.0116 |
| 9 | Nimble | 0.5191 ± 0.0117 | 0.5167 ± 0.0084 | 0.5317 ± 0.0119 |
| 10 | Twinstrike | 0.4966 ± 0.0114 | 0.4967 ± 0.0083 | 0.4987 ± 0.0113 |
| J | Taunt | 0.5088 ± 0.0115 | 0.5084 ± 0.0084 | 0.5101 ± 0.0114 |
| Q | Move | 0.5034 ± 0.0116 | 0.4983 ± 0.0085 | 0.4998 ± 0.0117 |
| K | Empower | 0.4845 ± 0.0115 | 0.5023 ± 0.0085 | 0.4996 ± 0.0115 |

*Inclusive: score whenever you hold at least one, whatever the opponent holds. Kept for contrast.*

*The figure is in [`split-4096.html`](split-4096.html#win-rate-with-each-card-in-the-opening-hand).*

## Win rate with each card in hand at the unlock

The same two estimators, on the hand held when the last pile emptied. Restricted to games that reached the unlock.

The second table is the one to trust. Holding a particular rank at the unlock is partly just holding *more cards*, and the section above shows that is worth something on its own; **adjusted** subtracts the mean score at the same hand size, leaving what is associated with the card rather than with the size of the hand it sits in. It is a difference from 0, not a win rate: `+0.02` is two points of win probability above an average hand of that size.

| rank | power | 32c-24h-best@4096 | n | lane-gen032@4096 | n | traps-32c-24h-gen063@4096 | n |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Action | 0.5286 ± 0.0301 | 1,154 | 0.5721 ± 0.0190 | 2,734 | 0.5428 ± 0.0222 | 2,148 |
| 2 | View | 0.5626 ± 0.0188 | 2,977 | 0.5314 ± 0.0136 | 5,551 | 0.5720 ± 0.0185 | 3,028 |
| 3 | Trap | 0.5354 ± 0.0186 | 3,107 | 0.5586 ± 0.0132 | 5,841 | 0.5493 ± 0.0190 | 2,913 |
| 4 | Foresight | 0.5776 ± 0.0180 | 3,172 | 0.5471 ± 0.0138 | 5,516 | 0.5941 ± 0.0187 | 2,953 |
| 5 | Flip | 0.6128 ± 0.0180 | 2,983 | 0.6076 ± 0.0131 | 5,640 | 0.5966 ± 0.0181 | 3,034 |
| 6 | Freeze | 0.5981 ± 0.0242 | 1,783 | 0.5959 ± 0.0146 | 4,809 | 0.6809 ± 0.0195 | 2,466 |
| 7 | Heal All | 0.4462 ± 0.0202 | 2,529 | 0.4564 ± 0.0145 | 4,700 | 0.4275 ± 0.0192 | 2,876 |
| 8 | Retaliate | 0.6353 ± 0.0320 | 913 | 0.6071 ± 0.0238 | 1,769 | 0.5956 ± 0.0275 | 1,313 |
| 9 | Nimble | 0.5279 ± 0.0221 | 2,183 | 0.5918 ± 0.0169 | 3,411 | 0.5081 ± 0.0208 | 2,456 |
| 10 | Twinstrike | 0.5421 ± 0.0183 | 3,115 | 0.5415 ± 0.0133 | 5,728 | 0.5227 ± 0.0190 | 2,930 |
| J | Taunt | 0.5750 ± 0.0378 | 687 | 0.5603 ± 0.0292 | 1,160 | 0.5688 ± 0.0278 | 1,366 |
| Q | Move | 0.5114 ± 0.0230 | 2,053 | 0.5509 ± 0.0170 | 3,603 | 0.5648 ± 0.0213 | 2,330 |
| K | Empower | 0.5019 ± 0.0181 | 3,151 | 0.5170 ± 0.0132 | 5,824 | 0.4936 ± 0.0197 | 2,747 |

*Score when you hold this rank at the unlock and the opponent does not.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | -0.0115 ± 0.0285 | +0.0372 ± 0.0180 | +0.0191 ± 0.0209 |
| 2 | View | +0.0188 ± 0.0180 | +0.0037 ± 0.0131 | +0.0030 ± 0.0177 |
| 3 | Trap | -0.0112 ± 0.0179 | +0.0081 ± 0.0126 | -0.0013 ± 0.0179 |
| 4 | Foresight | +0.0364 ± 0.0174 | +0.0149 ± 0.0132 | +0.0258 ± 0.0180 |
| 5 | Flip | +0.0545 ± 0.0174 | +0.0405 ± 0.0127 | +0.0333 ± 0.0174 |
| 6 | Freeze | +0.0882 ± 0.0234 | +0.0689 ± 0.0138 | +0.1400 ± 0.0189 |
| 7 | Heal All | -0.0547 ± 0.0192 | -0.0430 ± 0.0138 | -0.0669 ± 0.0176 |
| 8 | Retaliate | +0.0813 ± 0.0307 | +0.0597 ± 0.0229 | +0.0360 ± 0.0263 |
| 9 | Nimble | -0.0094 ± 0.0209 | +0.0437 ± 0.0163 | -0.0235 ± 0.0196 |
| 10 | Twinstrike | +0.0213 ± 0.0176 | +0.0192 ± 0.0127 | -0.0047 ± 0.0177 |
| J | Taunt | +0.0465 ± 0.0365 | +0.0436 ± 0.0287 | +0.0482 ± 0.0261 |
| Q | Move | +0.0389 ± 0.0222 | +0.0852 ± 0.0163 | +0.0731 ± 0.0200 |
| K | Empower | -0.0069 ± 0.0174 | +0.0038 ± 0.0127 | -0.0037 ± 0.0189 |

*The same, minus the mean score at that hand size.*

*The figure is in [`split-4096.html`](split-4096.html#win-rate-with-each-card-in-hand-at-the-unlock).*

## Pairs

A pair is two face-up same-rank cards on one side of one lane, declared with an action (§5). Rates are **per player-game**, so 'pairs per game' is what one player declares in one game; the game as a whole sees twice that.

| model | pairs declared per player-game | per game (both sides) | player-games with a pair | cards that were ever paired |
|---|---:|---:|---:|---:|
| 32c-24h-best@4096 | 0.150 ± 0.007 | 0.30 | 14.0% | 1.5% |
| lane-gen032@4096 | 0.122 ± 0.005 | 0.24 | 11.5% | 1.2% |
| traps-32c-24h-gen063@4096 | 0.138 ± 0.007 | 0.28 | 12.8% | 1.3% |

| rank | power | 32c-24h-best@4096 | n | lane-gen032@4096 | n | traps-32c-24h-gen063@4096 | n |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Action | 0.007 ± 0.002 | 19,818 | 0.008 ± 0.002 | 36,279 | 0.003 ± 0.001 | 19,598 |
| 2 | View | 0.011 ± 0.002 | 19,304 | 0.007 ± 0.001 | 35,379 | 0.008 ± 0.002 | 19,392 |
| 3 | Trap | 0.017 ± 0.003 | 18,664 | 0.010 ± 0.001 | 35,656 | 0.017 ± 0.003 | 19,419 |
| 4 | Foresight | 0.010 ± 0.002 | 19,600 | 0.009 ± 0.001 | 34,687 | 0.007 ± 0.002 | 19,501 |
| 5 | Flip | 0.014 ± 0.002 | 19,333 | 0.013 ± 0.002 | 35,068 | 0.017 ± 0.003 | 19,548 |
| 6 | Freeze | 0.034 ± 0.004 | 18,802 | 0.008 ± 0.001 | 36,195 | 0.027 ± 0.003 | 19,149 |
| 7 | Heal All | 0.011 ± 0.002 | 19,670 | 0.009 ± 0.002 | 35,994 | 0.010 ± 0.002 | 19,737 |
| 8 | Retaliate | 0.041 ± 0.004 | 19,726 | 0.054 ± 0.004 | 36,109 | 0.022 ± 0.003 | 19,711 |
| 9 | Nimble | 0.003 ± 0.001 | 19,662 | 0.002 ± 0.001 | 36,403 | 0.004 ± 0.001 | 19,567 |
| 10 | Twinstrike | 0.003 ± 0.001 | 19,396 | 0.002 ± 0.001 | 35,911 | 0.004 ± 0.001 | 19,666 |
| J | Taunt | 0.003 ± 0.001 | 19,864 | 0.003 ± 0.001 | 36,432 | 0.005 ± 0.001 | 19,821 |
| Q | Move | 0.015 ± 0.002 | 19,526 | 0.012 ± 0.002 | 35,573 | 0.025 ± 0.003 | 19,485 |
| K | Empower | 0.021 ± 0.003 | 19,330 | 0.016 ± 0.002 | 35,899 | 0.025 ± 0.003 | 18,997 |

*Share of the cards of each rank that entered play and were ever a member of a declared pair. The rate that is comparable across ranks.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | 0.006 ± 0.002 | 0.007 ± 0.001 | 0.003 ± 0.001 |
| 2 | View | 0.008 ± 0.002 | 0.005 ± 0.001 | 0.006 ± 0.001 |
| 3 | Trap | 0.013 ± 0.002 | 0.008 ± 0.001 | 0.013 ± 0.002 |
| 4 | Foresight | 0.008 ± 0.002 | 0.007 ± 0.001 | 0.006 ± 0.001 |
| 5 | Flip | 0.011 ± 0.002 | 0.010 ± 0.001 | 0.014 ± 0.002 |
| 6 | Freeze | 0.026 ± 0.003 | 0.006 ± 0.001 | 0.021 ± 0.003 |
| 7 | Heal All | 0.009 ± 0.002 | 0.007 ± 0.001 | 0.008 ± 0.002 |
| 8 | Retaliate | 0.033 ± 0.004 | 0.043 ± 0.003 | 0.018 ± 0.003 |
| 9 | Nimble | 0.002 ± 0.001 | 0.002 ± 0.001 | 0.003 ± 0.001 |
| 10 | Twinstrike | 0.002 ± 0.001 | 0.001 ± 0.000 | 0.004 ± 0.001 |
| J | Taunt | 0.003 ± 0.001 | 0.003 ± 0.001 | 0.004 ± 0.001 |
| Q | Move | 0.012 ± 0.002 | 0.010 ± 0.001 | 0.020 ± 0.003 |
| K | Empower | 0.016 ± 0.002 | 0.013 ± 0.002 | 0.020 ± 0.003 |

*Pairs of each rank declared per player-game. Depends on how often the rank is drawn as well as on how pairable it is.*

*The figure is in [`split-4096.html`](split-4096.html#pairs).*

## How cards die: face-up or face-down

Every card that entered play and was killed, split by which side it was showing when it died. A face-down card is a blank 2-HP card whatever its rank (§5), so dying face-down means its power never did anything — the flip that would have paid for it never happened.

One group of ranks never strictly dies face-down: a face-down card with a death trigger springs face-up instead of dying (§6) and stays on the board. In these corpora that is **3**. Here the spring **counts as that card's death, face-down**, and anything that happens to it afterwards is not counted again — the trap firing is the same event as a Blast or a Bomb going off on a real death, so this keeps those ranks comparable.

| model | deaths per game | share of cards that die | died face-up | died face-down |
|---|---:|---:|---:|---:|
| 32c-24h-best@4096 | 33.03 | 80.3% | 0.9110 ± 0.0015 | 0.0890 |
| lane-gen032@4096 | 33.65 | 81.4% | 0.9220 ± 0.0010 | 0.0780 |
| traps-32c-24h-gen063@4096 | 32.22 | 78.1% | 0.8509 ± 0.0019 | 0.1491 |

| rank | power | 32c-24h-best@4096 | n | lane-gen032@4096 | n | traps-32c-24h-gen063@4096 | n |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Action | 0.974 ± 0.002 | 17,576 | 0.981 ± 0.002 | 32,603 | 0.969 ± 0.003 | 16,810 |
| 2 | View | 0.917 ± 0.005 | 15,269 | 0.871 ± 0.004 | 27,291 | 0.618 ± 0.009 | 14,937 |
| 3 | Trap | 0.546 ± 0.009 | 15,067 | 0.625 ± 0.006 | 27,799 | 0.483 ± 0.009 | 15,631 |
| 4 | Foresight | 0.867 ± 0.006 | 14,943 | 0.874 ± 0.004 | 25,581 | 0.632 ± 0.008 | 15,021 |
| 5 | Flip | 0.911 ± 0.005 | 14,642 | 0.931 ± 0.003 | 28,175 | 0.868 ± 0.006 | 14,246 |
| 6 | Freeze | 0.901 ± 0.005 | 12,916 | 0.915 ± 0.003 | 28,608 | 0.908 ± 0.005 | 13,321 |
| 7 | Heal All | 0.967 ± 0.003 | 15,993 | 0.980 ± 0.002 | 30,591 | 0.946 ± 0.004 | 15,337 |
| 8 | Retaliate | 0.978 ± 0.002 | 15,594 | 0.979 ± 0.002 | 26,115 | 0.970 ± 0.003 | 15,457 |
| 9 | Nimble | 0.951 ± 0.003 | 17,546 | 0.947 ± 0.003 | 32,574 | 0.940 ± 0.004 | 16,829 |
| 10 | Twinstrike | 0.956 ± 0.003 | 17,192 | 0.970 ± 0.002 | 32,458 | 0.930 ± 0.004 | 16,757 |
| J | Taunt | 0.973 ± 0.003 | 17,912 | 0.980 ± 0.002 | 33,027 | 0.969 ± 0.003 | 17,386 |
| Q | Move | 0.953 ± 0.004 | 14,248 | 0.969 ± 0.002 | 26,964 | 0.928 ± 0.005 | 13,406 |
| K | Empower | 0.906 ± 0.005 | 14,028 | 0.926 ± 0.003 | 27,289 | 0.877 ± 0.006 | 12,850 |

*Of the cards of this rank that died, the share that were face-up at the time.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | 0.887 ± 0.005 | 0.899 ± 0.003 | 0.858 ± 0.005 |
| 2 | View | 0.791 ± 0.006 | 0.771 ± 0.004 | 0.770 ± 0.006 |
| 3 | Trap | 0.807 ± 0.006 | 0.780 ± 0.005 | 0.805 ± 0.006 |
| 4 | Foresight | 0.762 ± 0.006 | 0.737 ± 0.005 | 0.770 ± 0.006 |
| 5 | Flip | 0.757 ± 0.006 | 0.803 ± 0.004 | 0.729 ± 0.006 |
| 6 | Freeze | 0.687 ± 0.007 | 0.790 ± 0.004 | 0.696 ± 0.007 |
| 7 | Heal All | 0.813 ± 0.006 | 0.850 ± 0.004 | 0.777 ± 0.006 |
| 8 | Retaliate | 0.791 ± 0.006 | 0.723 ± 0.005 | 0.784 ± 0.006 |
| 9 | Nimble | 0.892 ± 0.005 | 0.895 ± 0.003 | 0.860 ± 0.005 |
| 10 | Twinstrike | 0.886 ± 0.005 | 0.904 ± 0.003 | 0.852 ± 0.005 |
| J | Taunt | 0.902 ± 0.004 | 0.907 ± 0.003 | 0.877 ± 0.005 |
| Q | Move | 0.730 ± 0.006 | 0.758 ± 0.005 | 0.688 ± 0.007 |
| K | Empower | 0.726 ± 0.006 | 0.760 ± 0.005 | 0.676 ± 0.007 |

*Share of the cards of each rank that entered play and were killed at all.*

*The figure is in [`split-4096.html`](split-4096.html#how-cards-die-face-up-or-face-down).*

## What becomes of a face-down card

Every card is played face-down, so this is the whole population: of the cards you put on the board, how many ever come up, how many are killed before they do, and how many are still hidden when the game ends. The five outcomes partition the cards played from hand — base cards are excluded, since nobody chose to play them.

| model | flipped by choice | flipped by a cascade | sprang its trap | killed face-down | face-down at the end | ever face-up |
|---|---:|---:|---:|---:|---:|---:|
| 32c-24h-best@4096 | 0.862 | 0.063 | 0.030 | 0.030 | 0.016 | 0.954 |
| lane-gen032@4096 | 0.861 | 0.069 | 0.024 | 0.030 | 0.016 | 0.954 |
| traps-32c-24h-gen063@4096 | 0.823 | 0.051 | 0.035 | 0.075 | 0.015 | 0.909 |

| rank | power | 32c-24h-best@4096 | n | lane-gen032@4096 | n | traps-32c-24h-gen063@4096 | n |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Action | 0.995 ± 0.001 | 16,958 | 0.997 ± 0.001 | 31,047 | 0.989 ± 0.002 | 16,738 |
| 2 | View | 0.933 ± 0.004 | 16,540 | 0.866 ± 0.004 | 30,269 | 0.645 ± 0.008 | 16,628 |
| 3 | Trap | 0.969 ± 0.003 | 15,812 | 0.944 ± 0.003 | 30,288 | 0.975 ± 0.002 | 16,567 |
| 4 | Foresight | 0.873 ± 0.005 | 16,704 | 0.868 ± 0.004 | 29,421 | 0.666 ± 0.008 | 16,605 |
| 5 | Flip | 0.930 ± 0.004 | 16,415 | 0.952 ± 0.003 | 29,802 | 0.900 ± 0.005 | 16,630 |
| 6 | Freeze | 0.890 ± 0.006 | 15,936 | 0.919 ± 0.003 | 30,965 | 0.924 ± 0.004 | 16,283 |
| 7 | Heal All | 0.984 ± 0.002 | 16,836 | 0.993 ± 0.001 | 30,786 | 0.969 ± 0.003 | 16,903 |
| 8 | Retaliate | 0.998 ± 0.001 | 16,862 | 0.997 ± 0.001 | 30,949 | 0.993 ± 0.001 | 16,847 |
| 9 | Nimble | 0.967 ± 0.003 | 16,834 | 0.957 ± 0.002 | 31,207 | 0.959 ± 0.003 | 16,739 |
| 10 | Twinstrike | 0.971 ± 0.003 | 16,578 | 0.983 ± 0.001 | 30,819 | 0.945 ± 0.004 | 16,848 |
| J | Taunt | 0.996 ± 0.001 | 16,944 | 0.997 ± 0.001 | 31,146 | 0.994 ± 0.001 | 16,901 |
| Q | Move | 0.965 ± 0.003 | 16,752 | 0.984 ± 0.002 | 30,461 | 0.951 ± 0.004 | 16,711 |
| K | Empower | 0.930 ± 0.004 | 16,660 | 0.945 ± 0.003 | 30,841 | 0.904 ± 0.005 | 16,327 |

*Share of each rank played from hand that was ever face-up, by any cause.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | 0.005 ± 0.001 | 0.002 ± 0.001 | 0.009 ± 0.001 |
| 2 | View | 0.050 ± 0.004 | 0.094 ± 0.003 | 0.314 ± 0.008 |
| 3 | Trap | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 4 | Foresight | 0.095 ± 0.005 | 0.087 ± 0.003 | 0.303 ± 0.008 |
| 5 | Flip | 0.054 ± 0.004 | 0.042 ± 0.002 | 0.085 ± 0.005 |
| 6 | Freeze | 0.053 ± 0.004 | 0.056 ± 0.003 | 0.047 ± 0.003 |
| 7 | Heal All | 0.013 ± 0.002 | 0.005 ± 0.001 | 0.027 ± 0.003 |
| 8 | Retaliate | 0.002 ± 0.001 | 0.003 ± 0.001 | 0.006 ± 0.001 |
| 9 | Nimble | 0.028 ± 0.003 | 0.035 ± 0.002 | 0.036 ± 0.003 |
| 10 | Twinstrike | 0.019 ± 0.002 | 0.012 ± 0.001 | 0.045 ± 0.003 |
| J | Taunt | 0.004 ± 0.001 | 0.003 ± 0.001 | 0.005 ± 0.001 |
| Q | Move | 0.017 ± 0.002 | 0.009 ± 0.001 | 0.034 ± 0.003 |
| K | Empower | 0.055 ± 0.004 | 0.045 ± 0.002 | 0.070 ± 0.004 |

*Share killed while still face-down — the power never fired.*

*The 3 figures are in [`split-4096.html`](split-4096.html#what-becomes-of-a-face-down-card).*

## What a card is worth

Two answers to the same question, by different routes, and they are worth reading against each other.

**Counterfactual** holds a real position fixed and swaps the card in hand, asking the value head what changed. It is exact about the position and only as good as that head. It is the one measurement in this document that cannot come from played games.

**Corpus-derived** fits the result on how many more of each rank you held than your opponent, so each rank is measured with the rest of the hand held fixed. It needs no network, so it works for any agent — including `random`. Both tables are **relative to an average card**, which is the counterfactual's convention, so the two are on the same scale.

The *dealt* table is the one with an identification argument behind it: the opening hand is dealt at random, so how many of a rank you were dealt is randomly assigned and its coefficient is a causal effect rather than a correlation. The *unlock* table is what you were still holding, which you chose, and it is descriptive.

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | +1.27 ± 0.04 | +3.45 ± 0.06 | +2.25 ± 0.03 |
| 2 | View | -2.60 ± 0.03 | -2.91 ± 0.06 | -1.15 ± 0.03 |
| 3 | Trap | +0.12 ± 0.03 | -1.79 ± 0.07 | -1.21 ± 0.03 |
| 4 | Foresight | -1.88 ± 0.03 | -3.78 ± 0.06 | -0.99 ± 0.02 |
| 5 | Flip | -1.24 ± 0.03 | +1.18 ± 0.07 | -1.69 ± 0.03 |
| 6 | Freeze | -2.35 ± 0.04 | -0.97 ± 0.06 | -1.03 ± 0.03 |
| 7 | Heal All | +3.10 ± 0.05 | +2.05 ± 0.07 | +2.12 ± 0.04 |
| 8 | Retaliate | +3.20 ± 0.05 | +0.55 ± 0.07 | +2.60 ± 0.05 |
| 9 | Nimble | +0.10 ± 0.04 | -0.02 ± 0.05 | -0.59 ± 0.03 |
| 10 | Twinstrike | +0.15 ± 0.03 | -0.94 ± 0.05 | -1.11 ± 0.02 |
| J | Taunt | +1.99 ± 0.05 | +2.37 ± 0.09 | +2.79 ± 0.05 |
| Q | Move | +0.65 ± 0.06 | +2.25 ± 0.06 | +0.65 ± 0.04 |
| K | Empower | -2.51 ± 0.04 | -1.44 ± 0.05 | -2.63 ± 0.04 |

*`duel52 card-value`: holding the position fixed, what is this card worth in hand rather than an average card, in win-probability points? Each column is that checkpoint's own value head.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | +1.46 ± 1.53 | +1.62 ± 1.11 | +2.55 ± 1.55 |
| 2 | View | -1.19 ± 1.54 | -1.53 ± 1.12 | -5.16 ± 1.56 |
| 3 | Trap | -0.11 ± 1.52 | +0.72 ± 1.13 | +1.43 ± 1.53 |
| 4 | Foresight | -2.77 ± 1.53 | -3.24 ± 1.14 | -5.63 ± 1.55 |
| 5 | Flip | -1.65 ± 1.52 | -1.54 ± 1.11 | -1.68 ± 1.55 |
| 6 | Freeze | -1.66 ± 1.51 | -3.76 ± 1.13 | -2.59 ± 1.55 |
| 7 | Heal All | +2.54 ± 1.54 | +2.79 ± 1.13 | +3.63 ± 1.53 |
| 8 | Retaliate | +2.42 ± 1.54 | +2.55 ± 1.15 | +3.25 ± 1.57 |
| 9 | Nimble | +2.34 ± 1.50 | +2.14 ± 1.14 | +3.31 ± 1.55 |
| 10 | Twinstrike | -0.49 ± 1.58 | -0.56 ± 1.13 | -0.27 ± 1.53 |
| J | Taunt | +1.76 ± 1.55 | +1.02 ± 1.13 | +1.47 ± 1.54 |
| Q | Move | -0.26 ± 1.52 | -0.46 ± 1.14 | -0.02 ± 1.52 |
| K | Empower | -2.37 ± 1.53 | +0.26 ± 1.14 | -0.29 ± 1.55 |

***Dealt.** A logistic fit of the result on how many more of each rank you were dealt than your opponent, relative to an average card, in win-probability points. The opening hand is dealt at random, so this is a randomised comparison rather than a correlation — it is the closest thing here to an experiment.*

| rank | power | 32c-24h-best@4096 | lane-gen032@4096 | traps-32c-24h-gen063@4096 |
|---|---|---:|---:|---:|
| A | Action | +0.43 ± 2.81 | +3.35 ± 1.80 | +2.28 ± 2.01 |
| 2 | View | -1.24 ± 1.71 | -2.89 ± 1.15 | -4.30 ± 1.74 |
| 3 | Trap | -5.18 ± 1.53 | -4.26 ± 1.10 | -3.67 ± 1.72 |
| 4 | Foresight | -0.02 ± 1.52 | -0.87 ± 1.08 | -0.95 ± 1.79 |
| 5 | Flip | +2.02 ± 1.71 | -0.54 ± 1.26 | +0.71 ± 1.61 |
| 6 | Freeze | +5.04 ± 1.41 | +2.93 ± 1.11 | +7.60 ± 1.42 |
| 7 | Heal All | -6.46 ± 1.85 | -5.17 ± 1.30 | -6.48 ± 1.75 |
| 8 | Retaliate | +5.69 ± 3.29 | +4.68 ± 2.37 | +1.02 ± 2.78 |
| 9 | Nimble | -3.04 ± 2.03 | +0.81 ± 1.68 | -3.05 ± 1.99 |
| 10 | Twinstrike | -0.27 ± 1.43 | -0.43 ± 1.08 | -0.90 ± 1.53 |
| J | Taunt | +2.48 ± 3.90 | +0.28 ± 2.89 | +3.23 ± 2.76 |
| Q | Move | +1.94 ± 1.50 | +3.39 ± 1.08 | +5.12 ± 1.53 |
| K | Empower | -1.39 ± 1.41 | -1.28 ± 1.15 | -0.60 ± 1.41 |

***Held at the unlock.** The same fit on the hand held when the piles emptied. Descriptive rather than randomised: you chose what to still be holding, so a card that gets kept in positions that are already won looks good for that reason.*

*The 2 figures are in [`split-4096.html`](split-4096.html#what-a-card-is-worth).*
