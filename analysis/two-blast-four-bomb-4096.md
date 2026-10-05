# Duel 52 — self-play analysis: `split`

Generated 2026-10-05 22:07 UTC · corpus schema 1 · figures in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html)

- **variant** — split
- **ruleset** — two-blast-four-bomb/e108e420b08c8675
- **trained on other rules** — ⚠️ 32c-24h-best@4096 (trained on `unstamped`) — a control, not a same-rules result
- **the 2's power** — bottom
- **lanes** — 3, 2 to win
- **hand size** — 5
- **stalemate** — 20 quiet turns
- **deal seeds** — 1–3072
- **models** — traps-32c-24h-gen063@4096, 32c-24h-best@4096
- **games per model** — 6,144, 6,144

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
| traps-32c-24h-gen063@4096 | netmcts:models/duel52-traps-32c-24h-gen063.d52nn@4096 | two-blast-four-bomb/e108e420b08c8675 | 6,144 | 3,072 | 6 | 255,168 | 0.057 | 29.94 h |
| 32c-24h-best@4096 | netmcts:models/duel52-32c-24h-best.d52nn@4096 | ⚠️ unstamped | 6,144 | 3,072 | 6 | 252,882 | 0.051 | 33.26 h |

## First vs second player

The score of whoever moved first, pooled over both halves of every colour-paired deal. 0.500 is no advantage. The interval is clustered on the deal, which is the unit that was randomised — both games of a pair hold the same cards.

| model | first-player score | P0 wins | P1 wins | draws | draw rate | separated from 0.500 |
|---|---:|---:|---:|---:|---:|---:|
| traps-32c-24h-gen063@4096 | 0.4836 ± 0.0134 | 2,948 | 3,150 | 46 | 0.75% | yes |
| 32c-24h-best@4096 | 0.4902 ± 0.0136 | 2,996 | 3,116 | 32 | 0.52% | no |

*The figure is in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#first-vs-second-player).*

## Game shape

Turns here are the game's, not one player's: a game of 42 turns is 21 each. The unlock is the turn the last draw pile emptied and base cards became attackable (`game_rules.md` §3) — until then a lane cannot be won, so it divides the game in two.

| model | mean turns | median | p10 – p90 | draw rate | stalemate / mutual / cap | reached unlock | mean unlock turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| traps-32c-24h-gen063@4096 | 45.9 | 46 | 41 – 50 | 0.75% | 0 / 46 / 0 | 100.0% | 13.0 |
| 32c-24h-best@4096 | 47.1 | 48 | 42 – 51 | 0.52% | 0 / 32 / 0 | 100.0% | 13.0 |

## Average card play turn

The owner's own turn on which a card is played from hand, face-down. Base cards are excluded — they were never played. A low number is a card that goes down early, which is not the same as a card that goes face-up early.

| model | mean play turn | cards |
|---|---:|---:|
| traps-32c-24h-gen063@4096 | 10.049 ± 0.025 | 218,304 |
| 32c-24h-best@4096 | 10.339 ± 0.026 | 216,018 |

| rank | power | traps-32c-24h-gen063@4096 | n | 32c-24h-best@4096 | n |
|---|---|---:|---:|---:|---:|
| A | Action | 8.07 ± 0.12 | 16,866 | 7.12 ± 0.10 | 16,951 |
| 2 | Blast | 10.79 ± 0.13 | 16,801 | 9.39 ± 0.14 | 16,596 |
| 3 | Trap | 9.65 ± 0.12 | 16,680 | 11.39 ± 0.14 | 15,838 |
| 4 | Bomb | 9.29 ± 0.13 | 16,823 | 10.87 ± 0.14 | 16,726 |
| 5 | Flip | 9.45 ± 0.13 | 16,724 | 9.19 ± 0.14 | 16,418 |
| 6 | Freeze | 15.66 ± 0.13 | 16,469 | 17.87 ± 0.12 | 16,031 |
| 7 | Heal All | 9.22 ± 0.10 | 16,927 | 8.96 ± 0.10 | 16,817 |
| 8 | Retaliate | 6.29 ± 0.10 | 16,893 | 6.34 ± 0.10 | 16,848 |
| 9 | Nimble | 8.30 ± 0.12 | 16,848 | 8.23 ± 0.11 | 16,794 |
| 10 | Twinstrike | 10.42 ± 0.12 | 16,914 | 11.71 ± 0.13 | 16,614 |
| J | Taunt | 6.64 ± 0.10 | 16,929 | 6.43 ± 0.09 | 16,940 |
| Q | Move | 12.98 ± 0.12 | 16,829 | 14.55 ± 0.10 | 16,780 |
| K | Empower | 14.11 ± 0.12 | 16,601 | 12.85 ± 0.13 | 16,665 |

*The figure is in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#average-card-play-turn).*

## Average card flip turn

The turn a card goes face-up. The main table counts **only flips its owner chose** — a card turned up by a 5's cascade or by springing a 3's Trap went face-up without anyone deciding to, and averaging those in answers a different question. Base cards are tabled separately: they cannot be flipped before the unlock, so their timing is a fact about the unlock rather than about the card.

| model | mean flip turn (chosen) | flips | any cause |
|---|---:|---:|---:|
| traps-32c-24h-gen063@4096 | 10.82 ± 0.03 | 178,857 | 10.65 ± 0.02 |
| 32c-24h-best@4096 | 10.96 ± 0.03 | 184,999 | 10.73 ± 0.03 |

| rank | power | traps-32c-24h-gen063@4096 | n | 32c-24h-best@4096 | n |
|---|---|---:|---:|---:|---:|
| A | Action | 8.08 ± 0.12 | 16,440 | 7.33 ± 0.10 | 16,109 |
| 2 | Blast | 15.10 ± 0.19 | 7,096 | 10.47 ± 0.16 | 12,352 |
| 3 | Trap | 13.04 ± 0.18 | 8,451 | 16.52 ± 0.18 | 7,230 |
| 4 | Bomb | 12.82 ± 0.18 | 8,249 | 12.49 ± 0.16 | 12,034 |
| 5 | Flip | 10.05 ± 0.13 | 15,204 | 9.63 ± 0.14 | 15,135 |
| 6 | Freeze | 16.03 ± 0.13 | 14,983 | 18.81 ± 0.11 | 13,747 |
| 7 | Heal All | 9.71 ± 0.11 | 15,446 | 9.26 ± 0.11 | 15,581 |
| 8 | Retaliate | 6.38 ± 0.10 | 16,715 | 6.45 ± 0.10 | 16,532 |
| 9 | Nimble | 8.61 ± 0.12 | 15,109 | 8.65 ± 0.12 | 15,093 |
| 10 | Twinstrike | 10.96 ± 0.13 | 15,507 | 12.00 ± 0.13 | 15,723 |
| J | Taunt | 7.06 ± 0.11 | 14,938 | 6.88 ± 0.10 | 14,698 |
| Q | Move | 13.05 ± 0.12 | 15,806 | 14.73 ± 0.11 | 15,949 |
| K | Empower | 14.60 ± 0.12 | 14,913 | 13.47 ± 0.13 | 14,816 |

*Flips the owner chose, played cards only.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | 8.08 ± 0.12 | 7.31 ± 0.10 |
| 2 | Blast | 14.61 ± 0.17 | 9.72 ± 0.14 |
| 3 | Trap | 11.50 ± 0.12 | 13.89 ± 0.14 |
| 4 | Bomb | 12.33 ± 0.16 | 11.77 ± 0.15 |
| 5 | Flip | 9.99 ± 0.14 | 9.59 ± 0.14 |
| 6 | Freeze | 15.93 ± 0.13 | 18.43 ± 0.12 |
| 7 | Heal All | 9.54 ± 0.10 | 9.12 ± 0.10 |
| 8 | Retaliate | 6.38 ± 0.10 | 6.47 ± 0.10 |
| 9 | Nimble | 8.49 ± 0.12 | 8.53 ± 0.12 |
| 10 | Twinstrike | 10.80 ± 0.13 | 11.88 ± 0.13 |
| J | Taunt | 6.74 ± 0.10 | 6.53 ± 0.09 |
| Q | Move | 13.06 ± 0.12 | 14.71 ± 0.10 |
| K | Empower | 14.52 ± 0.12 | 13.24 ± 0.13 |

*Any cause — chosen, cascaded, or sprung.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | 15.62 ± 0.10 | 15.57 ± 0.10 |
| 2 | Blast | 15.80 ± 0.11 | 15.66 ± 0.10 |
| 3 | Trap | 15.79 ± 0.09 | 15.78 ± 0.10 |
| 4 | Bomb | 15.97 ± 0.11 | 15.72 ± 0.10 |
| 5 | Flip | 15.71 ± 0.10 | 15.79 ± 0.10 |
| 6 | Freeze | 15.85 ± 0.10 | 15.81 ± 0.10 |
| 7 | Heal All | 15.57 ± 0.09 | 15.46 ± 0.09 |
| 8 | Retaliate | 15.80 ± 0.11 | 15.68 ± 0.10 |
| 9 | Nimble | 15.81 ± 0.10 | 15.79 ± 0.10 |
| 10 | Twinstrike | 15.74 ± 0.10 | 15.66 ± 0.10 |
| J | Taunt | 15.64 ± 0.10 | 15.51 ± 0.10 |
| Q | Move | 15.69 ± 0.10 | 15.78 ± 0.11 |
| K | Empower | 15.66 ± 0.10 | 15.68 ± 0.11 |

*Base cards, any cause.*

*The figure is in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#average-card-flip-turn).*

## Turns spent face-down

Measured in the owner's own turns, so a card flipped on the turn it was played is **0**. Three columns because one number would be a lie by omission: a rank that is flipped fast *and* killed fast has a short tenure for two different reasons.

* **among flipped** — cards that were eventually turned face-up. The decision.
* **never flipped** — the share that were not, whether killed hidden or still hidden at the end. This is the censoring, stated rather than dropped.
* **to exit** — every played card, counting a hidden death or the end of the game as the end of its tenure. How long a card actually spends hidden.

| model | mean turns face-down (among flipped) | never flipped | mean turns to exit (all cards) |
|---|---:|---:|---:|
| traps-32c-24h-gen063@4096 | 0.65 ± 0.01 | 10.1% | 0.79 ± 0.01 |
| 32c-24h-best@4096 | 0.59 ± 0.01 | 4.8% | 0.66 ± 0.01 |

| rank | power | traps-32c-24h-gen063@4096 | n | 32c-24h-best@4096 | n |
|---|---|---:|---:|---:|---:|
| A | Action | 0.09 ± 0.01 | 16,723 | 0.20 ± 0.01 | 16,879 |
| 2 | Blast | 2.37 ± 0.07 | 8,203 | 0.69 ± 0.03 | 14,791 |
| 3 | Trap | 2.08 ± 0.05 | 16,287 | 2.73 ± 0.06 | 15,246 |
| 4 | Bomb | 2.01 ± 0.06 | 9,701 | 1.09 ± 0.04 | 14,144 |
| 5 | Flip | 0.70 ± 0.02 | 15,614 | 0.64 ± 0.02 | 15,550 |
| 6 | Freeze | 0.37 ± 0.02 | 15,441 | 0.55 ± 0.03 | 14,440 |
| 7 | Heal All | 0.41 ± 0.02 | 16,497 | 0.26 ± 0.01 | 16,569 |
| 8 | Retaliate | 0.12 ± 0.01 | 16,814 | 0.14 ± 0.01 | 16,817 |
| 9 | Nimble | 0.38 ± 0.02 | 16,271 | 0.44 ± 0.02 | 16,318 |
| 10 | Twinstrike | 0.47 ± 0.02 | 16,295 | 0.28 ± 0.02 | 16,227 |
| J | Taunt | 0.13 ± 0.01 | 16,853 | 0.11 ± 0.01 | 16,901 |
| Q | Move | 0.23 ± 0.01 | 16,282 | 0.25 ± 0.01 | 16,250 |
| K | Empower | 0.54 ± 0.03 | 15,349 | 0.55 ± 0.03 | 15,589 |

*Turns face-down before being flipped, by rank.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | 0.008 ± 0.001 | 0.004 ± 0.001 |
| 2 | Blast | 0.512 ± 0.008 | 0.109 ± 0.005 |
| 3 | Trap | 0.024 ± 0.002 | 0.037 ± 0.003 |
| 4 | Bomb | 0.423 ± 0.008 | 0.154 ± 0.006 |
| 5 | Flip | 0.066 ± 0.004 | 0.053 ± 0.004 |
| 6 | Freeze | 0.062 ± 0.004 | 0.099 ± 0.005 |
| 7 | Heal All | 0.025 ± 0.002 | 0.015 ± 0.002 |
| 8 | Retaliate | 0.005 ± 0.001 | 0.002 ± 0.001 |
| 9 | Nimble | 0.034 ± 0.003 | 0.028 ± 0.003 |
| 10 | Twinstrike | 0.037 ± 0.003 | 0.023 ± 0.002 |
| J | Taunt | 0.004 ± 0.001 | 0.002 ± 0.001 |
| Q | Move | 0.033 ± 0.003 | 0.032 ± 0.003 |
| K | Empower | 0.075 ± 0.004 | 0.065 ± 0.004 |

*Share of played cards of each rank never turned face-up.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | 0.10 ± 0.01 | 0.20 ± 0.01 |
| 2 | Blast | 2.23 ± 0.05 | 0.78 ± 0.03 |
| 3 | Trap | 2.11 ± 0.05 | 2.84 ± 0.06 |
| 4 | Bomb | 2.10 ± 0.05 | 1.22 ± 0.04 |
| 5 | Flip | 0.77 ± 0.02 | 0.68 ± 0.02 |
| 6 | Freeze | 0.44 ± 0.02 | 0.66 ± 0.03 |
| 7 | Heal All | 0.44 ± 0.02 | 0.27 ± 0.01 |
| 8 | Retaliate | 0.13 ± 0.01 | 0.14 ± 0.01 |
| 9 | Nimble | 0.43 ± 0.02 | 0.48 ± 0.02 |
| 10 | Twinstrike | 0.54 ± 0.03 | 0.32 ± 0.02 |
| J | Taunt | 0.13 ± 0.01 | 0.12 ± 0.01 |
| Q | Move | 0.27 ± 0.01 | 0.31 ± 0.02 |
| K | Empower | 0.63 ± 0.03 | 0.64 ± 0.03 |

*Turns face-down counting hidden deaths and the game's end.*

*The figure is in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#turns-spent-face-down).*

## Hand size at the unlock

`FINDINGS.md` H2: every card in hand after the piles empty is a turn the opponent cannot close a lane. The score column is the **larger-hand side's**, over the games where the two hands differed — one observation per game, not per player, so a game cannot vote twice. 0.500 would mean holding more cards is worth nothing.

| model | mean hand at unlock | median | score of the larger hand | games | tied |
|---|---:|---:|---:|---:|---:|
| traps-32c-24h-gen063@4096 | 5.80 ± 0.02 | 6 | 0.6929 ± 0.0135 | 4,620 | 24.8% |
| 32c-24h-best@4096 | 6.22 ± 0.02 | 6 | 0.6933 ± 0.0136 | 4,664 | 24.1% |

| margin | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---:|---:|
| +1 | 0.6270 ± 0.0190 | 0.6143 ± 0.0194 |
| +2 | 0.7165 ± 0.0243 | 0.7514 ± 0.0230 |
| +3 | 0.8275 ± 0.0313 | 0.8168 ± 0.0318 |
| +4 or more | 0.9058 ± 0.0365 | 0.9098 ± 0.0402 |

*Score of the side holding this many more cards at the unlock.*

*The figure is in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#hand-size-at-the-unlock).*

## Win rate with each card in the opening hand

The opening hand is the one held at the start of that player's **own** first turn — the deal plus the draw that opens a turn — so both players are measured on the same number of cards. (`GameState::new` performs P0's opening draw, so 'the hand at setup' would give P0 six cards and P1 five.)

**Read the exclusive table.** It is the score of the games where you held the card and your opponent did not. The inclusive one pools in the games where both held it, and those contribute a win and a loss in symmetric pairs — they pull every rank toward 0.500 without saying anything about the card.

| rank | power | traps-32c-24h-gen063@4096 | n | 32c-24h-best@4096 | n |
|---|---|---:|---:|---:|---:|
| A | Action | 0.5153 ± 0.0193 | 3,016 | 0.5308 ± 0.0194 | 3,016 |
| 2 | Blast | 0.4959 ± 0.0195 | 2,954 | 0.4714 ± 0.0194 | 2,954 |
| 3 | Trap | 0.4970 ± 0.0194 | 2,984 | 0.4992 ± 0.0196 | 2,984 |
| 4 | Bomb | 0.4770 ± 0.0192 | 2,960 | 0.4796 ± 0.0198 | 2,960 |
| 5 | Flip | 0.4703 ± 0.0191 | 3,044 | 0.4747 ± 0.0196 | 3,044 |
| 6 | Freeze | 0.4877 ± 0.0193 | 2,930 | 0.4683 ± 0.0199 | 2,930 |
| 7 | Heal All | 0.5352 ± 0.0191 | 3,042 | 0.5440 ± 0.0191 | 3,042 |
| 8 | Retaliate | 0.5118 ± 0.0192 | 2,958 | 0.5243 ± 0.0196 | 2,958 |
| 9 | Nimble | 0.5332 ± 0.0190 | 3,010 | 0.5417 ± 0.0191 | 3,010 |
| 10 | Twinstrike | 0.4793 ± 0.0194 | 2,902 | 0.4938 ± 0.0200 | 2,902 |
| J | Taunt | 0.5285 ± 0.0193 | 2,982 | 0.5220 ± 0.0195 | 2,982 |
| Q | Move | 0.4899 ± 0.0188 | 3,034 | 0.4802 ± 0.0194 | 3,034 |
| K | Empower | 0.4956 ± 0.0192 | 2,954 | 0.4868 ± 0.0196 | 2,954 |

*Score when you hold this rank and the opponent does not.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | 0.5090 ± 0.0114 | 0.5182 ± 0.0115 |
| 2 | Blast | 0.4976 ± 0.0114 | 0.4833 ± 0.0113 |
| 3 | Trap | 0.4983 ± 0.0111 | 0.4995 ± 0.0112 |
| 4 | Bomb | 0.4867 ± 0.0111 | 0.4882 ± 0.0115 |
| 5 | Flip | 0.4823 ± 0.0114 | 0.4850 ± 0.0117 |
| 6 | Freeze | 0.4930 ± 0.0110 | 0.4818 ± 0.0114 |
| 7 | Heal All | 0.5207 ± 0.0113 | 0.5260 ± 0.0113 |
| 8 | Retaliate | 0.5069 ± 0.0111 | 0.5141 ± 0.0113 |
| 9 | Nimble | 0.5201 ± 0.0116 | 0.5253 ± 0.0116 |
| 10 | Twinstrike | 0.4882 ± 0.0110 | 0.4965 ± 0.0114 |
| J | Taunt | 0.5166 ± 0.0113 | 0.5128 ± 0.0114 |
| Q | Move | 0.4940 ± 0.0113 | 0.4881 ± 0.0117 |
| K | Empower | 0.4974 ± 0.0112 | 0.4923 ± 0.0115 |

*Inclusive: score whenever you hold at least one, whatever the opponent holds. Kept for contrast.*

*The figure is in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#win-rate-with-each-card-in-the-opening-hand).*

## Win rate with each card in hand at the unlock

The same two estimators, on the hand held when the last pile emptied. Restricted to games that reached the unlock.

The second table is the one to trust. Holding a particular rank at the unlock is partly just holding *more cards*, and the section above shows that is worth something on its own; **adjusted** subtracts the mean score at the same hand size, leaving what is associated with the card rather than with the size of the hand it sits in. It is a difference from 0, not a win rate: `+0.02` is two points of win probability above an average hand of that size.

| rank | power | traps-32c-24h-gen063@4096 | n | 32c-24h-best@4096 | n |
|---|---|---:|---:|---:|---:|
| A | Action | 0.5332 ± 0.0222 | 2,078 | 0.5128 ± 0.0264 | 1,527 |
| 2 | Blast | 0.5572 ± 0.0189 | 2,939 | 0.5690 ± 0.0191 | 2,884 |
| 3 | Trap | 0.5470 ± 0.0191 | 2,860 | 0.5498 ± 0.0182 | 3,202 |
| 4 | Bomb | 0.5458 ± 0.0200 | 2,586 | 0.5918 ± 0.0183 | 3,099 |
| 5 | Flip | 0.6013 ± 0.0181 | 3,017 | 0.6120 ± 0.0186 | 3,009 |
| 6 | Freeze | 0.6594 ± 0.0189 | 2,641 | 0.6287 ± 0.0228 | 1,923 |
| 7 | Heal All | 0.4473 ± 0.0189 | 2,836 | 0.4397 ± 0.0198 | 2,637 |
| 8 | Retaliate | 0.5561 ± 0.0270 | 1,409 | 0.5663 ± 0.0277 | 1,357 |
| 9 | Nimble | 0.5087 ± 0.0206 | 2,421 | 0.5294 ± 0.0208 | 2,445 |
| 10 | Twinstrike | 0.5237 ± 0.0187 | 2,948 | 0.5320 ± 0.0186 | 3,110 |
| J | Taunt | 0.5248 ± 0.0259 | 1,491 | 0.5260 ± 0.0303 | 1,152 |
| Q | Move | 0.5486 ± 0.0203 | 2,488 | 0.5210 ± 0.0217 | 2,194 |
| K | Empower | 0.4878 ± 0.0196 | 2,746 | 0.4979 ± 0.0186 | 3,048 |

*Score when you hold this rank at the unlock and the opponent does not.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | +0.0141 ± 0.0211 | -0.0199 ± 0.0251 |
| 2 | Blast | +0.0063 ± 0.0183 | +0.0269 ± 0.0179 |
| 3 | Trap | +0.0061 ± 0.0184 | +0.0002 ± 0.0174 |
| 4 | Bomb | -0.0028 ± 0.0190 | +0.0478 ± 0.0175 |
| 5 | Flip | +0.0494 ± 0.0174 | +0.0530 ± 0.0181 |
| 6 | Freeze | +0.1320 ± 0.0182 | +0.1087 ± 0.0222 |
| 7 | Heal All | -0.0507 ± 0.0183 | -0.0627 ± 0.0186 |
| 8 | Retaliate | +0.0154 ± 0.0258 | +0.0295 ± 0.0267 |
| 9 | Nimble | -0.0160 ± 0.0198 | +0.0021 ± 0.0200 |
| 10 | Twinstrike | -0.0006 ± 0.0179 | +0.0129 ± 0.0177 |
| J | Taunt | +0.0194 ± 0.0250 | +0.0117 ± 0.0289 |
| Q | Move | +0.0519 ± 0.0195 | +0.0391 ± 0.0204 |
| K | Empower | -0.0163 ± 0.0188 | -0.0097 ± 0.0179 |

*The same, minus the mean score at that hand size.*

*The figure is in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#win-rate-with-each-card-in-hand-at-the-unlock).*

## Pairs

A pair is two face-up same-rank cards on one side of one lane, declared with an action (§5). Rates are **per player-game**, so 'pairs per game' is what one player declares in one game; the game as a whole sees twice that.

| model | pairs declared per player-game | per game (both sides) | player-games with a pair | cards that were ever paired |
|---|---:|---:|---:|---:|
| traps-32c-24h-gen063@4096 | 0.132 ± 0.007 | 0.26 | 12.3% | 1.3% |
| 32c-24h-best@4096 | 0.146 ± 0.007 | 0.29 | 13.6% | 1.4% |

| rank | power | traps-32c-24h-gen063@4096 | n | 32c-24h-best@4096 | n |
|---|---|---:|---:|---:|---:|
| A | Action | 0.005 ± 0.001 | 19,726 | 0.009 ± 0.002 | 19,811 |
| 2 | Blast | 0.006 ± 0.002 | 19,565 | 0.011 ± 0.002 | 19,360 |
| 3 | Trap | 0.017 ± 0.003 | 19,532 | 0.018 ± 0.003 | 18,690 |
| 4 | Bomb | 0.007 ± 0.002 | 19,719 | 0.009 ± 0.002 | 19,622 |
| 5 | Flip | 0.014 ± 0.002 | 19,642 | 0.015 ± 0.003 | 19,336 |
| 6 | Freeze | 0.026 ± 0.003 | 19,335 | 0.032 ± 0.004 | 18,897 |
| 7 | Heal All | 0.012 ± 0.002 | 19,761 | 0.012 ± 0.002 | 19,651 |
| 8 | Retaliate | 0.016 ± 0.003 | 19,757 | 0.036 ± 0.004 | 19,712 |
| 9 | Nimble | 0.003 ± 0.001 | 19,676 | 0.002 ± 0.001 | 19,622 |
| 10 | Twinstrike | 0.005 ± 0.001 | 19,732 | 0.004 ± 0.001 | 19,432 |
| J | Taunt | 0.004 ± 0.001 | 19,849 | 0.003 ± 0.001 | 19,860 |
| Q | Move | 0.027 ± 0.003 | 19,603 | 0.017 ± 0.003 | 19,554 |
| K | Empower | 0.024 ± 0.003 | 19,271 | 0.019 ± 0.003 | 19,335 |

*Share of the cards of each rank that entered play and were ever a member of a declared pair. The rate that is comparable across ranks.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | 0.004 ± 0.001 | 0.007 ± 0.002 |
| 2 | Blast | 0.005 ± 0.001 | 0.008 ± 0.002 |
| 3 | Trap | 0.013 ± 0.002 | 0.014 ± 0.002 |
| 4 | Bomb | 0.005 ± 0.001 | 0.008 ± 0.002 |
| 5 | Flip | 0.011 ± 0.002 | 0.012 ± 0.002 |
| 6 | Freeze | 0.020 ± 0.002 | 0.024 ± 0.003 |
| 7 | Heal All | 0.010 ± 0.002 | 0.010 ± 0.002 |
| 8 | Retaliate | 0.013 ± 0.002 | 0.029 ± 0.003 |
| 9 | Nimble | 0.003 ± 0.001 | 0.002 ± 0.001 |
| 10 | Twinstrike | 0.004 ± 0.001 | 0.003 ± 0.001 |
| J | Taunt | 0.003 ± 0.001 | 0.003 ± 0.001 |
| Q | Move | 0.021 ± 0.003 | 0.013 ± 0.002 |
| K | Empower | 0.019 ± 0.002 | 0.015 ± 0.002 |

*Pairs of each rank declared per player-game. Depends on how often the rank is drawn as well as on how pairable it is.*

*The figure is in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#pairs).*

## How cards die: face-up or face-down

Every card that entered play and was killed, split by which side it was showing when it died. A face-down card is a blank 2-HP card whatever its rank (§5), so dying face-down means its power never did anything — the flip that would have paid for it never happened.

One group of ranks never strictly dies face-down: a face-down card with a death trigger springs face-up instead of dying (§6) and stays on the board. In these corpora that is **3**. Here the spring **counts as that card's death, face-down**, and anything that happens to it afterwards is not counted again — the trap firing is the same event as a Blast or a Bomb going off on a real death, so this keeps those ranks comparable.

| model | deaths per game | share of cards that die | died face-up | died face-down |
|---|---:|---:|---:|---:|
| traps-32c-24h-gen063@4096 | 33.07 | 79.6% | 0.8480 ± 0.0018 | 0.1520 |
| 32c-24h-best@4096 | 33.23 | 80.7% | 0.9118 ± 0.0015 | 0.0882 |

| rank | power | traps-32c-24h-gen063@4096 | n | 32c-24h-best@4096 | n |
|---|---|---:|---:|---:|---:|
| A | Action | 0.971 ± 0.003 | 17,227 | 0.976 ± 0.002 | 17,699 |
| 2 | Blast | 0.458 ± 0.008 | 15,667 | 0.876 ± 0.006 | 15,541 |
| 3 | Trap | 0.559 ± 0.009 | 15,550 | 0.562 ± 0.009 | 14,894 |
| 4 | Bomb | 0.548 ± 0.009 | 15,864 | 0.836 ± 0.006 | 15,300 |
| 5 | Flip | 0.910 ± 0.005 | 14,804 | 0.930 ± 0.004 | 14,906 |
| 6 | Freeze | 0.923 ± 0.005 | 13,542 | 0.912 ± 0.005 | 13,086 |
| 7 | Heal All | 0.952 ± 0.004 | 15,732 | 0.969 ± 0.003 | 16,090 |
| 8 | Retaliate | 0.973 ± 0.003 | 16,120 | 0.978 ± 0.002 | 15,604 |
| 9 | Nimble | 0.948 ± 0.003 | 17,030 | 0.956 ± 0.003 | 17,394 |
| 10 | Twinstrike | 0.948 ± 0.004 | 17,351 | 0.966 ± 0.003 | 17,266 |
| J | Taunt | 0.972 ± 0.003 | 17,489 | 0.978 ± 0.002 | 17,945 |
| Q | Move | 0.947 ± 0.004 | 13,698 | 0.958 ± 0.004 | 14,355 |
| K | Empower | 0.903 ± 0.005 | 13,086 | 0.914 ± 0.005 | 14,107 |

*Of the cards of this rank that died, the share that were face-up at the time.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | 0.873 ± 0.005 | 0.893 ± 0.005 |
| 2 | Blast | 0.801 ± 0.006 | 0.803 ± 0.006 |
| 3 | Trap | 0.796 ± 0.006 | 0.797 ± 0.006 |
| 4 | Bomb | 0.805 ± 0.006 | 0.780 ± 0.006 |
| 5 | Flip | 0.754 ± 0.006 | 0.771 ± 0.006 |
| 6 | Freeze | 0.700 ± 0.006 | 0.692 ± 0.007 |
| 7 | Heal All | 0.796 ± 0.006 | 0.819 ± 0.006 |
| 8 | Retaliate | 0.816 ± 0.006 | 0.792 ± 0.006 |
| 9 | Nimble | 0.866 ± 0.005 | 0.886 ± 0.005 |
| 10 | Twinstrike | 0.879 ± 0.005 | 0.889 ± 0.005 |
| J | Taunt | 0.881 ± 0.005 | 0.904 ± 0.004 |
| Q | Move | 0.699 ± 0.007 | 0.734 ± 0.006 |
| K | Empower | 0.679 ± 0.007 | 0.730 ± 0.006 |

*Share of the cards of each rank that entered play and were killed at all.*

*The figure is in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#how-cards-die-face-up-or-face-down).*

## What becomes of a face-down card

Every card is played face-down, so this is the whole population: of the cards you put on the board, how many ever come up, how many are killed before they do, and how many are still hidden when the game ends. The five outcomes partition the cards played from hand — base cards are excluded, since nobody chose to play them.

| model | flipped by choice | flipped by a cascade | sprang its trap | killed face-down | face-down at the end | ever face-up |
|---|---:|---:|---:|---:|---:|---:|
| traps-32c-24h-gen063@4096 | 0.819 | 0.051 | 0.029 | 0.088 | 0.013 | 0.899 |
| 32c-24h-best@4096 | 0.856 | 0.067 | 0.029 | 0.033 | 0.015 | 0.952 |

| rank | power | traps-32c-24h-gen063@4096 | n | 32c-24h-best@4096 | n |
|---|---|---:|---:|---:|---:|
| A | Action | 0.992 ± 0.001 | 16,866 | 0.996 ± 0.001 | 16,951 |
| 2 | Blast | 0.488 ± 0.008 | 16,801 | 0.891 ± 0.005 | 16,596 |
| 3 | Trap | 0.976 ± 0.002 | 16,680 | 0.963 ± 0.003 | 15,838 |
| 4 | Bomb | 0.577 ± 0.008 | 16,823 | 0.846 ± 0.006 | 16,726 |
| 5 | Flip | 0.934 ± 0.004 | 16,724 | 0.947 ± 0.004 | 16,418 |
| 6 | Freeze | 0.938 ± 0.004 | 16,469 | 0.901 ± 0.005 | 16,031 |
| 7 | Heal All | 0.975 ± 0.002 | 16,927 | 0.985 ± 0.002 | 16,817 |
| 8 | Retaliate | 0.995 ± 0.001 | 16,893 | 0.998 ± 0.001 | 16,848 |
| 9 | Nimble | 0.966 ± 0.003 | 16,848 | 0.972 ± 0.003 | 16,794 |
| 10 | Twinstrike | 0.963 ± 0.003 | 16,914 | 0.977 ± 0.002 | 16,614 |
| J | Taunt | 0.996 ± 0.001 | 16,929 | 0.998 ± 0.001 | 16,940 |
| Q | Move | 0.967 ± 0.003 | 16,829 | 0.968 ± 0.003 | 16,780 |
| K | Empower | 0.925 ± 0.004 | 16,601 | 0.935 ± 0.004 | 16,665 |

*Share of each rank played from hand that was ever face-up, by any cause.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | 0.006 ± 0.001 | 0.004 ± 0.001 |
| 2 | Blast | 0.480 ± 0.008 | 0.094 ± 0.005 |
| 3 | Trap | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 4 | Bomb | 0.402 ± 0.008 | 0.127 ± 0.005 |
| 5 | Flip | 0.054 ± 0.004 | 0.039 ± 0.003 |
| 6 | Freeze | 0.038 ± 0.003 | 0.046 ± 0.003 |
| 7 | Heal All | 0.022 ± 0.002 | 0.011 ± 0.002 |
| 8 | Retaliate | 0.004 ± 0.001 | 0.001 ± 0.001 |
| 9 | Nimble | 0.029 ± 0.003 | 0.023 ± 0.002 |
| 10 | Twinstrike | 0.029 ± 0.003 | 0.013 ± 0.002 |
| J | Taunt | 0.004 ± 0.001 | 0.002 ± 0.001 |
| Q | Move | 0.021 ± 0.002 | 0.015 ± 0.002 |
| K | Empower | 0.053 ± 0.004 | 0.049 ± 0.003 |

*Share killed while still face-down — the power never fired.*

*The 2 figures are in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#what-becomes-of-a-face-down-card).*

## What a card is worth

Two answers to the same question, by different routes, and they are worth reading against each other.

**Counterfactual** holds a real position fixed and swaps the card in hand, asking the value head what changed. It is exact about the position and only as good as that head. It is the one measurement in this document that cannot come from played games.

**Corpus-derived** fits the result on how many more of each rank you held than your opponent, so each rank is measured with the rest of the hand held fixed. It needs no network, so it works for any agent — including `random`. Both tables are **relative to an average card**, which is the counterfactual's convention, so the two are on the same scale.

The *dealt* table is the one with an identification argument behind it: the opening hand is dealt at random, so how many of a rank you were dealt is randomly assigned and its coefficient is a causal effect rather than a correlation. The *unlock* table is what you were still holding, which you chose, and it is descriptive.

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | +2.20 ± 0.03 | +1.22 ± 0.04 |
| 2 | Blast | -1.08 ± 0.03 | -2.59 ± 0.02 |
| 3 | Trap | -1.17 ± 0.03 | +0.14 ± 0.03 |
| 4 | Bomb | -0.96 ± 0.02 | -1.86 ± 0.03 |
| 5 | Flip | -1.77 ± 0.03 | -1.32 ± 0.03 |
| 6 | Freeze | -1.03 ± 0.03 | -2.26 ± 0.04 |
| 7 | Heal All | +2.11 ± 0.05 | +3.05 ± 0.05 |
| 8 | Retaliate | +2.56 ± 0.05 | +3.17 ± 0.05 |
| 9 | Nimble | -0.69 ± 0.03 | -0.01 ± 0.04 |
| 10 | Twinstrike | -1.13 ± 0.02 | +0.12 ± 0.03 |
| J | Taunt | +2.75 ± 0.05 | +1.95 ± 0.05 |
| Q | Move | +0.77 ± 0.04 | +0.80 ± 0.06 |
| K | Empower | -2.57 ± 0.03 | -2.42 ± 0.04 |

*`duel52 card-value`: holding the position fixed, what is this card worth in hand rather than an average card, in win-probability points? Each column is that checkpoint's own value head.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | +1.39 ± 1.52 | +1.92 ± 1.53 |
| 2 | Blast | -0.30 ± 1.49 | -2.45 ± 1.53 |
| 3 | Trap | -0.60 ± 1.52 | -0.26 ± 1.54 |
| 4 | Bomb | -1.73 ± 1.53 | -1.79 ± 1.56 |
| 5 | Flip | -2.78 ± 1.50 | -2.11 ± 1.51 |
| 6 | Freeze | -1.18 ± 1.53 | -2.88 ± 1.57 |
| 7 | Heal All | +2.59 ± 1.51 | +3.03 ± 1.52 |
| 8 | Retaliate | +1.09 ± 1.51 | +2.88 ± 1.53 |
| 9 | Nimble | +2.51 ± 1.52 | +3.11 ± 1.53 |
| 10 | Twinstrike | -1.62 ± 1.53 | -0.66 ± 1.56 |
| J | Taunt | +2.29 ± 1.53 | +2.20 ± 1.53 |
| Q | Move | -0.66 ± 1.47 | -1.54 ± 1.55 |
| K | Empower | -1.00 ± 1.49 | -1.45 ± 1.52 |

***Dealt.** A logistic fit of the result on how many more of each rank you were dealt than your opponent, relative to an average card, in win-probability points. The opening hand is dealt at random, so this is a randomised comparison rather than a correlation — it is the closest thing here to an experiment.*

| rank | power | traps-32c-24h-gen063@4096 | 32c-24h-best@4096 |
|---|---|---:|---:|
| A | Action | +2.05 ± 1.98 | -0.32 ± 2.42 |
| 2 | Blast | -3.07 ± 1.62 | +0.51 ± 1.67 |
| 3 | Trap | -1.94 ± 1.67 | -3.57 ± 1.53 |
| 4 | Bomb | -2.66 ± 1.82 | +1.99 ± 1.57 |
| 5 | Flip | +2.18 ± 1.64 | +2.47 ± 1.73 |
| 6 | Freeze | +7.60 ± 1.31 | +5.99 ± 1.35 |
| 7 | Heal All | -4.25 ± 1.70 | -6.53 ± 1.79 |
| 8 | Retaliate | +1.21 ± 2.49 | +0.68 ± 2.64 |
| 9 | Nimble | -2.84 ± 1.83 | -1.98 ± 1.89 |
| 10 | Twinstrike | -1.42 ± 1.54 | +0.84 ± 1.49 |
| J | Taunt | +0.72 ± 2.44 | -0.99 ± 2.91 |
| Q | Move | +3.99 ± 1.46 | +2.50 ± 1.43 |
| K | Empower | -1.57 ± 1.33 | -1.60 ± 1.42 |

***Held at the unlock.** The same fit on the hand held when the piles emptied. Descriptive rather than randomised: you chose what to still be holding, so a card that gets kept in positions that are already won looks good for that reason.*

*The 2 figures are in [`two-blast-four-bomb-4096.html`](two-blast-four-bomb-4096.html#what-a-card-is-worth).*
