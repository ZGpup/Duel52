# Duel 52 — self-play analysis: `split`

Generated 2026-12-14 15:59 UTC · corpus schema 1 · figures in [`rebel-sweep.html`](rebel-sweep.html)

## About this comparison: ReBeL beside AlphaZero

This document compares five agents, each playing **itself** under the canonical split-deck rules. The first column is **AlphaZero** — the project's strongest agent, `32c-24h-best`, searching 256 simulations a move. The other four are **ReBeL**: the final checkpoint of each of three 2-hour training runs on the laptop (2026-12-12), which differ in one search setting each, and `rebel-d1k16-10h`, which is `rebel-baseline` trained for 8 more hours (2026-12-13). The match results and the argument are in `FINDINGS.md` F9.1 and F9.2; this page is the self-play statistics.

⚠️ **The ReBeL agents are weaker than AlphaZero** — the best of them, `rebel-d1k16-10h`, scores **0.431 ± 0.049** against `32c-24h-best@256` over 400 seat-paired games; `rebel-baseline` 0.290, `rebel-k32` 0.033, `rebel-depth2` 0.000. So a difference between a ReBeL column and the AlphaZero column is, first, a difference between a weaker and a stronger player. `rebel-d1k16-10h` is close enough to be the column to read for style, and `analysis/rebel-vs-alphazero-grid-d1k16-10h.md` checks its traits in head-to-head games.

### How ReBeL differs from AlphaZero

Duel 52 has hidden information: hands, face-down cards, base cards, the draw-pile order, and the 10 cards removed unseen at setup. The two agents handle it in fundamentally different ways.

| | AlphaZero (`32c-24h-best@256`) | ReBeL |
|---|---|---|
| **What a search looks at** | One sampled world at a time. Each of 256 simulations deals the hidden cards at random (consistent with what the player knows) and searches *as if those were the real cards* (Monte Carlo tree search over determinized worlds). | Many worlds at once. It samples K hidden hands for each player, pairs them into K² worlds, and solves all of them together as one game whose players do not know which world they are in. |
| **How hidden information enters** | It doesn't, inside a simulation: every simulation is a perfect-information game. Averaging over simulations approximates the hidden cards, but the search can never *plan* to conceal or to bluff, because in each simulation both sides "know" everything. | Directly. A player must choose the **same** move in every world it cannot tell apart (an *information set*), so the solver has to weigh what its move reveals and what the opponent might be holding. |
| **The solver** | PUCT tree search guided by a policy prior; plays the most-visited move. | Counterfactual regret minimisation (CFR), the algorithm behind poker AIs: 64 iterations of regret matching over the subgame, converging toward an equilibrium of it. |
| **What it plays** | Essentially one move per position. | A *probability distribution* over moves (a mixed strategy), sampled — so it can randomise deliberately, which an optimal player in a hidden-information game sometimes must. |
| **What it converges to** | A strong policy against itself; no guarantee against an opponent who adapts. | In the limit, a **Nash equilibrium** — a strategy that cannot be exploited. "Exploitability" is how far from that it is. |
| **The network** | Policy head (move probabilities) + value head (win probability of a position). | Value only — the value of a position **given both players' beliefs** (a *public belief state*). A summary of each player's belief distribution is fed into the value head. |
| **Where the network is used** | At every node of the search tree. | Only at the subgame's edge: positions `max_depth` decisions ahead are scored by the network instead of being searched further. |
| **Training** | 24 h on 32 rented cores, from scratch. | 2 h on the laptop (10 h for `rebel-d1k16-10h`), starting from AlphaZero's network (trunk and value head copied, belief inputs starting at zero — so at the start it *is* AlphaZero's value function). Targets are the values the subgame solver computed at its root. |

### What was varied, and what each setting means

Each 2-hour run changed one thing from `baseline`; everything else was held fixed.

| run | search depth (`max_depth`) | particles (K) | worlds per search (K²) | seconds per search | examples trained on | final score vs AlphaZero |
|---|---:|---:|---:|---:|---:|---:|
| `rebel-baseline` | 1 | 16 | 256 | 0.07 | ~670,000 | **0.290 ± 0.081** |
| `rebel-d1k16-10h` (10 h) | 1 | 16 | 256 | 0.07 | ~3,650,000 | **0.431 ± 0.049** |
| `rebel-k32` | 1 | **32** | 1,024 | 0.22 | ~185,000 | 0.033 ± 0.045 |
| `rebel-depth2` | **2** | 16 | 256 | 1.85 | ~22,000 | 0.000 |

- **Search depth (`max_depth`)** — how many decisions ahead each search solves before handing positions to the value network. At **depth 1** the search solves only the move being made; every position after it is scored by the network. At **depth 2** it also solves the *next* decision (whoever makes it) jointly with this one, so it can reason about the reply — but the tree is about 20× larger and each search ~25× slower.
- **Particles (K)** — how many possible versions of the hidden cards each search considers *per player*. For the player to move: its real cards plus K − 1 alternatives consistent with what the *opponent* can see (what the opponent might believe it holds). For the opponent: K versions consistent with what the mover cannot rule out — its hand, its base cards and which cards were removed at setup. Every pairing is a world, so cost grows with K². More particles give a finer picture of what is hidden; they do not search further ahead.
- **Held fixed** — 64 linear-CFR iterations per search; a fresh sample at every search (beliefs start uniform each time and only move inside a search); 25% of self-play solves let one random seat play uniformly (exploration); value network = lane-equivariant trunk, width 128, 6 blocks, warm-started from `32c-24h-best`; 6 self-play processes and 2 hours of training (8 processes and 8 more hours for `rebel-d1k16-10h`).

**What the sweep found**: within two laptop hours the cheapest search won, because the value network was starved of data — at equal amounts of training data the three runs score about the same. Neither more particles nor more depth paid for the training data it cost. That is a statement about this budget, not a verdict on depth or K (`FINDINGS.md` F9.1).

### Reading the columns

- **Sample sizes differ**: AlphaZero 600 games, `rebel-baseline` and `rebel-d1k16-10h` 200 each, `rebel-k32` 120, `rebel-depth2` 40 — the ReBeL searches are slow — so the ReBeL intervals, `rebel-depth2`'s above all, are wide.
- The ReBeL games were played in Python, recorded move by move, and every statistic here was taken from those records by the **same engine code** that measures AlphaZero's games, so the columns are measured identically.
- **"What a card is worth"** has a counterfactual table for AlphaZero only: it needs a `.d52nn` value head, which ReBeL's network is not. The corpus-derived tables cover every column.
- **games/sec** is wall-clock play: ReBeL on 6 processes (8 for `rebel-d1k16-10h`), AlphaZero on 8 threads.

---

- **variant** — split
- **ruleset** — canonical-2026-09/8a9767ea88977b84
- **the 2's power** — bottom
- **lanes** — 3, 2 to win
- **hand size** — 5
- **stalemate** — 20 quiet turns
- **deal seeds** — 1–900000100
- **models** — 32c-24h-best@256, rebel-baseline, rebel-d1k16-10h, rebel-depth2, rebel-k32
- **games per model** — 600, 200, 200, 40, 120

Every agent plays **itself**. Intervals are 95% and clustered on the deal, since both games of a colour-paired deal hold the same cards. Turn numbers are the player's own turns, 1-based.

## Contents

- [About this comparison: ReBeL beside AlphaZero](#about-this-comparison-rebel-beside-alphazero)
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
| 32c-24h-best@256 | netmcts:models/duel52-32c-24h-best.d52nn@256 | unstamped | 600 | 300 | 3 | 24,386 | 0.687 | 0.24 h |
| rebel-baseline | rebel-baseline | — | 200 | 100 | 1 | 8,185 | 0.817 | 0.07 h |
| rebel-d1k16-10h | rebel-d1k16-10h | — | 200 | 100 | 1 | 8,173 | 0.847 | 0.07 h |
| rebel-depth2 | rebel-depth2 | — | 40 | 20 | 1 | 1,630 | 0.059 | 0.19 h |
| rebel-k32 | rebel-k32 | — | 120 | 60 | 1 | 4,903 | 0.251 | 0.13 h |

## First vs second player

The score of whoever moved first, pooled over both halves of every colour-paired deal. 0.500 is no advantage. The interval is clustered on the deal, which is the unit that was randomised — both games of a pair hold the same cards.

| model | first-player score | P0 wins | P1 wins | draws | draw rate | separated from 0.500 |
|---|---:|---:|---:|---:|---:|---:|
| 32c-24h-best@256 | 0.4667 ± 0.0440 | 278 | 318 | 4 | 0.67% | no |
| rebel-baseline | 0.5025 ± 0.0698 | 100 | 99 | 1 | 0.50% | no |
| rebel-d1k16-10h | 0.4650 ± 0.0766 | 93 | 107 | 0 | 0.00% | no |
| rebel-depth2 | 0.3750 ± 0.1723 | 15 | 25 | 0 | 0.00% | no |
| rebel-k32 | 0.4667 ± 0.0985 | 54 | 62 | 4 | 3.33% | no |

*The figure is in [`rebel-sweep.html`](rebel-sweep.html#first-vs-second-player).*

## Game shape

Turns here are the game's, not one player's: a game of 42 turns is 21 each. The unlock is the turn the last draw pile emptied and base cards became attackable (`game_rules.md` §3) — until then a lane cannot be won, so it divides the game in two.

| model | mean turns | median | p10 – p90 | draw rate | stalemate / mutual / cap | reached unlock | mean unlock turn |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32c-24h-best@256 | 46.5 | 47 | 41 – 51 | 0.67% | 0 / 4 / 0 | 100.0% | 13.0 |
| rebel-baseline | 46.7 | 47 | 43 – 50 | 0.50% | 0 / 1 / 0 | 100.0% | 13.0 |
| rebel-d1k16-10h | 46.4 | 47 | 43 – 50 | 0.00% | 0 / 0 / 0 | 100.0% | 13.0 |
| rebel-depth2 | 42.2 | 43 | 38 – 46 | 0.00% | 0 / 0 / 0 | 100.0% | 13.0 |
| rebel-k32 | 45.5 | 46 | 41 – 50 | 3.33% | 0 / 4 / 0 | 100.0% | 13.0 |

## Average card play turn

The owner's own turn on which a card is played from hand, face-down. Base cards are excluded — they were never played. A low number is a card that goes down early, which is not the same as a card that goes face-up early.

| model | mean play turn | cards |
|---|---:|---:|
| 32c-24h-best@256 | 10.520 ± 0.082 | 20,786 |
| rebel-baseline | 9.803 ± 0.107 | 6,985 |
| rebel-d1k16-10h | 9.852 ± 0.131 | 6,973 |
| rebel-depth2 | 8.233 ± 0.249 | 1,390 |
| rebel-k32 | 9.138 ± 0.182 | 4,183 |

| rank | power | 32c-24h-best@256 | n | rebel-baseline | n | rebel-d1k16-10h | n | rebel-depth2 | n | rebel-k32 | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Action | 6.62 ± 0.29 | 1,592 | 7.27 ± 0.59 | 552 | 7.54 ± 0.59 | 547 | 9.11 ± 0.76 | 116 | 9.37 ± 0.80 | 339 |
| 2 | View | 9.98 ± 0.41 | 1,605 | 8.38 ± 0.69 | 547 | 9.24 ± 0.77 | 527 | 5.41 ± 0.93 | 112 | 6.03 ± 0.85 | 323 |
| 3 | Trap | 11.05 ± 0.41 | 1,500 | 7.07 ± 0.61 | 539 | 7.37 ± 0.66 | 534 | 6.57 ± 1.13 | 116 | 7.73 ± 0.93 | 339 |
| 4 | Foresight | 12.01 ± 0.45 | 1,638 | 10.59 ± 0.96 | 519 | 9.14 ± 0.82 | 520 | 5.48 ± 1.52 | 100 | 7.31 ± 0.94 | 328 |
| 5 | Flip | 10.68 ± 0.51 | 1,571 | 7.31 ± 0.62 | 550 | 8.34 ± 0.66 | 543 | 4.82 ± 0.92 | 104 | 6.12 ± 0.69 | 314 |
| 6 | Freeze | 18.88 ± 0.32 | 1,525 | 12.84 ± 0.71 | 499 | 18.03 ± 0.52 | 500 | 14.19 ± 1.53 | 97 | 10.58 ± 1.26 | 276 |
| 7 | Heal All | 8.90 ± 0.34 | 1,643 | 9.69 ± 0.57 | 531 | 9.53 ± 0.64 | 524 | 8.15 ± 0.94 | 102 | 10.98 ± 0.73 | 330 |
| 8 | Retaliate | 6.05 ± 0.31 | 1,713 | 9.02 ± 0.66 | 564 | 6.88 ± 0.57 | 576 | 10.05 ± 1.77 | 105 | 10.56 ± 0.91 | 323 |
| 9 | Nimble | 7.63 ± 0.32 | 1,617 | 11.13 ± 0.68 | 556 | 9.48 ± 0.55 | 568 | 7.59 ± 1.21 | 109 | 8.38 ± 0.82 | 341 |
| 10 | Twinstrike | 12.83 ± 0.41 | 1,591 | 8.83 ± 0.64 | 524 | 10.63 ± 0.57 | 520 | 7.31 ± 1.52 | 97 | 10.94 ± 1.08 | 309 |
| J | Taunt | 5.84 ± 0.28 | 1,648 | 6.51 ± 0.42 | 537 | 5.93 ± 0.43 | 537 | 6.36 ± 1.04 | 115 | 7.34 ± 0.80 | 321 |
| Q | Move | 15.05 ± 0.31 | 1,558 | 17.38 ± 0.41 | 540 | 15.97 ± 0.56 | 549 | 15.59 ± 1.26 | 105 | 16.39 ± 0.47 | 307 |
| K | Empower | 12.30 ± 0.43 | 1,585 | 11.78 ± 0.69 | 527 | 10.71 ± 0.69 | 528 | 7.18 ± 1.06 | 112 | 7.75 ± 0.66 | 333 |

*The figure is in [`rebel-sweep.html`](rebel-sweep.html#average-card-play-turn).*

## Average card flip turn

The turn a card goes face-up. The main table counts **only flips its owner chose** — a card turned up by a cascade or by coming back after being killed went face-up without anyone deciding to, and averaging those in answers a different question. Base cards are tabled separately: they cannot be flipped before the unlock, so their timing is a fact about the unlock rather than about the card.

| model | mean flip turn (chosen) | flips | any cause |
|---|---:|---:|---:|
| 32c-24h-best@256 | 10.91 ± 0.09 | 18,080 | 10.77 ± 0.09 |
| rebel-baseline | 11.00 ± 0.13 | 5,753 | 10.78 ± 0.12 |
| rebel-d1k16-10h | 11.01 ± 0.15 | 5,561 | 10.68 ± 0.14 |
| rebel-depth2 | 9.59 ± 0.27 | 1,041 | 9.50 ± 0.25 |
| rebel-k32 | 10.79 ± 0.20 | 3,329 | 10.65 ± 0.18 |

| rank | power | 32c-24h-best@256 | n | rebel-baseline | n | rebel-d1k16-10h | n | rebel-depth2 | n | rebel-k32 | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Action | 6.83 ± 0.30 | 1,541 | 7.69 ± 0.62 | 521 | 7.73 ± 0.61 | 502 | 10.22 ± 1.08 | 81 | 9.95 ± 0.86 | 309 |
| 2 | View | 10.45 ± 0.46 | 1,353 | 9.86 ± 0.87 | 410 | 11.03 ± 0.86 | 368 | 5.22 ± 0.97 | 104 | 8.28 ± 1.01 | 241 |
| 3 | Trap | 14.55 ± 0.59 | 738 | 13.18 ± 0.86 | 242 | 13.21 ± 1.09 | 182 | 9.83 ± 1.14 | 75 | 12.03 ± 1.41 | 158 |
| 4 | Foresight | 12.90 ± 0.49 | 1,294 | 11.37 ± 1.05 | 427 | 10.14 ± 0.96 | 407 | 6.76 ± 1.51 | 74 | 10.90 ± 1.12 | 186 |
| 5 | Flip | 10.75 ± 0.54 | 1,388 | 9.29 ± 0.63 | 454 | 9.49 ± 0.66 | 433 | 7.82 ± 1.07 | 82 | 8.40 ± 0.74 | 255 |
| 6 | Freeze | 19.77 ± 0.29 | 1,272 | 14.21 ± 0.72 | 407 | 18.79 ± 0.48 | 439 | 14.97 ± 1.69 | 78 | 11.45 ± 1.26 | 243 |
| 7 | Heal All | 9.14 ± 0.35 | 1,553 | 10.33 ± 0.60 | 476 | 10.44 ± 0.63 | 466 | 9.84 ± 1.09 | 73 | 11.76 ± 0.81 | 280 |
| 8 | Retaliate | 6.25 ± 0.31 | 1,674 | 9.06 ± 0.69 | 543 | 7.01 ± 0.61 | 542 | 10.37 ± 1.95 | 75 | 10.84 ± 0.99 | 294 |
| 9 | Nimble | 7.89 ± 0.35 | 1,444 | 11.60 ± 0.75 | 475 | 10.51 ± 0.63 | 428 | 9.46 ± 1.41 | 83 | 9.79 ± 0.98 | 284 |
| 10 | Twinstrike | 13.08 ± 0.41 | 1,494 | 9.86 ± 0.71 | 447 | 11.63 ± 0.60 | 433 | 9.93 ± 1.94 | 56 | 12.21 ± 1.22 | 262 |
| J | Taunt | 6.28 ± 0.30 | 1,486 | 7.09 ± 0.43 | 453 | 6.77 ± 0.44 | 452 | 7.16 ± 1.08 | 93 | 7.56 ± 0.83 | 303 |
| Q | Move | 15.57 ± 0.29 | 1,449 | 17.54 ± 0.42 | 496 | 16.12 ± 0.57 | 503 | 15.90 ± 1.37 | 78 | 16.85 ± 0.44 | 273 |
| K | Empower | 12.69 ± 0.46 | 1,394 | 13.75 ± 0.62 | 402 | 12.39 ± 0.61 | 406 | 9.27 ± 1.03 | 89 | 10.95 ± 0.66 | 241 |

*Flips the owner chose, played cards only.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | 6.82 ± 0.30 | 7.69 ± 0.61 | 7.70 ± 0.59 | 10.06 ± 1.08 | 9.85 ± 0.85 |
| 2 | View | 10.00 ± 0.43 | 9.64 ± 0.80 | 10.62 ± 0.81 | 5.30 ± 0.99 | 8.33 ± 0.97 |
| 3 | Trap | 13.11 ± 0.40 | 11.23 ± 0.66 | 10.46 ± 0.66 | 10.12 ± 0.96 | 11.08 ± 0.96 |
| 4 | Foresight | 12.49 ± 0.47 | 11.20 ± 1.03 | 9.98 ± 0.92 | 6.77 ± 1.36 | 10.75 ± 1.01 |
| 5 | Flip | 10.64 ± 0.55 | 9.20 ± 0.64 | 9.43 ± 0.67 | 7.86 ± 1.06 | 8.35 ± 0.75 |
| 6 | Freeze | 19.55 ± 0.31 | 13.84 ± 0.67 | 18.41 ± 0.51 | 14.85 ± 1.58 | 11.34 ± 1.24 |
| 7 | Heal All | 9.04 ± 0.34 | 10.23 ± 0.58 | 10.28 ± 0.62 | 10.00 ± 1.13 | 11.64 ± 0.76 |
| 8 | Retaliate | 6.22 ± 0.31 | 9.07 ± 0.69 | 7.08 ± 0.59 | 10.34 ± 1.83 | 10.86 ± 0.97 |
| 9 | Nimble | 7.90 ± 0.34 | 11.35 ± 0.69 | 10.01 ± 0.58 | 9.21 ± 1.28 | 9.72 ± 0.92 |
| 10 | Twinstrike | 12.95 ± 0.41 | 9.84 ± 0.67 | 11.42 ± 0.56 | 9.30 ± 1.56 | 12.05 ± 1.16 |
| J | Taunt | 6.00 ± 0.29 | 6.79 ± 0.42 | 6.47 ± 0.42 | 6.92 ± 0.98 | 7.61 ± 0.81 |
| Q | Move | 15.54 ± 0.29 | 17.54 ± 0.42 | 16.09 ± 0.58 | 15.72 ± 1.45 | 16.75 ± 0.44 |
| K | Empower | 12.56 ± 0.44 | 13.50 ± 0.60 | 12.16 ± 0.63 | 9.08 ± 0.96 | 10.58 ± 0.63 |

*Any cause — chosen, cascaded, or sprung.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | 15.08 ± 0.26 | 14.70 ± 0.35 | 15.08 ± 0.46 | 14.53 ± 0.64 | 14.88 ± 0.45 |
| 2 | View | 15.48 ± 0.32 | 15.29 ± 0.56 | 15.72 ± 0.83 | 15.54 ± 1.03 | 16.08 ± 0.79 |
| 3 | Trap | 15.49 ± 0.29 | 15.56 ± 0.45 | 15.63 ± 0.56 | 14.50 ± 0.72 | 16.02 ± 0.84 |
| 4 | Foresight | 15.37 ± 0.29 | 16.01 ± 0.47 | 16.26 ± 0.55 | 14.20 ± 0.59 | 14.82 ± 0.71 |
| 5 | Flip | 15.49 ± 0.30 | 15.76 ± 0.81 | 15.27 ± 0.62 | 15.31 ± 0.99 | 15.63 ± 0.75 |
| 6 | Freeze | 15.39 ± 0.24 | 15.64 ± 0.65 | 16.16 ± 0.73 | 15.00 ± 0.66 | 15.21 ± 0.70 |
| 7 | Heal All | 15.11 ± 0.26 | 14.85 ± 0.35 | 14.67 ± 0.38 | 14.68 ± 0.57 | 14.63 ± 0.39 |
| 8 | Retaliate | 15.54 ± 0.35 | 15.46 ± 0.81 | 15.68 ± 0.76 | 15.00 ± 0.60 | 15.40 ± 0.70 |
| 9 | Nimble | 15.26 ± 0.28 | 15.65 ± 0.68 | 15.25 ± 0.51 | 15.00 ± 0.88 | 15.07 ± 0.72 |
| 10 | Twinstrike | 15.33 ± 0.31 | 15.59 ± 0.65 | 15.21 ± 0.49 | 14.75 ± 0.45 | 15.46 ± 0.57 |
| J | Taunt | 15.45 ± 0.32 | 14.81 ± 0.42 | 15.37 ± 0.57 | 15.00 ± 0.33 | 15.26 ± 0.91 |
| Q | Move | 15.21 ± 0.27 | 15.61 ± 0.50 | 15.17 ± 0.53 | 14.75 ± 0.60 | 15.63 ± 0.93 |
| K | Empower | 15.28 ± 0.29 | 15.24 ± 0.48 | 15.79 ± 0.47 | 15.77 ± 1.25 | 15.46 ± 0.44 |

*Base cards, any cause.*

*The figure is in [`rebel-sweep.html`](rebel-sweep.html#average-card-flip-turn).*

## Turns spent face-down

Measured in the owner's own turns, so a card flipped on the turn it was played is **0**. Three columns because one number would be a lie by omission: a rank that is flipped fast *and* killed fast has a short tenure for two different reasons.

* **among flipped** — cards that were eventually turned face-up. The decision.
* **never flipped** — the share that were not, whether killed hidden or still hidden at the end. This is the censoring, stated rather than dropped.
* **to exit** — every played card, counting a hidden death or the end of the game as the end of its tenure. How long a card actually spends hidden.

| model | mean turns face-down (among flipped) | never flipped | mean turns to exit (all cards) |
|---|---:|---:|---:|
| 32c-24h-best@256 | 0.53 ± 0.02 | 5.5% | 0.59 ± 0.02 |
| rebel-baseline | 1.15 ± 0.07 | 8.4% | 1.24 ± 0.08 |
| rebel-d1k16-10h | 0.99 ± 0.05 | 9.1% | 1.09 ± 0.05 |
| rebel-depth2 | 1.75 ± 0.25 | 16.9% | 1.83 ± 0.25 |
| rebel-k32 | 1.61 ± 0.10 | 10.5% | 1.82 ± 0.12 |

| rank | power | 32c-24h-best@256 | n | rebel-baseline | n | rebel-d1k16-10h | n | rebel-depth2 | n | rebel-k32 | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Action | 0.24 ± 0.06 | 1,570 | 0.49 ± 0.19 | 536 | 0.22 ± 0.05 | 536 | 1.13 ± 0.37 | 85 | 0.61 ± 0.19 | 319 |
| 2 | View | 0.37 ± 0.06 | 1,499 | 1.57 ± 0.26 | 463 | 1.80 ± 0.33 | 414 | 0.50 ± 0.22 | 105 | 2.48 ± 0.48 | 286 |
| 3 | Trap | 2.34 ± 0.16 | 1,449 | 4.25 ± 0.50 | 527 | 3.21 ± 0.34 | 523 | 3.65 ± 1.06 | 113 | 3.37 ± 0.44 | 332 |
| 4 | Foresight | 0.77 ± 0.08 | 1,457 | 1.13 ± 0.24 | 447 | 1.21 ± 0.20 | 445 | 1.83 ± 0.44 | 83 | 3.85 ± 0.66 | 219 |
| 5 | Flip | 0.49 ± 0.05 | 1,426 | 2.02 ± 0.33 | 469 | 1.40 ± 0.21 | 454 | 3.32 ± 0.73 | 87 | 2.47 ± 0.50 | 271 |
| 6 | Freeze | 0.56 ± 0.09 | 1,317 | 0.98 ± 0.26 | 447 | 0.30 ± 0.05 | 463 | 0.70 ± 0.26 | 81 | 1.10 ± 0.47 | 250 |
| 7 | Heal All | 0.27 ± 0.04 | 1,607 | 0.62 ± 0.12 | 504 | 0.80 ± 0.15 | 496 | 2.39 ± 0.67 | 76 | 0.89 ± 0.19 | 307 |
| 8 | Retaliate | 0.18 ± 0.03 | 1,704 | 0.18 ± 0.06 | 551 | 0.31 ± 0.08 | 556 | 0.93 ± 0.50 | 83 | 0.44 ± 0.12 | 303 |
| 9 | Nimble | 0.44 ± 0.08 | 1,540 | 0.49 ± 0.12 | 516 | 0.76 ± 0.13 | 505 | 1.97 ± 0.69 | 91 | 1.56 ± 0.35 | 310 |
| 10 | Twinstrike | 0.31 ± 0.07 | 1,526 | 0.99 ± 0.26 | 476 | 0.98 ± 0.18 | 467 | 2.96 ± 1.00 | 67 | 1.35 ± 0.31 | 280 |
| J | Taunt | 0.15 ± 0.04 | 1,636 | 0.30 ± 0.07 | 522 | 0.55 ± 0.13 | 521 | 0.93 ± 0.37 | 104 | 0.36 ± 0.06 | 312 |
| Q | Move | 0.50 ± 0.10 | 1,464 | 0.22 ± 0.04 | 500 | 0.27 ± 0.06 | 516 | 0.53 ± 0.34 | 80 | 0.39 ± 0.10 | 282 |
| K | Empower | 0.44 ± 0.07 | 1,457 | 1.83 ± 0.35 | 441 | 1.36 ± 0.23 | 440 | 1.84 ± 0.61 | 100 | 2.70 ± 0.50 | 273 |

*Turns face-down before being flipped, by rank.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | 0.014 ± 0.006 | 0.029 ± 0.014 | 0.020 ± 0.014 | 0.267 ± 0.094 | 0.059 ± 0.027 |
| 2 | View | 0.066 ± 0.012 | 0.154 ± 0.030 | 0.214 ± 0.037 | 0.062 ± 0.047 | 0.115 ± 0.033 |
| 3 | Trap | 0.034 ± 0.009 | 0.022 ± 0.016 | 0.021 ± 0.011 | 0.026 ± 0.027 | 0.021 ± 0.019 |
| 4 | Foresight | 0.111 ± 0.017 | 0.139 ± 0.034 | 0.144 ± 0.034 | 0.170 ± 0.073 | 0.332 ± 0.053 |
| 5 | Flip | 0.092 ± 0.015 | 0.147 ± 0.030 | 0.164 ± 0.032 | 0.163 ± 0.071 | 0.137 ± 0.038 |
| 6 | Freeze | 0.136 ± 0.020 | 0.104 ± 0.028 | 0.074 ± 0.024 | 0.165 ± 0.066 | 0.094 ± 0.032 |
| 7 | Heal All | 0.022 ± 0.007 | 0.051 ± 0.019 | 0.053 ± 0.019 | 0.255 ± 0.077 | 0.070 ± 0.025 |
| 8 | Retaliate | 0.005 ± 0.004 | 0.023 ± 0.012 | 0.035 ± 0.014 | 0.210 ± 0.086 | 0.062 ± 0.027 |
| 9 | Nimble | 0.048 ± 0.012 | 0.072 ± 0.023 | 0.111 ± 0.024 | 0.165 ± 0.093 | 0.091 ± 0.036 |
| 10 | Twinstrike | 0.041 ± 0.011 | 0.092 ± 0.027 | 0.102 ± 0.023 | 0.309 ± 0.074 | 0.094 ± 0.033 |
| J | Taunt | 0.007 ± 0.004 | 0.028 ± 0.013 | 0.030 ± 0.017 | 0.096 ± 0.067 | 0.028 ± 0.017 |
| Q | Move | 0.060 ± 0.013 | 0.074 ± 0.022 | 0.060 ± 0.018 | 0.238 ± 0.087 | 0.081 ± 0.027 |
| K | Empower | 0.081 ± 0.015 | 0.163 ± 0.032 | 0.167 ± 0.032 | 0.107 ± 0.063 | 0.180 ± 0.047 |

*Share of played cards of each rank never turned face-up.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | 0.25 ± 0.05 | 0.50 ± 0.19 | 0.24 ± 0.06 | 1.19 ± 0.29 | 0.63 ± 0.18 |
| 2 | View | 0.43 ± 0.06 | 1.87 ± 0.31 | 1.89 ± 0.27 | 0.56 ± 0.22 | 2.56 ± 0.45 |
| 3 | Trap | 2.39 ± 0.17 | 4.43 ± 0.55 | 3.37 ± 0.36 | 3.85 ± 1.09 | 3.58 ± 0.52 |
| 4 | Foresight | 0.88 ± 0.08 | 1.20 ± 0.24 | 1.27 ± 0.19 | 1.75 ± 0.38 | 4.43 ± 0.60 |
| 5 | Flip | 0.56 ± 0.05 | 1.97 ± 0.30 | 1.54 ± 0.21 | 3.57 ± 0.91 | 2.48 ± 0.49 |
| 6 | Freeze | 0.62 ± 0.08 | 1.12 ± 0.26 | 0.36 ± 0.06 | 1.02 ± 0.40 | 1.25 ± 0.53 |
| 7 | Heal All | 0.28 ± 0.04 | 0.67 ± 0.13 | 0.82 ± 0.14 | 2.29 ± 0.53 | 0.98 ± 0.18 |
| 8 | Retaliate | 0.18 ± 0.03 | 0.21 ± 0.06 | 0.34 ± 0.07 | 1.18 ± 0.49 | 0.48 ± 0.12 |
| 9 | Nimble | 0.54 ± 0.09 | 0.54 ± 0.12 | 0.86 ± 0.13 | 1.94 ± 0.72 | 1.74 ± 0.34 |
| 10 | Twinstrike | 0.35 ± 0.07 | 1.09 ± 0.25 | 1.06 ± 0.18 | 2.97 ± 0.82 | 1.50 ± 0.30 |
| J | Taunt | 0.16 ± 0.04 | 0.39 ± 0.10 | 0.56 ± 0.12 | 0.97 ± 0.38 | 0.37 ± 0.06 |
| Q | Move | 0.64 ± 0.11 | 0.27 ± 0.04 | 0.31 ± 0.06 | 0.65 ± 0.32 | 0.46 ± 0.11 |
| K | Empower | 0.51 ± 0.07 | 1.90 ± 0.32 | 1.62 ± 0.25 | 1.89 ± 0.57 | 3.02 ± 0.54 |

*Turns face-down counting hidden deaths and the game's end.*

*The figure is in [`rebel-sweep.html`](rebel-sweep.html#turns-spent-face-down).*

## Hand size at the unlock

`FINDINGS.md` H2: every card in hand after the piles empty is a turn the opponent cannot close a lane. The score column is the **larger-hand side's**, over the games where the two hands differed — one observation per game, not per player, so a game cannot vote twice. 0.500 would mean holding more cards is worth nothing.

| model | mean hand at unlock | median | score of the larger hand | games | tied |
|---|---:|---:|---:|---:|---:|
| 32c-24h-best@256 | 6.48 ± 0.06 | 7 | 0.7650 ± 0.0408 | 468 | 22.0% |
| rebel-baseline | 5.84 ± 0.10 | 6 | 0.6438 ± 0.0808 | 153 | 23.5% |
| rebel-d1k16-10h | 5.98 ± 0.12 | 6 | 0.6855 ± 0.0746 | 159 | 20.5% |
| rebel-depth2 | 4.51 ± 0.26 | 4 | 0.8056 ± 0.1237 | 36 | 10.0% |
| rebel-k32 | 5.30 ± 0.19 | 5 | 0.7371 ± 0.0828 | 97 | 19.2% |

| margin | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---:|---:|---:|---:|---:|
| +1 | 0.6969 ± 0.0631 | 0.5933 ± 0.1056 | 0.6066 ± 0.1259 | 0.5556 ± 0.3443 | 0.6750 ± 0.1376 |
| +2 | 0.8033 ± 0.0648 | 0.6098 ± 0.1533 | 0.6346 ± 0.1365 | 0.9231 ± 0.1508 | 0.7955 ± 0.1687 |
| +3 | 0.8615 ± 0.0857 | 0.6500 ± 0.2037 | 0.8378 ± 0.1359 | 0.8333 ± 0.3267 | 0.7708 ± 0.1566 |
| +4 or more | 0.8889 ± 0.1228 | 0.9412 ± 0.1166 | 0.8889 ± 0.2178 | 0.8750 ± 0.2450 | 0.7727 ± 0.2423 |

*Score of the side holding this many more cards at the unlock.*

*The figure is in [`rebel-sweep.html`](rebel-sweep.html#hand-size-at-the-unlock).*

## Win rate with each card in the opening hand

The opening hand is the one held at the start of that player's **own** first turn — the deal plus the draw that opens a turn — so both players are measured on the same number of cards. (`GameState::new` performs P0's opening draw, so 'the hand at setup' would give P0 six cards and P1 five.)

**Read the exclusive table.** It is the score of the games where you held the card and your opponent did not. The inclusive one pools in the games where both held it, and those contribute a win and a loss in symmetric pairs — they pull every rank toward 0.500 without saying anything about the card.

| rank | power | 32c-24h-best@256 | n | rebel-baseline | n | rebel-d1k16-10h | n | rebel-depth2 | n | rebel-k32 | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Action | 0.5602 ± 0.0600 | 324 | 0.5050 ± 0.0955 | 100 | 0.5500 ± 0.1129 | 100 | 0.5000 ± 0.2530 | 20 | 0.5096 ± 0.1549 | 52 |
| 2 | View | 0.5132 ± 0.0625 | 304 | 0.5179 ± 0.0864 | 112 | 0.5625 ± 0.1032 | 112 | 0.3214 ± 0.1951 | 28 | 0.5429 ± 0.1340 | 70 |
| 3 | Trap | 0.5250 ± 0.0618 | 300 | 0.5183 ± 0.1060 | 82 | 0.5244 ± 0.1232 | 82 | 0.3000 ± 0.2167 | 20 | 0.6316 ± 0.1649 | 38 |
| 4 | Foresight | 0.4474 ± 0.0616 | 304 | 0.5441 ± 0.0948 | 102 | 0.5490 ± 0.0999 | 102 | 0.6111 ± 0.2722 | 18 | 0.4808 ± 0.1487 | 52 |
| 5 | Flip | 0.4745 ± 0.0643 | 274 | 0.4398 ± 0.0960 | 108 | 0.4537 ± 0.1077 | 108 | 0.5556 ± 0.2554 | 18 | 0.4274 ± 0.1269 | 62 |
| 6 | Freeze | 0.3977 ± 0.0624 | 298 | 0.4136 ± 0.0962 | 110 | 0.5364 ± 0.1075 | 110 | 0.6111 ± 0.2178 | 18 | 0.2879 ± 0.1190 | 66 |
| 7 | Heal All | 0.5958 ± 0.0562 | 308 | 0.5549 ± 0.1102 | 82 | 0.5610 ± 0.1145 | 82 | 0.6250 ± 0.3071 | 16 | 0.6818 ± 0.1484 | 44 |
| 8 | Retaliate | 0.5325 ± 0.0664 | 292 | 0.5163 ± 0.1037 | 92 | 0.4565 ± 0.1133 | 92 | 0.4500 ± 0.2713 | 20 | 0.4914 ± 0.1407 | 58 |
| 9 | Nimble | 0.4982 ± 0.0660 | 284 | 0.5761 ± 0.1054 | 92 | 0.4565 ± 0.1173 | 92 | 0.3500 ± 0.2092 | 20 | 0.5446 ± 0.1513 | 56 |
| 10 | Twinstrike | 0.4480 ± 0.0673 | 250 | 0.4948 ± 0.0973 | 96 | 0.5417 ± 0.1045 | 96 | 0.5000 ± 0.2530 | 20 | 0.6016 ± 0.1317 | 64 |
| J | Taunt | 0.5574 ± 0.0670 | 270 | 0.5298 ± 0.1085 | 84 | 0.5476 ± 0.1148 | 84 | 0.6818 ± 0.1992 | 22 | 0.5093 ± 0.1420 | 54 |
| Q | Move | 0.4910 ± 0.0643 | 278 | 0.4755 ± 0.0933 | 102 | 0.4118 ± 0.1088 | 102 | 0.6000 ± 0.2848 | 20 | 0.5859 ± 0.1313 | 64 |
| K | Empower | 0.4675 ± 0.0618 | 308 | 0.3980 ± 0.0903 | 98 | 0.4388 ± 0.1055 | 98 | 0.5909 ± 0.2582 | 22 | 0.4224 ± 0.1378 | 58 |

*Score when you hold this rank and the opponent does not.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | 0.5400 ± 0.0401 | 0.5030 ± 0.0581 | 0.5305 ± 0.0690 | 0.5000 ± 0.2098 | 0.5057 ± 0.0911 |
| 2 | View | 0.5080 ± 0.0380 | 0.5122 ± 0.0589 | 0.5427 ± 0.0708 | 0.3864 ± 0.1319 | 0.5283 ± 0.0885 |
| 3 | Trap | 0.5154 ± 0.0380 | 0.5097 ± 0.0563 | 0.5130 ± 0.0654 | 0.3750 ± 0.1478 | 0.5581 ± 0.0759 |
| 4 | Foresight | 0.4690 ± 0.0365 | 0.5271 ± 0.0584 | 0.5301 ± 0.0616 | 0.5667 ± 0.1649 | 0.4886 ± 0.0875 |
| 5 | Flip | 0.4862 ± 0.0348 | 0.4583 ± 0.0668 | 0.4679 ± 0.0747 | 0.5294 ± 0.1337 | 0.4477 ± 0.0922 |
| 6 | Freeze | 0.4429 ± 0.0356 | 0.4454 ± 0.0617 | 0.5230 ± 0.0680 | 0.5667 ± 0.1337 | 0.3511 ± 0.0910 |
| 7 | Heal All | 0.5572 ± 0.0343 | 0.5300 ± 0.0605 | 0.5333 ± 0.0630 | 0.5714 ± 0.1774 | 0.5909 ± 0.0808 |
| 8 | Retaliate | 0.5184 ± 0.0376 | 0.5094 ± 0.0595 | 0.4750 ± 0.0652 | 0.4688 ± 0.1682 | 0.4953 ± 0.0766 |
| 9 | Nimble | 0.4989 ± 0.0422 | 0.5372 ± 0.0522 | 0.4787 ± 0.0574 | 0.4062 ± 0.1374 | 0.5223 ± 0.0755 |
| 10 | Twinstrike | 0.4739 ± 0.0340 | 0.4970 ± 0.0555 | 0.5238 ± 0.0598 | 0.5000 ± 0.1562 | 0.5580 ± 0.0768 |
| J | Taunt | 0.5311 ± 0.0365 | 0.5136 ± 0.0494 | 0.5217 ± 0.0525 | 0.6053 ± 0.1253 | 0.5042 ± 0.0645 |
| Q | Move | 0.4950 ± 0.0359 | 0.4868 ± 0.0500 | 0.4526 ± 0.0593 | 0.5500 ± 0.1426 | 0.5458 ± 0.0710 |
| K | Empower | 0.4790 ± 0.0401 | 0.4351 ± 0.0590 | 0.4610 ± 0.0675 | 0.5667 ± 0.1900 | 0.4500 ± 0.0896 |

*Inclusive: score whenever you hold at least one, whatever the opponent holds. Kept for contrast.*

*The figure is in [`rebel-sweep.html`](rebel-sweep.html#win-rate-with-each-card-in-the-opening-hand).*

## Win rate with each card in hand at the unlock

The same two estimators, on the hand held when the last pile emptied. Restricted to games that reached the unlock.

The second table is the one to trust. Holding a particular rank at the unlock is partly just holding *more cards*, and the section above shows that is worth something on its own; **adjusted** subtracts the mean score at the same hand size, leaving what is associated with the card rather than with the size of the hand it sits in. It is a difference from 0, not a win rate: `+0.02` is two points of win probability above an average hand of that size.

| rank | power | 32c-24h-best@256 | n | rebel-baseline | n | rebel-d1k16-10h | n | rebel-depth2 | n | rebel-k32 | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Action | 0.5841 ± 0.1076 | 107 | 0.5818 ± 0.1362 | 55 | 0.6393 ± 0.1271 | 61 | 0.7391 ± 0.1467 | 23 | 0.6078 ± 0.1363 | 51 |
| 2 | View | 0.6207 ± 0.0565 | 319 | 0.4897 ± 0.1097 | 97 | 0.5106 ± 0.1069 | 94 | 0.8667 ± 0.1738 | 15 | 0.4516 ± 0.1732 | 31 |
| 3 | Trap | 0.7117 ± 0.0568 | 300 | 0.5267 ± 0.1227 | 75 | 0.5821 ± 0.1267 | 67 | 0.5000 ± 0.4383 | 6 | 0.4861 ± 0.1645 | 36 |
| 4 | Foresight | 0.6250 ± 0.0563 | 320 | 0.6215 ± 0.0956 | 107 | 0.4854 ± 0.1018 | 103 | 0.8333 ± 0.2722 | 6 | 0.6842 ± 0.1497 | 38 |
| 5 | Flip | 0.6388 ± 0.0576 | 299 | 0.5154 ± 0.1292 | 65 | 0.6548 ± 0.1018 | 84 | 0.7500 ± 0.3675 | 4 | 0.7955 ± 0.1521 | 22 |
| 6 | Freeze | 0.4061 ± 0.0785 | 165 | 0.5798 ± 0.1016 | 94 | 0.7843 ± 0.1261 | 51 | 0.5000 ± 0.2559 | 16 | 0.6983 ± 0.1201 | 58 |
| 7 | Heal All | 0.4320 ± 0.0620 | 272 | 0.4261 ± 0.1039 | 88 | 0.4891 ± 0.1073 | 92 | 0.2000 ± 0.2159 | 10 | 0.4328 ± 0.1220 | 67 |
| 8 | Retaliate | 0.7323 ± 0.0975 | 99 | 0.5781 ± 0.1038 | 96 | 0.6909 ± 0.1277 | 55 | 0.4500 ± 0.2352 | 20 | 0.6618 ± 0.1193 | 68 |
| 9 | Nimble | 0.5893 ± 0.0719 | 196 | 0.5252 ± 0.0904 | 119 | 0.5116 ± 0.1127 | 86 | 0.7000 ± 0.2199 | 20 | 0.5417 ± 0.1493 | 48 |
| 10 | Twinstrike | 0.4592 ± 0.0606 | 294 | 0.6351 ± 0.1090 | 74 | 0.5288 ± 0.0995 | 104 | 0.6923 ± 0.2969 | 13 | 0.5250 ± 0.1148 | 60 |
| J | Taunt | 0.5893 ± 0.1213 | 56 | 0.3846 ± 0.1704 | 26 | 0.5238 ± 0.1970 | 21 | 0.7273 ± 0.3479 | 11 | 0.5513 ± 0.1664 | 39 |
| Q | Move | 0.4265 ± 0.0715 | 204 | 0.5926 ± 0.1335 | 54 | 0.5738 ± 0.1313 | 61 | 0.6667 ± 0.2677 | 15 | 0.7500 ± 0.1262 | 38 |
| K | Empower | 0.5238 ± 0.0578 | 315 | 0.4867 ± 0.0944 | 113 | 0.5275 ± 0.1080 | 91 | 0.4615 ± 0.3073 | 13 | 0.4211 ± 0.1807 | 38 |

*Score when you hold this rank at the unlock and the opponent does not.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | -0.0149 ± 0.0960 | -0.0162 ± 0.1206 | +0.0880 ± 0.1215 | +0.1111 ± 0.1522 | +0.0355 ± 0.1339 |
| 2 | View | +0.0401 ± 0.0526 | -0.0511 ± 0.1038 | -0.0307 ± 0.0934 | +0.0858 ± 0.1729 | -0.0900 ± 0.1622 |
| 3 | Trap | +0.0972 ± 0.0549 | -0.0401 ± 0.1157 | -0.0173 ± 0.1197 | -0.0106 ± 0.1964 | -0.0289 ± 0.1583 |
| 4 | Foresight | +0.0486 ± 0.0515 | +0.0675 ± 0.0887 | -0.0559 ± 0.0927 | +0.1059 ± 0.1451 | +0.0930 ± 0.1559 |
| 5 | Flip | +0.0516 ± 0.0528 | -0.0370 ± 0.1287 | +0.0936 ± 0.0997 | +0.0454 ± 0.1067 | +0.1792 ± 0.1414 |
| 6 | Freeze | -0.0844 ± 0.0739 | +0.0543 ± 0.1003 | +0.2385 ± 0.1274 | -0.0211 ± 0.2444 | +0.0982 ± 0.1129 |
| 7 | Heal All | -0.0377 ± 0.0579 | -0.0796 ± 0.1006 | -0.0284 ± 0.1058 | -0.3278 ± 0.1941 | -0.0764 ± 0.1062 |
| 8 | Retaliate | +0.1174 ± 0.0805 | +0.0405 ± 0.1012 | +0.1524 ± 0.1228 | -0.0651 ± 0.1890 | +0.1018 ± 0.1232 |
| 9 | Nimble | +0.0217 ± 0.0687 | +0.0219 ± 0.0858 | -0.0391 ± 0.1097 | +0.0388 ± 0.1916 | -0.0289 ± 0.1381 |
| 10 | Twinstrike | -0.0409 ± 0.0552 | +0.0869 ± 0.1061 | -0.0064 ± 0.0926 | +0.0510 ± 0.2130 | -0.0437 ± 0.1039 |
| J | Taunt | +0.0736 ± 0.1225 | -0.1468 ± 0.1463 | -0.0181 ± 0.2001 | +0.1900 ± 0.3036 | +0.0190 ± 0.1568 |
| Q | Move | -0.0187 ± 0.0668 | +0.1387 ± 0.1396 | +0.0694 ± 0.1258 | +0.1170 ± 0.1837 | +0.2249 ± 0.1224 |
| K | Empower | +0.0282 ± 0.0541 | -0.0351 ± 0.0893 | -0.0140 ± 0.0948 | -0.0670 ± 0.2469 | -0.0923 ± 0.1589 |

*The same, minus the mean score at that hand size.*

*The figure is in [`rebel-sweep.html`](rebel-sweep.html#win-rate-with-each-card-in-hand-at-the-unlock).*

## Pairs

A pair is two face-up same-rank cards on one side of one lane, declared with an action (§5). Rates are **per player-game**, so 'pairs per game' is what one player declares in one game; the game as a whole sees twice that.

| model | pairs declared per player-game | per game (both sides) | player-games with a pair | cards that were ever paired |
|---|---:|---:|---:|---:|
| 32c-24h-best@256 | 0.102 ± 0.019 | 0.20 | 9.9% | 1.0% |
| rebel-baseline | 0.318 ± 0.057 | 0.64 | 28.2% | 3.1% |
| rebel-d1k16-10h | 0.480 ± 0.068 | 0.96 | 40.2% | 4.7% |
| rebel-depth2 | 0.963 ± 0.175 | 1.93 | 63.7% | 9.4% |
| rebel-k32 | 0.487 ± 0.087 | 0.97 | 39.6% | 4.8% |

| rank | power | 32c-24h-best@256 | n | rebel-baseline | n | rebel-d1k16-10h | n | rebel-depth2 | n | rebel-k32 | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Action | 0.001 ± 0.002 | 1,870 | 0.040 ± 0.022 | 654 | 0.046 ± 0.023 | 649 | 0.056 ± 0.050 | 144 | 0.048 ± 0.033 | 415 |
| 2 | View | 0.002 ± 0.003 | 1,891 | 0.019 ± 0.019 | 641 | 0.019 ± 0.015 | 621 | 0.185 ± 0.090 | 130 | 0.057 ± 0.037 | 383 |
| 3 | Trap | 0.008 ± 0.007 | 1,768 | 0.050 ± 0.024 | 643 | 0.097 ± 0.033 | 638 | 0.191 ± 0.093 | 136 | 0.087 ± 0.037 | 391 |
| 4 | Foresight | 0.004 ± 0.004 | 1,892 | 0.016 ± 0.017 | 611 | 0.049 ± 0.028 | 612 | 0.088 ± 0.082 | 114 | 0.027 ± 0.023 | 376 |
| 5 | Flip | 0.011 ± 0.006 | 1,873 | 0.032 ± 0.021 | 620 | 0.072 ± 0.033 | 613 | 0.148 ± 0.096 | 122 | 0.083 ± 0.045 | 362 |
| 6 | Freeze | 0.030 ± 0.011 | 1,791 | 0.044 ± 0.022 | 587 | 0.068 ± 0.028 | 588 | 0.108 ± 0.075 | 111 | 0.042 ± 0.037 | 334 |
| 7 | Heal All | 0.004 ± 0.004 | 1,917 | 0.038 ± 0.022 | 639 | 0.044 ± 0.023 | 632 | 0.081 ± 0.059 | 124 | 0.051 ± 0.029 | 392 |
| 8 | Retaliate | 0.035 ± 0.012 | 1,959 | 0.091 ± 0.031 | 638 | 0.102 ± 0.036 | 650 | 0.067 ± 0.075 | 119 | 0.098 ± 0.047 | 369 |
| 9 | Nimble | 0.001 ± 0.002 | 1,893 | 0.009 ± 0.014 | 634 | 0.006 ± 0.009 | 646 | 0.047 ± 0.049 | 127 | 0.037 ± 0.030 | 375 |
| 10 | Twinstrike | 0.003 ± 0.004 | 1,865 | 0.006 ± 0.009 | 636 | 0.006 ± 0.009 | 632 | 0.051 ± 0.054 | 117 | 0.016 ± 0.023 | 375 |
| J | Taunt | 0.001 ± 0.002 | 1,934 | 0.000 ± 0.000 | 625 | 0.016 ± 0.016 | 625 | 0.015 ± 0.029 | 135 | 0.005 ± 0.010 | 375 |
| Q | Move | 0.017 ± 0.009 | 1,858 | 0.010 ± 0.011 | 620 | 0.016 ± 0.013 | 629 | 0.096 ± 0.062 | 125 | 0.011 ± 0.015 | 361 |
| K | Empower | 0.012 ± 0.007 | 1,875 | 0.047 ± 0.023 | 637 | 0.069 ± 0.027 | 638 | 0.095 ± 0.098 | 126 | 0.056 ± 0.032 | 395 |

*Share of the cards of each rank that entered play and were ever a member of a declared pair. The rate that is comparable across ranks.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | 0.001 ± 0.002 | 0.033 ± 0.018 | 0.037 ± 0.019 | 0.050 ± 0.045 | 0.042 ± 0.029 |
| 2 | View | 0.002 ± 0.002 | 0.015 ± 0.015 | 0.015 ± 0.012 | 0.150 ± 0.075 | 0.046 ± 0.030 |
| 3 | Trap | 0.006 ± 0.005 | 0.040 ± 0.019 | 0.077 ± 0.027 | 0.163 ± 0.082 | 0.071 ± 0.031 |
| 4 | Foresight | 0.003 ± 0.003 | 0.013 ± 0.013 | 0.037 ± 0.021 | 0.062 ± 0.060 | 0.021 ± 0.018 |
| 5 | Flip | 0.008 ± 0.005 | 0.025 ± 0.016 | 0.055 ± 0.026 | 0.113 ± 0.075 | 0.062 ± 0.034 |
| 6 | Freeze | 0.022 ± 0.008 | 0.033 ± 0.017 | 0.050 ± 0.021 | 0.075 ± 0.052 | 0.029 ± 0.026 |
| 7 | Heal All | 0.003 ± 0.003 | 0.030 ± 0.017 | 0.035 ± 0.018 | 0.062 ± 0.049 | 0.042 ± 0.024 |
| 8 | Retaliate | 0.029 ± 0.010 | 0.072 ± 0.025 | 0.083 ± 0.030 | 0.050 ± 0.057 | 0.075 ± 0.037 |
| 9 | Nimble | 0.001 ± 0.002 | 0.007 ± 0.011 | 0.005 ± 0.007 | 0.037 ± 0.040 | 0.029 ± 0.024 |
| 10 | Twinstrike | 0.003 ± 0.003 | 0.005 ± 0.007 | 0.005 ± 0.007 | 0.037 ± 0.040 | 0.013 ± 0.018 |
| J | Taunt | 0.001 ± 0.002 | 0.000 ± 0.000 | 0.013 ± 0.013 | 0.013 ± 0.024 | 0.004 ± 0.008 |
| Q | Move | 0.013 ± 0.007 | 0.007 ± 0.008 | 0.013 ± 0.011 | 0.075 ± 0.052 | 0.008 ± 0.011 |
| K | Empower | 0.009 ± 0.006 | 0.037 ± 0.019 | 0.055 ± 0.023 | 0.075 ± 0.080 | 0.046 ± 0.027 |

*Pairs of each rank declared per player-game. Depends on how often the rank is drawn as well as on how pairable it is.*

*The figure is in [`rebel-sweep.html`](rebel-sweep.html#pairs).*

## How cards die: face-up or face-down

Every card that entered play and was killed, split by which side it was showing when it was killed. A card killed face-down that comes back face-up counts as killed face-down, once — it is not counted again if it is killed later.

| model | deaths per game | share of cards that die | died face-up | died face-down |
|---|---:|---:|---:|---:|
| 32c-24h-best@256 | 32.41 | 79.7% | 0.9093 ± 0.0049 | 0.0907 |
| rebel-baseline | 33.26 | 81.3% | 0.8605 ± 0.0079 | 0.1395 |
| rebel-d1k16-10h | 32.89 | 80.5% | 0.8297 ± 0.0103 | 0.1703 |
| rebel-depth2 | 27.45 | 67.4% | 0.7395 ± 0.0332 | 0.2605 |
| rebel-k32 | 32.06 | 78.5% | 0.8378 ± 0.0138 | 0.1622 |

| rank | power | 32c-24h-best@256 | n | rebel-baseline | n | rebel-d1k16-10h | n | rebel-depth2 | n | rebel-k32 | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Action | 0.966 ± 0.010 | 1,642 | 0.950 ± 0.017 | 564 | 0.940 ± 0.023 | 562 | 0.633 ± 0.102 | 109 | 0.910 ± 0.031 | 343 |
| 2 | View | 0.928 ± 0.013 | 1,520 | 0.804 ± 0.032 | 489 | 0.747 ± 0.038 | 499 | 0.897 ± 0.073 | 78 | 0.836 ± 0.043 | 274 |
| 3 | Trap | 0.614 ± 0.028 | 1,458 | 0.556 ± 0.042 | 516 | 0.425 ± 0.042 | 543 | 0.616 ± 0.113 | 86 | 0.557 ± 0.066 | 314 |
| 4 | Foresight | 0.891 ± 0.018 | 1,471 | 0.826 ± 0.038 | 431 | 0.824 ± 0.037 | 461 | 0.738 ± 0.097 | 80 | 0.658 ± 0.059 | 284 |
| 5 | Flip | 0.898 ± 0.016 | 1,412 | 0.815 ± 0.035 | 518 | 0.805 ± 0.040 | 476 | 0.694 ± 0.112 | 62 | 0.822 ± 0.046 | 264 |
| 6 | Freeze | 0.895 ± 0.019 | 1,160 | 0.877 ± 0.031 | 472 | 0.872 ± 0.032 | 437 | 0.842 ± 0.098 | 76 | 0.900 ± 0.036 | 261 |
| 7 | Heal All | 0.962 ± 0.009 | 1,557 | 0.929 ± 0.023 | 520 | 0.910 ± 0.027 | 476 | 0.663 ± 0.105 | 83 | 0.888 ± 0.032 | 294 |
| 8 | Retaliate | 0.969 ± 0.009 | 1,461 | 0.948 ± 0.020 | 477 | 0.924 ± 0.025 | 475 | 0.711 ± 0.101 | 83 | 0.897 ± 0.038 | 282 |
| 9 | Nimble | 0.931 ± 0.013 | 1,687 | 0.919 ± 0.024 | 565 | 0.862 ± 0.027 | 571 | 0.778 ± 0.116 | 90 | 0.904 ± 0.039 | 311 |
| 10 | Twinstrike | 0.948 ± 0.012 | 1,623 | 0.877 ± 0.027 | 569 | 0.860 ± 0.029 | 564 | 0.610 ± 0.110 | 77 | 0.898 ± 0.034 | 304 |
| J | Taunt | 0.965 ± 0.009 | 1,731 | 0.948 ± 0.018 | 581 | 0.941 ± 0.022 | 573 | 0.860 ± 0.078 | 114 | 0.936 ± 0.026 | 342 |
| Q | Move | 0.931 ± 0.014 | 1,304 | 0.899 ± 0.028 | 467 | 0.902 ± 0.027 | 471 | 0.729 ± 0.096 | 85 | 0.879 ± 0.039 | 281 |
| K | Empower | 0.892 ± 0.017 | 1,421 | 0.812 ± 0.035 | 483 | 0.785 ± 0.039 | 470 | 0.840 ± 0.099 | 75 | 0.795 ± 0.051 | 293 |

*Of the cards of this rank that died, the share that were face-up at the time.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | 0.878 ± 0.016 | 0.862 ± 0.029 | 0.866 ± 0.028 | 0.757 ± 0.069 | 0.827 ± 0.040 |
| 2 | View | 0.804 ± 0.020 | 0.763 ± 0.034 | 0.804 ± 0.027 | 0.600 ± 0.099 | 0.715 ± 0.050 |
| 3 | Trap | 0.825 ± 0.017 | 0.802 ± 0.032 | 0.851 ± 0.029 | 0.632 ± 0.087 | 0.803 ± 0.037 |
| 4 | Foresight | 0.777 ± 0.020 | 0.705 ± 0.034 | 0.753 ± 0.031 | 0.702 ± 0.093 | 0.755 ± 0.048 |
| 5 | Flip | 0.754 ± 0.020 | 0.835 ± 0.029 | 0.777 ± 0.031 | 0.508 ± 0.091 | 0.729 ± 0.048 |
| 6 | Freeze | 0.648 ± 0.024 | 0.804 ± 0.034 | 0.743 ± 0.036 | 0.685 ± 0.096 | 0.781 ± 0.042 |
| 7 | Heal All | 0.812 ± 0.019 | 0.814 ± 0.028 | 0.753 ± 0.035 | 0.669 ± 0.110 | 0.750 ± 0.052 |
| 8 | Retaliate | 0.746 ± 0.020 | 0.748 ± 0.030 | 0.731 ± 0.032 | 0.697 ± 0.065 | 0.764 ± 0.042 |
| 9 | Nimble | 0.891 ± 0.015 | 0.891 ± 0.026 | 0.884 ± 0.023 | 0.709 ± 0.092 | 0.829 ± 0.041 |
| 10 | Twinstrike | 0.870 ± 0.017 | 0.895 ± 0.022 | 0.892 ± 0.025 | 0.658 ± 0.105 | 0.811 ± 0.038 |
| J | Taunt | 0.895 ± 0.015 | 0.930 ± 0.021 | 0.917 ± 0.024 | 0.844 ± 0.052 | 0.912 ± 0.030 |
| Q | Move | 0.702 ± 0.021 | 0.753 ± 0.032 | 0.749 ± 0.034 | 0.680 ± 0.084 | 0.778 ± 0.034 |
| K | Empower | 0.758 ± 0.019 | 0.758 ± 0.032 | 0.737 ± 0.034 | 0.595 ± 0.097 | 0.742 ± 0.046 |

*Share of the cards of each rank that entered play and were killed at all.*

*The figure is in [`rebel-sweep.html`](rebel-sweep.html#how-cards-die-face-up-or-face-down).*

## What becomes of a face-down card

Every card is played face-down, so this is the whole population: of the cards you put on the board, how many ever come up, how many are killed before they do, and how many are still hidden when the game ends. The four outcomes partition the cards played from hand — base cards are excluded, since nobody chose to play them. A card killed face-down that comes back face-up counts as killed face-down.

| model | flipped by choice | flipped by a cascade | killed face-down | face-down at the end | ever face-up |
|---|---:|---:|---:|---:|---:|
| 32c-24h-best@256 | 0.870 | 0.051 | 0.059 | 0.021 | 0.920 |
| rebel-baseline | 0.824 | 0.062 | 0.102 | 0.012 | 0.886 |
| rebel-d1k16-10h | 0.798 | 0.069 | 0.125 | 0.009 | 0.866 |
| rebel-depth2 | 0.749 | 0.060 | 0.169 | 0.022 | 0.809 |
| rebel-k32 | 0.796 | 0.070 | 0.115 | 0.019 | 0.866 |

| rank | power | 32c-24h-best@256 | n | rebel-baseline | n | rebel-d1k16-10h | n | rebel-depth2 | n | rebel-k32 | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Action | 0.986 ± 0.006 | 1,592 | 0.971 ± 0.014 | 552 | 0.980 ± 0.014 | 547 | 0.733 ± 0.094 | 116 | 0.941 ± 0.027 | 339 |
| 2 | View | 0.934 ± 0.012 | 1,605 | 0.846 ± 0.030 | 547 | 0.786 ± 0.037 | 527 | 0.938 ± 0.047 | 112 | 0.885 ± 0.033 | 323 |
| 3 | Trap | 0.619 ± 0.029 | 1,500 | 0.588 ± 0.038 | 539 | 0.429 ± 0.043 | 534 | 0.716 ± 0.081 | 116 | 0.617 ± 0.061 | 339 |
| 4 | Foresight | 0.889 ± 0.017 | 1,638 | 0.861 ± 0.034 | 519 | 0.856 ± 0.034 | 520 | 0.830 ± 0.073 | 100 | 0.668 ± 0.053 | 328 |
| 5 | Flip | 0.908 ± 0.015 | 1,571 | 0.853 ± 0.030 | 550 | 0.836 ± 0.032 | 543 | 0.837 ± 0.071 | 104 | 0.863 ± 0.038 | 314 |
| 6 | Freeze | 0.864 ± 0.020 | 1,525 | 0.896 ± 0.028 | 499 | 0.926 ± 0.024 | 500 | 0.835 ± 0.066 | 97 | 0.906 ± 0.032 | 276 |
| 7 | Heal All | 0.978 ± 0.007 | 1,643 | 0.949 ± 0.019 | 531 | 0.947 ± 0.019 | 524 | 0.745 ± 0.077 | 102 | 0.930 ± 0.025 | 330 |
| 8 | Retaliate | 0.995 ± 0.004 | 1,713 | 0.977 ± 0.012 | 564 | 0.965 ± 0.014 | 576 | 0.790 ± 0.086 | 105 | 0.938 ± 0.027 | 323 |
| 9 | Nimble | 0.952 ± 0.012 | 1,617 | 0.928 ± 0.023 | 556 | 0.889 ± 0.024 | 568 | 0.835 ± 0.093 | 109 | 0.909 ± 0.036 | 341 |
| 10 | Twinstrike | 0.959 ± 0.011 | 1,591 | 0.908 ± 0.027 | 524 | 0.898 ± 0.023 | 520 | 0.691 ± 0.074 | 97 | 0.906 ± 0.033 | 309 |
| J | Taunt | 0.993 ± 0.004 | 1,648 | 0.972 ± 0.013 | 537 | 0.970 ± 0.017 | 537 | 0.904 ± 0.067 | 115 | 0.972 ± 0.017 | 321 |
| Q | Move | 0.940 ± 0.013 | 1,558 | 0.926 ± 0.022 | 540 | 0.940 ± 0.018 | 549 | 0.762 ± 0.087 | 105 | 0.919 ± 0.027 | 307 |
| K | Empower | 0.919 ± 0.015 | 1,585 | 0.837 ± 0.032 | 527 | 0.833 ± 0.032 | 528 | 0.893 ± 0.063 | 112 | 0.820 ± 0.047 | 333 |

*Share of each rank played from hand that was flipped face-up, by choice or by a cascade.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | 0.014 ± 0.006 | 0.027 ± 0.013 | 0.020 ± 0.014 | 0.267 ± 0.094 | 0.056 ± 0.026 |
| 2 | View | 0.045 ± 0.011 | 0.124 ± 0.027 | 0.201 ± 0.036 | 0.027 ± 0.038 | 0.108 ± 0.034 |
| 3 | Trap | 0.347 ± 0.027 | 0.390 ± 0.039 | 0.551 ± 0.044 | 0.259 ± 0.080 | 0.363 ± 0.061 |
| 4 | Foresight | 0.081 ± 0.015 | 0.116 ± 0.030 | 0.129 ± 0.032 | 0.170 ± 0.073 | 0.265 ± 0.054 |
| 5 | Flip | 0.062 ± 0.013 | 0.142 ± 0.030 | 0.147 ± 0.032 | 0.163 ± 0.071 | 0.127 ± 0.035 |
| 6 | Freeze | 0.052 ± 0.011 | 0.088 ± 0.026 | 0.064 ± 0.021 | 0.113 ± 0.072 | 0.051 ± 0.027 |
| 7 | Heal All | 0.017 ± 0.006 | 0.047 ± 0.019 | 0.052 ± 0.019 | 0.245 ± 0.077 | 0.067 ± 0.025 |
| 8 | Retaliate | 0.004 ± 0.003 | 0.020 ± 0.011 | 0.035 ± 0.014 | 0.181 ± 0.071 | 0.059 ± 0.027 |
| 9 | Nimble | 0.040 ± 0.010 | 0.061 ± 0.021 | 0.100 ± 0.023 | 0.156 ± 0.090 | 0.076 ± 0.034 |
| 10 | Twinstrike | 0.023 ± 0.007 | 0.084 ± 0.026 | 0.094 ± 0.023 | 0.268 ± 0.078 | 0.068 ± 0.027 |
| J | Taunt | 0.007 ± 0.004 | 0.026 ± 0.013 | 0.030 ± 0.017 | 0.078 ± 0.056 | 0.025 ± 0.016 |
| Q | Move | 0.026 ± 0.008 | 0.065 ± 0.020 | 0.053 ± 0.018 | 0.181 ± 0.074 | 0.059 ± 0.024 |
| K | Empower | 0.066 ± 0.013 | 0.135 ± 0.031 | 0.155 ± 0.033 | 0.098 ± 0.065 | 0.147 ± 0.038 |

*Share killed while still face-down.*

*The 5 figures are in [`rebel-sweep.html`](rebel-sweep.html#what-becomes-of-a-face-down-card).*

## What a card is worth

Two answers to the same question, by different routes, and they are worth reading against each other.

**Counterfactual** holds a real position fixed and swaps the card in hand, asking the value head what changed. It is exact about the position and only as good as that head. It is the one measurement in this document that cannot come from played games.

**Corpus-derived** fits the result on how many more of each rank you held than your opponent, so each rank is measured with the rest of the hand held fixed. It needs no network, so it works for any agent — including `random`. Both tables are **relative to an average card**, which is the counterfactual's convention, so the two are on the same scale.

The *dealt* table is the one with an identification argument behind it: the opening hand is dealt at random, so how many of a rank you were dealt is randomly assigned and its coefficient is a causal effect rather than a correlation. The *unlock* table is what you were still holding, which you chose, and it is descriptive.

| rank | power | 32c-24h-best@256 |
|---|---|---:|
| A | Action | +1.27 ± 0.08 |
| 2 | View | -2.59 ± 0.06 |
| 3 | Trap | -0.02 ± 0.07 |
| 4 | Foresight | -1.79 ± 0.08 |
| 5 | Flip | -1.14 ± 0.08 |
| 6 | Freeze | -2.36 ± 0.08 |
| 7 | Heal All | +3.03 ± 0.12 |
| 8 | Retaliate | +3.18 ± 0.10 |
| 9 | Nimble | +0.12 ± 0.09 |
| 10 | Twinstrike | +0.17 ± 0.07 |
| J | Taunt | +2.14 ± 0.11 |
| Q | Move | +0.45 ± 0.13 |
| K | Empower | -2.44 ± 0.09 |

*`duel52 card-value`: holding the position fixed, what is this card worth in hand rather than an average card, in win-probability points? Each column is that checkpoint's own value head.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | +6.12 ± 4.84 | +1.73 ± 8.49 | +3.37 ± 9.42 | -10.48 ± 49.84 | +2.29 ± 11.99 |
| 2 | View | -0.83 ± 4.50 | -0.09 ± 8.09 | +4.50 ± 9.34 | -5.53 ± 23.88 | +5.81 ± 12.30 |
| 3 | Trap | +0.13 ± 5.32 | +2.10 ± 8.24 | +4.27 ± 11.01 | -34.54 ± 61.09 | -0.73 ± 17.52 |
| 4 | Foresight | -2.79 ± 4.76 | +3.84 ± 8.05 | +0.97 ± 7.96 | +28.81 ± 79.47 | -9.47 ± 10.98 |
| 5 | Flip | -4.24 ± 5.13 | -5.87 ± 7.87 | -4.03 ± 8.67 | -12.89 ± 44.96 | -9.73 ± 11.47 |
| 6 | Freeze | -7.64 ± 5.31 | -6.95 ± 7.54 | +4.17 ± 8.88 | +15.14 ± 72.86 | -19.17 ± 12.10 |
| 7 | Heal All | +8.18 ± 4.56 | +6.41 ± 9.47 | +7.41 ± 10.24 | +23.91 ± 39.54 | +15.91 ± 14.53 |
| 8 | Retaliate | +4.48 ± 5.35 | +3.08 ± 7.89 | -5.69 ± 8.81 | -17.46 ± 106.60 | +0.51 ± 8.90 |
| 9 | Nimble | +0.59 ± 5.95 | +5.92 ± 9.12 | -4.79 ± 9.47 | +4.60 ± 41.42 | -2.90 ± 11.53 |
| 10 | Twinstrike | -4.47 ± 5.31 | +0.74 ± 7.75 | +1.27 ± 8.89 | -24.95 ± 73.17 | +17.84 ± 11.45 |
| J | Taunt | +4.65 ± 5.25 | -0.08 ± 9.63 | +3.68 ± 9.65 | +38.07 ± 36.63 | +1.04 ± 14.83 |
| Q | Move | -1.35 ± 5.39 | -1.40 ± 9.08 | -9.23 ± 10.91 | -14.48 ± 45.18 | +2.68 ± 15.96 |
| K | Empower | -2.81 ± 4.61 | -9.44 ± 6.68 | -5.90 ± 9.15 | +9.78 ± 50.92 | -4.08 ± 13.60 |

***Dealt.** A logistic fit of the result on how many more of each rank you were dealt than your opponent, relative to an average card, in win-probability points. The opening hand is dealt at random, so this is a randomised comparison rather than a correlation — it is the closest thing here to an experiment.*

| rank | power | 32c-24h-best@256 | rebel-baseline | rebel-d1k16-10h | rebel-depth2 | rebel-k32 |
|---|---|---:|---:|---:|---:|---:|
| A | Action | -1.61 ± 11.10 | +1.08 ± 12.85 | +4.48 ± 13.14 | -185.20 ± 249.63 | -6.71 ± 12.34 |
| 2 | View | -0.63 ± 5.74 | -5.43 ± 12.08 | -5.62 ± 10.25 | +376.09 ± 188.73 | -6.48 ± 20.87 |
| 3 | Trap | +2.16 ± 6.18 | -3.89 ± 11.68 | -9.62 ± 12.67 | -341.65 ± 350.66 | -13.38 ± 18.12 |
| 4 | Foresight | -0.11 ± 4.90 | +1.42 ± 8.25 | -5.29 ± 9.28 | +265.73 ± 235.29 | -8.16 ± 18.61 |
| 5 | Flip | -3.09 ± 5.46 | -3.68 ± 11.64 | +3.39 ± 10.51 | +411.57 ± 372.84 | +37.36 ± 24.93 |
| 6 | Freeze | -2.53 ± 4.61 | +4.95 ± 7.69 | +8.79 ± 8.91 | +181.63 ± 104.79 | +8.59 ± 13.36 |
| 7 | Heal All | -6.52 ± 6.21 | -5.32 ± 9.45 | -4.72 ± 10.22 | -877.75 ± 673.04 | -6.00 ± 10.74 |
| 8 | Retaliate | +12.17 ± 11.72 | +4.90 ± 9.62 | +12.83 ± 12.88 | -202.83 ± 148.43 | -1.26 ± 9.88 |
| 9 | Nimble | -2.82 ± 7.94 | +2.02 ± 8.63 | -4.57 ± 11.06 | -258.36 ± 141.40 | -17.33 ± 16.29 |
| 10 | Twinstrike | -5.71 ± 4.78 | +9.10 ± 9.82 | -2.10 ± 9.20 | +46.10 ± 119.01 | -12.44 ± 11.43 |
| J | Taunt | +5.92 ± 14.19 | -11.32 ± 16.41 | +2.11 ± 23.62 | +544.58 ± 485.67 | +20.05 ± 19.70 |
| Q | Move | +1.73 ± 5.40 | +8.15 ± 7.35 | +3.42 ± 8.54 | +91.11 ± 68.20 | +15.25 ± 10.65 |
| K | Empower | +1.04 ± 4.69 | -1.98 ± 7.35 | -3.11 ± 8.85 | -51.02 ± 87.22 | -9.48 ± 16.49 |

***Held at the unlock.** The same fit on the hand held when the piles emptied. Descriptive rather than randomised: you chose what to still be holding, so a card that gets kept in positions that are already won looks good for that reason.*

*The 2 figures are in [`rebel-sweep.html`](rebel-sweep.html#what-a-card-is-worth).*
