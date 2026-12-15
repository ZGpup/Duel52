# Duel 52 Findings

What we have actually learned about the game. **This file is the point of the project**; the
engine and the agents are the instrument that produced it.

Everything here is measured on the trained agents. The five hand-written agents that
came before them (random, greedy, flat Monte Carlo, PIMC, information set MCTS) were the Elo
benchmark for two phases and are no longer competitive enough to say anything about the game;
what they measured is in `archive/FINDINGS.md`. `random` still appears in tables below, for one
reason only: several of these statistics have no absolute scale, and a number like "lane
concentration 0.907" means nothing without knowing that uniform play scores 0.777.

## How to read this file

Every finding carries the config, the agent, the seed range, the sample size, and a confidence
interval. A number without reproducible provenance is not a finding.

**Units.** Every game length here is counted in **turns**: one player's turn of three actions.
The code and config keys call this a "ply" for historical reasons (`GameState::ply`,
`max_plies`, `stalemate_quiet_plies`), and those names are frozen because they are written
verbatim into every game record. When a table says "mean plies 47.6", read "47.6 turns".

**Numbering is inherited.** Findings keep the identifiers they were published under, because
code comments and checkpoint notes cite them. The gaps (F1.x, F2.x, most of F3.x) are the
Phase 1 and Phase 2 results and the build history of the training loop, all of which are in
`archive/FINDINGS.md`.

**Two standing traps, both of which have caught this file before.**

- **Size the experiment before running it, not after reading it.**
- **A null from an agent that cannot do the thing is not a null about the game.** This has
  happened twice, and both times the "finding" was about the agents.

---

## The scale

Elo here is an internal coordinate. Every agent on it was written for this project, so a
rating is a distance between two of our own agents and never an absolute.

**The floor is `split-az-third`, the first trained agent**, and the ladder was re-anchored on it on
2026-09-05. Refitted 2026-09-09 with `split-az-seventh` added — six pairings, `split`,
`encoding_slots = 21`, 400 games per pairing, seeds from 1:

| agent | Elo | +/- | expected vs. anchor |
|---|---:|---:|---:|
| `netmcts:split-az-seventh@256` | **+360** | 13 | 0.888 |
| `netmcts:split-az-fifth@256` | +161 | 11 | 0.717 |
| `netmcts:split-az-fourth@256` | +96 | 11 | 0.634 |
| `netmcts:split-az-third@256` | 0 | 0 | 0.500 |

⚠️ **split-az-fifth and split-az-fourth moved by +4 and +5 from the three-agent fit** (+157, +91). Nothing about
those agents changed: a Bradley–Terry fit is over the whole table at once, so adding a fourth
agent re-conditions every rating. Quote a rating with the fit it came from, and never mix rows
across two fits.

**The last step, two ways.** The fit puts `split-az-seventh − split-az-fifth` at +199; measured directly at
400 games it is **+167** (0.7238 ± 0.0436, W288 L109 D3). +199 lies inside the head-to-head
interval, so they agree — but they are different estimators. The direct number is the better
statement about *those two agents*; the fit is the better statement about the scale.

⚠️ **`split-az-32c24h` is not on this scale yet.** It is measured head-to-head only, at +190 over
`split-az-seventh` (F4.9). Do not add that to split-az-seventh's +360: a Bradley–Terry fit is over the whole
table at once, so putting it on the scale re-conditions every rating here — which is the same
warning as the +4/+5 above, and it will be larger, because this agent sits further from the
anchor than any existing row. Putting it on costs a `ladder` run with five agents, ten
pairings, and it has not been done.

```bash
./target/release/duel52 ladder --games 400 --seed 1 --variant split \
  --encoding-slots 21 --stalemate-value 0.0 \
  --anchor netmcts:runs/third/checkpoints/gen016.d52nn@256 \
  --agents netmcts:runs/third/checkpoints/gen016.d52nn@256,\
netmcts:runs/fourth/checkpoints/gen006.d52nn@256,\
netmcts:models/duel52-split-az-fifth.d52nn@256,\
netmcts:models/duel52-split-az-seventh.d52nn@256
```

### Why the floor moved (F4.2, extended)

The old ladder was anchored at `random` and carried the five hand-written rungs. It has
saturated completely. `split-az-fifth` beats `ismcts:800`, the strongest of them, **200 games to 0**,
and `split-az-fourth` already beat `greedy` and `pimc:8x1` at essentially 1.000. A rung that loses every
game carries no information about the winner, and the last full fit showed it: the top agent
came out at +1788 with a standard error of 58, against 13 to 15 for every hand-written rung.
A rating driven by a handful of losses is an extrapolation, and it was literal. Against
`ismcts:800` over 400 games, `split-az-fourth` lost **three**, and one game either way in that region
moves the implied rating by more than 100 Elo. The rung went from 28 games of signal to 3 in a
single training run, and then to 0.

Two consequences worth keeping:

- **Elo is not comparable across two fits.** Bradley-Terry pins the anchor at 0 and fits the
  rest to the whole graph, so pulling the top agent away stretches every rung beneath it. Every
  hand-written rung moved up 35 to 70 points between two successive fits without a line of code
  changing. Compare gaps over a common rung, never row to row. This trap has caught this
  project twice.
- **The fit smooths the pairings, and the direct matches disagree slightly.** Measured
  head-to-head with the sides swapped, `split-az-fifth` scores 0.7475 +/- 0.0426 on `split-az-third` and
  0.6162 +/- 0.0475 on `split-az-fourth`, against the ladder's 0.704 and 0.603. Same games, opposite
  seat assignment, so the two differ by which agent draws which RNG stream. The intervals
  overlap; the ladder's numbers are the ones to quote because they are one internally
  consistent run.

---

## What strong play looks like

Provenance for every table in this section: one self-play probe, 400 games per agent, seeds
from 1, `split`, `two_power = bottom`, `encoding_slots = 21`, 2026-09-05.

```bash
./target/release/duel52 probe --games 400 --seed 1 --markdown --variant split \
  --encoding-slots 21 --stalemate-value 0.0 --agents \
  netmcts:models/duel52-split-az-fifth.d52nn@256,netmcts:runs/third/checkpoints/gen016.d52nn@256,random
```

| agent | hand@unlock | won - lost | flip rate | lane conc | attack conc | mean turns | stuck/game | max lane |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **split-az-fifth@256** | **6.94** | **+1.13 ± 0.22** | **0.943** | **0.907** | 0.912 | 47.6 | 0.51 | 6 |
| split-az-third@256 | 6.55 | +1.00 ± 0.26 | 0.869 | 0.906 | 0.914 | 47.3 | 0.54 | 7 |
| random *(scale only)* | 2.36 | -0.09 ± 0.24 | 0.678 | 0.777 | 0.869 | 39.8 | 0.25 | 17 |

### The game is two games joined at a seam both players can see coming

A lane cannot be won until **all** of three things are true: the opponent's side of the lane is
empty, every draw pile is empty, and the opponent's hand is empty. The first two of those make
the entire draw phase unwinnable. Nothing can be decided, and nothing can be lost.

**The seam is at a fixed turn and both players can compute it from the deal.** Each player
draws exactly one card per turn while their pile is non-empty, and the only power that touches
the pile (the 2's View) draws one and bottoms one for no net change. Thirteen pile cards is
therefore thirteen turns of drawing, whatever anyone does. Games run about 47 turns, so roughly
the first half is positioning and the second half is the entire game.

Every player begins with 26 cards: 3 to base, 5 to the opening hand, 5 removed unseen, and 13
to the personal pile. **18 cards pass through a hand over a whole game**, and the last of them
is drawn at the seam.

### 1. Strong play does not spend its hand

At the seam, out of those 18 cards:

| agent | cards in hand | share of its 18 |
|---|---:|---:|
| **split-az-fifth** | **6.94** | **39%** |
| split-az-third | 6.55 | 36% |
| random | 2.36 | 13% |

The trained agents are the only players measured in this project that finish a game with cards
unplayed. Every hand-written agent plays 18.0 of its 18.

**Inside their own games, the side holding more at the seam is the side that wins.** split-az-fifth
shows a +1.13 ± 0.22 card gap between the games it won and the games it lost; split-az-third shows
+1.00 ± 0.26; `random` shows -0.09 ± 0.24. The head-to-head ladder reproduces the same gap in
all six agent-sides, ranging +0.81 to +1.06, every one of them clearing its own interval.

The mechanism is in the win condition. The third requirement for a lane win is *the opponent's
hand is empty*. So at the seam:

- The player whose hand is **empty** can be scored against. Their opponent's third condition is
  satisfied, permanently.
- The player still **holding cards** cannot be scored against at all, until the hand runs out.

That is not a defensive resource. It is a one-sided scoring window, and it opens the moment one
player's hand empties before the other's. The limit is that a held card is a wasting asset:
actions are mandatory, so the window lasts only as long as there are flips, attacks and pairs
to spend actions on instead. That is consistent with the other statistic in the table, since
the trained agents flip far more than anything else.

**This is correlational.** Holding cards may win games, or a winning position may simply be one
that never forces you to commit cards. Two experiments in `PLAN.md` separate them, and until
one lands this stays supported rather than confirmed.

### 2. Strong play flips almost everything

A face-down card is a blank 2 HP body whatever its rank. Concealment buys exactly one thing,
that the opponent does not know the rank, and it costs the whole of the card's power.

The verdict is close to unanimous, and it has hardened with each agent. Fraction of each rank
played from hand that was then turned face up:

| agent | A | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | J | Q | K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **split-az-fifth** | 0.99 | 0.89 | **0.69** | 0.91 | 0.97 | 0.94 | 0.98 | 0.99 | 0.99 | 0.98 | 1.00 | 0.94 | 0.95 |
| split-az-third | 0.94 | 0.71 | **0.59** | 0.80 | 0.92 | 0.90 | 0.91 | 0.97 | 0.90 | 0.94 | 0.97 | 0.87 | 0.86 |
| random | 0.68 | 0.66 | 0.67 | 0.65 | 0.71 | 0.67 | 0.64 | 0.71 | 0.69 | 0.68 | 0.68 | 0.67 | 0.69 |

split-az-fifth flips **twelve of thirteen ranks at 0.89 or above**, and the exception is the one card
whose power requires darkness: the 3's Trap fires only if it is killed face-down. The stronger
agent flips more than the weaker one on every single rank.

So the useful statement is not "information is worth less than tempo". It is that **there is no
general information/tempo trade in Duel 52.** Hiding a card is simply bad, with exactly one
rank-specific exception, and that exception exists because a power is conditioned on hiddenness
rather than because hiddenness is worth anything. A player looking for edges in concealment is
looking in a place the strongest available agent says is empty.

### 3. Strong play concentrates on two lanes

| | lane concentration | attack concentration |
|---|---:|---:|
| split-az-fifth | 0.907 | 0.912 |
| split-az-third | 0.906 | 0.914 |
| random *(the scale)* | 0.777 | 0.869 |

You need two lanes, not three, and the trained agents put 0.90 of their plays into their
busiest two. No hand-written agent ever exceeded the random baseline at all; the two that used
a hand-written evaluation concentrated *less* than random.

**The statistic is the wrong one and the result should not be called yet.** Lane share over a
whole game averages across the draw phase, where nothing can be won and committing costs
nothing. The measurement that would settle this is lane share restricted to post-seam turns,
and nothing collects it. It is the cheapest open item in `PLAN.md`.

Note also that the two trained agents are indistinguishable here, 0.907 against 0.906, while
they differ by 157 Elo. Whatever separates them, it is not lane commitment.

### 4. Constant powers get flipped first, one-shots last

Mean turn on which each rank is turned face up, ranks sorted by split-az-fifth's timing:

| rank | power | type | split-az-fifth | split-az-third |
|---|---|---|---:|---:|
| 8 | Retaliate | constant | **11.8** | 12.0 |
| J | Taunt | constant | **12.2** | 14.2 |
| A | Action | one-shot | 14.0 | 17.8 |
| 9 | Nimble | constant | **15.8** | 21.5 |
| 10 | Twinstrike | constant | **19.1** | 23.7 |
| 7 | Heal All | one-shot | 19.4 | 20.8 |
| 2 | View | one-shot | 22.1 | 20.7 |
| 4 | Foresight | one-shot | 24.4 | 20.1 |
| K | Empower | one-shot | 24.4 | 27.2 |
| 5 | Flip | one-shot | 25.8 | 21.5 |
| 6 | Freeze | one-shot | 33.4 | 29.3 |
| Q | Move | one-shot | 35.3 | 33.6 |
| 3 | Trap | condition | **36.0** | 34.5 |

`random` spans 1.8 turns and is flat by construction. split-az-third spans 22.5 turns and split-az-fifth spans
**24.2**, so the effect sharpens with strength.

**All four constant powers are in split-az-fifth's earliest five, and the only one-shot among them is
the Ace, which buys an action.** Everything else the agent holds. The 3 is last and least
flipped.

This is cleaner than the same curve on split-az-third, where the 9 and the 10 sat ninth and tenth,
mixed in among one-shots. The stronger agent has sorted the ranks by a rule that can be stated
in one line: **a constant power is wasted every turn it spends face-down, so flip it as soon as
it is played; a one-shot is spent when you flip it, so hold it until it pays.** The 3 inverts
the rule because its power only works face-down.

**This is flip timing, not card value.** Nothing here says the Jack is the strongest card or
the 4 is the weakest. A value table is a separate measurement and it does not exist yet.

### 5. First-player advantage is zero

Self-play, first player's score:

| agent | P0 score (95% CI) |
|---|---|
| split-az-fifth | 0.5363 ± 0.0689 |
| split-az-third | 0.5062 ± 0.0692 |
| random | 0.5075 ± 0.0689 |

The first player takes one fewer action on turn one, which could have gone either way. Both
trained agents cover even, and so does uniform play. At 400 games the interval is +/- 0.069,
which is wide; a 1,000-game run on split-az-third previously gave 0.5380 ± 0.0435, also covering even.

This is the best-supported result in the file and the only balance question close to answered.
It is answered for `split` only.

### 6. One anomaly, unexplained

The trained agents are left with nothing to do about twice as often as uniform play: 0.51 and
0.54 stuck turns per game against 0.25. A stuck turn is one that ended with action allowance
unspent, which since actions became mandatory means the legal action list genuinely went empty.

This is the opposite of what the hoarding result predicts. An agent holding seven cards should
always have a card to play, and playing one is an action.

It is flagged rather than explained. It is the only statistic in the table where the strongest
agent looks worse than `random`, and that is the shape a residual bug takes.

---

## Hypotheses

Written from reading the rules, before any data.

| | verdict |
|---|---|
| H1: the draw phase is entirely positional | **Supported.** Strong play accumulates through it rather than trading |
| H2: hand size at pile-empty is the primary resource | **Supported, not confirmed.** +1.13 ± 0.22 within-agent, mechanism in the win condition, causation open |
| H3: optimal play concentrates on two lanes | **Reopened.** 0.907 against a 0.777 baseline, but measured on the wrong window |
| H4: information is worth less than tempo | **Supported, framing corrected.** There is no general trade; hiding is just bad |
| H5: the Jack is the strongest card | **Open.** Flipped second-earliest of thirteen, which is not the same claim |
| H6: the 7 scales with board commitment | **Open.** Flipped mid-table; the variance half needs card values |
| H7: the King is a combo enabler | **Open.** Flipped late, which is consistent with "arrange the lane first" and with much else |
| H8: first-player advantage is small | **Confirmed, and it is zero.** On `split` |

Three of the eight are waiting on the same missing measurement, a per-rank value table, and a
fourth is waiting on a windowed version of a statistic that already exists. Neither needs a
stronger agent.

**H5, H6 and H7 all illustrate the same trap.** Flip priority is not card value. A face-down
card is a blank 2 HP body, so all of a Jack's value arrives on the flip, which is a good reason
to flip it early and no reason at all to think it is the best card. This file has been careful
about that distinction since the first flip-timing curve and should stay careful.

---

## What the training runs established

These are findings about the instrument rather than the game, kept because they decide what to
do next.

### F9.2: ten hours of ReBeL reach 0.43 against `split-az-32c24h@256`, and it still hides its cards twice as long

`configs/rebel/duel52-d1k16-8h.toml`: F9.1's `baseline` resumed from epoch 79 and trained for 8
more hours on 2026-12-13 (10 h in all, epoch 430, ~3.65M solves), depth 1, K = 16, `seed = 1`,
8 actor processes on a 10-core M5. Learner settings unchanged; only the actor count and the
match sizes moved. Matches are seat-paired on deals from seed `700000001`, opponent SHA-256
`59f1fa48…28fecf`.

**The final checkpoint scores 0.431 ± 0.049** (W171 L226 D3, 400 games), against `baseline`'s
0.290 ± 0.081 over 100. Every checkpoint match, 100 games on the same deals as `baseline`'s final,
scored above 0.290: 0.35, 0.36, 0.31, 0.39, 0.43, 0.33, 0.41, 0.45, 0.47, 0.45, 0.46, 0.48 at
epochs 90 to 420. ⚠️ The final checkpoint itself scored only 0.370 on those 100 deals, +0.080 ±
0.112 over `baseline`, and 0.452 on the other 300. The gain rests on the run of checkpoints and
the larger match, not on that one pairing. Scores are flat from about epoch 300 to within this
noise, so a plateau is possible and not established.

**Search budget on both sides** (same weights, 400 games a cell, same deals):

| ReBeL \ AlphaZero | @64 | @256 | @1024 |
|---|---:|---:|---:|
| K = 8 | 0.446 ± 0.047 | 0.451 ± 0.045 | 0.306 ± 0.042 |
| K = 16 (trained) | 0.499 ± 0.048 | 0.431 ± 0.049 | 0.311 ± 0.046 |
| K = 32 | 0.504 ± 0.045 | 0.446 ± 0.047 | 0.347 ± 0.045 |

- AlphaZero gains from simulations: @256 → @1024 costs ReBeL 0.121 ± 0.036, pooled over K.
- **No gain from K is established**: K = 8 → 32 is +0.031 ± 0.038 pooled, for a solve 7x dearer
  (0.025 s → 0.17 s). F9.1's poor `k32` run was about training data, not test-time K.
- K = 16 and @256 cost about the same time per game (~4.4 s a side, estimated from the match
  timings), so 0.431 is also roughly the equal-time score.
- **Witness bound**: this ReBeL's exploitability is at least 0.38 at K = 16 (0.285 at the
  interval's lower end), from the @1024 cell.

**The engine reproduces it.** Epoch 430 ships as `models/duel52-split-rebel-10h.d52nn`. Played by the
Rust search on the same 400 deals (`duel52 match --seed 700000001`) it scores **0.429 ± 0.048**
(W171 L228 D1) against `split-az-32c24h@256`, where the Python search scored 0.431.

**Concealment survives parity.** F9.1 left open whether ReBeL's longer hiding was only a weaker
agent's habit. Pooled over 3,600 games it keeps a flipped card face-down for 1.06 of its own turns
against AlphaZero's 0.48, and 23% of its played cards are hidden at turn start against 13%. Both
are significant in all nine cells, in ReBeL's 1,483 wins (1.02 against 0.53), in its self-play
(0.99 against AlphaZero's 0.53), and at K = 16 against @64, where the score is 0.499 and there is no
scoreline to confound it. Neither moves with K or the opponent's budget. It also declares 0.46
pairs a game against 0.09, now significant in its wins too. ⚠️ This is a difference between two
agents, **not evidence that hiding is right**: ReBeL hides slightly *less* in its wins than in its
losses, and no ablation has been run.

**Withdrawn**: the 2-hour notes' observation that ReBeL peeks mostly at its own cards (29% at the
opponent's). At 10 hours it is 71%, against AlphaZero's 67%.

```bash
mkdir -p runs/rebel-d1k16-10h && cp runs/rebel-sweep/baseline/{state.pt,log.jsonl} runs/rebel-d1k16-10h/
.venv/bin/python -m duel52.rebel run --config configs/rebel/duel52-d1k16-8h.toml \
    --run-dir runs/rebel-d1k16-10h --resume                                        # 8 h
.venv/bin/python -m duel52.rebel.grid --run-dir runs/rebel-d1k16-10h               # 1.8 h
```

### F9.1: two hours of ReBeL reach 0.29 against `split-az-32c24h@256`, and data beat search per decision

`PLAN.md` item 9, branch `rebel`. `configs/rebel/sweep.toml` on `configs/rebel/duel52_sp.toml`:
canonical split rules, `encoding_slots = 21`, `seed = 1`, value net warm-started from
`split-az-32c24h` (lane `128 × 6`, belief projections zero-initialised, so at epoch 0 it *is*
AlphaZero's value head), 64 linear-CFR iterations, uniform root beliefs over K² spliced worlds,
6 actor processes, **2 hours of training per run on the 8-core laptop**, 2026-12-12. Every match
is seat-paired on fixed deals from seed `700000001` (game g is deal `700000001 + g/2`, ReBeL in
seat `g % 2`), so every checkpoint and every run plays the same deals; the opponent file's
SHA-256 is in every match record (`59f1fa48…28fecf`, the shipped `best`).

| run | depth | K | s / search | examples trained on | final vs `split-az-32c24h@256` | first 40 games | first 60 games |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 1 | 16 | 0.07 | ~670,000 | **0.290 ± 0.081** (W28 L70 D2, 100 games) | **10.5 / 40** | **18 / 60** |
| `k32` | 1 | 32 | 0.22 | ~185,000 | 0.033 ± 0.045 (W2 L58, 60) | 2 / 40 | 2 / 60 |
| `depth2` | 2 | 16 | 1.85 | ~22,000 | 0.000 (W0 L40, 40) | 0 / 40 | — |

`baseline`'s checkpoint scores (32 games each) were 0.00 → 0.03 → 0.06 → 0.13 → 0.22 → 0.27 →
0.27 → 0.11 at epochs 0–70; epoch 40 against epoch 0 is p ≈ 0.005 (one-sided Fisher), and the
epoch 70 dip is inside the 32-game noise — the 100-game final sits back at 0.29. Against
`ismcts:200` every run scored 0.75–0.94 at epoch 0 and ~1.00 from epoch 10 on, so that
yardstick saturated almost at once and the AlphaZero match is the only one that still measures.

**What the sweep says, and it is about this budget rather than about depth or K.** On identical
deals `baseline` beats both others decisively (18/60 against 2/60; 10.5/40 against 0/40), but
measured at *equal training data* the three look alike: `baseline` at ~180,000 examples (epoch
20) scored 0.06, where `k32` finished at 0.03 with ~185,000; at ~20,000 examples `baseline`
had not won a game, and neither did `depth2`. Within two laptop hours the PBS value net is
data-starved, so a 3× or 25× dearer search costs more in examples than it returns in lookahead.
⚠️ **This does not say depth or K is worthless** — that needs equal data, i.e. longer runs —
and depth 2 has a second suspect: the same 64 iterations over a tree ~20× larger, which may be
part of why it mixes at 37% of roots against 19% for both depth-1 runs (K = 32 did not move the
mixing rate, so it is the depth). Cross-evaluating `baseline`'s net at depth 2 and `depth2`'s
net at depth 1 would separate the two; nobody has run it.

**The net learns to use beliefs even though every root is uniform.** The belief projections
start at zero; their weight norms at the end are 8.8 / 10.5 (self / opponent) for `baseline`,
4.5 / 5.8 for `k32`, 2.2 / 2.9 for `depth2`, against 28 for `value1`. Beliefs *inside* a search
move with CFR's reach probabilities, and the leaf values come to depend on them, roughly in
proportion to the data seen. A norm is not a contribution; it shows the summaries are read,
not how much they change a decision.

**The witness bound** from the final match: ReBeL's exploitability is at least 0.42 (0.26 at the
interval's lower end). A 0.290 score says nothing about AlphaZero's.

**Style, from `analysis/rebel-sweep.md`** (self-play corpora: AlphaZero 600 games from seed 1,
ReBeL 200 / 40 / 120 from seed `900000001`). `baseline`'s game shape is AlphaZero's — 46.7 mean
turns against 46.5, first-player score 0.50 — but it keeps more cards hidden and pairs far
more: 10.2% of its played cards are killed face-down against 5.9%, and it declares 0.32 pairs
per player-game against 0.10. `depth2`, the weakest, departs furthest on every count (42.2
turns, 16.9% killed face-down, 0.96 pairs, 4.5 cards at the unlock against 6.5). ⚠️ The
standing trap applies: these are differences between a weaker agent and a stronger one, and
must not be read as ReBeL "discovering" concealment or pairs until a ReBeL agent at least
matches AlphaZero.

**Head to head, one trait passes every style check** (`analysis/rebel-vs-alphazero.md`, from
the recorded final matches; `python -m duel52.rebel h2h`). In the same 100 games, ReBeL keeps
a played card face-down **1.15** of its own turns before flipping it against AlphaZero's
**0.48**, and has 26% of its played cards hidden at the start of its turn against 13%. It does
the same in its own self-play (1.15, 25%) while AlphaZero's side matches AlphaZero's self-play
(0.53, 14%). It holds in the 28 games ReBeL **won** (0.90 against 0.59), so it is not what
losing looks like, and it is already present at **epoch 0**, where ReBeL searches with
AlphaZero's own value function — so it comes from the hidden-information search, not from
training. The gap is largest for the 3 (Trap: 4.7 turns against 2.1), 2, 5 and 4, and nil for
the 8, 6, 9 and Q. Provisional on a ReBeL that still loses 0.29; whether concealment is *why*
it wins its games needs an ablation.

```bash
.venv/bin/python -m duel52.rebel sweep --sweep configs/rebel/sweep.toml    # ~7.0 h
.venv/bin/python -m duel52.rebel summary --sweep-dir runs/rebel-sweep
```

### F9.3: ReBeL plays any ruleset, from a `.d52nn`, and the Rust search is the Python one

`PLAN.md` item 9, branch `rebel-rust`, 2026-12-13. Two changes, which together make a ReBeL
net an agent like any other: `rebel:<path>` in `play`, `match`, `ladder`, `analyze`,
`sandbox` and `--hint`.

**The search is ported to Rust** (`engine/src/rebel.rs`), and the trainer exports its value
net as a `.d52nn` (`learner=rebel`, the two belief projections appended, and the search it
was trained with in `rebel_search=`). The Python solver stays for training. They are held
together by `py/tests/test_rebel_parity.py`: identical roots, the **tree equal index for
index**, and CFR's strategies and root values compared on canonical, base and `two-choose`,
both trunks, depths 1 and 2. Root values agree to ~1e-7. Strategies agree to 2e-4 at 12
iterations but drift apart with more. That drift is CFR rather than the port: perturbing
Python's *own* leaf values by 1e-7 moves its σ at iteration 64 by up to 0.06, the same as the
Rust/Python gap there, because regret matching divides near-zero regrets by their sum.

Speed, one solve, K = 16, 64 iterations, the shipped lane `128 × 6`, 8-core laptop:

| position | worlds | leaf rows | Python (torch, 8 threads) | Rust, 1 thread | Rust, 8 threads |
|---|---:|---:|---:|---:|---:|
| 30 random actions in, depth 1 | 4,992 | 1,880 | 0.11 s | 0.13 s | 0.06 s |
| 60 in, depth 1 | 4,976 | 871 | 0.08 s | 0.09 s | 0.05 s |
| 60 in, depth 2 | 77,424 | 15,888 | **0.69 s** | 1.72 s | 0.96 s |

At depth 1 Rust is the faster of the two. At depth 2 the leaf embedding dominates, and torch's
BLAS beats the engine's kernels. That costs play nothing at the sweep's depth, and is the place
to look if depth 2 becomes the setting.

**The shared deck needed a different root, not a different algorithm.** ReBeL's only
split-deck assumption was in sampling: it pairs every one of the actor's K hypotheses with
every one of the opponent's, which needs the two halves to be independent. In the split
variants they are, since each player's hidden cards come from their own colour deck. In
`base` they draw on one deck. `GameState::splice_world` keeps a pair only when the deck can
hold both halves, deals the cards neither half places from what is left, and weights the
world so the grid estimates the uniform distribution over consistent worlds; the split case is
the same formula with a constant weight. The actor's true information set is always one of
the worlds. Measured at K = 16 over 40 base positions reached by random play:

| stage | positions | pairs kept, of K² | effective sample size / kept |
|---|---:|---:|---:|
| < 30 actions in | 9 | 0.91 | 0.60 |
| 30–70 | 9 | 0.61 | 0.46 |
| 70–120 | 22 | 0.43 | 0.63 |
| all | 40 | 0.58 (min 0.15) | 0.58 (min 0.22) |

So a late base root carries roughly a quarter of the effective worlds of a split root at the
same K. ⚠️ [ASSUMED] The weight is exact for the actor's hypotheses and approximate for the
opponent's, which are drawn from the actor's view and not the public one. What that biases
**has not been measured**. On a ruleset that small (Leduc), an exact `propagate` root would
price it.

Smoke checks, not findings: an *untrained* export (the AlphaZero value head with zero belief
projections) scores 19/20 against `random` on canonical rules and 20/20 on `base`, at
`k:4,iters:16`. `rebel_plays_every_registered_ruleset` plays every file in `configs/rules/`
from both seats, and ReBeL is in `phase2_no_agent_reads_hidden_information`'s roster.

```bash
.venv/bin/python -m duel52.rebel export --run-dir runs/rebel-sweep/baseline     # → ckpt/epochN.d52nn
./target/release/duel52 match --a rebel:runs/rebel-sweep/baseline/ckpt/epoch70.d52nn \
    --b netmcts:models/duel52-split-az-32c24h.d52nn@256 --games 100
.venv/bin/python -m pytest py/tests/test_rebel_parity.py -q
```

### F9.4: three hours of ReBeL on `base` draw level with AlphaZero at 256 sims; on `traps` they reach 0.31

`PLAN.md` item 9, open question 4, branch `rebel-rust`, 2026-12-13, on a 12-core Apple M6
laptop. F9.1's `baseline` recipe (depth 1, K = 16, 64 linear-CFR iterations, `encoding_slots
= 21`), each run warm-started from the AlphaZero checkpoint of its own ruleset and measured
against that checkpoint. `configs/rebel/base-3h.toml` (`seed = 32`, **4 actors**) on
`configs/rules/base.toml` from `base-az-32c24h`; `configs/rebel/traps-3h.toml` (`seed = 33`,
**8 actors**, the machine to itself for its last ~2 h) on `two-blast-four-bomb` from
`traps-az-32c24h`. 3 hours of training each.

| run | epochs | solves (examples) | self-play games | final, 100 games vs own AZ@256 |
|---|---:|---:|---:|---:|
| `rebel-base-3h` | 100 | 602,336 | 4,296 | **0.535 ± 0.093** (W53 L46 D1) |
| `rebel-traps-3h` | 144 | 1,057,536 | 7,880 | 0.320 ± 0.092 (W32 L68) |

The finals are the trainer's own match (Python harness, seat-paired deals from `700000001`).
Checkpoint curves, 32 games each: base 0.03 → 0.16 → 0.13 → 0.16 → 0.28 → 0.41 → 0.38 →
0.16 → 0.45 → 0.31 → 0.48 at epochs 0–100; traps 0.03 → 0.19 → 0.19 → 0.22 → 0.25 → 0.19 →
0.25 → 0.25 → 0.09 → 0.13 → 0.34 → 0.30 → 0.20 → 0.30 at epochs 0–130. Traps plateaued by
epoch ~40 with nearly twice base's data. Replayed over 100 games in the engine (`duel52 match
--seed 700000001`), traps' epochs 60 / 100 / 110 / 144 score 0.28 / 0.30 / 0.29 / 0.31, so no
earlier checkpoint was better.

**Against more AlphaZero search, ReBeL held fixed** (100 games each, `duel52 match --seed
700000001 --threads 6`, the same deals at every budget, ReBeL at the search it trained with):

| AlphaZero sims | `rebel-base-3h` epoch 100 | `rebel-traps-3h` epoch 144 |
|---:|---:|---:|
| 256 | 0.47 ± 0.10 | 0.31 ± 0.09 |
| 512 | 0.29 ± 0.09 | 0.28 ± 0.09 |
| 1024 | 0.33 ± 0.09 | 0.26 ± 0.09 |
| 2048 | 0.29 ± 0.09 | **0.18 ± 0.08** |

On base, AlphaZero's search from 256 to 512 is worth about 0.18. Past 512 the base score is
flat within noise. On traps the score falls slowly and steadily, and only 2048 sits clearly
below 256. The engine's 0.47 at 256 agrees with the trainer's 0.535 within their intervals.

What this does and does not say:

- **ReBeL on `base` is competitive with `base-az-32c24h` at equal-ish compute after three
  laptop hours**, where F9.1's split run reached 0.29 in two. That is the first ReBeL agent to
  draw level with an AlphaZero checkpoint here. ⚠️ The base AlphaZero agent may simply be
  weaker on its own rules than `split-az-32c24h` is on split, so this is not evidence that
  ReBeL suits the shared deck better. Read it as "level at 256", nothing more.
- ⚠️ **"Equal" is in sims, not seconds.** ReBeL's search is fixed at depth 1 / K = 16 / 64
  iterations. No ReBeL budget was swept, so the table measures AlphaZero's scaling against a
  fixed opponent, not the two methods' scaling against each other.
- **Traps is the harder ruleset for this recipe, and data is not what limits it.** It had
  1.8× base's examples and stalled at ~0.3 from epoch 40. A depth-1 solve sees one decision of
  lookahead, and three trap ranks instead of one make a face-down card's value depend on
  attacks that land later than that. [ASSUMED] that is the reason. Depth 2 on traps is the test.
- The witness bounds: base's final implies nothing about ReBeL (ε(AZ) ≥ 0.07, lower end 0).
  Traps implies ε(ReBeL) ≥ 0.36.

Analysis corpora (200 ReBeL self-play games each, from `900000001`) are in
`analysis/rebel-base-3h` and `analysis/rebel-traps-3h`. Those documents have no AlphaZero
column yet.

```bash
.venv/bin/python -m duel52.rebel run --config configs/rebel/base-3h.toml  --run-dir runs/rebel-base-3h
.venv/bin/python -m duel52.rebel run --config configs/rebel/traps-3h.toml --run-dir runs/rebel-traps-3h
./target/release/duel52 match --config configs/rules/base.toml \
    --a rebel:runs/rebel-base-3h/ckpt/epoch100.d52nn \
    --b netmcts:models/duel52-base-az-32c24h.d52nn@512 --games 100 --seed 700000001 --threads 6
```

### F4.9: rented cores bought +190 Elo, and the run confounded depth with compute

`configs/train-24h-32c.toml`, split, `encoding_slots = 21`, `run.seed = 30000000`, **24 hours
on 32 rented cores**, from a random init. The network is lane-equivariant `128 × 6` — 604,005
parameters, twice the depth of every checkpoint before it. It shipped as
`models/duel52-split-az-32c24h.d52nn` and `…-gen039.d52nn`.

**The result, 400 games at equal simulations, seeds from 1:**

| | score | record | Elo |
|---|---:|---|---:|
| `split-az-32c24h@256` vs `split-az-seventh@256` | **0.7488 ± 0.0424** | W299 L100 D1 | **+190** |

```bash
./target/release/duel52 match --games 400 --seed 1 --encoding-slots 21 \
    --a netmcts:models/duel52-split-az-32c24h.d52nn@256 \
    --b netmcts:models/duel52-split-az-seventh.d52nn@256
```

**This is the largest single jump the project has measured** — the whole flat lineage was +189
across three runs (F4.1, F4.5) and the lane architecture's own step was +167 (F4.8). It settles
`PLAN.md` item 7's question, which was only ever whether rented cores produce something a
laptop could not.

⚠️ **It does not settle what the depth was worth, and the run cannot be asked.** Four times the
cores and twice the trunk depth moved together, so +190 is the *joint* effect and does not
decompose. The config is explicit that the fork was close: a `128 × 3` warm start from split-az-seventh
would have had 55% more games and a +167 head start, and it might have won. Reading this as
"depth is what mattered" is exactly the inference the measurement does not support — the same
shape of error as F4.4's, where better weights were credited with something search did.

⚠️ **The run's own log never came back from the box**, so the internal diagnostics this run was
built to produce — the held-out value MSE from generation 10, the gate's promotion rate, the
panel's slope — were not read and cannot be. `PLAN.md` item 7 wanted the value curve looked at
hardest of all; that did not happen. The lesson is procedural and cheap: `runs/<name>/log.jsonl`
is 20 KB and is the entire provenance of a rented run. Copy it back with the checkpoints.

**What the checkpoints still prove on their own**, since they are all that survived: the trunk
shape and both layout hashes from the header, that generation 39 was reached, and — because
`best` and `gen039` have different SHA-256s — that the best-ever checkpoint predates the last
generation, which is the ordinary case at a 0.52 gate threshold.

### F4.8: the lane network passes split-az-fifth by +167 Elo, in one seven-hour sitting

`runs/seventh`, `configs/train-7h.toml`, split, `encoding_slots = 21`, `run.seed = 6000000`
so the games span seeds **6,000,000–6,080,000** (4,000 a generation), warm-started from
`runs/sixth/checkpoints/best.d52nn`. **20 generations, 11 promoted, 80,000 self-play games,
6.96 hours** on the 8-core M2 laptop, stopped by the clock rather than by the gate.

**The result, 400 games at equal simulations:**

| | score | | Elo |
|---|---:|---|---:|
| vs `split-az-fifth@256` **before** the run | 0.3175 ± 0.064 | (200 games) | −133 |
| vs `split-az-fifth@256` **after** | **0.7238 ± 0.044** | W288 L109 D3 | **+167** |
| vs `runs/sixth` best, after | 0.8700 ± 0.033 | W347 L51 D2 | +330 |

**A +300 Elo swing in one sitting**, against +189 for the entire preceding flat lineage
(split-az-third → split-az-fourth → split-az-fifth, three runs). The lane-equivariant architecture was never the
problem; `runs/sixth` was simply a from-scratch run that had not been given enough games.

⚠️ **The two rows are not perfectly consistent, and the direct one is the one to quote.**
+330 over `runs/sixth` and `runs/sixth` at −133 would predict +197 against split-az-fifth, not +167.
Elo is not transitive across a game that is not, and each row carries ±35–40 Elo of its own —
they are compatible, but a chained estimate is not a measurement.

**What the shape of the run says.** The panel row against `split-az-fifth@64`, by generation:

```
0.52 0.65 0.58 0.71 0.76 0.78 0.74 0.77 0.70 0.77 │ 0.83 0.81 0.84 0.80 0.83 0.84 0.77 0.85 0.83 0.81
                                       lr drop ──┘
```

It plateaued at ~0.77 from generation 5 and broke out to ~0.83 exactly when `lr_schedule`
dropped the rate to 5e-4 at generation 10 — the clearest evidence in this project so far that
the schedule earns its keep, and a vindication of keying tiers to the generations a run will
*finish* (`PLAN.md` §4.2 change 5). Held-out value MSE sat at 0.54–0.58 throughout while
policy loss fell 2.098 → 1.818: it learned steadily without overfitting. Gate scores drifting
to ~0.50 over the last five generations is convergence at this data scale, not a fault — three
of the last five were refused and the incumbent held.

⚠️ **`reference_tolerance = 0.10` saved this run, and 0.05 would have damaged it.** At
generation 9 a candidate that won its 294-game gate **0.605** posted a 0.700 panel row against
a 0.780 high-water mark. At `train-3h-new`'s inherited 0.05 the veto floor was 0.730 and that
candidate would have been refused outright. `configs/train-12h.toml` predicted this from
simulation; it happened for real, once, in twenty generations.

**Sizing.** 4,000 games a generation rather than `train-3h-new`'s 1,400, because batched
self-play (F4.7) made the old ratio wrong: at 1,400 the gate would have been the majority of
the clock. At 4,000 self-play is ~55% and the run got 80,000 games where `runs/sixth` got
18,200.

### F4.7: self-play is 94% neural network, and 3.26x of it was free

Measured 2026-09-09 on the 8-core M2 laptop (Mac14,7, 4 performance + 4 efficiency cores),
`runs/sixth/checkpoints/best.d52nn` (lane 128×3), split, `encoding_slots = 21`, 512 games from
seed 1 at `--sims 256 --cap-sims 32 --full-search-fraction 0.25`.

**Where the time goes.** A `sample` profile of self-play, discounting the main thread parked
in `pthread_join`, puts **89.3% of worker CPU in `LaneBody::trunk`** and 94.2% in the forward
pass as a whole. Determinization, legal-action enumeration, encoding and the game logic
together are under 5%. Any statement of the form "self-play is slow because of X" where X is
not the network is wrong on this architecture.

**Why one position at a time is slow.** The trunk runs at **1.95 GMAC/s, about 14% of the
chip's four-wide f32 throughput**. Not a coding defect: a dot product is a reduction, each
step needing the previous accumulator, and the standard escape — several accumulators — is
the reassociation `nn/mlp.rs`'s determinism contract forbids. Its whole value is 1.7x
(2.22 → 3.87 GMAC/s), which is not worth the contract. Note that this is *not* a bandwidth
wall, which was the first hypothesis and was wrong: a 64 KB L1-resident weight set runs at
2.22 GMAC/s and a 576 KB one at 1.95, near enough the same.

**Batching across games.** With activations laid out `[feature][batch]` the batch index goes
in the inner loop, which vectorises without touching the summation order, so each row still
sums ascending `j` from the same bias and is **bit-identical**. Trunk alone: 1.95 GMAC/s at
one position, 3.80 at 16, 7.56 at 32, **11.93 at 64** (~85% of the ceiling). End to end, 512
games on 8 threads:

| `--eval-batch` | wall clock | speed-up |
|---:|---:|---:|
| 1 | 225.5 s | 1.00x |
| 32 | 88.6 s | 2.54x |
| 64 | 69.3 s | **3.26x** |

Every one of those shards is byte-identical to the `--eval-batch 1` shard, and to the shard
the pre-change binary wrote. That is the finding: it is a speed result with **no accompanying
strength claim to verify**, because the games are the same games.

⚠️ **Two ways to measure this wrong, both of which I did first.** The batch is clamped to
`games / threads`, so a 100-game benchmark on 8 threads caps it at 12 and reports 1.13x for a
change worth 3.26x. And a batched kernel that accumulates into a slice of its output buffer
runs at the *unbatched* speed (1.9 GMAC/s against 11.9), because the compiler cannot rule out
aliasing with the weights; the accumulators have to be a fixed-size stack array.

**The gate and panel were done next**, through the same machinery — `probe::MatchGame` is the
state machine `selfplay::GameRunner` is, and `Agent::begin_decision` lets a `Box<dyn Agent>`
opt in while every other agent decides inline. A match caps the gain in a way self-play does
not: its two agents hold two different checkpoints, so each round's suspended games are grouped
by the network they wait on, and a gate reaches about half self-play's batch.

⚠️ **Measured properly on an idle machine, batching the gate is a *regression*.** 300 games,
two lane nets at 256 simulations, 8 threads: **373.5 s unbatched against 401.2 s at
`--eval-batch 64`, 7% slower**, for bit-identical scores (0.5333, W158 L138 D4). The
mechanism is the two-checkpoint split — a gate reaches only half self-play's batch, and at
~18 rows per evaluator the trunk saving no longer covers interleaving ~37 live search trees
per worker and staging their observations into contiguous rows. Self-play at the same setting
is 3.26x faster, so the knob is worth having; it is simply not worth applying everywhere.

`TrainingLoop.selfplay` therefore passes `--eval-batch` to self-play alone. `runs/seventh` ran
before this was known and paid the 7% on every gate and panel — it still finished 20
generations, so the cost was real but small against self-play's gain.

The lesson generalises past this knob: **an optimisation that is a large win on one workload
can be a small loss on a neighbouring one, and "same machinery, same direction" is not
evidence.** I asserted a ~2x gate speed-up in a commit message on exactly that reasoning
before measuring it.

**Two bugs, both found by measuring rather than by reasoning, and both worth remembering.**

*`min(games, batch)` is worse than not batching.* A worker with 37 games told to keep 32 in
flight advances all 32 in lockstep — one simulation each per round, so they finish together —
then drains the last 5 at a batch of 5 for a full game's length. On a 300-game gate that made
`--eval-batch 32` **slower than `--eval-batch 1`**, at 295% CPU against 712%. `nn::batch_slots`
spreads a worker's games over the fewest waves instead: 37 games at a batch of 32 runs 19 in
flight. A smaller batch that stays whole beats a big one that collapses.

*A batched match must absorb its games in game order.* Games finish out of order once several
are in flight, and `AgentBehaviour::absorb` **pushes** each game's lane and attack concentration
into a `Vec<f64>` whose mean `probe` reports — so absorbing them as they land shifts that mean's
last bits and makes the probe tables irreproducible. The gate itself reads only integers and
would never have shown it. `rule_2_the_ladder_is_eval_batch_independent` now compares the
per-game f64s, and fails if the sort is removed — verified by removing it.

**And a measurement trap that cost the first three benchmarks.** The batch is clamped by the
games a worker owns, so a 100-game benchmark over 8 threads caps it at 12 and reports 1.13x for
a change worth 3.26x. Size the benchmark before believing it.

**The negative result alongside it.** Restricting self-play to the 4 performance cores is
*slower*, not faster, despite `selfplay.rs` sharding statically with no work stealing: an
efficiency core is 3.79x slower than a performance core (88.3 s against 23.3 s for the same 10
games) but still contributes, and macOS migrates the stragglers onto performance cores as the
fast shards drain. 100 games, median of three: 8 threads 52.6 s, 4 threads 70.0 s, 6 threads
~59 s equivalent. Oversubscribing to 12/16/32 threads to recover the remaining tail does not
pay either. `threads = 0` is right and needs no change.

**And the GPU, assessed and declined.** The 10-core GPU is already used — `train.device =
"auto"` resolves to MPS — for the gradient step, which is 2–4% of the loop; MPS is 1.82x
faster there (13.27 → 7.28 ms/step at batch 512), worth about four seconds of a 21-minute
generation. It cannot take the inference, which is the 94%, because at batch 1 **MPS is
slower than the CPU** (617 µs against 322 µs per evaluation) and only overtakes above batch
~128. Batched, MPS reaches ~303k evals/sec against a batched CPU's ~120–150k — so the GPU is
worth perhaps 1.7x *on top of* batching, for a rewrite of the engine's inference path in a
framework the engine deliberately has no dependency on. Batching was the whole prize; the GPU
is not worth it on this machine.

### F4.6: building the lane symmetry into the architecture closes it completely, and playout cap randomisation pays for the cost

`runs/sixth`, `configs/train-3h-new.toml`, split, `encoding_slots = 21`, `run.seed = 5000000`
so the games span seeds **5,001,400–5,019,600** (1,400 a generation), 13 generations over
**4.69 hours** on the 8-core laptop, from a random init. Two changes together, for a reason
given below.

**The symmetry result is unambiguous.** F4.5 got a long way with data augmentation and said
plainly that it could not finish the job: "nothing in the architecture enforces the symmetry,
so a data augmentation cannot close the last of it." The lane-equivariant network
(`PLAN.md` §4.2b) shares one set of weights across the three lanes and lets them interact only
through their mean, so no parameter is indexed by a lane at all:

| 128 pairs | split-az-fourth | split-az-fifth (augmented) | **runs/sixth gen013** | equivariant |
|---|---:|---:|---:|---:|
| opening prior on lane 1 / 2 / 3 | .320 / .277 / .403 | .328 / .331 / .341 | **.333 / .333 / .333** | .333 each |
| value-head spread (median / max) | 0.068 / 0.178 | 0.034 / 0.088 | **0.000 / 0.000** | 0 |
| policy TV between lane pairs (median / max) | 0.152 / 0.362 | 0.039 / 0.103 | **0.000 / 0.000** | 0 |
| top second action agrees across all three lanes | 82/128 | 114/128 | **128/128** | 128/128 |

⚠️ **These zeros are not a training result and must not be read as one.** They hold on a
*random init*, before any gradient step, and they held unchanged after 13 generations. The
architecture cannot represent a lane preference, so this row stops being a measurement and
becomes an assertion the build checks
(`engine/tests/encoding.rs::phase4_the_lane_network_is_exactly_equivariant`). The corollary is
that F4.5's `lane_augment` is now an exact no-op: on an equivariant network a relabelled sample
gives the identical loss *and* the identical gradient, so F4.5's +82 Elo does not carry over
and `train-3h-new.toml` sets `lane_augment = false`.

**Strength, honestly.** `runs/sixth` generation 13 against split-az-fifth, both at 256 simulations, 300
games, seed 1: **0.3233 ± 0.0527 (W96 L202 D2), which is −128 Elo.** From scratch in 4.69 hours
against an agent that is the product of three chained runs. That is a good result for the time
spent and it is **not** a stronger agent; nothing was shipped to `models/`.

⚠️ The run's own `split-az-fifth` reference column reached **0.515**, and that number is a trap. The
panel scores split-az-fifth at **@64** against the candidate's @256 — a deliberate 4:1 search handicap,
because a from-scratch net would otherwise read 0.00 for most of the run. F3.8 and F4.4 price
64 → 256 at ~+141 Elo, which is very close to the 128 measured here. Read the slope of that
column, never its level.

**Playout cap randomisation** (`PLAN.md` §4.2c) is what made the architecture affordable. A
value target is the game's outcome and costs nothing extra however little search produced the
position; a policy target is the visit distribution and is worthless if the visits are few. So
25% of decisions got 256 simulations and a policy target and 75% got 32 and a value target
only. Measured on 40 games at 256 sims:

| network | games/sec | vs split-az-fifth |
|---|---:|---:|
| flat `128x3` (split-az-fifth), no capping | 2.0 | 1.00x |
| lane `128x3` + capping | 2.0 | 1.00x |
| lane `128x4` + capping | 1.7 | 0.85x |
| lane `128x6` + capping | 1.2 | 0.60x |
| lane `128x6`, no capping | 0.5 | 0.25x |

The equivariant trunk runs once per lane and costs ~4x the flat one uncapped; capping hands
almost exactly that back. **This is why the two changes share a run** and why the usual
one-change-per-run rule was broken: separately, the first is a run with fewer generations and
the second is a run whose only change is a speed-up.

The fraction was chosen by measurement, not taste. At a fixed self-play budget the games
capping buys back partly replace the policy targets it costs:

| `full_search_fraction` | games/sec | games | policy targets | outcomes |
|---|---:|---:|---:|---:|
| 0.25 | 2.0 | 1400 | ~21,000 | **1400** |
| 0.40 | 1.4 | 980 | ~24,000 | 980 |

Nearly the same policy targets, 43% more outcomes — and outcomes are the scarce half.

**Learning speed.** Beat `greedy` (0.98) at **generation 3**. `runs/third`, the only other
from-scratch run, needed seven. 13 of 13 candidates promoted, zero refusals.

**⚠️ The learning-rate schedule was the binding constraint for three generations, and this is
the same mistake `PLAN.md` §4.2 change 5 already records.** The tiers were keyed to the 7–8
generations three hours buys; the run was extended to 4.69 hours, so a sixteenth rate from
generation 6 was decaying on a clock that no longer existed:

| generations | lr | Δ on the split-az-fifth column |
|---|---:|---:|
| 6–8 (throttled) | 1.25e-4 | +0.055 over 3 |
| 9–11 (re-keyed) | 5.0e-4 | +0.180 over 3 |

Training loss fell monotonically throughout, so the flat stretch was the rate and not the data.
Moving one boundary tripled the slope. **`configs/train-big.toml`'s schedule is keyed to 50
generations it may well not reach**, and this is the cheapest mistake on the list to avoid.

**⚠️ The held-out set is broken for a from-scratch run, and this is the most important
operational finding here.** Held-out value MSE rose monotonically 0.723 → **1.002** while
training value loss fell 0.780 → 0.469 and external strength climbed the whole way. At 1.002 a
head that always predicted zero would score the same, so the number is noise. The cause is
structural: `holdout_samples` is carved from **generation 1**, which a from-scratch run plays
with a random-init network, and the agent leaves that distribution within a few generations.
`runs/fourth` and `runs/fifth` never saw it because they were warm-started and their generation
1 was already strong play.

So this run had **no trustworthy internal diagnostic** and was steered entirely on the gate and
the reference panel. `train-big` is also from scratch and will hit the same wall. The holdout
must be carved from a mid-run generation instead — `PLAN.md` §4.3 now says so.

### F4.5: lane relabelling is worth as much as uncapping the teacher

Duel 52 is invariant under all six permutations of its three lanes. No rule names a lane,
orders them, or tells one from another. So every training sample has five more exactly correct
views, free.

split-az-fourth had not learned this. Over 128 positions that are exact relabellings of one another, its
opening prior split .320 / .277 / .403 where it must be .333 each, and it preferred lane 3 in
24 of 24 seeds. Training split-az-fifth with a random relabelling per sample per draw fixed it:

| 128 pairs | split-az-third | split-az-fourth | **split-az-fifth** | equivariant |
|---|---:|---:|---:|---:|
| opening prior on lane 1 / 2 / 3 | .317 / .328 / .354 | .320 / .277 / **.403** | **.328 / .331 / .341** | .333 each |
| value-head spread (median / max) | 0.068 / 0.240 | 0.068 / 0.178 | **0.034 / 0.088** | 0 |
| policy TV between lane pairs (median / max) | 0.133 / 0.290 | 0.152 / 0.362 | **0.039 / 0.103** | 0 |
| top second action agrees across all three lanes | 24/128 | 82/128 | **114/128** | 128/128 |

It is not a flatter policy, which is the obvious confound: split-az-fifth is the *sharper* net, median
top prior 0.384 against split-az-fourth's 0.380. And the cost of the defect, scored on the same shard
with and without a relabelling, falls from 0.195 nats to 0.016.

The Elo gain was +82 at equal simulations, the same as the previous run bought by quadrupling
teacher search. **It does not price the lane bias**, because the run also spent three more
hours of self-play on a checkpoint that had not plateaued, and nothing here divides the two.

Two operational notes for the next run. **Watch the policy TV row at generation 1, not the
argmax agreement row**: agreement read 86/128 after one generation against split-az-fourth's 82/128,
inside noise, while TV had already moved 0.152 to 0.113. And **114/128 is not 128/128**;
nothing in the architecture enforces the symmetry, so a data augmentation cannot close the
last of it.

### F4.4: better weights did not buy more search

Search still pays, and it pays a better net the same amount. Elo gained per 4x step in
simulations, each net played against itself, 300 games a step:

| step | split-az-fourth | split-az-third |
|---|---:|---:|
| `netpolicy` to `@64` | +222 | +252 |
| `@64` to `@256` | +144 | +141 |
| `@256` to `@1024` | +139 | +156 |
| `@1024` to `@4096` | +104 | +69 |
| **end to end** | **+609** | **+618** |

Every step lands inside the other net's interval. The two nets convert the same range of
search into the same total, so a better policy and a policy a tree can do more with are
separable quantities, and the runs so far have moved only the first.

Search is still paying at 4096, +104 with an interval of [+64, +146], so the knee is not
established. Nothing here looks like search fusion, which is the failure this method would be
vulnerable to: PIMC bought nothing measurable from 8x more sampled worlds, and this buys +104
from 4x.

The practical consequence: **teacher search stays at 256.** Used as a teacher rather than at
play time, 64 to 256 returned +81, a bit over half the play-time figure, and 4x the teacher
costs 4x the self-play second. Games are what the value head needs, and the value head is the
weaker half of every checkpoint so far.

### F4.1: a deeper teacher was worth +81 Elo

The policy target *is* the search's visit distribution, so generating self-play at 64
simulations teaches the network to imitate a search hundreds of Elo weaker than the same
weights already produce. Raising it to 256 produced split-az-fourth, +81 Elo on split-az-third at equal
simulations over 400 games.

This is the finding that made the run cadence: change one thing, measure it against the
checkpoint it came from at equal simulations, over enough games to have an interval.

### F4.3: the lane bias, as originally measured

Superseded by F4.5 and kept because it is what motivated the fix, and because
`py/tests/test_encoding.py` pins split-az-fourth's numbers as a regression test. The full entry is in
`archive/FINDINGS.md`.

---

## What none of this can tell us

- **These are three agents from one lineage**, each warm started from the last, all on a
  `128 x 3` trunk, all trained on `split`. They share whatever blind spot the first one had.
- **Nothing here is an equilibrium.** No exploitability measurement exists, so "optimal play"
  is not a phrase this file has earned. That is `PLAN.md` item 6.
- **The hand-size result is correlational.** The mechanism in the win condition makes the
  causal direction plausible and is not a substitute for the experiment.
- **There is still no card value table.** Flip priority and flip timing are not value, and
  three of the eight hypotheses are waiting on one.
- **The lane-commitment picture answers an endgame question with a whole-game statistic.**
- **Everything describes `split` only.** The observation layout is per variant, so these
  checkpoints cannot even be loaded against `base` or `mirrored`. Whether the seam, the hoard
  and the concentration survive a shared draw pile is untested.
- **The human check has started but is not a measurement yet.** The agent lost 0-5 to the owner
  at split-az-third, unrecorded. Five recorded games since, all played without hints: 2-0 to the agent
  against split-az-fourth at 4096 simulations, and 2-1 to the owner against split-az-fifth across 128 and 8192.
  So the agent can now take games off the one person who has played it, which it could not
  before. Five games across three budgets and unpaired seeds is a pilot, and the value of the
  corpus is the diagnosis of the losses rather than the score. `PLAN.md` item 1.

---

## Things we got wrong

Kept so nobody re-derives the superseded version.

**Two strategic nulls were nulls about the agents, not the game.** Hand size at the seam was
recorded as "unsupported, effect bounded under ±0.2 cards" for a whole phase. It was wrong, and
not because the measurement was bad: the same test reproduces the same null on `greedy` today.
**No hand-written agent could hoard deliberately**, so the within-agent test had nothing to
detect. Lane concentration is the same story one hypothesis later. The general rule is in "How
to read this file" and it is the most expensive lesson in the project.

**The pass was never a rule, and nobody had looked.** The engine offered a fifth main-phase
action from the first commit. It came from no ruling and nothing in the published rules, which
say "take three actions" and stop. It survived the ruleset being written, the encoder, the
whole hand-written ladder and two training runs. Removing it deleted the strategic stalemate
outright and shifted the policy head from 1325 to 1324 logits, which invalidated every
checkpoint written before that date.

**A pair of 10s was played wrong until 2026-09-29, and every shipped agent learned that
game.** The engine split a 10-pair's attack 1 + 1 across two targets, so pairing two 10s bought
exactly what one lone 10 attacking does, for an extra action. The owner's ruling is that each
member twinstrikes both targets, so each takes 2 and one action kills two fresh cards. Every
checkpoint in `models/` and every number in this file was trained or measured under the old
rule, where pairing 10s was a strict loss. They had every reason to learn to avoid it, and
no way to learn what it is worth now. The rule change moves no layout hash and no
`rules_hash`, because what changed is the engine's reading of the rules and not a config key.
That means nothing refuses an old checkpoint, and a recorded game that contains a 10-pair
split no longer reproduces its own outcome.

**The greedy agent was quietly cheating, and search had nothing to do with it.** Applying a
candidate action to the real state to score it reveals ranks, because flipping your own base
card or killing a face-down card into the public discard are both observable. The guard that
caught it is that an honest agent must return the same action from a sampled world as from the
real one.

**Elo was compared across two fits, twice.** See "The scale".

**A layout hash was trusted without being checked.** Trajectory shards store indices into
`legal_actions()`, so an encoder change silently repoints every one of them. The header had
carried the layout hashes from the beginning and nothing read them back until it mattered.
