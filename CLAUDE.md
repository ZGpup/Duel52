# Duel 52 — Project Instructions

Goal: build a rules-exact engine for the card game **Duel 52** and train a strong
self-play agent, in order to answer a question nobody has published an answer to —
**what does optimal play actually look like?** The insight is the deliverable; the bot is
the instrument.

## Documents

| File | Purpose |
|---|---|
| `game_rules.md` | **The spec.** Canonical, disambiguated ruleset. The engine implements this. |
| `PLAN.md` | What is done, and in detail what is next and why. Update as items close. |
| `FINDINGS.md` | Strategy insights as they emerge. This is the actual output of the project. **Prose, argued.** |
| `analysis/<variant>.md`, `.html` | The comparison document: the same measurements for every agent, side by side, with almost no prose. Regenerated in seconds from the corpora by `python -m duel52.analysis`, so it is never edited by hand. `FINDINGS.md` is where a number from it becomes a claim. |
| `README.md` | The public front door, and where `duel52 replay` is documented. |
| `configs/rules/README.md` | **The rules-mod system**, and the ruleset registry. Where rules live, the three tiers a change falls into and what each costs, provenance, the encoder reserve, and the four things to run before a ruleset earns a training run. Read the tiers before pricing any rule change and "Provenance" before trusting any number. |
| `CLAUDE.md` | This file. Commands, architecture, and the traps. |
| `archive/` | The superseded working docs, frozen 2026-09-05 and not maintained, plus the working notes moved there on 2026-12-13: `RENTING.md` (how to rent a box and run `PLAN.md` item 7), `MODULAR_RULES.md`, `ALGORITHM_EXPLANATION.md` and the `overview` document. Tracked for collaborators' reference. |

⚠️ **`DESIGN.md`, `OPEN_QUESTIONS.md` and `REPLAY.md` were archived on 2026-09-05.** Roughly 90
source comments still cite `DESIGN.md §N`; those section numbers are unchanged and refer to
`archive/DESIGN.md`. The parts that are still load-bearing were moved into the Architecture
section below, so read that first and only open the archive for the rationale behind a
decision. `OPEN_QUESTIONS.md` was archived because it closed: every rules question raised for
this project has been answered and ported into `game_rules.md`.

⚠️ **`MODULAR_RULES.md` stopped being tracked on 2026-09-18.** Roughly 100 source comments cite
`MODULAR_RULES.md §N`. What still binds was ported into `configs/rules/README.md` and the
Architecture section below, and that README's "Old section numbers" table maps each `§N` to
where it went.

## Facts that are easy to get wrong

Read `game_rules.md` before touching engine code. These six trip people up:

1. **Base cards are hidden from their owner too**, not just the opponent. That is why the
   4's Foresight can target your own base cards.
2. **Lane wins are endgame-only.** A lane cannot be won until the draw pile *and* the
   opponent's hand are both empty. The whole draw phase is positioning.
3. **10 cards are removed unseen at setup.** Belief over hidden cards never fully resolves,
   even at the end. Do not abstract this away.
4. **Suits are mechanically irrelevant** — collapse to rank everywhere. (Color denotes deck
   ownership in the split-deck variant; suit still never matters.)
5. **The split-deck (red/black) variant is the default configuration**, not the
   rules-as-written game. See `game_rules.md` §9.
6. **Node, turn and round are three different counters.** A **node** is one decision offered
   to one player (`replay`'s `node` column, `--node N`); a **turn** is one player's turn —
   3 actions, 2 on the opening turn, 4 after an Ace (`turn N` on every board, `GameState::ply`);
   a **round** is both players' turns and nothing counts it. Game 2 of the corpus is 172 nodes
   = 51 turns, so the node column climbs about 3.4 per turn. `ply` survives *only* as the
   spec's synonym for a turn (`game_rules.md` §7, `stalemate_quiet_plies`, `max_plies`, and
   every `FINDINGS.md` length), because those config keys are written verbatim into each game
   record and renaming them would stop old games replaying. No user-facing line of `replay` or
   the board says "ply". `README.md` has the reader-facing version.

## Conventions

- **The Rust engine is the sole authority on legality.** Never reimplement rules logic in
  Python — call the engine. Python does training and analysis only.
- **Every ruling in `game_rules.md` gets a named test.** Test names reference the rule
  section, e.g. `rule_6_king_reactivates_ace_grants_one_action`.
- **Everything is seeded and deterministic.** Same seed + same config → identical game.
  Non-reproducible results are bugs.
- **Config-driven, no hardcoded constants.** Variant selection, deck composition, removal
  count, draw rules, stalemate threshold, **every card's power and every combat number** all
  live in config. No production code names a rank to decide what it does — it reads
  `config.power(rank)` and asks the `PowerId`. See "Rules mods" below.
- **Device-agnostic.** Code must run on MPS locally and CUDA on a rented box with no edits
  beyond a config value. That is the handoff path — but note what it hands off: **the gradient
  step is 2–4% of the loop** and is only 1.4× faster on a GPU than on eight CPU cores
  (`FINDINGS.md` F3.11), against 53–91% spent on Rust self-play and the gate. `run.threads`
  matters more than `train.device`, and the ranges are measured — see "Training loop" below
  for why they are ranges and not the single 87% this file used to quote.

## Working agreements

- When a rules question comes up, check `game_rules.md` first: several rulings are stated once
  in a general form (resolution ordering, mandatory powers, fizzling) rather than repeated per
  card, so the answer is often already there. If it is not, and the online implementation at
  <https://www.juddmadden.com/duel52/play.html> can settle it, settle it there rather than
  interrupting the owner. Escalate only what testing can't answer, and record the ruling in
  `game_rules.md` with its marker. `archive/OPEN_QUESTIONS.md` holds the rulings that reversed
  an earlier answer, which is worth reading before re-deriving a superseded one.
- Owner has limited time on this project and is delegating implementation. Prefer making a
  defensible call, documenting it as `[ASSUMED]`, and flagging it — over blocking.
- Log measured results in `FINDINGS.md` with the config and seed range that produced them.
  An unreproducible finding is not a finding.

## Commands

```bash
# Build. The Cargo workspace root is the repo root; `cargo` alone works on the engine only,
# so the everyday loop does not pay for compiling PyO3.
cargo build --release                    # engine + the `duel52` CLI
cargo test                               # 473 tests: rules, determinism, information hiding,
                                         # the Phase 3 encoding path, the lane symmetry, the
                                         # training corpus, the modded power variants, the
                                         # cross-ruleset invariant suite, the encoder reserve
                                         # and its checkpoint bridge, the analysis corpus's
                                         # per-card log, the sandbox, and the R-NaD guards
                                         # (the golden AlphaZero shard, netsample, the linear
                                         # value head), and ReBeL's Rust search
.venv/bin/python -m pytest py/tests -q   # 207 tests, including the analysis reader, the
                                         # deal-clustered intervals every table carries, the
                                         # proof that `nn widen` preserves the function,
                                         # R-NaD's parity with its reference and Kuhn poker,
                                         # and ReBeL's Rust/Python parity

# Play. Every prompt names the rule it is applying, so a disagreement is easy to point at.
./target/release/duel52 play --seed 1                      # you are P0 vs a random bot
./target/release/duel52 play --encoding-slots 21 \
    --opponent netmcts:models/duel52-split-az-32c24h.d52nn@4096       # vs the strongest agent
./target/release/duel52 play --opponent ismcts:2000        # vs the strongest hand-written rung
./target/release/duel52 play --variant base --as p1        # rules-as-written, second player
./target/release/duel52 play --opponent human              # hotseat
./target/release/duel52 powers                             # card-power reference

# A game played somewhere else — a person or a bot online. Enter what you can see; the model
# advises from your seat. README.md "Asking the model about a game played somewhere else" is
# the walkthrough. `engine/src/sandbox.rs` is the position model; the editor is
# `engine/src/bin/duel52/sandbox.rs`. ⚠️ Hidden cards hold PLACEHOLDER ranks, refilled after
# every edit from what is unaccounted for. That is safe only because every search agent
# determinizes before reading a rank, and because a move that would reveal a placeholder
# asks for the real rank first (`Sandbox::questions`). Anything new that reads a hidden rank
# off the sandbox's state, rather than going through `determinize`, reads made-up cards.
./target/release/duel52 sandbox --config configs/rules/base.toml --as p0 \
    --agent netmcts:models/duel52-base-az-32c24h.d52nn@8192
./target/release/duel52 demo --seed 47                     # watch a random game, action by action

# Ask the agent you are playing what it would do, before you decide. `--hint N` lists the N
# moves it would consider (default 3), best first, with each one's share of its search and
# what it makes of your position afterwards. `--hint-agent <agent>` asks somebody else, and
# implies `--hint`; it is how a hotseat game or a game against `random` gets advice, and how
# you ask a bigger budget than the one you are playing.
#
# Two things it deliberately is not. It is not a peek: the search determinizes from YOUR
# information set, so it cannot see the opponent's hand or your own base card. And it is not
# part of the game: it runs on its own RNG stream, so the same seed plays the identical game
# with hints on or off — verified by recording the same driven game both ways. A hinted game
# is flagged in `--record` and warned about in `replay`, because the "second opinion" column
# there stops being evidence about the human once the answer was on screen while they chose.
./target/release/duel52 play --encoding-slots 21 --hint \
    --opponent netmcts:models/duel52-split-az-seventh.d52nn@4096

# Record what you played, then ask the net about it (PLAN.md §4.0). A game is
# (config, seed, chosen indices), so a 153-node game is 918 bytes and replays exactly —
# hidden information included. Only finished games are written. README.md's "Recording a game
# and replaying it" reads the output; get the node / turn / round distinction straight first.
./target/release/duel52 play --encoding-slots 21 --seed 101 \
    --record games/owner-vs-split-az-fifth.jsonl \
    --opponent netmcts:models/duel52-split-az-seventh.d52nn@4096
./target/release/duel52 replay --record games/owner-vs-split-az-fifth.jsonl            # the index
./target/release/duel52 replay --record games/owner-vs-split-az-fifth.jsonl --game 1   # walk it
./target/release/duel52 replay --record games/owner-vs-split-az-fifth.jsonl --game 1 --node 34

# Measure. `demo --seed N` replays exactly the game `stats` counted for seed N.
./target/release/duel52 stats --all --games 200000 --seed 1 --markdown
./target/release/duel52 config configs/split.toml          # validate a config file

# Rules mods (configs/rules/README.md). A ruleset is a file in configs/rules/ and nothing else —
# that directory IS the registry, and engine/tests/rulesets.rs enumerates it, so a new file
# is covered by every structural invariant the moment it exists.
./target/release/duel52 config configs/rules/three-vengeance-1.toml   # resolve + rules_hash
cargo test --test rulesets                                 # 11 invariants x every ruleset
cargo test --test rules_mods                               # the named tests for each variant

# Screen before you spend a training run. `ismcts` and `greedy` need no checkpoint, so they
# play any ruleset the day the file is written. Minutes, not hours.
./target/release/duel52 screen --games 400 --seed 1 --agents greedy,random       # fast pass
./target/release/duel52 screen --games 200 --seed 1                              # ismcts:800
# It tells you a ruleset is BROKEN, never that it is good. A ply-cap draw is a hard failure:
# game_rules.md §7's finiteness proof depends on specific rules, so breaking it is a bug
# report, not a result.

# PLAN.md §4's card value table — what each card is worth, in win-probability points.
./target/release/duel52 card-value --encoding-slots 21 --games 400 \
    --checkpoint models/duel52-split-az-seventh.d52nn
# It varies the rank of a card **in hand**, not one face-up in a lane. That is the whole
# design: face-up measures a constant power at full value, a one-shot as already SPENT, and
# the 3 with its Trap structurally disabled — so the first version ranked power *kind* and
# put 8/J/10/9 on top, which is exactly `is_constant()`. Read `in hand`; `on board` is the
# contrast, and `gap` says whether a card's value is in the flip or in the body.
# ⚠️ Read the CONTROL line first. Each rank is also substituted into the OPPONENT'S hand,
# which the observer cannot see, so the thirteen tensors are identical and the spread must be
# 0.00000. If it is not, the method is broken and the table is noise.
# ⚠️ `mirrored` cannot be measured this way (§9b publishes the removed multiset, so almost no
# rank has an unseen copy left). The tool detects the thin sample and refuses to print.

# A rules experiment is a 3-hour warm start, not a 24-hour run, because the encoder is
# rank-agnostic and almost no ruleset moves a layout hash.
.venv/bin/python -m duel52.train check --config configs/train-mod-3h.toml
.venv/bin/python -m duel52.train run --config configs/train-mod-3h.toml \
    --run-dir runs/mod-three-vengeance --init-from models/duel52-split-az-seventh.d52nn

# ⚠️ **Three rulesets DO move it** — `seven-shield`, `king-any-lane` and `two-choose`, which
# claim the **encoder reserve** (`configs/rules/README.md`): a per-card status flag, a new kind of
# sub-decision, or a lane/option target. They share ONE extended layout between them, so the
# break is paid once however many more arrive. `duel52 config <file>` prints
# `reserve status_flags=8 phases=5` for those and nothing for the others.
#
# No shipped checkpoint plays them, and `--init-from` refuses one by name and number. `widen`
# carries a base-layout checkpoint across exactly — every trained weight keeps its meaning and
# the added rows are zero — so a reserve ruleset is still a 3-hour warm start.
.venv/bin/python -m duel52.nn widen \
    --in models/duel52-split-az-seventh.d52nn --out models/split-az-seventh-wide.d52nn \
    --rules-file configs/rules/seven-shield.toml --encoding-slots 21

# Rating agents. Budgets are part of the agent name, so a result row names the agent that
# produced it: random · greedy · flatmc:600 · pimc:32x1 · ismcts:800.
#
# ⚠️ THE HAND-WRITTEN LADDER IS RETIRED. split-az-fifth beat ismcts:800, its top rung, 200-0, so a
# fit that includes those rungs is an extrapolation off a handful of losses. The live scale is
# the three trained agents with split-az-third pinned at 0 (FINDINGS.md, "The scale"). `--anchor` is
# what pins it, and it errors rather than falling back if the name is not in --agents, because
# the old silent fallback was "whichever agent you listed first".
./target/release/duel52 ladder --games 400 --seed 1 --variant split \
    --encoding-slots 21 --stalemate-value 0.0 \
    --anchor netmcts:runs/third/checkpoints/gen016.d52nn@256 \
    --agents netmcts:runs/third/checkpoints/gen016.d52nn@256,\
netmcts:runs/fourth/checkpoints/gen006.d52nn@256,netmcts:models/duel52-split-az-fifth.d52nn@256,\
netmcts:models/duel52-split-az-seventh.d52nn@256
# ~25 min for four agents (six pairings). Drop --markdown for the per-pairing detail.
# ⚠️ Do NOT add --eval-batch here: batching a match is a 7% regression (FINDINGS.md F4.8).
./target/release/duel52 match --a ismcts:800 --b pimc:32x1 --games 400
# `--eval-batch N` works here too, and on `ladder` and `probe`. Same guarantee as self-play:
# the batch is across games, so the score is identical and only arrives sooner. A gate splits
# its games between two checkpoints, so it reaches about half self-play's batch.
./target/release/duel52 probe --games 400 --markdown --seed 1 --encoding-slots 21 \
    --agents netmcts:models/duel52-split-az-fifth.d52nn@256,random
# probe is self-play instrumentation and it is where FINDINGS.md's strong-play tables come
# from. Keep `random` in the roster: lane and attack concentration have no absolute scale, so
# a number like 0.907 is meaningless without uniform play's 0.777 in the same table.

# The comparison document (analysis/). `probe` decides what it is measuring before the games
# are played; this does not. `duel52 analyze` plays an agent against **itself** and writes
# down what happened — one row per player-game in games.csv, one row per card that entered
# play in cards.csv, plus a meta.json naming the agent, the seed range and the rules hash.
# Then one Python script folds those into a document with a column per model.
#
# The point is that a new question costs a function in py/duel52/analysis/metrics.py and a
# re-render, never another run of the games — which at a thousand simulations is hours.
.venv/bin/python -m duel52.analysis \
    --agents netmcts:models/duel52-split-az-fifth.d52nn@1000,\
netmcts:models/duel52-split-az-seventh.d52nn@1000 \
    --games 2000 --chunk 250 --encoding-slots 21 --eval-batch 32
.venv/bin/python -m duel52.analysis            # render what is on disk, play nothing
./target/release/duel52 analyze --agents random --games 20000   # the extractor on its own
# `--dataset <name>` overrides the directory the corpus lands in, which otherwise names the
# variant. It is how a corpus that differs in something the **rules hash does not capture**
# — the search budget, most usefully — gets its own document instead of being merged into
# the variant's. `analysis/split` is the 1000-sim study; `analysis/split-64` is the same
# three models at 64.
# `--agents` also fixes the **column order**, which is worth having in lineage order rather
# than alphabetical. Pair it with `--render-only` to re-render without playing anything —
# without that flag, naming agents starts an extraction.
.venv/bin/python -m duel52.analysis --dataset split-64 --render-only \
    --agents netmcts:models/duel52-split-az-fifth.d52nn@64,\
netmcts:models/duel52-split-az-seventh.d52nn@64,\
netmcts:models/duel52-split-az-32c24h.d52nn@64
# A rules experiment's **control column**: the checkpoint it warm-started from, playing the
# new rules beside the fine-tuned agent, to separate "learned the mod" from "got stronger".
# `analyze` refuses a checkpoint trained on other rules; `--allow-cross-ruleset` makes that a
# warning, records `cross_ruleset` in meta.json, and the document flags the column in its
# header and provenance table. `ladder`, `match` and `probe` have no such flag, on purpose
# (configs/rules/README.md, "Provenance").
.venv/bin/python -m duel52.analysis \
    --config configs/rules/two-blast-four-bomb.toml --dataset two-blast-four-bomb-256 \
    --agents netmcts:models/duel52-split-az-seventh.d52nn@256,\
netmcts:runs/mod-traps/checkpoints/gen019.d52nn@256 \
    --games 2000 --chunk 250 --encoding-slots 21 --eval-batch 32 --allow-cross-ruleset
# ⚠️ Name the generation, not `best.d52nn`, even when they are the same bytes (here they
# are). The agent name is the corpus key and the column label, so `best` reads as `best@256`
# in the document and silently becomes a different checkpoint if the run is ever resumed.
# Writes analysis/<variant>.md (tables) and analysis/<variant>.html (the same tables with
# every figure inline). Both are regenerated from the corpora in seconds.
# In the HTML every column heading **sorts** — once ascending, twice descending, a third
# time back to the order the table was written in, which for a per-rank table is the deck and
# is worth getting back. A right-aligned column sorts on the first number in each cell, so
# `0.5170 ± 0.0250` sorts on the estimate and a `—` lands at the bottom either way; a
# left-aligned one sorts on its text. A column whose text does not sort into the order it
# means says so with `Table.sort_keys` — `rank` is the only one, since A, 2, … K would
# otherwise fall 10 < 2 < A < J.
#
# ⚠️ **Chunked and resumable, and you want it that way.** A chunk is its own directory named
# for its seed range, an existing one is skipped rather than replayed, and the reader merges
# them — so a closed laptop costs the current chunk, and "2,000 more games" is the same
# operation as "resume". Overlapping seed ranges are refused rather than double-counted.
# ⚠️ **Unlike a gate, batching pays here.** Self-play holds ONE checkpoint, so both seats
# wait on the same evaluator and `--eval-batch` is not halved the way FINDINGS.md F4.8's
# gate is. Measured on the 8-core laptop at 1000 sims, uncapped, 250-game chunks at
# `--eval-batch 32`: **split-az-seventh 0.15 games/sec, split-az-fifth 0.38** — the lane trunk runs once
# per lane and nothing here is playout-capped, which is the whole of the 2.5x between them.
# ⚠️ **Size the chunk so the batch is not clamped.** `nn::batch_slots` spreads a worker's
# games over the fewest whole waves, so a chunk of 64 over 8 threads gets 8 in flight and a
# chunk of 250 gets 31. The same split-az-seventh measured 0.09 games/sec at the former and 0.15
# at the latter — a 1.7x difference that is entirely chunk size, not the agent.
# ⚠️ **Sample size is set by two tables and not by the rest.** Per-card and per-turn numbers
# get ~40 observations a game and are tight at 2,000. The per-rank *win rates* get ~0.46
# exclusive observations a game: ±0.010 at 5,000 games, ±0.005 at 20,000. Add games by
# moving --seed past the last chunk.

# Phase 3 step 1. A checkpoint is written in Python and played in Rust; the header's layout
# hashes are what stop the two sides drifting apart.
.venv/bin/python -m duel52.nn init --out checkpoints/init.d52nn
.venv/bin/python -m duel52.nn inspect checkpoints/init.d52nn      # header + compatibility
./target/release/duel52 match --a netpolicy:checkpoints/init.d52nn --b random --games 100
./target/release/duel52 nn-dump --checkpoint checkpoints/init.d52nn \
    --games 20 --seed 1 --out /tmp/parity.bin                     # feeds test_parity.py

# Phase 3 steps 2-3 — training. One TOML plus a seed describes a whole run; `check` validates
# it in five seconds, which is worth doing before a two-hour session.
.venv/bin/python -m duel52.train check --config configs/train-fast.toml
.venv/bin/python -m duel52.train run   --config configs/train-fast.toml --run-dir runs/first
.venv/bin/python -m duel52.train run   --config configs/train-fast.toml --run-dir runs/first \
    --resume                                                      # continue after a stop
# ⚠️ **`--resume` carries on inside the generation that was stopped, not from its start.** The
# shared 128-core box pauses a job by killing it, and a generation there is ~32 minutes. So
# self-play, every panel row and the gate append each game to a journal in `progress/` as it
# finishes (`duel52 selfplay|match --journal`), the fit checkpoints every `run.save_every_secs`
# (30), and SIGTERM/SIGHUP stop at the next safe point. A pause costs the games in flight
# (~100 s of self-play at 128 cores) plus the buffer refill, never the generation. A resumed
# generation is bit-for-bit the uninterrupted one — same shard bytes, same fitted weights, same
# gate — and `loop.py`'s "Pausing" section is the design. `log.jsonl` is the commit: do not
# delete `progress/` by hand while a generation is uncommitted.

# Phase 4 — the scale-up. `check` also prints the gate's statistical power, the reference
# panel's plan and veto power, the LR schedule and the held-out size, which is the five
# seconds that tells you whether the run can decide anything. `--init-from` starts from a
# shipped checkpoint instead of a random init, and refuses one whose trunk disagrees
# with [net].
#
# A panel row that has saturated (best-ever ≥ `gate.reference_saturated_at`) is re-run at
# `gate.reference_games_saturated` instead of `gate.reference_games` — `random` and `greedy`
# sit at 1.000 for every generation of a warm-started run and detect a cliff, nothing more.
# It keys off the high-water mark, not the opponent's name, because from scratch those rows
# are informative for several generations. Only `train-big.toml` sets it; the three spent
# configs are the record of runs measured on a full panel.
.venv/bin/python -m duel52.train check --config configs/train-2h.toml
.venv/bin/python -m duel52.train run   --config configs/train-2h.toml --run-dir runs/fourth \
    --init-from runs/third/checkpoints/gen016.d52nn                  # 2 h on the laptop
./target/release/duel52 match --a netmcts:runs/fourth/checkpoints/best.d52nn@256 \
    --b netmcts:runs/fourth/checkpoints/gen006.d52nn@256 --games 400 --encoding-slots 21
# split-az-fourth IS runs/fourth's generation 6, shipped. split-az-third is the agent before it, kept as the
# frozen reference every Phase 4 number is measured against — not a second thing to play.

# Phase 4 Stage 0b (PLAN.md §4.2a) — three hours, one experimental change: six exact lane
# relabellings of every training sample. Warm-starts from split-az-fourth, which pins the trunk.
# DONE 2026-09-05: FINDINGS.md F4.5, shipped as split-az-fifth — the default until split-az-seventh.
.venv/bin/python -m duel52.train check --config configs/train-3h.toml
.venv/bin/python -m duel52.train run   --config configs/train-3h.toml --run-dir runs/fifth \
    --init-from runs/fourth/checkpoints/gen006.d52nn
# The mechanism check, two seconds and no opponent: does the policy treat the three lanes
# alike? Run it on generation 1, not at the end. ⚠️ Read the *policy TV* row, not the argmax
# agreement row — F4.5 found agreement still at 86/128 after one generation (split-az-fourth is
# 82/128) while TV had already gone 0.152 → 0.113. Agreement is an argmax over near-ties and
# breaks late; TV is continuous and moves first. FINDINGS.md F4.3, F4.5.
.venv/bin/python -m duel52.lanes --checkpoint runs/fifth/checkpoints/gen001.d52nn
./target/release/duel52 match --a netmcts:models/duel52-split-az-fifth.d52nn@256 \
    --b netmcts:runs/fourth/checkpoints/gen006.d52nn@256 --games 400 --encoding-slots 21
# split-az-fifth IS runs/fifth's generation 9, shipped. It ended the flat lineage and is now the
# agent split-az-seventh is measured against, in the role split-az-third played for it.

# Phase 4 Stage 1 (PLAN.md §4.2b, §4.2c) — three hours, from scratch, two changes:
# the lane-equivariant network and playout cap randomisation. NOT a warm start, and it
# cannot be: `arch = "lane"` shares no tensor name with the flat network, so `--init-from`
# refuses across the two by name.
.venv/bin/python -m duel52.train check --config configs/train-3h-new.toml
.venv/bin/python -m duel52.train run   --config configs/train-3h-new.toml --run-dir runs/sixth
# The mechanism check, and on this architecture it is pass/fail rather than a trend: every
# row must read **exactly** 0.000 / 128 of 128, because no parameter is indexed by a lane.
# Contrast split-az-fourth (TV 0.152, 82/128) and split-az-fifth (0.039, 114/128), which is as close as six-
# fold augmentation could get. A non-zero row means the equivariance is broken.
.venv/bin/python -m duel52.lanes --checkpoint runs/sixth/checkpoints/gen001.d52nn
# Build a lane checkpoint by hand:
.venv/bin/python -m duel52.nn init --arch lane --encoding-slots 21 \
    --width 128 --blocks 3 --value-hidden 128 --out checkpoints/lane.d52nn

# R-NaD (PLAN.md item 8) — a second learner BESIDE the AlphaZero loop, not instead of it.
# Search-free: each learner step plays a fresh batch of games with the online net through
# the engine's `GameBatch`, then takes one R-NaD step (NeuRD policy loss, V-trace value
# targets, a regularisation policy that moves on a schedule) on exactly those games. One
# process, one device; `device = "auto"` is CUDA on a GPU box and MPS on the laptop.
# `duel52.train` imports nothing from `duel52.rnad`, and no AlphaZero shard, config or
# checkpoint changed — `rnad_leaves_the_alphazero_shard_byte_identical` is the guard.
.venv/bin/python -m duel52.rnad check --config configs/rnad-3h.toml
.venv/bin/python -m duel52.rnad bench --config configs/rnad-3h.toml --steps 5   # time + size the schedule
.venv/bin/python -m duel52.rnad run   --config configs/rnad-fast.toml --run-dir runs/rnad-fast  # minutes
.venv/bin/python -m duel52.rnad run   --config configs/rnad-3h.toml --run-dir runs/rnad-3h
.venv/bin/python -m duel52.rnad run   --config configs/rnad-3h.toml --run-dir runs/rnad-3h --resume
# ⚠️ **Run `bench` on a new machine before `run`.** `entropy_schedule_size` is counted in
# learner steps, and steps per hour is what differs most between the laptop and a GPU; bench
# prints the size that gives ~10 regularisation updates in the run's clock.
# ⚠️ **`target_network_avg` must move with the schedule — the reference's 0.001 is wrong for
# any short one.** Each regularisation update copies the target net, which covers τ of the gap
# to the online net per step; the reference runs τ·size = 20. At τ·size = 0.05 the policy stayed
# pinned to the random init and 200 laptop steps scored 0.525 vs random; at 5 it scored 0.990
# (PLAN.md item 8). `check` warns below 5; bench prints a τ for its suggested size.
# ⚠️ **A GPU run is not bit-reproducible** the way AlphaZero's Rust self-play is. Games
# replay from their seeds, and on the CPU a resumed run equals an uninterrupted one
# (`test_the_rnad_run_resumes_to_the_same_networks_as_an_uninterrupted_one`).
#
# An R-NaD checkpoint is a mixed strategy, so it is played by SAMPLING, not argmax:
./target/release/duel52 match --a netsample:runs/rnad-3h/checkpoints/latest.d52nn \
    --b random --games 200 --encoding-slots 21
# `netsample:<path>` applies the reference's post-processing (drop actions under 3%, round to
# 1/32); `netsample:<path>@raw` samples the softmax. Its checkpoints carry `value_head=linear`
# and `learner=rnad` in the header — both keys are written ONLY for R-NaD, so AlphaZero
# checkpoints are byte-identical — and the AlphaZero trainer refuses a linear head.
#
# The port is checked against the reference, not argued: py/tests/fixtures/rnad_reference.npz
# holds outputs of OpenSpiel's rnad.py at d1dcdf5d (removed from OpenSpiel master in
# e165bbdd); `make_rnad_reference.py` beside it regenerates them in a throwaway JAX venv.
# `test_rnad_kuhn_poker_converges` runs the whole learner on Kuhn poker to exploitability
# 0.007 from 0.458 — a test fixture with a known equilibrium, not a second rules engine.

# The pieces, runnable on their own when something looks wrong.
./target/release/duel52 selfplay --checkpoint runs/first/checkpoints/best.d52nn \
    --out /tmp/gen.d52sp --games 200 --sims 64 --encoding-slots 21
# `--eval-batch N` keeps N games in flight per thread so their forward passes batch
# (PLAN.md §4.2d). 3.26x at 64 on the laptop, and the shard is byte-identical to
# `--eval-batch 1` — it is a speed knob and nothing else. Clamped to games/threads.
./target/release/duel52 selfplay --checkpoint runs/sixth/checkpoints/best.d52nn \
    --out /tmp/gen.d52sp --games 512 --sims 256 --cap-sims 32 \
    --full-search-fraction 0.25 --encoding-slots 21 --eval-batch 64
./target/release/duel52 shard /tmp/gen.d52sp                      # header + replay check
./target/release/duel52 match --a netmcts:runs/first/checkpoints/best.d52nn@64 \
    --b ismcts:800 --games 200 --encoding-slots 21

# Python. Needs a venv; `maturin develop` drops the extension into py/duel52/.
python3 -m venv .venv && .venv/bin/pip install -q maturin pytest torch numpy
.venv/bin/maturin develop --release
.venv/bin/python -m pytest py/tests -q
```

⚠️ **The stalemate draw is [ENGINE], and it is now a backstop rather than a strategy.**
`game_rules.md` §4 makes actions **mandatory** — there is no pass anywhere in the engine, and
the only short turn is the first player's opening one. A turn with nothing legal in it is
ended by `apply.rs`'s `skip_turns_with_nothing_to_do`, not chosen away, so `legal_actions()`
is empty only when the game is over. That removes the standoff at the root: a player who
would rather not attack must spend the action on a play, a flip or a pair, and all three
run out.
Greedy self-play went from 0.7–1.7% stalemates to **0 in 4,000 games per variant**
(`FINDINGS.md` F2.4b). `stalemate_value` is still a *learning* weight and training configs
still set `0.0`, but F3.6's collapse is no longer the failure mode to expect — the draws
that remain are mutual lane wins. More generally, anything marked **[ENGINE]** in
`game_rules.md` is a rule nobody agreed to, and deserves the question *what does an agent
get for exploiting this?*

⚠️ **The policy head is 1324 wide as of 2026-09-03, and every earlier checkpoint and shard is
refused.** Removing the `PASS` block (§4 has no pass — see below) shifted `CHOOSE_SLOT` and
`CHOOSE_RANK`, so the action-layout hash moved. A stale checkpoint fails loudly with
`action_dim is 1325 in the checkpoint but 1324 in this build`, which is the guard working.
Regenerate with `python -m duel52.nn init`; `runs/` from before that date cannot be resumed.
**A `.d52sp` shard is now checked the same way.** It stores indices into `legal_actions()`,
so an encoder change silently repoints every one of them — the header always carried the
layout hashes but nothing read them back until this change. `Shard::read` now compares both
and refuses a mismatch (`phase3_a_shard_from_a_different_action_layout_is_refused`).

⚠️ **There are two architectures now, and depth costs far more than the parameter count
suggests.** `arch = "mlp"` is `DESIGN.md` §5's flat trunk — split-az-third, split-az-fourth and split-az-fifth are all
this — and `arch = "lane"` is the lane-equivariant network (`PLAN.md` §4.2b), whose trunk runs
**once per lane** with shared weights. So `lane 128×3` is nine block-evaluations against a flat
`128×3`'s three.

The trap is reasoning from parameters: the input projection is 58% of a flat checkpoint's
weights and the policy head 30%, so sharing them across lanes looks like it should make depth
cheap. It does not, because **in the search path neither matrix is the cost** — the input layer
walks only the observation's ~205 non-zeros (`FINDINGS.md` F3.3) and the policy head is masked
to the ~21 legal logits. The trunk is what self-play pays for. Measured, 40 games at 256 sims
on the 8-core laptop:

| network | games/sec | vs split-az-fifth |
|---|---:|---:|
| flat `128×3` (split-az-fifth), no PCR | 2.0 | 1.00× |
| lane `128×3` + PCR | 2.0 | 1.00× |
| lane `128×4` + PCR | 1.7 | 0.85× |
| lane `128×6` + PCR | 1.2 | 0.60× |
| lane `128×6`, no PCR | 0.5 | 0.25× |

Playout cap randomisation (`PLAN.md` §4.2c) is what pays for the trunk: a quarter of decisions
get the full `sims` and a policy target, the rest get `cap_sims` and a **value** target only,
which costs nothing extra because one game has one outcome however little search produced the
position. `--full-search-fraction` and `--cap-sims` on `duel52 selfplay`; the trainer masks the
policy loss on the flag and divides by the **masked count**, not the batch size — dividing by
the batch size would scale the policy gradient by the capping fraction with nothing to say so.

Two consequences worth keeping straight. **A checkpoint without an `arch` header key reads as
`mlp`**, which is what keeps the three shipped ones loading — the key is optional on read, not
versioned. And **`lane_augment` is pointless on `arch = "lane"`**: the network satisfies
`f(σ·x) = σ·f(x)`, so a relabelled sample gives the identical loss *and* the identical gradient
(`test_lane_augmentation_is_a_no_op_on_the_lane_equivariant_network`). F4.5's +82 Elo was an
augmentation result on the *flat* net and does not carry over.

⚠️ **`--eval-batch` is a pure speed knob, and it is the only one — do not treat it as a
hyperparameter.** `PLAN.md` §4.2d. Self-play keeps N games in flight per thread and evaluates
their positions together; **the batch is taken across games, never inside a search**, so no
game's search is altered and `LaneBody::trunk_batch` is bit-identical per row. The shard is
therefore byte-identical whatever N is, which
`phase4_a_shard_does_not_depend_on_the_evaluation_batch` and
`phase4_batched_evaluation_is_bit_identical` assert — the latter on `to_bits`, deliberately,
because a tolerance would pass exactly the reassociation the determinism contract forbids.
3.26x at 64 on the laptop; `configs/train-3h-new.toml` sets it.

**The gate and panel *can* use it and should not.** The machinery is there — `probe::MatchGame`
is the state machine `selfplay::GameRunner` is, and `Agent::begin_decision` is how a
`Box<dyn Agent>` opts in — but a match holds **two different checkpoints**, so each round's
games are grouped by the network they wait on and a gate reaches half self-play's batch. At
that width it is a **7% regression**: 300 games, two lane nets at 256 sims, 373.5 s unbatched
against 401.2 s at `--eval-batch 64`, bit-identical scores (`FINDINGS.md` F4.8). The training
loop passes the flag to `selfplay` only. Keep it that way unless a measurement says otherwise.

Three things to keep straight. **The batch is clamped by the games a worker owns** —
`selfplay.games / threads` for self-play, `gate.games / threads` for the gate; 1400 over 8 is
175, fine, but a 200-game generation on 8 cores gets 25 and the config's 64 is silently a lie.
`train check` prints both effective numbers. **It costs ~400 KB of live search tree per game
in flight**, so 64 × 8 threads is ~200 MB. And **`nn::batch_slots` is not `min(games, batch)`**
— see the next warning.

⚠️ **A batch that does not divide a worker's games must be spread, not truncated.** The
obvious `min(games, batch)` is worse than not batching at all: a worker with 37 games told to
keep 32 in flight advances all 32 in lockstep, so they finish together, and then drains the
last 5 at a batch of 5 for a full game's length. On a 300-game gate that made `--eval-batch 32`
**slower than `--eval-batch 1`**, at 295% CPU against 712%. `nn::batch_slots` spreads a
worker's games over the fewest waves instead — 37 games at a batch of 32 runs **19** in flight.
A smaller batch that stays whole beats a big one that collapses.

⚠️ **A batched match absorbs its games in game order, and that is load-bearing.** Games finish
out of order once several are in flight, and `AgentBehaviour::absorb` *pushes* each game's lane
and attack concentration into a `Vec<f64>` whose mean `probe` reports — so absorbing them as
they land shifts that mean's last bits and makes the probe tables irreproducible. The gate
itself reads only integers and would not have caught it;
`rule_2_the_ladder_is_eval_batch_independent` compares the per-game f64s for exactly this
reason, and fails if the sort is removed.

⚠️ **If you write a batched kernel, the accumulators must be a fixed-size stack array.**
Accumulating straight into a slice of the output — the obvious way — leaves the compiler
unable to prove the output does not alias the weights, so it reloads and restores on every
step of the reduction and the batched kernel runs at *the speed of the unbatched one*: 1.9
GMAC/s against 11.9 for the same arithmetic. This was measured the hard way. `matmat`'s
`TILE` and its comment are the record.

⚠️ **A `.d52sp` shard is version 3 as of Stage 1, and version 2 shards are refused.** The
per-sample `policy_target` byte is not optional the way the checkpoint's `arch` key is: it sits
in the middle of each record, so a v2 reader and a v3 file misparse from the first sample on.

⚠️ `encoding_slots` defaults to **16** and the encoder **asserts** rather than truncating.
A `netpolicy` checkpoint played against `random` can exceed it — see `FINDINGS.md` F3.1.
Add `--encoding-slots 21` to both the `init` and the `duel52` command if you hit it; the two
must match, because `encoding_slots` is what fixes `obs_dim`.

**The `duel52` CLI reads the slot count from the checkpoint** whenever a command names one —
an agent's `netmcts:`/`netpolicy:` path or a `--checkpoint` — by finding the slot count whose
`obs_layout_hash` matches the header (`Weights::encoding_slots_of`). `--encoding-slots` is then
only an override, and two checkpoints at different counts are refused up front. The Python
side (`duel52.train`, `duel52.analysis`, `duel52.nn`) does not infer and still needs the flag
or its config key.

Configs live in `configs/`: `split.toml` (the default), `base.toml`, `mirrored.toml`, and
`split-raw-two.toml` (the control for the §10a house rule). `train-fast.toml`, `train-2h.toml`,
`train-3h.toml`, `train-3h-new.toml`, `train-7h.toml`, `train-12h.toml` and `train-big.toml`
are *training*
configs rather than game configs — they carry the loop's knobs and set `encoding_slots = 21`,
which every command in that run must agree on. `train-fast` is Phase 3's shakedown and produced
split-az-third; `train-2h` is Phase 4 on a laptop and **warm-starts from split-az-third**, which is why its
trunk is pinned to `128 × 3`; `train-3h` is Stage 0b, warm-starts from **split-az-fourth**, is the only
config with `lane_augment = true` — its one experimental change — and produced split-az-fifth, the
current default; `train-3h-new` is Stage 1, the first config with `arch = "lane"` and playout cap
randomisation, and the only one that starts **from scratch** on a laptop — it produced
`runs/sixth`, which was never shipped because it lost to split-az-fifth 0.3175.

`train-7h` is Stage 2 and produced **split-az-seventh**, the default until the rented-core run. It warm-starts from
`runs/sixth` and is `train-3h-new` re-sized around batched evaluation (`FINDINGS.md` F4.7):
4,000 games a generation rather than 1,400, because at 1,400 the now-faster self-play would
have left the gate as the majority of the clock. ⚠️ It is also the first config with
`reference_tolerance = 0.10` rather than 0.05 — at generation 9 that difference saved a
candidate which won its 294-game gate 0.605 and would otherwise have been vetoed on a noisy
panel row (`FINDINGS.md` F4.8).

`train-24h-32c`, `train-24h-64c` and `train-24h-128c` are `PLAN.md` item 7 at three core
counts, and **`train-24h-32c` is the one that has actually been run** — 24 hours on 32 rented
cores, from a random init, producing `split-az-32c24h` and `split-az-32c24h-gen039`. Read
`train-24h-128c.toml` first whichever you reach for: it carries the derivation — the measured
cost table, the `K` argument, the Stage 1 recipe and the `TILE` warning — and the other two
document only what moved. ⚠️ `train-24h-32c` is the sizing where **the gate genuinely fights
the run**: a gate game costs ~10 self-play games at a `128 × 6` trunk, so the gate and panel
shrink there in a way neither larger sizing needs.

`train-12h` and `train-big` are the older two sizings of the same item, and
**`train-12h` is the one to reach for** of those two — it is `train-big` at half the clock with three
corrections that apply at either length, each documented against its number: a smaller
generation (the gate is a fixed tax, so 15,000 games at 12 hours buys precision instead of
generations), `epochs_per_generation` in place of a fixed step count (`train-big`'s 2,800 steps
are 3.0 epochs over a single random-init shard at generation 1), and a wider
`reference_tolerance` (0.05 gives a plateaued panel row up to a 52% chance of ending the run on
five false refusals). `archive/RENTING.md` is how to get the box. `PLAN.md` §4.5 is the order to run
them in.

**A model's name is `duel52-<rules>-<learner>-<run>`**: `split` / `base` / `traps`, then `az`
(the AlphaZero loop), `rnad` or `rebel`, then the run — its `runs/` directory for a laptop run (`fifth`,
`seventh`), the box and clock for a rented one (`32c24h`). `models/` holds each run's best; a
`-genNNN` suffix marks a second file from the same run. `split-az-third` and `split-az-fourth`
are not shipped: they are `runs/third/checkpoints/gen016.d52nn` and
`runs/fourth/checkpoints/gen006.d52nn`.

**The split-deck AlphaZero checkpoints are three roots, not a menu.** `--init-from` matches
tensors by name *and* shape, so it refuses across all three and each began from a random init:

| root | trunk | what it is |
|---|---|---|
| `split-az-third → split-az-fourth → split-az-fifth` | flat `128 × 3` | each warm-started from the one before: +81, then +82, for +189 end to end (`FINDINGS.md` F4.1, F4.5) |
| `split-az-seventh` | lane `128 × 3` | shares no tensor *name* with the flat trunk. From `runs/sixth` (unshipped). Beats split-az-fifth by **+167 Elo**, 0.7238 ± 0.044 over 400 games (F4.8) |
| `split-az-32c24h`, `split-az-32c24h-gen039` | lane `128 × 6` | same names, wrong *shape*. 24 h on 32 rented cores from noise. Beats split-az-seventh by **+190 Elo**, 0.7488 ± 0.042 over 400 games |

**`split-rebel-10h`** is the one split-deck file from another learner: ReBeL, depth 1, K = 16, 10 laptop
hours from `split-az-32c24h`'s value head (`FINDINGS.md` F9.2). It plays as `rebel:`, and it loses to
`split-az-32c24h@256` at 0.431 ± 0.049. Three more files play other games, so they are not on this scale. **`traps-az-32c24h`** is
`train-24h-32c-mod-traps`, the `two-blast-four-bomb` ruleset, 63 generations from noise. It has
the same trunk as `split-az-32c24h` and carries a rules stamp, so it is refused under canonical
rules except by `analyze` / `card-value --allow-cross-ruleset`. **`base-az-32c24h`** is the same
recipe on the shared-deck `configs/rules/base.toml`, at `encoding_slots = 21`. **`base-rnad-3h`**
is R-NaD on the same rules and trunk (`configs/rnad-3h-base.toml`), 3.5 hours on the laptop, and
plays as `netsample:`; `base-az-32c24h` beats it 0.97 policy against policy and 0.92 with both
searching at 256. `models/README.md` has the provenance of every file. `run-plans/` holds the
dated plans for runs on a friend's slurm cluster.

**Play `split-az-32c24h`.** The other split-deck files are kept because split-az-fifth is the
agent `split-az-seventh` had to beat, and `split-az-seventh` is the agent `split-az-32c24h` had
to beat. Every Phase 3 finding is measured on split-az-third and every Phase 4 number against
it. All eight files in `models/` still load — no layout hash has moved since split-az-third.

⚠️ **`best` is not `gen039`** — different SHA-256, so the best-ever checkpoint predates the
run's last generation, which is the ordinary case and why both ship. ⚠️ **The +190 does not
decompose**: that run changed four times the cores *and* twice the trunk depth at once.
⚠️ **Neither 32c checkpoint carries a rules stamp** (both predate it), so `match` and `ladder`
warn that the ruleset it trained on cannot be verified; the layout hashes still pin the
encoder. ⚠️ **`runs/eighth/log.jsonl` never came back from the rented box**, so generations
played, games seen and true wall clock are not recoverable — copy it back next time.

## ReBeL (`py/duel52/rebel/`, `PLAN.md` item 9)

A third learner beside AlphaZero and R-NaD: depth-limited CFR over public
belief states with a learned PBS value net, structured like facebookresearch/rebel
(`../rebel`, `conf/c02_selfplay/liars_sp.yaml`). Configs in `configs/rebel/` use rebel's key
names in TOML; `py/duel52/rebel/config.py` lists what differs and why.

```bash
.venv/bin/python -m duel52.rebel check --config configs/rebel/duel52_sp.toml   # resolve + net
.venv/bin/python -m duel52.rebel bench --config configs/rebel/duel52_sp.toml   # s/solve, epoch size
.venv/bin/python -m duel52.rebel run   --config configs/rebel/duel52-fast.toml --run-dir runs/rebel-fast
.venv/bin/python -m duel52.rebel run   --config configs/rebel/leduc_sp.toml --run-dir runs/rebel-leduc
.venv/bin/python -m duel52.rebel sweep --sweep configs/rebel/sweep.toml        # the 3-run sweep
.venv/bin/python -m duel52.rebel summary --sweep-dir runs/rebel-sweep
.venv/bin/python -m duel52.rebel eval  --run-dir runs/rebel-sweep/baseline --epoch 30
.venv/bin/python -m duel52.rebel exploit --config configs/rebel/leduc_sp.toml \
    --checkpoint runs/rebel-leduc/ckpt/epoch40.torchscript                       # exact, Leduc only
./target/release/duel52 analyze --from-records <selfplay.jsonl> --agent-name rebel-x --dataset d
.venv/bin/python -m duel52.rebel h2h --sweep-dir runs/rebel-sweep   # ReBeL vs AlphaZero, same games
.venv/bin/python -m duel52.rebel.grid --run-dir runs/rebel-d1k16-10h \
    --ks 8,16,32 --sims 64,256,1024 --games 400    # one checkpoint, K x AlphaZero sims; resumable

# A ReBeL net is an agent like the other two. `export` writes the run's TorchScript checkpoint
# as a .d52nn (the trainer also writes ckpt/epoch{N}.d52nn beside each one now), and the engine
# plays it as `rebel:<path>` everywhere an agent is named: play, match, ladder, analyze,
# sandbox, --hint. The header carries the search it trained with; `@key:val,...` overrides it
# (k/particles, depth/max_depth, iters/num_iters, linear_update, dcfr, test_policy,
# sample_leaf, threads).
.venv/bin/python -m duel52.rebel export --run-dir runs/rebel-sweep/baseline [--epoch 70]
./target/release/duel52 match --a rebel:models/duel52-split-rebel-10h.d52nn \
    --b netmcts:models/duel52-split-az-32c24h.d52nn@256 --games 100
./target/release/duel52 play --opponent rebel:<path>@k:8,iters:32 --config configs/rules/base.toml
```

- **The search exists twice, and `py/tests/test_rebel_parity.py` is what makes it one.**
  `engine/src/rebel.rs` (play) is `tree.py` + `cfr.py` + `search.py` (training) operation for
  operation. The test hands both the same roots and stopping iteration and checks the tree
  **index for index**, then strategies and root values to a tolerance. ⚠️ Change one solver
  and the test fails until the other follows, which is the point. ⚠️ Strategies are compared at
  12 CFR iterations on purpose: regret matching magnifies float32 leaf noise near a tie, so at
  64 iterations even Python against *itself*, perturbed by 1e-7, differs by 0.06 (`FINDINGS.md`
  F9.3). Do not "fix" a widened tolerance by raising the iteration count.

`h2h` writes `analysis/rebel-vs-alphazero.{md,html}` from the recorded matches: each final match
(and `baseline`'s epoch 0) re-extracted by the engine and split by seat into ReBeL's and
AlphaZero's side, plus replay measures (attack targets, peeks, board secrecy) read from the
mover's own `observation()`. Differences are within the same games, with deal-resampled
intervals; a won/lost split and two self-play reference columns (AlphaZero's, and `baseline`'s)
separate style from scoreline. First run records 100 AlphaZero self-play games to
`<sweep>/az-selfplay.jsonl` (~3 min) and reuses them after. Hand-written, dated interpretation
lives in `analysis/rebel-vs-alphazero/NOTES.md` — rewrite it when the runs move on.

- **Beliefs are sampled, not enumerated.** Each root draws K hidden states per player —
  the actor's true half plus K−1 `determinize_public()` halves, and K opponent halves from
  `determinize(me)` — and splices every pair, x-major, in the engine
  (`WorldSet.rebel_roots` → `rebel::root_worlds` → `GameState::splice_world`). Split decks:
  K² worlds at a uniform prior, exactly the grid `WorldSet.product` gave. **The shared deck
  (`base`)**: a pair is dropped when the deck cannot hold both halves, the rest are weighted,
  and the prior is not uniform. 0.91 of K² survive at the deal and 0.43 late (`FINDINGS.md`
  F9.3). Every ruleset in `configs/rules/` plays (`rebel_plays_every_registered_ruleset`).
  Uniform roots mean beliefs move inside a search but nothing carries between searches;
  Leduc's `belief_mode = "propagate"` vs `"uniform"` prices that.
- **`public_key` / `info_key` are the tree's identity** (`engine/src/pbs.rs`). `info_key` is
  exact; a hash of the observation tensor would merge bottomed-card orders (`encode.rs`
  encodes only the bottom-most). Infosets are `(public node, info_key)`, and the tree
  asserts every world of an infoset offers the same encoded actions.
- **The value net equals the AlphaZero value head at init** (`test_value_equals_az_value_at_init`):
  trunk, `value1`, `value2` come from `model.init_from`; the belief projections start at zero.
- **Checkpoints, as rebel:** every `run.checkpoint_every` (10) epochs, `ckpt/epoch{N}.ckpt`
  and `ckpt/epoch{N}.torchscript`, plus `ckpt/epoch{N}.d52nn` for the engine; an epoch is
  `train_epoch_size // train_batch_size` steps. The `.d52nn` holds the trunk and value head
  under AlphaZero's tensor names, the policy head copied from `model.init_from` (ReBeL never
  reads it), `w_self`/`w_opp` appended, and `learner=rebel` + `rebel_search=` in the header —
  keys written only for ReBeL, so every other checkpoint is byte-identical. It round-trips:
  `model.init_from` naming it restores the belief weights too.
  ⚠️ `torch.jit` is deprecated in torch 2.x; `valuenet.script` silences that warning only.
- **Exact exploitability is Leduc-only.** On Duel 52 each checkpoint plays
  `eval.opponent` (default `netmcts:split-az-32c24h@256`) on fixed seat-paired deals, and the
  score gives the witness bound `ε ≥ 2|w − 0.5|`. Every match record carries the opponent's
  `opponent_sha256`. `test_eval_opponent_is_the_current_default_alphazero_model` pins the
  opponent and `model.init_from` to the checkpoint `models/README.md` marks "the default",
  so shipping a new canonical-rules AlphaZero fails it until `configs/rebel/` follows.
- **The analysis document takes ReBeL columns** through `duel52 analyze --from-records`:
  games are played in Python, recorded (`Game.append_record`), and every statistic is taken
  by the same `probe` instrumentation a live corpus uses
  (`analysis_from_records_matches_live_extraction`). The card-value table needs a `.d52nn`
  value head, so ReBeL columns have none.
- **A dataset can carry prose**: `analysis/<dataset>/INTRO.md` is rendered at the top of both
  `<dataset>.md` and `.html` (and into the contents list), so explanation lives beside the
  corpora and the documents stay generated. `analysis/rebel-sweep/INTRO.md` explains ReBeL vs
  AlphaZero and the swept settings. `report.load_intro` documents the Markdown subset.
- ⚠️ **`maturin develop` installs into conda's base when conda is active.** Run it as
  `env -u CONDA_PREFIX VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release`.

## Architecture

The parts of the archived `DESIGN.md` that still bind. `engine/src/encode.rs` is the authority
on both layouts and documents them block by block; this is the summary.

**Stack.** Rules, search and inference in Rust with zero dependencies. Training in PyTorch.
PyO3 bridges them. The engine is the sole authority on legality and never depends on Python.

**Action encoding: a fixed 1324-wide policy head, legality-masked and phase-conditioned.**
`L = 3` lanes, `S = 16` slots (`config.encoding_slots`), `R = 13` ranks, all derived from
config so a smaller variant shrinks the head rather than misaligning it:

| block | formula | at S=16 | engine `Action` |
|---|---|---:|---|
| `PLAY(rank, lane)` | `R·L` | 39 | `Play { rank, lane }` |
| `FLIP(lane, slot)` | `L·S` | 48 | `Flip { lane, slot }` |
| `ATTACK(lane, atk, tgt)` | `L·S·S` | 768 | `Attack { lane, attacker, target }` |
| `PAIR(lane, a<b)` | `L·S(S−1)/2` | 360 | `DeclarePair { lane, slot_a, slot_b }` |
| `CHOOSE_SLOT(side, lane, slot)` | `2·L·S` | 96 | `Peek` / `ResolveNext` / `MoveHere` / `SplitTarget` |
| `CHOOSE_RANK(rank)` | `R` | 13 | `GiveBack { rank }` |
| **total** | | **1324** | |

There is **no `PASS` block**, and every logit is therefore something a player chooses. That is
what makes a policy target a distribution over choices rather than a mixture of choices and
bookkeeping.

A ruleset that claims the **encoder reserve** (`configs/rules/README.md`) appends two more blocks
— `CHOOSE_LANE(side, lane)` at `2·L` and `CHOOSE_OPTION(k)` at 4 — for 1334 at `S = 16`.
Appended, never inserted, which is what keeps the base head an exact prefix of the extended
one and makes `nn widen` a scatter rather than a re-derivation.

**Observation encoding: 3300 floats per observer** at the default config, dominated by the
board tensor of `3 lanes × 2 sides × 16 slots × 33 features = 3168`. Sides are ordered
`[observer, opponent]`, so the tensor is always from the observer's point of view and the
network never learns a seat convention. The remaining 132 are scalars (phase, actions
remaining, hand and pile sizes, discard rank counts, lane-derived counts) plus **belief
features**: unseen-card rank counts from this observer's perspective. Those never reach zero
uncertainty, because the 10 cards removed at setup stay permanently indistinguishable from
cards in the opponent's hand or base. The size tracks `encoding_slots` almost linearly, which
is why 21 slots gives `obs_dim = 4290` and every command in a run has to agree on it.

**Search.** Information-set MCTS with per-simulation determinization, PUCT over the policy
prior, and the value head in place of rollouts. Every agent decides from a sampled world, never
from the state it is handed.

**Training loop.** Rust self-play writes `.d52sp` trajectory shards; Python replays them into a
buffer, fits, and writes a `.d52nn` checkpoint; a gate promotes a candidate only when it beats
the incumbent over enough games to have an interval.

⚠️ **Self-play's share of a generation is a ratio you choose, not a constant of the loop.** This
file used to quote 87%; that was measured on Phase 3's shape and stopped describing the current
one when the gate grew and generations shrank. The mechanism is that **a gate game costs ~3.3× a
self-play game** — the gate is uncapped net-vs-net at `gate.sims` while self-play is capped to a
mean of 88 (measured 2026-09-07 on lane `128×3`: 0.6 games/sec against self-play's 2.0). So what
sets the split is `selfplay.games` against `gate.games` + the panel, and every run so far:

| run | self-play games | gate | panel | self-play share of wall clock |
|---|---:|---:|---:|---:|
| `first` / `second` / `third` (Phase 3) | 3,000 | 200 | 0–150 | 91% / 86% / 85% |
| `fourth` / `fifth` (Phase 4, laptop) | 1,200 | 300 | 120 | 67% / 68% |
| `sixth` (Stage 1, lane + capping) | 1,400 | 300 | 100 | **53%** |

The gradient step is 2–4% throughout and has never been worth optimising — `runs/sixth` spent 30
seconds of a 21-minute generation on it. **Size a generation so the gate is a tax and not a
partner**: below ~6,000 self-play games at a 600-game gate the run spends more than half its
clock evaluating itself. `configs/train-12h.toml` targets 55–60% and says how to re-derive it.

**`duel52 replay`'s verbs**, since the board and the walk both use them:

| Verb | Action |
|---|---|
| `PLAY` | Put a card from hand, face-down, into a lane |
| `FLIP` | Turn one of your face-down cards face-up, firing its power |
| `ATK` | Attack: `lane L: your #a [card] -> opp #b [card]` |
| `PAIR` | Declare two same-rank cards on your side of a lane as a pair |
| `2ND` | A 10's Twinstrike: the second of its two targets |
| `NEXT` | Adaptive resolution order (§8): which pending power resolves next. Often forced, and then it shows a prior of 1.000 |
| `MOVE` | A Queen's Move: pull an allied card from another lane into hers |
| `PEEK` | A 4's Foresight: look privately at one face-down card, either side's |
| `BACK` | A 2's View: bottom a card from hand (house rule) or discard it, per `two_power` |
| `LANE` | Choose a lane. Reserve rulesets only (`configs/rules/README.md`) |
| `OPT` | Choose one of a power's options. Reserve rulesets only |

Numbering (`#1`, `#2`, …) is `display.rs`'s `column_slots` order, the same order the board
draws a column in and the same order the CLI menus use. It is the one place in the codebase
where lanes and cards are numbered from 1.

## Where things are

| Path | What |
|---|---|
| `engine/src/state.rs` | `GameState` and the queries the rules are written in terms of |
| `engine/src/apply.rs` | Combat and turn machinery. **Card powers no longer live here** — it dispatches to `powers/` |
| `engine/src/powers/` | One module per rank. Changing what the 3 does touches `three.rs` and nothing else. `mod.rs` holds `PowerId`, the hooks and the dispatch |
| `engine/src/damage.rs` | `DamageSource` and the damage queue. Why damage is a FIFO and not recursion, and what keeps a death-trigger cascade finite |
| `engine/src/cardvalue.rs` | `PLAN.md` §4's card value table, and the null control that makes it readable |
| `engine/src/legal.rs` | Legal-action enumeration |
| `engine/src/config.rs` | Every tunable; the three variant presets |
| `engine/src/testkit.rs` | Building positions by hand, for tests and Phase 5 probes |
| `engine/src/display.rs` | Rendering a board and an action for one observer. The only place lanes and cards are numbered from 1, and the only definition of the order a lane's cards are drawn in (`column_slots`). `Focus` is the red highlight the CLI puts on a card while its number is being typed — decoration only, and it can never add a character to the board |
| `engine/src/menu.rs` | Reshapes the flat legal-action list into the CLI's question tree — verb, then card, then lane only when the card is in more than one — with every verb and lane number fixed to the thing it picks. `Menu::focus` turns a number back into the cards it names, which is what the board highlights |
| `engine/src/record.rs` | The JSONL game record: `(config, seed, chosen indices)` replays a game exactly. `walk` **verifies** rather than decodes — a record that no longer reproduces its own outcome is refused, which is what stops a rules change turning the corpus into games nobody played. Hand-rolled JSON, because the engine has no dependencies |
| `engine/src/sandbox.rs` | A position entered by hand from one seat, for `duel52 sandbox`. The edit log *is* the position (undo and the save file both replay it), the pile is derived, and engine steps ask about anything they would reveal. `engine/tests/sandbox.rs` checks it against real games |
| `engine/src/determinize.rs` | Sampling a world from an information set. Every search agent goes through it |
| `engine/src/encode.rs` | Observation and action tensors, and the layout hashes that pin them |
| `engine/src/nn/` | Weights, the `.d52nn` checkpoint format, and the reference forward pass. `mlp.rs` is the flat network and dispatches to `lane.rs`, the lane-equivariant one, on `arch.kind` |
| `engine/src/nn/lane.rs` | The lane-equivariant forward pass. Its module header carries the equations both languages implement |
| `engine/src/agents/` | The five ladder rungs plus `netpolicy`, `netmcts` and `netsample` (a checkpoint's policy sampled — how an R-NaD net plays), the `rebel` agent's spec (its search is `rebel.rs`), and the evaluation in `eval.rs` |
| `engine/src/selfplay.rs` | Self-play generation and the `.d52sp` trajectory shard |
| `engine/src/ladder.rs`, `elo.rs` | Round robin, and the Bradley–Terry rating fit. `run_games` is the threaded, batched game loop; `GameSink` is how a second consumer gets whole games out of it without a second copy of the batching |
| `engine/src/probe.rs` | Instrumented play — where the Phase 2 findings come from. Also `CardRecord`, the per-card life the analysis corpus is written from |
| `engine/src/analysis.rs` | The analysis corpus: `games.csv`, `cards.csv`, `meta.json`. Writes down what happened rather than deciding what to measure |
| `engine/tests/` | One named test per ruling, named for its rule section |
| `bindings/src/lib.rs` | PyO3 wrapper; `Game.observation()` is the filtered per-player view. `GameBatch` is many games at once for R-NaD's actor: it writes observations and legal masks into caller-owned buffers across threads, and decodes and legality-checks the actions it is handed |
| `py/duel52/nn/` | The PyTorch model and checkpoint I/O. **Never an encoder** — see below |
| `py/duel52/train/` | The AZ loop: replay buffer, trainer, generation driver. Gradients only |
| `py/duel52/rnad/` | The R-NaD learner (`PLAN.md` item 8), beside `train/`: `core.py` is the reference arithmetic, `actor.py` plays a batch through `GameBatch`, `learner.py` is one step over the four networks, `loop.py` is the run. Imports `train/`'s config classes; `train/` never imports it |
| `py/duel52/lanes.py` | `FINDINGS.md` F4.3's lane-symmetry metric, for one checkpoint. Analysis; the permutation tables it compares against come from `encode.rs` |
| `engine/src/pbs.rs` | ReBeL's engine support: `splice`, `splice_world` (any ruleset, weighted on the shared deck), `public_key`, `info_key`, `expand`, `advance_forced`. `determinize.rs` gained `determinize_public` (a knower mask of 0) |
| `engine/src/rebel.rs` | ReBeL's search in Rust — roots, tree, CFR, the PBS leaf net, and `RebelAgent` (`rebel:<path>`). Python's solver, ported; `py/tests/test_rebel_parity.py` holds them equal. `engine/tests/rebel_search.rs` is its named tests |
| `py/duel52/rebel/` | ReBeL: subgame tree and CFR over sampled worlds, the PBS value net, actors, the rebel-style trainer, the AlphaZero match and the records corpus. `export.py` writes the value net as a `.d52nn` |
| `py/duel52/analysis/` | The comparison document. `metrics.py` is the registry — **one function per question**, and that is the file to edit to add one. `stats.py` holds the deal-clustered intervals every table uses; `charts.py` is dependency-free SVG |

Three structural points that are easy to undo by accident:

- **An agent must decide from a determinized world, not from the state it is handed.**
  `Agent::choose` receives engine-side ground truth because the engine is the authority on
  legality, so nothing structural stops an agent reading the opponent's hand. The guard is
  `phase2_no_agent_reads_hidden_information`: a sampled world is in the same information set
  as the real one, so an honest agent must return the same action from either. This is not
  only about search — it caught the *greedy* agent, because applying a candidate action to
  the real state reveals ranks (flipping your own base card, killing a face-down card into
  the public discard). If it fails, the agent is cheating, not the test.
  **Adding an agent does not enrol it automatically** — the test iterates the hardcoded
  `TEST_ROSTER` in `engine/tests/agents.rs`, so a new rung has to be added there by hand.
  The Phase 3 encoder has the same obligation and its own version of the test:
  `phase3_observation_is_a_function_of_the_information_set`, which asserts the observation
  tensor is bit-identical between a state and a determinized world.

- **Sub-decisions are separate zero-cost decision nodes on a stack** (Architecture, above). A 5
  that flips a King that re-empowers the lane resolves correctly because of this. Collapsing
  them into one big action would blow up the branching factor and break §8's adaptive
  ordering.
- **Cards are tracked by `CardId`, never by slot.** Slots compact on death and shift when a
  Queen moves a card, so anything remembered across a resolution step holds ids.

- **Nothing outside `powers/` may branch on a `Rank` to decide behaviour.** Read
  `card.live_power(&config)` and ask the `PowerId` — `taunts()`, `is_nimble()`,
  `retaliate_mode()`. `live_power` returns `None` for a face-down card, which is `game_rules.md`
  §6's "powers are inert while face-down" made structural rather than remembered. A
  `rank == Rank::EIGHT` in `state.rs` or `apply.rs` is a bug: it silently ignores the ruleset.
  Inside `powers/`, **no match carries a `_ =>` arm**, so a new `PowerId` variant is a compile
  error everywhere it is not handled. And **a variant carries no data**: a number that varies
  within a power's shape gets a second *name* (`ThreeTrapVengeance1`, `ThreeTrapVengeance2`),
  never a config key that only applies under another key's value — `from_config_str` cannot
  reject such a key when it is inapplicable, and an inert-but-hashed key gives two descriptions
  of one game different `rules_hash`es.

- **Damage is a FIFO queue, and a cascade is finite for two specific reasons.**
  `enqueue_damage` / `drain_damage` in `apply.rs`, with `DamageSource` in `damage.rs`; a death
  trigger's damage lands after everything already in flight. Recursion here dropped the second
  of two vengeance 3s hit by one Twinstrike. Retaliation cannot chain because
  `DamageSource::attackers()` is empty for non-attack damage. Death triggers can chain (the 2's
  Blast does), and what bounds them is that every one fires only on a **face-down** card, which
  then leaves play or turns face-up, and nothing turns a card face-down again. ⚠️ A death trigger
  that fires face-up, or a power that turns a card face-down, breaks that bound; `MAX_CASCADE` is
  a backstop, and `rulesets.rs`'s ply-cap invariant is what catches it.

- **`rules_hash` is not `obs_layout_hash`, and the difference is the point.** The encoder is
  rank-agnostic, so **changing what a card does moves no layout hash** — that is what lets
  `--init-from` warm-start a rules experiment from the current champion and turns 24 hours
  into 3. It also means a shard or checkpoint from another ruleset is *indistinguishable on
  shape alone*, which is why `rules_hash` exists. It is checked where a cross-ruleset number
  would be read as a result — `Shard::read`, `ladder`, `match`, `probe`, `card-value`, and the
  Python replay buffer — and deliberately **not** in `Weights::load`, because generation 1 of
  every warm-started run is legitimately cross-ruleset. The same reason is why the loop passes
  `match --warm-start-gate` to a warm-started run's gate and panel: the incumbent is the copied
  checkpoint until a candidate replaces it, and without the flag every modded warm start died
  scoring its baseline. ⚠️ **The four `split-az-*` checkpoints in `models/` carry no rules stamp**,
  so they are refused under a modded ruleset and accepted with a warning under canonical. The
  `traps-` and `base-` files are stamped.
  `configs/rules/README.md`, "Provenance".

- **There are exactly two encoder layouts, and which one a ruleset gets is derived from its
  powers.** `GameConfig::extended_encoder()` is true when some installed power claims the
  **encoder reserve** (`configs/rules/README.md`): a per-card status flag, one of the five spare
  `phase_onehot` positions, or the `CHOOSE_LANE` / `CHOOSE_OPTION` policy blocks. Everything
  the reserve adds keys off that one predicate, so:
  - **the canonical layout is byte-identical to the pre-reserve build** — `obs b1355a841a1fdc4a`
    at 21 slots, the value in every checkpoint header in `models/`, so nothing that exists
    today stops working;
  - **every reserve ruleset shares one extended layout**, so the break is paid once however
    many arrive (4290 → 5303, 2194 → 2204 at 21 slots).

  `engine/tests/rulesets.rs::no_ruleset_moves_the_encoder_layout` asserts both halves, and
  fails if the registry ever holds only one kind — an invariant that compares nothing is worse
  than none. ⚠️ It is **derived, never a config key**: a ruleset that installed a flag-using
  power but forgot to set a key would write a status nobody encodes, and the network would
  simply never learn the mechanic. `reserve_declaration_matches_what_each_power_uses` is what
  makes that unrepresentable — it requires each power's `needs_extended_encoder()` to be an
  `==` with what the power actually uses, not merely to imply it. ⚠️ The other silent failure:
  `CHOOSE_LANE` is lane-indexed, so `encode::action_permutation` must relabel it. A table that
  left it fixed would still be a bijection composing as S₃ and pass every structural test,
  while the lane network routed one lane's logit through another's weights —
  `reserve_lane_permutations_relabel_choose_lane` is the guard.

- **There is exactly one encoder, and it is in Rust.** `engine/src/encode.rs` owns the
  feature layout; Python reaches it through `Game.encode_observation()` and gets its
  dimensions and layout hashes from `duel52.encoding_spec()`. A second copy of the layout in
  Python would let the trained function and the evaluated function drift apart *silently* —
  nothing crashes, the agent is merely bad, and the natural suspect is the training run. The
  checkpoint header carries both layout hashes and `Weights::load` refuses a mismatch, which
  turns that into a one-line error. Never compute a layout hash outside `encode.rs` — and never
  derive a **lane-permutation table** outside it either. `encode::lane_permutations` publishes
  the six exact relabellings (`PLAN.md` §4.2a) and Python only gathers with them; a table
  computed in Python would be a second reading of the layout, and a wrong one trains the network
  on mismatched targets with nothing crashing to say so. The same holds for
  `encode::lane_structure` (`PLAN.md` §4.2b), which says *which lane owns* each observation
  float and each logit — the lane-equivariant network shares one weight matrix across the three
  lanes on the strength of it, so a wrong table routes lane 2's board through lane 1's weights
  and produces an agent that is merely bad.
  `phase4_lane_structure_agrees_with_the_permutations` checks the two tables against each
  other rather than transcribing the layout a third time.

- **The analysis corpus has three conventions, and breaking any of them is silent.**
  1. **The opening hand is taken at the start of each player's *own* first turn**, not at
     setup. `GameState::new` performs P0's opening draw (§2), so "the hand at setup" is six
     cards for P0 and five for P1, and every per-rank win rate would carry that asymmetry as
     if it were a fact about the card.
     `analysis_the_opening_hand_is_taken_symmetrically` pins it.
  2. **Turns in the document are the player's own turns, 1-based.** The engine counts plies
     and P0 owns the even ones, so a mean over raw plies is half a turn later for P1 for no
     reason anyone cares about. The CSV stores plies; `metrics.own_turn` converts.
  3. **Every interval is clustered on the deal.** Both games of a colour-paired deal hold
     the same cards and forty card rows come out of one shuffle, so an unclustered interval
     is too narrow — by about √2 for the paired games alone. `stats.clustered` is the only
     estimator, so no metric has to remember.
  And one for the engine side: `GameSink::take_game` is called **in game order** within a
  shard, which `ladder.rs` achieves by sorting the batched path's finished games. A sink that
  averages per-game floats — `probe`'s concentration figures, and every clustered mean here —
  would otherwise depend on `--eval-batch` in its last bits.
