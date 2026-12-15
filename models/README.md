# Shipped checkpoints

A `.d52nn` checkpoint is the whole agent: weights, the architecture that reads them, and the
two layout hashes that pin it to an encoder. `Weights::load` refuses a checkpoint whose
hashes do not match the build loading it, so a stale model fails with a one-line error rather
than by quietly playing badly.

Checkpoints here are tracked in git as ordinary blobs — no LFS, nothing to install. The
flat-trunk checkpoint is ~3.6 MB, which is what a 949k-parameter fp32 net costs; the
lane-equivariant `128 × 3` is 1.7 MB, because sharing one trunk across the three lanes
*halves* the parameter count while making the network stronger. The `128 × 6` checkpoints are
2.3 MB: twice the depth, and still smaller than a flat net, because depth is linear in the
blocks where width is quadratic.

**A name is `duel52-<rules>-<learner>-<run>`.** The rules are `split`, `base` or `traps`
(`two-blast-four-bomb`); the learner is `az` (the AlphaZero loop, `py/duel52/train/`), `rnad`
(`py/duel52/rnad/`) or `rebel` (`py/duel52/rebel/`); the run is its directory under `runs/` for a laptop run (`fifth`, `seventh`)
or the box and clock for a rented one (`32c24h`, `3h`). Each file is its run's best, except where
a name ends in `-genNNN`: that is a second file from the same run, kept for a reason its row
gives. Earlier checkpoints of the flat lineage, `split-az-third` and `split-az-fourth`, are not
shipped but are still the reference several findings were measured against; their sections at
the end of this file say where each lives in `runs/`.

> **Note on the citations below.** `PLAN.md` and `FINDINGS.md` were rewritten on 2026-09-05.
> `PLAN.md` no longer has numbered sections, so a `§4.x` reference here points at
> `archive/PLAN.md`; the same goes for any `FINDINGS.md` F1.x, F2.x or F3.x, which are in
> `archive/FINDINGS.md`. F4.1, F4.3 and F4.5 still resolve in the live file. The measurements
> in this document are unchanged and were not re-run.

| File | Variant | Slots | Params | Provenance |
| --- | --- | --- | --- | --- |
| **[duel52-split-az-32c24h.d52nn](duel52-split-az-32c24h.d52nn)** — the default | `split` | 21 | 604,005 | `train-24h-32c`, 24 h on 32 rented cores, lane-equivariant `128 × 6` **from a random init** |
| [duel52-split-az-32c24h-gen039.d52nn](duel52-split-az-32c24h-gen039.d52nn) — the same run's last generation | `split` | 21 | 604,005 | As above; generation 39, kept because it is **not** the same file as `best` |
| [duel52-traps-az-32c24h.d52nn](duel52-traps-az-32c24h.d52nn) — **`two-blast-four-bomb` rules** | `split` | 21 | 604,005 | `train-24h-32c-mod-traps`, 24 h on 32 cores, lane `128 × 6` from a random init. **Not a canonical-rules agent** |
| [duel52-base-az-32c24h.d52nn](duel52-base-az-32c24h.d52nn) — **`base` rules (shared deck)** | `base` | 21 | 604,005 | `train-24h-32c-base`, ~23.3 h on 32 cores, lane `128 × 6` from a random init. **Not a split-deck agent** |
| [duel52-base-rnad-3h.d52nn](duel52-base-rnad-3h.d52nn) — **`base` rules, R-NaD** | `base` | 21 | 604,005 | `rnad-3h-base`, 3.5 h on the 12-core laptop, lane `128 × 6` from a random init. Plays by sampling its policy (`netsample:`) |
| [duel52-split-rebel-10h.d52nn](duel52-split-rebel-10h.d52nn) — **ReBeL** | `split` | 21 | 636,773 | `rebel-d1k16-10h`, 10 h on a laptop, lane `128 × 6`, value net warm-started from `split-az-32c24h`. Plays by search only (`rebel:`) |
| [duel52-split-az-seventh.d52nn](duel52-split-az-seventh.d52nn) — superseded | `split` | 21 | 455,013 | Phase 4 `train-7h`, warm-started from `runs/sixth`, lane-equivariant trunk |
| [duel52-split-az-fifth.d52nn](duel52-split-az-fifth.d52nn) — superseded | `split` | 21 | 949,267 | Phase 4 `train-3h`, warm-started from split-az-fourth, lane augmentation |

**Play `split-az-32c24h`.** The other split-deck files are kept as **reference points, not as
second options**: `split-az-fifth` is the agent `split-az-seventh` had to beat, and
`split-az-seventh` is the agent `split-az-32c24h` had to beat. Every Phase 3 finding is measured
on `split-az-third`, and every Phase 4 number against it. All eight files load into the same
build — the layout hashes have not moved since `split-az-third`.

⚠️ **The split-deck AlphaZero files are three roots, not one chain.** `--init-from` matches
tensors by name and shape, so it refuses across any two of them and each had to start from a
random init:

| root | trunk | why it could not warm-start from the one before |
| --- | --- | --- |
| `split-az-third → split-az-fourth → split-az-fifth` | flat `128 × 3` | — the first |
| `split-az-seventh` | lane `128 × 3` | the lane-equivariant architecture shares no tensor *name* with the flat one (`runs/sixth`, unshipped, which lost to split-az-fifth 0.3175) |
| `split-az-32c24h`, `split-az-32c24h-gen039` | lane `128 × 6` | same names, wrong *shape* — six blocks against three. Taking `blocks = 6` is therefore a decision to spend the run's first generations re-learning what split-az-seventh already knew |

---

## duel52-split-az-32c24h.d52nn

**The strongest Duel 52 agent that exists**, and the first one a laptop did not make. It is
`PLAN.md` item 7 — the from-scratch run on rented cores — finally run: **24 hours on 32 cores**,
the lane-equivariant architecture at **twice the depth** of every checkpoint before it, starting
from a random init.

**What the extra depth is for.** `split-az-seventh` is `128 × 3`. This is `128 × 6`, and the choice
of depth over width is the whole design. In the search path the input layer walks only the
observation's ~205 non-zeros and the policy head is masked to ~21 legal logits, so **the trunk
is the entire cost** — and a trunk's cost scales as `(B/3)·(W/128)²`. Width is the quadratic
term. Six blocks at width 128 cost ~1.5× a `128 × 3` game; `192 × 6` would have cost 3.1× and
bought roughly 21 generations instead of 46, which is too few policy-improvement iterations for
a loop starting from noise however much capacity it has.

**Why from scratch, when a warm start was genuinely competitive.** `--init-from` refuses a
checkpoint whose trunk disagrees with `[net]`, so taking `blocks = 6` *means* a random init —
and the config says plainly that at 32 cores the alternative was close: `128 × 3` warm-started
from split-az-seventh would have got 55% more games *and* a +167 Elo head start. The case for from
scratch is that it is the only one of the two that produces something a laptop could not have,
which is what item 7 exists for. The result below is that case being made good.

### How it was made

```bash
.venv/bin/python -m duel52.train run --config configs/train-24h-32c.toml \
    --run-dir runs/eighth
```

| | |
| --- | --- |
| Config | `configs/train-24h-32c.toml` |
| Started from | a **random init** — there was nothing with a matching trunk to start from |
| Seed | `30000000` |
| Variant | `split`, `two_power = bottom`, `encoding_slots = 21`, `stalemate_value = 0.0` |
| Self-play | 24,000 games per generation at 256 simulations, playout-cap randomised to 32 for 3 decisions in 4 |
| Gate | 512 games at 256 simulations, promote at 0.52 |
| Fit | batch 1024, 0.5 epochs of a 4-generation buffer, LR steps at generations 21 and 39 |
| Wall clock | **24 h on 32 cores**, `threads = 32`, `eval_batch = 64` |
| Network | lane-equivariant, width 128, **6 blocks**, value head 128 → 604,005 parameters |
| `obs_dim` / `action_dim` | 4290 / 2194 |
| `obs_layout_hash` | `b1355a841a1fdc4a` |
| `action_layout_hash` | `5169f9461d627b39` |
| SHA-256 (`best`) | `59f1fa48b5358415adfa5a0bf348d1c3204772641c5b049211938b583e28fecf` |
| SHA-256 (`gen039`) | `995e518098d9f26d98630400611923986cac67683041e233fa83e9e63720fdbd` |

⚠️ **The run directory did not come back from the rented box, so the rows above that describe
the *plan* are the config's and not the run's record.** What the two checkpoints themselves
prove is the network shape, the layout hashes and that generation 39 was reached; the config
predicted ~46 generations of 24,000 games. Generations played, generations promoted, the
positions actually seen and the true wall clock are **not recoverable from this repo** — they
are in `runs/eighth/log.jsonl` on a machine that no longer exists. A future rented run should
copy `log.jsonl` back with the checkpoints; it is 20 KB and it is the whole provenance.

⚠️ **`best` and `gen039` are different files** — the SHA-256s differ — so the best-ever
checkpoint is from a generation before the last. That is the ordinary case and is why the two
ship together: the gate promotes on a 0.52 threshold, so a run's final generation is not
reliably its strongest. **`best` is the one to play.**

⚠️ **Neither carries a rules stamp**, because both predate it. `match` and `ladder` say so on
every run: *"carries no rules stamp, so which variant it was trained on cannot be verified."*
The layout hashes still pin the *encoder*; what is unverifiable is the *ruleset*. Every
checkpoint written from now on is stamped.

### What it is worth

400 games at equal simulations, seeds from 1, colour-paired:

| opponent | score | record | Elo |
| --- | ---: | --- | ---: |
| `split-az-seventh@256` | **0.7488 ± 0.0424** | W299 L100 D1 | **+190** |

```bash
./target/release/duel52 match --games 400 --seed 1 --encoding-slots 21 \
    --a netmcts:models/duel52-split-az-32c24h.d52nn@256 \
    --b netmcts:models/duel52-split-az-seventh.d52nn@256
```

**+190 Elo over the previous champion, from noise, in one sitting on a rented box** — against
+189 for the whole of the first lineage across three runs, and +167 for the lane architecture's
own step. It is the largest single jump the project has measured.

Read it for what it is, though: **this run changed two things at once.** It is four times the
cores *and* twice the trunk depth, so the +190 does not decompose into "depth was worth X" and
"compute was worth Y". Separating them costs a second 24-hour run at `128 × 3` and has not been
done. What it does settle is item 7's actual question — whether rented cores produce something
the laptop could not — and the answer is yes.

⚠️ **This row and `split-az-seventh`'s do not chain.** +190 over split-az-seventh, with split-az-seventh at +167 over
split-az-fifth, would predict +357 against split-az-fifth; that number has not been measured and should not be
quoted. Elo is not transitive across a game that is not. A refit of the ladder with this agent
in it would also move every existing rating, the way adding `split-az-seventh` moved split-az-fourth and
split-az-fifth by +4 and +5 — see `FINDINGS.md` "The scale".

---

## duel52-traps-az-32c24h.d52nn

**The `two-blast-four-bomb` agent** (`configs/rules/two-blast-four-bomb.toml`): the 2 and the 4
become face-down traps. A 2 killed face-down deals 1 to every enemy card in its lane, and a 4
killed face-down kills its killer. It is `train-24h-32c.toml` with the ruleset swapped. It uses
the same trunk, generation size and clock, and it also starts from a random init, so nothing
it does with a 2 or a 4 comes from having learned the canonical cards first.

⚠️ **It plays a different game from every other file here.** It carries a rules stamp
(`two-blast-four-bomb/e108e420b08c8675`), so `match`, `ladder` and `probe` refuse it under the
canonical rules. `analyze` and `card-value` accept it only with `--allow-cross-ruleset`, and
the document flags that column. Its layout hashes are the canonical ones, because the ruleset
claims no encoder reserve.

### How it was made

```bash
.venv/bin/python -m duel52.train run --config configs/train-24h-32c-mod-traps.toml \
    --run-dir runs/mod-traps-32c
```

| | |
| --- | --- |
| Config | `configs/train-24h-32c-mod-traps.toml` |
| Started from | a **random init** |
| Seed | `40000000` (self-play seeds 40,000,000–41,535,999) |
| Rules | `two-blast-four-bomb/e108e420b08c8675`, `split`, `two_power = bottom`, `encoding_slots = 21`, `stalemate_value = 0.0` |
| Self-play | 24,000 games per generation at 256 simulations, playout-cap randomised to 32 for 3 decisions in 4 |
| Gate | 512 games at 256 simulations, promote at **0.50**. The panel is `random` and `greedy` only |
| Generations | **63**, 43 promoted. Never more than 2 refusals in a row |
| Games | 1,512,000 self-play games, ~200M positions (stride 2) |
| Wall clock | ~25.4 h on 32 cores (the sum of per-generation times in `log.jsonl`) |
| Network | lane-equivariant, width 128, 6 blocks, value head 128 → 604,005 parameters |
| `obs_layout_hash` / `action_layout_hash` | `b1355a841a1fdc4a` / `5169f9461d627b39` |
| SHA-256 | `4b945de60be49af6a3ad21c01612463cad9f83c242d4497f07e00e49a5aa2aee` |

**`best` and `gen063` are the same file** (same SHA-256), so the last generation is also the
best-ever, which is expected at a 0.50 threshold. It ships under the generation's name, per
`CLAUDE.md`: the file name is the agent name and the corpus key, and `best` would silently mean
another checkpoint if the run were ever resumed.

The gate's decisive score fell steadily: 0.98 at generation 1, 0.60 at 9, 0.53 at 25, 0.51 at
41, 0.50 at 57, and 0.528 ± 0.043 at 63. That is the convergence curve the config predicted. Both
panel rows sat at 1.000 from early on and say nothing past that point. Its `log.jsonl` is in
`runs/mod-traps-32c/`, unlike `runs/eighth`'s.

### What it is worth

**Not measured yet.** No other agent plays these rules, so there is no strength number. The
comparison it exists for is the analysis document, planned in `run-plans/2026-09-29.md`: the
same agent against `split-az-32c24h` at 4096 simulations, first under canonical rules and then
under its own.

---

## duel52-base-az-32c24h.d52nn

**The shared-deck agent** (`configs/rules/base.toml`): the rules as written, with one 52-card
deck instead of the red/black split (`game_rules.md` §9). It is `train-24h-32c.toml`'s recipe
on that ruleset, run on the slurm cluster as job 20 of `run-plans/2026-09-29.md`. It is that
run's generation 25 and its `best`.

It is at `encoding_slots = 21`, like every other file here. That is the shared deck's real
bound as well as the split deck's: the 26-card pile alternates 13/13, the house 2 leaves both
the pile and the hand unchanged, and nothing moves a card between sides, so one side of one lane
holds at most 5 + 13 + 3 = 21. It carries a rules stamp (`base-2026-09/8e5b455c61d08e5d`), so
it is refused under split-deck rules.

### How it was made

```bash
.venv/bin/python -m duel52.train run --config configs/train-24h-32c-base.toml \
    --run-dir runs/base-32c
```

| | |
| --- | --- |
| Config | `configs/train-24h-32c-base.toml` (in the run dir as `train.toml.used`) |
| Started from | a **random init** |
| Seed | `50000000` (self-play seeds 50,024,000–50,671,999) |
| Rules | `base-2026-09/8e5b455c61d08e5d`, `base`, `encoding_slots = 21`, `stalemate_value = 0.0` |
| Self-play | 24,000 games per generation at 256 simulations, playout-cap randomised to 32 for 3 decisions in 4 |
| Gate | 512 games at 256 simulations, promote at **0.50**. The panel is `random` and `greedy` only |
| Generations | **27**, 23 promoted, no resumes. **Generation 25 is this file**, and `best` |
| Games | 648,000 self-play games, 88.7M positions |
| Wall clock | 23.3 h on 32 cores (the sum of per-generation times in `log.jsonl`) |
| Network | lane-equivariant, width 128, 6 blocks, value head 128 → 604,005 parameters |
| `obs_layout_hash` / `action_layout_hash` | `b1355a841a1fdc4a` / `5169f9461d627b39` |
| SHA-256 | `a072f5e5b8267a9950f905cd4b943576d7b1e3da7f810b0689aa5c8a5d87af61` |

⚠️ **Trained under the old 10-pair rule.** The cluster checkout was cut before `0489f53`
(a pair of 10s deals 2 to each target, not 1 + 1). That commit moves neither `rules_hash` nor a
layout hash, so nothing in the file records it.

It got 27 generations in the clock against the mod-traps run's 63. Each generation took
~51 minutes, ~36 of them self-play, against ~24 minutes for a mod-traps generation. Why is not
measured; a longer game (136 decisions) is the suspect. The gate's
decisive score went 0.996 at generation 1, 0.58 at 10, 0.51–0.56 from 11 on, and gens 26 and
27 were refused at 0.493 and 0.497. Both panel rows sat at 1.000 from generation 10.
**Self-play favours the first player**: P0 won 57–58% from generation 13 on, against ~50% in
the first ten generations. Under the split deck the paired self-play corpora sit near 50/50.

### What it is worth

Against `base-rnad-3h`, the only other agent that plays these rules, it wins every comparison
by a wide margin: 0.97 policy against policy, and 0.92 with both sides searching at 256
simulations. That section has the table. There is no absolute strength number yet; the log's
suggested next step is the hand-written ladder under `configs/rules/base.toml`.

---

## duel52-base-rnad-3h.d52nn

**The first R-NaD agent** (`PLAN.md` item 8), on the shared-deck rules so it can be measured
against `base-az-32c24h`: same game, same rules stamp, same `128 × 6` lane trunk and the same
604,005 parameters. Only the learner and the compute differ. It is a sampled policy: R-NaD
learns a mixed strategy, so `netsample:` is how it plays, and `netpolicy:` (argmax) is a
different agent. It has a value head, linear rather than tanh, so `netmcts:` can search with it.

### How it was made

```bash
caffeinate -i .venv/bin/python -m duel52.rnad run --config configs/rnad-3h-base.toml \
    --run-dir runs/rnad-3h-base
```

| | |
| --- | --- |
| Config | `configs/rnad-3h-base.toml` |
| Started from | a **random init** |
| Seed | `110000000` (game seeds 110,000,000–111,806,591) |
| Rules | `base-2026-09/8e5b455c61d08e5d`, `base`, `encoding_slots = 21`, `stalemate_value = 0.0` |
| Learner | 256 games a step, learning rate 5e-4, `entropy_schedule_size = 600`, `target_network_avg = 0.0167` |
| Steps | **7,057**, 11 regularisation updates, 1.81M games. This file is the target network at the last step |
| Wall clock | 3.5 h of learner time on the 12-core M6 laptop (MPS), ~1.8 s a step |
| Network | lane-equivariant, width 128, 6 blocks, value head 128 (linear) → 604,005 parameters |
| `obs_layout_hash` / `action_layout_hash` | `b1355a841a1fdc4a` / `5169f9461d627b39` |
| SHA-256 | `3fc24706cff2368e8c2fd915a1602131df67282ea82357605e7ffa6035a1257b` |

⚠️ **Not bit-reproducible.** It ran on the laptop's GPU, whose kernels are not deterministic. The
run also died out of memory at step ~245, before the per-step MPS cache release existed, and
resumed from its step-173 save, so steps 174–245 were played twice and only the second pass
counts.

### What it is worth

The run's own evaluations, 1,000 games each, sampling its policy:

| step | vs `random` | vs `greedy` | vs `base-az-32c24h`'s policy (argmax) |
| ---: | ---: | ---: | ---: |
| 300 | 0.982 | 0.370 | 0.000 |
| 1,500 | 0.999 | 0.772 | 0.000 |
| 3,000 | 1.000 | 0.891 | 0.000 |
| 6,000 | 1.000 | 0.920 | 0.002 |
| 7,057 | 1.000 | 0.929 | 0.001 |

Against `base-az-32c24h`, 400 games each, seed 1, scored for this agent:

| comparison | score |
| --- | ---: |
| policy against policy, both sampled | 0.030 ± 0.016 |
| policy against policy, both argmax | 0.029 ± 0.016 |
| its policy against AlphaZero at 64 / 256 simulations | 0.003 / 0.000 |
| both searching, 64 simulations | 0.059 ± 0.023 |
| both searching, 256 simulations | **0.084 ± 0.027** |

**This compares a budget, not a learner.** It is 3.5 hours on a laptop against 24 hours on 32
cores. What it does show: R-NaD's value head is useful, because the gap narrows when both sides
search and narrows further with more simulations. Searching at 256 it beats `greedy` 400–0. Its
score against `greedy` was still rising slowly at the end, from 0.89 at step 3,000 to 0.93.

---

## duel52-split-rebel-10h.d52nn

**The first ReBeL agent shipped** (`PLAN.md` item 9, `FINDINGS.md` F9.2), trained by Abby Chriss
on a laptop. It plays canonical split-deck rules, and its value net has the same `128 × 6` lane
trunk as `split-az-32c24h`, which it was warm-started from. It has no policy of its own: every
decision is a solve, CFR over sampled worlds with this net scoring the leaves. Play it as
`rebel:<path>`. The header carries the search it trained with (depth 1, K = 16, 64 linear-CFR
iterations), and `@k:8,iters:32` overrides it.

```bash
./target/release/duel52 play --opponent rebel:models/duel52-split-rebel-10h.d52nn
```

### How it was made

| | |
| --- | --- |
| Config | `configs/rebel/duel52-d1k16-8h.toml`, resuming F9.1's 2-hour `baseline` at epoch 79 |
| Started from | `split-az-32c24h`'s trunk and value head, belief projections at zero |
| Seed | `1` |
| Rules | `canonical-2026-09/8a9767ea88977b84`, `split`, `encoding_slots = 21` |
| Games and solves | 25,787 self-play games, 3,653,404 solves, one training example each |
| Wall clock | 10.0 h of training (2 h + 8 h) on a laptop, 2026-12-12 and 2026-12-13 |
| This file | epoch **430**, the last: `runs/rebel-d1k16-10h/ckpt/epoch430.torchscript` converted with `duel52.rebel.export`, every ReBeL tensor bit-identical |
| Network | lane-equivariant, width 128, 6 blocks, value head 128, plus two 128 × 128 belief projections → 636,773 parameters. 95,460 of them are the policy head, copied from `split-az-32c24h` to fill the format and never read by ReBeL |
| `obs_layout_hash` / `action_layout_hash` | `b1355a841a1fdc4a` / `5169f9461d627b39` |
| SHA-256 | `cf64f53622e43a82429c50f6acaa9cb9dc56a62bce25301fc53709f32a1347a2` |

### What it is worth

Against `split-az-32c24h@256`, 400 games on the same deals, scored for this agent:

| played by | score | record |
| --- | ---: | --- |
| the Python search (F9.2) | 0.431 ± 0.049 | W171 L226 D3 |
| the engine, from this file | **0.429 ± 0.048** | W171 L228 D1 |

```bash
./target/release/duel52 match --a rebel:models/duel52-split-rebel-10h.d52nn \
    --b netmcts:models/duel52-split-az-32c24h.d52nn@256 --games 400 --seed 700000001
```

It is level with AlphaZero at 64 simulations (0.499) and well behind at 1024 (0.311), and it keeps
its cards face-down about twice as long. F9.2 has the full grid and what it does not show.

---

## duel52-split-az-seventh.d52nn

**Superseded by `split-az-32c24h`, which beats it 0.7488 at equal simulations.** The first of the
second lineage, and the strongest agent here until the rented-core run. Two things made it, and
only one of them is an idea about the game.

**The idea: the lane symmetry is built into the architecture rather than asked for.** Duel 52
is invariant under all six permutations of its lanes — `game_rules.md` contains no rule that
names a lane, orders them, or tells one from another. `split-az-fifth` chased that with data
augmentation and got most of the way (`FINDINGS.md` F4.5). This trunk runs **once per lane
with one shared set of weights**, and the lanes exchange information only through their mean,
so relabelling them permutes the policy exactly and leaves the value alone. A lane preference
is not merely small, it is **unrepresentable** — and the parameter count *halves*, because one
shared trunk replaces three lanes' worth of separate capacity.

**The engineering: self-play got 3.26x faster with bit-identical results.** Profiling found
94% of self-play CPU in the network's forward pass, running at ~14% of the chip's arithmetic
width — a dot product is a reduction, so one position cannot fill four-wide f32 units however
it is written. Evaluating many positions together fixes that, and the batch is taken **across
concurrent games, never inside a search**, so no game's search is altered and a shard is
byte-for-byte what an unbatched run would have written. That is what bought 80,000 games in a
night where the laptop previously managed ~18,000. `FINDINGS.md` F4.7.

### How it was made

```bash
.venv/bin/python -m duel52.train run --config configs/train-7h.toml \
    --run-dir runs/seventh --init-from runs/sixth/checkpoints/best.d52nn
```

| | |
| --- | --- |
| Config | `configs/train-7h.toml` (recorded in the run dir as `train.toml.used`) |
| Started from | `runs/sixth/checkpoints/best.d52nn`, **not** a random init and **not** a shipped model |
| Seed | `6000000`, spanning seeds 6,004,000–6,084,000 |
| Variant | `split`, `two_power = bottom`, `encoding_slots = 21` |
| Generations | 20 played, 11 promoted; **generation 19 is this file** |
| Self-play | 80,000 games, 11,172,838 positions, mean 88 PUCT simulations per decision |
| Wall clock | 6.96 h on an M-series Mac, 8 cores |
| Network | lane-equivariant, width 128, 3 blocks, value head 128 → 455,013 parameters |
| `obs_dim` / `action_dim` | 4290 / 2194 |
| `obs_layout_hash` | `b1355a841a1fdc4a` |
| `action_layout_hash` | `5169f9461d627b39` |
| SHA-256 | `a2b5e56a571780acd8d262ef5f568b99a9d220cfbd410c2f8b04eadb3b15a28f` |

### What it is worth

400 games at equal simulations, colour-paired on one seed set:

| opponent | score | record | Elo |
| --- | ---: | --- | ---: |
| `split-az-fifth@256` | **0.7238 ± 0.0436** | W288 L109 D3 | **+167** |
| `runs/sixth` best@256 (its own starting point) | 0.8700 ± 0.0328 | W347 L51 D2 | +330 |

It began the run losing to `split-az-fifth` 0.3175 (−133 Elo) and finished +167 — **a +300 Elo swing
in one sitting**, against +189 for the whole of the first lineage across three runs.

⚠️ The two rows do not chain: +330 over its own root, with that root at −133, would predict
+197 rather than +167. Elo is not transitive across a game that is not, and each row carries
±35–40 Elo of its own. The `split-az-fifth` row is the one to quote because it is measured directly
against the target rather than inferred through a third agent.

---

## duel52-split-az-fifth.d52nn

**Superseded by `split-az-seventh`, which beats it 0.7238 at equal simulations.** Produced by `configs/train-3h.toml`, and the
whole of what it changes is that **every training sample is shown under a random relabelling
of the three lanes**. Duel 52 is invariant under all six permutations of its lanes —
`game_rules.md` contains no rule that names a lane, orders them, or tells one from another —
so this is five extra exactly-correct views of every position, at zero extra self-play and
zero extra RAM. `FINDINGS.md` F4.3 is why it was worth doing: it measured split-az-fourth spending
real capacity on an arbitrary preference for lane 3.

### How it was made

```bash
.venv/bin/python -m duel52.train run --config configs/train-3h.toml \
    --run-dir runs/fifth --init-from runs/fourth/checkpoints/gen006.d52nn
```

| | |
| --- | --- |
| Config | `configs/train-3h.toml` (recorded in the run dir as `train.toml.used`) |
| Started from | `split-az-fourth` (`runs/fourth/checkpoints/gen006.d52nn`), **not** a random init |
| Seed | `4000000`, spanning seeds 4,000,000–4,012,000 |
| Variant | `split`, `two_power = bottom`, `encoding_slots = 21` |
| Generations | 10 played, 5 promoted; **generation 9 is this file** |
| Self-play | 12,000 games, 1,677,779 positions, 256 PUCT simulations per decision |
| Wall clock | 2.78 h on an M-series Mac, 8 cores (68% of it self-play) |
| Network | residual MLP, width 128, 3 blocks, value head 128 → 949,267 parameters |
| `obs_dim` / `action_dim` | 4290 / 2194 |
| `obs_layout_hash` | `b1355a841a1fdc4a` |
| `action_layout_hash` | `5169f9461d627b39` |
| SHA-256 | `5b858cc8ed2b6906892b4c63fdf8768d04efdfbf335ba57e27e2d8f6700ecd7d` |

**No layout hash moved.** Lane augmentation is a transform on training data and nothing else,
so `split-az-third` and `split-az-fourth` still load, every existing `.d52sp` shard is still valid, and the
engine plays exactly the game it played before. The file is byte-identical to
`runs/fifth/checkpoints/gen009.d52nn` and to that run's `best.d52nn`.

**Why "split-az-fifth" when the run calls it generation 9.** It is `runs/fifth`'s ninth generation and
the 31st generation of training counting the 22 it inherited, by the same rule that named
`split-az-fourth`: the run-local number would sort below its own predecessor on the shelf.

**The run stopped on the clock, not on a plateau.** `run.hours = 3.0` with `generations = 16`
as the backstop; ten generations came to 2.78 h and an eleventh would not have fit. The
learning-rate schedule was keyed to the twelve generations it was expected to finish, so the
last tier never arrived — generations 9 and 10 ran at 1/16 the starting rate as planned but
the run ended mid-schedule.

### How strong it is

At **equal simulations**, 400 games, `--seed 1`. The first row is the exit criterion §4.2a
set; the second puts all three checkpoints on one scale:

| | score (95% CI) | W–L–D | Elo |
| --- | --- | --- | ---: |
| `netmcts:split-az-fifth@256` vs `netmcts:split-az-fourth@256` | **0.6162 ± 0.0475** | 245–152–3 | **+82** |
| `netmcts:split-az-fifth@256` vs `netmcts:split-az-third@256` | **0.7475 ± 0.0426** | 299–101–0 | **+189** |

**+82 over split-az-fourth is the same margin split-az-fourth took over split-az-third** (0.6150 ± 0.0474, F4.1) — a
second three-hour laptop run bought as much as the second two-hour one, from a change that
costs 0.29 ms a batch rather than more compute. The two steps are consistent end to end:
81 + 82 = +163 against the +189 measured directly against split-az-third, which sits inside that
row's own +151 to +230 interval.

Head to head, 200 games each, `--seed 1`, with the two earlier checkpoints' figures from
their own sections:

| Agent | Opponent | split-az-fifth | split-az-fourth | split-az-third |
| --- | --- | --- | --- | --- |
| `netpolicy` (no search) | `random` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| `netpolicy` (no search) | `greedy` | **0.9900** ± 0.0138 | 0.9800 ± 0.0194 | 0.9400 ± 0.0329 |
| `netmcts` | `greedy` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9675 ± 0.0241 |
| `netmcts` | `ismcts:800` | **1.0000** ± 0.0000 | 0.9900 ± 0.0138 | 0.9300 ± 0.0354 |

⚠️ **Three of those four rows are now saturated and measure nothing.** 200–0 against
`ismcts:800` is the top of the hand-written ladder returning zero information about this
agent, which is why the ladder was not re-run for it — `PLAN.md` §4.7 retired that table at
split-az-fourth and this is the confirmation. Only the `netpolicy`-vs-`greedy` row still moves, and it
is worth reading because neither side searches: the policy head alone went 0.940 → 0.980 →
0.990 across the three checkpoints.

### What it does differently

**It has learned that the three lanes are interchangeable.** `python -m duel52.lanes`, 24
seeds, 128 (seed, opening rank) pairs — the metric `FINDINGS.md` F4.3 defined, which needs no
opponent and takes two seconds:

| 128 pairs | split-az-third | split-az-fourth | **split-az-fifth** | equivariant |
|---|---:|---:|---:|---:|
| opening prior on lane 1 / 2 / 3 | .317 / .328 / .354 | .320 / .277 / **.403** | **.328 / .331 / .341** | .333 each |
| value-head spread at node 2 (median) | 0.068 | 0.068 | **0.034** | 0 |
| policy TV between lane pairs (median) | 0.133 | 0.152 | **0.039** | 0 |
| top second action agrees across all three lanes | 24/128 | 82/128 | **114/128** | 128/128 |

Every row moves the right way and none of the earlier drift survives: split-az-fourth's opening bias
toward lane 3 (which held in 24 of 24 seeds) is gone, and the policy distance between two
positions that are exact relabellings of each other fell by a factor of four.

**And it is not merely a flatter policy**, which is the confound F4.3 flagged when split-az-third's
smaller TV turned out to be partly that. Scored on the same 10,240 positions, split-az-fifth is if
anything the *sharper* net — median top prior 0.384 against split-az-fourth's 0.380 and split-az-third's
0.320, mean policy entropy 1.714 nats against 1.730 and 1.865.

**The defect's price in nats is almost entirely paid off.** F4.3's last table, re-run
unchanged — `runs/fourth`'s generation-5 shard, stride 2, 20 batches of 512, seed 3, each
sample scored as recorded and again under one random lane relabelling. A perfectly
equivariant network scores the same on both, because the relabelling is exact:

| scored on the same shard | Δ policy loss | Δ value MSE |
| --- | ---: | ---: |
| split-az-third | 0.191 | 0.010 |
| split-az-fourth | 0.195 | 0.069 |
| **split-az-fifth** | **0.016** | **0.011** |

split-az-fourth paid 0.195 nats to be shown the same position under different lane labels; split-az-fifth pays
0.016. (The split-az-fourth row reproduces F4.3's published 0.194 / 0.066 to within the RNG path.)

Behaviourally, over the 400 games against split-az-fourth:

| | split-az-fifth | split-az-fourth |
| --- | ---: | ---: |
| cards in hand when lanes unlock | **6.95** | 6.52 |
| …in games won vs lost | 7.35 vs 6.28, gap **+1.07 ± 0.20** | 7.26 vs 6.05, gap +1.21 ± 0.22 |
| turns with nothing useful to do | **0.37** | 0.68 |
| flip rate | 0.94 | 0.92 |

The hoard grows again — 6.41 → 6.87 → 6.95 across the three checkpoints at the seam — and H2's
hoard-predicts-win gap clears its own interval for a third independent net.

**The held-out value head improved, and that was the second thing being tested.** The run's
fixed holdout (8,000 samples carved off generation 1's shard, never trained on, never
augmented) fell 0.6355 → 0.5907 over nine generations, monotonically after generation 4.
⚠️ That number is **not** comparable to split-az-fourth's 0.655: each run carves its holdout from its
own generation-1 self-play, so the two are scored on different positions. The within-run fall
is what is comparable, and `runs/fourth`'s was 0.870 → 0.655.

### Known limits

- **It has beaten a human, and the series is a pilot rather than a measurement.** Updated
  2026-09-06: the owner's record against split-az-third was 0–5, unrecorded. Against this checkpoint
  the recorded games are 1–1 at 8192 simulations and one loss at 128, so the owner leads 2–1.
  Five recorded games in total across three budgets on unpaired seeds. The six-seed paired
  rematch at one budget is the open item; `PLAN.md` item 1.
- **What the lane bias cost in Elo is still not separable from what three more hours cost.**
  The run changed one thing, so +82 is the change plus the extra generations together, and
  nothing here divides them. Claiming "lane augmentation is worth +82 Elo" would be reading
  more than was measured — the honest claim is that the mechanism moved (the table above) and
  the strength moved (the head-to-head), in one run that did both.
- **The trunk is still 128 × 3**, inherited from split-az-fourth by the warm start, and a warm start
  cannot change the shape of the network it inherits. `PLAN.md` §4.2 change 4 still wants six
  blocks and still needs the from-scratch run in `configs/train-big.toml`.
- **Trained only on `split`**, like both predecessors: the observation layout is per-variant
  and the hash check refuses `base` or `mirrored` outright.
- **The remaining 14 of 128 disagreements are real.** 114/128 is not 128/128, and the residue
  is what a data augmentation cannot reach: nothing in the architecture *enforces* the
  symmetry, so the network is still free to break it where the training distribution did not
  happen to correct it.

---

## split-az-fourth — not shipped

**Not in `models/`.** It is `runs/fourth/checkpoints/gen006.d52nn` (byte-identical to that run's
`best.d52nn`); use that path wherever an agent is named.

**Superseded by `split-az-fifth`, and the frozen Phase 4 reference** — the incumbent every
number in this file's top section is measured against, in the same role `split-az-third` played for
it. Produced by `configs/train-2h.toml` on the same laptop as its own predecessor, and the
whole of what it changed was the *teacher*: self-play
generates its policy targets at **256 simulations rather than 64**. `FINDINGS.md` F3.8 is why
— the policy target is the visit distribution, so training at 64 teaches the network to
imitate a search hundreds of Elo weaker than the same weights produce at 4096. The teacher
was capped, and this is the cap coming off.

### How it was made

```bash
.venv/bin/python -m duel52.train run --config configs/train-2h.toml \
    --run-dir runs/fourth --init-from runs/third/checkpoints/gen016.d52nn
```

| | |
| --- | --- |
| Config | `configs/train-2h.toml` (recorded in the run dir; generations 2–8 under `train.toml.used.from-gen002`) |
| Started from | `split-az-third` (`runs/third/checkpoints/gen016.d52nn`), **not** a random init |
| Seed | `3000000`, spanning seeds 3,000,000–3,009,600 |
| Variant | `split`, `two_power = bottom`, `encoding_slots = 21` |
| Generations | 8 played, 3 promoted; **generation 6 is this file** |
| Self-play | 9,600 games, 256 PUCT simulations per decision |
| Wall clock | ~1.9 h on an M-series Mac, 8 cores |
| Network | residual MLP, width 128, 3 blocks, value head 128 → 949,267 parameters |
| `obs_dim` / `action_dim` | 4290 / 2194 |
| `obs_layout_hash` | `b1355a841a1fdc4a` |
| `action_layout_hash` | `5169f9461d627b39` |
| SHA-256 | `3d499accba3b3af8c86ac2b09c0ac9f90abc2bcfb059f46f8a0b8567ef184bce` |

**Why "split-az-fourth" when the run calls it generation 6.** It is `runs/fourth`'s sixth generation,
and the 22nd generation of training counting the 16 it inherited. The run number would sort
below its own predecessor on the shelf, which is the one thing a filename here has to get
right. The file is byte-identical to `runs/fourth/checkpoints/gen006.d52nn`.

**The trunk is 128 × 3, the same as split-az-third, and that is a consequence rather than a choice.**
A warm start cannot change the shape of the network it inherits. `PLAN.md` §4.2 change 4 wants
six blocks; that needs a from-scratch run, which is what `configs/train-big.toml` is for.

### How strong it is

Against the checkpoint it was trained from, at **equal simulations**, 400 games, `--seed 1`:

| | score (95% CI) | W–L–D | Elo |
| --- | --- | --- | ---: |
| `netmcts:split-az-fourth@256` vs `netmcts:split-az-third@256` | **0.6150 ± 0.0474** | 244–152–4 | **+81** |

That is the honest headline, and it is worth more than the ladder row below because both
sides of it are real agents searching the same amount. On the frozen ladder, 400 games per
pairing, seeds from 1 (`FINDINGS.md` F4.2):

| agent | Elo | ± | vs. anchor |
|---|---:|---:|---:|
| **`netmcts:split-az-fourth@256`** | **+1788** | 58 | 1.000 |
| `ismcts:800` | +1052 | 15 | 0.998 |
| `flatmc:600` | +900 | 13 | 0.994 |
| `greedy` | +615 | 13 | 0.972 |
| `pimc:8x1` | +584 | 13 | 0.967 |
| `random` | +0 | 0 | 0.500 |

```bash
./target/release/duel52 ladder --games 400 --markdown --variant split --encoding-slots 21 \
    --agents random,greedy,flatmc:600,pimc:8x1,ismcts:800,netmcts:runs/fourth/checkpoints/gen006.d52nn@256
```

Head to head, 200 games each, `--seed 1`, scores for this checkpoint's side, with split-az-third's
figures from its own section for comparison:

| Agent | Opponent | split-az-fourth | split-az-third |
| --- | --- | --- | --- |
| `netpolicy` (no search) | `random` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| `netpolicy` (no search) | `greedy` | **0.9800** ± 0.0194 | 0.9400 ± 0.0329 |
| `netmcts` | `greedy` | **1.0000** ± 0.0000 | 0.9675 ± 0.0241 |
| `netmcts` | `ismcts:800` | **0.9900** ± 0.0138 | 0.9300 ± 0.0354 |

⚠️ The two `netmcts` rows are **not** a like-for-like comparison: split-az-fourth searches 256 and
split-az-third searched 64. The `netpolicy` rows are, because neither searches at all — and there the
policy head alone went 0.940 → 0.980 against `greedy`, which is the network improving rather
than the budget. Against `ismcts:800` it arrives at the endgame holding **8.36** cards to
`ismcts`'s 0.85, and has a turn with nothing useful to do **0.00** times a game against 2.40.

⚠️ **This is +1788 against split-az-third's +1476 and the difference is not +312.** Bradley–Terry pins
`random` at 0 and fits the rest to the whole graph, so pulling the top agent away stretches
everything below it — every hand-written rung moved up between the two tables without a line
of code changing. Ratings compare *within* one fit, never across two. Measured over the rungs
common to both, the gap is **+241 to +247**, and roughly three fifths of that is the larger
search budget rather than better weights. F4.2 has the full reconciliation.

### What it does differently

400 games against split-az-third, both at 256 simulations:

| | split-az-fourth | split-az-third |
| --- | ---: | ---: |
| cards in hand when lanes unlock | **6.87** | 6.41 |
| …in games won vs lost | 7.25 vs 6.30, gap **+0.94 ± 0.23** | 7.07 vs 5.98, gap +1.09 ± 0.25 |
| turns with nothing useful to do | **0.43** | 0.70 |
| flip rate | 0.91 | 0.88 |

It hoards slightly more and wastes fewer turns. The H2 hoard-predicts-win gap clears its own
interval for both nets, which makes it two independent agents showing the same thing rather
than one.

### Known limits

- **It has beaten a human.** Updated 2026-09-06: two recorded games against the owner at 4096
  simulations, both wins for this checkpoint, in `games/owner-vs-split-az-fourth.jsonl`. The owner's
  record against split-az-third was 0–5, unrecorded. Two games is not a series.
- **The value head is still the weak half.** It scores 0.655 held-out where split-az-third scored
  0.774 — a real improvement, and still only about a third of outcome variance explained on a
  ±1 target. `FINDINGS.md` F4.1.
- **Trained only on `split`**, like its predecessor: the observation layout is per-variant and
  the hash check refuses `base` or `mirrored` outright.
- **The run ended on a learning-rate schedule, not on a plateau.** Generations 7 and 8 scored
  0.493 and 0.488 at a rate 16× below where they started. It stopped improving because the
  schedule stopped it, which means the config has more in it, not that the method does.

---

## split-az-third — not shipped

**Not in `models/`.** It is `runs/third/checkpoints/gen016.d52nn` (byte-identical to that run's
`best.d52nn`); use that path wherever an agent is named.

**Superseded by `split-az-fourth`, and still the reference.** Every Phase 3 finding is measured on this
checkpoint, and it is the frozen opponent the Phase 4 run is scored against — so it is a
fixed reference point rather than a second thing to play.

The first trained Duel 52 agent, and as far as I know the first one that has ever existed.
Produced by the Phase 3 AlphaZero loop on `configs/train-fast.toml` — the two-hour laptop
config, a shakedown run rather than a compute-serious one.

It beats the top of the hand-written ladder by a wide margin, while searching twelve times
less. That says it is far ahead of anything else available to play against; it says nothing
about how close to optimal it is, because there is no stronger reference to measure it
against — and the one external check there is says it is not close: **the project owner beats
it 5–0.** Closing that gap is Phase 4's problem (a scaled-up run), and measuring how far it really
is from optimal is Phase 6's (local best-response, and the CFR cross-check on a scaled down
variant).

### How it was made

```bash
.venv/bin/python -m duel52.train run --config configs/train-fast.toml --run-dir runs/third
```

| | |
| --- | --- |
| Config | `configs/train-fast.toml` (recorded verbatim as `train.toml.used` in the run dir) |
| Seed | `1000000` |
| Variant | `split`, `two_power = bottom`, `encoding_slots = 21` |
| Generations | 19 trained on top of a random init; **generation 16 is this file** |
| Self-play | 57,000 games, 7.49M positions, 64 PUCT simulations per decision |
| Wall clock | 1.94 h on an M-series Mac, `device = auto` |
| Network | residual MLP, width 128, 3 blocks, value head 128 → 949,267 parameters |
| `obs_dim` / `action_dim` | 4290 / 2194 |
| `obs_layout_hash` | `b1355a841a1fdc4a` |
| `action_layout_hash` | `5169f9461d627b39` |
| SHA-256 | `03de8583a4a3b204e96972ea90de7cde9d84745d98ef83f467ba0d3fe10040f1` |

**`--encoding-slots 21` is mandatory.** `encoding_slots` is what fixes `obs_dim`, so a
command that leaves it at the default 16 will be refused by the hash check. 21 rather than
16 because of `FINDINGS.md` F3.1.

### Why generation 16

Each generation is gated: the candidate must score ≥ 0.55 against the incumbent over 200
games before it replaces it. Thirteen of nineteen candidates passed. Generations 17, 18 and
19 all failed (0.503, 0.543, 0.528 — every one inside its own ±0.069 confidence interval of
even), which is three consecutive refusals and ends the run by design.

So split-az-third is not "where we stopped", it is where measurable improvement stopped under this
config. Policy loss kept falling afterwards (2.02 → 1.94) without the resulting player being
any better, which is the shape of a run that has run out of the thing it was learning from —
64 simulations of search do not produce targets a 949k-parameter net cannot already fit.

### How strong it is

On the ladder, 200 games per pairing, seeds from 1:

| agent | Elo | ± | vs. anchor |
|---|---:|---:|---:|
| **`netmcts@64`** | **+1476** | 42 | 1.000 |
| `ismcts:800` | +981 | 19 | 0.996 |
| `flatmc:600` | +835 | 17 | 0.992 |
| `greedy` | +581 | 17 | 0.966 |
| `pimc:8x1` | +547 | 17 | 0.959 |
| `random` | +0 | 0 | 0.500 |

```bash
./target/release/duel52 ladder --games 200 --markdown --variant split --encoding-slots 21 \
    --agents random,greedy,flatmc:600,pimc:8x1,ismcts:800,netmcts:runs/third/checkpoints/gen016.d52nn@64
```

**+495 Elo clear of the previous best**, on one twelfth its simulation budget. Two cautions
about reading that number:

- **This does not compare to the frozen Phase 2 ladder** (`FINDINGS.md` F2.1), for two
  reasons and the second is the serious one. Elo is roster-relative and anchored at
  `random = 0`, and that roster had no net and used `pimc:32x1`. But F2.1 also **predates the
  §4 mandatory-action ruling**, so it was fitted on a game where players could pass. This is
  the first ladder run on the rules as they now stand. `ismcts:800` reading +1186 there and
  +981 here is two different games, not a rung that got worse.
- **±42 is the widest interval in the table**, because Elo is steep at these margins: an
  agent that scores 0.93 sits where a small change in score is a large change in rating. The
  gap is better read as "several hundred Elo" than as 495 ± 46.

That said, the fit and the direct measurement agree. A +495 gap predicts a 0.945 score
against `ismcts:800`; the head-to-head below measured 0.930 ± 0.035. Two independent routes
to the same answer.

### Head to head

Scores are for the checkpoint's side; 0.5 is even. 200 games each, `--seed 1`, variant
`split`, `two_power = bottom`.

| Agent | Opponent | Score (95% CI) | W–L–D |
| --- | --- | --- | --- |
| `netpolicy` (no search) | `random` | **1.0000** ± 0.0000 | 200–0–0 |
| `netpolicy` (no search) | `greedy` | **0.9400** ± 0.0329 | 188–12–0 |
| `netmcts@64` | `greedy` | **0.9675** ± 0.0241 | 193–6–1 |
| `netmcts@64` | `ismcts:800` | **0.9300** ± 0.0354 | 186–14–0 |

```bash
./target/release/duel52 match --a netmcts:runs/third/checkpoints/gen016.d52nn@64 \
    --b ismcts:800 --games 200 --seed 1 --encoding-slots 21
```

Two things in that table are worth more than the headline. The top rung falls to *one
twelfth* its simulation budget — 64 against 800 — so what the net contributes is not search
volume. And the policy head alone, argmax with no search whatsoever, already beats `greedy`
0.940; search on top of it is worth only another 0.027. Most of the strength is in the prior.

### What it does differently

`match` reports behaviour as well as score. Against `ismcts:800`:

| | `netmcts@64` | `ismcts:800` |
| --- | --- | --- |
| Cards in hand when lanes unlock | **7.98** | 1.00 |
| …in games it won vs lost | 8.09 vs 6.57, gap **+1.51 ± 0.73** | 1.14 vs 0.99, gap +0.15 ± 0.51 |
| Plays per game | 15.5 | 18.0 |
| Flip rate | 0.82 | 0.65 |
| Turns with nothing useful to do | 0.06 | 2.65 |

**The trained agent hoards, and the hoard predicts the win.** It arrives at the endgame
holding eight cards where the top hand-written rung arrives holding one, and within its own
games the winning ones are the ones where it held more — a gap of +1.51 cards that clears its
own confidence interval. Phase 2 looked for exactly this and found nothing (`FINDINGS.md`
F2.5), with the caveat that no agent on that ladder could hoard on purpose. This one can.

That is the first support hypothesis H2 has, and it is **not yet a finding** — it is one
pairing at one seed, and a between-agent difference cannot be told apart from a within-agent
one here. `PLAN.md`'s Phase 5 list already names the experiment that would settle it.

### Known limits

- **Trained only on `split`.** The observation layout is per-variant, so this checkpoint
  cannot be loaded against `base` or `mirrored` at all — the hash check will refuse it.
- **`stalemate_value = 0.0`** during training. It never mattered: since the §4
  mandatory-action ruling the engine cannot reach an engine-declared stalemate, so the term
  weighted nothing. See `FINDINGS.md` F3.6 for what it was guarding against.
- **Nothing here is a Phase 5 finding.** This checkpoint is an instrument that works, not a
  measurement of how Duel 52 should be played.
