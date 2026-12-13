# What a training generation actually does

A working note, written 2026-09-06, walking one generation of the training loop end to end in
plain terms. **Untracked and not maintained** — it is a thing to read and argue with, not a
document the code is held to. `PLAN.md` and `FINDINGS.md` are the ones that bind.

Every number below is generation 9 of `runs/fifth`, read out of that run's `log.jsonl`, or
measured directly off `runs/fifth/shards/gen009.d52sp`. That generation is the one that was
shipped as **gen031**, the current default agent (`models/duel52-split-gen031.d52nn` is
byte-identical to `runs/fifth/checkpoints/gen009.d52nn`).

---

## 1. What the model actually is

A function with adjustable constants. Concretely:

$$f_\theta : \mathbb{R}^{4290} \to \mathbb{R}^{2194} \times [-1, 1]$$

- **Input**: one position, encoded as 4290 real numbers by [encode.rs](engine/src/encode.rs).
- **Output**, two pieces: a vector of 2194 numbers, one per possible action, and a single
  number in [−1, 1].
- **θ** ("the weights", "the parameters") is a vector of **949,267 real numbers**. This is the
  only thing training modifies. `gen031.d52nn` is 3.6 MB because it is essentially those
  949,267 floats plus a header.

> ⚠️ **A correction to the first draft of this note, and a trap in `CLAUDE.md`.** The action
> table in `CLAUDE.md` totals **1324**, and that number is computed at `encoding_slots = 16`,
> the engine default. Every training config sets `encoding_slots = 21`, so gen031's policy head
> is **2194** wide, not 1324. The checkpoint header says so directly:
> `python -m duel52.nn inspect models/duel52-split-gen031.d52nn` prints `action_dim 2194`.
> Both numbers are correct for their own configuration; neither is correct for the other.

### 1.1 Why the input is 4290 numbers, and what `encoding_slots = 21` is doing

`encoding_slots` is **the number of card positions the encoder reserves per lane, per side.**
It is not a rule of the game — the game has no such limit. It is the width the tensor is cut
to, and the encoder **asserts** rather than truncating if a real board ever exceeds it, so
setting it too low crashes the run instead of silently dropping a card.

The observation is two blocks laid end to end. With `L = 3` lanes, `S = 21` slots and `R = 13`
ranks:

**Block 1 — the board.** One feature vector per slot, for every slot on both sides of every
lane:

$$L \times 2 \times S \times \text{slot\_features} = 3 \times 2 \times 21 \times 33 = 4158$$

The 33 comes from `SLOT_FEATURE_NAMES` in `encode.rs`, and is worth unpacking because it is
where most of the tensor goes:

| feature | width | |
|---|---:|---|
| `occupied` | 1 | is there a card here at all |
| `rank_onehot` | 13 | which rank — **all zero** if the observer may not know it |
| `rank_unknown` | 1 | the explicit "I cannot see this" flag |
| `face_up`, `is_base`, `entered_as_base` | 3 | |
| `damage_onehot` | 4 | 0–2 damage, plus a clamped overflow bucket |
| `max_hp_onehot` | 2 | 2 HP, or a face-up Jack's 3 |
| `frozen` | 1 | |
| `allowance_onehot` | 4 | attacks granted; a fresh Ace has 2 |
| `attacks_used_frac`, `can_attack_now` | 2 | |
| `paired`, `is_mine` | 2 | |
| **total** | **33** | |

The side axis is ordered `[observer, opponent]`, so the tensor is always from the mover's point
of view and the network never has to learn a seat convention.

**Block 2 — the scalars.** 132 numbers: phase one-hot, actions remaining, hand and pile sizes,
per-rank discard counts, lane aggregates, what the observer knows about the bottom of each
pile, and the **belief features** — `unseen_counts`, the per-rank count of cards this observer
has not seen. Those never reach zero uncertainty, because the 10 cards removed at setup stay
permanently indistinguishable from cards in the opponent's hand or base.

$$4158 + 132 = \mathbf{4290}$$

Two things fall out of this that are worth holding on to:

- **The scalar block does not depend on `encoding_slots`.** It is 132 at every slot count. Only
  the board block scales, and it scales exactly linearly: each extra slot adds
  $3 \times 2 \times 33 = 198$ floats. So $S = 16$ gives $3168 + 132 = 3300$, and
  $S = 21$ gives $4158 + 132 = 4290$. The difference between the two is $5 \times 198 = 990$.
- **`encoding_slots` also sets the output width**, which is why it has to be identical in every
  command of a run. The action blocks at $S = 21$:

  | block | formula | at S=21 |
  |---|---|---:|
  | `PLAY(rank, lane)` | $R \cdot L$ | 39 |
  | `FLIP(lane, slot)` | $L \cdot S$ | 63 |
  | `ATTACK(lane, atk, tgt)` | $L \cdot S^2$ | 1323 |
  | `PAIR(lane, a<b)` | $L \cdot S(S-1)/2$ | 630 |
  | `CHOOSE_SLOT(side, lane, slot)` | $2 \cdot L \cdot S$ | 126 |
  | `CHOOSE_RANK(rank)` | $R$ | 13 |
  | **total** | | **2194** |

  `ATTACK` is quadratic in $S$, so it is 60% of the head on its own, and going from 16 to 21
  slots costs 555 logits there alone.

This is what the **layout hashes** in the checkpoint header are for. `obs_layout_hash` is
`b1355a841a1fdc4a` and `action_layout_hash` is `5169f9461d627b39` for the 21-slot split layout.
They hash the *names and widths* above, not just the totals, so reordering two features without
changing the size still moves the hash. A checkpoint trained under one layout refuses to load
under another, which turns "the agent is mysteriously bad" into a one-line error.

### 1.2 What the two outputs mean

The 2194 outputs are called **logits** — arbitrary reals, not probabilities. You convert them
to a probability distribution with softmax, $p_\theta(a) = e^{z_a} / \sum_b e^{z_b}$, after
setting illegal actions to $-\infty$. That distribution is the **policy**: "what fraction of my
attention does each move deserve." The single number is the **value**: "what do I predict the
final result of this game to be, from the mover's point of view," where +1 = win, 0 = draw,
−1 = loss.

The network itself is small and boring on purpose: one linear layer $4290 \to 128$, a
LayerNorm, **3 pre-norm residual blocks** of width 128, then two heads off the same trunk — a
linear $128 \to 2194$ for the policy and a $128 \to 128 \to 1$ with a $\tanh$ for the value.
That accounts for all 949,267 parameters, and note where they live: the input layer is
$4290 \times 128 = 549{,}120$ of them and the policy head is another $283{,}026$. The
"thinking" middle of the network is under 100,000. It is mostly a lookup table with a small
reasoning core, which is normal for this kind of net and part of why self-play, not gradient
work, is the expensive half.

## 2. The vocabulary

**Sample** (= **row**, = "decision", = "training example"). A triple $(x, \pi, z)$:

- $x \in \mathbb{R}^{4290}$ — the encoded position
- $\pi \in \mathbb{R}^{2194}$ — a *target* probability distribution over actions, summing to 1
- $z \in \{+1, 0, -1\}$ — a *target* value

It is called a "row" because a collection of them gets stacked into a matrix, and each sample
is one row of it.

### 2.1 Buffer — what it slides over, and what that actually buys

The **replay buffer** is the pool of samples currently eligible for training: a sliding window
over the **6 most recent generations**, capped at 700,000 samples. At generation 9 it held
**503,331** rows — which is generations **4, 5, 6, 7, 8 and 9**, inclusive of the newest.

So yes: it is exactly "6 generations ago until now", and yes, the mechanism is simply that the
old ones are kept. A few details that matter:

- **Eviction is whole-generation FIFO.** [`ReplayBuffer.append`](py/duel52/train/buffer.py#L318)
  does `self.generations.pop(0)` until the window fits. Rows do not age out individually; a
  generation is in or out.
- **The 700k cap never fired in this run.** Steady state was $6 \times \approx 84{,}000 \approx
  503{,}000$, comfortably under. The cap is headroom against a run with longer games, not an
  active constraint here.
- **Sampling is uniform over the whole window, not per generation.** A generation with more
  decisions in it contributes proportionally more, which is deliberate — a longer game
  genuinely contains more positions.

**Now the tail-chase question, which is the interesting one.** You are right to be suspicious:
the window still contains the newest generation, so how does keeping five older ones help?

The failure mode being damped is a *feedback loop*, not staleness. The network generates its
own training data. Train only on the newest generation and the loop tightens to one step: if
the current net has developed a quirk — say it has stopped considering a line of play — then it
stops *generating positions* about that line, so the next generation's data contains no
evidence the quirk is wrong, so it trains the quirk in harder, so it generates even less
evidence. Nothing in the loss can correct an error the data no longer mentions. The network
converges to a confident, narrow, self-consistent, and possibly quite bad policy.

The window damps this in two ways:

1. **Dilution.** The newest generation is about 1/6 of every batch. Five-sixths of the gradient
   signal comes from positions generated by *earlier, different* versions of the network. In
   effect the net is trained against a small population of its own recent ancestors rather than
   against only itself, so a quirk has to survive contact with data from six different policies
   before it can compound.
2. **Variance reduction.** 84,000 rows is a small, highly correlated sample — consecutive
   positions from the same game are nearly identical, and 1200 games is not many. Drawing over
   503,331 rows from six independent self-play runs gives each gradient step a much less
   correlated estimate of what the loss surface actually looks like.

But be honest about the limit: **the window damps the loop, it does not break it.** All six
generations are self-generated, and the lineage is warm-started, so generation 4 and generation
9 are correlated — they are not independent opinions. The real defences against collapse are
elsewhere: the **gate** (⑦) refuses a candidate that cannot actually beat its predecessor over
the board, the **reference panel** (⑥) vetoes one that has quietly gotten worse against fixed
opponents, and **MCTS exploration** keeps generating positions the current policy would not
have chosen on its own. The buffer is one of four things holding the loop open, and on its own
it would not be enough.

### 2.2 Batch — and no, it is not a 512 × 4290 matrix in the buffer

**Batch**: 512 rows pulled from the buffer. 512 is `batch_size`.

Your guess is half right, and the half that is wrong is the more interesting half.

**It does become a 512 × 4290 dense matrix — but only at the last moment, and it never travels
alone.** There are three objects, not one, and they are built together:

| tensor | shape | what |
|---|---|---|
| `x` | 512 × 4290 | the encoded positions |
| `target` | 512 × 2194 | the policy targets $\pi$ |
| `value` | 512 | the outcomes $z$ |

**The policy target is not fetched later.** It is gathered in the same pass, from the same row
indices, and that co-location is the single invariant the whole trainer rests on —
[`_batch_from`](py/duel52/train/buffer.py#L206) says so in its docstring: *"row i of the batch
is one position's observation and that same position's policy target."* Fetching $\pi$
separately would be the easiest possible way to train the network on mismatched targets with
nothing crashing to tell you. (Under lane augmentation this invariant gets stricter still: $x$
and $\pi$ must be relabelled by the *same* permutation. See §4.)

**And the buffer does not store or hand over dense rows.** Both $x$ and $\pi$ are held in
**compressed sparse row** form — a flat array of column indices, a flat array of values, and an
offset array saying where each row starts. `sample_batch` gathers those, and the dense matrices
above are only materialised in [`_to_device`](py/duel52/train/trainer.py#L124), which allocates
zeros and scatters the nonzeros in.

That is not a micro-optimisation. Measured on gen009's shard:

| | nonzeros per row | of width | density |
|---|---:|---:|---:|
| observation $x$ | **136.4** (range 69–232) | 4290 | **3.2%** |
| policy target $\pi$ | **12.2** (range 1–38) | 2194 | **0.56%** |

A dense batch of observations is 8.8 MB; the sparse form is about 0.56 MB. Over 885 steps a
generation that is the difference between 7.8 GB and 0.5 GB of memory traffic, for identical
arithmetic.

The reason it is so sparse is the one-hots. The board block reserves $3 \times 2 \times 21 =
126$ slot-cells, each 33 floats wide, but a real Duel 52 position has maybe 15–25 cards on the
table. Every empty cell is 33 zeros. And within an occupied cell, `rank_onehot` contributes at
most one nonzero out of 13 — or *zero*, when the observer is not entitled to know the rank,
which is most face-down cards. Hidden information makes the tensor sparser, not denser.

$\pi$ is sparser still for a simple reason: it has support only on **legal** actions, and a
typical Duel 52 position offers about 12 of the 2194. The other 2182 logits are masked to
$-\infty$ and their target probability is exactly zero.

### 2.3 The rest of the vocabulary

**Draw**. One row being pulled into a batch. Pulls are uniform **with replacement** over the
buffer, so the same row can appear twice in one batch, and across a generation some rows get
pulled four times and others zero.

**Step** (= **gradient step**, = **optimisation step**). One modification of θ. Generation 9
took **885** of them.

**Epoch**. The step count re-expressed as multiples of the buffer:
$885 \times 512 / 503{,}331 = 0.90$. So the generation pulled about as many rows as the buffer
contains — but sampled randomly, not each exactly once.

## 3. One generation, in eight moves

This is [`step()`](py/duel52/train/loop.py#L457). Generation 9 took 1,013.8 seconds total.

**① Self-play — 689.5s (68% of the generation).** Rust, all cores. Play **1200** complete games,
both sides driven by the *current best* checkpoint. At every decision, run information-set MCTS
at **256 simulations**: sample a world consistent with what the mover knows, walk the tree, back
up. The search returns how many of those 256 simulations went down each branch, normalised —
that is $\pi$.

This is the load-bearing idea. $\pi$ is **better than the network's own raw policy**, because
256 simulations of lookahead corrected it. So $\pi$ is a teaching signal the network can
actually learn *from* rather than a restatement of what it already believes. When the game ends,
its result is written as $z$ onto every decision in it, from that mover's perspective.
Generation 9 produced **168,470 decisions** across 1200 games (140.4 per game). Games came out
P0 52.7% / P1 46.1% / draws 1.2%; the resulting *sample* labels, which are from the mover's
seat rather than a fixed seat, came out 50.1% win / 1.0% draw / 48.9% loss.

**② Into the buffer.** `sample_stride = 2` keeps every second decision — consecutive positions
in one game are nearly identical, so half is plenty — leaving **84,228** rows. These get
replayed through the Rust encoder to produce the $x$ vectors (the shard stores game records, not
tensors), then appended. The oldest generation falls off the back. Buffer: 503,331.

**③ Fit — this is the only part that touches θ.** Steps
$= \text{round}(0.9 \times 503{,}331 / 512) = 885$. Then 885 times over:

1. Draw 512 rows, assembling $x$, $\pi$ and $z$ together (§2.2).
2. Push $x$ through $f_\theta$, getting predicted logits and predicted values.
3. Compute how wrong it was:

$$L = \underbrace{-\sum_a \pi_a \log p_\theta(a)}_{\text{policy}} + 1.0 \cdot \underbrace{(v_\theta - z)^2}_{\text{value}}$$

   averaged over the 512 rows. The policy term is **cross-entropy** — see §3.1, which is where
   $H(\pi, p_\theta)$ and $D_{KL}$ get explained. The value term is plain squared error.
4. Compute $\nabla_\theta L$ — the gradient, all 949,267 partial derivatives, by the chain rule
   backwards through the network ("backpropagation").
5. If $\|\nabla_\theta L\|_2 > 1.0$, rescale it to norm exactly 1. That is `grad_clip`, and it
   stops one freak batch from throwing θ across the map.
6. Hand the gradient to **AdamW**, which nudges θ downhill. Not plain
   $\theta \leftarrow \theta - \eta \nabla$: it keeps running estimates of the mean and variance
   of each coordinate's gradient and scales each coordinate's step by them, plus a 1e-4 decay
   pulling θ toward zero. The base rate $\eta$ was $2\times10^{-3} \times 0.0625 =
   1.25\times10^{-4}$ at generation 9 — the `lr_schedule` tier that starts at generation 9.

Mean losses over the 885 steps: policy 1.864, value 0.568.

### 3.1 What $H(\pi, p_\theta)$ and $D_{KL}(\pi \| p_\theta)$ actually mean

Three quantities, all measured in **nats** (the natural-log unit of information — use $\log_2$
instead and you get bits). Throughout, $\pi$ is the target distribution from the search and
$p_\theta$ is the network's softmax.

**Entropy** — how spread out a distribution is, i.e. how uncertain the search itself was:

$$H(\pi) = -\sum_a \pi_a \log \pi_a$$

Read it as *the average surprise you feel when a move is drawn from $\pi$ and you know $\pi$.*
A search that put all 256 simulations on one move has $H = 0$: no surprise, nothing to learn.
A search that split evenly across $k$ moves has $H = \log k$.

**Cross-entropy** — the average surprise you feel when the move is drawn from $\pi$ but you
were *expecting* $p_\theta$:

$$H(\pi, p_\theta) = -\sum_a \pi_a \log p_\theta(a)$$

This is the policy loss, verbatim. Note the asymmetry: the weights $\pi_a$ come from reality,
the surprises $-\log p_\theta(a)$ come from your belief. Being confident about a move that
reality rarely plays is cheap; being *dismissive* of a move reality plays often is
catastrophic, because $-\log p_\theta(a) \to \infty$ as $p_\theta(a) \to 0$. That asymmetry is
the whole reason this is the right loss: it punishes ruling things out.

**Kullback–Leibler divergence** — the *excess* surprise, the part that is your fault:

$$D_{KL}(\pi \| p_\theta) = \sum_a \pi_a \log \frac{\pi_a}{p_\theta(a)}$$

It is $\ge 0$ always, and $= 0$ **if and only if** $p_\theta = \pi$ exactly. It is not a
distance — it is not symmetric, and it does not satisfy the triangle inequality — but it is the
natural measure of "how far is my belief from the truth" here.

The identity in the loss line is then just algebra:

$$H(\pi, p_\theta) = -\sum \pi_a \log p_\theta = -\sum \pi_a \log \pi_a + \sum \pi_a \log\frac{\pi_a}{p_\theta} = H(\pi) + D_{KL}(\pi \| p_\theta)$$

**Why that matters:** $H(\pi)$ depends only on the target, so **θ cannot change it**. It is a
constant with respect to the thing being optimised. Therefore minimising the cross-entropy is
*exactly* minimising $D_{KL}$ — driving $p_\theta$ toward $\pi$ — even though $D_{KL}$ is never
computed anywhere in the code.

A worked example with three legal moves. Suppose the search returned
$\pi = (0.7,\, 0.2,\, 0.1)$ and the network currently believes $p_\theta = (0.5,\, 0.3,\, 0.2)$:

- $H(\pi) = -(0.7\ln 0.7 + 0.2\ln 0.2 + 0.1\ln 0.1) = 0.802$
- $H(\pi, p_\theta) = -(0.7\ln 0.5 + 0.2\ln 0.3 + 0.1\ln 0.2) = 0.887$
- $D_{KL} = 0.887 - 0.802 = 0.085$

The loss reported is 0.887; only 0.085 of it is error. Even a perfect network would report
0.802 on this row.

**This reframes generation 9's policy loss of 1.864 completely.** Measuring $H(\pi)$ directly
over gen009's 84,228 samples gives a mean of **1.645**. So:

$$1.864 = \underbrace{1.645}_{\text{irreducible}} + \underbrace{0.219}_{D_{KL}, \text{ the actual error}}$$

88% of the reported policy loss is the entropy of the search targets and can never go away.
The network's genuine disagreement with the search is 0.219 nats. (Caveat: the 1.864 is
averaged over the whole buffer and the 1.645 over gen009's shard alone, so treat 0.219 as
indicative rather than exact.)

Two useful readings of that:

- $e^{1.645} = 5.2$. The search is behaving, on average, like something choosing among about
  **5 roughly-equal moves** — out of ~12 legal. It is not confident, and it should not be: many
  Duel 52 positions genuinely have several near-equivalent moves, and MCTS visit counts at 256
  simulations carry real sampling noise on top of that.
- $e^{1.864} = 6.4$ is the network's **perplexity** — it is effectively choosing among 6.4
  moves where the search chose among 5.2.

**And this is why the loss curve flattening is not the same as the run being finished.** The
loss cannot fall below ~1.645, and it will *rise* if better play produces sharper, lower-entropy
targets in some positions and messier ones elsewhere. Loss is a poor progress signal in an
AlphaZero loop. The gate at ⑦ is the progress signal, because it is measured over a board.

The value loss, 0.568, has the same structure but a much higher floor. $z \in \{-1, 0, +1\}$ and
a position is genuinely uncertain, so even a perfect predictor outputting the true win
probability has irreducible variance. A network that predicted 0 for everything would score
about $0.501 \cdot 1 + 0.010 \cdot 0 + 0.489 \cdot 1 = 0.99$; scoring 0.568 means it is
extracting real signal, but "how much better could it get" is not readable off the number.

**④ Holdout.** 8,000 rows carved off generation 1's shard and *never trained on*, scored with no
gradient: policy 1.901, value MSE 0.591. Because θ has never seen them, this is the honest
number; the training loss is measured on data the network is actively memorising. The gap here
is small — 1.901 vs 1.864, about 2% — which says the network is not overfitting. Note the
holdout is from **generation 1**, so it is also drifting: it measures performance on positions
an older, weaker policy generated, which is a fixed yardstick but not a representative one.

**⑤ Save** as `gen009.d52nn`. It is now a **candidate**, not yet the incumbent.

**⑥ Reference panel.** Candidate at 256 sims vs `random`, `greedy`, and gen022 — 120 games each.
Results: 1.000, 1.000, 0.625. This is a veto: if any score falls more than 0.05 below the best
any promoted checkpoint has managed, the candidate is rejected regardless of anything else. It
catches the failure the gate cannot see — a candidate that has learned to beat its immediate
parent by exploiting a specific weakness, while getting worse in general.

**⑦ The gate.** Candidate @256 vs the current best @256, **300 games**. 296 were decisive; the
candidate scored 0.534 ± 0.057. Threshold is 0.52, so: **promoted**.

Worth noticing that 0.534 ± 0.057 straddles 0.52. The gate is not a proof of improvement; it is
a filter with known and fairly weak statistical power, which `python -m duel52.train check`
prints for exactly this reason. A candidate that is truly 0.500 — no better at all — passes
this gate about 24% of the time. The loop tolerates that deliberately: a wasted promotion costs
almost nothing, whereas a refused improvement costs a whole generation, and **five** refusals in
a row (`max_consecutive_refusals`) end the run outright.

**⑧ Promote or roll back.** Promoted → copy over `best.d52nn`, which means it becomes the player
generating the *next* generation's self-play. Had it been refused, θ would be reloaded from
`best.d52nn` — but AdamW's accumulated moments deliberately survive the rollback, so the
optimiser does not have to rebuild its variance estimates from scratch and the retry starts
with momentum rather than cold.

Note the economics: self-play is 68% of the wall clock, the gate and panel most of the rest, and
the gradient work at ③ is roughly 4%. That is why `run.threads` matters more than `train.device`.

## 4. Where lane augmentation actually sits

> **This section describes gen031, and gen031 is now the previous architecture.** Everything
> below is still exactly right for the network this note is about. But §5 replaces the whole
> mechanism: on the lane-equivariant network that `runs/sixth` trained, the transform described
> here is provably a **no-op** — same loss, same gradient — and `configs/train-3h-new.toml`
> turns it off. Read this to understand what augmentation *was*, then §5 for why it stopped
> being needed.

Entirely inside ③, at sub-step 1, and nowhere else. When a row is drawn, one of the six lane
relabellings σ is picked at random and applied as an index remap to $x$ and $\pi$ — same σ for
both, which is the invariant that must not break. $z$ is untouched, since renaming lanes cannot
change who won.

Mechanically it is two lines in [`_batch_from`](py/duel52/train/buffer.py#L235): the CSR column
indices get gathered through a permutation table, `augment.obs[sigma[row], cols]` and
`augment.action[sigma[row], cols]`. Because the batch is sparse, relabelling a row is a gather
over ~136 integers rather than a shuffle of 4290 floats — which is why it is free. The tables
come from `encode::lane_permutations` in Rust, never computed in Python, because a table that
disagreed with the encoder about the layout would train the network on somebody else's targets
with nothing crashing to say so.

So it changes *what a drawn row looks like*, not how many rows exist (②), not how many steps are
taken (885, computed from the raw 503,331), and not the holdout (④, deliberately unaugmented —
a yardstick that moves is not a yardstick).

**The six views are a property of each draw, not six times the corpus.** Two consequences worth
keeping straight:

- A row lives in the buffer for 6 generations and is drawn about
  $6 \times (885 \times 512) / 503{,}331 \approx 5.4$ times over that life. Each draw picks one
  of six relabellings independently, so it expects to see about
  $6(1 - e^{-5.4/6}) \approx 3.6$ **distinct** views, not 6. Only ~4% of rows see all six, and
  about 0.4% are never drawn at all.
- The value head gains far less than the policy head does. All six views of a position share one
  game outcome $z$, so augmentation adds correct labels but not a single new *result*.
  `configs/train-3h.toml` puts it correctly: it "raises the effective sample count without adding
  a single new outcome."

None of this weakens the augmentation as a bias fix — every draw is uniform over the six, so the
gradient is unbiased with respect to the lane symmetry however patchy one row's coverage is. The
averaging happens across the corpus, not within a single row's history. `FINDINGS.md` F4.5 is
the evidence it worked: policy TV between lane pairs fell 0.152 → 0.039, and the opening prior
went .320 / .277 / .403 → .328 / .331 / .341.

One line to fix if this is ever worth doing: `configs/train-3h.toml`'s claim that the net "sees
essentially all six views of every position" is literally true for about 4% of them.

---

## 5. The next architecture: lane equivariance

Written after `runs/sixth` (`configs/train-3h-new.toml`, 13 generations, 4.69 hours, from a
random init — `FINDINGS.md` F4.6). Two changes, and they belong together for a reason that
turns out to be arithmetic rather than taste.

### 5.1 What §4 could not finish

§4's augmentation shrank the lane defect a long way and then stopped. gen031's numbers, over
128 positions that are exact relabellings of one another:

| | gen022 | gen031 (augmented) | ideal |
|---|---:|---:|---:|
| policy TV between lane pairs | 0.152 | 0.039 | 0 |
| top second action agrees across all three lanes | 82/128 | 114/128 | 128/128 |

F4.5's own closing line said why it stalled: *nothing in the architecture enforces the
symmetry, so a data augmentation cannot close the last of it.* Augmentation can only **ask**
the network to be symmetric, by showing it relabelled examples and hoping the fit generalises.
There is nothing stopping $f_\theta$ from treating lane 3 differently; there is only a training
signal discouraging it.

So: stop asking, and build it in.

### 5.2 Two different properties

Worth separating, because the network needs both and they are not the same claim:

- **Equivariance**, which the *policy* needs: relabel the lanes and the policy comes back
  relabelled the same way. $f(\sigma \cdot x) = \sigma \cdot f(x)$.
- **Invariance**, which the *value* needs: relabel the lanes and the number does not move at
  all. $v(\sigma \cdot x) = v(x)$.

The strong form of what got built is: **no weight in the network is indexed by a lane.** That
is why the check reads exactly `0.000` on a *random init*, before a single gradient step. It is
not that the net learned the symmetry — there is no parameter that could express a violation.

### 5.3 Splitting the input three ways

The 4290 inputs and 2194 outputs each partition into "belongs to lane $l$" and "belongs to no
lane". `encode::lane_structure` publishes the index lists:

$$4290 = 3 \times 1390 + 120 \qquad 2194 = 3 \times 727 + 13$$

**Per lane, 1390 floats** — that lane's board (`2 sides × 21 slots × 33 features = 1386`) plus
its 4 entries in `lane_counts`.

**Global, 120 floats** — everything naming no lane: phase, actions remaining, hand and pile
sizes, discard counts, the belief features, `lanes_won`, `ply_frac`.

**Per lane, 727 logits** — `PLAY` 13, `FLIP` 21, `ATTACK` 441, `PAIR` 210, `CHOOSE_SLOT` 42.
**Global, 13 logits** — `CHOOSE_RANK`, the 2's `GiveBack`, the only decision in Duel 52 that
names no lane.

⚠️ These are **index lists, not slices**. The board is contiguous per lane, but `PLAY` is
strided (`rank * lanes + lane`) and `CHOOSE_SLOT` is two separate chunks, so no single range
covers a lane. The contract that makes one shared matrix meaningful is that **position $k$ of
every lane's list is the same feature of a different lane**.

### 5.4 The forward pass

The whole thing is **three copies of one trunk, running side by side, that are only ever
allowed to talk by averaging.** In three panels.

**How to read them.** A **box is one operator** — a weight matrix, or a fixed function like
`relu`. The label directly under a box is **what comes out of it**, so you can follow one
lane's vector down the page and watch it change name. And the line style carries meaning:
**single lines stay inside a lane, double lines are cross-lane traffic.** There are only three
double-line runs in the entire network, and the whole of §5.5 is the observation that a
permutation cannot disturb any of them.

**① Split the input, and read every lane with the same matrix.**

```text
                             x  [4290]                                          x — one observation of the
                                 │                                              position, from the mover's side.
         ┌───────────────┬───────┴───────┬──────────────┐
         │               │               │              │                       gather — four index lists from
      lane 0          lane 1          lane 2         global                     encode::lane_structure. Strided,
      [1390]          [1390]          [1390]          [120]                     not slices: PLAY is rank*3+lane,
         │               │               │              │                       so no range is ever one lane.
        a₀              a₁              a₂              g
         │               │               │              │
    ┌────┴───┐      ┌────┴───┐      ┌────┴───┐     ┌────┴───┐                   W_lane — 1390×128 and a bias.
    │ W_lane │      │ W_lane │      │ W_lane │     │ W_glob │                   The three boxes are ONE matrix
    └────┬───┘      └────┬───┘      └────┬───┘     └────┬───┘                   used three times, not 3 copies.
  W_lane·a₀+b_in  W_lane·a₁+b_in  W_lane·a₂+b_in    W_glob·g                    W_glob — 120×128, no bias: b_in
         │               │               │              │                       already supplies one.
        u₀              u₁              u₂           v [128]
         ╞═══════════════╪═══════════════╪══════════════╛                       +v — one v, broadcast into all
         │               │               │                                      three lanes. Double lines are
       u₀+v            u₁+v            u₂+v                                     cross-lane traffic; single lines
         │               │               │                                      never leave their lane.
    ┌────┴───┐      ┌────┴───┐      ┌────┴───┐                                  ln_in — one shared LayerNorm.
    │ ln_in  │      │ ln_in  │      │ ln_in  │                                  γ and β are shared; the mean and
    └────┬───┘      └────┬───┘      └────┬───┘                                  variance are each lane's own,
  t₀=ln_in(u₀+v)  t₁=ln_in(u₁+v)  t₂=ln_in(u₂+v)                                over its own 128 numbers.
         │               │               │
    ┌────┴───┐      ┌────┴───┐      ┌────┴───┐                                  relu — elementwise, so it can
    │  relu  │      │  relu  │      │  relu  │                                  never mix lanes.
    └────┬───┘      └────┬───┘      └────┬───┘
    h₀=relu(t₀)     h₁=relu(t₁)     h₂=relu(t₂)                                 h — a [3, 128] residual stream,
                                                                                not [128]. This is what makes
                                                                                the trunk cost three times.
```

Every box drawn three times is the **same matrix**, not three copies with the same name — that
is the whole trick, and it is why the right-hand column says "shared" so often. There is one
`W_lane`, one `W₁`, one `W_m`, one `W₂`, one `W_pl`, and each is used three times per forward
pass.

**What "shared LayerNorm" does and does not mean.** A LayerNorm is two things: a
standardisation, $(x - \mu)/\sqrt{\sigma^2 + \epsilon}$, and a learned affine $\gamma \odot
\hat{x} + \beta$. Only the **parameters** are shared. The **statistics are per lane**: lane 0's
$\mu$ and $\sigma^2$ are computed over lane 0's own 128 numbers and nobody else's. That is what
`nn.LayerNorm(width)` does to a `[n, 3, width]` tensor, and `layer_norm` in
[`mlp.rs`](engine/src/nn/mlp.rs) matches it by being handed one lane's slice at a time. It
matters twice over: pooling the statistics across lanes would be a *fourth* cross-lane channel
that §5.5's argument never accounts for, and it would tie each lane's scale to the other two.

**② The block, ×N. The mean is the only place the lanes meet.**

```text
        h₀              h₁              h₂                                      h — from ①, or from the block
         │               │               │                                      before. [3, 128].
    ┌────┴───┐      ┌────┴───┐      ┌────┴───┐                                  ln — one shared LayerNorm, and
    │   ln   │      │   ln   │      │   ln   │                                  again γ, β shared while the
    └────┬───┘      └────┬───┘      └────┬───┘                                  statistics stay per lane.
     n₀=ln(h₀)       n₁=ln(h₁)       n₂=ln(h₂)                                  Pre-norm: the residual path
         │               │               │                                      itself is never normalised.
         ╞═══════════════╪═══════════════╪══════════════╗                       all three lanes in.
         │               │               │              ║
         │               │               │         ┌────╨───┐                   mean — averaged over the lane
         │               │               │         │  mean  │                   axis. THE ONLY CROSS-LANE PATH,
         │               │               │         └────╥───┘                   and blind to order, which is
         │               │               │       m=(n₀+n₁+n₂)/3                 what keeps ② equivariant.
         │               │               │              ║
         │               │               │         ┌────╨───┐                   W_m — 128×128, no bias, and it
         │               │               │         │  W_m   │                   is applied to m ONCE.
         │               │               │         └────╥───┘                   
         │               │               │        W_m·m  [128]                  
    ┌────┴───┐      ┌────┴───┐      ┌────┴───┐          ║                       W₁ — 128×128 and a bias, shared
    │   W₁   │      │   W₁   │      │   W₁   │          ║                       across the three lanes exactly
    └────┬───┘      └────┬───┘      └────┬───┘          ║                       as W_lane is in ①.
     W₁·n₀+b₁        W₁·n₁+b₁        W₁·n₂+b₁           ║
         │               │               │              ║
         ╞═══════════════╪═══════════════╪══════════════╝                       the same W_m·m into all three.
         │               │               │
        q₀              q₁              q₂
         │               │               │
    ┌────┴───┐      ┌────┴───┐      ┌────┴───┐                                  relu — elementwise, per lane.
    │  relu  │      │  relu  │      │  relu  │
    └────┬───┘      └────┬───┘      └────┬───┘
    r₀=relu(q₀)     r₁=relu(q₁)     r₂=relu(q₂)
         │               │               │
    ┌────┴───┐      ┌────┴───┐      ┌────┴───┐                                  W₂ — 128×128 and a bias, shared.
    │   W₂   │      │   W₂   │      │   W₂   │                                  Projects back to the stream's
    └────┬───┘      └────┬───┘      └────┬───┘                                  width.
     W₂·r₀+b₂        W₂·r₁+b₂        W₂·r₂+b₂
         │               │               │
       + h₀            + h₁            + h₂                                     residual — h_l is this block's
         │               │               │                                      own input, carried around
        h₀'             h₁'             h₂'                                     everything above it.
```

**③ Two kinds of head: per-lane, and pooled.**

```text
        h₀              h₁              h₂                                      h — out of the last block.
         │               │               │
    ┌────┴───┐      ┌────┴───┐      ┌────┴───┐                                  ln_out — one shared LayerNorm,
    │ ln_out │      │ ln_out │      │ ln_out │                                  statistics per lane.
    └────┬───┘      └────┬───┘      └────┬───┘
   o₀=ln_out(h₀)   o₁=ln_out(h₁)   o₂=ln_out(h₂)
         │               │               │
         ╞═══════════════╪═══════════════╪══════════════╗                       all three lanes in.
         │               │               │              ║
         │               │               │         ┌────╨───┐                   mean — the lane-invariant
         │               │               │         │  mean  │                   summary. σ cannot move p, so
         │               │               │         └────╥───┘                   everything hanging off it is
         │               │               │       p=(o₀+o₁+o₂)/3                 invariant, not equivariant.
         │               │               │              ╠═════════════╗
         │               │               │              ║             ║
    ┌────┴───┐      ┌────┴───┐      ┌────┴───┐     ┌────╨───┐    ┌────╨───┐     W_pl — 128×727 and a bias,
    │  W_pl  │      │  W_pl  │      │  W_pl  │     │  W_pg  │    │ value  │     shared. Lane l's logits are
    └────┬───┘      └────┬───┘      └────┬───┘     └────╥───┘    └────╥───┘     built from o_l alone, so under
   W_pl·o₀+b_pl    W_pl·o₁+b_pl    W_pl·o₂+b_pl    W_pg·p+b_pg     tanh(…)      σ they follow their lane.
         │               │               │              ║             ║         W_pg — 128×13: CHOOSE_RANK, the
       [727]           [727]           [727]          [13]       z ∈ (−1, 1)    one decision naming no lane, so
         └───────────────┴───────┬───────┴──────────────╜                       it reads p. value — two more
                                 │                                              matrices: tanh(W_v2·relu(W_v1·p))
                                 ▼                                              and it reads only p, so it is
                           logits [2194]                                        invariant. scatter — 3×727 + 13
                      3×727 lane + 13 global                                    = 2194, written at the engine's
                                                                                own indices, never a slice.
```

The 727-wide block is `W_pl` used three times and the 13-wide one is `CHOOSE_RANK` — the single
decision in Duel 52 that names no lane, which is exactly why it hangs off `p` rather than off
any lane. Note that all four scatter into **one** 2194-vector: the lane logits and the global
logits are not separate outputs, they are different index ranges of the same policy head.

**Follow $h_0$ down panel ②, since that is the loop the trunk actually runs.** It is normalised
to $n_0$; it is averaged with the other two lanes into $m$, which is the one moment it is
*read* by anybody else; $W_1$ reads $n_0$ and $W_m m$ is added to it, giving $q_0$; `relu` and
$W_2$ turn that into a correction; and the correction is added back onto $h_0$ — the block's own
input, which never went through any of it. Three blocks is that loop three times, and lane 0's
vector is only ever touched by lane 1's through the width-128 mean.

**Now picture swapping lanes 1 and 2.** Panel ① hands `lane 2`'s slice to the matrix that used
to get `lane 1`'s — but it is the *same matrix*, so the two tracks simply trade places. In ②
the mean is over the same three things in a different order, so `m` does not move. In ③ `p`
does not move either, so the value and `CHOOSE_RANK` are untouched, while the per-lane logits
follow their lane. That is the entire symmetry argument, and §5.5 is just this written out
carefully.

<details>
<summary>The same thing as equations, if you prefer them</summary>

```text
      x  [4290]  ──gather──→  a_l [3, 1390]   and   g [120]

  u_l = W_lane · a_l + b_in        [3, 128]   ONE matrix reads all three lanes
  v   = W_glob · g                 [128]      no bias — u_l already carries one
  t_l = ln_in(u_l + v)             [3, 128]   γ, β shared; statistics per lane
  h_l = relu(t_l)                  [3, 128]

  ×N blocks:
      n_l = ln(h_l)                [3, 128]   γ, β shared; statistics per lane
      m   = mean_l n_l             [128]      ← the ONLY channel between lanes
      W_m · m                      [128]      computed ONCE, not once per lane
      q_l = W1·n_l + b1 + W_m·m    [3, 128]
      r_l = relu(q_l)              [3, 128]
      h_l = h_l + W2·r_l + b2      [3, 128]   residual around the whole block

  o_l = ln_out(h_l)                [3, 128]
  p   = mean_l o_l                 [128]      ← lane-invariant summary

  logits[lane_action[l][k]] = W_pl[k] · o_l + b_pl[k]   scatter, W_pl shared
  logits[global_action[k]]  = W_pg[k] · p   + b_pg[k]
  value                     = tanh(W_v2 · relu(W_v1·p + b_v1) + b_v2)
```

</details>

Two things the diagram is deliberately making obvious, because both are easy to lose in the
equations:

**The residual stream is `[3, 128]`, not `[128]`.** Three parallel copies of the trunk with
tied weights. That is where the cost comes from (§5.7) and why `blocks = 3` here is nine
block-evaluations against gen031's three.

**Why $m$ exists at all.** Without it the three tracks in panel ② would never touch, and the
net could not learn "lane 1 is lost, commit elsewhere" — it would be three independent
one-lane players. The mean is the *minimal* permutation-invariant channel that lets lanes see
one another. Sum or max would serve the symmetry argument identically; mean is chosen so the
scale does not drift with lane count. Whether *minimal* is also **enough** is a fair question
and it gets §5.6 to itself.

### 5.5 Why it is exactly equivariant

Walk a permutation σ through and nothing has anywhere to go wrong:

| step | why it survives |
|---|---|
| the gather | σ permutes *which lane's slice lands in row $l$*; a row's contents are untouched |
| $W_{\text{lane}} \cdot a_l$ | one matrix for every row → rows permute, values do not |
| $+\,v$ | built from global features only, which σ cannot move |
| `ln`, `relu` | elementwise, per row, never across the lane axis |
| $\text{mean}_l$ | **a mean does not care about order** — $m$ and $p$ are literally unchanged |
| $+\,W_m m$ | adding an unchanged vector to permuted rows keeps them permuted |
| $W_{pl} \cdot o_l$ | shared → lane $l$'s logits follow lane $l$ |
| $W_{pg} \cdot p$, value | read only $p$, which never moved → **invariant** |

That is the whole proof. The test asserts equality rather than a tolerance, because the only
slack is f32 reassociation from summing three numbers in a different order.

**And it makes §4 redundant, provably.** If $f(\sigma x) = \sigma f(x)$, then the cross-entropy
of $\sigma\pi$ against $\text{softmax}(\sigma \cdot \text{logits})$ is a sum over the same
permuted pairs — identical — and $z$ never moved. Same loss, therefore **the same gradient**.
Augmenting would cost a gather per row and buy exactly nothing.
`test_lane_augmentation_is_a_no_op_on_the_lane_equivariant_network` asserts equal losses *and*
equal gradients across all six relabellings, rather than leaving it as an argument.

### 5.6 Is a mean enough to decide to bail on a lane?

Worth asking head-on, because the constraint §5.5 just proved is a real one. **The only thing
lane 0 ever learns about lanes 1 and 2 is their average.** Not which is which, not a pairwise
comparison — one 128-vector that is deliberately blind to order, and it is the *entire*
communication budget between lanes.

And the decision this project cares most about is exactly a cross-lane one. Lane wins are
endgame-only (`game_rules.md` §7), so the whole draw phase is positioning, and *"this lane is
gone, spend the next six actions somewhere else"* is close to **the** strategic skill in Duel
52. If mean pooling cannot express it, the architecture bought exact symmetry at the price of
the thing we are trying to learn.

My read is **yes, it is enough at `blocks = 3`** — with one place that is genuinely tight, one
failure mode that is not about capacity at all, and one cheap experiment that would settle it
rather than leaving it as reasoning.

**1. The channel is not narrow. It is as wide as gen031's entire hidden state.** $m$ is 128
floats, once per block, so three blocks carry 384 floats of cross-lane traffic. Now compare the
flat net: gen031 compresses all three lanes into a single 128-vector at the input layer and
never holds more than that about the whole board, at any depth. The lane net's *per-block*
cross-lane channel is as wide as the flat net's *total* state, and its residual stream is
`[3, 128]` — three times wider. Against gen031 the trade is not "less capacity for symmetry".
It gives up **addressing** — which lane is which — and gains capacity. Stated that way it is
not obviously the worse side of the trade.

**2. The primitive the decision actually needs is one subtraction.** Bailing does not require
lane 0 to know lane 2's contents. It requires lane 0 to know **how it compares to the field**.
The block computes $W_1 n_l + W_m m$ — and at $W_m = -W_1$ that is exactly $W_1(n_l - m)$,
centering: *how far above or below average is this lane?* $W_m$ is a full $128 \times 128$
matrix, not a scalar gate, so it can center some channels and pass others through unchanged.
"Am I the weak lane?" is inside the span of **one** block.

**3. Depth turns centering into ranking.** After block 1, $n_l$ carries lane $l$'s quality
*relative to the average*. So block 2's mean is a mean of centered quantities pushed through a
relu — which is a one-sided spread, a second moment. Block 3 gets a third. Any symmetric
function of three items is a function of their power sums (Newton's identities), and stacked
mean-pooling with a nonlinearity between is precisely how a DeepSets-style network builds
those. Three blocks reach the mean, the spread and the skew of the lane-quality distribution,
which is more than enough to separate *"one lane is clearly lost"* from *"all three are close"*
— and that distinction **is** the bail decision.

**4. $N = 3$ is the friendly end of this.** Mean pooling gets lossy as the set grows: a hundred
elements averaged into one 128-vector genuinely destroys information. Three elements into 128
channels is nowhere near that regime — the Deep Sets construction is universal on fixed-size
sets once the latent width is around $N$, and $128 \gg 3$. No expressivity theorem is being
strained here. The open question is efficiency, not possibility.

**5. The output shape is already the right shape.** "Bail" is a per-lane, equivariant
statement: drop lane 0's `ATTACK` and `FLIP` logits, raise lane 2's `PLAY` logit. The net emits
per-lane logits from the pair (own vector, field summary). No pairwise term has to be
*expressed* — the decision is a function of self-and-context by construction.

**The one genuinely tight spot: the value head reads nothing but the mean.** Panel ③ makes it
visible — $\text{value} = \tanh(W_{v2}\,\text{relu}(W_{v1} p))$ with $p = \text{mean}_l\,h_l$.
The entire *am I winning* judgment funnels through one order-blind 128-vector, with no
self-vs-context escape hatch of the kind the policy gets in point 2.

That is **forced rather than chosen**, and worth being clear about: the value is a scalar that
must be lane-invariant, so *any* architecture computing it has to funnel through some invariant
summary — gen031 included, it just does it implicitly and imperfectly. What it does mean is
that the value head is entirely dependent on the blocks having contextualised each lane
*before* the pooling. Which is the strongest argument against ever dropping to `blocks = 2`:
at two blocks the pooled vector is a summary of lanes that have compared themselves to the
field exactly once.

**What I would actually worry about is optimisation, not capacity.** The mean divides by three,
so gradient reaching lane 0 through the cross-lane path arrives at ⅓ the strength of its own.
The likely result is not that coordination is unlearnable but that it is learned *late* — per-
lane tactics first, lane commitment after — which shows up as a slow start on exactly the skill
we care about, and would read from the outside like a capacity ceiling. `runs/sixth` is weak
evidence against it being severe: 13 of 13 candidates promoted, it beat `greedy` at generation
3 where the only other from-scratch run needed seven, and the one flat stretch in the run traced
to the LR schedule (§5.10) rather than to the architecture. Weak, because 4.69 hours is not long
enough for a late-learned skill to have shown up as absent.

**The cheap experiment that would settle it.** Zero $W_m$ in every block at inference and
re-match. That collapses the net into three independent one-lane players that happen to share a
global vector $v$. If strength barely moves, the mean is not being *used* and everything above
is beside the point — which is the actual alarm worth watching for, and it costs one `match`
invocation. If strength collapses, the channel is load-bearing and `blocks` is the knob that
buys more of it, at the price §5.7 measures. A second probe worth having: `duel52 probe`'s lane
concentration on positions where one lane is already decided, read against `random`'s 0.777 the
way every other concentration number in `FINDINGS.md` is.

Neither has been run. **This section is an argument, not a finding, and `FINDINGS.md` does not
carry it** — which is the correct place for it to stay until one of those two experiments has.

### 5.7 The cost, and the trap in reasoning about it

The natural guess is that this is nearly free, and the reasoning is seductive: the input
projection is 58% of gen031's weights and it does **not** grow (three lanes of `1390×128` is
the same work as one `4290×128`), while the policy head *shrinks* threefold (one shared
`128×727` replaces `128×2194`). The lane net at `128×3` has **455,013** parameters against
gen031's 949,267 — fewer parameters, double the effective depth. Free depth!

It is not free, and the reason is that **neither of those matrices is the cost in the search
path**. The input layer walks only the observation's ~205 non-zeros (F3.3), and the policy head
is masked to the ~21 legal logits. Both big matrices are nearly free at inference. **The trunk
is the entire cost — and it now runs three times per position, with a third matrix ($W_m$) per
block.** A block costs 4.5× a flat block: 3 lanes × 3 matmuls against 1 × 2.

Measured, 40 games at 256 sims on the 8-core laptop:

| network | games/sec | vs gen031 |
|---|---:|---:|
| flat `128×3` (gen031), no capping | 2.0 | 1.00× |
| lane `128×3` + capping | 2.0 | 1.00× |
| lane `128×4` + capping | 1.7 | 0.85× |
| lane `128×6` + capping | 1.2 | 0.60× |
| lane `128×6`, **no** capping | 0.5 | 0.25× |

Which is what the second change is for.

### 5.8 Playout cap randomisation

From Wu 2019 (*Accelerating Self-Play Learning in Go*). It exploits an asymmetry between the
two targets that is specific and real:

- A **value** target is the game's outcome $z$. It costs nothing extra however little search
  produced the position — one game, one outcome.
- A **policy** target is the visit distribution $\pi$. It is worthless if the visits are few.

So spending 256 simulations at every decision buys a good policy target at every one of them
and pays for the value targets several times over. Instead: **25% of decisions get the full 256
and a policy target; 75% get 32 and contribute a value target only.** Mean search drops to
$0.25 \times 256 + 0.75 \times 32 = 88$, and measured throughput went up 4.0×.

Two details that are the technique rather than bookkeeping. **Dirichlet noise rides with the
full budget only** — noise on a 32-simulation search perturbs the prior without buying
exploration, and the move actually played is worse for it. And a capped sample stores **no
policy at all**: `Sample.policy` is empty and a `policy_target` byte says so, which is why the
`.d52sp` shard went to version 3 and version 2 shards are refused.

> ⚠️ **The one thing that would break this silently.** A capped row's policy target is all
> zeros, so its cross-entropy is exactly 0. A plain `.mean()` over the batch would average
> those zeros in and scale the policy gradient by the capping fraction — a silent 4× cut in
> the policy learning rate, which would look exactly like "the policy head stopped learning"
> and send you hunting in the wrong file. `Trainer._policy_loss` divides by the **masked
> count**, not the batch size.

**Why 0.25 and not 0.4** — measured, not chosen. The fraction trades policy targets for games,
but the games it buys back partly replace the targets it costs, so the curve is flatter than it
looks. At a fixed 11.7-minute self-play budget:

| fraction | games/sec | games | policy targets | outcomes |
|---|---:|---:|---:|---:|
| 0.25 | 2.0 | 1400 | ~21,000 | **1400** |
| 0.40 | 1.4 | 980 | ~24,000 | 980 |

Nearly the same policy targets, 43% more outcomes — and outcomes are the scarce half, since
`PLAN.md` §4.2 change 7 has the value head as the plateaued one.

### 5.9 What the two changes did together

`runs/sixth`, 13 generations, 4.69 hours, from a random init:

| | gen022 | gen031 | **runs/sixth** |
|---|---:|---:|---:|
| policy TV between lane pairs | 0.152 | 0.039 | **0.000** |
| agreement across all three lanes | 82/128 | 114/128 | **128/128** |
| opening prior | .320/.277/.403 | .328/.331/.341 | **.333/.333/.333** |

13 of 13 candidates promoted, no refusals, and it beat `greedy` at generation 3 where
`runs/third` — the only other from-scratch run — needed seven.

**And the honest strength number: 0.3233 ± 0.0527 against gen031 at equal simulations, which is
−128 Elo.** From scratch, in under five laptop hours, against an agent built from three chained
runs. Good, and not a better agent — nothing was shipped.

⚠️ The run's own reference column read **0.515**, and that number is a trap worth naming
because it is the one a reader will quote. The panel scores gen031 at `@64` against the
candidate's `@256` — a deliberate 4:1 search handicap, so that a from-scratch net's column is
not pinned at zero for ten generations. F3.8 and F4.4 price 64 → 256 at ~+141 Elo, which is
very nearly the entire measured gap. **Read that column's slope, never its level.**

### 5.10 Two things that went wrong, both worth keeping

**The learning-rate schedule was the binding constraint for three generations.** The tiers were
keyed to the 7–8 generations three hours buys; the run was extended to 4.69 hours, so a
sixteenth rate from generation 6 was decaying on a clock that no longer existed:

| generations | lr | Δ on the reference column |
|---|---:|---:|
| 6–8 | 1.25e-4 | +0.055 over three |
| 9–11 | 5.0e-4 | +0.180 over three |

Training loss fell monotonically throughout, so the flat stretch was the *rate* and not the
data. Moving one boundary tripled the slope.

**The held-out set was noise, and nobody would have noticed from the number alone.** Held-out
value MSE rose monotonically 0.723 → **1.002** while the training value loss fell 0.780 → 0.469
and external strength climbed the whole way. At 1.002, a head that always predicted zero scores
the same. The cause is structural and is §2.1's drift taken to its limit: the holdout is carved
from **generation 1**, which a from-scratch run plays with a *random init*, and the agent leaves
that distribution within a few generations. `runs/fourth` and `runs/fifth` never saw it because
they were warm-started and their generation 1 was already strong play.

So this run had no trustworthy internal diagnostic at all and was steered entirely on the gate
and the reference panel. `train.holdout_generation` now exists for exactly this, and
`train-big.toml` sets it to 8.
