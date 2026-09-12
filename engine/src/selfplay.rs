//! Self-play, and the trajectory shard it writes — `PLAN.md` Phase 3, step 3.
//!
//! One generation of the AlphaZero loop starts here: play `N` games with the current
//! checkpoint on both sides, record the search's visit distribution at every decision, and
//! write the lot to a `.d52sp` shard for the Python trainer to fit.
//!
//! # The shard stores trajectories, not tensors
//!
//! `PLAN.md` is specific about this and the reason is worth restating: **the buffer holds
//! `(config, seed, decision sequence)`, and the observations are recomputed on demand.** The
//! engine is deterministic, so replaying a game costs a few hundred microseconds of CPU,
//! while storing its encoded observations costs 17 KB *per decision* — 1.2 MB a game, against
//! 9 KB for the trajectory. More importantly it means a change to `encode.rs` costs a replay
//! rather than a discarded corpus, and `FINDINGS.md` F2.7 and F3.1 both expect the slot bound
//! to move.
//!
//! Two consequences shape the format:
//!
//! - **Actions are stored as indices into [`GameState::legal_actions`]**, not as encoded
//!   action indices. A legal-action list is a property of the engine; an encoded index is a
//!   property of the current action layout. Storing the latter would tie every shard to one
//!   `action_dim`, which is the coupling this design exists to avoid.
//! - **Forced decisions are not recorded.** A position with one legal action carries no
//!   policy signal and no search was run, so the replay skips them by the same rule the
//!   generator did: consume a sample only where `legal.len() > 1`.
//!
//! # What a sample's targets are
//!
//! The policy target is the root **visit distribution** (`DESIGN.md` §6), stored sparsely
//! over the legal actions that got a visit. The value target is the game's eventual result
//! from the point of view of *the player to move at that node*, which the replay reconstructs
//! — it is not stored per sample, because it is one bit per game.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::action::Action;
use crate::agents::{
    Agent, AgentSpec, NetMctsAgent, RootNoise, SearchInProgress, SearchResult, SearchStep,
};
use crate::config::GameConfig;
use crate::encode::{action_dim, action_layout_hash, obs_dim, obs_layout_hash};
use crate::outcome::{DrawReason, Outcome};
use crate::player::Player;
use crate::rng::Rng;
use crate::state::GameState;

/// Shard magic. Distinct from the checkpoint's and the dump's, so a file handed to the wrong
/// reader is rejected rather than misread.
pub const SHARD_MAGIC: &[u8; 6] = b"D52SP\0";
/// Version 2 splits the single "draw" outcome byte into its three reasons, because a
/// learner values them differently — see [`outcome_code`] and `FINDINGS.md` F3.6. Version 1
/// shards are refused rather than read, because the information needed to interpret them
/// correctly is not in the file: reading one would silently train every engine-declared
/// stalemate as an honest tie, which is the bug the version exists to prevent.
/// Version 3 adds a per-sample `policy_target` byte for playout cap randomisation
/// (`PLAN.md` §4.2c): a capped decision carries a value target but no policy target, and its
/// visit distribution is not written at all. A version 2 shard is refused rather than read,
/// for the same reason version 1 was — every sample in it *is* a policy target, and a reader
/// that assumed otherwise would train on nothing, while one that assumed the byte was there
/// would misparse the payload from the first sample on.
pub const SHARD_VERSION: u16 = 3;

/// Stream tags, so a game's search and its move-sampling are independent streams of one seed
/// and the whole game reproduces from `(checkpoint, config, seed)`.
const SEARCH_STREAM: u64 = 0x5350_0000_0000_0001;
const PICK_STREAM: u64 = 0x5350_0000_0000_0002;
/// Which decisions get the full playout budget. Its own stream so the choice is a function
/// of the seed alone — see [`SelfPlayConfig::full_search_fraction`].
const CAP_STREAM: u64 = 0x5350_0000_0000_0003;
/// The frozen opponent's randomness in best-response mode (`PLAN.md` §6a). Its own stream so
/// σ plays the same way whatever the learner's search does — otherwise a generation that
/// searched differently would shift σ's draws and the two runs would not be comparable.
const OPPONENT_STREAM: u64 = 0x5350_0000_0000_0004;

/// How self-play differs from evaluation play.
#[derive(Clone, Copy, Debug)]
pub struct SelfPlayConfig {
    pub sims: usize,
    pub c_puct: f32,
    /// Root exploration noise. Self-play only — `AgentSpec::build` never adds it.
    pub noise: RootNoise,
    /// Visit counts are raised to `1 / temperature` before sampling.
    pub temperature: f32,
    /// Decisions after which play switches to the most-visited action. Early moves are
    /// sampled for diversity; late moves are played properly, so the value target is the
    /// result of a game both sides were trying to win.
    pub temperature_decisions: u32,
    /// **Playout cap randomisation** (`PLAN.md` §4.2c; Wu 2019, *Accelerating Self-Play
    /// Learning in Go*). The fraction of decisions that get the full [`Self::sims`] and
    /// therefore a policy target; the rest get [`Self::cap_sims`] and contribute a value
    /// target only. `1.0` turns it off and is the default.
    ///
    /// The asymmetry it exploits is specific and real: a **value** target is the game's
    /// outcome, which costs nothing extra however little search produced the position, while
    /// a **policy** target is the visit distribution and is worthless if the visits are few.
    /// Spending 256 simulations on every decision buys a good policy target at every one of
    /// them and pays for the value targets twice over. `configs/train-3h-new.toml` has the
    /// sizing.
    pub full_search_fraction: f32,
    /// Simulations for a capped decision. Ignored when `full_search_fraction >= 1.0`.
    pub cap_sims: usize,
}

impl Default for SelfPlayConfig {
    fn default() -> SelfPlayConfig {
        SelfPlayConfig {
            sims: NetMctsAgent::DEFAULT_SIMS,
            c_puct: NetMctsAgent::DEFAULT_C_PUCT,
            noise: RootNoise::DEFAULT,
            temperature: 1.0,
            // A self-play game runs ~70 decisions, so this is roughly the first third —
            // the same proportion AlphaZero's 30-of-~80 chess moves works out to.
            temperature_decisions: 24,
            // Off by default: every existing config and every shipped checkpoint was
            // produced without it, and a default that silently changed what `selfplay`
            // means would make those incomparable.
            full_search_fraction: 1.0,
            cap_sims: 32,
        }
    }
}

/// Best-response mode — `PLAN.md` §6a.
///
/// Self-play normally puts one checkpoint on both sides. This puts a **frozen** opponent σ on
/// one side and the learner on the other, so the run measures how far a trained response can
/// push the score against a strategy that never moves. Exploitability follows from the pooled
/// score directly: with seats balanced, `ε̂ = 2·(w − 0.5)`.
///
/// # The seat alternates by game index, and is never stored per game
///
/// Game `g` of a shard seats the learner as P0 when `g` is even. That is a function of the
/// game's position in the shard, which the reader already knows, so the shard format does not
/// change and [`SHARD_VERSION`] stays where it is — only a text header key records that the
/// convention is in force at all. A shard written without `--opponent` has no such key and
/// replays exactly as it always did.
///
/// # σ plays its evaluation build
///
/// [`AgentSpec::build`] adds no root noise and picks the most-visited move, which is what σ
/// does in a real game. Self-play's Dirichlet noise and move sampling belong to the learner's
/// seat alone — applying them to σ would measure the exploitability of a noisier strategy
/// nobody plays.
#[derive(Clone, Debug)]
pub struct BrMode {
    pub opponent: AgentSpec,
}

impl BrMode {
    /// Which seat the learner occupies in game `g`. Even games put it first.
    #[inline]
    pub fn seat(g: usize) -> Player {
        if g % 2 == 0 {
            Player::P0
        } else {
            Player::P1
        }
    }
}

/// One recorded decision.
#[derive(Clone, Debug)]
pub struct Sample {
    /// Index into `legal_actions()` of the action actually played.
    pub chosen: u16,
    /// The root's backed-up value for the player to move, in `0.0..=1.0`. Diagnostic: it is
    /// what makes "is the value head learning anything?" answerable without a second run.
    pub root_value: f32,
    /// `(index into legal_actions, share of root visits)`, for the actions that got one.
    ///
    /// Empty when [`Self::policy_target`] is false: a capped search's visit distribution is
    /// not a target, so it is not stored either.
    pub policy: Vec<(u16, f32)>,
    /// Whether this decision got the full simulation budget, and so whether its policy is a
    /// training target. Always true without playout cap randomisation.
    ///
    /// The value target is unaffected either way — one game, one outcome, however much
    /// search produced the position.
    pub policy_target: bool,
}

/// One self-play game.
#[derive(Clone, Debug)]
pub struct GameRecord {
    pub seed: u64,
    pub outcome: Outcome,
    pub samples: Vec<Sample>,
}

/// What a generation produced, for the progress line and for `FINDINGS.md`.
#[derive(Clone, Debug, Default)]
pub struct SelfPlayReport {
    pub games: usize,
    pub samples: usize,
    /// Of `samples`, how many carry a policy target. Equal to `samples` without playout cap
    /// randomisation, and the number to check when it is on — a run whose ratio is not the
    /// configured fraction has it misconfigured.
    pub policy_targets: usize,
    pub p0_wins: usize,
    pub p1_wins: usize,
    pub draws: usize,
    pub total_decisions: usize,
    pub total_plies: usize,
    pub max_slots_seen: usize,
    pub elapsed_secs: f64,
    pub bytes: usize,
}

impl SelfPlayReport {
    pub fn report(&self, path: &Path) -> String {
        let g = self.games.max(1) as f64;
        // The policy-target line appears only when playout cap randomisation is on, so an
        // unchanged run's output is unchanged.
        let capped = if self.policy_targets == self.samples {
            String::new()
        } else {
            format!(
                "  {} policy targets ({:.1}% of samples) · {} value-only\n",
                self.policy_targets,
                100.0 * self.policy_targets as f64 / self.samples.max(1) as f64,
                self.samples - self.policy_targets,
            )
        };
        format!(
            "wrote {} — {} games, {} samples, {:.1} MB\n  \
             {:.1} games/sec · {:.1} decisions/game · P0 {:.1}% P1 {:.1}% draw {:.1}%\n{}  \
             widest lane side seen: {}\n",
            path.display(),
            self.games,
            self.samples,
            self.bytes as f64 / 1e6,
            self.games as f64 / self.elapsed_secs.max(1e-9),
            self.samples as f64 / g,
            100.0 * self.p0_wins as f64 / g,
            100.0 * self.p1_wins as f64 / g,
            100.0 * self.draws as f64 / g,
            capped,
            self.max_slots_seen,
        )
    }
}

/// Play one self-play game. Reproducible from `(checkpoint, config, seed)` alone.
pub fn play_game(
    config: GameConfig,
    sp: &SelfPlayConfig,
    checkpoint: &Path,
    seed: u64,
    br: Option<&BrMode>,
    game_index: usize,
) -> GameRecord {
    // Warm the cache and fail loudly here rather than inside a worker a minute later.
    let _ = crate::nn::evaluator_for(checkpoint, &config)
        .unwrap_or_else(|e| panic!("netmcts: {e}"));
    let (od, ad) = (obs_dim(&config), action_dim(&config));
    let mut obs = vec![0.0f32; od];
    let mut mask = vec![false; ad];
    let mut logits = vec![0.0f32; ad];
    // Keyed by evaluator identity rather than fixed, because best-response mode alternates
    // between two networks within one game and their scratch shapes differ.
    let mut scratches: Vec<(usize, crate::nn::Scratch)> = Vec::with_capacity(2);

    let mut runner = GameRunner::new(config, sp, checkpoint, seed, br, game_index);
    while runner.advance(sp, &mut obs, &mut mask) == SearchStep::NeedsEval {
        let evaluator = runner
            .pending_evaluator()
            .expect("a suspended search names its network")
            .clone();
        let key = Arc::as_ptr(&evaluator) as usize;
        let at = match scratches.iter().position(|(k, _)| *k == key) {
            Some(i) => i,
            None => {
                scratches.push((key, evaluator.scratch()));
                scratches.len() - 1
            }
        };
        let value = evaluator.eval_masked_with(&obs, &mask, &mut logits, &mut scratches[at].1);
        runner.supply(&logits, value, &mut mask);
    }
    runner.take_record().expect("a finished game has a record")
}

/// One self-play game, driven a network evaluation at a time.
///
/// The same loop [`play_game`] always ran, turned inside out so the caller owns it. That is
/// what lets a worker keep `G` games in flight and evaluate the round in one batch
/// (`PLAN.md` §4.2d) — the batch is taken across *games*, so no individual game's search is
/// altered and every one of them stays reproducible from its own seed.
///
/// There is exactly one implementation: [`play_game`] is this type driven one row at a time.
struct GameRunner {
    seed: u64,
    state: GameState,
    agent: NetMctsAgent,
    /// The frozen opponent in best-response mode, already built at its evaluation settings.
    /// `None` is ordinary self-play, where `agent` plays both seats.
    opponent: Option<Box<dyn Agent + Send + Sync>>,
    /// Which seat the learner occupies. `None` in ordinary self-play, where it occupies both
    /// and every decision is a training sample.
    br_seat: Option<Player>,
    /// Whether the in-flight search belongs to σ rather than to the learner. Decides which
    /// agent `end_decision` goes to and whether the decision becomes a target.
    opponent_turn: bool,
    /// How many decisions the learner has made. Drives `temperature_decisions`, which must
    /// not count σ's moves — see [`GameRunner::finish_decision`].
    learner_decisions: u32,
    rng: Rng,
    cap_rng: Rng,
    capping: bool,
    samples: Vec<Sample>,
    /// The legal actions of the decision being searched — the index `chosen` refers to.
    legal: Vec<Action>,
    policy_target: bool,
    search: Option<SearchInProgress>,
    record: Option<GameRecord>,
}

impl GameRunner {
    fn new(
        config: GameConfig,
        sp: &SelfPlayConfig,
        checkpoint: &Path,
        seed: u64,
        br: Option<&BrMode>,
        game_index: usize,
    ) -> GameRunner {
        GameRunner {
            seed,
            state: GameState::new(config, seed),
            agent: NetMctsAgent::derived(checkpoint, seed, SEARCH_STREAM, sp.sims)
                .with_c_puct(sp.c_puct)
                .with_root_noise(Some(sp.noise)),
            // Its own stream tag, so σ's randomness does not shift when the learner's search
            // consumes a different number of draws between generations.
            opponent: br.map(|b| b.opponent.build(seed, OPPONENT_STREAM)),
            br_seat: br.map(|_| BrMode::seat(game_index)),
            opponent_turn: false,
            learner_decisions: 0,
            rng: Rng::derive(seed, PICK_STREAM),
            // Its own stream, so which decisions get the full budget is reproducible from
            // the seed and independent of how many random draws the move sampling makes.
            cap_rng: Rng::derive(seed, CAP_STREAM),
            capping: sp.full_search_fraction < 1.0,
            samples: Vec::new(),
            legal: Vec::new(),
            policy_target: true,
            search: None,
            record: None,
        }
    }

    /// Play on until the game needs a network evaluation, or it is over.
    ///
    /// On [`SearchStep::NeedsEval`] the observation is in `obs` and the legal mask in
    /// `mask`; answer with [`Self::supply`] passing the same `mask`.
    fn advance(&mut self, sp: &SelfPlayConfig, obs: &mut [f32], mask: &mut [bool]) -> SearchStep {
        loop {
            if let Some(search) = &mut self.search {
                match search.advance(obs, mask) {
                    SearchStep::NeedsEval => return SearchStep::NeedsEval,
                    SearchStep::Done => {
                        let search = self.search.take().expect("just matched");
                        if self.opponent_turn {
                            let legal = std::mem::take(&mut self.legal);
                            let action = self
                                .opponent
                                .as_mut()
                                .expect("an opponent turn implies an opponent")
                                .end_decision(search, &legal);
                            self.legal = legal;
                            self.record_opponent_move(action);
                        } else {
                            let result = self.agent.end_search(search);
                            self.finish_decision(sp, result);
                        }
                    }
                }
            } else if self.record.is_some() {
                return SearchStep::Done;
            } else {
                self.begin_decision(sp);
            }
        }
    }

    fn supply(&mut self, logits: &[f32], value: f32, mask: &mut [bool]) {
        let search = self
            .search
            .as_mut()
            .expect("supply without a search in progress");
        search.supply(logits, value, mask);
    }

    fn take_record(&mut self) -> Option<GameRecord> {
        self.record.take()
    }

    /// Skip forced moves, pick this decision's budget, and open a search — or finish the
    /// game if there is nothing left to decide.
    fn begin_decision(&mut self, sp: &SelfPlayConfig) {
        while !self.state.outcome.is_over() {
            let legal = self.state.legal_actions();
            if legal.len() == 1 {
                // Forced. No search, no sample — and the replay skips it by the same rule.
                self.state.apply_trusted(legal[0]);
                continue;
            }

            // Best-response mode: σ's turns are played by the frozen agent at its evaluation
            // settings and are **not** training targets. They still have to be recorded,
            // because the replay reconstructs the game by applying every chosen index in
            // turn; `replay_game` drops them from the targets by seat instead.
            let learner = match self.br_seat {
                None => true,
                Some(seat) => seat == self.state.acting_player(),
            };
            if !learner {
                let opponent = self
                    .opponent
                    .as_mut()
                    .expect("a best-response seat implies an opponent");
                match opponent.begin_decision(&self.state, &legal) {
                    // A network agent: suspend so the driver can batch this evaluation with
                    // the other games in flight, exactly as the learner's searches are.
                    Some(search) => {
                        self.opponent_turn = true;
                        self.search = Some(search);
                        self.legal = legal;
                        return;
                    }
                    // `random`, `greedy` and the rest decide without the network.
                    None => {
                        let action = opponent.choose(&self.state, &legal);
                        self.legal = legal;
                        self.record_opponent_move(action);
                        continue;
                    }
                }
            }
            self.opponent_turn = false;

            // Playout cap randomisation. Noise rides with the full budget: Dirichlet noise
            // on a 32-simulation search perturbs the prior without buying exploration, and
            // the move actually played is worse for it.
            let policy_target =
                !self.capping || self.cap_rng.unit() < sp.full_search_fraction as f64;
            if self.capping {
                let sims = if policy_target { sp.sims } else { sp.cap_sims };
                self.agent
                    .set_budget(sims, policy_target.then_some(sp.noise));
            }
            self.policy_target = policy_target;
            self.search = Some(self.agent.begin_search(&self.state, &legal));
            self.legal = legal;
            return;
        }

        self.record = Some(GameRecord {
            seed: self.seed,
            outcome: self.state.outcome,
            samples: std::mem::take(&mut self.samples),
        });
    }

    /// The network a suspended search is waiting on, so a batched driver can group games by
    /// it. In best-response mode there are two — the learner's and σ's — and a round of games
    /// in flight will generally be waiting on both.
    fn pending_evaluator(&self) -> Option<&Arc<crate::nn::MlpEvaluator>> {
        self.search.as_ref().map(|s| s.evaluator())
    }

    /// Record σ's move and play it, without making it a training target.
    ///
    /// The sample carries no policy and `policy_target = false`, which is the shape a capped
    /// learner decision already has. That collision is deliberate and harmless:
    /// [`replay_game`] drops σ's samples by **seat**, never by shape, because a capped
    /// learner decision looks identical here and *is* a value target.
    fn record_opponent_move(&mut self, action: Action) {
        let chosen = self
            .legal
            .iter()
            .position(|&a| a == action)
            .expect("an agent returns one of the actions it was given")
            as u16;
        self.samples.push(Sample {
            chosen,
            // Neutral and never read: the replay drops this sample before it reaches a target.
            root_value: 0.5,
            policy: Vec::new(),
            policy_target: false,
        });
        self.state.apply_trusted(self.legal[chosen as usize]);
    }

    /// Turn a finished search into a sample and play the move.
    fn finish_decision(&mut self, sp: &SelfPlayConfig, result: SearchResult) {
        let total: u32 = result.visits.iter().sum();

        let policy: Vec<(u16, f32)> = if total == 0 {
            // Only reachable at `sims == 1`, where the single simulation expands the root
            // and backs up without traversing an edge. Uniform is the honest target there.
            let p = 1.0 / self.legal.len() as f32;
            (0..self.legal.len()).map(|i| (i as u16, p)).collect()
        } else {
            result
                .visits
                .iter()
                .enumerate()
                .filter(|(_, &v)| v > 0)
                .map(|(i, &v)| (i as u16, v as f32 / total as f32))
                .collect()
        };

        // Counted over the **learner's** decisions, not over `samples`. In best-response mode
        // `samples` also holds σ's moves, so measuring the temperature window against it
        // would decay the learner's exploration twice as fast as the config asks for.
        self.learner_decisions += 1;
        let chosen = if (self.learner_decisions - 1) < sp.temperature_decisions {
            sample_policy(&policy, sp.temperature, &mut self.rng)
        } else {
            // Most-visited. Ties go to the lowest index, which is deterministic and matches
            // `NetMctsAgent::choose`.
            policy
                .iter()
                .copied()
                .fold((u16::MAX, f32::NEG_INFINITY), |best, e| {
                    if e.1 > best.1 {
                        e
                    } else {
                        best
                    }
                })
                .0
        };

        self.samples.push(Sample {
            chosen,
            root_value: result.root_value,
            // A capped search's visits are not a target, so they are not carried. Dropping
            // them here rather than at write time keeps the shard and the in-memory record
            // saying the same thing.
            policy: if self.policy_target {
                policy
            } else {
                Vec::new()
            },
            policy_target: self.policy_target,
        });
        self.state.apply_trusted(self.legal[chosen as usize]);
    }
}

/// Play games `lo..hi` of a shard with up to `batch` of them in flight at once.
///
/// The speed-up this exists for is entirely in [`MlpEvaluator::eval_masked_batch`]: the lane
/// trunk runs at ~14% of the machine's width on one position and ~85% on sixty-four, because
/// the batch is the one dimension of the dot product that carries no dependency. Nothing
/// about the games changes — see [`SearchInProgress`] — so the shard this writes is
/// byte-identical to the one `batch = 1` writes.
fn play_shard_batched(
    config: GameConfig,
    sp: &SelfPlayConfig,
    checkpoint: &Path,
    first_seed: u64,
    lo: usize,
    hi: usize,
    batch: usize,
    br: Option<&BrMode>,
    on_done: &mut dyn FnMut(),
) -> Vec<GameRecord> {
    // Warm the cache and fail loudly here rather than inside the loop.
    let _ = crate::nn::evaluator_for(checkpoint, &config)
        .unwrap_or_else(|e| panic!("netmcts: {e}"));
    let (od, ad) = (obs_dim(&config), action_dim(&config));
    let slots = crate::nn::batch_slots(hi - lo, batch);

    let mut obs = vec![0.0f32; slots * od];
    let mut masks = vec![false; slots * ad];
    let mut stage_obs = vec![0.0f32; slots * od];
    let mut stage_masks = vec![false; slots * ad];
    let mut logits = vec![0.0f32; slots * ad];
    let mut values = vec![0.0f32; slots];

    let mut runners: Vec<Option<GameRunner>> = (0..slots).map(|_| None).collect();
    // `(slot, evaluator identity)`. Ordinary self-play produces one key; best-response mode
    // produces two, because the learner and σ are different checkpoints and a round of games
    // in flight is generally waiting on both.
    let mut pending: Vec<(usize, usize)> = Vec::with_capacity(slots);
    let mut keys: Vec<usize> = Vec::with_capacity(2);
    let mut rows: Vec<usize> = Vec::with_capacity(slots);
    let mut scratches: Vec<(usize, crate::nn::BatchScratch)> = Vec::with_capacity(2);
    let mut next = lo;
    let mut out: Vec<GameRecord> = Vec::with_capacity(hi - lo);

    loop {
        pending.clear();
        for slot in 0..slots {
            if runners[slot].is_none() && next < hi {
                runners[slot] = Some(GameRunner::new(
                    config,
                    sp,
                    checkpoint,
                    first_seed + next as u64,
                    br,
                    next,
                ));
                next += 1;
            }
            let Some(runner) = runners[slot].as_mut() else {
                continue;
            };
            // Written at `slot`, not packed, because a row's group is not known until every
            // slot has been advanced. `advance` touches neither buffer unless it suspends.
            match runner.advance(
                sp,
                &mut obs[slot * od..(slot + 1) * od],
                &mut masks[slot * ad..(slot + 1) * ad],
            ) {
                SearchStep::NeedsEval => {
                    let key = Arc::as_ptr(
                        runner
                            .pending_evaluator()
                            .expect("a suspended search names its network"),
                    ) as usize;
                    pending.push((slot, key));
                }
                SearchStep::Done => {
                    out.push(runner.take_record().expect("a finished game has a record"));
                    runners[slot] = None;
                    on_done();
                }
            }
        }

        if pending.is_empty() {
            // Every live game contributes a row, so no rows means no live games.
            debug_assert!(runners.iter().all(|r| r.is_none()));
            if next >= hi {
                break;
            }
            continue;
        }

        keys.clear();
        for &(_, key) in &pending {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        for &key in &keys {
            rows.clear();
            rows.extend(pending.iter().filter(|(_, k)| *k == key).map(|(s, _)| *s));
            for (row, &slot) in rows.iter().enumerate() {
                stage_obs[row * od..(row + 1) * od]
                    .copy_from_slice(&obs[slot * od..(slot + 1) * od]);
                stage_masks[row * ad..(row + 1) * ad]
                    .copy_from_slice(&masks[slot * ad..(slot + 1) * ad]);
            }
            let evaluator = runners[rows[0]]
                .as_ref()
                .expect("a pending slot is live")
                .pending_evaluator()
                .expect("a pending slot has a suspended search")
                .clone();
            let at = match scratches.iter().position(|(k, _)| *k == key) {
                Some(i) => i,
                None => {
                    scratches.push((key, evaluator.batch_scratch(slots)));
                    scratches.len() - 1
                }
            };
            let n = rows.len();
            evaluator.eval_masked_batch(
                &stage_obs[..n * od],
                n,
                &stage_masks[..n * ad],
                &mut logits[..n * ad],
                &mut values[..n],
                &mut scratches[at].1,
            );
            // `supply` clears the indices `advance` set, so it gets the slot's own mask
            // buffer back rather than the staged copy.
            for (row, &slot) in rows.iter().enumerate() {
                runners[slot]
                    .as_mut()
                    .expect("a pending slot is live")
                    .supply(
                        &logits[row * ad..(row + 1) * ad],
                        values[row],
                        &mut masks[slot * ad..(slot + 1) * ad],
                    );
            }
        }
    }

    // Games finish out of order — a short game started later can end first — and the shard's
    // bytes must not depend on that. Seeds are `first_seed + g`, so this is game order.
    out.sort_by_key(|r| r.seed);
    out
}

/// Sample an entry with probability proportional to `share^(1/temperature)`.
fn sample_policy(policy: &[(u16, f32)], temperature: f32, rng: &mut Rng) -> u16 {
    debug_assert!(!policy.is_empty());
    if temperature <= 0.0 {
        return policy
            .iter()
            .copied()
            .fold((u16::MAX, f32::NEG_INFINITY), |b, e| if e.1 > b.1 { e } else { b })
            .0;
    }
    let inv = 1.0 / temperature;
    let weights: Vec<f64> = policy
        .iter()
        .map(|&(_, p)| (p as f64).powf(inv as f64))
        .collect();
    let total: f64 = weights.iter().sum();
    if !(total > 0.0) {
        return policy[rng.index(policy.len())].0;
    }
    let mut r = rng.unit() * total;
    for (i, w) in weights.iter().enumerate() {
        r -= w;
        if r < 0.0 {
            return policy[i].0;
        }
    }
    // Floating-point residue only.
    policy[policy.len() - 1].0
}

/// Play `games` self-play games and write a shard.
///
/// Games are sharded by contiguous seed range, so the file's game order — and therefore its
/// bytes — do not depend on `threads`. `phase3_a_shard_does_not_depend_on_the_thread_count`
/// pins that, for the same reason the ladder has such a test: a corpus whose contents move
/// when you change `--threads` is not reproducible.
#[allow(clippy::too_many_arguments)]
pub fn run(
    config: GameConfig,
    sp: &SelfPlayConfig,
    checkpoint: &Path,
    first_seed: u64,
    games: usize,
    threads: usize,
    eval_batch: usize,
    generation: u32,
    out: &Path,
    progress: bool,
    br: Option<&BrMode>,
) -> Result<SelfPlayReport, String> {
    let started = Instant::now();
    // Load once, up front, so a bad checkpoint is an error here rather than a panic inside a
    // worker thread a minute later.
    let evaluator = crate::nn::evaluator_for(checkpoint, &config)?;
    let arch = evaluator.arch();
    crate::encode::reset_observed_max_slots();

    let threads = threads.max(1).min(games.max(1));
    let shards: Vec<(usize, usize)> = (0..threads)
        .map(|t| (games * t / threads, games * (t + 1) / threads))
        .filter(|(lo, hi)| lo < hi)
        .collect();

    let done = AtomicUsize::new(0);
    let report_every = (games / 20).clamp(1, 500);

    let eval_batch = eval_batch.max(1);
    let results: Vec<Vec<GameRecord>> = std::thread::scope(|scope| {
        let handles: Vec<_> = shards
            .iter()
            .map(|&(lo, hi)| {
                let done = &done;
                scope.spawn(move || {
                    let report = |done: &AtomicUsize| {
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if progress && (n % report_every == 0 || n == games) {
                            let secs = started.elapsed().as_secs_f64();
                            let rate = n as f64 / secs.max(1e-9);
                            eprintln!(
                                "  self-play {n}/{games} · {rate:.1} games/sec · \
                                 eta {:.0}s",
                                (games - n) as f64 / rate.max(1e-9)
                            );
                        }
                    };
                    if eval_batch > 1 {
                        return play_shard_batched(
                            config,
                            sp,
                            checkpoint,
                            first_seed,
                            lo,
                            hi,
                            eval_batch,
                            br,
                            &mut || report(done),
                        );
                    }
                    let mut out = Vec::with_capacity(hi - lo);
                    for g in lo..hi {
                        out.push(play_game(
                            config,
                            sp,
                            checkpoint,
                            first_seed + g as u64,
                            br,
                            g,
                        ));
                        report(done);
                    }
                    out
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a self-play worker panicked"))
            .collect()
    });

    let mut report = SelfPlayReport::default();
    let mut header = String::new();
    use std::fmt::Write as _;
    let _ = writeln!(header, "engine_version={}", crate::VERSION);
    let _ = writeln!(header, "generation={generation}");
    let _ = writeln!(header, "checkpoint={}", checkpoint.display());
    // Best-response mode (`PLAN.md` §6a). Absent on every ordinary self-play shard, and
    // `Shard::read` defaults it to "no opponent, both seats are targets" — which is what
    // every shard written before this existed means. The learner's seat is not stored: it is
    // `BrMode::seat(game index)`, and the reader knows the index.
    if let Some(b) = br {
        let _ = writeln!(header, "br_opponent={}", b.opponent.name());
    }
    let _ = writeln!(header, "first_seed={first_seed}");
    let _ = writeln!(header, "games={games}");
    let _ = writeln!(header, "sims={}", sp.sims);
    let _ = writeln!(header, "c_puct={}", sp.c_puct);
    let _ = writeln!(header, "dirichlet_alpha={}", sp.noise.alpha);
    let _ = writeln!(header, "dirichlet_weight={}", sp.noise.weight);
    let _ = writeln!(header, "temperature={}", sp.temperature);
    let _ = writeln!(header, "full_search_fraction={}", sp.full_search_fraction);
    let _ = writeln!(header, "cap_sims={}", sp.cap_sims);
    let _ = writeln!(
        header,
        "temperature_decisions={}",
        sp.temperature_decisions
    );
    let _ = writeln!(header, "width={}", arch.width);
    let _ = writeln!(header, "blocks={}", arch.blocks);
    // Recorded, not relied on: the replay recomputes observations with whatever encoder is
    // current. They are here so a shard can say which layout produced it.
    let _ = writeln!(
        header,
        "obs_layout_hash={:016x}",
        crate::encode::obs_layout_hash(&config)
    );
    let _ = writeln!(
        header,
        "action_layout_hash={:016x}",
        crate::encode::action_layout_hash(&config)
    );
    // Which *game* this shard is of. Unlike the layout hashes, this one is not implied by
    // anything else in the file: the encoder is rank-agnostic, so a shard generated under a
    // modded ruleset has an identical layout and is indistinguishable without it
    // (`MODULAR_RULES.md` §6). Python reads it back off the header and refuses to mix two
    // rulesets in one replay buffer.
    let _ = writeln!(header, "rules_name={}", config.rules_name);
    let _ = writeln!(header, "rules_hash={:016x}", config.rules_hash());

    let config_text = config.to_config_string();
    let mut bytes: Vec<u8> = Vec::with_capacity(games * 12_000);
    bytes.extend_from_slice(SHARD_MAGIC);
    bytes.extend_from_slice(&SHARD_VERSION.to_le_bytes());
    bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&(config_text.len() as u32).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(config_text.as_bytes());

    for record in results.iter().flatten() {
        report.games += 1;
        report.samples += record.samples.len();
        report.total_decisions += record.samples.len();
        match record.outcome {
            Outcome::Win(Player::P0) => report.p0_wins += 1,
            Outcome::Win(Player::P1) => report.p1_wins += 1,
            _ => report.draws += 1,
        }
        bytes.extend_from_slice(&record.seed.to_le_bytes());
        bytes.extend_from_slice(&(record.samples.len() as u32).to_le_bytes());
        bytes.push(outcome_code(record.outcome));
        for sample in &record.samples {
            bytes.extend_from_slice(&sample.chosen.to_le_bytes());
            bytes.extend_from_slice(&(sample.policy.len() as u16).to_le_bytes());
            bytes.extend_from_slice(&sample.root_value.to_le_bytes());
            bytes.push(u8::from(sample.policy_target));
            if sample.policy_target {
                report.policy_targets += 1;
            }
            for &(index, share) in &sample.policy {
                bytes.extend_from_slice(&index.to_le_bytes());
                bytes.extend_from_slice(&share.to_le_bytes());
            }
        }
    }

    if let Some(dir) = out.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("cannot create `{}`: {e}", dir.display()))?;
        }
    }
    std::fs::write(out, &bytes).map_err(|e| format!("cannot write `{}`: {e}", out.display()))?;

    report.bytes = bytes.len();
    report.max_slots_seen = crate::encode::observed_max_slots();
    report.elapsed_secs = started.elapsed().as_secs_f64();
    Ok(report)
}

/// How a game ended, in one byte.
///
/// **The three kinds of draw are kept apart, and that is the whole reason for shard version
/// 2.** `FINDINGS.md` F3.6: an engine-declared stalemate is worth
/// `config.stalemate_value` to a learner while a mutual lane win — a real outcome in
/// `game_rules.md` §7 — is worth half a point. A shard that only recorded "draw" could not
/// tell the replay which one it was, so every stall would have trained as an honest tie.
fn outcome_code(outcome: Outcome) -> u8 {
    match outcome {
        Outcome::Win(Player::P0) => 0,
        Outcome::Win(Player::P1) => 1,
        Outcome::Draw(DrawReason::MutualLaneWin) => 2,
        Outcome::Draw(DrawReason::Stalemate) => 3,
        Outcome::Draw(DrawReason::PlyLimit) => 4,
        // Self-play only records finished games; `run` plays every one to a terminal.
        Outcome::Ongoing => unreachable!("an unfinished game reached the shard writer"),
    }
}

fn outcome_from_code(code: u8) -> Outcome {
    match code {
        0 => Outcome::Win(Player::P0),
        1 => Outcome::Win(Player::P1),
        2 => Outcome::Draw(DrawReason::MutualLaneWin),
        4 => Outcome::Draw(DrawReason::PlyLimit),
        // 3, and anything unknown, is the conservative reading: a stall.
        _ => Outcome::Draw(DrawReason::Stalemate),
    }
}

// ============================================================== reading and replaying ==

/// A shard, parsed but not yet replayed.
#[derive(Clone, Debug)]
pub struct Shard {
    pub path: PathBuf,
    /// The header's `key=value` lines, in file order.
    pub header: Vec<(String, String)>,
    /// The configuration the games were played under, reconstructed from the shard.
    pub config: GameConfig,
    pub games: Vec<ShardGame>,
}

#[derive(Clone, Debug)]
pub struct ShardGame {
    pub seed: u64,
    pub outcome_code: u8,
    pub samples: Vec<Sample>,
}

impl Shard {
    /// The frozen opponent this shard was played against, if it is a best-response shard
    /// (`PLAN.md` §6a).
    ///
    /// `None` means ordinary self-play, where one checkpoint played both seats and every
    /// decision is a training target — which is exactly what a shard written before §6a
    /// existed means, so those replay unchanged and [`SHARD_VERSION`] did not have to move.
    pub fn br_opponent(&self) -> Option<&str> {
        self.header
            .iter()
            .find(|(k, _)| k == "br_opponent")
            .map(|(_, v)| v.as_str())
    }
}

impl ShardGame {
    /// How this game ended, including *which* kind of draw — see [`outcome_code`].
    pub fn outcome(&self) -> Outcome {
        outcome_from_code(self.outcome_code)
    }
}

impl Shard {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.header
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn sample_count(&self) -> usize {
        self.games.iter().map(|g| g.samples.len()).sum()
    }

    pub fn read(path: &Path) -> Result<Shard, String> {
        let data = std::fs::read(path).map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
        let mut at = 0usize;

        macro_rules! take {
            ($n:expr, $what:expr) => {{
                let n = $n;
                if data.len() < at + n {
                    return Err(format!("{}: truncated reading {}", path.display(), $what));
                }
                let slice = &data[at..at + n];
                at += n;
                slice
            }};
        }

        if take!(6, "magic") != SHARD_MAGIC {
            return Err(format!("{}: not a .d52sp shard (bad magic)", path.display()));
        }
        let version = u16::from_le_bytes(take!(2, "version").try_into().expect("2 bytes"));
        if version != SHARD_VERSION {
            let why = if version == 1 {
                " — version 1 recorded every draw as one byte, so it cannot say which of \
                 its draws were engine-declared stalemates. Regenerate rather than reuse \
                 it; see FINDINGS.md F3.6"
            } else {
                ""
            };
            return Err(format!(
                "{}: shard format version {version}, this build reads {SHARD_VERSION}{why}",
                path.display()
            ));
        }
        let header_len =
            u32::from_le_bytes(take!(4, "header length").try_into().expect("4 bytes")) as usize;
        let config_len =
            u32::from_le_bytes(take!(4, "config length").try_into().expect("4 bytes")) as usize;
        let header_text = std::str::from_utf8(take!(header_len, "header"))
            .map_err(|_| format!("{}: header is not UTF-8", path.display()))?
            .to_string();
        let config_text = std::str::from_utf8(take!(config_len, "config"))
            .map_err(|_| format!("{}: config is not UTF-8", path.display()))?
            .to_string();

        let header: Vec<(String, String)> = header_text
            .lines()
            .filter_map(|line| line.split_once('='))
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let config = GameConfig::from_config_str(&config_text)
            .map_err(|e| format!("{}: embedded config is invalid: {e}", path.display()))?;

        // A sample's `chosen` and its policy indices are positions in `legal_actions()`, so
        // a shard is only replayable by a build that enumerates the same actions in the same
        // order. The header has always carried the layout hashes; until 2026-09-03 nothing
        // read them back, and removing `Action::Pass` is exactly the change that would have
        // gone unnoticed — the indices still parse, they just name different moves. That
        // failure is invisible: nothing crashes, the corpus is quietly wrong, and the
        // natural suspect is the training loop.
        for (key, current) in [
            ("action_layout_hash", action_layout_hash(&config)),
            ("obs_layout_hash", obs_layout_hash(&config)),
        ] {
            let recorded = header
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
                .ok_or_else(|| format!("{}: header has no {key}", path.display()))?;
            let expected = format!("{current:016x}");
            if recorded != expected {
                return Err(format!(
                    "{}: {key} is {recorded} in the shard but {expected} in this build — the \
                     shard was generated against a different encoder and its action indices \
                     mean something else here. Regenerate it.",
                    path.display()
                ));
            }
        }

        // Same shape for the ruleset, and for the same reason one level up: a shard written
        // before `rules_hash` existed has no line and is accepted (it can only be canonical,
        // since nothing else could be expressed then), but a shard whose stamp disagrees
        // with its own embedded config has been edited and is refused.
        if let Some((_, recorded)) = header.iter().find(|(k, _)| k == "rules_hash") {
            let expected = format!("{:016x}", config.rules_hash());
            if recorded != &expected {
                return Err(format!(
                    "{}: rules_hash is {recorded} in the shard header but its own embedded \
                     config hashes to {expected}. The header and the config disagree about \
                     which game was played.",
                    path.display()
                ));
            }
        }

        let mut games = Vec::new();
        while at < data.len() {
            let seed = u64::from_le_bytes(take!(8, "game seed").try_into().expect("8 bytes"));
            let count =
                u32::from_le_bytes(take!(4, "decision count").try_into().expect("4 bytes")) as usize;
            let outcome_code = take!(1, "outcome")[0];
            let mut samples = Vec::with_capacity(count);
            for _ in 0..count {
                let chosen = u16::from_le_bytes(take!(2, "chosen").try_into().expect("2 bytes"));
                let entries =
                    u16::from_le_bytes(take!(2, "entry count").try_into().expect("2 bytes")) as usize;
                let root_value =
                    f32::from_le_bytes(take!(4, "root value").try_into().expect("4 bytes"));
                let policy_target = take!(1, "policy target flag")[0] != 0;
                let mut policy = Vec::with_capacity(entries);
                for _ in 0..entries {
                    let index = u16::from_le_bytes(take!(2, "policy index").try_into().expect("2"));
                    let share = f32::from_le_bytes(take!(4, "policy share").try_into().expect("4"));
                    policy.push((index, share));
                }
                samples.push(Sample {
                    chosen,
                    root_value,
                    policy,
                    policy_target,
                });
            }
            games.push(ShardGame {
                seed,
                outcome_code,
                samples,
            });
        }

        Ok(Shard {
            path: path.to_path_buf(),
            header,
            config,
            games,
        })
    }
}

/// A replayed shard: exactly the tensors the trainer fits, in the current encoding.
///
/// Observations are **sparse** — `FINDINGS.md` F3.3 measures them at 4.8% dense — because a
/// dense generation is 2 GB of f32 and a sparse one is 300 MB. The trainer scatters a batch
/// into a dense tensor on the way to the device.
#[derive(Clone, Debug, Default)]
pub struct TrainingSet {
    pub samples: usize,
    /// Decisions the replay **walked past**, kept or not. Equal to [`samples`] for an
    /// ordinary shard at `stride = 1`, and larger whenever something is filtered — thinning,
    /// or best-response mode dropping σ's seat.
    ///
    /// This is what a caller checks against the shard's own count to know the trajectories
    /// still reproduce the games they were recorded from. Comparing `samples` instead was
    /// right until §6a made a legitimate shard produce fewer targets than it holds decisions,
    /// at which point that check started failing on correct data and could no longer be
    /// trusted to mean anything.
    pub consumed: usize,
    pub obs_dim: usize,
    pub action_dim: usize,
    /// `obs_offset[i]..obs_offset[i+1]` indexes `obs_index` / `obs_value` for sample `i`.
    pub obs_offset: Vec<u32>,
    pub obs_index: Vec<u32>,
    pub obs_value: Vec<f32>,
    /// Same shape, over encoded action indices. This is where the layout-independent legal
    /// indices in the shard become indices into the policy head.
    pub policy_offset: Vec<u32>,
    pub policy_index: Vec<u32>,
    pub policy_prob: Vec<f32>,
    /// The value target, in `-1.0..=1.0` to match the network's `tanh` head.
    pub value: Vec<f32>,
    /// The search's own root value, same convention. Diagnostic only.
    pub root_value: Vec<f32>,
    /// `1` where the sample carries a policy target, `0` where playout cap randomisation
    /// capped the search. One byte per sample.
    ///
    /// ⚠️ A capped sample has an **empty** policy span, so a trainer that ignored this and
    /// took a cross-entropy against the stored target would compute a zero loss for it and
    /// silently divide by the full batch size — the policy gradient would be scaled down by
    /// the capped fraction with nothing to say so. `py/duel52/train/trainer.py` masks on
    /// this, and `phase4_capped_samples_carry_a_value_target_and_no_policy_target` is the
    /// guard on the shape.
    pub policy_target: Vec<u8>,
}

/// Replay one game and append its samples to `out`.
///
/// `stride` keeps one sample in `stride`. Consecutive decisions in one game are highly
/// correlated — the board barely moves between two of the three actions in a turn — so
/// thinning is nearly free in signal and linear in memory, and a generation's replayed
/// tensors are the largest thing the trainer holds. The phase is offset by the game seed so
/// the kept samples are not always the same points in the turn cycle.
fn replay_game(
    config: GameConfig,
    game: &ShardGame,
    stride: usize,
    br_seat: Option<Player>,
    obs: &mut Vec<f32>,
    out: &mut TrainingSet,
) {
    let mut state = GameState::new(config, game.seed);
    let mut next = 0usize;
    // Counted over the learner's decisions only, so that thinning a best-response shard does
    // not interact with the seat filter below: σ's moves must not consume stride positions or
    // the kept fraction would depend on how the two players' turns happen to interleave.
    let mut eligible = 0usize;
    let phase = (game.seed % stride as u64) as usize;
    while !state.outcome.is_over() && next < game.samples.len() {
        let legal = state.legal_actions();
        if legal.len() == 1 {
            // The generator recorded nothing here, so neither does the replay.
            state.apply_trusted(legal[0]);
            continue;
        }
        let sample = &game.samples[next];
        let actor = state.acting_player();
        // Best-response mode (`PLAN.md` §6a): σ's moves are in the shard because the replay
        // reconstructs the game by applying every chosen index, but they are **not** targets.
        // Filtered by seat rather than by shape — a capped learner decision also has an empty
        // policy and `policy_target = false`, and that one *is* a value target.
        let mine = match br_seat {
            None => true,
            Some(seat) => seat == actor,
        };
        let keep = mine && (eligible + phase) % stride == 0;
        if mine {
            eligible += 1;
        }
        next += 1;
        out.consumed += 1;
        if !keep {
            state.apply_trusted(legal[sample.chosen as usize]);
            continue;
        }

        crate::encode::encode_observation(&state, actor, obs);
        for (i, &v) in obs.iter().enumerate() {
            if v != 0.0 {
                out.obs_index.push(i as u32);
                out.obs_value.push(v);
            }
        }
        out.obs_offset.push(out.obs_index.len() as u32);

        for &(legal_index, share) in &sample.policy {
            let action = legal[legal_index as usize];
            out.policy_index
                .push(crate::encode::encode_action(&action, &state) as u32);
            out.policy_prob.push(share);
        }
        out.policy_offset.push(out.policy_index.len() as u32);

        // `learning_value`, not `value_for` — see `GameConfig::stalemate_value`. Rescaled
        // from the engine's `0.0..=1.0` to the `tanh` head's `-1.0..=1.0`.
        out.value.push(
            2.0 * config.learning_value(outcome_from_code(game.outcome_code), actor) - 1.0,
        );
        out.root_value.push(2.0 * sample.root_value - 1.0);
        out.policy_target.push(u8::from(sample.policy_target));
        out.samples += 1;

        state.apply_trusted(legal[sample.chosen as usize]);
    }
    debug_assert_eq!(
        next,
        game.samples.len(),
        "replay of seed {} consumed {next} of {} samples — the recorded trajectory does not \
         match what the engine now does",
        game.seed,
        game.samples.len()
    );
}

/// Replay every game in `shard`, encoding observations with the **current** encoder and
/// valuing outcomes under the configuration the shard was played with.
///
/// `threads` shards by game, and the output is concatenated in shard order, so the result
/// does not depend on the thread count. `stride` thins the samples — see [`replay_game`].
pub fn replay(shard: &Shard, threads: usize, stride: usize) -> TrainingSet {
    replay_with(shard, shard.config, threads, stride)
}

/// [`replay`], but valuing outcomes under `config` rather than the shard's own.
///
/// The reason this is public rather than a test hook: `config.stalemate_value` is a
/// *learning* weight, not a rule (`FINDINGS.md` F3.6), so changing it should not cost a
/// corpus. Trajectories are stored precisely so that a decision like "how bad is a stall,
/// really?" can be re-asked of games already played, and re-valuing 50,000 games is seconds
/// of CPU against hours of self-play.
///
/// `config` must be the shard's configuration in every respect that changes how a game
/// *plays*; only the learning weights are meant to differ. The replay reconstructs positions
/// from `(config, seed, decisions)`, so a genuinely different rules config would desynchronise
/// and the sample-count check in `Shard`'s callers would catch it.
pub fn replay_with(
    shard: &Shard,
    config: GameConfig,
    threads: usize,
    stride: usize,
) -> TrainingSet {
    let stride = stride.max(1);
    let obs_dim = crate::encode::obs_dim(&config);
    let action_dim = crate::encode::action_dim(&config);
    // Absent on every shard written before `PLAN.md` §6a, which is what makes those replay
    // unchanged: no key means no opponent, and every decision is a target.
    let br = shard.br_opponent();
    let n = shard.games.len();
    let threads = threads.max(1).min(n.max(1));

    let ranges: Vec<(usize, usize)> = (0..threads)
        .map(|t| (n * t / threads, n * (t + 1) / threads))
        .filter(|(lo, hi)| lo < hi)
        .collect();

    let parts: Vec<TrainingSet> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .iter()
            .map(|&(lo, hi)| {
                let games = &shard.games[lo..hi];
                scope.spawn(move || {
                    let mut part = TrainingSet {
                        obs_dim,
                        action_dim,
                        ..TrainingSet::default()
                    };
                    let mut obs = vec![0.0f32; obs_dim];
                    for (i, game) in games.iter().enumerate() {
                        // The learner's seat is derived from the game's position in the
                        // shard, which is why it is not stored per game. `lo + i` is that
                        // position: games are written in seed order and shards are
                        // contiguous ascending ranges.
                        let seat = br.map(|_| BrMode::seat(lo + i));
                        replay_game(config, game, stride, seat, &mut obs, &mut part);
                    }
                    part
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a replay worker panicked"))
            .collect()
    });

    let mut out = TrainingSet {
        obs_dim,
        action_dim,
        obs_offset: vec![0],
        policy_offset: vec![0],
        ..TrainingSet::default()
    };
    for part in parts {
        let obs_base = out.obs_index.len() as u32;
        let policy_base = out.policy_index.len() as u32;
        out.samples += part.samples;
        out.consumed += part.consumed;
        out.obs_index.extend_from_slice(&part.obs_index);
        out.obs_value.extend_from_slice(&part.obs_value);
        out.obs_offset
            .extend(part.obs_offset.iter().map(|o| o + obs_base));
        out.policy_index.extend_from_slice(&part.policy_index);
        out.policy_prob.extend_from_slice(&part.policy_prob);
        out.policy_offset
            .extend(part.policy_offset.iter().map(|o| o + policy_base));
        out.value.extend_from_slice(&part.value);
        out.root_value.extend_from_slice(&part.root_value);
    out.policy_target.extend_from_slice(&part.policy_target);
    }
    out
}
