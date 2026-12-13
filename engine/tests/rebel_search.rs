//! ReBeL's search in Rust (`engine/src/rebel.rs`, `PLAN.md` item 9): the checkpoint format,
//! the value net's pieces, root sampling in every variant, the solve, and the agent under
//! every registered ruleset.
//!
//! What is *not* here is parity with the Python search — that needs PyTorch and lives in
//! `py/tests/test_rebel_parity.py`. These tests pin everything the Rust side can check on its
//! own, so `cargo test` alone catches a broken port.
//!
//! Naming follows `CLAUDE.md`: a ruling's test is named for its section, machinery is
//! `rebel_…`.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::*;
use duel52_engine::nn::{Arch, MlpEvaluator, Weights};
use duel52_engine::rebel::{self, RebelAgent, SearchParams};
use duel52_engine::{
    probe, Agent, AgentSpec, DrawReason, GameConfig, GameState, Outcome, Pending, Player, Rng,
    Variant,
};

fn tiny_flat(config: &GameConfig) -> Arch {
    Arch { width: 16, blocks: 1, value_hidden: 8, ..Arch::default_for(config) }
}

fn tiny_lane(config: &GameConfig) -> Arch {
    Arch::lane_for(config, 16, 2, 8)
}

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("duel52-rebel-search-{}-{name}.d52nn", std::process::id()))
}

fn net(config: &GameConfig, arch: Arch, seed: u64) -> Arc<MlpEvaluator> {
    let w = Weights::random(seed, arch).with_random_belief(seed + 1, "");
    Arc::new(MlpEvaluator::new(w, config))
}

fn small() -> SearchParams {
    SearchParams { particles: 3, num_iters: 8, ..SearchParams::default() }
}

/// Seeds for [`rebel::root_worlds`], drawn as the agent draws them.
fn seeds(k: usize, seed: u64) -> Vec<u64> {
    let mut rng = Rng::new(seed);
    (0..3 * k).map(|_| rng.next_u64() >> 1).collect()
}

// ============================================================ the checkpoint ==

/// A ReBeL checkpoint is the AlphaZero layout plus two tensors, and says so in its header;
/// an AlphaZero checkpoint written by this build is byte-identical to one written before.
#[test]
fn rebel_a_rebel_checkpoint_round_trips_and_an_alphazero_one_is_unchanged() {
    let config = GameConfig::default();
    for arch in [tiny_flat(&config), tiny_lane(&config)] {
        let az = Weights::random(7, arch);
        let az_header = Weights::header_string(&arch, &config);
        assert!(!az_header.contains("learner"), "an AlphaZero header names no learner");
        assert!(!az_header.contains("w_self"));

        let search = "particles:8,max_depth:2";
        let rb = az.clone().with_random_belief(8, search);
        let path = temp(&format!("round-trip-{}", arch.kind.as_str()));
        rb.save(&path, &config).unwrap();
        let back = Weights::load(&path, &config).unwrap();
        assert_eq!(back, rb, "a ReBeL checkpoint must read back exactly");
        let bytes = std::fs::read(&path).unwrap();
        let header = Weights::header_of(&bytes).unwrap();
        assert!(header.contains("learner=rebel\n"));
        assert!(header.contains(&format!("rebel_search={search}\n")));
        assert!(header.contains(",w_self.weight,w_opp.weight\n"), "belief tensors come last");
        // The extra bytes are exactly the two belief matrices.
        let az_bytes = az.to_bytes(&config);
        let extra = 2 * 4 * arch.value_hidden * arch.width;
        assert_eq!(
            bytes.len() - header.len(),
            az_bytes.len() - az_header.len() + extra
        );
        let _ = std::fs::remove_file(&path);
    }
}

/// `py/duel52/rebel/valuenet.py`'s identity: with both belief summaries zero the PBS value
/// net is the AlphaZero value head, bit for bit — and the batched embedding is the
/// single-row trunk, bit for bit, which is what lets a solve batch its leaf rows.
#[test]
fn rebel_the_value_net_with_zero_beliefs_is_the_alphazero_value_head() {
    use duel52_engine::nn::Evaluator;
    let config = GameConfig::default();
    let positions: Vec<GameState> = sample_positions()
        .into_iter()
        .filter(|s| s.config == config)
        .take(12)
        .collect();
    for arch in [tiny_flat(&config), tiny_lane(&config)] {
        let ev = MlpEvaluator::new(Weights::random(3, arch).with_random_belief(4, ""), &config);
        let od = duel52_engine::obs_dim(&config);
        let ad = duel52_engine::action_dim(&config);
        let mut xs = vec![0.0f32; positions.len() * od];
        for (i, s) in positions.iter().enumerate() {
            duel52_engine::encode_observation(s, s.acting_player(), &mut xs[i * od..(i + 1) * od]);
        }
        let w = ev.embed_width();
        let mut batched = vec![0.0f32; positions.len() * w];
        // A scratch smaller than the batch, so the chunking path runs too.
        let mut bs = ev.batch_scratch(5);
        ev.embed_batch(&xs, positions.len(), &mut batched, &mut bs);
        let mut scratch = ev.scratch();
        let mut one = vec![0.0f32; w];
        let mut pre = vec![0.0f32; arch.value_hidden];
        let mut proj = vec![0.0f32; arch.value_hidden];
        for i in 0..positions.len() {
            ev.embed_one(&xs[i * od..(i + 1) * od], &mut one, &mut scratch);
            let b = &batched[i * w..(i + 1) * w];
            assert!(
                one.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "the batched embedding is not the single-row trunk ({})",
                arch.kind.as_str()
            );
            ev.value_pre(&one, &mut pre);
            // A zero summary projects to zero, whatever the belief weights are.
            ev.belief_proj(true, &vec![0.0; w], &mut proj);
            assert!(proj.iter().all(|&x| x == 0.0));
            let v = ev.value_finish(&pre);
            let mut logits = vec![0.0f32; ad];
            let mut values = [0.0f32; 1];
            ev.eval_batch(&xs[i * od..(i + 1) * od], 1, &mut logits, &mut values);
            assert_eq!(v.to_bits(), values[0].to_bits(), "value head differs ({})", arch.kind.as_str());
        }
    }
}

// ============================================================ the root ==

/// §9a: in the split variants every pair of hypotheses is a world, and the prior is exactly
/// the uniform `1 / K²` it was before base support existed.
#[test]
fn rule_9a_split_roots_are_the_full_grid_at_a_uniform_prior() {
    for state in sample_positions().into_iter().filter(|s| s.config.variant.is_split()).take(30) {
        let k = 4;
        let (worlds, prior) = rebel::root_worlds(&state, k, &seeds(k, 1));
        assert_eq!(worlds.len(), k * k);
        assert!(prior.iter().all(|&p| p == 1.0 / (k * k) as f64));
        let key = state.public_key();
        assert!(worlds.iter().all(|w| w.public_key() == key));
    }
}

/// §2: the base game's single deck. A pair of hypotheses that over-claims a rank is dropped,
/// every world kept balances the deck, the true information set is always present, and the
/// prior is a distribution.
#[test]
fn rule_2_base_roots_are_consistent_weighted_and_hold_the_truth() {
    let (mut kept, mut offered, mut positions) = (0usize, 0usize, 0usize);
    let mut weights_varied = 0;
    for state in sample_positions().into_iter().filter(|s| !s.config.variant.is_split()) {
        let k = 6;
        let (worlds, prior) = rebel::root_worlds(&state, k, &seeds(k, 7 + positions as u64));
        offered += k * k;
        kept += worlds.len();
        positions += 1;
        assert!(!worlds.is_empty());
        let total: f64 = prior.iter().sum();
        assert!((total - 1.0).abs() < 1e-9, "prior sums to {total}");
        if prior.iter().any(|&p| (p - prior[0]).abs() > 1e-12) {
            weights_varied += 1;
        }
        let me = state.acting_player();
        let key = state.public_key();
        let mine = state.info_key(me);
        assert!(
            worlds.iter().any(|w| w.info_key(me) == mine),
            "the actor's true information set is missing from the root"
        );
        for w in &worlds {
            assert_eq!(w.public_key(), key);
            assert_eq!(w.card_census(), w.expected_card_count());
            assert!(w.deck_is_consistent(Player::P0) && w.deck_is_consistent(Player::P1));
        }
    }
    let rate = kept as f64 / offered as f64;
    println!("base roots: {kept} of {offered} pairs consistent ({rate:.3}) over {positions} positions");
    assert!(positions > 20, "only {positions} base positions");
    // 0.789 on this sample at K = 6; FINDINGS.md F9.2 has it by game stage at K = 16 (0.91 at
    // the deal, 0.43 late). The floor catches a splice that refuses everything, not the rate.
    assert!(rate > 0.2, "only {rate:.3} of base pairs survive");
    assert!(weights_varied > 0, "the base prior never moved off uniform — the weights are dead");
}

/// `two-choose`'s give-back holds a rank out of hand while its owner decides where it goes.
/// The owner knows it and the opponent does not, so it is in the owner's information key
/// only.
#[test]
fn rule_10a_a_held_give_back_rank_is_private_to_its_holder() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../configs/rules/two-choose.toml");
    let config = GameConfig::from_config_file(&path).unwrap();
    let mut found = 0;
    'seeds: for seed in 0..400u64 {
        let mut state = GameState::new(config, seed);
        let mut rng = Rng::new(seed);
        while !state.outcome.is_over() {
            for p in Player::BOTH {
                if let Some(held) = state.held_rank(p) {
                    let mut other = state.clone();
                    let to = duel52_engine::Rank::from_index((held.index() + 1) % 13);
                    for pending in other.pending.iter_mut() {
                        if let Pending::ChooseOption { kind, .. } = pending {
                            *kind = duel52_engine::state::OptionChoice::GiveBackDestination { rank: to };
                        }
                    }
                    assert_ne!(state.info_key(p), other.info_key(p), "the holder knows it");
                    assert_eq!(state.info_key(p.other()), other.info_key(p.other()));
                    assert_eq!(state.public_key(), other.public_key());
                    found += 1;
                    if found >= 5 {
                        break 'seeds;
                    }
                    continue 'seeds;
                }
            }
            let legal = state.legal_actions();
            state.apply_trusted(*rng.choose(&legal).unwrap());
        }
    }
    assert!(found >= 5, "only {found} give-back nodes found");
}

// ============================================================ the solve ==

/// Every strategy a solve produces is a distribution over its information set's actions,
/// and the root rows cover every root world.
#[test]
fn rebel_a_solve_yields_distributions() {
    let config = GameConfig::default();
    let ev = net(&config, tiny_lane(&config), 11);
    let params = SearchParams { max_depth: 2, ..small() };
    for state in sample_positions().into_iter().filter(|s| s.config == config).take(8) {
        let (worlds, prior) = rebel::root_worlds(&state, params.particles, &seeds(3, 2));
        let s = rebel::solve(worlds, &prior, &ev, &params, 5, 1);
        for i in 0..s.tree.iset_n.len() {
            for which in [rebel::TestPolicy::Sampled, rebel::TestPolicy::Average] {
                let p = s.policy(i, which);
                let sum: f64 = p.iter().sum();
                assert!((sum - 1.0).abs() < 1e-9 && p.iter().all(|&x| x >= 0.0));
            }
        }
        for pl in 0..2 {
            for v in &s.result.root_values[pl] {
                assert!(v.abs() <= 1.0 + 1e-9, "a root value left [-1, 1]: {v}");
            }
        }
    }
}

/// Threads split rows, never a row's arithmetic: the solve is bit-identical at any count.
#[test]
fn rebel_a_solve_does_not_depend_on_the_thread_count() {
    let config = GameConfig::default();
    let ev = net(&config, tiny_lane(&config), 12);
    let params = SearchParams { max_depth: 2, ..small() };
    let state = sample_positions().into_iter().find(|s| s.config == config).unwrap();
    let run = |threads| {
        let (worlds, prior) = rebel::root_worlds(&state, 3, &seeds(3, 9));
        rebel::solve(worlds, &prior, &ev, &params, 4, threads)
    };
    let (a, b) = (run(1), run(3));
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.result.average), bits(&b.result.average));
    assert_eq!(bits(&a.result.sampled), bits(&b.result.sampled));
    for p in 0..2 {
        assert_eq!(bits(&a.result.root_values[p]), bits(&b.result.root_values[p]));
    }
}

/// CFR on a position with one winning move finds it: the solved strategy at the root puts
/// almost all its weight on the attack that ends the game.
#[test]
fn rule_7_rebel_takes_an_immediately_winning_attack() {
    use duel52_engine::testkit::*;
    use duel52_engine::{Action, Rank};
    // `agents.rs::rule_7_search_agents_take_an_immediately_winning_attack`'s position, with
    // P0's lane-2 card moved into hand: there, both attacks win and a solve is rightly
    // indifferent. Here the attack is the only winning move and the three plays are not.
    let mut p = Position::empty();
    p.face_up(0, Player::P0, Rank::FOUR);
    p.face_up(1, Player::P0, Rank::SEVEN);
    let victim = p.face_up(1, Player::P1, Rank::FOUR);
    p.damage(1, Player::P1, victim, 1);
    p.face_up(2, Player::P1, Rank::JACK);
    p.hand(Player::P0, &[Rank::FIVE]);
    p.hand(Player::P1, &[]);
    p.unlock();
    let state = p.build();
    let config = state.config;
    let ev = net(&config, tiny_flat(&config), 13);
    let legal = state.legal_actions();
    let wins = |a: &Action| {
        let mut next = state.clone();
        next.apply_trusted(*a);
        next.outcome == Outcome::Win(Player::P0)
    };
    assert_eq!(legal.iter().filter(|a| wins(a)).count(), 1, "exactly one move should win");
    assert!(legal.len() >= 3, "the test needs non-winning alternatives: {legal:?}");
    for seed in 0..8 {
        let mut agent =
            RebelAgent::with_net(ev.clone(), SearchParams { num_iters: 32, ..small() }, seed, 1);
        let a = agent.choose(&state, &legal);
        assert!(wins(&a), "rebel played {a:?} and passed up the winning attack");
    }
}

// ============================================================ the agent, every ruleset ==

/// Every registered ruleset — the three variants and every file in `configs/rules/`,
/// reserve rulesets included — is played to the end by ReBeL against random, from both
/// seats. A ply-cap draw is a failure, as everywhere.
#[test]
fn rebel_plays_every_registered_ruleset() {
    let mut registry: Vec<(String, GameConfig)> =
        Variant::ALL.into_iter().map(|v| (v.label().to_string(), GameConfig::preset(v))).collect();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../configs/rules");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    files.sort();
    for f in files {
        let name = f.file_stem().unwrap().to_string_lossy().to_string();
        registry.push((name, GameConfig::from_config_file(&f).unwrap()));
    }
    assert!(registry.len() > 10);
    for (i, (name, config)) in registry.iter().enumerate() {
        // A checkpoint for this ruleset's own layout: the reserve ones are wider.
        let path = temp(&format!("ruleset-{i}"));
        Weights::random(40 + i as u64, tiny_flat(config))
            .with_random_belief(1, "particles:2,num_iters:4")
            .save(&path, config)
            .unwrap();
        let spec = AgentSpec::parse(&format!("rebel:{}", path.display())).unwrap();
        for seat in 0..2 {
            let (a, b) = if seat == 0 {
                (spec.clone(), AgentSpec::Random)
            } else {
                (AgentSpec::Random, spec.clone())
            };
            let stats = probe::play_spec_game(*config, 5 + seat, a, b);
            assert!(stats.outcome.is_over(), "{name}: unfinished");
            assert_ne!(stats.outcome, Outcome::Draw(DrawReason::PlyLimit), "{name}: ply cap");
        }
        let _ = std::fs::remove_file(&path);
    }
}

/// The header's `rebel_search` line is what the agent plays with, and an `@…` suffix
/// overrides it key by key.
#[test]
fn rebel_the_checkpoint_carries_its_search_and_the_spec_overrides_it() {
    let config = GameConfig::default();
    let path = temp("search");
    Weights::random(2, tiny_flat(&config))
        .with_random_belief(3, "particles:5,max_depth:2,num_iters:10")
        .save(&path, &config)
        .unwrap();
    let state = GameState::new(config, 1);
    let legal = state.legal_actions();

    let mut plain = RebelAgent::derived(&path, "", 1, 1, 1);
    plain.choose(&state, &legal);
    let p = plain.params();
    assert_eq!((p.particles, p.max_depth, p.num_iters), (5, 2, 10));

    let spec = AgentSpec::parse(&format!("rebel:{}@depth:1,k:2,threads:2", path.display())).unwrap();
    assert_eq!(spec.name(), format!("rebel:{}@depth:1,k:2,threads:2", path.display()));
    let AgentSpec::Rebel { overrides, threads, .. } = &spec else { panic!() };
    assert_eq!(*threads, 2);
    let mut over = RebelAgent::derived(&path, overrides, 1, 1, *threads);
    over.choose(&state, &legal);
    let q = over.params();
    assert_eq!((q.particles, q.max_depth, q.num_iters), (2, 1, 10));

    assert!(AgentSpec::parse(&format!("rebel:{}@bogus:1", path.display())).is_err());
    let _ = std::fs::remove_file(&path);
}
