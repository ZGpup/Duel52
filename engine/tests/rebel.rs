//! ReBeL support (`PLAN.md`, the ReBeL plan): public determinization, splicing two players'
//! halves of a world, and the public / information-set keys a subgame tree is built on.
//!
//! Test naming follows `CLAUDE.md`: a test of a ruling is named for its section, and a test
//! of machinery is named `rebel_…`.

mod common;

use common::*;
use duel52_engine::{GameConfig, GameState, Player, Rng, Variant};

/// FNV-1a over a string, so a golden value does not depend on `std`'s hasher.
fn fnv(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// A digest of `determinize` over the shared position sample, every observer, three seeds.
fn determinize_digest() -> u64 {
    let mut acc: u64 = 0;
    for (i, state) in sample_positions().iter().enumerate() {
        for p in Player::BOTH {
            for s in 0..3u64 {
                let mut rng = Rng::new(1000 * i as u64 + s);
                let world = state.determinize(p, &mut rng);
                acc = acc.rotate_left(7) ^ fnv(&format!("{world:?}"));
            }
        }
    }
    acc
}

#[test]
fn rebel_determinize_is_unchanged_by_the_knower_mask() {
    // Recorded on `main` at 6d37010, before `hidden_pool` took a knower mask instead of an
    // observer. Same positions, same seeds, same RNG consumption => the same worlds.
    let golden: u64 = 0xed17_d06b_eb8b_fbdb;
    let digest = determinize_digest();
    println!("determinize digest = {digest:#018x}");
    assert_eq!(digest, golden, "determinize changed: {digest:#018x}");
}

fn split_positions() -> Vec<GameState> {
    sample_positions()
        .into_iter()
        .filter(|s| s.config.variant.is_split())
        .collect()
}

#[test]
fn rebel_public_key_is_invariant_under_determinize() {
    for (i, state) in sample_positions().iter().enumerate() {
        let key = state.public_key();
        for s in 0..4u64 {
            let mut rng = Rng::new(77 + 31 * i as u64 + s);
            assert_eq!(state.determinize(Player::P0, &mut rng).public_key(), key);
            assert_eq!(state.determinize(Player::P1, &mut rng).public_key(), key);
            assert_eq!(state.determinize_public(&mut rng).public_key(), key);
        }
    }
}

#[test]
fn rebel_info_key_is_a_function_of_the_information_set() {
    let mut opponent_keys_moved = 0;
    for (i, state) in sample_positions().iter().enumerate() {
        for p in Player::BOTH {
            let mut rng = Rng::new(9000 + i as u64);
            let world = state.determinize(p, &mut rng);
            assert_eq!(world.info_key(p), state.info_key(p), "position {i}, {p:?}");
            if world.info_key(p.other()) != state.info_key(p.other()) {
                opponent_keys_moved += 1;
            }
        }
    }
    // The other player's key must actually see their private cards, or the property above
    // is vacuous.
    assert!(opponent_keys_moved > 50, "only {opponent_keys_moved} opponent keys moved");
}

#[test]
fn rule_3_determinize_public_resamples_base_cards_and_hands() {
    // §3: base cards are hidden from everyone; §5: hands are private. A public sample must
    // redeal both, and keep every face-up rank and both discards.
    let mut hands_moved = 0;
    let mut bases_moved = 0;
    for (i, state) in split_positions().iter().enumerate() {
        for s in 0..3u64 {
            let mut rng = Rng::new(500 + 7 * i as u64 + s);
            let world = state.determinize_public(&mut rng);
            assert_eq!(world.discards, state.discards);
            for (lw, ls) in world.lanes.iter().zip(&state.lanes) {
                for (sw, ss) in lw.sides.iter().zip(&ls.sides) {
                    for (cw, cs) in sw.iter().zip(ss) {
                        assert_eq!(cw.id, cs.id);
                        assert_eq!(cw.known_to, cs.known_to);
                        if cs.face_up {
                            assert_eq!(cw.rank, cs.rank);
                        } else if cs.is_base && cw.rank != cs.rank {
                            bases_moved += 1;
                        }
                    }
                }
            }
            for p in Player::BOTH {
                assert_eq!(world.hand(p).len(), state.hand(p).len());
                if world.hand(p) != state.hand(p) {
                    hands_moved += 1;
                }
            }
            assert!(world.deck_is_consistent(Player::P0));
        }
    }
    assert!(hands_moved > 50, "hands moved {hands_moved}");
    assert!(bases_moved > 50, "base cards moved {bases_moved}");
}

#[test]
fn rule_4_public_key_hides_the_rank_played() {
    // §4: a card is played face-down, so which rank went in is private to the player.
    let mut checked = 0;
    for state in split_positions() {
        let legal = state.legal_actions();
        let me = state.to_move;
        for a in &legal {
            for b in &legal {
                if let (
                    duel52_engine::Action::Play { rank: ra, lane: la },
                    duel52_engine::Action::Play { rank: rb, lane: lb },
                ) = (a, b)
                {
                    if la == lb && ra < rb {
                        let mut x = state.clone();
                        x.apply_trusted(*a);
                        let mut y = state.clone();
                        y.apply_trusted(*b);
                        assert_eq!(x.public_key(), y.public_key());
                        assert_eq!(x.info_key(me.other()), y.info_key(me.other()));
                        assert_ne!(x.info_key(me), y.info_key(me));
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 20, "only {checked} pairs checked");
}

#[test]
fn rebel_splice_preserves_each_players_observation() {
    use duel52_engine::encode::{encode_observation, obs_dim};
    let mut checked = 0;
    for (i, state) in split_positions().iter().enumerate() {
        let mut rng = Rng::new(4242 + i as u64);
        let a = state.determinize_public(&mut rng);
        let b = state.determinize_public(&mut rng);
        // Splicing a world with itself changes nothing.
        assert_eq!(a.splice(&a, Player::P1), a);
        let w = a.splice(&b, Player::P1);
        assert_eq!(w.public_key(), state.public_key());
        assert_eq!(w.hand(Player::P0), a.hand(Player::P0));
        assert_eq!(w.hand(Player::P1), b.hand(Player::P1));
        // Each player's view comes from their own half, unless they know a card of the other
        // deck (a 4's peek), whose rank then comes from the other half.
        let cross = |p: Player| {
            w.lanes.iter().any(|l| {
                l.sides[p.other().idx()]
                    .iter()
                    .any(|c| !c.face_up && c.known_to & p.bit() != 0)
            })
        };
        let n = obs_dim(&state.config);
        for (p, src) in [(Player::P0, &a), (Player::P1, &b)] {
            if cross(p) {
                continue;
            }
            let (mut ow, mut os) = (vec![0.0; n], vec![0.0; n]);
            encode_observation(&w, p, &mut ow);
            encode_observation(src, p, &mut os);
            assert_eq!(ow, os, "position {i}, {p:?}");
            assert_eq!(w.info_key(p), src.info_key(p));
            checked += 1;
        }
    }
    assert!(checked > 100, "only {checked} checked");
}

#[test]
fn analysis_from_records_matches_live_extraction() {
    use duel52_engine::analysis::{extract, extract_from_records};
    use duel52_engine::probe::AGENT_STREAM;
    use duel52_engine::AgentSpec;

    let config = GameConfig::preset(Variant::SplitDeck);
    let spec = AgentSpec::parse("greedy").unwrap();
    let (first_seed, games) = (31u64, 6usize);
    let root = std::env::temp_dir().join(format!("duel52-rebel-test-{}", std::process::id()));
    let live_dir = root.join("live");
    let rec_dir = root.join("records");

    extract(config, spec.clone(), first_seed, games, 1, 1, &live_dir).unwrap();

    // The same games, played by hand with agents seeded exactly as `run_games` seeds them.
    let mut recorded = Vec::new();
    for g in 0..games {
        let seed = first_seed + (g / 2) as u64;
        let seats = if g % 2 == 0 { [0, 1] } else { [1, 0] };
        let mut agents = [
            spec.build(seed, AGENT_STREAM[seats[0]]),
            spec.build(seed, AGENT_STREAM[seats[1]]),
        ];
        let mut state = GameState::new(config, seed);
        let mut moves = Vec::new();
        while !state.outcome.is_over() {
            let legal = state.legal_actions();
            let action = agents[state.to_move.idx()].choose(&state, &legal);
            moves.push(legal.iter().position(|&a| a == action).unwrap());
            state.apply_trusted(action);
        }
        recorded.push((seed, moves));
    }
    extract_from_records(config, &recorded, &spec.name(), first_seed, &rec_dir, None).unwrap();

    for file in ["games.csv", "cards.csv"] {
        let live = std::fs::read(live_dir.join(file)).unwrap();
        let rec = std::fs::read(rec_dir.join(file)).unwrap();
        assert!(live == rec, "{file} differs between live and record extraction");
    }
    let _ = std::fs::remove_dir_all(&root);
}
