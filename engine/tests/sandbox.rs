//! The sandbox (`engine/src/sandbox.rs`): a position entered from one seat, for asking a model
//! about a game played somewhere else.
//!
//! Two properties make its advice trustworthy, and both are checked against real games
//! rather than hand-built ones:
//!
//! 1. **It is a function of the information set.** Two worlds that one player cannot tell
//!    apart give the identical sandbox, so nothing hidden can reach the model through the
//!    placeholders.
//! 2. **An answered move is exact.** A move whose questions are answered from the real game
//!    leaves the sandbox seeing exactly what the real game shows that player.

use duel52_engine::sandbox::{Face, Op, Question, Sandbox, Step};
use duel52_engine::testkit::end_turn;
use duel52_engine::{encode_observation, obs_dim, GameConfig, GameState, Player, Rank, Rng, Variant};

/// The shared deck the online game uses, and the split deck the project defaults to. Wide
/// enough to encode any reachable side, so no position trips the encoder's assertion.
fn configs() -> Vec<GameConfig> {
    [Variant::Base, Variant::SplitDeck]
        .into_iter()
        .map(|v| {
            let mut c = GameConfig::preset(v);
            c.encoding_slots = c.max_slots_per_side;
            c
        })
        .collect()
}

fn observe(state: &GameState, me: Player) -> Vec<f32> {
    let mut out = vec![0.0; obs_dim(&state.config)];
    encode_observation(state, me, &mut out);
    out
}

/// Answer every question a step asks from the real game, until it asks nothing new.
fn answer(sandbox: &Sandbox, real: &GameState, step: Step) -> (Vec<(duel52_engine::CardId, Rank)>, Vec<Rank>) {
    let me = sandbox.me();
    let (mut reveals, mut draws) = (Vec::new(), Vec::new());
    for _ in 0..64 {
        let open = sandbox.questions(step, &reveals, &draws).expect("the step is legal");
        if open.is_empty() {
            return (reveals, draws);
        }
        for q in open {
            match q {
                Question::Card(id) => reveals.push((id, real.card(id).expect("in play").rank)),
                Question::Draw { position } => {
                    draws.push(real.pile(me).ranks().nth(position).expect("in the pile"))
                }
            }
        }
    }
    panic!("a step kept asking questions");
}

#[test]
fn sandbox_is_a_function_of_the_information_set() {
    for config in configs() {
        for seed in 1..=12u64 {
            let mut real = GameState::new(config, seed);
            let mut rng = Rng::derive(seed, 0x5A4D_B0C5);
            let mut nodes = 0;
            while !real.outcome.is_over() && nodes < 400 {
                for me in Player::BOTH {
                    let world = real.determinize(me, &mut rng);
                    let a = Sandbox::from_state(real.clone(), me);
                    let b = Sandbox::from_state(world, me);
                    assert_eq!(
                        a.state(),
                        b.state(),
                        "{} seed {seed} node {nodes}: two worlds {me} cannot tell apart gave \
                         different sandboxes",
                        config.variant
                    );
                    assert!(a.problems().is_empty(), "a real game has no problems: {:?}", a.problems());
                }
                let legal = real.legal_actions();
                real.apply(*rng.choose(&legal).unwrap()).unwrap();
                nodes += 1;
            }
        }
    }
}

#[test]
fn sandbox_answered_moves_match_the_real_game() {
    let mut steps = 0;
    let mut asked = 0;
    for config in configs() {
        for seed in 1..=16u64 {
            let mut real = GameState::new(config, seed);
            let mut rng = Rng::derive(seed, 0x5A4D_B0C6);
            while !real.outcome.is_over() {
                let me = real.acting_player();
                let mut sandbox = Sandbox::from_state(real.clone(), me);
                let legal = real.legal_actions();
                assert_eq!(sandbox.state().legal_actions(), legal, "same information set, same moves");
                let index = rng.index(legal.len());
                let step = Step::Apply(index);
                let (reveals, draws) = answer(&sandbox, &real, step);
                asked += reveals.len() + draws.len();
                sandbox
                    .apply(Op::Step { step, reveals, draws })
                    .expect("an answered step commits");
                real.apply(legal[index]).unwrap();
                assert_eq!(
                    observe(sandbox.state(), me),
                    observe(&real, me),
                    "{} seed {seed}: after {} the sandbox sees something the real game does not",
                    config.variant,
                    legal[index]
                );
                steps += 1;
            }
        }
    }
    // The property is only worth something if moves actually revealed things.
    assert!(asked > 100, "only {asked} questions in {steps} steps: the test exercised nothing");
}

/// Ending the opponent's turn is the other engine step, and the one that draws your card.
#[test]
fn sandbox_ending_their_turn_draws_your_card_exactly() {
    let mut checked = 0;
    for config in configs() {
        for seed in 1..=10u64 {
            let mut real = GameState::new(config, seed);
            let mut rng = Rng::derive(seed, 0x5A4D_B0C7);
            while !real.outcome.is_over() {
                if real.pending.is_empty() && real.ply > 0 {
                    let me = real.acting_player().other();
                    let sandbox = Sandbox::from_state(real.clone(), me);
                    let (reveals, draws) = answer(&sandbox, &real, Step::EndTurn);
                    let mut sandbox = sandbox;
                    sandbox
                        .apply(Op::Step { step: Step::EndTurn, reveals, draws })
                        .unwrap();
                    let mut ended = real.clone();
                    end_turn(&mut ended);
                    assert_eq!(observe(sandbox.state(), me), observe(&ended, me));
                    checked += 1;
                }
                let legal = real.legal_actions();
                real.apply(*rng.choose(&legal).unwrap()).unwrap();
            }
        }
    }
    assert!(checked > 100);
}

#[test]
fn sandbox_saves_undoes_and_refuses_impossible_positions() {
    let config = GameConfig::preset(Variant::Base);
    let mut s = Sandbox::new(config, Player::P0).unwrap();
    assert_eq!(s.state().hands[0].len(), 0, "your hand starts empty for you to enter");
    for r in ["A", "5", "5", "J", "K", "2"] {
        s.apply(Op::Hand { rank: Rank::parse(r).unwrap(), add: true }).unwrap();
    }
    assert!(s.problems().is_empty(), "{:?}", s.problems());
    s.apply(Op::Place { lane: 1, owner: Player::P1, face: Face::Down, rank: None }).unwrap();
    s.apply(Op::OpponentHand { delta: -1 }).unwrap();
    let theirs = s.state().lanes[1].side(Player::P1).last().unwrap().id;
    s.apply(Op::Damage { card: theirs, delta: 1 }).unwrap();
    s.apply(Op::SetRank { card: theirs, rank: Rank::NINE }).unwrap();
    s.apply(Op::Discard { owner: Player::P1, rank: Rank::THREE, add: true }).unwrap();
    s.apply(Op::Step { step: Step::Apply(0), reveals: vec![], draws: vec![] }).unwrap();

    let back = Sandbox::from_text(&s.to_text(), None).unwrap();
    assert_eq!(back.state(), s.state(), "a saved sandbox replays to the same position");

    let before = s.state().clone();
    s.apply(Op::Spent { card: theirs }).unwrap();
    assert!(s.undo());
    assert_eq!(s.state(), &before);

    // Cards they discarded unseen leave the pile and join what you cannot place, and a
    // search can still sample worlds around them: `determinize` asserts its deck arithmetic
    // balances in a debug build.
    let pile = s.state().piles[0].len();
    s.apply(Op::UnseenDiscard { delta: 2 }).unwrap();
    assert_eq!(s.state().piles[0].len(), pile - 2);
    assert_eq!(s.unseen_discards(), 2);
    assert!(s.problems().is_empty(), "{:?}", s.problems());
    let _ = s.state().determinize(Player::P0, &mut Rng::new(3));
    let back = Sandbox::from_text(&s.to_text(), None).unwrap();
    assert_eq!(back.state(), s.state());
    assert!(s.apply(Op::UnseenDiscard { delta: -3 }).is_err(), "the deal's removal is not a discard");

    let too_many = Op::Hand { rank: Rank::FIVE, add: true };
    s.apply(too_many.clone()).unwrap();
    s.apply(too_many.clone()).unwrap();
    s.apply(too_many).unwrap();
    assert!(s.ready().is_err(), "five 5s from a four-copy deck must be refused");
    assert!(s.problems()[0].contains("5s"), "{:?}", s.problems());
}
