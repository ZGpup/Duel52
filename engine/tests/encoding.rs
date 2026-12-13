//! Phase 3: the observation encoder, the action encoding, and the reference network.
//!
//! Naming follows `CLAUDE.md` — a test that pins a ruling in `game_rules.md` is named for
//! its section, and a test about *machinery* carries a phase prefix instead, so a failure
//! reads as "the encoder broke" rather than "the rules broke".
//!
//! # The test that matters
//!
//! [`phase3_observation_is_a_function_of_the_information_set`] is the Phase 3 analogue of
//! Phase 2's `phase2_no_agent_reads_hidden_information`, and it is load-bearing for the same
//! reason. The encoder is handed engine-side ground truth, because it has to be — the state
//! *is* the ground truth — so nothing structural stops it reading the opponent's hand into
//! a float. A determinized world is in the same information set by construction, so an
//! honest encoder must produce **bit-identical** output from either. That is an exact
//! assertion, not a statistical one, and every leak this encoder could have shows up in it.

mod common;

use common::{sample_positions, sub_decision_positions};
use duel52_engine::encode::{
    action_blocks, action_dim, action_layout_hash, decode_action, encode_action,
    encode_observation, global_action_len, global_obs_len, lane_action_len, lane_obs_len,
    lane_permutations, lane_structure, legal_mask, obs_dim, obs_layout_hash, slot_features,
};
use duel52_engine::nn::{Arch, ArchKind, Evaluator, MlpEvaluator, Weights};
use duel52_engine::testkit::{permute_action, permute_lanes, Position};
use duel52_engine::{
    Action, AgentSpec, GameConfig, GameState, Player, Rank, Rng, Variant,
};

/// Encode one position, returning the buffer.
fn encode(state: &GameState, observer: Player) -> Vec<f32> {
    let mut out = vec![0.0f32; obs_dim(&state.config)];
    encode_observation(state, observer, &mut out);
    out
}

/// Index of the first float of a board slot, and the slot block's width.
fn slot_span(state: &GameState, lane: usize, side: usize, slot: usize) -> (usize, usize) {
    let f = slot_features(&state.config);
    let s = state.config.encoding_slots;
    (((lane * 2 + side) * s + slot) * f, f)
}

// ============================================================== information hiding ==

/// **The load-bearing test.** `DESIGN.md` §5–6: the observation must be a function of the
/// observer's information set and nothing else.
///
/// [`GameState::determinize`] resamples exactly the fields the observer is not entitled to
/// know — the opponent's hand, unread face-down ranks including the observer's *own* base
/// cards (`game_rules.md` §3), unknown draw-pile positions, and the removed-unseen pool. So
/// if the encoded tensor moves at all, some hidden field reached a float.
///
/// Exact f32 equality is deliberate. A tolerance would hide precisely the small leaks that
/// are hardest to find by reading the code — a belief count computed from ground truth, a
/// normaliser that happens to divide by a hidden quantity.
#[test]
fn phase3_observation_is_a_function_of_the_information_set() {
    let mut rng = Rng::new(0x0B5E_04E5_0000_0001);
    let mut checked = 0;
    for state in sample_positions() {
        for observer in Player::BOTH {
            let real = encode(&state, observer);
            for _ in 0..3 {
                let world = state.determinize(observer, &mut rng);
                let sampled = encode(&world, observer);
                if real != sampled {
                    let at = real
                        .iter()
                        .zip(&sampled)
                        .position(|(a, b)| a != b)
                        .expect("the vectors differ, so some index differs");
                    panic!(
                        "the observation for {observer} moved at float {at} \
                         ({} → {}) when only hidden information was resampled — \
                         the encoder is leaking. {}",
                        real[at],
                        sampled[at],
                        state.header()
                    );
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 200, "only {checked} observations were actually checked");
}

/// The targeted version of the test above. It is implied by that one, but it names the bug
/// directly: a rank the observer may not read must contribute *nothing* — not a smoothed
/// prior, not a reserved index — and `rank_unknown` must be the only thing set.
///
/// `game_rules.md` §3 and §4 decide who knows what: a card played face-down from hand is
/// known to its owner, a **base card is known to nobody including its owner**, a face-up
/// card is known to both, and a 4's Foresight sets one private bit.
#[test]
fn phase3_observation_never_reveals_hidden_ranks() {
    let mut hidden_seen = 0;
    for state in sample_positions() {
        for observer in Player::BOTH {
            let obs = encode(&state, observer);
            let r = state.config.rank_count();
            for lane in 0..state.config.lanes {
                for (side, owner) in [observer, observer.other()].into_iter().enumerate() {
                    for (slot, card) in state.lanes[lane].side(owner).iter().enumerate() {
                        let (base, _) = slot_span(&state, lane, side, slot);
                        // Layout: [occupied][rank one-hot × r][rank_unknown] …
                        let one_hot = &obs[base + 1..base + 1 + r];
                        let unknown = obs[base + 1 + r];
                        if card.rank_known_to(observer) {
                            assert_eq!(unknown, 0.0);
                            assert_eq!(one_hot.iter().sum::<f32>(), 1.0);
                            assert_eq!(one_hot[card.rank.index()], 1.0);
                        } else {
                            hidden_seen += 1;
                            assert_eq!(unknown, 1.0);
                            assert!(
                                one_hot.iter().all(|&v| v == 0.0),
                                "lane {lane} slot {slot} is hidden from {observer} but its \
                                 rank one-hot is not empty"
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(
        hidden_seen > 100,
        "only {hidden_seen} hidden cards appeared, so the check proved little"
    );
}

/// A base card is hidden from **its owner too** (`game_rules.md` §3) — the first of
/// `CLAUDE.md`'s five easy-to-get-wrong facts, and the one an encoder is most likely to
/// break by reaching for `card.rank` on "my own" side.
#[test]
fn rule_3_the_encoder_hides_a_base_card_from_its_owner() {
    let state = GameState::new(GameConfig::default(), 7);
    let r = state.config.rank_count();
    for observer in Player::BOTH {
        let obs = encode(&state, observer);
        for lane in 0..state.config.lanes {
            for (side, owner) in [observer, observer.other()].into_iter().enumerate() {
                for (slot, card) in state.lanes[lane].side(owner).iter().enumerate() {
                    assert!(card.is_base, "a fresh deal holds nothing but base cards");
                    let (base, _) = slot_span(&state, lane, side, slot);
                    assert_eq!(obs[base + 1 + r], 1.0, "base card is readable by {observer}");
                    assert!(obs[base + 1..base + 1 + r].iter().all(|&v| v == 0.0));
                }
            }
        }
    }
}

// ================================================================ shape and determinism ==

/// Same state, same bytes. The encoder must have no hidden state, no iteration-order
/// dependence, and no dependence on how the position was reached.
#[test]
fn phase3_encoder_is_deterministic() {
    for state in sample_positions().into_iter().take(80) {
        for observer in Player::BOTH {
            let a = encode(&state, observer);
            let b = encode(&state, observer);
            assert_eq!(a, b);
            // A clone is a different allocation reached by a different path.
            let c = encode(&state.clone(), observer);
            assert_eq!(a, c);
        }
    }
}

/// The board's side axis is `[observer, opponent]`, so the two players' views of one
/// position are the same tensor with the sides swapped. Getting this backwards would train
/// a network that plays one seat well and the other badly.
#[test]
fn phase3_the_board_block_is_written_from_the_observers_side() {
    for state in sample_positions().into_iter().take(60) {
        let p0 = encode(&state, Player::P0);
        let p1 = encode(&state, Player::P1);
        let r = state.config.rank_count();
        for lane in 0..state.config.lanes {
            for slot in 0..state.lanes[lane].side(Player::P0).len() {
                // P0's own side is axis 0 in P0's view and axis 1 in P1's view.
                let (a, f) = slot_span(&state, lane, 0, slot);
                let (b, _) = slot_span(&state, lane, 1, slot);
                // Three of the features are observer-dependent by design and must be
                // excluded: the rank one-hot and `rank_unknown` (who may read the card —
                // `game_rules.md` §3, §4) and `is_mine` (which seat it belongs to). What
                // remains — `face_up` through `paired` — is public (§5), so it has to be
                // byte-identical in both views.
                let public = 1 + r + 1;
                assert_eq!(
                    p0[a + public..a + f - 1],
                    p1[b + public..b + f - 1],
                    "public features of lane {lane} slot {slot} differ between the two views"
                );
            }
        }
    }
}

/// The encoder asserts rather than truncating, and the message has to name the config key,
/// because the person who hits this is running a training job and needs to know which knob
/// to turn (`FINDINGS.md` F2.7).
#[test]
fn phase3_encoding_slot_bound_asserts() {
    let config = GameConfig {
        encoding_slots: 4,
        ..GameConfig::default()
    };
    let mut position = Position::new(config);
    for _ in 0..5 {
        position.face_up(0, Player::P0, Rank::SEVEN);
    }
    let state = position.build();

    let mut out = vec![0.0f32; obs_dim(&config)];
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        encode_observation(&state, Player::P0, &mut out)
    }))
    .expect_err("five cards must not fit in four encoding slots");
    let message = panic
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()).unwrap());
    assert!(
        message.contains("encoding_slots"),
        "the panic must name the config key to raise, got: {message}"
    );
}

// ===================================================================== action encoding ==

/// `legal.rs` enumerates pairs with `slot_a < slot_b`, so the canonicalisation in
/// [`encode_action`] never has to reorder an action the engine produced.
///
/// Worth pinning separately: if enumeration ever emitted both orders, two distinct actions
/// would land on one logit and the round-trip test below would fail with a confusing
/// message about decode rather than a clear one about enumeration.
#[test]
fn phase3_legal_pairs_are_already_canonical() {
    let mut seen = 0;
    for state in sample_positions() {
        for action in state.legal_actions() {
            if let Action::DeclarePair { slot_a, slot_b, .. } = action {
                assert!(slot_a < slot_b, "legal.rs emitted a pair as ({slot_a}, {slot_b})");
                seen += 1;
            }
        }
    }
    assert!(seen > 0, "no position in the sample offered a pair");
}

/// Every legal action encodes to a distinct index and decodes back to itself.
///
/// Injectivity is the property that matters. `DESIGN.md` §4's original rank-keyed encoding
/// failed it — two same-rank face-down cards with different damage share a `FLIP(rank,
/// lane)` — and in an AlphaZero loop a collision is not merely lossy: the policy target is a
/// visit distribution over engine actions, so two actions on one logit force an invented
/// rule for folding their visits and another for which one to play.
#[test]
fn phase3_action_encoding_round_trips() {
    /// The variant's name, so a coverage failure says *which* one went missing rather than
    /// leaving the reader to diff two counts.
    fn variant_name(action: &Action) -> &'static str {
        match action {
            Action::Play { .. } => "Play",
            Action::Flip { .. } => "Flip",
            Action::Attack { .. } => "Attack",
            Action::DeclarePair { .. } => "DeclarePair",
            Action::Peek { .. } => "Peek",
            Action::ResolveNext { .. } => "ResolveNext",
            Action::MoveHere { .. } => "MoveHere",
            Action::GiveBack { .. } => "GiveBack",
            Action::SplitTarget { .. } => "SplitTarget",
            // The reserve's actions (`MODULAR_RULES.md` §7). Unreachable here because this
            // test plays the canonical ruleset, whose powers never open either phase; the
            // extended layout has its own round-trip test in `engine/tests/reserve.rs`.
            Action::ChooseLane { .. } => "ChooseLane",
            Action::ChooseOption { .. } => "ChooseOption",
        }
    }
    const ALL_VARIANTS: [&str; 9] = [
        "Play",
        "Flip",
        "Attack",
        "DeclarePair",
        "Peek",
        "ResolveNext",
        "MoveHere",
        "GiveBack",
        "SplitTarget",
    ];

    let mut kinds = std::collections::HashSet::new();
    let mut total = 0;
    // `sub_decision_positions` is added to the depth-sampled ones so the coverage assertion
    // below means something: it guarantees each sub-decision phase is reached, rather than
    // hoping a fixed sampling depth happens to land inside one.
    let positions = sample_positions().into_iter().chain(sub_decision_positions());
    for state in positions {
        let mut seen = std::collections::HashMap::new();
        for action in state.legal_actions() {
            let index = encode_action(&action, &state);
            assert!(
                index < action_dim(&state.config),
                "{action} encoded to {index}, outside the policy head"
            );
            if let Some(other) = seen.insert(index, action) {
                panic!("`{action}` and `{other}` both encode to index {index}");
            }
            let back = decode_action(index, &state)
                .unwrap_or_else(|| panic!("index {index} for `{action}` decoded to nothing"));
            assert_eq!(back, action, "round trip changed the action at index {index}");
            kinds.insert(variant_name(&action));
            total += 1;
        }
    }
    assert!(total > 3_000, "only {total} actions were checked");
    let missing: Vec<&str> = ALL_VARIANTS
        .iter()
        .copied()
        .filter(|name| !kinds.contains(name))
        .collect();
    assert!(
        missing.is_empty(),
        "the sample never produced {missing:?}, so the round trip is untested for those \
         variants"
    );
}

/// The mask agrees with the engine in both directions: one true entry per legal action, and
/// every true entry decoding to an action the engine accepts.
///
/// `CLAUDE.md`: the engine is the sole authority on legality. The mask is built from
/// [`GameState::legal_actions`] for exactly that reason — a second copy of the rules living
/// in the mask would present as a policy that occasionally proposes an illegal move, at
/// which point the natural suspect is the network rather than the mask.
#[test]
fn phase3_mask_matches_legal_actions() {
    for state in sample_positions() {
        let legal = state.legal_actions();
        let mut mask = vec![false; action_dim(&state.config)];
        legal_mask(&state, &mut mask);

        assert_eq!(
            mask.iter().filter(|&&m| m).count(),
            legal.len(),
            "the mask has a different number of entries than there are legal actions at {}",
            state.header()
        );
        for (index, _) in mask.iter().enumerate().filter(|(_, &m)| m) {
            let action = decode_action(index, &state)
                .unwrap_or_else(|| panic!("masked index {index} decodes to nothing"));
            assert!(
                state.is_legal(action),
                "the mask allows `{action}`, which the engine rejects"
            );
        }
    }
}

/// A terminal position offers no actions, so the mask must be empty rather than defaulting
/// to "everything" — a policy sampled from an all-true mask in a finished game would look
/// like a rules bug at the far end of a training run.
#[test]
fn phase3_a_finished_game_masks_nothing() {
    let mut state = GameState::new(GameConfig::default(), 3);
    let mut rng = Rng::new(3);
    while !state.outcome.is_over() {
        let legal = state.legal_actions();
        state.apply_trusted(*rng.choose(&legal).unwrap());
    }
    let mut mask = vec![false; action_dim(&state.config)];
    legal_mask(&state, &mut mask);
    assert!(mask.iter().all(|&m| !m));
}

/// The block table in `encode.rs` is the thing `action_layout_hash` commits to, so it has to
/// describe the head that actually exists.
#[test]
fn phase3_action_blocks_tile_the_policy_head() {
    for variant in Variant::ALL {
        let config = GameConfig::preset(variant);
        let blocks = action_blocks(&config);
        let mut at = 0;
        for b in &blocks {
            assert_eq!(b.offset, at, "block {} does not start where the last one ended", b.name);
            at += b.len;
        }
        assert_eq!(at, action_dim(&config));
    }
}

// =================================================================== lane permutations ==

/// **The guard on `PLAN.md` §4.2a.** The six lane relabellings are an exact symmetry of the
/// game, and `encode::lane_permutations` publishes them as index maps so the trainer can
/// show the network all six views of every sample. ⚠️ A wrong map is *silent*: the network
/// would train on observations paired with somebody else's targets and come out merely bad,
/// with the training run as the natural suspect — the same failure mode `CLAUDE.md`
/// describes for a second encoder in Python.
///
/// So this checks the tables against [`encode_observation`] and [`encode_action`]
/// themselves. It relabels the *state's* lanes with `testkit::permute_lanes` and asserts
/// the encoder's own output moves exactly where the table says, for every `σ`, at positions
/// from all three variants and every sub-decision phase.
#[test]
fn phase4_lane_permutation_commutes_with_the_encoder() {
    let mut checked = 0;
    let mut actions_checked = 0;
    for state in sample_positions().into_iter().chain(sub_decision_positions()) {
        let config = state.config;
        for sigma in lane_permutations(&config) {
            let moved = permute_lanes(&state, &sigma.lanes);

            for observer in Player::BOTH {
                let before = encode(&state, observer);
                let after = encode(&moved, observer);
                for (i, value) in before.iter().enumerate() {
                    let to = sigma.obs[i] as usize;
                    assert_eq!(
                        after[to], *value,
                        "σ={:?}: observation float {i} should land at {to} for {observer}, \
                         but {} is there and {value} was expected. {}",
                        sigma.lanes,
                        after[to],
                        state.header()
                    );
                }
                checked += 1;
            }

            // The relabelled position offers the relabelled actions — the claim that makes
            // the policy target permutable in the first place — and each one lands on the
            // logit the table names.
            let mut expected: Vec<Action> = state
                .legal_actions()
                .iter()
                .map(|a| permute_action(a, &sigma.lanes))
                .collect();
            let mut actual = moved.legal_actions().to_vec();
            let key = |a: &Action| format!("{a:?}");
            expected.sort_by_key(key);
            actual.sort_by_key(key);
            assert_eq!(
                expected,
                actual,
                "σ={:?} changed which actions are legal. {}",
                sigma.lanes,
                state.header()
            );

            for action in state.legal_actions().iter() {
                let from = encode_action(action, &state);
                let to = encode_action(&permute_action(action, &sigma.lanes), &moved);
                assert_eq!(
                    sigma.action[from] as usize, to,
                    "σ={:?}: {action:?} moves from logit {from} to {to}, but the table says {}. {}",
                    sigma.lanes,
                    sigma.action[from],
                    state.header()
                );
                actions_checked += 1;
            }
        }
    }
    assert!(checked > 1000, "only {checked} observations were actually checked");
    assert!(actions_checked > 1000, "only {actions_checked} actions were actually checked");
}

/// The identity is the only permutation that leaves the tables alone. Stated as its own
/// test because a table built from the wrong axis — slots instead of lanes, say — could
/// still be a bijection that composes correctly, and would show up here as an observation
/// the relabelling never touched.
#[test]
fn phase4_a_lane_relabelling_actually_moves_the_observation() {
    let config = GameConfig::default();
    let state = sample_positions()
        .into_iter()
        .find(|s| {
            // A position whose lanes are not all identical, or there is nothing to move.
            let occupied: Vec<usize> = (0..s.config.lanes)
                .map(|l| s.lanes[l].side(Player::P0).len() + s.lanes[l].side(Player::P1).len())
                .collect();
            occupied.iter().any(|n| *n != occupied[0])
        })
        .expect("some sampled position has uneven lanes");
    let before = encode(&state, Player::P0);
    let perms = lane_permutations(&config);
    let moved: Vec<bool> = perms
        .iter()
        .map(|p| encode(&permute_lanes(&state, &p.lanes), Player::P0) != before)
        .collect();
    assert_eq!(moved[0], false, "the identity must not move the observation");
    assert!(
        moved[1..].iter().filter(|m| **m).count() >= 3,
        "a lane relabelling barely changed the tensor: {moved:?}"
    );
}

// ====================================================================== lane structure ==

/// **The guard on `PLAN.md` §4.2b.** `encode::lane_structure` says which lane owns each
/// observation float and each policy logit, and the lane-equivariant network shares one
/// weight matrix across the three lanes on the strength of it. A wrong table is silent in
/// exactly the way `phase4_lane_permutation_commutes_with_the_encoder` describes: lane 2's
/// board reaches lane 1's weights and the agent is merely bad.
///
/// The check is against `lane_permutations`, which is *already* checked against the encoder
/// itself — so this closes the triangle without transcribing the layout a third time. The
/// property: relabelling by σ must carry lane `l`'s k-th index to lane `σ(l)`'s k-th index,
/// for every k. That is stronger than "the sets correspond", because it pins the per-lane
/// *order* the shared matrix depends on.
#[test]
fn phase4_lane_structure_agrees_with_the_permutations() {
    for config in [
        GameConfig::default(),
        GameConfig::preset(Variant::Base),
        GameConfig { encoding_slots: 21, ..GameConfig::default() },
    ] {
        let s = lane_structure(&config);

        assert_eq!(s.lane_obs.len(), config.lanes);
        assert_eq!(s.lane_action.len(), config.lanes);
        for lane in 0..config.lanes {
            assert_eq!(s.lane_obs[lane].len(), lane_obs_len(&config), "lane {lane} obs width");
            assert_eq!(
                s.lane_action[lane].len(),
                lane_action_len(&config),
                "lane {lane} action width"
            );
        }
        assert_eq!(s.global_obs.len(), global_obs_len(&config));
        assert_eq!(s.global_action.len(), global_action_len(&config));

        for sigma in lane_permutations(&config) {
            for lane in 0..config.lanes {
                let to = sigma.lanes[lane];
                for (k, &i) in s.lane_obs[lane].iter().enumerate() {
                    assert_eq!(
                        sigma.obs[i as usize], s.lane_obs[to][k],
                        "obs feature {k} of lane {lane} must relabel to lane {to}'s under {:?}",
                        sigma.lanes
                    );
                }
                for (k, &i) in s.lane_action[lane].iter().enumerate() {
                    assert_eq!(
                        sigma.action[i as usize], s.lane_action[to][k],
                        "logit {k} of lane {lane} must relabel to lane {to}'s under {:?}",
                        sigma.lanes
                    );
                }
            }
            // Anything owned by no lane is a fixed point of every relabelling.
            for &i in &s.global_obs {
                assert_eq!(sigma.obs[i as usize], i, "global observation float {i} moved");
            }
            for &i in &s.global_action {
                assert_eq!(sigma.action[i as usize], i, "global logit {i} moved");
            }
        }
    }
}

/// The widths the network is built from are the widths the tables actually have. Cheap, and
/// it is what turns a `config` mismatch into a build-time failure rather than a gather that
/// reads past the end of a row.
#[test]
fn phase4_lane_structure_widths_account_for_every_float() {
    for config in [
        GameConfig::default(),
        GameConfig::preset(Variant::Base),
        GameConfig { encoding_slots: 21, ..GameConfig::default() },
    ] {
        assert_eq!(
            config.lanes * lane_obs_len(&config) + global_obs_len(&config),
            obs_dim(&config),
            "lane and global observation widths must sum to obs_dim"
        );
        assert_eq!(
            config.lanes * lane_action_len(&config) + global_action_len(&config),
            action_dim(&config),
            "lane and global action widths must sum to action_dim"
        );
    }
}

// =========================================================== the lane-equivariant network ==

/// **The point of `PLAN.md` §4.2b, asserted directly.** `FINDINGS.md` F4.3 measured a lane
/// preference in the flat network and F4.5 shrank it with augmentation without removing it —
/// policy TV 0.152 → 0.039, argmax agreement stuck at 114/128. This asserts the property
/// augmentation could only approach: relabel the lanes of a position and the *same weights*
/// must produce exactly the relabelled policy and exactly the same value.
///
/// It holds for **random** weights, and that is the whole point. A trained flat network could
/// pass a loose version of this by having learned the symmetry; this passes before a single
/// gradient step, because no parameter is indexed by a lane.
///
/// The tolerance is for f32 reassociation only — permuting the lanes permutes the order the
/// mean over lanes is summed in. A transcription bug (a lane's slice read through the wrong
/// weights, a mean taken over the wrong axis) produces `O(1)` differences.
#[test]
fn phase4_the_lane_network_is_exactly_equivariant() {
    let mut checked = 0;
    for state in sample_positions().into_iter().chain(sub_decision_positions()) {
        // Each sampled position carries its own config — including `base`, whose deck and
        // rank count differ — so the network is built for the position rather than the
        // position forced into one config.
        let config = state.config;
        let arch = Arch::lane_for(&config, 32, 2, 24);
        let evaluator = MlpEvaluator::new(Weights::random(4242, arch), &config);
        for sigma in lane_permutations(&config) {
            let moved = permute_lanes(&state, &sigma.lanes);
            for observer in Player::BOTH {
                let (before_logits, before_value) = eval_one(&evaluator, &state, observer, &config);
                let (after_logits, after_value) = eval_one(&evaluator, &moved, observer, &config);

                assert!(
                    (after_value - before_value).abs() < 1e-4,
                    "value moved under lane relabelling {:?}: {before_value} -> {after_value}",
                    sigma.lanes
                );
                for (a, logit) in before_logits.iter().enumerate() {
                    let to = sigma.action[a] as usize;
                    assert!(
                        (after_logits[to] - logit).abs() < 1e-3,
                        "logit {a} -> {to} moved under {:?}: {logit} -> {}",
                        sigma.lanes,
                        after_logits[to]
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "no position was checked");
}

/// Evaluating a position in a batch gives **the same bits** as evaluating it alone.
///
/// This is the property batched self-play (`PLAN.md` §4.2d) rests on, and it is why that
/// design is worth its extra complexity: batching changes *when* the network is consulted,
/// never *what* it answers, so a game played with `--eval-batch 64` is the same game played
/// with `--eval-batch 1` and every Elo number already measured survives the change.
///
/// Asserted on the **bits** rather than a tolerance, deliberately. A tolerance would pass a
/// batched kernel that reassociated the reduction — which is exactly the change `mlp.rs`'s
/// determinism contract forbids, and exactly the change a well-meaning optimisation would
/// make. `to_bits` is the only assertion that can tell the two apart.
///
/// The batch sizes include 1 and a size that does not divide the row count, because the last
/// batch of a self-play round is short whenever a game has just ended, and a kernel that is
/// only correct at its full width would pass every other check.
#[test]
fn phase4_batched_evaluation_is_bit_identical() {
    // A batch is one architecture, and `sample_positions` spans several configurations, so
    // group by layout before batching anything.
    let mut groups: Vec<(GameConfig, Vec<(GameState, Player)>)> = Vec::new();
    for state in sample_positions().into_iter().chain(sub_decision_positions()) {
        let key = (
            obs_layout_hash(&state.config),
            action_layout_hash(&state.config),
        );
        let at = groups.iter().position(|(c, _)| {
            (obs_layout_hash(c), action_layout_hash(c)) == key
        });
        let config = state.config;
        let rows = match at {
            Some(i) => &mut groups[i].1,
            None => {
                groups.push((config, Vec::new()));
                &mut groups.last_mut().expect("just pushed").1
            }
        };
        for observer in Player::BOTH {
            rows.push((state.clone(), observer));
        }
    }

    let mut checked = 0;
    for (config, rows) in &groups {
        let arch = Arch::lane_for(config, 32, 2, 24);
        let evaluator = MlpEvaluator::new(Weights::random(9091, arch), config);
        let (od, ad) = (obs_dim(config), action_dim(config));
        let n = rows.len();

        let mut obs = vec![0.0f32; n * od];
        let mut masks = vec![false; n * ad];
        for (row, (state, observer)) in rows.iter().enumerate() {
            encode_observation(state, *observer, &mut obs[row * od..(row + 1) * od]);
            legal_mask(state, &mut masks[row * ad..(row + 1) * ad]);
        }

        // The reference: one row at a time, through the call the unbatched search makes.
        let mut want_logits = vec![0.0f32; n * ad];
        let mut want_values = vec![0.0f32; n];
        let mut scratch = evaluator.scratch();
        for row in 0..n {
            want_values[row] = evaluator.eval_masked_with(
                &obs[row * od..(row + 1) * od],
                &masks[row * ad..(row + 1) * ad],
                &mut want_logits[row * ad..(row + 1) * ad],
                &mut scratch,
            );
        }

        for bs in [1usize, 3, 7, 16, n] {
            if bs == 0 || bs > n {
                continue;
            }
            let mut got_logits = vec![0.0f32; n * ad];
            let mut got_values = vec![0.0f32; n];
            let mut batch = evaluator.batch_scratch(bs);
            for lo in (0..n).step_by(bs) {
                let hi = (lo + bs).min(n);
                evaluator.eval_masked_batch(
                    &obs[lo * od..hi * od],
                    hi - lo,
                    &masks[lo * ad..hi * ad],
                    &mut got_logits[lo * ad..hi * ad],
                    &mut got_values[lo..hi],
                    &mut batch,
                );
            }
            for row in 0..n {
                assert_eq!(
                    got_values[row].to_bits(),
                    want_values[row].to_bits(),
                    "value of row {row} moved at batch {bs}: {} vs {}",
                    got_values[row],
                    want_values[row]
                );
                for a in 0..ad {
                    if !masks[row * ad + a] {
                        continue;
                    }
                    assert_eq!(
                        got_logits[row * ad + a].to_bits(),
                        want_logits[row * ad + a].to_bits(),
                        "logit {a} of row {row} moved at batch {bs}: {} vs {}",
                        got_logits[row * ad + a],
                        want_logits[row * ad + a]
                    );
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 0, "no batch was checked");
}

/// The masked path and the dense path are the same function.
///
/// `net_mcts` only ever calls the masked one — a Duel 52 position offers ~21 of 2194 encoded
/// actions — so if the two disagreed, every measurement in the project would be of a network
/// nobody trained. The flat architecture has this property by construction; this checks the
/// lane one, whose masked path indexes a *shared* per-lane matrix and so has real arithmetic
/// to get wrong.
#[test]
fn phase4_the_lane_networks_masked_and_dense_logits_agree() {
    let config = GameConfig { encoding_slots: 21, ..GameConfig::default() };
    let arch = Arch::lane_for(&config, 32, 2, 24);
    let evaluator = MlpEvaluator::new(Weights::random(7, arch), &config);
    let mut scratch = evaluator.scratch();

    let mut state = GameState::new(config, 11);
    let mut rng = Rng::new(5);
    for _ in 0..40 {
        let legal = state.legal_actions();
        if legal.is_empty() {
            break;
        }
        let mut obs = vec![0.0f32; obs_dim(&config)];
        encode_observation(&state, state.to_move, &mut obs);
        let mut mask = vec![false; action_dim(&config)];
        legal_mask(&state, &mut mask);

        let mut dense = vec![0.0f32; action_dim(&config)];
        let mut masked = vec![f32::NAN; action_dim(&config)];
        let mut values = [0.0f32];
        evaluator.eval_batch(&obs, 1, &mut dense, &mut values);
        let masked_value = evaluator.eval_masked_with(&obs, &mask, &mut masked, &mut scratch);

        assert!((masked_value - values[0]).abs() < 1e-6, "value differs between paths");
        for (a, &allowed) in mask.iter().enumerate() {
            if allowed {
                assert_eq!(masked[a], dense[a], "logit {a} differs between paths");
            }
        }
        let pick = legal[rng.below(legal.len() as u64) as usize].clone();
        state.apply(pick).expect("a legal action applies");
    }
}

/// A lane-equivariant checkpoint round-trips, and the header keeps describing its own shape.
#[test]
fn phase4_a_lane_checkpoint_round_trips() {
    let config = GameConfig { encoding_slots: 21, ..GameConfig::default() };
    let arch = Arch::lane_for(&config, 24, 2, 16);
    let weights = Weights::random(3, arch);
    let bytes = weights.to_bytes(&config);
    let back = Weights::from_bytes(&bytes, &config).expect("round trip");
    assert_eq!(back.arch, arch);
    assert_eq!(back.arch.kind, ArchKind::Lane);
    assert_eq!(back.params, weights.params);
}

/// ⚠️ **`CLAUDE.md`'s "all three still load" is a promise.** The `arch` header key was added
/// after split-az-third, split-az-fourth and split-az-fifth were written, so it has to be *optional* on read and mean
/// `mlp` when absent. A version bump would have been the obvious move and would have retired
/// three shipped checkpoints for nothing.
#[test]
fn phase4_a_checkpoint_without_an_arch_key_still_loads_as_the_flat_network() {
    let config = GameConfig::default();
    let arch = Arch { width: 16, blocks: 1, value_hidden: 8, ..Arch::default_for(&config) };
    let weights = Weights::random(9, arch);
    let bytes = weights.to_bytes(&config);

    // Strip the `arch=mlp` line, reproducing a pre-§4.2b checkpoint exactly.
    let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let header = std::str::from_utf8(&bytes[12..12 + header_len]).expect("utf-8");
    let stripped: String =
        header.lines().filter(|l| !l.starts_with("arch=")).map(|l| format!("{l}\n")).collect();
    assert!(header.contains("arch=mlp"), "this build should stamp an arch key");

    let mut old = Vec::new();
    old.extend_from_slice(&bytes[..8]);
    old.extend_from_slice(&(stripped.len() as u32).to_le_bytes());
    old.extend_from_slice(stripped.as_bytes());
    old.extend_from_slice(&bytes[12 + header_len..]);

    let back = Weights::from_bytes(&old, &config).expect("a headerless-arch checkpoint must load");
    assert_eq!(back.arch.kind, ArchKind::Mlp);
    assert_eq!(back.params, weights.params);
}

/// One forward pass, as `(logits, value)`.
fn eval_one(
    evaluator: &MlpEvaluator,
    state: &GameState,
    observer: Player,
    config: &GameConfig,
) -> (Vec<f32>, f32) {
    let mut obs = vec![0.0f32; obs_dim(config)];
    encode_observation(state, observer, &mut obs);
    let mut logits = vec![0.0f32; action_dim(config)];
    let mut value = [0.0f32];
    evaluator.eval_batch(&obs, 1, &mut logits, &mut value);
    (logits, value[0])
}

// ================================================================= the reference network ==

fn test_arch(config: &GameConfig) -> Arch {
    // Small enough for the `opt-level = 1` test profile; the shape, not the capacity, is
    // what these tests are about.
    Arch {
        width: 32,
        blocks: 2,
        value_hidden: 16,
        ..Arch::default_for(config)
    }
}

/// f32 throughout, a fixed accumulation order, and no parallelism inside the reference
/// forward pass — so the same weights and the same input give bit-identical output, whatever
/// else the process is doing.
#[test]
fn phase3_forward_pass_is_deterministic() {
    let config = GameConfig::default();
    let arch = test_arch(&config);
    let weights = Weights::random(1234, arch);
    let evaluator = MlpEvaluator::new(weights, &config);

    let state = GameState::new(config, 11);
    let obs = encode(&state, Player::P0);

    let run = || {
        let mut logits = vec![0.0f32; arch.action_dim];
        let mut values = vec![0.0f32; 1];
        evaluator.eval_batch(&obs, 1, &mut logits, &mut values);
        (logits, values)
    };
    let first = run();
    for _ in 0..3 {
        assert_eq!(run(), first, "the forward pass is not reproducible");
    }

    // Across threads, too: nothing in the evaluator may depend on where it runs.
    let evaluator = std::sync::Arc::new(evaluator);
    let obs = std::sync::Arc::new(obs);
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let evaluator = evaluator.clone();
            let obs = obs.clone();
            let action_dim = arch.action_dim;
            std::thread::spawn(move || {
                let mut logits = vec![0.0f32; action_dim];
                let mut values = vec![0.0f32; 1];
                evaluator.eval_batch(&obs, 1, &mut logits, &mut values);
                (logits, values)
            })
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), first);
    }
}

/// The batch interface is what the self-play loop will use (`PHASE3_STEP1.md` §1.6: G games
/// in flight, one simulation each, evaluated as a single batch), so a row's result must not
/// depend on what else is in the batch with it.
#[test]
fn phase3_batched_evaluation_matches_row_by_row() {
    let config = GameConfig::default();
    let arch = test_arch(&config);
    let evaluator = MlpEvaluator::new(Weights::random(99, arch), &config);

    let states: Vec<GameState> = (0..5).map(|s| GameState::new(config, s)).collect();
    let rows: Vec<Vec<f32>> = states.iter().map(|s| encode(s, s.acting_player())).collect();

    let mut batch = Vec::new();
    for row in &rows {
        batch.extend_from_slice(row);
    }
    let n = rows.len();
    let mut logits = vec![0.0f32; n * arch.action_dim];
    let mut values = vec![0.0f32; n];
    evaluator.eval_batch(&batch, n, &mut logits, &mut values);

    for (i, row) in rows.iter().enumerate() {
        let mut one_logits = vec![0.0f32; arch.action_dim];
        let mut one_value = vec![0.0f32; 1];
        evaluator.eval_batch(row, 1, &mut one_logits, &mut one_value);
        assert_eq!(&logits[i * arch.action_dim..(i + 1) * arch.action_dim], &one_logits[..]);
        assert_eq!(values[i], one_value[0]);
    }
}

/// The value head is a `tanh`, so it is bounded — and a random-init network must not be
/// saturated, or the first training steps would have no gradient to work with.
#[test]
fn phase3_value_head_is_bounded() {
    let config = GameConfig::default();
    let arch = test_arch(&config);
    let evaluator = MlpEvaluator::new(Weights::random(7, arch), &config);
    for seed in 0..8u64 {
        let state = GameState::new(config, seed);
        let obs = encode(&state, Player::P0);
        let mut logits = vec![0.0f32; arch.action_dim];
        let mut value = vec![0.0f32; 1];
        evaluator.eval_batch(&obs, 1, &mut logits, &mut value);
        assert!(value[0] > -1.0 && value[0] < 1.0, "value {} is saturated", value[0]);
        assert!(logits.iter().all(|v| v.is_finite()), "the policy head produced a non-finite logit");
    }
}

// ================================================================== checkpoint round trip ==

/// A checkpoint written by the engine and read back by the engine must be the same weights,
/// bit for bit. This is the half of the format the Rust side owns; `py/tests/test_parity.py`
/// checks that Python agrees about the other half.
#[test]
fn phase3_checkpoint_round_trips_through_the_file_format() {
    let config = GameConfig::default();
    let arch = test_arch(&config);
    let weights = Weights::random(2026, arch);

    let path = std::env::temp_dir().join(format!(
        "duel52-roundtrip-{}-{:?}.d52nn",
        std::process::id(),
        std::thread::current().id()
    ));
    weights.save(&path, &config).expect("save");
    let loaded = Weights::load(&path, &config).expect("load");
    std::fs::remove_file(&path).ok();

    assert_eq!(loaded.arch, weights.arch);
    assert_eq!(loaded.params, weights.params);
}

/// **The reason the format carries hashes at all.** Silent layout drift between the function
/// that was trained and the function that is evaluated is the nightmare failure mode of this
/// phase: nothing crashes, the agent is merely bad, and the natural suspect is the training
/// run. A refused load turns that into a one-line error.
#[test]
fn phase3_a_checkpoint_from_a_different_layout_is_refused() {
    let config = GameConfig::default();
    let arch = test_arch(&config);
    let path = std::env::temp_dir().join(format!("duel52-drift-{}.d52nn", std::process::id()));
    Weights::random(5, arch).save(&path, &config).expect("save");

    let mut narrower = config;
    narrower.encoding_slots = 12;
    let error = Weights::load(&path, &narrower).expect_err("a moved layout must be refused");
    std::fs::remove_file(&path).ok();
    assert!(
        error.contains("obs_layout_hash") || error.contains("obs_dim"),
        "the error must name the field that moved, got: {error}"
    );
}

/// The CLI reads `--encoding-slots` from the checkpoint when the flag is absent, so the slot
/// count recovered from the header must be exactly the one the checkpoint was saved at — and
/// recovering it under the config the user is about to load with must then load cleanly.
#[test]
fn phase3_a_checkpoint_names_its_own_encoding_slots() {
    for slots in [16, 21, 34] {
        let mut config = GameConfig::default();
        config.max_slots_per_side = config.max_slots_per_side.max(slots);
        config.encoding_slots = slots;
        let arch = test_arch(&config);
        let path = std::env::temp_dir().join(format!(
            "duel52-slots-{slots}-{}.d52nn",
            std::process::id()
        ));
        Weights::random(11, arch).save(&path, &config).expect("save");

        let mut fresh = config.clone();
        fresh.encoding_slots = 16;
        let found = Weights::encoding_slots_of(&path, &fresh).expect("read header");
        fresh.encoding_slots = found.expect("some slot count reproduces the hash");
        let loaded = Weights::load(&path, &fresh);
        std::fs::remove_file(&path).ok();
        assert_eq!(found, Some(slots));
        loaded.expect("the inferred slot count loads");
    }
}

/// The hashes have to be reachable from Python without reimplementing them, which is what
/// `duel52.encoding_spec()` is for. Here we only pin that they are stable across calls and
/// distinct from each other — a copy-paste that hashed the observation string twice would
/// otherwise leave the action layout unprotected.
#[test]
fn phase3_layout_hashes_are_stable_and_distinct() {
    let config = GameConfig::default();
    assert_eq!(obs_layout_hash(&config), obs_layout_hash(&config));
    assert_eq!(action_layout_hash(&config), action_layout_hash(&config));
    assert_ne!(obs_layout_hash(&config), action_layout_hash(&config));
}

// ======================================================================= the smoke agent ==

/// A random-init policy played by argmax finishes legal games in every variant.
///
/// Nothing here is a claim about strength — a random network played deterministically may
/// well lose to random, and `PHASE3_STEP1.md` §3 says so explicitly. What is being checked
/// is that the whole path holds together under real play: encode, forward, mask, argmax,
/// decode, apply.
#[test]
fn phase3_netpolicy_plays_legal_games() {
    let dir = std::env::temp_dir();
    for variant in Variant::ALL {
        let config = GameConfig::preset(variant);
        let arch = test_arch(&config);
        let path = dir.join(format!(
            "duel52-netpolicy-{}-{}.d52nn",
            std::process::id(),
            variant.label()
        ));
        Weights::random(4242, arch).save(&path, &config).expect("save");

        let spec = AgentSpec::parse(&format!("netpolicy:{}", path.display())).expect("parse");
        for seed in 0..3u64 {
            let mut state = GameState::new(config, seed);
            let mut net = spec.build(seed, 0);
            let mut opponent = AgentSpec::Random.build(seed, 1);
            duel52_engine::agents::play_game(&mut state, &mut *net, &mut *opponent);
            assert!(state.outcome.is_over(), "netpolicy left a {variant} game unfinished");
        }
        std::fs::remove_file(&path).ok();
    }
}

/// `netpolicy:<path>` must survive a path with capitals in it. [`AgentSpec::parse`]
/// lowercases the family name to accept `Greedy` as well as `greedy`, and lowercasing the
/// whole string would have quietly broken every checkpoint under a capitalised directory.
#[test]
fn phase3_netpolicy_spec_preserves_the_checkpoint_path() {
    let spec = AgentSpec::parse("netpolicy:/Users/Someone/Runs/Init.d52nn").expect("parse");
    assert_eq!(spec.name(), "netpolicy:/Users/Someone/Runs/Init.d52nn");
    assert_eq!(AgentSpec::parse(&spec.name()), Ok(spec));
}
