//! Public-belief-state support for ReBeL (`py/duel52/rebel/`, `crate::rebel`).
//!
//! ReBeL solves a depth-limited subgame over a **public** tree whose worlds are sampled
//! hidden states. The solver exists twice — in Python for training, in [`crate::rebel`] for
//! play (`rebel:<path>`), held equal by `py/tests/test_rebel_parity.py` — and both build their
//! roots and trees from what is here:
//!
//! - [`GameState::splice`] — a world with one player's colour deck taken from another world.
//!   In the split variants (`game_rules.md` §9a) each player's hidden cards come from their
//!   own deck, so sampling the two halves independently and pairing every P0 half with every
//!   P1 half gives each information set many opponent hypotheses (no clairvoyance).
//! - [`GameState::splice_world`] — the same pairing for **any** ruleset. On a split deck it
//!   is `splice` and consumes no randomness; on the shared deck (`base`) the two halves draw
//!   from one pool, so a pair claiming more copies of a rank than remain is refused, the cards
//!   neither half pins down are dealt from what is left, and the world carries a log weight
//!   that makes the grid estimate the uniform distribution over consistent worlds.
//! - [`GameState::public_key`] — a hash of everything **both** players can see. Two worlds
//!   share it exactly when nobody could tell them apart from the public record, so a subgame
//!   tree groups children into public nodes by it, and a reveal (a kill exposing a face-down
//!   rank, a sprung 3, a base flip) splits a public node like a chance event.
//! - [`GameState::info_key`] — a hash of what one player knows: the public key plus their
//!   hand, every face-down rank they know, and every pile position they know. It is exact —
//!   unlike a hash of the observation tensor, which encodes only the bottom-most bottomed card
//!   and so would merge two different pile orders a player knows (`encode.rs`).
//! - [`expand`] / [`advance_forced`] — one step of tree building.
//!
//! None of this reads a rank it then hides: the keys are hashes compared for equality, and a
//! world handed to an agent is always a *sample*, never the real deal.

use crate::action::Action;
use crate::outcome::Outcome;
use crate::player::Player;
use crate::rank::Rank;
use crate::state::{GameState, Pending, ResolveKind};
use crate::state::{LaneChoice, OptionChoice};

/// A stable 64-bit hasher: SplitMix64-style mixing per word, so a key does not depend on the
/// standard library's hasher (whose output may change between Rust releases, and keys are
/// compared across processes of one run).
#[derive(Clone, Copy)]
pub struct KeyHasher(u64);

impl KeyHasher {
    pub const fn new(tag: u64) -> KeyHasher {
        KeyHasher(tag ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    pub fn word(&mut self, v: u64) {
        let mut z = self.0 ^ v.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.0 = z ^ (z >> 31);
    }

    #[inline]
    pub fn finish(self) -> u64 {
        self.0
    }
}

const SEP: u64 = 0xFFFF_FFFF_0000_0001;

/// `ln(k!)`, summed exactly — `k` is at most a deck's copies of one rank, so the loop is
/// short and there is no approximation to argue about.
fn ln_factorial(k: i64) -> f64 {
    (2..=k).map(|i| (i as f64).ln()).sum()
}

impl GameState {
    /// A copy of `self` with every rank of `owner`'s colour deck taken from `other`.
    ///
    /// Copied: `owner`'s hand, the ranks of `owner`'s cards in play (by [`crate::CardId`]),
    /// `owner`'s draw pile and removed-unseen pool. Kept from `self`: everything else,
    /// including every `known_to` mask — who-knows-what is public structure, so a card
    /// `owner`'s opponent peeked at reads as known to them in the result, with the rank
    /// `other` gave it.
    ///
    /// # Panics
    ///
    /// If the variant is not split (the base game's single deck has no halves), or if the
    /// two states are not the same public position — the caller pairs samples of one public
    /// state, and anything else is a bug.
    pub fn splice(&self, other: &GameState, owner: Player) -> GameState {
        assert!(
            self.config.variant.is_split(),
            "splice needs a split-deck variant: the base game's shared deck has no halves"
        );
        assert_eq!(
            self.public_key(),
            other.public_key(),
            "splice of two different public positions"
        );
        let o = owner.idx();
        let mut out = self.clone();
        out.hands[o] = other.hands[o].clone();
        out.piles[o] = other.piles[o].clone();
        out.removed[o] = other.removed[o].clone();
        for (lane, theirs) in out.lanes.iter_mut().zip(&other.lanes) {
            for (mine, src) in lane.sides[o].iter_mut().zip(&theirs.sides[o]) {
                debug_assert_eq!(mine.id, src.id);
                mine.rank = src.rank;
            }
        }
        // A rank set aside mid-decision (`two-choose`'s give-back) came out of `owner`'s hand,
        // so it is part of `owner`'s deck and travels with it.
        if let Some(rank) = other.held_rank(owner) {
            out.set_held_rank(owner, rank);
        }
        out
    }

    /// One world of a ReBeL root grid, for **any** variant: `self` (a hypothesis about the
    /// player who is not `owner`) with `owner`'s private zone taken from `other`.
    ///
    /// Returns the world and its **log importance weight**, or `None` when the two halves
    /// cannot both be true. `rng` deals the cards neither half pins down.
    ///
    /// # Split variants
    ///
    /// Exactly [`GameState::splice`], weight 0. Each player's hidden cards come from their own
    /// colour deck, so every pair is consistent and, the decks being independent, the grid is
    /// already a uniform sample of consistent worlds. `rng` is not touched, so a split-deck
    /// root is the same world set it was before this function existed.
    ///
    /// # The base game
    ///
    /// One shared deck, so the halves are not independent: the opponent cannot hold the last 7
    /// if this hypothesis already put it in my hand. A player's **zone** here is what they can
    /// know privately — their hand, the face-down cards on their side, the pile positions they
    /// alone know (a card they bottomed), and a held rank. Pile positions known to **both**
    /// players go with `owner`'s zone, which is the zone sampled from the actor's own view and
    /// so holds their true ranks. What is left over — unknown pile positions and the removed
    /// pool — is **chance**: the cards nobody can place, dealt uniformly from what remains.
    ///
    /// The pair is refused when the two zones together claim more copies of a rank than
    /// the deck has left. A surviving pair is weighted so the grid as a whole estimates the
    /// uniform distribution over consistent worlds, which is what a split grid gives:
    ///
    /// ```text
    /// H = ranks not public;   a = my zone (from self);   b = owner's zone (from other)
    /// p(a, b) ∝ 1 / ∏ᵣ (H − a − b)ᵣ!          completions of chance, given both zones
    /// p(a)    ∝ 1 / ∏ᵣ (H − a)ᵣ!              the uniform marginal a proposal stands in for
    /// w(a, b) = p(a, b) / (p(a) · p(b))
    /// ```
    ///
    /// In the split variants the factorials separate by deck and `w` is a constant, which is
    /// the sense in which this generalises the split splice rather than replacing it.
    ///
    /// [ASSUMED] The opponent halves are drawn from the actor's view (`determinize`), so their
    /// proposal is the marginal *given what the actor knows*, not the public marginal the
    /// weight divides by. The weight is therefore exact for the actor's hypotheses and an
    /// approximation for the opponent's — the same "uniform roots" approximation the split
    /// grid already makes. `FINDINGS.md` F9.3 has what is measured (how many pairs survive,
    /// and the effective sample size the weights leave) and what is not yet (the bias).
    pub fn splice_world(
        &self,
        other: &GameState,
        owner: Player,
        rng: &mut crate::rng::Rng,
    ) -> Option<(GameState, f64)> {
        if self.config.variant.is_split() {
            return Some((self.splice(other, owner), 0.0));
        }
        debug_assert_eq!(self.public_key(), other.public_key(), "splice of two positions");
        let me = owner.other();
        let n = self.config.rank_count();
        let copies = self.config.copies_per_rank as i64;

        // H: every copy, less what is public. Face-up cards and discards are the whole public
        // record in the base game (§9b's revealed removal is split-only).
        let mut hidden = vec![copies; n];
        for lane in &self.lanes {
            for side in &lane.sides {
                for c in side.iter().filter(|c| c.face_up) {
                    hidden[c.rank.index()] -= 1;
                }
            }
        }
        for d in &self.discards {
            for r in d {
                hidden[r.index()] -= 1;
            }
        }

        let mut out = self.clone();
        let mut a = vec![0i64; n];
        let mut b = vec![0i64; n];
        // Zones of the hand, the board and a held rank: `me` keeps `self`'s, `owner` takes
        // `other`'s.
        out.hands[owner.idx()] = other.hands[owner.idx()].clone();
        for r in &out.hands[me.idx()] {
            a[r.index()] += 1;
        }
        for r in &out.hands[owner.idx()] {
            b[r.index()] += 1;
        }
        for (lane, theirs) in out.lanes.iter_mut().zip(&other.lanes) {
            for c in lane.sides[me.idx()].iter().filter(|c| !c.face_up) {
                a[c.rank.index()] += 1;
            }
            for (mine, src) in lane.sides[owner.idx()].iter_mut().zip(&theirs.sides[owner.idx()]) {
                debug_assert_eq!(mine.id, src.id);
                if !mine.face_up {
                    mine.rank = src.rank;
                    b[mine.rank.index()] += 1;
                }
            }
        }
        if let Some(r) = out.held_rank(me) {
            a[r.index()] += 1;
        }
        if let Some(r) = other.held_rank(owner) {
            out.set_held_rank(owner, r);
            b[r.index()] += 1;
        }
        // The shared pile, position by position: known to `me` alone is `me`'s; known to
        // `owner` (alone or with `me`) is `owner`'s, from `other`; known to nobody is chance.
        let mut chance_pile = Vec::new();
        let theirs: Vec<_> = other.piles[0].entries().map(|(r, _)| r).collect();
        let entries: Vec<_> = out.piles[0].entries().collect();
        for (pos, (rank, mask)) in entries.into_iter().enumerate() {
            if mask & owner.bit() != 0 {
                out.piles[0].set_rank(pos, theirs[pos]);
                b[theirs[pos].index()] += 1;
            } else if mask & me.bit() != 0 {
                a[rank.index()] += 1;
            } else {
                chance_pile.push(pos);
            }
        }

        // What chance has left to deal, and the refusal.
        let mut left = vec![0i64; n];
        for r in 0..n {
            left[r] = hidden[r] - a[r] - b[r];
            if left[r] < 0 {
                return None;
            }
        }
        let mut weight = 0.0;
        for r in 0..n {
            weight += ln_factorial(hidden[r] - a[r]) + ln_factorial(hidden[r] - b[r])
                - ln_factorial(left[r]);
        }

        let mut bag: Vec<Rank> = Vec::new();
        for (r, &k) in left.iter().enumerate() {
            for _ in 0..k {
                bag.push(Rank::from_index(r));
            }
        }
        rng.shuffle(&mut bag);
        let mut deal = bag.into_iter();
        let mut next = |rng: &mut crate::rng::Rng| {
            // Only a hand-built position can run short; fill it as `determinize` does.
            deal.next()
                .unwrap_or_else(|| Rank::from_index(rng.index(self.config.rank_count())))
        };
        for pos in chance_pile {
            let r = next(rng);
            out.piles[0].set_rank(pos, r);
        }
        for pool in 0..2 {
            for i in 0..out.removed[pool].len() {
                out.removed[pool][i] = next(rng);
            }
        }
        for p in Player::BOTH {
            out.hands[p.idx()].sort_unstable();
        }
        out.debug_check_invariants();
        Some((out, weight))
    }

    /// The rank `p` has taken out of hand and not yet placed — `two-choose`'s give-back,
    /// asked "bottom or discard?" — if a decision is holding one.
    ///
    /// It is `p`'s private knowledge and a card of `p`'s, so [`GameState::info_key`] hashes it
    /// and the splices carry it with `p`'s zone. Every other ruleset never holds one.
    pub fn held_rank(&self, p: Player) -> Option<Rank> {
        self.pending.iter().find_map(|pending| match pending {
            Pending::ChooseOption {
                player,
                kind: OptionChoice::GiveBackDestination { rank },
            } if *player == p => Some(*rank),
            _ => None,
        })
    }

    fn set_held_rank(&mut self, p: Player, to: Rank) {
        for pending in self.pending.iter_mut() {
            if let Pending::ChooseOption {
                player,
                kind: OptionChoice::GiveBackDestination { rank },
            } = pending
            {
                if *player == p {
                    *rank = to;
                }
            }
        }
    }

    /// A hash of the public state: everything both players can see.
    ///
    /// Hashed: whose turn, the turn and action counters, the unlock flag, the quiet counter,
    /// draws taken, the outcome, the pending sub-decision stack (minus any rank it carries in
    /// private), card ids, every per-card public field (`face_up`, base flags, damage, freeze,
    /// attack budget, pair, status, `known_to`), the rank of every **face-up** card, hand and
    /// pile sizes with the pile knowledge masks, both discards in order, and the removed pool
    /// (its ranks only in §9b, where it is revealed).
    ///
    /// Not hashed: `seed`, the config, the dormant RNG, and every rank that is not public.
    pub fn public_key(&self) -> u64 {
        let mut h = KeyHasher::new(0x5055_424C_4943_0001);
        self.hash_public(&mut h);
        h.finish()
    }

    fn hash_public(&self, h: &mut KeyHasher) {
        h.word(self.to_move.idx() as u64);
        h.word(self.ply as u64);
        h.word(self.actions_remaining as u64);
        h.word(self.base_unlocked as u64);
        h.word(self.quiet_plies as u64);
        h.word(self.draws_taken[0] as u64);
        h.word(self.draws_taken[1] as u64);
        h.word(match self.outcome {
            Outcome::Ongoing => 0,
            Outcome::Win(p) => 1 + p.idx() as u64,
            Outcome::Draw(r) => 16 + r as u64,
        });
        h.word(self.next_card_id as u64);
        h.word(self.next_pair_id as u64);
        h.word(self.damage_this_ply as u64);
        h.word(SEP);
        for pending in &self.pending {
            hash_pending(pending, h);
        }
        h.word(SEP);
        for lane in &self.lanes {
            for side in &lane.sides {
                h.word(side.len() as u64);
                for c in side {
                    h.word(c.id.0 as u64);
                    h.word(c.owner.idx() as u64);
                    h.word(
                        (c.face_up as u64)
                            | (c.is_base as u64) << 1
                            | (c.entered_as_base as u64) << 2
                            | (c.known_to as u64) << 3
                            | (c.status as u64) << 8,
                    );
                    h.word(c.damage as u64);
                    h.word(c.frozen_until_ply.map_or(u64::MAX, |p| p as u64));
                    h.word(c.attacks_used as u64 | (c.attack_allowance as u64) << 8);
                    h.word(c.pair_id.map_or(u64::MAX, |p| p.0 as u64));
                    h.word(if c.face_up { c.rank.index() as u64 } else { 99 });
                }
            }
        }
        h.word(SEP);
        for p in 0..2 {
            h.word(self.hands[p].len() as u64);
            h.word(self.piles[p].len() as u64);
            for (_, mask) in self.piles[p].entries() {
                h.word(mask as u64);
            }
            h.word(self.discards[p].len() as u64);
            for r in &self.discards[p] {
                h.word(r.index() as u64);
            }
            h.word(self.removed[p].len() as u64);
            if self.removed_revealed {
                for r in &self.removed[p] {
                    h.word(r.index() as u64);
                }
            }
        }
        h.word(self.removed_revealed as u64);
    }

    /// A hash of `p`'s information set: the public state plus everything `p` knows privately
    /// — their hand, the rank of every face-down card they know (their own plays, and any
    /// card a 4 showed them), and every pile position they know (cards they bottomed with a
    /// 2, with their positions).
    ///
    /// Two states have equal `info_key(p)` exactly when `p` cannot tell them apart *now*.
    /// Within a subgame the tree path supplies perfect recall; nothing a split-deck player
    /// knows is ever forgotten, so the current knowledge is the whole private history that
    /// matters.
    pub fn info_key(&self, p: Player) -> u64 {
        let mut h = KeyHasher::new(0x494E_464F_0000_0001 ^ p.idx() as u64);
        self.hash_public(&mut h);
        h.word(SEP);
        for r in &self.hands[p.idx()] {
            h.word(r.index() as u64);
        }
        // A rank `p` is holding mid-decision is out of their hand but not out of their mind:
        // without this, two worlds that differ only in which card `p` set aside would share an
        // information set `p` can in fact tell apart. Absent from every ruleset but
        // `two-choose`, so no other key changes.
        if let Some(r) = self.held_rank(p) {
            h.word(SEP ^ 0x4845_4C44);
            h.word(r.index() as u64);
        }
        h.word(SEP);
        for lane in &self.lanes {
            for side in &lane.sides {
                for c in side {
                    if !c.face_up && c.known_to & p.bit() != 0 {
                        h.word(c.id.0 as u64);
                        h.word(c.rank.index() as u64);
                    }
                }
            }
        }
        h.word(SEP);
        for (pile, cards) in self.piles.iter().enumerate() {
            for (pos, (rank, mask)) in cards.entries().enumerate() {
                if mask & p.bit() != 0 {
                    h.word(pile as u64);
                    h.word(pos as u64);
                    h.word(rank.index() as u64);
                }
            }
        }
        h.finish()
    }

    /// The zero-sum terminal utility for P0 on `-1..1`: `+1` win, `-1` loss, `0` draw.
    ///
    /// Not [`crate::config::GameConfig::learning_value`], which scores a stalemate as a loss
    /// for **both** players — right for discouraging stalls in AlphaZero training, wrong for
    /// CFR, which needs `u₁ = −u₀`.
    pub fn zero_sum_utility_p0(&self) -> f32 {
        2.0 * self.outcome.value_for(Player::P0) - 1.0
    }
}

fn hash_pending(p: &Pending, h: &mut KeyHasher) {
    match p {
        Pending::Foresight { player } => {
            h.word(1);
            h.word(player.idx() as u64);
        }
        Pending::ResolveOrder {
            kind,
            player,
            lane,
            remaining,
        } => {
            h.word(2);
            h.word(match kind {
                ResolveKind::FiveFlip => 0,
                ResolveKind::KingEmpower => 1,
            });
            h.word(player.idx() as u64);
            h.word(*lane as u64);
            for id in remaining {
                h.word(id.0 as u64);
            }
        }
        Pending::QueenSource { player, lane } => {
            h.word(3);
            h.word(player.idx() as u64);
            h.word(*lane as u64);
        }
        Pending::GiveBack { player } => {
            h.word(4);
            h.word(player.idx() as u64);
        }
        Pending::SplitTarget {
            player,
            lane,
            attackers,
            primary,
        } => {
            h.word(5);
            h.word(player.idx() as u64);
            h.word(*lane as u64);
            for id in attackers {
                h.word(id.0 as u64);
            }
            h.word(primary.0 as u64);
        }
        Pending::ChooseLane { player, kind } => {
            h.word(6);
            h.word(player.idx() as u64);
            match kind {
                LaneChoice::KingEmpower { king } => h.word(king.0 as u64),
            }
        }
        Pending::ChooseOption { player, kind } => {
            h.word(7);
            h.word(player.idx() as u64);
            // The rank taken out of hand is the chooser's private knowledge; the fact that a
            // choice is pending is public.
            match kind {
                OptionChoice::GiveBackDestination { .. } => h.word(0),
            }
        }
    }
}

/// Play every **forced** decision — one legal action — from `state`, and return the indices
/// applied (always 0), so a recorded game stays replayable. Stops at a real choice or the end
/// of the game.
///
/// The same convention `GameBatch` and `.d52sp` shards use: a forced node is not a decision.
pub fn advance_forced(state: &mut GameState) -> Vec<usize> {
    let mut taken = Vec::new();
    // A game cannot have more forced nodes than `max_plies` turns' worth of actions; the
    // guard is a backstop against a loop, never expected to bind.
    for _ in 0..100_000 {
        if state.outcome.is_over() {
            break;
        }
        let legal = state.legal_actions();
        if legal.len() != 1 {
            break;
        }
        state.apply_trusted(legal[0]);
        taken.push(0);
    }
    taken
}

/// One child of a world in a subgame tree.
pub struct Child {
    /// Index into `legal_actions()` of the parent.
    pub legal_index: usize,
    /// The action's policy-head index (`encode::encode_action`).
    pub encoded: usize,
    /// The state after the action and every forced decision that follows it.
    pub state: GameState,
}

/// Every child of `state`: one per legal action, each advanced past forced decisions.
pub fn expand(state: &GameState) -> Vec<Child> {
    let legal: Vec<Action> = state.legal_actions();
    legal
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let encoded = crate::encode::encode_action(a, state);
            let mut child = state.clone();
            child.apply_trusted(*a);
            advance_forced(&mut child);
            Child {
                legal_index: i,
                encoded,
                state: child,
            }
        })
        .collect()
}
