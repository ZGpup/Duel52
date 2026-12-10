//! The sandbox: a position entered by hand from one seat, for asking a model what it would
//! play in a game happening somewhere else — a person online, or another bot.
//!
//! # Only one information set exists here
//!
//! A real [`GameState`] holds every card's true rank. A game played elsewhere gives you only
//! what *you* can see: your hand, the face-up cards, the discards, the face-down cards you
//! played, anything a 4 showed you. Everything else is a `?`.
//!
//! The sandbox keeps a full `GameState` anyway, because every agent and the encoder want
//! one, and fills each `?` with a **placeholder** rank drawn from the cards you have not
//! accounted for. The masks stay honest: a placeholder sits in a position whose `known_to`
//! says you cannot see it. Every search agent determinizes from your information set before
//! it reads a rank (`determinize.rs`), so it resamples the placeholders on every simulation
//! and never reasons from them — the guarantee `phase2_no_agent_reads_hidden_information`
//! already pins for every agent. The placeholders are a deterministic function of what you
//! entered ([`Sandbox::rebalance`]), so two different true worlds behind one information
//! set produce the *same* sandbox, which `sandbox_is_a_function_of_the_information_set`
//! asserts.
//!
//! # Moves that reveal something ask first
//!
//! Applying a move through the engine is how your own turn stays rules-exact. But a move
//! can turn a placeholder into something you see — flipping your own base card, a 4's peek,
//! killing a face-down card (its rank goes to the public discard), drawing from the pile.
//! Played on placeholders, that would show you a made-up card and fire a made-up power.
//!
//! So a move is first run on a copy ([`Sandbox::questions`]), and every hidden card that
//! would become visible to you comes back as a [`Question`]. You answer from the real game,
//! the answers are written in, and the move is run again until it asks nothing new — a
//! revealed 2 can draw, a revealed 5 can flip something else. Only then is it committed, as
//! one [`Op::Step`] carrying its answers. `sandbox_answered_moves_match_the_real_game`
//! checks this against real games: the sandbox's view after an answered move must be
//! bit-identical to the real game's.
//!
//! # Opponent moves are edits
//!
//! You enter what the opponent did by editing the board — place their card face-down, add
//! damage, kill a card — and then end their turn, which the engine does (draws, thaws, resets
//! attack budgets). Their moves are never applied through the engine, because their hand is
//! placeholders and the engine would be choosing among made-up cards.
//!
//! # The edit log is the position
//!
//! A sandbox is a starting deal plus a list of [`Op`]s, and the state is what replaying them
//! gives. Undo is replaying all but the last; a saved file is the list as text. Both are
//! exact because every op is deterministic.
//!
//! The draw pile is not entered. It is **derived**: whatever the deck holds that is not
//! anywhere else. The count is shown so it can be compared against the real game's, and a
//! mismatch is the quickest sign that something was entered wrong.

use crate::action::Action;
use crate::card::{Card, CardId};
use crate::config::{GameConfig, Variant};
use crate::player::Player;
use crate::rank::Rank;
use crate::state::{GameState, Pile};

/// Where a card is placed, and how much of it you can see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    Up,
    Down,
}

/// A step the engine takes, as opposed to an edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The `n`th entry of `legal_actions()`. Your turn only.
    Apply(usize),
    /// End the current turn: the engine draws for the next player, thaws, resets attack
    /// budgets and sets their actions.
    EndTurn,
}

/// One change to the position. See the module docs: the list of these *is* the sandbox.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// A new card on `owner`'s side of `lane`. `rank` is `None` only for an opponent's
    /// face-down card you have not seen.
    Place {
        lane: usize,
        owner: Player,
        face: Face,
        rank: Option<Rank>,
    },
    /// Set a card's rank: a reveal, or a correction. A face-down card becomes known to you.
    SetRank { card: CardId, rank: Rank },
    /// Turn a card over. Face-up needs its rank first.
    Flip { card: CardId },
    Damage { card: CardId, delta: i32 },
    /// Toggle frozen: through this turn if it is the owner's, else through their next one.
    Freeze { card: CardId },
    /// Toggle "has already attacked this turn".
    Spent { card: CardId },
    /// Toggle a pair with the matching face-up card beside it.
    Pair { card: CardId },
    /// Toggle whether the opponent knows one of your face-down cards (their 4 peeked it).
    OpponentKnows { card: CardId },
    /// A Queen's move: the card leaves its lane for `lane`, same side.
    Move { card: CardId, lane: usize },
    /// The card dies into its owner's discard. `rank` is required if you could not see it.
    Kill { card: CardId, rank: Option<Rank> },
    /// The card leaves play without a trace. For mistakes.
    Remove { card: CardId },
    /// A card into, or out of, your hand.
    Hand { rank: Rank, add: bool },
    /// The opponent's hand size, up or down.
    OpponentHand { delta: i32 },
    Discard { owner: Player, rank: Rank, add: bool },
    /// The opponent discarded cards you never saw — a 2 under `two_power = "discard"`, in a
    /// client that does not show what went. Up or down.
    ///
    /// Held as extra entries in the opponent's pool of `removed`, which is exactly what such
    /// a card is to you: out of play, rank unknown, redrawn by every determinization. The
    /// one cost is the encoder's `removed_size` feature reading above the deal's 10, a value
    /// no training game produced. Writing a placeholder rank into the public discard instead
    /// would hand the model a card that does not exist.
    UnseenDiscard { delta: i32 },
    /// A card you put on the bottom of the pile with a 2, so you know it is there.
    PileBottom { rank: Rank, add: bool },
    /// Hand the turn to the other player, without the engine's end-of-turn bookkeeping.
    ToMove,
    /// Move the turn counter by whole rounds, keeping whose turn it is.
    Turn { delta: i32 },
    Actions { delta: i32 },
    Quiet { delta: i32 },
    /// An engine step, with the answers to every [`Question`] it asked.
    Step {
        step: Step,
        reveals: Vec<(CardId, Rank)>,
        draws: Vec<Rank>,
    },
}

/// Something a move would show you that the sandbox does not know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Question {
    /// A card in play that would turn face-up, be peeked, or die.
    Card(CardId),
    /// A card you would draw, at `position` from the top of your pile.
    Draw { position: usize },
}

/// A position known from one seat, and the edits that made it.
#[derive(Clone, Debug)]
pub struct Sandbox {
    me: Player,
    start: GameState,
    ops: Vec<Op>,
    state: GameState,
    /// Damage or a kill was entered by hand since the last turn boundary, so the engine's
    /// quiet-turn counter must reset when the turn ends (`game_rules.md` §7).
    edited_damage: bool,
    problems: Vec<String>,
}

impl Sandbox {
    /// A fresh deal, seen from `me`'s seat: base cards in place, the opponent's opening hand
    /// as a count, and **your hand empty** — enter the cards you were actually dealt.
    pub fn new(config: GameConfig, me: Player) -> Result<Sandbox, String> {
        if config.variant == Variant::MirroredRemoval {
            return Err(
                "the sandbox does not support the mirrored-removal variant: its removed \
                 cards are public and would need entering too"
                    .into(),
            );
        }
        config.validate()?;
        let mut start = GameState::new(config, 0);
        start.hands[me.idx()].clear();
        Ok(Sandbox::from_state(start, me))
    }

    /// A sandbox over an existing state, keeping only what `me` can see. The hidden ranks
    /// are thrown away and refilled, so `state` may be a real game.
    pub fn from_state(state: GameState, me: Player) -> Sandbox {
        let mut start = state;
        Sandbox::rebalance(&mut start, me);
        let mut sandbox = Sandbox {
            me,
            state: start.clone(),
            start,
            ops: Vec::new(),
            edited_damage: false,
            problems: Vec::new(),
        };
        sandbox.problems = Sandbox::check(&sandbox.state, me);
        sandbox
    }

    pub fn me(&self) -> Player {
        self.me
    }

    pub fn state(&self) -> &GameState {
        &self.state
    }

    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// Why the position cannot be handed to a model yet. Empty when it can.
    pub fn problems(&self) -> &[String] {
        &self.problems
    }

    /// Can the model be asked about this position? Only on your own decision, since the
    /// search reasons from the acting player's information set and the sandbox holds yours.
    pub fn ready(&self) -> Result<(), String> {
        if let Some(p) = self.problems.first() {
            return Err(p.clone());
        }
        if self.state.outcome.is_over() {
            return Err(format!("the game is over: {}", self.state.outcome));
        }
        if self.state.acting_player() != self.me {
            return Err("it is the opponent's turn: enter their moves, then end their turn".into());
        }
        Ok(())
    }

    /// Apply one op. On an error nothing changes.
    pub fn apply(&mut self, op: Op) -> Result<(), String> {
        let mut state = self.state.clone();
        let mut edited_damage = self.edited_damage;
        Sandbox::run(&mut state, self.me, &op, &mut edited_damage)?;
        Sandbox::rebalance(&mut state, self.me);
        self.problems = Sandbox::check(&state, self.me);
        self.state = state;
        self.edited_damage = edited_damage;
        self.ops.push(op);
        Ok(())
    }

    /// Take back the last op. `false` if there was none.
    pub fn undo(&mut self) -> bool {
        if self.ops.pop().is_none() {
            return false;
        }
        let ops = std::mem::take(&mut self.ops);
        let mut fresh = Sandbox::from_state(self.start.clone(), self.me);
        for op in ops {
            fresh
                .apply(op)
                .expect("an op that applied once applies again: every op is deterministic");
        }
        *self = fresh;
        true
    }

    /// What `step` would show you that you have not said yet, given the answers so far.
    ///
    /// Call it again after answering: an answer can open a question of its own (a revealed 2
    /// draws). An empty list means the step can be committed with these answers.
    pub fn questions(
        &self,
        step: Step,
        reveals: &[(CardId, Rank)],
        draws: &[Rank],
    ) -> Result<Vec<Question>, String> {
        Sandbox::questions_in(&self.state, self.me, step, reveals, draws)
    }

    // ================================================================== internals ==

    fn questions_in(
        state: &GameState,
        me: Player,
        step: Step,
        reveals: &[(CardId, Rank)],
        draws: &[Rank],
    ) -> Result<Vec<Question>, String> {
        let mut pre = state.clone();
        Sandbox::prepare(&mut pre, me, reveals, draws)?;
        let mut post = pre.clone();
        // The quiet counter is all `edited_damage` moves, and it reveals nothing.
        Sandbox::take_step(&mut post, me, step, false)?;

        let mut questions = Vec::new();
        for lane in &pre.lanes {
            for side in &lane.sides {
                for card in side.iter().filter(|c| !c.rank_known_to(me)) {
                    let seen = match post.card(card.id) {
                        None => true,
                        Some(after) => after.rank_known_to(me),
                    };
                    if seen {
                        questions.push(Question::Card(card.id));
                    }
                }
            }
        }
        let drawn = (post.draws_taken[me.idx()] - pre.draws_taken[me.idx()]) as usize;
        for (position, (_, mask)) in pre.pile(me).entries().enumerate().take(drawn) {
            if mask & me.bit() == 0 {
                questions.push(Question::Draw { position });
            }
        }
        Ok(questions)
    }

    /// Write the answers into a copy of the state, marking each one known to you.
    fn prepare(
        state: &mut GameState,
        me: Player,
        reveals: &[(CardId, Rank)],
        draws: &[Rank],
    ) -> Result<(), String> {
        for &(id, rank) in reveals {
            let card = state
                .card_mut(id)
                .ok_or_else(|| format!("card {} is not in play", id.0))?;
            card.rank = rank;
            card.known_to |= me.bit();
        }
        if !draws.is_empty() {
            let index = state.pile_index(me);
            let mut entries: Vec<(Rank, u8)> = state.piles[index].entries().collect();
            let mut answers = draws.iter();
            for entry in entries.iter_mut() {
                if entry.1 & me.bit() != 0 {
                    continue;
                }
                match answers.next() {
                    Some(&rank) => *entry = (rank, entry.1 | me.bit()),
                    None => break,
                }
            }
            if answers.next().is_some() {
                return Err("more draws answered than the pile holds".into());
            }
            state.piles[index] = Pile::from_entries(entries);
        }
        Ok(())
    }

    fn take_step(state: &mut GameState, me: Player, step: Step, edited_damage: bool) -> Result<(), String> {
        if state.outcome.is_over() {
            return Err(format!("the game is over: {}", state.outcome));
        }
        match step {
            Step::Apply(index) => {
                if state.acting_player() != me {
                    return Err(
                        "only your own moves go through the engine: enter the opponent's as \
                         edits"
                            .into(),
                    );
                }
                let legal = state.legal_actions();
                let action: Action = *legal
                    .get(index)
                    .ok_or_else(|| format!("move {index} is not one of the {} legal", legal.len()))?;
                state.apply(action).map_err(|e| e.to_string())?;
            }
            Step::EndTurn => {
                if !state.pending.is_empty() {
                    return Err("finish the move in progress first".into());
                }
                state.damage_this_ply |= edited_damage;
                state.end_turn();
                state.skip_turns_with_nothing_to_do();
            }
        }
        Ok(())
    }

    fn run(state: &mut GameState, me: Player, op: &Op, edited_damage: &mut bool) -> Result<(), String> {
        let config = state.config;
        let them = me.other();
        match op {
            Op::Place { lane, owner, face, rank } => {
                let (lane, owner) = (*lane, *owner);
                if lane >= state.lanes.len() {
                    return Err(format!("there is no lane {}", lane + 1));
                }
                if state.lanes[lane].side(owner).len() >= config.max_slots_per_side {
                    return Err("that side of the lane is full".into());
                }
                let seen = rank.is_some();
                let rank = match (owner == me, face, rank) {
                    (_, Face::Up, None) => return Err("a face-up card needs a rank".into()),
                    (true, Face::Down, None) => {
                        return Err("your own played cards are known to you: pick its rank".into())
                    }
                    (_, _, Some(r)) => *r,
                    // A placeholder; `rebalance` replaces it.
                    (false, Face::Down, None) => Rank::ACE,
                };
                let id = state.fresh_card_id();
                let mut card = Card::played_from_hand(id, rank, owner);
                match face {
                    Face::Up => {
                        card.face_up = true;
                        card.known_to = Player::P0.bit() | Player::P1.bit();
                    }
                    // An opponent's face-down card you have seen: a 4 showed it to you.
                    Face::Down if seen => card.known_to |= me.bit(),
                    Face::Down => {}
                }
                state.lanes[lane].side_mut(owner).push(card);
            }
            Op::SetRank { card, rank } => {
                let c = find(state, *card)?;
                if c.pair_id.is_some() && c.rank != *rank {
                    unpair(state, *card);
                }
                let c = state.card_mut(*card).expect("found above");
                c.rank = *rank;
                c.known_to |= me.bit();
                clamp_damage(c, &config);
            }
            Op::Flip { card } => {
                let c = find(state, *card)?;
                if c.face_up {
                    unpair(state, *card);
                    let c = state.card_mut(*card).expect("found above");
                    c.face_up = false;
                    clamp_damage(c, &config);
                } else {
                    if !c.rank_known_to(me) {
                        return Err("set its rank before turning it face-up".into());
                    }
                    let c = state.card_mut(*card).expect("found above");
                    c.face_up = true;
                    c.known_to = Player::P0.bit() | Player::P1.bit();
                }
            }
            Op::Damage { card, delta } => {
                let c = state.card_mut(*card).ok_or("that card is not in play")?;
                let max = c.max_hp(&config) as i32 - 1;
                let next = (c.damage as i32 + delta).clamp(0, max);
                if next == c.damage as i32 {
                    return Err(match *delta > 0 {
                        true => "one more point would kill it: use kill instead".into(),
                        false => "it has no damage to take off".into(),
                    });
                }
                if next > c.damage as i32 {
                    *edited_damage = true;
                }
                c.damage = next as u8;
            }
            Op::Freeze { card } => {
                let (ply, to_move) = (state.ply, state.to_move);
                let c = state.card_mut(*card).ok_or("that card is not in play")?;
                c.frozen_until_ply = match c.is_frozen(ply) {
                    true => None,
                    false => Some(if c.owner == to_move { ply } else { ply + 1 }),
                };
            }
            Op::Spent { card } => {
                let c = state.card_mut(*card).ok_or("that card is not in play")?;
                c.attacks_used = match c.attacks_used >= c.attack_allowance {
                    true => 0,
                    false => c.attack_allowance,
                };
            }
            Op::Pair { card } => {
                let c = find(state, *card)?;
                if c.pair_id.is_some() {
                    unpair(state, *card);
                    return Ok(());
                }
                if !c.face_up {
                    return Err("only face-up cards pair".into());
                }
                let (lane, side, slot) = state.locate(*card).expect("found above");
                let cards = &state.lanes[lane].sides[side];
                let rank = cards[slot].rank;
                let partner = (0..cards.len())
                    .find(|&s| {
                        s != slot && cards[s].face_up && cards[s].pair_id.is_none() && cards[s].rank == rank
                    })
                    .ok_or("no unpaired face-up card of the same rank beside it")?;
                let pid = state.fresh_pair_id();
                state.lanes[lane].sides[side][slot].pair_id = Some(pid);
                state.lanes[lane].sides[side][partner].pair_id = Some(pid);
            }
            Op::OpponentKnows { card } => {
                let c = state.card_mut(*card).ok_or("that card is not in play")?;
                if c.owner != me || c.face_up {
                    return Err("only your own face-down cards can be known to the opponent".into());
                }
                c.known_to ^= them.bit();
            }
            Op::Move { card, lane } => {
                let lane = *lane;
                if lane >= state.lanes.len() {
                    return Err(format!("there is no lane {}", lane + 1));
                }
                unpair(state, *card);
                let (from, side, slot) = state.locate(*card).ok_or("that card is not in play")?;
                if from == lane {
                    return Err("it is already in that lane".into());
                }
                if state.lanes[lane].sides[side].len() >= config.max_slots_per_side {
                    return Err("that side of the lane is full".into());
                }
                let mut c = state.lanes[from].sides[side].remove(slot);
                // `game_rules.md` §8: a base card a Queen moves stops being a base card.
                c.is_base = false;
                state.lanes[lane].sides[side].push(c);
            }
            Op::Kill { card, rank } => {
                let c = find(state, *card)?;
                let rank = match (c.rank_known_to(me), rank) {
                    (_, Some(r)) => *r,
                    (true, None) => c.rank,
                    (false, None) => {
                        return Err("you cannot see it: pick the rank its discard shows, then kill it".into())
                    }
                };
                let owner = c.owner;
                unpair(state, *card);
                let (lane, side, slot) = state.locate(*card).expect("found above");
                state.lanes[lane].sides[side].remove(slot);
                state.discards[owner.idx()].push(rank);
                *edited_damage = true;
            }
            Op::Remove { card } => {
                find(state, *card)?;
                unpair(state, *card);
                let (lane, side, slot) = state.locate(*card).expect("found above");
                state.lanes[lane].sides[side].remove(slot);
            }
            Op::Hand { rank, add } => {
                let hand = &mut state.hands[me.idx()];
                if *add {
                    hand.push(*rank);
                    hand.sort_unstable();
                } else {
                    let at = hand.iter().position(|r| r == rank).ok_or("that rank is not in your hand")?;
                    hand.remove(at);
                }
            }
            Op::OpponentHand { delta } => {
                let hand = &mut state.hands[them.idx()];
                let next = hand.len() as i32 + delta;
                if next < 0 {
                    return Err("their hand is already empty".into());
                }
                // Placeholders; `rebalance` deals them their ranks.
                hand.resize(next as usize, Rank::ACE);
            }
            Op::Discard { owner, rank, add } => {
                let discard = &mut state.discards[owner.idx()];
                if *add {
                    discard.push(*rank);
                } else {
                    let at = discard
                        .iter()
                        .rposition(|r| r == rank)
                        .ok_or("that rank is not in that discard")?;
                    discard.remove(at);
                }
            }
            Op::PileBottom { rank, add } => {
                let index = state.pile_index(me);
                let mut entries: Vec<(Rank, u8)> = state.piles[index].entries().collect();
                if *add {
                    entries.push((*rank, me.bit()));
                } else {
                    let at = entries
                        .iter()
                        .rposition(|&(r, mask)| r == *rank && mask & me.bit() != 0)
                        .ok_or("you have not bottomed that rank")?;
                    entries.remove(at);
                }
                state.piles[index] = Pile::from_entries(entries);
            }
            Op::UnseenDiscard { delta } => {
                let pool = opponent_pool(state, me);
                let removed = &mut state.removed[pool];
                let next = removed.len() as i32 + delta;
                if next < config.removal_count as i32 {
                    return Err("there is no unseen discard to take back".into());
                }
                // A placeholder; `rebalance` deals the real-looking rank.
                removed.resize(next as usize, Rank::ACE);
            }
            Op::ToMove => {
                if !state.pending.is_empty() {
                    return Err("finish the move in progress first".into());
                }
                // P0 owns the even turns, so the counter moves by one to keep that true.
                state.ply = match state.to_move {
                    Player::P0 => state.ply + 1,
                    Player::P1 => state.ply - 1,
                };
                state.to_move = state.to_move.other();
            }
            Op::Turn { delta } => {
                let next = state.ply as i32 + 2 * delta;
                if next < 0 {
                    return Err("that is before the first turn".into());
                }
                state.ply = next as u32;
            }
            Op::Actions { delta } => {
                let next = state.actions_remaining as i32 + delta;
                if !(1..=8).contains(&next) {
                    return Err("actions left must stay between 1 and 8".into());
                }
                state.actions_remaining = next as u32;
            }
            Op::Quiet { delta } => {
                let next = state.quiet_plies as i32 + delta;
                if next < 0 {
                    return Err("the quiet counter is already 0".into());
                }
                state.quiet_plies = next as u32;
            }
            Op::Step { step, reveals, draws } => {
                let open = Sandbox::questions_in(state, me, *step, reveals, draws)?;
                if !open.is_empty() {
                    return Err(format!("{} question(s) about this move are unanswered", open.len()));
                }
                Sandbox::prepare(state, me, reveals, draws)?;
                let ply = state.ply;
                Sandbox::take_step(state, me, *step, *edited_damage)?;
                if state.ply != ply {
                    *edited_damage = false;
                }
            }
        }
        Ok(())
    }

    /// Refill every position `me` cannot see from the cards not accounted for, and derive the
    /// draw pile from what is left.
    ///
    /// Deterministic and blind to the old placeholders: the bag is dealt in rank order into
    /// the hidden positions in a fixed order, so the result depends on the information set
    /// alone. That is what makes the sandbox a function of what you entered.
    fn rebalance(state: &mut GameState, me: Player) {
        let config = state.config;
        let split = config.variant.is_split();
        let pools: usize = if split { 2 } else { 1 };
        for pool in 0..pools {
            let members: Vec<Player> = match split {
                true => vec![Player::from_index(pool)],
                false => vec![Player::P0, Player::P1],
            };
            let copies = match split {
                true => config.copies_per_rank_per_player(),
                false => config.copies_per_rank,
            };
            // The deal's removal, plus any unseen discards (`Op::UnseenDiscard`) — and never
            // fewer, which is what lets `from_state` take a fresh state as well as a real one.
            let removed = state.removed[pool].len().max(config.removal_count);
            let mut bag: std::collections::VecDeque<Rank> = known_counts(state, me, pool)
                .iter()
                .enumerate()
                .flat_map(|(r, &n)| std::iter::repeat(Rank::from_index(r)).take(copies.saturating_sub(n)))
                .collect();
            // Short only when more was entered than the deck holds, which `check` reports;
            // the position is refused until then, so what fills the gap does not matter.
            let mut next = || bag.pop_front().unwrap_or(Rank::ACE);

            state.removed[pool] = (0..removed).map(|_| next()).collect();
            for lane in state.lanes.iter_mut() {
                for &p in &members {
                    for card in lane.side_mut(p).iter_mut().filter(|c| !c.rank_known_to(me)) {
                        card.rank = next();
                    }
                }
            }
            for &p in members.iter().filter(|&&p| p != me) {
                let hand = &mut state.hands[p.idx()];
                for slot in hand.iter_mut() {
                    *slot = next();
                }
                hand.sort_unstable();
            }
            // Whatever is left is the pile. Known positions keep their place; the unknown
            // ones are trimmed or topped up at the top, where the next draw comes from.
            let left: Vec<Rank> = bag.into_iter().collect();
            let old: Vec<(Rank, u8)> = state.piles[pool].entries().collect();
            let unknown_now = old.iter().filter(|e| e.1 & me.bit() == 0).count();
            let mut entries: Vec<(Rank, u8)> = Vec::new();
            let mut drop = unknown_now.saturating_sub(left.len());
            for _ in unknown_now..left.len() {
                entries.push((Rank::ACE, 0));
            }
            for entry in old {
                if entry.1 & me.bit() == 0 && drop > 0 {
                    drop -= 1;
                    continue;
                }
                entries.push(entry);
            }
            let mut fill = left.into_iter();
            for entry in entries.iter_mut().filter(|e| e.1 & me.bit() == 0) {
                entry.0 = fill.next().unwrap_or(Rank::ACE);
            }
            state.piles[pool] = Pile::from_entries(entries);
        }
        if state.pending.is_empty() {
            state.base_unlocked = state.all_piles_empty();
        }
    }

    /// Everything that stops this position being handed to a model, in words.
    fn check(state: &GameState, me: Player) -> Vec<String> {
        let config = state.config;
        let split = config.variant.is_split();
        let mut problems = Vec::new();
        for pool in 0..if split { 2 } else { 1 } {
            let copies = match split {
                true => config.copies_per_rank_per_player(),
                false => config.copies_per_rank,
            };
            let deck = match (split, Player::from_index(pool) == me) {
                (false, _) => "the deck".to_string(),
                (true, true) => "your deck".to_string(),
                (true, false) => "their deck".to_string(),
            };
            let known = known_counts(state, me, pool);
            for (r, &n) in known.iter().enumerate() {
                if n > copies {
                    problems.push(format!(
                        "{n} {}s entered but {deck} holds {copies}",
                        Rank::from_index(r).label()
                    ));
                }
            }
            let free: usize = known.iter().map(|&n| copies.saturating_sub(n)).sum();
            let mut hidden = state.removed[pool].len().max(config.removal_count);
            for lane in &state.lanes {
                for p in Player::BOTH {
                    if split && p.idx() != pool {
                        continue;
                    }
                    hidden += lane.side(p).iter().filter(|c| !c.rank_known_to(me)).count();
                }
            }
            for p in Player::BOTH.into_iter().filter(|&p| p != me) {
                if !split || p.idx() == pool {
                    hidden += state.hands[p.idx()].len();
                }
            }
            if hidden > free {
                problems.push(format!(
                    "{deck} is {} card(s) short: more cards entered than it holds",
                    hidden - free
                ));
            }
        }
        for lane in &state.lanes {
            for side in &lane.sides {
                if side.len() > config.encoding_slots {
                    problems.push(format!(
                        "a lane side holds {} cards, above the model's {} encoding slots",
                        side.len(),
                        config.encoding_slots
                    ));
                }
            }
        }
        problems
    }
}

/// The deck pool the opponent's cards come from: theirs under the split deck, the one shared
/// pool otherwise.
fn opponent_pool(state: &GameState, me: Player) -> usize {
    match state.config.variant.is_split() {
        true => me.other().idx(),
        false => 0,
    }
}

impl Sandbox {
    /// Cards the opponent discarded without you seeing them ([`Op::UnseenDiscard`]).
    pub fn unseen_discards(&self) -> usize {
        let pool = opponent_pool(&self.state, self.me);
        self.state.removed[pool].len().saturating_sub(self.state.config.removal_count)
    }
}

/// How many of each rank `me` can place in one deck pool.
fn known_counts(state: &GameState, me: Player, pool: usize) -> Vec<usize> {
    let split = state.config.variant.is_split();
    let mut counts = vec![0usize; state.config.rank_count()];
    let in_pool = |p: Player| !split || p.idx() == pool;
    for lane in &state.lanes {
        for p in Player::BOTH.into_iter().filter(|&p| in_pool(p)) {
            for card in lane.side(p).iter().filter(|c| c.rank_known_to(me)) {
                counts[card.rank.index()] += 1;
            }
        }
    }
    if in_pool(me) {
        for r in &state.hands[me.idx()] {
            counts[r.index()] += 1;
        }
    }
    for p in Player::BOTH.into_iter().filter(|&p| in_pool(p)) {
        for r in &state.discards[p.idx()] {
            counts[r.index()] += 1;
        }
    }
    for (rank, mask) in state.piles[pool].entries() {
        if mask & me.bit() != 0 {
            counts[rank.index()] += 1;
        }
    }
    counts
}

impl Sandbox {
    /// Cards of each rank still unaccounted for, per deck pool: the sidebar's numbers.
    /// One entry in the shared-deck game, `[yours, theirs]` under the split deck.
    pub fn unaccounted(&self) -> Vec<Vec<usize>> {
        let config = self.state.config;
        let split = config.variant.is_split();
        let copies = match split {
            true => config.copies_per_rank_per_player(),
            false => config.copies_per_rank,
        };
        let pools: Vec<usize> = match split {
            true => vec![self.me.idx(), self.me.other().idx()],
            false => vec![0],
        };
        pools
            .into_iter()
            .map(|pool| {
                known_counts(&self.state, self.me, pool)
                    .into_iter()
                    .map(|n| copies.saturating_sub(n))
                    .collect()
            })
            .collect()
    }
}

fn find(state: &GameState, id: CardId) -> Result<Card, String> {
    state.card(id).cloned().ok_or_else(|| "that card is not in play".to_string())
}

/// Break the pair a card belongs to, if any, on both members.
fn unpair(state: &mut GameState, id: CardId) {
    let Some(pid) = state.card(id).and_then(|c| c.pair_id) else {
        return;
    };
    for lane in state.lanes.iter_mut() {
        for side in lane.sides.iter_mut() {
            for card in side.iter_mut().filter(|c| c.pair_id == Some(pid)) {
                card.pair_id = None;
            }
        }
    }
}

/// A card cannot hold the damage that would kill it.
fn clamp_damage(card: &mut Card, config: &GameConfig) {
    let max = card.max_hp(config).saturating_sub(1);
    card.damage = card.damage.min(max);
}

// ===================================================================== the file ==

/// First line of a saved sandbox.
const MAGIC: &str = "duel52-sandbox 1";

impl Sandbox {
    /// The sandbox as text: the config, the seat, and one op per line. Lanes are 1-based and
    /// cards are named by their engine id, which replaying the ops reproduces exactly.
    pub fn to_text(&self) -> String {
        let mut out = format!("{MAGIC}\nme {}\n", seat(self.me));
        out.push_str("config\n");
        out.push_str(&self.start.config.to_config_string());
        out.push_str("end config\n");
        // The starting position is a fresh deal unless the sandbox was built over a state,
        // which only tests do; the file records the deal and replays from there.
        for op in &self.ops {
            out.push_str(&op_text(op));
            out.push('\n');
        }
        out
    }

    /// The rules a saved sandbox was played under, without replaying it. The CLI starts its
    /// options from these, so `--load` needs no `--config` and a rule flag beside it
    /// overrides the file.
    pub fn config_in_text(text: &str) -> Result<GameConfig, String> {
        Ok(parse_header(text)?.1)
    }

    /// Read [`Sandbox::to_text`] back. `config` replaces the file's rules when given — how a
    /// game entered under the wrong rule (the 2's, say) is replayed under the right one, and
    /// how the model being asked sets `encoding_slots`.
    pub fn from_text(text: &str, config: Option<GameConfig>) -> Result<Sandbox, String> {
        let (me, file_config, first_op_line) = parse_header(text)?;
        let mut sandbox = Sandbox::new(config.unwrap_or(file_config), me)?;
        for (i, line) in text.lines().enumerate().skip(first_op_line) {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let n = i + 1;
            let op = parse_op(line).map_err(|e| format!("line {n}: `{line}`: {e}"))?;
            sandbox
                .apply(op)
                .map_err(|e| format!("line {n}: `{line}` no longer applies: {e}"))?;
        }
        Ok(sandbox)
    }
}

/// The seat and rules at the top of a saved sandbox, and the index of the line its ops start
/// on.
fn parse_header(text: &str) -> Result<(Player, GameConfig, usize), String> {
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    if lines.first() != Some(&MAGIC) {
        return Err(format!("not a sandbox file (the first line is not `{MAGIC}`)"));
    }
    let me = match lines.get(1) {
        Some(&"me p0") => Player::P0,
        Some(&"me p1") => Player::P1,
        other => return Err(format!("expected `me p0` or `me p1`, got {other:?}")),
    };
    if lines.get(2) != Some(&"config") {
        return Err("expected `config` on line 3".into());
    }
    let end = lines
        .iter()
        .position(|&l| l == "end config")
        .ok_or("the config block has no `end config`")?;
    let config = GameConfig::from_config_str(&lines[3..end].join("\n"))?;
    Ok((me, config, end + 1))
}

fn seat(p: Player) -> &'static str {
    match p {
        Player::P0 => "p0",
        Player::P1 => "p1",
    }
}

fn op_text(op: &Op) -> String {
    let rank = |r: &Option<Rank>| r.map(|r| r.label()).unwrap_or("?").to_string();
    let sign = |add: bool| if add { "+" } else { "-" };
    match op {
        Op::Place { lane, owner, face, rank: r } => format!(
            "place {} {} {} {}",
            lane + 1,
            seat(*owner),
            match face {
                Face::Up => "up",
                Face::Down => "down",
            },
            rank(r)
        ),
        Op::SetRank { card, rank } => format!("rank {} {}", card.0, rank.label()),
        Op::Flip { card } => format!("flip {}", card.0),
        Op::Damage { card, delta } => format!("damage {} {delta:+}", card.0),
        Op::Freeze { card } => format!("freeze {}", card.0),
        Op::Spent { card } => format!("spent {}", card.0),
        Op::Pair { card } => format!("pair {}", card.0),
        Op::OpponentKnows { card } => format!("oppknows {}", card.0),
        Op::Move { card, lane } => format!("move {} {}", card.0, lane + 1),
        Op::Kill { card, rank: r } => format!("kill {} {}", card.0, rank(r)),
        Op::Remove { card } => format!("remove {}", card.0),
        Op::Hand { rank, add } => format!("hand {} {}", sign(*add), rank.label()),
        Op::OpponentHand { delta } => format!("opphand {delta:+}"),
        Op::Discard { owner, rank, add } => {
            format!("discard {} {} {}", seat(*owner), sign(*add), rank.label())
        }
        Op::PileBottom { rank, add } => format!("pile {} {}", sign(*add), rank.label()),
        Op::UnseenDiscard { delta } => format!("unseendiscard {delta:+}"),
        Op::ToMove => "tomove".to_string(),
        Op::Turn { delta } => format!("turn {delta:+}"),
        Op::Actions { delta } => format!("actions {delta:+}"),
        Op::Quiet { delta } => format!("quiet {delta:+}"),
        Op::Step { step, reveals, draws } => {
            let mut s = match step {
                Step::Apply(i) => format!("step apply {i}"),
                Step::EndTurn => "step end".to_string(),
            };
            for (id, r) in reveals {
                s.push_str(&format!(" reveal {}={}", id.0, r.label()));
            }
            for r in draws {
                s.push_str(&format!(" draw {}", r.label()));
            }
            s
        }
    }
}

fn parse_op(line: &str) -> Result<Op, String> {
    let words: Vec<&str> = line.split_whitespace().collect();
    let word = |i: usize| -> Result<&str, String> {
        words.get(i).copied().ok_or_else(|| "too few words".to_string())
    };
    let num = |i: usize| -> Result<i64, String> {
        let w = word(i)?;
        w.trim_start_matches('+').parse::<i64>().map_err(|_| format!("`{w}` is not a number"))
    };
    let card = |i: usize| -> Result<CardId, String> { Ok(CardId(num(i)? as u32)) };
    let rank = |w: &str| -> Result<Rank, String> {
        Rank::parse(w).ok_or_else(|| format!("`{w}` is not a rank"))
    };
    let maybe_rank = |w: &str| -> Result<Option<Rank>, String> {
        match w {
            "?" => Ok(None),
            w => rank(w).map(Some),
        }
    };
    let player = |w: &str| -> Result<Player, String> {
        match w {
            "p0" => Ok(Player::P0),
            "p1" => Ok(Player::P1),
            w => Err(format!("`{w}` is not p0 or p1")),
        }
    };
    let add = |w: &str| -> Result<bool, String> {
        match w {
            "+" => Ok(true),
            "-" => Ok(false),
            w => Err(format!("`{w}` is not + or -")),
        }
    };
    let lane = |i: usize| -> Result<usize, String> {
        let n = num(i)?;
        if n < 1 {
            return Err("lanes count from 1".into());
        }
        Ok(n as usize - 1)
    };
    Ok(match word(0)? {
        "place" => Op::Place {
            lane: lane(1)?,
            owner: player(word(2)?)?,
            face: match word(3)? {
                "up" => Face::Up,
                "down" => Face::Down,
                w => return Err(format!("`{w}` is not up or down")),
            },
            rank: maybe_rank(word(4)?)?,
        },
        "rank" => Op::SetRank { card: card(1)?, rank: rank(word(2)?)? },
        "flip" => Op::Flip { card: card(1)? },
        "damage" => Op::Damage { card: card(1)?, delta: num(2)? as i32 },
        "freeze" => Op::Freeze { card: card(1)? },
        "spent" => Op::Spent { card: card(1)? },
        "pair" => Op::Pair { card: card(1)? },
        "oppknows" => Op::OpponentKnows { card: card(1)? },
        "move" => Op::Move { card: card(1)?, lane: lane(2)? },
        "kill" => Op::Kill { card: card(1)?, rank: maybe_rank(word(2)?)? },
        "remove" => Op::Remove { card: card(1)? },
        "hand" => Op::Hand { add: add(word(1)?)?, rank: rank(word(2)?)? },
        "opphand" => Op::OpponentHand { delta: num(1)? as i32 },
        "discard" => Op::Discard {
            owner: player(word(1)?)?,
            add: add(word(2)?)?,
            rank: rank(word(3)?)?,
        },
        "pile" => Op::PileBottom { add: add(word(1)?)?, rank: rank(word(2)?)? },
        "unseendiscard" => Op::UnseenDiscard { delta: num(1)? as i32 },
        "tomove" => Op::ToMove,
        "turn" => Op::Turn { delta: num(1)? as i32 },
        "actions" => Op::Actions { delta: num(1)? as i32 },
        "quiet" => Op::Quiet { delta: num(1)? as i32 },
        "step" => {
            let (step, rest) = match word(1)? {
                "apply" => (Step::Apply(num(2)? as usize), 3),
                "end" => (Step::EndTurn, 2),
                w => return Err(format!("`{w}` is not apply or end")),
            };
            let mut reveals = Vec::new();
            let mut draws = Vec::new();
            let mut i = rest;
            while i < words.len() {
                match words[i] {
                    "reveal" => {
                        let (id, r) = word(i + 1)?
                            .split_once('=')
                            .ok_or("a reveal is id=rank")?;
                        let id = id.parse::<u32>().map_err(|_| format!("`{id}` is not a card id"))?;
                        reveals.push((CardId(id), rank(r)?));
                    }
                    "draw" => draws.push(rank(word(i + 1)?)?),
                    w => return Err(format!("unexpected `{w}`")),
                }
                i += 2;
            }
            Op::Step { step, reveals, draws }
        }
        w => return Err(format!("unknown op `{w}`")),
    })
}
