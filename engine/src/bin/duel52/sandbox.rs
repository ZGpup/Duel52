//! `duel52 sandbox` — enter a game being played somewhere else, and ask a model about it.
//!
//! The position and every rule about it live in `duel52_engine::sandbox`; this file is the
//! keyboard and the screen. The board on the left is `display::render_focus`, the same one
//! `play` draws, so a card looks the same here as it does in a game. The sidebar on the right
//! is every rank with how many copies are still unaccounted for, and under it the zones the
//! board does not show one card at a time: your hand, the discards, the pile.
//!
//! The flow for a game against someone online:
//!
//! 1. Enter your opening hand: pick a rank, put the cursor on `your hand`, press Enter.
//! 2. On your turn, `h` asks the model. `a` plays the move you chose through the engine, so
//!    its bookkeeping is exact; if it would show you a hidden card, you are asked what it is.
//! 3. On their turn, edit the board to match what they did, then `e` to end their turn,
//!    which draws your card — and asks which card it was.

use std::io::{self, Write};

use duel52_engine::display::{
    card_number, card_token, column_slots, describe_move, render_focus, Focus, TOKEN_WIDTH,
};
use duel52_engine::sandbox::{Face, Op, Question, Sandbox, Step};
use duel52_engine::{AgentSpec, CardId, GameState, Player, Rank};

use super::{escape_final, parse_options_from, read_byte, Advisor, RawMode};

const HELP: &str = "\
 move ←↑↓→ · Tab sidebar · pick a rank: A 2-9 0(=10) J Q K, ? unknown · Enter place/reveal · ⌫ drop pick
 card: f flip · + - damage · x kill · d delete · z freeze · s spent · p pair · m move lane · o opp knows it
 turn: t whose turn · [ ] actions · { } turn no. · ( ) quiet · h ask model · a apply a move · e end turn
 u undo · w save · q twice to quit";

pub fn cmd_sandbox(args: &[String]) -> Result<(), String> {
    let mut agent: Option<AgentSpec> = None;
    let mut load: Option<String> = None;
    let mut save: Option<String> = None;
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let value = |i: usize| args.get(i + 1).cloned().ok_or(format!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--agent" => agent = Some(AgentSpec::parse(&value(i)?)?),
            "--load" => load = Some(value(i)?),
            "--save" => save = Some(value(i)?),
            _ => {
                rest.push(args[i].clone());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    let agent = agent.ok_or(
        "sandbox needs --agent, the model to ask, e.g.\n  \
         --agent netmcts:models/duel52-base-az-32c24h.d52nn@8192",
    )?;
    let checkpoint = match &agent {
        AgentSpec::NetMcts { checkpoint, .. }
        | AgentSpec::NetPolicy { checkpoint }
        | AgentSpec::Rebel { checkpoint, .. } => checkpoint.clone(),
        other => return Err(format!("--agent must be a network, and `{}` is not one", other.name())),
    };
    // A loaded file brings its own rules, and a rule flag beside `--load` overrides them —
    // `--two-power discard` replays every 2 already in the file as a discard.
    let loaded = match &load {
        Some(path) => Some(std::fs::read_to_string(path).map_err(|e| format!("cannot read `{path}`: {e}"))?),
        None => None,
    };
    let base = match &loaded {
        Some(text) => Sandbox::config_in_text(text)?,
        None => duel52_engine::GameConfig::default(),
    };
    let opts = parse_options_from(&rest, &[&checkpoint], base)?;

    let sandbox = match &loaded {
        Some(text) => Sandbox::from_text(text, Some(opts.config))?,
        None => Sandbox::new(opts.config, opts.human)?,
    };
    let advisor = Advisor::new(&agent, opts.hint.unwrap_or(5), &sandbox.state().config, opts.seed)?;
    // A flag beside `--load` replaces the file's rules, which is how a game is replayed under
    // the right 2 — and also how a habitual `--config` would quietly undo that. So name every
    // rule that differs from the file. `encoding_slots` belongs to the model, not the game.
    let changed: Vec<String> = {
        let file: Vec<String> = base.to_config_string().lines().map(str::to_string).collect();
        opts.config
            .to_config_string()
            .lines()
            .filter(|l| !l.starts_with("encoding_slots") && !file.iter().any(|f| f == l))
            .map(str::to_string)
            .collect()
    };
    let message = match (&load, changed.is_empty()) {
        (Some(path), true) => format!("loaded {path}"),
        (Some(path), false) => format!(
            "loaded {path} — {RED}replayed under different rules from the file's:{RESET} {}",
            changed.join(", ")
        ),
        (None, _) => "Enter your hand: pick a rank, move to `your hand` (far right), press Enter.".to_string(),
    };
    let save = save.or(load).unwrap_or_else(|| "sandbox.txt".to_string());

    let raw = RawMode::enter().ok_or("sandbox needs an interactive terminal")?;
    print!("\x1b[2J\x1b[?25l");
    let mut editor = Editor {
        sandbox,
        advisor,
        agent: agent.name(),
        save,
        pane: Pane::Board,
        side_row: 0,
        col: 0,
        row: 0,
        pick: None,
        message,
        hint: None,
        mode: Mode::Edit,
        groups: Vec::new(),
        saved: String::new(),
    };
    // A fresh deal has nothing worth saving; a loaded file is already saved.
    editor.saved = editor.sandbox.to_text();
    let result = editor.run();
    print!("\x1b[?25h\n");
    io::stdout().flush().ok();
    drop(raw);
    result
}

// ================================================================== the editor ==

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pane {
    Sidebar,
    Board,
}

/// A rank chosen in the sidebar, waiting for somewhere to go. `None` inside is `?`.
type Pick = Option<Rank>;

enum Mode {
    Edit,
    /// Choosing which legal move to apply. `top` is the first row on screen.
    Moves { selected: usize, top: usize },
    /// A step is waiting on answers to what it would reveal.
    Ask {
        step: Step,
        reveals: Vec<(CardId, Rank)>,
        draws: Vec<Rank>,
        open: Vec<Question>,
    },
}

/// Something the cursor can sit on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Target {
    Card(CardId),
    NewCard { lane: usize, owner: Player },
    HandCard(usize),
    HandAdd,
    OpponentHand,
    DiscardCard { owner: Player, index: usize },
    DiscardAdd { owner: Player },
    /// The opponent's discards you never saw, as one item.
    DiscardUnseen,
    PileCard(usize),
    PileAdd,
}

enum Key {
    Up,
    Down,
    Left,
    Right,
    Enter,
    Tab,
    Back,
    Quit,
    Char(char),
}

struct Editor {
    sandbox: Sandbox,
    advisor: Advisor,
    agent: String,
    save: String,
    pane: Pane,
    side_row: usize,
    col: usize,
    row: usize,
    pick: Option<Pick>,
    message: String,
    hint: Option<String>,
    mode: Mode,
    /// How many ops each keypress made, newest last, so `u` takes back a keypress and not
    /// half of one.
    groups: Vec<usize>,
    /// The sandbox as last saved or loaded, so quitting can say whether anything would be
    /// lost. Compared as text, so an edit that is undone again counts as no change.
    saved: String,
}

impl Editor {
    fn me(&self) -> Player {
        self.sandbox.me()
    }

    fn state(&self) -> &GameState {
        self.sandbox.state()
    }

    fn run(&mut self) -> Result<(), String> {
        // `q` sits beside keys used constantly, so it only arms the quit, and the second
        // press has to come straight after. Ctrl-C and end of input still leave at once:
        // neither is a slip of the finger.
        let mut quit_armed = false;
        loop {
            self.draw();
            let key = read_key().map_err(|e| e.to_string())?;
            if matches!(key, Key::Quit) {
                return Ok(());
            }
            if matches!(self.mode, Mode::Edit) && matches!(key, Key::Char('q')) {
                if quit_armed {
                    return Ok(());
                }
                quit_armed = true;
                self.message = match self.sandbox.to_text() == self.saved {
                    true => "press q again to quit".into(),
                    false => format!(
                        "{RED}unsaved edits{RESET} — press q again to quit without saving, or w to save to {}",
                        self.save
                    ),
                };
                continue;
            }
            if quit_armed {
                quit_armed = false;
                self.message.clear();
            }
            let result = match self.mode {
                Mode::Edit => self.edit_key(key),
                Mode::Moves { .. } => self.moves_key(key),
                Mode::Ask { .. } => self.ask_key(key),
            };
            match result {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(e) => self.message = format!("✗ {e}"),
            }
        }
    }

    /// Apply an edit, and forget the model's opinion of a position that no longer exists.
    fn op(&mut self, op: Op) -> Result<(), String> {
        self.sandbox.apply(op)?;
        self.groups.push(1);
        self.hint = None;
        self.message.clear();
        Ok(())
    }

    /// Fold the last `n` ops into one, so a single `u` takes back everything one keypress
    /// did.
    fn group_last(&mut self, n: usize) {
        let k = self.groups.len().saturating_sub(n);
        let total: usize = self.groups.drain(k..).sum();
        self.groups.push(total);
    }

    /// Put the cursor on a card, wherever it is.
    fn focus_card(&mut self, id: CardId) {
        for (c, col) in self.columns().iter().enumerate() {
            if let Some(r) = col.iter().position(|&t| t == Target::Card(id)) {
                (self.col, self.row) = (c, r);
                return;
            }
        }
    }

    // ------------------------------------------------------------------ targets --

    /// The columns: one per lane, then the zones off the board.
    fn columns(&self) -> Vec<Vec<Target>> {
        let state = self.state();
        let (me, them) = (self.me(), self.me().other());
        let mut cols = Vec::new();
        for lane in 0..state.lanes.len() {
            let mut col: Vec<Target> = column_slots(state, lane, them, Some(me))
                .into_iter()
                .map(|slot| Target::Card(state.lanes[lane].side(them)[slot].id))
                .collect();
            col.push(Target::NewCard { lane, owner: them });
            col.push(Target::NewCard { lane, owner: me });
            col.extend(
                column_slots(state, lane, me, Some(me))
                    .into_iter()
                    .map(|slot| Target::Card(state.lanes[lane].side(me)[slot].id)),
            );
            cols.push(col);
        }
        let mut zones: Vec<Target> = (0..state.hands[me.idx()].len()).map(Target::HandCard).collect();
        zones.push(Target::HandAdd);
        zones.push(Target::OpponentHand);
        for owner in [me, them] {
            zones.extend((0..state.discards[owner.idx()].len()).map(|index| Target::DiscardCard { owner, index }));
            if owner == them && self.sandbox.unseen_discards() > 0 {
                zones.push(Target::DiscardUnseen);
            }
            zones.push(Target::DiscardAdd { owner });
        }
        let known = self.pile_known();
        zones.extend((0..known.len()).map(Target::PileCard));
        zones.push(Target::PileAdd);
        cols.push(zones);
        cols
    }

    fn target(&self) -> Target {
        let cols = self.columns();
        let col = &cols[self.col.min(cols.len() - 1)];
        col[self.row.min(col.len() - 1)]
    }

    /// Ranks you put on the bottom of the pile, top first.
    fn pile_known(&self) -> Vec<Rank> {
        let me = self.me();
        self.state()
            .pile(me)
            .entries()
            .filter(|(_, mask)| mask & me.bit() != 0)
            .map(|(r, _)| r)
            .collect()
    }

    fn describe(&self, target: Target) -> String {
        let state = self.state();
        let me = self.me();
        let whose = |p: Player| if p == me { "you" } else { "opponent" };
        match target {
            Target::Card(id) => {
                let (lane, side, slot) = state.locate(id).expect("targets are built from the board");
                let owner = Player::from_index(side);
                let card = &state.lanes[lane].sides[side][slot];
                let mut facts = vec![if card.face_up { "face-up" } else { "face-down" }.to_string()];
                if card.is_base {
                    facts.push("base".into());
                }
                if !card.rank_known_to(me) {
                    facts.push("you can't see it".into());
                }
                if card.known_to & me.other().bit() != 0 && !card.face_up && owner == me {
                    facts.push("opponent knows it".into());
                }
                if card.is_frozen(state.ply) {
                    facts.push("frozen".into());
                }
                if card.attacks_used >= card.attack_allowance {
                    facts.push("has attacked".into());
                }
                if card.pair_id.is_some() {
                    facts.push("paired".into());
                }
                format!(
                    "lane {} · {} · #{} {} · {}",
                    lane + 1,
                    whose(owner),
                    card_number(state, lane, owner, slot, Some(me)),
                    card_token(card, Some(me), &state.config),
                    facts.join(", ")
                )
            }
            Target::NewCard { lane, owner } => format!("lane {} · {} · new card", lane + 1, whose(owner)),
            Target::HandCard(i) => format!("your hand · {}", state.hands[me.idx()][i].label()),
            Target::HandAdd => "your hand · add a card".into(),
            Target::OpponentHand => format!("opponent's hand · {} cards (+ / - to change)", state.hands[me.other().idx()].len()),
            Target::DiscardCard { owner, index } => {
                format!("{} discard · {}", whose(owner), state.discards[owner.idx()][index].label())
            }
            Target::DiscardAdd { owner } if owner == me => "your discard · add a card".into(),
            Target::DiscardAdd { .. } => {
                "opponent discard · add a card (? for one you did not see go)".into()
            }
            Target::DiscardUnseen => format!(
                "opponent discard · {} you did not see (d takes one back)",
                self.sandbox.unseen_discards()
            ),
            Target::PileCard(i) => format!("pile · you bottomed a {}", self.pile_known()[i].label()),
            Target::PileAdd => "pile · a card you put on the bottom with a 2".into(),
        }
    }

    // ---------------------------------------------------------------- the keys --

    fn edit_key(&mut self, key: Key) -> Result<bool, String> {
        if self.pane == Pane::Sidebar {
            match key {
                Key::Up => self.side_row = self.side_row.saturating_sub(1),
                Key::Down => self.side_row = (self.side_row + 1).min(Rank::COUNT),
                Key::Enter | Key::Right => {
                    self.pick = Some(Rank::ALL.get(self.side_row).copied());
                    self.pane = Pane::Board;
                }
                Key::Tab | Key::Left => self.pane = Pane::Board,
                _ => return self.command(key),
            }
            return Ok(false);
        }
        match key {
            Key::Up => self.row = self.row.saturating_sub(1),
            Key::Down => self.row += 1,
            Key::Left => self.col = self.col.saturating_sub(1),
            Key::Right => self.col += 1,
            Key::Tab => self.pane = Pane::Sidebar,
            Key::Enter => self.place()?,
            _ => return self.command(key),
        }
        let cols = self.columns();
        self.col = self.col.min(cols.len() - 1);
        self.row = self.row.min(cols[self.col].len() - 1);
        Ok(false)
    }

    /// Everything that is not cursor movement, from either pane.
    fn command(&mut self, key: Key) -> Result<bool, String> {
        let Key::Char(c) = key else {
            if matches!(key, Key::Back) {
                self.pick = None;
            }
            return Ok(false);
        };
        if let Some(pick) = rank_key(c) {
            self.pick = Some(pick);
            self.side_row = pick.map(|r| r.index()).unwrap_or(Rank::COUNT);
            return Ok(false);
        }
        let target = self.target();
        let card = match target {
            Target::Card(id) => Some(id),
            _ => None,
        };
        let need_card = || card.ok_or_else(|| "put the cursor on a card first".to_string());
        match c {
            'f' => self.op(Op::Flip { card: need_card()? })?,
            '+' | '=' => match target {
                Target::OpponentHand => self.op(Op::OpponentHand { delta: 1 })?,
                _ => self.op(Op::Damage { card: need_card()?, delta: 1 })?,
            },
            '-' | '_' => match target {
                Target::OpponentHand => self.op(Op::OpponentHand { delta: -1 })?,
                _ => self.op(Op::Damage { card: need_card()?, delta: -1 })?,
            },
            'x' => {
                let id = need_card()?;
                let rank = self.pick.flatten();
                self.op(Op::Kill { card: id, rank })?;
            }
            'd' => match target {
                Target::Card(id) => self.op(Op::Remove { card: id })?,
                Target::HandCard(i) => {
                    let rank = self.state().hands[self.me().idx()][i];
                    self.op(Op::Hand { rank, add: false })?
                }
                Target::OpponentHand => self.op(Op::OpponentHand { delta: -1 })?,
                Target::DiscardUnseen => self.op(Op::UnseenDiscard { delta: -1 })?,
                Target::DiscardCard { owner, index } => {
                    let rank = self.state().discards[owner.idx()][index];
                    self.op(Op::Discard { owner, rank, add: false })?
                }
                Target::PileCard(i) => {
                    let rank = self.pile_known()[i];
                    self.op(Op::PileBottom { rank, add: false })?
                }
                _ => return Err("nothing here to delete".into()),
            },
            'z' => self.op(Op::Freeze { card: need_card()? })?,
            's' => self.op(Op::Spent { card: need_card()? })?,
            'p' => self.op(Op::Pair { card: need_card()? })?,
            'o' => self.op(Op::OpponentKnows { card: need_card()? })?,
            'm' => {
                let id = need_card()?;
                let (lane, _, _) = self.state().locate(id).expect("on the board");
                let lanes = self.state().lanes.len();
                self.op(Op::Move { card: id, lane: (lane + 1) % lanes })?;
                self.col = (lane + 1) % lanes;
            }
            't' => self.op(Op::ToMove)?,
            '[' => self.op(Op::Actions { delta: -1 })?,
            ']' => self.op(Op::Actions { delta: 1 })?,
            '{' => self.op(Op::Turn { delta: -1 })?,
            '}' => self.op(Op::Turn { delta: 1 })?,
            '(' => self.op(Op::Quiet { delta: -1 })?,
            ')' => self.op(Op::Quiet { delta: 1 })?,
            'u' => {
                // Ops replayed from a file have no groups, and undo one at a time.
                let n = self.groups.pop().unwrap_or(1);
                let undone = (0..n).filter(|_| self.sandbox.undo()).count();
                self.message = match undone {
                    0 => "nothing to undo".into(),
                    _ => "undone".into(),
                };
                self.hint = None;
            }
            'w' => {
                let text = self.sandbox.to_text();
                std::fs::write(&self.save, &text).map_err(|e| format!("cannot write `{}`: {e}", self.save))?;
                self.saved = text;
                self.message = format!("saved to {} — reopen with --load {}", self.save, self.save);
            }
            'h' => self.ask_model()?,
            'a' => {
                self.sandbox.ready()?;
                self.mode = Mode::Moves { selected: 0, top: 0 };
            }
            'e' => self.begin_step(Step::EndTurn)?,
            _ => {}
        }
        Ok(false)
    }

    /// Enter: put the picked rank where the cursor is.
    fn place(&mut self) -> Result<(), String> {
        let target = self.target();
        let Some(pick) = self.pick else {
            self.message = format!("{} — pick a rank first (sidebar, or press its key)", self.describe(target));
            return Ok(());
        };
        let me = self.me();
        let rank = || {
            pick.ok_or_else(|| {
                "`?` only goes on an opponent's face-down card, their hand, or their discard".to_string()
            })
        };
        match target {
            Target::Card(id) => self.op(Op::SetRank { card: id, rank: rank()? })?,
            Target::NewCard { lane, owner } => {
                // Yours are played face-down from hand; theirs is face-down if you cannot
                // see it, and face-up if you can — a peek is a reveal on a placed `?`.
                let face = match (owner == me, pick) {
                    (true, _) | (false, None) => Face::Down,
                    (false, Some(_)) => Face::Up,
                };
                self.op(Op::Place { lane, owner, face, rank: pick })?;
                let id = self.state().lanes[lane].side(owner).last().expect("just placed").id;
                // A new card on their side was played from their hand, whether it is still
                // face-down or they have flipped it since: base cards are already on the
                // board. Saying so here keeps the pile count honest without a second
                // keypress to forget.
                let them = self.me().other();
                if owner == them && !self.state().hands[them.idx()].is_empty() {
                    self.op(Op::OpponentHand { delta: -1 })?;
                    self.group_last(2);
                    self.message = "placed, and one card taken from their hand (u undoes both)".into();
                }
                self.focus_card(id);
            }
            Target::HandCard(_) | Target::HandAdd => self.op(Op::Hand { rank: rank()?, add: true })?,
            Target::OpponentHand => self.op(Op::OpponentHand { delta: 1 })?,
            Target::DiscardUnseen => self.op(Op::UnseenDiscard { delta: 1 })?,
            Target::DiscardCard { owner, .. } | Target::DiscardAdd { owner }
                if pick.is_none() && owner != me =>
            {
                self.op(Op::UnseenDiscard { delta: 1 })?
            }
            Target::DiscardCard { owner, .. } | Target::DiscardAdd { owner } => {
                self.op(Op::Discard { owner, rank: rank()?, add: true })?
            }
            Target::PileCard(_) | Target::PileAdd => self.op(Op::PileBottom { rank: rank()?, add: true })?,
        }
        Ok(())
    }

    fn ask_model(&mut self) -> Result<(), String> {
        self.sandbox.ready()?;
        self.message = format!("{} is thinking…", self.agent);
        self.draw();
        let legal = self.state().legal_actions();
        let state = self.state().clone();
        let hint = self.advisor.advise(&state, &legal, Some(self.me()));
        self.hint = Some(hint.render());
        self.message.clear();
        Ok(())
    }

    fn moves_key(&mut self, key: Key) -> Result<bool, String> {
        let last = self.state().legal_actions().len().saturating_sub(1);
        let Mode::Moves { selected, .. } = &mut self.mode else { unreachable!() };
        match key {
            Key::Up => *selected = selected.saturating_sub(1),
            Key::Down => *selected = (*selected + 1).min(last),
            Key::Back | Key::Left | Key::Char('q') => self.mode = Mode::Edit,
            Key::Enter | Key::Right => {
                let index = *selected;
                self.mode = Mode::Edit;
                self.begin_step(Step::Apply(index))?;
            }
            _ => {}
        }
        // Keep the selection inside the window `draw` shows.
        if let Mode::Moves { selected, top } = &mut self.mode {
            if *selected < *top {
                *top = *selected;
            } else if *selected >= *top + MOVE_ROWS {
                *top = *selected + 1 - MOVE_ROWS;
            }
        }
        Ok(false)
    }

    /// Start an engine step: ask whatever it would reveal, or commit it if nothing.
    fn begin_step(&mut self, step: Step) -> Result<(), String> {
        let open = self.sandbox.questions(step, &[], &[])?;
        self.mode = Mode::Ask { step, reveals: Vec::new(), draws: Vec::new(), open };
        self.settle_step()
    }

    fn settle_step(&mut self) -> Result<(), String> {
        let Mode::Ask { step, reveals, draws, open } = &self.mode else { return Ok(()) };
        if !open.is_empty() {
            return Ok(());
        }
        let step = *step;
        let op = Op::Step { step, reveals: reveals.clone(), draws: draws.clone() };
        self.mode = Mode::Edit;
        self.op(op)?;
        self.message = match step {
            Step::EndTurn => "turn ended".into(),
            Step::Apply(_) => "move applied — now make it in the real game".into(),
        };
        Ok(())
    }

    fn ask_key(&mut self, key: Key) -> Result<bool, String> {
        let answer = match key {
            Key::Back | Key::Char('q') => {
                self.mode = Mode::Edit;
                self.message = "move cancelled".into();
                return Ok(false);
            }
            Key::Char(c) => match rank_key(c) {
                Some(Some(rank)) => rank,
                _ => return Ok(false),
            },
            _ => return Ok(false),
        };
        let Mode::Ask { step, mut reveals, mut draws, mut open } = std::mem::replace(&mut self.mode, Mode::Edit)
        else {
            unreachable!()
        };
        match open.remove(0) {
            Question::Card(id) => reveals.push((id, answer)),
            Question::Draw { .. } => draws.push(answer),
        }
        if open.is_empty() {
            // An answer can open a question of its own: a revealed 2 draws a card.
            open = self.sandbox.questions(step, &reveals, &draws)?;
        }
        self.mode = Mode::Ask { step, reveals, draws, open };
        self.settle_step()?;
        Ok(false)
    }

    // ---------------------------------------------------------------- the screen --

    fn draw(&self) {
        let state = self.state();
        let me = self.me();
        let mut focus = Focus::none();
        let target = self.target();
        match &self.mode {
            Mode::Ask { open, .. } => {
                if let Some(Question::Card(id)) = open.first() {
                    focus.card(*id);
                }
            }
            _ => match target {
                Target::Card(id) if self.pane == Pane::Board && self.col < state.lanes.len() => focus.card(id),
                Target::NewCard { lane, .. } if self.pane == Pane::Board => focus.lane(lane),
                _ => {}
            },
        }

        let mut left: Vec<String> = render_focus(state, Some(me), &focus).lines().map(str::to_string).collect();
        // A new-card slot has no card to light up, and the lane heading alone does not say
        // whose side it is on. So draw the slot itself: a row just above the front line for
        // theirs, just below it for yours, in the board's own grid.
        if let (Target::NewCard { lane, owner }, Pane::Board, Mode::Edit) = (target, self.pane, &self.mode) {
            if let Some(front) = left.iter().position(|l| l.contains('╪')) {
                let cell = TOKEN_WIDTH + 4;
                let row = (0..state.lanes.len())
                    .map(|l| match l == lane {
                        true => format!("{RED}{:<cell$}{RESET}", "  + here"),
                        false => " ".repeat(cell),
                    })
                    .collect::<Vec<_>>()
                    .join("│");
                let at = if owner == me { front + 1 } else { front };
                left.insert(at, format!("  {row}"));
            }
        }
        let right = self.sidebar(target);
        let width = left.iter().map(|l| visible(l)).max().unwrap_or(0) + 4;

        let mut frame = format!(
            " SANDBOX · you are {me} · {} · {}\n",
            self.agent,
            state.config.rules_label()
        );
        for i in 0..left.len().max(right.len()) {
            let l = left.get(i).map(String::as_str).unwrap_or("");
            let pad = " ".repeat(width.saturating_sub(visible(l)));
            frame.push_str(&format!("{l}{pad}{}\n", right.get(i).map(String::as_str).unwrap_or("")));
        }

        frame.push_str(&format!(
            " ▶ {}   actions left {}{}\n",
            match self.pane {
                Pane::Board => self.describe(target),
                Pane::Sidebar => "sidebar · ↑↓ choose a rank, Enter picks it".to_string(),
            },
            state.actions_remaining,
            if state.pending.is_empty() { "" } else { " · a move is mid-resolution: press a" },
        ));
        frame.push_str(&format!(
            " holding: {}\n",
            match self.pick {
                None => "nothing".to_string(),
                Some(None) => "? (an unseen card)".to_string(),
                Some(Some(r)) => r.label().to_string(),
            }
        ));
        for p in self.sandbox.problems().iter().take(3) {
            frame.push_str(&format!(" {RED}! {p}{RESET}\n"));
        }
        if !self.message.is_empty() {
            frame.push_str(&format!(" {}\n", self.message));
        }

        match &self.mode {
            Mode::Edit => {
                if let Some(hint) = &self.hint {
                    frame.push_str(hint);
                }
                frame.push('\n');
                frame.push_str(HELP);
            }
            Mode::Moves { selected, top } => {
                let legal = state.legal_actions();
                frame.push_str(" Apply which move? ↑↓ choose · Enter apply · ⌫ cancel\n");
                for (i, action) in legal.iter().enumerate().skip(*top).take(MOVE_ROWS) {
                    let line = format!("{:>3}. {}", i + 1, describe_move(state, *action, Some(me)));
                    match i == *selected {
                        true => frame.push_str(&format!(" {RED}▶ {line}{RESET}\n")),
                        false => frame.push_str(&format!("   {line}\n")),
                    }
                }
                if legal.len() > top + MOVE_ROWS {
                    frame.push_str(&format!("   … {} more\n", legal.len() - top - MOVE_ROWS));
                }
            }
            Mode::Ask { open, .. } => {
                let question = match open.first() {
                    Some(Question::Card(id)) => {
                        format!("This move shows you {}. What is it in the real game?", self.describe(Target::Card(*id)))
                    }
                    Some(Question::Draw { .. }) => "This move draws you a card. Which card did you draw?".to_string(),
                    None => String::new(),
                };
                frame.push_str(&format!(" {RED}? {question}{RESET}\n   press its rank: A 2-9 0(=10) J Q K · ⌫ cancel the move\n"));
            }
        }

        // Home and overwrite, clearing each line's tail, as `play` does: no flicker.
        let frame = format!("\x1b[H{}\x1b[K\x1b[J", frame.replace('\n', "\x1b[K\n"));
        print!("{frame}");
        io::stdout().flush().ok();
    }

    /// The right-hand column: the ranks, then the zones.
    fn sidebar(&self, target: Target) -> Vec<String> {
        let state = self.state();
        let me = self.me();
        let left = self.sandbox.unaccounted();
        let split = left.len() == 2;
        let mut out = vec![
            String::new(),
            match split {
                true => " CARDS   yours  theirs".to_string(),
                false => " CARDS   unaccounted".to_string(),
            },
        ];
        for row in 0..=Rank::COUNT {
            let label = Rank::ALL.get(row).map(|r| r.label()).unwrap_or("?");
            let counts = match Rank::ALL.get(row) {
                Some(r) => left.iter().map(|pool| format!("{:>5}", pool[r.index()])).collect::<Vec<_>>().join("  "),
                None => "  unseen".to_string(),
            };
            let picked = self.pick == Some(Rank::ALL.get(row).copied());
            let cursor = self.pane == Pane::Sidebar && self.side_row == row;
            let text = format!("{} {label:<3}{counts}", if picked { "*" } else { " " });
            out.push(match cursor {
                true => format!(" {RED}▶{text}{RESET}"),
                false => format!("  {text}"),
            });
        }
        out.push(String::new());

        // The zones: each item is a cursor target in the last column.
        let on = |t: Target| self.pane == Pane::Board && self.col == state.lanes.len() && t == target;
        let item = |t: Target, text: String| match on(t) {
            true => format!("{RED}[{text}]{RESET}"),
            false => text,
        };
        let hand: Vec<String> = state.hands[me.idx()]
            .iter()
            .enumerate()
            .map(|(i, r)| item(Target::HandCard(i), r.label().to_string()))
            .chain([item(Target::HandAdd, "+".into())])
            .collect();
        out.push(format!(" your hand  {}", hand.join(" ")));
        out.push(format!(
            " their hand {}",
            item(Target::OpponentHand, format!("{} cards", state.hands[me.other().idx()].len()))
        ));
        for (owner, name) in [(me, "your discard "), (me.other(), "their discard")] {
            let cards: Vec<String> = state.discards[owner.idx()]
                .iter()
                .enumerate()
                .map(|(index, r)| item(Target::DiscardCard { owner, index }, r.label().to_string()))
                .chain(match (owner != me, self.sandbox.unseen_discards()) {
                    (true, n) if n > 0 => Some(item(Target::DiscardUnseen, format!("?×{n}"))),
                    _ => None,
                })
                .chain([item(Target::DiscardAdd { owner }, "+".into())])
                .collect();
            out.push(format!(" {name} {}", cards.join(" ")));
        }
        let bottom: Vec<String> = self
            .pile_known()
            .iter()
            .enumerate()
            .map(|(i, r)| item(Target::PileCard(i), r.label().to_string()))
            .chain([item(Target::PileAdd, "+".into())])
            .collect();
        out.push(format!(
            " pile {} (derived — check it) · you bottomed {}",
            state.pile(me).len(),
            bottom.join(" ")
        ));
        out
    }
}

/// How many legal moves the apply menu shows at once.
const MOVE_ROWS: usize = 14;

const RED: &str = "\x1b[1;31m";
const RESET: &str = "\x1b[0m";

/// A rank key: `Some(Some(rank))`, `Some(None)` for `?`, `None` for anything else. Upper
/// case for the letters, so the lower-case ones stay free for commands.
fn rank_key(c: char) -> Option<Pick> {
    match c {
        '?' => Some(None),
        '1' | 'A' => Some(Some(Rank::ACE)),
        '0' | 'T' => Some(Some(Rank::TEN)),
        '2'..='9' | 'J' | 'Q' | 'K' => Rank::parse(&c.to_string()).map(Some),
        _ => None,
    }
}

/// Columns a string takes on screen: its characters, less the colour codes.
fn visible(s: &str) -> usize {
    let mut n = 0;
    let mut escape = false;
    for c in s.chars() {
        match (escape, c) {
            (false, '\x1b') => escape = true,
            (true, 'm') => escape = false,
            (true, _) => {}
            (false, _) => n += 1,
        }
    }
    n
}

fn read_key() -> io::Result<Key> {
    let Some(byte) = read_byte()? else {
        return Ok(Key::Quit);
    };
    Ok(match byte {
        b'\r' | b'\n' => Key::Enter,
        b'\t' => Key::Tab,
        0x7f | 0x08 => Key::Back,
        0x03 | 0x04 => Key::Quit,
        0x1b => match read_byte()? {
            Some(b'[') | Some(b'O') => match escape_final()? {
                Some(b'A') => Key::Up,
                Some(b'B') => Key::Down,
                Some(b'C') => Key::Right,
                Some(b'D') => Key::Left,
                Some(b'Z') => Key::Tab,
                _ => Key::Char('\0'),
            },
            _ => Key::Char('\0'),
        },
        b if b.is_ascii_graphic() || b == b' ' => Key::Char(b as char),
        _ => Key::Char('\0'),
    })
}
