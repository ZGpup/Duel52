//! PyO3 bindings for the Duel 52 engine.
//!
//! `CLAUDE.md`: "The Rust engine is the sole authority on legality. Never reimplement rules
//! logic in Python — call the engine. Python does training and analysis only." These
//! bindings are the seam that makes that possible, and they deliberately expose **no** way
//! to construct or mutate a position by hand: a `Game` can only be dealt from a config and
//! a seed, and only advanced by applying an action the engine itself declared legal.
//!
//! Imported from Python as `duel52._engine`, and re-exported by the `duel52` package.
//!
//! ```python
//! from duel52 import Game
//!
//! g = Game(variant="split", seed=42)
//! while not g.is_over:
//!     actions = g.legal_actions()
//!     g.apply_index(0)          # or g.apply(actions[i])
//! print(g.outcome, g.value_for("p0"))
//! ```

use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use duel52_engine::action::Side;
use duel52_engine::config::{GameConfig, TwoPower, Variant};
use duel52_engine::display;
use duel52_engine::encode;
use duel52_engine::outcome::{DrawReason, Outcome};
use duel52_engine::player::Player;
use duel52_engine::rank::Rank;
use duel52_engine::state::GameState;
// `Agent` is not imported: `AgentSpec::build` hands back a `Box<dyn Agent>`, and calling a
// trait object's own method does not need the trait in scope.
use duel52_engine::{Action, AgentSpec, Rng};

// ============================================================ small conversions ==

fn parse_player(s: &str) -> PyResult<Player> {
    match s.trim().to_ascii_lowercase().as_str() {
        "p0" | "0" | "first" => Ok(Player::P0),
        "p1" | "1" | "second" => Ok(Player::P1),
        other => Err(PyValueError::new_err(format!(
            "expected 'p0' or 'p1', got {other:?}"
        ))),
    }
}

fn player_name(p: Player) -> &'static str {
    match p {
        Player::P0 => "p0",
        Player::P1 => "p1",
    }
}

fn outcome_name(o: Outcome) -> String {
    match o {
        Outcome::Ongoing => "ongoing".to_string(),
        Outcome::Win(p) => format!("{}_wins", player_name(p)),
        Outcome::Draw(DrawReason::Stalemate) => "draw_stalemate".to_string(),
        Outcome::Draw(DrawReason::MutualLaneWin) => "draw_mutual_lane_win".to_string(),
        Outcome::Draw(DrawReason::PlyLimit) => "draw_ply_limit".to_string(),
    }
}

/// Turn an [`Action`] into a plain Python dict.
///
/// The `kind` key names the action; the rest of the keys are its arguments. Slot indices
/// are positions in the lane's card list *as of right now* and are invalidated by anything
/// that removes a card, so always re-read `legal_actions()` after applying.
fn action_to_dict<'py>(py: Python<'py>, action: Action) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match action {
        Action::Play { rank, lane } => {
            d.set_item("kind", "play")?;
            d.set_item("rank", rank.index())?;
            d.set_item("lane", lane)?;
        }
        Action::Flip { lane, slot } => {
            d.set_item("kind", "flip")?;
            d.set_item("lane", lane)?;
            d.set_item("slot", slot)?;
        }
        Action::Attack {
            lane,
            attacker,
            target,
        } => {
            d.set_item("kind", "attack")?;
            d.set_item("lane", lane)?;
            d.set_item("attacker", attacker)?;
            d.set_item("target", target)?;
        }
        Action::DeclarePair {
            lane,
            slot_a,
            slot_b,
        } => {
            d.set_item("kind", "pair")?;
            d.set_item("lane", lane)?;
            d.set_item("slot_a", slot_a)?;
            d.set_item("slot_b", slot_b)?;
        }
        Action::Peek { side, lane, slot } => {
            d.set_item("kind", "peek")?;
            d.set_item(
                "side",
                match side {
                    Side::Mine => "mine",
                    Side::Theirs => "theirs",
                },
            )?;
            d.set_item("lane", lane)?;
            d.set_item("slot", slot)?;
        }
        Action::ResolveNext { lane, slot } => {
            d.set_item("kind", "resolve_next")?;
            d.set_item("lane", lane)?;
            d.set_item("slot", slot)?;
        }
        Action::MoveHere { lane, slot } => {
            d.set_item("kind", "move_here")?;
            d.set_item("lane", lane)?;
            d.set_item("slot", slot)?;
        }
        Action::GiveBack { rank } => {
            d.set_item("kind", "give_back")?;
            d.set_item("rank", rank.index())?;
        }
        Action::SplitTarget { slot } => {
            d.set_item("kind", "split_target")?;
            d.set_item("slot", slot)?;
        }
        // The encoder reserve (`MODULAR_RULES.md` §7).
        Action::ChooseLane { side, lane } => {
            d.set_item("kind", "choose_lane")?;
            d.set_item(
                "side",
                match side {
                    Side::Mine => "mine",
                    Side::Theirs => "theirs",
                },
            )?;
            d.set_item("lane", lane)?;
        }
        Action::ChooseOption { option } => {
            d.set_item("kind", "choose_option")?;
            d.set_item("option", option)?;
        }
    }
    Ok(d)
}

/// Read a required key out of an action dict, with a message that names the missing key
/// rather than raising a bare `KeyError`.
fn get<'py, T>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<T>
where
    // `for<'a>`: the extracted value must not borrow from the temporary `Bound` below, so
    // it has to be extractable from a borrow of any lifetime. Every type used here is
    // owned (integers, String), which satisfies that.
    T: for<'a> FromPyObject<'a, 'py, Error = PyErr>,
{
    let item = d
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("action dict is missing key {key:?}")))?;
    item.extract()
}

fn rank_from(index: usize) -> PyResult<Rank> {
    Rank::try_from_index(index)
        .ok_or_else(|| PyValueError::new_err(format!("rank index {index} is out of range 0..13")))
}

/// Inverse of [`action_to_dict`].
fn action_from_dict(d: &Bound<'_, PyDict>) -> PyResult<Action> {
    let kind: String = get(d, "kind")?;
    Ok(match kind.as_str() {
        "play" => Action::Play {
            rank: rank_from(get(d, "rank")?)?,
            lane: get(d, "lane")?,
        },
        "flip" => Action::Flip {
            lane: get(d, "lane")?,
            slot: get(d, "slot")?,
        },
        "attack" => Action::Attack {
            lane: get(d, "lane")?,
            attacker: get(d, "attacker")?,
            target: get(d, "target")?,
        },
        "pair" => Action::DeclarePair {
            lane: get(d, "lane")?,
            slot_a: get(d, "slot_a")?,
            slot_b: get(d, "slot_b")?,
        },
        "peek" => {
            let side: String = get(d, "side")?;
            Action::Peek {
                side: match side.as_str() {
                    "mine" => Side::Mine,
                    "theirs" => Side::Theirs,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "peek side must be 'mine' or 'theirs', got {other:?}"
                        )))
                    }
                },
                lane: get(d, "lane")?,
                slot: get(d, "slot")?,
            }
        }
        "resolve_next" => Action::ResolveNext {
            lane: get(d, "lane")?,
            slot: get(d, "slot")?,
        },
        "move_here" => Action::MoveHere {
            lane: get(d, "lane")?,
            slot: get(d, "slot")?,
        },
        "give_back" => Action::GiveBack {
            rank: rank_from(get(d, "rank")?)?,
        },
        "split_target" => Action::SplitTarget {
            slot: get(d, "slot")?,
        },
        // The encoder reserve (`MODULAR_RULES.md` §7).
        "choose_lane" => {
            let side: String = get(d, "side")?;
            Action::ChooseLane {
                side: match side.as_str() {
                    "mine" => Side::Mine,
                    "theirs" => Side::Theirs,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "choose_lane side must be 'mine' or 'theirs', got {other:?}"
                        )))
                    }
                },
                lane: get(d, "lane")?,
            }
        }
        "choose_option" => Action::ChooseOption {
            option: get(d, "option")?,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown action kind {other:?}"
            )))
        }
    })
}

// ==================================================================== the Game ==

/// A Duel 52 position.
///
/// Deal one with `Game(variant=..., seed=...)`, read `legal_actions()`, and advance it with
/// `apply()` or `apply_index()`. `clone()` is cheap enough for search — a position is a few
/// hundred bytes (`DESIGN.md` §1).
// `skip_from_py_object`: a Game is only ever *returned* to Python, never accepted as an
// argument, so it needs no FromPyObject impl. Opting out silences PyO3's deprecation
// warning about the automatic impl for Clone types.
#[pyclass(name = "Game", module = "duel52._engine", skip_from_py_object)]
#[derive(Clone)]
pub struct PyGame {
    state: GameState,
}

#[pymethods]
impl PyGame {
    /// Deal a new game.
    ///
    /// `variant` is `"base"`, `"split"` (the project default), or `"mirrored"`.
    /// `two_power` is `"bottom"` (the house rule, default) or `"discard"`
    /// (rules-as-written). The same `seed` and settings always produce the same game.
    ///
    /// `encoding_slots` changes nothing about the game — it is the tensor bound, and it is
    /// here because it is what fixes `obs_dim`: analysing a checkpoint trained at 21
    /// (`FINDINGS.md` F3.1, and every Phase 4 run) through a `Game` built at the default 16
    /// would hand the network an observation of the wrong width.
    ///
    /// `rules_file` names a `configs/rules/*.toml` and takes the place of `variant`, exactly
    /// as `--config` does on the CLI. Passing both is an error.
    #[new]
    #[pyo3(signature = (variant=None, seed=0, two_power=None, stalemate_quiet_plies=None, encoding_slots=None, rules_file=None))]
    fn new(
        variant: Option<&str>,
        seed: u64,
        two_power: Option<&str>,
        stalemate_quiet_plies: Option<u32>,
        encoding_slots: Option<usize>,
        rules_file: Option<&str>,
    ) -> PyResult<PyGame> {
        let mut config = match (variant, rules_file) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "pass variant or rules_file, not both: the rules file names its own variant",
                ))
            }
            (_, Some(path)) => GameConfig::from_config_file(std::path::Path::new(path))
                .map_err(PyValueError::new_err)?,
            (v, None) => {
                let variant = v.unwrap_or("split");
                let v = Variant::parse(variant).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "unknown variant {variant:?} (expected base, split or mirrored)"
                    ))
                })?;
                GameConfig::preset(v)
            }
        };
        if let Some(tp) = two_power {
            config.two_power = TwoPower::parse(tp).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unknown two_power {tp:?} (expected bottom or discard)"
                ))
            })?;
        }
        if let Some(n) = stalemate_quiet_plies {
            config.stalemate_quiet_plies = n;
        }
        if let Some(n) = encoding_slots {
            config.encoding_slots = n;
        }
        config
            .validate()
            .map_err(|e| PyValueError::new_err(format!("invalid config: {e}")))?;
        Ok(PyGame {
            state: GameState::new(config, seed),
        })
    }

    /// An independent copy. Search should clone rather than undo — there is no undo.
    fn clone_state(&self) -> PyGame {
        self.clone()
    }

    fn __copy__(&self) -> PyGame {
        self.clone()
    }

    #[pyo3(signature = (_memo=None))]
    fn __deepcopy__(&self, _memo: Option<Bound<'_, PyDict>>) -> PyGame {
        self.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "<Game {} ply={} to_move={} phase={} outcome={}>",
            self.state.config.summary(),
            self.state.ply,
            player_name(self.state.to_move),
            self.state.phase(),
            outcome_name(self.state.outcome),
        )
    }

    // ---------------------------------------------------------------- properties --

    #[getter]
    fn seed(&self) -> u64 {
        self.state.seed
    }
    #[getter]
    fn variant(&self) -> String {
        self.state.config.variant.label().to_string()
    }
    #[getter]
    fn two_power(&self) -> String {
        self.state.config.two_power.label().to_string()
    }
    #[getter]
    fn ply(&self) -> u32 {
        self.state.ply
    }
    #[getter]
    fn to_move(&self) -> String {
        player_name(self.state.to_move).to_string()
    }
    #[getter]
    fn actions_remaining(&self) -> u32 {
        self.state.actions_remaining
    }
    /// `"main"` for a normal action, otherwise the sub-decision a power has opened.
    #[getter]
    fn phase(&self) -> String {
        format!("{}", self.state.phase())
    }
    /// True once every draw pile is empty — the gate on base cards, on the 5/7/Q reaching
    /// base cards, and on lane wins (`game_rules.md` §3, §7).
    #[getter]
    fn base_unlocked(&self) -> bool {
        self.state.base_unlocked
    }
    #[getter]
    fn quiet_plies(&self) -> u32 {
        self.state.quiet_plies
    }
    #[getter]
    fn is_over(&self) -> bool {
        self.state.outcome.is_over()
    }
    /// `"ongoing"`, `"p0_wins"`, `"p1_wins"`, `"draw_stalemate"`,
    /// `"draw_mutual_lane_win"`, or `"draw_ply_limit"`.
    #[getter]
    fn outcome(&self) -> String {
        outcome_name(self.state.outcome)
    }

    /// Zero-sum value from a player's point of view: 1.0 win, 0.5 draw, 0.0 loss.
    fn value_for(&self, player: &str) -> PyResult<f32> {
        Ok(self.state.outcome.value_for(parse_player(player)?))
    }

    fn lanes_won(&self, player: &str) -> PyResult<usize> {
        Ok(self.state.lanes_won_by(parse_player(player)?))
    }

    fn hand_size(&self, player: &str) -> PyResult<usize> {
        Ok(self.state.hand(parse_player(player)?).len())
    }

    /// The player's own hand, as 13 per-rank counts. This is private information — do not
    /// hand it to an agent playing the other side.
    fn hand_counts(&self, player: &str) -> PyResult<Vec<u8>> {
        Ok(self.state.hand_counts(parse_player(player)?).to_vec())
    }

    fn pile_size(&self, player: &str) -> PyResult<usize> {
        Ok(self.state.pile(parse_player(player)?).len())
    }

    /// The discard pile — public to both players (`game_rules.md` §5).
    fn discard_counts(&self, player: &str) -> PyResult<Vec<u8>> {
        let p = parse_player(player)?;
        Ok(duel52_engine::rank_counts(&self.state.discards[p.idx()]).to_vec())
    }

    // ------------------------------------------------------------------- actions --

    /// Every legal action right now, as a list of dicts. Empty exactly when the game is
    /// over.
    fn legal_actions<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.state
            .legal_actions()
            .into_iter()
            .map(|a| action_to_dict(py, a))
            .collect()
    }

    /// The same list, rendered in plain language from `observer`'s point of view. Useful
    /// for debugging and for logging a game a human has to read.
    #[pyo3(signature = (observer=None))]
    fn legal_action_descriptions(&self, observer: Option<&str>) -> PyResult<Vec<String>> {
        let obs = match observer {
            Some(s) => Some(parse_player(s)?),
            None => None,
        };
        Ok(self
            .state
            .legal_actions()
            .into_iter()
            .map(|a| display::describe_action(&self.state, a, obs))
            .collect())
    }

    fn legal_action_count(&self) -> usize {
        self.state.legal_actions().len()
    }

    /// Apply the `index`-th action from `legal_actions()`. The fast path for search.
    fn apply_index(&mut self, index: usize) -> PyResult<()> {
        let legal = self.state.legal_actions();
        let action = *legal
            .get(index)
            .ok_or_else(|| PyIndexError::new_err(format!(
                "action index {index} out of range (0..{})",
                legal.len()
            )))?;
        self.state.apply_trusted(action);
        Ok(())
    }

    /// Apply an action dict. Rejected with a `RuntimeError` if it is not legal.
    fn apply(&mut self, action: &Bound<'_, PyDict>) -> PyResult<()> {
        let a = action_from_dict(action)?;
        self.state
            .apply(a)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    // -------------------------------------------------------------- observations --

    /// The board, hands and scalars as `observer` is entitled to see them
    /// (`game_rules.md` §5). This is the raw material for `DESIGN.md` §5's encoder; it
    /// deliberately stops short of producing a float tensor, which is a Phase 3 decision.
    ///
    /// Cards whose rank the observer may not know report `rank: None` and `rank_known:
    /// False`. Base cards are unknown to **both** players, their owner included.
    fn observation<'py>(&self, py: Python<'py>, observer: &str) -> PyResult<Bound<'py, PyDict>> {
        let me = parse_player(observer)?;
        let them = me.other();
        let s = &self.state;
        let out = PyDict::new(py);

        out.set_item("observer", player_name(me))?;
        out.set_item("to_move", player_name(s.to_move))?;
        out.set_item("is_mine_to_move", s.to_move == me)?;
        out.set_item("ply", s.ply)?;
        out.set_item("phase", format!("{}", s.phase()))?;
        out.set_item("actions_remaining", s.actions_remaining)?;
        out.set_item("base_unlocked", s.base_unlocked)?;
        out.set_item("quiet_plies", s.quiet_plies)?;
        out.set_item("stalemate_quiet_plies", s.config.stalemate_quiet_plies)?;
        out.set_item("is_over", s.outcome.is_over())?;
        out.set_item("outcome", outcome_name(s.outcome))?;
        // Which *seat* the observer holds. P0 moves first and takes only two actions on the
        // opening turn (`game_rules.md` §2), so the seat is a real asymmetry and the encoder
        // wants it. This used to be `first_player = (to_move == P0)`, which was a mislabelled
        // duplicate of `to_move` and told an observer nothing about itself; nothing consumed
        // it, so it was corrected rather than kept alongside.
        out.set_item("observer_is_first_player", me == Player::P0)?;

        out.set_item("hand", s.hand_counts(me).to_vec())?;
        out.set_item("hand_size", s.hand(me).len())?;
        out.set_item("opponent_hand_size", s.hand(them).len())?;
        out.set_item("my_pile_size", s.pile(me).len())?;
        out.set_item("opponent_pile_size", s.pile(them).len())?;
        out.set_item("shared_pile", s.shared_pile())?;
        out.set_item(
            "my_discard",
            duel52_engine::rank_counts(&s.discards[me.idx()]).to_vec(),
        )?;
        out.set_item(
            "opponent_discard",
            duel52_engine::rank_counts(&s.discards[them.idx()]).to_vec(),
        )?;

        // The removed pool. `game_rules.md` §2: normally hidden from everyone and never
        // fully resolvable. §9b is the exception — there it is public.
        out.set_item("removed_size", s.all_removed().count())?;
        out.set_item("removed_revealed", s.removed_revealed)?;
        if s.removed_revealed {
            out.set_item(
                "removed_counts",
                duel52_engine::rank_counts(&s.removed[me.idx()]).to_vec(),
            )?;
        } else {
            out.set_item("removed_counts", py.None())?;
        }

        // Belief: how many of each rank this observer cannot place. `DESIGN.md` §5, and the
        // same bag `determinize` deals from, so the encoder and the sampler cannot disagree
        // about what is unknown. §2: outside the mirrored variant these never reach zero.
        out.set_item("unseen_counts", s.unseen_counts(me).to_vec())?;

        // Private knowledge from the 2's scry (§10a): what this observer put on the bottom
        // of a pile, bottom-most first.
        let bottom = PyDict::new(py);
        for owner in Player::BOTH {
            let idx = s.pile_index(owner);
            let known: Vec<Option<usize>> = s.piles[idx]
                .known_from_bottom(me)
                .into_iter()
                .map(|k| k.map(|r| r.index()))
                .collect();
            bottom.set_item(player_name(owner), known)?;
        }
        out.set_item("pile_bottom_known", bottom)?;

        // The board.
        let board = PyList::empty(py);
        for lane in 0..s.lane_count() {
            for owner in [me, them] {
                for (slot, card) in s.lanes[lane].side(owner).iter().enumerate() {
                    let c = PyDict::new(py);
                    c.set_item("lane", lane)?;
                    c.set_item("slot", slot)?;
                    c.set_item("is_mine", owner == me)?;
                    let known = card.rank_known_to(me);
                    c.set_item("rank_known", known)?;
                    c.set_item("rank", if known { Some(card.rank.index()) } else { None })?;
                    c.set_item("face_up", card.face_up)?;
                    c.set_item("is_base", card.is_base)?;
                    c.set_item("entered_as_base", card.entered_as_base)?;
                    // Both are public (§5). Damage is visible on face-down cards because
                    // the card is turned sideways, and max HP leaks nothing because every
                    // face-down card is a blank 2-HP card whatever its rank — so a Jack
                    // cannot be identified by watching it survive.
                    c.set_item("damage", card.damage)?;
                    c.set_item("max_hp", card.max_hp(&s.config))?;
                    c.set_item("frozen", card.is_frozen(s.ply))?;
                    c.set_item("attacks_used", card.attacks_used)?;
                    c.set_item("attack_allowance", card.attack_allowance)?;
                    c.set_item("paired", card.pair_id.is_some())?;
                    c.set_item("pair_id", card.pair_id.map(|p| p.0))?;
                    board.append(c)?;
                }
            }
        }
        out.set_item("board", board)?;
        Ok(out)
    }

    // ------------------------------------------------------- Phase 3 encoding --

    /// The observation tensor for `observer`, as a flat list of `obs_dim` floats.
    ///
    /// **This is the only encoder.** `CLAUDE.md` puts rules logic in Rust for one reason and
    /// the same reason applies here with more force: a second copy of the feature layout on
    /// the Python side could drift from this one silently, and the trained function would
    /// stop matching the evaluated function with nothing crashing to say so. The training
    /// code calls this; it never builds a tensor itself.
    ///
    /// The layout is documented in `engine/src/encode.rs` and pinned by
    /// `obs_layout_hash` in [`encoding_spec`].
    fn encode_observation(&self, observer: &str) -> PyResult<Vec<f32>> {
        let me = parse_player(observer)?;
        let mut out = vec![0.0f32; encode::obs_dim(&self.state.config)];
        encode::encode_observation(&self.state, me, &mut out);
        Ok(out)
    }

    /// The legality mask for the current decision: `action_dim` booleans, true exactly at
    /// the indices of the legal actions.
    ///
    /// Built from the engine's own `legal_actions()`, never from a second implementation of
    /// legality.
    fn legal_mask(&self) -> Vec<bool> {
        let mut out = vec![false; encode::action_dim(&self.state.config)];
        encode::legal_mask(&self.state, &mut out);
        out
    }

    /// The policy-head index for an action dict.
    ///
    /// Takes the position as well as the action because a `split_target` carries no lane —
    /// the lane comes from the twinstrike already in flight.
    fn encode_action(&self, action: &Bound<'_, PyDict>) -> PyResult<usize> {
        let a = action_from_dict(action)?;
        Ok(encode::encode_action(&a, &self.state))
    }

    /// The action a policy index names in this position, or `None` if the index means
    /// nothing here.
    ///
    /// `None` is not an error: most of the 1325 indices are meaningless in any given
    /// position, which is what the mask is for. The `CHOOSE_SLOT` block is shared between
    /// four sub-decisions whose phases are mutually exclusive, so the answer depends on the
    /// phase.
    fn decode_action<'py>(
        &self,
        py: Python<'py>,
        index: usize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        match encode::decode_action(index, &self.state) {
            Some(a) => Ok(Some(action_to_dict(py, a)?)),
            None => Ok(None),
        }
    }

    /// The board as text, from `observer`'s point of view. Pass `None` to reveal
    /// everything — debugging only.
    #[pyo3(signature = (observer=None))]
    fn render(&self, observer: Option<&str>) -> PyResult<String> {
        let obs = match observer {
            Some(s) => Some(parse_player(s)?),
            None => None,
        };
        Ok(display::render(&self.state, obs))
    }

    // ------------------------------------------------------------ search support --

    /// Sample a world consistent with what `observer` knows (`DESIGN.md` §6, step 1).
    ///
    /// Returns a new `Game` in which every rank `observer` is entitled to know is unchanged
    /// and every rank they are not — the opponent's hand, face-down cards including
    /// `observer`'s **own base cards**, unknown pile positions, and the removed-unseen pool —
    /// has been redealt at random subject to the deck composition.
    ///
    /// This is the honest way for a Python-side search to reach hidden state, and the only
    /// one these bindings offer: there is deliberately no accessor for the opponent's hand or
    /// the pile order. The legal action list is identical in the sampled world, so actions
    /// enumerated on the real game can be applied to it directly.
    ///
    /// ```python
    /// world = g.determinize("p0", seed=1)
    /// assert world.legal_actions() == g.legal_actions()
    /// ```
    #[pyo3(signature = (observer, seed=0))]
    fn determinize(&self, observer: &str, seed: u64) -> PyResult<PyGame> {
        let p = parse_player(observer)?;
        let mut rng = Rng::new(seed);
        Ok(PyGame {
            state: self.state.determinize(p, &mut rng),
        })
    }

    /// Sample a world consistent with **public** information only (ReBeL's uniform prior):
    /// both hands, every face-down card whoever knows it, pile order and the removed cards
    /// are redealt; who-knows-what is kept.
    #[pyo3(signature = (seed=0))]
    fn determinize_public(&self, seed: u64) -> PyGame {
        let mut rng = Rng::new(seed);
        PyGame {
            state: self.state.determinize_public(&mut rng),
        }
    }

    /// This world with `owner`'s colour deck taken from `other` (split variants only).
    /// `engine/src/pbs.rs`.
    fn splice(&self, other: &PyGame, owner: &str) -> PyResult<PyGame> {
        let p = parse_player(owner)?;
        if !self.state.config.variant.is_split() {
            return Err(PyValueError::new_err("splice needs a split-deck variant"));
        }
        if self.state.public_key() != other.state.public_key() {
            return Err(PyValueError::new_err("splice of two different public positions"));
        }
        Ok(PyGame {
            state: self.state.splice(&other.state, p),
        })
    }

    /// Hash of everything both players can see (`engine/src/pbs.rs`).
    fn public_key(&self) -> u64 {
        self.state.public_key()
    }

    /// Hash of `player`'s information set (`engine/src/pbs.rs`).
    fn info_key(&self, player: &str) -> PyResult<u64> {
        Ok(self.state.info_key(parse_player(player)?))
    }

    /// Zero-sum terminal utility for P0 on -1..1 (a draw is 0).
    fn utility_p0(&self) -> f32 {
        self.state.zero_sum_utility_p0()
    }

    /// The policy-head index of every legal action, in `legal_actions()` order.
    fn legal_encoded(&self) -> Vec<usize> {
        self.state
            .legal_actions()
            .iter()
            .map(|a| encode::encode_action(a, &self.state))
            .collect()
    }

    /// Play every forced decision (one legal action) and return the indices applied, so a
    /// recorded game stays replayable.
    fn advance_forced(&mut self) -> Vec<usize> {
        duel52_engine::pbs::advance_forced(&mut self.state)
    }

    /// The deal this game started from: a fresh `Game` with the same config and seed.
    fn initial(&self) -> PyGame {
        PyGame {
            state: GameState::new(self.state.config, self.state.seed),
        }
    }

    /// Append this finished game to a `duel52-play/1` JSONL record (`engine/src/record.rs`),
    /// so it replays in `duel52 replay` and feeds `duel52 analyze --from-records`. `moves` are
    /// the indices into `legal_actions()` chosen at every node from the deal, forced nodes
    /// included. The record is verified by replaying it before it is written.
    #[pyo3(signature = (path, moves, opponent=None))]
    fn append_record(&self, path: &str, moves: Vec<usize>, opponent: Option<String>) -> PyResult<()> {
        use duel52_engine::record::GameRecord;
        if !self.state.outcome.is_over() {
            return Err(PyValueError::new_err("only a finished game can be recorded"));
        }
        let rec = GameRecord::new(
            self.state.config,
            self.state.seed,
            Player::P0,
            opponent,
            moves,
            self.state.outcome,
        );
        rec.walk(|_, _, _| {}).map_err(PyValueError::new_err)?;
        rec.append_to(std::path::Path::new(path))
            .map_err(PyRuntimeError::new_err)
    }

    /// Ask a **freshly built** ladder agent what it would do here, as an index into
    /// `legal_actions()`.
    ///
    /// A one-shot probe: "what does greedy think of this position?". Because the agent is
    /// rebuilt from `seed` every call, the answer is a pure function of the position and the
    /// seed — which is what you want for a probe and *not* what you want for playing a game.
    /// To play, use [`Agent`], which carries its random stream forward across decisions.
    #[pyo3(signature = (agent, seed=0))]
    fn agent_action_index(&self, agent: &str, seed: u64) -> PyResult<usize> {
        let spec = AgentSpec::parse(agent).map_err(PyValueError::new_err)?;
        let inner = spec.build(seed, 0);
        PyAgent { spec, inner }.choose_index(self)
    }
}

// ========================================================================= agents ==

/// One of the frozen Phase 2 ladder agents, with its random stream.
///
/// `name` is a ladder name — `"random"`, `"greedy"`, `"flatmc:600"`, `"pimc:32x1"`,
/// `"ismcts:800"` — see `duel52.ladder_agents()` for the frozen roster and `duel52 help`
/// for the budget syntax.
///
/// **Keep one agent for a whole game.** An agent carries its random stream, and rebuilding
/// it before every decision restarts that stream: tie-breaks stop being independent and a
/// search agent samples the same first world at every node. It measurably weakens play.
///
/// ```python
/// from duel52 import Game
/// from duel52._engine import Agent
///
/// g, bot = Game(seed=1), Agent("ismcts:800", seed=7)
/// while not g.is_over:
///     g.apply_index(bot.choose_index(g))
/// ```
#[pyclass(name = "Agent")]
pub struct PyAgent {
    spec: AgentSpec,
    inner: Box<dyn duel52_engine::Agent + Send + Sync>,
}

#[pymethods]
impl PyAgent {
    #[new]
    #[pyo3(signature = (name, seed=0))]
    fn new(name: &str, seed: u64) -> PyResult<PyAgent> {
        let spec = AgentSpec::parse(name).map_err(PyValueError::new_err)?;
        let inner = spec.build(seed, 0);
        Ok(PyAgent { spec, inner })
    }

    #[getter]
    fn name(&self) -> String {
        self.spec.name()
    }

    fn __repr__(&self) -> String {
        format!("<Agent {}>", self.spec.name())
    }

    /// Choose a move in `game`, as an index into its `legal_actions()`.
    ///
    /// The agent sees only its own information set: the search agents reach hidden state
    /// through `Game.determinize`, never by reading the position's private fields.
    fn choose_index(&mut self, game: &PyGame) -> PyResult<usize> {
        let legal = game.state.legal_actions();
        if legal.is_empty() {
            return Err(PyRuntimeError::new_err(
                "the game is over, so there is no move to make",
            ));
        }
        let action = self.inner.choose(&game.state, &legal);
        legal
            .iter()
            .position(|&a| a == action)
            .ok_or_else(|| PyRuntimeError::new_err("agent returned an action it was not offered"))
    }
}

// =================================================================== module init ==

/// Run `games` random-vs-random games and return the summary statistics as a dict.
///
/// The Phase 1 deliverable, callable from Python so the numbers can go straight into a
/// notebook without shelling out to the CLI.
#[pyfunction]
#[pyo3(signature = (variant="split", first_seed=0, games=1000, two_power=None))]
fn random_play_stats<'py>(
    py: Python<'py>,
    variant: &str,
    first_seed: u64,
    games: usize,
    two_power: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let v = Variant::parse(variant)
        .ok_or_else(|| PyValueError::new_err(format!("unknown variant {variant:?}")))?;
    let mut config = GameConfig::preset(v);
    if let Some(tp) = two_power {
        config.two_power = TwoPower::parse(tp)
            .ok_or_else(|| PyValueError::new_err(format!("unknown two_power {tp:?}")))?;
    }
    let stats = duel52_engine::run_random_games(config, first_seed, games);

    let d = PyDict::new(py);
    d.set_item("variant", config.variant.label())?;
    d.set_item("two_power", config.two_power.label())?;
    d.set_item("first_seed", first_seed)?;
    d.set_item("games", stats.games)?;
    d.set_item("p0_wins", stats.p0_wins)?;
    d.set_item("p1_wins", stats.p1_wins)?;
    d.set_item("draws", stats.draws)?;
    d.set_item("draws_stalemate", stats.draws_stalemate)?;
    d.set_item("draws_mutual_lane_win", stats.draws_mutual_lane_win)?;
    d.set_item("draws_ply_limit", stats.draws_ply_limit)?;
    d.set_item("p0_score", stats.p0_score())?;
    d.set_item("p0_score_ci95", stats.p0_score_ci95())?;
    d.set_item("lengths", stats.lengths.clone())?;
    d.set_item("unlock_plies", stats.unlock_plies.clone())?;
    d.set_item("hand_at_unlock", stats.hand_at_unlock.clone())?;
    d.set_item("max_side_occupancy", stats.max_side_occupancy)?;
    d.set_item("elapsed_secs", stats.elapsed_secs)?;
    d.set_item("report", stats.report())?;
    Ok(d)
}

/// The card-power reference as text, **for a given ruleset**.
///
/// ⚠️ Reads the config, not the rulebook (`MODULAR_RULES.md` §5b). A reference that quietly
/// described the canonical powers under a modded ruleset is worse than none, because the
/// reader checks the engine against it and concludes the engine is wrong. `rules_file` names
/// a `configs/rules/*.toml`, exactly as it does for [`encoding_spec`].
#[pyfunction]
#[pyo3(signature = (variant="split", rules_file=None))]
fn power_reference(variant: &str, rules_file: Option<&str>) -> PyResult<String> {
    let config = resolve_layout_config(variant, None, rules_file)?;
    Ok(display::power_reference(&config))
}

/// The frozen Phase 2 benchmark ladder, weakest first.
///
/// `PLAN.md` Phase 2 froze these exact configurations as the permanent benchmark, so Phase 3
/// should read the list from here rather than hard-coding names that could drift.
#[pyfunction]
fn ladder_agents() -> Vec<String> {
    AgentSpec::LADDER.iter().map(|s| s.name()).collect()
}

/// Resolve the config whose **layout** a caller is asking about.
///
/// Shared by [`encoding_spec`], [`lane_permutations`] and [`lane_structure`] so that all
/// three answer for the same ruleset. That sharing is load-bearing since the encoder reserve
/// (`MODULAR_RULES.md` §7): the layout used to depend only on the board shape, so asking by
/// `variant` was enough, and it now also depends on whether the ruleset claims the reserve.
/// A `lane_structure` that took only a variant would hand back **base**-layout tables for an
/// extended ruleset — and a wrong lane table does not crash, it routes one lane's features
/// through another lane's weights and produces an agent that is merely bad.
fn resolve_layout_config(
    variant: &str,
    encoding_slots: Option<usize>,
    rules_file: Option<&str>,
) -> PyResult<GameConfig> {
    let mut config = match rules_file {
        Some(path) => GameConfig::from_config_file(std::path::Path::new(path))
            .map_err(PyValueError::new_err)?,
        None => {
            let v = Variant::parse(variant)
                .ok_or_else(|| PyValueError::new_err(format!("unknown variant {variant:?}")))?;
            GameConfig::preset(v)
        }
    };
    if let Some(n) = encoding_slots {
        config.encoding_slots = n;
    }
    config
        .validate()
        .map_err(|e| PyValueError::new_err(format!("invalid config: {e}")))?;
    Ok(config)
}

/// The tensor shapes and layout hashes the training side must build against.
///
/// **This is what makes "Python never writes its own encoder" enforceable.** The two hashes
/// are computed once, in `engine/src/encode.rs`, from the feature table and the action
/// blocks; Python stamps whatever it reads here into the checkpoint header, and
/// `Weights::load` refuses a checkpoint whose hashes do not match the build that is about to
/// evaluate it. Nothing on the Python side ever computes a hash, so the two cannot disagree
/// about what the layout is — only about whether they are the same.
///
/// The layout is identical across the three variants (same lanes, same rank count, same
/// `encoding_slots`), so one checkpoint plays all three; `variant` is accepted anyway
/// because Duel52-mini (`DESIGN.md` §7) will not share it.
/// `rules_file` names a `configs/rules/*.toml` and takes the place of `variant`, exactly as
/// `--config` does on the CLI: the file's own `variant` key decides the deck. Passing both is
/// an error rather than a precedence rule, for the same reason the CLI refuses it — it is
/// never clear which should win.
#[pyfunction]
#[pyo3(signature = (variant="split", encoding_slots=None, rules_file=None))]
fn encoding_spec<'py>(
    py: Python<'py>,
    variant: &str,
    encoding_slots: Option<usize>,
    rules_file: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let config = resolve_layout_config(variant, encoding_slots, rules_file)?;

    let d = PyDict::new(py);
    d.set_item("variant", config.variant.label())?;
    d.set_item("obs_dim", encode::obs_dim(&config))?;
    d.set_item("action_dim", encode::action_dim(&config))?;
    d.set_item("encoding_slots", config.encoding_slots)?;
    d.set_item("lanes", config.lanes)?;
    d.set_item("ranks", config.rank_count())?;
    d.set_item("slot_features", encode::slot_features(&config))?;
    // `MODULAR_RULES.md` §7. False for every canonical ruleset, and the reason a shipped
    // checkpoint still loads: the base layout is byte-identical to the pre-reserve build.
    d.set_item("extended_encoder", config.extended_encoder())?;
    d.set_item("phase_count", encode::phase_count(&config))?;
    // The lane partition's widths. Also on `lane_structure`, but a caller that only needs
    // the numbers — sizing a widened checkpoint's header, say — should not have to pull
    // several megabytes of index tables to read four integers.
    d.set_item("lane_obs_len", encode::lane_obs_len(&config))?;
    d.set_item("global_obs_len", encode::global_obs_len(&config))?;
    d.set_item("lane_action_len", encode::lane_action_len(&config))?;
    d.set_item("global_action_len", encode::global_action_len(&config))?;
    // Rendered as 16 hex characters, the same way they appear in a checkpoint header, so a
    // mismatch can be read straight off the two strings.
    d.set_item("obs_layout_hash", format!("{:016x}", encode::obs_layout_hash(&config)))?;
    d.set_item(
        "action_layout_hash",
        format!("{:016x}", encode::action_layout_hash(&config)),
    )?;
    // Which *game* these rules describe (`MODULAR_RULES.md` §6). Independent of the two
    // layout hashes above, and that independence is the point: a rules mod leaves the
    // layout untouched, so this is the only thing that can tell two rulesets apart.
    d.set_item("rules_name", config.rules_name.to_string())?;
    d.set_item("rules_hash", format!("{:016x}", config.rules_hash()))?;
    d.set_item("rules_string", config.rules_string())?;
    // The full descriptions, for a diff when the hashes disagree and you need to know
    // *which* feature moved.
    d.set_item("obs_layout", encode::obs_layout_string(&config))?;
    d.set_item("action_layout", encode::action_layout_string(&config))?;

    let blocks = PyList::empty(py);
    for b in encode::action_blocks(&config) {
        let e = PyDict::new(py);
        e.set_item("name", b.name)?;
        e.set_item("offset", b.offset)?;
        e.set_item("len", b.len)?;
        blocks.append(e)?;
    }
    d.set_item("action_blocks", blocks)?;
    Ok(d)
}

/// How a base-layout checkpoint's weights move into the extended layout.
///
/// `MODULAR_RULES.md` §7. The reserve is opt-in, so a ruleset that claims a status flag, a
/// reserve phase or a reserve action block gets a wider observation and a wider policy head
/// — and every checkpoint in `models/` was written against the narrower ones. Without this,
/// the first such ruleset costs a 24-hour from-scratch run. With it, it is a 3-hour warm
/// start: `python -m duel52.nn widen` gathers the old weights into the new shape and the
/// forward pass is unchanged on every position both layouts can express.
///
/// Returns a dict:
///
/// - ``obs`` / ``action``: flat little-endian ``u32`` buffers to wrap with
///   ``numpy.frombuffer``, mapping **base index → extended index**. Both are monotone, which
///   is what makes the widened forward pass bit-identical rather than merely equal: the input
///   layer accumulates over non-zeros in index order.
/// - ``base_obs_dim`` / ``base_action_dim`` / ``extended_obs_dim`` / ``extended_action_dim``:
///   the two shapes, so the caller can check the checkpoint it was handed.
///
/// `rules_file` must name an **extended** ruleset; asking for the embedding of a base one is
/// an error, because a shipped checkpoint is already written against that layout.
#[pyfunction]
#[pyo3(signature = (rules_file, encoding_slots=None))]
fn reserve_embedding<'py>(
    py: Python<'py>,
    rules_file: &str,
    encoding_slots: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    use pyo3::types::PyBytes;

    let config = resolve_layout_config("split", encoding_slots, Some(rules_file))?;
    if !config.extended_encoder() {
        return Err(PyValueError::new_err(format!(
            "`{rules_file}` uses the base encoder layout, which is what shipped checkpoints \
             are already written against — there is nothing to widen into. Only a ruleset \
             that claims the reserve (a status flag, a reserve phase, or CHOOSE_LANE / \
             CHOOSE_OPTION) has an extended layout. See MODULAR_RULES.md §7."
        )));
    }

    let e = encode::reserve_embedding(&config);
    let bytes = |v: &[u32]| {
        let raw =
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        PyBytes::new(py, raw)
    };
    let d = PyDict::new(py);
    d.set_item("obs", bytes(&e.obs))?;
    d.set_item("action", bytes(&e.action))?;
    d.set_item("base_obs_dim", e.base_obs_dim)?;
    d.set_item("base_action_dim", e.base_action_dim)?;
    d.set_item("extended_obs_dim", e.extended_obs_dim)?;
    d.set_item("extended_action_dim", e.extended_action_dim)?;
    // The same embedding in lane-partition coordinates, for `arch = "lane"` — which holds
    // `[width, lane_obs_len]` and `[width, global_obs_len]` rather than one `[width,
    // obs_dim]`, so it cannot be widened with the flat maps above.
    d.set_item("lane_obs", bytes(&e.lane_obs))?;
    d.set_item("global_obs", bytes(&e.global_obs))?;
    d.set_item("lane_action", bytes(&e.lane_action))?;
    d.set_item("global_action", bytes(&e.global_action))?;
    Ok(d)
}

/// The lane relabellings, as index maps the trainer can gather with.
///
/// `PLAN.md` §4.2a: the game is invariant under any permutation of its three lanes, so every
/// training sample has six exact views. Returns one dict per permutation — six of them,
/// **the identity first** — each carrying:
///
/// - ``lanes``: the permutation itself, as a list; ``lanes[l]`` is what lane ``l`` becomes.
/// - ``obs`` / ``action``: flat little-endian ``u32`` buffers to wrap with
///   ``numpy.frombuffer``, mapping **old index → new index**. An observation feature at
///   index ``i`` in a sample belongs at ``obs[i]`` in the relabelled one, and a policy
///   target at logit ``a`` belongs at ``action[a]``.
///
/// **Rust computes the table, Python applies the gather.** `CLAUDE.md`'s encoder rule: a
/// permutation table derived in Python would be a second copy of the feature layout, free to
/// drift from the real one without anything crashing. See
/// `engine/tests/encoding.rs::phase4_lane_permutation_commutes_with_the_encoder`.
#[pyfunction]
#[pyo3(signature = (variant="split", encoding_slots=None, rules_file=None))]
fn lane_permutations<'py>(
    py: Python<'py>,
    variant: &str,
    encoding_slots: Option<usize>,
    rules_file: Option<&str>,
) -> PyResult<Bound<'py, PyList>> {
    use pyo3::types::PyBytes;

    let config = resolve_layout_config(variant, encoding_slots, rules_file)?;

    let out = PyList::empty(py);
    for p in encode::lane_permutations(&config) {
        let bytes = |v: &[u32]| {
            let raw =
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
            PyBytes::new(py, raw)
        };
        let d = PyDict::new(py);
        d.set_item("lanes", p.lanes.clone())?;
        d.set_item("obs", bytes(&p.obs))?;
        d.set_item("action", bytes(&p.action))?;
        out.append(d)?;
    }
    Ok(out)
}

/// Which lane owns each observation float and each policy logit.
///
/// `PLAN.md` §4.2b, and the tables the lane-equivariant network is built on. Returns a dict:
///
/// - ``lane_obs`` / ``lane_action``: one flat little-endian ``u32`` buffer per lane, to wrap
///   with ``numpy.frombuffer``. Position ``k`` of every lane's list is the *same* feature of
///   a different lane, which is what makes one shared weight matrix meaningful.
/// - ``global_obs`` / ``global_action``: the indices no lane owns.
/// - ``lane_obs_len``, ``global_obs_len``, ``lane_action_len``, ``global_action_len``: the
///   widths, so the PyTorch module can size its layers without recounting.
///
/// **Rust computes these too.** `CLAUDE.md`'s encoder rule applies with full force: a table
/// of "which lane owns this float" is a reading of the feature layout, and a wrong one
/// silently routes lane 2's board through lane 1's weights. See
/// `engine/tests/encoding.rs::phase4_lane_structure_agrees_with_the_permutations`, which
/// checks these against the permutation tables rather than against a second transcription.
#[pyfunction]
#[pyo3(signature = (variant="split", encoding_slots=None, rules_file=None))]
fn lane_structure<'py>(
    py: Python<'py>,
    variant: &str,
    encoding_slots: Option<usize>,
    rules_file: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    use pyo3::types::PyBytes;

    let config = resolve_layout_config(variant, encoding_slots, rules_file)?;
    let s = encode::lane_structure(&config);
    let bytes = |v: &[u32]| {
        let raw =
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        PyBytes::new(py, raw)
    };

    let d = PyDict::new(py);
    let lane_obs = PyList::empty(py);
    for list in &s.lane_obs {
        lane_obs.append(bytes(list))?;
    }
    let lane_action = PyList::empty(py);
    for list in &s.lane_action {
        lane_action.append(bytes(list))?;
    }
    d.set_item("lane_obs", lane_obs)?;
    d.set_item("lane_action", lane_action)?;
    d.set_item("global_obs", bytes(&s.global_obs))?;
    d.set_item("global_action", bytes(&s.global_action))?;
    d.set_item("lanes", config.lanes)?;
    d.set_item("lane_obs_len", encode::lane_obs_len(&config))?;
    d.set_item("global_obs_len", encode::global_obs_len(&config))?;
    d.set_item("lane_action_len", encode::lane_action_len(&config))?;
    d.set_item("global_action_len", encode::global_action_len(&config))?;
    Ok(d)
}

// ================================================= Phase 3 step 3: the training corpus ==

/// Read a `.d52sp` self-play shard and replay it into training tensors.
///
/// This is the *only* way the trainer gets observations, and it is deliberately a call into
/// Rust rather than a decoder in Python: `CLAUDE.md` says there is exactly one encoder and
/// it lives in `engine/src/encode.rs`. The shard stores trajectories — seeds and
/// legal-action indices — so the tensors come out in whatever layout this build encodes,
/// and a shard survives an encoder change.
///
/// Returns a dict of **flat little-endian buffers** to be wrapped with
/// ``numpy.frombuffer``; see ``py/duel52/train/buffer.py``, which is the only intended
/// caller. Observations are sparse (4.8% dense — `FINDINGS.md` F3.3), as CSR-style
/// `offset`/`index`/`value` triples, because a dense generation is gigabytes and a sparse
/// one is hundreds of megabytes.
///
/// `stride` keeps one decision in `stride` (default 1 — all of them).
#[pyfunction]
#[pyo3(signature = (path, threads=0, stride=1))]
fn replay_shard<'py>(
    py: Python<'py>,
    path: &str,
    threads: usize,
    stride: usize,
) -> PyResult<Bound<'py, PyDict>> {
    use pyo3::types::PyBytes;

    let shard = duel52_engine::selfplay::Shard::read(std::path::Path::new(path))
        .map_err(PyRuntimeError::new_err)?;
    let threads = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    };
    // Replaying is pure Rust over data it owns, so the GIL is not needed and holding it
    // would serialise the trainer against anything else in the process. (`detach` is
    // pyo3 0.29's name for what used to be `allow_threads`.)
    let (set, recorded) = py.detach(|| {
        let recorded = shard.sample_count();
        (duel52_engine::selfplay::replay(&shard, threads, stride), recorded)
    });

    fn bytes_of<'py, T: Copy>(py: Python<'py>, v: &[T]) -> Bound<'py, PyBytes> {
        // Every element is a plain `u32` or `f32`, so the buffer is exactly the
        // little-endian array numpy will read back. Little-endian is assumed; every
        // platform this project targets is.
        let raw = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
        };
        PyBytes::new(py, raw)
    }

    let d = PyDict::new(py);
    d.set_item("samples", set.samples)?;
    d.set_item("recorded_samples", recorded)?;
    d.set_item("obs_dim", set.obs_dim)?;
    d.set_item("action_dim", set.action_dim)?;
    d.set_item("obs_offset", bytes_of(py, &set.obs_offset))?;
    d.set_item("obs_index", bytes_of(py, &set.obs_index))?;
    d.set_item("obs_value", bytes_of(py, &set.obs_value))?;
    d.set_item("policy_offset", bytes_of(py, &set.policy_offset))?;
    d.set_item("policy_index", bytes_of(py, &set.policy_index))?;
    d.set_item("policy_prob", bytes_of(py, &set.policy_prob))?;
    d.set_item("value", bytes_of(py, &set.value))?;
    d.set_item("root_value", bytes_of(py, &set.root_value))?;
    d.set_item("policy_target", bytes_of(py, &set.policy_target))?;

    let header = PyDict::new(py);
    for (k, v) in &shard.header {
        header.set_item(k, v)?;
    }
    d.set_item("header", header)?;
    d.set_item("games", shard.games.len())?;
    d.set_item("config", shard.config.to_config_string())?;
    d.set_item(
        "obs_layout_hash",
        format!("{:016x}", encode::obs_layout_hash(&shard.config)),
    )?;
    d.set_item(
        "action_layout_hash",
        format!("{:016x}", encode::action_layout_hash(&shard.config)),
    )?;
    // Recomputed from the shard's own embedded config rather than read off its header, so a
    // shard written before the field existed still reports the ruleset it was played under.
    d.set_item("rules_name", shard.config.rules_name.to_string())?;
    d.set_item("rules_hash", format!("{:016x}", shard.config.rules_hash()))?;
    Ok(d)
}

// ============================================================== batched games ==

/// Resolve a game config from the same fields the CLI's flags carry, in the same order:
/// `rules_file` **or** `variant` picks the base, then the individual overrides.
fn config_from_flags(
    variant: Option<&str>,
    rules_file: Option<&str>,
    encoding_slots: Option<usize>,
    two_power: Option<&str>,
    stalemate: Option<u32>,
    stalemate_value: Option<f32>,
) -> PyResult<GameConfig> {
    let mut config = match (rules_file, variant) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "give either rules_file or variant, not both — the CLI refuses the same",
            ))
        }
        (Some(path), None) => GameConfig::from_config_file(std::path::Path::new(path))
            .map_err(PyValueError::new_err)?,
        (None, v) => {
            let v = v.unwrap_or("split");
            GameConfig::preset(
                Variant::parse(v)
                    .ok_or_else(|| PyValueError::new_err(format!("unknown variant {v:?}")))?,
            )
        }
    };
    if let Some(tp) = two_power {
        config.two_power = TwoPower::parse(tp)
            .ok_or_else(|| PyValueError::new_err(format!("unknown two_power {tp:?}")))?;
    }
    if let Some(n) = stalemate {
        config.stalemate_quiet_plies = n;
    }
    if let Some(v) = stalemate_value {
        config.stalemate_value = v;
    }
    if let Some(n) = encoding_slots {
        config.encoding_slots = n;
    }
    config
        .validate()
        .map_err(|e| PyValueError::new_err(format!("invalid config: {e}")))?;
    Ok(config)
}

/// Play every decision that has exactly one legal action, as `.d52sp` does: a forced move
/// carries no choice, so it is not offered to the network and not recorded.
fn advance_forced(state: &mut GameState) {
    while !state.outcome.is_over() {
        let legal = state.legal_actions();
        if legal.len() != 1 {
            break;
        }
        state.apply_trusted(legal[0]);
    }
}

/// Many games at once, for an actor that evaluates its network on a batch — `PLAN.md` item 8.
///
/// The engine still does everything the engine does: the rules, legality, and the encoder.
/// What this adds is only the shape. Rather than one `Game` per Python object and one
/// observation per call, `observe` writes every waiting game's observation and legal mask
/// into arrays the caller owns — across threads, with the GIL released — and `apply` takes
/// one encoded action index per game, which the engine decodes and checks.
///
/// ```python
/// batch = GameBatch(games=256, seed=1, encoding_slots=21, stalemate_value=0.0)
/// obs, mask, ids, players = bytearray(...), bytearray(...), bytearray(...), bytearray(...)
/// while not batch.done():
///     k = batch.observe(obs, mask, ids, players)   # first k rows are filled
///     batch.apply(ids_k.tobytes(), actions_k.tobytes())
/// batch.returns()                                  # f32 [games, 2] on -1..1
/// ```
///
/// Buffers are `bytearray`s rather than numpy arrays because the extension is built against
/// the abi3 limited API, where PyO3's buffer protocol is not available. Wrap them with
/// `numpy.frombuffer` once and reuse them; a numpy view also stops the bytearray being
/// resized while `observe` holds its pointer.
#[pyclass(name = "GameBatch", module = "duel52._engine", skip_from_py_object)]
pub struct PyGameBatch {
    games: Vec<GameState>,
    /// Decisions offered and applied so far, per game. Forced moves are not counted.
    decisions: Vec<u32>,
    config: GameConfig,
    threads: usize,
}

#[pymethods]
impl PyGameBatch {
    /// Deal `games` games, seeded `seed`, `seed + 1`, … — so a batch is reproducible from
    /// its first seed, the way a self-play shard is.
    #[new]
    #[pyo3(signature = (games, seed, variant=None, rules_file=None, encoding_slots=None, two_power=None, stalemate=None, stalemate_value=None, threads=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        games: usize,
        seed: u64,
        variant: Option<&str>,
        rules_file: Option<&str>,
        encoding_slots: Option<usize>,
        two_power: Option<&str>,
        stalemate: Option<u32>,
        stalemate_value: Option<f32>,
        threads: usize,
    ) -> PyResult<PyGameBatch> {
        if games == 0 {
            return Err(PyValueError::new_err("a GameBatch needs at least one game"));
        }
        let config = config_from_flags(
            variant,
            rules_file,
            encoding_slots,
            two_power,
            stalemate,
            stalemate_value,
        )?;
        let mut states: Vec<GameState> = (0..games as u64)
            .map(|i| GameState::new(config.clone(), seed.wrapping_add(i)))
            .collect();
        states.iter_mut().for_each(advance_forced);
        let threads = if threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
        } else {
            threads
        };
        Ok(PyGameBatch {
            decisions: vec![0; games],
            games: states,
            config,
            threads,
        })
    }

    fn __len__(&self) -> usize {
        self.games.len()
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        encode::obs_dim(&self.config)
    }

    #[getter]
    fn action_dim(&self) -> usize {
        encode::action_dim(&self.config)
    }

    #[getter]
    fn rules_hash(&self) -> String {
        format!("{:016x}", self.config.rules_hash())
    }

    #[getter]
    fn obs_layout_hash(&self) -> String {
        format!("{:016x}", encode::obs_layout_hash(&self.config))
    }

    /// Every game is over.
    fn done(&self) -> bool {
        self.games.iter().all(|g| g.outcome.is_over())
    }

    /// Fill the first `k` rows for the `k` games awaiting a decision, in game order.
    ///
    /// `obs` is f32 `[games × obs_dim]`, `mask` u8 `[games × action_dim]` (1 = legal),
    /// `ids` u32 `[games]` (which game each row is), `players` u8 `[games]` (who is to act,
    /// whose point of view the row is encoded from). Returns `k`.
    fn observe(
        &self,
        py: Python<'_>,
        obs: &Bound<'_, pyo3::types::PyByteArray>,
        mask: &Bound<'_, pyo3::types::PyByteArray>,
        ids: &Bound<'_, pyo3::types::PyByteArray>,
        players: &Bound<'_, pyo3::types::PyByteArray>,
    ) -> PyResult<usize> {
        let (od, ad) = (encode::obs_dim(&self.config), encode::action_dim(&self.config));
        let waiting: Vec<usize> = (0..self.games.len())
            .filter(|&g| !self.games[g].outcome.is_over())
            .collect();
        let k = waiting.len();
        let need = |name: &str, len: usize, want: usize| -> PyResult<()> {
            if len < want {
                return Err(PyValueError::new_err(format!(
                    "{name} holds {len} bytes, but {k} waiting games need {want}"
                )));
            }
            Ok(())
        };
        need("obs", obs.len(), k * od * 4)?;
        need("mask", mask.len(), k * ad)?;
        need("ids", ids.len(), k * 4)?;
        need("players", players.len(), k)?;

        // SAFETY: nothing else runs Python code while these slices are alive — the caller's
        // numpy views pin the bytearrays' size, and the four buffers are distinct objects.
        let (obs_b, mask_b, ids_b, players_b) = unsafe {
            (obs.as_bytes_mut(), mask.as_bytes_mut(), ids.as_bytes_mut(), players.as_bytes_mut())
        };
        for (row, &g) in waiting.iter().enumerate() {
            ids_b[row * 4..row * 4 + 4].copy_from_slice(&(g as u32).to_le_bytes());
            players_b[row] = self.games[g].acting_player().idx() as u8;
        }
        if k == 0 {
            return Ok(0);
        }

        let games = &self.games;
        let per = k.div_ceil(self.threads.min(k));
        let work = |rows: &[usize], obs_rows: &mut [u8], mask_rows: &mut [u8]| {
            let mut o = vec![0f32; od];
            let mut m = vec![false; ad];
            for (r, &g) in rows.iter().enumerate() {
                let state = &games[g];
                encode::encode_observation(state, state.acting_player(), &mut o);
                encode::legal_mask(state, &mut m);
                // f32 → bytes: reading any value's bytes is always valid, and every platform
                // this project targets is little-endian, as `replay_shard` already assumes.
                let bytes = unsafe { std::slice::from_raw_parts(o.as_ptr() as *const u8, od * 4) };
                obs_rows[r * od * 4..(r + 1) * od * 4].copy_from_slice(bytes);
                for (dst, &legal) in mask_rows[r * ad..(r + 1) * ad].iter_mut().zip(&m) {
                    *dst = legal as u8;
                }
            }
        };
        py.detach(|| {
            if per == k {
                work(&waiting, &mut obs_b[..k * od * 4], &mut mask_b[..k * ad]);
                return;
            }
            std::thread::scope(|s| {
                let chunks = waiting
                    .chunks(per)
                    .zip(obs_b[..k * od * 4].chunks_mut(per * od * 4))
                    .zip(mask_b[..k * ad].chunks_mut(per * ad));
                for ((rows, obs_rows), mask_rows) in chunks {
                    s.spawn(move || work(rows, obs_rows, mask_rows));
                }
            });
        });
        Ok(k)
    }

    /// Apply one encoded action index to each named game, then play out its forced moves.
    ///
    /// `ids` and `actions` are little-endian u32 bytes of equal length — `ndarray.tobytes()`.
    /// Each index is decoded by the engine and refused if it is not legal, so a bad sample
    /// raises rather than playing an illegal move. A game may appear at most once per call.
    fn apply(&mut self, py: Python<'_>, ids: &[u8], actions: &[u8]) -> PyResult<()> {
        if ids.len() != actions.len() || ids.len() % 4 != 0 {
            return Err(PyValueError::new_err(
                "ids and actions must be u32 byte strings of the same length",
            ));
        }
        let n = self.games.len();
        let mut chosen: Vec<Option<usize>> = vec![None; n];
        for (id, action) in ids.chunks_exact(4).zip(actions.chunks_exact(4)) {
            let g = u32::from_le_bytes([id[0], id[1], id[2], id[3]]) as usize;
            let a = u32::from_le_bytes([action[0], action[1], action[2], action[3]]) as usize;
            if g >= n {
                return Err(PyIndexError::new_err(format!("game {g} out of range (0..{n})")));
            }
            if chosen[g].replace(a).is_some() {
                return Err(PyValueError::new_err(format!("game {g} named twice in one apply")));
            }
        }

        let per = n.div_ceil(self.threads.min(n));
        let work = |base: usize,
                    games: &mut [GameState],
                    decisions: &mut [u32],
                    chosen: &[Option<usize>]|
         -> Result<(), String> {
            for (offset, ((state, count), pick)) in
                games.iter_mut().zip(decisions.iter_mut()).zip(chosen).enumerate()
            {
                let Some(index) = *pick else { continue };
                let g = base + offset;
                let action = encode::decode_action(index, state)
                    .ok_or_else(|| format!("game {g}: action index {index} does not decode"))?;
                state
                    .apply(action)
                    .map_err(|e| format!("game {g}: `{action}` refused: {}", e.reason))?;
                *count += 1;
                advance_forced(state);
            }
            Ok(())
        };
        let (games, decisions) = (&mut self.games, &mut self.decisions);
        let result: Result<(), String> = py.detach(|| {
            if per == n {
                return work(0, games, decisions, &chosen);
            }
            std::thread::scope(|s| {
                let handles: Vec<_> = games
                    .chunks_mut(per)
                    .zip(decisions.chunks_mut(per))
                    .zip(chosen.chunks(per))
                    .enumerate()
                    .map(|(c, ((g, d), p))| s.spawn(move || work(c * per, g, d, p)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a GameBatch worker panicked"))
                    .collect::<Result<Vec<()>, String>>()
                    .map(|_| ())
            })
        });
        result.map_err(PyValueError::new_err)
    }

    /// Each game's result for `[p0, p1]`, f32 little-endian `[games × 2]` on `-1..1`.
    ///
    /// From `GameConfig::learning_value`, so an engine-declared stalemate is worth
    /// `stalemate_value` to both players, exactly as AlphaZero's value targets are.
    fn returns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let mut out = Vec::with_capacity(self.games.len() * 8);
        for (g, state) in self.games.iter().enumerate() {
            if !state.outcome.is_over() {
                return Err(PyRuntimeError::new_err(format!("game {g} is still running")));
            }
            for p in [Player::P0, Player::P1] {
                let v = 2.0 * self.config.learning_value(state.outcome, p) - 1.0;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(pyo3::types::PyBytes::new(py, &out))
    }

    /// Each game's outcome, named as `Game.outcome` names it.
    fn outcomes(&self) -> Vec<String> {
        self.games.iter().map(|g| outcome_name(g.outcome)).collect()
    }

    /// Decisions offered to the actor so far, per game — forced moves excluded.
    fn decisions(&self) -> Vec<u32> {
        self.decisions.clone()
    }

    /// Plies (turns) played so far, per game.
    fn plies(&self) -> Vec<u32> {
        self.games.iter().map(|g| g.ply).collect()
    }
}

// ================================================================= ReBeL worlds ==

/// A batch of sampled worlds for ReBeL subgame building (`py/duel52/rebel/builder.py`).
///
/// Holds the `GameState`s on the Rust side so a subgame of thousands of worlds never becomes
/// thousands of Python objects. Every bulk method releases the GIL and splits the work over
/// threads; results come back as little-endian `bytes` for `numpy.frombuffer` (the extension
/// is abi3, so it does not link numpy).
#[pyclass(name = "WorldSet", module = "duel52._engine")]
pub struct PyWorldSet {
    worlds: Vec<GameState>,
}

fn le_bytes<'py, T: Copy>(py: Python<'py>, v: &[T]) -> Bound<'py, pyo3::types::PyBytes> {
    // Plain integers and floats, little-endian on every platform this project targets.
    let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    pyo3::types::PyBytes::new(py, raw)
}

fn thread_count(threads: usize, work: usize) -> usize {
    let t = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    };
    t.clamp(1, work.max(1))
}

/// `f(i)` for every `i < n`, over `threads` scoped threads, results in index order.
fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, threads: usize, f: F) -> Vec<T> {
    let t = thread_count(threads, n);
    if t <= 1 || n < 64 {
        return (0..n).map(f).collect();
    }
    let chunk = n.div_ceil(t);
    let mut parts: Vec<Vec<T>> = Vec::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..t)
            .map(|k| {
                let f = &f;
                scope.spawn(move || {
                    let lo = (k * chunk).min(n);
                    let hi = ((k + 1) * chunk).min(n);
                    (lo..hi).map(f).collect::<Vec<T>>()
                })
            })
            .collect();
        for h in handles {
            parts.push(h.join().expect("a worker thread panicked"));
        }
    });
    parts.into_iter().flatten().collect()
}

fn bytes_u32(b: &[u8]) -> PyResult<Vec<u32>> {
    if b.len() % 4 != 0 {
        return Err(PyValueError::new_err("expected a u32 buffer"));
    }
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Per-world keys, in world order.
struct Keys {
    public: Vec<u64>,
    info0: Vec<u64>,
    info1: Vec<u64>,
    to_move: Vec<u8>,
    terminal: Vec<u8>,
    u0: Vec<f32>,
}

fn keys_of(worlds: &[GameState], threads: usize) -> Keys {
    let rows = par_map(worlds.len(), threads, |i| {
        let w = &worlds[i];
        (
            w.public_key(),
            w.info_key(Player::P0),
            w.info_key(Player::P1),
            w.to_move.idx() as u8,
            w.outcome.is_over() as u8,
            if w.outcome.is_over() { w.zero_sum_utility_p0() } else { 0.0 },
        )
    });
    let mut k = Keys {
        public: Vec::with_capacity(rows.len()),
        info0: Vec::with_capacity(rows.len()),
        info1: Vec::with_capacity(rows.len()),
        to_move: Vec::with_capacity(rows.len()),
        terminal: Vec::with_capacity(rows.len()),
        u0: Vec::with_capacity(rows.len()),
    };
    for (a, b, c, d, e, f) in rows {
        k.public.push(a);
        k.info0.push(b);
        k.info1.push(c);
        k.to_move.push(d);
        k.terminal.push(e);
        k.u0.push(f);
    }
    k
}

fn keys_dict<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, k: &Keys) -> PyResult<()> {
    d.set_item("public", le_bytes(py, &k.public))?;
    d.set_item("info0", le_bytes(py, &k.info0))?;
    d.set_item("info1", le_bytes(py, &k.info1))?;
    d.set_item("to_move", le_bytes(py, &k.to_move))?;
    d.set_item("terminal", le_bytes(py, &k.terminal))?;
    d.set_item("u0", le_bytes(py, &k.u0))?;
    Ok(())
}

#[pymethods]
impl PyWorldSet {
    #[new]
    fn new(games: Vec<PyRef<'_, PyGame>>) -> PyWorldSet {
        PyWorldSet {
            worlds: games.iter().map(|g| g.state.clone()).collect(),
        }
    }

    fn __len__(&self) -> usize {
        self.worlds.len()
    }

    /// World `i` as a `Game`.
    fn get(&self, i: usize) -> PyResult<PyGame> {
        self.worlds
            .get(i)
            .map(|w| PyGame { state: w.clone() })
            .ok_or_else(|| PyIndexError::new_err(format!("world {i} of {}", self.worlds.len())))
    }

    /// Every pairing `xs[i].splice(ys[j], owner)`, x-major: world `i * len(ys) + j`.
    /// `owner` is the player whose deck comes from `ys`.
    #[staticmethod]
    #[pyo3(signature = (xs, ys, owner, threads=0))]
    fn product(
        py: Python<'_>,
        xs: &PyWorldSet,
        ys: &PyWorldSet,
        owner: &str,
        threads: usize,
    ) -> PyResult<PyWorldSet> {
        let p = parse_player(owner)?;
        let (nx, ny) = (xs.worlds.len(), ys.worlds.len());
        if nx == 0 || ny == 0 {
            return Err(PyValueError::new_err("product of an empty world set"));
        }
        if !xs.worlds[0].config.variant.is_split() {
            return Err(PyValueError::new_err("splice needs a split-deck variant"));
        }
        let key = xs.worlds[0].public_key();
        if xs.worlds.iter().chain(&ys.worlds).any(|w| w.public_key() != key) {
            return Err(PyValueError::new_err("product of worlds from different public positions"));
        }
        let worlds = py.detach(|| {
            par_map(nx * ny, threads, |k| xs.worlds[k / ny].splice(&ys.worlds[k % ny], p))
        });
        Ok(PyWorldSet { worlds })
    }

    /// ReBeL's root for the player to move in `game`: up to K² worlds and their prior
    /// (`engine/src/rebel.rs::root_worlds`). `seeds` is `3·K` little-endian u64s, consumed as
    /// `duel.py` always consumed them, so a split-deck root is the world set `product` gave.
    /// Works in every variant: in the base game inconsistent pairs are dropped and the prior
    /// is weighted. Returns `(worlds, prior)`, the prior as little-endian f64 bytes.
    #[staticmethod]
    fn rebel_roots<'py>(
        py: Python<'py>,
        game: &PyGame,
        particles: usize,
        seeds: &[u8],
    ) -> PyResult<(PyWorldSet, Bound<'py, pyo3::types::PyBytes>)> {
        if particles == 0 {
            return Err(PyValueError::new_err("rebel_roots needs at least one particle"));
        }
        if seeds.len() != 8 * 3 * particles {
            return Err(PyValueError::new_err(format!(
                "rebel_roots needs 3·K = {} u64 seeds, got {} bytes",
                3 * particles,
                seeds.len()
            )));
        }
        if game.state.outcome.is_over() {
            return Err(PyValueError::new_err("rebel_roots on a finished game"));
        }
        let seeds: Vec<u64> = seeds
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        let state = &game.state;
        let (worlds, prior) =
            py.detach(|| duel52_engine::rebel::root_worlds(state, particles, &seeds));
        Ok((PyWorldSet { worlds }, le_bytes(py, &prior)))
    }

    /// The worlds at `indices` (a u32 buffer), in that order.
    fn select(&self, indices: &[u8]) -> PyResult<PyWorldSet> {
        let idx = bytes_u32(indices)?;
        let mut worlds = Vec::with_capacity(idx.len());
        for i in idx {
            worlds.push(
                self.worlds
                    .get(i as usize)
                    .ok_or_else(|| PyIndexError::new_err(format!("world {i}")))?
                    .clone(),
            );
        }
        Ok(PyWorldSet { worlds })
    }

    /// Per-world keys: `public`, `info0`, `info1` (u64), `to_move`, `terminal` (u8), `u0`
    /// (f32, the zero-sum utility for P0 where terminal).
    #[pyo3(signature = (threads=0))]
    fn keys<'py>(&self, py: Python<'py>, threads: usize) -> PyResult<Bound<'py, PyDict>> {
        let k = py.detach(|| keys_of(&self.worlds, threads));
        let d = PyDict::new(py);
        keys_dict(py, &d, &k)?;
        Ok(d)
    }

    /// Every child of every non-terminal world: one per legal action, each advanced past
    /// forced decisions (`engine/src/pbs.rs::expand`). Returns `(info, children)` where `info`
    /// holds `parent`, `legal_index`, `encoded` (u32 per child) plus the children's keys as in
    /// [`PyWorldSet::keys`].
    #[pyo3(signature = (threads=0))]
    fn expand<'py>(
        &self,
        py: Python<'py>,
        threads: usize,
    ) -> PyResult<(Bound<'py, PyDict>, PyWorldSet)> {
        let (parent, legal_index, encoded, children, keys) = py.detach(|| {
            let per_world = par_map(self.worlds.len(), threads, |i| {
                if self.worlds[i].outcome.is_over() {
                    Vec::new()
                } else {
                    duel52_engine::pbs::expand(&self.worlds[i])
                }
            });
            let mut parent = Vec::new();
            let mut legal_index = Vec::new();
            let mut encoded = Vec::new();
            let mut children = Vec::new();
            for (i, kids) in per_world.into_iter().enumerate() {
                for c in kids {
                    parent.push(i as u32);
                    legal_index.push(c.legal_index as u32);
                    encoded.push(c.encoded as u32);
                    children.push(c.state);
                }
            }
            let keys = keys_of(&children, threads);
            (parent, legal_index, encoded, children, keys)
        });
        let d = PyDict::new(py);
        d.set_item("parent", le_bytes(py, &parent))?;
        d.set_item("legal_index", le_bytes(py, &legal_index))?;
        d.set_item("encoded", le_bytes(py, &encoded))?;
        keys_dict(py, &d, &keys)?;
        Ok((d, PyWorldSet { worlds: children }))
    }

    /// Sparse observations: row `r` is world `indices[r]` seen by player `observers[r]`
    /// (u32 and u8 buffers). Returns `indptr` (u32, rows + 1), `index` (u32) and `value`
    /// (f32) in CSR form, plus `obs_dim`. The encoder is `engine/src/encode.rs`, as always.
    #[pyo3(signature = (indices, observers, threads=0))]
    fn encode_csr<'py>(
        &self,
        py: Python<'py>,
        indices: &[u8],
        observers: &[u8],
        threads: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let idx = bytes_u32(indices)?;
        if observers.len() != idx.len() {
            return Err(PyValueError::new_err("indices and observers differ in length"));
        }
        if let Some(&bad) = idx.iter().find(|&&i| i as usize >= self.worlds.len()) {
            return Err(PyIndexError::new_err(format!("world {bad} of {}", self.worlds.len())));
        }
        let dim = match self.worlds.first() {
            Some(w) => encode::obs_dim(&w.config),
            None => 0,
        };
        let rows = py.detach(|| {
            par_map(idx.len(), threads, |r| {
                let w = &self.worlds[idx[r] as usize];
                let who = if observers[r] == 0 { Player::P0 } else { Player::P1 };
                let mut dense = vec![0.0f32; dim];
                encode::encode_observation(w, who, &mut dense);
                let mut ix = Vec::new();
                let mut vx = Vec::new();
                for (j, &v) in dense.iter().enumerate() {
                    if v != 0.0 {
                        ix.push(j as u32);
                        vx.push(v);
                    }
                }
                (ix, vx)
            })
        });
        let mut indptr = Vec::with_capacity(rows.len() + 1);
        let mut index = Vec::new();
        let mut value = Vec::new();
        indptr.push(0u32);
        for (ix, vx) in rows {
            index.extend_from_slice(&ix);
            value.extend_from_slice(&vx);
            indptr.push(index.len() as u32);
        }
        let d = PyDict::new(py);
        d.set_item("indptr", le_bytes(py, &indptr))?;
        d.set_item("index", le_bytes(py, &index))?;
        d.set_item("value", le_bytes(py, &value))?;
        d.set_item("obs_dim", dim)?;
        Ok(d)
    }
}

/// One ReBeL solve in Rust (`engine/src/rebel.rs`), for the parity test and for anything in
/// Python that wants the engine's solver: build the subgame over `worlds` with `prior`, run
/// CFR with the `.d52nn` value net at `checkpoint`, and record σ at `sample_iter` (1-based).
///
/// Returns every tree index array and every result array the Python `Searcher.solve`
/// produces, as little-endian bytes (`i64` for indices, `u64` keys, `f64` values), so
/// `py/tests/test_rebel_parity.py` can compare the two field by field.
#[pyfunction]
#[pyo3(signature = (worlds, prior, checkpoint, sample_iter, max_depth=1, num_iters=64,
                    linear_update=true, dcfr=false, dcfr_alpha=1.5, dcfr_beta=0.0,
                    dcfr_gamma=2.0, threads=1))]
#[allow(clippy::too_many_arguments)]
fn rebel_solve<'py>(
    py: Python<'py>,
    worlds: &PyWorldSet,
    prior: &[u8],
    checkpoint: &str,
    sample_iter: usize,
    max_depth: usize,
    num_iters: usize,
    linear_update: bool,
    dcfr: bool,
    dcfr_alpha: f64,
    dcfr_beta: f64,
    dcfr_gamma: f64,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    use duel52_engine::rebel::{solve, SearchParams};
    if worlds.worlds.is_empty() {
        return Err(PyValueError::new_err("rebel_solve needs at least one world"));
    }
    if prior.len() != 8 * worlds.worlds.len() {
        return Err(PyValueError::new_err("prior must be one f64 per world"));
    }
    let prior: Vec<f64> = prior
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect();
    let config = worlds.worlds[0].config;
    let weights = duel52_engine::nn::Weights::load(std::path::Path::new(checkpoint), &config)
        .map_err(PyValueError::new_err)?;
    let net = duel52_engine::nn::MlpEvaluator::new(weights, &config);
    let params = SearchParams {
        max_depth,
        num_iters,
        linear_update,
        dcfr,
        dcfr_alpha,
        dcfr_beta,
        dcfr_gamma,
        ..SearchParams::default()
    };
    params.validate().map_err(PyValueError::new_err)?;
    if sample_iter == 0 || sample_iter > num_iters {
        return Err(PyValueError::new_err("sample_iter is 1-based and at most num_iters"));
    }
    let roots = worlds.worlds.clone();
    let s = py.detach(|| solve(roots, &prior, &net, &params, sample_iter, threads.max(1)));
    let t = &s.tree;
    let r = &s.result;
    let i64s = |v: &[usize]| v.iter().map(|&x| x as i64).collect::<Vec<i64>>();
    let d = PyDict::new(py);
    d.set_item("n", t.len())?;
    d.set_item("parent", le_bytes(py, &t.parent))?;
    d.set_item("node", le_bytes(py, &i64s(&t.node)))?;
    d.set_item("encoded", le_bytes(py, &t.encoded))?;
    d.set_item("level_start", le_bytes(py, &i64s(&t.level_start)))?;
    d.set_item("node_parent", le_bytes(py, &t.node_parent))?;
    d.set_item("node_key", le_bytes(py, &t.node_key))?;
    d.set_item("iset", le_bytes(py, &t.iset))?;
    d.set_item("iset_node", le_bytes(py, &i64s(&t.iset_node)))?;
    d.set_item("iset_key", le_bytes(py, &t.iset_key))?;
    d.set_item("iset_rep", le_bytes(py, &i64s(&t.iset_rep)))?;
    d.set_item("iset_off", le_bytes(py, &i64s(&t.iset_off)))?;
    d.set_item("iset_n", le_bytes(py, &i64s(&t.iset_n)))?;
    d.set_item("ia_iset", le_bytes(py, &i64s(&t.ia_iset)))?;
    d.set_item("ia_action", le_bytes(py, &i64s(&t.ia_action)))?;
    d.set_item("ia_of", le_bytes(py, &t.ia_of))?;
    for p in 0..2 {
        d.set_item(format!("leaf_row{p}"), le_bytes(py, &t.leaf_row[p]))?;
        d.set_item(format!("leaf_rep{p}"), le_bytes(py, &i64s(&t.leaf_rep[p])))?;
        d.set_item(format!("root_row{p}"), le_bytes(py, &t.root_row[p]))?;
        d.set_item(format!("root_key{p}"), le_bytes(py, &t.root_key[p]))?;
        d.set_item(format!("root_values{p}"), le_bytes(py, &r.root_values[p]))?;
        d.set_item(format!("root_weights{p}"), le_bytes(py, &r.root_weights[p]))?;
    }
    d.set_item("average", le_bytes(py, &r.average))?;
    d.set_item("sampled", le_bytes(py, &r.sampled))?;
    d.set_item("sampled_iter", r.sampled_iter)?;
    d.set_item("leaf_rows", s.leaf_rows)?;
    Ok(d)
}

#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__doc__", "Rust engine for Duel 52. Imported via the `duel52` package.")?;
    m.add("VERSION", duel52_engine::VERSION)?;
    m.add_class::<PyGame>()?;
    m.add_class::<PyGameBatch>()?;
    m.add_class::<PyAgent>()?;
    m.add_class::<PyWorldSet>()?;
    m.add_function(wrap_pyfunction!(rebel_solve, m)?)?;
    m.add_function(wrap_pyfunction!(random_play_stats, m)?)?;
    m.add_function(wrap_pyfunction!(power_reference, m)?)?;
    m.add_function(wrap_pyfunction!(ladder_agents, m)?)?;
    m.add_function(wrap_pyfunction!(encoding_spec, m)?)?;
    m.add_function(wrap_pyfunction!(lane_permutations, m)?)?;
    m.add_function(wrap_pyfunction!(lane_structure, m)?)?;
    m.add_function(wrap_pyfunction!(reserve_embedding, m)?)?;
    m.add_function(wrap_pyfunction!(replay_shard, m)?)?;
    Ok(())
}
