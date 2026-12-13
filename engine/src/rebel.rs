//! ReBeL's search in Rust: root sampling, the depth-limited subgame, CFR, and the PBS value
//! net at the leaves.
//!
//! `PLAN.md` item 9. ReBeL (Brown et al. 2020) acts by solving a small subgame over a
//! **public belief state** at every decision: sample the hidden cards each player might
//! hold, build the public tree a few decisions deep over every sampled world, run CFR on it
//! with a learned value net scoring the leaves, and act from the result. There is no policy
//! network; the decision *is* the solve.
//!
//! Python (`py/duel52/rebel/`) trains the value net and has its own copy of this search,
//! vectorised in numpy. This module is the same search, operation for operation, so that a
//! ReBeL checkpoint plays through the same [`crate::AgentSpec`] as every other agent —
//! `play`, `match`, `ladder`, `analyze`, `sandbox` and `--hint` — rather than only through
//! Python harnesses. The two are held together by `py/tests/test_rebel_parity.py`, which
//! hands both the same root worlds and the same stopping iteration and compares the tree,
//! the strategies and the root values; see "Parity" below.
//!
//! # The pieces, and where each lives in Python
//!
//! | here | Python | what |
//! |---|---|---|
//! | [`root_worlds`] | `duel.py::DuelAdapter.root` | K hypotheses per player, spliced into ≤ K² worlds with a prior |
//! | [`Tree::build`] | `tree.py::build_tree` | the public tree over every world, information sets, leaf rows |
//! | [`Cfr`] | `cfr.py::CFR` | linear CFR / CFR / DCFR, simultaneous updates, sampled iteration |
//! | [`LeafNet`] | `search.py::Searcher.solve` | embed leaf rows once, belief summaries per iteration |
//! | [`RebelAgent`] | `selfplay.py::RebelAgent` | test-time play, reusing a solve while the game stays in its tree |
//!
//! # Any ruleset the other agents play
//!
//! Nothing here names a rank or a variant. The engine supplies the rules through
//! [`crate::pbs::expand`], the information structure through [`GameState::info_key`] and
//! [`GameState::public_key`], and the sampling through [`GameState::determinize`],
//! [`GameState::determinize_public`] and [`GameState::splice_world`]. The last is the one
//! piece that differs by variant: in the split variants every pair of hypotheses is
//! consistent, and in the base game a pair is kept only when the shared deck can hold both,
//! with an importance weight that becomes the root prior. Reserve rulesets work because the
//! encoder and the policy-head indices come from [`crate::encode`], which already knows them.
//!
//! # Parity, and why it is not bit-exact
//!
//! The tree is exact: the same worlds, keys, node and information-set numbering, and action
//! order — every index is built by the same sort Python's `np.unique` performs. CFR is f64 in
//! both. The leaf values are not bit-exact, for the reason `nn/mlp.rs` gives for the
//! AlphaZero net: PyTorch reduces in a different order. So the parity test compares the
//! strategies and root values to a tolerance, and checks the tree for equality.
//!
//! ⚠️ **The strategies' tolerance is loose for a reason, and it grows with iterations.** Leaf
//! values agree to ~1e-7, and root values stay there. Regret matching divides small regrets
//! by their sum, so near a tie it magnifies that noise: perturbing *Python's own* leaf values
//! by 1e-7 moves its σ at iteration 64 by up to 0.06, the same size as the Rust/Python gap.
//! The test compares at 12 iterations (gap ≤ 2e-4). An exact tie is worst — on the empty
//! board the lane net gives three equal values in PyTorch and three differing in the last bit
//! here, and the split between the lanes differs by 0.02. Neither side is wrong; the game is
//! indifferent there.
//!
//! # Determinism
//!
//! Everything is a function of the inputs and of [`Rng`] draws made in a fixed order. The
//! threads used for expansion and embedding split work across rows and never change any
//! row's arithmetic, so the result does not depend on the thread count.

use std::path::PathBuf;
use std::sync::Arc;

use crate::action::Action;
use crate::agents::Agent;
use crate::config::GameConfig;
use crate::encode::{encode_action, encode_observation, obs_dim};
use crate::nn::MlpEvaluator;
use crate::player::Player;
use crate::rng::Rng;
use crate::state::GameState;

// ================================================================ parameters ==

/// Which strategy test-time play acts with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TestPolicy {
    /// σ at a stopping iteration drawn ∝ t — rebel's safe test-time policy, and the default.
    Sampled,
    /// The average strategy.
    Average,
}

/// rebel's `SubgameSolvingParams` plus the two root knobs, same names as
/// `py/duel52/rebel/config.py`'s `[env]` and `[env.subgame_params]`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SearchParams {
    /// K: hypotheses sampled per player at a root, for up to K² worlds.
    pub particles: usize,
    /// Depth of the public tree, in decisions (forced nodes are skipped).
    pub max_depth: usize,
    /// CFR iterations per solve; also the range of the random stopping iteration.
    pub num_iters: usize,
    /// Linear CFR: iteration t weighted ∝ t in regrets, the average strategy and root values.
    pub linear_update: bool,
    /// Discounted CFR, which excludes `linear_update`.
    pub dcfr: bool,
    pub dcfr_alpha: f64,
    pub dcfr_beta: f64,
    pub dcfr_gamma: f64,
    pub test_policy: TestPolicy,
    /// Keep acting from one solve while the true information set is still in its tree.
    pub sample_leaf: bool,
}

impl Default for SearchParams {
    /// `config.py`'s defaults, which is what a checkpoint without a `rebel_search` line was
    /// trained with.
    fn default() -> SearchParams {
        SearchParams {
            particles: 16,
            max_depth: 1,
            num_iters: 64,
            linear_update: true,
            dcfr: false,
            dcfr_alpha: 1.5,
            dcfr_beta: 0.0,
            dcfr_gamma: 2.0,
            test_policy: TestPolicy::Sampled,
            sample_leaf: true,
        }
    }
}

impl SearchParams {
    /// Read `key:value` pairs separated by commas, over `base`. Used for the checkpoint's
    /// `rebel_search` line and for an agent spec's `@…` overrides, so both spell the same.
    ///
    /// `depth` and `iters` are accepted as short forms of `max_depth` and `num_iters`, which
    /// is what a person typing an agent name reaches for. Unknown keys are errors.
    pub fn parse_over(base: SearchParams, text: &str) -> Result<SearchParams, String> {
        let mut p = base;
        for item in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (k, v) = item
                .split_once(':')
                .or_else(|| item.split_once('='))
                .ok_or_else(|| format!("rebel search `{item}` is not `key:value`"))?;
            let num = |v: &str| {
                v.parse::<usize>()
                    .map_err(|_| format!("rebel search `{k}`: `{v}` is not a whole number"))
            };
            let float = |v: &str| {
                v.parse::<f64>()
                    .map_err(|_| format!("rebel search `{k}`: `{v}` is not a number"))
            };
            let flag = |v: &str| match v {
                "1" | "true" => Ok(true),
                "0" | "false" => Ok(false),
                _ => Err(format!("rebel search `{k}`: `{v}` is not 0/1/true/false")),
            };
            match k {
                "particles" | "k" => p.particles = num(v)?,
                "max_depth" | "depth" => p.max_depth = num(v)?,
                "num_iters" | "iters" => p.num_iters = num(v)?,
                "linear_update" => p.linear_update = flag(v)?,
                "dcfr" => p.dcfr = flag(v)?,
                "dcfr_alpha" => p.dcfr_alpha = float(v)?,
                "dcfr_beta" => p.dcfr_beta = float(v)?,
                "dcfr_gamma" => p.dcfr_gamma = float(v)?,
                "test_policy" | "policy" => {
                    p.test_policy = match v {
                        "sampled" => TestPolicy::Sampled,
                        "average" => TestPolicy::Average,
                        _ => return Err(format!("rebel test_policy `{v}`: sampled or average")),
                    }
                }
                "sample_leaf" => p.sample_leaf = flag(v)?,
                _ => return Err(format!("unknown rebel search key `{k}`")),
            }
        }
        p.validate()?;
        Ok(p)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.particles == 0 {
            return Err("rebel needs at least one particle".into());
        }
        if self.max_depth == 0 {
            return Err("rebel needs a depth of at least 1".into());
        }
        if self.num_iters == 0 {
            return Err("rebel needs at least one CFR iteration".into());
        }
        if self.dcfr && self.linear_update {
            return Err("rebel: dcfr and linear_update exclude each other".into());
        }
        Ok(())
    }

    /// The `rebel_search` header value, in a fixed key order.
    pub fn to_header(&self) -> String {
        format!(
            "particles:{},max_depth:{},num_iters:{},linear_update:{},dcfr:{},dcfr_alpha:{},\
             dcfr_beta:{},dcfr_gamma:{},test_policy:{},sample_leaf:{}",
            self.particles,
            self.max_depth,
            self.num_iters,
            self.linear_update as u8,
            self.dcfr as u8,
            self.dcfr_alpha,
            self.dcfr_beta,
            self.dcfr_gamma,
            match self.test_policy {
                TestPolicy::Sampled => "sampled",
                TestPolicy::Average => "average",
            },
            self.sample_leaf as u8,
        )
    }
}

// ================================================================ the root ==

/// The worlds of a search root and their prior, for the player to move in `state`.
///
/// `seeds` is `3 · particles` long and is consumed exactly as `duel.py`'s `root` consumes it,
/// which is what lets Python call this function and get the worlds it always got:
///
/// - `xs[0] = determinize(me, seeds[0])` — the actor's true information, hidden cards redealt;
/// - `xs[i] = determinize_public(seeds[i])`, `i < K` — what the opponent's view allows;
/// - `ys[j] = determinize(me, seeds[K + j])` — what the actor cannot rule out;
/// - `seeds[2K]` seeds the deal of chance cards in the base game (split never reads it).
///
/// Every `xs[i]` is paired with every `ys[j]`, x-major, through
/// [`GameState::splice_world`]. In the split variants all K² pairs survive with equal weight
/// and the prior is exactly `1 / K²`, as before. In the base game an inconsistent pair is
/// dropped and the rest are weighted. `ys[0]` there is `xs[0]` itself, so the true
/// information set is always in the tree even if every other pairing with it fails.
pub fn root_worlds(state: &GameState, particles: usize, seeds: &[u64]) -> (Vec<GameState>, Vec<f64>) {
    assert!(particles > 0, "a root needs at least one particle");
    assert!(seeds.len() >= 3 * particles, "root_worlds needs 3·K seeds");
    let me = state.acting_player();
    let other = me.other();
    let mut xs = Vec::with_capacity(particles);
    xs.push(state.determinize(me, &mut Rng::new(seeds[0])));
    for &s in &seeds[1..particles] {
        xs.push(state.determinize_public(&mut Rng::new(s)));
    }
    let split = state.config.variant.is_split();
    let mut ys = Vec::with_capacity(particles);
    for (j, &s) in seeds[particles..2 * particles].iter().enumerate() {
        if j == 0 && !split {
            ys.push(xs[0].clone());
        } else {
            ys.push(state.determinize(me, &mut Rng::new(s)));
        }
    }
    let mut chance = Rng::new(seeds[2 * particles]);
    let mut worlds = Vec::with_capacity(particles * particles);
    let mut logw = Vec::with_capacity(particles * particles);
    for x in &xs {
        for y in &ys {
            if let Some((w, lw)) = x.splice_world(y, other, &mut chance) {
                worlds.push(w);
                logw.push(lw);
            }
        }
    }
    let top = logw.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let raw: Vec<f64> = logw.iter().map(|&l| (l - top).exp()).collect();
    let total: f64 = raw.iter().sum();
    let prior = raw.iter().map(|&r| r / total).collect();
    (worlds, prior)
}

// ================================================================ the tree ==

/// Sorted unique `(a, b)` pairs over a list: `(first index, inverse)`, matching
/// `tree.py::_pair_unique` (a stable sort, so `first` is the earliest occurrence).
fn pair_unique(a: &[i64], b: &[u64]) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..a.len()).collect();
    order.sort_by(|&i, &j| (a[i], b[i]).cmp(&(a[j], b[j])).then(i.cmp(&j)));
    let mut first = Vec::new();
    let mut inverse = vec![0usize; a.len()];
    for (k, &i) in order.iter().enumerate() {
        if k == 0 || (a[i], b[i]) != (a[order[k - 1]], b[order[k - 1]]) {
            first.push(i);
        }
        inverse[i] = first.len() - 1;
    }
    (first, inverse)
}

/// Keys of one world, as `WorldSet.keys` reports them.
#[derive(Clone, Copy)]
struct WorldKeys {
    public: u64,
    info: [u64; 2],
    to_move: u8,
    terminal: bool,
    u0: f32,
}

fn keys_of(w: &GameState) -> WorldKeys {
    let terminal = w.outcome.is_over();
    WorldKeys {
        public: w.public_key(),
        info: [w.info_key(Player::P0), w.info_key(Player::P1)],
        to_move: w.to_move.idx() as u8,
        terminal,
        u0: if terminal { w.zero_sum_utility_p0() } else { 0.0 },
    }
}

/// The depth-limited subgame as flat arrays over worlds — `tree.py::SubgameTree`, field for
/// field. World indices are global across levels, level-major.
pub struct Tree {
    pub max_depth: usize,
    pub worlds: Vec<GameState>,
    pub parent: Vec<i64>,
    pub level: Vec<usize>,
    pub node: Vec<usize>,
    pub to_move: Vec<u8>,
    pub terminal: Vec<bool>,
    pub u0: Vec<f32>,
    pub info: [Vec<u64>; 2],
    pub prior: Vec<f64>,
    pub internal: Vec<bool>,
    pub leaf: Vec<bool>,
    pub encoded: Vec<i64>,
    pub level_start: Vec<usize>,
    pub node_parent: Vec<i64>,
    pub node_key: Vec<u64>,
    pub node_level: Vec<usize>,
    pub iset: Vec<i64>,
    pub iset_player: Vec<u8>,
    pub iset_node: Vec<usize>,
    pub iset_key: Vec<u64>,
    pub iset_rep: Vec<usize>,
    pub iset_off: Vec<usize>,
    pub iset_n: Vec<usize>,
    pub ia_iset: Vec<usize>,
    pub ia_action: Vec<usize>,
    pub ia_of: Vec<i64>,
    pub leaf_row: [Vec<i64>; 2],
    pub leaf_rep: [Vec<usize>; 2],
    pub leaf_row_node: [Vec<usize>; 2],
    pub root_row: [Vec<i64>; 2],
    pub root_rep: [Vec<usize>; 2],
    pub root_key: [Vec<u64>; 2],
}

impl Tree {
    /// Expand `roots` to `max_depth` decisions. `prior` has one entry per root world.
    ///
    /// # Panics
    ///
    /// If the roots do not share a public state, or if two worlds in one information set
    /// offer different actions — which would mean [`GameState::info_key`] misses something
    /// the legal set depends on, a bug in the key rather than in the caller.
    pub fn build(roots: Vec<GameState>, prior: &[f64], max_depth: usize, threads: usize) -> Tree {
        let n0 = roots.len();
        assert!(n0 > 0, "a subgame needs at least one root world");
        assert_eq!(prior.len(), n0, "prior must have one entry per root world");
        let root_keys: Vec<WorldKeys> = par_map(n0, threads, |i| keys_of(&roots[i]));
        assert!(
            root_keys.iter().all(|k| k.public == root_keys[0].public),
            "root worlds must share one public state"
        );

        let mut worlds = roots;
        let mut keys = root_keys;
        let mut parent = vec![-1i64; n0];
        let mut level = vec![0usize; n0];
        let mut node = vec![0usize; n0];
        let mut encoded = vec![-1i64; n0];
        let mut prior_a = prior.to_vec();
        let mut level_start = vec![0usize];
        let mut node_parent = vec![-1i64];
        let mut node_key = vec![keys[0].public];
        let mut node_level = vec![0usize];

        let (mut lo, mut hi) = (0usize, n0);
        for d in 0..max_depth {
            if keys[lo..hi].iter().all(|k| k.terminal) {
                break;
            }
            let per_world = par_map(hi - lo, threads, |i| {
                let w = &worlds[lo + i];
                if w.outcome.is_over() {
                    Vec::new()
                } else {
                    crate::pbs::expand(w)
                }
            });
            let mut kid_parent = Vec::new();
            let mut kid_enc = Vec::new();
            let mut kids = Vec::new();
            for (i, children) in per_world.into_iter().enumerate() {
                for c in children {
                    kid_parent.push(lo + i);
                    kid_enc.push(c.encoded as i64);
                    kids.push(c.state);
                }
            }
            if kids.is_empty() {
                break;
            }
            let kid_keys: Vec<WorldKeys> = par_map(kids.len(), threads, |i| keys_of(&kids[i]));
            let pnode: Vec<i64> = kid_parent.iter().map(|&p| node[p] as i64).collect();
            let pubs: Vec<u64> = kid_keys.iter().map(|k| k.public).collect();
            let (first, inverse) = pair_unique(&pnode, &pubs);
            let base = node_key.len();
            for &f in &first {
                node_parent.push(pnode[f]);
                node_key.push(pubs[f]);
                node_level.push(d + 1);
            }
            let start = worlds.len();
            level_start.push(start);
            for (k, state) in kids.into_iter().enumerate() {
                parent.push(kid_parent[k] as i64);
                level.push(d + 1);
                node.push(base + inverse[k]);
                encoded.push(kid_enc[k]);
                prior_a.push(prior_a[kid_parent[k]]);
                worlds.push(state);
            }
            keys.extend(kid_keys);
            lo = start;
            hi = worlds.len();
        }

        let n = worlds.len();
        let to_move: Vec<u8> = keys.iter().map(|k| k.to_move).collect();
        let terminal: Vec<bool> = keys.iter().map(|k| k.terminal).collect();
        let u0: Vec<f32> = keys.iter().map(|k| k.u0).collect();
        let info = [
            keys.iter().map(|k| k.info[0]).collect::<Vec<u64>>(),
            keys.iter().map(|k| k.info[1]).collect::<Vec<u64>>(),
        ];
        let mut internal = vec![false; n];
        for &p in &parent {
            if p >= 0 {
                internal[p as usize] = true;
            }
        }
        let leaf: Vec<bool> = (0..n).map(|i| !terminal[i] && !internal[i]).collect();
        assert!(
            !(0..n).any(|i| internal[i] && terminal[i]),
            "a terminal world has children"
        );

        // ---- information sets of internal worlds ---------------------------------------
        let iw: Vec<usize> = (0..n).filter(|&i| internal[i]).collect();
        let iw_node: Vec<i64> = iw.iter().map(|&w| node[w] as i64).collect();
        let mover_key: Vec<u64> = iw.iter().map(|&w| info[to_move[w] as usize][w]).collect();
        let (first, inv) = pair_unique(&iw_node, &mover_key);
        let mut iset = vec![-1i64; n];
        for (k, &w) in iw.iter().enumerate() {
            iset[w] = inv[k] as i64;
        }
        let iset_rep: Vec<usize> = first.iter().map(|&f| iw[f]).collect();
        let iset_player: Vec<u8> = iset_rep.iter().map(|&w| to_move[w]).collect();
        let iset_node: Vec<usize> = iset_rep.iter().map(|&w| node[w]).collect();
        let iset_key: Vec<u64> = first.iter().map(|&f| mover_key[f]).collect();
        let n_isets = first.len();

        // The canonical action list of an information set: its representative's children,
        // sorted by encoded action.
        let mut rep_children: Vec<usize> = (0..n)
            .filter(|&c| parent[c] >= 0 && iset_rep[iset[parent[c] as usize] as usize] == parent[c] as usize)
            .collect();
        rep_children.sort_by_key(|&c| (iset[parent[c] as usize], encoded[c], c));
        let ia_iset: Vec<usize> = rep_children.iter().map(|&c| iset[parent[c] as usize] as usize).collect();
        let ia_action: Vec<usize> = rep_children.iter().map(|&c| encoded[c] as usize).collect();
        let mut iset_n = vec![0usize; n_isets];
        for &i in &ia_iset {
            iset_n[i] += 1;
        }
        let mut iset_off = vec![0usize; n_isets];
        for i in 1..n_isets {
            iset_off[i] = iset_off[i - 1] + iset_n[i - 1];
        }
        let mut ia_of = vec![-1i64; n];
        let mut kids_per_world = vec![0usize; n];
        for c in 0..n {
            if parent[c] < 0 {
                continue;
            }
            let p = parent[c] as usize;
            kids_per_world[p] += 1;
            let i = iset[p] as usize;
            let acts = &ia_action[iset_off[i]..iset_off[i] + iset_n[i]];
            let pos = acts.binary_search(&(encoded[c] as usize)).unwrap_or_else(|_| {
                panic!(
                    "two worlds in one information set offer different actions — the \
                     information key does not capture something the legal set depends on"
                )
            });
            ia_of[c] = (iset_off[i] + pos) as i64;
        }
        for &w in &iw {
            assert_eq!(
                kids_per_world[w],
                iset_n[iset[w] as usize],
                "a world offers a strict subset of its information set's actions"
            );
        }

        // ---- rows the value net scores ----------------------------------------------------
        let lw: Vec<usize> = (0..n).filter(|&i| leaf[i]).collect();
        let lw_node: Vec<i64> = lw.iter().map(|&w| node[w] as i64).collect();
        let mut leaf_row = [vec![-1i64; n], vec![-1i64; n]];
        let mut leaf_rep: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut leaf_row_node: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let keys_p: Vec<u64> = lw.iter().map(|&w| info[p][w]).collect();
            let (f, inv_p) = pair_unique(&lw_node, &keys_p);
            for (k, &w) in lw.iter().enumerate() {
                leaf_row[p][w] = inv_p[k] as i64;
            }
            leaf_rep[p] = f.iter().map(|&i| lw[i]).collect();
            leaf_row_node[p] = f.iter().map(|&i| node[lw[i]]).collect();
        }
        let mut root_row = [vec![-1i64; n], vec![-1i64; n]];
        let mut root_rep: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut root_key: [Vec<u64>; 2] = [Vec::new(), Vec::new()];
        let zeros = vec![0i64; n0];
        for p in 0..2 {
            let (f, inv_p) = pair_unique(&zeros, &info[p][..n0]);
            for w in 0..n0 {
                root_row[p][w] = inv_p[w] as i64;
            }
            root_rep[p] = f.clone();
            root_key[p] = f.iter().map(|&i| info[p][i]).collect();
        }

        Tree {
            max_depth,
            worlds,
            parent,
            level,
            node,
            to_move,
            terminal,
            u0,
            info,
            prior: prior_a,
            internal,
            leaf,
            encoded,
            level_start,
            node_parent,
            node_key,
            node_level,
            iset,
            iset_player,
            iset_node,
            iset_key,
            iset_rep,
            iset_off,
            iset_n,
            ia_iset,
            ia_action,
            ia_of,
            leaf_row,
            leaf_rep,
            leaf_row_node,
            root_row,
            root_rep,
            root_key,
        }
    }

    pub fn len(&self) -> usize {
        self.parent.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    pub fn n_ia(&self) -> usize {
        self.ia_iset.len()
    }

    pub fn root_count(&self) -> usize {
        self.level_start.get(1).copied().unwrap_or(self.len())
    }

    /// The information set of `node` with `key`, if the tree holds it.
    pub fn find_iset(&self, node: usize, key: u64) -> Option<usize> {
        (0..self.iset_node.len()).find(|&i| self.iset_node[i] == node && self.iset_key[i] == key)
    }

    /// The child of public node `node` with public key `key`, if any.
    pub fn child_node(&self, node: usize, key: u64) -> Option<usize> {
        (0..self.node_key.len()).find(|&i| self.node_parent[i] == node as i64 && self.node_key[i] == key)
    }

    /// The encoded actions of information set `i`, ascending.
    pub fn iset_actions(&self, i: usize) -> &[usize] {
        &self.ia_action[self.iset_off[i]..self.iset_off[i] + self.iset_n[i]]
    }
}

// ================================================================ leaf values ==

/// The PBS value net over one tree's leaves: every leaf row embedded and pre-activated once,
/// then per CFR iteration the belief summaries, two projections per public leaf, and a
/// `finish` per row. `search.py::Searcher.solve`'s closures, as a struct.
pub struct LeafNet<'a> {
    net: &'a MlpEvaluator,
    width: usize,
    vh: usize,
    leaf_idx: Vec<usize>,
    n_nodes: usize,
    /// Per player: `rows × width` embeddings and `rows × value_hidden` pre-activations.
    emb: [Vec<f32>; 2],
    pre: [Vec<f32>; 2],
    /// Per player, per row: the row's leaf node, as an index into the sorted leaf nodes.
    row_node: [Vec<usize>; 2],
    /// Per player, per leaf world: its row.
    rows_of: [Vec<usize>; 2],
    fallback: [(Vec<f32>, Vec<f32>); 2],
}

impl<'a> LeafNet<'a> {
    pub fn new(tree: &Tree, net: &'a MlpEvaluator, threads: usize) -> LeafNet<'a> {
        let width = net.embed_width();
        let vh = net.value_hidden();
        let leaf_idx: Vec<usize> = (0..tree.len()).filter(|&i| tree.leaf[i]).collect();
        let mut leaf_nodes: Vec<usize> = leaf_idx.iter().map(|&w| tree.node[w]).collect();
        leaf_nodes.sort_unstable();
        leaf_nodes.dedup();
        let n_nodes = leaf_nodes.len();
        let mut emb: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut pre: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut row_node: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut rows_of: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let reps = &tree.leaf_rep[p];
            emb[p] = embed_worlds(net, &tree.worlds, reps, Player::from_index(p), threads);
            let mut out = vec![0.0f32; reps.len() * vh];
            for r in 0..reps.len() {
                net.value_pre(&emb[p][r * width..(r + 1) * width], &mut out[r * vh..(r + 1) * vh]);
            }
            pre[p] = out;
            row_node[p] = tree.leaf_row_node[p]
                .iter()
                .map(|nd| leaf_nodes.binary_search(nd).expect("a leaf row's node is a leaf node"))
                .collect();
            rows_of[p] = leaf_idx.iter().map(|&w| tree.leaf_row[p][w] as usize).collect();
        }
        let mut me = LeafNet {
            net,
            width,
            vh,
            leaf_idx,
            n_nodes,
            emb,
            pre,
            row_node,
            rows_of,
            fallback: [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())],
        };
        if !me.leaf_idx.is_empty() {
            let prior_leaf: Vec<f64> = me.leaf_idx.iter().map(|&w| tree.prior[w]).collect();
            me.fallback = [me.summary(0, &prior_leaf), me.summary(1, &prior_leaf)];
        }
        me
    }

    pub fn leaf_indices(&self) -> &[usize] {
        &self.leaf_idx
    }

    pub fn rows(&self, p: usize) -> usize {
        self.row_node[p].len()
    }

    /// `(num, den)` per leaf node: the q-weighted sum of player `p`'s row embeddings.
    fn summary(&self, p: usize, q: &[f64]) -> (Vec<f32>, Vec<f32>) {
        let rows = self.rows(p);
        let mut big_q = vec![0.0f64; rows];
        for (k, &row) in self.rows_of[p].iter().enumerate() {
            big_q[row] += q[k];
        }
        let w = self.width;
        let mut num = vec![0.0f32; self.n_nodes * w];
        let mut den = vec![0.0f32; self.n_nodes];
        for row in 0..rows {
            let qr = big_q[row] as f32;
            let nd = self.row_node[p][row];
            let e = &self.emb[p][row * w..(row + 1) * w];
            for (acc, &ej) in num[nd * w..(nd + 1) * w].iter_mut().zip(e) {
                *acc += qr * ej;
            }
            den[nd] += qr;
        }
        (num, den)
    }

    /// Leaf values for both players given the joint weight `q` of every leaf world, in
    /// [`Self::leaf_indices`] order.
    pub fn values(&self, q: &[f64]) -> [Vec<f64>; 2] {
        let w = self.width;
        let vh = self.vh;
        let mut s: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let (num, den) = self.summary(p, q);
            let (fnum, fden) = &self.fallback[p];
            let mut out = vec![0.0f32; self.n_nodes * w];
            for nd in 0..self.n_nodes {
                let use_q = den[nd] > 1e-12;
                let d = if use_q { den[nd] } else { fden[nd] }.max(1e-30);
                for j in 0..w {
                    let x = if use_q { num[nd * w + j] } else { fnum[nd * w + j] };
                    out[nd * w + j] = x / d;
                }
            }
            s[p] = out;
        }
        let mut result = [vec![0.0f64; self.leaf_idx.len()], vec![0.0f64; self.leaf_idx.len()]];
        let mut ps = vec![0.0f32; self.n_nodes * vh];
        let mut po = vec![0.0f32; self.n_nodes * vh];
        let mut z = vec![0.0f32; vh];
        for p in 0..2 {
            if self.rows(p) == 0 {
                continue;
            }
            for nd in 0..self.n_nodes {
                self.net
                    .belief_proj(true, &s[p][nd * w..(nd + 1) * w], &mut ps[nd * vh..(nd + 1) * vh]);
                self.net.belief_proj(
                    false,
                    &s[1 - p][nd * w..(nd + 1) * w],
                    &mut po[nd * vh..(nd + 1) * vh],
                );
            }
            let mut v_row = vec![0.0f32; self.rows(p)];
            for (row, v) in v_row.iter_mut().enumerate() {
                let nd = self.row_node[p][row];
                for j in 0..vh {
                    z[j] = self.pre[p][row * vh + j] + ps[nd * vh + j] + po[nd * vh + j];
                }
                *v = self.net.value_finish(&z);
            }
            for (k, &row) in self.rows_of[p].iter().enumerate() {
                result[p][k] = v_row[row] as f64;
            }
        }
        result
    }
}

/// Embeddings of `worlds[reps[r]]` seen by `observer`, `reps.len() × width`, row-major.
///
/// Encoded and embedded in chunks so a large subgame never holds every dense observation at
/// once, and spread over `threads` by chunk — each row's arithmetic is the same whichever
/// thread runs it, so the result does not depend on the thread count.
fn embed_worlds(
    net: &MlpEvaluator,
    worlds: &[GameState],
    reps: &[usize],
    observer: Player,
    threads: usize,
) -> Vec<f32> {
    const CHUNK: usize = 64;
    let width = net.embed_width();
    if reps.is_empty() {
        return Vec::new();
    }
    let od = obs_dim(&worlds[reps[0]].config);
    let chunks = reps.len().div_ceil(CHUNK);
    let parts = par_map(chunks, threads, |c| {
        let rows = &reps[c * CHUNK..((c + 1) * CHUNK).min(reps.len())];
        let mut xs = vec![0.0f32; rows.len() * od];
        for (r, &w) in rows.iter().enumerate() {
            encode_observation(&worlds[w], observer, &mut xs[r * od..(r + 1) * od]);
        }
        let mut out = vec![0.0f32; rows.len() * width];
        let mut scratch = net.batch_scratch(rows.len());
        net.embed_batch(&xs, rows.len(), &mut out, &mut scratch);
        out
    });
    parts.concat()
}

// ================================================================ CFR ==

/// The result of one solve: `cfr.py::CFRResult`.
pub struct CfrResult {
    /// The average strategy, per information-set action.
    pub average: Vec<f64>,
    /// σ at the stopping iteration t*.
    pub sampled: Vec<f64>,
    pub sampled_iter: usize,
    /// Per player: the conditional value of each root information set, the training target.
    pub root_values: [Vec<f64>; 2],
    /// Per player: each root information set's prior mass.
    pub root_weights: [Vec<f64>; 2],
    pub iters: usize,
}

struct Level {
    c: Vec<usize>,
    p: Vec<usize>,
    ia: Vec<usize>,
    mover: Vec<u8>,
}

/// CFR over a [`Tree`], vectorised over worlds exactly as `cfr.py::CFR` is.
pub struct Cfr<'t> {
    t: &'t Tree,
    params: SearchParams,
    levels: Vec<Level>,
}

impl<'t> Cfr<'t> {
    pub fn new(t: &'t Tree, params: SearchParams) -> Cfr<'t> {
        let mut levels = Vec::new();
        for lvl in 1..t.level_start.len() {
            let lo = t.level_start[lvl];
            let hi = t.level_start.get(lvl + 1).copied().unwrap_or(t.len());
            let c: Vec<usize> = (lo..hi).collect();
            let p: Vec<usize> = c.iter().map(|&x| t.parent[x] as usize).collect();
            let ia: Vec<usize> = c.iter().map(|&x| t.ia_of[x] as usize).collect();
            let mover: Vec<u8> = p.iter().map(|&x| t.to_move[x]).collect();
            levels.push(Level { c, p, ia, mover });
        }
        Cfr { t, params, levels }
    }

    fn regret_match(&self, r: &[f64]) -> Vec<f64> {
        let t = self.t;
        let mut denom = vec![0.0f64; t.iset_n.len()];
        for (k, &i) in t.ia_iset.iter().enumerate() {
            denom[i] += r[k].max(0.0);
        }
        (0..r.len())
            .map(|k| {
                let d = denom[t.ia_iset[k]];
                if d > 0.0 {
                    r[k].max(0.0) / d
                } else {
                    1.0 / t.iset_n[t.ia_iset[k]] as f64
                }
            })
            .collect()
    }

    fn normalize(&self, s: &[f64]) -> Vec<f64> {
        let t = self.t;
        let mut denom = vec![0.0f64; t.iset_n.len()];
        for (k, &i) in t.ia_iset.iter().enumerate() {
            denom[i] += s[k];
        }
        (0..s.len())
            .map(|k| {
                let d = denom[t.ia_iset[k]];
                if d > 0.0 {
                    s[k] / d
                } else {
                    1.0 / t.iset_n[t.ia_iset[k]] as f64
                }
            })
            .collect()
    }

    fn reaches(&self, sigma: &[f64]) -> [Vec<f64>; 2] {
        let n = self.t.len();
        let mut reach = [vec![1.0f64; n], vec![1.0f64; n]];
        for l in &self.levels {
            for k in 0..l.c.len() {
                let s = sigma[l.ia[k]];
                let (r0, r1) = (reach[0][l.p[k]], reach[1][l.p[k]]);
                reach[0][l.c[k]] = if l.mover[k] == 0 { r0 * s } else { r0 };
                reach[1][l.c[k]] = if l.mover[k] == 1 { r1 * s } else { r1 };
            }
        }
        reach
    }

    /// Run `num_iters` iterations, recording σ at `sample_iter` (1-based).
    pub fn run(&self, leaf: &LeafNet, num_iters: usize, sample_iter: usize) -> CfrResult {
        let t = self.t;
        let p_ = &self.params;
        let n = t.len();
        let n_ia = t.n_ia();
        let n0 = t.root_count();
        let mut r = vec![0.0f64; n_ia];
        let mut s = vec![0.0f64; n_ia];
        let mut sampled: Option<Vec<f64>> = None;
        let mut root_sum = [vec![0.0f64; t.root_rep[0].len()], vec![0.0f64; t.root_rep[1].len()]];
        let mut weight_sum = 0.0f64;
        let mut root_w = [vec![0.0f64; t.root_rep[0].len()], vec![0.0f64; t.root_rep[1].len()]];
        for pl in 0..2 {
            for w in 0..n0 {
                root_w[pl][t.root_row[pl][w] as usize] += t.prior[w];
            }
        }
        let mut v = [vec![0.0f64; n], vec![0.0f64; n]];
        for w in 0..n {
            if t.terminal[w] {
                v[0][w] = t.u0[w] as f64;
                v[1][w] = -(t.u0[w] as f64);
            }
        }
        let leaf_idx = leaf.leaf_indices();
        for it in 1..=num_iters {
            let sigma = if n_ia > 0 { self.regret_match(&r) } else { r.clone() };
            if it == sample_iter {
                sampled = Some(sigma.clone());
            }
            let reach = self.reaches(&sigma);
            if !leaf_idx.is_empty() {
                let q: Vec<f64> = leaf_idx
                    .iter()
                    .map(|&w| t.prior[w] * reach[0][w] * reach[1][w])
                    .collect();
                let lv = leaf.values(&q);
                for (k, &w) in leaf_idx.iter().enumerate() {
                    v[0][w] = lv[0][k];
                    v[1][w] = lv[1][k];
                }
            }
            // Backward: internal worlds take the σ-weighted mean of their children, summed
            // from 0.0 in child order as `np.bincount` does.
            for l in self.levels.iter().rev() {
                let lo = *l.p.iter().min().expect("a level has children");
                let hi = *l.p.iter().max().expect("a level has children");
                let mut acc0 = vec![0.0f64; hi - lo + 1];
                let mut acc1 = vec![0.0f64; hi - lo + 1];
                for k in 0..l.c.len() {
                    let sg = sigma[l.ia[k]];
                    acc0[l.p[k] - lo] += sg * v[0][l.c[k]];
                    acc1[l.p[k] - lo] += sg * v[1][l.c[k]];
                }
                for &pw in &l.p {
                    v[0][pw] = acc0[pw - lo];
                    v[1][pw] = acc1[pw - lo];
                }
            }
            // Regrets.
            let mut inst = vec![0.0f64; n_ia];
            for l in &self.levels {
                for k in 0..l.c.len() {
                    let (c, p) = (l.c[k], l.p[k]);
                    let m = l.mover[k] as usize;
                    let cf = t.prior[p] * if m == 0 { reach[1][p] } else { reach[0][p] };
                    inst[l.ia[k]] += cf * (v[m][c] - v[m][p]);
                }
            }
            let own: Vec<f64> = t
                .ia_iset
                .iter()
                .map(|&i| reach[t.iset_player[i] as usize][t.iset_rep[i]])
                .collect();
            let w_it;
            if p_.dcfr {
                let itf = it as f64;
                let a = itf.powf(p_.dcfr_alpha) / (itf.powf(p_.dcfr_alpha) + 1.0);
                let b = itf.powf(p_.dcfr_beta) / (itf.powf(p_.dcfr_beta) + 1.0);
                let g = (itf / (itf + 1.0)).powf(p_.dcfr_gamma);
                for k in 0..n_ia {
                    r[k] += inst[k];
                    r[k] = if r[k] > 0.0 { r[k] * a } else { r[k] * b };
                    s[k] = s[k] * g + own[k] * sigma[k];
                }
                w_it = 1.0;
            } else if p_.linear_update {
                let itf = it as f64;
                for k in 0..n_ia {
                    r[k] += itf * inst[k];
                    s[k] += itf * own[k] * sigma[k];
                }
                w_it = itf;
            } else {
                for k in 0..n_ia {
                    r[k] += inst[k];
                    s[k] += own[k] * sigma[k];
                }
                w_it = 1.0;
            }
            // Root values under this iteration's strategy, conditional per root infoset.
            for pl in 0..2 {
                let mut num = vec![0.0f64; root_w[pl].len()];
                for w in 0..n0 {
                    num[t.root_row[pl][w] as usize] += t.prior[w] * v[pl][w];
                }
                for (k, acc) in root_sum[pl].iter_mut().enumerate() {
                    *acc += w_it * if root_w[pl][k] > 0.0 { num[k] / root_w[pl][k] } else { 0.0 };
                }
            }
            weight_sum += w_it;
        }
        let average = if n_ia > 0 { self.normalize(&s) } else { s };
        let sampled = sampled.unwrap_or_else(|| average.clone());
        let ws = weight_sum.max(1e-12);
        CfrResult {
            average,
            sampled,
            sampled_iter: sample_iter,
            root_values: [
                root_sum[0].iter().map(|x| x / ws).collect(),
                root_sum[1].iter().map(|x| x / ws).collect(),
            ],
            root_weights: root_w,
            iters: num_iters,
        }
    }
}

/// rebel's random stopping iteration: uniform for self-play, ∝ t for test-time play under
/// linear CFR (which matches the linearly weighted average). 1-based.
pub fn sample_iteration(num_iters: usize, rng: &mut Rng, linear: bool) -> usize {
    if linear {
        let total = (num_iters * (num_iters + 1) / 2) as u64;
        let mut x = rng.below(total);
        for t in 1..=num_iters {
            if x < t as u64 {
                return t;
            }
            x -= t as u64;
        }
        num_iters
    } else {
        1 + rng.index(num_iters)
    }
}

/// One solve: the tree, the CFR result, and the timings worth logging.
pub struct Solve {
    pub tree: Tree,
    pub result: CfrResult,
    pub leaf_rows: usize,
}

impl Solve {
    /// The strategy at information set `i`: `sampled` or `average`, clipped at zero and
    /// renormalised, uniform if it sums to nothing — `search.py::Solve.policy`.
    pub fn policy(&self, i: usize, which: TestPolicy) -> Vec<f64> {
        let t = &self.tree;
        let (o, k) = (t.iset_off[i], t.iset_n[i]);
        let src = match which {
            TestPolicy::Sampled => &self.result.sampled,
            TestPolicy::Average => &self.result.average,
        };
        let p: Vec<f64> = src[o..o + k].iter().map(|x| x.max(0.0)).collect();
        let sum: f64 = p.iter().sum();
        if sum > 0.0 {
            p.iter().map(|x| x / sum).collect()
        } else {
            vec![1.0 / k as f64; k]
        }
    }
}

/// Build the subgame over `roots` and solve it with `net`, recording σ at `sample_iter`.
pub fn solve(
    roots: Vec<GameState>,
    prior: &[f64],
    net: &MlpEvaluator,
    params: &SearchParams,
    sample_iter: usize,
    threads: usize,
) -> Solve {
    let tree = Tree::build(roots, prior, params.max_depth, threads);
    let (result, leaf_rows) = {
        let leaf = LeafNet::new(&tree, net, threads);
        let rows = leaf.rows(0) + leaf.rows(1);
        (Cfr::new(&tree, *params).run(&leaf, params.num_iters, sample_iter), rows)
    };
    Solve {
        tree,
        result,
        leaf_rows,
    }
}

// ================================================================ the agent ==

/// ReBeL at test time — `selfplay.py::RebelAgent` as an engine [`Agent`].
///
/// At each of its decisions: if the last solve's tree still holds the current public state
/// and the true information set (and `sample_leaf` is on), act from it; otherwise sample a
/// root, solve, and act from the root. The action is drawn from the strategy at the true
/// information set — σ at the stopping iteration by default.
///
/// # Reads only its information set
///
/// Every hidden card it reads comes from [`GameState::determinize`] or
/// [`GameState::determinize_public`] of the state it is handed, and it finds its own
/// information set by [`GameState::info_key`]. Handed two states in one information set with
/// the same seed, it builds the same worlds and draws the same action — which
/// `engine/tests/agents.rs::phase2_no_agent_reads_hidden_information` checks, as for every
/// other agent.
pub struct RebelAgent {
    checkpoint: PathBuf,
    overrides: String,
    threads: usize,
    rng: Rng,
    net: Option<Arc<MlpEvaluator>>,
    params: SearchParams,
    solve: Option<Solve>,
    pub solves: usize,
}

impl RebelAgent {
    /// `overrides` is a `key:value,…` list applied over the checkpoint's `rebel_search` line.
    pub fn derived(
        checkpoint: impl Into<PathBuf>,
        overrides: &str,
        seed: u64,
        stream: u64,
        threads: usize,
    ) -> RebelAgent {
        RebelAgent {
            checkpoint: checkpoint.into(),
            overrides: overrides.to_string(),
            threads: threads.max(1),
            rng: Rng::derive(seed, stream),
            net: None,
            params: SearchParams::default(),
            solve: None,
            solves: 0,
        }
    }

    /// An agent over an evaluator already in hand — for tests and the Python bridge.
    pub fn with_net(net: Arc<MlpEvaluator>, params: SearchParams, seed: u64, threads: usize) -> RebelAgent {
        RebelAgent {
            checkpoint: PathBuf::new(),
            overrides: String::new(),
            threads: threads.max(1),
            rng: Rng::new(seed),
            net: Some(net),
            params,
            solve: None,
            solves: 0,
        }
    }

    fn ensure_loaded(&mut self, config: &GameConfig) {
        if self.net.is_some() {
            return;
        }
        let net = crate::nn::evaluator_for(&self.checkpoint, config)
            .unwrap_or_else(|e| panic!("rebel: {e}"));
        let base = match &net.weights().belief {
            Some(b) if !b.search.is_empty() => SearchParams::parse_over(SearchParams::default(), &b.search)
                .unwrap_or_else(|e| panic!("rebel: `{}`: {e}", self.checkpoint.display())),
            _ => SearchParams::default(),
        };
        self.params = SearchParams::parse_over(base, &self.overrides)
            .unwrap_or_else(|e| panic!("rebel: {e}"));
        self.net = Some(net);
    }

    pub fn params(&self) -> SearchParams {
        self.params
    }

    /// The public node of the cached tree that holds `state`'s public state and the mover's
    /// information set — the first such node, as `RebelAgent._cached_node` takes it.
    fn cached_node(&self, state: &GameState) -> Option<usize> {
        let solve = self.solve.as_ref()?;
        if !self.params.sample_leaf {
            return None;
        }
        let t = &solve.tree;
        let key = state.public_key();
        let info = state.info_key(state.acting_player());
        (0..t.node_key.len()).find(|&nd| t.node_key[nd] == key && t.find_iset(nd, info).is_some())
    }

    /// The encoded action to play, and the policy it was drawn from (actions ascending).
    pub fn decide(&mut self, state: &GameState) -> (usize, Vec<(usize, f64)>) {
        self.ensure_loaded(&state.config);
        let node = match self.cached_node(state) {
            Some(nd) => nd,
            None => {
                let k = self.params.particles;
                let seeds: Vec<u64> = (0..3 * k).map(|_| self.rng.next_u64() >> 1).collect();
                let (worlds, prior) = root_worlds(state, k, &seeds);
                let linear = self.params.linear_update;
                let t_star = sample_iteration(self.params.num_iters, &mut self.rng, linear);
                let net = self.net.as_ref().expect("loaded above");
                self.solve = Some(solve(worlds, &prior, net, &self.params, t_star, self.threads));
                self.solves += 1;
                0
            }
        };
        let solve = self.solve.as_ref().expect("a solve exists");
        let info = state.info_key(state.acting_player());
        let iset = solve
            .tree
            .find_iset(node, info)
            .expect("the true information set is not in its own search tree");
        let acts = solve.tree.iset_actions(iset).to_vec();
        let probs = solve.policy(iset, self.params.test_policy);
        let x = self.rng.unit();
        let mut acc = 0.0;
        let mut pick = acts.len() - 1;
        for (k, &p) in probs.iter().enumerate() {
            acc += p;
            if x < acc {
                pick = k;
                break;
            }
        }
        (acts[pick], acts.into_iter().zip(probs).collect())
    }
}

impl RebelAgent {
    /// A fresh solve from `state`, for advice: the mover's win probability (`0..=1`, from the
    /// CFR root value of their true information set) and the strategy it would play there,
    /// as `(encoded action, probability)` ascending by action.
    ///
    /// Always solves from scratch rather than reusing a cached tree, because advice should
    /// not depend on what was asked before.
    pub fn analyse(&mut self, state: &GameState) -> (f64, Vec<(usize, f64)>) {
        self.ensure_loaded(&state.config);
        self.solve = None;
        let (_, policy) = self.decide(state);
        let solve = self.solve.as_ref().expect("decide solved");
        let me = state.acting_player().idx();
        let key = state.info_key(state.acting_player());
        let t = &solve.tree;
        let row = t.root_key[me]
            .iter()
            .position(|&k| k == key)
            .expect("the true information set is among the root rows");
        let v = solve.result.root_values[me][row];
        (0.5 * (v + 1.0), policy)
    }
}

impl Agent for RebelAgent {
    fn choose(&mut self, state: &GameState, legal: &[Action]) -> Action {
        let (enc, _) = self.decide(state);
        *legal
            .iter()
            .find(|a| encode_action(a, state) == enc)
            .expect("rebel chose an action that is not legal here")
    }

    fn name(&self) -> String {
        if self.overrides.is_empty() {
            format!("rebel:{}", self.checkpoint.display())
        } else {
            format!("rebel:{}@{}", self.checkpoint.display(), self.overrides)
        }
    }
}

// ================================================================ threads ==

/// `f(0..n)` over up to `threads` scoped threads, in order. Deterministic: each index's work
/// is independent and results land in index order.
fn par_map<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = threads.max(1).min(n.max(1));
    if threads <= 1 {
        return (0..n).map(f).collect();
    }
    let per = n.div_ceil(threads);
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let lo = (t * per).min(n);
                    let hi = ((t + 1) * per).min(n);
                    (lo..hi).map(f).collect::<Vec<T>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a rebel worker panicked"))
            .collect()
    })
}
