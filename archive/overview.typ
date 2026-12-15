= Duel 52

The codebase and more can be found at https://github.com/ZGpup/Duel52.

The rules and original game at https://www.juddmadden.com/duel52/

Duel 52 is a two player card game created recently (2021 I think) by Judd Madden. The game is played with a standard 52 card deck, and each card has an ability given by its rank. The rules of the game are defined by the powers the cards have. A natural question is how to balance the powers of the cards. The goal of this project is to use self-play reinforcement learning to train a strong agent to play Duel 52, and then use the agent to analyze the game and its rules. Finally, we can use the agent to test new rulesets and see how they change the game and the way its played. I have already found some interesting results about the game and the model trained on it which are outlined bellow.

== First Model
I started with an AlphaZero style agent. The agent follows the AlphaZero recipe, adapted for hidden information. A policy/value network
guides information-set MCTS, and every search samples a random configuration of the possible hidden cards the player cannot see
rather than reading them. The only difference between this and a standard AlphaZero approach is a special card lane invariant net that is specific to the rules of Duel52 that I came up with (Not AI!). We have trained it in several separate runs. A few runs on the laptop and a 24 hour run on 32 cores, each successive model clearly stronger than the one it replaced.

The trained agents consistently beat me. I have recorded 15 games against trained models under the standard
rules and won 3 of them. The 3 wins were on the earliest models, the most recent were all losses. To get close to begin competitive with it I was forced to adapt some of its strategies.

== Key Interesting Finding

Analysis of the agent's self-play turned up one behaviour above all others: *it flips a card
almost as soon as it plays it.* Of the cards played from hand, 71% are flipped on the same
turn and 85% by the owner's next turn. 95% are face-up at some point.

This surprised me as a player. Human intuition says a hidden card is worth something: the
opponent has to guess what it is, and you pick the moment to reveal it. The agent's play says
that intuition is wrong under these rules.

*Share of cards flipped on the turn they are played*

```
                 0%       25%       50%       75%      100%
                 |---------|---------|---------|---------|
Every other card ████████████████████████████▌ 71%
The 3 (Trap)     ████▎ 11%
```

#table(
  columns: 3,
  align: (left, right, right),
  table.header([*card*], [*flipped on the turn played*], [*flipped by the owner's next turn*]),
  [Every rank except the 3], [71.2% ± 0.4], [85.0% ± 0.3],
  [The 3], [10.8% ± 0.9], [30.3% ± 1.3],
)

The 3 is the expected exception. Its power, the Trap, only works while it is face-down:
if it is killed face-down, it comes back face-up at full health instead of dying. Flipping a
3 throws that power away. So it is the one card the rules reward you for hiding, and the agent
hides it. That is a useful sanity check. The agent can keep a card hidden when hiding pays;
under these rules hiding simply does not pay for any other card. Every model we analysed shows
the same pattern, across architectures and search budgets: 70–74% of non-3 cards are flipped
on the turn they are played, and the 3 is always far lower.

*Why this matters:* if the right move after playing a card is nearly always flip it, or wait a turn and then flip it, the
hidden-information layer of the game is mostly decoration. Every card except the 3 gets played
and flipped in one motion. There is little to bluff and little to read, which makes the game
less interesting than it looks.

== Changing the rules

The engine treats the rules as data. Every card's power is a named option in a ruleset file,
so a rule change can be tested without touching engine code. Card identity is not part of the
network's input layout, so a network trained on one ruleset can be fine-tuned on another
instead of retrained from scratch.

I tried a ruleset that turns the 2 and the 4 into face-down traps, like the 3. They were
also the two weakest cards in the game (according to the model and my own intuition).

- *2 (Blast):* if killed while face-down, it deals 1 damage to every enemy card in its lane.
- *4 (Bomb):* if killed while face-down, the card that killed it dies too.

Both new powers replace the old ones, so a face-up 2 or 4 does nothing. With 3 of 13 ranks now
punishing an attack on a hidden card, I figure hiding should matter more, with the potential for bluffing with a different face down card. I ran a small fine tune on
these rules: about 4 hours, 19 generations, starting from the standard rules model.

*Share of cards flipped on the turn they are played under the new rules by the model before and after fine tuning*

#table(
  columns: 3,
  align: (left, right, right),
  table.header([*card*], [*before fine-tune*], [*after fine-tune*]),
  [2 (Blast)], [35.7%], [*16.8%*],
  [4 (Bomb)], [50.8%], [44.2%],
  [3 (Trap)], [13.4%], [11.8%],
  [Every other rank], [77.7%], [76.1%],
)

_Both columns play the new rules at the same search budget. "Before" is the standard-rules
model with no fine-tuning._

The agent learned to keep the 2 hidden: its first-turn flip rate more than halved, and its
average time face-down before a flip went from 1.1 to 1.9 turns. The 4 moved much less in this
short run. Every other rank is still flipped on the turn it is played about three times in
four. This means the model did learn to hide to 2 (and I imagine could also learn to hide the 4 with more training), but it still flips most cards immediately. Either bluffing is not good yet, or more likely, the model is not the right kind of model to learn bluffing. The next section discusses a different kind of model that might be better suited to learning bluffing.

This model being the wrong fit for a bluffing game is confounded by the fact that, under this ruleset, I can now regularly beat the fine-tuned model. Specifically by playing my 4's and 3's face down I have found the model eagerly kills them and pays the price. The fine-tune was also short, so we cannot yet rule out that the model is
just undertrained. The next step should help separate the two explanations.

==  R-NaD

I am waiting on Asa for a training run of *R-NaD*  (Regularized Nash Dynamics, the method behind
DeepNash for Stratego). Instead of learning to beat its own past selves, R-NaD drives the policy
toward an approximate Nash equilibrium of the imperfect-information game. An equilibrium policy
has to mix, which means concealment and bluffing are part of what it learns rather than
something search has to stumble into. AlphaZero with sampled hidden cards has no such
guarantee. The engine and encoders stay the same; only the learner changes.

The questions for that run:

- Does it do better under the 2/4 trap rules, both against me and in how it uses hidden cards?
- Does it change anything under the standard rules, or does it still continue to flip nearly every card at once?

==  Conclusion and goals

- I believe AlphaZero is playing the default rules well. It beats me, and its habit of
  flipping everything immediately looks correct rather than naive: it hides exactly the one
  card that the rules reward hiding.
- That points at the rules, not the player. Under the current rules, concealment is nearly
  worthless. If the game is meant to reward hidden information, the rules need adjusting.
- A ruleset that plays the way we want will likely need a different kind of model, hopefully R-NaD is that model.
- I am not sure that the 2 and 4 change are enough to reward bluffing, a more substantial or interesting rule change is still an option and easy to test with the way the code is setup.
