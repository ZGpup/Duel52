*ReBel*

Here is a little guide that I wrote based on my understanding of how the ReBel machine learning algorithm works, specifically when applied to the two-player card game Duel52.

High level summary: ReBel is a machine learning algorithm designed for learning imperfect information games. It samples hidden states at every move and runs counterfactual regret minimization (CFR) to recursively generate a strategy that assigns a probability to each possible action according to the regret of each move. 

CFR explanation:

Let's suppose we have some mathematical definition of utility and regret that achieves the following goals:
- The *utility*  of a move is proportional to how quickly you win the game after making the move.
- The *regret* of a move is how much better that move is than all other possible moves are for a given game state. 

1. CFR is performed on objects called _information sets_. The info set is the set of all positions that look equivalent to the active player, labeled by the information known to the active player. In Duel52, an example of an information set (with Player 1 (P1) as active player) is a hand containing a 10, 3, and  for P1, four cards in P2's hand, a facedown Q and facedown 6 in lane 1 for P1, one facedown card in lane 1 for P2, and a face up Jack in lane 3 for P1, and one face up 5 and one face up 8 in lane 3 for P2, the discarded cards for each player, and 8 cards in the deck. Whew, that was a lot! There's a lot to keep track of, but the beauty is that we can store this exact info set, and all other possible info sets in Duel52, as a large vector. And clearly, having a concise notation for labeling the info sets will be vital for talking about the utility of each.

2. For a given info set, we initialize the _strategy vector_, a vector of unit length and dimension = number of total legal actions for the specific move. At initialization, the vector is given uniform probabilities for each possible move. In Duel52, the components of the strategy vector for P1 in the above info set may be something like (Play 10 in lane 1, ... Flip Q in lane 1, ..., Attack with Jack in lane 3).

3. Then we update the strategy vector by recursively performing regret matching. At a high level, regret matching assigns probabiliies to each possible legal move in proportion to the utility of the move. A positive utility is assigned to moves that help win the game and negative utility to those that contribute to losing the game. The magnitude of the utility is proportional to how quickly the game was won/lost after the move was played

4. Compute the reach probability for the given info set by multiplying together the probabilities of each preceeding move.  

5. Then we compute the utility of each possible action, reflecting the probability of taking the current move given the probability of being at the current info state, and appending that action to the history. So for each possible legal action of the info state, we update the reach probability by multiplying by the component of the current strategy vector corresponding to that move.

6. We compute the utility of the entire current info set by weighting the utility of each child node by the probability of choosing the move that led to the child node

7. Then the regret of each of P1's actions is defined as the difference between that action's utility and the overall utility of the info set, weighted by the opponent's contribution to the reach probability of getting to the info set.

8. We update the strategy vector by multiplying the strategy vector by the reach probability of that info state.

9. This algorithm is iterated a constant number of times and the final regrets and strategy for the info set is used to update the value net for each position.

Bibliography
- Rebel paper: https://arxiv.org/abs/2007.13544
- Rebel repository: https://github.com/facebookresearch/rebel
- CFR explanation: https://github.com/brianberns/CFR-Explained