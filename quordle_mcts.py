"""
Our approach involves simulating the Quordle game environment to train an MCTS model. The model functions by evaluating potential guesses based on the feedback received:
• States: Defined by known positions of letters and the reduced set of possible words for all four minigames.
• Actions: Selection of the next guess from potential words. All allowed words are in all_valid_words.txt.
• Transitions: Updates to the model’s knowledge based on received feedback.
• Rewards: Rewards are strategically assigned based on the accuracy of letter placements to guide the learning process of the MCTS model. Each guess yields:
 - Green (correct letter & position): +5 per green
 - Yellow (letter present but wrong position): +1 per yellow
 - New Grey (letter found to be absent that was not previously known absent for that board): +2 per new grey letter
 - Solve bonus (when that board becomes solved this turn): +10
 - Global guess-efficiency bonus: after processing all boards, if the game finishes (all 4 solved) at turn t give an extra +1 for every remaining guess under the allowed guesses (i.e. max_turns - t + 1), or equivalently give +1 per unused guess
• Observations: Based on the color-coded feedback for each guess.
This method allows the model to explore and exploit information to refine strategies dynamically.

Algorithm Quordle-MCTS(root_state, iterations, C, A_max, max_turns)
1: root ← Node(state=root_state)
2: root.untried_actions ← action_pool(root_state, A_max)
3: for it in 1..iterations do
4:   # SELECTION
5:   node ← root
6:   path ← [root]
7:   while node.fully_expanded() and not node.state.is_terminal():
8:     node ← argmax_child_UCT(node, C)
9:     path.append(node)
10:
11:  # EXPANSION
12:  if not node.state.is_terminal():
13:    action ← node.pop_untried_action()
14:    child_state ← expand_state(node.state, action)     # sample solutions for sim (see note)
15:    child_node ← Node(state=child_state)
16:    child_node.untried_actions ← action_pool(child_state, A_max)
17:    node.add_child(action, child_node)
18:    node ← child_node
19:    path.append(node)
20:
21:  # SIMULATION / PLAYOUT
22:  R_raw ← rollout_simulation(node.state, max_turns)   # returns discrete sum of per-turn raw rewards
23:
24:  # NORMALIZE reward to [0,1]
25:  R_norm ← normalize_reward(R_raw)
26:
27:  # BACKPROPAGATION
28:  for p in path:
29:    p.visits += 1
30:    p.value_sum += R_norm
31:
32: end for
33: return best_action = child_of(root) with highest visits
"""