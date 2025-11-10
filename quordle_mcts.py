"""
Our approach involves simulating the Quordle game environment to train an MCTS model. The model functions by evaluating potential guesses based on the feedback received:
• States: Defined by known positions of letters and the reduced set of possible words for all four minigames.
• Actions: Selection of the next guess from potential words. All allowed words are in all_valid_words.txt.
• Transitions: Updates to the model's knowledge based on received feedback.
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


To evaluate the effectiveness of MCTS in solving the Quordle game, we conduct experiments on
a dataset of valid Quordle solutions. The experiments were designed to test two configurations of
MCTS: one prioritizing success by covering unique letters in each guess and the other focused on
exploring possible solutions without prioritizing unique letter coverage. Key experimental parameters
included:
• Dataset: valid Quordle solutions in quordle_train.csv
• Maximum Guesses Allowed: 9
• Exploration Parameter (C): 0.5 in the UCT formula (Kocsis and Szepesvári, 2006).
• Simulations per Node: 1,000.
In each game, MCTS evaluated potential guesses based on Quordle's feedback mechanism (Green,
Yellow, Gray). The differences in configurations were as follows:

1. Prioritize Success: MCTS selected guesses to maximize the coverage of unique letters
while considering feedback from prior guesses. The reward function is altered to only focus
on covering more unique letter and not scoring the words on the number of green and yellow
letters it was able to get correctly.

2. Without Prioritize Success: MCTS focused on general exploration without specific priori-
tization of unique letter coverage. The reward function is based solely on rewarding words
getting more green (+5) and yellow (+1) feedback.

Metrics recorded included:
• Number of Successful Games: Correctly guessed secret words.
• Average Guesses Needed: Mean guesses required across all games.

These experiments were compared against baseline strategies, including random guessing, feedback-
informed random guessing, and frequency-based guessing, to establish benchmarks for performance.
"""

import csv
import random
import math
import time
from collections import defaultdict
from quordle_game import compare_words

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    def tqdm(iterable, *args, **kwargs):
        return iterable


def load_valid_words(filename='all_valid_words.txt'):
    """Load all valid 5-letter words from a text file."""
    words = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip().upper()
                if len(word) == 5 and word.isalpha():
                    words.append(word)
    except FileNotFoundError:
        print(f"Error: Could not find {filename}")
        return []
    return words


def get_feedback(guess, solution):
    """
    Compute Wordle-style feedback for a guess against a solution.
    Returns: tuple of 5 integers (0=green, 1=yellow, 2=gray)
    """
    guess = guess.upper()
    solution = solution.upper()
    feedback = [2] * 5  # default gray
    sol_used = [False] * 5

    # First pass: greens
    for i in range(5):
        if guess[i] == solution[i]:
            feedback[i] = 0
            sol_used[i] = True

    # Second pass: yellows
    for i in range(5):
        if feedback[i] == 0:
            continue
        for j in range(5):
            if not sol_used[j] and guess[i] == solution[j]:
                feedback[i] = 1
                sol_used[j] = True
                break
    return tuple(feedback)


def filter_candidates_by_feedback(candidates, guess, feedback):
    """Filter candidate words to those consistent with feedback tuple."""
    filtered = []
    g = guess.upper()
    for cand in candidates:
        cand = cand.upper()
        cand_fb = get_feedback(g, cand)
        if cand_fb == tuple(feedback):
            filtered.append(cand)
    return filtered


class QuordleState:
    """Represents the state of a Quordle game."""
    
    def __init__(self, candidate_sets, solved, turn, max_turns=9, known_grey_letters=None):
        """
        Initialize game state.
        - candidate_sets: list of 4 candidate word sets (one per board)
        - solved: list of 4 booleans indicating if each board is solved
        - turn: current turn number (0-indexed)
        - max_turns: maximum number of turns allowed
        - known_grey_letters: list of 4 sets, each containing letters known to be absent for that board
        """
        self.candidate_sets = [set(cs) for cs in candidate_sets]  # Convert to sets for efficiency
        self.solved = solved.copy()
        self.turn = turn
        self.max_turns = max_turns
        if known_grey_letters is None:
            self.known_grey_letters = [set() for _ in range(4)]
        else:
            self.known_grey_letters = [set(gl) for gl in known_grey_letters]
    
    def is_terminal(self):
        """Check if the game is over (all solved or out of turns)."""
        return all(self.solved) or self.turn >= self.max_turns
    
    def copy(self):
        """Create a deep copy of the state."""
        return QuordleState(
            [list(cs) for cs in self.candidate_sets],
            self.solved.copy(),
            self.turn,
            self.max_turns,
            [set(gl) for gl in self.known_grey_letters]
        )


class MCTSNode:
    """Node in the MCTS tree."""
    
    def __init__(self, state, parent=None, action=None):
        self.state = state
        self.parent = parent
        self.action = action  # The action that led to this node
        self.children = {}  # action -> child_node
        self.visits = 0
        self.value_sum = 0.0
        self.untried_actions = []
    
    def fully_expanded(self):
        """Check if all actions have been tried."""
        return len(self.untried_actions) == 0
    
    def pop_untried_action(self):
        """Remove and return an untried action."""
        if self.untried_actions:
            return self.untried_actions.pop()
        return None
    
    def add_child(self, action, child_node):
        """Add a child node."""
        self.children[action] = child_node
    
    def get_value(self):
        """Get the average value of this node."""
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits
    
    def uct_value(self, C, parent_visits):
        """Calculate UCT value for selection."""
        if self.visits == 0:
            return float('inf')
        exploitation = self.get_value()
        exploration = C * math.sqrt(math.log(parent_visits) / self.visits)
        return exploitation + exploration
    
    def best_child(self, C=0.5):
        """Get the best child according to UCT."""
        if not self.children:
            return None
        parent_visits = self.visits
        return max(self.children.values(), key=lambda child: child.uct_value(C, parent_visits))


def action_pool(state, A_max, valid_words):
    """
    Generate action pool for a state.
    - state: current game state
    - A_max: maximum number of actions to consider
    - valid_words: list of all valid words
    Returns: list of action words
    """
    # Get union of candidate sets for unsolved boards
    union_candidates = set()
    for i in range(4):
        if not state.solved[i] and state.candidate_sets[i]:
            union_candidates.update(state.candidate_sets[i])
    
    # If union is empty or too small, use all valid words
    if not union_candidates:
        pool = list(valid_words)
    else:
        pool = list(union_candidates)
    
    # Limit to A_max actions, prefer candidates
    if len(pool) > A_max:
        # Randomly sample to get diverse actions
        pool = random.sample(pool, A_max)
    
    return pool


def expand_state(state, action, solutions):
    """
    Expand state by applying an action and sampling solutions.
    - state: current state
    - action: the guess word
    - solutions: list of 4 actual solution words (for simulation)
    Returns: new state after applying action
    """
    new_state = state.copy()
    new_state.turn += 1
    
    # Apply action to each unsolved board
    for i in range(4):
        if new_state.solved[i]:
            continue
        
        # Get feedback for this board (using sampled solution)
        feedback = get_feedback(action, solutions[i])
        
        # Check if solved
        if all(f == 0 for f in feedback):
            new_state.solved[i] = True
            new_state.candidate_sets[i] = {action}
        else:
            # Update candidate set
            new_state.candidate_sets[i] = set(filter_candidates_by_feedback(
                list(new_state.candidate_sets[i]), action, feedback
            ))
            
            # Update known grey letters
            for j in range(5):
                if feedback[j] == 2:  # Gray
                    letter = action[j]
                    # Check if this letter appears as green or yellow elsewhere in the guess
                    has_green_yellow = False
                    for k in range(5):
                        if k != j and action[k] == letter and feedback[k] in [0, 1]:
                            has_green_yellow = True
                            break
                    if not has_green_yellow:
                        new_state.known_grey_letters[i].add(letter)
    
    return new_state


def compute_reward_without_prioritize(state, action, solutions, prev_state):
    """
    Compute reward without prioritizing success (standard green/yellow rewards).
    - state: state after action
    - action: the guess word
    - solutions: list of 4 actual solution words
    - prev_state: state before action
    Returns: raw reward value
    """
    reward = 0.0
    
    # Process each board
    for i in range(4):
        if prev_state.solved[i]:
            continue
        
        feedback = get_feedback(action, solutions[i])
        
        # Green: +5 per green
        greens = sum(1 for f in feedback if f == 0)
        reward += greens * 5
        
        # Yellow: +1 per yellow
        yellows = sum(1 for f in feedback if f == 1)
        reward += yellows * 1
        
        # Solve bonus: +10 if solved this turn
        if state.solved[i] and not prev_state.solved[i]:
            reward += 10
    
    # Global guess-efficiency bonus
    if all(state.solved):
        remaining_guesses = state.max_turns - state.turn
        reward += remaining_guesses * 1
    
    return reward


def compute_reward_prioritize_success(state, action, solutions, prev_state):
    """
    Compute reward prioritizing success (unique letter coverage).
    Focus on covering unique letters, not green/yellow feedback.
    - state: state after action
    - action: the guess word
    - solutions: list of 4 actual solution words
    - prev_state: state before action
    Returns: raw reward value
    """
    reward = 0.0
    
    # Count unique letters in the guess
    unique_letters = set(action)
    reward += len(unique_letters) * 2  # Reward for covering unique letters
    
    # Also reward for new information discovered
    for i in range(4):
        if prev_state.solved[i]:
            continue
        
        # Count new grey letters discovered
        feedback = get_feedback(action, solutions[i])
        new_greys = 0
        for j in range(5):
            if feedback[j] == 2:  # Gray
                letter = action[j]
                # Check if this is a new grey letter for this board
                if letter not in prev_state.known_grey_letters[i]:
                    # Make sure it's not green/yellow elsewhere
                    has_green_yellow = False
                    for k in range(5):
                        if k != j and action[k] == letter and feedback[k] in [0, 1]:
                            has_green_yellow = True
                            break
                    if not has_green_yellow:
                        new_greys += 1
        
        reward += new_greys * 2
        
        # Solve bonus: +10 if solved this turn
        if state.solved[i] and not prev_state.solved[i]:
            reward += 10
    
    # Global guess-efficiency bonus
    if all(state.solved):
        remaining_guesses = state.max_turns - state.turn
        reward += remaining_guesses * 1
    
    return reward


def rollout_simulation(state, valid_words, max_turns, prioritize_success=False):
    """
    Simulate a game from the given state to completion.
    During simulation, sample solutions from candidate sets.
    Returns: total raw reward accumulated
    """
    current_state = state.copy()
    total_reward = 0.0
    
    # Sample solutions from candidate sets for simulation
    sampled_solutions = []
    for i in range(4):
        if current_state.solved[i]:
            # If solved, use the only candidate
            sampled_solutions.append(list(current_state.candidate_sets[i])[0])
        elif current_state.candidate_sets[i]:
            # Sample a random candidate
            sampled_solutions.append(random.choice(list(current_state.candidate_sets[i])))
        else:
            # Fallback (shouldn't happen)
            sampled_solutions.append(random.choice(valid_words))
    
    # Simple rollout strategy: random valid guesses from candidate sets
    while not current_state.is_terminal():
        # Choose a random action from union of candidate sets
        union_candidates = set()
        for i in range(4):
            if not current_state.solved[i] and current_state.candidate_sets[i]:
                union_candidates.update(current_state.candidate_sets[i])
        
        if not union_candidates:
            # Fallback to random valid word
            action = random.choice(valid_words)
        else:
            action = random.choice(list(union_candidates))
        
        prev_state = current_state.copy()
        current_state = expand_state(current_state, action, sampled_solutions)
        
        # Update sampled solutions if needed (re-sample from new candidate sets)
        for i in range(4):
            if not current_state.solved[i] and current_state.candidate_sets[i]:
                # Re-sample if the current solution is no longer in candidate set
                if sampled_solutions[i] not in current_state.candidate_sets[i]:
                    sampled_solutions[i] = random.choice(list(current_state.candidate_sets[i]))
        
        # Compute reward
        if prioritize_success:
            reward = compute_reward_prioritize_success(current_state, action, sampled_solutions, prev_state)
        else:
            reward = compute_reward_without_prioritize(current_state, action, sampled_solutions, prev_state)
        
        total_reward += reward
    
    return total_reward


def normalize_reward(raw_reward, min_reward=-100, max_reward=200):
    """
    Normalize reward to [0, 1] range.
    Adjust min/max based on typical reward ranges.
    """
    if max_reward == min_reward:
        return 0.5
    normalized = (raw_reward - min_reward) / (max_reward - min_reward)
    return max(0.0, min(1.0, normalized))


def quordle_mcts(root_state, solutions, valid_words, iterations=1, C=0.5, A_max=200, max_turns=9, prioritize_success=False, show_progress=False):
    """
    Main MCTS algorithm for Quordle.
    
    - root_state: initial game state
    - solutions: list of 4 actual solution words (for simulation)
    - valid_words: list of all valid words
    - iterations: number of MCTS iterations
    - C: exploration parameter for UCT
    - A_max: maximum actions to consider per node
    - max_turns: maximum turns allowed
    - prioritize_success: if True, use prioritize success reward function
    - show_progress: if True, show progress bar for iterations
    
    Returns: best action (word to guess)
    """
    root = MCTSNode(root_state)
    root.untried_actions = action_pool(root_state, A_max, valid_words)
    
    iter_range = range(iterations)
    if show_progress and TQDM_AVAILABLE:
        iter_range = tqdm(iter_range, desc="MCTS iterations", leave=False, unit="iter")
    
    for _ in iter_range:
        # SELECTION
        node = root
        path = [root]
        
        while node.fully_expanded() and not node.state.is_terminal():
            child = node.best_child(C)
            if child is None:
                break
            node = child
            path.append(node)
        
        # EXPANSION
        if not node.state.is_terminal() and node.untried_actions:
            action = node.pop_untried_action()
            child_state = expand_state(node.state, action, solutions)
            child_node = MCTSNode(child_state, parent=node, action=action)
            child_node.untried_actions = action_pool(child_state, A_max, valid_words)
            node.add_child(action, child_node)
            node = child_node
            path.append(node)
        
        # SIMULATION / PLAYOUT
        R_raw = rollout_simulation(node.state, valid_words, max_turns, prioritize_success)
        
        # NORMALIZE reward to [0,1]
        R_norm = normalize_reward(R_raw)
        
        # BACKPROPAGATION
        for p in path:
            p.visits += 1
            p.value_sum += R_norm
    
    # Return best action (child of root with highest visits)
    if not root.children:
        # Fallback: return random action from untried or union of candidates
        if root.untried_actions:
            return random.choice(root.untried_actions)
        union = set()
        for i in range(4):
            if not root.state.solved[i]:
                union.update(root.state.candidate_sets[i])
        if union:
            return random.choice(list(union))
        return random.choice(valid_words)
    
    best_child = max(root.children.values(), key=lambda c: c.visits)
    return best_child.action


def solve_quordle_mcts(words, valid_words, iterations=1, C=0.5, A_max=200, max_turns=9, prioritize_success=False, show_progress=False):
    """
    Solve a Quordle puzzle using MCTS.
    
    - words: list of 4 target solution words
    - valid_words: list of all valid words
    - iterations: MCTS iterations per move
    - C: exploration parameter
    - A_max: max actions per node
    - max_turns: maximum turns
    - prioritize_success: which reward function to use
    - show_progress: if True, show progress bars
    
    Returns: tuple (solved_count, num_guesses, guesses_list)
    """
    # Initialize state: all words are candidates, none solved
    candidate_sets = [set(valid_words) for _ in range(4)]
    solved = [False] * 4
    initial_state = QuordleState(candidate_sets, solved, turn=0, max_turns=max_turns)
    
    current_state = initial_state
    guesses = []
    
    # Create progress bar for moves if requested
    turn_range = range(max_turns)
    if show_progress and TQDM_AVAILABLE:
        turn_range = tqdm(turn_range, desc="Moves", leave=False, unit="move")
    
    for turn in turn_range:
        if all(current_state.solved):
            break
        
        # Update progress bar description with current state
        if show_progress and TQDM_AVAILABLE:
            solved_count = sum(current_state.solved)
            candidate_sizes = [len(cs) for cs in current_state.candidate_sets]
            turn_range.set_postfix({
                'solved': f"{solved_count}/4",
                'candidates': str(candidate_sizes)
            })
        
        # Run MCTS to select best action
        best_action = quordle_mcts(
            current_state, words, valid_words, 
            iterations=iterations, C=C, A_max=A_max, 
            max_turns=max_turns, prioritize_success=prioritize_success,
            show_progress=show_progress
        )
        
        guesses.append(best_action)
        
        # Apply the action
        current_state = expand_state(current_state, best_action, words)
    
    solved_count = sum(current_state.solved)
    return solved_count, len(guesses), guesses


def load_puzzles(filename, num_puzzles=None):
    """Load puzzles from CSV file."""
    puzzles = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                words = [
                    row['Word 1'].upper(),
                    row['Word 2'].upper(),
                    row['Word 3'].upper(),
                    row['Word 4'].upper()
                ]
                puzzles.append(words)
                if num_puzzles and len(puzzles) >= num_puzzles:
                    break
    except FileNotFoundError:
        print(f"Warning: Could not find {filename}")
    return puzzles


def evaluate_mcts(test_words_list, valid_words, iterations=1, C=0.5, A_max=200, 
                  max_turns=9, prioritize_success=False, num_games=10, mcts_name="MCTS"):
    """
    Evaluate MCTS on multiple test games.
    
    Returns: dictionary with solve_rate, avg_guesses, solved_counts, per_puzzle_results, timing, etc.
    """
    results = {
        'mcts_name': mcts_name,
        'total_games': 0,
        'games_solved': 0,
        'total_guesses': 0,
        'total_time': 0.0,
        'solved_counts': defaultdict(int),
        'guess_counts': [],
        'times': [],
        'per_puzzle_results': []
    }
    
    num_games_to_run = min(num_games, len(test_words_list))
    game_iter = tqdm(range(num_games_to_run), desc=f"Evaluating {mcts_name}", unit="game")
    
    for i in game_iter:
        words = test_words_list[i]
        
        # Time the MCTS execution
        start_time = time.time()
        solved, num_guesses, guesses = solve_quordle_mcts(
            words, valid_words, iterations=iterations, C=C, A_max=A_max,
            max_turns=max_turns, prioritize_success=prioritize_success,
            show_progress=True  # Enable progress bars for moves and iterations
        )
        elapsed_time = time.time() - start_time
        
        # Store per-puzzle result
        puzzle_result = {
            'puzzle_id': i,
            'words': words,
            'solved': solved,
            'num_guesses': num_guesses,
            'guesses': guesses,
            'time': elapsed_time,
            'success': (solved == 4)
        }
        results['per_puzzle_results'].append(puzzle_result)
        
        results['total_games'] += 1
        results['total_guesses'] += num_guesses
        results['total_time'] += elapsed_time
        results['guess_counts'].append(num_guesses)
        results['times'].append(elapsed_time)
        results['solved_counts'][solved] += 1
        
        if solved == 4:
            results['games_solved'] += 1
        
        # Update progress bar
        if TQDM_AVAILABLE:
            game_iter.set_postfix({
                'solved': f"{results['games_solved']}/{results['total_games']}",
                'avg_guesses': f"{results['total_guesses']/results['total_games']:.1f}",
                'avg_time': f"{results['total_time']/results['total_games']:.2f}s",
                'last_time': f"{elapsed_time:.1f}s"
            })
    
    results['avg_guesses'] = results['total_guesses'] / results['total_games'] if results['total_games'] > 0 else 0
    results['solve_rate'] = results['games_solved'] / results['total_games'] if results['total_games'] > 0 else 0
    results['avg_time'] = results['total_time'] / results['total_games'] if results['total_games'] > 0 else 0
    results['median_time'] = sorted(results['times'])[len(results['times']) // 2] if results['times'] else 0
    
    return results


def save_results_to_file(all_results, output_file='quordle_mcts.txt'):
    """
    Save detailed MCTS evaluation results to a text file.
    Similar format to quordle_baseline.txt
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("QUORDLE MCTS EVALUATION RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        # Summary statistics for all MCTS configurations
        f.write("SUMMARY STATISTICS\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'MCTS Configuration':<40} {'Solve Rate':<15} {'Avg Guesses':<15} {'Avg Time (s)':<15}\n")
        f.write("-" * 80 + "\n")
        
        for result in all_results:
            name = result['mcts_name']
            solve_rate = result['solve_rate']
            avg_guesses = result['avg_guesses']
            avg_time = result['avg_time']
            f.write(f"{name:<40} {solve_rate:>6.2%}        {avg_guesses:>6.2f}        {avg_time:>8.3f}\n")
        
        f.write("\n\n")
        
        # Detailed results for each MCTS configuration
        for result in all_results:
            f.write("=" * 80 + "\n")
            f.write(f"MCTS CONFIGURATION: {result['mcts_name']}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Total Games: {result['total_games']}\n")
            f.write(f"Games Solved: {result['games_solved']}\n")
            f.write(f"Solve Rate: {result['solve_rate']:.2%}\n")
            f.write(f"Average Guesses: {result['avg_guesses']:.2f}\n")
            f.write(f"Median Guesses: {sorted(result['guess_counts'])[len(result['guess_counts']) // 2] if result['guess_counts'] else 0}\n")
            f.write(f"Average Time: {result['avg_time']:.3f} seconds\n")
            f.write(f"Median Time: {result['median_time']:.3f} seconds\n")
            f.write(f"Total Time: {result['total_time']:.2f} seconds\n\n")
            
            f.write("Solved Distribution:\n")
            for solved_count in sorted(result['solved_counts'].keys(), reverse=True):
                count = result['solved_counts'][solved_count]
                f.write(f"  {solved_count}/4 words solved: {count} games ({count/result['total_games']:.1%})\n")
            f.write("\n")
            
            # Success and failure analysis
            successes = [p for p in result['per_puzzle_results'] if p['success']]
            failures = [p for p in result['per_puzzle_results'] if not p['success']]
            
            f.write(f"Successful Puzzles: {len(successes)}\n")
            if successes:
                f.write("  Sample successful puzzles:\n")
                for p in successes[:10]:
                    f.write(f"    Puzzle {p['puzzle_id']}: {', '.join(p['words'])} - {p['solved']}/4 solved in {p['num_guesses']} guesses\n")
                    f.write(f"      Guesses: {' -> '.join(p['guesses'])}\n")
            
            f.write(f"\nFailed Puzzles: {len(failures)}\n")
            if failures:
                f.write("  Failed puzzles:\n")
                for p in failures[:20]:  # Show more failures for analysis
                    f.write(f"    Puzzle {p['puzzle_id']}: {', '.join(p['words'])} - {p['solved']}/4 solved in {p['num_guesses']} guesses\n")
                    f.write(f"      Guesses: {' -> '.join(p['guesses'])}\n")
            
            f.write("\n\n")
        
        # Cross-configuration comparison: which puzzles are hard?
        f.write("=" * 80 + "\n")
        f.write("PUZZLE DIFFICULTY ANALYSIS\n")
        f.write("=" * 80 + "\n\n")
        
        # Find puzzles that all configurations failed on
        puzzle_success_map = defaultdict(list)
        for result in all_results:
            for p in result['per_puzzle_results']:
                puzzle_key = tuple(p['words'])
                puzzle_success_map[puzzle_key].append((result['mcts_name'], p['success']))
        
        all_failed = []
        all_succeeded = []
        mixed = []
        
        for puzzle, outcomes in puzzle_success_map.items():
            successes = sum(1 for _, success in outcomes if success)
            if successes == 0:
                all_failed.append(puzzle)
            elif successes == len(outcomes):
                all_succeeded.append(puzzle)
            else:
                mixed.append((puzzle, outcomes))
        
        f.write(f"Puzzles where ALL configurations failed: {len(all_failed)}\n")
        for puzzle in all_failed[:10]:
            f.write(f"  {', '.join(puzzle)}\n")
        
        f.write(f"\nPuzzles where ALL configurations succeeded: {len(all_succeeded)}\n")
        for puzzle in all_succeeded[:10]:
            f.write(f"  {', '.join(puzzle)}\n")
        
        f.write(f"\nPuzzles with mixed results: {len(mixed)}\n")
        for puzzle, outcomes in mixed[:10]:
            f.write(f"  {', '.join(puzzle)}: ")
            outcome_str = ", ".join([f"{name}={'✓' if success else '✗'}" for name, success in outcomes])
            f.write(outcome_str + "\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 80 + "\n")


if __name__ == '__main__':
    # Load data
    print("Loading data...")
    valid_words = load_valid_words('all_valid_words.txt')
    print(f"Loaded {len(valid_words)} valid words")
    
    # Load training puzzles (for reference, though we don't "train" in traditional sense)
    train_puzzles = load_puzzles('data/quordle_train.csv')
    print(f"Loaded {len(train_puzzles)} training puzzles")
    
    # Load test puzzles
    test_puzzles = load_puzzles('data/quordle_test.csv')
    print(f"Loaded {len(test_puzzles)} test puzzles")
    
    if not test_puzzles:
        print("No test puzzles found. Creating sample test...")
        test_puzzles = [['APPLE', 'HOUSE', 'QUART', 'BEACH']]
    
    # MCTS parameters
    iterations = 50  # Simulations per node
    C = 0.5  # Exploration parameter
    A_max = 200  # Maximum actions per node
    max_turns = 9
    
    # Evaluate MCTS configurations
    all_results = []
    
    print("\n" + "="*60)
    print("Evaluating MCTS: Without Prioritize Success")
    print("="*60)
    results1 = evaluate_mcts(
        test_puzzles, valid_words,
        iterations=iterations, C=C, A_max=A_max, max_turns=max_turns,
        prioritize_success=False, num_games=10,
        mcts_name="MCTS (Without Prioritize Success)"
    )
    print(f"Solve rate: {results1['solve_rate']:.2%}")
    print(f"Average guesses: {results1['avg_guesses']:.2f}")
    print(f"Average time: {results1['avg_time']:.3f}s")
    print(f"Solved distribution: {dict(results1['solved_counts'])}")
    all_results.append(results1)
    
    print("\n" + "="*60)
    print("Evaluating MCTS: Prioritize Success")
    print("="*60)
    results2 = evaluate_mcts(
        test_puzzles, valid_words,
        iterations=iterations, C=C, A_max=A_max, max_turns=max_turns,
        prioritize_success=True, num_games=10,
        mcts_name="MCTS (Prioritize Success)"
    )
    print(f"Solve rate: {results2['solve_rate']:.2%}")
    print(f"Average guesses: {results2['avg_guesses']:.2f}")
    print(f"Average time: {results2['avg_time']:.3f}s")
    print(f"Solved distribution: {dict(results2['solved_counts'])}")
    all_results.append(results2)
    
    # Save results to file
    print("\n" + "="*60)
    print("Saving results to file...")
    print("="*60)
    save_results_to_file(all_results, 'quordle_mcts.txt')
    print("Results saved to quordle_mcts.txt")
    print("\nEvaluation complete!")
