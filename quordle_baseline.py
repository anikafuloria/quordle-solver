"""
Baseline strategies for Quordle solver.

For baselines:

Random Guessing:
 - At each turn pick uniformly from all_valid_words.txt (ignore feedback entirely).
 - For simulation evaluation run many games with random secret words per board.

Feedback-Informed Random Guessing:
 - Maintain candidate sets per board.
 - At each turn pick uniformly at random from intersection/union strategy (e.g., choose a guess that is valid for at least one unsolved board; you can choose from ⋃ candidate_set_i).
 - Apply feedback and update candidate sets; continue until solved or max_turns.

Entropy-Based Guessing (heatmap data is in quordle_word_distribution.csv):
 - For each candidate guess g in pool (pruned, e.g., top 500):
 - For each board i: approximate distribution of feedback patterns assuming solution is uniform over candidate_set_i.
 - Compute expected information gain (entropy reduction) for g on board i: IG_i(g) = H(C_i) - E_p[H(C_i | feedback = p)].
 - Sum IG_i(g) over boards to get total expected IG for g.
 - Choose g with maximum total expected IG.
 - Apply feedback and repeat.
"""

import csv
import random
import math
from collections import defaultdict
from quordle_game import compare_words

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    # Create a dummy tqdm that just returns the iterable
    def tqdm(iterable, *args, **kwargs):
        return iterable


def load_valid_words(filename='all_valid_words.txt'):
    """Load all valid words from file."""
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


def load_heatmap_data(filename='quordle_word_distribution.csv'):
    """Load letter position frequency data from CSV."""
    heatmap = {}
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                letter = row['Letter'].upper()
                heatmap[letter] = {
                    pos: int(row[f'Position {pos+1}'])
                    for pos in range(5)
                }
    except FileNotFoundError:
        print(f"Warning: Could not find {filename}. Entropy-based strategy will not work.")
        return None
    return heatmap


def filter_candidates_by_feedback(candidates, guess, feedback):
    """
    Filter candidate words based on feedback from a guess.
    
    Args:
        candidates: List of candidate words
        guess: The word that was guessed
        feedback: List of 5 integers (0=green, 1=yellow, -1=gray)
    
    Returns:
        Filtered list of candidate words
    """
    filtered = []
    
    for candidate in candidates:
        if candidate == guess:
            continue  # Skip the guess itself
        
        # Check if candidate is consistent with feedback
        is_valid = True
        
        # Track which letters in candidate have been "used" for matching
        candidate_used = [False] * 5
        guess_letter_counts = defaultdict(int)
        candidate_letter_counts = defaultdict(int)
        
        for i in range(5):
            guess_letter_counts[guess[i]] += 1
            candidate_letter_counts[candidate[i]] += 1
        
        # First pass: Check green (exact matches)
        for i in range(5):
            if feedback[i] == 0:  # Green
                if guess[i] != candidate[i]:
                    is_valid = False
                    break
                candidate_used[i] = True
        
        if not is_valid:
            continue
        
        # Second pass: Check yellow (wrong position)
        for i in range(5):
            if feedback[i] == 1:  # Yellow - letter is in word but wrong position
                if guess[i] == candidate[i]:
                    is_valid = False  # Can't be in same position
                    break
                # Check if this letter appears in candidate at a different position
                found = False
                for j in range(5):
                    if guess[i] == candidate[j] and not candidate_used[j] and j != i:
                        found = True
                        candidate_used[j] = True
                        break
                if not found:
                    is_valid = False
                    break
        
        if not is_valid:
            continue
        
        # Third pass: Check gray (not in word) - handle duplicate letters correctly
        # For each unique letter in the guess, count how many times it appears
        # and how many are green/yellow vs gray
        letter_status = defaultdict(lambda: {'green_yellow': 0, 'gray': 0})
        for i in range(5):
            letter = guess[i]
            if feedback[i] == 0 or feedback[i] == 1:
                letter_status[letter]['green_yellow'] += 1
            else:  # feedback[i] == -1
                letter_status[letter]['gray'] += 1
        
        # Check each letter that has at least one gray
        for letter, status in letter_status.items():
            if status['gray'] > 0:
                # Count occurrences in candidate
                candidate_count = sum(1 for k in range(5) if candidate[k] == letter)
                # Candidate can have at most as many occurrences as green+yellow
                max_allowed = status['green_yellow']
                if candidate_count > max_allowed:
                    is_valid = False
                    break
        
        if is_valid:
            filtered.append(candidate)
    
    return filtered


def compute_word_probability(word, heatmap_data):
    """
    Compute probability of a word based on heatmap data.
    
    Args:
        word: The word (5 letters, uppercase)
        heatmap_data: Dictionary of letter position frequencies
    
    Returns:
        Probability (unnormalized, proportional to frequency product)
    """
    if not heatmap_data:
        return 1.0  # Uniform if no heatmap data
    
    # Compute product of letter position frequencies
    prob = 1.0
    for pos in range(5):
        letter = word[pos]
        freq = heatmap_data.get(letter, {}).get(pos, 1)  # Default to 1 if not found
        prob *= (freq + 1)  # Add 1 to avoid zero probabilities
    
    return prob


def compute_entropy(candidates, heatmap_data=None):
    """
    Compute entropy of a candidate set using weighted probabilities.
    
    Args:
        candidates: List of candidate words
        heatmap_data: Optional dictionary of letter position frequencies
    
    Returns:
        Entropy in bits
    """
    if not candidates:
        return 0
    n = len(candidates)
    if n <= 1:
        return 0
    
    # If no heatmap data, use uniform distribution
    if not heatmap_data:
        return math.log2(n)
    
    # Compute probabilities for each candidate
    word_probs = {}
    total_prob = 0.0
    
    for candidate in candidates:
        prob = compute_word_probability(candidate, heatmap_data)
        word_probs[candidate] = prob
        total_prob += prob
    
    # Normalize probabilities
    if total_prob == 0:
        return math.log2(n)  # Fallback to uniform
    
    # Compute entropy: H = -sum(p * log2(p))
    entropy = 0.0
    for candidate in candidates:
        p = word_probs[candidate] / total_prob
        if p > 0:
            entropy -= p * math.log2(p)
    
    return entropy


def compute_expected_information_gain(guess, candidates, heatmap_data):
    """
    Compute expected information gain for a guess given candidate set.
    Uses weighted probabilities based on heatmap data.
    
    Args:
        guess: The word to guess
        candidates: List of candidate words
        heatmap_data: Dictionary of letter position frequencies
    
    Returns:
        Expected information gain
    """
    if not candidates:
        return 0
    
    if len(candidates) == 1:
        return 0  # Already know the answer
    
    # Current entropy using weighted probabilities
    H_before = compute_entropy(candidates, heatmap_data)
    
    # Compute probabilities for each candidate
    word_probs = {}
    total_prob = 0.0
    
    for candidate in candidates:
        prob = compute_word_probability(candidate, heatmap_data)
        word_probs[candidate] = prob
        total_prob += prob
    
    if total_prob == 0:
        return 0  # No valid probabilities
    
    # Normalize probabilities
    normalized_probs = {c: word_probs[c] / total_prob for c in candidates}
    
    # Simulate all possible feedback patterns and compute expected entropy
    # For each candidate solution, compute what feedback we'd get
    feedback_to_candidates = defaultdict(list)
    feedback_probs = defaultdict(float)
    
    for candidate in candidates:
        feedback = tuple(compare_words(guess, candidate, silent=True))
        feedback_to_candidates[feedback].append(candidate)
        # Weight by candidate probability
        feedback_probs[feedback] += normalized_probs[candidate]
    
    # Expected entropy after guess
    H_after = 0.0
    
    for feedback, prob_feedback in feedback_probs.items():
        if prob_feedback == 0:
            continue
        
        remaining_candidates = feedback_to_candidates[feedback]
        if not remaining_candidates:
            continue
        
        # Compute conditional probabilities for remaining candidates
        remaining_total_prob = sum(normalized_probs[c] for c in remaining_candidates)
        if remaining_total_prob == 0:
            continue
        
        # Compute entropy of remaining candidates with conditional probabilities
        H_remaining = 0.0
        for candidate in remaining_candidates:
            p_cond = normalized_probs[candidate] / remaining_total_prob
            if p_cond > 0:
                H_remaining -= p_cond * math.log2(p_cond)
        
        H_after += prob_feedback * H_remaining
    
    # Information gain
    IG = H_before - H_after
    return IG


def baseline_random_guessing(words, valid_words, max_turns=9):
    """
    Baseline 1: Random Guessing
    Pick uniformly from all_valid_words.txt, ignoring feedback entirely.
    
    Args:
        words: List of 4 target words
        valid_words: List of all valid words to guess from
        max_turns: Maximum number of guesses allowed
    
    Returns:
        Tuple (solved_count, num_guesses, guesses_list)
    """
    solved = [False] * 4
    guesses = []
    
    for turn in range(max_turns):
        if all(solved):
            break
        
        # Pick random word
        guess = random.choice(valid_words)
        guesses.append(guess)
        
        # Check feedback for all unsolved words
        for i in range(4):
            if not solved[i]:
                feedback = compare_words(guess, words[i], silent=True)
                if all(f == 0 for f in feedback):
                    solved[i] = True
    
    return sum(solved), len(guesses), guesses


def baseline_feedback_informed_random(words, valid_words, max_turns=9):
    """
    Baseline 2: Feedback-Informed Random Guessing
    Maintain candidate sets per board, pick uniformly from union of candidate sets.
    
    Args:
        words: List of 4 target words
        valid_words: List of all valid words to guess from
        max_turns: Maximum number of guesses allowed
    
    Returns:
        Tuple (solved_count, num_guesses, guesses_list)
    """
    solved = [False] * 4
    candidate_sets = [valid_words.copy() for _ in range(4)]
    guesses = []
    
    for turn in range(max_turns):
        if all(solved):
            break
        
        # Get union of candidate sets for unsolved boards
        union_candidates = set()
        for i in range(4):
            if not solved[i]:
                union_candidates.update(candidate_sets[i])
        
        if not union_candidates:
            # Fallback to all valid words if no candidates
            union_candidates = set(valid_words)
        
        # Pick uniformly from union
        guess = random.choice(list(union_candidates))
        guesses.append(guess)
        
        # Update candidate sets based on feedback
        for i in range(4):
            if not solved[i]:
                feedback = compare_words(guess, words[i], silent=True)
                
                # Check if solved
                if all(f == 0 for f in feedback):
                    solved[i] = True
                else:
                    # Filter candidates based on feedback
                    candidate_sets[i] = filter_candidates_by_feedback(
                        candidate_sets[i], guess, feedback
                    )
    
    return sum(solved), len(guesses), guesses


def baseline_entropy_based(words, valid_words, heatmap_data, max_turns=9, top_n=500):
    """
    Baseline 3: Entropy-Based Guessing
    Use information gain to select optimal guesses.
    
    Args:
        words: List of 4 target words
        valid_words: List of all valid words to guess from
        heatmap_data: Dictionary of letter position frequencies
        max_turns: Maximum number of guesses allowed
        top_n: Number of top candidates to consider for guessing
    
    Returns:
        Tuple (solved_count, num_guesses, guesses_list)
    """
    solved = [False] * 4
    candidate_sets = [valid_words.copy() for _ in range(4)]
    guesses = []
    
    # Prune valid words to top N based on heatmap probabilities
    # Sort words by probability (higher is better) and take top N
    if heatmap_data:
        word_scores = [(word, compute_word_probability(word, heatmap_data)) 
                      for word in valid_words]
        word_scores.sort(key=lambda x: x[1], reverse=True)
        guess_pool = [word for word, _ in word_scores[:top_n]]
    else:
        # Fallback to first N words if no heatmap data
        guess_pool = valid_words[:top_n] if len(valid_words) > top_n else valid_words
    
    for turn in range(max_turns):
        if all(solved):
            break
        
        # Compute information gain for each candidate guess
        best_guess = None
        best_ig = -float('inf')
        
        # Limit search to reasonable number of candidates
        search_pool = list(set(guess_pool + 
                              [c for cs in candidate_sets for c in cs[:50]]))[:200]
        
        # Add progress bar for guess evaluation (this is the slow part)
        solved_count = sum(solved)
        guess_iter = tqdm(search_pool, desc=f"Turn {turn+1}/{max_turns} (Solved: {solved_count}/4)", 
                         unit="guess", leave=False, disable=not TQDM_AVAILABLE)
        
        for guess in guess_iter:
            total_ig = 0
            
            # Sum information gain across all unsolved boards
            for i in range(4):
                if not solved[i] and candidate_sets[i]:
                    ig = compute_expected_information_gain(
                        guess, candidate_sets[i], heatmap_data
                    )
                    total_ig += ig
            
            if total_ig > best_ig:
                best_ig = total_ig
                best_guess = guess
            
            # Update progress bar with current best IG
            if TQDM_AVAILABLE:
                guess_iter.set_postfix({'best_ig': f"{best_ig:.3f}"})
        
        # Fallback to random if no good guess found
        if best_guess is None:
            union_candidates = set()
            for i in range(4):
                if not solved[i]:
                    union_candidates.update(candidate_sets[i])
            if union_candidates:
                best_guess = random.choice(list(union_candidates))
            else:
                best_guess = random.choice(valid_words)
        
        guesses.append(best_guess)
        
        # Update candidate sets based on feedback
        for i in range(4):
            if not solved[i]:
                feedback = compare_words(best_guess, words[i], silent=True)
                
                # Check if solved
                if all(f == 0 for f in feedback):
                    solved[i] = True
                else:
                    # Filter candidates based on feedback
                    candidate_sets[i] = filter_candidates_by_feedback(
                        candidate_sets[i], best_guess, feedback
                    )
    
    return sum(solved), len(guesses), guesses


def evaluate_baseline(baseline_func, test_words_list, valid_words, heatmap_data=None, num_games=100):
    """
    Evaluate a baseline strategy on multiple games.
    
    Args:
        baseline_func: Function to evaluate (takes words, valid_words, max_turns)
        test_words_list: List of (word1, word2, word3, word4) tuples to test on
        valid_words: List of all valid words
        heatmap_data: Optional heatmap data for entropy-based strategy
        num_games: Number of games to run
    
    Returns:
        Dictionary with statistics
    """
    results = {
        'total_games': 0,
        'games_solved': 0,
        'total_guesses': 0,
        'solved_counts': defaultdict(int),
        'guess_counts': []
    }
    
    num_games_to_run = min(num_games, len(test_words_list))
    game_iter = tqdm(range(num_games_to_run), desc="Evaluating games", unit="game")
    
    for i in game_iter:
        words = test_words_list[i]
        if heatmap_data:
            solved, num_guesses, guesses = baseline_func(words, valid_words, heatmap_data)
        else:
            solved, num_guesses, guesses = baseline_func(words, valid_words)
        
        results['total_games'] += 1
        results['total_guesses'] += num_guesses
        results['guess_counts'].append(num_guesses)
        results['solved_counts'][solved] += 1
        
        if solved == 4:
            results['games_solved'] += 1
        
        # Update progress bar description with current stats
        if TQDM_AVAILABLE:
            game_iter.set_postfix({
                'solved': f"{results['games_solved']}/{results['total_games']}",
                'avg_guesses': f"{results['total_guesses']/results['total_games']:.1f}"
            })
    
    results['avg_guesses'] = results['total_guesses'] / results['total_games'] if results['total_games'] > 0 else 0
    results['solve_rate'] = results['games_solved'] / results['total_games'] if results['total_games'] > 0 else 0
    
    return results


def load_test_puzzles(filename='data/quordle_test.csv', num_puzzles=None):
    """Load test puzzles from CSV file."""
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


if __name__ == '__main__':
    # Load data
    print("Loading data...")
    valid_words = load_valid_words('all_valid_words.txt')
    print(f"Loaded {len(valid_words)} valid words")
    
    heatmap_data = load_heatmap_data('quordle_word_distribution.csv')
    if heatmap_data:
        print("Loaded heatmap data")
    
    # Load test puzzles
    test_puzzles = load_test_puzzles('data/quordle_test.csv', num_puzzles=100)
    print(f"Loaded {len(test_puzzles)} test puzzles")
    
    if not test_puzzles:
        print("No test puzzles found. Creating sample test...")
        # Create a simple test
        test_puzzles = [['APPLE', 'HOUSE', 'QUART', 'BEACH']]
    
    # Evaluate baselines
    print("\n" + "="*60)
    print("Evaluating Baseline 1: Random Guessing")
    print("="*60)
    results1 = evaluate_baseline(
        baseline_random_guessing, test_puzzles, valid_words, num_games=50
    )
    print(f"Solve rate: {results1['solve_rate']:.2%}")
    print(f"Average guesses: {results1['avg_guesses']:.2f}")
    print(f"Solved distribution: {dict(results1['solved_counts'])}")
    
    print("\n" + "="*60)
    print("Evaluating Baseline 2: Feedback-Informed Random")
    print("="*60)
    results2 = evaluate_baseline(
        baseline_feedback_informed_random, test_puzzles, valid_words, num_games=50
    )
    print(f"Solve rate: {results2['solve_rate']:.2%}")
    print(f"Average guesses: {results2['avg_guesses']:.2f}")
    print(f"Solved distribution: {dict(results2['solved_counts'])}")
    
    if heatmap_data:
        print("\n" + "="*60)
        print("Evaluating Baseline 3: Entropy-Based")
        print("="*60)
        results3 = evaluate_baseline(
            baseline_entropy_based, test_puzzles, valid_words, 
            heatmap_data, num_games=5  # Fewer games as it's slower
        )
        print(f"Solve rate: {results3['solve_rate']:.2%}")
        print(f"Average guesses: {results3['avg_guesses']:.2f}")
        print(f"Solved distribution: {dict(results3['solved_counts'])}")
    else:
        print("\nSkipping Entropy-Based baseline (no heatmap data)")
