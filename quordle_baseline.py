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
import time
from collections import defaultdict, Counter
from quordle_game import compare_words

try:
    import matplotlib.pyplot as plt
    import numpy as np
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    # Create a dummy tqdm that just returns the iterable
    def tqdm(iterable, *args, **kwargs):
        return iterable


def load_valid_words(filename='all_valid_words.txt'):
    """
    Load all valid 5-letter words from a text file.
    
    - filename: path to text file with one word per line
    Returns: list of uppercase 5-letter words
    """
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
    """
    Load letter position frequency data from CSV file.
    
    - filename: path to CSV file with Letter, Position 1-5 columns
    Returns: dictionary mapping letter -> {position: frequency}, or None if file not found
    """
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


def filter_candidates_from_all_valid_words(candidates, guess, feedback):
    """
    Filter candidate words to those consistent with Wordle-style feedback.
    Uses feedback format: 0=green, 1=yellow, -1=gray.
    
    - candidates: list of candidate words (uppercase)
    - guess: the word that was guessed (uppercase)
    - feedback: list of 5 integers (0=green, 1=yellow, -1=gray)
    Returns: filtered list of candidate words consistent with feedback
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


def filter_candidates_by_feedback(candidates, guess, feedback):
    """
    Filter candidate words to those consistent with feedback tuple.
    Uses feedback format: 0=green, 1=yellow, 2=gray (from get_feedback function).
    
    - candidates: list of candidate words (uppercase)
    - guess: the word that was guessed (uppercase)
    - feedback: tuple/list of 5 integers (0=green, 1=yellow, 2=gray)
    Returns: filtered list of candidate words consistent with feedback
    """
    filtered = []
    g = guess.upper()
    for cand in candidates:
        cand = cand.upper()
        # Compute feedback of g vs cand using get_feedback, must match provided feedback
        cand_fb = get_feedback(g, cand)
        if cand_fb == tuple(feedback):
            filtered.append(cand)
    return filtered


def compute_word_probability(word, heatmap_data):
    """
    Compute unnormalized probability of a word based on heatmap letter frequencies.
    Probability is product of letter position frequencies from heatmap.
    
    - word: 5-letter word (uppercase)
    - heatmap_data: dictionary mapping letter -> {position: frequency}
    Returns: unnormalized probability (proportional to frequency product)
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

def get_feedback(guess, solution):
    """
    Compute Wordle-style feedback for a guess against a solution.
    Handles duplicate letters correctly according to Wordle rules.
    
    - guess: guessed word (uppercase)
    - solution: target word (uppercase)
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

    # Second pass: yellows (use remaining unmatched letters in solution)
    for i in range(5):
        if feedback[i] == 0:
            continue
        for j in range(5):
            if not sol_used[j] and guess[i] == solution[j]:
                feedback[i] = 1
                sol_used[j] = True
                break
        # else remains GRAY (2)
    return tuple(feedback)


def entropy_from_unnormalized(unnormalized_probs):
    """
    Compute entropy in bits from a list of unnormalized probabilities.
    
    - unnormalized_probs: list of nonnegative unnormalized probabilities
    Returns: entropy in bits (float)
    """
    total = sum(unnormalized_probs)
    if total <= 0:
        return 0.0
    # Normalize
    ent = 0.0
    for p in unnormalized_probs:
        if p <= 0:
            continue
        q = p / total
        ent -= q * math.log2(q)
    return ent


def compute_entropy(candidates, heatmap_data=None, word_prob_cache=None):
    """
    Compute entropy in bits of a candidate word set.
    Uses weighted probabilities from heatmap if provided, otherwise uniform distribution.
    
    - candidates: list of candidate words
    - heatmap_data: optional dictionary for weighted probabilities
    - word_prob_cache: optional cache dictionary to store word probabilities
    Returns: entropy in bits (float)
    """
    n = len(candidates)
    if n <= 1:
        return 0.0

    # Uniform fallback
    if not heatmap_data:
        return math.log2(n)

    # Compute unnormalized probabilities
    unnorm = []
    cache = word_prob_cache if word_prob_cache is not None else {}
    total_prob = 0.0
    for w in candidates:
        if w in cache:
            p = cache[w]
        else:
            p = compute_word_probability(w, heatmap_data)
            # Ensure non-zero
            if p <= 0:
                p = 1e-12
            if cache is not None:
                cache[w] = p
        unnorm.append(p)
        total_prob += p

    if total_prob <= 0:
        return math.log2(n)

    # Compute entropy
    return entropy_from_unnormalized(unnorm)


def sample_candidates_for_ig(candidates, word_prob_cache, heatmap_data, max_samples=200):
    """
    Sample candidates for information gain computation when set is too large.
    Returns top candidates by probability and their normalized weights.
    
    - candidates: list of candidate words
    - word_prob_cache: dictionary cache for word probabilities
    - heatmap_data: dictionary for computing probabilities
    - max_samples: maximum number of candidates to return
    Returns: tuple (sampled_candidates_list, normalized_probabilities_list)
    """
    n = len(candidates)
    if n <= max_samples:
        # return full list with associated (unnormalized) probs
        probs = []
        total = 0.0
        for w in candidates:
            p = word_prob_cache.get(w)
            if p is None:
                p = compute_word_probability(w, heatmap_data)
                word_prob_cache[w] = p
            probs.append(p)
            total += p
        if total <= 0:
            # treat uniform
            return candidates, [1.0 / len(candidates)] * len(candidates)
        return candidates, [p / total for p in probs]

    # Otherwise sample without replacement proportional to weight (approx)
    # Use reservoir sampling weighted by probability: simplest is to pick top-prob words by prob
    # for speed and determinism: take top `max_samples` by word_prob
    scored = []
    for w in candidates:
        p = word_prob_cache.get(w)
        if p is None:
            p = compute_word_probability(w, heatmap_data)
            word_prob_cache[w] = p
        scored.append((p, w))
    scored.sort(reverse=True)
    sampled = [w for (_, w) in scored[:max_samples]]
    sampled_probs = [word_prob_cache[w] for w in sampled]
    s_total = sum(sampled_probs)
    if s_total <= 0:
        return sampled, [1.0 / len(sampled)] * len(sampled)
    return sampled, [p / s_total for p in sampled_probs]


def compute_expected_information_gain(guess, candidates, heatmap_data=None, max_enumeration=500, word_prob_cache=None):
    """
    Compute expected information gain for a guess over a candidate set.
    Uses weighted probabilities from heatmap if provided. Samples candidates if set is too large.
    
    - guess: word to evaluate (uppercase)
    - candidates: list of candidate solution words
    - heatmap_data: optional dictionary for weighted probabilities
    - max_enumeration: maximum candidates to evaluate exactly (samples if larger)
    - word_prob_cache: optional cache dictionary for word probabilities
    Returns: expected information gain in bits (non-negative float)
    """
    if not candidates:
        return 0.0
    n = len(candidates)
    if n == 1:
        return 0.0

    # prepare probability weights
    if word_prob_cache is None:
        word_prob_cache = {}

    if heatmap_data:
        # compute unnormalized weights
        weights = []
        total = 0.0
        for w in candidates:
            p = word_prob_cache.get(w)
            if p is None:
                p = compute_word_probability(w, heatmap_data)
                word_prob_cache[w] = p
            weights.append(p)
            total += p
        if total <= 0:
            # fallback to uniform
            weights = [1.0] * len(candidates)
            total = len(candidates)
        probs = [w / total for w in weights]
    else:
        # uniform probabilities
        probs = [1.0 / n] * n

    # if too large, choose a sampled subset (prefer highest-weight words)
    if len(candidates) > max_enumeration:
        if heatmap_data:
            # take top max_enumeration by weight
            items = list(zip(candidates, probs))
            items.sort(key=lambda x: word_prob_cache.get(x[0], 0), reverse=True)
            items = items[:max_enumeration]
            subs, subp = zip(*items)
            # renormalize subp
            s_total = sum(subp)
            if s_total <= 0:
                subp = [1.0 / len(subp)] * len(subp)
            else:
                subp = [p / s_total for p in subp]
            candidates_for_ig = list(subs)
            probs_for_ig = list(subp)
        else:
            # random sample uniformly
            subs = random.sample(candidates, max_enumeration)
            candidates_for_ig = subs
            probs_for_ig = [1.0 / len(subs)] * len(subs)
    else:
        candidates_for_ig = list(candidates)
        probs_for_ig = probs

    # Current entropy H_before = -sum p log2 p
    H_before = 0.0
    for p in probs_for_ig:
        if p > 0:
            H_before -= p * math.log2(p)

    # Group candidates by feedback pattern
    groups = defaultdict(float)        # feedback -> total prob mass
    group_members = defaultdict(list)  # feedback -> members (for conditional entropy)
    for w, p in zip(candidates_for_ig, probs_for_ig):
        fb = get_feedback(guess, w)
        groups[fb] += p
        group_members[fb].append((w, p))

    # Expected entropy after observing feedback:
    H_after = 0.0
    for fb, mass in groups.items():
        if mass <= 0:
            continue
        # conditional entropy within this group
        members = group_members[fb]
        s = sum(p for (_, p) in members)
        if s <= 0:
            continue
        H_group = 0.0
        for (_, p) in members:
            q = p / s
            if q > 0:
                H_group -= q * math.log2(q)
        H_after += mass * H_group

    IG = H_before - H_after
    if IG < 0:
        IG = 0.0
    return IG


def baseline_random_guessing(words, valid_words, max_turns=9):
    """
    Random guessing baseline: picks guesses uniformly at random, ignoring feedback.
    
    - words: list of 4 target solution words (the test game)
    - valid_words: list of allowed guess words
    - max_turns: maximum number of guesses allowed
    Returns: tuple (solved_count, num_guesses, guesses_list)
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
    Feedback-informed random baseline: maintains candidate sets per board, picks uniformly from union.
    
    - words: list of 4 target solution words (the test game)
    - valid_words: list of allowed guess words
    - max_turns: maximum number of guesses allowed
    Returns: tuple (solved_count, num_guesses, guesses_list)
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
                    candidate_sets[i] = filter_candidates_from_all_valid_words(
                        candidate_sets[i], guess, feedback
                    )
    
    return sum(solved), len(guesses), guesses


def baseline_entropy_based(words, valid_words, heatmap_data=None, solution_list=None,
                           max_turns=9, top_n_guess_pool=200, search_pool_cap=400):
    """
    Improved entropy baseline for Quordle with singleton-priority.
    - words: list of 4 solutions (the test game)
    - valid_words: list of allowed guesses
    - heatmap_data: optional heatmap for weighting
    - solution_list: list of possible solutions (preferred). If None, valid_words will be used.
    """
    solved = [False] * 4
    # candidate sets should be solution_list (possible answers), not the entire guess vocabulary
    if solution_list:
        candidate_sets = [solution_list.copy() for _ in range(4)]
    else:
        candidate_sets = [valid_words.copy() for _ in range(4)]

    guesses = []
    word_prob_cache = {}

    # build a guess pool (allowed guesses) prioritized by heatmap probability
    if heatmap_data:
        scored = [(compute_word_probability(w, heatmap_data), w) for w in valid_words]
        scored.sort(reverse=True)
        guess_pool_top = [w for _, w in scored[:top_n_guess_pool]]
        # cache probabilities for top pool
        for p, w in scored[:top_n_guess_pool]:
            word_prob_cache[w] = p
    else:
        guess_pool_top = valid_words[:top_n_guess_pool]

    for turn in range(max_turns):
        if all(solved):
            break

        # --- PRIORITIZE SINGLETONS: if any board has candidate size 1, guess among those first ---
        singleton_union = set()
        for i, cs in enumerate(candidate_sets):
            if (not solved[i]) and len(cs) == 1:
                singleton_union.add(cs[0])

        if singleton_union:
            # choose best singleton (prefer heatmap probability if available)
            if heatmap_data:
                best_guess = max(singleton_union,
                                 key=lambda w: word_prob_cache.get(w, compute_word_probability(w, heatmap_data)))
                # ensure cache filled
                word_prob_cache.setdefault(best_guess, compute_word_probability(best_guess, heatmap_data))
            else:
                # deterministic pick for reproducibility
                best_guess = sorted(singleton_union)[0]
            best_ig = None  # indicate chosen by singleton rule
        else:
            # Build search pool: mix top guess_pool and top of each candidate set
            pool = set(guess_pool_top)
            for cs in candidate_sets:
                if not cs:
                    continue
                # pick top up to 30 from cs (if heatmap present, sort by prob)
                if heatmap_data:
                    cs_sorted = sorted(cs, key=lambda x: word_prob_cache.get(x, compute_word_probability(x, heatmap_data)), reverse=True)
                    top_cs = cs_sorted[:30]
                    for w in top_cs:
                        word_prob_cache.setdefault(w, compute_word_probability(w, heatmap_data))
                else:
                    top_cs = cs[:30]
                pool.update(top_cs)

            pool_list = list(pool)
            # cap pool
            if len(pool_list) > search_pool_cap:
                if heatmap_data:
                    pool_list.sort(key=lambda w: word_prob_cache.get(w, 0), reverse=True)
                else:
                    random.shuffle(pool_list)
                pool_list = pool_list[:search_pool_cap]

            # evaluate IG sum across boards
            best_guess = None
            best_ig = -1.0
            for guess in pool_list:
                total_ig = 0.0
                for i in range(4):
                    if solved[i] or not candidate_sets[i]:
                        continue
                    ig = compute_expected_information_gain(guess, candidate_sets[i], heatmap_data,
                                                           max_enumeration=300, word_prob_cache=word_prob_cache)
                    total_ig += ig
                if total_ig > best_ig:
                    best_ig = total_ig
                    best_guess = guess

            # fallback robustly
            if best_guess is None:
                union = set()
                for i in range(4):
                    if not solved[i]:
                        union.update(candidate_sets[i])
                best_guess = random.choice(list(union)) if union else random.choice(valid_words)

        # PRINT DEBUG INFO
        if best_ig is None:
            best_ig_str = "SINGLETON"
        else:
            best_ig_str = f"{best_ig:.3f}"
        # print(f"Turn {turn+1} | guess={best_guess} | best_ig={best_ig_str}")
        # print("Candidate sizes:", [len(cs) for cs in candidate_sets])
        # show top 5 candidates (by heatmap prob if available) for each board
        for i, cs in enumerate(candidate_sets):
            if not cs:
                top5 = []
            elif not heatmap_data:
                top5 = cs[:5]
            else:
                top5 = sorted(cs, key=lambda w: word_prob_cache.get(w, compute_word_probability(w, heatmap_data)), reverse=True)[:5]
            # print(f"  Board {i+1} top{len(top5)}:", top5)

        # append guess and apply feedback to each board and update candidate sets
        guesses.append(best_guess)
        for i in range(4):
            if solved[i]:
                continue
            fb = get_feedback(best_guess, words[i])
            if all(x == 0 for x in fb):
                solved[i] = True
                candidate_sets[i] = [best_guess]
            else:
                candidate_sets[i] = filter_candidates_by_feedback(candidate_sets[i], best_guess, fb)

    return sum(solved), len(guesses), guesses



def evaluate_baseline(baseline_func, test_words_list, valid_words, heatmap_data=None, num_games=100, baseline_name="Unknown"):
    """
    Evaluate a baseline strategy on multiple test games and return detailed statistics.
    
    - baseline_func: function to evaluate (takes words, valid_words, and optional heatmap_data)
    - test_words_list: list of 4-word puzzles to test on
    - valid_words: list of allowed guess words
    - heatmap_data: optional heatmap dictionary for entropy-based strategies
    - num_games: number of games to run
    - baseline_name: name of the baseline for tracking
    Returns: dictionary with solve_rate, avg_guesses, solved_counts, per_puzzle_results, timing, etc.
    """
    results = {
        'baseline_name': baseline_name,
        'total_games': 0,
        'games_solved': 0,
        'total_guesses': 0,
        'total_time': 0.0,
        'solved_counts': defaultdict(int),
        'guess_counts': [],
        'times': [],
        'per_puzzle_results': []  # List of dicts with puzzle info
    }
    
    num_games_to_run = min(num_games, len(test_words_list))
    game_iter = tqdm(range(num_games_to_run), desc=f"Evaluating {baseline_name}", unit="game")
    
    for i in game_iter:
        words = test_words_list[i]
        
        # Time the baseline execution
        start_time = time.time()
        if heatmap_data:
            solved, num_guesses, guesses = baseline_func(words, valid_words, heatmap_data)
        else:
            solved, num_guesses, guesses = baseline_func(words, valid_words)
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
        
        # Update progress bar description with current stats
        if TQDM_AVAILABLE:
            game_iter.set_postfix({
                'solved': f"{results['games_solved']}/{results['total_games']}",
                'avg_guesses': f"{results['total_guesses']/results['total_games']:.1f}",
                'avg_time': f"{results['total_time']/results['total_games']:.2f}s"
            })
    
    results['avg_guesses'] = results['total_guesses'] / results['total_games'] if results['total_games'] > 0 else 0
    results['solve_rate'] = results['games_solved'] / results['total_games'] if results['total_games'] > 0 else 0
    results['avg_time'] = results['total_time'] / results['total_games'] if results['total_games'] > 0 else 0
    results['median_time'] = sorted(results['times'])[len(results['times']) // 2] if results['times'] else 0
    
    return results


def load_test_puzzles(filename='data/quordle_test.csv', num_puzzles=None):
    """
    Load test puzzles from CSV file with Word 1-4 columns.
    
    - filename: path to CSV file with puzzle data
    - num_puzzles: optional limit on number of puzzles to load
    Returns: list of 4-word puzzle lists
    """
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


def save_results_to_file(all_results, output_file='quordle_baseline.txt'):
    """
    Save detailed baseline evaluation results to a text file.
    
    - all_results: list of result dictionaries from evaluate_baseline
    - output_file: path to output text file
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("QUORDLE BASELINE EVALUATION RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        # Summary statistics for all baselines
        f.write("SUMMARY STATISTICS\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Baseline':<30} {'Solve Rate':<15} {'Avg Guesses':<15} {'Avg Time (s)':<15}\n")
        f.write("-" * 80 + "\n")
        
        for result in all_results:
            name = result['baseline_name']
            solve_rate = result['solve_rate']
            avg_guesses = result['avg_guesses']
            avg_time = result['avg_time']
            f.write(f"{name:<30} {solve_rate:>6.2%}        {avg_guesses:>6.2f}        {avg_time:>8.3f}\n")
        
        f.write("\n\n")
        
        # Detailed results for each baseline
        for result in all_results:
            f.write("=" * 80 + "\n")
            f.write(f"BASELINE: {result['baseline_name']}\n")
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
            
            f.write(f"\nFailed Puzzles: {len(failures)}\n")
            if failures:
                f.write("  Failed puzzles:\n")
                for p in failures:
                    f.write(f"    Puzzle {p['puzzle_id']}: {', '.join(p['words'])} - {p['solved']}/4 solved in {p['num_guesses']} guesses\n")
            
            f.write("\n\n")
        
        # Cross-baseline comparison: which puzzles are hard?
        f.write("=" * 80 + "\n")
        f.write("PUZZLE DIFFICULTY ANALYSIS\n")
        f.write("=" * 80 + "\n\n")
        
        # Find puzzles that all baselines failed on
        puzzle_success_map = defaultdict(list)
        for result in all_results:
            for p in result['per_puzzle_results']:
                puzzle_key = tuple(p['words'])
                puzzle_success_map[puzzle_key].append((result['baseline_name'], p['success']))
        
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
        
        f.write(f"Puzzles where ALL baselines failed: {len(all_failed)}\n")
        for puzzle in all_failed[:10]:
            f.write(f"  {', '.join(puzzle)}\n")
        
        f.write(f"\nPuzzles where ALL baselines succeeded: {len(all_succeeded)}\n")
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


def create_comparison_charts(all_results, output_prefix='quordle_baseline'):
    """
    Create comparison charts for baseline evaluation results.
    
    - all_results: list of result dictionaries from evaluate_baseline
    - output_prefix: prefix for output image files
    """
    if not MATPLOTLIB_AVAILABLE:
        print("Warning: matplotlib not available. Skipping chart generation.")
        return
    
    baseline_names = [r['baseline_name'] for r in all_results]
    
    # Chart 1: Solve Rate Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    solve_rates = [r['solve_rate'] * 100 for r in all_results]
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    
    bars = ax.bar(baseline_names, solve_rates, color=colors[:len(baseline_names)])
    ax.set_ylabel('Solve Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Baseline Solve Rate Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_1_solve_rate.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Chart 2: Average Guesses Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    avg_guesses = [r['avg_guesses'] for r in all_results]
    
    bars = ax.bar(baseline_names, avg_guesses, color=colors[:len(baseline_names)])
    ax.set_ylabel('Average Guesses', fontsize=12, fontweight='bold')
    ax.set_title('Average Number of Guesses per Game', fontsize=14, fontweight='bold')
    ax.axhline(y=9, color='r', linestyle='--', alpha=0.5, label='Max Guesses (9)')
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_2_avg_guesses.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Chart 3: Time Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    avg_times = [r['avg_time'] for r in all_results]
    
    bars = ax.bar(baseline_names, avg_times, color=colors[:len(baseline_names)])
    ax.set_ylabel('Average Time (seconds)', fontsize=12, fontweight='bold')
    ax.set_title('Average Execution Time per Game', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}s',
                ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_3_avg_time.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Chart 4: Solved Distribution (Stacked Bar)
    fig, ax = plt.subplots(figsize=(12, 6))
    
    solved_counts_data = {}
    for result in all_results:
        name = result['baseline_name']
        solved_counts_data[name] = [result['solved_counts'][i] for i in range(5)]
    
    x = np.arange(len(baseline_names))
    width = 0.6
    bottom = np.zeros(len(baseline_names))
    
    # Colors and labels: 0/4 at bottom, 4/4 at top
    colors_dist = ['#95a5a6', '#e74c3c', '#e67e22', '#f39c12', '#2ecc71']  # grey, red, dark orange, light orange, green
    labels = ['0/4 solved', '1/4 solved', '2/4 solved', '3/4 solved', '4/4 solved']
    
    # Stack from bottom (0/4) to top (4/4)
    for i in range(5):
        values = [solved_counts_data[name][i] for name in baseline_names]
        ax.bar(x, values, width, label=labels[i], bottom=bottom, color=colors_dist[i])
        bottom += values
    
    ax.set_ylabel('Number of Games', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Solved Words per Game', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(baseline_names, rotation=45, ha='right')
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_4_solved_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Chart 5: Guess Count Distribution (Box Plot)
    fig, ax = plt.subplots(figsize=(10, 6))
    
    guess_data = [r['guess_counts'] for r in all_results]
    bp = ax.boxplot(guess_data, labels=baseline_names, patch_artist=True)
    
    for patch, color in zip(bp['boxes'], colors[:len(baseline_names)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Number of Guesses', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Guesses per Game (Box Plot)', fontsize=14, fontweight='bold')
    ax.axhline(y=9, color='r', linestyle='--', alpha=0.5, label='Max Guesses (9)')
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_5_guess_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Chart 6: Time Distribution (Box Plot)
    fig, ax = plt.subplots(figsize=(10, 6))
    
    time_data = [r['times'] for r in all_results]
    bp = ax.boxplot(time_data, labels=baseline_names, patch_artist=True)
    
    for patch, color in zip(bp['boxes'], colors[:len(baseline_names)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Execution Time per Game (Box Plot)', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_6_time_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Generated {6} comparison charts with prefix '{output_prefix}'")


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
    all_results = []
    
    print("\n" + "="*60)
    print("Evaluating Baseline 1: Random Guessing")
    print("="*60)
    results1 = evaluate_baseline(
        baseline_random_guessing, test_puzzles, valid_words, 
        num_games=50, baseline_name="Random Guessing"
    )
    print(f"Solve rate: {results1['solve_rate']:.2%}")
    print(f"Average guesses: {results1['avg_guesses']:.2f}")
    print(f"Average time: {results1['avg_time']:.3f}s")
    print(f"Solved distribution: {dict(results1['solved_counts'])}")
    all_results.append(results1)
    
    print("\n" + "="*60)
    print("Evaluating Baseline 2: Feedback-Informed Random")
    print("="*60)
    results2 = evaluate_baseline(
        baseline_feedback_informed_random, test_puzzles, valid_words, 
        num_games=50, baseline_name="Feedback-Informed Random"
    )
    print(f"Solve rate: {results2['solve_rate']:.2%}")
    print(f"Average guesses: {results2['avg_guesses']:.2f}")
    print(f"Average time: {results2['avg_time']:.3f}s")
    print(f"Solved distribution: {dict(results2['solved_counts'])}")
    all_results.append(results2)
    
    if heatmap_data:
        print("\n" + "="*60)
        print("Evaluating Baseline 3: Entropy-Based")
        print("="*60)
        results3 = evaluate_baseline(
            baseline_entropy_based, test_puzzles, valid_words, 
            heatmap_data, num_games=50, baseline_name="Entropy-Based" 
        )
        print(f"Solve rate: {results3['solve_rate']:.2%}")
        print(f"Average guesses: {results3['avg_guesses']:.2f}")
        print(f"Average time: {results3['avg_time']:.3f}s")
        print(f"Solved distribution: {dict(results3['solved_counts'])}")
        all_results.append(results3)
    else:
        print("\nSkipping Entropy-Based baseline (no heatmap data)")
    
    # Save results to file
    print("\n" + "="*60)
    print("Saving results to file...")
    print("="*60)
    save_results_to_file(all_results, 'quordle_baseline.txt')
    print("Results saved to quordle_baseline.txt")
    
    # Generate comparison charts
    print("\n" + "="*60)
    print("Generating comparison charts...")
    print("="*60)
    create_comparison_charts(all_results, 'quordle_baseline')
    print("\nEvaluation complete! Check quordle_baseline.txt and quordle_baseline_*.png files.")
