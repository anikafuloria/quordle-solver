"""
Quordle Solver - Word comparison function for Wordle-style feedback
"""

import os
import csv
import random

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    TKINTER_AVAILABLE = True
except ImportError:
    TKINTER_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    from dotenv import load_dotenv
    DOTENV_AVAILABLE = True
except ImportError:
    DOTENV_AVAILABLE = False

# Load .env file if dotenv is available
if DOTENV_AVAILABLE:
    load_dotenv()


class QuordleGUI:
    """GUI visualizer for Quordle game."""
    
    def __init__(self, words):
        """
        Initialize the Quordle GUI.
        
        Args:
            words: List of 4 words to guess
        """
        if not TKINTER_AVAILABLE:
            raise RuntimeError("tkinter is not available. Cannot create GUI.")
        
        self.words = [w.upper() for w in words]
        self.solved = [False, False, False, False]
        self.guesses = []
        self.max_guesses = 9
        self.current_guess = ""
        
        # Letter states across all games: 'green', 'yellow', 'gray', or None (not guessed)
        self.letter_states = {chr(c): None for c in range(ord('A'), ord('Z') + 1)}
        
        # Create main window
        self.root = tk.Tk()
        self.root.title("Quordle")
        self.root.geometry("800x900")
        self.root.configure(bg='#121213')
        
        # Create main container
        main_frame = tk.Frame(self.root, bg='#121213')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create 2x2 grid for the 4 word games
        games_frame = tk.Frame(main_frame, bg='#121213')
        games_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create 4 game grids in a 2x2 layout
        self.grids = []
        for idx in range(4):
            row = idx // 2
            col = idx % 2
            grid_frame = self._create_grid(games_frame, idx)
            grid_frame.grid(row=row, column=col, padx=5, pady=5)
            self.grids.append(grid_frame)
        
        # Input area
        input_frame = tk.Frame(main_frame, bg='#121213')
        input_frame.pack(pady=10)
        
        input_label = tk.Label(input_frame, text="Enter your guess:", 
                              bg='#121213', fg='white', font=('Arial', 12))
        input_label.pack()
        
        input_container = tk.Frame(input_frame, bg='#121213')
        input_container.pack(pady=5)
        
        self.input_boxes = []
        for i in range(5):
            box = tk.Label(input_container, text="", width=3, height=2,
                          bg='#3a3a3c', fg='white', font=('Arial', 16, 'bold'),
                          relief=tk.RAISED, borderwidth=2)
            box.pack(side=tk.LEFT, padx=2)
            self.input_boxes.append(box)
        
        # Submit button
        submit_btn = tk.Button(input_frame, text="Submit Guess", 
                              command=self.submit_guess,
                              bg='#538d4e', fg='white', font=('Arial', 12, 'bold'),
                              padx=20, pady=5)
        submit_btn.pack(pady=5)
        
        # Status label
        self.status_label = tk.Label(main_frame, text=f"Guesses remaining: {self.max_guesses}",
                                     bg='#121213', fg='white', font=('Arial', 12))
        self.status_label.pack(pady=5)
        
        # Keyboard
        self._create_keyboard(main_frame)
        
        # Bind keyboard events
        self.root.bind('<Key>', self.on_key_press)
        self.root.focus_set()
        
        # Update display
        self.update_input_display()
    
    def _create_grid(self, parent, word_idx):
        """Create a single word grid."""
        grid_frame = tk.Frame(parent, bg='#121213', relief=tk.RAISED, borderwidth=2)
        
        # Word label (hidden, will show when solved)
        word_label = tk.Label(grid_frame, text="", bg='#121213', fg='white',
                              font=('Arial', 10))
        word_label.pack()
        
        # Grid of 9 rows x 5 columns
        grid_cells = []
        for row in range(9):
            row_frame = tk.Frame(grid_frame, bg='#121213')
            row_frame.pack()
            row_cells = []
            for col in range(5):
                cell = tk.Label(row_frame, text="", width=3, height=2,
                               bg='#3a3a3c', fg='white', font=('Arial', 16, 'bold'),
                               relief=tk.RAISED, borderwidth=1)
                cell.pack(side=tk.LEFT, padx=1, pady=1)
                row_cells.append(cell)
            grid_cells.append(row_cells)
        
        grid_frame.grid_cells = grid_cells
        grid_frame.word_label = word_label
        return grid_frame
    
    def _create_keyboard(self, parent):
        """Create the QWERTY keyboard."""
        keyboard_frame = tk.Frame(parent, bg='#121213')
        keyboard_frame.pack(pady=10)
        
        # QWERTY layout
        keyboard_rows = [
            ['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P'],
            ['A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L'],
            ['Z', 'X', 'C', 'V', 'B', 'N', 'M']
        ]
        
        self.keyboard_buttons = {}
        
        for row_keys in keyboard_rows:
            row_frame = tk.Frame(keyboard_frame, bg='#121213')
            row_frame.pack(pady=2)
            for key in row_keys:
                btn = tk.Button(row_frame, text=key, width=3, height=2,
                               font=('Arial', 10, 'bold'),
                               command=lambda k=key: self.add_letter(k),
                               relief=tk.RAISED, borderwidth=1)
                btn.pack(side=tk.LEFT, padx=1)
                self.keyboard_buttons[key] = btn
        
        # Backspace and Enter buttons
        control_frame = tk.Frame(keyboard_frame, bg='#121213')
        control_frame.pack(pady=5)
        
        backspace_btn = tk.Button(control_frame, text="⌫", width=6, height=2,
                                 command=self.backspace,
                                 font=('Arial', 12), bg='#818384', fg='white')
        backspace_btn.pack(side=tk.LEFT, padx=5)
        
        enter_btn = tk.Button(control_frame, text="ENTER", width=8, height=2,
                             command=self.submit_guess,
                             font=('Arial', 10, 'bold'), bg='#538d4e', fg='white')
        enter_btn.pack(side=tk.LEFT, padx=5)
    
    def _get_color(self, state):
        """Get color for a letter state."""
        if state == 0:  # Green - correct position
            return '#538d4e'
        elif state == 1:  # Yellow - wrong position
            return '#b59f3b'
        else:  # Gray - not in word
            return '#3a3a3c'
    
    def _update_letter_state(self, letter, state):
        """Update the state of a letter across all games."""
        letter = letter.upper()
        if letter not in self.letter_states:
            return
        
        current = self.letter_states[letter]
        
        # Priority: green > yellow > gray > None
        if current is None:
            self.letter_states[letter] = state
        elif current == 'gray' and state in ['yellow', 'green']:
            self.letter_states[letter] = state
        elif current == 'yellow' and state == 'green':
            self.letter_states[letter] = state
    
    def _update_keyboard(self):
        """Update keyboard button colors based on letter states."""
        for letter, btn in self.keyboard_buttons.items():
            state = self.letter_states.get(letter)
            if state == 'green':
                btn.config(bg='#538d4e', fg='white')
            elif state == 'yellow':
                btn.config(bg='#b59f3b', fg='white')
            elif state == 'gray':
                btn.config(bg='#3a3a3c', fg='white')
            else:
                btn.config(bg='#818384', fg='white')
    
    def add_letter(self, letter):
        """Add a letter to the current guess."""
        if len(self.current_guess) < 5:
            self.current_guess += letter.upper()
            self.update_input_display()
    
    def backspace(self):
        """Remove last letter from current guess."""
        if len(self.current_guess) > 0:
            self.current_guess = self.current_guess[:-1]
            self.update_input_display()
    
    def update_input_display(self):
        """Update the input boxes display."""
        for i, box in enumerate(self.input_boxes):
            if i < len(self.current_guess):
                box.config(text=self.current_guess[i], bg='#3a3a3c')
            else:
                box.config(text="", bg='#3a3a3c')
    
    def submit_guess(self):
        """Submit the current guess."""
        if len(self.current_guess) != 5:
            messagebox.showwarning("Invalid Guess", "Guess must be exactly 5 letters.")
            return
        
        # Check if valid word
        try:
            if not check_if_valid_word(self.current_guess):
                messagebox.showwarning("Invalid Word", "That's not a valid English word.")
                return
        except Exception as e:
            messagebox.showwarning("Validation Error", f"Could not validate word: {e}")
            return
        
        # Check if we have guesses remaining
        if len(self.guesses) >= self.max_guesses:
            messagebox.showinfo("Game Over", "You've used all your guesses!")
            return
        
        # Process the guess for all 4 words
        guess = self.current_guess.upper()
        self.guesses.append(guess)
        
        # Compare with each word
        for word_idx in range(4):
            if not self.solved[word_idx]:
                result = compare_words(guess, self.words[word_idx], silent=True)
                
                # Update grid
                grid = self.grids[word_idx]
                guess_row = len(self.guesses) - 1
                
                for col in range(5):
                    state = result[col]
                    color = self._get_color(state)
                    grid.grid_cells[guess_row][col].config(
                        text=guess[col],
                        bg=color,
                        fg='white'
                    )
                    
                    # Update letter state for keyboard
                    letter_state_str = 'green' if state == 0 else ('yellow' if state == 1 else 'gray')
                    self._update_letter_state(guess[col], letter_state_str)
                
                # Check if solved
                if all(r == 0 for r in result):
                    self.solved[word_idx] = True
                    grid.word_label.config(text=f"✓ {self.words[word_idx]}")
                    grid.word_label.config(fg='#538d4e')
        
        # Clear input
        self.current_guess = ""
        self.update_input_display()
        self._update_keyboard()
        
        # Update status
        guesses_remaining = self.max_guesses - len(self.guesses)
        solved_count = sum(self.solved)
        self.status_label.config(
            text=f"Guesses remaining: {guesses_remaining} | Solved: {solved_count}/4"
        )
        
        # Check game over
        if all(self.solved):
            messagebox.showinfo("Congratulations!", 
                              f"You solved all 4 words in {len(self.guesses)} guesses!")
        elif guesses_remaining == 0:
            messagebox.showinfo("Game Over", 
                               f"You ran out of guesses. Solved {solved_count}/4 words.")
    
    def on_key_press(self, event):
        """Handle keyboard input."""
        char = event.char.upper()
        if char.isalpha() and len(char) == 1:
            self.add_letter(char)
        elif event.keysym == 'BackSpace':
            self.backspace()
        elif event.keysym == 'Return':
            self.submit_guess()
    
    def run(self):
        """Start the GUI main loop."""
        self.root.mainloop()


def run_quordle():
    """
    Pick a random set of 4 words from the quordle_daily.csv file (columns 2-5).

    Start a Quordle game with the chosen words. In this game, give the user 9 chances to guess all four words.

    For each guess, make sure the guess is a real word. If it is not, ask the user to try again.

    If the guess is a valid word, compare the guessed word with all four of the actual words to see how correct the guess is.

    If the guess perfectly matches one of the words, print a message of correctness (but keep going until all four words are solved or all 9 guesses are used up).
    """
    # Read the CSV file and pick a random puzzle
    csv_file = 'data/quordle_all.csv'
    
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            puzzles = list(reader)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_file}")
        return
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    
    if not puzzles:
        print("Error: No puzzles found in CSV file")
        return
    
    # Pick a random puzzle
    selected_puzzle = random.choice(puzzles)
    
    # Extract the 4 words (columns 2-5, which are Word 1-4)
    words = [
        selected_puzzle['Word 1'].upper(),
        selected_puzzle['Word 2'].upper(),
        selected_puzzle['Word 3'].upper(),
        selected_puzzle['Word 4'].upper()
    ]
    
    # Launch GUI if available, otherwise use CLI
    if TKINTER_AVAILABLE:
        gui = QuordleGUI(words)
        gui.run()
    else:
        # Fallback to CLI version
        print("GUI not available, using command-line interface.")
        print("=" * 60)
        print("Welcome to Quordle!")
        print("=" * 60)
        print(f"You have 9 guesses to solve all 4 words.")
        print("Enter your guesses (5-letter words, uppercase or lowercase).\n")
        
        # Game state
        solved = [False, False, False, False]
        max_guesses = 9
        guesses_remaining = max_guesses
        guess_count = 0
        
        # Main game loop
        while guesses_remaining > 0 and not all(solved):
            print(f"\n--- Guess {guess_count + 1} of {max_guesses} ---")
            
            # Get user input
            while True:
                guess = input("Enter your guess: ").strip().upper()
                
                # Check if it's 5 letters
                if len(guess) != 5:
                    print("Error: Guess must be exactly 5 letters. Please try again.")
                    continue
                
                # Check if it's a valid word
                try:
                    if not check_if_valid_word(guess):
                        print("Error: That's not a valid English word. Please try again.")
                        continue
                    break
                except ValueError as e:
                    print(f"Error: {e}")
                    continue
                except ConnectionError as e:
                    print(f"Warning: Could not verify word validity: {e}")
                    print("Proceeding anyway...")
                    break
            
            # Compare guess with all 4 words
            print(f"\nComparing '{guess}' with all 4 words:\n")
            
            for i, actual_word in enumerate(words):
                if solved[i]:
                    print(f"Word {i+1}: {actual_word} (SOLVED)")
                else:
                    print(f"Word {i+1}: ", end="")
                    result = compare_words(guess, actual_word)
                    
                    # Check if this guess perfectly matches the word
                    if all(r == 0 for r in result):
                        solved[i] = True
                        print(f"  ✓ Correct! Word {i+1} is {actual_word}")
            
            guess_count += 1
            guesses_remaining -= 1
            
            # Show progress
            solved_count = sum(solved)
            print(f"\nProgress: {solved_count}/4 words solved")
            if solved_count < 4 and guesses_remaining > 0:
                print(f"You have {guesses_remaining} guesses remaining.")
        
        # Game over
        print("\n" + "=" * 60)
        print("GAME OVER")
        print("=" * 60)
        
        if all(solved):
            print(f"🎉 Congratulations! You solved all 4 words in {guess_count} guesses!")
        else:
            print("You ran out of guesses.")
            solved_count = sum(solved)
            print(f"You solved {solved_count}/4 words.")
        
        print("\nThe 4 words were:")
        for i, word in enumerate(words):
            status = "✓ SOLVED" if solved[i] else "✗ NOT SOLVED"
            print(f"  Word {i+1}: {word} - {status}")
        print()

def compare_words(guess, actual, silent=False):
    """
    Compare a guessed word to the actual word and return Wordle-style feedback.
    
    Args:
        guess: The word the user guessed (5 letters, uppercase)
        actual: The actual word being guessed (5 letters, uppercase)
        silent: If True, don't print the colored word (for GUI mode)
    
    Returns:
        A list of 5 integers:
        - 0 (green): Letter is correct and in the right position
        - 1 (yellow): Letter is correct but in the wrong position
        - -1 (gray): Letter is not in the word at all
    
    Also prints the guessed word with ANSI color codes (unless silent=True):
    - Green for correct position
    - Yellow for wrong position
    - Gray for not in word
    """
    if len(guess) != 5 or len(actual) != 5:
        raise ValueError("Both words must be exactly 5 letters long")
    
    guess = guess.upper()
    actual = actual.upper()
    
    # Initialize result array with -1 (gray/wrong)
    result = [-1] * 5
    
    # Track which positions in actual word have been matched
    actual_used = [False] * 5
    
    # First pass: Mark exact matches (green/0)
    for i in range(5):
        if guess[i] == actual[i]:
            result[i] = 0
            actual_used[i] = True
    
    # Second pass: Mark letters in wrong position (yellow/1)
    # Only mark as yellow if the letter exists in actual and hasn't been used
    for i in range(5):
        if result[i] == -1:  # Not already marked as green
            for j in range(5):
                if guess[i] == actual[j] and not actual_used[j]:
                    result[i] = 1
                    actual_used[j] = True
                    break
    
    # Print the word with colors (unless silent)
    if not silent:
        print_word_with_colors(guess, result)
    
    return result


def print_word_with_colors(word, result):
    """
    Print the word with ANSI color codes based on the result array.
    
    Args:
        word: The word to print
        result: List of 5 integers (-1, 0, or 1) indicating the color
    """
    # ANSI color codes
    GREEN = '\033[92m'  # Green
    YELLOW = '\033[93m'  # Yellow
    GRAY = '\033[90m'   # Gray
    RESET = '\033[0m'   # Reset
    
    colored_word = ""
    for i, letter in enumerate(word):
        if result[i] == 0:
            colored_word += f"{GREEN}{letter}{RESET}"
        elif result[i] == 1:
            colored_word += f"{YELLOW}{letter}{RESET}"
        else:  # result[i] == -1
            colored_word += f"{GRAY}{letter}{RESET}"
    
    print(colored_word)


def check_if_valid_word(word, api_key=None):
    """
    Check if a word is a valid 5-letter English word using Merriam-Webster Dictionary API.
    
    Args:
        word: The word to check (will be converted to lowercase)
        api_key: Optional Merriam-Webster API key. If not provided, will try to get from
                environment variable MW_API_KEY (loaded from .env file)
    
    Returns:
        True if the word is a valid 5-letter English word, False otherwise
    
    Raises:
        ValueError: If word is not exactly 5 letters, or if requests module is not installed
        ConnectionError: If API request fails due to network issues
    """
    if not REQUESTS_AVAILABLE:
        raise ValueError(
            "The 'requests' module is required for check_if_valid_word. "
            "Install it with: pip install requests"
        )
    
    # Check if word is exactly 5 letters
    if len(word) != 5:
        raise ValueError(f"Word must be exactly 5 letters long, got {len(word)} letters")
    
    # Convert to lowercase for API call
    word_lower = word.lower()
    
    # Check if word contains only letters
    if not word_lower.isalpha():
        return False
    
    # Get API key from parameter or environment variable
    if api_key is None:
        api_key = os.getenv('MW_API_KEY')
    
    if api_key is None:
        raise ValueError(
            "API key not provided. Please set MW_API_KEY in your .env file "
            "or pass api_key parameter. "
            "Get your key from https://dictionaryapi.com/"
        )
    
    # Merriam-Webster Dictionary API endpoint
    url = f"https://www.dictionaryapi.com/api/v3/references/collegiate/json/{word_lower}"
    params = {"key": api_key}
    
    try:
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()  # Raise an exception for bad status codes
        
        # Parse JSON response
        data = response.json()
        
        # If word doesn't exist, API returns suggestions (array of strings)
        # If word exists, API returns array of word objects with "meta" field
        if not data:
            return False
        
        # Check if first item is a string (suggestion) or dict (valid word)
        if isinstance(data[0], str):
            # It's a suggestion, word doesn't exist
            return False
        elif isinstance(data[0], dict):
            # Check all entries in the response array
            for entry in data:
                if "meta" in entry and "id" in entry["meta"]:
                    # Compare the word ID (case-insensitive, handle variations)
                    word_id = entry["meta"]["id"].lower()
                    # Handle cases where ID might have variations (e.g., "word:1" or just "word")
                    # Split by colon or semicolon to get base word
                    word_id_base = word_id.split(":")[0].split(";")[0]
                    if word_id_base == word_lower:
                        return True
        
        return False
            
    except requests.exceptions.RequestException as e:
        # Handle network errors, timeouts, etc.
        raise ConnectionError(f"Failed to connect to Merriam-Webster API: {str(e)}")
    except (ValueError, KeyError) as e:
        # Handle JSON parsing errors or missing keys
        raise ConnectionError(f"Error parsing Merriam-Webster API response: {str(e)}")


# Example usage
if __name__ == '__main__':
    # Test cases
    print("Testing compare_words function:\n")
    
    # Test 1: Exact match
    print("Test 1: Exact match")
    print("Guess: APPLE, Actual: APPLE")
    result = compare_words("APPLE", "APPLE")
    print(f"Result array: {result}\n")
    
    # Test 2: No matches
    print("Test 2: No matches")
    print("Guess: STORM, Actual: APPLE")
    result = compare_words("STORM", "APPLE")
    print(f"Result array: {result}\n")
    
    # Test 3: Some matches, some wrong positions
    print("Test 3: Mixed matches")
    print("Guess: ALPHA, Actual: APPLE")
    result = compare_words("ALPHA", "APPLE")
    print(f"Result array: {result}\n")
    
    # Test 4: Duplicate letters
    print("Test 4: Duplicate letters")
    print("Guess: EERIE, Actual: EAGLE")
    result = compare_words("EERIE", "EAGLE")
    print(f"Result array: {result}\n")
    
    # Test 5: All wrong position
    print("Test 5: All letters correct but wrong positions")
    print("Guess: ELPPA, Actual: APPLE")
    result = compare_words("ELPPA", "APPLE")
    print(f"Result array: {result}\n")
    
    # Test check_if_valid_word function
    print("\n" + "="*50)
    print("Testing check_if_valid_word function:")
    print("="*50 + "\n")
    print("Note: Requires API key set in MW_API_KEY in .env file")
    print("Get your key from: https://dictionaryapi.com/\n")
    
    # Check if API key is available
    api_key = os.getenv('MW_API_KEY')
    
    if api_key:
        # Test valid words
        test_words = ["APPLE", "HOUSE", "QUART", "BEACH"]
        print("Testing valid words:")
        for word in test_words:
            try:
                is_valid = check_if_valid_word(word, api_key)
                print(f"  {word}: {'✓ Valid' if is_valid else '✗ Invalid'}")
            except Exception as e:
                print(f"  {word}: Error - {e}")
        
        print("\nTesting invalid words:")
        invalid_words = ["ABCDE", "XXXXX", "12345"]
        for word in invalid_words:
            try:
                is_valid = check_if_valid_word(word, api_key)
                print(f"  {word}: {'✓ Valid (unexpected!)' if is_valid else '✗ Invalid (expected)'}")
            except ValueError as e:
                print(f"  {word}: {e}")
            except Exception as e:
                print(f"  {word}: Error - {e}")
        
        # Test wrong length
        print("\nTesting length validation:")
        try:
            check_if_valid_word("APP")
        except ValueError as e:
            print(f"  'APP' (3 letters): {e}")
    else:
        print("Skipping API tests - no API key found.")
        print("To test, set MW_API_KEY in your .env file.")

    run_quordle()

