"""
Generate a letter position frequency heatmap for Quordle words.
Analyzes all words from quordle_daily.csv and visualizes letter frequency by position.
"""

import csv
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False

def analyze_letter_positions(csv_file):
    """
    Analyze letter frequencies at each position in Quordle words.
    
    Args:
        csv_file: Path to the quordle_daily.csv file
    
    Returns:
        A dictionary with letter position counts and total word count
    """
    # Initialize count matrix: 26 letters (a-z) x 5 positions
    # Using defaultdict for easier counting
    position_counts = defaultdict(lambda: defaultdict(int))
    
    total_words = 0
    
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                # Extract all 4 words from columns Word 1-4
                for word_col in ['Word 1', 'Word 2', 'Word 3', 'Word 4']:
                    word = row[word_col].strip().upper()
                    
                    # Skip if word is empty or not exactly 5 letters
                    if len(word) != 5:
                        continue
                    
                    # Count each letter at its position (0-indexed, but we'll display as 1-5)
                    for pos in range(5):
                        letter = word[pos].upper()
                        if letter.isalpha():
                            position_counts[letter][pos] += 1
                    
                    total_words += 1
    
    except FileNotFoundError:
        print(f"Error: Could not find {csv_file}")
        return None, 0
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return None, 0
    
    return position_counts, total_words


def create_heatmap(position_counts, total_words, output_file='quordle_heatmap.png'):
    """
    Create a heatmap visualization of letter position frequencies.
    
    Args:
        position_counts: Dictionary of letter position counts
        total_words: Total number of words analyzed
        output_file: Output filename for the heatmap
    """
    # Create a 26x5 matrix (letters a-z, positions 0-4)
    letters = [chr(c) for c in range(ord('A'), ord('Z') + 1)]
    positions = [0, 1, 2, 3, 4]  # 0-indexed positions
    
    # Initialize matrix with zeros
    matrix = np.zeros((26, 5), dtype=int)
    
    # Fill matrix with counts (row 0 = A, row 25 = Z)
    for i, letter in enumerate(letters):
        for j, pos in enumerate(positions):
            matrix[i, j] = position_counts[letter][pos]
    
    # Reverse the matrix rows so that A is at top (row 0) and Z is at bottom (row 25)
    # This way when we display with reversed y-axis, the labels match the data
    matrix = matrix[::-1, :]
    
    # Create the heatmap
    plt.figure(figsize=(10, 12))
    
    if SEABORN_AVAILABLE:
        # Use seaborn for better heatmap styling
        ax = sns.heatmap(
            matrix,
            annot=True,  # Show count values in each cell
            fmt='d',     # Integer format
            cmap='viridis',  # Color scheme: dark purple to bright yellow
            cbar_kws={'label': 'Count'},
            xticklabels=['Position 1', 'Position 2', 'Position 3', 'Position 4', 'Position 5'],
            yticklabels=letters[::-1],  # A at top, Z at bottom
            linewidths=0.5,
            linecolor='gray'
        )
    else:
        # Use matplotlib's imshow as fallback
        ax = plt.gca()
        
        # Create the heatmap using imshow
        # Note: imshow displays with origin at top-left, so we need to invert y-axis
        im = ax.imshow(matrix, aspect='auto', cmap='viridis', interpolation='nearest', origin='upper')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Count', fontsize=10)
        
        # Set ticks and labels
        ax.set_xticks(range(5))
        ax.set_xticklabels(['Position 1', 'Position 2', 'Position 3', 'Position 4', 'Position 5'])
        ax.set_yticks(range(26))
        ax.set_yticklabels(letters[::-1])  # A at top, Z at bottom
        
        # Add text annotations for counts
        for i in range(26):
            for j in range(5):
                text = ax.text(j, i, int(matrix[i, j]),
                             ha="center", va="center", color="white" if matrix[i, j] > matrix.max() * 0.5 else "black",
                             fontsize=8)
        
        # Add grid lines
        ax.set_xticks(np.arange(5) + 0.5, minor=True)
        ax.set_yticks(np.arange(26) + 0.5, minor=True)
        ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.5)
        ax.tick_params(which="minor", size=0)
    
    # Set title and labels
    plt.title(f'Letter Position Frequency Heatmap\nTotal Count of Words: {total_words}', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Position in Word', fontsize=12, fontweight='bold')
    plt.ylabel('Letter', fontsize=12, fontweight='bold')
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Save the figure
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Heatmap saved to {output_file}")
    
    # Show the plot
    plt.show()
    
    return matrix


def save_distribution_to_csv(position_counts, output_file='quordle_word_distribution.csv'):
    """
    Save the letter position distribution to a CSV file.
    
    Args:
        position_counts: Dictionary of letter position counts
        output_file: Output CSV filename
    """
    letters = [chr(c) for c in range(ord('A'), ord('Z') + 1)]
    
    try:
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Write header
            writer.writerow(['Letter', 'Position 1', 'Position 2', 'Position 3', 'Position 4', 'Position 5'])
            
            # Write data for each letter
            for letter in letters:
                row = [letter]
                for pos in range(5):
                    count = position_counts[letter].get(pos, 0)
                    row.append(count)
                writer.writerow(row)
        
        print(f"Distribution data saved to {output_file}")
        return True
    
    except Exception as e:
        print(f"Error saving distribution to CSV: {e}")
        return False


def print_statistics(position_counts, total_words):
    """
    Print some statistics about letter position frequencies.
    
    Args:
        position_counts: Dictionary of letter position counts
        total_words: Total number of words analyzed
    """
    print(f"\n=== Letter Position Frequency Statistics ===")
    print(f"Total words analyzed: {total_words}")
    print(f"\nTop 10 most frequent letter-position combinations:")
    
    # Flatten and sort all combinations
    all_combinations = []
    for letter in position_counts:
        for pos in position_counts[letter]:
            count = position_counts[letter][pos]
            all_combinations.append((letter, pos + 1, count))  # pos+1 for display (1-5)
    
    all_combinations.sort(key=lambda x: x[2], reverse=True)
    
    for i, (letter, pos, count) in enumerate(all_combinations[:10], 1):
        print(f"{i}. Letter '{letter}' at position {pos}: {count} occurrences")
    
    # Print most common letter at each position
    print(f"\nMost common letter at each position:")
    for pos in range(5):
        pos_counts = {}
        for letter in position_counts:
            pos_counts[letter] = position_counts[letter][pos]
        
        if pos_counts:
            most_common = max(pos_counts.items(), key=lambda x: x[1])
            print(f"Position {pos + 1}: '{most_common[0]}' ({most_common[1]} occurrences)")


def main():
    """Main function to generate the heatmap."""
    csv_file = 'data/quordle_daily.csv'
    
    print("Analyzing Quordle word data...")
    position_counts, total_words = analyze_letter_positions(csv_file)
    
    if position_counts is None:
        print("Failed to analyze data. Exiting.")
        return
    
    print(f"Successfully analyzed {total_words} words")
    
    # Print statistics
    print_statistics(position_counts, total_words)
    
    # Save distribution to CSV
    print("\nSaving distribution to CSV...")
    save_distribution_to_csv(position_counts, 'quordle_word_distribution.csv')
    
    # Create and save heatmap
    print("\nGenerating heatmap...")
    matrix = create_heatmap(position_counts, total_words, 'quordle_heatmap.png')
    
    print("\nAnalysis complete!")


if __name__ == '__main__':
    main()

