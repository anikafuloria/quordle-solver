#!/usr/bin/env python3
"""
Parse quordle_daily.txt into a CSV file with 5 columns:
- Column 1: Puzzle number
- Columns 2-5: The 4 words from each Quordle puzzle
"""

import re
import csv

def parse_quordle_file(input_file, output_file):
    """
    Parse quordle_daily.txt and convert to CSV format.
    
    Args:
        input_file: Path to the input quordle_daily.txt file
        output_file: Path to the output CSV file
    """
    pattern = r'Quordle (\d+) .*? – ([A-Z]+), ([A-Z]+), ([A-Z]+), ([A-Z]+)'
    
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', newline='', encoding='utf-8') as f_out:
        
        writer = csv.writer(f_out)
        # Write header
        writer.writerow(['Puzzle Number', 'Word 1', 'Word 2', 'Word 3', 'Word 4'])
        
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            
            match = re.match(pattern, line)
            if match:
                puzzle_num = match.group(1)
                word1 = match.group(2)
                word2 = match.group(3)
                word3 = match.group(4)
                word4 = match.group(5)
                
                writer.writerow([puzzle_num, word1, word2, word3, word4])
            else:
                print(f"Warning: Could not parse line: {line}")

if __name__ == '__main__':
    input_file = 'quordle_daily.txt'
    output_file = 'quordle_daily.csv'
    
    parse_quordle_file(input_file, output_file)
    print(f"Successfully parsed {input_file} into {output_file}")

