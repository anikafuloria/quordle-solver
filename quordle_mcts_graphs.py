import matplotlib.pyplot as plt
import numpy as np

# MCTS Experimental Results
# Transcribed from MCTS Solve Rate and Average Guesses comparison graphs
MCTS_RESULTS = {
    'Win-focused_200_epochs_9_rollout': {'solve_rate': 100.00, 'avg_guesses': 8.74, 'color': '#3498db', 'label': 'MCTS with 200 epochs + 9 rollout'},  # Blue
    'Win-focused_200_epochs_7_rollout': {'solve_rate': 99.00, 'avg_guesses': 8.80, 'color': '#e74c3c', 'label': 'MCTS with 200 epochs + 7 rollout'},  # Red
    'Win-focused_200_epochs_6_rollout': {'solve_rate': 99.00, 'avg_guesses': 8.69, 'color': '#2ecc71', 'label': 'MCTS with 200 epochs + 6 rollout'},  # Green
    'Win-focused_200_epochs_5_rollout': {'solve_rate': 100.00, 'avg_guesses': 8.73, 'color': '#f39c12', 'label': 'MCTS with 200 epochs + 5 rollout'},  # Orange
    'Win-focused_200_epochs_4_rollout': {'solve_rate': 100.00, 'avg_guesses': 8.31, 'color': '#9b59b6', 'label': 'MCTS with 200 epochs + 4 rollout'},  # Purple
    'Win-focused_200_epochs_3_rollout': {'solve_rate': 100.00, 'avg_guesses': 7.94, 'color': '#1abc9c', 'label': 'MCTS with 200 epochs + 3 rollout'},  # Turquoise
    'Win-focused_200_epochs_1_rollout': {'solve_rate': 100.00, 'avg_guesses': 7.98, 'color': '#e67e22', 'label': 'MCTS with 200 epochs + 1 rollout'},  # Dark Orange
    'Win-focused_200_epochs_200_games_9_rollout': {'solve_rate': 100.00, 'avg_guesses': 8.77, 'color': '#34495e', 'label': 'MCTS with 200 epochs + 200 games + 9 rollout'},  # Dark Blue-Grey
    'Win-focused_200_epochs_200_games_7_rollout': {'solve_rate': 99.00, 'avg_guesses': 8.78, 'color': '#16a085', 'label': 'MCTS with 200 epochs + 200 games + 7 rollout'},  # Dark Green
    'Win-focused_200_epochs_200_games_6_rollout': {'solve_rate': 100.00, 'avg_guesses': 8.73, 'color': '#c0392b', 'label': 'MCTS with 200 epochs + 200 games + 6 rollout'},  # Dark Red
    'Win-focused_200_epochs_200_games_5_rollout': {'solve_rate': 100.00, 'avg_guesses': 8.62, 'color': '#d35400', 'label': 'MCTS with 200 epochs + 200 games + 5 rollout'},  # Dark Orange
    'Win-focused_200_epochs_200_games_4_rollout': {'solve_rate': 99.50, 'avg_guesses': 8.24, 'color': '#8e44ad', 'label': 'MCTS with 200 epochs + 200 games + 4 rollout'},  # Dark Purple
    'Win-focused_200_epochs_200_games_3_rollout': {'solve_rate': 100.00, 'avg_guesses': 7.98, 'color': '#27ae60', 'label': 'MCTS with 200 epochs + 200 games + 3 rollout'},  # Medium Green
    'Win-focused_200_epochs_200_games_2_rollout': {'solve_rate': 99.50, 'avg_guesses': 7.92, 'color': '#2980b9', 'label': 'MCTS with 200 epochs + 200 games + 2 rollout'},  # Medium Blue
    'Win-focused_200_epochs_200_games_1_rollout': {'solve_rate': 99.00, 'avg_guesses': 7.85, 'color': '#f1c40f', 'label': 'MCTS with 200 epochs + 200 games + 1 rollout'},  # Yellow
}


def create_mcts_comparison_charts(mcts_results, output_prefix='quordle_mcts'):
    """
    Create comparison charts for MCTS evaluation results.
    Similar style to baseline charts.
    
    - mcts_results: dictionary mapping config names to {'solve_rate': float, 'avg_guesses': float}
    - output_prefix: prefix for output image files
    """
    
    # Sort configurations by name for consistent ordering
    config_names = sorted(mcts_results.keys())
    solve_rates = [mcts_results[name]['solve_rate'] for name in config_names]
    avg_guesses = [mcts_results[name]['avg_guesses'] for name in config_names]
    colors = [mcts_results[name].get('color', '#3498db') for name in config_names]
    labels = [mcts_results[name].get('label', name) for name in config_names]
    
    # Chart 1: Solve Rate Comparison
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(labels, solve_rates, color=colors)
    ax.set_ylabel('Solve Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('MCTS Solve Rate Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%',
                ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_1_solve_rate.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Chart 2: Average Guesses Comparison
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(labels, avg_guesses, color=colors)
    ax.set_ylabel('Average Guesses', fontsize=12, fontweight='bold')
    ax.set_title('MCTS Average Guesses Comparison', fontsize=14, fontweight='bold')
    ax.axhline(y=9, color='r', linestyle='--', alpha=0.5, label='Max Guesses (9)')
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_2_avg_guesses.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Generated 2 MCTS comparison charts with prefix '{output_prefix}'")


if __name__ == '__main__':
    print("Generating MCTS comparison charts...")
    create_mcts_comparison_charts(MCTS_RESULTS, 'results/quordle_mcts')
    print("Charts saved to results/quordle_mcts_1_solve_rate.png and results/quordle_mcts_2_avg_guesses.png")