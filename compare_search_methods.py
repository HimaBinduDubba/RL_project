"""
Compare RL Search vs Random Search vs Baselines.

Analyzes and compares the effectiveness of different policy search methods.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_search_results(results_dir):
    """Load search results from directory."""
    results_dir = Path(results_dir)
    summary_file = results_dir / 'summary.json'
    
    if not summary_file.exists():
        return None
    
    with open(summary_file, 'r') as f:
        summary = json.load(f)
    
    # Load history if available
    history_files = list(results_dir.glob('history_*.json'))
    if history_files:
        history_file = sorted(history_files)[-1]  # Get latest
        with open(history_file, 'r') as f:
            history = json.load(f)
        summary['history'] = history
    
    return summary


def compare_methods(output_dir='results/comparison'):
    """Compare RL search, random search, and baselines."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("COMPARING SEARCH METHODS")
    print("="*70 + "\n")
    
    # Load results
    rl_results = load_search_results('results/rl_search_full_10pc')
    random_results = load_search_results('results/random_search_full_10pc')
    
    # Load baseline results
    import pandas as pd
    baseline_file = Path('results/baselines.csv')
    if baseline_file.exists():
        baselines_df = pd.read_csv(baseline_file)
        # Filter for 10pc subset
        baselines_10pc = baselines_df[baselines_df['subset_size'] == '10pc']
    else:
        baselines_10pc = None
    
    # Comparison table
    print("Search Method Comparison:\n")
    print("| Method | Best F1 | Mean F1 | Std F1 | Evaluations |")
    print("|--------|---------|---------|--------|-------------|")
    
    results_summary = []
    
    if rl_results:
        print(f"| RL Search | {rl_results['best_reward']:.4f} | "
              f"{np.mean(rl_results['history']['rewards']):.4f} | "
              f"{np.std(rl_results['history']['rewards']):.4f} | "
              f"{rl_results['total_policies_evaluated']} |")
        results_summary.append({
            'method': 'RL Search',
            'best_f1': rl_results['best_reward'],
            'mean_f1': np.mean(rl_results['history']['rewards']),
            'std_f1': np.std(rl_results['history']['rewards'])
        })
    
    if random_results:
        print(f"| Random Search | {random_results['best_reward']:.4f} | "
              f"{random_results['mean_reward']:.4f} | "
              f"{random_results['std_reward']:.4f} | "
              f"{random_results['num_policies_evaluated']} |")
        results_summary.append({
            'method': 'Random Search',
            'best_f1': random_results['best_reward'],
            'mean_f1': random_results['mean_reward'],
            'std_f1': random_results['std_reward']
        })
    
    if baselines_10pc is not None:
        for strategy in baselines_10pc['strategy'].unique():
            strat_data = baselines_10pc[baselines_10pc['strategy'] == strategy]
            mean_f1 = strat_data['final_val_f1'].mean()
            std_f1 = strat_data['final_val_f1'].std()
            best_f1 = strat_data['final_val_f1'].max()
            print(f"| Baseline ({strategy}) | {best_f1:.4f} | {mean_f1:.4f} | {std_f1:.4f} | 3 |")
            results_summary.append({
                'method': f'Baseline ({strategy})',
                'best_f1': best_f1,
                'mean_f1': mean_f1,
                'std_f1': std_f1
            })
    
    print()
    
    # Plot 1: Best F1 comparison
    if results_summary:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        methods = [r['method'] for r in results_summary]
        best_f1s = [r['best_f1'] for r in results_summary]
        
        colors = ['#2ecc71' if 'RL' in m else '#e74c3c' if 'Random' in m else '#95a5a6' 
                  for m in methods]
        
        bars = ax.bar(range(len(methods)), best_f1s, color=colors, alpha=0.7)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.set_ylabel('Best Validation F1', fontsize=12, fontweight='bold')
        ax.set_title('Best Policy F1 Score by Search Method', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'best_f1_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir / 'best_f1_comparison.png'}")
    
    # Plot 2: RL vs Random search progress
    if rl_results and 'history' in rl_results and random_results:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # RL search rewards over iterations
        rl_rewards = []
        for metrics in rl_results['history']['training_metrics']:
            rl_rewards.append(metrics['reward_mean'])
        
        iterations_rl = range(1, len(rl_rewards) + 1)
        ax.plot(iterations_rl, rl_rewards, 'g-', linewidth=2, label='RL Search', alpha=0.7)
        
        # RL best so far
        rl_best = []
        current_best = -float('inf')
        for reward_batch in rl_results['history']['rewards']:
            current_best = max(current_best, max(reward_batch))
            rl_best.append(current_best)
        
        ax.plot(iterations_rl, rl_best, 'g--', linewidth=2, label='RL Best So Far', alpha=0.7)
        
        # Random search - flat line at best
        ax.axhline(y=random_results['best_reward'], color='r', linestyle='--', 
                  linewidth=2, label=f"Random Search Best ({random_results['best_reward']:.4f})", alpha=0.7)
        
        ax.set_xlabel('RL Search Iteration', fontsize=12, fontweight='bold')
        ax.set_ylabel('Validation F1 Score', fontsize=12, fontweight='bold')
        ax.set_title('RL Search Progress vs Random Search Baseline', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', framealpha=0.9)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'search_progress.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir / 'search_progress.png'}")
    
    # Plot 3: Distribution of rewards
    if rl_results and random_results:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # RL search distribution
        all_rl_rewards = []
        for reward_batch in rl_results['history']['rewards']:
            all_rl_rewards.extend(reward_batch)
        
        ax1.hist(all_rl_rewards, bins=30, color='green', alpha=0.7, edgecolor='black')
        ax1.axvline(x=np.mean(all_rl_rewards), color='darkgreen', linestyle='--', 
                   linewidth=2, label=f'Mean: {np.mean(all_rl_rewards):.4f}')
        ax1.set_xlabel('Validation F1', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax1.set_title('RL Search: Policy F1 Distribution', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Random search distribution
        random_rewards = random_results.get('rewards', [])
        if random_rewards:
            ax2.hist(random_rewards, bins=30, color='red', alpha=0.7, edgecolor='black')
            ax2.axvline(x=random_results['mean_reward'], color='darkred', linestyle='--', 
                       linewidth=2, label=f"Mean: {random_results['mean_reward']:.4f}")
            ax2.set_xlabel('Validation F1', fontsize=11, fontweight='bold')
            ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
            ax2.set_title('Random Search: Policy F1 Distribution', fontsize=12, fontweight='bold')
            ax2.legend()
            ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'reward_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_dir / 'reward_distributions.png'}")
    
    print(f"\nComparison complete. Results saved to: {output_dir}/\n")
    print("="*70 + "\n")


if __name__ == '__main__':
    compare_methods()
