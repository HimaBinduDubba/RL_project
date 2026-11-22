"""
Stage 4 Analysis: Baseline augmentation strategies results.

Analyzes baseline experiment results, generates tables, plots, and statistical summaries.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats


def load_results():
    """Load baseline results."""
    results_file = Path(__file__).parent / 'results' / 'baselines.csv'
    
    if not results_file.exists():
        raise FileNotFoundError(f"Results file not found: {results_file}")
    
    df = pd.read_csv(results_file)
    return df


def compute_statistics(df):
    """Compute mean and std for each strategy × subset_size combination."""
    # Group by strategy and subset_size
    grouped = df.groupby(['strategy', 'subset_size'])
    
    stats_df = grouped.agg({
        'final_val_f1': ['mean', 'std', 'min', 'max'],
        'final_val_acc': ['mean', 'std'],
        'train_time': ['mean', 'std'],
        'num_train_samples': 'first'
    }).reset_index()
    
    # Flatten column names
    stats_df.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                        for col in stats_df.columns.values]
    
    return stats_df


def create_comparison_table(stats_df):
    """Create comparison table of strategies."""
    # Pivot to show strategies as rows, subset sizes as columns
    pivot_f1 = stats_df.pivot(
        index='strategy',
        columns='subset_size',
        values='final_val_f1_mean'
    )
    
    pivot_std = stats_df.pivot(
        index='strategy',
        columns='subset_size',
        values='final_val_f1_std'
    )
    
    # Order columns
    column_order = ['10pc', '20pc', '50pc', 'full']
    pivot_f1 = pivot_f1[[col for col in column_order if col in pivot_f1.columns]]
    pivot_std = pivot_std[[col for col in column_order if col in pivot_std.columns]]
    
    # Order rows by performance on full dataset (descending)
    if 'full' in pivot_f1.columns:
        row_order = pivot_f1['full'].sort_values(ascending=False).index
        pivot_f1 = pivot_f1.loc[row_order]
        pivot_std = pivot_std.loc[row_order]
    
    return pivot_f1, pivot_std


def plot_results(df, stats_df, output_dir):
    """Generate all plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    sns.set_style('whitegrid')
    plt.rcParams['figure.figsize'] = (12, 8)
    
    # 1. F1 score by strategy and dataset size
    fig, ax = plt.subplots(figsize=(12, 7))
    
    subset_order = ['10pc', '20pc', '50pc', 'full']
    subset_sizes_in_data = [s for s in subset_order if s in df['subset_size'].unique()]
    
    x = np.arange(len(subset_sizes_in_data))
    width = 0.12
    
    strategies = stats_df['strategy'].unique()
    colors = plt.cm.Set3(np.linspace(0, 1, len(strategies)))
    
    for i, strategy in enumerate(strategies):
        strategy_data = stats_df[stats_df['strategy'] == strategy]
        strategy_data = strategy_data.set_index('subset_size')
        
        means = [strategy_data.loc[s, 'final_val_f1_mean'] if s in strategy_data.index else 0 
                 for s in subset_sizes_in_data]
        stds = [strategy_data.loc[s, 'final_val_f1_std'] if s in strategy_data.index else 0 
                for s in subset_sizes_in_data]
        
        offset = (i - len(strategies)/2) * width + width/2
        ax.bar(x + offset, means, width, yerr=stds, label=strategy, 
               color=colors[i], capsize=3, alpha=0.8)
    
    ax.set_xlabel('Training Dataset Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('Validation F1 Score', fontsize=12, fontweight='bold')
    ax.set_title('Baseline Augmentation Strategies: F1 Score by Dataset Size', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(subset_sizes_in_data)
    ax.legend(title='Strategy', loc='upper left', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'baselines_f1_by_size.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Performance gain vs dataset size
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for strategy in strategies:
        strategy_data = stats_df[stats_df['strategy'] == strategy]
        strategy_data = strategy_data.set_index('subset_size')
        
        sizes = [s for s in subset_sizes_in_data if s in strategy_data.index]
        means = [strategy_data.loc[s, 'final_val_f1_mean'] for s in sizes]
        stds = [strategy_data.loc[s, 'final_val_f1_std'] for s in sizes]
        
        x_vals = range(len(sizes))
        ax.plot(x_vals, means, marker='o', linewidth=2, markersize=8, label=strategy)
        ax.fill_between(x_vals, 
                        np.array(means) - np.array(stds),
                        np.array(means) + np.array(stds),
                        alpha=0.2)
    
    ax.set_xlabel('Training Dataset Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('Validation F1 Score', fontsize=12, fontweight='bold')
    ax.set_title('Learning Curves: Performance vs Dataset Size', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(subset_sizes_in_data)))
    ax.set_xticklabels(subset_sizes_in_data)
    ax.legend(title='Strategy', loc='upper left', framealpha=0.9)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'baselines_learning_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Heatmap of F1 scores
    fig, ax = plt.subplots(figsize=(10, 8))
    
    pivot_f1, _ = create_comparison_table(stats_df)
    
    sns.heatmap(pivot_f1, annot=True, fmt='.4f', cmap='RdYlGn', 
                cbar_kws={'label': 'Validation F1 Score'},
                vmin=pivot_f1.min().min(), vmax=pivot_f1.max().max(),
                ax=ax, linewidths=0.5)
    
    ax.set_title('Baseline F1 Scores Heatmap', fontsize=14, fontweight='bold')
    ax.set_xlabel('Training Dataset Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('Augmentation Strategy', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'baselines_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Training time comparison
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for strategy in strategies:
        strategy_data = stats_df[stats_df['strategy'] == strategy]
        strategy_data = strategy_data.set_index('subset_size')
        
        sizes = [s for s in subset_sizes_in_data if s in strategy_data.index]
        times = [strategy_data.loc[s, 'train_time_mean'] / 60 for s in sizes]  # Convert to minutes
        
        x_vals = range(len(sizes))
        ax.plot(x_vals, times, marker='s', linewidth=2, markersize=8, label=strategy)
    
    ax.set_xlabel('Training Dataset Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('Training Time (minutes)', fontsize=12, fontweight='bold')
    ax.set_title('Training Time by Strategy and Dataset Size', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(subset_sizes_in_data)))
    ax.set_xticklabels(subset_sizes_in_data)
    ax.legend(title='Strategy', loc='upper left', framealpha=0.9)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'baselines_training_time.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved to: {output_dir}/")


def generate_report(df, stats_df, output_file):
    """Generate markdown report."""
    output_file = Path(output_file)
    
    with open(output_file, 'w') as f:
        f.write("# Stage 4: Baseline Augmentation Strategies Results\n\n")
        
        # Overview
        f.write("## Overview\n\n")
        f.write(f"- **Total experiments:** {len(df)}\n")
        f.write(f"- **Strategies:** {len(df['strategy'].unique())}\n")
        f.write(f"- **Dataset sizes:** {len(df['subset_size'].unique())}\n")
        f.write(f"- **Seeds per configuration:** 3\n\n")
        
        # Strategies
        f.write("## Augmentation Strategies\n\n")
        f.write("1. **none**: No augmentation (resize + normalize only)\n")
        f.write("2. **standard**: Random resized crop + horizontal flip\n")
        f.write("3. **random**: Random operations with random magnitudes (N=2)\n")
        f.write("4. **randaugment**: RandAugment (N=2, M=9)\n")
        f.write("5. **autoaugment**: AutoAugment-style policy (ImageNet-like)\n")
        f.write("6. **trivialaugment**: TrivialAugment (one random op per image)\n\n")
        
        # Summary table
        f.write("## Results Summary\n\n")
        f.write("### Validation F1 Score (mean +/- std)\n\n")
        
        pivot_f1, pivot_std = create_comparison_table(stats_df)
        
        # Format table
        f.write("| Strategy | " + " | ".join(pivot_f1.columns) + " |\n")
        f.write("|" + "---|" * (len(pivot_f1.columns) + 1) + "\n")
        
        for strategy in pivot_f1.index:
            row = [strategy]
            for col in pivot_f1.columns:
                mean_val = pivot_f1.loc[strategy, col]
                std_val = pivot_std.loc[strategy, col]
                row.append(f"{mean_val:.4f} +/- {std_val:.4f}")
            f.write("| " + " | ".join(row) + " |\n")
        
        f.write("\n")
        
        # Best strategy per size
        f.write("## Best Strategy by Dataset Size\n\n")
        
        for col in pivot_f1.columns:
            best_strategy = pivot_f1[col].idxmax()
            best_score = pivot_f1.loc[best_strategy, col]
            best_std = pivot_std.loc[best_strategy, col]
            f.write(f"- **{col}**: {best_strategy} (F1 = {best_score:.4f} +/- {best_std:.4f})\n")
        
        f.write("\n")
        
        # Key findings
        f.write("## Key Findings\n\n")
        
        # 1. Best overall strategy
        if 'full' in pivot_f1.columns:
            best_overall = pivot_f1['full'].idxmax()
            best_f1 = pivot_f1.loc[best_overall, 'full']
            f.write(f"1. **Best overall strategy:** {best_overall} achieves F1 = {best_f1:.4f} on full dataset\n")
        
        # 2. No augmentation baseline
        if 'none' in pivot_f1.index and 'full' in pivot_f1.columns:
            none_f1 = pivot_f1.loc['none', 'full']
            f.write(f"2. **No augmentation baseline:** F1 = {none_f1:.4f} on full dataset\n")
        
        # 3. Improvement from augmentation
        if 'none' in pivot_f1.index and 'full' in pivot_f1.columns:
            best_aug_strategy = pivot_f1['full'].drop('none').idxmax()
            best_aug_f1 = pivot_f1.loc[best_aug_strategy, 'full']
            improvement = ((best_aug_f1 - none_f1) / none_f1) * 100
            f.write(f"3. **Improvement from augmentation:** {best_aug_strategy} improves over 'none' by {improvement:.1f}%\n")
        
        # 4. Data scaling
        if '10pc' in pivot_f1.columns and 'full' in pivot_f1.columns:
            avg_10pc = pivot_f1['10pc'].mean()
            avg_full = pivot_f1['full'].mean()
            data_gain = ((avg_full - avg_10pc) / avg_10pc) * 100
            f.write(f"4. **Data scaling effect:** Increasing from 10% to 100% data improves F1 by {data_gain:.1f}% on average\n")
        
        f.write("\n")
        
        # Training time
        f.write("## Training Time\n\n")
        f.write("Average training time per experiment (15 epochs):\n\n")
        
        for subset in ['10pc', '20pc', '50pc', 'full']:
            if subset in stats_df['subset_size'].values:
                subset_data = stats_df[stats_df['subset_size'] == subset]
                avg_time = subset_data['train_time_mean'].mean() / 60
                f.write(f"- **{subset}**: {avg_time:.1f} minutes\n")
        
        f.write("\n")
        
        # Statistical significance (if applicable)
        f.write("## Statistical Analysis\n\n")
        f.write("Each configuration was run with 3 different random seeds to assess variance.\n")
        f.write("Standard deviations are reported above. Low std indicates stable performance.\n\n")
        
        # Next steps
        f.write("## Next Steps\n\n")
        f.write("1. Use these baseline results as comparison benchmarks\n")
        f.write("2. Run RL-driven policy search (Stage 6) to discover better policies\n")
        f.write("3. Compare RL-discovered policies against best baseline\n")
        f.write("4. Analyze what makes effective augmentation policies\n\n")
        
        f.write("---\n\n")
        f.write("*Report generated automatically from baseline experiment results.*\n")
    
    print(f"Report saved to: {output_file}")


def main():
    """Main analysis pipeline."""
    print("\n" + "="*70)
    print("STAGE 4: BASELINE RESULTS ANALYSIS")
    print("="*70 + "\n")
    
    # Load results
    print("Loading results...")
    try:
        df = load_results()
        print(f"  Loaded {len(df)} experiment results\n")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("\nBaseline experiments may not be complete yet.")
        print("Run: python experiments/baselines.py")
        return
    
    # Check if all experiments completed
    expected_total = 6 * 4 * 3  # 6 strategies × 4 sizes × 3 seeds = 72
    if len(df) < expected_total:
        print(f"WARNING: Only {len(df)}/{expected_total} experiments completed.")
        print("Analysis will proceed with available data.\n")
    
    # Compute statistics
    print("Computing statistics...")
    stats_df = compute_statistics(df)
    print(f"  Computed stats for {len(stats_df)} configurations\n")
    
    # Create comparison tables
    print("Creating comparison tables...")
    pivot_f1, pivot_std = create_comparison_table(stats_df)
    print("\nValidation F1 Scores:")
    print(pivot_f1.to_string())
    print("\n")
    
    # Generate plots
    print("Generating plots...")
    output_dir = Path(__file__).parent / 'results' / 'figures'
    plot_results(df, stats_df, output_dir)
    print()
    
    # Generate report
    print("Generating report...")
    report_file = Path(__file__).parent / 'results' / 'stage4_baselines_report.md'
    generate_report(df, stats_df, report_file)
    print()
    
    print("="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nOutputs:")
    print(f"  - Report: {report_file}")
    print(f"  - Figures: {output_dir}/")
    print(f"  - Data: results/baselines.csv")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
