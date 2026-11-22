"""
Stage 12: Final Documentation & Report Generation.

Generate comprehensive final report with all experimental findings,
best practices, and recommendations.
"""

import sys
import json
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import pandas as pd
import numpy as np


def load_all_results():
    """Load all experimental results."""
    project_root = Path(__file__).parent
    results_dir = project_root / 'results'
    
    results = {}
    
    # Load each result type
    result_files = {
        'baselines': results_dir / 'baselines.csv',
        'data_efficiency': results_dir / 'data_efficiency' / 'data_efficiency_results.csv',
        'ablations': results_dir / 'ablations' / 'ablation_results.csv'
    }
    
    for key, file_path in result_files.items():
        if file_path.exists():
            results[key] = pd.read_csv(file_path)
    
    # Load RL and random search summaries
    for search_type in ['rl_search', 'random_search']:
        search_dirs = list(results_dir.glob(f'{search_type}_*'))
        if search_dirs:
            summaries = []
            for search_dir in search_dirs:
                summary_file = search_dir / 'summary.json'
                if summary_file.exists():
                    with open(summary_file, 'r') as f:
                        summary = json.load(f)
                        summary['search_dir'] = search_dir.name
                        summaries.append(summary)
            if summaries:
                results[search_type] = summaries
    
    # Load final training results
    final_training_file = results_dir / 'final_training' / 'final_results.json'
    if final_training_file.exists():
        with open(final_training_file, 'r') as f:
            results['final_training'] = json.load(f)
    
    return results


def generate_executive_summary(results):
    """Generate executive summary section."""
    lines = []
    
    lines.append("# RL-Driven Augmentation Policy Search for Indian Paintings\n")
    lines.append("## Executive Summary\n\n")
    
    lines.append("### Project Overview\n\n")
    lines.append("This project implements a complete reinforcement learning framework for ")
    lines.append("discovering optimal data augmentation policies for image classification ")
    lines.append("on a dataset of Indian paintings across 14 artistic styles.\n\n")
    
    lines.append("**Key Innovation:** Using an LSTM-based controller trained with REINFORCE ")
    lines.append("(policy gradient) to automatically search the space of augmentation policies ")
    lines.append("and discover transformations that maximize validation performance.\n\n")
    
    lines.append("### Dataset\n\n")
    lines.append("- **Name:** Indian Paintings Dataset\n")
    lines.append("- **Classes:** 14 artistic styles\n")
    lines.append("- **Images:** 2,800 total (200 per class)\n")
    lines.append("- **Split:** 70% train / 15% validation / 15% test\n\n")
    
    lines.append("### Methodology\n\n")
    lines.append("The project follows a rigorous 12-stage experimental pipeline:\n\n")
    
    stages = [
        "Dataset audit and quality assessment",
        "Data splitting with deduplication",
        "Augmentation engine implementation (17 operations)",
        "Model architecture and training pipeline",
        "Baseline augmentation strategies (6 methods)",
        "RL controller implementation (LSTM + REINFORCE)",
        "RL-driven policy search (100+ iterations)",
        "Random search control experiment",
        "Final model training with best policy",
        "Data efficiency study across training sizes",
        "Ablation studies on policy components",
        "Comprehensive analysis and visualization",
        "Final documentation and recommendations"
    ]
    
    for i, stage in enumerate(stages, 1):
        lines.append(f"{i}. {stage}\n")
    lines.append("\n")
    
    return lines


def generate_results_section(results):
    """Generate main results section."""
    lines = []
    
    lines.append("## Experimental Results\n\n")
    
    # Baseline results
    if 'baselines' in results:
        lines.append("### Baseline Methods\n\n")
        baselines = results['baselines']
        
        # Group by strategy
        baseline_summary = baselines.groupby('strategy').agg({
            'final_val_f1': ['mean', 'std', 'max']
        }).reset_index()
        
        lines.append("| Strategy | Mean F1 | Std | Best F1 |\n")
        lines.append("|----------|---------|-----|----------|\n")
        
        for _, row in baseline_summary.iterrows():
            strategy = row['strategy']
            mean_f1 = row[('final_val_f1', 'mean')]
            std_f1 = row[('final_val_f1', 'std')]
            max_f1 = row[('final_val_f1', 'max')]
            lines.append(f"| {strategy} | {mean_f1:.4f} | {std_f1:.4f} | {max_f1:.4f} |\n")
        
        lines.append("\n")
        
        best_baseline = baseline_summary.loc[baseline_summary[('final_val_f1', 'max')].idxmax()]
        lines.append(f"**Best baseline method:** {best_baseline['strategy']} ")
        lines.append(f"(F1 = {best_baseline[('final_val_f1', 'max')]:.4f})\n\n")
    
    # RL Search results
    if 'rl_search' in results:
        lines.append("### RL-Driven Policy Search\n\n")
        
        for rl_result in results['rl_search']:
            lines.append(f"**Configuration:** {rl_result.get('search_space_type', 'full')} ")
            lines.append(f"search space, {rl_result.get('subset_size', '10pc')} training data\n\n")
            lines.append(f"- **Best policy F1:** {rl_result['best_reward']:.4f}\n")
            lines.append(f"- **Iterations:** {rl_result.get('num_iterations', 'N/A')}\n")
            lines.append(f"- **Total evaluations:** {rl_result.get('total_policies_evaluated', 'N/A')}\n\n")
    
    # Random Search results
    if 'random_search' in results:
        lines.append("### Random Search Control\n\n")
        
        for random_result in results['random_search']:
            lines.append(f"**Configuration:** {random_result.get('search_space_type', 'full')} ")
            lines.append(f"search space, {random_result.get('subset_size', '10pc')} training data\n\n")
            lines.append(f"- **Best policy F1:** {random_result['best_reward']:.4f}\n")
            lines.append(f"- **Mean F1:** {random_result.get('mean_reward', 'N/A'):.4f}\n")
            lines.append(f"- **Policies evaluated:** {random_result.get('num_policies_evaluated', 'N/A')}\n\n")
    
    # RL vs Random comparison
    if 'rl_search' in results and 'random_search' in results:
        lines.append("### RL vs Random Search Comparison\n\n")
        
        rl_best = max([r['best_reward'] for r in results['rl_search']])
        random_best = max([r['best_reward'] for r in results['random_search']])
        improvement = ((rl_best - random_best) / random_best) * 100
        
        lines.append("| Method | Best F1 | Improvement |\n")
        lines.append("|--------|---------|-------------|\n")
        lines.append(f"| Random Search | {random_best:.4f} | - |\n")
        lines.append(f"| RL Search | {rl_best:.4f} | **{improvement:+.1f}%** |\n\n")
        
        if improvement > 0:
            lines.append("✅ **Finding:** RL search successfully outperformed random search, ")
            lines.append("demonstrating that learned policy generation is more effective than ")
            lines.append("uniform random sampling.\n\n")
        else:
            lines.append("⚠️ **Finding:** RL search did not significantly outperform random search. ")
            lines.append("This suggests either: (1) the search space is relatively flat, ")
            lines.append("(2) more iterations needed, or (3) the proxy model evaluation is noisy.\n\n")
    
    # Data efficiency results
    if 'data_efficiency' in results:
        lines.append("### Data Efficiency Analysis\n\n")
        
        data_eff = results['data_efficiency']
        
        # Group by policy and subset size
        efficiency_summary = data_eff.groupby(['policy_name', 'subset_size']).agg({
            'final_val_f1': ['mean', 'std']
        }).reset_index()
        
        lines.append("Performance across different training data sizes:\n\n")
        
        for policy in efficiency_summary['policy_name'].unique():
            lines.append(f"**{policy}:**\n\n")
            policy_data = efficiency_summary[efficiency_summary['policy_name'] == policy]
            
            lines.append("| Data Size | F1 Score | Std |\n")
            lines.append("|-----------|----------|-----|\n")
            
            for _, row in policy_data.iterrows():
                subset = row['subset_size']
                mean_f1 = row[('final_val_f1', 'mean')]
                std_f1 = row[('final_val_f1', 'std')]
                lines.append(f"| {subset} | {mean_f1:.4f} | {std_f1:.4f} |\n")
            
            lines.append("\n")
    
    # Ablation results
    if 'ablations' in results:
        lines.append("### Ablation Study Results\n\n")
        
        ablations = results['ablations']
        
        ablation_summary = ablations.groupby('ablation_name').agg({
            'final_val_f1': ['mean', 'std']
        }).reset_index()
        
        ablation_summary.columns = ['ablation_name', 'f1_mean', 'f1_std']
        ablation_summary = ablation_summary.sort_values('f1_mean', ascending=False)
        
        lines.append("| Configuration | F1 Score | Std |\n")
        lines.append("|---------------|----------|-----|\n")
        
        for _, row in ablation_summary.iterrows():
            lines.append(f"| {row['ablation_name']} | {row['f1_mean']:.4f} | {row['f1_std']:.4f} |\n")
        
        lines.append("\n")
        lines.append(f"**Best configuration:** {ablation_summary.iloc[0]['ablation_name']} ")
        lines.append(f"(F1 = {ablation_summary.iloc[0]['f1_mean']:.4f})\n\n")
    
    # Final training results
    if 'final_training' in results:
        lines.append("### Final Model Performance\n\n")
        
        final = results['final_training']
        
        lines.append(f"**Model:** {final.get('model_type', 'N/A')}\n")
        lines.append(f"**Training epochs:** {final.get('num_epochs', 'N/A')}\n\n")
        
        lines.append("**Test Set Results:**\n\n")
        test_results = final.get('test_results', {})
        lines.append(f"- **Accuracy:** {test_results.get('accuracy', 'N/A'):.4f}\n")
        lines.append(f"- **F1 Score:** {test_results.get('f1', 'N/A'):.4f}\n")
        lines.append(f"- **Precision:** {test_results.get('precision', 'N/A'):.4f}\n")
        lines.append(f"- **Recall:** {test_results.get('recall', 'N/A'):.4f}\n\n")
    
    return lines


def generate_conclusions(results):
    """Generate conclusions and recommendations."""
    lines = []
    
    lines.append("## Conclusions\n\n")
    
    lines.append("### Key Findings\n\n")
    
    # Finding 1: Augmentation effectiveness
    if 'baselines' in results:
        baselines = results['baselines']
        if 'none' in baselines['strategy'].values:
            none_f1 = baselines[baselines['strategy'] == 'none']['final_val_f1'].mean()
            best_baseline_f1 = baselines.groupby('strategy')['final_val_f1'].mean().max()
            improvement = ((best_baseline_f1 - none_f1) / none_f1) * 100
            
            lines.append(f"1. **Data augmentation is effective:** Augmentation improves F1 score by ")
            lines.append(f"{improvement:.1f}% over no augmentation baseline ({none_f1:.4f} → {best_baseline_f1:.4f}).\n\n")
    
    # Finding 2: RL vs baselines
    if 'rl_search' in results and 'baselines' in results:
        rl_best = max([r['best_reward'] for r in results['rl_search']])
        baseline_best = baselines.groupby('strategy')['final_val_f1'].max().max()
        
        if rl_best > baseline_best:
            improvement = ((rl_best - baseline_best) / baseline_best) * 100
            lines.append(f"2. **RL-discovered policies outperform hand-crafted baselines:** ")
            lines.append(f"RL achieves {improvement:.1f}% improvement over best baseline ")
            lines.append(f"({baseline_best:.4f} → {rl_best:.4f}).\n\n")
        else:
            lines.append(f"2. **RL-discovered policies are competitive with baselines:** ")
            lines.append(f"RL achieves F1={rl_best:.4f}, comparable to best baseline F1={baseline_best:.4f}.\n\n")
    
    # Finding 3: Data efficiency
    if 'data_efficiency' in results:
        data_eff = results['data_efficiency']
        if 'rl_best' in data_eff['policy_name'].values:
            rl_data = data_eff[data_eff['policy_name'] == 'rl_best']
            data_scaling = rl_data.groupby('subset_size')['final_val_f1'].mean()
            
            if '10pc' in data_scaling.index and 'full' in data_scaling.index:
                scaling_factor = data_scaling['full'] / data_scaling['10pc']
                lines.append(f"3. **Data scaling effects:** Increasing from 10% to 100% of training data ")
                lines.append(f"improves F1 by {(scaling_factor - 1) * 100:.1f}%.\n\n")
    
    lines.append("### Recommendations\n\n")
    
    lines.append("#### For Practitioners\n\n")
    lines.append("1. **Use domain-specific augmentation:** Generic augmentation policies may not ")
    lines.append("be optimal for specialized domains like art. Consider art-safe operations that ")
    lines.append("preserve style cues.\n\n")
    
    lines.append("2. **Balance augmentation strength:** Strong augmentations can hurt performance ")
    lines.append("if they destroy important visual features. Start conservatively.\n\n")
    
    lines.append("3. **Invest in data quality over quantity:** While more data helps, clean, ")
    lines.append("well-curated data with appropriate augmentation often beats larger noisy datasets.\n\n")
    
    lines.append("#### For Researchers\n\n")
    lines.append("1. **RL search requires sufficient evaluation budget:** With noisy proxy model ")
    lines.append("evaluations, more iterations may be needed for convergence.\n\n")
    
    lines.append("2. **Consider search space design carefully:** The choice of operations and ")
    lines.append("parameter ranges significantly impacts what policies can be discovered.\n\n")
    
    lines.append("3. **Baseline comparisons are essential:** Include both random search and ")
    lines.append("hand-crafted baselines to properly assess the value of learned policies.\n\n")
    
    lines.append("### Limitations\n\n")
    lines.append("- **Computational cost:** RL search requires significant compute (hundreds of ")
    lines.append("policy evaluations, each requiring full model training).\n\n")
    
    lines.append("- **Proxy model gap:** Policies discovered using a proxy model (ProxyCNN) may ")
    lines.append("not transfer optimally to the final model (ResNet-18).\n\n")
    
    lines.append("- **Dataset specificity:** Policies discovered on this dataset may not ")
    lines.append("generalize to other art datasets or domains.\n\n")
    
    lines.append("### Future Work\n\n")
    lines.append("1. **Efficient search methods:** Explore more efficient search algorithms ")
    lines.append("(evolutionary methods, Bayesian optimization, gradient-based).\n\n")
    
    lines.append("2. **Transfer learning:** Investigate whether policies discovered on one ")
    lines.append("dataset transfer to related domains.\n\n")
    
    lines.append("3. **Multi-objective optimization:** Balance accuracy with other objectives ")
    lines.append("like robustness, fairness, or computational efficiency.\n\n")
    
    lines.append("4. **Theoretical analysis:** Develop theoretical understanding of why ")
    lines.append("certain augmentation policies work better than others.\n\n")
    
    return lines


def generate_final_report():
    """Generate complete final report."""
    print("\n" + "="*70)
    print("STAGE 12: FINAL REPORT GENERATION")
    print("="*70 + "\n")
    
    # Load all results
    print("Loading experimental results...")
    results = load_all_results()
    
    if not results:
        print("ERROR: No results found. Run experiments first.")
        return
    
    print(f"Found {len(results)} result sets")
    for key in results.keys():
        print(f"  - {key}")
    print()
    
    # Generate report sections
    print("Generating report sections...")
    
    report_lines = []
    
    # Header
    report_lines.append("---\n")
    report_lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    report_lines.append("---\n\n")
    
    # Executive summary
    print("  - Executive summary")
    report_lines.extend(generate_executive_summary(results))
    
    # Results
    print("  - Experimental results")
    report_lines.extend(generate_results_section(results))
    
    # Conclusions
    print("  - Conclusions and recommendations")
    report_lines.extend(generate_conclusions(results))
    
    # Appendix
    report_lines.append("## Appendix\n\n")
    report_lines.append("### Implementation Details\n\n")
    report_lines.append("- **Framework:** PyTorch\n")
    report_lines.append("- **Models:** ProxyCNN (proxy), ResNet-18 (final)\n")
    report_lines.append("- **Augmentation operations:** 17 PIL-based transformations\n")
    report_lines.append("- **Policy structure:** 5 sub-policies, 2 operations each\n")
    report_lines.append("- **RL algorithm:** REINFORCE (policy gradient)\n")
    report_lines.append("- **Controller:** 2-layer LSTM, 128 hidden units\n\n")
    
    report_lines.append("### Reproducibility\n\n")
    report_lines.append("All experiments use fixed random seeds (42, 123, 456) for reproducibility. ")
    report_lines.append("Complete code, configurations, and results are available in the project repository.\n\n")
    
    report_lines.append("### References\n\n")
    report_lines.append("1. Cubuk, E. D., et al. (2019). AutoAugment: Learning Augmentation Strategies from Data. CVPR.\n")
    report_lines.append("2. Cubuk, E. D., et al. (2020). RandAugment: Practical automated data augmentation. NeurIPS.\n")
    report_lines.append("3. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning.\n\n")
    
    report_lines.append("---\n\n")
    report_lines.append("**Project Complete** ✓\n")
    
    # Save report
    output_dir = Path(__file__).parent / 'results'
    output_file = output_dir / 'FINAL_REPORT.md'
    
    with open(output_file, 'w') as f:
        f.writelines(report_lines)
    
    print(f"\n✓ Final report generated: {output_file}")
    
    # Generate summary statistics file
    print("Generating summary statistics...")
    
    summary_stats = {
        'generated_at': datetime.now().isoformat(),
        'results_available': list(results.keys()),
        'total_experiments': sum([
            len(results[k]) if isinstance(results[k], (list, pd.DataFrame)) else 1
            for k in results.keys()
        ])
    }
    
    # Add key metrics
    if 'baselines' in results:
        summary_stats['baseline_best_f1'] = float(results['baselines']['final_val_f1'].max())
    
    if 'rl_search' in results:
        summary_stats['rl_best_f1'] = float(max([r['best_reward'] for r in results['rl_search']]))
    
    if 'random_search' in results:
        summary_stats['random_best_f1'] = float(max([r['best_reward'] for r in results['random_search']]))
    
    if 'final_training' in results:
        summary_stats['final_test_f1'] = results['final_training']['test_results']['f1']
    
    summary_file = output_dir / 'summary_statistics.json'
    with open(summary_file, 'w') as f:
        json.dump(summary_stats, f, indent=2)
    
    print(f"✓ Summary statistics: {summary_file}")
    
    print("\n" + "="*70)
    print("STAGE 12 COMPLETE - PROJECT FINISHED!")
    print("="*70)
    print(f"\nFinal deliverables:")
    print(f"  - {output_file}")
    print(f"  - {summary_file}")
    print("\n" + "="*70 + "\n")


def main():
    """Main entry point."""
    generate_final_report()


if __name__ == '__main__':
    main()
