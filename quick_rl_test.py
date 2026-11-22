"""
Quick RL Search Test

Runs a minimal RL search (5 iterations, 4 policies) to validate the full pipeline
before committing to the long run. Takes ~20-30 minutes on CPU.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from run_stage6 import run_rl_search


def main():
    """Run quick RL search test."""
    print("\n" + "="*70)
    print("QUICK RL SEARCH TEST")
    print("="*70)
    print("\nThis is a minimal test to validate the RL search pipeline.")
    print("Configuration:")
    print("  - 5 iterations")
    print("  - 4 policies per iteration")
    print("  - 10% training data (140 images)")
    print("  - 10 epochs per policy")
    print("\nTotal: 20 policy evaluations")
    print("Estimated time: 20-30 minutes\n")
    print("="*70 + "\n")
    
    run_rl_search(
        search_space_type='full',
        subset_size='10pc',
        num_iterations=5,
        policies_per_iteration=4,
        num_epochs=10,
        save_every=2
    )
    
    print("\n" + "="*70)
    print("QUICK TEST COMPLETE")
    print("="*70)
    print("\nIf this succeeded, you can run the full search with:")
    print("  python run_stage6.py --subset 10pc --iterations 100\n")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
