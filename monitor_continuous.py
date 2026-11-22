"""
Continuous baseline monitoring with periodic updates.
Checks progress every 5 minutes and displays status.
"""

import time
import pandas as pd
from pathlib import Path
from datetime import datetime


def check_progress():
    """Check and display current progress."""
    results_file = Path('results/baselines.csv')
    
    if not results_file.exists():
        return None, 0
    
    try:
        df = pd.read_csv(results_file)
        count = len(df)
        return df, count
    except Exception as e:
        print(f"Error reading results: {e}")
        return None, 0


def display_status(df, count):
    """Display current status."""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    print(f"\n{'='*70}")
    print(f"BASELINE PROGRESS UPDATE - {timestamp}")
    print(f"{'='*70}")
    
    if df is None or count == 0:
        print("No results yet. Experiments still starting...")
        return
    
    total = 72
    pct = (count / total) * 100
    
    print(f"\nCompleted: {count}/{total} experiments ({pct:.1f}%)")
    
    # Show last 3 results
    if count > 0:
        print(f"\nLatest results:")
        for _, row in df.tail(3).iterrows():
            print(f"  [{row['strategy']:15s}] {row['subset_size']:6s} "
                  f"seed={int(row['seed']):3d} | val_F1={row['final_val_f1']:.4f}")
    
    # Calculate remaining time
    if count > 0:
        avg_time = df['train_time'].mean()
        remaining_exp = total - count
        remaining_seconds = remaining_exp * avg_time
        remaining_hours = remaining_seconds / 3600
        
        print(f"\nEstimated remaining: {remaining_hours:.1f} hours "
              f"({avg_time:.1f}s per experiment)")
    
    # Progress by strategy
    print(f"\nProgress by strategy:")
    for strategy in ['none', 'standard', 'random', 'randaugment', 'autoaugment', 'trivialaugment']:
        if strategy in df['strategy'].values:
            strat_count = len(df[df['strategy'] == strategy])
            print(f"  {strategy:15s}: {strat_count:2d}/12 experiments")
    
    print(f"{'='*70}")


def main():
    """Main monitoring loop."""
    print("\n" + "="*70)
    print("CONTINUOUS BASELINE MONITORING")
    print("="*70)
    print("\nMonitoring baseline experiments every 5 minutes...")
    print("Press Ctrl+C to stop monitoring\n")
    print("="*70)
    
    last_count = -1
    check_interval = 300  # 5 minutes
    
    try:
        while True:
            df, count = check_progress()
            
            # Only display if progress changed or first check
            if count != last_count:
                display_status(df, count)
                last_count = count
                
                # Check if complete
                if count >= 72:
                    print("\n" + "="*70)
                    print("ALL EXPERIMENTS COMPLETE!")
                    print("="*70)
                    print("\nNext steps:")
                    print("  1. Analyze results: python analyze_stage4.py")
                    print("  2. Start RL search: python run_stage6.py --subset 10pc --iterations 100")
                    print("="*70 + "\n")
                    break
            else:
                # Show brief status
                timestamp = datetime.now().strftime('%H:%M:%S')
                print(f"[{timestamp}] Status: {count}/72 experiments complete (no change)")
            
            # Wait before next check
            print(f"Next check in {check_interval//60} minutes...")
            time.sleep(check_interval)
            
    except KeyboardInterrupt:
        print("\n\n" + "="*70)
        print("MONITORING STOPPED")
        print("="*70)
        df, count = check_progress()
        if df is not None and count > 0:
            print(f"\nFinal status: {count}/72 experiments complete")
            print("\nTo resume monitoring later, run:")
            print("  python monitor_continuous.py")
        print("="*70 + "\n")


if __name__ == '__main__':
    main()
