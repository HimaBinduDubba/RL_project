"""
Periodic baseline monitoring - checks every 30 minutes.
Provides detailed updates when progress is made.
"""

import time
import pandas as pd
from pathlib import Path
from datetime import datetime


def check_and_display_progress():
    """Check and display current progress."""
    results_file = Path('results/baselines.csv')
    
    if not results_file.exists():
        print(f"[{datetime.now().strftime('%H:%M:%S')}] No results file found yet.")
        return 0, None
    
    try:
        df = pd.read_csv(results_file)
        count = len(df)
        
        print(f"\n{'='*70}")
        print(f"BASELINE PROGRESS UPDATE - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*70}")
        print(f"\n✓ Completed: {count}/72 experiments ({count/72*100:.1f}%)")
        
        if count > 0:
            # Show latest results
            print(f"\n📊 Latest 3 results:")
            for _, row in df.tail(3).iterrows():
                print(f"  [{row['strategy']:15s}] {row['subset_size']:6s} "
                      f"seed={int(row['seed']):3d} | val_F1={row['final_val_f1']:.4f} "
                      f"({row['train_time']:.1f}s)")
            
            # Progress by strategy
            print(f"\n📈 Progress by strategy:")
            for strategy in ['none', 'standard', 'random', 'randaugment', 'autoaugment', 'trivialaugment']:
                if strategy in df['strategy'].values:
                    strat_count = len(df[df['strategy'] == strategy])
                    status = "✓" if strat_count == 12 else "⏳"
                    print(f"  {status} {strategy:15s}: {strat_count:2d}/12 experiments")
            
            # Time estimates
            avg_time = df['train_time'].mean()
            remaining_exp = 72 - count
            remaining_hours = (remaining_exp * avg_time) / 3600
            
            print(f"\n⏱️  Estimated remaining: {remaining_hours:.1f} hours")
            print(f"   Average per experiment: {avg_time:.1f} seconds")
            
            # Calculate ETA
            eta = datetime.now().timestamp() + (remaining_exp * avg_time)
            eta_str = datetime.fromtimestamp(eta).strftime('%Y-%m-%d %H:%M')
            print(f"   Estimated completion: {eta_str}")
            
            # Best results so far
            print(f"\n🏆 Best F1 scores by strategy:")
            for strategy in df['strategy'].unique():
                strat_data = df[df['strategy'] == strategy]
                best_f1 = strat_data['final_val_f1'].max()
                best_size = strat_data.loc[strat_data['final_val_f1'].idxmax(), 'subset_size']
                print(f"  {strategy:15s}: {best_f1:.4f} (on {best_size})")
        
        print(f"{'='*70}\n")
        
        return count, df
        
    except Exception as e:
        print(f"Error reading results: {e}")
        return 0, None


def main():
    """Main monitoring loop."""
    print("\n" + "="*70)
    print("PERIODIC BASELINE MONITORING (Every 30 minutes)")
    print("="*70)
    print("\nMonitoring baseline experiments...")
    print("Updates every 30 minutes")
    print("Press Ctrl+C to stop\n")
    print("="*70)
    
    last_count = -1
    check_interval = 1800  # 30 minutes
    
    try:
        while True:
            count, df = check_and_display_progress()
            
            # Check if complete
            if count >= 72:
                print("\n" + "="*70)
                print("🎉 ALL 72 BASELINE EXPERIMENTS COMPLETE! 🎉")
                print("="*70)
                print("\n✨ Next steps:")
                print("  1. Analyze results: python analyze_stage4.py")
                print("  2. Start RL search: python run_stage6.py --subset 10pc --iterations 100")
                print("  3. Or quick test: python quick_rl_test.py")
                print("\n" + "="*70 + "\n")
                break
            
            # Show next check time
            next_check = datetime.fromtimestamp(datetime.now().timestamp() + check_interval)
            print(f"⏰ Next check at: {next_check.strftime('%H:%M:%S')}")
            print(f"   (sleeping for 30 minutes...)\n")
            
            last_count = count
            time.sleep(check_interval)
            
    except KeyboardInterrupt:
        print("\n\n" + "="*70)
        print("MONITORING STOPPED BY USER")
        print("="*70)
        count, df = check_and_display_progress()
        print("\n💡 To resume monitoring:")
        print("   python monitor_periodic.py")
        print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    main()
