"""Quick progress checker for baseline experiments."""
import pandas as pd
from pathlib import Path
from datetime import datetime

results_file = Path(__file__).parent / 'results' / 'baselines.csv'

if results_file.exists():
    df = pd.read_csv(results_file)
    count = len(df)
    pct = (count / 72) * 100
    
    print(f"\n{'='*60}")
    print(f"BASELINE EXPERIMENTS PROGRESS")
    print(f"{'='*60}")
    print(f"Completed: {count}/72 ({pct:.1f}%)")
    
    if count > 0:
        # Calculate stats
        avg_time = df['train_time'].mean()
        remaining = 72 - count
        est_minutes = (remaining * avg_time) / 60
        est_hours = est_minutes / 60
        
        print(f"Average time per experiment: {avg_time:.1f} seconds")
        print(f"Estimated remaining time: {est_hours:.1f} hours")
        
        # Show latest results
        print(f"\nLatest 5 results:")
        for _, row in df.tail(5).iterrows():
            print(f"  [{row['strategy']:15s}] {row['subset_size']:6s} seed={row['seed']:3.0f} | "
                  f"val_F1={row['final_val_f1']:.4f} | time={row['train_time']:.1f}s")
        
        # Summary by strategy
        print(f"\nResults by strategy:")
        for strategy in df['strategy'].unique():
            strat_df = df[df['strategy'] == strategy]
            print(f"  {strategy:15s}: {len(strat_df):2d}/12 experiments")
    
    if count >= 72:
        print(f"\n[ALL EXPERIMENTS COMPLETE!]")
    
    print(f"{'='*60}\n")
else:
    print("No results file found yet. Experiments may still be starting...")
