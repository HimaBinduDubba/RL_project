"""Monitor baseline experiments progress."""
import pandas as pd
from pathlib import Path
import time

results_file = Path(__file__).parent / 'results' / 'baselines.csv'

while True:
    try:
        if results_file.exists():
            df = pd.read_csv(results_file)
            completed = len(df[df['error'].isna()])
            failed = len(df[df['error'].notna()])
            total = 72
            
            print(f"\n{'='*60}")
            print(f"Progress: {len(df)}/{total} experiments")
            print(f"Completed: {completed} | Failed: {failed}")
            
            if len(df) > 0:
                # Show last 3 results
                print(f"\nLast 3 results:")
                for _, row in df.tail(3).iterrows():
                    status = "FAILED" if pd.notna(row['error']) else f"F1={row['final_val_f1']:.4f}"
                    print(f"  [{row['strategy']:15s}] {row['subset_size']:6s} seed={row['seed']:3d} ... {status}")
                
                # Estimate remaining time
                if completed > 0:
                    avg_time = df[df['error'].isna()]['train_time'].mean()
                    remaining = total - len(df)
                    est_minutes = (remaining * avg_time) / 60
                    print(f"\nEstimated remaining: {est_minutes:.1f} minutes ({avg_time:.1f}s per experiment)")
            
            if len(df) >= total:
                print("\n[ALL EXPERIMENTS COMPLETE]")
                break
        else:
            print("Waiting for results file to be created...")
        
        time.sleep(30)  # Check every 30 seconds
        
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
        break
    except Exception as e:
        print(f"Error: {e}")
        time.sleep(30)
