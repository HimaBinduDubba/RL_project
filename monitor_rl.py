"""
Real-time RL Search Monitor
Watches the checkpoint files to show progress
"""
import json
import time
from pathlib import Path
from datetime import datetime

CHECKPOINT_DIR = Path("results/rl_search_proper")

print("="*80)
print("RL SEARCH MONITOR - Real-time Progress")
print("="*80)
print("\nWatching for checkpoint files...")
print("Press Ctrl+C to stop monitoring\n")

last_checkpoint = None

try:
    while True:
        # Find all checkpoint files
        checkpoints = sorted(CHECKPOINT_DIR.glob("checkpoint_iter*.json"))
        
        if checkpoints:
            latest = checkpoints[-1]
            
            # Only print if it's a new checkpoint
            if latest != last_checkpoint:
                with open(latest) as f:
                    data = json.load(f)
                
                print(f"\n{'='*80}")
                print(f"CHECKPOINT: Iteration {data['iteration']}/50")
                print(f"{'='*80}")
                print(f"Best F1 so far: {data['best_reward']:.4f}")
                print(f"Baseline F1: 0.5756")
                
                if data['best_reward'] > 0.5756:
                    improvement = ((data['best_reward'] - 0.5756) / 0.5756) * 100
                    print(f"✅ BEATING BASELINE by +{improvement:.1f}%!")
                else:
                    gap = 0.5756 - data['best_reward']
                    print(f"Gap to baseline: -{gap:.4f}")
                
                # Show last 3 iterations
                history = data['search_history'][-3:]
                print(f"\nLast 3 iterations:")
                for h in history:
                    print(f"  Iter {h['iteration']}: Best={h['best_reward']:.4f}, Avg={h['avg_reward']:.4f}")
                
                print(f"\nLast updated: {datetime.now().strftime('%H:%M:%S')}")
                
                last_checkpoint = latest
        
        # Check for final results
        if (CHECKPOINT_DIR / "search_history.json").exists():
            print("\n" + "="*80)
            print("✅ RL SEARCH COMPLETED!")
            print("="*80)
            with open(CHECKPOINT_DIR / "best_policy.json") as f:
                best = json.load(f)
            print(f"Final best F1: {best['f1_score']:.4f}")
            print(f"Beat baseline: {best['beat_baseline']}")
            break
        
        time.sleep(10)  # Check every 10 seconds

except KeyboardInterrupt:
    print("\n\nMonitoring stopped.")
