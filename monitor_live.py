"""
Live RL Search Monitor - Shows real-time progress
Updates automatically without manual intervention
"""
import time
import json
from pathlib import Path
from datetime import datetime
import sys

RESULTS_DIR = Path("results/rl_search_realistic")
CHECKPOINT_PATTERN = "checkpoint_iter*.json"

print("="*80)
print("LIVE RL SEARCH MONITOR - Auto-updating every 30 seconds")
print("="*80)
print(f"Started at: {datetime.now().strftime('%H:%M:%S')}")
print("\nMonitoring RL search progress...")
print("This will update automatically. Press Ctrl+C to stop.\n")
sys.stdout.flush()

last_seen_iteration = 0
start_monitor_time = time.time()

while True:
    try:
        # Look for checkpoint files
        checkpoints = sorted(RESULTS_DIR.glob(CHECKPOINT_PATTERN))
        
        if checkpoints:
            latest = checkpoints[-1]
            
            with open(latest) as f:
                data = json.load(f)
            
            current_iter = data['iteration']
            
            # Only print if new iteration
            if current_iter > last_seen_iteration:
                print("\n" + "="*80)
                print(f"📍 CHECKPOINT - Iteration {current_iter}/20 completed!")
                print("="*80)
                print(f"Time: {datetime.now().strftime('%H:%M:%S')}")
                print(f"Best F1 so far: {data['best_reward']:.4f}")
                print(f"Baseline F1: 0.5756")
                
                if data['best_reward'] > 0.5756:
                    improvement = ((data['best_reward'] - 0.5756) / 0.5756) * 100
                    print(f"✅ BEATING BASELINE by +{improvement:.1f}%!")
                else:
                    gap = 0.5756 - data['best_reward']
                    print(f"Gap to baseline: -{gap:.4f}")
                
                # Show recent iterations
                history = data['search_history']
                print(f"\nRecent iterations:")
                for h in history[-5:]:
                    best_iter = max(h['rewards'])
                    avg_iter = sum(h['rewards']) / len(h['rewards'])
                    print(f"  Iter {h['iteration']:2d}: Best={best_iter:.4f}, Avg={avg_iter:.4f}")
                
                elapsed = time.time() - start_monitor_time
                print(f"\nMonitor running for: {elapsed/60:.1f} minutes")
                sys.stdout.flush()
                
                last_seen_iteration = current_iter
        
        # Check for completion
        if (RESULTS_DIR / "search_history.json").exists():
            print("\n" + "="*80)
            print("✅ RL SEARCH COMPLETED!")
            print("="*80)
            
            with open(RESULTS_DIR / "best_policy.json") as f:
                best = json.load(f)
            
            print(f"Final best F1: {best['f1_score']:.4f}")
            print(f"Baseline F1: 0.5756")
            
            if best['beat_baseline']:
                improvement = ((best['f1_score'] - 0.5756) / 0.5756) * 100
                print(f"✅ BEAT BASELINE by +{improvement:.1f}%!")
            else:
                gap = 0.5756 - best['f1_score']
                print(f"❌ Did not beat baseline (gap: -{gap:.4f})")
            
            print("\nFinal results saved in: results/rl_search_realistic/")
            sys.stdout.flush()
            break
        
        # Wait 30 seconds before next check
        time.sleep(30)
        
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user.")
        break
    except Exception as e:
        print(f"\nError: {e}")
        time.sleep(30)
        continue

print("\nMonitor ended.")
sys.stdout.flush()
