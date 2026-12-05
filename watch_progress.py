"""
Watch RL Progress - Shows current training status
Updates every 60 seconds automatically
"""
import time
import subprocess
from datetime import datetime
import sys

print("="*80)
print("RL SEARCH PROGRESS WATCHER")
print("="*80)
print("Monitoring Python process activity...")
print("Updates every 60 seconds automatically.\n")
sys.stdout.flush()

iteration_estimate = 0
policy_estimate = 0
last_cpu_time = 0

while True:
    try:
        # Get Python process info
        result = subprocess.run(
            ['powershell', '-Command', 
             "Get-Process python -ErrorAction SilentlyContinue | Where-Object {$_.WorkingSet -gt 500MB} | Select-Object @{Name='CPUTime';Expression={$_.TotalProcessorTime.TotalSeconds}}, @{Name='MemoryMB';Expression={[math]::Round($_.WorkingSet/1MB,0)}} | ConvertTo-Json"],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        if result.stdout.strip():
            import json
            data = json.loads(result.stdout)
            
            if isinstance(data, dict):
                data = [data]
            
            if data:
                process = data[0]
                cpu_seconds = process['CPUTime']
                memory_mb = process['MemoryMB']
                
                # Estimate progress (each policy takes ~10 minutes = 600 CPU seconds)
                # With 15 epochs and 392 images, approximately
                total_policies_done = int(cpu_seconds / 600)
                iteration_estimate = (total_policies_done // 5) + 1
                policy_estimate = (total_policies_done % 5) + 1
                
                cpu_increase = cpu_seconds - last_cpu_time
                last_cpu_time = cpu_seconds
                
                print(f"\n{'='*80}")
                print(f"⏰ Update at: {datetime.now().strftime('%H:%M:%S')}")
                print(f"{'='*80}")
                print(f"🔥 CPU Time Used: {cpu_seconds/60:.1f} minutes")
                print(f"💾 Memory: {memory_mb} MB")
                print(f"📈 CPU in last 60s: +{cpu_increase:.0f} seconds (actively training!)")
                
                if cpu_seconds > 60:
                    print(f"\n📍 Estimated Progress:")
                    print(f"   • Iteration: ~{iteration_estimate}/20")
                    print(f"   • Policy: ~{policy_estimate}/5")
                    print(f"   • Policies completed: ~{total_policies_done}/100")
                    
                    progress_pct = (total_policies_done / 100) * 100
                    print(f"   • Overall: {progress_pct:.1f}% complete")
                    
                    # ETA
                    if total_policies_done > 0:
                        avg_time_per_policy = cpu_seconds / total_policies_done
                        remaining_policies = 100 - total_policies_done
                        eta_seconds = avg_time_per_policy * remaining_policies
                        eta_hours = eta_seconds / 3600
                        print(f"   • ETA: ~{eta_hours:.1f} hours")
                else:
                    print(f"\n📍 Status: Initializing first policy...")
                
                sys.stdout.flush()
        else:
            print(f"\n⏰ {datetime.now().strftime('%H:%M:%S')}")
            print("⚠️  No active RL process found (might be completed or not started)")
            sys.stdout.flush()
        
        # Wait 60 seconds
        time.sleep(60)
        
    except KeyboardInterrupt:
        print("\n\nWatcher stopped.")
        break
    except Exception as e:
        print(f"\nError: {e}")
        time.sleep(60)
        continue

print("\nProgress watcher ended.")
sys.stdout.flush()
